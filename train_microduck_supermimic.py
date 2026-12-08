#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "fire", "imageio", "imageio-ffmpeg", "locoformer",
#     "memmap-replay-buffer>=0.3.0", "mujoco>=3.2", "numpy", "supermimic-pytorch>=0.2.3", "torch",
# ]
# [tool.uv.sources]
# locoformer = { path = ".", editable = true }
# ///

"""Zero-prior bipedal gait and cross-trial adaptation on MicroDuck with LocoFormer + SuperMimic."""

from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import time
from collections import deque
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import fire
import imageio
import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, as_tensor, nn
from torch.nn import Module, SiLU
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from einops import rearrange, repeat
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from supermimic_pytorch import Critic, HistoryWindow, SuperMimic, WorldModel, WorldModelTrainer
from torch_einops_utils import frozen, pad_at_dim, safe_cat
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from locoformer import Locoformer, LocoformerActor
from locoformer.supermimic import exists, step_optimizer

# constants (pollen-robotics/microduck_rl)

CONTROL_HZ = 50
N_SUBSTEPS = 5
PHYSICS_DT = 1. / (CONTROL_HZ * N_SUBSTEPS)
STEP_DT = PHYSICS_DT * N_SUBSTEPS
ACTION_SCALE = 0.5
KP_MULT = 3.0
KV = 0.1

COMMAND_DEFAULT = (0.15, 0.0)
COMMAND_EMBED_SCALE = (12.0, 8.0)
NOMINAL_CONTEXT = (1.0, 1.0, 1.0, 1.0)  # [mass_scale, left_kp, right_kp, friction]

POSE_STDS = np.array([
    0.30, 0.05, 0.40, 0.40, 0.25, 0.35, 0.35, 0.35, 0.35, 0.30, 0.05, 0.40, 0.40, 0.25,
], dtype = np.float32)

LEG_MASK = np.array([True] * 5 + [False] * 4 + [True] * 5, dtype = bool)
UPPER_BODIES = np.array([1, 7, 8, 9, 10], dtype = np.int64)
LEFT_ACTUATORS = slice(0, 5)
RIGHT_ACTUATORS = slice(9, 14)

TRUNK_BODY = 1
NUM_JOINTS = 14
NUM_FEET = 2
WORLD_UP = np.array([0., 0., 1.], dtype = np.float64)

# 46-d state = 34-d proprioception + 12-d privileged velocity & foot state

DIM_PROPRIO = 34
DIM_STATE = 46
DIM_COMMAND = 2
DIM_CONTEXT = 4
OBS_WINDOW = 6
ACTION_WINDOW = 3
DIM_POLICY_BASE = OBS_WINDOW * DIM_PROPRIO + ACTION_WINDOW * NUM_JOINTS

# helpers

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ensure_microduck_mjcf() -> Path:
    here = Path(__file__).resolve().parent
    rel = Path('microduck_rl/src/mjlab_microduck/robot/microduck/scene_walk.xml')
    for root in (here, here.parent, Path.home() / 'dl'):
        if (root / rel).exists():
            return root / rel

    target = here.parent / 'microduck_rl'
    url = 'https://github.com/pollen-robotics/microduck_rl'
    subprocess.run(['git', 'clone', '--depth', '1', url, str(target)], check = True)
    return here.parent / rel

def build_microduck_model(mjcf_path: Path) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    model.opt.timestep = PHYSICS_DT
    model.actuator_gainprm[:, 0] *= KP_MULT
    model.actuator_biasprm[:, 1] = -model.actuator_gainprm[:, 0]
    model.actuator_biasprm[:, 2] = -KV
    return model

def fit_horizon(buffer: StreamReplayBuffer, target: int, **sample_kwargs) -> int:
    for horizon in range(min(target, buffer.active_length), 0, -1):
        if exists(buffer.sample(1, horizon = horizon, allow_empty = True, **sample_kwargs)):
            return horizon
    return 1

# commands & domain randomization

def sample_command_np(rng: np.random.Generator) -> np.ndarray:
    u = rng.random()
    if u < 0.20:
        return np.zeros(DIM_COMMAND, dtype = np.float32)
    if u < 0.50:
        return np.array([rng.uniform(0.08, 0.22), 0.0], dtype = np.float32)
    return np.array([rng.uniform(0.10, 0.20), rng.uniform(-0.55, 0.55)], dtype = np.float32)

def sample_commands_torch(batch: int, device: torch.device) -> Tensor:
    u = torch.rand(batch, device = device)
    vx = torch.empty(batch, device = device).uniform_(0.08, 0.22)
    vyaw = torch.where(u < 0.50, 0.0, torch.empty(batch, device = device).uniform_(-0.55, 0.55))
    stand = u < 0.20
    return torch.stack((torch.where(stand, 0.0, vx), torch.where(stand, 0.0, vyaw)), dim = -1)

def sample_sim_context(rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.25:
        return np.array(NOMINAL_CONTEXT, dtype = np.float32)
    return np.array([
        rng.uniform(0.70, 1.85), rng.uniform(0.28, 1.25), rng.uniform(0.28, 1.25), rng.uniform(0.35, 1.25)
    ], dtype = np.float32)

def apply_sim_context(base, model, data, ctx, foot_geoms):
    mass_scale, left_kp, right_kp, friction_scale = map(float, ctx)
    model.body_mass[UPPER_BODIES] = base.body_mass[UPPER_BODIES] * mass_scale
    model.body_inertia[UPPER_BODIES] = base.body_inertia[UPPER_BODIES] * mass_scale

    for actuators, scale in ((LEFT_ACTUATORS, left_kp), (RIGHT_ACTUATORS, right_kp)):
        model.actuator_gainprm[actuators, 0] = base.actuator_gainprm[actuators, 0] * scale
        model.actuator_biasprm[actuators, 1] = -model.actuator_gainprm[actuators, 0]

    for geom_id in (0, int(foot_geoms[0]), int(foot_geoms[1])):
        model.geom_friction[geom_id, 0] = base.geom_friction[geom_id, 0] * friction_scale

    mujoco.mj_setConst(model, data)

# envs

class MicroDuckEnvs:
    def __init__(
        self,
        base_model,
        num_envs = 16,
        horizon = 400,
        seed = 0,
        *,
        reset_noise_scale = 1.0,
        fixed_command = COMMAND_DEFAULT,
        random_commands = False,
        domain_rand = False,
        trials_per_context = 3,
        fixed_context = None
    ):
        self.base_model = base_model
        self.num_envs = num_envs
        self.horizon = horizon
        self.reset_noise_scale = reset_noise_scale
        self.random_commands = random_commands
        self.fixed_command = np.array(fixed_command, dtype = np.float32)
        self.domain_rand = domain_rand
        self.trials_per_context = max(1, trials_per_context)
        self.fixed_context = np.array(fixed_context, dtype = np.float32) if exists(fixed_context) else None

        stand = base_model.key('STAND')
        self.home_qpos = stand.qpos.copy()
        self.home_ctrl = stand.ctrl.copy()

        self.foot_geoms = np.array([
            mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_GEOM, f'{side}_foot_collision')
            for side in ('left', 'right')
        ], dtype = np.int64)
        self.foot_sizes = base_model.geom_size[self.foot_geoms].copy()
        self.foot_bodies = np.array([base_model.geom_bodyid[g] for g in self.foot_geoms], dtype = np.int64)
        self.non_foot_bodies = np.array(
            [i for i in range(base_model.nbody) if i not in self.foot_bodies and i != 0], dtype = np.int64
        )

        need_clones = self.domain_rand or exists(self.fixed_context)
        self.models = [copy.copy(base_model) if need_clones else base_model for _ in range(num_envs)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.rngs = [np.random.default_rng(seed + i) for i in range(num_envs)]

        self.steps = np.zeros(num_envs, dtype = np.int64)
        self.trial_counts = np.zeros(num_envs, dtype = np.int64)
        self.states = np.zeros((num_envs, DIM_STATE), dtype = np.float32)
        self.contacts = np.zeros((num_envs, NUM_FEET), dtype = np.float32)
        self.commands = np.tile(self.fixed_command, (num_envs, 1))
        self.sim_context = np.tile(np.array(NOMINAL_CONTEXT, dtype = np.float32), (num_envs, 1))
        self._vel_buf = np.zeros(6, dtype = np.float64)
        self.reset_all(resample_context = True)

    def _foot_contacts(self, data):
        contacts = np.zeros(NUM_FEET, dtype = np.float32)
        left_geom = int(self.foot_geoms[0])
        right_geom = int(self.foot_geoms[1])

        for idx in range(data.ncon):
            g1 = data.contact[idx].geom1
            g2 = data.contact[idx].geom2
            if g1 == left_geom or g2 == left_geom:
                contacts[0] = 1.0
            if g1 == right_geom or g2 == right_geom:
                contacts[1] = 1.0

        return contacts

    def _extract_state(self, model, data):
        gravity_body = -(data.xmat[TRUNK_BODY].reshape(3, 3).T @ WORLD_UP)
        upright = float(-gravity_body[2])
        trunk_height = float(data.xpos[TRUNK_BODY, 2])

        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vel_buf, 1)
        ang_vel = self._vel_buf[:3].copy()

        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, TRUNK_BODY, self._vel_buf, 0)
        lin_world = self._vel_buf[3:6].copy()

        qw, qx, qy, qz = data.qpos[3:7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        lin_heading = np.array([
            cos_y * lin_world[0] + sin_y * lin_world[1],
            -sin_y * lin_world[0] + cos_y * lin_world[1],
            lin_world[2]
        ])

        foot_min_z = np.empty(NUM_FEET)
        foot_flat = np.empty(NUM_FEET)
        foot_vxy = np.empty(4)

        for foot_idx in range(NUM_FEET):
            geom_id = int(self.foot_geoms[foot_idx])
            rot_z = data.geom_xmat[geom_id, 6:9]
            foot_min_z[foot_idx] = data.geom_xpos[geom_id, 2] - float(np.abs(rot_z) @ self.foot_sizes[foot_idx])
            foot_flat[foot_idx] = abs(float(rot_z[0]))

            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_BODY, int(self.foot_bodies[foot_idx]), self._vel_buf, 0
            )
            foot_vxy[2 * foot_idx : 2 * foot_idx + 2] = self._vel_buf[3:5]

        floor_clip = max(0.0, -float(data.xpos[self.non_foot_bodies, 2].min()))
        state = np.concatenate([
            gravity_body, ang_vel, data.qpos[7:] - self.home_qpos[7:], data.qvel[6:],
            lin_heading, [trunk_height], foot_min_z, foot_flat, foot_vxy
        ]).astype(np.float32)

        return state, upright, trunk_height, floor_clip

    def reset_one(self, idx, *, clean = False, resample_context = False):
        model = self.models[idx]
        data = self.datas[idx]
        rng = self.rngs[idx]

        if resample_context and (exists(self.fixed_context) or self.domain_rand):
            self.sim_context[idx] = self.fixed_context if exists(self.fixed_context) else sample_sim_context(rng)
            apply_sim_context(self.base_model, model, data, self.sim_context[idx], self.foot_geoms)
            self.trial_counts[idx] = 0

        mujoco.mj_resetData(model, data)
        data.qpos[:] = self.home_qpos
        data.qvel[:] = 0.0

        noise = 0.0 if clean else self.reset_noise_scale
        if noise > 0.0:
            data.qpos[2] += noise * rng.uniform(0.0, 0.01)
            data.qpos[7:] += noise * rng.uniform(-0.05, 0.05, size = model.nu)
            data.qvel[:] = noise * rng.uniform(-0.1, 0.1, size = model.nv)

        data.ctrl[:] = self.home_ctrl
        mujoco.mj_forward(model, data)

        self.commands[idx] = sample_command_np(rng) if self.random_commands else self.fixed_command
        self.steps[idx] = 0
        self.states[idx], _, _, _ = self._extract_state(model, data)
        self.contacts[idx] = self._foot_contacts(data)

    def reset_all(self, *, clean = False, resample_context = False):
        for idx in range(self.num_envs):
            self.reset_one(idx, clean = clean, resample_context = resample_context)

    def step(self, actions, *, auto_reset = True):
        clipped = np.clip(np.asarray(actions, dtype = np.float64), -1.0, 1.0)
        next_states = np.empty_like(self.states)
        next_contacts = np.empty_like(self.contacts)
        terms = np.zeros(self.num_envs, dtype = bool)
        truncs = np.zeros(self.num_envs, dtype = bool)
        new_context = np.zeros(self.num_envs, dtype = bool)

        for idx in range(self.num_envs):
            model = self.models[idx]
            data = self.datas[idx]
            data.ctrl[:] = self.home_ctrl + ACTION_SCALE * clipped[idx]
            mujoco.mj_step(model, data, nstep = N_SUBSTEPS)
            self.steps[idx] += 1

            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                next_states[idx] = self.states[idx]
                next_contacts[idx] = 0.0
                terms[idx] = True
            else:
                state, upright, trunk_height, floor_clip = self._extract_state(model, data)
                next_states[idx] = state
                next_contacts[idx] = self._foot_contacts(data)
                terms[idx] = (upright < 0.5) or (trunk_height < 0.06) or (floor_clip > 0.02)
                truncs[idx] = (self.steps[idx] >= self.horizon) and not terms[idx]

            if auto_reset and (terms[idx] or truncs[idx]):
                self.trial_counts[idx] += 1
                new_context[idx] = self.domain_rand and (self.trial_counts[idx] >= self.trials_per_context)
                self.reset_one(idx, resample_context = bool(new_context[idx]))
            else:
                self.states[idx] = next_states[idx]
                self.contacts[idx] = next_contacts[idx]
                if self.random_commands and self.steps[idx] % 200 == 0:
                    self.commands[idx] = sample_command_np(self.rngs[idx])

        return next_states, next_contacts, terms, truncs, new_context

# reward & termination

def microduck_termination(next_states: Tensor, references = None) -> Tensor:
    p_tilt = torch.sigmoid((0.60 - (-next_states[..., 2])) * 18.0)
    p_low = torch.sigmoid((0.078 - next_states[..., 37]) * 80.0)
    return (1.0 - (1.0 - p_tilt) * (1.0 - p_low)).clamp(0.0, 1.0)

class MicroDuckReward(Module):
    def __init__(self, command = COMMAND_DEFAULT):
        super().__init__()
        self.cmd_x = float(command[0])
        self.cmd_w = float(command[1])
        self.register_buffer('leg_stds', as_tensor(POSE_STDS[LEG_MASK] * 1.5, dtype = torch.float32))
        self.register_buffer('leg_idx', as_tensor(np.flatnonzero(LEG_MASK), dtype = torch.long))
        self.register_buffer('head_idx', as_tensor(np.flatnonzero(~LEG_MASK), dtype = torch.long))

    def forward(self, next_states: Tensor, references = None, *, actions = None, past_actions = None, **_) -> Tensor:
        ang = next_states[..., 3:6]
        q_rel = next_states[..., 6:20]
        dq = next_states[..., 20:34]
        vx = next_states[..., 34]
        vy = next_states[..., 35]
        vz = next_states[..., 36]
        trunk_h = next_states[..., 37]
        foot_min_z = next_states[..., 38:40]
        foot_flat = next_states[..., 40:42].clamp(0.0, 1.0)
        foot_vxy = next_states[..., 42:46]

        upright = (-next_states[..., 2]).clamp(-1.0, 1.0)
        stand = torch.sigmoid((upright - 0.82) * 15.0) * torch.sigmoid((trunk_h - 0.092) * 60.0)

        if exists(references):
            ref = references.unsqueeze(1) if (references.ndim == 2 and next_states.ndim == 3) else references
            cmd_x = ref[..., 0]
            cmd_w = ref[..., 1]
            moving = (torch.hypot(cmd_x, 0.25 * cmd_w) > 0.03).to(vx.dtype)

            r_vx = (
                5.0 * (torch.exp(-(vx - cmd_x).square() / 0.025) - moving * torch.exp(-cmd_x.square() / 0.025))
                + moving * 2.2 * torch.tanh(vx / 0.4) * torch.sign(cmd_x + 1e-4)
                - (1.0 - moving) * 2.5 * vx.square()
            )
            r_yaw = (
                4.0 * (torch.exp(-(ang[..., 2] - cmd_w).square() / 0.06) - torch.exp(-cmd_w.square() / 0.06))
                - 3.5 * (ang[..., 2] - cmd_w).square()
            )
            r_vel = stand * (r_vx + r_yaw)
            yaw_pen = 0.0
        else:
            moving = 1.0
            v0 = math.exp(-(self.cmd_x ** 2) / 0.025)
            r_vel = stand * (5.0 * (torch.exp(-(vx - self.cmd_x).square() / 0.025) - v0) + 2.4 * torch.tanh(vx / 0.4))
            yaw_pen = -2.5 * (ang[..., 2] - self.cmd_w).square()

        r_alive = (
            0.8 * stand - 5.0 * (1.0 - upright).square()
            - 40.0 * F.relu(0.105 - trunk_h).square() - 3.5 * microduck_termination(next_states)
        )
        r_stab = (
            yaw_pen - 2.0 * vy.square() - 1.0 * vz.square() - 0.10 * ang.square().sum(dim = -1)
            - 0.30 * (q_rel.index_select(-1, self.leg_idx) / self.leg_stds).square().mean(dim = -1)
            - 0.60 * (q_rel.index_select(-1, self.head_idx) / 0.30).square().mean(dim = -1)
        )

        clear = (foot_min_z / 0.025).clamp(0.0, 1.0)
        single = clear * (1.0 - clear.flip(-1))
        sustained = rearrange(
            F.avg_pool1d(rearrange(single, 'b t f -> b f t'), 7, stride = 1, padding = 3),
            'b f t -> b t f'
        )
        lr_mean = clear.mean(dim = 1, keepdim = True)
        r_stride = stand * moving * (
            5.0 * sustained.sum(dim = -1)
            + 4.0 * lr_mean.min(dim = -1).values
            - 3.0 * (lr_mean[..., 0] - lr_mean[..., 1]).square()
        )
        if exists(references):
            r_stride = r_stride - stand * (1.0 - moving) * 3.0 * clear.sum(dim = -1)

        foot_speed_sq = rearrange(foot_vxy, '... (f xy) -> ... f xy', f = 2).square().sum(dim = -1)
        r_feet = (
            -4.5 * (1.0 - foot_flat).square().sum(dim = -1)
            - 3.0 * clear[..., 0] * clear[..., 1]
            - 0.8 * ((1.0 - clear) * foot_speed_sq).sum(dim = -1)
        )

        r_smooth = -0.025 * dq.square().mean(dim = -1)
        if exists(actions):
            has_prev = exists(past_actions) and past_actions.shape[1] >= 2
            pad_prev = past_actions[:, -2:] if has_prev else actions[:, :1].expand(-1, 2, -1)
            action_seq = torch.cat((pad_prev, actions), dim = 1)
            da = action_seq[:, 2:] - action_seq[:, 1:-1]
            d2a = action_seq[:, 2:] - 2.0 * action_seq[:, 1:-1] + action_seq[:, :-2]
            r_smooth = (
                r_smooth
                - 3.0 * da.square().mean(dim = -1)
                - 2.0 * d2a.square().mean(dim = -1)
                - 0.03 * actions.square().mean(dim = -1)
            )

        return (r_vel + r_alive + r_stab + r_stride + r_feet + r_smooth) * 0.25

# model & runner

def build_microduck_locoformer(
    *, dim = 96, depth = 1, heads = 4, window_size = 4, use_episode_ids = True, dim_command = 0
) -> Locoformer:
    model = Locoformer(
        embedder = dict(dim = dim, dim_state = DIM_POLICY_BASE + dim_command),
        unembedder = dict(
            dim = dim, num_continuous = NUM_JOINTS,
            continuous_dist_type = 'beta', selectors = [list(range(NUM_JOINTS))]
        ),
        transformer = dict(
            dim = dim, dim_head = dim // heads, heads = heads, depth = depth,
            expansion_factor = 1.5, window_size = window_size, use_episode_ids = use_episode_ids
        ),
        max_mem_segments = 1,
        policy_network = NormedMLP(dim, 224, 224, dim, activation = SiLU(), final_norm = False),
        value_network = NormedMLP(dim, 128, dim, activation = SiLU(), final_norm = True),
        dim_value_input = dim,
        reward_range = (-150.0, 200.0),
        num_reward_bins = 128,
        discount_factor = 0.99,
        gae_lam = 0.95,
        calc_gae_kwargs = dict(use_accelerated = False)
    )
    with torch.no_grad():
        nn.init.orthogonal_(model.policy_network.layers[-1][0].weight, gain = 0.05)
        nn.init.zeros_(model.policy_network.layers[-1][0].bias)
        nn.init.orthogonal_(model.unembedder.embeddings.weight, gain = 0.25)
    return model

class MicroDuckActor(LocoformerActor):
    def __init__(self, locoformer, *, concat_command = False):
        super().__init__(
            locoformer,
            state_id_kwarg = dict(state_id = 0),
            action_select_kwargs = dict(selector_index = 0)
        )
        self.concat_command = concat_command
        self.register_buffer('cmd_scale', as_tensor(COMMAND_EMBED_SCALE, dtype = torch.float32), persistent = False)

    def forward(self, obs: Tensor, *, command = None, past_action = None, hidden = None, return_hidden = False, **_):
        obs_flat = rearrange(obs, 'b w d -> b (w d)') if obs.ndim == 3 else obs
        past_flat = past_action
        if exists(past_flat) and past_flat.ndim == 3:
            past_flat = rearrange(past_flat, 'b w d -> b (w d)')

        feat = rearrange(safe_cat((obs_flat, past_flat), dim = -1), 'b d -> b 1 d')
        if self.concat_command and exists(command):
            cmd = command[:, -1:] if command.ndim == 3 else rearrange(command, 'b d -> b 1 d')
            feat = torch.cat((feat, cmd * self.cmd_scale.to(device = feat.device, dtype = cmd.dtype)), dim = -1)

        logits, next_cache = self.locoformer(
            feat,
            cache = hidden,
            state_embed_kwargs = self.state_embed_kwargs,
            action_select_kwargs = self.action_select_kwargs,
            state_id_kwarg = self.state_id_kwarg,
            detach_cache = False,
            return_values = False,
            return_state_pred = False
        )
        action = self._decode_action(logits)
        return (action, next_cache) if return_hidden else action

def zero_cache_rows(cache, reset_mask: Tensor):
    if not exists(cache):
        return None
    if isinstance(cache, (tuple, list)) and len(cache) == 3 and not hasattr(cache, 'kv_cache'):
        return tuple(zero_cache_rows(c, reset_mask) for c in cache)

    keep_kv = rearrange(~reset_mask, 'b -> 1 1 b 1 1 1')
    keep_gru = rearrange(~reset_mask, 'b -> 1 1 b 1')
    kv = torch.where(keep_kv, cache.kv_cache, 0.) if exists(cache.kv_cache) else None
    gru = torch.where(keep_gru, cache.gru_cache, 0.) if exists(cache.gru_cache) else None
    segments = deque(
        (torch.where(keep_kv, s, 0.) for s in cache.memory_segments),
        maxlen = cache.memory_segments.maxlen
    )
    return cache._replace(kv_cache = kv, gru_cache = gru, memory_segments = segments)

class LocoformerMicroDuckRunner:
    def __init__(self, model, obs_normalizer, batch_size, device, *, dim_command = 0, noise = 0.0):
        self.model = model
        self.obs_normalizer = obs_normalizer
        self.device = device
        self.dim_command = dim_command
        self.noise = noise

        self.obs_history = HistoryWindow(OBS_WINDOW, DIM_PROPRIO, pad_mode = 'replicate')
        self.action_history = HistoryWindow(ACTION_WINDOW, NUM_JOINTS, lag = 1, pad_mode = 'zero')
        self.obs_cache = None
        self.cache = None
        self.action_cache = self.action_history.init_cache(batch_size, device = device)
        self.ep_id = torch.zeros(batch_size, dtype = torch.long, device = device)
        self.ar_noise = torch.zeros((batch_size, NUM_JOINTS), device = device)

    def reset(self, done: Tensor, *, reset_context: Tensor | None = None):
        done_mask = done.to(device = self.device, dtype = torch.bool)
        self.ep_id[done_mask] += 1
        self.obs_cache = self.obs_history.reset(self.obs_cache, done_mask)
        self.action_cache = self.action_history.reset(self.action_cache, done_mask)
        self.ar_noise[done_mask] = 0.0

        if exists(reset_context) and reset_context.any():
            self.cache = zero_cache_rows(self.cache, reset_context.to(device = self.device, dtype = torch.bool))

    @torch.no_grad()
    def __call__(self, state: Tensor, *, command = None, random_actions = False) -> Tensor:
        obs = state[..., :DIM_PROPRIO]
        if exists(self.obs_normalizer):
            self.obs_normalizer.init_stats(obs)
            obs = self.obs_normalizer.normalize(obs)

        obs_window, self.obs_cache = self.obs_history.step(obs, self.obs_cache)
        past_actions = self.action_history.read(self.action_cache)
        parts = [rearrange(obs_window, 'b w d -> b (w d)'), rearrange(past_actions, 'b w d -> b (w d)')]

        if self.dim_command > 0:
            default_cmd = torch.tensor(COMMAND_DEFAULT, device = self.device).expand(state.shape[0], -1)
            cmd = command if exists(command) else default_cmd
            parts.append(cmd * torch.tensor(COMMAND_EMBED_SCALE, device = self.device, dtype = cmd.dtype))

        feat = torch.cat(parts, dim = -1)
        rho = 0.90 if random_actions else 0.85
        self.ar_noise = rho * self.ar_noise + math.sqrt(1.0 - rho * rho) * torch.randn_like(self.ar_noise)

        if random_actions:
            action = (self.ar_noise * 0.55).clamp(-1.0, 1.0)
            self.action_cache = self.action_history.push(action, self.action_cache)
            return action

        ep_id = rearrange(self.ep_id, 'b -> b 1') if self.model.transformer.use_episode_ids else None
        logits, self.cache = self.model(
            rearrange(feat, 'b d -> b 1 d'),
            cache = self.cache,
            episode_id = ep_id,
            return_values = False,
            detach_cache = True,
            state_embed_kwargs = dict(state_type = 'raw'),
            action_select_kwargs = dict(selector_index = 0),
            state_id_kwarg = dict(state_id = 0)
        )
        mean_act = self.model.unembedder.continuous_dist.mean(rearrange(logits, 'b 1 ... -> b ...'))
        action = (mean_act + self.ar_noise * self.noise if self.noise > 0.0 else mean_act).clamp(-1.0, 1.0)
        self.action_cache = self.action_history.push(action, self.action_cache)
        return action

# eval & render

@torch.no_grad()
def evaluate_microduck(
    mj_model, model, obs_norm, reward_fn, device, *,
    num_episodes = 8, horizon = 400, dim_command = 0, command = COMMAND_DEFAULT,
    sim_context = None, clean_reset = True, seed = 99_000, runner = None, render_path = None
):
    was_training = model.training
    model.eval()

    envs = MicroDuckEnvs(
        mj_model,
        num_envs = num_episodes,
        horizon = horizon,
        seed = seed,
        reset_noise_scale = 0.0 if clean_reset else 1.0,
        fixed_command = command,
        fixed_context = sim_context
    )
    envs.reset_all(clean = clean_reset, resample_context = True)

    if not exists(runner):
        runner = LocoformerMicroDuckRunner(model, obs_norm, num_episodes, device, dim_command = dim_command)
    else:
        runner.reset(torch.ones(num_episodes, dtype = torch.bool, device = device))

    alive = np.ones(num_episodes, dtype = bool)
    x_end = np.zeros(num_episodes)
    surv = np.zeros(num_episodes, dtype = np.int64)
    strikes = np.zeros((num_episodes, NUM_FEET), dtype = np.int64)
    air_run = np.zeros((num_episodes, NUM_FEET), dtype = np.int64)
    peak_clear = np.zeros((num_episodes, NUM_FEET))
    prev_contacts = envs.contacts > 0.5

    swing_ms = []
    clear_mm = []
    flats = []
    traj_states = []
    traj_actions = []
    traj_commands = []
    traj_alive = []
    frames = []

    renderer = mujoco.Renderer(envs.models[0], height = 480, width = 640) if exists(render_path) else None
    camera = mujoco.MjvCamera() if exists(render_path) else None
    if exists(camera):
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = 1.05
        camera.azimuth = 150
        camera.elevation = -15
        camera.lookat[:] = [0.3, 0.0, 0.15]

    for _ in range(horizon):
        if not alive.any():
            break

        cmd_t = as_tensor(envs.commands, device = device) if dim_command > 0 else None
        actions = runner(as_tensor(envs.states, device = device), command = cmd_t).cpu().numpy()
        next_states, next_contacts, terms, truncs, _ = envs.step(actions, auto_reset = False)

        traj_states.append(next_states.copy())
        traj_actions.append(actions.copy())
        traj_commands.append(envs.commands.copy())
        traj_alive.append(alive.copy())

        if exists(renderer) and alive[0]:
            data0 = envs.datas[0]
            camera.lookat[0] = float(data0.qpos[0])
            camera.lookat[1] = float(data0.qpos[1])
            renderer.update_scene(data0, camera = camera)
            frames.append(renderer.render().copy())

        for idx in np.flatnonzero(alive):
            contact = next_contacts[idx] > 0.5
            flats.append(float(next_states[idx, 40:42].mean()))

            for foot_idx in range(NUM_FEET):
                if not contact[foot_idx]:
                    air_run[idx, foot_idx] += 1
                    peak_clear[idx, foot_idx] = max(peak_clear[idx, foot_idx], float(next_states[idx, 38 + foot_idx]))
                elif air_run[idx, foot_idx] > 0:
                    swing_ms.append(air_run[idx, foot_idx] * STEP_DT * 1000.0)
                    clear_mm.append(peak_clear[idx, foot_idx] * 1000.0)
                    air_run[idx, foot_idx] = 0
                    peak_clear[idx, foot_idx] = 0.0

            strikes[idx] += (~prev_contacts[idx]) & contact
            prev_contacts[idx] = contact
            x_end[idx] = float(envs.datas[idx].qpos[0])
            surv[idx] += 1
            if terms[idx] or truncs[idx]:
                alive[idx] = False

    ev_return = 0.0
    if traj_states:
        states_t = as_tensor(np.stack(traj_states, axis = 1), device = device)
        actions_t = as_tensor(np.stack(traj_actions, axis = 1), device = device)
        mask_t = as_tensor(np.stack(traj_alive, axis = 1), device = device, dtype = torch.float32)
        ref_t = as_tensor(np.stack(traj_commands, axis = 1), device = device) if dim_command > 0 else None
        ev_return = float((reward_fn(states_t, ref_t, actions = actions_t) * mask_t).sum(dim = 1).mean().item())

    if exists(renderer):
        renderer.close()
        if frames:
            render_path.parent.mkdir(parents = True, exist_ok = True)
            imageio.mimsave(render_path, frames, fps = CONTROL_HZ)
            imageio.mimsave(render_path.with_suffix('.webp'), frames[::2], fps = CONTROL_HZ // 2, loop = 0)

    model.train(was_training)
    metrics = dict(
        ev_return = ev_return,
        ev_x = float(x_end.mean()),
        ev_steps = float(strikes.sum(axis = 1).mean()),
        ev_left_steps = float(strikes[:, 0].mean()),
        ev_right_steps = float(strikes[:, 1].mean()),
        ev_survival = float(surv.mean() / horizon),
        ev_min_survival = float(surv.min() / horizon),
        ev_swing_ms = float(np.mean(swing_ms)) if swing_ms else 0.0,
        ev_clear_mm = float(np.mean(clear_mm)) if clear_mm else 0.0,
        ev_flat = float(np.mean(flats)) if flats else 0.0
    )
    return metrics, runner

def evaluate_adaptation(mj_model, model, obs_norm, reward_fn, device, *, num_trials = 3, num_episodes = 16):
    insults = (
        ('nominal', (1.0, 1.0, 1.0, 1.0)),
        ('weak_right_leg', (1.0, 1.0, 0.30, 1.0)),
        ('heavy_weak_left', (1.60, 0.35, 1.0, 1.0)),
    )
    results = dict()
    print('\n--- Frozen-Weight Cross-Trial Adaptation (XL Memory) ---', flush = True)

    for name, ctx in insults:
        per_trial = [[] for _ in range(num_trials)]
        for ep_idx in range(num_episodes):
            runner_xl = None
            for trial in range(num_trials):
                ev, runner_xl = evaluate_microduck(
                    mj_model, model, obs_norm, reward_fn, device,
                    num_episodes = 1, horizon = 300, dim_command = DIM_COMMAND, command = (0.16, 0.0),
                    sim_context = ctx, clean_reset = False, seed = 50_000 + ep_idx, runner = runner_xl
                )
                per_trial[trial].append(ev)

        trials = [{k: float(np.mean([d[k] for d in xs])) for k in xs[0]} for xs in per_trial]
        results[name] = trials
        t1 = trials[0]
        t3 = trials[-1]
        print(
            f'  {name:16s} | T1: surv={t1["ev_survival"]*100:4.1f}% ret={t1["ev_return"]:+6.1f}'
            f' -> T3(XL): surv={t3["ev_survival"]*100:4.1f}% ret={t3["ev_return"]:+6.1f}',
            flush = True
        )

    return results

# train

def train(
    out_dir = 'results_microduck_supermimic',
    seed = 42,
    num_iterations = 115,
    num_envs = 16,
    horizon = 400,
    eval_every = 10,
    adapt = False,
    wm_lr = 6.5e-4,
    actor_lr = 4.0e-4,
    critic_lr = 4.0e-4,
    resume = None,
    eval_only = False,
    save_video = True,
    device = None
):
    device = torch.device(device) if exists(device) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_everything(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    dim_command = DIM_COMMAND if adapt else 0
    dim_context = DIM_CONTEXT if adapt else 0
    wm_updates = 14 if adapt else 12
    policy_updates = 4
    policy_batch_size = 80 if adapt else 96
    warmup_wm_updates = 280

    mj_model = build_microduck_model(ensure_microduck_mjcf())
    reward_fn = MicroDuckReward().to(device)
    train_envs = MicroDuckEnvs(
        mj_model, num_envs = num_envs, horizon = horizon, seed = seed,
        random_commands = adapt, domain_rand = adapt, trials_per_context = 3 if adapt else 1
    )

    model = build_microduck_locoformer(
        window_size = 16 if adapt else 4, use_episode_ids = not adapt, dim_command = dim_command
    ).to(device)
    actor = MicroDuckActor(model, concat_command = adapt).to(device)

    world_model = WorldModel(
        dim_state = DIM_STATE, dim_action = NUM_JOINTS, dim_sim_context = dim_context,
        dim_hiddens = (448, 448, 448), activation = SiLU(), normed_mlp = True,
        pred_reward = False, pred_terminal = False, num_contacts = NUM_FEET,
        rollout_loss_decay = 0.95, state_noise_scale = 0.01, jacobian_reg_weight = 0.01, state_normalizer = True
    ).to(device)

    critic = Critic(
        dim_state = DIM_STATE, dim_goal = dim_command, dim_sim_context = dim_context,
        dim_hiddens = (256, 256), activation = SiLU(), normed_mlp = True,
        state_normalizer = world_model.state_normalizer
    ).to(device)

    supermimic = SuperMimic(
        actor = actor, world_model = world_model, critic = critic, structured_actor = True,
        obs_history = HistoryWindow(OBS_WINDOW, DIM_PROPRIO, pad_mode = 'replicate'),
        action_history = HistoryWindow(ACTION_WINDOW, NUM_JOINTS, lag = 1, pad_mode = 'zero'),
        state_to_obs = lambda s, _: s[..., :DIM_PROPRIO], obs_normalizer = True,
        observation_noise_scale = 0.01, reward_fn = reward_fn, termination_fn = microduck_termination,
        discount_factor = 0.99, use_ema_critic = True, critic_ema_decay = 0.98,
        use_median_grad_clip = True, risk_aversion = 0.5
    ).to(device)

    wm_trainer = WorldModelTrainer(
        world_model, lr = wm_lr, lr_end = wm_lr * 0.1, total_steps = warmup_wm_updates + num_iterations * wm_updates
    )
    policy_params = actor.policy_parameters()
    actor_opt = AdamW(policy_params, lr = actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
    actor_sched = CosineAnnealingLR(
        actor_opt, T_max = max(num_iterations, 140) * policy_updates, eta_min = actor_lr * 0.15
    )
    critic_opt = AdamW(critic.parameters(), lr = critic_lr, weight_decay = 1e-5)
    ema = EMA(model, beta = 0.96, include_online_model = False, update_after_step = 0, update_every = 1).to(device)
    obs_norm = supermimic.obs_normalizer

    buffer_fields = dict(
        state = ('float', DIM_STATE), action = ('float', NUM_JOINTS), next_state = ('float', DIM_STATE),
        terminal = 'float', contacts = ('float', NUM_FEET), ep_id = ('long', (), -1)
    )
    if adapt:
        buffer_fields['sim_context'] = ('float', DIM_CONTEXT)
        buffer_fields['condition'] = ('float', DIM_COMMAND)

    buffer = StreamReplayBuffer(
        num_streams = num_envs, capacity = 160_000 // num_envs, fields = buffer_fields, age_mode = 'global'
    )

    def load_policy_ckpt(path):
        ckpt = torch.load(path, map_location = device, weights_only = False)
        state_dict = {k: v for k, v in ckpt['model'].items() if not k.startswith('supermimic_extractors.')}
        missing, _ = model.load_state_dict(state_dict, strict = False)
        assert not missing, f'missing Locoformer weights: {missing}'
        obs_norm.load_state_dict(ckpt['obs_normalizer'], strict = True)
        ema.copy_params_from_model_to_ema()
        return int(ckpt.get('env_steps', 0))

    total_steps = load_policy_ckpt(resume) if exists(resume) else 0
    runner = LocoformerMicroDuckRunner(model, obs_norm, num_envs, device, dim_command = dim_command, noise = 0.20)
    ckpt_path = out_path / ('locoformer_microduck_adapt.pt' if adapt else 'locoformer_supermimic_microduck.pt')

    start_time = time.perf_counter()
    history = []
    best_score = -float('inf')
    ep_ids = np.arange(num_envs, dtype = np.int64)
    next_ep_id = num_envs
    rng = np.random.default_rng(seed)

    def collect(num_steps, *, random_actions = False, noise = 0.18):
        nonlocal total_steps, next_ep_id
        runner.noise = noise
        model.eval()

        for _ in range(num_steps):
            states = train_envs.states.copy()
            commands = train_envs.commands.copy() if adapt else None
            contexts = train_envs.sim_context.copy() if adapt else None

            cmd_t = as_tensor(commands, device = device) if exists(commands) else None
            state_t = as_tensor(states, device = device)
            actions = runner(state_t, command = cmd_t, random_actions = random_actions).cpu().numpy()
            next_states, contacts, terms, truncs, new_context = train_envs.step(actions, auto_reset = True)
            dones = terms | truncs

            step_data = dict(
                state = states, action = actions, next_state = next_states, terminal = terms.astype(np.float32),
                contacts = contacts, ep_id = ep_ids.copy()
            )
            if adapt:
                step_data['sim_context'] = contexts
                step_data['condition'] = commands

            buffer.store_steps(np.arange(num_envs), end_episodes = new_context if adapt else dones, **step_data)

            for idx in np.flatnonzero(dones):
                ep_ids[idx] = next_ep_id
                next_ep_id += 1

            total_steps += num_envs
            if dones.any():
                reset_ctx = as_tensor(new_context, device = device) if adapt else None
                runner.reset(as_tensor(dones, device = device), reset_context = reset_ctx)

    if not eval_only:
        collect(300, random_actions = True)

        if not exists(resume):
            init_states = buffer.sample(min(2048, len(buffer)), fields = ('state',), device = device)['state']
            obs_norm.update(init_states[:, :DIM_PROPRIO])

        wm_fields = ('state', 'action', 'next_state', 'contacts') + (('sim_context',) if adapt else ())
        seed_fields = ('state', 'action', 'ep_id') + (('sim_context', 'condition') if adapt else ())
        critic_fields = ('state', 'action', 'next_state', 'terminal') + (('sim_context', 'condition') if adapt else ())
        recent_mixture = [(0.5, dict(max_age = 40_000)), (0.5, dict())]

        def same_episode(horizon_len):
            if not adapt:
                return None
            return lambda f: f['ep_id'] == torch.roll(f['ep_id'], -(horizon_len - 1), dims = 1)

        wm_horizon = fit_horizon(buffer, 16, where = same_episode(16))
        wm_loss = wm_trainer.fit(
            buffer, warmup_wm_updates, batch_size = 224, horizon = wm_horizon, fields = wm_fields,
            sample_kwargs = dict(mixture = recent_mixture, where = same_episode(wm_horizon)), device = device
        )

        def log_eval(iteration):
            nonlocal best_score
            ev, _ = evaluate_microduck(mj_model, ema.ema_model, obs_norm, reward_fn, device, dim_command = dim_command)
            elapsed = time.perf_counter() - start_time
            history.append(dict(iteration = iteration, env_steps = total_steps, elapsed_s = round(elapsed, 1), **ev))
            print(
                f'[MicroDuck] it {iteration:3d} | steps {total_steps:6d} | wm {wm_loss:.4f}'
                f' | ret {ev["ev_return"]:+6.1f} | x {ev["ev_x"]:+.2f}m | surv {ev["ev_survival"]*100:4.0f}%'
                f' | steps_gait {ev["ev_steps"]:4.1f} | clr {ev["ev_clear_mm"]:4.1f}mm | {elapsed:5.1f}s',
                flush = True
            )

            walk = max(0.0, ev['ev_x'])
            gait = 0.45 * min(1.0, ev['ev_clear_mm'] / 18.0) * min(1.0, ev['ev_swing_ms'] / 180.0)
            full_surv = 0.5 if ev['ev_min_survival'] >= 1.0 else 0.0
            surv_bonus = (1.5 * ev['ev_survival'] + full_surv) if walk >= 0.25 else 0.0
            score = walk + max(0.0, ev['ev_return']) / 150.0 + gait + 0.20 * ev['ev_flat'] + surv_bonus

            if iteration > 0 and score > best_score:
                best_score = score
                torch.save(
                    dict(
                        model = ema.ema_model.state_dict(),
                        obs_normalizer = obs_norm.state_dict(),
                        ev = ev,
                        env_steps = total_steps
                    ),
                    ckpt_path
                )

        log_eval(0)

        for iteration in range(1, num_iterations + 1):
            frac = (iteration - 1) / max(1, num_iterations - 1)
            collect(32, noise = 0.20 + (0.04 - 0.20) * frac)

            wm_horizon = fit_horizon(buffer, 16, where = same_episode(16))
            wm_loss = wm_trainer.fit(
                buffer, wm_updates, batch_size = 224, horizon = wm_horizon, fields = wm_fields,
                sample_kwargs = dict(mixture = recent_mixture, where = same_episode(wm_horizon)), device = device
            )

            model.train()
            risk_aversion = 0.25 * (1.0 + math.cos(math.pi * frac))

            for _ in range(policy_updates):
                cold = adapt and rng.random() < 0.25
                target_seed = (OBS_WINDOW if cold else 17) if adapt else OBS_WINDOW
                seed_len = fit_horizon(buffer, target_seed)

                if adapt and not cold and seed_len > 1:
                    cross_ep = lambda f: f['ep_id'] != torch.roll(f['ep_id'], -(seed_len - 1), dims = 1)
                    seed_mixture = [
                        (0.65, dict(where = cross_ep, window_filter_mode = 'start')),
                        (0.35, dict(max_age = 40_000))
                    ]
                else:
                    seed_mixture = recent_mixture

                seed_batch = buffer.sample(
                    policy_batch_size, horizon = seed_len,
                    mixture = seed_mixture, to_named_tuple = seed_fields, device = device
                )

                init_state = seed_batch.state[:, -1]
                sim_context = seed_batch.sim_context[:, -1] if adapt else None
                command = seed_batch.condition[:, -1] if adapt else None
                if adapt:
                    fresh = sample_commands_torch(policy_batch_size, device)
                    command = torch.where(torch.rand(policy_batch_size, 1, device = device) < 0.40, fresh, command)

                past_episode_starts = None
                if adapt and not cold and seed_len > 1:
                    past_episode_starts = pad_at_dim(
                        seed_batch.ep_id[:, 1:] != seed_batch.ep_id[:, :-1], (1, 0), dim = 1, value = False
                    )

                rollout = supermimic(
                    init_state,
                    sim_context = sim_context,
                    actor_cond = command,
                    references = command,
                    past_obs = supermimic.extract_obs(seed_batch.state[:, :-1], sim_context) if seed_len > 1 else None,
                    past_actions = seed_batch.action[:, :-1] if seed_len > 1 else None,
                    past_actor_cond = seed_batch.condition[:, :-1] if (adapt and seed_len > 1) else None,
                    past_episode_starts = past_episode_starts,
                    warmup_actor_hidden = adapt and not cold and seed_len > 1,
                    detach_actor_warmup = not adapt,
                    num_rollout_timesteps = 32
                )

                with torch.no_grad(), frozen(supermimic.target_critic, eval = True):
                    baseline_value = supermimic.target_critic(init_state, command, sim_context)

                actor_loss = supermimic.actor_loss(
                    rollout.rewards,
                    pred_terminal = rollout.terminals,
                    final_state = rollout.states[:, -1],
                    final_goal = command,
                    sim_context = sim_context,
                    actions = rollout.actions,
                    past_actions = seed_batch.action[:, :-1] if seed_len > 1 else None,
                    baseline_value = baseline_value,
                    risk_aversion = risk_aversion
                )
                step_optimizer(actor_opt, actor_loss, policy_params, 1.0, 0.1)
                actor_sched.step()
                ema.update()

                imag_goals = repeat(command, 'b d -> b t d', t = rollout.states.shape[1]) if exists(command) else None
                critic_horizon = fit_horizon(buffer, 24, where = same_episode(24))

                for step_idx in range(4):
                    if step_idx % 2 == 0:
                        critic_loss = supermimic.critic_loss(
                            rollout.states, rollout.rewards, pred_terminal = rollout.terminals,
                            goals = imag_goals, sim_context = sim_context, lam = 0.95
                        )
                    else:
                        real_batch = buffer.sample(
                            policy_batch_size, horizon = critic_horizon, where = same_episode(critic_horizon),
                            mixture = recent_mixture, to_named_tuple = critic_fields, device = device
                        )
                        real_ctx = real_batch.sim_context[:, -1] if adapt else None
                        real_cond = real_batch.condition if adapt else None
                        real_goals = torch.cat((real_cond, real_cond[:, -1:]), dim = 1) if exists(real_cond) else None
                        with torch.no_grad():
                            rewards = reward_fn(
                                real_batch.next_state, real_cond, actions = real_batch.action, sim_context = real_ctx
                            )
                        critic_loss = supermimic.critic_loss(
                            torch.cat((real_batch.state, real_batch.next_state[:, -1:]), dim = 1),
                            rewards, pred_terminal = real_batch.terminal,
                            goals = real_goals, sim_context = real_ctx, lam = 0.95
                        )

                    step_optimizer(critic_opt, critic_loss, critic.parameters(), 1.0)
                    supermimic.update_ema()

            if iteration % eval_every == 0 or iteration == num_iterations:
                log_eval(iteration)

        if ckpt_path.exists():
            load_policy_ckpt(ckpt_path)

    video_path = out_path / ('locoformer_microduck_adapt.mp4' if adapt else 'locoformer_microduck_gait.mp4')
    final_8s = evaluate_microduck(
        mj_model, model, obs_norm, reward_fn, device,
        horizon = 400, dim_command = dim_command, render_path = video_path if save_video else None
    )[0]
    final_16s = evaluate_microduck(
        mj_model, model, obs_norm, reward_fn, device, num_episodes = 4, horizon = 800, dim_command = dim_command
    )[0]

    total_s = round(time.perf_counter() - start_time, 1)
    print(
        f'[FINAL] 8s: x={final_8s["ev_x"]:+.2f}m ret={final_8s["ev_return"]:+.1f}'
        f' surv={final_8s["ev_survival"]*100:.0f}% steps={final_8s["ev_steps"]:.1f}'
        f' (L{final_8s["ev_left_steps"]:.1f}/R{final_8s["ev_right_steps"]:.1f}) clr={final_8s["ev_clear_mm"]:.1f}mm'
        f' | 16s: x={final_16s["ev_x"]:+.2f}m surv={final_16s["ev_survival"]*100:.0f}% | {total_s}s',
        flush = True
    )

    out = dict(seed = seed, total_s = total_s, history = history, final = final_8s, final_16s = final_16s)
    if adapt:
        out['adaptation'] = evaluate_adaptation(mj_model, model, obs_norm, reward_fn, device)

    (out_path / 'metrics.json').write_text(json.dumps(out, indent = 2))
    return out

if __name__ == '__main__':
    fire.Fire(train)
