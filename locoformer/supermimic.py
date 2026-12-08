from __future__ import annotations

import math
from collections import namedtuple

import numpy as np
import torch
from torch import Tensor, cat, is_tensor
from torch.nn import Linear, Module, SiLU
from torch.nn.utils import clip_grad_norm_, clip_grad_value_
from torch.optim import AdamW

from einops import rearrange
from ema_pytorch import EMA
from memmap_replay_buffer import StreamReplayBuffer
from torch_einops_utils import frozen

from discrete_continuous_embed_readout import Readout

from supermimic_pytorch import (
    Critic,
    HistoryWindow,
    StructuredActor,
    SuperMimic,
    WelfordNormalizer,
    WorldModel,
    WorldModelEnsemble,
    WorldModelTrainer,
)

SuperMimicMetrics = namedtuple(
    'SuperMimicMetrics',
    ('wm_loss', 'actor_loss', 'critic_loss', 'imagined_return', 'reward_scale')
)

MAX_GRAD_NORM = 1.
RECENT_WINDOW = 30_000

# helpers

def exists(v):
    return v is not None

def default(v, d):
    if exists(v):
        return v
    return d() if callable(d) else d

def to_numpy(x, dtype):
    arr = x.detach().cpu().numpy() if is_tensor(x) else np.asarray(x)
    return np.atleast_1d(arr).astype(dtype)

def last_step(x: Tensor) -> Tensor:
    return x[:, -1:] if x.ndim == 3 else rearrange(x, 'b d -> b 1 d')

def continuous_mean(unembedder: Readout, logits: Tensor, action_select_kwargs: dict) -> Tensor:
    dist = unembedder.continuous_dist
    mean = dist.mean(logits) if hasattr(dist, 'mean') else logits[..., 0]
    selector = unembedder.get_selector(action_select_kwargs.get('selector_index'))
    return mean.tanh() if selector.continuous_squashed else mean

def step_optimizer(optimizer, loss: Tensor, params, max_grad_norm = MAX_GRAD_NORM, max_grad_value = None):
    optimizer.zero_grad(set_to_none = True)
    loss.backward()
    clip_grad_norm_(params, max_grad_norm)

    if exists(max_grad_value):
        clip_grad_value_(params, max_grad_value)

    optimizer.step()

def build_ema(locoformer, beta: float):
    saved = (locoformer.rollout_env, locoformer.rollout_stateful_forward)
    locoformer.rollout_env = None
    locoformer.rollout_stateful_forward = None
    try:
        return EMA(locoformer, beta = beta, include_online_model = False, update_after_step = 0, update_every = 1)
    finally:
        locoformer.rollout_env, locoformer.rollout_stateful_forward = saved

def infer_dims(locoformer, state_id_kwarg: dict, action_select_kwargs: dict):
    embedder = locoformer.embedder
    unembedder = locoformer.unembedder

    if hasattr(embedder, 'dim_states'):
        dim_state = int(embedder.dim_states[int(state_id_kwarg.get('state_id', 0))])
    elif isinstance(embedder, Linear):
        dim_state = int(embedder.in_features)
    else:
        raise ValueError('could not infer `dim_state` from embedder')

    if isinstance(unembedder, Readout):
        selector = unembedder.get_selector(action_select_kwargs.get('selector_index'))

        if selector.has_continuous and not selector.has_discrete:
            num_indices = int(selector.continuous_selector.continuous_indices.numel())
            dim_action = num_indices // (2 if selector.continuous_log_var_embed else 1)
            return dim_state, dim_action, ()

        if selector.has_discrete and not selector.has_continuous:
            lens = tuple(int(n) for n in selector.discrete_selector.discrete_set_lens.tolist())
            return dim_state, None, lens

        raise ValueError('mixed discrete + continuous selector is not supported')

    if isinstance(unembedder, Linear):
        return dim_state, int(unembedder.out_features), ()

    raise ValueError('could not infer action dims from unembedder')

def pad_absorbing_terminal(states, next_states, actions, rewards, terminals, is_real, pad_steps: int):
    if pad_steps <= 0:
        return states, next_states, actions, rewards, terminals, is_real

    last_state = np.repeat(next_states[-1:], pad_steps, axis = 0)
    return (
        np.concatenate((states, last_state)),
        np.concatenate((next_states, last_state)),
        np.concatenate((actions, np.zeros((pad_steps, *actions.shape[1:]), dtype = actions.dtype))),
        np.concatenate((rewards, np.zeros(pad_steps, dtype = np.float32))),
        np.concatenate((terminals, np.ones(pad_steps, dtype = np.float32))),
        np.concatenate((is_real, np.zeros(pad_steps, dtype = bool)))
    )

# actor adapter

class LocoformerActor(StructuredActor):
    has_gru = True

    def __init__(
        self,
        locoformer,
        *,
        state_embed_kwargs = None,
        state_id_kwarg = None,
        action_select_kwargs = None,
        action_mode = 'mean'
    ):
        super().__init__()
        assert action_mode in ('rsample', 'mean')

        self.locoformer = locoformer
        self.state_embed_kwargs = dict(default(state_embed_kwargs, dict(state_type = 'raw')))
        self.state_id_kwarg = dict(default(state_id_kwarg, dict()))
        self.action_select_kwargs = dict(default(action_select_kwargs, dict()))
        self.action_mode = action_mode

    def policy_parameters(self):
        loco = self.locoformer
        backbone = (loco.embedder, loco.transformer, loco.past_action_embedder, loco.to_latent_cond)
        params = [p for m in backbone if exists(m) for p in m.parameters()] + list(loco.actor_parameters())
        return list({id(p): p for p in params if p.requires_grad}.values())

    def _discrete_lens(self) -> tuple[int, ...]:
        unembedder = self.locoformer.unembedder
        if not isinstance(unembedder, Readout):
            return ()
        selector = unembedder.get_selector(self.action_select_kwargs.get('selector_index'))
        if not (selector.has_discrete and not selector.has_continuous):
            return ()
        return tuple(int(n) for n in selector.discrete_selector.discrete_set_lens.tolist())

    def _decode_action(self, logits):
        unembedder = self.locoformer.unembedder

        if self._discrete_lens():
            if isinstance(logits, (tuple, list)):
                return tuple(rearrange(logit, 'b 1 c -> b c') for logit in logits)
            return rearrange(logits, 'b 1 c -> b c')

        if not isinstance(unembedder, Readout):
            action = logits
        elif self.action_mode == 'rsample':
            action = unembedder.sample(logits, differentiable = True, **self.action_select_kwargs)
        else:
            action = continuous_mean(unembedder, logits, self.action_select_kwargs)

        if action.ndim == 3 and action.shape[1] == 1:
            return rearrange(action, 'b 1 d -> b d')
        return rearrange(action, 'b -> b 1') if action.ndim == 1 else action

    def forward(
        self,
        obs: Tensor,
        *,
        command = None,
        past_action = None,
        hidden = None,
        return_hidden = False,
        **_
    ):
        loco = self.locoformer
        state_step = last_step(obs)
        cond_step = last_step(command) if exists(command) else None
        past_action_step = None

        if loco.embed_past_action and exists(past_action):
            past_action_step = last_step(past_action)
            disc_lens = self._discrete_lens()
            if disc_lens and past_action_step.is_floating_point():
                if len(disc_lens) > 1:
                    chunks = past_action_step.detach().split(disc_lens, dim = -1)
                    past_action_step = torch.stack([c.argmax(dim = -1) for c in chunks], dim = -1)
                else:
                    past_action_step = past_action_step.detach().argmax(dim = -1, keepdim = True)

        logits, next_cache = loco(
            state_step,
            cache = hidden,
            condition = cond_step,
            past_action = past_action_step,
            state_embed_kwargs = self.state_embed_kwargs,
            action_select_kwargs = self.action_select_kwargs,
            state_id_kwarg = self.state_id_kwarg,
            detach_cache = False,
            return_values = False,
            return_state_pred = False
        )
        action = self._decode_action(logits)
        return (action, next_cache) if return_hidden else action

# trainer

class SuperMimicTrainer(Module):
    def __init__(
        self,
        locoformer,
        *,
        num_ensemble = 1,
        use_critic = True,
        world_model_kwargs = dict(),
        critic_kwargs = dict(),
        supermimic_kwargs = dict(),
        state_embed_kwargs = None,
        state_id_kwarg = None,
        action_select_kwargs = None,
        action_mode = 'mean',
        discount_factor = 0.99,
        gae_lam = 0.95,
        wm_horizon = 16,
        imagination_horizon = 32,
        prefix_len = None,
        ar_noise_std = 0.10,
        ema_decay = 0.97,
        wm_lr = 5e-4,
        actor_lr = 1.5e-4,
        critic_lr = 5e-4,
        num_envs = 16,
        buffer_capacity = 200_000,
        batch_size = 128
    ):
        super().__init__()

        state_id_kwarg = dict(default(state_id_kwarg, dict()))
        action_select_kwargs = dict(default(action_select_kwargs, dict()))
        dim_state, dim_action, num_discrete = infer_dims(locoformer, state_id_kwarg, action_select_kwargs)

        self.dim_state = dim_state
        self.dim_action = dim_action
        self.num_discrete_actions = num_discrete
        self.is_discrete = len(num_discrete) > 0

        self.gae_lam = gae_lam
        self.wm_horizon = wm_horizon
        self.imagination_horizon = imagination_horizon
        self.prefix_len = default(prefix_len, 4 if locoformer.transformer.gru_layers else 0)
        self.ar_noise_std = ar_noise_std
        self.max_grad_value = 0.1
        self.num_envs = num_envs
        self.batch_size = batch_size

        self.reward_fn = supermimic_kwargs.get('reward_fn')
        self.pred_reward = world_model_kwargs.get('pred_reward', not exists(self.reward_fn))
        self.pred_terminal = world_model_kwargs.get(
            'pred_terminal', not exists(supermimic_kwargs.get('termination_fn'))
        )

        # world model (shared normalizer)

        state_norm = world_model_kwargs.get('state_normalizer', True)
        if state_norm is True:
            state_norm = WelfordNormalizer(dim_state)
        self._shared_norm = state_norm if isinstance(state_norm, WelfordNormalizer) else None

        wm_discrete = (num_discrete[0] if len(num_discrete) == 1 else num_discrete) if self.is_discrete else None
        wm_config = {
            **dict(
                dim_state = dim_state, dim_action = dim_action, num_discrete_actions = wm_discrete,
                dim_sim_context = 0, dim_hiddens = (1024, 1024, 1024) if dim_state >= 128 else (512, 512, 512),
                activation = SiLU(), normed_mlp = True, pred_reward = self.pred_reward,
                pred_terminal = self.pred_terminal, rollout_loss_decay = 0.9,
                state_noise_scale = 0.005, jacobian_reg_weight = 0.01
            ),
            **world_model_kwargs,
            'state_normalizer': state_norm
        }

        if num_ensemble > 1:
            unc_kwargs = (
                dict(state_uncertainty_weight = 0., reward_uncertainty_weight = 1.)
                if self.pred_reward else dict()
            )
            self.world_model = WorldModelEnsemble(
                lambda: WorldModel(**wm_config), num_members = num_ensemble, **unc_kwargs
            )
        else:
            self.world_model = WorldModel(**wm_config)

        # actor, critic, supermimic

        self.actor = LocoformerActor(
            locoformer,
            state_embed_kwargs = state_embed_kwargs,
            state_id_kwarg = state_id_kwarg,
            action_select_kwargs = action_select_kwargs,
            action_mode = action_mode
        )

        self.critic = None
        if use_critic:
            self.critic = Critic(**{
                **dict(
                    dim_state = dim_state, dim_goal = 0, dim_sim_context = 0,
                    dim_hiddens = (512, 512) if dim_state >= 32 else (256, 256),
                    activation = SiLU(), normed_mlp = True, state_normalizer = self._shared_norm
                ),
                **critic_kwargs
            })

        action_history = supermimic_kwargs.get('action_history')
        if not exists(action_history) and locoformer.embed_past_action:
            action_history = HistoryWindow(1, self.world_model.dim_action, lag = 1, pad_mode = 'zero')

        sm_config = {
            **dict(
                observation_noise_scale = 0.005, obs_normalizer = self._shared_norm,
                use_ema_critic = use_critic, critic_ema_decay = 0.98,
                use_median_grad_clip = True, risk_aversion = 0.25
            ),
            **supermimic_kwargs,
            'action_history': action_history
        }

        self.supermimic = SuperMimic(
            actor = self.actor, world_model = self.world_model, critic = self.critic,
            structured_actor = True, discount_factor = discount_factor, **sm_config
        )

        # optimizers, ema, buffer

        self.wm_trainer = WorldModelTrainer(self.world_model, lr = wm_lr, max_grad_norm = MAX_GRAD_NORM)
        self.actor_opt = AdamW(self.actor.policy_parameters(), lr = actor_lr, betas = (0.9, 0.95), weight_decay = 1e-5)
        self.critic_opt = AdamW(self.critic.parameters(), lr = critic_lr, weight_decay = 1e-5) if use_critic else None
        self.ema = build_ema(locoformer, ema_decay) if ema_decay > 0. else None

        num_disc = len(num_discrete)
        action_field = ('float', dim_action) if num_disc == 0 else ('long', () if num_disc == 1 else num_disc)

        self.buffer = StreamReplayBuffer(
            num_streams = num_envs,
            capacity = max(64, buffer_capacity // num_envs),
            fields = dict(
                state = ('float', dim_state), action = action_field, next_state = ('float', dim_state),
                reward = 'float', terminal = 'float', is_real = ('bool', (), False)
            ),
            age_mode = 'global'
        )

        self.pad_terminal_steps = max(0, wm_horizon - 1) if self.pred_terminal else 0
        self._ingested_fingerprints = dict()
        self._ingest_cursor = 0
        self.total_real_steps = 0
        self.wm_steps = 0

    @property
    def locoformer(self):
        return self.actor.locoformer

    @property
    def rollout_model(self):
        if exists(self.ema) and self.ema.step.item() > 0:
            return self.ema.ema_model
        return self.locoformer

    @property
    def device(self):
        return next(self.world_model.parameters()).device

    def reward_scale(self) -> float:
        if not self.pred_reward or exists(self.reward_fn) or len(self.buffer) < 64:
            return 1.
        stats = self.buffer.field_stats('reward', filter_fields = dict(is_real = True))
        return float(max(stats.rms, 1e-2)) if stats.count >= 64 else 1.

    def normalize_obs(self, state: Tensor) -> Tensor:
        norm = self.supermimic.obs_normalizer
        if (
            exists(norm)
            and norm._initialized
            and norm.count.item() >= norm.min_count
            and state.shape[-1] == norm.mean.numel()
        ):
            return norm.normalize(state)
        return state

    def rollout_kwargs(self, action_select_kwargs = None) -> dict:
        select_kwargs = default(action_select_kwargs, self.actor.action_select_kwargs)
        kwargs = dict(policy_state_transform = self.normalize_obs)

        use_ar = (
            not self.is_discrete
            and self.actor.action_mode == 'mean'
            and self.ar_noise_std > 0.
            and isinstance(self.locoformer.unembedder, Readout)
        )
        if not use_ar:
            return kwargs

        unembedder = self.locoformer.unembedder
        rho = 0.7
        std = self.ar_noise_std
        noise_scale = math.sqrt(1. - rho ** 2)
        ar_noise = None

        @torch.no_grad()
        def sample_action(action_logits):
            nonlocal ar_noise
            mean = continuous_mean(unembedder, action_logits, select_kwargs)
            ar_noise = torch.zeros_like(mean) if not exists(ar_noise) else ar_noise
            ar_noise = rho * ar_noise + noise_scale * torch.randn_like(ar_noise)
            action = mean + ar_noise * std
            dist = unembedder.continuous_dist
            return dist.clip_sampled(action) if hasattr(dist, 'clip_sampled') else action.clamp(-1. + 1e-5, 1. - 1e-5)

        kwargs['sample_action_fn'] = sample_action
        return kwargs

    def _format_actions(self, actions):
        return actions.reshape(-1) if (self.is_discrete and len(self.num_discrete_actions) == 1) else actions

    def _fit_horizon(self, target: int, **sample_kwargs) -> int:
        for horizon in range(min(target, self.buffer.active_length), 0, -1):
            if exists(self.buffer.sample(1, horizon = horizon, allow_empty = True, **sample_kwargs)):
                return horizon
        return 1

    def _recent_mixture(self):
        return [(0.5, dict(max_age = RECENT_WINDOW)), (0.5, dict())]

    def store_step(self, states, actions, next_states, *, rewards = None, terminals = None, dones = None):
        states = to_numpy(states, np.float32)
        next_states = to_numpy(next_states, np.float32)
        actions = to_numpy(actions, np.int64 if self.is_discrete else np.float32)

        if states.ndim == 1:
            states = states[None]
            next_states = next_states[None]
            actions = actions[None]

        batch = states.shape[0]
        assert batch <= self.num_envs, f'batch {batch} exceeds num_envs {self.num_envs}'
        rewards = to_numpy(rewards, np.float32) if exists(rewards) else np.zeros(batch, dtype = np.float32)
        terminals = to_numpy(terminals, np.float32) if exists(terminals) else np.zeros(batch, dtype = np.float32)
        dones = to_numpy(dones, bool) if exists(dones) else (terminals > 0.5)

        self.buffer.store_steps(
            np.arange(batch),
            end_episodes = dones,
            state = states,
            action = self._format_actions(actions),
            next_state = next_states,
            reward = rewards,
            terminal = terminals,
            is_real = np.ones(batch, dtype = bool)
        )
        self.total_real_steps += batch

    def ingest_replay(self, replay, *, state_field = 'state', deduplicate = True) -> int:
        dataset = replay.dataset()
        fingerprints = self._ingested_fingerprints.setdefault(id(replay), dict())
        action_dtype = np.int64 if self.is_discrete else np.float32
        ingested = 0

        for idx in range(len(dataset)):
            ep = dataset[idx]
            raw_len = int(ep['_lens'].item()) if is_tensor(ep['_lens']) else int(ep['_lens'])
            if raw_len < 2:
                continue

            states_t = ep[state_field][:raw_len]
            actions_t = ep['action'][:raw_len]
            rewards_t = ep['reward'][:raw_len] if 'reward' in ep else None
            dones_t = ep['done'][:raw_len].bool() if 'done' in ep else None
            values_t = ep['value'][:raw_len] if 'value' in ep else None

            done_indices = torch.nonzero(dones_t, as_tuple = False).flatten() if exists(dones_t) else ()
            num_steps = min(int(done_indices[0].item()) if len(done_indices) > 0 else (raw_len - 1), raw_len - 1)
            if num_steps <= 0:
                continue

            if deduplicate:
                fingerprint = (
                    num_steps,
                    float(states_t[0].sum()),
                    float(states_t[num_steps].sum()),
                    float(rewards_t[:num_steps].sum()) if exists(rewards_t) else 0.,
                    float(actions_t[0].float().sum())
                )
                if fingerprints.get(idx) == fingerprint:
                    continue
                fingerprints[idx] = fingerprint

            all_states = to_numpy(states_t, np.float32)
            states = all_states[:num_steps]
            next_states = all_states[1 : num_steps + 1]
            actions = self._format_actions(to_numpy(actions_t[:num_steps], action_dtype))
            rewards = (
                to_numpy(rewards_t[:num_steps], np.float32)
                if exists(rewards_t) else np.zeros(num_steps, dtype = np.float32)
            )
            terminals = np.zeros(num_steps, dtype = np.float32)
            is_real = np.ones(num_steps, dtype = bool)

            final_reward = abs(float(rewards_t[num_steps])) if exists(rewards_t) else 0.
            final_value = abs(float(values_t[num_steps])) if exists(values_t) else 0.

            if exists(dones_t) and dones_t[num_steps] and final_reward < 1e-8 and final_value < 1e-8:
                terminals[-1] = 1.
                states, next_states, actions, rewards, terminals, is_real = pad_absorbing_terminal(
                    states, next_states, actions, rewards, terminals, is_real, self.pad_terminal_steps
                )

            self.buffer.store_episode(
                self._ingest_cursor % self.num_envs,
                state = states, action = actions, next_state = next_states,
                reward = rewards, terminal = terminals, is_real = is_real
            )
            self._ingest_cursor += 1
            self.total_real_steps += num_steps
            ingested += 1

        return ingested

    def fit_world_model(self, num_updates = None, *, batch_size = None, horizon = None) -> float:
        num_updates = default(num_updates, 160 if self.wm_steps == 0 else 48)
        if num_updates <= 0 or len(self.buffer) == 0:
            return 0.

        fields = ('state', 'action', 'next_state')
        if self.pred_reward:
            fields = (*fields, 'reward')
        if self.pred_terminal:
            fields = (*fields, 'terminal')

        loss = self.wm_trainer.fit(
            self.buffer,
            num_updates,
            batch_size = default(batch_size, self.batch_size),
            horizon = self._fit_horizon(default(horizon, self.wm_horizon)),
            fields = fields,
            reward_scale = self.reward_scale() if self.pred_reward else None,
            sample_kwargs = dict(mixture = self._recent_mixture()),
            device = self.device
        )
        self.wm_steps += num_updates
        return loss

    def update_critic(self, num_updates = 24, *, batch_size = None, rollout = None) -> float:
        if not exists(self.critic) or num_updates <= 0 or (len(self.buffer) == 0 and not exists(rollout)):
            return 0.

        batch_size = default(batch_size, self.batch_size)
        reward_scale = self.reward_scale()
        horizon = self._fit_horizon(self.wm_horizon) if len(self.buffer) > 0 else 1
        last_loss = 0.

        for step in range(num_updates):
            if exists(rollout) and (step % 2 == 0 or len(self.buffer) == 0):
                loss = self.supermimic.critic_loss(
                    rollout.states, rollout.rewards, pred_terminal = rollout.terminals, lam = self.gae_lam
                )
            else:
                batch = self.buffer.sample(
                    batch_size, horizon = horizon, mixture = self._recent_mixture(),
                    to_named_tuple = ('state', 'action', 'next_state', 'reward', 'terminal'), device = self.device
                )
                states = cat((batch.state, batch.next_state[:, -1:]), dim = 1)
                if exists(self.reward_fn):
                    with torch.no_grad():
                        rewards = self.reward_fn(batch.next_state, None, actions = batch.action)
                else:
                    rewards = batch.reward / reward_scale

                loss = self.supermimic.critic_loss(states, rewards, pred_terminal = batch.terminal, lam = self.gae_lam)

            step_optimizer(self.critic_opt, loss, self.critic.parameters())
            self.supermimic.update_ema()
            last_loss = float(loss.item())

        return last_loss

    def extract_policy(
        self, num_updates = 10, *, batch_size = None, imagination_horizon = None, critic_updates_per_policy = 2
    ):
        if num_updates <= 0 or len(self.buffer) == 0:
            return 0., 0., 0.

        batch_size = default(batch_size, self.batch_size)
        horizon = default(imagination_horizon, self.imagination_horizon)
        policy_params = self.actor.policy_parameters()
        seed_len = self._fit_horizon(
            self.prefix_len + 1, filter_fields = dict(is_real = True), window_filter_mode = 'all'
        )
        obs_norm = self.supermimic.obs_normalizer

        self.locoformer.train()
        last_actor_loss = 0.
        last_critic_loss = 0.
        last_imagined_return = 0.

        for _ in range(num_updates):
            seed_batch = self.buffer.sample(
                batch_size, horizon = seed_len, filter_fields = dict(is_real = True), window_filter_mode = 'all',
                mixture = self._recent_mixture(), to_named_tuple = ('state', 'action'), device = self.device
            )

            init_state = seed_batch.state[:, -1]
            past_obs = self.supermimic.extract_obs(seed_batch.state[:, :-1]) if seed_len > 1 else None
            past_actions = seed_batch.action[:, :-1] if seed_len > 1 else None
            norm_ready = (
                exists(obs_norm)
                and obs_norm is self._shared_norm
                and obs_norm.count.item() >= obs_norm.min_count
            )

            rollout = self.supermimic(
                init_state,
                past_obs = past_obs,
                past_actions = past_actions,
                warmup_actor_hidden = self.prefix_len > 0 and seed_len > 1,
                num_rollout_timesteps = horizon,
                update_normalizer = False if norm_ready else None
            )

            baseline_value = None
            if self.supermimic.risk_aversion != 0. and exists(self.critic):
                with torch.no_grad(), frozen(self.supermimic.target_critic, eval = True):
                    baseline_value = self.supermimic.target_critic(init_state)

            actor_loss = self.supermimic.actor_loss(
                rollout.rewards,
                pred_terminal = rollout.terminals,
                final_state = rollout.states[:, -1],
                actions = rollout.actions,
                past_actions = past_actions,
                uncertainties = rollout.uncertainties,
                baseline_value = baseline_value
            )

            step_optimizer(self.actor_opt, actor_loss, policy_params, max_grad_value = self.max_grad_value)
            if exists(self.ema):
                self.ema.update()

            last_actor_loss = float(actor_loss.detach().item())
            last_imagined_return = float(rollout.rewards.detach().sum(dim = -1).mean().item()) * self.reward_scale()

            if critic_updates_per_policy > 0 and exists(self.critic):
                last_critic_loss = self.update_critic(
                    critic_updates_per_policy, batch_size = batch_size, rollout = rollout
                )

        return last_actor_loss, last_critic_loss, last_imagined_return

    def update(
        self, *, wm_updates = None, critic_updates = 24, policy_updates = 10,
        batch_size = None, imagination_horizon = None, critic_updates_per_policy = 2
    ) -> SuperMimicMetrics:
        wm_loss = self.fit_world_model(num_updates = wm_updates, batch_size = batch_size)
        critic_loss = self.update_critic(num_updates = critic_updates, batch_size = batch_size)
        actor_loss, imag_critic_loss, imagined_return = self.extract_policy(
            num_updates = policy_updates,
            batch_size = batch_size,
            imagination_horizon = imagination_horizon,
            critic_updates_per_policy = critic_updates_per_policy
        )
        return SuperMimicMetrics(
            wm_loss = wm_loss,
            actor_loss = actor_loss,
            critic_loss = imag_critic_loss if critic_updates_per_policy > 0 else critic_loss,
            imagined_return = imagined_return,
            reward_scale = self.reward_scale()
        )

    def learn(self, replay, *, state_field = 'state', accelerator = None, **kwargs):
        self.ingest_replay(replay, state_field = state_field)
        metrics = self.update(**kwargs)

        if exists(accelerator):
            accelerator.print(
                f'wm: {metrics.wm_loss:.4f} | actor: {metrics.actor_loss:.3f}'
                f' | critic: {metrics.critic_loss:.3f} | imag_ret: {metrics.imagined_return:.2f}'
            )

        device = self.locoformer.device
        return torch.tensor(metrics.actor_loss, device = device), torch.tensor(metrics.critic_loss, device = device)
