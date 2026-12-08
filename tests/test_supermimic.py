from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from memmap_replay_buffer import ReplayBuffer
from supermimic_pytorch import SuperMimic, WorldModel

from locoformer import Locoformer, LocoformerActor, SuperMimicTrainer

param = pytest.mark.parametrize

def make_continuous_locoformer(
    dim_state = 6,
    dim_action = 2,
    dim = 32,
    gru_layers = False,
    embed_past_action = False,
    actor_depth = 0
):
    return Locoformer(
        embedder = dict(dim = dim, dim_state = dim_state),
        unembedder = dict(
            dim = dim,
            num_continuous = dim_action,
            continuous_dist_type = 'beta',
            selectors = [list(range(dim_action))]
        ),
        transformer = dict(
            dim = dim,
            dim_head = 16,
            heads = 2,
            depth = 2,
            window_size = 8,
            gru_layers = gru_layers
        ),
        actor_depth = actor_depth,
        embed_past_action = embed_past_action,
        policy_network = nn.Sequential(nn.Linear(dim, dim), nn.SiLU()),
        value_network = nn.Sequential(nn.Linear(dim, dim), nn.SiLU()),
        dim_value_input = dim,
        reward_range = (-100., 100.),
        calc_gae_kwargs = dict(use_accelerated = False)
    )

def populate_buffer(
    trainer: SuperMimicTrainer, num_envs = 4, num_steps = 40, dim_state = 6, dim_action = 2, discrete = False
):
    rng = np.random.default_rng(0)
    states = rng.normal(0., 0.5, size = (num_envs, dim_state)).astype(np.float32)

    for step in range(num_steps):
        delta = np.zeros_like(states)
        if discrete:
            actions = rng.integers(0, dim_action, size = (num_envs, 1))
            one_hot = np.eye(dim_action, dtype = np.float32)[actions[:, 0]]
            width = min(dim_state, dim_action)
            delta[:, :width] = 0.1 * one_hot[:, :width]
        else:
            actions = rng.uniform(-1., 1., size = (num_envs, dim_action)).astype(np.float32)
            delta[:, :dim_action] = 0.2 * actions

        next_states = 0.9 * states + delta
        rewards = -np.mean(next_states ** 2, axis = -1).astype(np.float32)
        terminals = np.array([(step + 1) % 20 == 0] * num_envs, dtype = np.float32)
        dones = terminals > 0.5

        trainer.store_step(states, actions, next_states, rewards = rewards, terminals = terminals, dones = dones)
        reset_states = rng.normal(0., 0.5, size = (num_envs, dim_state)).astype(np.float32)
        states = np.where(dones[:, None], reset_states, next_states)

def make_mock_env_and_replay(tmp_path: Path, dim_state: int, dim_action: int, episode_len: int):
    class MockContinuousEnv:
        def __init__(self):
            self.step_count = 0
            self.state = np.zeros(dim_state, dtype = np.float32)

        def reset(self):
            self.step_count = 0
            self.state = np.random.normal(0., 0.3, size = (dim_state,)).astype(np.float32)
            return self.state.copy(), {}

        def step(self, action):
            self.step_count += 1
            act = np.asarray(action, dtype = np.float32).reshape(dim_action)
            self.state = (0.9 * self.state + np.pad(0.2 * act, (0, dim_state - dim_action))).astype(np.float32)
            return self.state.copy(), float(-np.sum(self.state ** 2)), self.step_count >= episode_len, False, {}

    replay = ReplayBuffer(
        str(tmp_path / 'replay_sm'),
        max_episodes = 16,
        max_timesteps = episode_len + 4,
        fields = dict(
            state = ('float', dim_state),
            action = ('float', dim_action),
            action_log_prob = ('float', dim_action),
            reward = 'float',
            value = 'float',
            done = 'bool',
            cond_mask = 'bool'
        ),
        meta_fields = dict(cum_rewards = 'float'),
        circular = True,
        overwrite = True
    )
    return MockContinuousEnv(), replay

# supermimic world-model policy extraction
#   - LocoformerActor + SuperMimic for direct composition
#   - SuperMimicTrainer(locoformer) for managed world-model / critic / bptt loop

def test_direct_supermimic_pytorch_composition():
    torch.manual_seed(0)

    model = make_continuous_locoformer(dim_state = 6, dim_action = 2, dim = 32)
    actor = LocoformerActor(model, state_id_kwarg = dict(state_id = 0), action_select_kwargs = dict(selector_index = 0))
    world_model = WorldModel(
        dim_state = 6,
        dim_action = 2,
        dim_sim_context = 0,
        dim_hiddens = (64,),
        pred_reward = True,
        pred_terminal = True
    )

    supermimic = SuperMimic(actor = actor, world_model = world_model, structured_actor = True)
    rollout = supermimic(torch.randn(4, 6), num_rollout_timesteps = 5)
    loss = supermimic.actor_loss(rollout.rewards, pred_terminal = rollout.terminals)
    loss.backward()

    assert model.policy_network[0].weight.grad is not None

def test_simple_trainer_usage():
    torch.manual_seed(0)

    model = Locoformer(
        embedder = dict(dim = 32, dim_state = 4),
        unembedder = dict(dim = 32, num_continuous = 2, selectors = [[0, 1]]),
        transformer = dict(dim = 32, depth = 1, heads = 2, dim_head = 16, window_size = 8)
    )
    trainer = SuperMimicTrainer(model, num_envs = 4)

    state = torch.randn(4, 4)
    for _ in range(20):
        action = torch.rand(4, 2) * 2. - 1.
        next_state = 0.9 * state + torch.cat((0.2 * action, torch.zeros(4, 2)), dim = -1)
        trainer.store_step(state, action, next_state, rewards = -next_state.square().mean(dim = -1))
        state = next_state

    metrics = trainer.update(wm_updates = 2, critic_updates = 2, policy_updates = 2, batch_size = 16)
    assert all(np.isfinite(val) for val in metrics)

@param('action_mode', ('rsample', 'mean'))
@param('gru_layers', (False, True))
@param('embed_past_action', (False, True))
@param('actor_depth', (0, 1))
def test_continuous_wm_and_bptt_gradient_flow(action_mode, gru_layers, embed_past_action, actor_depth):
    torch.manual_seed(0)

    model = make_continuous_locoformer(
        gru_layers = gru_layers,
        embed_past_action = embed_past_action,
        actor_depth = actor_depth
    )
    trainer = SuperMimicTrainer(
        model,
        world_model_kwargs = dict(dim_hiddens = (64, 64)),
        critic_kwargs = dict(dim_hiddens = (64, 64)),
        state_id_kwarg = dict(state_id = 0),
        action_select_kwargs = dict(selector_index = 0),
        wm_horizon = 4,
        imagination_horizon = 6,
        prefix_len = 3,
        action_mode = action_mode,
        num_envs = 4,
        batch_size = 16
    )

    populate_buffer(trainer, num_envs = 4, num_steps = 30)

    wm_before = next(trainer.world_model.parameters()).detach().clone()
    wm_loss = trainer.fit_world_model(num_updates = 4, batch_size = 16)
    assert np.isfinite(wm_loss)
    assert not torch.allclose(wm_before, next(trainer.world_model.parameters()))

    wm_frozen = next(trainer.world_model.parameters()).detach().clone()
    embed_before = model.embedder.state_to_token[0].layers[0].weight.detach().clone()
    attn_before = model.transformer.layers[0][3].fn.to_q.weight.detach().clone()
    policy_before = model.policy_network[0].weight.detach().clone()
    unembed_before = next(model.unembedder.parameters()).detach().clone()

    metrics = trainer.update(wm_updates = 0, critic_updates = 2, policy_updates = 2, batch_size = 16)
    assert np.isfinite(metrics.actor_loss)
    assert np.isfinite(metrics.critic_loss)
    assert np.isfinite(metrics.imagined_return)

    assert torch.allclose(wm_frozen, next(trainer.world_model.parameters()))
    assert not torch.allclose(embed_before, model.embedder.state_to_token[0].layers[0].weight)
    assert not torch.allclose(attn_before, model.transformer.layers[0][3].fn.to_q.weight)
    assert not torch.allclose(policy_before, model.policy_network[0].weight)
    assert not torch.allclose(unembed_before, next(model.unembedder.parameters()))
    assert trainer.rollout_model is trainer.ema.ema_model

def test_discrete_supermimic_extraction():
    torch.manual_seed(1)

    model = Locoformer(
        embedder = dict(dim = 32, dim_state = 4),
        unembedder = dict(dim = 32, num_discrete = 3),
        transformer = dict(dim = 32, dim_head = 16, heads = 2, depth = 1, window_size = 8),
        policy_network = nn.Sequential(nn.Linear(32, 32), nn.SiLU()),
        value_network = nn.Identity(),
        dim_value_input = 32,
        reward_range = (-10., 10.)
    )
    trainer = SuperMimicTrainer(
        model,
        world_model_kwargs = dict(dim_hiddens = (64, 64)),
        critic_kwargs = dict(dim_hiddens = (64,)),
        supermimic_kwargs = dict(discrete_action_temperature = 1.0),
        wm_horizon = 4,
        imagination_horizon = 5,
        prefix_len = 2,
        num_envs = 4,
        batch_size = 16
    )

    assert trainer.world_model.has_discrete_actions
    assert trainer.world_model.num_discrete_actions == (3,)

    populate_buffer(trainer, num_envs = 4, num_steps = 30, dim_state = 4, dim_action = 3, discrete = True)

    policy_before = model.policy_network[0].weight.detach().clone()
    metrics = trainer.update(wm_updates = 3, critic_updates = 2, policy_updates = 2, batch_size = 16)
    assert np.isfinite(metrics.wm_loss) and np.isfinite(metrics.actor_loss) and np.isfinite(metrics.critic_loss)
    assert not torch.allclose(policy_before, model.policy_network[0].weight)

def test_multi_embodiment_selectors():
    torch.manual_seed(2)

    model = Locoformer(
        embedder = dict(dim = 32, dim_state = [4, 3]),
        unembedder = dict(
            dim = 32,
            num_discrete = 2,
            num_continuous = 1,
            continuous_dist_type = 'beta',
            selectors = [[[0, 1]], [0]]
        ),
        transformer = dict(dim = 32, dim_head = 16, heads = 2, depth = 1, window_size = 8),
        policy_network = nn.Identity(),
        value_network = nn.Identity(),
        dim_value_input = 32,
        reward_range = (-100., 100.)
    )

    common = dict(
        world_model_kwargs = dict(dim_hiddens = (64,)),
        critic_kwargs = dict(dim_hiddens = (64,)),
        wm_horizon = 3,
        imagination_horizon = 4,
        num_envs = 2,
        batch_size = 8
    )
    trainer_cart = SuperMimicTrainer(
        model,
        state_id_kwarg = dict(state_id = 0),
        action_select_kwargs = dict(selector_index = 0),
        **common
    )
    trainer_pend = SuperMimicTrainer(
        model,
        state_id_kwarg = dict(state_id = 1),
        action_select_kwargs = dict(selector_index = 1),
        **common
    )

    assert trainer_cart.dim_state == 4 and trainer_cart.world_model.has_discrete_actions
    assert trainer_pend.dim_state == 3 and not trainer_pend.world_model.has_discrete_actions
    assert trainer_pend.dim_action == 1

    populate_buffer(trainer_cart, num_envs = 2, num_steps = 20, dim_state = 4, dim_action = 2, discrete = True)
    populate_buffer(trainer_pend, num_envs = 2, num_steps = 20, dim_state = 3, dim_action = 1, discrete = False)

    metrics_cart = trainer_cart.update(wm_updates = 2, critic_updates = 2, policy_updates = 2, batch_size = 8)
    metrics_pend = trainer_pend.update(wm_updates = 2, critic_updates = 2, policy_updates = 2, batch_size = 8)
    assert np.isfinite(metrics_cart.actor_loss) and np.isfinite(metrics_pend.actor_loss)

def test_analytical_reward_fn_converges_fast():
    torch.manual_seed(7)

    target = torch.tensor([0.8, -0.6, 0.0, 0.0])
    reward_fn = lambda next_states, ref = None, **kw: -(next_states - target.to(next_states)).square().mean(dim = -1)

    model = make_continuous_locoformer(dim_state = 4, dim_action = 2)
    trainer = SuperMimicTrainer(
        model,
        world_model_kwargs = dict(dim_hiddens = (64, 64), pred_reward = False, pred_terminal = False),
        supermimic_kwargs = dict(reward_fn = reward_fn, observation_noise_scale = None),
        state_id_kwarg = dict(state_id = 0),
        action_select_kwargs = dict(selector_index = 0),
        use_critic = False,
        wm_horizon = 4,
        imagination_horizon = 6,
        actor_lr = 3e-3,
        wm_lr = 3e-3,
        num_envs = 8,
        batch_size = 64
    )

    def step_dynamics(state, action):
        delta = np.zeros_like(state)
        delta[:, :2] = 0.35 * action
        return 0.85 * state + delta

    rng = np.random.default_rng(7)
    state = rng.uniform(-1., 1., size = (8, 4)).astype(np.float32)

    for step in range(40):
        action = rng.uniform(-1., 1., size = (8, 2)).astype(np.float32)
        next_state = step_dynamics(state, action)
        done = np.full(8, (step + 1) % 10 == 0, dtype = bool)
        trainer.store_step(state, action, next_state, dones = done)
        state = np.where(done[:, None], rng.uniform(-1., 1., size = (8, 4)).astype(np.float32), next_state)

    @torch.no_grad()
    def eval_return():
        model.eval()
        cur = torch.zeros(16, 4)
        forward = model.get_stateful_forward(has_batch_dim = True, has_time_dim = False, inference_mode = True)
        total = 0.0
        for _ in range(10):
            logits = forward(
                trainer.normalize_obs(cur),
                state_embed_kwargs = dict(state_type = 'raw'),
                action_select_kwargs = dict(selector_index = 0)
            )
            action = model.unembedder.continuous_dist.mean(logits).cpu().numpy()
            cur = torch.from_numpy(step_dynamics(cur.numpy(), action)).float()
            total += float(reward_fn(cur).mean().item())
        model.train()
        return total

    init_ret = eval_return()
    trainer.fit_world_model(num_updates = 60, batch_size = 64)
    trainer.extract_policy(num_updates = 40, batch_size = 64)
    final_ret = eval_return()

    msg = f'expected substantial improvement, got init={init_ret:.3f}, final={final_ret:.3f}'
    assert final_ret > init_ret + 0.5, msg

def test_ensemble_shared_normalizer_replay_and_ar_rollout(tmp_path: Path):
    torch.manual_seed(13)

    model = make_continuous_locoformer(dim_state = 6, dim_action = 2)
    trainer = SuperMimicTrainer(
        model,
        num_ensemble = 2,
        world_model_kwargs = dict(dim_hiddens = (64, 64)),
        critic_kwargs = dict(dim_hiddens = (64,)),
        state_id_kwarg = dict(state_id = 0),
        action_select_kwargs = dict(selector_index = 0),
        wm_horizon = 4,
        imagination_horizon = 6,
        num_envs = 2,
        batch_size = 16
    )

    assert trainer.actor.action_mode == 'mean'
    assert trainer.max_grad_value == pytest.approx(0.1)
    assert trainer.world_model.members[0].jacobian_reg_weight == pytest.approx(0.01)

    norm = trainer.world_model.members[0].state_normalizer
    assert trainer.world_model.members[1].state_normalizer is norm
    assert trainer.critic.state_normalizer is norm
    assert trainer.supermimic.obs_normalizer is norm

    env, replay = make_mock_env_and_replay(tmp_path, dim_state = 6, dim_action = 2, episode_len = 8)
    gather_kwargs = dict(
        state_embed_kwargs = dict(state_type = 'raw'),
        action_select_kwargs = dict(selector_index = 0),
        state_id_kwarg = dict(state_id = 0)
    )

    for _ in range(3):
        trainer.rollout_model.gather_experience_from_env_(
            env, replay, num_envs = 1, max_timesteps = 10, **gather_kwargs, **trainer.rollout_kwargs()
        )

    actor_loss, critic_loss = trainer.learn(
        replay, wm_updates = 2, critic_updates = 2, policy_updates = 2, batch_size = 16
    )
    assert torch.isfinite(actor_loss) and torch.isfinite(critic_loss)
    assert trainer.total_real_steps == 3 * 8
    assert trainer.ingest_replay(replay) == 0
    assert norm.count.item() >= norm.min_count

    # ema rollout + normalized obs + ar(1) action sampling
    assert trainer.rollout_model is trainer.ema.ema_model
    trainer.rollout_model.gather_experience_from_env_(
        env, replay, num_envs = 1, max_timesteps = 10, **gather_kwargs, **trainer.rollout_kwargs()
    )
