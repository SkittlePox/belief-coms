"""Tests for ``agents.literal_e2e``."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import wandb

from agents.literal_e2e import LiteralE2ECommunicationModelConfig, LiteralListenerConfig, LiteralSpeakerConfig
from rl.optimizer import OptimizerConfig
from rl.ppo_update import PPOConfig, PolicyEval, batched_train_states, execute_agents, update_population
from signification.pairing import FixedPairingConfig
from signification.schedule import ScheduleConfig
from training.config import ExperimentConfig
from training.train import make_train

UTTERANCE_DIM = 12
BELIEF_DIM = 7
NUM_AGENTS = 4
NUM_STEPS = 4


@pytest.mark.parametrize("batch_shape", [(), (5,), (3, 4)], ids=["unbatched", "1d_batch", "2d_batch"])
def test_literal_listener_shapes_and_concentration_bounds(batch_shape):
    net = LiteralListenerConfig(trunk_dims=(32, 32)).build()
    utt = jnp.full((*batch_shape, UTTERANCE_DIM), 0.5)
    ego = jnp.full((*batch_shape, BELIEF_DIM), 1.0 / BELIEF_DIM)
    spk = jnp.full((*batch_shape, BELIEF_DIM), 1.0 / BELIEF_DIM)

    params = net.init(jax.random.key(0), jnp.zeros(UTTERANCE_DIM), jnp.zeros(BELIEF_DIM), jnp.zeros(BELIEF_DIM))
    ego_pi, speaker_pi, value = net.apply(params, utt, ego, spk)

    assert value.shape == batch_shape
    for pi in (ego_pi, speaker_pi):
        assert pi.concentration.shape == (*batch_shape, BELIEF_DIM)
        conc = np.asarray(pi.concentration)
        assert (conc >= 1.0).all() and (conc <= 101.0).all()
        # Negative initial bias keeps initial concentrations low (~4) rather than 51.
        assert conc.mean() < 10.0

        sample, lp = pi.sample_and_log_prob(seed=jax.random.key(1))
        assert sample.shape == (*batch_shape, BELIEF_DIM)
        assert lp.shape == batch_shape
        assert np.isfinite(np.asarray(lp)).all()
        assert (np.asarray(sample) > 0.0).all()
        np.testing.assert_allclose(sample.sum(axis=-1), 1.0, atol=1e-5)


def test_literal_listener_trains_cleanly_with_ppo_update():
    """Batched population PPO step on composite (new_ego, new_speaker) Dirichlet samples."""
    net = LiteralListenerConfig(trunk_dims=(16,)).build()
    tx = OptimizerConfig(learning_rate=1e-2).build()
    init_key, data_key, sample_key, update_key = jax.random.split(jax.random.key(2), 4)

    ts = batched_train_states(
        net,
        tx,
        init_key,
        NUM_AGENTS,
        jnp.zeros((1, UTTERANCE_DIM)),
        jnp.full((1, BELIEF_DIM), 1.0 / BELIEF_DIM),
        jnp.full((1, BELIEF_DIM), 1.0 / BELIEF_DIM),
    )

    uk, ek, sk = jax.random.split(data_key, 3)
    utt = jax.random.uniform(uk, (NUM_STEPS, NUM_AGENTS, UTTERANCE_DIM))
    ego = jax.random.dirichlet(ek, jnp.ones(BELIEF_DIM), shape=(NUM_STEPS, NUM_AGENTS))
    spk = jax.random.dirichlet(sk, jnp.ones(BELIEF_DIM), shape=(NUM_STEPS, NUM_AGENTS))

    def step_sample(agent_params, u, eb, sb, k):
        ek_i, sk_i = jax.random.split(k)
        ego_pi, spk_pi, v = net.apply(agent_params, u, eb, sb)
        new_ego, lp_e = ego_pi.sample_and_log_prob(seed=ek_i)
        new_spk, lp_s = spk_pi.sample_and_log_prob(seed=sk_i)
        return (new_ego, new_spk), lp_e + lp_s, v

    actions, old_lp, old_v = jax.vmap(step_sample, in_axes=(0, 1, 1, 1, 0), out_axes=1)(
        ts.params, utt, ego, spk, jax.random.split(sample_key, NUM_AGENTS)
    )

    decision_mask = jnp.ones((NUM_STEPS, NUM_AGENTS), dtype=bool).at[:, -1].set(False)
    advantages = jax.random.normal(jax.random.key(3), (NUM_STEPS, NUM_AGENTS)) * decision_mask
    targets = old_v + advantages

    def eval_fn(params, net_inputs, stored_actions):
        u, eb, sb = net_inputs
        new_ego, new_spk = stored_actions
        ego_pi, spk_pi, values = net.apply(params, u, eb, sb)
        log_probs = ego_pi.log_prob(new_ego) + spk_pi.log_prob(new_spk)
        entropy = ego_pi.entropy() + spk_pi.entropy()
        return PolicyEval(log_probs=log_probs, values=values, entropy=entropy)

    updated, metrics = update_population(
        update_key,
        ts,
        (utt, ego, spk),
        actions,
        old_lp,
        old_v,
        advantages,
        targets,
        decision_mask,
        PPOConfig(update_epochs=1, num_minibatches=1),
        eval_fn=eval_fn,
    )
    for name, val in metrics.items():
        assert np.isfinite(val), name
    np.testing.assert_allclose(metrics["approx_kl"], 0.0, atol=1e-5)
    np.testing.assert_allclose(metrics["clip_frac"], 0.0, atol=1e-6)
    # Inactive agent's params stayed untouched; active agents moved.
    for a, b in zip(jax.tree.leaves(ts.params), jax.tree.leaves(updated.params)):
        assert not np.allclose(a[0], b[0])
        np.testing.assert_array_equal(a[-1], b[-1])


@pytest.mark.parametrize("batch_shape", [(), (5,), (3, 4)], ids=["unbatched", "1d_batch", "2d_batch"])
def test_literal_speaker_shapes_and_bounds(batch_shape):
    net = LiteralSpeakerConfig(trunk_dims=(32, 32)).build(utterance_dim=UTTERANCE_DIM)
    b = jnp.full((*batch_shape, BELIEF_DIM), 1.0 / BELIEF_DIM)

    dummy = jnp.zeros(BELIEF_DIM)
    params = net.init(jax.random.key(0), dummy, dummy, dummy)
    pi, value = net.apply(params, b, b, b)

    assert value.shape == batch_shape
    assert pi.loc.shape == (*batch_shape, UTTERANCE_DIM)
    assert pi.scale_diag.shape == (*batch_shape, UTTERANCE_DIM)
    assert ((np.asarray(pi.loc) > 0.0) & (np.asarray(pi.loc) < 1.0)).all()
    assert (np.asarray(pi.scale_diag) >= 1e-5).all()

    sample, lp = pi.sample_and_log_prob(seed=jax.random.key(1))
    assert sample.shape == (*batch_shape, UTTERANCE_DIM)
    assert lp.shape == batch_shape
    assert np.isfinite(np.asarray(lp)).all()


def test_literal_speaker_executes_and_trains_with_default_ppo():
    """LiteralSpeakerAgent works out of the box with execute_agents and default_eval_fn PPO."""
    net = LiteralSpeakerConfig(trunk_dims=(16,)).build(utterance_dim=UTTERANCE_DIM)
    tx = OptimizerConfig(learning_rate=1e-2).build()
    init_key, data_key, act_key, update_key = jax.random.split(jax.random.key(10), 4)

    dummy = jnp.full((1, BELIEF_DIM), 1.0 / BELIEF_DIM)
    ts = batched_train_states(net, tx, init_key, NUM_AGENTS, dummy, dummy, dummy)

    k1, k2, k3 = jax.random.split(data_key, 3)
    ego = jax.random.dirichlet(k1, jnp.ones(BELIEF_DIM), shape=(NUM_STEPS, NUM_AGENTS))
    partner = jax.random.dirichlet(k2, jnp.ones(BELIEF_DIM), shape=(NUM_STEPS, NUM_AGENTS))
    second = jax.random.dirichlet(k3, jnp.ones(BELIEF_DIM), shape=(NUM_STEPS, NUM_AGENTS))

    step_keys = jax.random.split(act_key, NUM_STEPS)
    actions, old_lp, old_v = jax.vmap(lambda k, e, p, s: execute_agents(k, ts, e, p, s))(
        step_keys, ego, partner, second
    )
    assert actions.shape == (NUM_STEPS, NUM_AGENTS, UTTERANCE_DIM)
    assert old_lp.shape == old_v.shape == (NUM_STEPS, NUM_AGENTS)

    decision_mask = jnp.ones((NUM_STEPS, NUM_AGENTS), dtype=bool).at[:, -1].set(False)
    advantages = jax.random.normal(jax.random.key(11), (NUM_STEPS, NUM_AGENTS)) * decision_mask
    targets = old_v + advantages

    updated, metrics = update_population(
        update_key,
        ts,
        (ego, partner, second),
        actions,
        old_lp,
        old_v,
        advantages,
        targets,
        decision_mask,
        PPOConfig(update_epochs=1, num_minibatches=1),
    )
    for name, val in metrics.items():
        assert np.isfinite(val), name
    np.testing.assert_allclose(metrics["approx_kl"], 0.0, atol=1e-5)
    np.testing.assert_allclose(metrics["clip_frac"], 0.0, atol=1e-6)
    for a, b in zip(jax.tree.leaves(ts.params), jax.tree.leaves(updated.params)):
        assert not np.allclose(a[0], b[0])
        np.testing.assert_array_equal(a[-1], b[-1])


def test_literal_e2e_jitted_train_updates_both_populations_and_logs_metrics(monkeypatch):
    """End-to-end jitted training run with LiteralE2ECommunicationModel updates active
    speaker and listener weights and streams all env/*, speaker/*, listener/*, and rl/*
    metrics to wandb.log with zero changes to wandb_log.py."""
    logged = []
    monkeypatch.setattr(wandb, "run", types.SimpleNamespace(summary={}))
    monkeypatch.setattr(wandb, "log", lambda payload, step=None: logged.append((step, dict(payload))))

    model_cfg = LiteralE2ECommunicationModelConfig(
        speaker=LiteralSpeakerConfig(trunk_dims=(16,)),
        listener=LiteralListenerConfig(trunk_dims=(16,)),
        speaker_ppo=PPOConfig(update_epochs=2, num_minibatches=2),
        listener_ppo=PPOConfig(update_epochs=2, num_minibatches=2),
    )
    cfg = ExperimentConfig(
        jax_seed=3,
        num_iterations=2,
        rollout_length=8,
        pairing=FixedPairingConfig(num_agents=4, acts_per_episode=1),
        schedule=ScheduleConfig(scheme="b_to_a"),
        model=model_cfg,
    )

    # Initial params before training (for verifying parameter updates on active roles):
    from training.train import build_env

    env = build_env(cfg)
    init_state = model_cfg.build(env).init(jax.random.split(jax.random.key(3), 3)[0])

    result = jax.block_until_ready(jax.jit(make_train(cfg))(jax.random.key(3)))
    final_state = result["model_state"]

    assert [step for step, _ in logged] == [0, 1]
    expected_keys = {
        "env/episode_return",
        "env/reward_per_act",
        "env/completed_episodes",
        "env/num_acts",
        "speaker/total_loss",
        "speaker/actor_loss",
        "speaker/value_loss",
        "speaker/entropy",
        "speaker/approx_kl",
        "speaker/clip_frac",
        "speaker/utterance_std",
        "listener/total_loss",
        "listener/actor_loss",
        "listener/value_loss",
        "listener/entropy",
        "listener/approx_kl",
        "listener/clip_frac",
        "listener/ego_conc_mean",
        "listener/speaker_conc_mean",
        "rl/speaker_decision_frac",
        "rl/listener_decision_frac",
    }
    for _, payload in logged:
        assert set(payload) == expected_keys
        for k, v in payload.items():
            assert np.isfinite(v), k

    # Under fixed pairing + b_to_a, roles [1, 3] speak and roles [0, 2] listen:
    spk_before, spk_after = jax.tree.leaves(init_state.speaker.params), jax.tree.leaves(final_state.speaker.params)
    lst_before, lst_after = jax.tree.leaves(init_state.listener.params), jax.tree.leaves(final_state.listener.params)
    assert any(not np.allclose(a[1], b[1]) for a, b in zip(spk_before, spk_after))
    assert any(not np.allclose(a[0], b[0]) for a, b in zip(lst_before, lst_after))
    for a, b in zip(spk_before, spk_after):
        np.testing.assert_array_equal(a[0], b[0])  # role 0 never spoke under b_to_a
    for a, b in zip(lst_before, lst_after):
        np.testing.assert_array_equal(a[1], b[1])  # role 1 never listened under b_to_a
