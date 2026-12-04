"""Tests for rollout return aggregation and W&B ``jax.debug.callback`` streaming."""

import types

import jax
import jax.numpy as jnp
import numpy as np
import wandb

from agents.communication_model import Trajectory
from agents.static.static_communication_model import StaticCommunicationModelConfig
from signification.pairing import FixedPairingConfig
from signification.schedule import ScheduleConfig
from training.config import ExperimentConfig
from training.rollout import summarize_rollout
from training.train import make_train
from training.wandb_log import summarize_run_metrics


def test_summarize_rollout_carries_returns_across_rollout_boundaries():
    """An episode spanning two rollouts accumulates its exact multi-rollout return when done fires."""
    # Rollout 0: 2 stages, 1 act, no episode boundary yet (reward = [-0.1, -0.1]).
    traj0 = Trajectory(
        stage=jnp.array([0, 1]),
        acting=jnp.array([[True, False], [False, True]]),
        acted=jnp.array([False, True]),
        reward=jnp.array([[0.0, 0.0], [-0.1, -0.1]]),
        done=jnp.array([False, False]),
        record=(),
    )
    carry, m0 = summarize_rollout(traj0, jnp.zeros(2))
    np.testing.assert_allclose(carry, [-0.1, -0.1])
    assert np.isnan(m0["env/episode_return"])
    np.testing.assert_allclose(m0["env/reward_per_act"], -0.1)
    assert float(m0["env/completed_episodes"]) == 0.0
    assert float(m0["env/num_acts"]) == 1.0

    # Rollout 1: episode finishes on step 1 (+1.0 -> ep return +0.9), then next episode starts (-0.1, unfinished).
    traj1 = Trajectory(
        stage=jnp.array([0, 1, 0, 1]),
        acting=jnp.array([[True, False], [False, True], [True, False], [False, True]]),
        acted=jnp.array([False, True, False, True]),
        reward=jnp.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [-0.1, -0.1]]),
        done=jnp.array([False, True, False, False]),
        record=(),
    )
    carry, m1 = summarize_rollout(traj1, carry)
    np.testing.assert_allclose(carry, [-0.1, -0.1])
    np.testing.assert_allclose(m1["env/episode_return"], 0.9, atol=1e-6)
    np.testing.assert_allclose(m1["env/reward_per_act"], 0.45, atol=1e-6)
    assert float(m1["env/completed_episodes"]) == 1.0
    assert float(m1["env/num_acts"]) == 2.0


def test_jitted_train_streams_ordered_metrics_to_wandb_via_debug_callback(monkeypatch):
    """Under jax.jit(make_train(config)), jax.debug.callback invokes wandb.log once per
    iteration in strict scan order, and summarize_run_metrics matches the logged values."""
    logged = []
    monkeypatch.setattr(wandb, "run", types.SimpleNamespace(summary={}))
    monkeypatch.setattr(wandb, "log", lambda payload, step=None: logged.append((step, dict(payload))))

    config = ExperimentConfig(
        jax_seed=7,
        num_iterations=3,
        rollout_length=8,  # 4 acts -> 2 completed episodes per iteration
        pairing=FixedPairingConfig(num_agents=4, acts_per_episode=2),
        schedule=ScheduleConfig(scheme="a_to_b"),
        model=StaticCommunicationModelConfig(),
    )
    result = jax.block_until_ready(jax.jit(make_train(config))(jax.random.key(7)))

    assert [step for step, _ in logged] == [0, 1, 2]
    for i, (_, payload) in enumerate(logged):
        assert set(payload) == {"env/episode_return", "env/reward_per_act", "env/completed_episodes", "env/num_acts"}
        np.testing.assert_allclose(payload["env/episode_return"], float(result["metrics"]["env/episode_return"][i]), atol=1e-6)
        assert payload["env/completed_episodes"] == 2.0
        assert payload["env/num_acts"] == 4.0

    summary = summarize_run_metrics(result["metrics"])
    assert summary["env/completed_episodes"] == 6.0
    assert summary["env/num_acts"] == 12.0
    expected_mean_return = np.mean([p["env/episode_return"] for _, p in logged])
    np.testing.assert_allclose(summary["env/episode_return"], expected_mean_return, atol=1e-6)
