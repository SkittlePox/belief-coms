"""Contract tests for every communication model in ``training.config.ModelConfig``.

Each model is checked against the ``CommunicationModel`` protocol
(agents/communication_model.py) and against the generic training code that uses it.

Run with::

    uv run pytest tests/test_communication_models.py
"""

import typing

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.communication_model import AgentBeliefs, StepActions, Trajectory
from agents.static.static_communication_model import StaticCommunicationModelConfig
from signification.env import BELIEF_STAGE, UTTERANCE_STAGE
from signification.pairing import FixedPairingConfig
from signification.schedule import ScheduleConfig
from training.config import ExperimentConfig, ModelConfig
from training.rollout import collect_rollout
from training.train import build_env, make_train

NUM_AGENTS = 4
ROLLOUT_LENGTH = 8


def _unwrap_model_configs(tp):
    members = typing.get_args(tp) if typing.get_origin(tp) is typing.Union else (tp,)
    return [typing.get_args(m)[0] if typing.get_origin(m) is typing.Annotated else m for m in members]


MODEL_CONFIGS = _unwrap_model_configs(ModelConfig)
MODELS = pytest.mark.parametrize("model_config_cls", MODEL_CONFIGS, ids=[cls.__name__ for cls in MODEL_CONFIGS])


def _config(model_config, scheme="a_to_b"):
    return ExperimentConfig(
        num_iterations=2,
        rollout_length=ROLLOUT_LENGTH,
        pairing=FixedPairingConfig(num_agents=NUM_AGENTS, acts_per_episode=2),
        schedule=ScheduleConfig(scheme=scheme),
        model=model_config,
    )


def _setup(model_config_cls):
    config = _config(model_config_cls())
    env = build_env(config)
    model = config.model.build(env)
    state = model.init(jax.random.key(0))
    env_state, obs = env.reset(jax.random.key(1))
    return env, model, state, env_state, obs


def _assert_on_simplex(rows):
    rows = np.asarray(rows)
    assert np.all(rows >= 0.0)
    np.testing.assert_allclose(rows.sum(-1), 1.0, atol=1e-4)


@MODELS
def test_act_returns_actions_step_accepts(model_config_cls):
    """On each stage, act returns StepActions of the right shapes, and the rows env.step
    reads on that stage are valid beliefs."""
    env, model, state, env_state, obs = _setup(model_config_cls)
    act = jax.jit(model.act)
    num_states = env.belief_dim

    for expected_stage in (UTTERANCE_STAGE, BELIEF_STAGE):
        stage = env_state.dialog.stage
        assert int(stage) == expected_stage
        actions, _ = act(jax.random.key(2), state, obs, stage)
        assert isinstance(actions, StepActions)
        assert isinstance(actions.listener_beliefs, AgentBeliefs)
        assert actions.utterances.shape == (NUM_AGENTS, env.utterance_dim)
        for arr in (actions.speaker_partner_belief, actions.speaker_second_order_belief, *actions.listener_beliefs):
            assert arr.shape == (NUM_AGENTS, num_states)

        acting = np.asarray(env.acting_agents(env_state))
        assert acting.any()
        read = (
            (actions.speaker_partner_belief, actions.speaker_second_order_belief)
            if expected_stage == UTTERANCE_STAGE
            else tuple(actions.listener_beliefs)
        )
        for beliefs in read:
            _assert_on_simplex(np.asarray(beliefs)[acting])

        env_state, obs, *_ = env.step(jax.random.key(3), env_state, actions)


@MODELS
def test_rollout_and_update_run_under_jit(model_config_cls):
    """One rollout and one update compile and run; the update keeps the state's structure
    and shapes and returns scalar metrics."""
    env, model, state, env_state, obs = _setup(model_config_cls)

    @jax.jit
    def iteration(state, env_state, obs):
        env_state, obs, _, trajectory = collect_rollout(model, state, env, env_state, obs, jax.random.key(4), ROLLOUT_LENGTH)
        new_state, metrics = model.update(jax.random.key(5), state, trajectory)
        return new_state, metrics, trajectory

    new_state, metrics, trajectory = iteration(state, env_state, obs)

    assert jax.tree.structure(new_state) == jax.tree.structure(state)
    assert jax.tree.map(jnp.shape, new_state) == jax.tree.map(jnp.shape, state)
    assert isinstance(metrics, dict)
    for name, value in metrics.items():
        assert jnp.shape(value) == (), name

    assert isinstance(trajectory, Trajectory)
    assert trajectory.stage.shape == trajectory.acted.shape == trajectory.done.shape == (ROLLOUT_LENGTH,)
    assert trajectory.acting.shape == trajectory.reward.shape == (ROLLOUT_LENGTH, NUM_AGENTS)
    for leaf in jax.tree.leaves(trajectory.record):
        assert leaf.shape[0] == ROLLOUT_LENGTH
    assert trajectory.done.any(), "the rollout holds a completed episode to train on"


@MODELS
def test_make_train_traces(model_config_cls):
    out = jax.eval_shape(make_train(_config(model_config_cls())), jax.random.key(0))
    for name, value in out["metrics"].items():
        assert value.shape == (2,), name


def test_static_model_communication_moves_nothing():
    """With the static model, a round with no act delivers the fixed utterance to the
    listeners and leaves every belief level exactly as it was."""
    config = _config(StaticCommunicationModelConfig(utterance_value=0.25), scheme="a_to_b_thrice")
    env = build_env(config)
    model = config.model.build(env)
    state = model.init(jax.random.key(0))
    env_state, obs = env.reset(jax.random.key(1))
    before = env_state

    for _ in range(2):
        speakers = np.asarray(env.acting_agents(env_state))
        actions, _ = model.act(jax.random.key(2), state, obs, env_state.dialog.stage)
        env_state, obs, *_ = env.step(jax.random.key(3), env_state, actions)
        if int(env_state.dialog.stage) == BELIEF_STAGE:
            np.testing.assert_array_equal(np.asarray(env_state.has_utterance), speakers)
            np.testing.assert_array_equal(np.asarray(env_state.utterances)[speakers], 0.25)
            np.testing.assert_array_equal(np.asarray(env_state.utterances)[~speakers], 0.0)

    assert int(env_state.counters.act_step) == 0, "no act yet"
    for b_after, b_before in zip(env_state.beliefs, before.beliefs):
        np.testing.assert_array_equal(b_after, b_before)
