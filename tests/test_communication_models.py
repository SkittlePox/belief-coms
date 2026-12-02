"""Contract tests for every communication model in ``training.config.ModelConfig``.

Each model is checked against the ``CommunicationModel`` protocol
(agents/communication_model.py) and against the generic training code that uses it. A model
added to ``ModelConfig`` is picked up here automatically.

Run with::

    uv run pytest tests/test_communication_models.py
"""

import typing

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.communication_model import StepActions, Trajectory
from agents.static.static_communication_model import StaticCommunicationModelConfig
from communication.communication_scheme import CommunicationConfig
from communication.game_role_assignment import FixedPairsAssignmentConfig
from communication.stacked_signification_decpomdp import BELIEF_STAGE, UTTERANCE_STAGE
from training.config import ExperimentConfig, ModelConfig
from training.rollout import collect_rollout
from training.train import build_env, make_train

NUM_AGENTS = 4
ROLLOUT_LENGTH = 8  # divisible by PPOConfig.num_minibatches

# ModelConfig is either a single Annotated[ConfigClass, subcommand] or a Union of them;
# unwrap every registered ConfigClass and test each with its default knobs.
def _unwrap_model_configs(tp):
    members = typing.get_args(tp) if typing.get_origin(tp) is typing.Union else (tp,)
    return [typing.get_args(m)[0] if typing.get_origin(m) is typing.Annotated else m for m in members]


MODEL_CONFIGS = _unwrap_model_configs(ModelConfig)
MODELS = pytest.mark.parametrize("model_config_cls", MODEL_CONFIGS, ids=[cls.__name__ for cls in MODEL_CONFIGS])


def _config(model_config, scheme="a_to_b"):
    """A small experiment: 4 agents in fixed pairs, 2 acts per episode."""
    return ExperimentConfig(
        num_iterations=2,
        rollout_length=ROLLOUT_LENGTH,
        role_assignment=FixedPairsAssignmentConfig(num_agents=NUM_AGENTS, underlying_env_steps_per_episode=2),
        communication=CommunicationConfig(scheme=scheme),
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
def test_act_returns_actions_step_env_accepts(model_config_cls):
    """On each stage, act returns StepActions of the right shapes, and the rows step_env
    reads on that stage are valid beliefs."""
    env, model, state, env_state, obs = _setup(model_config_cls)
    act = jax.jit(model.act)
    num_states = env.belief_dim

    for expected_stage in (UTTERANCE_STAGE, BELIEF_STAGE):
        stage = env_state.dialog.communicative_round_stage
        assert int(stage) == expected_stage
        actions, _ = act(jax.random.key(2), state, obs, stage)
        assert isinstance(actions, StepActions)
        assert actions.utterance_actions.shape == (NUM_AGENTS, env.utterance_action_dim)
        for field in StepActions._fields[1:]:
            assert getattr(actions, field).shape == (NUM_AGENTS, num_states), field

        acting = np.asarray(env.acting_agents(env_state))
        assert acting.any()
        if expected_stage == UTTERANCE_STAGE:
            read = (actions.speaker_other_belief_estimate_actions, actions.speaker_second_order_ego_estimate_actions)
        else:
            read = (
                actions.listener_ego_belief_actions,
                actions.listener_other_belief_estimate_actions,
                actions.listener_second_order_ego_estimate_actions,
            )
        for beliefs in read:
            _assert_on_simplex(np.asarray(beliefs)[acting])

        env_state, obs, *_ = env.step_env(jax.random.key(3), env_state, *actions)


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
    assert trajectory.stage.shape == trajectory.done.shape == (ROLLOUT_LENGTH,)
    assert trajectory.acting.shape == trajectory.reward.shape == (ROLLOUT_LENGTH, NUM_AGENTS)
    for leaf in jax.tree.leaves(trajectory.record):
        assert leaf.shape[0] == ROLLOUT_LENGTH
    assert trajectory.done.any(), "the rollout holds a completed episode to train on"


@MODELS
def test_make_train_traces(model_config_cls):
    """The whole training function traces (without running) for every model."""
    out = jax.eval_shape(make_train(_config(model_config_cls())), jax.random.key(0))
    for name, value in out["metrics"].items():
        assert value.shape == (2,), name  # one per iteration


def test_static_model_communication_moves_nothing():
    """With the static model, a round with no act delivers the fixed utterance to the
    listeners and leaves every belief level exactly as it was."""
    config = _config(StaticCommunicationModelConfig(utterance_value=0.25), scheme="a_to_b_thrice")
    env = build_env(config)
    model = config.model.build(env)
    state = model.init(jax.random.key(0))
    env_state, obs = env.reset(jax.random.key(1))
    before = env_state

    for _ in range(2):  # utterance stage, then the first (non-act) belief stage
        speakers = np.asarray(env.acting_agents(env_state))
        actions, _ = model.act(jax.random.key(2), state, obs, env_state.dialog.communicative_round_stage)
        env_state, obs, *_ = env.step_env(jax.random.key(3), env_state, *actions)
        if int(env_state.dialog.communicative_round_stage) == BELIEF_STAGE:  # just uttered
            np.testing.assert_array_equal(np.asarray(env_state.agent_utterance_actions_unrendered)[speakers], 0.25)

    assert int(env_state.game_counters.underlying_env_timestep) == 0, "no act yet"
    for field in ("true_agent_belief_states", "estimated_agent_belief_states", "second_order_agent_belief_estimates"):
        np.testing.assert_array_equal(getattr(env_state, field), getattr(before, field), err_msg=field)
