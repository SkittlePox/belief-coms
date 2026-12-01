"""Tests for StackedSignificationDecPOMDP (communication/stacked_signification_decpomdp.py):
reset, policy dispatch, how each stage writes and routes its actions, the stage / round /
act schedule, and episode boundaries.

Run with::

    uv run pytest tests/test_stacked_env.py
"""

import distrax
import jax
import jax.numpy as jnp
import pytest

from communication.communication_scheme import a_to_b_scheme_fn, a_to_b_thrice_scheme_fn, b_to_a_scheme_fn
from communication.game_role_assignment import simple_assignment_fn
from communication.stacked_signification_decpomdp import BELIEF_STAGE, UTTERANCE_STAGE, StackedSignificationDecPOMDP
from envs.env_assembly import assemble_environments, guessing_game_spec
from envs.flexible_env import boltzmann_policy

NUM_AGENTS = 10


@pytest.fixture(scope="module")
def assembled():
    """The stacked params + policy table for one game type (the guessing game)."""
    return assemble_environments([guessing_game_spec])


def _env(assembled, communication_scheme_fn, **assignment_kwargs):
    stacked_params, policy_bundle = assembled
    return StackedSignificationDecPOMDP(
        num_agents=NUM_AGENTS,
        all_env_parameters=stacked_params,
        policy_bundle=policy_bundle,
        assignment_fn=simple_assignment_fn(num_agents=NUM_AGENTS, **assignment_kwargs),
        communication_scheme_fn=communication_scheme_fn,
        utterance_action_dim=3,
    )


def _skewed(beliefs, state_index, amount):
    """A valid (full-support) belief distinct from ``beliefs``: extra mass on one state."""
    skewed = beliefs.at[:, state_index].add(amount)
    return skewed / skewed.sum(axis=-1, keepdims=True)


def _schedule(state):
    return (
        int(state.dialog.communicative_round_stage),
        int(state.dialog.communication_round_iterator),
        int(state.game_counters.underlying_env_timestep),
        int(state.dialog.cumulative_stage_count),
    )


# --- Reset and policy dispatch ---------------------------------------------------------------


def test_reset_starts_on_the_utterance_stage(assembled):
    """Reset takes no env step and starts on the utterance stage, whose obs has every
    belief level but NaN utterances (nothing to hear yet)."""
    env = _env(assembled, b_to_a_scheme_fn, game_type_id=0)
    state, (beliefs, estimates, second_order, utterances) = env.reset(jax.random.key(0))

    assert jnp.all(jnp.isnan(utterances)), "utterance-stage obs NaNs the utterances"
    assert not jnp.any(jnp.isnan(beliefs))
    assert not jnp.any(jnp.isnan(estimates))
    assert not jnp.any(jnp.isnan(second_order))
    assert state.game_counters.underlying_env_timestep == 0, "reset takes no env step"
    assert state.dialog.communication_round_iterator == 0, "round cursor starts at 0"
    assert state.dialog.communicative_round_stage == UTTERANCE_STAGE


def test_policies_dispatch_by_game_type_and_role(assembled):
    """Beliefs are routed through the (game_type, role) Q function and its Boltzmann policy.
    The presser's Q is the guessing game's presser Q; the observer's action is inert, so its
    policy is uniform."""
    env = _env(assembled, b_to_a_scheme_fn, game_type_id=0)
    guessing_game = guessing_game_spec()
    ego_belief = distrax.Categorical(probs=jnp.array([0.6, 0.3, 0.1, 0.0]))
    other_belief_estimate = distrax.Categorical(probs=jnp.array([0.2, 0.2, 0.6, 0.0]))

    role_0_probs = env.policy_bundle(0, 0, ego_belief, other_belief_estimate).probs
    role_1_probs = env.policy_bundle(0, 1, ego_belief, other_belief_estimate).probs
    expected_role_0 = boltzmann_policy(guessing_game.q_functions[0](ego_belief, other_belief_estimate), guessing_game.inverse_temperature).probs

    assert jnp.allclose(role_0_probs, expected_role_0)
    assert jnp.allclose(role_1_probs, 0.25)


# --- One round of a_to_b_thrice: what each stage writes and routes ---------------------------


@pytest.fixture(scope="module")
def first_round(assembled):
    """The first round (utterance stage, then belief stage) of a_to_b_thrice, whose first
    belief stage does not act, with a distinct valid value for every action input.

    Role 0 speaks. Every agent "says" all-ones; the listeners adopt a full-support belief (a
    certain-but-wrong one would make the next observation impossible, and the observation
    update NaNs by design). The estimates are valid beliefs (the act marginalizes the
    partner's action through them) skewed apart so their wiring is visible.
    """
    env = _env(assembled, a_to_b_thrice_scheme_fn, game_type_id=0)
    s0, _ = env.reset(jax.random.key(2))
    beliefs = s0.true_agent_belief_states
    actions = dict(
        utt=jnp.ones((NUM_AGENTS, env.utterance_action_dim)),
        other_est=_skewed(beliefs, 0, 0.5),  # speakers' estimates of their listeners
        speaker_self_est=_skewed(beliefs, 0, 1.5),  # speakers' b̿_e
        valid_belief=jnp.tile(jnp.array([0.5, 0.25, 0.25, 0.0]), (NUM_AGENTS, 1)),  # listeners' new b_e
        speaker_est=_skewed(beliefs, 1, 0.5),  # listeners' estimates of their speakers
        self_est=_skewed(beliefs, 2, 0.5),  # listeners' b̿_e
    )
    step_args = tuple(actions[k] for k in ("utt", "other_est", "speaker_self_est", "valid_belief", "speaker_est", "self_est"))
    after_utt, after_utt_obs, after_utt_rewards, _, _ = env.step_env(jax.random.key(0), s0, *step_args)
    after_belief, _, _, _, _ = env.step_env(jax.random.key(1), after_utt, *step_args)
    role0 = s0.game_roles.agent_role_assignment == 0
    return dict(
        env=env,
        s0=s0,
        after_utt=after_utt,
        after_utt_obs=after_utt_obs,
        after_utt_rewards=after_utt_rewards,
        after_belief=after_belief,
        step_args=step_args,
        role0=role0,
        role1=~role0,
        partner=s0.game_roles.partner_agent,
        **actions,
    )


def test_utterance_stage_delivers_only_the_speakers_utterances(first_round):
    r = first_round
    assert jnp.all(jnp.isnan(r["after_utt_rewards"])), "a communication-only step returns a NaN (placeholder) reward"
    assert jnp.array_equal(r["after_utt_rewards"], r["after_utt"].last_agent_rewards, equal_nan=True)
    assert jnp.all(r["after_utt"].agent_utterance_actions_unrendered[r["role0"]] == 1.0)
    assert jnp.all(jnp.isnan(r["after_utt"].agent_utterance_actions_unrendered[r["role1"]]))


def test_belief_stage_obs_has_every_belief_level_and_the_partners_utterance(first_round):
    """After the utterance stage, each agent observes its own belief levels and hears its
    partner's utterance: listeners hear their speaker's ones, speakers their silent
    listener's NaNs."""
    r = first_round
    beliefs, estimates, second_order, utterances = r["after_utt_obs"]
    after_utt = r["after_utt"]
    assert jnp.all(beliefs == after_utt.true_agent_belief_states)
    assert jnp.all(estimates == after_utt.estimated_agent_belief_states[r["partner"]])
    assert jnp.all(second_order == after_utt.second_order_agent_belief_estimates)
    assert jnp.all(utterances[r["role1"]] == 1.0), "listeners hear their partner-speaker's utterance"
    assert jnp.all(jnp.isnan(utterances[r["role0"]])), "speakers hear their (silent listener) partner"


def test_utterance_stage_obs_routes_each_sender_its_receivers_estimate(first_round):
    r = first_round
    s0 = r["s0"]
    beliefs, estimates, second_order, utterances = r["env"].get_obs(jax.random.key(0), s0)
    assert jnp.all(jnp.isnan(utterances)), "utterance-stage obs has no utterance to hear"
    assert jnp.all(beliefs == s0.true_agent_belief_states), "beliefs[i] is agent i's own belief"
    assert jnp.all(estimates == s0.estimated_agent_belief_states[r["partner"]]), "estimates[i] is about agent i's partner"
    assert jnp.all(second_order == s0.second_order_agent_belief_estimates), "second-order estimates are agent i's own row"


def test_utterance_stage_records_the_speakers_estimates(first_round):
    """The speakers' b̄_o are supplied by holder and stored by subject: the listeners' rows
    take their speaker's row, the speakers' rows keep their prior estimate, and each speaker
    gets its own estimate back in its own obs row. The speakers' b̿_e are stored by holder.
    Nobody's true belief moves."""
    r = first_round
    s0, after_utt, partner, role0, role1 = r["s0"], r["after_utt"], r["partner"], r["role0"], r["role1"]
    _, estimates_obs, _, _ = r["after_utt_obs"]

    assert jnp.all(after_utt.estimated_agent_belief_states[role1] == r["other_est"][partner][role1])
    assert jnp.all(after_utt.estimated_agent_belief_states[role0] == s0.estimated_agent_belief_states[role0])
    assert jnp.all(estimates_obs[role0] == r["other_est"][role0]), "round trip through get_obs"
    assert jnp.all(after_utt.second_order_agent_belief_estimates[role0] == r["speaker_self_est"][role0])
    assert jnp.all(after_utt.second_order_agent_belief_estimates[role1] == s0.second_order_agent_belief_estimates[role1])
    assert jnp.all(after_utt.true_agent_belief_states == s0.true_agent_belief_states)


def test_belief_stage_applies_the_listeners_actions(first_round):
    """The listeners adopt their new b_e; their b̄_o is stored under their speaker's subject
    row; their b̿_e by holder. Everything the utterance stage wrote stays."""
    r = first_round
    s0, after_belief, partner, role0, role1 = r["s0"], r["after_belief"], r["partner"], r["role0"], r["role1"]

    assert jnp.all(after_belief.true_agent_belief_states[role1] == r["valid_belief"][role1])
    assert jnp.all(after_belief.true_agent_belief_states[role0] == s0.true_agent_belief_states[role0])
    assert jnp.all(after_belief.estimated_agent_belief_states[role0] == r["speaker_est"][partner][role0])
    assert jnp.all(after_belief.estimated_agent_belief_states[role1] == r["other_est"][partner][role1])
    assert jnp.all(after_belief.second_order_agent_belief_estimates[role1] == r["self_est"][role1])
    assert jnp.all(after_belief.second_order_agent_belief_estimates[role0] == r["speaker_self_est"][role0])


def test_the_act_runs_on_the_estimates_just_written(assembled):
    """Under a_to_b (one round per block) the belief stage is the act. It runs on, and
    reports as ``post_comm_estimated_beliefs``, the b̄_o as communication left them: the
    listeners' rows from their speakers' utterance-stage estimates, the speakers' rows from
    their listeners' belief-stage estimates."""
    env = _env(assembled, a_to_b_scheme_fn, game_type_id=0)
    state, _ = env.reset(jax.random.key(0))
    beliefs = state.true_agent_belief_states
    speakers = state.game_roles.agent_role_assignment == 0
    partner = state.game_roles.partner_agent
    about_listeners, about_speakers = _skewed(beliefs, 0, 0.5), _skewed(beliefs, 1, 0.5)
    step_args = (jnp.ones((NUM_AGENTS, 3)), about_listeners, beliefs, beliefs, about_speakers, beliefs)

    after_utt, *_ = env.step_env(jax.random.key(1), state, *step_args)
    after_belief, _, _, _, post_comm_estimated = env.step_env(jax.random.key(2), after_utt, *step_args)

    assert int(after_belief.game_counters.underlying_env_timestep) == 1, "the belief stage acted"
    expected = jnp.where(speakers[:, None], about_speakers[partner], about_listeners[partner])
    assert jnp.all(post_comm_estimated == expected)


# --- Schedule and episode boundaries ---------------------------------------------------------


def test_a_to_b_thrice_cadence(assembled):
    """a_to_b_thrice is a single 3-round block: each round is two step_env calls (utterance
    then belief), so the round cursor walks 0,0,1,1,2,2 and the underlying env steps once,
    on the third round's belief stage."""
    env = _env(assembled, a_to_b_thrice_scheme_fn, game_type_id=0)
    state, _ = env.reset(jax.random.key(0))
    utterances = jnp.ones((NUM_AGENTS, env.utterance_action_dim))
    listener_beliefs = jnp.zeros_like(state.true_agent_belief_states).at[:, 0].set(1.0)
    estimate = _skewed(state.true_agent_belief_states, 0, 0.5)

    schedules = []
    for t in range(6):
        state, *_ = env.step_env(jax.random.key(t), state, utterances, estimate, estimate, listener_beliefs, estimate, estimate)
        schedules.append(_schedule(state))
    # (stage, round, env timestep, stages so far) after each call.
    assert schedules == [
        (BELIEF_STAGE, 0, 0, 1),
        (UTTERANCE_STAGE, 1, 0, 2),
        (BELIEF_STAGE, 1, 0, 3),
        (UTTERANCE_STAGE, 2, 0, 4),
        (BELIEF_STAGE, 2, 0, 5),
        (UTTERANCE_STAGE, 0, 1, 6),
    ]


def test_only_the_last_belief_stage_acts(first_round):
    """Every communication-only step leaves the reward at NaN and the debug
    actions/observations at the -1 sentinel; the act (step 5) records real ones, steps the
    underlying env once, wraps the round cursor and keeps beliefs normalized."""
    r = first_round
    s = r["s0"]
    for t in range(6):
        s, _, rewards, _, _ = r["env"].step_env(jax.random.key(t), s, *r["step_args"])
        assert jnp.array_equal(rewards, s.last_agent_rewards, equal_nan=True), "step_env returns this step's reward"
        if t < 5:
            assert jnp.all(jnp.isnan(s.last_agent_rewards)), "no reward on communication-only steps"
            assert jnp.all(s.last_agent_actions == -1), "no action on communication-only steps"
            assert jnp.all(s.last_agent_observations == -1), "no observation on communication-only steps"
        else:
            assert jnp.all(s.last_agent_actions >= 0), "the act records real actions"
            assert jnp.all(s.last_agent_observations >= 0), "the act records real observations"

    assert s.last_agent_rewards.shape == s.last_agent_actions.shape == s.last_agent_observations.shape == (NUM_AGENTS,)
    assert int(s.game_counters.underlying_env_timestep) == 1, "one block (6 stages) == one env step"
    assert int(s.dialog.communication_round_iterator) == 0, "cursor wrapped after the act"
    assert int(s.dialog.communicative_round_stage) == UTTERANCE_STAGE, "back to utterance after the act"
    assert jnp.allclose(s.true_agent_belief_states.sum(-1), 1.0), "the act keeps beliefs normalized"


def test_episode_boundary_resets_the_per_episode_counters(assembled):
    """Horizon = 2 underlying steps; b_to_a is one round per block, so an act every 2
    step_env calls and a boundary every 4."""
    env = _env(assembled, b_to_a_scheme_fn, underlying_env_steps_per_episode=2)
    state, _ = env.reset(jax.random.key(7))
    utterances = jnp.ones((NUM_AGENTS, 3))
    listener_beliefs = jnp.zeros_like(state.true_agent_belief_states).at[:, 0].set(1.0)
    estimate = _skewed(state.true_agent_belief_states, 0, 0.5)
    assert int(state.game_counters.episode_index) == 0 and int(state.game_counters.episode_horizon) == 2

    for t in range(4):
        state, *_ = env.step_env(jax.random.key(100 + t), state, utterances, estimate, estimate, listener_beliefs, estimate, estimate)

    assert int(state.game_counters.episode_index) == 1, "a new episode began at the horizon"
    assert int(state.game_counters.underlying_env_timestep) == 0, "per-episode env timestep reset at the boundary"
    assert int(state.game_counters.cumulative_env_timestep) == 2, "cumulative env timestep keeps counting"
