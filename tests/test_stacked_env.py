"""Tests for SignificationEnv: reset, policy dispatch, holder-indexed belief & utterance
routing on each stage, the stage / round / act schedule, and episode boundaries."""

import jax
import jax.numpy as jnp
import pytest

from communication.communication_scheme import (
    a_to_b_schedule_fn,
    a_to_b_thrice_schedule_fn,
    b_to_a_schedule_fn,
)
from communication.game_role_assignment import random_pairing_fn
from communication.stacked_signification_decpomdp import (
    BELIEF_STAGE,
    UTTERANCE_STAGE,
    AgentBeliefs,
    SignificationEnv,
    StepActions,
)
from envs.env_assembly import assemble_environments, guessing_game_spec
from envs.flexible_env import boltzmann_policy

NUM_AGENTS = 10


@pytest.fixture(scope="module")
def assembled():
    return assemble_environments([guessing_game_spec])


def _env(assembled, schedule_fn, **pairing_kwargs):
    stacked_params, policy_bundle = assembled
    return SignificationEnv(
        num_agents=NUM_AGENTS,
        game_params=stacked_params,
        policy_bundle=policy_bundle,
        pairing_fn=random_pairing_fn(num_agents=NUM_AGENTS, **pairing_kwargs),
        schedule_fn=schedule_fn,
        utterance_dim=3,
    )


def _skewed(beliefs, state_index, amount):
    skewed = beliefs.at[:, state_index].add(amount)
    return skewed / skewed.sum(axis=-1, keepdims=True)


def _schedule(state):
    return (
        int(state.dialog.stage),
        int(state.dialog.round_idx),
        int(state.counters.act_step),
        int(state.dialog.total_stages),
    )


# --- Reset and policy dispatch ---------------------------------------------------------------


def test_reset_starts_on_the_utterance_stage(assembled):
    env = _env(assembled, b_to_a_schedule_fn, game_type_id=0)
    state, obs = env.reset(jax.random.key(0))

    assert jnp.all(jnp.isnan(obs.heard_utterance)), "utterance-stage obs NaNs heard_utterance"
    assert not jnp.any(jnp.isnan(obs.beliefs.ego))
    assert not jnp.any(jnp.isnan(obs.beliefs.partner))
    assert not jnp.any(jnp.isnan(obs.beliefs.second_order))
    assert state.counters.act_step == 0
    assert state.dialog.round_idx == 0
    assert state.dialog.stage == UTTERANCE_STAGE


def test_policies_dispatch_by_game_type_and_role(assembled):
    env = _env(assembled, b_to_a_schedule_fn, game_type_id=0)
    guessing_game = guessing_game_spec()
    ego_belief = jnp.array([0.6, 0.3, 0.1, 0.0])
    partner_belief = jnp.array([0.2, 0.2, 0.6, 0.0])

    role_0_probs = env.policy_bundle(0, 0, ego_belief, partner_belief)
    role_1_probs = env.policy_bundle(0, 1, ego_belief, partner_belief)
    expected_role_0 = boltzmann_policy(guessing_game.q_functions[0](ego_belief, partner_belief), guessing_game.inverse_temperature)

    assert jnp.allclose(role_0_probs, expected_role_0)
    assert jnp.allclose(role_1_probs, 0.25)


# --- One round of a_to_b_thrice: what each stage writes and routes ---------------------------


@pytest.fixture(scope="module")
def first_round(assembled):
    """First round (utterance stage, then belief stage) of a_to_b_thrice (no act)."""
    env = _env(assembled, a_to_b_thrice_schedule_fn, game_type_id=0)
    s0, _ = env.reset(jax.random.key(2))
    prior = s0.beliefs.ego
    step_actions = StepActions(
        utterances=jnp.ones((NUM_AGENTS, env.utterance_dim)),
        speaker_partner_belief=_skewed(prior, 0, 0.5),
        speaker_second_order_belief=_skewed(prior, 0, 1.5),
        listener_beliefs=AgentBeliefs(
            ego=jnp.tile(jnp.array([0.5, 0.25, 0.25, 0.0]), (NUM_AGENTS, 1)),
            partner=_skewed(prior, 1, 0.5),
            second_order=_skewed(prior, 2, 0.5),
        ),
    )
    after_utt, after_utt_obs, after_utt_rewards, after_utt_done, _ = env.step(jax.random.key(0), s0, step_actions)
    after_belief, _, _, after_belief_done, _ = env.step(jax.random.key(1), after_utt, step_actions)
    role0 = s0.pairing.agent_role == 0
    return dict(
        env=env,
        s0=s0,
        step_actions=step_actions,
        after_utt=after_utt,
        after_utt_obs=after_utt_obs,
        after_utt_rewards=after_utt_rewards,
        after_utt_done=after_utt_done,
        after_belief=after_belief,
        after_belief_done=after_belief_done,
        role0=role0,
        role1=~role0,
        partner=s0.pairing.partner_agent,
    )


def test_utterance_stage_delivers_only_the_speakers_utterances(first_round):
    r = first_round
    assert not bool(r["after_utt_done"])
    assert jnp.all(jnp.isnan(r["after_utt_rewards"]))
    assert jnp.array_equal(r["after_utt_rewards"], r["after_utt"].last_rewards, equal_nan=True)
    assert jnp.all(r["after_utt"].utterances[r["role0"]] == 1.0)
    assert jnp.all(jnp.isnan(r["after_utt"].utterances[r["role1"]]))


def test_belief_stage_obs_has_holder_beliefs_and_partners_utterance(first_round):
    r = first_round
    obs = r["after_utt_obs"]
    after_utt = r["after_utt"]
    assert jnp.all(obs.beliefs.ego == after_utt.beliefs.ego)
    assert jnp.all(obs.beliefs.partner == after_utt.beliefs.partner)
    assert jnp.all(obs.beliefs.second_order == after_utt.beliefs.second_order)
    assert jnp.all(obs.heard_utterance[r["role1"]] == 1.0), "listeners hear their partner-speaker's utterance"
    assert jnp.all(jnp.isnan(obs.heard_utterance[r["role0"]])), "speakers hear their silent listener's NaN"


def test_utterance_stage_obs_reads_holder_beliefs_directly(first_round):
    r = first_round
    s0 = r["s0"]
    obs = r["env"].get_obs(s0)
    assert jnp.all(jnp.isnan(obs.heard_utterance))
    assert jnp.all(obs.beliefs.ego == s0.beliefs.ego)
    assert jnp.all(obs.beliefs.partner == s0.beliefs.partner)
    assert jnp.all(obs.beliefs.second_order == s0.beliefs.second_order)


def test_utterance_stage_records_the_speakers_estimates_by_holder(first_round):
    """Speakers update their own partner and second_order estimates; listeners' rows and
    everyone's ego beliefs stay untouched."""
    r = first_round
    s0, after_utt, actions, role0, role1 = r["s0"], r["after_utt"], r["step_actions"], r["role0"], r["role1"]

    assert jnp.all(after_utt.beliefs.partner[role0] == actions.speaker_partner_belief[role0])
    assert jnp.all(after_utt.beliefs.partner[role1] == s0.beliefs.partner[role1])
    assert jnp.all(after_utt.beliefs.second_order[role0] == actions.speaker_second_order_belief[role0])
    assert jnp.all(after_utt.beliefs.second_order[role1] == s0.beliefs.second_order[role1])
    assert jnp.all(after_utt.beliefs.ego == s0.beliefs.ego)


def test_belief_stage_applies_the_listeners_actions_by_holder(first_round):
    """Listeners adopt their new (ego, partner, second_order) in their own rows; everything
    the utterance stage wrote in the speakers' rows stays."""
    r = first_round
    s0, after_belief, actions, role0, role1 = r["s0"], r["after_belief"], r["step_actions"], r["role0"], r["role1"]
    lb = actions.listener_beliefs

    assert jnp.all(after_belief.beliefs.ego[role1] == lb.ego[role1])
    assert jnp.all(after_belief.beliefs.ego[role0] == s0.beliefs.ego[role0])
    assert jnp.all(after_belief.beliefs.partner[role1] == lb.partner[role1])
    assert jnp.all(after_belief.beliefs.partner[role0] == actions.speaker_partner_belief[role0])
    assert jnp.all(after_belief.beliefs.second_order[role1] == lb.second_order[role1])
    assert jnp.all(after_belief.beliefs.second_order[role0] == actions.speaker_second_order_belief[role0])


def test_the_act_runs_on_the_estimates_just_written(assembled):
    """Under a_to_b (one round per block) the belief stage is the act, and
    ``info.post_comm_beliefs`` reports the holder-indexed beliefs as communication left them."""
    env = _env(assembled, a_to_b_schedule_fn, game_type_id=0)
    state, obs = env.reset(jax.random.key(0))
    prior = state.beliefs.ego
    speakers = state.pairing.agent_role == 0
    speaker_est_of_listener = _skewed(prior, 0, 0.5)
    listener_est_of_speaker = _skewed(prior, 1, 0.5)
    step_actions = StepActions.passthrough(
        obs,
        jnp.ones((NUM_AGENTS, 3)),
        speaker_partner_belief=speaker_est_of_listener,
        listener_partner_belief=listener_est_of_speaker,
    )

    after_utt, *_ = env.step(jax.random.key(1), state, step_actions)
    after_belief, _, _, _, info = env.step(jax.random.key(2), after_utt, step_actions)

    assert bool(info.acted)
    assert int(after_belief.counters.act_step) == 1
    expected_partner_est = jnp.where(speakers[:, None], speaker_est_of_listener, listener_est_of_speaker)
    assert jnp.all(info.post_comm_beliefs.partner == expected_partner_est)


# --- Schedule and episode boundaries ---------------------------------------------------------


def test_a_to_b_thrice_cadence(assembled):
    env = _env(assembled, a_to_b_thrice_schedule_fn, game_type_id=0)
    state, obs = env.reset(jax.random.key(0))
    actions = StepActions.passthrough(
        obs,
        jnp.ones((NUM_AGENTS, env.utterance_dim)),
        listener_ego_belief=jnp.zeros_like(state.beliefs.ego).at[:, 0].set(1.0),
    )

    schedules = []
    for t in range(6):
        state, *_ = env.step(jax.random.key(t), state, actions)
        schedules.append(_schedule(state))
    assert schedules == [
        (BELIEF_STAGE, 0, 0, 1),
        (UTTERANCE_STAGE, 1, 0, 2),
        (BELIEF_STAGE, 1, 0, 3),
        (UTTERANCE_STAGE, 2, 0, 4),
        (BELIEF_STAGE, 2, 0, 5),
        (UTTERANCE_STAGE, 0, 1, 6),
    ]


def test_only_the_last_belief_stage_acts(first_round):
    r = first_round
    s = r["s0"]
    for t in range(6):
        s, _, rewards, _, info = r["env"].step(jax.random.key(t), s, r["step_actions"])
        assert jnp.array_equal(rewards, s.last_rewards, equal_nan=True)
        if t < 5:
            assert not bool(info.acted)
            assert jnp.all(jnp.isnan(s.last_rewards))
            assert jnp.all(s.last_actions == -1)
            assert jnp.all(s.last_observations == -1)
        else:
            assert bool(info.acted)
            assert jnp.all(s.last_actions >= 0)
            assert jnp.all(s.last_observations >= 0)

    assert s.last_rewards.shape == s.last_actions.shape == s.last_observations.shape == (NUM_AGENTS,)
    assert int(s.counters.act_step) == 1
    assert int(s.dialog.round_idx) == 0
    assert int(s.dialog.stage) == UTTERANCE_STAGE
    assert jnp.allclose(s.beliefs.ego.sum(-1), 1.0)


def test_episode_boundary_resets_the_per_episode_counters_and_sets_done(assembled):
    env = _env(assembled, b_to_a_schedule_fn, acts_per_episode=2)
    state, obs = env.reset(jax.random.key(7))
    actions = StepActions.passthrough(
        obs,
        jnp.ones((NUM_AGENTS, 3)),
        listener_ego_belief=jnp.zeros_like(state.beliefs.ego).at[:, 0].set(1.0),
    )
    assert int(state.counters.episode_idx) == 0 and int(state.counters.acts_per_episode) == 2

    dones = []
    for t in range(4):
        state, _, _, done, _ = env.step(jax.random.key(100 + t), state, actions)
        dones.append(bool(done))

    assert dones == [False, False, False, True]
    assert int(state.counters.episode_idx) == 1
    assert int(state.counters.act_step) == 0
    assert int(state.counters.total_acts) == 2
