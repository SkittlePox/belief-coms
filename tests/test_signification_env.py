"""Tests for SignificationEnv: reset observations, policy dispatch, holder-indexed belief
and utterance routing, ``has_utterance`` masking, terminal-game masking, the stage / round /
act schedule, and episode boundaries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from games.assembly import assemble_games
from games.guessing_game import guessing_game_spec
from games.spec import boltzmann_policy
from signification.env import (
    BELIEF_STAGE,
    UTTERANCE_STAGE,
    AgentBeliefs,
    SignificationEnv,
    StepActions,
)
from signification.pairing import fixed_pairing_fn, random_pairing_fn
from signification.schedule import (
    a_to_b_schedule_fn,
    a_to_b_thrice_schedule_fn,
    b_to_a_schedule_fn,
)

NUM_AGENTS = 10


@pytest.fixture(scope="module")
def assembled():
    return assemble_games([guessing_game_spec])


def _env(assembled, schedule_fn, pairing_fn=None, num_agents=NUM_AGENTS, **pairing_kwargs):
    stacked_params, policy_bundle = assembled
    return SignificationEnv(
        num_agents=num_agents,
        game_params=stacked_params,
        policy_bundle=policy_bundle,
        pairing_fn=pairing_fn or random_pairing_fn(num_agents=num_agents, **pairing_kwargs),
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


# --- Reset, initial observations, and policy dispatch ----------------------------------------


def test_reset_starts_on_utterance_stage_with_zero_utterances_and_false_mask(assembled):
    env = _env(assembled, b_to_a_schedule_fn, game_type_id=0)
    state, obs = env.reset(jax.random.key(0))

    assert jnp.all(~state.has_utterance)
    assert jnp.all(~obs.has_utterance), "no utterance has been emitted at reset"
    assert jnp.all(obs.heard_utterance == 0.0), "silent heard_utterance rows are 0.0, not NaN"
    assert not jnp.any(jnp.isnan(obs.beliefs.ego))
    assert not jnp.any(jnp.isnan(obs.beliefs.partner))
    assert not jnp.any(jnp.isnan(obs.beliefs.second_order))
    assert state.counters.act_step == 0
    assert state.dialog.round_idx == 0
    assert state.dialog.stage == UTTERANCE_STAGE


def test_reset_and_episode_boundary_apply_initial_observation_updates(assembled):
    """At both reset and episode boundaries, each agent receives a reset observation and
    updates (b_e, b̄_o, b̿_e) off the flat prior via ``initial_*``: in the guessing game,
    each agent rules out one non-true referent (ego belief = [0.5, 0.5] on two referents
    including the true state) and forms partner/second-order estimates matching the
    closed-form reset posteriors."""
    env = _env(assembled, a_to_b_schedule_fn, pairing_fn=fixed_pairing_fn(num_agents=NUM_AGENTS, acts_per_episode=1))
    state, _ = env.reset(jax.random.key(42))

    def assert_post_reset_beliefs(s):
        true_state_per_agent = np.asarray(s.game_states[s.pairing.agent_game])
        ego = np.asarray(s.beliefs.ego)
        partner = np.asarray(s.beliefs.partner)
        second = np.asarray(s.beliefs.second_order)
        for i in range(NUM_AGENTS):
            # True referent has mass 0.5; one wrong referent was ruled out (0.0); done is 0.0.
            np.testing.assert_allclose(ego[i, true_state_per_agent[i]], 0.5, atol=1e-6)
            np.testing.assert_allclose(np.sort(ego[i]), [0.0, 0.0, 0.5, 0.5], atol=1e-6)
            # Partner estimate has sorted masses [0, 0.25, 0.25, 0.5]; second-order [0, 0.25, 0.375, 0.375].
            np.testing.assert_allclose(np.sort(partner[i]), [0.0, 0.25, 0.25, 0.5], atol=1e-6)
            np.testing.assert_allclose(np.sort(second[i]), [0.0, 0.25, 0.375, 0.375], atol=1e-6)

    assert_post_reset_beliefs(state)

    # Step across the 1-act episode boundary (2 stages: utterance then belief+act+boundary).
    obs = env.get_obs(state)
    actions = StepActions.passthrough(obs, jnp.ones((NUM_AGENTS, 3)))
    state, obs, *_ = env.step(jax.random.key(1), state, actions)
    actions = StepActions.passthrough(obs, jnp.ones((NUM_AGENTS, 3)))
    state, _, _, done, _ = env.step(jax.random.key(2), state, actions)
    assert bool(done) and int(state.counters.episode_idx) == 1
    assert_post_reset_beliefs(state)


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
    # Skew from full-referent-support beliefs so every non-terminal state remains supported on the act.
    full_support = s0.beliefs.partner
    step_actions = StepActions(
        utterances=jnp.ones((NUM_AGENTS, env.utterance_dim)),
        speaker_partner_belief=_skewed(full_support, 0, 0.5),
        speaker_second_order_belief=_skewed(full_support, 0, 1.5),
        listener_beliefs=AgentBeliefs(
            ego=jnp.tile(jnp.array([0.5, 0.25, 0.25, 0.0]), (NUM_AGENTS, 1)),
            partner=_skewed(full_support, 1, 0.5),
            second_order=_skewed(full_support, 2, 0.5),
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
    assert jnp.all(r["after_utt_rewards"] == 0.0)
    assert jnp.array_equal(r["after_utt_rewards"], r["after_utt"].last_rewards)
    assert jnp.array_equal(r["after_utt"].has_utterance, r["role0"])
    assert jnp.all(~r["after_belief"].has_utterance)
    assert jnp.all(r["after_utt"].utterances[r["role0"]] == 1.0)
    assert jnp.all(r["after_utt"].utterances[r["role1"]] == 0.0)


def test_belief_stage_obs_has_holder_beliefs_and_partners_utterance_with_mask(first_round):
    r = first_round
    obs = r["after_utt_obs"]
    after_utt = r["after_utt"]
    assert jnp.all(obs.beliefs.ego == after_utt.beliefs.ego)
    assert jnp.all(obs.beliefs.partner == after_utt.beliefs.partner)
    assert jnp.all(obs.beliefs.second_order == after_utt.beliefs.second_order)
    assert jnp.all(obs.has_utterance[r["role1"]]), "listeners have has_utterance=True"
    assert jnp.all(~obs.has_utterance[r["role0"]]), "speakers have has_utterance=False"
    assert jnp.all(obs.heard_utterance[r["role1"]] == 1.0)
    assert jnp.all(obs.heard_utterance[r["role0"]] == 0.0)


def test_utterance_stage_obs_reads_holder_beliefs_directly(first_round):
    r = first_round
    s0 = r["s0"]
    obs = r["env"].get_obs(s0)
    assert jnp.all(~obs.has_utterance)
    assert jnp.all(obs.heard_utterance == 0.0)
    assert jnp.all(obs.beliefs.ego == s0.beliefs.ego)
    assert jnp.all(obs.beliefs.partner == s0.beliefs.partner)
    assert jnp.all(obs.beliefs.second_order == s0.beliefs.second_order)


def test_utterance_stage_records_the_speakers_estimates_by_holder(first_round):
    r = first_round
    s0, after_utt, actions, role0, role1 = r["s0"], r["after_utt"], r["step_actions"], r["role0"], r["role1"]

    assert jnp.all(after_utt.beliefs.partner[role0] == actions.speaker_partner_belief[role0])
    assert jnp.all(after_utt.beliefs.partner[role1] == s0.beliefs.partner[role1])
    assert jnp.all(after_utt.beliefs.second_order[role0] == actions.speaker_second_order_belief[role0])
    assert jnp.all(after_utt.beliefs.second_order[role1] == s0.beliefs.second_order[role1])
    assert jnp.all(after_utt.beliefs.ego == s0.beliefs.ego)


def test_belief_stage_applies_the_listeners_actions_by_holder(first_round):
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
    env = _env(assembled, a_to_b_schedule_fn, game_type_id=0)
    state, obs = env.reset(jax.random.key(0))
    full_support = state.beliefs.partner
    speakers = state.pairing.agent_role == 0
    speaker_est_of_listener = _skewed(full_support, 0, 0.5)
    listener_est_of_speaker = _skewed(full_support, 1, 0.5)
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


# --- Terminated games stop communicating until the next episode ------------------------------


def test_terminated_game_stops_acting_until_next_episode(assembled):
    """Agents in a game whose world state is terminal (state 3) are excluded from
    ``acting_agents``, ``has_utterance``, and communicative belief updates until the
    episode boundary re-pairs and resets the games."""
    env = _env(assembled, a_to_b_schedule_fn, num_agents=4, pairing_fn=fixed_pairing_fn(num_agents=4, acts_per_episode=1))
    state, _ = env.reset(jax.random.key(9))

    # Put game 0 (agents 0, 1) into done_state=3 with collapsed terminal beliefs; leave game 1 (agents 2, 3) active.
    done_belief = jnp.array([0.0, 0.0, 0.0, 1.0])
    state = state.replace(
        game_states=state.game_states.at[0].set(3),
        beliefs=jax.tree.map(lambda b: b.at[:2].set(done_belief), state.beliefs),
    )

    # Utterance stage: only agent 2 (role 0 in active game 1) acts; game 0's agent 0 is masked out.
    np.testing.assert_array_equal(env.acting_agents(state), [False, False, True, False])
    bogus_belief = jnp.tile(jnp.array([0.25, 0.25, 0.25, 0.25]), (4, 1))
    actions = StepActions(
        utterances=jnp.full((4, 3), 7.0),
        speaker_partner_belief=bogus_belief,
        speaker_second_order_belief=bogus_belief,
        listener_beliefs=AgentBeliefs(ego=bogus_belief, partner=bogus_belief, second_order=bogus_belief),
    )
    after_utt, obs_bel, *_ = env.step(jax.random.key(10), state, actions)

    # Game 0 emitted 0.0 utterance, has_utterance=False on belief stage, and kept done_belief untouched.
    np.testing.assert_array_equal(after_utt.has_utterance, [False, False, True, False])
    np.testing.assert_array_equal(after_utt.utterances[:2], 0.0)
    np.testing.assert_array_equal(after_utt.utterances[2], 7.0)
    np.testing.assert_array_equal(obs_bel.has_utterance, [False, False, False, True])
    np.testing.assert_array_equal(env.acting_agents(after_utt), [False, False, False, True])
    for b in after_utt.beliefs:
        np.testing.assert_array_equal(b[:2], jnp.broadcast_to(done_belief, (2, 4)))

    # Belief stage acts and hits acts_per_episode=1 -> episode boundary resets game 0 back to active!
    after_boundary, _, _, done, info = env.step(jax.random.key(11), after_utt, actions)
    assert bool(done)
    np.testing.assert_array_equal(info.post_comm_beliefs.ego[:2], jnp.broadcast_to(done_belief, (2, 4)))
    np.testing.assert_array_equal(env.acting_agents(after_boundary), [True, False, True, False])


# --- Schedule and episode boundaries ---------------------------------------------------------


def test_a_to_b_thrice_cadence(assembled):
    env = _env(assembled, a_to_b_thrice_schedule_fn, game_type_id=0)
    state, obs = env.reset(jax.random.key(0))
    actions = StepActions.passthrough(obs, jnp.ones((NUM_AGENTS, env.utterance_dim)))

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
        assert jnp.array_equal(rewards, s.last_rewards)
        if t < 5:
            assert not bool(info.acted)
            assert jnp.all(s.last_rewards == 0.0)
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
    actions = StepActions.passthrough(obs, jnp.ones((NUM_AGENTS, 3)))
    assert int(state.counters.episode_idx) == 0 and int(state.counters.acts_per_episode) == 2

    dones = []
    for t in range(4):
        state, obs, _, done, _ = env.step(jax.random.key(100 + t), state, actions)
        actions = StepActions.passthrough(obs, jnp.ones((NUM_AGENTS, 3)))
        dones.append(bool(done))

    assert dones == [False, False, False, True]
    assert int(state.counters.episode_idx) == 1
    assert int(state.counters.act_step) == 0
    assert int(state.counters.total_acts) == 2


# --- Non-belief-safe listeners & tripwire exceptions -----------------------------------------


def test_non_belief_safe_interior_listener_runs_cleanly(assembled):
    """An unconstrained listener that overwrites beliefs with arbitrary positive simplex vectors
    (un-ruling-out prior observations and placing mass on the terminal state) runs across
    multiple acts and episode boundaries without restriction."""
    env = _env(
        assembled,
        b_to_a_schedule_fn,
        pairing_fn=fixed_pairing_fn(num_agents=4, acts_per_episode=2),
        num_agents=4,
    )
    step = jax.jit(env.step)
    state, _ = env.reset(jax.random.key(12))
    arbitrary_interior = jnp.tile(jnp.array([0.1, 0.2, 0.3, 0.4]), (4, 1))
    actions = StepActions(
        utterances=jnp.zeros((4, 3)),
        speaker_partner_belief=arbitrary_interior,
        speaker_second_order_belief=arbitrary_interior,
        listener_beliefs=AgentBeliefs(
            ego=arbitrary_interior,
            partner=arbitrary_interior,
            second_order=arbitrary_interior,
        ),
    )
    for t in range(8):
        state, obs, rewards, _, _ = step(jax.random.key(200 + t), state, actions)
        assert jnp.isfinite(rewards).all()
        for b in obs.beliefs:
            assert jnp.isfinite(b).all()


def test_zero_support_belief_tripwire_raises_error(assembled):
    """When a listener assigns exact 0.0 mass to the true state (triggering the 0/0 -> NaN
    tripwire on the game's observation update), SignificationEnv.step raises an error both
    eagerly and under jax.jit -- even on a single-act episode boundary."""
    env = _env(
        assembled,
        b_to_a_schedule_fn,
        pairing_fn=fixed_pairing_fn(num_agents=4, acts_per_episode=1),
        num_agents=4,
    )
    state, obs = env.reset(jax.random.key(99))
    after_utt, obs_bel, *_ = env.step(jax.random.key(100), state, StepActions.passthrough(obs, jnp.zeros((4, 3))))

    # Put 100% mass on a wrong referent (0.0 on the true state) for every listener:
    # when the presser does not guess right at random, the observation update hits 0/0 -> NaN.
    wrong_ref = (int(after_utt.game_states[0]) + 1) % 3
    zero_on_true = jnp.zeros((4, 4)).at[:, wrong_ref].set(1.0)
    bad_actions = StepActions.passthrough(
        obs_bel,
        jnp.zeros((4, 3)),
        listener_ego_belief=zero_on_true,
        listener_partner_belief=zero_on_true,
    )

    for step_fn in (env.step, jax.jit(env.step)):
        with pytest.raises((FloatingPointError, jax.errors.JaxRuntimeError), match="Non-finite belief tripwire"):
            jax.block_until_ready(step_fn(jax.random.key(101), after_utt, bad_actions))
