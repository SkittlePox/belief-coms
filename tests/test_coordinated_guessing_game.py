"""Tests for ``games.coordinated_guessing_game``, sequential schedules, multi-game padding,
and the three empirical coordination tiers in ``SignificationEnv``."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from games.assembly import GAME_SPECS, assemble_games
from games.coordinated_guessing_game import (
    CORRECT_PRESS_REWARD,
    DONE_OBS,
    DONE_STATE,
    NUM_ACTIONS,
    NUM_ITEMS,
    NUM_OBSERVATIONS,
    NUM_PAIR_STATES,
    NUM_STATES,
    VALID_PAIRS,
    WAIT_ACTION,
    WAIT_REWARD,
    WRONG_PRESS_REWARD,
    coordinated_guessing_game_spec,
)
from games.spec import boltzmann_policy
from signification.env import AgentBeliefs, SignificationEnv, StepActions
from signification.pairing import fixed_pairing_fn
from signification.schedule import a_then_b_schedule_fn, both_speak_schedule_fn


def test_dynamics_tensors_satisfy_game_rules():
    """Verify state transitions, distinct complementary observations, and joint rewards."""
    spec = coordinated_guessing_game_spec()
    p = spec.params
    T = np.asarray(p.transition)
    O = np.asarray(p.observation)
    R = np.asarray(p.reward)

    assert T.shape == (NUM_STATES, NUM_ACTIONS, NUM_ACTIONS, NUM_STATES)
    assert O.shape == (NUM_STATES, NUM_ACTIONS, NUM_ACTIONS, NUM_OBSERVATIONS, NUM_OBSERVATIONS)
    assert R.shape == (2, NUM_STATES, NUM_ACTIONS, NUM_ACTIONS, NUM_STATES)
    np.testing.assert_allclose(T.sum(axis=-1), 1.0)
    np.testing.assert_allclose(O.sum(axis=(-2, -1)), 1.0)
    np.testing.assert_allclose(R[0], R[1])  # symmetric shared reward

    for s, valid in enumerate(VALID_PAIRS):
        forbidden = tuple(k for k in range(NUM_ITEMS) if k not in valid)
        # Agents never observe the same symbol, never observe a valid action, and never see DONE_OBS.
        joint_obs = O[s, 0, 0]
        assert np.diag(joint_obs).sum() == 0.0
        assert joint_obs[forbidden[0], forbidden[1]] == 0.5
        assert joint_obs[forbidden[1], forbidden[0]] == 0.5
        assert joint_obs[:, DONE_OBS].sum() == 0.0 and joint_obs[DONE_OBS, :].sum() == 0.0

        for a0 in range(NUM_ACTIONS):
            for a1 in range(NUM_ACTIONS):
                if a0 == a1 and a0 in valid:
                    assert T[s, a0, a1, DONE_STATE] == 1.0
                    assert (R[:, s, a0, a1, :] == CORRECT_PRESS_REWARD).all()
                elif a0 == WAIT_ACTION and a1 == WAIT_ACTION:
                    assert T[s, a0, a1, s] == 1.0
                    assert (R[:, s, a0, a1, :] == WAIT_REWARD).all()
                else:
                    # Miscoordinated valid buttons, forbidden button, or unilateral wait + press.
                    assert T[s, a0, a1, s] == 1.0
                    assert (R[:, s, a0, a1, :] == WRONG_PRESS_REWARD).all()

    # Terminal state is absorbing with 0 reward and deterministic (DONE_OBS, DONE_OBS).
    assert (T[DONE_STATE, :, :, DONE_STATE] == 1.0).all()
    assert (O[DONE_STATE, :, :, DONE_OBS, DONE_OBS] == 1.0).all()
    assert (R[:, DONE_STATE, :, :, :] == 0.0).all()


def test_q_function_is_equivariant_under_all_24_item_permutations():
    """Proves ``coordinated_q_function`` contains zero hardcoded tie-breaker across {A, B, C, D}."""
    q_fn = coordinated_guessing_game_spec().q_functions[0]
    pair_to_idx = {frozenset(pair): i for i, pair in enumerate(VALID_PAIRS)}

    ego = jnp.array([0.05, 0.10, 0.15, 0.35, 0.20, 0.10, 0.05])
    partner = jnp.array([0.25, 0.05, 0.10, 0.30, 0.15, 0.10, 0.05])
    base_q = np.asarray(q_fn(ego, partner))

    for perm in itertools.permutations(range(NUM_ITEMS)):
        # Induced permutation of the 6 pair states + done state:
        # new_belief[new_s] = old_belief[old_s] where perm maps old_s -> new_s.
        state_src_for_dst = [0] * NUM_PAIR_STATES + [DONE_STATE]
        for old_s, pair in enumerate(VALID_PAIRS):
            new_s = pair_to_idx[frozenset((perm[pair[0]], perm[pair[1]]))]
            state_src_for_dst[new_s] = old_s
        idx = jnp.array(state_src_for_dst)

        perm_q = np.asarray(q_fn(ego[idx], partner[idx]))
        # Button Q-values permute in exact lockstep; wait Q-value is invariant.
        expected_q = np.array([base_q[perm.index(k)] for k in range(NUM_ITEMS)] + [base_q[WAIT_ACTION]])
        np.testing.assert_allclose(perm_q, expected_q, atol=5e-6)


def test_q_policy_regimes_and_nan_tripwire():
    """Solo agents wait; symmetric knowledge of {B, C} splits 50/50; aligned b̄_o coordinates."""
    spec = coordinated_guessing_game_spec()
    q_fn = spec.q_functions[0]

    # 1. Post-reset solo belief (saw A): overwhelmingly waits.
    solo_ego = jnp.array([0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3, 0.0])
    solo_partner = jnp.array([2 / 9, 2 / 9, 2 / 9, 1 / 9, 1 / 9, 1 / 9, 0.0])
    pi_solo = np.asarray(boltzmann_policy(q_fn(solo_ego, solo_partner), spec.inverse_temperature))
    assert pi_solo[WAIT_ACTION] > 0.99

    # 2. Both know {B, C} (state 3), tie unbroken: exact 50/50 split on B and C.
    both_bc = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    pi_tie = np.asarray(boltzmann_policy(q_fn(both_bc, both_bc), spec.inverse_temperature))
    np.testing.assert_allclose(pi_tie[1], pi_tie[2], atol=1e-7)
    assert pi_tie[1] > 0.49

    # 3. Know {B, C} + partner belief tilted toward B (via {A, B} + {B, C}): coordinates on B.
    tilt_b = jnp.array([0.2, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0])
    pi_coord = np.asarray(boltzmann_policy(q_fn(both_bc, tilt_b), spec.inverse_temperature))
    assert pi_coord[1] > 0.99

    # 4. NaN tripwire propagates from either belief slot.
    nan_b = both_bc.at[0].set(jnp.nan)
    assert np.isnan(np.asarray(q_fn(nan_b, both_bc))).all()
    assert np.isnan(np.asarray(q_fn(both_bc, nan_b))).all()


def test_multi_game_assembly_pads_both_games_cleanly():
    """Assembling guessing_game (4,4,4) alongside coordinated_guessing_game (7,5,5) pads
    tensors cleanly and runs rollouts of both game_type_id=0 and game_type_id=1."""
    stacked_params, policy_bundle = assemble_games(tuple(GAME_SPECS.values()))
    assert stacked_params.transition.shape == (2, 7, 5, 5, 7)

    # Padded action 4 in guessing_game (game_type 0) receives exact 0.0 probability for both roles.
    prior0 = stacked_params.initial_state_distribution[0]
    for role in (0, 1):
        probs = np.asarray(policy_bundle(0, role, prior0, prior0))
        assert probs[4] == 0.0
        np.testing.assert_allclose(probs.sum(), 1.0, atol=1e-6)

    for game_type_id in (0, 1):
        env = SignificationEnv(
            num_agents=4,
            game_params=stacked_params,
            policy_bundle=policy_bundle,
            pairing_fn=fixed_pairing_fn(num_agents=4, game_type_id=game_type_id, acts_per_episode=2),
            schedule_fn=both_speak_schedule_fn,
            utterance_dim=4,
        )
        step = jax.jit(env.step)
        state, obs = env.reset(jax.random.key(game_type_id))
        for t in range(6):
            actions = StepActions.passthrough(obs, jnp.zeros((4, 4)))
            state, obs, rewards, _, _ = step(jax.random.key(10 * game_type_id + t), state, actions)
            assert jnp.isfinite(rewards).all()


def test_three_communication_tiers_separate_cleanly():
    """Verify the three return tiers on 1-act episodes under ``a_then_b`` (2 rounds = 4 stages/act):
      1. No communication: negative return (~ -0.10, solo agents wait).
      2. Observation sharing ONLY (both learn {x, y}, no tie broken): ~ 0.00 (50/50 collision).
      3. Observation sharing + coordination (Role 1 proposes one valid button via b̄_o): > +0.98.
    """
    stacked_params, policy_bundle = assemble_games([coordinated_guessing_game_spec])
    num_agents = 40
    num_episodes = 50  # 50 * 20 games = 1,000 game-episodes per tier
    env = SignificationEnv(
        num_agents=num_agents,
        game_params=stacked_params,
        policy_bundle=policy_bundle,
        pairing_fn=fixed_pairing_fn(num_agents=num_agents, acts_per_episode=1),
        schedule_fn=a_then_b_schedule_fn,
        utterance_dim=4,
    )
    step = jax.jit(env.step)
    pair_mask = jnp.array([[1.0 if k in p else 0.0 for k in range(NUM_ITEMS)] for p in VALID_PAIRS])  # [6, 4]

    def run_tier(mode: str) -> float:
        rk, wk = jax.random.split(jax.random.key(0))
        state, obs = env.reset(rk)
        ep_returns = []
        for sk in jax.random.split(wk, 4 * num_episodes):
            partner = state.pairing.partner_agent
            if mode == "no_comm":
                actions = StepActions.passthrough(obs, jnp.zeros((num_agents, 4)))
            elif mode == "obs_only":
                # Honest observation sharing with speaker ToM (on round 1, speaker knows listener
                # will now also hold speaker's resolved belief {x, y}), but zero tie-breaking.
                on_round_1 = state.dialog.round_idx == 1
                speaker_ego = state.beliefs.ego[partner]
                fused = state.beliefs.ego * speaker_ego
                fused = fused / fused.sum(axis=-1, keepdims=True)
                full_nonterminal = jnp.broadcast_to(stacked_params.initial_state_distribution[0], (num_agents, NUM_STATES))
                actions = StepActions(
                    utterances=jnp.zeros((num_agents, 4)),
                    speaker_partner_belief=jnp.where(on_round_1, state.beliefs.ego, state.beliefs.partner),
                    speaker_second_order_belief=jnp.where(on_round_1, full_nonterminal, state.beliefs.second_order),
                    listener_beliefs=AgentBeliefs(
                        ego=fused,
                        partner=speaker_ego,
                        second_order=full_nonterminal,
                    ),
                )
            else:
                # Round 0 (role 0 -> role 1): role 1 fuses observations to pinpoint {x, y}.
                # Round 1 (role 1 -> role 0): role 1 picks one valid button from {x, y} and
                # aligns both its speaker_partner_belief and role 0's listener_partner_belief
                # onto the 3 pair-states containing that chosen button (preserving supp(b_e) <= supp(b̄_o)).
                on_round_1 = state.dialog.round_idx == 1
                speaker_ego = state.beliefs.ego[partner]
                fused = state.beliefs.ego * speaker_ego
                fused = fused / fused.sum(axis=-1, keepdims=True)

                # For any agent holding a resolved pair state s, pick the first valid button in s
                # (purely as a mock speaker protocol in this test; the env/Q itself is symmetric).
                speaker_valid = speaker_ego[:, :NUM_PAIR_STATES] @ pair_mask  # [N, 4]
                chosen_by_speaker = jnp.argmax(speaker_valid, axis=-1)  # [N]
                own_valid = state.beliefs.ego[:, :NUM_PAIR_STATES] @ pair_mask
                chosen_by_self = jnp.argmax(own_valid, axis=-1)

                def tilted_partner(chosen_btn):
                    # Uniform over the 3 pair-states containing chosen_btn: validity(chosen_btn) == 1.0,
                    # other 3 buttons == 1/3, and supp(1_{x,y}) <= supp(tilted).
                    active = pair_mask[:, chosen_btn].T / 3.0  # [N, 6]
                    return jnp.pad(active, ((0, 0), (0, 1)))  # [N, 7]

                full_nonterminal = jnp.broadcast_to(stacked_params.initial_state_distribution[0], (num_agents, NUM_STATES))
                actions = StepActions(
                    utterances=jnp.zeros((num_agents, 4)),
                    speaker_partner_belief=jnp.where(on_round_1, tilted_partner(chosen_by_self), state.beliefs.partner),
                    speaker_second_order_belief=jnp.where(on_round_1, full_nonterminal, state.beliefs.second_order),
                    listener_beliefs=AgentBeliefs(
                        ego=fused,
                        partner=jnp.where(on_round_1, tilted_partner(chosen_by_speaker), speaker_ego),
                        second_order=full_nonterminal,
                    ),
                )

            state, obs, rewards, done, _ = step(sk, state, actions)
            if bool(done):
                ep_returns.append(float(rewards.mean()))
        return float(np.mean(ep_returns))

    ret_none = run_tier("no_comm")
    ret_obs = run_tier("obs_only")
    ret_coord = run_tier("coordinated")

    assert -0.15 < ret_none < -0.05, f"expected ~ -0.10 without comm, got {ret_none}"
    assert -0.10 < ret_obs < 0.10, f"expected ~ 0.00 with obs-sharing only, got {ret_obs}"
    assert ret_coord > 0.98, f"expected > +0.98 with full coordination, got {ret_coord}"
