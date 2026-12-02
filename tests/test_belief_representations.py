"""Tests for tools/belief_representations.py.

Run with::

    uv run pytest tests/test_belief_representations.py
"""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from envs.flexible_env import GameParams
from envs.guessing_game import guessing_game_spec
from tools.belief_representations import (
    initial_belief,
    initial_partner_belief,
    initial_second_order_belief,
    update_ego_belief,
    update_ego_belief_given_joint_action,
    update_partner_belief,
    update_second_order_belief,
)

# The guessing game has 4 actions (3 buttons and wait).
UNIFORM_ACTIONS = jnp.ones(4) / 4
PRESS_EACH_BUTTON = jnp.array([1 / 3, 1 / 3, 1 / 3, 0.0])


def test_update_ego_belief_worked_example():
    """A hand-checkable update: the observer waits, sees symbol 1, and rules out state 1."""
    game_params = guessing_game_spec().params
    uniform_referent = jnp.array([1 / 3, 1 / 3, 1 / 3, 0.0])
    wait = 3

    updated = update_ego_belief(
        game_params,
        ego_belief=uniform_referent,
        ego_observation=1,
        ego_action=wait,
        predicted_partner_action=PRESS_EACH_BUTTON,
        ego_role=1,
    )

    np.testing.assert_allclose(updated, [0.5, 0.0, 0.5, 0.0], atol=1e-6)


def test_partner_belief_keeps_states_the_partner_cannot_rule_out():
    """update_partner_belief must not rule out a state that the partner (who never saw
    ego's action) cannot rule out."""
    params = guessing_game_spec().params
    uniform_referent = jnp.array([1 / 3, 1 / 3, 1 / 3, 0.0])

    estimate = update_partner_belief(
        params,
        ego_belief=initial_belief(params, 0, ego_role=0),
        partner_belief=uniform_referent,
        ego_observation=0,
        ego_action=0,
        predicted_partner_action=UNIFORM_ACTIONS,
        ego_role=0,
        partner_predicted_ego_action=UNIFORM_ACTIONS,
    )

    agent1_true_belief = update_ego_belief(
        params,
        ego_belief=uniform_referent,
        ego_observation=1,
        ego_action=3,
        predicted_partner_action=PRESS_EACH_BUTTON,
        ego_role=1,
    )

    assert agent1_true_belief[0] > 0.0
    assert estimate[0] > 1e-6


def test_ego_belief_is_mandatory():
    """Omitting ego_belief must fail loudly with TypeError."""
    params = guessing_game_spec().params
    uniform_referent = jnp.array([1 / 3, 1 / 3, 1 / 3, 0.0])
    rest = dict(
        ego_observation=0,
        ego_action=0,
        predicted_partner_action=UNIFORM_ACTIONS,
        ego_role=0,
        partner_predicted_ego_action=UNIFORM_ACTIONS,
    )

    with pytest.raises(TypeError):
        update_partner_belief(params, partner_belief=uniform_referent, **rest)


def test_the_reset_observation_beats_the_prior():
    """Using the correlated reset observation moves the partner estimate off the prior."""
    params = guessing_game_spec().params

    blind = np.asarray(params.initial_state_distribution)
    looking = np.asarray(initial_partner_belief(params, jnp.array(1), ego_role=0))

    np.testing.assert_allclose(blind, [1 / 3, 1 / 3, 1 / 3, 0.0], atol=1e-5)
    np.testing.assert_allclose(looking, [0.25, 0.5, 0.25, 0.0], atol=1e-4)
    assert not np.allclose(blind, looking, atol=1e-2)


def test_initial_second_order_belief_worked_example():
    """Our estimate of the partner's estimate of our belief right after reset."""
    params = guessing_game_spec().params

    np.testing.assert_allclose(initial_partner_belief(params, 2, ego_role=1), [1 / 4, 1 / 4, 1 / 2, 0], atol=1e-6)
    np.testing.assert_allclose(initial_partner_belief(params, 0, ego_role=1), [1 / 2, 1 / 4, 1 / 4, 0], atol=1e-6)

    second_order = initial_second_order_belief(params, 1, ego_role=0)
    np.testing.assert_allclose(second_order, [3 / 8, 1 / 4, 3 / 8, 0], atol=1e-6)


def test_impossible_observations_produce_nan():
    """An observation with zero likelihood under the belief must yield NaN loudly."""
    params = guessing_game_spec().params
    certain_of_0 = jnp.array([1.0, 0.0, 0.0, 0.0])
    wait = int(params.num_actions) - 1

    updated = update_ego_belief_given_joint_action(params, certain_of_0, 0, (wait, wait), ego_role=0)
    assert np.all(np.isnan(updated))

    updated = update_ego_belief(
        params,
        ego_belief=certain_of_0,
        ego_observation=0,
        ego_action=wait,
        predicted_partner_action=UNIFORM_ACTIONS,
        ego_role=0,
    )
    assert np.all(np.isnan(updated))

    estimate = update_partner_belief(
        params,
        ego_belief=certain_of_0,
        partner_belief=certain_of_0,
        ego_observation=0,
        ego_action=wait,
        predicted_partner_action=UNIFORM_ACTIONS,
        ego_role=0,
        partner_predicted_ego_action=UNIFORM_ACTIONS,
    )
    assert np.all(np.isnan(estimate))

    second_order = update_second_order_belief(
        params,
        ego_belief=certain_of_0,
        partner_belief=certain_of_0,
        second_order_belief=certain_of_0,
        ego_observation=0,
        ego_action=wait,
        predicted_partner_action=UNIFORM_ACTIONS,
        ego_role=0,
        partner_predicted_ego_action=UNIFORM_ACTIONS,
        second_order_partner_action=UNIFORM_ACTIONS,
    )
    assert np.all(np.isnan(second_order))

    assert np.all(np.isnan(initial_belief(params, 3, ego_role=0)))
    assert np.all(np.isnan(initial_partner_belief(params, 3, ego_role=0)))
    assert np.all(np.isnan(initial_second_order_belief(params, 3, ego_role=0)))


def test_contradictory_estimates_produce_nan():
    """A branch we find possible that is impossible from the partner's seat must yield NaN."""
    params = guessing_game_spec().params
    uniform_referent = jnp.array([1 / 3, 1 / 3, 1 / 3, 0.0])
    certain_of_2 = jnp.array([0.0, 0.0, 1.0, 0.0])
    wait = int(params.num_actions) - 1

    estimate = update_partner_belief(
        params,
        ego_belief=uniform_referent,
        partner_belief=certain_of_2,
        ego_observation=1,
        ego_action=wait,
        predicted_partner_action=UNIFORM_ACTIONS,
        ego_role=0,
        partner_predicted_ego_action=UNIFORM_ACTIONS,
    )
    assert np.all(np.isnan(estimate))


# --- Agreement with a brute-force Python-loop reference ----------------------------

S, A, O = 4, 3, 3  # states, actions, observations

RANDOM_CASES = list(itertools.product(range(4), [0, 1], [False, True]))
RANDOM_CASE_IDS = [f"seed{seed}-agent{ego_role}-{'traced' if traced else 'static'}" for seed, ego_role, traced in RANDOM_CASES]


@dataclasses.dataclass
class RandomCase:
    game_params: GameParams
    T: np.ndarray  # T[s, a0, a1, s']            (role order)
    O_joint: np.ndarray  # O[s', a0, a1, o0, o1]  (role order)
    prior: np.ndarray  # P0[s]
    policy_probs: object
    ego_belief: np.ndarray
    partner_belief: np.ndarray
    ego_observation: int
    ego_action: int
    partner_action: int
    partner_predicted_ego_action: np.ndarray
    second_order_belief: np.ndarray
    second_order_partner_action: np.ndarray
    ego_role: int
    traced: bool

    @property
    def partner_role(self):
        return 1 - self.ego_role

    def run(self, belief_function):
        if self.traced:
            return jax.jit(belief_function)(jnp.array(self.ego_role))
        return belief_function(self.ego_role)


def _random_simplex(rng, *shape):
    x = rng.random(shape) ** 3
    return x / x.sum(-1, keepdims=True)


def _random_case(seed, ego_role, traced):
    rng = np.random.default_rng(seed)
    T = _random_simplex(rng, S, A, A, S)
    O_joint = _random_simplex(rng, S, A, A, O * O).reshape(S, A, A, O, O)
    prior = _random_simplex(rng, S)
    game_params = GameParams(
        transition=jnp.array(T, dtype=jnp.float32),
        observation=jnp.array(O_joint, dtype=jnp.float32),
        reward=jnp.zeros((2, S, A, A, S)),
        num_actions=jnp.array(A),
        num_states=jnp.array(S),
        initial_state_distribution=jnp.array(prior, dtype=jnp.float32),
        terminal_mask=jnp.zeros(S),
    )
    W = rng.normal(size=(S, A))

    def policy_probs(belief_probs):
        z = np.exp(np.log(belief_probs + 1e-9) @ W)
        return z / z.sum()

    ego_observation, ego_action, partner_action = (int(x) for x in rng.integers([O, A, A]))
    return RandomCase(
        game_params=game_params,
        T=T,
        O_joint=O_joint,
        prior=prior,
        policy_probs=policy_probs,
        ego_belief=_random_simplex(rng, S),
        partner_belief=_random_simplex(rng, S),
        ego_observation=ego_observation,
        ego_action=ego_action,
        partner_action=partner_action,
        partner_predicted_ego_action=_random_simplex(rng, A),
        second_order_belief=_random_simplex(rng, S),
        second_order_partner_action=_random_simplex(rng, A),
        ego_role=ego_role,
        traced=traced,
    )


def _role_order(ego_role, ego_action, partner_action):
    return (ego_action, partner_action) if ego_role == 0 else (partner_action, ego_action)


def _predicted_prob(T, belief, joint_action, next_state):
    a0, a1 = joint_action
    return sum(T[s, a0, a1, next_state] * belief[s] for s in range(S))


def _own_observation_prob(O_joint, next_state, joint_action, ego_role, observation):
    a0, a1 = joint_action
    grid = O_joint[next_state, a0, a1]
    return grid[observation, :].sum() if ego_role == 0 else grid[:, observation].sum()


def _joint_observation_prob(O_joint, next_state, joint_action, ego_role, ego_observation, partner_observation):
    a0, a1 = joint_action
    grid = O_joint[next_state, a0, a1]
    return grid[ego_observation, partner_observation] if ego_role == 0 else grid[partner_observation, ego_observation]


def _normalized(v):
    return v / v.sum()


def _assert_close(got, want):
    np.testing.assert_allclose(np.asarray(got), want, atol=1e-5)


def _reference_branch_weights(c, updater_role, updater_belief, updater_observation, updater_action, partner_action_probs):
    weights = np.zeros((A, O))
    for partner_action in range(A):
        joint_action = _role_order(updater_role, updater_action, partner_action)
        for partner_observation in range(O):
            weights[partner_action, partner_observation] = partner_action_probs[partner_action] * sum(
                _predicted_prob(c.T, updater_belief, joint_action, next_state)
                * _joint_observation_prob(c.O_joint, next_state, joint_action, updater_role, updater_observation, partner_observation)
                for next_state in range(S)
            )
    return weights


def _reference_partner_update(
    c, updater_role, updater_belief, partner_belief, updater_observation, updater_action, partner_action_probs, updater_action_as_partner_predicts
):
    partner_role = 1 - updater_role
    weights = _reference_branch_weights(c, updater_role, updater_belief, updater_observation, updater_action, partner_action_probs)
    mixture = np.zeros(S)
    for partner_action in range(A):
        for partner_observation in range(O):
            partner_posterior = np.zeros(S)
            for h in range(A):
                hypothetical_joint_action = _role_order(updater_role, h, partner_action)
                for next_state in range(S):
                    partner_posterior[next_state] += (
                        updater_action_as_partner_predicts[h]
                        * _predicted_prob(c.T, partner_belief, hypothetical_joint_action, next_state)
                        * _own_observation_prob(c.O_joint, next_state, hypothetical_joint_action, partner_role, partner_observation)
                    )
            mixture += weights[partner_action, partner_observation] * _normalized(partner_posterior)
    return _normalized(mixture)


def _reference_initial_partner_belief(c, updater_role, updater_observation):
    reset_action = (0, 0)
    mixture = np.zeros(S)
    for partner_observation in range(O):
        weight = sum(
            c.prior[state] * _joint_observation_prob(c.O_joint, state, reset_action, updater_role, updater_observation, partner_observation)
            for state in range(S)
        )
        partner_posterior = np.array(
            [c.prior[state] * _own_observation_prob(c.O_joint, state, reset_action, 1 - updater_role, partner_observation) for state in range(S)]
        )
        if weight > 0:
            mixture += weight * _normalized(partner_posterior)
    return _normalized(mixture)


@pytest.mark.parametrize("seed, ego_role, traced", RANDOM_CASES, ids=RANDOM_CASE_IDS)
def test_update_ego_belief_given_joint_action_matches_reference(seed, ego_role, traced):
    c = _random_case(seed, ego_role, traced)
    joint_action = _role_order(c.ego_role, c.ego_action, c.partner_action)

    want = np.zeros(S)
    for next_state in range(S):
        want[next_state] = _own_observation_prob(c.O_joint, next_state, joint_action, c.ego_role, c.ego_observation) * _predicted_prob(
            c.T, c.ego_belief, joint_action, next_state
        )

    got = c.run(
        lambda ego_role: update_ego_belief_given_joint_action(
            c.game_params, jnp.array(c.ego_belief), c.ego_observation, joint_action, ego_role=ego_role
        )
    )
    _assert_close(got, _normalized(want))


@pytest.mark.parametrize("seed, ego_role, traced", RANDOM_CASES, ids=RANDOM_CASE_IDS)
def test_update_ego_belief_matches_reference(seed, ego_role, traced):
    c = _random_case(seed, ego_role, traced)
    partner_action_probs = c.policy_probs(c.partner_belief)

    want = np.zeros(S)
    for partner_action in range(A):
        joint_action = _role_order(c.ego_role, c.ego_action, partner_action)
        for next_state in range(S):
            want[next_state] += (
                partner_action_probs[partner_action]
                * _own_observation_prob(c.O_joint, next_state, joint_action, c.ego_role, c.ego_observation)
                * _predicted_prob(c.T, c.ego_belief, joint_action, next_state)
            )

    got = c.run(
        lambda ego_role: update_ego_belief(
            c.game_params,
            ego_belief=jnp.array(c.ego_belief),
            ego_observation=c.ego_observation,
            ego_action=c.ego_action,
            predicted_partner_action=jnp.array(partner_action_probs),
            ego_role=ego_role,
        )
    )
    _assert_close(got, _normalized(want))


@pytest.mark.parametrize("seed, ego_role, traced", RANDOM_CASES, ids=RANDOM_CASE_IDS)
def test_initial_belief_matches_reference(seed, ego_role, traced):
    c = _random_case(seed, ego_role, traced)
    reset_action = (0, 0)

    want = np.zeros(S)
    for state in range(S):
        want[state] = c.prior[state] * _own_observation_prob(c.O_joint, state, reset_action, c.ego_role, c.ego_observation)

    got = c.run(lambda ego_role: initial_belief(c.game_params, c.ego_observation, ego_role=ego_role))
    _assert_close(got, _normalized(want))


@pytest.mark.parametrize("seed, ego_role, traced", RANDOM_CASES, ids=RANDOM_CASE_IDS)
def test_initial_partner_belief_matches_reference(seed, ego_role, traced):
    c = _random_case(seed, ego_role, traced)
    want = _reference_initial_partner_belief(c, c.ego_role, c.ego_observation)
    got = c.run(lambda ego_role: initial_partner_belief(c.game_params, c.ego_observation, ego_role=ego_role))
    _assert_close(got, want)


@pytest.mark.parametrize("seed, ego_role, traced", RANDOM_CASES, ids=RANDOM_CASE_IDS)
def test_update_partner_belief_matches_reference(seed, ego_role, traced):
    c = _random_case(seed, ego_role, traced)
    partner_action_probs = c.policy_probs(c.partner_belief)
    want = _reference_partner_update(
        c, c.ego_role, c.ego_belief, c.partner_belief, c.ego_observation, c.ego_action, partner_action_probs, c.partner_predicted_ego_action
    )

    got = c.run(
        lambda ego_role: update_partner_belief(
            c.game_params,
            ego_belief=jnp.array(c.ego_belief),
            partner_belief=jnp.array(c.partner_belief),
            ego_observation=c.ego_observation,
            ego_action=c.ego_action,
            predicted_partner_action=jnp.array(partner_action_probs),
            ego_role=ego_role,
            partner_predicted_ego_action=jnp.array(c.partner_predicted_ego_action),
        )
    )
    _assert_close(got, want)


@pytest.mark.parametrize("seed, ego_role, traced", RANDOM_CASES, ids=RANDOM_CASE_IDS)
def test_initial_second_order_belief_matches_reference(seed, ego_role, traced):
    c = _random_case(seed, ego_role, traced)
    reset_action = (0, 0)

    want = np.zeros(S)
    for partner_observation in range(O):
        weight = sum(
            c.prior[state] * _joint_observation_prob(c.O_joint, state, reset_action, c.ego_role, c.ego_observation, partner_observation)
            for state in range(S)
        )
        want += weight * _reference_initial_partner_belief(c, c.partner_role, partner_observation)

    got = c.run(lambda ego_role: initial_second_order_belief(c.game_params, c.ego_observation, ego_role=ego_role))
    _assert_close(got, _normalized(want))


@pytest.mark.parametrize("seed, ego_role, traced", RANDOM_CASES, ids=RANDOM_CASE_IDS)
def test_update_second_order_belief_matches_reference(seed, ego_role, traced):
    c = _random_case(seed, ego_role, traced)
    partner_action_probs = c.policy_probs(c.partner_belief)

    weights = _reference_branch_weights(c, c.ego_role, c.ego_belief, c.ego_observation, c.ego_action, partner_action_probs)
    want = np.zeros(S)
    for partner_action in range(A):
        for partner_observation in range(O):
            their_estimate_of_us = _reference_partner_update(
                c,
                c.partner_role,
                c.partner_belief,
                c.second_order_belief,
                partner_observation,
                partner_action,
                c.partner_predicted_ego_action,
                c.second_order_partner_action,
            )
            want += weights[partner_action, partner_observation] * their_estimate_of_us

    got = c.run(
        lambda ego_role: update_second_order_belief(
            c.game_params,
            ego_belief=jnp.array(c.ego_belief),
            partner_belief=jnp.array(c.partner_belief),
            second_order_belief=jnp.array(c.second_order_belief),
            ego_observation=c.ego_observation,
            ego_action=c.ego_action,
            predicted_partner_action=jnp.array(partner_action_probs),
            ego_role=ego_role,
            partner_predicted_ego_action=jnp.array(c.partner_predicted_ego_action),
            second_order_partner_action=jnp.array(c.second_order_partner_action),
        )
    )
    _assert_close(got, _normalized(want))
