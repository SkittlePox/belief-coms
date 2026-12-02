"""Sanity checks for tests/signification_harness.py and a multi-episode rollout run through it."""

import numpy as np
import pytest

from signification_harness import Harness, padded_schedule_fn, partners, schedule, sentinel_utterances


def test_reset_shapes_and_fixed_pairs():
    h = Harness.build(num_agents=4)
    state, obs = h.reset(seed=0)
    S = h.env.belief_dim
    assert obs.beliefs.ego.shape == obs.beliefs.partner.shape == obs.beliefs.second_order.shape == (4, S)
    assert obs.heard_utterance.shape == (4, h.env.utterance_dim)
    assert obs.has_utterance.shape == (4,) and obs.has_utterance.dtype == np.bool_
    np.testing.assert_array_equal(partners(state), [1, 0, 3, 2])
    assert schedule(state) == (0, 0, 0, 0, 0, 0)


def test_sentinel_rows_are_distinct_and_nonzero():
    u = np.asarray(sentinel_utterances(4, 3))
    assert u.shape == (4, 3)
    np.testing.assert_array_equal(u[:, 0], [1, 2, 3, 4])
    assert (u == u[:, :1]).all()


def test_padded_schedule_keeps_real_round_count():
    s = padded_schedule_fn([[1, 0], [0, 1]], pad_to=4)(0)
    assert s.who_speaks.shape == (4, 2)
    assert int(s.num_rounds) == 2


@pytest.mark.parametrize("estimate_mode", ["oracle", "keep"])
def test_rollout_runs_and_keeps_beliefs_valid(estimate_mode):
    """A few episodes of passthrough driving: every stored belief stays a valid distribution."""
    h = Harness.build(scheme="a_to_b_thrice", num_agents=4, horizon=2, estimate_mode=estimate_mode)
    roll = h.rollout(seed=0, num_steps=6 * 5)  # 6 stages per a_to_b_thrice block, 5 blocks
    assert len(roll.states) == len(roll.obs) == 31
    assert len(roll.infos) == len(roll.dones) == len(roll.rewards) == len(roll.actions) == 30
    for state in roll.states:
        for b in state.beliefs:
            b = np.asarray(b)
            assert np.isfinite(b).all() and (b >= 0).all()
            np.testing.assert_allclose(b.sum(-1), 1.0, atol=1e-5)
    assert schedule(roll.states[-1])[5] >= 1
