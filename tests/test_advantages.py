"""Tests for the staged semi-MDP GAE helpers (agents/rl/advantages.py).

Covers both ``discount_mode="per_step"`` and ``discount_mode="per_act"`` across single-round
schedules, episode boundaries, cut-off rollout trimming, per-agent decision masking,
multi-round blocks (``a_to_b_thrice``), alternating-speaker blocks, and early-terminated games.

Run with::

    uv run pytest tests/test_advantages.py
"""

import jax.numpy as jnp
import numpy as np
import pytest

from agents.communication_model import Trajectory
from agents.rl.advantages import GAEConfig, belief_gae, decision_masks, masked_gae, utterance_gae
from signification.env import BELIEF_STAGE, UTTERANCE_STAGE

GAMMA = 0.9
LAM = 0.8
MODES = ("per_step", "per_act")


def _cfg(mode="per_step", gamma=GAMMA, lam=LAM) -> GAEConfig:
    return GAEConfig(gamma=gamma, gae_lambda=lam, discount_mode=mode)


def _make_trajectory(stage, reward, done, acting=None, acted=None):
    """Build a Trajectory; defaults ``acting`` to all-True and ``acted`` to belief stages."""
    stage = np.asarray(stage)
    acting = np.ones(np.shape(reward), dtype=bool) if acting is None else np.asarray(acting, dtype=bool)
    acted = (stage == BELIEF_STAGE) if acted is None else np.asarray(acted, dtype=bool)
    return Trajectory(
        stage=jnp.asarray(stage),
        acting=jnp.asarray(acting),
        acted=jnp.asarray(acted),
        reward=jnp.asarray(reward, dtype=jnp.float32),
        done=jnp.asarray(done, dtype=bool),
        record=(),
    )


def _compute_both(trajectory, belief_value, utterance_value, config: GAEConfig):
    bel_adv, bel_tgt = belief_gae(jnp.asarray(belief_value, dtype=jnp.float32), trajectory, config)
    utt_adv, utt_tgt = utterance_gae(jnp.asarray(utterance_value, dtype=jnp.float32), trajectory, config)
    return utt_adv, utt_tgt, bel_adv, bel_tgt


def _semi_mdp_oracle_for_agent(values_1d, rewards_1d, dones_1d, acted_1d, decision_indices, config: GAEConfig):
    """Exact semi-MDP GAE along a single agent's explicit list of decision timesteps."""
    T = len(values_1d)
    out = np.zeros(T, dtype=np.float64)
    boundaries = np.flatnonzero(dones_1d)
    if len(boundaries) == 0:
        return out
    horizon = boundaries[-1] + 1
    decisions = [t for t in decision_indices if t < horizon]
    if not decisions:
        return out

    next_val = 0.0
    next_gae = 0.0
    for idx in reversed(range(len(decisions))):
        t_start = decisions[idx]
        t_stop = decisions[idx + 1] if idx + 1 < len(decisions) else horizon
        acc_r = 0.0
        acc_disc = 1.0
        for s in range(t_start, t_stop):
            acc_r += acc_disc * rewards_1d[s]
            if dones_1d[s]:
                acc_disc = 0.0
                break
            if config.discount_mode == "per_step" or acted_1d[s]:
                acc_disc *= config.gamma
        delta = acc_r + acc_disc * next_val - values_1d[t_start]
        gae = delta + acc_disc * config.gae_lambda * next_gae
        out[t_start] = gae
        next_val = values_1d[t_start]
        next_gae = gae
    return out


def _oracle(trajectory, belief_value, utterance_value, config: GAEConfig):
    stage = np.asarray(trajectory.stage)
    acting = np.asarray(trajectory.acting)
    acted = np.asarray(trajectory.acted)
    reward = np.asarray(trajectory.reward)
    done = np.asarray(trajectory.done)
    num_steps, num_agents = reward.shape

    utt_adv = np.zeros((num_steps, num_agents))
    bel_adv = np.zeros((num_steps, num_agents))
    for i in range(num_agents):
        utt_idx = [t for t in range(num_steps) if stage[t] == UTTERANCE_STAGE and acting[t, i]]
        bel_idx = [t for t in range(num_steps) if stage[t] == BELIEF_STAGE and acting[t, i]]
        utt_adv[:, i] = _semi_mdp_oracle_for_agent(utterance_value[:, i], reward[:, i], done, acted, utt_idx, config)
        bel_adv[:, i] = _semi_mdp_oracle_for_agent(belief_value[:, i], reward[:, i], done, acted, bel_idx, config)
    return utt_adv, bel_adv


@pytest.mark.parametrize("mode", MODES)
def test_staged_gae_matches_oracle_one_episode(mode):
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 3)
    num_agents = 2
    reward = np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 0.0], [0.5, 2.0], [0.0, 0.0], [3.0, 1.0]])
    done = np.array([0, 0, 0, 0, 0, 1], dtype=bool)
    rng = np.random.default_rng(0)
    belief_value = rng.normal(size=(6, num_agents))
    utterance_value = rng.normal(size=(6, num_agents))
    cfg = _cfg(mode)

    tr = _make_trajectory(stage, reward, done)
    utt_adv, _, bel_adv, _ = _compute_both(tr, belief_value, utterance_value, cfg)
    exp_utt, exp_bel = _oracle(tr, belief_value, utterance_value, cfg)

    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_staged_gae_respects_episode_boundary(mode):
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 3)
    reward = np.array([[0.0], [1.0], [0.0], [2.0], [0.0], [3.0]])
    done = np.array([0, 1, 0, 0, 0, 1], dtype=bool)
    rng = np.random.default_rng(1)
    belief_value = rng.normal(size=(6, 1))
    utterance_value = rng.normal(size=(6, 1))
    cfg = _cfg(mode)

    tr = _make_trajectory(stage, reward, done)
    utt_adv, _, bel_adv, _ = _compute_both(tr, belief_value, utterance_value, cfg)
    exp_utt, exp_bel = _oracle(tr, belief_value, utterance_value, cfg)

    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)


def test_targets_are_advantage_plus_value():
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE])
    reward = np.array([[0.0], [1.0], [0.0], [2.0]])
    done = np.array([0, 0, 0, 1], dtype=bool)
    belief_value = np.array([[0.1], [0.2], [0.3], [0.4]])
    utterance_value = np.array([[0.5], [0.6], [0.7], [0.8]])

    utt_adv, utt_tgt, bel_adv, bel_tgt = _compute_both(
        _make_trajectory(stage, reward, done), belief_value, utterance_value, _cfg()
    )
    np.testing.assert_allclose(np.asarray(bel_tgt), np.asarray(bel_adv) + belief_value, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_tgt), np.asarray(utt_adv) + utterance_value, rtol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_the_cut_off_episode_is_trimmed(mode):
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 4)
    num_agents = 2
    rng = np.random.default_rng(2)
    reward = rng.normal(size=(8, num_agents)) * (stage == BELIEF_STAGE)[:, None]
    done = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=bool)
    belief_value = rng.normal(size=(8, num_agents))
    utterance_value = rng.normal(size=(8, num_agents))
    cfg = _cfg(mode)

    tr = _make_trajectory(stage, reward, done)
    utt_adv, _, bel_adv, _ = _compute_both(tr, belief_value, utterance_value, cfg)
    exp_utt, exp_bel = _oracle(tr, belief_value, utterance_value, cfg)

    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(bel_adv)[4:], 0.0)
    np.testing.assert_array_equal(np.asarray(utt_adv)[4:], 0.0)
    for mask in decision_masks(tr):
        assert np.asarray(mask)[:4].any() and not np.asarray(mask)[4:].any()


def test_a_rollout_with_no_boundary_trains_on_nothing():
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 2)
    tr = _make_trajectory(stage, np.ones((4, 1)), np.zeros(4, dtype=bool))
    for mask in decision_masks(tr):
        assert not np.asarray(mask).any()


@pytest.mark.parametrize("mode", MODES)
def test_agents_are_masked_to_their_own_decisions(mode):
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 3)
    reward = np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 0.0], [0.5, 2.0], [0.0, 0.0], [3.0, 1.0]])
    done = np.array([0, 0, 0, 0, 0, 1], dtype=bool)
    is_utterance = stage == UTTERANCE_STAGE
    acting = np.stack([is_utterance, ~is_utterance], axis=1)
    rng = np.random.default_rng(3)
    belief_value = rng.normal(size=(6, 2))
    utterance_value = rng.normal(size=(6, 2))
    belief_value[:, 0] = utterance_value[:, 1] = 1e6
    cfg = _cfg(mode)

    tr = _make_trajectory(stage, reward, done, acting=acting)
    utt_adv, _, bel_adv, _ = _compute_both(tr, belief_value, utterance_value, cfg)
    exp_utt, exp_bel = _oracle(tr, belief_value, utterance_value, cfg)

    np.testing.assert_array_equal(np.asarray(bel_adv)[:, 0], 0.0)
    np.testing.assert_array_equal(np.asarray(utt_adv)[:, 1], 0.0)
    np.testing.assert_allclose(np.asarray(bel_adv)[:, 1], exp_bel[:, 1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv)[:, 0], exp_utt[:, 0], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_multi_round_schedule_propagates_act_reward_to_all_rounds(mode):
    """a_to_b_thrice: 3 rounds (6 stages) per block, act only on stage 5 and stage 11.
    Every round's speaker and listener decision receives a finite, non-zero GAE signal."""
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 6)  # 2 blocks of 3 rounds = 12 stages
    acted = np.zeros(12, dtype=bool)
    acted[[5, 11]] = True
    done = np.zeros(12, dtype=bool)
    done[11] = True

    is_utterance = stage == UTTERANCE_STAGE
    acting = np.stack([is_utterance, ~is_utterance], axis=1)  # agent 0 speaks, agent 1 listens
    reward = np.zeros((12, 2))
    reward[5] = [1.0, 1.0]
    reward[11] = [-0.5, -0.5]

    rng = np.random.default_rng(4)
    belief_value = rng.normal(size=(12, 2))
    utterance_value = rng.normal(size=(12, 2))
    cfg = _cfg(mode)

    tr = _make_trajectory(stage, reward, done, acting=acting, acted=acted)
    utt_adv, _, bel_adv, _ = _compute_both(tr, belief_value, utterance_value, cfg)
    exp_utt, exp_bel = _oracle(tr, belief_value, utterance_value, cfg)

    assert np.isfinite(utt_adv).all() and np.isfinite(bel_adv).all()
    assert np.all(np.abs(np.asarray(utt_adv)[0::2, 0]) > 1e-3), "all 6 speaker rounds received signal"
    assert np.all(np.abs(np.asarray(bel_adv)[1::2, 1]) > 1e-3), "all 6 listener rounds received signal"
    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)


def test_exact_closed_form_returns_per_step_vs_per_act():
    """Verify exact Monte Carlo returns (V=0, lambda=1) at every step 0..11 of a 2-block
    a_to_b_thrice episode (r_0 at step 5, r_1 at step 11, done at step 11)."""
    r0, r1, g = 2.0, 0.5, 0.9
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 6)
    acted = np.zeros(12, dtype=bool)
    acted[[5, 11]] = True
    done = np.zeros(12, dtype=bool)
    done[11] = True
    is_utterance = stage == UTTERANCE_STAGE
    acting = np.stack([is_utterance, ~is_utterance], axis=1)
    reward = np.zeros((12, 2))
    reward[5] = r0
    reward[11] = r1
    zeros_v = np.zeros((12, 2))
    tr = _make_trajectory(stage, reward, done, acting=acting, acted=acted)

    # Combine speaker col 0 (even steps) and listener col 1 (odd steps) into one 12-step vector.
    utt_act, _, bel_act, _ = _compute_both(tr, zeros_v, zeros_v, GAEConfig(g, 1.0, "per_act"))
    returns_per_act = np.where(is_utterance, np.asarray(utt_act)[:, 0], np.asarray(bel_act)[:, 1])
    np.testing.assert_allclose(returns_per_act, [r0 + g * r1] * 6 + [r1] * 6, rtol=1e-6)

    utt_step, _, bel_step, _ = _compute_both(tr, zeros_v, zeros_v, GAEConfig(g, 1.0, "per_step"))
    returns_per_step = np.where(is_utterance, np.asarray(utt_step)[:, 0], np.asarray(bel_step)[:, 1])
    expected_per_step = [
        *(g ** (5 - t) * r0 + g ** (11 - t) * r1 for t in range(6)),
        *(g ** (11 - t) * r1 for t in range(6, 12)),
    ]
    np.testing.assert_allclose(returns_per_step, expected_per_step, rtol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_alternating_speakers_accumulate_rewards_across_inactive_stages(mode):
    """Two-round alternating block: round 0 is A->B (stages 0, 1), round 1 is B->A
    (stages 2, 3, act on stage 3)."""
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 4)
    acted = np.array([False, False, False, True, False, False, False, True])
    done = np.array([False, False, False, True, False, False, False, True])
    acting = np.array([
        [True, False],   # stage 0: A speaks
        [False, True],   # stage 1: B listens
        [False, True],   # stage 2: B speaks
        [True, False],   # stage 3: A listens + ACT (ep 0 ends)
        [True, False],   # stage 4: A speaks
        [False, True],   # stage 5: B listens
        [False, True],   # stage 6: B speaks
        [True, False],   # stage 7: A listens + ACT (ep 1 ends)
    ])
    reward = np.zeros((8, 2))
    reward[3] = [2.0, 2.0]
    reward[7] = [-1.0, -1.0]

    zeros_v = np.zeros((8, 2))
    cfg = _cfg(mode)
    tr = _make_trajectory(stage, reward, done, acting=acting, acted=acted)
    utt_adv, _, bel_adv, _ = _compute_both(tr, zeros_v, zeros_v, cfg)
    exp_utt, exp_bel = _oracle(tr, zeros_v, zeros_v, cfg)

    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    disc_step = GAMMA if mode == "per_step" else 1.0
    np.testing.assert_allclose(utt_adv[0, 0], (disc_step ** 3) * 2.0, rtol=1e-6)
    np.testing.assert_allclose(bel_adv[1, 1], (disc_step ** 2) * 2.0, rtol=1e-6)
    np.testing.assert_allclose(utt_adv[2, 1], (disc_step ** 1) * 2.0, rtol=1e-6)
    np.testing.assert_allclose(bel_adv[3, 0], 2.0, rtol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_early_terminated_game_stops_acting_and_does_not_bootstrap_next_episode(mode):
    """Game solves on Act 0 (stage 1, reward +1.0) of a 3-act episode (done at stage 5), so
    ``acting`` is False on stages 2..5, then Episode 1 runs stages 6..7 (done at stage 7,
    huge value 100.0). Neither the speaker at stage 0 nor the listener at stage 1 bootstraps
    from Episode 1."""
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 4)
    acted = stage == BELIEF_STAGE
    done = np.array([False, False, False, False, False, True, False, True])
    acting = np.array([
        [True, False],   # stage 0: ep 0, act 0 speaker
        [False, True],   # stage 1: ep 0, act 0 listener (solves game!)
        [False, False],  # stage 2: ep 0, act 1 (game already terminal)
        [False, False],  # stage 3: ep 0, act 1 (game already terminal)
        [False, False],  # stage 4: ep 0, act 2 (game already terminal)
        [False, False],  # stage 5: ep 0, act 2 (game already terminal; done=True)
        [True, False],   # stage 6: ep 1, act 0 speaker
        [False, True],   # stage 7: ep 1, act 0 listener (done=True)
    ])
    reward = np.zeros((8, 2))
    reward[1] = [1.0, 1.0]
    reward[7] = [-5.0, -5.0]
    values = np.zeros((8, 2))
    values[0, 0] = 0.25
    values[1, 1] = 0.40
    values[6:] = 100.0  # Episode 1 values must never leak across done[5] into stages 0..1

    cfg = _cfg(mode)
    tr = _make_trajectory(stage, reward, done, acting=acting, acted=acted)
    utt_adv, _, bel_adv, _ = _compute_both(tr, values, values, cfg)
    exp_utt, exp_bel = _oracle(tr, values, values, cfg)

    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    disc_step = GAMMA if mode == "per_step" else 1.0
    np.testing.assert_allclose(utt_adv[0, 0], disc_step * 1.0 - 0.25, atol=1e-6)
    np.testing.assert_allclose(bel_adv[1, 1], 1.0 - 0.40, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(utt_adv)[2:6], 0.0)
    np.testing.assert_array_equal(np.asarray(bel_adv)[2:6], 0.0)


def test_invalid_discount_mode_raises():
    z = jnp.zeros((2, 1))
    b = jnp.ones((2, 1), dtype=bool)
    with pytest.raises(ValueError, match="Unknown discount_mode"):
        masked_gae(z, z, jnp.zeros(2), jnp.zeros(2, dtype=bool), b, GAEConfig(discount_mode="bogus"))  # type: ignore[arg-type]
