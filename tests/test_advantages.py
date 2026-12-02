"""Tests for the staged GAE helpers (agents/rl/advantages.py).

Run with::

    uv run pytest tests/test_advantages.py

The oracle here is a plain contiguous GAE applied to each stage's *own* decision
substream (listeners on belief stages; speakers on utterance stages, with the reward
they earn taken from the following belief stage), over the steps up to the last episode
boundary. ``utterance_gae`` and ``belief_gae`` must match it on the decision steps and
emit zeros on the other stage's steps and after the last boundary.
"""

import jax.numpy as jnp
import numpy as np

from agents.communication_model import Trajectory
from agents.rl.advantages import belief_gae, decision_masks, utterance_gae
from communication.stacked_signification_decpomdp import BELIEF_STAGE, UTTERANCE_STAGE

GAMMA = 0.9
LAM = 0.8


def _vanilla_gae(values, rewards, dones, gamma, lam):
    """Textbook GAE over a contiguous trajectory that ends an episode. Arrays are
    ``[T, num_agents]``."""
    T = values.shape[0]
    advantages = np.zeros_like(values)
    gae = np.zeros(values.shape[1:])
    next_value = np.zeros(values.shape[1:])
    for t in reversed(range(T)):
        cont = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * cont - values[t]
        gae = delta + gamma * lam * cont * gae
        advantages[t] = gae
        next_value = values[t]
    return advantages


def _make_trajectory(stage, reward, done, acting=None):
    """A Trajectory; every agent acts on every step unless ``acting`` says otherwise."""
    acting = np.ones(np.shape(reward), dtype=bool) if acting is None else acting
    return Trajectory(stage=jnp.asarray(stage), acting=jnp.asarray(acting), reward=jnp.asarray(reward), done=jnp.asarray(done), record=())


def _compute_both(trajectory, belief_value, utterance_value):
    bel_adv, bel_tgt = belief_gae(jnp.asarray(belief_value), trajectory, GAMMA, LAM)
    utt_adv, utt_tgt = utterance_gae(jnp.asarray(utterance_value), trajectory, GAMMA, LAM)
    return utt_adv, utt_tgt, bel_adv, bel_tgt


def _oracle(stage, reward, done, belief_value, utterance_value):
    """Independent per-stage GAE by extracting each substream, scattering back.
    Steps after the last episode boundary are dropped (zero advantage)."""
    num_steps, num_agents = reward.shape
    belief_adv = np.zeros((num_steps, num_agents))
    utt_adv = np.zeros((num_steps, num_agents))
    boundaries = np.flatnonzero(done[:, 0])
    num_steps = boundaries[-1] + 1 if len(boundaries) else 0  # keep completed episodes only

    # Belief (listener): decisions on belief stages; reward/done on that same step.
    bel_idx = [t for t in range(num_steps) if stage[t] == BELIEF_STAGE]
    if bel_idx:
        sub = _vanilla_gae(belief_value[bel_idx], reward[bel_idx], done[bel_idx], GAMMA, LAM)
        for k, t in enumerate(bel_idx):
            belief_adv[t] = sub[k]

    # Utterance (speaker): decisions on utterance stages; reward/done taken from the
    # following step (guaranteed a belief stage by strict alternation, and inside the kept
    # steps, which end on a belief stage).
    utt_idx = [t for t in range(num_steps) if stage[t] == UTTERANCE_STAGE]
    if utt_idx:
        r = np.array([reward[t + 1] for t in utt_idx])
        d = np.array([done[t + 1] for t in utt_idx])
        sub = _vanilla_gae(utterance_value[utt_idx], r, d, GAMMA, LAM)
        for k, t in enumerate(utt_idx):
            utt_adv[t] = sub[k]

    return utt_adv, belief_adv


def test_staged_gae_matches_oracle_one_episode():
    # Stages strictly alternate U,B,U,B,U,B; reward only on belief (act) steps. The episode
    # ends on the last step, so nothing is trimmed.
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE])
    num_agents = 2
    reward = np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 0.0], [0.5, 2.0], [0.0, 0.0], [3.0, 1.0]])
    done = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    rng = np.random.default_rng(0)
    belief_value = rng.normal(size=(6, num_agents))
    utterance_value = rng.normal(size=(6, num_agents))

    utt_adv, _, bel_adv, _ = _compute_both(_make_trajectory(stage, reward, done), belief_value, utterance_value)
    done2 = np.repeat(done[:, None], num_agents, axis=1)
    exp_utt, exp_bel = _oracle(stage, reward, done2, belief_value, utterance_value)

    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)


def test_staged_gae_respects_episode_boundary():
    # A boundary on the middle belief step (t=1) must stop bootstrapping across it.
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE])
    num_agents = 1
    reward = np.array([[0.0], [1.0], [0.0], [2.0], [0.0], [3.0]])
    done = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    rng = np.random.default_rng(1)
    belief_value = rng.normal(size=(6, num_agents))
    utterance_value = rng.normal(size=(6, num_agents))

    utt_adv, _, bel_adv, _ = _compute_both(_make_trajectory(stage, reward, done), belief_value, utterance_value)
    done2 = np.repeat(done[:, None], num_agents, axis=1)
    exp_utt, exp_bel = _oracle(stage, reward, done2, belief_value, utterance_value)

    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)


def test_targets_are_advantage_plus_value():
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE])
    reward = np.array([[0.0], [1.0], [0.0], [2.0]])
    done = np.array([0.0, 0.0, 0.0, 1.0])
    belief_value = np.array([[0.1], [0.2], [0.3], [0.4]])
    utterance_value = np.array([[0.5], [0.6], [0.7], [0.8]])

    utt_adv, utt_tgt, bel_adv, bel_tgt = _compute_both(_make_trajectory(stage, reward, done), belief_value, utterance_value)
    np.testing.assert_allclose(np.asarray(bel_tgt), np.asarray(bel_adv) + belief_value, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_tgt), np.asarray(utt_adv) + utterance_value, rtol=1e-6)


def test_the_cut_off_episode_is_trimmed():
    """Steps after the rollout's last boundary belong to an episode it cuts off: they get
    zero advantages and are out of both decision masks, and the steps before them match the
    oracle on the completed episodes alone, as if the rollout had ended at the boundary."""
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 4)
    num_agents = 2
    rng = np.random.default_rng(2)
    reward = rng.normal(size=(8, num_agents)) * (stage == BELIEF_STAGE)[:, None]
    done = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])  # cut off: steps 4..7
    belief_value = rng.normal(size=(8, num_agents))
    utterance_value = rng.normal(size=(8, num_agents))

    trajectory = _make_trajectory(stage, reward, done)
    utt_adv, _, bel_adv, _ = _compute_both(trajectory, belief_value, utterance_value)
    done2 = np.repeat(done[:, None], num_agents, axis=1)
    exp_utt, exp_bel = _oracle(stage, reward, done2, belief_value, utterance_value)

    np.testing.assert_allclose(np.asarray(bel_adv), exp_bel, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv), exp_utt, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(bel_adv)[4:], 0.0)
    np.testing.assert_array_equal(np.asarray(utt_adv)[4:], 0.0)
    for mask in decision_masks(trajectory):
        assert np.asarray(mask)[:4].any() and not np.asarray(mask)[4:].any()


def test_a_rollout_with_no_boundary_trains_on_nothing():
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE] * 2)
    trajectory = _make_trajectory(stage, np.ones((4, 1)), np.zeros(4))
    for mask in decision_masks(trajectory):
        assert not np.asarray(mask).any()


def test_agents_are_masked_to_their_own_decisions():
    """Under a_to_b, agent 0 only speaks and agent 1 only listens. Each population's
    advantages are zero for the agent that never decides for it, and the other agent's
    match the oracle on its own substream, unaffected by the other's (garbage) values."""
    stage = np.array([UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE, UTTERANCE_STAGE, BELIEF_STAGE])
    reward = np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 0.0], [0.5, 2.0], [0.0, 0.0], [3.0, 1.0]])
    done = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    is_utterance = stage == UTTERANCE_STAGE
    acting = np.stack([is_utterance, ~is_utterance], axis=1)  # agent 0 speaks, agent 1 listens
    rng = np.random.default_rng(3)
    belief_value = rng.normal(size=(6, 2))
    utterance_value = rng.normal(size=(6, 2))
    belief_value[:, 0] = utterance_value[:, 1] = 1e6  # values of non-decisions must not leak in

    utt_adv, _, bel_adv, _ = _compute_both(_make_trajectory(stage, reward, done, acting), belief_value, utterance_value)
    done2 = np.repeat(done[:, None], 2, axis=1)
    exp_utt, exp_bel = _oracle(stage, reward, done2, belief_value, utterance_value)

    np.testing.assert_array_equal(np.asarray(bel_adv)[:, 0], 0.0)
    np.testing.assert_array_equal(np.asarray(utt_adv)[:, 1], 0.0)
    np.testing.assert_allclose(np.asarray(bel_adv)[:, 1], exp_bel[:, 1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(utt_adv)[:, 0], exp_utt[:, 0], rtol=1e-5, atol=1e-6)
