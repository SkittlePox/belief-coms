"""Generalized Advantage Estimation (GAE) on the staged env, one decision stream at a time.

A library for ``CommunicationModel.update`` implementations: a model calls ``masked_gae``
once per network it trains with RL, on decision masks trimmed by ``in_completed_episode``.

Truncation: train on completed episodes only
--------------------------------------------
A rollout almost always ends partway through an episode, and the decisions in that
unfinished episode have returns the rollout never sees. Rather than bootstrap them, we
drop them: ``in_completed_episode`` keeps only the steps up to and including the rollout's
last episode boundary, and the model trains on those alone. Every kept decision's return
is then fully observed, so GAE needs no bootstrap value (its running estimate starts at 0
past the last boundary) and the result is exact for every agent, whichever stage the
rollout ends on. The cost is that the trimmed steps are never trained on: the next rollout
picks the episode up after them. A rollout with no episode boundary trains on nothing.

Why this is not a plain single-stream GAE
------------------------------------------
The stacked env is *staged*: ``step_env`` strictly alternates UTTERANCE -> BELIEF ->
UTTERANCE -> ... and env reward is produced only on *act* steps (which are always belief
stages). So a network that decides on one stage decides only every other step, and its
reward may arrive on a different step from its decision:

  * A decision made on a BELIEF stage earns the act reward on that same step -- textbook
    GAE, just skipping the intervening utterance steps.
  * A decision made on an UTTERANCE stage earns its reward only on the *immediately
    following* belief stage. Strict U->B alternation guarantees that follower is exactly
    one step later, so ``from_next_step`` shifts the reward (and the ``done`` flag) one step
    earlier onto the decision step before running the same GAE.

``masked_gae`` runs one reverse scan over the full step axis but, for each agent, only
*emits* an advantage (and advances its bootstrap value) on that agent's ``active`` steps;
on the others it passes the agent's accumulator through untouched. That skipping is what
makes "decide every other step" (or every few rounds, or only when listening) behave like
a contiguous trajectory per agent.

Advantages/targets are only meaningful where ``active``; elsewhere they are zero
(advantage) / garbage (target) and MUST be masked out in the loss with the same mask.

Rewards and ``done`` flags on an agent's inactive steps are ignored, so this is exact only
when every reward and episode boundary lands on a step where the agent credited with it
decides. That holds when one role speaks throughout an episode (e.g. ``a_to_b``). Where
roles alternate within a block, a reward can land on the other role's step and is dropped
for this agent; crediting it means accumulating rewards across inactive steps, which needs
a number on every step (today non-act steps carry a NaN placeholder; B2 in
``docs/codebase_overview.md``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from agents.communication_model import Trajectory
from communication.stacked_signification_decpomdp import BELIEF_STAGE, UTTERANCE_STAGE


def in_completed_episode(dones):
    """``[num_steps]`` bool: the steps at or before the rollout's last episode boundary,
    i.e. those whose episode ends within the rollout. ``dones`` is ``[num_steps]``.

    The steps after the last boundary belong to an episode the rollout cuts off; see the
    module docstring.
    """
    return jax.lax.cummax(dones.astype(jnp.int32), axis=0, reverse=True).astype(bool)


def decision_masks(trajectory: Trajectory):
    """``(utterance_decisions, belief_decisions)``, each ``[num_steps, num_agents]`` bool:
    the speakers on utterance stages and the listeners on belief stages, in episodes that
    end within the rollout (see ``in_completed_episode``)."""
    acting = trajectory.acting & in_completed_episode(trajectory.done)[:, None]
    stage = trajectory.stage[:, None]
    return (stage == UTTERANCE_STAGE) & acting, (stage == BELIEF_STAGE) & acting


def masked_gae(values, rewards, dones, active, gamma, gae_lambda):
    """GAE over the full step axis, accruing only on ``active`` steps.

    Args (all leading axis ``[num_steps]``):
        values:  ``[num_steps, num_agents]`` the network's value estimate per step.
        rewards: ``[num_steps, num_agents]`` reward credited to the network per step.
        dones:   ``[num_steps]`` episode-boundary flag (float 0/1) aligned to ``rewards``.
        active:  ``[num_steps, num_agents]`` bool -- the (step, agent) pairs where the agent
                 actually decided for this network, within ``in_completed_episode``.

    There is no bootstrap value: past the last boundary every agent's running estimate is
    0, which is exact only because ``active`` excludes the cut-off episode.

    Where inactive, the agent's carry (running gae + next bootstrap value) is passed through
    unchanged and a zero advantage is emitted, so each agent's consecutive decisions
    compose as one trajectory. Returns ``(advantages, targets)``, each
    ``[num_steps, num_agents]``.
    """

    def _step(carry, transition):
        gae, next_value = carry
        value, reward, done, act = transition
        cont = 1.0 - done  # stop bootstrapping across an episode boundary
        delta = reward + gamma * next_value * cont - value
        new_gae = delta + gamma * gae_lambda * cont * gae
        # Only advance each agent's accumulator / bootstrap value on its own decisions.
        gae = jnp.where(act, new_gae, gae)
        next_value = jnp.where(act, value, next_value)
        advantage = jnp.where(act, new_gae, 0.0)
        return (gae, next_value), advantage

    _, advantages = jax.lax.scan(
        _step,
        (jnp.zeros_like(values[0]), jnp.zeros_like(values[0])),
        (values, rewards, dones, active),
        reverse=True,
    )
    return advantages, advantages + values


def from_next_step(x):
    """Shift a per-step array one step earlier along axis 0, so step t holds step t+1's
    value; the last step has no follower and gets zeros.

    For utterance-stage decisions, whose reward and ``done`` land on the following step. An
    utterance decision on the last step is never in a completed episode, so its zero is
    never used.
    """
    return jnp.concatenate([x[1:], jnp.zeros_like(x[:1])], axis=0)


def utterance_gae(values, trajectory: Trajectory, gamma: float, gae_lambda: float):
    """``(advantages, targets)`` for speaker decisions (utterance stages; reward and ``done``
    shifted from the following belief stage), masked to completed episodes."""
    utterance_decisions, _ = decision_masks(trajectory)
    done = trajectory.done.astype(trajectory.reward.dtype)
    return masked_gae(values, from_next_step(trajectory.reward), from_next_step(done), utterance_decisions, gamma, gae_lambda)


def belief_gae(values, trajectory: Trajectory, gamma: float, gae_lambda: float):
    """``(advantages, targets)`` for listener decisions (belief stages; reward and ``done``
    on the same step), masked to completed episodes."""
    _, belief_decisions = decision_masks(trajectory)
    done = trajectory.done.astype(trajectory.reward.dtype)
    return masked_gae(values, trajectory.reward, done, belief_decisions, gamma, gae_lambda)
