"""Generalized Advantage Estimation (GAE) on the staged env, one decision stream at a time.

A library for ``CommunicationModel.update`` implementations: a model calls ``masked_gae``
once per network it trains with PPO.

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


def masked_gae(values, rewards, dones, active, last_value, gamma, gae_lambda):
    """GAE over the full step axis, accruing only on ``active`` steps.

    Args (all leading axis ``[num_steps]``):
        values:  ``[num_steps, num_agents]`` the network's value estimate per step.
        rewards: ``[num_steps, num_agents]`` reward credited to the network per step.
        dones:   ``[num_steps]`` episode-boundary flag (float 0/1) aligned to ``rewards``.
        active:  ``[num_steps, num_agents]`` bool -- the (step, agent) pairs where the agent
                 actually decided for this network.
        last_value: ``[num_agents]`` each agent's value at its next decision after the
                 rollout (0 treats the rollout's end as the episode's end).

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
        (jnp.zeros_like(last_value), last_value),
        (values, rewards, dones, active),
        reverse=True,
    )
    return advantages, advantages + values


def from_next_step(x):
    """Shift a per-step array one step earlier along axis 0, so step t holds step t+1's
    value; the last step has no follower and gets zeros (the bootstrap value covers it).

    For utterance-stage decisions, whose reward and ``done`` land on the following step.
    """
    return jnp.concatenate([x[1:], jnp.zeros_like(x[:1])], axis=0)
