"""Generalized Advantage Estimation (GAE) on the staged env, one decision stream at a time.

A library for ``CommunicationModel.update`` implementations: a model holds a ``GAEConfig``
and calls ``utterance_gae`` / ``belief_gae`` (or ``masked_gae`` directly) once per network
it trains with RL, on decision masks trimmed by ``in_completed_episode``.

Truncation: train on completed episodes only
--------------------------------------------
A rollout almost always ends partway through an episode, and the decisions in that
unfinished episode have returns the rollout never sees. Rather than bootstrap them, we
drop them: ``in_completed_episode`` keeps only the steps up to and including the rollout's
last episode boundary, and the model trains on those alone. Every kept decision's return
is then fully observed, so GAE needs no bootstrap value and is exact for every agent,
whichever stage the rollout ends on.

Semi-MDP GAE & Discount Modes (``per_step`` vs. ``per_act``)
------------------------------------------------------------
``SignificationEnv`` steps one communicative stage at a time (``UTTERANCE_STAGE`` or
``BELIEF_STAGE``). Communication-only stages emit ``reward = 0.0`` and ``acted = False``;
the final belief stage of a block steps the underlying games, emitting the game reward,
``acted = True``, and ``done = True`` if the episode horizon was reached.

An agent in a population only decides on its ``active`` stages. ``GAEConfig.discount_mode``
selects how ``gamma`` discounts across stages:

  * ``"per_step"`` (default): ``gamma`` ticks on **every** env stage (each utterance and
    belief step discounts future rewards/values by ``gamma``).
  * ``"per_act"``: ``gamma`` ticks only after stages where the underlying games stepped
    (``acted == True``); internal communication stages within a block use factor ``1.0``.

In both modes, episode boundaries (``done == True``) zero the discount factor so values
and rewards never leak across episodes. On inactive stages, each agent accumulates its
inter-decision return ``r_between`` and discount ``disc_between`` backward toward its
preceding active decision, where they fold into the TD residual ``delta`` and GAE trace.

Advantages/targets are meaningful only where ``active``; elsewhere advantages are ``0.0``
and targets must be masked out in the loss with the same ``active`` mask.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp

from signification.env import BELIEF_STAGE, UTTERANCE_STAGE

if TYPE_CHECKING:
    from agents.communication_model import Trajectory

DiscountMode = Literal["per_step", "per_act"]


@dataclasses.dataclass(frozen=True)
class GAEConfig:
    """GAE hyperparameters and staged discounting mode.

    No ``build()``: pure data read straight by ``masked_gae`` / ``utterance_gae`` / ``belief_gae``.

    Fields:
        gamma: Discount factor in ``[0, 1]``.
        gae_lambda: GAE trace decay parameter in ``[0, 1]``.
        discount_mode: ``"per_step"`` discounts by ``gamma`` on every env stage;
            ``"per_act"`` discounts by ``gamma`` only on ``acted`` stages (``1.0`` on
            communication-only stages). Episode boundaries (``done``) zero both.
    """

    gamma: float = 0.99
    gae_lambda: float = 0.95
    discount_mode: DiscountMode = "per_step"


def in_completed_episode(dones):
    """``[num_steps]`` bool: the steps at or before the rollout's last episode boundary,
    i.e. those whose episode ends within the rollout. ``dones`` is ``[num_steps]``."""
    return jax.lax.cummax(dones.astype(jnp.int32), axis=0, reverse=True).astype(bool)


def decision_masks(trajectory: Trajectory):
    """``(utterance_decisions, belief_decisions)``, each ``[num_steps, num_agents]`` bool:
    speakers on utterance stages and listeners on belief stages, within completed episodes."""
    acting = trajectory.acting & in_completed_episode(trajectory.done)[:, None]
    stage = trajectory.stage[:, None]
    return (stage == UTTERANCE_STAGE) & acting, (stage == BELIEF_STAGE) & acting


def masked_gae(values, rewards, dones, acted, active, config: GAEConfig = GAEConfig()):
    """Semi-MDP GAE over a staged rollout, accruing decisions on ``active`` steps.

    Args (all leading axis ``[num_steps]``):
        values:  ``[num_steps, num_agents]`` value estimate per step.
        rewards: ``[num_steps, num_agents]`` stage reward (game reward on act stages, 0.0 otherwise).
        dones:   ``[num_steps]`` episode-boundary flag (bool or 0/1 float).
        acted:   ``[num_steps]`` bool -- whether the underlying games stepped on this stage.
        active:  ``[num_steps, num_agents]`` bool -- decisions for this population, within
                 ``in_completed_episode``.
        config:  ``GAEConfig(gamma, gae_lambda, discount_mode)``.

    Returns ``(advantages, targets)``, each ``[num_steps, num_agents]``.
    """
    dones = dones.astype(values.dtype)
    if config.discount_mode == "per_step":
        base_disc = jnp.full_like(dones, config.gamma)
    elif config.discount_mode == "per_act":
        base_disc = jnp.where(acted.astype(bool), config.gamma, 1.0)
    else:
        raise ValueError(f"Unknown discount_mode: {config.discount_mode!r}")
    step_discounts = base_disc * (1.0 - dones)

    def _step(carry, transition):
        r_between, disc_between, next_value, gae = carry
        value, reward, post_step_disc, is_decision = transition

        step_r = reward + post_step_disc * r_between
        step_disc = post_step_disc * disc_between

        delta = step_r + step_disc * next_value - value
        new_gae = delta + step_disc * config.gae_lambda * gae

        r_between = jnp.where(is_decision, 0.0, step_r)
        disc_between = jnp.where(is_decision, 1.0, step_disc)
        next_value = jnp.where(is_decision, value, next_value)
        gae = jnp.where(is_decision, new_gae, gae)
        advantage = jnp.where(is_decision, new_gae, 0.0)
        return (r_between, disc_between, next_value, gae), advantage

    zeros = jnp.zeros_like(values[0])
    init_carry = (zeros, jnp.ones_like(values[0]), zeros, zeros)
    _, advantages = jax.lax.scan(
        _step,
        init_carry,
        (values, rewards, step_discounts, active),
        reverse=True,
    )
    return advantages, advantages + values


def utterance_gae(values, trajectory: Trajectory, config: GAEConfig = GAEConfig()):
    """``(advantages, targets)`` for speaker decisions (utterance stages) in completed episodes."""
    utterance_decisions, _ = decision_masks(trajectory)
    return masked_gae(values, trajectory.reward, trajectory.done, trajectory.acted, utterance_decisions, config)


def belief_gae(values, trajectory: Trajectory, config: GAEConfig = GAEConfig()):
    """``(advantages, targets)`` for listener decisions (belief stages) in completed episodes."""
    _, belief_decisions = decision_masks(trajectory)
    return masked_gae(values, trajectory.reward, trajectory.done, trajectory.acted, belief_decisions, config)
