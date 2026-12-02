"""Batched population TrainState helpers + PPO loss and minibatched gradient steps.

A library for ``CommunicationModel.update`` implementations: a model initializes each
population with ``batched_train_states`` (or ``init_population`` for multi-network /
composite parameter trees) and calls ``update_population`` once per population it trains
with PPO, passing that population's rollout data and its advantages/targets
(``agents.rl.advantages``).

Independence & vmap
-------------------
Every agent has its own parameter tree (leading ``[num_agents]`` axis on the batched
``TrainState``), and IPPO trains each on its own trajectory column. So the per-agent loss +
gradient step (``_update_one_agent``) is written for a single agent and ``vmap``-ed over the
``num_agents`` axis; agent quantities, including the decision mask, sit on axis 1 of the
``[num_steps, num_agents, ...]`` rollout leaves (mapped with ``in_axes=1``).

Custom evaluation (composite actions, multi-network agents, auxiliary losses)
-----------------------------------------------------------------------------
Standard single-module ``(pi, value)`` agents omit ``eval_fn`` and use
``default_eval_fn(train_states.apply_fn)``. Models whose forward pass does not fit
``apply_fn(params, *net_inputs) -> (pi, value)`` -- e.g. ``L0PragmaticListener`` (two
parameter trees, composite ``(proposals, choice)`` actions, ``joint_log_prob``) or proposal
networks with a diversity regularizer -- supply ``eval_fn(params, net_inputs, actions) ->
PolicyEval(log_probs, values, entropy, aux_loss)``. Both ``net_inputs`` and ``actions`` may
be arbitrary pytrees whose array leaves carry leading ``[num_steps, num_agents, ...]`` axes.

Decision masking
----------------
An agent decides for a population only on some steps: its own stage, when the env reads its
row, and within completed episodes. We recompute on EVERY stored step (cheap, and keeps
shapes uniform) but the loss is a **masked mean** over just the agent's decisions -- the
same mask used to build its advantages. Entries off the mask are not guaranteed finite
(their targets are garbage; see ``agents.rl.advantages``), so floating-point recompute
leaves are ``nan_to_num``-ed before entering the graph (``0 * NaN = NaN`` would otherwise
poison gradients), while integer/boolean leaves (e.g. discrete choice indices) are left
untouched.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import Any, Callable, NamedTuple, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    """PPO hyperparameters.

    No ``build()``: pure data read straight by ``update_population``.
    """

    clip_eps: float = 0.2  # PPO surrogate + value clip range
    vf_coef: float = 0.5  # value-loss weight
    ent_coef: float = 0.01  # entropy-bonus weight
    update_epochs: int = 4  # passes over the rollout, per population, per iteration
    num_minibatches: int = 4  # minibatches the step axis is split into each epoch
    # (rollout_length must be divisible by num_minibatches)


class PolicyEval(NamedTuple):
    """Per-step quantities evaluated on one agent's minibatch column (leading ``[num_steps]``).

    ``aux_loss`` may be per-step ``[num_steps]`` or scalar ``()``; it is masked by the same
    ``decision_mask`` as the PPO terms (so an empty mask contributes 0) and added to
    ``total_loss``.
    """

    log_probs: jnp.ndarray
    values: jnp.ndarray
    entropy: jnp.ndarray
    aux_loss: float | jnp.ndarray = 0.0


# (params, net_inputs, actions) -> PolicyEval for a single agent over a minibatch step axis.
PolicyEvalFn = Callable[[Any, Any, Any], PolicyEval]


def default_eval_fn(apply_fn: Callable) -> PolicyEvalFn:
    """Default ``PolicyEvalFn`` for a module ``apply_fn(params, *net_inputs) -> (pi, value)``."""

    def eval_fn(params, net_inputs, actions) -> PolicyEval:
        pi, values = apply_fn(params, *net_inputs)
        return PolicyEval(
            log_probs=pi.log_prob(actions),
            values=values,
            entropy=pi.entropy(),
        )

    return eval_fn


def init_population(init_params_fn: Callable, tx, rng, num_agents: int, apply_fn: Optional[Callable] = None) -> TrainState:
    """Init ``num_agents`` independent parameter pytrees and wrap each in one batched ``TrainState``.

    ``init_params_fn(key)`` returns one agent's parameter pytree (e.g. a single module's
    params, or a dict/NamedTuple of multiple modules' params). ``vmap`` stacks the per-agent
    trees along a leading ``[num_agents]`` axis on every leaf while sharing ``apply_fn`` and
    ``tx``.
    """

    def init_one(key):
        return TrainState.create(apply_fn=apply_fn, params=init_params_fn(key), tx=tx)

    return jax.vmap(init_one)(jax.random.split(rng, num_agents))


def batched_train_states(network: nn.Module, tx, rng, num_agents: int, *init_inputs) -> TrainState:
    """Init ``num_agents`` independent parameter sets for ``network`` in a single batched ``TrainState``.

    ``init_inputs`` are dummy forward-pass inputs whose shapes seed the parameter shapes;
    they are identical across agents, so they stay outside the ``vmap``.
    """
    return init_population(lambda key: network.init(key, *init_inputs), tx, rng, num_agents, apply_fn=network.apply)


def execute_agents(rng, train_states: TrainState, *inputs):
    """Run a single-module population for one step: each agent's network on its row of ``inputs``.

    Args:
        rng: PRNGKey; split per agent internally.
        train_states: batched ``TrainState`` (see ``batched_train_states``) whose
            ``apply_fn(params, *agent_inputs)`` returns ``(pi, value)``.
        *inputs: positional inputs, each ``[num_agents, ...]``; row i is consumed by agent i.

    Returns ``(actions, log_probs, values)`` with leading ``[num_agents]``.
    """

    def run_one(agent_rng, agent_params, *agent_inputs):
        pi, value = train_states.apply_fn(agent_params, *agent_inputs)
        action, log_prob = pi.sample_and_log_prob(seed=agent_rng)
        return action, log_prob, value

    num_agents = inputs[0].shape[0]
    return jax.vmap(run_one)(jax.random.split(rng, num_agents), train_states.params, *inputs)


def _sanitize_leaf(x):
    """Replace NaN/Inf on floating-point leaves only; preserve integer/bool dtypes."""
    x = jnp.asarray(x)
    return jnp.nan_to_num(x) if jnp.issubdtype(x.dtype, jnp.inexact) else x


def _ppo_loss(params, eval_fn: PolicyEvalFn, net_inputs, actions, old_log_probs, old_values, advantages, targets, decision_mask, clip_eps, vf_coef, ent_coef):
    """Masked clipped-PPO loss for ONE agent over its rollout column.

    All per-step leaves have leading ``[num_steps]``. ``net_inputs`` and ``actions`` may be
    arbitrary pytrees. ``decision_mask`` is the boolean per-step mask of this agent's
    decisions for the population. Returns ``(loss, aux_metrics)``.
    """
    # Sanitize floating leaves derived from steps off the mask (all masked out below): the
    # stored recompute inputs / old stats are not guaranteed finite there, and neither is
    # `targets` (see agents.rl.advantages). A NaN anywhere poisons the gradient even when
    # its step is masked (0 * NaN = NaN), so it must never enter the graph.
    net_inputs = jax.tree.map(_sanitize_leaf, net_inputs)
    actions = jax.tree.map(_sanitize_leaf, actions)
    old_log_probs = jnp.nan_to_num(old_log_probs)
    old_values = jnp.nan_to_num(old_values)
    advantages = jnp.nan_to_num(advantages)
    targets = jnp.nan_to_num(targets)

    evaluated = eval_fn(params, net_inputs, actions)
    new_log_probs = evaluated.log_probs  # [num_steps]
    values = evaluated.values  # [num_steps]
    entropy = evaluated.entropy  # [num_steps]

    mask = decision_mask.astype(jnp.float32)  # [num_steps]
    # An agent can have no decisions in a minibatch (e.g. a pure speaker, for the belief
    # population); its masked means are then 0, not 0/0.
    normalizer = jnp.maximum(mask.sum(), 1.0)

    def masked_mean(x):
        return (x * mask).sum() / normalizer

    # Normalize advantages over this agent's decisions only (the others' advantages are
    # zero and must not skew the statistics).
    adv_mean = masked_mean(advantages)
    adv_var = masked_mean((advantages - adv_mean) ** 2)
    advantages = (advantages - adv_mean) / (jnp.sqrt(adv_var) + 1e-8)

    # Clipped surrogate (actor) loss.
    ratio = jnp.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    actor_loss = -jnp.minimum(unclipped, clipped)

    # Clipped value loss (PureJaxRL style): penalize the larger of the raw and clipped errors.
    values_clipped = old_values + jnp.clip(values - old_values, -clip_eps, clip_eps)
    value_loss = 0.5 * jnp.maximum((values - targets) ** 2, (values_clipped - targets) ** 2)

    actor_loss = masked_mean(actor_loss)
    value_loss = masked_mean(value_loss)
    entropy = masked_mean(entropy)
    aux_loss = masked_mean(jnp.asarray(evaluated.aux_loss, dtype=jnp.float32))
    total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy + aux_loss

    # Diagnostics (masked): approximate KL and the fraction of steps hitting the clip.
    approx_kl = masked_mean(old_log_probs - new_log_probs)
    clip_frac = masked_mean((jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32))

    aux = {
        "total_loss": total_loss,
        "actor_loss": actor_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "aux_loss": aux_loss,
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
    }
    return total_loss, aux


def _update_one_agent(
    train_state, net_inputs, actions, old_log_probs, old_values, advantages, targets, decision_mask, clip_eps, vf_coef, ent_coef, *, eval_fn: PolicyEvalFn
):
    """One agent's value-and-grad + optimizer step; ``vmap``-ed over agents by the caller."""

    def loss_fn(params):
        return _ppo_loss(
            params, eval_fn, net_inputs, actions, old_log_probs,
            old_values, advantages, targets, decision_mask, clip_eps, vf_coef, ent_coef,
        )

    (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params)
    return train_state.apply_gradients(grads=grads), aux


def update_population(
    rng,
    train_states: TrainState,
    net_inputs,
    actions,
    old_log_probs,
    old_values,
    advantages,
    targets,
    decision_mask,
    config: PPOConfig,
    eval_fn: Optional[PolicyEvalFn] = None,
):
    """Run ``config.update_epochs`` minibatched gradient steps for one population.

    ``decision_mask`` is ``[num_steps, num_agents]`` bool: the steps on which each agent
    decided for this population. Every leaf of ``net_inputs`` and ``actions`` (and each of
    the scalar-per-decision arrays) carries leading ``[num_steps, num_agents, ...]``.

    If ``eval_fn`` is omitted, ``default_eval_fn(train_states.apply_fn)`` is used.

    Each epoch reshuffles the step axis and splits it into ``config.num_minibatches``
    minibatches, taking one gradient step per minibatch (the standard PPO inner loop). The
    permutation is shared across agents -- they see the same reordering of timesteps, but
    each still trains on its own column. Returns ``(train_states, metrics)`` with metrics
    averaged over agents, minibatches, and epochs.
    """
    if eval_fn is None:
        if train_states.apply_fn is None:
            raise ValueError("eval_fn is required when train_states.apply_fn is None")
        eval_fn = default_eval_fn(train_states.apply_fn)

    num_steps = decision_mask.shape[0]
    assert num_steps % config.num_minibatches == 0, (
        f"rollout_length ({num_steps}) must be divisible by num_minibatches "
        f"({config.num_minibatches})"
    )
    minibatch_size = num_steps // config.num_minibatches

    # Map the single-agent update over the num_agents axis. Agent-indexed leaves (every
    # array in net_inputs and actions, plus the rollout vectors and decision mask) sit on
    # axis 1 of [num_steps, num_agents, ...]; train_states batches on axis 0; scalar
    # coefficients are shared (None); eval_fn is bound statically via partial.
    update_all_agents = jax.vmap(
        partial(_update_one_agent, eval_fn=eval_fn),
        in_axes=(0, 1, 1, 1, 1, 1, 1, 1, None, None, None),
    )

    # Everything with a step axis, bundled so one permutation/reshape hits all of it in
    # lockstep (keeping each step's mask aligned with its data). Step axis is axis 0 for
    # every leaf: all are [num_steps, num_agents, ...].
    data = (net_inputs, actions, old_log_probs, old_values, advantages, targets, decision_mask)

    def _epoch(train_states, epoch_rng):
        perm = jax.random.permutation(epoch_rng, num_steps)
        shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=0), data)
        # Split the (shuffled) step axis into [num_minibatches, minibatch_size, ...].
        minibatches = jax.tree.map(
            lambda x: x.reshape(config.num_minibatches, minibatch_size, *x.shape[1:]),
            shuffled,
        )

        def _minibatch(train_states, mb):
            inputs, acts, old_lp, old_v, adv, tgt, mask = mb
            train_states, aux = update_all_agents(
                train_states, inputs, acts, old_lp, old_v, adv, tgt, mask,
                config.clip_eps, config.vf_coef, config.ent_coef,
            )
            # aux leaves carry a leading num_agents axis; average over agents.
            return train_states, jax.tree.map(jnp.mean, aux)

        train_states, mb_metrics = jax.lax.scan(_minibatch, train_states, minibatches)
        # mb_metrics leaves carry a leading num_minibatches axis; average over minibatches.
        return train_states, jax.tree.map(jnp.mean, mb_metrics)

    train_states, metrics = jax.lax.scan(_epoch, train_states, jax.random.split(rng, config.update_epochs))
    # metrics leaves now carry a leading update_epochs axis; average over epochs too.
    return train_states, jax.tree.map(jnp.mean, metrics)
