"""PPO loss + gradient steps for one agent population.

A library for ``CommunicationModel.update`` implementations: a model calls
``update_population`` once per network it trains with PPO, passing that network's rollout
data and its advantages/targets (``training.advantages``). Each population has its own
params, optimizer and critic, so populations are trained independently.

Independence & vmap
-------------------
Every agent has its own parameter set (leading ``[num_agents]`` axis on the batched
``TrainState``), and IPPO trains each on its own trajectory column. So the per-agent loss +
gradient step (``_update_one_agent``) is written for a single agent and ``vmap``-ed over the
``num_agents`` axis; agent quantities, including the decision mask, sit on axis 1 of the
``[num_steps, num_agents, ...]`` rollout arrays (mapped with ``in_axes=1``).

Decision masking
----------------
An agent decides for a population only on some steps: its own stage, and only when the env
reads its row (e.g. only listeners decide on a belief stage; see ``Trajectory.acting``).
We recompute the policy on EVERY stored step (cheap, and keeps shapes uniform) but the loss
is a **masked mean** over just the agent's decisions -- the same mask used to build its
advantages. Entries off the mask are not guaranteed finite (their targets are garbage; see
training.advantages), so the loss ``nan_to_num``s the recompute inputs first: a NaN in a
masked-out term still poisons gradients (``0 * NaN = NaN``), so it must never enter the
graph, not merely be zeroed after the fact.

The recompute runs ``train_states.apply_fn`` on the stored inputs, so the stored
log-probs must come from that same forward pass for the PPO ratio to be consistent.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    """PPO hyperparameters.

    No ``build()``: it is pure data read straight by ``update_population``.
    """

    clip_eps: float = 0.2  # PPO surrogate + value clip range
    vf_coef: float = 0.5  # value-loss weight
    ent_coef: float = 0.01  # entropy-bonus weight
    update_epochs: int = 4  # passes over the rollout, per population, per iteration
    num_minibatches: int = 4  # minibatches the step axis is split into each epoch
    # (rollout_length must be divisible by num_minibatches)


def _ppo_loss(params, apply_fn, net_inputs, actions, old_log_probs, old_values, advantages, targets, decision_mask, clip_eps, vf_coef, ent_coef):
    """Masked clipped-PPO loss for ONE agent over its rollout column.

    All per-step arrays have leading ``[num_steps]``. ``net_inputs`` is the tuple of
    positional inputs this population's network consumes. ``decision_mask`` is the
    boolean per-step mask of this agent's decisions for the population. Returns
    ``(loss, aux_metrics)``.
    """
    # Sanitize everything derived from steps off the mask (all masked out below): the
    # stored recompute inputs / old stats are not guaranteed finite there, and neither is
    # `targets` (their targets are garbage; see training.advantages). A NaN anywhere
    # poisons the gradient even when its step is masked (0 * NaN = NaN), so it must never
    # enter the graph. Decisions are finite, so this is a no-op where it matters.
    net_inputs = jax.tree.map(jnp.nan_to_num, net_inputs)
    actions = jnp.nan_to_num(actions)
    old_log_probs = jnp.nan_to_num(old_log_probs)
    old_values = jnp.nan_to_num(old_values)
    advantages = jnp.nan_to_num(advantages)
    targets = jnp.nan_to_num(targets)

    pi, values = apply_fn(params, *net_inputs)
    new_log_probs = pi.log_prob(actions)  # [num_steps]
    entropy = pi.entropy()  # [num_steps]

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
    total_loss = actor_loss + vf_coef * value_loss - ent_coef * entropy

    # Diagnostics (masked): approximate KL and the fraction of steps hitting the clip.
    approx_kl = masked_mean(old_log_probs - new_log_probs)
    clip_frac = masked_mean((jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32))

    aux = {
        "total_loss": total_loss,
        "actor_loss": actor_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "approx_kl": approx_kl,
        "clip_frac": clip_frac,
    }
    return total_loss, aux


def _update_one_agent(train_state, net_inputs, actions, old_log_probs, old_values, advantages, targets, decision_mask, clip_eps, vf_coef, ent_coef):
    """One agent's value-and-grad + optimizer step; ``vmap``-ed over agents by the caller."""

    def loss_fn(params):
        return _ppo_loss(
            params, train_state.apply_fn, net_inputs, actions, old_log_probs,
            old_values, advantages, targets, decision_mask, clip_eps, vf_coef, ent_coef,
        )

    (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(train_state.params)
    return train_state.apply_gradients(grads=grads), aux


# Map the single-agent update over the num_agents axis. Agent-indexed arrays (every array
# in the net_inputs tuple, and the decision mask) are on axis 1 of the
# [num_steps, num_agents, ...] rollout; the train state batches on axis 0; the scalar
# coefficients are shared (None).
_update_all_agents = jax.vmap(
    _update_one_agent,
    in_axes=(0, 1, 1, 1, 1, 1, 1, 1, None, None, None),
)


def update_population(rng, train_states, net_inputs, actions, old_log_probs, old_values, advantages, targets, decision_mask, config: PPOConfig):
    """Run ``config.update_epochs`` minibatched gradient steps for one population.

    ``decision_mask`` is ``[num_steps, num_agents]`` bool: the steps on which each agent
    decided for this population. Every other array is as stored in the rollout, with
    leading ``[num_steps, num_agents]``.

    Each epoch reshuffles the step axis and splits it into ``config.num_minibatches``
    minibatches, taking one gradient step per minibatch (the standard PPO inner loop). The
    permutation is shared across agents -- they see the same reordering of timesteps, but
    each still trains on its own column. Returns ``(train_states, metrics)`` with metrics
    averaged over agents, minibatches, and epochs.
    """
    num_steps = decision_mask.shape[0]
    assert num_steps % config.num_minibatches == 0, (
        f"rollout_length ({num_steps}) must be divisible by num_minibatches "
        f"({config.num_minibatches})"
    )
    minibatch_size = num_steps // config.num_minibatches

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
            train_states, aux = _update_all_agents(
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
