"""The L0 belief proposal network (listener side).

Proposes what the speaker might believe. From the listener's three belief levels it
outputs K hypotheses about the speaker's belief, as K Dirichlets with one belief sampled
from each, and a logit per hypothesis for its prior likelihood relative to the other K.
It is an actor-critic network, so it also outputs a value.
"""

import dataclasses
from typing import Tuple

import distrax
import flax.linen as nn
import jax.numpy as jnp


def _dense_trunk(ego_belief, other_belief_estimate, second_order_ego_estimate, trunk_dims):
    """Concatenate the three belief levels, then a dense trunk."""
    x = jnp.concatenate([ego_belief, other_belief_estimate, second_order_ego_estimate], axis=-1)
    for dim in trunk_dims:
        x = nn.relu(nn.Dense(dim)(x))
    return x


class L0BeliefProposalNetwork(nn.Module):
    """
    Maps the listener's three belief levels to K proposed speaker beliefs, a prior logit
    for each, and a scalar value estimate. Inputs may carry any leading batch axes,
    including none.

    Args:
        ego_belief: ``[..., S]`` b_e, the listener's own belief.
        other_belief_estimate: ``[..., S]`` b̄_o, its estimate of its speaker's belief.
        second_order_ego_estimate: ``[..., S]`` b̿_e, its estimate of what its speaker
            believes about it.

    Returns ``(pi, prior_logits, value)``:
        pi: a Dirichlet with batch shape ``[..., K]`` and event shape ``[S]``, so a sample
            is ``[..., K, S]``: one proposed speaker belief per Dirichlet.
        prior_logits: ``[..., K]`` unnormalized log prior over the K proposals.
        value: ``[...]``.

    The actor is a dense trunk feeding two heads: K rows of logits, whose
    ``softplus(.) + 1e-4`` are each Dirichlet's concentration (as in the e2e belief
    networks), and the K prior logits. The critic runs its own copy of the trunk (separate
    params) into a scalar.
    """

    num_proposals: int
    trunk_dims: Tuple[int, ...]

    @nn.compact
    def __call__(self, ego_belief, other_belief_estimate, second_order_ego_estimate):
        trunk_inputs = (ego_belief, other_belief_estimate, second_order_ego_estimate)
        belief_dim = ego_belief.shape[-1]

        # Actor.
        x = _dense_trunk(*trunk_inputs, self.trunk_dims)
        logits = nn.Dense(self.num_proposals * belief_dim)(x)
        logits = logits.reshape((*logits.shape[:-1], self.num_proposals, belief_dim))  # [..., K, S]
        pi = distrax.Dirichlet(concentration=nn.softplus(logits) + 1e-4)
        prior_logits = nn.Dense(self.num_proposals)(x)  # [..., K]

        # Critic: a second trunk call, so its own params.
        value = nn.Dense(1)(_dense_trunk(*trunk_inputs, self.trunk_dims))
        return pi, prior_logits, jnp.squeeze(value, axis=-1)


@dataclasses.dataclass(frozen=True)
class L0BeliefProposalConfig:
    """Architecture knobs for ``L0BeliefProposalNetwork``, the tyro-facing side of it.

    ``trunk_dims`` is a tuple (not a list) because it becomes an ``nn.Module`` attribute,
    which must be hashable.
    """

    # K: how many speaker beliefs are proposed per step.
    num_proposals: int = 5
    trunk_dims: Tuple[int, ...] = (128, 128, 128)

    def build(self) -> nn.Module:
        return L0BeliefProposalNetwork(num_proposals=self.num_proposals, trunk_dims=self.trunk_dims)
