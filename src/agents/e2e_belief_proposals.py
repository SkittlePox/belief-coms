"""The e2e belief proposal network (listener side).

The listener's belief side has two networks. The belief policy (``e2e_belief_agents``) hears
the utterance and outputs a Dirichlet over its new belief. This network sees the same belief
levels but not the utterance, and proposes K (b_e, b̄_o) pairs the listener might adopt: it
outputs K pairs of Dirichlets, and one belief is sampled from each. The pair the listener
actually adopts will be the one whose b_e is closest to the policy's sample (not implemented
yet).

It is its own actor-critic network, with its own TrainState and optimizer. Training is not
implemented yet; it will combine a loss that keeps the K proposals apart with the env's
reward, for which it has a value head.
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


class E2EBeliefProposalNetwork(nn.Module):
    """
    Maps the listener's three belief levels to K pairs of Dirichlets, one over its new b_e
    and one over its new b̄_o, and a scalar value estimate. Inputs may carry any leading
    batch axes, including none.

    Args:
        ego_belief: ``[..., S]`` b_e, the listener's own belief.
        other_belief_estimate: ``[..., S]`` b̄_o, its estimate of its speaker's belief.
        second_order_ego_estimate: ``[..., S]`` b̿_e, its estimate of what its speaker
            believes about it.

    Returns ``(pi, value)``. ``pi`` is a Dirichlet with batch shape ``[..., K, 2]`` and event
    shape ``[S]``, so a sample is ``[..., K, 2, S]``: K proposed pairs, where
    ``[..., k, 0, :]`` is the k-th proposed b_e and ``[..., k, 1, :]`` the k-th proposed b̄_o.
    ``value`` is ``[...]``.

    The actor is a dense trunk feeding a head that gives K x 2 rows of logits. Each
    Dirichlet's concentration is ``softplus(logits) + 1e-4``, built the same way as the belief
    policy's (see ``E2EBeliefAgent``): with ``multiply_by_current_beliefs`` on, the b_e
    logits are offset by log b_e and the b̄_o logits by log b̄_o, so no proposal gains
    support its current counterpart did not have.

    The critic runs its own copy of the trunk (separate params) into a scalar.
    """

    num_proposals: int
    trunk_dims: Tuple[int, ...]
    multiply_by_current_beliefs: bool

    @nn.compact
    def __call__(self, ego_belief, other_belief_estimate, second_order_ego_estimate):
        trunk_inputs = (ego_belief, other_belief_estimate, second_order_ego_estimate)
        belief_dim = ego_belief.shape[-1]

        # Actor.
        x = _dense_trunk(*trunk_inputs, self.trunk_dims)
        logits = nn.Dense(self.num_proposals * 2 * belief_dim)(x)
        logits = logits.reshape((*logits.shape[:-1], self.num_proposals, 2, belief_dim))  # [..., K, 2, S]
        if self.multiply_by_current_beliefs:
            current = jnp.stack([ego_belief, other_belief_estimate], axis=-2)  # [..., 2, S]
            logits = jnp.log(current)[..., None, :, :] + logits
        pi = distrax.Dirichlet(concentration=nn.softplus(logits) + 1e-4)

        # Critic: a second trunk call, so its own params.
        value = nn.Dense(1)(_dense_trunk(*trunk_inputs, self.trunk_dims))
        return pi, jnp.squeeze(value, axis=-1)


@dataclasses.dataclass(frozen=True)
class E2EBeliefProposalConfig:
    """Architecture knobs for ``E2EBeliefProposalNetwork``, the tyro-facing side of it.

    ``trunk_dims`` is a tuple (not a list) because it becomes an ``nn.Module`` attribute,
    which must be hashable.
    """

    # K: how many (b_e, b̄_o) pairs are proposed per step.
    num_proposals: int = 5
    trunk_dims: Tuple[int, ...] = (128, 128, 128)
    # Whether each proposed b_e / b̄_o is offset by log of the current b_e / b̄_o, so it keeps
    # that belief's support (see E2EBeliefProposalNetwork).
    multiply_by_current_beliefs: bool = True

    def build(self) -> nn.Module:
        return E2EBeliefProposalNetwork(
            num_proposals=self.num_proposals,
            trunk_dims=self.trunk_dims,
            multiply_by_current_beliefs=self.multiply_by_current_beliefs,
        )
