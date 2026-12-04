"""The literal speaker agent for ``literal_e2e``.

Maps the speaker's three belief levels (b_e, b̄_o, b̿_e) to a diagonal Gaussian
distribution over unrendered utterances and a scalar critic value estimate.
"""

import dataclasses
from typing import Tuple

import distrax
import flax.linen as nn
import jax.numpy as jnp


def _dense_trunk(ego_belief, partner_belief, second_order_belief, trunk_dims):
    """Concatenate the three belief levels, then run a ReLU dense trunk."""
    x = jnp.concatenate([ego_belief, partner_belief, second_order_belief], axis=-1)
    for dim in trunk_dims:
        x = nn.relu(nn.Dense(dim)(x))
    return x


class LiteralSpeakerAgent(nn.Module):
    """Actor-critic literal speaker returning a ``distrax.MultivariateNormalDiag`` policy.

    Inputs may carry any leading batch axes ``[...]``, including none:
        ego_belief: ``[..., S]`` b_e, the speaker's own belief over world states.
        partner_belief: ``[..., S]`` b̄_o, the speaker's estimate of the listener's belief.
        second_order_belief: ``[..., S]`` b̿_e, the speaker's estimate of what the listener
            believes about the speaker.

    Returns ``(pi, value)``:
        pi: ``distrax.MultivariateNormalDiag`` with batch shape ``[...]`` and event shape
            ``[utterance_dim]`` (mean squashed to ``(0, 1)`` via sigmoid, ``scale_diag``
            kept positive via ``softplus(.) + min_scale``).
        value: ``[...]`` scalar critic estimate from a separate critic trunk.
    """

    utterance_dim: int
    trunk_dims: Tuple[int, ...] = (128, 128, 128)
    min_scale: float = 1e-5

    @nn.compact
    def __call__(self, ego_belief, partner_belief, second_order_belief):
        trunk_inputs = (ego_belief, partner_belief, second_order_belief)

        # Actor.
        x = _dense_trunk(*trunk_inputs, self.trunk_dims)
        mean = nn.sigmoid(nn.Dense(self.utterance_dim)(x))
        scale_diag = nn.softplus(nn.Dense(self.utterance_dim)(x)) + self.min_scale
        pi = distrax.MultivariateNormalDiag(loc=mean, scale_diag=scale_diag)

        # Critic: separate trunk call with its own parameters.
        value = nn.Dense(1)(_dense_trunk(*trunk_inputs, self.trunk_dims))
        return pi, jnp.squeeze(value, axis=-1)


@dataclasses.dataclass(frozen=True)
class LiteralSpeakerConfig:
    """Architecture knobs for ``LiteralSpeakerAgent``.

    ``build(utterance_dim)`` receives the env-derived utterance dimensionality rather than
    duplicating it as a user-facing config field.
    """

    trunk_dims: Tuple[int, ...] = (128, 128, 128)
    min_scale: float = 1e-5

    def build(self, utterance_dim: int) -> LiteralSpeakerAgent:
        return LiteralSpeakerAgent(
            utterance_dim=utterance_dim,
            trunk_dims=self.trunk_dims,
            min_scale=self.min_scale,
        )
