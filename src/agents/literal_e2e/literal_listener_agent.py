"""The amortized literal listener agent (L0).

Maps a heard unrendered utterance, the listener's own belief b_e, and its current
estimate of the speaker's belief b̄_o directly to updated Dirichlet distributions over
new ego and speaker beliefs, plus a critic value estimate.
"""

import dataclasses
from typing import Tuple

import distrax
import flax.linen as nn
import jax.numpy as jnp


def _dense_trunk(utterance, ego_belief, speaker_belief, trunk_dims):
    """Concatenate utterance and belief inputs, then run a ReLU dense trunk."""
    x = jnp.concatenate([utterance, ego_belief, speaker_belief], axis=-1)
    for dim in trunk_dims:
        x = nn.relu(nn.Dense(dim)(x))
    return x


class LiteralListenerAgent(nn.Module):
    """Actor-critic literal listener returning native ``distrax.Dirichlet`` belief policies.

    Inputs may carry any leading batch axes ``[...]``, including none:
        utterance: ``[..., U]`` raw (unrendered) utterance vector heard from the speaker.
        ego_belief: ``[..., S]`` b_e, the listener's current belief over world states.
        speaker_belief: ``[..., S]`` b̄_o, the listener's current estimate of the speaker's belief.

    Returns ``(ego_pi, speaker_pi, value)``:
        ego_pi: ``distrax.Dirichlet`` with batch shape ``[...]`` and event shape ``[S]``
            for the listener's updated b_e.
        speaker_pi: ``distrax.Dirichlet`` with batch shape ``[...]`` and event shape ``[S]``
            for the listener's updated b̄_o.
        value: ``[...]`` scalar critic estimate.

    Concentration parameterization
    ------------------------------
    Each head maps logits through ``concentration_min + concentration_scale * sigmoid(logits)``
    (default range ``(1.0, 101.0)``):
      * Bounding below at ``>= 1.0`` keeps every Dirichlet unimodal/uniform rather than
        bathtub-shaped (eliminating corner singularities and ``+inf`` log-probs).
      * Bounding above via ``sigmoid`` prevents runaway concentrations from underflowing
        minor coordinates to exact ``0.0`` in ``float32`` (avoiding both ``-inf`` log-probs
        and ``SignificationEnv``'s ``0/0`` belief tripwire).
      * Initializing the head bias negative (``init_logit_bias = -3.5``, initial α ≈ 4)
        starts training with broad simplex exploration rather than ``sigmoid(0) = 0.5``
        (which would start tightly peaked at α ≈ 51).
    """

    trunk_dims: Tuple[int, ...] = (128, 128, 128)
    concentration_min: float = 1.0
    concentration_scale: float = 100.0
    init_logit_bias: float = -3.5

    @nn.compact
    def __call__(self, utterance, ego_belief, speaker_belief):
        trunk_inputs = (utterance, ego_belief, speaker_belief)
        belief_dim = ego_belief.shape[-1]

        # Actor: two bounded Dirichlet heads sharing the actor trunk.
        x = _dense_trunk(*trunk_inputs, self.trunk_dims)
        bias_init = nn.initializers.constant(self.init_logit_bias)
        ego_logits = nn.Dense(belief_dim, bias_init=bias_init)(x)
        speaker_logits = nn.Dense(belief_dim, bias_init=bias_init)(x)

        ego_conc = self.concentration_min + self.concentration_scale * nn.sigmoid(ego_logits)
        speaker_conc = self.concentration_min + self.concentration_scale * nn.sigmoid(speaker_logits)
        ego_pi = distrax.Dirichlet(concentration=ego_conc)
        speaker_pi = distrax.Dirichlet(concentration=speaker_conc)

        # Critic: a second trunk call with its own parameters.
        value = nn.Dense(1)(_dense_trunk(*trunk_inputs, self.trunk_dims))
        return ego_pi, speaker_pi, jnp.squeeze(value, axis=-1)


@dataclasses.dataclass(frozen=True)
class LiteralListenerConfig:
    """Architecture and concentration knobs for ``LiteralListenerAgent``."""

    trunk_dims: Tuple[int, ...] = (128, 128, 128)
    concentration_min: float = 1.0
    concentration_scale: float = 100.0
    init_logit_bias: float = -3.5

    def build(self) -> LiteralListenerAgent:
        return LiteralListenerAgent(
            trunk_dims=self.trunk_dims,
            concentration_min=self.concentration_min,
            concentration_scale=self.concentration_scale,
            init_logit_bias=self.init_logit_bias,
        )
