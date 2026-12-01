"""The s0 utterance agent: the literal speaker, or emission network.

The first level of recursive Bayesian inference: the speaker conditions on nothing but its
own belief b_e, with no model of its listener. It maps that belief straight to an
utterance.
"""

import dataclasses
from typing import Tuple

import distrax
import flax.linen as nn
import jax.numpy as jnp


def _dense_trunk(ego_belief, trunk_dims):
    """A dense trunk on the speaker's belief."""
    x = ego_belief
    for dim in trunk_dims:
        x = nn.relu(nn.Dense(dim)(x))
    return x


class S0UtteranceAgent(nn.Module):
    """
    Actor-critic literal speaker.

    Maps the speaker's belief to a MultivariateNormalDiag over utterances and a scalar
    value estimate. Inputs may carry any leading batch axes, including none.

    Args:
        ego_belief: ``[..., S]`` b_e, the speaker's own belief.

    Returns ``(pi, value)``: ``pi`` has event shape ``[utterance_action_dim]`` and batch
    shape ``[...]``; ``value`` is ``[...]``.

    The actor is a dense trunk whose heads give the utterance mean, squashed to (0, 1) via
    sigmoid, and scale_diag, kept positive via softplus. The critic runs its own copy of
    the trunk (separate params) into a scalar.
    """

    utterance_action_dim: int
    trunk_dims: Tuple[int, ...]

    @nn.compact
    def __call__(self, ego_belief):
        # Actor.
        x = _dense_trunk(ego_belief, self.trunk_dims)
        mean = nn.sigmoid(nn.Dense(self.utterance_action_dim)(x))
        scale_diag = nn.softplus(nn.Dense(self.utterance_action_dim)(x)) + 1e-8
        pi = distrax.MultivariateNormalDiag(loc=mean, scale_diag=scale_diag)

        # Critic: a second trunk call, so its own params.
        value = nn.Dense(1)(_dense_trunk(ego_belief, self.trunk_dims))
        return pi, jnp.squeeze(value, axis=-1)


@dataclasses.dataclass(frozen=True)
class S0UtteranceAgentConfig:
    """Architecture knobs for ``S0UtteranceAgent``, the tyro-facing side of it.

    ``build()`` takes the env-derived ``utterance_action_dim``, which is not a user-facing
    choice. ``trunk_dims`` is a tuple (not a list) because it becomes an ``nn.Module``
    attribute, which must be hashable.
    """

    trunk_dims: Tuple[int, ...] = (128, 128, 128)

    def build(self, utterance_action_dim: int) -> nn.Module:
        return S0UtteranceAgent(utterance_action_dim=utterance_action_dim, trunk_dims=self.trunk_dims)
