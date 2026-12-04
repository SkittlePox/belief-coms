"""The static communication model: a reference model that never learns.

Implements ``agents.communication_model.CommunicationModel`` with no parameters. Every
speaker emits the same fixed utterance, every listener keeps the belief it already has,
and every b̄_o / b̿_e is passed through unchanged, so communication never moves a belief;
only the env's observation updates at each act do. ``update`` changes nothing.
"""

from __future__ import annotations

import dataclasses
from typing import Tuple

import jax.numpy as jnp

from agents.communication_model import AgentObs, StepActions, Trajectory


@dataclasses.dataclass(frozen=True)
class StaticCommunicationModel:
    """Built by ``StaticCommunicationModelConfig.build(env)``."""

    config: StaticCommunicationModelConfig
    num_agents: int
    utterance_dim: int

    def init(self, rng) -> Tuple[()]:
        return ()

    def act(self, rng, state, obs: AgentObs, stage) -> Tuple[StepActions, Tuple[()]]:
        utterances = jnp.full((self.num_agents, self.utterance_dim), self.config.utterance_value, dtype=jnp.float32)
        return StepActions.passthrough(obs, utterances), ()

    def update(self, rng, state, trajectory: Trajectory):
        return state, {}


@dataclasses.dataclass(frozen=True)
class StaticCommunicationModelConfig:
    """Knobs for ``StaticCommunicationModel``."""

    utterance_value: float = 0.5

    def build(self, env) -> StaticCommunicationModel:
        return StaticCommunicationModel(config=self, num_agents=env.num_agents, utterance_dim=env.utterance_dim)
