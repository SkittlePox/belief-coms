"""The static communication model: a reference model that never learns.

Implements ``agents.communication_model.CommunicationModel`` with no parameters. Every
speaker emits the same fixed utterance, every listener keeps the belief it already has,
and every b̄_o / b̿_e is handed back unchanged, so communication never moves a belief;
only the env's observation updates at each act do. ``update`` changes nothing.

Use it to check the env, the training loop and logging with no learning in the way: its
behaviour is fully determined by the env.
"""

from __future__ import annotations

import dataclasses
from typing import Tuple

import jax.numpy as jnp

from agents.communication_model import FinalStep, StepActions, Trajectory


@dataclasses.dataclass(frozen=True)
class StaticCommunicationModel:
    """See the module docstring. Built by ``StaticCommunicationModelConfig.build(env)``."""

    config: StaticCommunicationModelConfig
    num_agents: int
    utterance_action_dim: int

    def init(self, rng) -> Tuple[()]:
        return ()

    def act(self, rng, state, obs, stage) -> Tuple[StepActions, Tuple[()]]:
        ego_beliefs, other_belief_estimates, second_order_ego_estimates, _ = obs
        utterances = jnp.full((self.num_agents, self.utterance_action_dim), self.config.utterance_value, dtype=jnp.float32)
        actions = StepActions(
            utterance_actions=utterances,
            speaker_other_belief_estimate_actions=other_belief_estimates,
            speaker_second_order_ego_estimate_actions=second_order_ego_estimates,
            listener_ego_belief_actions=ego_beliefs,
            listener_other_belief_estimate_actions=other_belief_estimates,
            listener_second_order_ego_estimate_actions=second_order_ego_estimates,
        )
        return actions, ()

    def update(self, rng, state, trajectory: Trajectory, final_step: FinalStep):
        return state, {}


@dataclasses.dataclass(frozen=True)
class StaticCommunicationModelConfig:
    """Knobs for ``StaticCommunicationModel``."""

    # The value every coordinate of every utterance takes.
    utterance_value: float = 0.5

    def build(self, env) -> StaticCommunicationModel:
        return StaticCommunicationModel(config=self, num_agents=env.num_agents, utterance_action_dim=env.utterance_action_dim)
