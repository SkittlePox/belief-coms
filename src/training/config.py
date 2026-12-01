"""The launch<->train shared contract: ExperimentConfig.

``ExperimentConfig`` is the one config imported by *both* the launcher
(``launch.py``) and the training loop (``train.py``), so it must live in a module that
imports neither -- otherwise launch (imports train) and train (would import launch)
form a cycle. That is the sole reason this module exists. Every other config lives
with the code that consumes it: domain configs in their domain modules,
``WandbConfig`` in ``launch.py``.
"""

from __future__ import annotations
import dataclasses
from typing import Annotated, Union

import tyro

# Each domain's config type is owned by its library module (colocated with the code
# it configures, so options and code can't drift); this module just assembles them
# into ExperimentConfig. CommunicationConfig is a flat scheme selector; AssignmentConfig
# is a Union of per-family configs (disjoint params, each with build()) that tyro
# renders as subcommands.
from communication.communication_scheme import CommunicationConfig
from communication.game_role_assignment import AssignmentConfig, SimpleAssignmentConfig
from communication.stacked_signification_decpomdp import EnvironmentConfig
from agents.e2e.e2e_communication_model import E2ECommunicationModelConfig
from agents.static.static_communication_model import StaticCommunicationModelConfig


# Union over communication models (see agents.communication_model). Every member must expose
# ``build(env) -> CommunicationModel``; tyro renders the union as CLI subcommands
# (``model:e2e``, ``model:static``). To add a model: give it a package under agents/ with a
# config like these, and add it here.
ModelConfig = Union[
    Annotated[E2ECommunicationModelConfig, tyro.conf.subcommand("e2e")],
    Annotated[StaticCommunicationModelConfig, tyro.conf.subcommand("static")],
]


@dataclasses.dataclass
class ExperimentConfig:
    """Full run config."""

    jax_seed: int = 42
    # Number of training iterations (rollout + model update, i.e. _update_step calls) the
    # training loop scans through.
    num_iterations: int = 100
    # Number of STAGES (step_env calls, not underlying-env acts, e.g. UTTERANCE or BELIEF stages) collected per rollout,
    # i.e. the length of the env_step scan inside each _update_step.
    rollout_length: int = 128
    role_assignment: AssignmentConfig = dataclasses.field(default_factory=SimpleAssignmentConfig)
    communication: CommunicationConfig = dataclasses.field(default_factory=CommunicationConfig)
    environment: EnvironmentConfig = dataclasses.field(default_factory=EnvironmentConfig)
    # The speaker/listener system: its networks, how they run and how they are trained.
    # See agents.communication_model.
    model: ModelConfig = dataclasses.field(default_factory=E2ECommunicationModelConfig)
