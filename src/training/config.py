"""The launch<->train shared contract: ExperimentConfig.

``ExperimentConfig`` is the one config imported by *both* the launcher (``launch.py``) and
the training loop (``train.py``), so it lives in a module that imports neither. Every
domain config lives alongside the code that consumes it; ``WandbConfig`` lives in
``launch.py``.
"""

from __future__ import annotations

import dataclasses
from typing import Annotated

import tyro

from agents.static.static_communication_model import StaticCommunicationModelConfig
from communication.communication_scheme import ScheduleConfig
from communication.game_role_assignment import PairingConfig, RandomPairingConfig
from communication.stacked_signification_decpomdp import SignificationEnvConfig

# Union over communication models (see agents.communication_model). Every member must expose
# ``build(env) -> CommunicationModel``; tyro renders a 2+-member union as CLI subcommands
# (e.g. ``model:static``).
ModelConfig = Annotated[StaticCommunicationModelConfig, tyro.conf.subcommand("static")]


@dataclasses.dataclass
class ExperimentConfig:
    """Full run config."""

    jax_seed: int = 42
    num_iterations: int = 100
    # Number of STAGES (SignificationEnv.step calls) collected per rollout.
    rollout_length: int = 128
    pairing: PairingConfig = dataclasses.field(default_factory=RandomPairingConfig)
    schedule: ScheduleConfig = dataclasses.field(default_factory=ScheduleConfig)
    env: SignificationEnvConfig = dataclasses.field(default_factory=SignificationEnvConfig)
    model: ModelConfig = dataclasses.field(default_factory=StaticCommunicationModelConfig)
