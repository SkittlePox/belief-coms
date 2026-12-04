"""The launch<->train shared contract: ExperimentConfig.

``ExperimentConfig`` is the one config imported by *both* the launcher (``launch.py``)
and the training loop (``train.py``), kept in its own module so the two never form a
cycle. Every domain config lives with the module it configures.
"""

from __future__ import annotations

import dataclasses
from typing import Annotated, Union

import tyro

from agents.literal_e2e import LiteralE2ECommunicationModelConfig
from agents.static.static_communication_model import StaticCommunicationModelConfig
from signification.env import SignificationEnvConfig
from signification.pairing import PairingConfig, RandomPairingConfig
from signification.schedule import ScheduleConfig

# Union over communication models (see agents.communication_model). Every member must expose
# ``build(env) -> CommunicationModel``. To add a model: give it a package under agents/ with a
# config like this, and wrap all entries in ``Union[...]``.
ModelConfig = Union[
    Annotated[StaticCommunicationModelConfig, tyro.conf.subcommand("static")],
    Annotated[LiteralE2ECommunicationModelConfig, tyro.conf.subcommand("literal-e2e")],
]


@dataclasses.dataclass
class ExperimentConfig:
    """Full run config."""

    jax_seed: int = 42
    num_iterations: int = 100
    # Number of STAGES (env.step calls: UTTERANCE_STAGE or BELIEF_STAGE) collected per rollout.
    rollout_length: int = 128
    pairing: PairingConfig = dataclasses.field(default_factory=RandomPairingConfig)
    schedule: ScheduleConfig = dataclasses.field(default_factory=ScheduleConfig)
    env: SignificationEnvConfig = dataclasses.field(default_factory=SignificationEnvConfig)
    model: ModelConfig = dataclasses.field(default_factory=StaticCommunicationModelConfig)
