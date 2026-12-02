"""The boundary between the training loop and the speaker/listener system.

A ``CommunicationModel`` owns everything about how agents communicate: which networks
exist and what they take and return, whether the speaker or listener side reasons about
the other, how utterances are perceived, and how all of it is trained. The training loop
(``training.train``, ``training.rollout``) knows only this protocol and ``SignificationEnv``'s
``step`` / ``get_obs`` contract, so the communication model can change without touching
the loop.

One training iteration, as the loop sees it::

    state = model.init(rng)
    # rollout: num_steps times
    actions, record = model.act(rng, state, obs, stage)
    env_state, obs, reward, done, info = env.step(rng, env_state, actions)
    # update: once, on the stacked Trajectory
    state, metrics = model.update(rng, state, trajectory)
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Protocol, Tuple

import jax.numpy as jnp

from signification.env import AgentBeliefs, AgentObs, StepActions

__all__ = [
    "AgentBeliefs",
    "AgentObs",
    "CommunicationModel",
    "Metrics",
    "ModelState",
    "Record",
    "StepActions",
    "Trajectory",
]

ModelState = Any  # pytree: whatever the model trains (e.g. its populations' TrainStates)
Record = Any  # pytree: whatever the model keeps from one act for its update
Metrics = Dict[str, jnp.ndarray]


class Trajectory(NamedTuple):
    """A rollout, as handed to ``CommunicationModel.update``. Every leaf has a leading
    ``[num_steps]`` axis.

    ``acting`` marks, per step, the agents whose actions ``env.step`` read (speakers on an
    utterance stage, listeners on a belief stage); every other row was ignored. ``acted``
    marks steps where the underlying games took an act step (always the final belief stage
    of a communication block). ``reward`` is the env's per-agent reward (the game reward on
    act steps, 0.0 on communication-only steps). ``done`` marks steps that crossed an
    episode boundary. ``record`` is the stack of what ``act`` returned.
    """

    stage: jnp.ndarray  # [num_steps] UTTERANCE_STAGE / BELIEF_STAGE the step ran in
    acting: jnp.ndarray  # [num_steps, num_agents] bool
    acted: jnp.ndarray  # [num_steps] bool: did the underlying games act on this step?
    reward: jnp.ndarray  # [num_steps, num_agents]
    done: jnp.ndarray  # [num_steps] bool
    record: Record


class CommunicationModel(Protocol):
    """The speaker/listener system, as the training loop sees it.

    Implementations are built once per run (``SomeModelConfig.build(env)``) and closed
    over by jitted code, so every method must be a pure JAX function of its arguments.
    """

    def init(self, rng) -> ModelState:
        """Fresh parameters and optimizer state for everything the model trains."""
        ...

    def act(self, rng, state: ModelState, obs: AgentObs, stage: jnp.ndarray) -> Tuple[StepActions, Record]:
        """Decide one ``env.step`` call.

        Args:
            obs: ``AgentObs(beliefs, heard_utterance, has_utterance)``, all indexed by holder.
                ``heard_utterance`` is ``0.0`` wherever ``~has_utterance``.
            stage: scalar ``UTTERANCE_STAGE`` / ``BELIEF_STAGE``, traced.

        Returns ``(StepActions, record)``.
        """
        ...

    def update(self, rng, state: ModelState, trajectory: Trajectory) -> Tuple[ModelState, Metrics]:
        """Train on one rollout; returns the new state and a dict of scalar metrics.

        The rollout usually ends partway through an episode. A model that needs whole
        returns can trim to ``agents.rl.advantages.in_completed_episode``.
        """
        ...
