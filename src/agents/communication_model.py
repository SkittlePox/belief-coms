"""The boundary between the training loop and the speaker/listener system.

A ``CommunicationModel`` owns everything about how agents communicate: which networks
exist and what they take and return, whether the speaker or listener side reasons about
the other, how utterances are perceived, and how all of it is trained. The training loop
(``training.train``, ``training.rollout``) knows only this protocol and the env's
``step_env``/``get_obs`` contract, so the communication model can change without touching
the loop.

One training iteration, as the loop sees it::

    state = model.init(rng)
    # rollout: num_steps times
    actions, record = model.act(rng, state, obs, stage)
    env_state, obs, reward, ... = env.step_env(rng, env_state, *actions)
    # update: once, on the stacked Trajectory and the step after it
    state, metrics = model.update(rng, state, trajectory, final_step)
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Protocol, Tuple

import jax.numpy as jnp

ModelState = Any  # pytree: whatever the model trains (e.g. its populations' TrainStates)
Record = Any  # pytree: whatever the model keeps from one act for its update
Metrics = Dict[str, jnp.ndarray]


class StepActions(NamedTuple):
    """The six action inputs of ``StackedSignificationDecPOMDP.step_env``, in its order.

    Every field is ``[num_agents, ...]`` and by holder, like ``get_obs``: row i is what
    agent i produced. On each stage ``step_env`` reads only that stage's three fields, and
    only the acting role's rows of them.
    """

    # Utterance stage (read from the speakers' rows):
    utterance_actions: jnp.ndarray  # [num_agents, utterance_action_dim]
    speaker_other_belief_estimate_actions: jnp.ndarray  # [num_agents, S] new b̄_o
    speaker_second_order_ego_estimate_actions: jnp.ndarray  # [num_agents, S] new b̿_e
    # Belief stage (read from the listeners' rows):
    listener_ego_belief_actions: jnp.ndarray  # [num_agents, S] new b_e
    listener_other_belief_estimate_actions: jnp.ndarray  # [num_agents, S] new b̄_o
    listener_second_order_ego_estimate_actions: jnp.ndarray  # [num_agents, S] new b̿_e


class Trajectory(NamedTuple):
    """A rollout, as handed to ``CommunicationModel.update``. Every leaf has a leading
    ``[num_steps]`` axis.

    ``acting`` marks, per step, the agents whose actions ``step_env`` read (the speakers on
    an utterance stage, the listeners on a belief stage); every other row of that step's
    actions was ignored, so it was not a decision. ``reward`` is the env's per-agent
    reward: real only on act steps and NaN otherwise (a placeholder to be filled in once
    communication finishes). ``done`` marks steps that crossed an episode boundary.
    ``record`` is the stack of what ``act`` returned.
    """

    stage: jnp.ndarray  # [num_steps] UTTERANCE_STAGE / BELIEF_STAGE the step ran in
    acting: jnp.ndarray  # [num_steps, num_agents] bool
    reward: jnp.ndarray  # [num_steps, num_agents]
    done: jnp.ndarray  # [num_steps] bool
    record: Record


class FinalStep(NamedTuple):
    """The step right after a rollout, which has not been taken: what a model needs to
    bootstrap its values instead of treating the rollout's end as an episode's end."""

    obs: Tuple[jnp.ndarray, ...]  # get_obs at that step, as ``act`` would receive it
    stage: jnp.ndarray  # scalar UTTERANCE_STAGE / BELIEF_STAGE
    acting: jnp.ndarray  # [num_agents] bool, as in Trajectory


class CommunicationModel(Protocol):
    """The speaker/listener system, as the training loop sees it.

    Implementations are built once per run (``SomeModelConfig.build(env)``) and closed
    over by jitted code, so every method must be a pure JAX function of its arguments.
    """

    def init(self, rng) -> ModelState:
        """Fresh parameters and optimizer state for everything the model trains."""
        ...

    def act(self, rng, state: ModelState, obs: Tuple[jnp.ndarray, ...], stage: jnp.ndarray) -> Tuple[StepActions, Record]:
        """Decide one ``step_env`` call.

        Args:
            obs: ``get_obs``'s ``(b_e, b̄_o, b̿_e, heard utterance)``, each by holder.
            stage: scalar ``UTTERANCE_STAGE`` / ``BELIEF_STAGE``, traced.

        Returns the actions for ``step_env`` and a record of this step for ``update``.
        """
        ...

    def update(self, rng, state: ModelState, trajectory: Trajectory, final_step: FinalStep) -> Tuple[ModelState, Metrics]:
        """Train on one rollout; returns the new state and a dict of scalar metrics."""
        ...
