"""Shared test harness for SignificationEnv.

Drives ``SignificationEnv.step`` with deterministic, known inputs:
  * utterances: row ``i`` filled with ``i + 1`` (identifies which speaker's utterance
    landed where).
  * beliefs: ``"keep"`` (passthrough — communication is a no-op on all belief levels) or
    ``"oracle"`` (speaker beliefs stay passthrough; listeners fuse the speaker's true ``b_e``
    into their own ``b_e`` and adopt the speaker's ``(b_e, b̄_o)`` as ``(b̄_o, b̿_e)``).
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Literal, NamedTuple, Sequence

import chex
import jax
import jax.numpy as jnp
import numpy as np

from games.assembly import assemble_games
from games.guessing_game import guessing_game_spec
from signification.env import (
    AgentBeliefs,
    SignificationEnv,
    SignificationState,
    StepActions,
)
from signification.pairing import fixed_pairing_fn
from signification.schedule import TurnSchedule, get_schedule_fn

EstimateMode = Literal["oracle", "keep"]


class Rollout(NamedTuple):
    """A driven trajectory. ``states[0]`` / ``obs[0]`` are from reset; entry t+1 is after step t."""

    states: list
    obs: list
    dones: list
    infos: list
    rewards: list
    actions: list


def sentinel_utterances(num_agents: int, utterance_dim: int) -> chex.Array:
    """Row ``i`` filled with ``i + 1``."""
    return jnp.broadcast_to(jnp.arange(1, num_agents + 1, dtype=jnp.float32)[:, None], (num_agents, utterance_dim))


def padded_schedule_fn(rows: Sequence[Sequence[int]], pad_to: int) -> Callable:
    """A constant schedule whose ``who_speaks`` is zero-padded to ``pad_to`` rows while
    ``num_rounds`` stays the real length."""
    real = TurnSchedule.from_rows(rows)
    assert pad_to >= real.who_speaks.shape[0]
    padding = jnp.zeros((pad_to - real.who_speaks.shape[0], real.who_speaks.shape[1]), dtype=jnp.int32)
    schedule = TurnSchedule(jnp.concatenate([real.who_speaks, padding]), real.num_rounds)
    return lambda total_acts: schedule


def schedule(state: SignificationState) -> tuple:
    """Scheduling counters as plain ints:
    ``(stage, round_idx, act_step, total_acts, total_stages, episode_idx)``."""
    return (
        int(state.dialog.stage),
        int(state.dialog.round_idx),
        int(state.counters.act_step),
        int(state.counters.total_acts),
        int(state.dialog.total_stages),
        int(state.counters.episode_idx),
    )


def partners(state: SignificationState) -> np.ndarray:
    """``[num_agents]`` partner index per agent."""
    return np.asarray(state.pairing.partner_agent)


@dataclasses.dataclass
class Harness:
    env: SignificationEnv
    estimate_mode: EstimateMode = "oracle"

    def __post_init__(self):
        self._step = jax.jit(self.env.step)

    @classmethod
    def build(
        cls,
        scheme: str | Callable = "a_to_b",
        num_agents: int = 4,
        horizon: int = 3,
        utterance_dim: int = 3,
        pairing_fn: Callable | None = None,
        estimate_mode: EstimateMode = "oracle",
    ) -> "Harness":
        stacked_params, policy_bundle = assemble_games([guessing_game_spec])
        env = SignificationEnv(
            num_agents=num_agents,
            game_params=stacked_params,
            policy_bundle=policy_bundle,
            pairing_fn=pairing_fn or fixed_pairing_fn(num_agents=num_agents, acts_per_episode=horizon),
            schedule_fn=get_schedule_fn(scheme) if isinstance(scheme, str) else scheme,
            utterance_dim=utterance_dim,
        )
        return cls(env, estimate_mode)

    def reset(self, seed: int = 0):
        return self.env.reset(jax.random.key(seed))

    def actions(self, state: SignificationState) -> StepActions:
        utterances = sentinel_utterances(self.env.num_agents, self.env.utterance_dim)
        if self.estimate_mode == "keep":
            return StepActions(
                utterances=utterances,
                speaker_partner_belief=state.beliefs.partner,
                speaker_second_order_belief=state.beliefs.second_order,
                listener_beliefs=state.beliefs,
            )
        partner = state.pairing.partner_agent
        speaker_ego = state.beliefs.ego[partner]
        speaker_partner = state.beliefs.partner[partner]
        fused_ego = state.beliefs.ego * speaker_ego
        fused_ego = fused_ego / fused_ego.sum(axis=-1, keepdims=True)
        return StepActions(
            utterances=utterances,
            speaker_partner_belief=state.beliefs.partner,
            speaker_second_order_belief=state.beliefs.second_order,
            listener_beliefs=AgentBeliefs(
                ego=fused_ego,
                partner=speaker_ego,
                second_order=speaker_partner,
            ),
        )

    def step(self, key: chex.PRNGKey, state: SignificationState, actions: StepActions | None = None):
        actions = self.actions(state) if actions is None else actions
        return self._step(key, state, actions)

    def rollout(self, seed: int = 0, num_steps: int = 10, actions_fn: Callable | None = None) -> Rollout:
        actions_fn = actions_fn or self.actions
        reset_key, walk_key = jax.random.split(jax.random.key(seed))
        state, obs = self.env.reset(reset_key)
        roll = Rollout([state], [obs], [], [], [], [])
        for step_key in jax.random.split(walk_key, num_steps):
            actions = actions_fn(state)
            state, obs, rewards, done, info = self.step(step_key, state, actions)
            roll.states.append(state)
            roll.obs.append(obs)
            roll.dones.append(done)
            roll.infos.append(info)
            roll.rewards.append(rewards)
            roll.actions.append(actions)
        return roll
