"""Trajectory collection: one ``env_step`` (a ``jax.lax.scan`` body) and the
``collect_rollout`` wrapper that scans it.

A single ``env_step`` advances ``SignificationEnv`` by one ``step`` call -- one
communicative *stage* (utterance or belief). The communication model decides that call
(``CommunicationModel.act``); this module threads the env state and records the stage,
acting mask, reward, and episode boundary next to whatever the model kept.
"""

from __future__ import annotations

from functools import partial

import jax

from agents.communication_model import CommunicationModel, Trajectory


def env_step(carry, _, env, model: CommunicationModel):
    """One ``jax.lax.scan`` step: the model acts, the env steps, emit one Trajectory step."""
    model_state, env_state, last_obs, rng = carry
    rng, act_rng, step_rng = jax.random.split(rng, 3)

    stage = env_state.dialog.stage
    acting = env.acting_agents(env_state)

    actions, record = model.act(act_rng, model_state, last_obs, stage)
    env_state, next_obs, rewards, done, _info = env.step(step_rng, env_state, actions)

    carry = (model_state, env_state, next_obs, rng)
    return carry, Trajectory(stage=stage, acting=acting, reward=rewards, done=done, record=record)


def collect_rollout(model: CommunicationModel, model_state, env, env_state, last_obs, rng, num_steps):
    """Scan ``env_step`` ``num_steps`` times, threading the env state forward."""
    step_fn = partial(env_step, env=env, model=model)
    init_carry = (model_state, env_state, last_obs, rng)
    (_model_state, env_state, last_obs, rng), trajectory = jax.lax.scan(step_fn, init_carry, xs=None, length=num_steps)
    return env_state, last_obs, rng, trajectory
