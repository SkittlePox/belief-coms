"""Trajectory collection: one ``env_step`` (a ``jax.lax.scan`` body) and the
``collect_rollout`` wrapper that scans it.

A single ``env_step`` advances ``SignificationEnv`` by one communicative *stage*
(utterance or belief). The communication model decides that call (``model.act``); this
module threads the env state and records the stage, acting mask, reward, and episode
boundary alongside whatever the model recorded.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from agents.communication_model import CommunicationModel, Trajectory


def env_step(carry, _, env, model: CommunicationModel):
    """One ``jax.lax.scan`` step: the model acts, the env steps, emit one Trajectory step."""
    model_state, env_state, last_obs, rng = carry
    rng, act_rng, step_rng = jax.random.split(rng, 3)

    stage = env_state.dialog.stage
    acting = env.acting_agents(env_state)

    actions, record = model.act(act_rng, model_state, last_obs, stage)
    env_state, next_obs, rewards, done, info = env.step(step_rng, env_state, actions)

    carry = (model_state, env_state, next_obs, rng)
    return carry, Trajectory(stage=stage, acting=acting, acted=info.acted, reward=rewards, done=done, record=record)


def collect_rollout(model: CommunicationModel, model_state, env, env_state, last_obs, rng, num_steps):
    """Scan ``env_step`` ``num_steps`` times, threading the env state forward."""
    step_fn = partial(env_step, env=env, model=model)
    init_carry = (model_state, env_state, last_obs, rng)
    (_model_state, env_state, last_obs, rng), trajectory = jax.lax.scan(step_fn, init_carry, xs=None, length=num_steps)
    return env_state, last_obs, rng, trajectory


def summarize_rollout(trajectory: Trajectory, running_return: jnp.ndarray):
    """Accumulate per-agent episode returns across ``trajectory`` and compute env metrics.

    ``running_return`` (``float32[num_agents]``) carries each agent's cumulative reward in
    the in-progress episode across rollout boundaries so episodes straddling two rollouts
    report their exact full-episode return when ``done`` fires.
    """

    def _accum_step(ep_ret, step_inputs):
        reward, done = step_inputs
        ep_ret = ep_ret + reward
        completed_mean = jnp.where(done, ep_ret.mean(), 0.0)
        next_ep_ret = jnp.where(done, jnp.zeros_like(ep_ret), ep_ret)
        return next_ep_ret, completed_mean

    next_running_return, completed_means = jax.lax.scan(
        _accum_step, running_return, (trajectory.reward, trajectory.done)
    )
    completed_episodes = trajectory.done.sum().astype(jnp.float32)
    num_acts = trajectory.acted.sum().astype(jnp.float32)

    episode_return = jnp.where(
        completed_episodes > 0,
        completed_means.sum() / jnp.maximum(completed_episodes, 1.0),
        jnp.nan,
    )
    reward_per_act = jnp.where(
        num_acts > 0,
        trajectory.reward.mean(axis=-1).sum() / jnp.maximum(num_acts, 1.0),
        jnp.nan,
    )
    metrics = {
        "env/episode_return": episode_return,
        "env/reward_per_act": reward_per_act,
        "env/completed_episodes": completed_episodes,
        "env/num_acts": num_acts,
    }
    return next_running_return, metrics
