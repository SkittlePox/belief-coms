"""Trajectory collection: one ``env_step`` (a ``jax.lax.scan`` body) and the
``collect_rollout`` wrapper that scans it.

A single ``env_step`` advances the stacked env by exactly ONE ``step_env`` call -- one
communicative *stage* (utterance or belief), not a whole round. The communication model
decides that call (``CommunicationModel.act``); this module only threads the env and
records the stage, reward and episode boundary next to whatever the model kept.
"""

from __future__ import annotations

from functools import partial

import jax

from agents.communication_model import CommunicationModel, FinalStep, Trajectory


def env_step(carry, _, env, model: CommunicationModel):
    """One ``jax.lax.scan`` step: the model acts, the env steps, emit one Trajectory step.

    Carry: ``(model_state, env_state, last_obs, rng)``. The model state is carried
    read-only (params are fixed during a rollout). ``last_obs`` is ``get_obs`` from the
    previous step, by holder (see ``get_obs``).
    """
    model_state, env_state, last_obs, rng = carry
    rng, act_rng, step_rng = jax.random.split(rng, 3)

    # The stage THIS action is taken in and the agents whose actions it reads (before the
    # env advances), and the episode we are in (to detect a boundary crossing after the
    # step, for the GAE ``done`` flag).
    stage = env_state.dialog.communicative_round_stage
    acting = env.acting_agents(env_state)
    episode_index_before = env_state.game_counters.episode_index

    actions, record = model.act(act_rng, model_state, last_obs, stage)
    env_state, next_obs, rewards, _, _ = env.step_env(step_rng, env_state, *actions)

    # An episode boundary re-routes assignments and resamples world states/beliefs, so the
    # value after it belongs to a fresh episode -- GAE must not bootstrap across it. The
    # boundary is a scalar event (all games share the horizon), detected by the episode
    # index advancing during this step.
    done = env_state.game_counters.episode_index != episode_index_before

    carry = (model_state, env_state, next_obs, rng)
    return carry, Trajectory(stage=stage, acting=acting, reward=rewards, done=done, record=record)


def collect_rollout(model: CommunicationModel, model_state, env, env_state, last_obs, rng, num_steps):
    """Scan ``env_step`` ``num_steps`` times, threading the env state forward.

    Returns ``(env_state, last_obs, rng, trajectory, final_step)``: the first three are the
    post-rollout carry to fold back into the training loop, ``trajectory`` is a
    ``Trajectory`` whose leaves carry a leading ``[num_steps]`` axis, and ``final_step``
    describes the next, untaken step, for bootstrapping.
    """
    step_fn = partial(env_step, env=env, model=model)
    init_carry = (model_state, env_state, last_obs, rng)
    (_model_state, env_state, last_obs, rng), trajectory = jax.lax.scan(step_fn, init_carry, xs=None, length=num_steps)
    final_step = FinalStep(obs=last_obs, stage=env_state.dialog.communicative_round_stage, acting=env.acting_agents(env_state))
    return env_state, last_obs, rng, trajectory, final_step
