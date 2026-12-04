"""The training loop: alternate rollouts and model updates.

Knows only ``SignificationEnv`` and the ``CommunicationModel`` protocol
(``agents.communication_model``); what the agents are and how they learn is the model's
business.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from signification.env import SignificationEnv
from training.config import ExperimentConfig
from training.rollout import collect_rollout, summarize_rollout
from training.wandb_log import log_step


def build_env(config: ExperimentConfig) -> SignificationEnv:
    """Build ``SignificationEnv`` with the pairing and turn-schedule functions wired in."""
    return config.env.build(
        num_agents=config.pairing.num_agents,
        pairing_fn=config.pairing.build(),
        schedule_fn=config.schedule.build(),
    )


def make_train(config: ExperimentConfig):
    env = build_env(config)
    model = config.model.build(env)

    def train(rng):
        model_rng, env_rng, loop_rng = jax.random.split(rng, 3)
        model_state = model.init(model_rng)
        env_state, init_obs = env.reset(env_rng)

        def _update_step(carry, _):
            model_state, env_state, last_obs, running_return, iteration = carry
            step_rng = jax.random.fold_in(loop_rng, iteration)
            rollout_rng, update_rng = jax.random.split(step_rng)

            env_state, last_obs, _rollout_rng, trajectory = collect_rollout(
                model, model_state, env, env_state, last_obs, rollout_rng, config.rollout_length
            )
            running_return, env_metrics = summarize_rollout(trajectory, running_return)
            model_state, model_metrics = model.update(update_rng, model_state, trajectory)
            metrics = {**env_metrics, **model_metrics}
            log_step(iteration, metrics)

            carry = (model_state, env_state, last_obs, running_return, iteration + 1)
            return carry, metrics

        init_return = jnp.zeros((env.num_agents,), dtype=jnp.float32)
        initial_carry = (model_state, env_state, init_obs, init_return, jnp.asarray(0, dtype=jnp.int32))
        (model_state, env_state, _, _, _), metrics = jax.lax.scan(
            _update_step,
            initial_carry,
            xs=None,
            length=config.num_iterations,
        )

        return dict(model_state=model_state, metrics=metrics)

    return train
