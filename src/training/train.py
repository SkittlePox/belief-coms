"""The training loop: alternate rollouts and model updates.

Knows only ``SignificationEnv`` and the ``CommunicationModel`` protocol
(``agents.communication_model``); what the agents are and how they learn is the model's
business.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from communication.stacked_signification_decpomdp import SignificationEnv
from training.config import ExperimentConfig
from training.rollout import collect_rollout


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
            model_state, env_state, last_obs, iteration = carry
            step_rng = jax.random.fold_in(loop_rng, iteration)
            rollout_rng, update_rng = jax.random.split(step_rng)

            env_state, last_obs, _rollout_rng, trajectory = collect_rollout(
                model, model_state, env, env_state, last_obs, rollout_rng, config.rollout_length
            )
            model_state, metrics = model.update(update_rng, model_state, trajectory)

            carry = (model_state, env_state, last_obs, iteration + 1)
            return carry, metrics

        initial_carry = (model_state, env_state, init_obs, jnp.asarray(0, dtype=jnp.int32))
        (model_state, env_state, _, _), metrics = jax.lax.scan(
            _update_step,
            initial_carry,
            xs=None,
            length=config.num_iterations,
        )

        return dict(model_state=model_state, metrics=metrics)

    return train
