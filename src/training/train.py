"""The training loop: alternate rollouts and model updates.

Knows only the env and the ``CommunicationModel`` protocol (``agents.communication_model``);
what the agents are and how they learn is the model's business.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from communication.stacked_signification_decpomdp import StackedSignificationDecPOMDP
from training.config import ExperimentConfig
from training.rollout import collect_rollout


def build_env(config: ExperimentConfig) -> StackedSignificationDecPOMDP:
    """The stacked DecPOMDP, with the assignment and communication-scheme functions wired in.

    The env config assembles the stacked params + optimal-policy bundle from the selected
    games. Shared by ``make_train`` and ``training.inspect_rollout``.
    """
    return config.environment.build(
        num_agents=config.role_assignment.num_agents,
        assignment_fn=config.role_assignment.build(),
        communication_scheme_fn=config.communication.build(),
    )


def make_train(config: ExperimentConfig):
    env = build_env(config)
    model = config.model.build(env)

    def train(rng):
        model_rng, env_rng, loop_rng = jax.random.split(rng, 3)
        model_state = model.init(model_rng)

        # Reset the env ONCE up front; the resulting env_state is threaded through the scan
        # carry so the rollout continues across update steps rather than restarting each
        # iteration. (The stacked env never terminates -- it re-routes at episode boundaries
        # internally -- so a single reset is all it needs; see StackedSignificationDecPOMDP.)
        env_state, init_obs = env.reset(env_rng)

        # One _update_step is a single training iteration; we scan it num_iterations times.
        # Per-iteration randomness is derived by folding the iteration index into the base
        # loop key rather than pre-splitting num_iterations keys via xs: with potentially
        # very many iterations, materializing that whole key array up front is wasteful,
        # whereas fold_in costs nothing to carry. The scanned output is per-iteration
        # metrics, stacked along the leading (iteration) axis.
        def _update_step(carry, _):
            model_state, env_state, last_obs, iteration = carry
            step_rng = jax.random.fold_in(loop_rng, iteration)
            rollout_rng, update_rng = jax.random.split(step_rng)

            # 1) Roll out: scan the model and the env for rollout_length stages. The final
            #    env_state/last_obs are threaded back into the carry so the rollout
            #    continues across iterations.
            env_state, last_obs, _rollout_rng, trajectory, final_step = collect_rollout(
                model, model_state, env, env_state, last_obs, rollout_rng, config.rollout_length
            )

            # 2) Update: the model trains on the rollout however it likes, with the next,
            #    untaken step available for bootstrapping.
            model_state, metrics = model.update(update_rng, model_state, trajectory, final_step)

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
