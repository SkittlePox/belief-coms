"""The e2e communication model: an utterance (speaker) population and a belief (listener)
population, each trained with IPPO.

Implements ``agents.communication_model.CommunicationModel``. Every agent belongs to both
populations: on an utterance stage the utterance population speaks from (b_e, b̄_o, b̿_e),
and on a belief stage the belief population hears the rendered utterance and samples a new
b_e. ``AgentInferenceConfig`` picks whether each population runs its own e2e network or
the ToM skeletons in ``inference_agents``. The two populations are trained independently,
each with its own optimizer, masked GAE and PPO.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

from agents.e2e.agent_execution import AgentInferenceConfig
from agents.communication_model import FinalStep, StepActions, Trajectory
from agents.e2e.e2e_belief_agents import E2EBeliefAgentConfig
from agents.e2e.e2e_utterance_agents import E2EUtteranceAgentConfig
from communication.stacked_signification_decpomdp import BELIEF_STAGE, UTTERANCE_STAGE
from tools.utterance_rendering import paint_multiple_splines
from training.advantages import from_next_step, masked_gae
from training.optimizer import OptimizerConfig
from training.ppo_update import PPOConfig, update_population


class E2EModelState(NamedTuple):
    """Both populations' batched TrainStates (leading ``[num_agents]`` axis on params)."""

    utterance_train_states: TrainState
    belief_train_states: TrainState


class E2ERecord(NamedTuple):
    """What one ``act`` keeps for ``update``; every array is ``[num_agents, ...]``.

    Both populations run on every step and every row; ``update`` masks each to its own
    decisions (its stage, rows in ``Trajectory.acting``). The inputs are stored so PPO can
    re-run each network under fresh params.
    """

    utterance_inputs: Tuple[jnp.ndarray, ...]  # (b_e, b̄_o, b̿_e), each [num_agents, belief_dim]
    utterance_action: jnp.ndarray  # [num_agents, utterance_action_dim]
    utterance_log_prob: jnp.ndarray  # [num_agents]
    utterance_value: jnp.ndarray  # [num_agents]
    belief_inputs: Tuple[jnp.ndarray, ...]  # (b_e, b̄_o, b̿_e, utterance image), each [num_agents, ...]
    belief_action: jnp.ndarray  # [num_agents, belief_dim]  (a new b_e on the simplex)
    belief_log_prob: jnp.ndarray  # [num_agents]
    belief_value: jnp.ndarray  # [num_agents]


class AdvantageOutputs(NamedTuple):
    """Per-population GAE results; every array is ``[num_steps, num_agents]``.

    ``*_targets`` are the value-function regression targets (advantage + value). Valid only
    at that population's own decisions (see ``training.advantages``).
    """

    utterance_advantages: jnp.ndarray
    utterance_targets: jnp.ndarray
    belief_advantages: jnp.ndarray
    belief_targets: jnp.ndarray


def decision_masks(stage, acting):
    """``(utterance_decisions, belief_decisions)``, each ``[..., num_agents]`` bool: the
    speakers on utterance stages and the listeners on belief stages. ``stage`` is
    ``[...]``, ``acting`` is ``[..., num_agents]``."""
    return (stage == UTTERANCE_STAGE)[..., None] & acting, (stage == BELIEF_STAGE)[..., None] & acting


def compute_advantages(
    trajectory: Trajectory, last_utterance_value, last_belief_value, gamma: float, gae_lambda: float
) -> AdvantageOutputs:
    """Per-population advantages + value targets from a rollout.

    Listeners decide on belief stages, where the act reward lands. Speakers decide on
    utterance stages and take the reward from the following belief stage. Each population
    is masked to its own decisions. ``last_*_value`` (``[num_agents]``) is each agent's
    value at its next decision after the rollout, or 0 to treat the rollout's end as the
    episode's end.
    """
    reward = trajectory.reward  # [num_steps, num_agents]
    done = trajectory.done.astype(reward.dtype)  # [num_steps]
    utterance_decisions, belief_decisions = decision_masks(trajectory.stage, trajectory.acting)

    belief_advantages, belief_targets = masked_gae(
        trajectory.record.belief_value, reward, done, belief_decisions, last_belief_value, gamma, gae_lambda
    )
    utterance_advantages, utterance_targets = masked_gae(
        trajectory.record.utterance_value,
        from_next_step(reward),
        from_next_step(done),
        utterance_decisions,
        last_utterance_value,
        gamma,
        gae_lambda,
    )
    return AdvantageOutputs(
        utterance_advantages=utterance_advantages,
        utterance_targets=utterance_targets,
        belief_advantages=belief_advantages,
        belief_targets=belief_targets,
    )


def _masked_mean(x, mask):
    """Mean of ``x`` over ``mask`` (0 when the mask is empty)."""
    return (x * mask).sum() / jnp.maximum(mask.sum(), 1)


def _batched_train_states(network: nn.Module, tx, rng, num_agents, *init_inputs) -> TrainState:
    """Init ``num_agents`` independent parameter sets and wrap each in a TrainState.

    A single network *definition* is shared by every agent, but each agent gets its own
    randomly initialized params (one per split of ``rng``) and its own optimizer state.
    Rather than a Python list of TrainStates, we ``vmap`` the per-agent init so the result
    is one TrainState pytree with a leading ``num_agents`` axis on the array leaves
    (params, opt_state, step); the static fields (``apply_fn``, ``tx``) are shared. That
    batched layout is what lets execution and the update ``vmap``/scan over agents.

    ``init_inputs`` are the dummy forward-pass inputs (batch dimension of 1) whose shapes
    seed the parameter shapes; they are identical across agents, so they stay outside the
    vmap.
    """

    def init_one(key):
        params = network.init(key, *init_inputs)
        return TrainState.create(apply_fn=network.apply, params=params, tx=tx)

    return jax.vmap(init_one)(jax.random.split(rng, num_agents))


@dataclasses.dataclass(frozen=True)
class E2ECommunicationModel:
    """See the module docstring. Built by ``E2ECommunicationModelConfig.build(env)``."""

    config: E2ECommunicationModelConfig
    num_agents: int
    belief_dim: int
    utterance_action_dim: int

    def render_utterances(self, rng, utterances):
        """``[..., utterance_action_dim]`` utterances -> ``[..., D, D]`` images, as the
        listener perceives them. ``rng`` is unused today but kept for stochastic rendering."""
        return paint_multiple_splines(utterances, self.config.utterance_image_dim)

    def init(self, rng) -> E2EModelState:
        belief_rng, utterance_rng = jax.random.split(rng)
        image_dim = self.config.utterance_image_dim
        # Dummy inputs to shape-init the params: valid belief levels (uniform over the
        # simplex -- zeros would send the log-priors to -inf) and a rendered utterance
        # image. Batch dim of 1; shared across agents.
        dummy_belief = jnp.full((1, self.belief_dim), 1.0 / self.belief_dim)
        dummy_image = jnp.zeros((1, image_dim, image_dim))
        belief_train_states = _batched_train_states(
            self.config.belief_agents.build(),
            self.config.belief_optimizer.build(),
            belief_rng,
            self.num_agents,
            dummy_belief,
            dummy_belief,
            dummy_belief,
            dummy_image,
        )
        utterance_train_states = _batched_train_states(
            self.config.utterance_agents.build(utterance_action_dim=self.utterance_action_dim),
            self.config.utterance_optimizer.build(),
            utterance_rng,
            self.num_agents,
            dummy_belief,
            dummy_belief,
            dummy_belief,
        )
        return E2EModelState(utterance_train_states=utterance_train_states, belief_train_states=belief_train_states)

    def act(self, rng, state: E2EModelState, obs, stage) -> Tuple[StepActions, E2ERecord]:
        ego_beliefs, other_belief_estimates, second_order_ego_estimates, heard_utterances = obs
        utt_rng, bel_rng, render_rng = jax.random.split(rng, 3)
        inference = self.config.inference

        # --- Utterance (speaker) population ----------------------------------
        utterance_inputs = (ego_beliefs, other_belief_estimates, second_order_ego_estimates)
        utterance_actions, utterance_log_probs, utterance_values = inference.run_utterance_agents(
            utt_rng, state.utterance_train_states, state.belief_train_states, *utterance_inputs, self.render_utterances
        )

        # --- Belief (listener) population ------------------------------------
        # The belief agent consumes a RENDERED utterance image. get_obs NaNs the heard
        # utterances on the UTTERANCE stage (the belief output there is masked out of
        # GAE/PPO anyway), and painting NaN splines would bake NaNs into the stored image
        # -- which can later poison masked reductions/gradients. So render only on the
        # belief stage and use a zero canvas otherwise. lax.cond (not where) genuinely skips
        # the paint on utterance steps, since the rollout scans act rather than vmapping it.
        image_dim = self.config.utterance_image_dim
        utterance_images = jax.lax.cond(
            stage == BELIEF_STAGE,
            lambda: self.render_utterances(render_rng, heard_utterances),
            lambda: jnp.zeros((self.num_agents, image_dim, image_dim), dtype=jnp.float32),
        )  # [num_agents, D, D]
        belief_inputs = (ego_beliefs, other_belief_estimates, second_order_ego_estimates, utterance_images)
        listener_ego_beliefs, belief_log_probs, belief_values = inference.run_belief_agents(
            bel_rng, state.belief_train_states, state.utterance_train_states, *belief_inputs, self.render_utterances
        )

        # SKELETON: the agents don't produce b̄_o / b̿_e yet, so hand back each agent's
        # current estimates from its obs unchanged. Shapes and plumbing are correct, but the
        # estimates never move from communication; replace once we decide what produces them.
        actions = StepActions(
            utterance_actions=utterance_actions,
            speaker_other_belief_estimate_actions=other_belief_estimates,
            speaker_second_order_ego_estimate_actions=second_order_ego_estimates,
            listener_ego_belief_actions=listener_ego_beliefs,
            listener_other_belief_estimate_actions=other_belief_estimates,
            listener_second_order_ego_estimate_actions=second_order_ego_estimates,
        )
        record = E2ERecord(
            utterance_inputs=utterance_inputs,
            utterance_action=utterance_actions,
            utterance_log_prob=utterance_log_probs,
            utterance_value=utterance_values,
            belief_inputs=belief_inputs,
            belief_action=listener_ego_beliefs,
            belief_log_prob=belief_log_probs,
            belief_value=belief_values,
        )
        return actions, record

    def update(self, rng, state: E2EModelState, trajectory: Trajectory, final_step: FinalStep):
        """GAE per population, then ``config.ppo.update_epochs`` of PPO on each, masked to
        its own decisions. In "tom" mode PPO still re-runs each agent's own e2e network: the
        stored log-probs come from that network (see ``inference_agents``).

        Bootstrapping: an agent that decides on ``final_step`` for a population
        bootstraps from that decision's value. Every other agent, and the population whose
        stage ``final_step`` is not, bootstraps from 0, treating the rollout's end as the
        episode's end, since its next decision is not observed.
        """
        bootstrap_rng, utterance_rng, belief_rng = jax.random.split(rng, 3)
        _, final_record = self.act(bootstrap_rng, state, final_step.obs, final_step.stage)
        final_utterance_decisions, final_belief_decisions = decision_masks(final_step.stage, final_step.acting)
        last_utterance_value = jnp.where(final_utterance_decisions, final_record.utterance_value, 0.0)
        last_belief_value = jnp.where(final_belief_decisions, final_record.belief_value, 0.0)

        advantages = compute_advantages(trajectory, last_utterance_value, last_belief_value, self.config.gamma, self.config.gae_lambda)
        record = trajectory.record
        utterance_decisions, belief_decisions = decision_masks(trajectory.stage, trajectory.acting)

        utterance_train_states, utterance_metrics = update_population(
            utterance_rng,
            state.utterance_train_states,
            record.utterance_inputs,
            record.utterance_action,
            record.utterance_log_prob,
            record.utterance_value,
            advantages.utterance_advantages,
            advantages.utterance_targets,
            utterance_decisions,
            self.config.ppo,
        )
        belief_train_states, belief_metrics = update_population(
            belief_rng,
            state.belief_train_states,
            record.belief_inputs,
            record.belief_action,
            record.belief_log_prob,
            record.belief_value,
            advantages.belief_advantages,
            advantages.belief_targets,
            belief_decisions,
            self.config.ppo,
        )

        metrics = {
            "utterance_advantage_mean": _masked_mean(advantages.utterance_advantages, utterance_decisions),
            "belief_advantage_mean": _masked_mean(advantages.belief_advantages, belief_decisions),
            **{f"utterance_{k}": v for k, v in utterance_metrics.items()},
            **{f"belief_{k}": v for k, v in belief_metrics.items()},
        }
        return E2EModelState(utterance_train_states=utterance_train_states, belief_train_states=belief_train_states), metrics

    def debug_samples(self, state: E2EModelState, rng, debug_batch: int = 8):
        """DEBUG-only: push one shared random input batch through every agent of both
        populations, save a plot of each population's samples, and return the outputs.

        Every agent sees identical inputs, so any difference in their outputs is
        attributable purely to parameter-init randomness -- a sanity check on the init.
        Outputs have a leading ``[num_agents, batch, ...]`` shape. The concrete distribution
        parameters + a sample are pulled out INSIDE the vmap (where each distribution is
        un-batched): a vmapped distrax distribution's batch_shape metadata doesn't track the
        agent axis, which breaks its .loc/.mean accessors.
        """
        from tools.visualization import plot_belief_states, plot_utterances

        image_dim = self.config.utterance_image_dim
        db_belief, db_image, db_bs, db_us = jax.random.split(rng, 4)
        # One shared belief batch (valid simplex points -- the Dirichlet heads take its log)
        # fed to BOTH populations as every belief level.
        debug_belief = jax.random.dirichlet(db_belief, jnp.ones(self.belief_dim), shape=(debug_batch,))
        debug_utterance_image = jax.random.uniform(db_image, (debug_batch, image_dim, image_dim))

        def belief_forward(params, sample_key):
            dist, value = state.belief_train_states.apply_fn(params, debug_belief, debug_belief, debug_belief, debug_utterance_image)
            return dist.concentration, dist.sample(seed=sample_key), value

        belief_concentration, belief_sample, belief_value = jax.vmap(belief_forward, in_axes=(0, None))(
            state.belief_train_states.params, db_bs
        )

        def utterance_forward(params, sample_key):
            dist, value = state.utterance_train_states.apply_fn(params, debug_belief, debug_belief, debug_belief)
            return dist.loc, dist.scale_diag, dist.sample(seed=sample_key), value

        utterance_loc, utterance_scale, utterance_sample, utterance_value = jax.vmap(utterance_forward, in_axes=(0, None))(
            state.utterance_train_states.params, db_us
        )
        # [num_agents, batch, D, D]. Requires utterance_action_dim to be a multiple of 6.
        utterance_render = jax.vmap(lambda utterances: self.render_utterances(None, utterances))(utterance_sample)

        # Plot batch element 0 across every agent, so the spread between panels reflects
        # parameter-init randomness alone.
        agent_titles = [f"agent {i}" for i in range(self.num_agents)]
        belief_fig = plot_belief_states(belief_sample[:, 0], titles=agent_titles, fig_title="Sampled beliefs (debug, batch 0)")
        utterance_fig = plot_utterances(
            utterance_render[:, 0], image_dim=image_dim, titles=agent_titles, fig_title="Sampled utterances (debug, batch 0)"
        )
        belief_fig.savefig("belief_debug.png", dpi=150)
        utterance_fig.savefig("utterance_debug.png", dpi=150)

        return dict(
            belief_debug_concentration=belief_concentration,
            belief_debug_sample=belief_sample,
            belief_debug_value=belief_value,
            utterance_debug_loc=utterance_loc,
            utterance_debug_scale=utterance_scale,
            utterance_debug_sample=utterance_sample,
            utterance_debug_value=utterance_value,
            utterance_debug_render=utterance_render,
            belief_debug_fig=belief_fig,
            utterance_debug_fig=utterance_fig,
        )


@dataclasses.dataclass(frozen=True)
class E2ECommunicationModelConfig:
    """Knobs for ``E2ECommunicationModel``: both populations' architectures and optimizers,
    how they run, how utterances are rendered for the listener, and the training rule."""

    utterance_agents: E2EUtteranceAgentConfig = dataclasses.field(default_factory=E2EUtteranceAgentConfig)
    belief_agents: E2EBeliefAgentConfig = dataclasses.field(default_factory=E2EBeliefAgentConfig)
    # Separate optimizers: the two populations are trained independently.
    utterance_optimizer: OptimizerConfig = dataclasses.field(default_factory=OptimizerConfig)
    belief_optimizer: OptimizerConfig = dataclasses.field(default_factory=OptimizerConfig)
    # How agents run during rollouts: e2e (own network only) or ToM (reasoning through the
    # partner's model). See agents.e2e.agent_execution.
    inference: AgentInferenceConfig = dataclasses.field(default_factory=AgentInferenceConfig)
    # Side of the square canvas the listener sees an utterance painted on.
    utterance_image_dim: int = 32
    # GAE discount and trace-decay.
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo: PPOConfig = dataclasses.field(default_factory=PPOConfig)

    def build(self, env) -> E2ECommunicationModel:
        return E2ECommunicationModel(
            config=self,
            num_agents=env.num_agents,
            belief_dim=env.belief_dim,
            utterance_action_dim=env.utterance_action_dim,
        )
