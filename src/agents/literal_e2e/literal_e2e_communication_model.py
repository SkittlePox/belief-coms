"""End-to-end literal speaker + literal listener ``CommunicationModel`` baseline.

Pairs ``LiteralSpeakerAgent`` (``(b_e, b̄_o, b̿_e) -> (MultivariateNormalDiag, V)``) and
``LiteralListenerAgent`` (``(utterance, b_e, b̄_o) -> (Dirichlet(b_e'), Dirichlet(b̄_o'), V)``)
into two independent population ``TrainState``s trained with semi-MDP GAE and IPPO.

Model-specific W&B metrics (``speaker/*``, ``listener/*``, ``rl/*``) are returned directly
from ``update`` as scalar JAX arrays; ``training/train.py`` merges them with ``env/*``
metrics and streams everything through ``training/wandb_log.py`` without any model-specific
coupling in ``training/``.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

from agents.communication_model import AgentBeliefs, AgentObs, Metrics, StepActions, Trajectory
from agents.literal_e2e.literal_listener_agent import LiteralListenerConfig
from agents.literal_e2e.literal_speaker_agent import LiteralSpeakerConfig
from rl.advantages import GAEConfig, belief_gae, decision_masks, utterance_gae
from rl.optimizer import OptimizerConfig
from rl.ppo_update import PPOConfig, PolicyEval, batched_train_states, execute_agents, update_population
from signification.env import UTTERANCE_STAGE


class LiteralE2EState(NamedTuple):
    """Population ``TrainState``s trained by ``LiteralE2ECommunicationModel``."""

    speaker: TrainState
    listener: TrainState


class LiteralE2ERecord(NamedTuple):
    """Per-stage rollout quantities stored by ``act`` and consumed by ``update``."""

    obs_beliefs: AgentBeliefs  # each [num_agents, S]
    heard_utterance: jnp.ndarray  # [num_agents, U]
    utterances: jnp.ndarray  # [num_agents, U]
    speaker_log_probs: jnp.ndarray  # [num_agents]
    speaker_values: jnp.ndarray  # [num_agents]
    listener_ego_belief: jnp.ndarray  # [num_agents, S]
    listener_speaker_belief: jnp.ndarray  # [num_agents, S]
    listener_log_probs: jnp.ndarray  # [num_agents]
    listener_values: jnp.ndarray  # [num_agents]


def _masked_mean(values: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    count = jnp.maximum(mask.sum(), 1)
    return jnp.where(mask, values, 0.0).sum() / count


@dataclasses.dataclass(frozen=True)
class LiteralE2ECommunicationModel:
    """Implements ``agents.communication_model.CommunicationModel``."""

    config: "LiteralE2ECommunicationModelConfig"
    speaker_net: nn.Module
    listener_net: nn.Module
    num_agents: int
    belief_dim: int
    utterance_dim: int

    def init(self, rng) -> LiteralE2EState:
        spk_rng, lst_rng = jax.random.split(rng)
        dummy_b = jnp.full((self.belief_dim,), 1.0 / self.belief_dim, dtype=jnp.float32)
        dummy_u = jnp.zeros((self.utterance_dim,), dtype=jnp.float32)

        speaker_ts = batched_train_states(
            self.speaker_net,
            self.config.speaker_optimizer.build(),
            spk_rng,
            self.num_agents,
            dummy_b,
            dummy_b,
            dummy_b,
        )
        listener_ts = batched_train_states(
            self.listener_net,
            self.config.listener_optimizer.build(),
            lst_rng,
            self.num_agents,
            dummy_u,
            dummy_b,
            dummy_b,
        )
        return LiteralE2EState(speaker=speaker_ts, listener=listener_ts)

    def act(self, rng, state: LiteralE2EState, obs: AgentObs, stage: jnp.ndarray) -> Tuple[StepActions, LiteralE2ERecord]:
        zero_utt = jnp.zeros((self.num_agents, self.utterance_dim), dtype=jnp.float32)
        zero_scalar = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        # Interior uniform placeholder on inactive listener steps keeps Dirichlet log_prob finite
        # during full-minibatch PPO recompute (avoiding 0 * (-inf) = NaN in reverse-mode autodiff).
        uniform_belief = jnp.full((self.num_agents, self.belief_dim), 1.0 / self.belief_dim, dtype=jnp.float32)

        def act_utterance(step_rng):
            utterances, spk_lp, spk_val = execute_agents(
                step_rng,
                state.speaker,
                obs.beliefs.ego,
                obs.beliefs.partner,
                obs.beliefs.second_order,
            )
            step_actions = StepActions.passthrough(obs, utterances)
            record = LiteralE2ERecord(
                obs_beliefs=obs.beliefs,
                heard_utterance=obs.heard_utterance,
                utterances=utterances,
                speaker_log_probs=spk_lp,
                speaker_values=spk_val,
                listener_ego_belief=uniform_belief,
                listener_speaker_belief=uniform_belief,
                listener_log_probs=zero_scalar,
                listener_values=zero_scalar,
            )
            return step_actions, record

        def act_belief(step_rng):
            def run_one_listener(agent_rng, agent_params, u, eb, sb):
                ego_key, spk_key = jax.random.split(agent_rng)
                ego_pi, spk_pi, val = state.listener.apply_fn(agent_params, u, eb, sb)
                new_ego, lp_e = ego_pi.sample_and_log_prob(seed=ego_key)
                new_spk, lp_s = spk_pi.sample_and_log_prob(seed=spk_key)
                return new_ego, new_spk, lp_e + lp_s, val

            new_ego, new_spk, lst_lp, lst_val = jax.vmap(run_one_listener)(
                jax.random.split(step_rng, self.num_agents),
                state.listener.params,
                obs.heard_utterance,
                obs.beliefs.ego,
                obs.beliefs.partner,
            )
            step_actions = StepActions.passthrough(
                obs,
                zero_utt,
                listener_ego_belief=new_ego,
                listener_partner_belief=new_spk,
                listener_second_order_belief=uniform_belief,
            )
            record = LiteralE2ERecord(
                obs_beliefs=obs.beliefs,
                heard_utterance=obs.heard_utterance,
                utterances=zero_utt,
                speaker_log_probs=zero_scalar,
                speaker_values=zero_scalar,
                listener_ego_belief=new_ego,
                listener_speaker_belief=new_spk,
                listener_log_probs=lst_lp,
                listener_values=lst_val,
            )
            return step_actions, record

        return jax.lax.cond(stage == UTTERANCE_STAGE, act_utterance, act_belief, rng)

    def update(self, rng, state: LiteralE2EState, trajectory: Trajectory) -> Tuple[LiteralE2EState, Metrics]:
        spk_rng, lst_rng = jax.random.split(rng)
        rec: LiteralE2ERecord = trajectory.record
        speaker_mask, listener_mask = decision_masks(trajectory)

        spk_adv, spk_targets = utterance_gae(rec.speaker_values, trajectory, self.config.gae)
        lst_adv, lst_targets = belief_gae(rec.listener_values, trajectory, self.config.gae)

        spk_inputs = (rec.obs_beliefs.ego, rec.obs_beliefs.partner, rec.obs_beliefs.second_order)
        new_speaker, spk_ppo_metrics = update_population(
            spk_rng,
            state.speaker,
            spk_inputs,
            rec.utterances,
            rec.speaker_log_probs,
            rec.speaker_values,
            spk_adv,
            spk_targets,
            speaker_mask,
            self.config.speaker_ppo,
        )

        def listener_eval_fn(params, net_inputs, stored_actions) -> PolicyEval:
            u, eb, sb = net_inputs
            new_ego, new_spk = stored_actions
            ego_pi, spk_pi, values = state.listener.apply_fn(params, u, eb, sb)
            log_probs = ego_pi.log_prob(new_ego) + spk_pi.log_prob(new_spk)
            entropy = ego_pi.entropy() + spk_pi.entropy()
            return PolicyEval(log_probs=log_probs, values=values, entropy=entropy)

        lst_inputs = (rec.heard_utterance, rec.obs_beliefs.ego, rec.obs_beliefs.partner)
        new_listener, lst_ppo_metrics = update_population(
            lst_rng,
            state.listener,
            lst_inputs,
            (rec.listener_ego_belief, rec.listener_speaker_belief),
            rec.listener_log_probs,
            rec.listener_values,
            lst_adv,
            lst_targets,
            listener_mask,
            self.config.listener_ppo,
            eval_fn=listener_eval_fn,
        )

        # Policy distribution diagnostics on updated parameters across active rollout decisions.
        spk_std = jax.vmap(
            lambda p, e, o, s: new_speaker.apply_fn(p, e, o, s)[0].scale_diag.mean(axis=-1),
            in_axes=(0, 1, 1, 1),
            out_axes=1,
        )(new_speaker.params, *spk_inputs)

        def _lst_concs(p, u, e, o):
            ego_pi, spk_est_pi, _ = new_listener.apply_fn(p, u, e, o)
            return ego_pi.concentration.mean(axis=-1), spk_est_pi.concentration.mean(axis=-1)

        ego_conc, spk_conc = jax.vmap(_lst_concs, in_axes=(0, 1, 1, 1), out_axes=1)(
            new_listener.params, *lst_inputs
        )

        metrics: Metrics = {
            **{f"speaker/{k}": v for k, v in spk_ppo_metrics.items() if k != "aux_loss"},
            "speaker/utterance_std": _masked_mean(spk_std, speaker_mask),
            **{f"listener/{k}": v for k, v in lst_ppo_metrics.items() if k != "aux_loss"},
            "listener/ego_conc_mean": _masked_mean(ego_conc, listener_mask),
            "listener/speaker_conc_mean": _masked_mean(spk_conc, listener_mask),
            "rl/speaker_decision_frac": speaker_mask.mean(),
            "rl/listener_decision_frac": listener_mask.mean(),
        }
        return LiteralE2EState(speaker=new_speaker, listener=new_listener), metrics


@dataclasses.dataclass(frozen=True)
class LiteralE2ECommunicationModelConfig:
    """Configuration for ``LiteralE2ECommunicationModel`` (``model:literal-e2e``)."""

    speaker: LiteralSpeakerConfig = dataclasses.field(default_factory=LiteralSpeakerConfig)
    listener: LiteralListenerConfig = dataclasses.field(default_factory=LiteralListenerConfig)
    speaker_optimizer: OptimizerConfig = dataclasses.field(
        default_factory=lambda: OptimizerConfig(learning_rate=1e-4)
    )
    listener_optimizer: OptimizerConfig = dataclasses.field(
        default_factory=lambda: OptimizerConfig(learning_rate=3e-4)
    )
    speaker_ppo: PPOConfig = dataclasses.field(
        default_factory=lambda: PPOConfig(ent_coef=1e-4)
    )
    listener_ppo: PPOConfig = dataclasses.field(
        default_factory=lambda: PPOConfig(ent_coef=1e-4)
    )
    gae: GAEConfig = dataclasses.field(default_factory=GAEConfig)

    def build(self, env) -> LiteralE2ECommunicationModel:
        return LiteralE2ECommunicationModel(
            config=self,
            speaker_net=self.speaker.build(utterance_dim=env.utterance_dim),
            listener_net=self.listener.build(),
            num_agents=env.num_agents,
            belief_dim=env.belief_dim,
            utterance_dim=env.utterance_dim,
        )
