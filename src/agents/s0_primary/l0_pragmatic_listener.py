"""The L0 pragmatic listener: a listener that simulates its speaker.

The listener proposes K beliefs its speaker might hold, then weighs them by how likely
its model of the speaker would have been to emit the heard utterance from each:

    L_0(j | u) = σ_ψ(u | b_S^(j)) w_j / Σ_j' σ_ψ(u | b_S^(j')) w_j'

- b_S^(j), w: the K proposed speaker beliefs and their prior weights, ``w =
  softmax(prior_logits)``, from the listener's proposal network
  (``l0_belief_proposals``), run on the listener's own belief levels (b_e, b̄_o, b̿_e).
- σ_ψ: the listener's model of the speaker, a literal speaker (``s0_utterance_agents``)
  run with the listener's own weights.

For PPO, the listener's action is the K proposals plus the chosen index j, with log-prob
``joint_log_prob``. The proposal network decides before the utterance arrives, so its
value, which sees only the belief levels, is the critic for that decision.
"""

from __future__ import annotations

import dataclasses

import distrax
import flax.linen as nn
import jax


@dataclasses.dataclass(frozen=True)
class L0PragmaticListener:
    """L0 over the K proposals, given the speaker model and proposal network definitions.

    The weights are passed per call, so one listener definition serves every agent (each
    with its own weights) and the result is differentiable with respect to both.

    ``__call__`` samples the K proposals; ``evaluate`` re-runs L0 on proposals sampled
    earlier (e.g. stored in a rollout, for the PPO recompute). Given the same proposals,
    both return the same values and gradients: the sampled proposals are actions, so no
    gradient flows through the sampling.

    Fields:
        speaker: a literal-speaker network, ``ego_belief -> (pi over utterances, value)``.
        proposals: a proposal network, ``(b_e, b̄_o, b̿_e) -> (Dirichlet with batch
            [..., K], prior_logits [..., K], value)``.
    """

    speaker: nn.Module
    proposals: nn.Module

    def __call__(self, speaker_params, proposal_params, ego_belief, other_belief_estimate, second_order_ego_estimate, unrendered_utterance, seed):
        """Sample K speaker beliefs and return L_0 over them for the heard utterance.

        Args:
            speaker_params, proposal_params: the listener's weights for each network.
            ego_belief, other_belief_estimate, second_order_ego_estimate: ``[..., S]``, the
                listener's b_e, b̄_o (its estimate of the speaker's belief) and b̿_e.
            unrendered_utterance: ``[..., utterance_action_dim]``, the raw utterance-action
                vector the listener heard.
            seed: PRNGKey for sampling the K proposed beliefs.

        Returns ``(speaker_beliefs, posterior, proposal_pi, value)``, where ``[...]`` is the
        inputs' leading batch shape:
            speaker_beliefs: ``[..., K, S]``, the proposed b_S^(j).
            posterior: Categorical over j with batch shape ``[...]``, i.e. L_0(j | u).
            proposal_pi: the proposal network's K Dirichlets, batch shape ``[..., K]``.
            value: ``[...]``, the proposal network's value.
        """
        proposal_pi, prior_logits, value = self.proposals.apply(proposal_params, ego_belief, other_belief_estimate, second_order_ego_estimate)
        speaker_beliefs = jax.lax.stop_gradient(proposal_pi.sample(seed=seed))  # [..., K, S]
        posterior = self._posterior(speaker_params, prior_logits, speaker_beliefs, unrendered_utterance)
        return speaker_beliefs, posterior, proposal_pi, value

    def evaluate(
        self, speaker_params, proposal_params, ego_belief, other_belief_estimate, second_order_ego_estimate, unrendered_utterance, speaker_beliefs
    ):
        """L_0 over given proposals ``speaker_beliefs`` (``[..., K, S]``) instead of fresh
        samples. Other arguments as in ``__call__``.

        Returns ``(posterior, proposal_pi, value)``, as in ``__call__``.
        """
        proposal_pi, prior_logits, value = self.proposals.apply(proposal_params, ego_belief, other_belief_estimate, second_order_ego_estimate)
        posterior = self._posterior(speaker_params, prior_logits, speaker_beliefs, unrendered_utterance)
        return posterior, proposal_pi, value

    def _posterior(self, speaker_params, prior_logits, speaker_beliefs, unrendered_utterance):
        # σ_ψ(u | b_S^(j)) for every j at once: the speaker runs on all K beliefs, and the
        # utterance broadcasts against the K axis. The speaker's distribution is over raw
        # utterance-action vectors, so u is the unrendered utterance.
        speaker_pi, _ = self.speaker.apply(speaker_params, speaker_beliefs)  # batch [..., K]
        log_likelihood = speaker_pi.log_prob(unrendered_utterance[..., None, :])  # [..., K]

        # The equation in log space: log w_j = log_softmax(prior_logits), and the
        # normalizing sum over j' is the final log_softmax.
        log_weights = jax.nn.log_softmax(prior_logits)
        log_posterior = jax.nn.log_softmax(log_likelihood + log_weights)
        return distrax.Categorical(logits=log_posterior)


def joint_log_prob(proposal_pi, speaker_beliefs, posterior, choice):
    """Log-prob of the listener's whole action: the K proposals, then the chosen index.

        log π(b_1..b_K, j | s, u) = Σ_k log Dir_k(b_k | s) + log L_0(j | u)

    Exact for how the action was sampled, so it is the PPO log-prob. It trains every
    Dirichlet (unchosen proposals also shaped which j was chosen) and, through L_0, the
    prior logits and the speaker model.

    Args:
        proposal_pi, speaker_beliefs, posterior: as returned by ``L0PragmaticListener``.
        choice: ``[...]`` int, the chosen index j.

    Returns ``[...]``.
    """
    proposals_log_prob = proposal_pi.log_prob(speaker_beliefs).sum(axis=-1)  # sum over K
    return proposals_log_prob + posterior.log_prob(choice)
