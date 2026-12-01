# Agent notes (revised 2026-12-01)

Where the agents stand and what is still open.

The training loop sees the agents only through the `CommunicationModel` protocol
(`communication_model.py`). Models are picked on the CLI from `ModelConfig` in
`training/config.py`:
- `model:e2e`: `E2ECommunicationModel` (`e2e/e2e_communication_model.py`) runs and trains
  the two e2e populations below.
- `model:static`: `StaticCommunicationModel` (`static/static_communication_model.py`)
  never learns; a reference for checking the env, the loop and logging.

A different speaker/listener design is a new model (a package here, added to
`ModelConfig`), not a change to `training/`. `tests/test_communication_models.py` checks
every model in the union against the protocol.

## Current agents

e2e utterance agent (speaker), `e2e/e2e_utterance_agents.py`
- Inputs:  b_e, b̄_o, b̿_e
- Outputs: a MultivariateNormalDiag over utterances, and a value

e2e belief agent (listener), `e2e/e2e_belief_agents.py`
- Inputs:  b_e, b̄_o, b̿_e, the rendered utterance
- Outputs: a Dirichlet over the new b_e, and a value

s0 utterance agent (literal speaker, or emission network), `s0_primary/s0_utterance_agents.py`
- Inputs:  b_e
- Outputs: a MultivariateNormalDiag over utterances, and a value
- Not yet used by any communication model.

L0 belief proposal network (listener), `s0_primary/l0_belief_proposals.py`
- Inputs:  b_e, b̄_o, b̿_e
- Outputs: K Dirichlets over the speaker's belief (one belief sampled from each), K prior
  logits over those proposals, and a value
- Not yet used by any communication model.

L0 pragmatic listener, `s0_primary/l0_pragmatic_listener.py`
- Simulates its speaker: L_0(j | u) ∝ σ_ψ(u | b_S^(j)) w_j over the K proposals, with
  b_S^(j) and w = softmax(prior logits) from the L0 proposal network, and σ_ψ the s0
  utterance agent. Runs on the listener's own weights for both networks.
- Inputs:  both networks' weights, b_e, b̄_o, b̿_e, the heard unrendered utterance, a seed
- Outputs: the K proposed speaker beliefs, a Categorical over them, the proposal network's
  Dirichlets and value. `evaluate` re-runs it on stored proposals; `joint_log_prob` is the
  PPO log-prob of the whole action (K proposals, then the chosen index).
- Not yet used by any communication model.

The belief agent's Dirichlet concentration is `softplus(logits) + 1e-4`. With
`multiply_by_ego_belief` on (the default), the logits are `log b_e + log L`, which never
gains support b_e didn't have but gives `+inf` log-probs where b_e is zero (B1 in
`docs/codebase_overview.md`). With it off, the logits are `log L` alone.

`--model.inference.mode` (`e2e/agent_execution.py`) picks how the agents run:
- `e2e`: each agent runs its own network.
- `tom`: the executors in `e2e/inference_agents.py` reason through the partner
  population's network. These are skeletons that currently behave like `e2e`.

The e2e networks are the basis of inferential communication: the ToM executors use them
as each agent's own policy and as its model of its partner. Names may change as the
inferential agents take shape.

## What `step_env` asks of the agents

Every argument is by holder, like `get_obs`: row i is what agent i produced, so an agent
emits each quantity in the same row it observes it in. `step_env` stores b̄_o by subject
internally and does that routing itself.

Utterance stage: read from the speakers' rows.
- `utterance_actions`
    The utterance. Produced by the utterance agent.
- `speaker_other_belief_estimate_actions`
    b̄_o: what the speaker thinks the listener now believes. Passed through.
- `speaker_second_order_ego_estimate_actions`
    b̿_e: what the speaker thinks the listener now believes about it. Passed through.

Belief stage: read from the listeners' rows.
- `listener_ego_belief_actions`
    b_e: the listener's new belief. Produced by the belief agent.
- `listener_other_belief_estimate_actions`
    b̄_o: what the listener thinks the speaker believes. Passed through.
- `listener_second_order_ego_estimate_actions`
    b̿_e: what the listener thinks the speaker now believes about it. Passed through.

The speaker's own b_e does not change from uttering. "Passed through" means
`E2ECommunicationModel.act` hands back each agent's observed values (a marked SKELETON
block), so communication never moves b̄_o or b̿_e. Observations at each act still update
them.

## Open: what produces the new b̄_o and b̿_e?

1. Sampled PPO actions. Extra Dirichlet heads, with the action's log-prob summed over
   heads. Tried on 2026-11-25 and backed out in favour of single-output agents.
2. Deterministic heads. Not sampled and not in the PPO ratio; trained by a separate loss,
   or untrained at first.
3. Inference through the partner's network. E.g. the speaker runs the listener's belief
   network on its own rendered utterance to get the listener's b̄_o. The ToM skeletons in
   `e2e/inference_agents.py` are where this would go.

## Code that changes with the decision

- `e2e/e2e_communication_model.py`: the SKELETON block in `act` that passes the four
  estimates through, `E2ERecord` (one action array per population), and `update`.
- `training/ppo_update.py`: one log-prob per action (only if the estimates become sampled
  actions).
- `e2e/e2e_*_agents.py` and/or `e2e/inference_agents.py`: whatever produces the estimates.
