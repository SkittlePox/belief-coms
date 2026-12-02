# Agent notes (revised 2026-12-01)

Where the agents stand and what is still open.

The training loop sees the agents only through the `CommunicationModel` protocol
(`communication_model.py`). Models are picked on the CLI from `ModelConfig` in
`training/config.py`:
- `model:static`: `StaticCommunicationModel` (`static/static_communication_model.py`)
  never learns; a reference for checking the env, the loop and logging.

A new speaker/listener design is a new model (a package here, added to `ModelConfig`),
not a change to `training/`. `tests/test_communication_models.py` checks every model in
`ModelConfig` against the protocol. Shared RL / PPO / GAE building blocks live in
`agents/rl/` (`advantages.py`, `ppo_update.py`, `optimizer.py`).

## Current agents (`s0_primary/`)

s0 utterance agent (literal speaker, or emission network), `s0_primary/s0_utterance_agents.py`
- Inputs:  b_e
- Outputs: a MultivariateNormalDiag over utterances, and a value
- Not yet wired into a `CommunicationModel`.

L0 belief proposal network (listener), `s0_primary/l0_belief_proposals.py`
- Inputs:  b_e, b̄_o, b̿_e
- Outputs: K Dirichlets over the speaker's belief (one belief sampled from each), K prior
  logits over those proposals, and a value
- Not yet wired into a `CommunicationModel`.

L0 pragmatic listener, `s0_primary/l0_pragmatic_listener.py`
- Simulates its speaker: L_0(j | u) ∝ σ_ψ(u | b_S^(j)) w_j over the K proposals, with
  b_S^(j) and w = softmax(prior logits) from the L0 proposal network, and σ_ψ the s0
  utterance agent. Runs on the listener's own weights for both networks.
- Inputs:  both networks' weights, b_e, b̄_o, b̿_e, the heard unrendered utterance, a seed
- Outputs: the K proposed speaker beliefs, a Categorical over them, the proposal network's
  Dirichlets and value. `evaluate` re-runs it on stored proposals; `joint_log_prob` is the
  PPO log-prob of the whole action (K proposals, then the chosen index), compatible with
  `agents.rl.ppo_update.update_population(..., eval_fn=...)`.
- Not yet wired into a `CommunicationModel`.

## What `step_env` asks of a `CommunicationModel`

Every argument is by holder, like `get_obs`: row i is what agent i produced, so an agent
emits each quantity in the same row it observes it in. `step_env` stores b̄_o by subject
internally and does that routing itself.

Utterance stage: read from the speakers' rows.
- `utterance_actions`
    The utterance.
- `speaker_other_belief_estimate_actions`
    b̄_o: what the speaker thinks the listener now believes.
- `speaker_second_order_ego_estimate_actions`
    b̿_e: what the speaker thinks the listener now believes about it.

Belief stage: read from the listeners' rows.
- `listener_ego_belief_actions`
    b_e: the listener's new belief.
- `listener_other_belief_estimate_actions`
    b̄_o: what the listener thinks the speaker believes.
- `listener_second_order_ego_estimate_actions`
    b̿_e: what the listener thinks the speaker now believes about it.

The speaker's own b_e does not change from uttering. Any belief/estimate a model does not
update during communication can be passed through from `get_obs` (observations at each
act still update all three levels).
