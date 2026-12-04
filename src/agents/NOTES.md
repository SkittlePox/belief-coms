# Agent notes (revised 2026-12-04)

Where the agents stand and what is still open.

The training loop sees the agents only through the `CommunicationModel` protocol
(`communication_model.py`). Models are picked on the CLI from `ModelConfig` in
`training/config.py`:
- `model:static`: `StaticCommunicationModel` (`static/static_communication_model.py`)
  never learns; a reference for checking `SignificationEnv`, the loop and logging.
- `model:literal-e2e`: `LiteralE2ECommunicationModel` (`literal_e2e/`) trains two
  independent populations (`LiteralSpeakerAgent` + `LiteralListenerAgent`) end-to-end with
  semi-MDP GAE and IPPO.

A new speaker/listener design is a new model (a package here, added to `ModelConfig`),
not a change to `training/`. Model-specific W&B metrics (e.g. `speaker/*`, `listener/*`,
`rl/*`) are returned directly in `CommunicationModel.update`'s `metrics` dict and streamed
automatically by `training/wandb_log.py`. `tests/test_communication_models.py` checks every
model in `ModelConfig` against the protocol. Shared RL / PPO / GAE building blocks live in
top-level `src/rl/` (`advantages.py`, `ppo_update.py`, `optimizer.py`).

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
  `rl.ppo_update.update_population(..., eval_fn=...)`.
- Not yet wired into a `CommunicationModel`.

## What `SignificationEnv.step` asks of a `CommunicationModel`

Observations (`AgentObs`), environment belief state (`AgentBeliefs`), and actions
(`StepActions`) are **all indexed by holder** (row `i` = inside agent `i`'s head / emitted
by agent `i`). `obs.heard_utterance` is `0.0` whenever `obs.has_utterance[i]` is `False`.

`StepActions` fields:
- Utterance stage (read from speakers' rows):
  - `utterances`: `[num_agents, utterance_dim]`
  - `speaker_partner_belief`: `[num_agents, S]` (b̄_o: what the speaker thinks the listener now believes)
  - `speaker_second_order_belief`: `[num_agents, S]` (b̿_e: what the speaker thinks the listener now believes about it)
- Belief stage (read from listeners' rows):
  - `listener_beliefs`: `AgentBeliefs(ego, partner, second_order)`, each `[num_agents, S]`

The speaker's own `b_e` does not change from uttering. `StepActions.passthrough(obs, utterances, ...)`
defaults any omitted belief or estimate slot to `obs.beliefs` (observations at each game
act still update all three levels).
