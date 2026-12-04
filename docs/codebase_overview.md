# Codebase overview & open work

What's broken, missing or fat in `src/`, package by package. Revised 2026-12-02. Items have
IDs so they can be referenced in discussion; delete them when resolved.

- **B** — bugs (confirmed by running code unless noted)
- **G** — gaps: features that are missing or stubbed
- **D** — design questions that need a decision before code
- **T** — trimming: fat, dead code, duplication, hygiene

---

## Headline

- Tests pass (210: 119 belief-updates, 15 signification env, 5 signification harness, 30 Q
  policies, 18 GAE, 5 PPO update, 12 agents, 4 communication-model contract, 2 training
  logging).
- Package layout is organized as a strict DAG: `games` → `signification` → `agents` →
  `training` (plus `viz` for spline rendering and matplotlib plots).
- `static` is currently the only wired `CommunicationModel`; the inferential networks in
  `agents/s0_primary/` and generalized RL/PPO utilities in `agents/rl/` are ready to wire.
- Belief-producing listeners must respect state-support invariants (D3 / B5).
- The only registered game is the guessing game, a weak test of communication (D4).

---

## Current design (short)

- **Belief levels.** Each agent holds `AgentBeliefs(ego, partner, second_order)` — `b_e`
  (own belief), `b̄_o` (estimate of its partner's belief) and `b̿_e` (estimate of its
  partner's estimate of it) — stored **by holder** everywhere as raw `[num_agents, S]`
  probability arrays. At episode start, `_begin_episode` samples a joint reset observation
  and initializes all three levels via `initial_*`, then updates them from observations at
  every act ([belief_updates.py](../src/games/belief_updates.py)).
- **Policies** are Boltzmann over hand-specified Q functions, π(a) ∝ exp(β·Q(b_e, b̄_o, a)).
  [spec.py](../src/games/spec.py) defines `GameParams`, `QFunction` and `GameSpec`;
  [assembly.py](../src/games/assembly.py) builds `BoltzmannPolicyBundle`. The guessing
  game's presser Q is the exact infinite-horizon optimum (checked against brute-force
  lookahead in [test_q_policies.py](../tests/test_q_policies.py)).
- **Untracked levels.** Predictions that need `b⃛_o` or `b⁗_e` use the Boltzmann policies
  with a stand-in belief `U` in each untracked slot: `U` is `initial_state_distribution`
  on an episode's first act and uniform over all real states afterwards. A lower level is
  never substituted for an untracked one (`SignificationEnv._untracked_level_predictions`).
- **Stages.** `SignificationEnv.step(key, state, actions)` ([env.py](../src/signification/env.py))
  dispatches to `_step_utterance_stage` or `_step_belief_stage` (which also steps the
  underlying games and handles episode re-pairing on a block's final round) and returns
  `(next_state, obs, rewards, done, info)`. `get_obs(state)` returns
  `AgentObs(beliefs, heard_utterance, has_utterance)` with finite `0.0` in
  `heard_utterance` wherever `~has_utterance`. Games that reach a terminal state stay in
  lockstep `vmap` until `acts_per_episode`, with `acting_agents` masking their agents out.

---

## `training`

The loop ([train.py](../src/training/train.py), [rollout.py](../src/training/rollout.py))
knows only `SignificationEnv` and the `CommunicationModel` protocol
([communication_model.py](../src/agents/communication_model.py)): `init`, `act` (returns
`(StepActions, record)`) and `update` (given `Trajectory`). `ModelConfig` in
[config.py](../src/training/config.py) selects the active model:

- [static](../src/agents/static/static_communication_model.py) never learns: fixed
  utterances, beliefs handed back unchanged via `StepActions.passthrough`.

[test_communication_models.py](../tests/test_communication_models.py) runs the protocol
contract against every model in `ModelConfig`. Per-iteration env and model metrics
(`env/episode_return`, `env/reward_per_act`, `env/completed_episodes`, `env/num_acts`) are
streamed to W&B in scan order via `jax.debug.callback` ([wandb_log.py](../src/training/wandb_log.py)),
and [launch.py](../src/training/launch.py) prints run-wide summaries.

---

## `agents`

See [src/agents/NOTES.md](../src/agents/NOTES.md) for `s0_primary/` and `StepActions`.
Shared RL helpers live in `agents/rl/`:
- [advantages.py](../src/agents/rl/advantages.py): `GAEConfig` (`discount_mode="per_step"`
  default or `"per_act"`), `in_completed_episode`, `decision_masks`, `masked_gae`,
  `utterance_gae`, `belief_gae`.
- [ppo_update.py](../src/agents/rl/ppo_update.py): `init_population`,
  `batched_train_states`, `execute_agents`, and `update_population` (supports custom
  `eval_fn` for composite actions, multi-network parameter trees and auxiliary losses).
- [optimizer.py](../src/agents/rl/optimizer.py): `OptimizerConfig`.

**D3. What is a listener belief action?** A listener whose adopted belief drops support on
a non-ruled-out state triggers the env's `0/0 -> NaN` observation-update tripwire (B5),
and any belief triple violating `supp(b_e) <= supp(b̄_o) <= supp(b̿_e)` triggers the same
tripwire when marginalizing over partner branches. A Dirichlet with concentration `< 1` on
zero-support states also yields `+inf` `log_prob`. New listener models (and how
`L0PragmaticListener` maps inferred speaker beliefs onto the listener's own `b_e`) need a
support-safe parameterization (e.g. likelihood-ratio update `normalize(b_e * L)` or
support-restricted distribution).

---

## `signification`

**B5. Zero-support listener beliefs trigger the non-finite belief tripwire.** `_step_belief_stage`
adopts `actions.listener_beliefs` verbatim (arbitrary positive simplex beliefs work,
including placing mass on terminal states or un-ruling-out prior observations); if a belief
assigns exact zero mass to a non-ruled-out state or violates support inclusion, the next
observation divides `0/0 -> NaN` by design and `_check_finite_beliefs` immediately raises
`FloatingPointError`.

**G6. Single-game-type episode pairings.** `random_pairing_fn` and `fixed_pairing_fn` in
[pairing.py](../src/signification/pairing.py) assign one constant `game_type_id` across all
dyadic games in an episode; multi-game-type sampling is deferred until additional games are
added alongside the guessing game.

---

## `games` & `viz`

**D4. The guessing game is a weak test of communication.** Role 1's action is inert, and
the presser can solve it alone by waiting (~3 waits on average; the Q-based presser waits on
the prior with P ≈ 0.89 at β = 10). Candidates:
- **Lewis signaling game:** the observer sees the state, the presser sees nothing.
  Communication is necessary; the cleanest "can this train at all" check.
- **Joint action:** both agents' actions matter, each holding half the information.
- The existing game with a wait cost high enough that guessing early dominates.

**T8. Brittle builders.** `build_reward_tensor` in
[guessing_game.py](../src/games/guessing_game.py) hardcodes four rewards, and
`guessing_game_spec` refuses sizes other than 3 referents since its Q functions are
derived for that.

**Minor (`viz`).** [splines.py](../src/viz/splines.py) clips indices to `image_dim` rather
than `image_dim - 1` (harmless: out-of-bounds scatters are dropped), and its `__main__`
writes `test_renders.png` to the CWD.
