# Codebase overview & open work

What's broken, missing or fat in `src/`, package by package. Revised 2026-12-01. Items have
IDs so they can be referenced in discussion; delete them when resolved.

- **B** — bugs (confirmed by running code unless noted)
- **G** — gaps: features that are missing or stubbed
- **D** — design questions that need a decision before code
- **T** — trimming: fat, dead code, duplication, hygiene

---

## Headline

- Tests pass (191: 119 belief-function, 11 stacked env, 5 stacked harness, 30 Q policies,
  6 GAE, 4 PPO update, 12 agents, 4 communication-model contract).
- Legacy `agents/e2e/` has been removed; `static` is currently the only wired
  `CommunicationModel`, while the inferential networks in `agents/s0_primary/` and the
  generalized RL/PPO utilities in `agents/rl/` are ready for new communication models.
- Multi-round communication schemes still carry `NaN` reward placeholders on non-act
  stages (B2), and belief-producing listeners must respect state-support invariants (D3 /
  B5).
- The only environment is the guessing game, a weak test of communication (D4).

---

## Current design (short)

- **Belief levels.** Each agent tracks b_e (own belief), b̄_o (estimate of its partner's
  belief) and b̿_e (estimate of its partner's estimate of it). All start at the game's
  initial state distribution and are updated from observations at every act
  (`tools/belief_representations.py`). Storage conventions are in the comment block above
  `DialogState` in the stacked env.
- **Policies** are Boltzmann over hand-specified Q functions, π(a) ∝ exp(β·Q(b_e, b̄_o, a)).
  `envs.flexible_env` defines `QFunction` and `GameSpec`; `envs.env_assembly` builds the
  `BoltzmannPolicyBundle`. The guessing game's presser Q is the exact infinite-horizon
  optimum (checked against brute-force lookahead in `tests/test_q_policies.py`).
- **Untracked levels.** Predictions that need b⃛_o or b⁗_e use the Boltzmann policies with
  a stand-in belief U in each untracked slot: U is the initial state distribution on an
  episode's first act and uniform over all real states afterwards. A lower level is never
  substituted for an untracked one. See `_untracked_level_predictions`.
- **Stages.** `step_env` dispatches to `_step_env_utterance_stage` (speakers' utterances,
  b̄_o and b̿_e) or `_step_env_belief_stage` (listeners' b_e, b̄_o and b̿_e, then the act
  and episode boundary on a block's last round). Its docstring lists the six action
  inputs and which rows each writes. `get_obs` returns every belief level on both stages;
  only the utterances are NaN on the utterance stage (and on non-listening rows on the
  belief stage), when there is nothing to hear.

---

## `training`

The loop ([train.py](../src/training/train.py), [rollout.py](../src/training/rollout.py))
knows only the env and the `CommunicationModel` protocol
([communication_model.py](../src/agents/communication_model.py)): `init`, `act` (returns
`step_env`'s six actions plus a record) and `update` (given the `Trajectory`, with
per-agent `acting` masks). `ModelConfig` in [config.py](../src/training/config.py) selects
the active model:

- [static](../src/agents/static/static_communication_model.py) never learns: fixed
  utterances, beliefs handed back unchanged. A reference for checking the env, the loop
  and logging.

[test_communication_models.py](../tests/test_communication_models.py) runs the protocol
contract against every model in `ModelConfig`.

**G5. No wandb logging.** [wandb_log.py](../src/training/wandb_log.py) is empty,
`train.py` collects no env-side metrics outside `model.update`, and `launch.py` discards
what `train()` returns.

**T2. `train` is not jitted.** It traces end to end (`jax.eval_shape` passes), but
`launch.py` calls `train(rng)` without `jax.jit`.

**Minor.** `inspect_rollout`'s `--num-steps` flag counts stages and could become
`--rollout-length`.

---

## `agents`

See also [src/agents/NOTES.md](../src/agents/NOTES.md) for the `s0_primary` networks and
`step_env` action slots. Shared RL helpers live in `agents/rl/`:
- [advantages.py](../src/agents/rl/advantages.py): `in_completed_episode`,
  `decision_masks`, `masked_gae`, `utterance_gae`, `belief_gae`.
- [ppo_update.py](../src/agents/rl/ppo_update.py): `init_population`,
  `batched_train_states`, `execute_agents`, and `update_population` (supports custom
  `eval_fn` for composite actions, multi-network parameter trees and auxiliary losses).
- [optimizer.py](../src/agents/rl/optimizer.py): `OptimizerConfig`.

**B2. Multi-round schemes have no learning signal.** In e.g. `a_to_b_thrice`, non-final
belief stages carry a NaN reward placeholder that is never filled in. In `masked_gae`
([advantages.py](../src/agents/rl/advantages.py)) the NaN propagates backward across
decision steps, and `_ppo_loss` then `nan_to_num`s those advantages to 0. Replacing the
placeholder with `0.0` + `Trajectory.acted` and accumulating rewards across non-decision
steps fixes both multi-round and alternating-role schemes.

**D3. What is a listener belief action?** A listener whose adopted belief drops support on
a non-ruled-out state triggers the env's `0/0 -> NaN` observation-update tripwire (B5),
and a Dirichlet with concentration `< 1` on zero-support states yields `+inf` `log_prob`.
New listener models (and how `L0PragmaticListener` maps inferred speaker beliefs onto the
listener's own `b_e`) need a support-safe parameterization (e.g. a likelihood-ratio update
`normalize(b_e * L)` or support-restricted distribution).

---

## `communication`

**B5. Zero-support listener beliefs trip `NaN` on subsequent acts.** `_step_env_belief_stage`
adopts `listener_ego_belief_actions` verbatim; if a belief assigns exact zero mass to the
true state, the next observation divides `0/0` and sets beliefs to `NaN` by design.

**D1. Reset observations.** The stacked env emits no reset observation; every belief level
starts at the prior. `belief_representations` argues this is a significant modelling error
and provides `initial_belief`, `initial_other_belief_estimate` and
`initial_second_order_ego_estimate`, which only the tests use. Either emit reset
observations or drop the functions.

**D5. Terminated games keep communicating.** A game in the guessing game's absorbing done
state keeps running comm rounds until the episode horizon. Rewards are 0 there, but those
stages still enter training as data.

**T6. Dead state and arguments.** `global_rng_key` is written at reset and never read;
`get_obs(key, ...)` never uses `key`.

---

## `envs`

**D4. The guessing game is a weak test of communication.** Role 1's action is inert, and
the presser can solve it alone by waiting (~3 waits on average; the Q-based presser waits on
the prior with P ≈ 0.89 at β = 10). Candidates:
- **Lewis signaling game:** the observer sees the state, the presser sees nothing.
  Communication is necessary; the cleanest "can this train at all" check.
- **Joint action:** both agents' actions matter, each holding half the information.
- The existing game with a wait cost high enough that guessing early dominates.

**T7. Three readers of the same tensors.** `FlexibleEnv._joint_*`, `ego_frame` in
`belief_representations`, and the stacked env's `_step_underlying_env` index
`transition` / `observation` / `reward` independently. `FlexibleEnv` is only used by
`tools/returns.py` and `guessing_game.__main__`, and its `get_obs` always queries with action
`(0, 0)`, which is wrong for action-dependent observations.

**T8. Brittle builders.** `build_reward_tensor` hardcodes four rewards, and
`guessing_game_spec` refuses any size other than 3 referents, since its Q functions are
derived for that. Stale `# [num_roles, S]` comment in `_pad_params`
([env_assembly.py](../src/envs/env_assembly.py)).

---

## `tools`

**T9. `belief_representations` leftovers.**
- `if ego_belief is None: raise` is near-dead: `ego_belief` is keyword-only with no default.
- `update_with_observation_only` takes `ego_action_tminus1` while the estimate updates take
  `ego_action` for the same quantity. Pick one.
- Still `distrax.Categorical` in and out; the planned move to raw probs arrays (so
  `ExactReturnEvaluator` can vmap over observation pairs) hasn't happened.
- `initial_belief`'s docstring refers to `FlexibleEnv.get_obs`, a runtime only `returns.py`
  uses (T7, T10).

**T10. `returns.py` is unused** outside its own `__main__`. Its evaluators give each agent
its partner's true belief as b̄_o (an oracle), and its Monte-Carlo estimator observes the
joint action, a different information structure from the stacked env. Rework it with the
planned Monte-Carlo Q estimator, move it to `analysis/`, or delete it (which would leave
`FlexibleEnv` without a real user).

**T11. `distributions.py` is unused.** Nothing imports `JointCategoricalPair`; only a
docstring reference in `flexible_env.py` remains.

**Minor.** `utterance_rendering` clips indices to `image_dim` rather than `image_dim - 1`
(harmless: out-of-bounds scatters are dropped), its brush is an asymmetric 2×2, and its
`__main__` writes `test_renders.png` to the CWD. `visualization.py` and
`utterance_rendering.py` are kept for plotting and future image-perceiving listeners.
