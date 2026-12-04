# Codebase Overview & Open Work

Architectural reference, invariants, test coverage, and open items across `src/`.
Last revised: 2026-12-04.

---

## 1. Core Design

### Dependency DAG

```text
games  ──►  signification  ──►  rl  ──►  agents  ──►  training      (+ viz, scripts)
```

Each layer only imports from layers to its left:
- **DecPOMDP games (`games/`)** know nothing about communication, populations, or neural networks.
- **`SignificationEnv` (`signification/`)** wraps parallel dyadic games with episode matchmaking and multi-round utterance/belief stages, exposing pure belief-and-utterance observations (`AgentObs`) and actions (`StepActions`).
- **RL primitives (`rl/`)** provide staged semi-MDP GAE and vmapped population IPPO without tying to any specific agent architecture.
- **Communication models (`agents/`)** live in isolated subpackages implementing the 3-method `CommunicationModel` protocol (`init`, `act`, `update`).
- **Outer runner (`training/`)** JIT-compiles the rollout/update scan, tracks exact episode returns across rollout boundaries, and streams metrics to W&B via `jax.debug.callback`.

### Belief Hierarchy & Holder Indexing

Every agent maintains three state distributions over `[S]` world states in `AgentBeliefs(ego, partner, second_order)`:
- **`ego` ($b_e$):** the agent's own belief over world states.
- **`partner` ($\bar{b}_o$):** the agent's mean estimate of its current partner's $b_e$.
- **`second_order` ($\bar{\bar{b}}_e$):** the agent's mean estimate of its partner's $\bar{b}_o$.

All belief arrays in `SignificationState`, `AgentObs`, and `StepActions` have shape `[num_agents, S]` and are **indexed by holder** (row `i` = inside agent `i`'s head). Partner gathers happen only once—when routing a speaker's emitted utterance `state.utterances[partner_agent]` into a listener's `obs.heard_utterance`.

Action predictions that reach untracked levels ($b^{(3)}_o, b^{(4)}_e$) inside Bayesian observation updates evaluate the Boltzmann policy bundle on a stand-in prior $U$ (`initial_state_distribution` on `act_step == 0`, and uniform over all real states `0 .. num_states - 1` thereafter), never substituting a lower tracked belief level.

### Time Hierarchy & Stage Contract

From smallest to largest unit:
1. **Stage:** One `SignificationEnv.step(key, state, actions)` call, strictly alternating `UTTERANCE_STAGE` (`0`) and `BELIEF_STAGE` (`1`). `ExperimentConfig.rollout_length` counts stages.
2. **Round:** Two stages (`UTTERANCE` then `BELIEF`) representing one turn in `TurnSchedule.who_speaks`.
3. **Block:** All `num_rounds` rounds of the active `TurnSchedule` executed between two game acts.
4. **Act:** On a block's final `BELIEF` stage, after listeners adopt `listener_beliefs`, every game steps once under `policy_bundle(game_type, role, b_e, b̄_o)`, emits game rewards (`0.0` on all non-act stages), and updates `(b_e, b̄_o, b̿_e)` from the sampled joint observations.
5. **Episode:** `acts_per_episode` acts. Games that reach an absorbing terminal state (`terminal_mask == 1`) before the horizon stay in lockstep `vmap` with `0.0` reward while `acting_agents` masks both partners out of communication. When `act_step` reaches `acts_per_episode`, `done` is `True` and `_begin_episode` re-pairs agents, samples initial states and joint reset observations, and initializes `(b_e, b̄_o, b̿_e)` via `initial_*`.

### Silence Masking & Non-Finite Belief Tripwire

- **Silent utterances without `0.0` ambiguity:** Silent rows in `state.utterances` and `obs.heard_utterance` store finite `0.0` (avoiding JAX reverse-mode `0 * NaN` gradient poisoning on masked rows), paired with explicit boolean masks `state.has_utterance` and `obs.has_utterance` (`bool[num_agents]`).
- **Deliberate `0/0 -> NaN` observation-update tripwire:** `games/belief_updates.py` has no fallbacks—if an agent's belief assigns exact `0.0` to a state needed to explain a realized observation (or violates $\operatorname{supp}(b_e) \subseteq \operatorname{supp}(\bar{b}_o) \subseteq \operatorname{supp}(\bar{\bar{b}}_e)$ on a positive-weight partner branch), normalization divides `0/0 -> NaN`. `SignificationEnv._check_finite_beliefs` guards resets, utterance stages, belief stages, and observation updates with a zero-overhead `jax.lax.cond` + `jax.experimental.io_callback(..., ordered=True)` check that immediately raises `FloatingPointError` naming the offending belief levels and agent indices. Arbitrary positive interior simplex beliefs (including mass on terminal states or un-ruling-out prior observations) run without restriction.

---

## 2. Package Breakdown

### `src/games/` — Dyadic DecPOMDPs & Bayesian Belief Updates

- **[spec.py](../src/games/spec.py):** `GameParams` (`transition [S,A,A,S]`, `observation [S,A,A,O,O]`, `reward [2,S,A,A,S]`, `num_actions`, `num_states`, `initial_state_distribution`, `terminal_mask`), `QFunction`, `GameSpec`, and `boltzmann_policy` (maps `-inf` padded Q-values to exact `0.0` probability at any $\beta$, including $\beta = 0$).
- **[belief_updates.py](../src/games/belief_updates.py):** Traceable ego-frame Bayesian updates: `initial_belief`, `initial_partner_belief`, `initial_second_order_belief`, `update_ego_belief`, `update_partner_belief`, `update_second_order_belief`, and `update_ego_belief_given_joint_action`.
- **[assembly.py](../src/games/assembly.py):** `GAME_SPECS` registry, `_pad_params` / `_pad_q_function` (pads heterogeneous `(S, A, O)` game specs to common maxima), and `BoltzmannPolicyBundle` (`jax.lax.switch` dispatch over `(game_type, role)`).
- **[guessing_game.py](../src/games/guessing_game.py)** (`S=4, A=4, O=4`, use `b_to_a`): 3 referents + `done` state `3`. Role 0 is the button-presser (exact infinite-horizon optimal Q); Role 1's actions are inert. At reset each agent observes a distinct wrong symbol (`b_e` on 2 referents), so one message from Role 1 → Role 0 resolves the state before Act 0 (solo `~ -0.08` vs. oracle `~ +0.85` at horizon 1).
- **[coordinated_guessing_game.py](../src/games/coordinated_guessing_game.py)** (`S=7, A=5, O=5`, use `a_then_b`, `b_then_a`, or `both_speak`): $\binom{4}{2} = 6$ valid action-pair states over `{A, B, C, D}` + `done` state `6`, plus `wait = 4`. Agents observe the two excluded items 50/50 and earn `+1.0` (`-> done`) only when *both* press the same valid item (`-0.1` on joint `wait`, `-1.0` on miscoordination, forbidden press, or unilateral press+wait). Uses a permutation-symmetric `coordinated_q_function(b_e, b̄_o)` with zero hardcoded tie-breaker, cleanly separating no communication (`~ -0.10`), observation sharing without tie-breaking (`~ 0.00`), and full `b̄_o`-aligned coordination (`> +0.98`).

### `src/signification/` — Staged Multi-Game Environment

- **[schedule.py](../src/signification/schedule.py):** `TurnSchedule(who_speaks, num_rounds)` and `ScheduleConfig` supporting `a_to_b`, `b_to_a`, `both_speak`, `a_then_b`, `b_then_a`, and `a_to_b_thrice` (or custom `total_acts -> TurnSchedule` curricula).
- **[pairing.py](../src/signification/pairing.py):** `EpisodePairing`, `random_pairing_fn` (`RandomPairingConfig`), and `fixed_pairing_fn` (`FixedPairingConfig`).
- **[env.py](../src/signification/env.py):** `AgentBeliefs`, `AgentObs`, `StepActions` (with `StepActions.passthrough`), `StepInfo`, `SignificationState`, `SignificationEnv`, and `SignificationEnvConfig`.

### `src/rl/` — Shared Semi-MDP GAE & Population PPO

- **[advantages.py](../src/rl/advantages.py):** `GAEConfig` (`discount_mode="per_step"` default or `"per_act"`), `in_completed_episode` (trims trailing unfinished episode steps so returns need no bootstrap), `decision_masks`, `masked_gae` (accumulates inter-decision rewards and discounts across inactive stages), `utterance_gae`, and `belief_gae`.
- **[ppo_update.py](../src/rl/ppo_update.py):** `PPOConfig`, `PolicyEval`, `init_population`, `batched_train_states`, `execute_agents`, and `update_population` (vmapped per-agent IPPO supporting custom `eval_fn` for multi-network parameter trees, composite action pytrees, and masked auxiliary losses; `_sanitize_inactive` scrubs `~decision_mask` rows while letting active-step `NaN`s surface).
- **[optimizer.py](../src/rl/optimizer.py):** `OptimizerConfig` (gradient clipping + Adam).
- See [src/rl/NOTES.md](../src/rl/NOTES.md) for details on rollout episode-boundary trimming.

### `src/agents/` — Communication Models

- **[communication_model.py](../src/agents/communication_model.py):** Defines `Trajectory` and the `CommunicationModel` protocol (`init`, `act`, `update`).
- **[static/](../src/agents/static/static_communication_model.py)** (`model:static`): `StaticCommunicationModel` — parameter-free null communication baseline (`StepActions.passthrough` with constant utterances).
- **[literal_e2e/](../src/agents/literal_e2e/)** (`model:literal-e2e`): `LiteralE2ECommunicationModel` — end-to-end IPPO baseline pairing `LiteralSpeakerAgent` (`(b_e, b̄_o, b̿_e) -> (MultivariateNormalDiag, V)`) and `LiteralListenerAgent` (`(u, b_e, b̄_o) -> (Dirichlet(b_e'), Dirichlet(b̄_o'), V)` with bounded `(1, 101)` concentrations), returning `speaker/*`, `listener/*`, and `rl/*` metrics directly from `update`.
- **[s0_primary/](../src/agents/s0_primary/):** Building blocks for pragmatic RSA-style neural communication (not yet wired into a `CommunicationModel`; see [src/agents/NOTES.md](../src/agents/NOTES.md)):
  - `s0_utterance_agents.py`: literal speaker network $b_e \to (\mathcal{N}(\mu, \text{diag}(\sigma^2)), V)$.
  - `l0_belief_proposals.py`: listener proposal network $(b_e, \bar{b}_o, \bar{\bar{b}}_e) \to (K \text{ Dirichlets}, \text{prior logits}, V)$.
  - `l0_pragmatic_listener.py`: pragmatic listener scoring $K$ speaker-belief proposals by internal speaker likelihood $L_0(j \mid u) \propto \sigma_\psi(u \mid b_S^{(j)}) w_j$, with `evaluate` and `joint_log_prob`.

### `src/training/`, `src/viz/`, & `scripts/`

- **[config.py](../src/training/config.py):** `ModelConfig` and `ExperimentConfig` (the sole shared contract between `launch.py` and `train.py`).
- **[rollout.py](../src/training/rollout.py):** `env_step`, `collect_rollout`, and `summarize_rollout` (accumulates exact per-agent episode returns across rollout boundaries and computes `env/episode_return`, `env/reward_per_act`, `env/completed_episodes`, `env/num_acts`).
- **[train.py](../src/training/train.py):** `build_env` and `make_train` (`jax.lax.scan` over rollout + `summarize_rollout` + `model.update` + `log_step`).
- **[wandb_log.py](../src/training/wandb_log.py) & [launch.py](../src/training/launch.py):** Streams per-iteration metrics in scan order via `jax.debug.callback(..., ordered=True)`, updates `wandb.run.summary`, and prints run-wide summaries. (See [src/training/NOTES.md](../src/training/NOTES.md).)
- **[viz/](../src/viz/) & [scripts/inspect_rollout.py](../scripts/inspect_rollout.py):** Bezier spline rendering (`splines.py`), diagnostic plots (`plots.py`), and CLI rollout printer (`inspect_rollout.py`).

---

## 3. Test Suite (227 Tests)

| File | Count | Coverage |
| :--- | :---: | :--- |
| [test_belief_updates.py](../tests/test_belief_updates.py) | 119 | Worked examples, zero-likelihood/contradictory `NaN` tripwires, and brute-force Python reference checks across static & traced `ego_role` |
| [test_q_policies.py](../tests/test_q_policies.py) | 30 | Guessing-game presser Q vs. brute-force lookahead, Boltzmann `-inf` padding, `NaN` propagation, untracked-level stand-in $U$ |
| [test_advantages.py](../tests/test_advantages.py) | 18 | `per_step` and `per_act` semi-MDP GAE across single-round, multi-round, alternating-speaker, episode-boundary, cut-off, and early-terminated games |
| [test_signification_env.py](../tests/test_signification_env.py) | 15 | Reset observation updates, utterance/belief routing, `has_utterance`, terminal-game masking, interior unsafe listeners, `FloatingPointError` tripwire |
| [test_agents.py](../tests/test_agents.py) | 12 | `s0_primary` speaker, `L0` proposal network, `L0PragmaticListener` posterior/gradients/`evaluate`/`joint_log_prob`, `execute_agents` |
| [test_literal_e2e.py](../tests/test_literal_e2e.py) | 9 | `LiteralListenerAgent`, `LiteralSpeakerAgent`, population PPO updates, and end-to-end jitted `make_train` + W&B metric streaming |
| [test_communication_models.py](../tests/test_communication_models.py) | 7 | Protocol contract (`act`, jitted rollout+update, `make_train` tracing) run automatically for every entry in `ModelConfig` (`static`, `literal-e2e`) |
| [test_signification_harness.py](../tests/test_signification_harness.py) | 5 | Multi-episode rollouts under `"keep"` and `"oracle"` modes in `tests/signification_harness.py` |
| [test_ppo_update.py](../tests/test_ppo_update.py) | 5 | Default `(pi, value)` PPO, `L0PragmaticListener` custom `eval_fn` + composite actions, auxiliary losses, off-mask vs. active-step `NaN` handling |
| [test_coordinated_guessing_game.py](../tests/test_coordinated_guessing_game.py) | 5 | Dynamics rules, 24-permutation Q equivariance, multi-game padding with `guessing_game`, and 3 empirical coordination tiers |
| [test_training_logging.py](../tests/test_training_logging.py) | 2 | Cross-rollout episode return carry and ordered `jax.debug.callback` W&B streaming under `jax.jit` |

---

## 4. Open Work & Design Decisions

- **Wiring learned `CommunicationModel` packages (`src/agents/`):**
  - Connect `s0_primary/` (and baseline neural speaker/listener architectures) into `CommunicationModel` implementations registered in `ModelConfig`.
  - **Listener belief parameterization:** An unconstrained listener must avoid exact float32 `0.0`s on un-ruled-out states (and `distrax.Dirichlet` with concentration `< 1` gives `+inf` `log_prob` on exact boundary zeros), while a Bayes-consistent listener should fuse inferred speaker information without violating $\operatorname{supp}(b_e) \subseteq \operatorname{supp}(\bar{b}_o) \subseteq \operatorname{supp}(\bar{\bar{b}}_e)$ (e.g. multiplicative likelihood updates on active states).
- **Multi-game-type episode pairings (`src/signification/pairing.py`):**
  - `random_pairing_fn` and `fixed_pairing_fn` currently assign one `game_type_id` across all parallel games in an episode; sampling heterogeneous game types simultaneously within the same episode can be added when training multi-task populations.
- **Empty decision-mask diagnostics (`src/rl/NOTES.md`):**
  - If `--rollout-length` is set shorter than a single episode in stages, `in_completed_episode` masks out every step and PPO performs a silent zero-loss no-op; logging `trained_fraction` (or asserting at least one completed episode) in `CommunicationModel.update` will surface mis-sized rollouts immediately.
- **Minor cleanup (`src/games/guessing_game.py`, `src/viz/splines.py`):**
  - `guessing_game_spec` is specialized to 3 referents (`S=4, A=4, O=4`) because its closed-form presser Q is derived for 3 referents.
  - `viz/splines.py` clips raster indices to `image_dim` rather than `image_dim - 1` (harmless as out-of-bounds scatters are dropped) and writes `test_renders.png` to the CWD in `__main__`.
