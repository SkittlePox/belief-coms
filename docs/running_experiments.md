# Running Experiments & Rollouts

Practical reference for launching runs with `training.launch` and inspecting trajectories
with `scripts/inspect_rollout.py`.

---

## Units of Time & Sizing `--rollout-length`

`SignificationEnv.step` advances by **one communicative stage** (`UTTERANCE_STAGE` or
`BELIEF_STAGE`), so `--rollout-length` counts **stages**, not game acts:

| Unit | Size | Controlled by |
| :--- | :--- | :--- |
| **Stage** | 1 `env.step` call (`UTTERANCE` or `BELIEF`) | — |
| **Round** | **2 stages** (`UTTERANCE` then `BELIEF`) | — |
| **Act** | **`2 × num_rounds` stages** (games step on the final round's `BELIEF` stage) | `--schedule.scheme` (`1` round = 2 stages for `a_to_b`, `b_to_a`, `both_speak`; `3` rounds = 6 stages for `a_to_b_thrice`) |
| **Episode** | **`acts_per_episode` acts** = `2 × num_rounds × acts_per_episode` stages | `--pairing.acts-per-episode` |
| **Rollout** | `--rollout-length` stages per outer iteration | `--rollout-length` |
| **Run** | `--num-iterations` outer iterations | `--num-iterations` |

> **Rule of thumb:** Pick `--rollout-length` to span at least 1–2 full episodes
> (`>= 2 * num_rounds * acts_per_episode`) so PPO's `in_completed_episode` trim has
> completed episodes to train on in every iteration. (`summarize_rollout` carries partial
> episode returns across rollout boundaries either way, so `env/episode_return` is always
> exact.)

Note on `tyro` subcommands: top-level flags (`--num-iterations`, `--rollout-length`,
`--schedule.scheme`, `--wandb.*`) go **before** subcommands like `pairing:fixed` or
`pairing:random`, while subcommand flags (`--pairing.*`) go **after** the subcommand.

---

## Example Runs

### 1. Local No-Communication Baseline (No W&B Upload)

Evaluates empirical guessing-game returns when communication is a complete no-op
(`StaticCommunicationModel`, the current default model) over a tight 2-act horizon:

```bash
uv run python -m training.launch \
    --jax-seed 42 \
    --num-iterations 50 \
    --rollout-length 120 \
    pairing:fixed \
    --pairing.num-agents 40 \
    --pairing.acts-per-episode 2
```

**What this does:**
- Pairs 40 agents into 20 fixed dyadic games (`(0, 1), (2, 3), ...`).
- Under default `a_to_b` (2 stages/act) and `acts-per-episode 2` (4 stages/episode), each
  120-stage rollout completes `30` episode batches (`30 × 20 = 600` game-episodes per
  iteration, `30,000` game-episodes total).
- Keeps `--wandb.mode disabled` (the default), JIT-compiles the full scan, and prints the
  exact episode-weighted `env/episode_return` and `env/reward_per_act` summary locally.

---

### 2. Streaming Live Metrics to a Weights & Biases Dashboard

Runs a population with random re-pairing and role re-assignment at every episode boundary
and streams per-iteration metrics live to W&B:

```bash
uv run python -m training.launch \
    --num-iterations 200 \
    --rollout-length 120 \
    --wandb.mode online \
    --wandb.entity signification-team \
    --wandb.project belief-coms \
    --wandb.notes "Guessing game random-pairing baseline, horizon=3" \
    pairing:random \
    --pairing.num-agents 20 \
    --pairing.acts-per-episode 3
```

**What this does:**
- `pairing:random` shuffles all 20 agents across 10 games and roles `(0, 1)` at the start
  of each 3-act episode.
- `--wandb.mode online` creates a W&B run and uses `jax.debug.callback(..., ordered=True)`
  inside the jitted scan (`training/wandb_log.py`) to stream `env/episode_return`,
  `env/reward_per_act`, `env/completed_episodes`, `env/num_acts` (plus any metrics returned
  by `model.update`) at every iteration `step = 0 .. 199`.
- At the end of the run, writes exact run-wide averages/totals to `wandb.run.summary`.
  (Use `--wandb.mode offline` to record locally and sync later with `wandb sync`.)

---

### 3. Switching Communication Schedules (`--schedule.scheme`)

Controls who speaks between game acts (`signification/schedule.py`):
- `a_to_b` (default): Role 0 speaks → Role 1 listens (1 round = 2 stages/act).
- `b_to_a`: Role 1 speaks → Role 0 listens (1 round = 2 stages/act). *Use `b_to_a` for
  `guessing_game` (Role 1 is the observer and Role 0 is the button-presser).*
- `both_speak`: Both roles speak and listen simultaneously (1 round = 2 stages/act).
- `a_then_b` / `b_then_a`: Sequential 2-round exchange (`0 -> 1` then `1 -> 0`, or vice
  versa; 2 rounds = 4 stages/act). *Ideal for `coordinated_guessing_game`, where Round 0
  pools both private observations and Round 1 coordinates which valid action to press.*
- `a_then_b_twice`: Two full back-and-forth cycles (`0 -> 1, 1 -> 0, 0 -> 1, 1 -> 0`;
  4 rounds = 8 stages/act), allowing both roles a second listener update after hearing the
  partner's response.
- `a_to_b_thrice`: Role 0 speaks → Role 1 listens three times per act (3 rounds = 6
  stages/act).

Example running `b_to_a` on `guessing_game` (`--env.games guessing_game`) over a
1-act horizon (where solo play scores `~ -0.08` and ideal communication scores `~ +0.85`):

```bash
uv run python -m training.launch \
    --num-iterations 100 \
    --rollout-length 80 \
    --env.games guessing_game \
    --schedule.scheme b_to_a \
    pairing:random \
    --pairing.num-agents 20 \
    --pairing.acts-per-episode 1
```

Example running `coordinated_guessing_game` under `a_then_b` (4 stages/act × 2 acts/episode
= 8 stages/episode):

```bash
uv run python -m training.launch \
    --num-iterations 100 \
    --rollout-length 160 \
    --env.games coordinated_guessing_game \
    --schedule.scheme a_then_b \
    pairing:random \
    --pairing.num-agents 20 \
    --pairing.acts-per-episode 2
```

---

### 4. Step-by-Step Trajectory Inspection (`scripts/inspect_rollout.py`)

Accepts the **exact same `ExperimentConfig` flags** as `training.launch` (without
`--wandb.*`), plus `--num-steps` and `--max-vector-dims`, and prints every stage in full:

```bash
uv run python scripts/inspect_rollout.py \
    --num-steps 8 \
    --schedule.scheme b_to_a \
    pairing:fixed \
    --pairing.num-agents 4 \
    --pairing.acts-per-episode 4
```

**What this shows:**
- Initial pairing, true game states, and post-reset-observation beliefs `(b_e, b̄_o, b̿_e)`.
- Each `UTTERANCE` and `BELIEF` stage: which agents are `acting` vs `not acting`, emitted
  and heard utterances (with `<silent>` whenever `has_utterance` is `False`), game actions,
  observations, rewards, terminal-game masking once a game enters state `3`, and re-pairing
  at episode boundaries (`done=True`).

---

## Selecting & Adding Communication Models

`ModelConfig` in `src/training/config.py` is a `tyro` subcommand union (`model:static` by
default, or `model:literal-e2e`):

```bash
uv run python -m training.launch \
    --num-iterations 200 \
    --rollout-length 120 \
    --env.games guessing_game \
    --schedule.scheme b_to_a \
    pairing:random \
    --pairing.num-agents 20 \
    --pairing.acts-per-episode 1 \
    model:literal-e2e \
    --model.speaker.trunk-dims 128 128 \
    --model.listener.trunk-dims 128 128
```

To add a new model, create a subpackage under `src/agents/` exposing `build(env) ->
CommunicationModel` and add an `Annotated[..., tyro.conf.subcommand("...")]` entry to
`ModelConfig` in `src/training/config.py`. Any scalar metrics returned from `model.update`
are automatically streamed to W&B alongside `env/*` metrics without modifying
`training/wandb_log.py` (check `--help` at any time to inspect the active CLI tree).
