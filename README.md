# belief-coms

A JAX framework for studying emergent and pragmatic communication ("signification") in populations of belief-maintaining agents playing dyadic DecPOMDPs.

Underlying games define world dynamics and Boltzmann policies over per-role Q-functions $Q_i(b_e, \bar{b}_o)$ without any knowledge of communication. Above them, `SignificationEnv` pairs agents from a population into parallel games and orchestrates turn-based communication stages where speakers emit utterances (updating their partner estimates) and listeners update their three-level belief hierarchy $(b_e, \bar{b}_o, \bar{\bar{b}}_e)$ before acting in the world.

---

## Architecture

Packages under `src/` form a strict one-way dependency DAG:

```text
games  ──►  signification  ──►  rl  ──►  agents  ──►  training
```

```text
src/
├── games/           # Dyadic DecPOMDP specs, exact Bayesian belief updates, Q-policies, multi-game padding
├── signification/   # Population matchmaking, turn-taking schedules, staged communication environment
├── rl/              # Shared semi-MDP GAE, batched population TrainState, and generalized IPPO updates
├── agents/          # CommunicationModel protocol + one subpackage per model (static/, s0_primary/, ...)
├── training/        # Model-agnostic JIT rollout/update scan, empirical return tracking, W&B streaming
└── viz/             # Bezier spline utterance rendering and matplotlib helpers
scripts/
└── inspect_rollout.py  # Stage-by-stage trajectory, belief, and utterance inspector
docs/
├── codebase_overview.md    # Detailed architecture reference, test map, and open design items
└── running_experiments.md  # Worked CLI examples, time-unit sizing, and W&B usage
```

Adding a new communication model never touches `games/`, `signification/`, `rl/`, or the training loop: implement the 3-method `CommunicationModel` protocol (`init`, `act`, `update`) in a new subpackage under `src/agents/` and register its config in `src/training/config.py`.

---

## Installation

Requires Python `>= 3.12` and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
```

This creates `.venv`, installs dependencies, and installs `belief-coms` in editable mode so all top-level packages (`games`, `signification`, `rl`, `agents`, `training`, `viz`) are importable from anywhere without setting `PYTHONPATH`. (If you add a new top-level package under `src/`, add it to `[tool.hatch.build.targets.wheel].packages` in `pyproject.toml` and re-run `uv sync`.)

---

## Quickstart

**Run a local training / baseline evaluation (W&B disabled by default):**

```bash
uv run python -m training.launch \
    --num-iterations 50 \
    --rollout-length 120 \
    --env.only-games "('guessing_game',)" \
    --schedule.scheme b_to_a \
    pairing:fixed \
    --pairing.num-agents 40 \
    --pairing.acts-per-episode 2
```

**Stream per-iteration metrics to a live Weights & Biases dashboard:**

```bash
uv run python -m training.launch \
    --wandb.mode online \
    --num-iterations 200 \
    --rollout-length 160 \
    --env.only-games "('coordinated_guessing_game',)" \
    --schedule.scheme a_then_b \
    pairing:random \
    --pairing.num-agents 20 \
    --pairing.acts-per-episode 2
```

**Inspect a rollout stage by stage:**

```bash
uv run python scripts/inspect_rollout.py \
    --num-steps 8 \
    --schedule.scheme b_to_a \
    pairing:fixed \
    --pairing.num-agents 4 \
    --pairing.acts-per-episode 4
```

**Run standalone game demos or the test suite:**

```bash
uv run python -m games.guessing_game
uv run python -m games.coordinated_guessing_game
uv run pytest
```

---

## Documentation & Reading Order

- **[docs/running_experiments.md](docs/running_experiments.md)** — How stages, rounds, acts, and episodes map to `--rollout-length`, plus worked CLI examples.
- **[docs/codebase_overview.md](docs/codebase_overview.md)** — Full design walkthrough, invariants, test suite map, and open work.

Suggested code reading order:
1. **Games & Bayesian beliefs:** `src/games/spec.py` → `src/games/guessing_game.py` → `src/games/coordinated_guessing_game.py` → `src/games/belief_updates.py`
2. **Signification environment:** `src/signification/schedule.py` → `src/signification/pairing.py` → `src/signification/env.py`
3. **RL & communication models:** `src/rl/advantages.py` → `src/rl/ppo_update.py` → `src/agents/communication_model.py` → `src/agents/static/` & `src/agents/s0_primary/`
4. **Training runner:** `src/training/config.py` → `src/training/rollout.py` → `src/training/train.py` → `src/training/launch.py`
