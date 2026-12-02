# Training package status (revised 2026-12-02)

`src/training/` is the model-agnostic outer runner (`config.py`, `rollout.py`, `train.py`,
`launch.py`, `wandb_log.py`). It knows only `SignificationEnv` and the `CommunicationModel`
protocol, and is otherwise **walled off** while work focuses on `games/`, `signification/`,
and `agents/`.

## Remaining work in `training/`

1. **W&B logging (`wandb_log.py`, `train.py`, `launch.py`):**
   - Stream per-iteration metrics from `_update_step` (e.g. via `jax.debug.callback` when
     `wandb_config.mode != "disabled"`) instead of discarding `train(rng)`'s return value.
2. **Model-agnostic env & communication metrics (`rollout.py`, `train.py`):**
   - `rollout.py` currently discards `StepInfo` (`acted`, `post_comm_beliefs`) and
     `train.py` only surfaces `model.update`'s metrics.
   - Add outer-loop metrics computed independently of the `CommunicationModel`: reward per
     act, episode return, terminal/solve rate, pre- vs. post-comm true-state belief gain,
     partner-estimate error, NaN-belief tripwire rate, and completed-episode / kept-stage
     fraction.

## Future seam touchpoints (only when needed by `signification/` or `agents/`)

- **`Trajectory.acted` (`rollout.py`):** thread `info.acted` onto `Trajectory` once
  non-act rewards switch from `NaN` to `0.0` (fixing multi-round / alternating-role GAE,
  B2 in `docs/codebase_overview.md`).
- **Extra context for `model.act` (`rollout.py`):** currently passes `(rng, state, obs, stage)`;
  if a future model needs `acting` or `partner_agent` at `act` time, bundle them into a
  `StepContext` here.
- **Model registration (`config.py`):** add new `CommunicationModel` configs to
  `ModelConfig` (as a `Union[Annotated[..., tyro.conf.subcommand(...)], ...]`).
