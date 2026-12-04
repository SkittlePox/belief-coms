# Training package status (revised 2026-12-02)

`src/training/` is the model-agnostic outer runner (`config.py`, `rollout.py`, `train.py`,
`launch.py`, `wandb_log.py`). It knows only `SignificationEnv` and the `CommunicationModel`
protocol, and is **walled off** while work focuses on `games/`, `signification/`, and
`agents/`.

## Current capabilities

- **JIT-compiled training (`train.py`, `launch.py`):** `make_train(experiment_config)` is
  compiled end-to-end with `jax.jit`.
- **Model-agnostic rollout metrics (`rollout.py`):** `summarize_rollout` carries
  per-agent cumulative episode returns across rollout boundaries and reports
  `env/episode_return`, `env/reward_per_act`, `env/completed_episodes`, and `env/num_acts`
  for every `CommunicationModel` (including `model:static`).
- **Ordered W&B streaming + run summary (`wandb_log.py`, `launch.py`):** `log_step`
  streams per-iteration metrics from inside `jax.lax.scan` via
  `jax.debug.callback(..., ordered=True)` whenever `wandb.run` is active, and `launch.py`
  prints exact episode-weighted run summaries to stdout and `wandb.run.summary`.

## Future seam touchpoints (only when needed by `signification/` or `agents/`)

- **Extra context for `model.act` (`rollout.py`):** currently passes `(rng, state, obs, stage)`;
  if a future model needs `acting` or `partner_agent` at `act` time, bundle them into a
  `StepContext` here.
- **Model registration (`config.py`):** add new `CommunicationModel` configs to
  `ModelConfig` (as a `Union[Annotated[..., tyro.conf.subcommand(...)], ...]`).
