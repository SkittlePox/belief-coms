"""Weights & Biases logging via ``jax.debug.callback`` and run-level metric summaries."""

from __future__ import annotations

import math
from typing import Any, Mapping

import jax
import numpy as np
import wandb


def _host_log_step(iteration: Any, metrics: Mapping[str, Any]) -> None:
    """Host callback executed in scan order for each training iteration."""
    if wandb.run is None:
        return
    step = int(np.asarray(iteration))
    payload = {}
    for name, value in metrics.items():
        scalar = float(np.asarray(value))
        if not math.isnan(scalar):
            payload[name] = scalar
    if payload:
        wandb.log(payload, step=step)


def log_step(iteration: Any, metrics: Mapping[str, Any]) -> None:
    """Stream one iteration's scalar metrics dict from inside ``jax.jit`` / ``jax.lax.scan``."""
    jax.debug.callback(_host_log_step, iteration, metrics, ordered=True)


def summarize_run_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Aggregate stacked ``[num_iterations]`` metrics into exact run-wide summary scalars."""
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in metrics.items()}
    summary: dict[str, float] = {}

    ep_counts = arrays.get("env/completed_episodes")
    act_counts = arrays.get("env/num_acts")

    for name, values in arrays.items():
        if name == "env/episode_return" and ep_counts is not None:
            total_eps = float(ep_counts.sum())
            weighted = np.where(ep_counts > 0, values * ep_counts, 0.0)
            summary[name] = float(weighted.sum() / total_eps) if total_eps > 0 else float("nan")
        elif name == "env/reward_per_act" and act_counts is not None:
            total_acts = float(act_counts.sum())
            weighted = np.where(act_counts > 0, values * act_counts, 0.0)
            summary[name] = float(weighted.sum() / total_acts) if total_acts > 0 else float("nan")
        elif name in ("env/completed_episodes", "env/num_acts"):
            summary[name] = float(values.sum())
        else:
            finite = values[np.isfinite(values)]
            summary[name] = float(finite.mean()) if finite.size > 0 else float("nan")

    return summary


def format_run_summary(summary: Mapping[str, float]) -> str:
    """Format run-wide summary scalars for stdout."""
    lines = ["Run summary:"]
    for name, val in summary.items():
        if name in ("env/completed_episodes", "env/num_acts"):
            lines.append(f"  {name:<26}: {int(round(val))}")
        else:
            lines.append(f"  {name:<26}: {val:.4f}")
    return "\n".join(lines)
