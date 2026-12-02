"""Rollout inspector: scan ``rollout.env_step`` on ``SignificationEnv`` and print every stage.

Example::

    uv run python scripts/inspect_rollout.py --num-steps 16 \\
        --schedule.scheme a_to_b \\
        pairing:fixed --pairing.num-agents 4 --pairing.acts-per-episode 3 \\
        model:static
"""

from __future__ import annotations

from functools import partial
from typing import Annotated

import jax
import numpy as np
import tyro

from signification.env import UTTERANCE_STAGE
from training.config import ExperimentConfig
from training.rollout import env_step
from training.train import build_env


def run_rollout(config: ExperimentConfig, num_steps: int):
    """Build env + model from ``config`` and scan ``env_step`` ``num_steps`` times."""
    env = build_env(config)
    model = config.model.build(env)

    rng = jax.random.key(config.jax_seed)
    model_rng, env_rng, rollout_rng = jax.random.split(rng, 3)
    model_state = model.init(model_rng)
    env_state, obs = env.reset(env_rng)

    step_fn = partial(env_step, env=env, model=model)

    def traced_step(carry, _):
        carry, trajectory_step = step_fn(carry, None)
        return carry, (trajectory_step, carry[1])

    @jax.jit
    def scan(carry):
        return jax.lax.scan(traced_step, carry, xs=None, length=num_steps)[1]

    init_carry = (model_state, env_state, obs, rollout_rng)
    trajectory, env_states = jax.device_get(scan(init_carry))
    return env, jax.device_get(env_state), trajectory, env_states


def _vec(v, max_dims=None) -> str:
    v = np.asarray(v)
    suffix = ""
    if max_dims is not None and v.shape[-1] > max_dims:
        v, suffix = v[..., :max_dims], " ..."
    return np.array2string(v, precision=3, suppress_small=True, floatmode="fixed", max_line_width=10_000) + suffix


def _at(tree, t):
    return jax.tree.map(lambda leaf: leaf[t], tree)


def print_pairing(state, header: str):
    p = state.pairing
    print(f"\n##### {header} #####")
    print(f"  agent_game       : {_vec(p.agent_game)}")
    print(f"  agent_role       : {_vec(p.agent_role)}")
    print(f"  partner_agent    : {_vec(p.partner_agent)}")
    print(f"  game_types       : {_vec(p.game_types)}")
    print(f"  acts_per_episode : {int(state.counters.acts_per_episode)}")
    print(f"  who_speaks       : {np.asarray(state.dialog.who_speaks).tolist()}  (rows = rounds, cols = roles)")


def print_initial_state(state):
    print_pairing(state, "reset")
    print(f"  game_states      : {_vec(state.game_states)}")
    print(
        f"  counters         : episode {int(state.counters.episode_idx)}, "
        f"act {int(state.counters.act_step)}, total_acts {int(state.counters.total_acts)}"
    )
    for agent in range(state.beliefs.ego.shape[0]):
        print(
            f"  agent {agent}: b_e {_vec(state.beliefs.ego[agent])}   "
            f"b̄_o {_vec(state.beliefs.partner[agent])}   "
            f"b̿_e {_vec(state.beliefs.second_order[agent])}"
        )


def _record_entries(record, name=""):
    if hasattr(record, "_fields"):
        for field, value in zip(record._fields, record):
            yield from _record_entries(value, f"{name}.{field}" if name else field)
    elif isinstance(record, dict):
        for key, value in record.items():
            yield from _record_entries(value, f"{name}.{key}" if name else str(key))
    elif isinstance(record, (tuple, list)):
        for i, value in enumerate(record):
            yield from _record_entries(value, f"{name}[{i}]")
    else:
        yield name or "record", record


def _fmt_row(row, max_dims) -> str:
    row = np.asarray(row)
    if row.ndim == 0:
        return f"{row:.3f}" if row.dtype.kind in "fc" else str(row)
    if row.ndim == 1:
        return _vec(row, max_dims)
    return f"<{'x'.join(map(str, row.shape))} array, sum {row.sum():.1f}>"


def print_step(env, t, prev, tr, post, max_vector_dims):
    on_utterance_stage = int(tr.stage) == UTTERANCE_STAGE
    stage_name = "UTTERANCE" if on_utterance_stage else "BELIEF"
    round_idx = int(prev.dialog.round_idx)
    num_rounds = int(prev.dialog.num_rounds)
    pc, nc = prev.counters, post.counters
    acted = bool(tr.acted)

    print(
        f"\n=== step {t} | {stage_name} stage | round {round_idx + 1}/{num_rounds} | "
        f"episode {int(pc.episode_idx)}->{int(nc.episode_idx)} | "
        f"act {int(pc.act_step)}->{int(nc.act_step)} | "
        f"total_acts {int(pc.total_acts)}->{int(nc.total_acts)} | "
        f"acted={acted} | done={bool(tr.done)}"
    )
    print(f"  game_states: {_vec(prev.game_states)} -> {_vec(post.game_states)}")

    who_speaks = np.asarray(prev.dialog.who_speaks[round_idx])
    active_game = np.asarray(env._in_active_game(prev))
    p = prev.pairing
    for agent in range(tr.reward.shape[0]):
        role = int(p.agent_role[agent])
        if not active_game[agent]:
            tag = "terminated"
        else:
            speaks = bool(who_speaks[role])
            listens = bool(who_speaks[1 - role])
            tag = "+".join(x for x, on in (("speaks", speaks), ("listens", listens)) if on) or "idle"
        acting = "acting" if bool(tr.acting[agent]) else "not acting"
        print(
            f"  agent {agent} (game {int(p.agent_game[agent])}, role {role}, "
            f"partner {int(p.partner_agent[agent])}, {tag}, {acting})"
        )
        for name, leaf in _record_entries(tr.record):
            print(f"      record {name}: {_fmt_row(leaf[agent], max_vector_dims)}")
        if on_utterance_stage:
            utt_str = _vec(post.utterances[agent], max_vector_dims) if bool(post.has_utterance[agent]) else "<silent>"
            print(f"      stored utterance {utt_str}")
        else:
            partner = int(p.partner_agent[agent])
            heard = bool(tr.acting[agent]) and bool(prev.has_utterance[partner])
            heard_str = _vec(prev.utterances[partner], max_vector_dims) if heard else "<silent>"
            print(f"      heard utterance  {heard_str}")
        print(
            f"      game: action {int(post.last_actions[agent])}   obs {int(post.last_observations[agent])}   "
            f"reward {tr.reward[agent]:.3f}"
        )
        print(
            f"      post: b_e {_vec(post.beliefs.ego[agent])}   "
            f"b̄_o {_vec(post.beliefs.partner[agent])}   "
            f"b̿_e {_vec(post.beliefs.second_order[agent])}"
        )

    if bool(tr.done):
        print_pairing(post, f"episode {int(nc.episode_idx)} begins (post-step {t})")


def main(
    experiment_config: Annotated[ExperimentConfig, tyro.conf.arg(name="")],
    num_steps: int = 16,
    max_vector_dims: int = 6,
):
    env, initial_state, trajectory, env_states = run_rollout(experiment_config, num_steps)
    print_initial_state(initial_state)
    prev = initial_state
    for t in range(num_steps):
        post = _at(env_states, t)
        print_step(env, t, prev, _at(trajectory, t), post, max_vector_dims)
        prev = post


if __name__ == "__main__":
    tyro.cli(
        main,
        config=(
            tyro.conf.UsePythonSyntaxForLiteralCollections,
            tyro.conf.FlagConversionOff,
        ),
    )
