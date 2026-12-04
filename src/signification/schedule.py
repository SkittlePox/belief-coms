"""Turn-taking schedules for ``SignificationEnv``.

A ``TurnSchedule`` is a fixed sequence of communicative rounds occurring between
underlying game acts (the games pause until all rounds in the block finish).

``ScheduleFn`` maps ``total_acts`` (the cumulative underlying-game act count across
training) to the ``TurnSchedule`` active for the next block, allowing curriculum
schedules that vary over training while keeping all parallel games in lockstep.
"""

import dataclasses
from typing import Callable, Literal

import chex
import jax.numpy as jnp
from flax import struct

# Dyadic games: two roles. A is role 0, B is role 1.
NUM_SPEAKERS = 2
SPEAKER_A, SPEAKER_B = 0, 1


@struct.dataclass
class TurnSchedule:
    """Pattern of communication rounds occurring *in between* two game acts.

    ``who_speaks[r, role] == 1`` means ``role`` utters in round ``r`` (its partner in
    the dyad listens). ``num_rounds`` stores the real unpadded round count explicitly so
    padded ``who_speaks`` arrays (used when branching across different-length schedules)
    only walk real rounds.
    """

    who_speaks: chex.Array  # [max_rounds, num_roles]
    num_rounds: chex.Array  # scalar int: real round count (<= max_rounds)

    @classmethod
    def from_rows(cls, rows) -> "TurnSchedule":
        """Build a schedule from a ``[num_rounds, num_roles]`` list of 0/1 rows."""
        who_speaks = jnp.array(rows, dtype=jnp.int32)
        return cls(who_speaks, jnp.array(who_speaks.shape[0], dtype=jnp.int32))


_SCHEDULE_ROWS: dict[str, list[list[int]]] = {
    "a_to_b": [[1, 0]],  # role 0 -> role 1, one round
    "b_to_a": [[0, 1]],  # role 1 -> role 0, one round
    "a_to_b_thrice": [[1, 0], [1, 0], [1, 0]],  # role 0 -> role 1, three rounds
    "both_speak": [[1, 1]],  # simultaneous 0->1 & 1->0, one round
    "a_then_b": [[1, 0], [0, 1]],  # role 0 -> role 1, then role 1 -> role 0
    "b_then_a": [[0, 1], [1, 0]],  # role 1 -> role 0, then role 0 -> role 1
    "a_then_b_twice": [[1, 0], [0, 1], [1, 0], [0, 1]],  # (0 -> 1, 1 -> 0) repeated twice
}

ScheduleName = Literal[
    "a_to_b",
    "b_to_a",
    "a_to_b_thrice",
    "both_speak",
    "a_then_b",
    "b_then_a",
    "a_then_b_twice",
]

# Maps cumulative act count (total_acts) -> TurnSchedule for the upcoming block.
ScheduleFn = Callable[[chex.Numeric], TurnSchedule]


def get_schedule_fn(name: ScheduleName) -> ScheduleFn:
    """Resolve a schedule name into its constant ``ScheduleFn``."""
    schedule = TurnSchedule.from_rows(_SCHEDULE_ROWS[name])
    return lambda total_acts: schedule


a_to_b_schedule_fn = get_schedule_fn("a_to_b")
b_to_a_schedule_fn = get_schedule_fn("b_to_a")
a_to_b_thrice_schedule_fn = get_schedule_fn("a_to_b_thrice")
both_speak_schedule_fn = get_schedule_fn("both_speak")
a_then_b_schedule_fn = get_schedule_fn("a_then_b")
b_then_a_schedule_fn = get_schedule_fn("b_then_a")
a_then_b_twice_schedule_fn = get_schedule_fn("a_then_b_twice")


@dataclasses.dataclass
class ScheduleConfig:
    """Which communication turn schedule governs blocks between game acts."""

    scheme: ScheduleName = "a_to_b"

    def build(self) -> ScheduleFn:
        return get_schedule_fn(self.scheme)


if __name__ == "__main__":
    for name in _SCHEDULE_ROWS:
        sched = get_schedule_fn(name)(0)
        print(f"{name}: who_speaks={sched.who_speaks.tolist()} num_rounds={int(sched.num_rounds)}")
