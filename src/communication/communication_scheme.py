"""Turn-taking communication schedules between game acts.

A ``TurnSchedule`` defines the sequence of communication rounds executed between
consecutive acts of the underlying dyadic games. ``ScheduleFn`` maps ``total_acts`` to the
schedule in force for the next block of communication, allowing curriculum schedules over
training while keeping all parallel games in lockstep within an iteration.

Dyadic games have two roles (0 and 1): ``who_speaks[r, role] == 1`` means the agent in
``role`` utters in round ``r`` (and its partner listens).
"""

import dataclasses
from typing import Callable, Literal

import chex
import jax.numpy as jnp
from flax import struct

NUM_SPEAKERS = 2
SPEAKER_A, SPEAKER_B = 0, 1


@struct.dataclass
class TurnSchedule:
    """Who speaks in each communication round between two game acts.

    ``who_speaks`` has shape ``[num_rounds_padded, 2]``; ``num_rounds`` records the active
    (unpadded) round count so padded rows are never walked.
    """

    who_speaks: chex.Array  # [num_rounds, 2]
    num_rounds: chex.Array  # scalar int32

    @classmethod
    def from_rows(cls, rows) -> "TurnSchedule":
        who_speaks = jnp.array(rows, dtype=jnp.int32)
        return cls(who_speaks, jnp.array(who_speaks.shape[0], dtype=jnp.int32))


_SCHEDULE_ROWS: dict[str, list[list[int]]] = {
    "a_to_b": [[1, 0]],  # role 0 -> role 1, one round
    "b_to_a": [[0, 1]],  # role 1 -> role 0, one round
    "a_to_b_thrice": [[1, 0], [1, 0], [1, 0]],  # role 0 -> role 1, three rounds
    "both_speak": [[1, 1]],  # both roles speak & listen simultaneously, one round
}

ScheduleName = Literal["a_to_b", "b_to_a", "a_to_b_thrice", "both_speak"]

# Maps cumulative game act count (total_acts) -> TurnSchedule.
ScheduleFn = Callable[[chex.Numeric], TurnSchedule]


def get_schedule_fn(name: ScheduleName) -> ScheduleFn:
    """Resolve a schedule name into a constant ``ScheduleFn``."""
    schedule = TurnSchedule.from_rows(_SCHEDULE_ROWS[name])
    return lambda total_acts: schedule


a_to_b_schedule_fn = get_schedule_fn("a_to_b")
b_to_a_schedule_fn = get_schedule_fn("b_to_a")
a_to_b_thrice_schedule_fn = get_schedule_fn("a_to_b_thrice")
both_speak_schedule_fn = get_schedule_fn("both_speak")


@dataclasses.dataclass
class ScheduleConfig:
    """Which turn-taking schedule governs communication blocks."""

    scheme: ScheduleName = "a_to_b"

    def build(self) -> ScheduleFn:
        return get_schedule_fn(self.scheme)


if __name__ == "__main__":
    for name in _SCHEDULE_ROWS:
        s = get_schedule_fn(name)(0)
        print(f"{name}: who_speaks={s.who_speaks.tolist()} num_rounds={int(s.num_rounds)}")
