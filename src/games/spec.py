"""Dense-DecPOMDP game specification types and Boltzmann policy builder.

This is the leaf of the game-definition dependency graph: it defines ``GameParams`` (the
dense tensors describing one dyadic DecPOMDP), the ``QFunction`` / ``GameSpec`` types,
and ``boltzmann_policy``. Per-game definitions (e.g. ``games.guessing_game``) build a
``GameSpec``; ``games.assembly`` pads and stacks them.
"""

from typing import Callable, NamedTuple, Tuple

import chex
import jax
import jax.numpy as jnp
from flax import struct

# A Q function maps the ego's own belief b_e and its estimate of the partner's belief
# b̄_o (both [S] probability vectors over states) to one value per action, shape [A]:
#   q_function(ego_belief, partner_belief) -> [A]
# A value of -inf marks an action as unavailable (padding uses this). Arbitrary Python
# callables -- kept OUT of GameParams (which holds only traceable array data).
QFunction = Callable[[chex.Array, chex.Array], chex.Array]

# Games are dyadic: every game type has exactly this many roles.
NUM_ROLES = 2

# A bundle of Boltzmann policies over Q functions, one per (game_type, role):
#   policy_bundle(game_type, role, ego_belief, partner_belief) -> [A] action probs.
# game_type and role may be traced. Built by games.assembly.assemble_games.
PolicyBundle = Callable[[chex.Array, chex.Array, chex.Array, chex.Array], chex.Array]


class GameSpec(NamedTuple):
    """Everything that defines one game type, as returned by its GameSpecFn builder."""

    params: "GameParams"
    q_functions: Tuple[QFunction, ...]  # indexed by role; NUM_ROLES of them
    inverse_temperature: float  # β of every role's Boltzmann policy in this game


def boltzmann_policy(q_values: chex.Array, inverse_temperature) -> chex.Array:
    """π(a) ∝ exp(β · Q(a)), returned as a ``[A]`` probability vector.

    An action whose Q value is -inf (unavailable, e.g. padding) gets probability 0 at
    every β, including β = 0, where β · -inf alone would be NaN. NaN Q values are not
    touched: they make the policy NaN, which is the intended tripwire.
    """
    logits = jnp.where(jnp.isneginf(q_values), -jnp.inf, inverse_temperature * q_values)
    return jax.nn.softmax(logits, axis=-1)


@struct.dataclass
class GameParams:
    """Dense dynamics tensors for a (variant of a) dyadic DecPOMDP game.

    Everything that distinguishes one game variant from another lives here as plain
    arrays, so different variants are just different instances *with identical shapes* --
    keeping vmap/gather across games clean (no per-game Python branching).

        transition   T(s' | s, a0, a1)         shape [S, A, A, S]
        observation  O(o0, o1 | s', a0, a1)    shape [S, A, A, O, O]
        reward       R_i(s, a0, a1, s')        shape [N, S, A, A, S]

    ``num_states`` and ``num_actions`` record the *real* (pre-padding) cardinality
    so consumers can mask the zero-padded tail.

    ``initial_state_distribution`` [S] is the prior over the true world state at reset,
    and it is also every agent's prior belief (and prior nested belief estimate).

    ``terminal_mask`` [S] is 1 on terminal states.

    When stacked across game types (see ``games.assembly.assemble_games``) every field
    gains a leading game-type axis.
    """

    transition: chex.Array
    observation: chex.Array
    reward: chex.Array
    num_actions: chex.Array
    num_states: chex.Array
    initial_state_distribution: chex.Array  # [S], the world prior AND every agent's prior
    terminal_mask: chex.Array  # [S], 1 on terminal states
