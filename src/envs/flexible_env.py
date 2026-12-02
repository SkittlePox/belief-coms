"""Dense-DecPOMDP game specification types and Boltzmann policy builder.

This is the leaf of the game-definition dependency graph: it defines
``FlexibleEnvParams`` (the dense tensors describing one dyadic DecPOMDP), the
``QFunction`` / ``GameSpec`` types, and ``boltzmann_policy``. Per-game definitions
(e.g. envs/guessing_game.py) build a ``GameSpec``; envs/env_assembly.py stacks them.
"""

import chex
import distrax
import jax.numpy as jnp
from flax import struct
from typing import Callable, NamedTuple, Tuple


# A Q function maps the ego's own belief b_e and its estimate of the other agent's
# belief b̄_o (both Categoricals over states) to one value per action, shape [A]:
#   q_function(ego_belief, other_belief_estimate) -> [A]
# A value of -inf marks an action as unavailable (padding uses this). Arbitrary Python
# callables -- kept OUT of FlexibleEnvParams (which holds only traceable array data).
QFunction = Callable[[distrax.Categorical, distrax.Categorical], chex.Array]

# Games are dyadic: every game type has exactly this many roles.
NUM_ROLES = 2

# A bundle of Boltzmann policies over Q functions, one per (game_type, role):
#   policy_bundle(game_type, role, ego_belief, other_belief_estimate) -> Categorical over actions.
# game_type and role may be traced. Built by envs.env_assembly.assemble_environments.
PolicyBundle = Callable[[chex.Array, chex.Array, distrax.Categorical, distrax.Categorical], distrax.Categorical]


class GameSpec(NamedTuple):
    """Everything that defines one game type, as returned by its EnvSpec builder."""

    params: "FlexibleEnvParams"
    q_functions: Tuple[QFunction, ...]  # indexed by role; NUM_ROLES of them
    inverse_temperature: float  # β of every role's Boltzmann policy in this game


def boltzmann_policy(q_values: chex.Array, inverse_temperature) -> distrax.Categorical:
    """π(a) ∝ exp(β · Q(a)).

    An action whose Q value is -inf (unavailable, e.g. padding) gets probability 0 at
    every β, including β = 0, where β · -inf alone would be NaN. NaN Q values are not
    touched: they make the policy NaN, which is the intended tripwire.
    """
    logits = jnp.where(jnp.isneginf(q_values), -jnp.inf, inverse_temperature * q_values)
    return distrax.Categorical(logits=logits)


@struct.dataclass
class FlexibleEnvParams:
    """Dense dynamics tensors for a (variant of a) DecPOMDP.

    Everything that distinguishes one environment variant from another lives
    here as plain arrays, so different variants are just different instances
    *with identical shapes* — which is what keeps a vmap-over-environments clean
    (no per-env Python branching / lax.switch).

        transition   T(s' | s, a0, a1)         shape [S, A, A, S]
        observation  O(o0, o1 | s', a0, a1)    shape [S, A, A, O, O]
        reward       R_i(s, a0, a1, s')        shape [N, S, A, A, S]

    ``num_states`` and ``num_actions`` record the *real* (pre-padding) cardinality
    so consumers can mask the zero-padded tail.
    
    ``initial_state_distribution`` [S] is the prior over the true world state at reset, 
    and it is also every agent's prior belief.
    
    ``terminal_mask`` [S] is 1 on terminal states.

    There is deliberately no per-role initial belief. Every agent starts from
    ``initial_state_distribution``, and so does every level of a nested belief
    hierarchy: my prior estimate of your belief, and of your estimate of mine, are
    all the same distribution. Agents diverge the moment reset emits
    observations, not before; see tools.belief_representations.initial_belief.

    Note: It may be useful to put agents into specific (and innacurate) belief
    states for sake of experimentation.

    When stacked across game types (see factory.assemble_environments) every
    field gains a leading game-type axis.
    """

    transition: chex.Array
    observation: chex.Array
    reward: chex.Array
    num_actions: chex.Array
    num_states: chex.Array
    initial_state_distribution: chex.Array  # [S], the world prior AND every agent's prior
    terminal_mask: chex.Array  # [S], 1 on terminal states
