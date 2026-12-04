"""Game assembly for ``SignificationEnv``.

A single game type is described by a ``GameSpecFn`` — a builder returning a
``GameSpec``: one (unstacked) ``GameParams``, its per-role Q functions, and the inverse
temperature of their Boltzmann policies (e.g. ``games.guessing_game.guessing_game_spec``).
``assemble_games`` turns a sequence of specs into:

  * one ``GameParams`` whose array fields are zero-padded to common ``(S, A, O)`` maxima
    and stacked along a leading game-type axis, and
  * a ``BoltzmannPolicyBundle``, called as
    ``policy_bundle(game_type, role, ego_belief, partner_belief) -> [A] probs``,
    dispatching to the right per-role Q function via ``lax.switch`` (traced indices ok).
"""

from typing import Callable, Literal, Sequence, Tuple

import jax
import jax.numpy as jnp

from games.coordinated_guessing_game import coordinated_guessing_game_spec
from games.guessing_game import guessing_game_spec
from games.spec import NUM_ROLES, GameParams, GameSpec, QFunction, boltzmann_policy

GameSpecFn = Callable[[], GameSpec]
GameName = Literal["guessing_game", "coordinated_guessing_game"]

GAME_SPECS: dict[GameName, GameSpecFn] = {
    "guessing_game": guessing_game_spec,
    "coordinated_guessing_game": coordinated_guessing_game_spec,
}


def _pad_params(p: GameParams, target_states, target_actions, target_obs) -> GameParams:
    """Zero-pad a single game's tensors up to common (S, A, O) maxima."""
    num_states = p.transition.shape[0]
    num_actions = p.transition.shape[1]
    num_obs = p.observation.shape[-1]

    pad_states = target_states - num_states
    pad_actions = target_actions - num_actions
    pad_obs = target_obs - num_obs

    return p.replace(
        transition=jnp.pad(
            p.transition,
            ((0, pad_states), (0, pad_actions), (0, pad_actions), (0, pad_states)),
        ),
        observation=jnp.pad(
            p.observation,
            ((0, pad_states), (0, pad_actions), (0, pad_actions), (0, pad_obs), (0, pad_obs)),
        ),
        reward=jnp.pad(
            p.reward,
            ((0, 0), (0, pad_states), (0, pad_actions), (0, pad_actions), (0, pad_states)),
        ),
        initial_state_distribution=jnp.pad(p.initial_state_distribution, (0, pad_states)),
        terminal_mask=jnp.pad(p.terminal_mask, (0, pad_states)),
    )


def _pad_q_function(q_function: QFunction, target_actions: int) -> QFunction:
    """Wrap a game's Q function so its values are padded to ``target_actions`` with -inf."""

    def padded(ego_belief: jnp.ndarray, partner_belief: jnp.ndarray) -> jnp.ndarray:
        q_values = q_function(ego_belief, partner_belief)
        return jnp.pad(q_values, (0, target_actions - q_values.shape[0]), constant_values=-jnp.inf)

    return padded


class BoltzmannPolicyBundle:
    """Per-(game_type, role) Q functions and the Boltzmann policies built on them."""

    def __init__(self, flat_q_functions: Sequence[QFunction], inverse_temperatures: jnp.ndarray):
        self._flat_q_functions = tuple(flat_q_functions)  # row-major [game_type][role]
        self.inverse_temperatures = inverse_temperatures  # [num_game_types]

    def q_values(self, game_type, role, ego_belief: jnp.ndarray, partner_belief: jnp.ndarray) -> jnp.ndarray:
        """Q_{game_type, role}(b_e, b̄_o), shape [A] (padded actions are -inf)."""
        return jax.lax.switch(game_type * NUM_ROLES + role, self._flat_q_functions, ego_belief, partner_belief)

    def __call__(self, game_type, role, ego_belief: jnp.ndarray, partner_belief: jnp.ndarray) -> jnp.ndarray:
        q_values = self.q_values(game_type, role, ego_belief, partner_belief)
        return boltzmann_policy(q_values, self.inverse_temperatures[game_type])


def assemble_games(specs: Sequence[GameSpecFn]) -> Tuple[GameParams, BoltzmannPolicyBundle]:
    """Build the stacked ``GameParams`` and ``BoltzmannPolicyBundle`` from ``specs``."""
    built = [spec() for spec in specs]
    params_list = [game.params for game in built]

    target_states = max(p.transition.shape[0] for p in params_list)
    target_actions = max(p.transition.shape[1] for p in params_list)
    target_obs = max(p.observation.shape[-1] for p in params_list)

    flat_q_functions = []
    for game in built:
        assert len(game.q_functions) == NUM_ROLES, f"each GameSpecFn must provide {NUM_ROLES} role Q functions, got {len(game.q_functions)}"
        flat_q_functions.extend(_pad_q_function(q, target_actions) for q in game.q_functions)
    inverse_temperatures = jnp.array([game.inverse_temperature for game in built], dtype=jnp.float32)

    padded = [_pad_params(p, target_states, target_actions, target_obs) for p in params_list]
    stacked_params = jax.tree.map(lambda *leaves: jnp.stack(leaves), *padded)

    return stacked_params, BoltzmannPolicyBundle(flat_q_functions, inverse_temperatures)


if __name__ == "__main__":
    stacked_params, policy_bundle = assemble_games([guessing_game_spec])

    print("stacked transition:           ", stacked_params.transition.shape)
    print("stacked observation:          ", stacked_params.observation.shape)
    print("stacked reward:               ", stacked_params.reward.shape)
    print("stacked initial_state_dist:   ", stacked_params.initial_state_distribution.shape)
    print("stacked terminal_mask:        ", stacked_params.terminal_mask.shape)
    prior = stacked_params.initial_state_distribution[0]
    print("role 0 Q on prior:            ", policy_bundle.q_values(0, 0, prior, prior))
    print("role 0 policy on prior:       ", policy_bundle(0, 0, prior, prior))
    print("role 1 policy on prior:       ", policy_bundle(0, 1, prior, prior))
