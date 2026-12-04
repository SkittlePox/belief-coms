"""Agent-to-game and role matchmaking at episode boundaries."""

import dataclasses
from typing import Annotated, Callable, Union

import chex
import jax
import jax.numpy as jnp
import tyro
from flax import struct

AGENTS_PER_GAME = 2


@struct.dataclass
class EpisodePairing:
    """Assignment of agents to dyadic games and roles for one episode (``acts_per_episode`` acts)."""

    game_types: chex.Array  # [num_games]: game-type index per game
    agent_game: chex.Array  # [num_agents]: assigned game index in 0..num_games-1
    agent_role: chex.Array  # [num_agents]: assigned role (0 or 1)
    acts_per_episode: chex.Array  # scalar int32: underlying game acts in this episode


# Sampled once per episode: (key, episode_idx) -> EpisodePairing.
PairingFn = Callable[[chex.PRNGKey, int], EpisodePairing]


def random_pairing_fn(
    num_agents: int = 10,
    game_type_id: int = 0,
    acts_per_episode: int = 10,
) -> PairingFn:
    """Randomly partition ``num_agents`` across ``num_agents // 2`` games of ``game_type_id``,
    with one role-0 and one role-1 agent per game."""

    def pair(key: chex.PRNGKey, episode_idx: int) -> EpisodePairing:
        num_games = num_agents // AGENTS_PER_GAME
        game_types = jnp.full((num_games,), game_type_id, dtype=jnp.int32)

        slots = jnp.arange(num_agents)
        game_per_slot = slots // AGENTS_PER_GAME
        role_per_slot = slots % AGENTS_PER_GAME

        agent_for_slot = jax.random.permutation(key, num_agents)
        agent_game = jnp.zeros((num_agents,), dtype=jnp.int32).at[agent_for_slot].set(game_per_slot)
        agent_role = jnp.zeros((num_agents,), dtype=jnp.int32).at[agent_for_slot].set(role_per_slot)

        return EpisodePairing(
            game_types=game_types,
            agent_game=agent_game,
            agent_role=agent_role,
            acts_per_episode=jnp.asarray(acts_per_episode, dtype=jnp.int32),
        )

    return pair


def fixed_pairing_fn(
    num_agents: int = 10,
    game_type_id: int = 0,
    acts_per_episode: int = 10,
) -> PairingFn:
    """Deterministic consecutive pairings: agent ``i`` occupies game ``i // 2``, role ``i % 2``
    (all ``game_type_id``) on every episode."""
    num_games = num_agents // AGENTS_PER_GAME
    slots = jnp.arange(num_agents)
    fixed = EpisodePairing(
        game_types=jnp.full((num_games,), game_type_id, dtype=jnp.int32),
        agent_game=(slots // AGENTS_PER_GAME).astype(jnp.int32),
        agent_role=(slots % AGENTS_PER_GAME).astype(jnp.int32),
        acts_per_episode=jnp.asarray(acts_per_episode, dtype=jnp.int32),
    )

    def pair(key: chex.PRNGKey, episode_idx: int) -> EpisodePairing:
        return fixed

    return pair


@dataclasses.dataclass(frozen=True)
class RandomPairingConfig:
    """Randomly pair agents into games and roles each episode (``pairing:random``)."""

    num_agents: int = 10
    game_type_id: int = 0
    acts_per_episode: int = 10

    def build(self) -> PairingFn:
        return random_pairing_fn(
            num_agents=self.num_agents,
            game_type_id=self.game_type_id,
            acts_per_episode=self.acts_per_episode,
        )


@dataclasses.dataclass(frozen=True)
class FixedPairingConfig:
    """Consecutive agent pairs ``(0, 1), (2, 3), ...`` fixed across episodes (``pairing:fixed``)."""

    num_agents: int = 10
    game_type_id: int = 0
    acts_per_episode: int = 10

    def build(self) -> PairingFn:
        return fixed_pairing_fn(
            num_agents=self.num_agents,
            game_type_id=self.game_type_id,
            acts_per_episode=self.acts_per_episode,
        )


PairingConfig = Union[
    Annotated[RandomPairingConfig, tyro.conf.subcommand("random")],
    Annotated[FixedPairingConfig, tyro.conf.subcommand("fixed")],
]


if __name__ == "__main__":
    key = jax.random.key(0)
    pair_fn = random_pairing_fn(num_agents=10, game_type_id=0, acts_per_episode=7)
    pairing = pair_fn(key, episode_idx=0)
    print("game_types:       ", pairing.game_types)
    print("agent_game:       ", pairing.agent_game)
    print("agent_role:       ", pairing.agent_role)
    print("acts_per_episode: ", pairing.acts_per_episode)
