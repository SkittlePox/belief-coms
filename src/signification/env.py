"""Staged multi-game signification environment.

Units of time (smallest to largest)
-----------------------------------
  STAGE:   One ``SignificationEnv.step`` call -- strictly alternating ``UTTERANCE_STAGE`` (0)
           and ``BELIEF_STAGE`` (1). ``ExperimentConfig.rollout_length`` counts stages.
  ROUND:   One speaker -> listener exchange spanning two stages (UTTERANCE then BELIEF).
  BLOCK:   The full ``TurnSchedule`` of rounds executed between two game acts.
  ACT:     One step of the underlying dyadic DecPOMDP games, taken on a block's final
           belief stage (followed by Bayesian observation updates of all three belief levels).
  EPISODE: ``acts_per_episode`` acts; reaching the horizon triggers ``pairing_fn`` to
           re-pair agents, sample fresh initial game states and reset observations, and
           initialize beliefs from those observations.

Belief storage (holder-indexed everywhere)
------------------------------------------
Every field of ``AgentBeliefs`` has shape ``[num_agents, S]`` and is indexed by **holder**
(row ``i`` = inside agent ``i``'s head):
  - ``beliefs.ego[i]``:          b_e, agent ``i``'s own belief over states.
  - ``beliefs.partner[i]``:      b̄_o, what agent ``i`` estimates ``partner(i)`` believes.
  - ``beliefs.second_order[i]``: b̿_e, what agent ``i`` estimates ``partner(i)`` estimates
                                 agent ``i`` believes.

Observations (``AgentObs``) and step inputs (``StepActions``) use the exact same holder
indexing, so ``get_obs``, communication updates, and ``_step_games`` require zero partner
gathers on beliefs; only utterance delivery routes ``state.utterances[partner_agent]`` from
speaker to listener.

Silent rows & terminated games
------------------------------
  - Silent utterance rows in ``state.utterances`` and ``obs.heard_utterance`` carry finite
    ``0.0`` values (so vmapped networks never see NaNs on inactive rows), paired with
    explicit boolean ``state.has_utterance`` and ``obs.has_utterance`` masks so ``0.0`` is
    never ambiguous with a genuine all-zero utterance.
  - Games run in lockstep up to ``acts_per_episode``, but once a game enters a terminal
    state (``terminal_mask == 1``), ``_speakers_and_listeners`` and ``acting_agents`` mask
    both of its agents out of communication until the next episode begins.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import NamedTuple, Optional, Tuple

import chex
import jax
import jax.numpy as jnp
from flax import struct

from games.belief_updates import (
    initial_belief,
    initial_partner_belief,
    initial_second_order_belief,
    update_ego_belief,
    update_partner_belief,
    update_second_order_belief,
)
from games.spec import NUM_ROLES, GameParams, PolicyBundle
from signification.pairing import EpisodePairing, PairingFn
from signification.schedule import ScheduleFn

UTTERANCE_STAGE = 0  # speakers emit utterances and update their b̄_o, b̿_e
BELIEF_STAGE = 1  # listeners adopt new b_e, b̄_o, b̿_e (and games act on final round)


def _sample_probs(key, probs):
    """Draw categorical index(es) from probability vector(s) ``[..., K]``."""
    return jax.random.categorical(key, jnp.log(probs))


def _raise_nonfinite_beliefs(where: str, beliefs: "AgentBeliefs") -> "AgentBeliefs":
    bad = {
        level: [i for i in range(arr.shape[0]) if not bool(jnp.isfinite(arr[i]).all())]
        for level, arr in zip(beliefs._fields, beliefs)
    }
    bad = {level: agents for level, agents in bad.items() if agents}
    raise FloatingPointError(f"Non-finite belief tripwire triggered at {where}: {bad}")


def _check_finite_beliefs(beliefs: "AgentBeliefs", where: str) -> "AgentBeliefs":
    """Raise ``FloatingPointError`` if any belief level contains NaN or Inf (zero cost when finite)."""
    nonfinite = (~jnp.isfinite(beliefs.ego).all()) | (~jnp.isfinite(beliefs.partner).all()) | (~jnp.isfinite(beliefs.second_order).all())
    return jax.lax.cond(
        nonfinite,
        lambda b: jax.experimental.io_callback(partial(_raise_nonfinite_beliefs, where), b, b, ordered=True),
        lambda b: b,
        beliefs,
    )


class AgentBeliefs(NamedTuple):
    """All three tracked belief levels over ``[S]`` states, indexed by holder ``[num_agents, S]``."""

    ego: chex.Array  # b_e
    partner: chex.Array  # b̄_o (estimate of partner's belief)
    second_order: chex.Array  # b̿_e (estimate of partner's estimate of ego)


class AgentObs(NamedTuple):
    """Per-agent observation returned by ``SignificationEnv.get_obs(state)`` (by holder)."""

    beliefs: AgentBeliefs  # each [num_agents, S]
    heard_utterance: chex.Array  # [num_agents, utterance_dim]; 0.0 wherever has_utterance is False
    has_utterance: chex.Array  # [num_agents] bool: True on belief stages when active partner spoke


class StepActions(NamedTuple):
    """Action bundle consumed by ``SignificationEnv.step`` (every field by holder).

    Utterance stage reads active speakers' rows of ``utterances``, ``speaker_partner_belief``,
    and ``speaker_second_order_belief``.
    Belief stage reads active listeners' rows of ``listener_beliefs``.
    """

    utterances: chex.Array  # [num_agents, utterance_dim]
    speaker_partner_belief: chex.Array  # [num_agents, S]
    speaker_second_order_belief: chex.Array  # [num_agents, S]
    listener_beliefs: AgentBeliefs  # each [num_agents, S]

    @classmethod
    def passthrough(
        cls,
        obs: AgentObs,
        utterances: chex.Array,
        *,
        speaker_partner_belief: Optional[chex.Array] = None,
        speaker_second_order_belief: Optional[chex.Array] = None,
        listener_ego_belief: Optional[chex.Array] = None,
        listener_partner_belief: Optional[chex.Array] = None,
        listener_second_order_belief: Optional[chex.Array] = None,
    ) -> "StepActions":
        """Construct ``StepActions`` defaulting any omitted belief/estimate slot to ``obs.beliefs``."""
        b = obs.beliefs
        return cls(
            utterances=utterances,
            speaker_partner_belief=b.partner if speaker_partner_belief is None else speaker_partner_belief,
            speaker_second_order_belief=b.second_order if speaker_second_order_belief is None else speaker_second_order_belief,
            listener_beliefs=AgentBeliefs(
                ego=b.ego if listener_ego_belief is None else listener_ego_belief,
                partner=b.partner if listener_partner_belief is None else listener_partner_belief,
                second_order=b.second_order if listener_second_order_belief is None else listener_second_order_belief,
            ),
        )


class StepInfo(NamedTuple):
    """Step diagnostics returned alongside ``(state, obs, rewards, done, info)``."""

    acted: chex.Array  # scalar bool: did the underlying games step on this stage?
    post_comm_beliefs: AgentBeliefs  # beliefs right before the act (NaN when acted is False)


@struct.dataclass
class DialogState:
    """Turn-taking state machine within the active communication block."""

    who_speaks: chex.Array  # [num_rounds_padded, 2]
    num_rounds: chex.Array  # scalar int32: real round count of active block
    round_idx: chex.Array  # scalar int32: 0..num_rounds-1
    total_stages: chex.Array  # scalar int32: cumulative step calls; never resets
    stage: chex.Array  # scalar int32: UTTERANCE_STAGE or BELIEF_STAGE


@struct.dataclass
class PairingState:
    """Agent-to-game/role pairing for the current episode, with derived lookup tables."""

    agent_game: chex.Array  # [num_agents] -> game index
    agent_role: chex.Array  # [num_agents] -> role (0 or 1)
    game_types: chex.Array  # [num_games] -> game-type index
    game_role_to_agent: chex.Array  # [num_games, NUM_ROLES] -> agent index
    partner_agent: chex.Array  # [num_agents] -> dyadic partner's agent index

    @classmethod
    def from_pairing(cls, route: EpisodePairing) -> "PairingState":
        num_agents = route.agent_game.shape[0]
        num_games = route.game_types.shape[0]
        game_role_to_agent = (
            jnp.zeros((num_games, NUM_ROLES), dtype=jnp.int32)
            .at[route.agent_game, route.agent_role]
            .set(jnp.arange(num_agents, dtype=jnp.int32))
        )
        partner_agent = game_role_to_agent[route.agent_game, 1 - route.agent_role]
        return cls(
            agent_game=route.agent_game,
            agent_role=route.agent_role,
            game_types=route.game_types,
            game_role_to_agent=game_role_to_agent,
            partner_agent=partner_agent,
        )


@struct.dataclass
class EpisodeCounters:
    """Per-episode and cumulative act counters."""

    act_step: chex.Array  # scalar int32: acts taken in current episode (resets to 0 at boundary)
    total_acts: chex.Array  # scalar int32: cumulative acts across run (passed to schedule_fn)
    episode_idx: chex.Array  # scalar int32: current episode index
    acts_per_episode: chex.Array  # scalar int32: act horizon of current episode


@struct.dataclass
class SignificationState:
    """Full state carried by ``SignificationEnv`` across ``step`` calls."""

    dialog: DialogState
    pairing: PairingState
    counters: EpisodeCounters

    utterances: chex.Array  # [num_agents, utterance_dim]: active speakers' utterances (0.0 otherwise)
    has_utterance: chex.Array  # [num_agents] bool: True on active speakers' rows after utterance stage
    game_states: chex.Array  # [num_games]: true world state of each game
    beliefs: AgentBeliefs  # holder-indexed [num_agents, S] for (ego, partner, second_order)

    last_rewards: chex.Array  # [num_agents]: game rewards on act stages, 0.0 otherwise
    last_actions: chex.Array  # [num_agents]: game actions on act stages, -1 otherwise
    last_observations: chex.Array  # [num_agents]: game observations on act stages, -1 otherwise


class SignificationEnv:
    """Multi-agent staged communication environment over parallel dyadic DecPOMDP games."""

    def __init__(
        self,
        num_agents: int,
        game_params: GameParams,
        policy_bundle: PolicyBundle,
        pairing_fn: PairingFn,
        schedule_fn: ScheduleFn,
        utterance_dim: int,
    ) -> None:
        self.num_agents = num_agents
        self.game_params = game_params
        self.policy_bundle = policy_bundle
        self.pairing_fn = pairing_fn
        self.schedule_fn = schedule_fn
        self.utterance_dim = utterance_dim

        self.belief_dim = game_params.initial_state_distribution.shape[-1]
        self.num_game_types = game_params.transition.shape[0]

    def _sample_observations(self, obs_key: chex.PRNGKey, pairing: PairingState, game_states: chex.Array, joint_a0, joint_a1) -> chex.Array:
        """Sample joint observations ``O(o0, o1 | s, a0, a1)`` per game and scatter to ``[num_agents]``."""
        num_games = game_states.shape[0]
        obs_probs = self.game_params.observation[pairing.game_types, game_states, joint_a0, joint_a1]
        num_obs = obs_probs.shape[-1]
        flat_obs = _sample_probs(obs_key, obs_probs.reshape(num_games, -1))
        game_obs_by_role = jnp.stack([flat_obs // num_obs, flat_obs % num_obs], axis=1)
        return game_obs_by_role[pairing.agent_game, pairing.agent_role]

    def _agent_initial_beliefs(self, game_type, role, observation) -> AgentBeliefs:
        """Initialize one agent's ``(ego, partner, second_order)`` beliefs from its reset observation."""
        single_game_params = jax.tree.map(lambda leaf: leaf[game_type], self.game_params)
        return AgentBeliefs(
            ego=initial_belief(single_game_params, observation, role),
            partner=initial_partner_belief(single_game_params, observation, role),
            second_order=initial_second_order_belief(single_game_params, observation, role),
        )

    def _untracked_level_predictions(self, game_type, role, single_game_params, second_order_belief, is_first_act):
        """Action predictions reaching belief levels above b̿_e (untracked):

            partner_predicted_ego_action = π_e(b̿_e, U)
            second_order_partner_action  = π_o(U, U)

        ``U`` is ``initial_state_distribution`` on an episode's first act (the prior marginal
        before any transition can reach terminal states) and uniform over all real states
        afterwards (never substituting a lower tracked level).
        """
        num_states = single_game_params.transition.shape[0]
        real_states = (jnp.arange(num_states) < single_game_params.num_states).astype(jnp.float32)
        stand_in = jnp.where(is_first_act, single_game_params.initial_state_distribution, real_states / real_states.sum())
        partner_predicted_ego_action = self.policy_bundle(game_type, role, second_order_belief, stand_in)
        second_order_partner_action = self.policy_bundle(game_type, 1 - role, stand_in, stand_in)
        return partner_predicted_ego_action, second_order_partner_action

    def _agent_belief_updates(self, game_type, role, ego_belief, partner_belief, second_order_belief, observation, action, is_first_act):
        """Update one agent's ``(ego, partner, second_order)`` beliefs after a game act."""
        single_game_params = jax.tree.map(lambda leaf: leaf[game_type], self.game_params)

        predicted_partner_action = self.policy_bundle(game_type, 1 - role, partner_belief, second_order_belief)
        partner_predicted_ego_action, second_order_partner_action = self._untracked_level_predictions(
            game_type, role, single_game_params, second_order_belief, is_first_act
        )

        new_ego = update_ego_belief(
            single_game_params,
            ego_belief=ego_belief,
            ego_observation=observation,
            ego_action=action,
            predicted_partner_action=predicted_partner_action,
            ego_role=role,
        )
        new_partner = update_partner_belief(
            single_game_params,
            ego_belief=ego_belief,
            partner_belief=partner_belief,
            ego_observation=observation,
            ego_action=action,
            predicted_partner_action=predicted_partner_action,
            ego_role=role,
            partner_predicted_ego_action=partner_predicted_ego_action,
        )
        new_second_order = update_second_order_belief(
            single_game_params,
            ego_belief=ego_belief,
            partner_belief=partner_belief,
            second_order_belief=second_order_belief,
            ego_observation=observation,
            ego_action=action,
            predicted_partner_action=predicted_partner_action,
            ego_role=role,
            partner_predicted_ego_action=partner_predicted_ego_action,
            second_order_partner_action=second_order_partner_action,
        )
        return new_ego, new_partner, new_second_order

    def _in_active_game(self, state: SignificationState) -> chex.Array:
        """``[num_agents]`` bool: True when agent i's game has not entered a terminal state."""
        game_terminal = self.game_params.terminal_mask[state.pairing.game_types, state.game_states].astype(bool)
        return ~game_terminal[state.pairing.agent_game]

    def _speakers_and_listeners(self, state: SignificationState):
        """This round's active speakers and listeners, each a ``[num_agents]`` bool mask.

        Agents in games that have already reached a terminal state are masked out of both.
        """
        active_game = self._in_active_game(state)
        who_speaks_this_round = state.dialog.who_speaks[state.dialog.round_idx]  # [2]
        roles = state.pairing.agent_role  # [num_agents]
        speaks = active_game & who_speaks_this_round[roles].astype(bool)
        listens = active_game & who_speaks_this_round[1 - roles].astype(bool)
        return speaks, listens

    def acting_agents(self, state: SignificationState) -> chex.Array:
        """``[num_agents]`` bool: active speakers on an utterance stage, active listeners on a belief stage."""
        speaks, listens = self._speakers_and_listeners(state)
        return jnp.where(state.dialog.stage == UTTERANCE_STAGE, speaks, listens)

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: SignificationState) -> AgentObs:
        """Per-agent observation (all fields by holder).

        ``has_utterance`` is True only on belief stages for active listeners whose partner
        spoke; ``heard_utterance`` carries ``0.0`` wherever ``has_utterance`` is False.
        """
        _, listens = self._speakers_and_listeners(state)
        on_belief_stage = state.dialog.stage == BELIEF_STAGE
        partner = state.pairing.partner_agent
        has_utterance = on_belief_stage & listens & state.has_utterance[partner]
        heard_utterance = jnp.where(has_utterance[:, None], state.utterances[partner], 0.0)
        return AgentObs(beliefs=state.beliefs, heard_utterance=heard_utterance, has_utterance=has_utterance)

    def _step_games(
        self,
        key: chex.PRNGKey,
        game_states: chex.Array,
        pairing: PairingState,
        beliefs: AgentBeliefs,
        act_step: chex.Array,
    ):
        """Step every dyadic DecPOMDP game once and update all three belief levels."""
        game_types = pairing.game_types  # [num_games]
        agent_game = pairing.agent_game  # [num_agents]
        agent_role = pairing.agent_role  # [num_agents]
        agent_game_types = game_types[agent_game]  # [num_agents]

        action_key, transition_key, obs_key = jax.random.split(key, 3)

        # 1. Each agent samples an action from π(· | b_e, b̄_o).
        action_probs = jax.vmap(self.policy_bundle)(agent_game_types, agent_role, beliefs.ego, beliefs.partner)
        agent_actions = _sample_probs(action_key, action_probs)  # [num_agents]

        # 2. Assemble per-game joint actions in canonical (role 0, role 1) order.
        game_actions_by_role = agent_actions[pairing.game_role_to_agent]  # [num_games, NUM_ROLES]
        joint_a0, joint_a1 = game_actions_by_role[:, 0], game_actions_by_role[:, 1]

        # 3. Transition each game and gather per-role rewards.
        next_state_probs = self.game_params.transition[game_types, game_states, joint_a0, joint_a1]
        game_next_states = _sample_probs(transition_key, next_state_probs)  # [num_games]

        game_rewards = self.game_params.reward[
            game_types[:, None],
            jnp.arange(NUM_ROLES)[None, :],
            game_states[:, None],
            joint_a0[:, None],
            joint_a1[:, None],
            game_next_states[:, None],
        ]  # [num_games, NUM_ROLES]
        agent_rewards = game_rewards[agent_game, agent_role]  # [num_agents]

        # 4. Sample joint observations and scatter to agents.
        agent_observations = self._sample_observations(obs_key, pairing, game_next_states, joint_a0, joint_a1)

        # 5. Per-agent observation update of (ego, partner, second_order) -- all by holder.
        next_ego, next_partner, next_second_order = jax.vmap(
            self._agent_belief_updates, in_axes=(0, 0, 0, 0, 0, 0, 0, None)
        )(
            agent_game_types,
            agent_role,
            beliefs.ego,
            beliefs.partner,
            beliefs.second_order,
            agent_observations,
            agent_actions,
            act_step == 0,
        )
        updated_beliefs = _check_finite_beliefs(
            AgentBeliefs(ego=next_ego, partner=next_partner, second_order=next_second_order),
            "observation update",
        )
        return (
            game_next_states,
            updated_beliefs,
            agent_rewards,
            agent_actions,
            agent_observations,
        )

    def step(
        self,
        key: chex.PRNGKey,
        state: SignificationState,
        actions: StepActions,
    ) -> Tuple[SignificationState, AgentObs, chex.Array, chex.Array, StepInfo]:
        """Advance the signification environment by one stage (utterance or belief).

        Returns ``(next_state, obs, rewards, done, info)``, where ``done`` is True when an
        act reached ``acts_per_episode`` and re-routed a fresh episode.
        """
        act_key, boundary_key = jax.random.split(key)
        on_belief_stage = state.dialog.stage == BELIEF_STAGE

        next_state, done, info = jax.lax.cond(
            on_belief_stage,
            lambda _: self._step_belief_stage(act_key, boundary_key, state, actions),
            lambda _: self._step_utterance_stage(state, actions),
            operand=None,
        )

        dialog = state.dialog
        next_round_idx = (dialog.round_idx + on_belief_stage) % dialog.num_rounds
        schedule_after_act = self.schedule_fn(next_state.counters.total_acts)
        next_state = next_state.replace(
            dialog=DialogState(
                who_speaks=jnp.where(info.acted, schedule_after_act.who_speaks, dialog.who_speaks),
                num_rounds=jnp.where(info.acted, schedule_after_act.num_rounds, dialog.num_rounds),
                round_idx=next_round_idx,
                total_stages=dialog.total_stages + 1,
                stage=jnp.where(on_belief_stage, UTTERANCE_STAGE, BELIEF_STAGE),
            )
        )

        obs = self.get_obs(next_state)
        return next_state, obs, next_state.last_rewards, done, info

    def _nan_beliefs(self, like: AgentBeliefs) -> AgentBeliefs:
        return jax.tree.map(lambda x: jnp.full_like(x, jnp.nan), like)

    def _step_utterance_stage(self, state: SignificationState, actions: StepActions):
        """Utterance stage: active speakers emit utterances and update their own b̄_o and b̿_e."""
        speaks, _ = self._speakers_and_listeners(state)

        utterances = jnp.where(speaks[:, None], actions.utterances, 0.0)
        beliefs = _check_finite_beliefs(
            AgentBeliefs(
                ego=state.beliefs.ego,
                partner=jnp.where(speaks[:, None], actions.speaker_partner_belief, state.beliefs.partner),
                second_order=jnp.where(speaks[:, None], actions.speaker_second_order_belief, state.beliefs.second_order),
            ),
            "utterance stage",
        )

        next_state = state.replace(
            utterances=utterances,
            has_utterance=speaks,
            beliefs=beliefs,
            last_rewards=jnp.zeros((self.num_agents,), dtype=jnp.float32),
            last_actions=-jnp.ones((self.num_agents,), dtype=jnp.int32),
            last_observations=-jnp.ones((self.num_agents,), dtype=jnp.int32),
        )
        info = StepInfo(acted=jnp.asarray(False), post_comm_beliefs=self._nan_beliefs(state.beliefs))
        return next_state, jnp.asarray(False), info

    def _step_belief_stage(self, act_key, boundary_key, state: SignificationState, actions: StepActions):
        """Belief stage: active listeners update (b_e, b̄_o, b̿_e); step games on final round."""
        _, listens = self._speakers_and_listeners(state)

        acted = state.dialog.round_idx == state.dialog.num_rounds - 1
        act_inc = acted.astype(jnp.int32)
        next_total_acts = state.counters.total_acts + act_inc
        next_act_step = state.counters.act_step + act_inc
        done = acted & (next_act_step >= state.counters.acts_per_episode)

        # Active listeners adopt their new (ego, partner, second_order) beliefs in their own rows.
        post_comm_beliefs = _check_finite_beliefs(
            jax.tree.map(
                lambda new, old: jnp.where(listens[:, None], new, old),
                actions.listener_beliefs,
                state.beliefs,
            ),
            "belief stage",
        )

        def step_world(_):
            return self._step_games(act_key, state.game_states, state.pairing, post_comm_beliefs, state.counters.act_step)

        def hold_world(_):
            return (
                state.game_states,
                post_comm_beliefs,
                jnp.zeros((self.num_agents,), dtype=jnp.float32),
                -jnp.ones((self.num_agents,), dtype=jnp.int32),
                -jnp.ones((self.num_agents,), dtype=jnp.int32),
            )

        post_game_states, post_beliefs, rewards, game_actions, game_obs = jax.lax.cond(acted, step_world, hold_world, operand=None)

        def begin_new_episode(_):
            new_episode_idx = state.counters.episode_idx + 1
            pairing, init_states, init_beliefs, acts_per_ep = self._begin_episode(boundary_key, new_episode_idx)
            counters = EpisodeCounters(
                act_step=jnp.asarray(0, dtype=jnp.int32),
                total_acts=next_total_acts,
                episode_idx=new_episode_idx,
                acts_per_episode=acts_per_ep,
            )
            return pairing, counters, init_states, init_beliefs

        def continue_episode(_):
            counters = state.counters.replace(act_step=next_act_step, total_acts=next_total_acts)
            return state.pairing, counters, post_game_states, post_beliefs

        next_pairing, next_counters, next_game_states, next_beliefs = jax.lax.cond(done, begin_new_episode, continue_episode, operand=None)

        next_state = state.replace(
            pairing=next_pairing,
            counters=next_counters,
            utterances=jnp.zeros_like(state.utterances),
            has_utterance=jnp.zeros_like(state.has_utterance),
            game_states=next_game_states,
            beliefs=next_beliefs,
            last_rewards=rewards,
            last_actions=game_actions,
            last_observations=game_obs,
        )
        reported_post_comm = jax.tree.map(lambda b: jnp.where(acted, b, jnp.nan), post_comm_beliefs)
        return next_state, done, StepInfo(acted=acted, post_comm_beliefs=reported_post_comm)

    def _begin_episode(self, key: chex.PRNGKey, episode_idx: chex.Array):
        """Pair agents for a fresh episode, sample initial game states and reset observations,
        and initialize all three belief levels from those observations."""
        pairing_key, state_key, obs_key = jax.random.split(key, 3)
        route = self.pairing_fn(pairing_key, episode_idx)
        pairing = PairingState.from_pairing(route)

        init_state_dists = self.game_params.initial_state_distribution[pairing.game_types]
        game_states = _sample_probs(state_key, init_state_dists)

        init_observations = self._sample_observations(obs_key, pairing, game_states, 0, 0)
        agent_game_types = pairing.game_types[pairing.agent_game]
        beliefs = _check_finite_beliefs(
            jax.vmap(self._agent_initial_beliefs)(agent_game_types, pairing.agent_role, init_observations),
            "episode reset",
        )

        return pairing, game_states, beliefs, route.acts_per_episode

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[SignificationState, AgentObs]:
        """Initialize episode 0 on the utterance stage and return ``(state, obs)``."""
        ep0 = jnp.asarray(0, dtype=jnp.int32)
        pairing, game_states, beliefs, acts_per_episode = self._begin_episode(key, ep0)
        schedule = self.schedule_fn(ep0)

        state = SignificationState(
            dialog=DialogState(
                who_speaks=schedule.who_speaks,
                num_rounds=schedule.num_rounds,
                round_idx=ep0,
                total_stages=ep0,
                stage=jnp.asarray(UTTERANCE_STAGE, dtype=jnp.int32),
            ),
            pairing=pairing,
            counters=EpisodeCounters(
                act_step=ep0,
                total_acts=ep0,
                episode_idx=ep0,
                acts_per_episode=acts_per_episode,
            ),
            utterances=jnp.zeros((self.num_agents, self.utterance_dim), dtype=jnp.float32),
            has_utterance=jnp.zeros((self.num_agents,), dtype=bool),
            game_states=game_states,
            beliefs=beliefs,
            last_rewards=jnp.zeros((self.num_agents,), dtype=jnp.float32),
            last_actions=-jnp.ones((self.num_agents,), dtype=jnp.int32),
            last_observations=-jnp.ones((self.num_agents,), dtype=jnp.int32),
        )
        return state, self.get_obs(state)


@dataclasses.dataclass
class SignificationEnvConfig:
    """Configuration for building ``SignificationEnv``."""

    utterance_dim: int = 12
    only_games: Tuple[str, ...] = ()

    def build(
        self,
        num_agents: int,
        pairing_fn: PairingFn,
        schedule_fn: ScheduleFn,
    ) -> SignificationEnv:
        from games.assembly import GAME_SPECS, assemble_games

        game_names = self.only_games or tuple(GAME_SPECS.keys())
        specs = [GAME_SPECS[name] for name in game_names]
        stacked_params, policy_bundle = assemble_games(specs)

        return SignificationEnv(
            num_agents=num_agents,
            game_params=stacked_params,
            policy_bundle=policy_bundle,
            pairing_fn=pairing_fn,
            schedule_fn=schedule_fn,
            utterance_dim=self.utterance_dim,
        )
