"""Coordinated guessing game: a dyadic DecPOMDP requiring both observation sharing and symmetry-breaking coordination.

Game mechanics
--------------
  * **Observations (5 symbols):** Four item symbols ``A=0, B=1, C=2, D=3`` plus a dedicated
    ``done=4`` symbol emitted deterministically in the terminal state. On every non-terminal
    step, the two agents observe two *distinct* item symbols (drawn 50/50 from the two items
    excluded from the true valid pair), so they never see the same symbol.
  * **Actions (5 per role):** Four item buttons ``A=0, B=1, C=2, D=3`` plus ``wait=4``.
    Both roles' actions matter symmetrically.
  * **States (7 total):** The ``C(4, 2) = 6`` unordered pairs of *valid* target buttons
    ``{A,B}, {A,C}, {A,D}, {B,C}, {B,D}, {C,D}`` (states 0..5, uniform at reset) plus an
    absorbing ``done`` state (state 6). In state ``s`` with valid pair ``{x, y}``, the two
    excluded items ``{A, B, C, D} \\ {x, y}`` are the observation pair dealt 50/50 each step.
  * **Transitions & shared rewards:**
      - Both press the *same* valid button (``a0 == a1 in {x, y}``): ``+1.0`` and transition
        to ``done`` (state 6, absorbing ``0.0`` thereafter).
      - Both choose ``wait`` (``a0 == a1 == 4``): ``-0.1`` and stay in ``s``.
      - Any other joint action -- miscoordinated valid buttons ``(x, y)``, pressing an
        observed/forbidden button, or one agent waiting while the other presses -- earns
        ``-1.0`` and stays in ``s``.

Why both information sharing AND coordination are required
----------------------------------------------------------
  1. Seeing e.g. ``A`` only narrows the 6 valid pairs down to the 3 pairs excluding ``A``
     (``{B,C}, {B,D}, {C,D}``); only together do ``(A, D)`` identify ``{B, C}``.
  2. Even when *both* agents know ``{B, C}`` with certainty, ``B`` and ``C`` remain symmetric:
     pressing without breaking the tie succeeds only 50% of the time (``0.5 * (+1) + 0.5 * (-1) = 0.0``).
  3. Both roles use the same permutation-symmetric ``coordinated_q_function(b_e, b̄_o)`` with
     zero hardcoded button preference: it predicts the partner's action distribution from
     ``b̄_o`` and best-responds under ``b_e``. Aligning ``b̄_o`` via communication to favor one
     of the two valid buttons breaks the tie cleanly and yields ``~ +1.0`` in a single act.
     Because both agents hold private observations, bidirectional schedules such as
     ``both_speak``, ``a_then_b``, or ``b_then_a`` should be used (one-way ``a_to_b`` /
     ``b_to_a`` leaves the speaker blind to the listener's forbidden symbol).
"""

import jax
import jax.numpy as jnp
import numpy as np

from games.spec import GameParams, GameSpec

# Rewards (shared by both agents).
CORRECT_PRESS_REWARD = 1.0  # coordinated press on one of the two valid actions (-> done)
WRONG_PRESS_REWARD = -1.0  # miscoordination, forbidden button, or unilateral press while partner waits
WAIT_REWARD = -0.1  # both agents choose wait

NUM_ITEMS = 4  # A=0, B=1, C=2, D=3
WAIT_ACTION = 4
NUM_ACTIONS = 5

DONE_OBS = 4
NUM_OBSERVATIONS = 5

# Lexicographic list of the C(4, 2) = 6 unordered valid-action pairs:
#   0: {A, B}, 1: {A, C}, 2: {A, D}, 3: {B, C}, 4: {B, D}, 5: {C, D}
VALID_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
NUM_PAIR_STATES = len(VALID_PAIRS)  # 6
DONE_STATE = NUM_PAIR_STATES  # 6
NUM_STATES = NUM_PAIR_STATES + 1  # 7

# [6, 4] incidence matrix: _PAIR_BUTTON_MASK[s, k] = 1.0 iff button k is valid in pair-state s.
_PAIR_BUTTON_MASK = jnp.array(
    [[1.0 if k in pair else 0.0 for k in range(NUM_ITEMS)] for pair in VALID_PAIRS],
    dtype=jnp.float32,
)


def _nan_tripwire(ego_belief: jnp.ndarray, partner_belief: jnp.ndarray):
    """0, or NaN if either belief contains NaN."""
    return 0.0 * (ego_belief.sum() + partner_belief.sum())


def build_transition_tensor() -> jnp.ndarray:
    """T(s' | s, a0, a1), shape [7, 5, 5, 7].

    Coordinated press on a valid button (a0 == a1 in VALID_PAIRS[s]) transitions to
    DONE_STATE; every other joint action stays in s (and DONE_STATE is absorbing).
    """
    T = np.zeros((NUM_STATES, NUM_ACTIONS, NUM_ACTIONS, NUM_STATES))
    for s in range(NUM_STATES):
        for a0 in range(NUM_ACTIONS):
            for a1 in range(NUM_ACTIONS):
                if s == DONE_STATE:
                    next_state = DONE_STATE
                elif a0 == a1 and a0 in VALID_PAIRS[s]:
                    next_state = DONE_STATE
                else:
                    next_state = s
                T[s, a0, a1, next_state] = 1.0
    return jnp.asarray(T, dtype=jnp.float32)


def build_observation_tensor() -> jnp.ndarray:
    """O(o0, o1 | s', a0, a1), shape [7, 5, 5, 5, 5].

    In non-terminal pair-state s = {x, y}, the two forbidden symbols {u, v} = {0,1,2,3} \\ {x, y}
    are assigned (u, v) or (v, u) with probability 0.5 each (so o0 != o1 always, and neither
    symbol is in {x, y}). In DONE_STATE both agents deterministically observe DONE_OBS = 4.
    """
    O = np.zeros((NUM_STATES, NUM_ACTIONS, NUM_ACTIONS, NUM_OBSERVATIONS, NUM_OBSERVATIONS))
    for s in range(NUM_STATES):
        joint = np.zeros((NUM_OBSERVATIONS, NUM_OBSERVATIONS))
        if s == DONE_STATE:
            joint[DONE_OBS, DONE_OBS] = 1.0
        else:
            u, v = [k for k in range(NUM_ITEMS) if k not in VALID_PAIRS[s]]
            joint[u, v] = 0.5
            joint[v, u] = 0.5
        O[s, :, :, :, :] = joint
    return jnp.asarray(O, dtype=jnp.float32)


def build_reward_tensor(num_agents: int = 2) -> jnp.ndarray:
    """R_i(s, a0, a1, s'), shape [2, 7, 5, 5, 7].

    Shared reward across both agents:
      * 0.0 in DONE_STATE
      * +1.0 if a0 == a1 in VALID_PAIRS[s]
      * -0.1 if a0 == WAIT_ACTION and a1 == WAIT_ACTION
      * -1.0 otherwise (miscoordination, forbidden button, or unilateral press while partner waits)
    """
    R = np.zeros((num_agents, NUM_STATES, NUM_ACTIONS, NUM_ACTIONS, NUM_STATES))
    for s in range(NUM_PAIR_STATES):
        valid = VALID_PAIRS[s]
        for a0 in range(NUM_ACTIONS):
            for a1 in range(NUM_ACTIONS):
                if a0 == a1 and a0 in valid:
                    value = CORRECT_PRESS_REWARD
                elif a0 == WAIT_ACTION and a1 == WAIT_ACTION:
                    value = WAIT_REWARD
                else:
                    value = WRONG_PRESS_REWARD
                R[:, s, a0, a1, :] = value
    return jnp.asarray(R, dtype=jnp.float32)


def coordinated_q_function(inverse_temperature: float = 10.0):
    """Permutation-symmetric quantal best-response Q function Q(b_e, b̄_o) -> [5].

    Contains zero hardcoded button preference (equivariant under all 24 permutations of
    {A, B, C, D}):
      1. From ``partner_belief`` (b̄_o), compute each button's marginal validity
         ``v_partner[k] = sum_{s: k in VALID_PAIRS[s]} q_norm[s]`` in [0, 1] and the
         partner's focal button distribution ``btn_share = softmax(β * v_partner)``.
         Estimating symmetric coordination win probability ``v_partner[k]^2 * btn_share[k]``
         against ``WAIT_REWARD`` yields a level-0 predicted partner action distribution
         ``pi_partner`` over ``[press A, press B, press C, press D, wait]``:
           * When the partner is unresolved (e.g. post-reset solo belief), ``pi_partner``
             concentrates on ``wait``.
           * When ``b̄_o`` concentrates on a single pair ``{B, C}`` with no tie broken,
             ``pi_partner`` splits evenly between ``B`` and ``C``.
           * When ``b̄_o`` tilts toward ``B`` (e.g. ``v_partner[B] > v_partner[C]``),
             ``pi_partner`` concentrates on ``B``.
      2. Under ``ego_belief`` (b_e), compute the expected payoff of each action against
         ``pi_partner`` (degree-1 homogeneous in ``b_e[:6]``, zero on ``DONE_STATE``).
    """
    beta = inverse_temperature

    def level0_partner_probs(partner_belief: jnp.ndarray) -> jnp.ndarray:
        q = partner_belief[:NUM_PAIR_STATES]
        active = q.sum()
        q_norm = q / jnp.where(active > 0, active, 1.0)
        v_partner = q_norm @ _PAIR_BUTTON_MASK  # [4] in [0, 1]
        btn_share = jax.nn.softmax(beta * v_partner)  # [4]
        p_win = (v_partner**2) * btn_share  # [4]
        q0_press = p_win * CORRECT_PRESS_REWARD + (1.0 - p_win) * WRONG_PRESS_REWARD
        q0 = jnp.append(q0_press, jnp.asarray(WAIT_REWARD, dtype=q0_press.dtype))
        return jax.nn.softmax(beta * q0 * jnp.where(active > 0, 1.0, 0.0))

    def q_function(ego_belief: jnp.ndarray, partner_belief: jnp.ndarray) -> jnp.ndarray:
        p = ego_belief[:NUM_PAIR_STATES]
        active = p.sum()
        v_ego = p @ _PAIR_BUTTON_MASK  # [4]
        pi_partner = level0_partner_probs(partner_belief)  # [5]

        win_mass = v_ego * pi_partner[:NUM_ITEMS]
        q_press = win_mass * CORRECT_PRESS_REWARD + (active - win_mass) * WRONG_PRESS_REWARD
        q_wait = active * (pi_partner[WAIT_ACTION] * WAIT_REWARD + (1.0 - pi_partner[WAIT_ACTION]) * WRONG_PRESS_REWARD)
        return jnp.append(q_press, q_wait) + _nan_tripwire(ego_belief, partner_belief)

    return q_function


def coordinated_guessing_game_spec(inverse_temperature: float = 10.0) -> GameSpec:
    """GameSpec for the 4-symbol, 5-action coordinated guessing game."""
    nonterminal = jnp.ones(NUM_STATES, dtype=jnp.float32).at[DONE_STATE].set(0.0)
    nonterminal = nonterminal / nonterminal.sum()

    params = GameParams(
        transition=build_transition_tensor(),
        observation=build_observation_tensor(),
        reward=build_reward_tensor(),
        num_actions=jnp.array(NUM_ACTIONS),
        num_states=jnp.array(NUM_STATES),
        initial_state_distribution=nonterminal,
        terminal_mask=jnp.zeros(NUM_STATES, dtype=jnp.float32).at[DONE_STATE].set(1.0),
    )
    q_fn = coordinated_q_function(inverse_temperature=inverse_temperature)
    return GameSpec(params=params, q_functions=(q_fn, q_fn), inverse_temperature=inverse_temperature)


if __name__ == "__main__":
    from games.spec import boltzmann_policy

    spec = coordinated_guessing_game_spec()
    params = spec.params
    q_fn = spec.q_functions[0]
    labels = ["{A,B}", "{A,C}", "{A,D}", "{B,C}", "{B,D}", "{C,D}", "done"]

    print(f"States ({NUM_STATES}): {labels}")
    print(f"transition shape:  {params.transition.shape}")
    print(f"observation shape: {params.observation.shape}")
    print(f"reward shape:      {params.reward.shape}")

    solo_ego = jnp.array([0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3, 0.0])  # saw A
    solo_partner = jnp.array([2 / 9, 2 / 9, 2 / 9, 1 / 9, 1 / 9, 1 / 9, 0.0])
    both_bc = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # both know {B, C}, tie unbroken
    tilt_b = jnp.array([0.2, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0])  # partner belief favors B over C

    for tag, be, bo in [
        ("solo after seeing A", solo_ego, solo_partner),
        ("both know {B,C} (unbroken tie)", both_bc, both_bc),
        ("know {B,C} + partner tilts B", both_bc, tilt_b),
    ]:
        qv = q_fn(be, bo)
        pi = boltzmann_policy(qv, spec.inverse_temperature)
        print(f"\n[{tag}]")
        print("  Q [A, B, C, D, wait] :", np.round(np.asarray(qv), 3))
        print("  π [A, B, C, D, wait] :", np.round(np.asarray(pi), 3))
