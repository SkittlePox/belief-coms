"""Bayesian belief updates for a dyadic DecPOMDP, as pure functions of its ``GameParams``.

Every function takes a single game's ``GameParams`` as its first argument. They read only
array shapes and contents -- never ``int(game_params.num_states)`` -- so ``game_params``
may itself be traced, e.g. one game type gathered out of the stacked params with a traced
index. Cardinalities come from the (possibly padded) tensor shapes; padded states and
actions carry zero probability, so they drop out of every sum.

Beliefs and action predictions go in and come out as raw 1D probability vectors
(``[S]`` over states, ``[A]`` over actions). The updates never call a policy themselves:
every unobserved action is passed in as a ``[A]`` probability vector, and the caller
decides where it comes from (in the signification env, Boltzmann policies over Q
functions).

The ego frame
-------------
The dynamics tensors are indexed by role position, (role 0, role 1). Every update is
written from one agent's point of view -- "my action, partner's action, my observation,
partner's observation" -- so ``ego_frame`` swaps the agent axes once when ``ego_role == 1``:

    T[s, a_ego, a_partner, s']                      from game_params.transition  [S, A, A, S]
    O[s', a_ego, a_partner, o_ego, o_partner]       from game_params.observation [S, A, A, O, O]

``ego_role`` is always the ego's role (0 or 1) and may be traced.

Levels of belief
----------------
The ego tracks three state distributions, each updated from the previous step's values:

    b_e   ego_belief          own belief over states                      update_ego_belief
    b̄_o   partner_belief      mean estimate of the partner's belief       update_partner_belief
    b̿_e   second_order_belief mean estimate of the partner's estimate     update_second_order_belief
                              of the ego's belief

Where the action distributions come from
----------------------------------------
Policies are Boltzmann over Q functions of TWO beliefs: an agent acts on
π(· | b_own, b_partner_est). Predicting an unseen action therefore reaches one level
higher than the acting agent's own belief:

    argument                      whose action, predicted by          policy inputs
    predicted_partner_action      the partner's, by us                π_o(b̄_o, b̿_e)
    partner_predicted_ego_action  ours, by the partner                π_e(b̿_e, b⃛_o)
    second_order_partner_action   the partner's, as they think        π_o(b⃛_o, b⁗_e)
      (second-order update only)  we predict it

Only b_e, b̄_o and b̿_e are tracked; the signification env supplies stand-in predictions
for the untracked slots (never substituting a lower belief level).

Impossible observations
-----------------------
There are no fallbacks. If an observation has zero likelihood under the belief, the
final normalization divides 0/0 and returns NaN -- a deliberate tripwire for upstream bugs.
"""

import jax
import jax.numpy as jnp


def ego_frame(game_params, ego_role):
    """Reframe transition and observation tensors into ego-centric axis order.

    Returns ``(T, O)`` with ``T[s, a_ego, a_partner, s']`` and
    ``O[s', a_ego, a_partner, o_ego, o_partner]``. ``ego_role`` may be traced.
    """
    T, O = game_params.transition, game_params.observation
    is_role_0 = ego_role == 0
    T = jnp.where(is_role_0, T, T.swapaxes(1, 2))
    O = jnp.where(is_role_0, O, O.swapaxes(1, 2).swapaxes(3, 4))
    return T, O


def update_ego_belief_given_joint_action(game_params, ego_belief, ego_observation, joint_action, ego_role):
    """Bayesian belief update when the full joint action ``(role_0_action, role_1_action)`` is known.

        b'(s') ∝ O_ego(o | s', a) · ∑_s T(s' | s, a) b(s)

    Primarily for verification/demos; in the signification env the partner's action is unobserved.
    """
    T, O = ego_frame(game_params, ego_role)
    role_0_action, role_1_action = joint_action
    ego_action = jnp.where(ego_role == 0, role_0_action, role_1_action)
    partner_action = jnp.where(ego_role == 0, role_1_action, role_0_action)

    predicted = ego_belief @ T[:, ego_action, partner_action]  # [S']
    likelihood = O[:, ego_action, partner_action, ego_observation, :].sum(-1)  # [S']
    unnormalized = predicted * likelihood
    return unnormalized / unnormalized.sum()


def update_ego_belief(
    game_params,
    *,
    ego_belief,
    ego_observation,
    ego_action,
    predicted_partner_action,
    ego_role,
):
    """Bayesian belief update marginalizing the unobserved partner action:

        b'(s') ∝ ∑_{a_partner} π(a_partner) · O_ego(o | s', a) · ∑_s T(s' | s, a) b(s)

    with ``a = (ego_action, a_partner)`` and ``π = predicted_partner_action`` (``[A]`` probs).
    """
    T, O = ego_frame(game_params, ego_role)
    predicted = jnp.einsum("s,sxt->xt", ego_belief, T[:, ego_action])  # [A_partner, S']
    likelihood = O[:, ego_action, :, ego_observation, :].sum(-1).T  # [A_partner, S']
    unnormalized = predicted_partner_action @ (predicted * likelihood)
    return unnormalized / unnormalized.sum()


def initial_belief(game_params, ego_observation, ego_role, reset_action=0):
    """The ego's own belief at t=0 from a reset observation (no preceding transition):

        b_0(s) ∝ P_0(s) · O_ego(o_0 | s, reset_action)
    """
    _, O = ego_frame(game_params, ego_role)
    prior = game_params.initial_state_distribution
    likelihood = O[:, reset_action, reset_action, ego_observation, :].sum(-1)  # [S]
    unnormalized = prior * likelihood
    return unnormalized / unnormalized.sum()


def initial_partner_belief(game_params, ego_observation, ego_role, reset_action=0):
    """The ego's mean estimate b̄_o of the partner's belief at t=0 from a reset observation:

        b̄_0(s)      = ∑_{o_partner} w(o_partner) · b_{o_partner}(s)
        w(o_partner) ∝ ∑_s P_0(s) · O(o_ego, o_partner | s, reset_action)
        b_{o_partner}(s) ∝ P_0(s) · O_partner(o_partner | s, reset_action)
    """
    _, O = ego_frame(game_params, ego_role)
    prior = game_params.initial_state_distribution
    O_reset = O[:, reset_action, reset_action]  # [S, O_ego, O_partner]

    weights = prior @ O_reset[:, ego_observation, :]  # [O_partner]
    posteriors = (prior[:, None] * O_reset.sum(1)).T  # [O_partner, S]
    posteriors = posteriors / posteriors.sum(1, keepdims=True)  # NaN for an o_partner they could never see
    posteriors = jnp.where(weights[:, None] > 0, posteriors, 0.0)

    unnormalized = weights @ posteriors
    return unnormalized / unnormalized.sum()


def update_partner_belief(
    game_params,
    *,
    ego_belief,
    partner_belief,
    ego_observation,
    ego_action,
    predicted_partner_action,
    ego_role,
    partner_predicted_ego_action,
):
    """Update the ego's *mean* estimate b̄_o of the partner's belief.

    Marginalizes over the unobserved ``(a_partner, o_partner)``:
      1-3. Weight each ``(a_partner, o_partner)`` by how well it explains our ``(ego_action, ego_observation)``
           under our own ``ego_belief`` and ``predicted_partner_action``.
      4.   Compute the posterior the partner would form for ``(a_partner, o_partner)`` from ``partner_belief``,
           marginalizing over our unseen action via ``partner_predicted_ego_action``.
      5.   Average the partner posteriors under the hypothesis weights.

    Neither ``ego_observation`` nor ``ego_action`` leaks into step 4 (the partner observed neither).
    """
    T, O = ego_frame(game_params, ego_role)

    # 1-3. OUR side, under our actual action: weight each (a_partner, o_partner).
    weights = _branch_weights(T, O, ego_belief, ego_observation, ego_action, predicted_partner_action)  # [X, O_partner]

    # 4. PARTNER'S side, marginalizing our unseen action h.
    predicted_partner = jnp.einsum("s,shxt->hxt", partner_belief, T)  # [H, X, S']
    partner_obs_marginal = O.sum(3)  # [S', H, X, O_partner]
    posteriors = jnp.einsum("h,hxt,thxj->xjt", partner_predicted_ego_action, predicted_partner, partner_obs_marginal)  # [X, O_partner, S']
    posteriors = posteriors / posteriors.sum(-1, keepdims=True)
    # Zero only zero-weight branches so 0 * NaN doesn't poison a valid mixture; a positive-weight
    # branch that is impossible from the partner's seat means contradictory estimates and stays NaN.
    posteriors = jnp.where(weights[..., None] > 0, posteriors, 0.0)

    # 5. Average over everything we cannot see.
    unnormalized = jnp.einsum("xj,xjt->t", weights, posteriors)
    return unnormalized / unnormalized.sum()


def _branch_weights(T, O, ego_belief, ego_observation, ego_action, predicted_partner_action):
    """Unnormalized likelihood weights ``[A_partner, O_partner]`` for each ``(a_partner, o_partner)``
    given our ``ego_belief``, ``ego_action``, and ``ego_observation``."""
    predicted_ego = jnp.einsum("s,sxt->xt", ego_belief, T[:, ego_action])  # [X, S']
    obs_weights = jnp.einsum("xt,txj->xj", predicted_ego, O[:, ego_action, :, ego_observation, :])  # [X, O_partner]
    return predicted_partner_action[:, None] * obs_weights


def initial_second_order_belief(game_params, ego_observation, ego_role, reset_action=0):
    """The ego's second-order mean estimate b̿_e at t=0 from a reset observation."""
    _, O = ego_frame(game_params, ego_role)
    prior = game_params.initial_state_distribution
    weights = prior @ O[:, reset_action, reset_action, ego_observation, :]  # [O_partner]

    def their_estimate_of_us(partner_observation):
        return initial_partner_belief(game_params, partner_observation, 1 - ego_role, reset_action)

    branches = jax.vmap(their_estimate_of_us)(jnp.arange(weights.shape[0]))  # [O_partner, S]
    branches = jnp.where(weights[:, None] > 0, branches, 0.0)

    unnormalized = weights @ branches
    return unnormalized / unnormalized.sum()


def update_second_order_belief(
    game_params,
    *,
    ego_belief,
    partner_belief,
    second_order_belief,
    ego_observation,
    ego_action,
    predicted_partner_action,
    ego_role,
    partner_predicted_ego_action,
    second_order_partner_action,
):
    """Update b̿_e, the ego's *mean* estimate of the partner's estimate of the ego's belief.

    Weights every ``(a_partner, o_partner)`` hypothesis from our side (steps 1-3) and
    averages ``update_partner_belief`` run from the partner's seat under each hypothesis.
    """
    T, O = ego_frame(game_params, ego_role)
    weights = _branch_weights(T, O, ego_belief, ego_observation, ego_action, predicted_partner_action)  # [X, O_partner]
    num_partner_actions, num_partner_observations = weights.shape

    def their_estimate_of_us(partner_action, partner_observation):
        return update_partner_belief(
            game_params,
            ego_belief=partner_belief,
            partner_belief=second_order_belief,
            ego_observation=partner_observation,
            ego_action=partner_action,
            predicted_partner_action=partner_predicted_ego_action,
            ego_role=1 - ego_role,
            partner_predicted_ego_action=second_order_partner_action,
        )

    over_observations = jax.vmap(their_estimate_of_us, in_axes=(None, 0))
    over_both = jax.vmap(over_observations, in_axes=(0, None))
    branches = over_both(jnp.arange(num_partner_actions), jnp.arange(num_partner_observations))  # [X, O_partner, S]
    branches = jnp.where(weights[..., None] > 0, branches, 0.0)

    unnormalized = jnp.einsum("xj,xjt->t", weights, branches)
    return unnormalized / unnormalized.sum()
