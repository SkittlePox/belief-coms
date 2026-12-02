"""Tests for the population TrainState and PPO helpers (agents/rl/ppo_update.py).

Verifies both the default single-module ``(pi, value)`` path and the generalized
``eval_fn`` path (composite pytree actions, multi-module parameter trees such as
``L0PragmaticListener``, and masked auxiliary losses).

Run with::

    uv run pytest tests/test_ppo_update.py
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.rl.optimizer import OptimizerConfig
from agents.rl.ppo_update import PPOConfig, PolicyEval, batched_train_states, init_population, update_population
from agents.s0_primary.l0_belief_proposals import L0BeliefProposalConfig
from agents.s0_primary.l0_pragmatic_listener import L0PragmaticListener, joint_log_prob
from agents.s0_primary.s0_utterance_agents import S0UtteranceAgentConfig

NUM_STEPS = 4
NUM_AGENTS = 3
BELIEF_DIM = 4
UTTERANCE_DIM = 6
NUM_PROPOSALS = 3


def _belief_triple(key, shape):
    return tuple(jax.random.dirichlet(k, jnp.ones(BELIEF_DIM), shape=shape) for k in jax.random.split(key, 3))


def test_default_eval_fn_initial_ratio_and_off_mask_nan_isolation():
    """On a single full-batch pass, stored log-probs match recomputed ones (approx_kl == 0,
    clip_frac == 0), off-mask NaNs do not poison gradients, and an agent with an empty
    decision mask leaves its params untouched."""
    init_key, data_key, act_key, update_key = jax.random.split(jax.random.key(0), 4)
    net = S0UtteranceAgentConfig(trunk_dims=(16,)).build(utterance_action_dim=UTTERANCE_DIM)
    tx = OptimizerConfig(learning_rate=1e-2).build()
    dummy = jnp.full((1, BELIEF_DIM), 1.0 / BELIEF_DIM)
    train_states = batched_train_states(net, tx, init_key, NUM_AGENTS, dummy)

    ego_belief = jax.random.dirichlet(data_key, jnp.ones(BELIEF_DIM), shape=(NUM_STEPS, NUM_AGENTS))
    inputs = (ego_belief,)

    def step_sample(agent_params, b0, k):
        pi, v = net.apply(agent_params, b0)
        a, lp = pi.sample_and_log_prob(seed=k)
        return a, lp, v

    actions, old_lp, old_v = jax.vmap(
        step_sample, in_axes=(0, 1, 0), out_axes=1
    )(train_states.params, *inputs, jax.random.split(act_key, NUM_AGENTS))

    # Agent 0 decides on steps 0, 2; agent 1 on all steps; agent 2 never decides.
    decision_mask = jnp.array(
        [[True, True, False], [False, True, False], [True, True, False], [False, True, False]]
    )
    advantages = jnp.array([[1.0, -0.5, 0.0], [0.0, 0.2, 0.0], [-1.0, 0.8, 0.0], [0.0, -0.5, 0.0]])
    targets = old_v + advantages

    # Inject NaNs on off-mask entries: must never leak into gradients or metrics.
    nan_inputs = tuple(x.at[1, 0].set(jnp.nan).at[:, 2].set(jnp.nan) for x in inputs)
    nan_actions = actions.at[1, 0].set(jnp.nan)
    nan_targets = targets.at[1, 0].set(jnp.nan).at[:, 2].set(jnp.nan)

    cfg = PPOConfig(update_epochs=1, num_minibatches=1)
    updated, metrics = jax.jit(update_population, static_argnames=("config",))(
        update_key, train_states, nan_inputs, nan_actions, old_lp, old_v, advantages, nan_targets, decision_mask, cfg
    )

    for name, val in metrics.items():
        assert np.isfinite(val), name
    np.testing.assert_allclose(metrics["approx_kl"], 0.0, atol=1e-6)
    np.testing.assert_allclose(metrics["clip_frac"], 0.0, atol=1e-6)
    np.testing.assert_allclose(metrics["aux_loss"], 0.0, atol=1e-7)

    # Agent 0 and 1 moved; agent 2 (empty mask) received zero gradient, so params stayed identical.
    leaves_before = jax.tree.leaves(train_states.params)
    leaves_after = jax.tree.leaves(updated.params)
    assert any(not np.allclose(a[0], b[0]) for a, b in zip(leaves_before, leaves_after))
    assert any(not np.allclose(a[1], b[1]) for a, b in zip(leaves_before, leaves_after))
    for a, b in zip(leaves_before, leaves_after):
        np.testing.assert_array_equal(a[2], b[2])


def test_custom_eval_fn_supports_l0_composite_actions_and_multi_network_params():
    """L0PragmaticListener owns two networks' weights per agent and emits a composite
    ``(speaker_beliefs [float32], choice [int32])`` action pytree. ``init_population`` +
    ``update_population(..., eval_fn=...)`` updates both parameter trees cleanly."""
    speaker_net = S0UtteranceAgentConfig(trunk_dims=(16,)).build(utterance_action_dim=UTTERANCE_DIM)
    proposal_net = L0BeliefProposalConfig(num_proposals=NUM_PROPOSALS, trunk_dims=(16,)).build()
    listener = L0PragmaticListener(speaker=speaker_net, proposals=proposal_net)
    dummy_b = jnp.full((BELIEF_DIM,), 1.0 / BELIEF_DIM)

    def init_both(key):
        sk, pk = jax.random.split(key)
        return {
            "speaker": speaker_net.init(sk, dummy_b),
            "proposals": proposal_net.init(pk, dummy_b, dummy_b, dummy_b),
        }

    init_key, data_key, sample_key, update_key = jax.random.split(jax.random.key(1), 4)
    tx = OptimizerConfig(learning_rate=1e-2).build()
    train_states = init_population(init_both, tx, init_key, NUM_AGENTS)

    b_key, u_key = jax.random.split(data_key)
    ego_b, other_b, second_b = _belief_triple(b_key, (NUM_STEPS, NUM_AGENTS))
    utterances = jax.random.uniform(u_key, (NUM_STEPS, NUM_AGENTS, UTTERANCE_DIM))

    def rollout_agent(agent_params, eb, ob, sb, utt, k):
        pk, ck = jax.random.split(k)
        proposals, posterior, proposal_pi, value = listener(
            agent_params["speaker"], agent_params["proposals"], eb, ob, sb, utt, pk
        )
        choice = posterior.sample(seed=ck)
        lp = joint_log_prob(proposal_pi, proposals, posterior, choice)
        return proposals, choice, lp, value

    proposals, choice, old_lp, old_v = jax.vmap(
        rollout_agent, in_axes=(0, 1, 1, 1, 1, 0), out_axes=1
    )(train_states.params, ego_b, other_b, second_b, utterances, jax.random.split(sample_key, NUM_AGENTS))
    assert choice.dtype == jnp.int32

    decision_mask = jnp.array([[False, True, True], [True, True, False], [False, True, True], [True, True, False]])
    advantages = jax.random.normal(jax.random.key(2), (NUM_STEPS, NUM_AGENTS)) * decision_mask
    targets = old_v + advantages
    # Off-mask NaN utterance (e.g. speaker row on belief stage) must not break recompute or int32 choice.
    utterances_with_offmask_nan = utterances.at[0, 0].set(jnp.nan)

    def l0_eval_fn(params, net_inputs, actions):
        eb, ob, sb, utt = net_inputs
        stored_proposals, stored_choice = actions
        posterior, proposal_pi, values = listener.evaluate(
            params["speaker"], params["proposals"], eb, ob, sb, utt, stored_proposals
        )
        log_probs = joint_log_prob(proposal_pi, stored_proposals, posterior, stored_choice)
        entropy = proposal_pi.entropy().sum(axis=-1) + posterior.entropy()
        return PolicyEval(log_probs=log_probs, values=values, entropy=entropy)

    cfg = PPOConfig(update_epochs=2, num_minibatches=2)
    updated, metrics = jax.jit(lambda ts: update_population(
        update_key,
        ts,
        (ego_b, other_b, second_b, utterances_with_offmask_nan),
        (proposals, choice),
        old_lp,
        old_v,
        advantages,
        targets,
        decision_mask,
        cfg,
        eval_fn=l0_eval_fn,
    ))(train_states)

    for name, val in metrics.items():
        assert np.isfinite(val), name
    # Both the speaker model and the proposal network received finite, non-zero parameter updates.
    for sub in ("speaker", "proposals"):
        before = jax.tree.leaves(train_states.params[sub])
        after = jax.tree.leaves(updated.params[sub])
        assert all(np.isfinite(x).all() for x in after)
        assert any(not np.allclose(a, b) for a, b in zip(before, after))


def test_aux_loss_trains_active_agents_and_respects_empty_mask():
    """A custom ``aux_loss`` moves params on active steps even when advantages/value/entropy
    terms are zero, and contributes zero gradient when an agent's decision mask is empty."""
    tx = OptimizerConfig(learning_rate=5e-2).build()
    # One scalar parameter w per agent, initialized to [1.0, 2.0].
    train_states = init_population(lambda k: {"w": jnp.array(1.0)}, tx, jax.random.key(3), num_agents=2)
    train_states = train_states.replace(params={"w": jnp.array([1.0, 2.0])})

    zeros = jnp.zeros((NUM_STEPS, 2))
    # Agent 0 active on half the steps; agent 1 never active.
    decision_mask = jnp.array([[True, False], [False, False], [True, False], [False, False]])

    def aux_only_eval(params, net_inputs, actions):
        step_ones = net_inputs
        return PolicyEval(
            log_probs=jnp.zeros_like(step_ones),
            values=jnp.zeros_like(step_ones),
            entropy=jnp.zeros_like(step_ones),
            aux_loss=0.5 * (params["w"] ** 2) * step_ones,
        )

    cfg = PPOConfig(vf_coef=0.0, ent_coef=0.0, update_epochs=1, num_minibatches=1)
    updated, metrics = update_population(
        jax.random.key(4), train_states, jnp.ones((NUM_STEPS, 2)), zeros, zeros, zeros, zeros, zeros, decision_mask, cfg, eval_fn=aux_only_eval
    )

    # Agent 0 had aux_loss = 0.5 * 1^2 = 0.5 on active steps; agent 1 had empty mask -> 0.0; mean = 0.25.
    np.testing.assert_allclose(metrics["aux_loss"], 0.25, atol=1e-6)
    assert float(updated.params["w"][0]) < 1.0, "active agent moved toward 0 under 0.5 * w^2"
    assert float(updated.params["w"][1]) == 2.0, "inactive agent did not move"


def test_active_nan_is_not_masked_out_by_sanitizer():
    """``_sanitize_inactive`` only scrubs off-mask steps; a real NaN on an active decision
    step must propagate as NaN rather than being silently turned into 0.0."""
    tx = OptimizerConfig(learning_rate=1e-2).build()
    net = S0UtteranceAgentConfig(trunk_dims=(8,)).build(utterance_action_dim=UTTERANCE_DIM)
    dummy = jnp.full((1, BELIEF_DIM), 1.0 / BELIEF_DIM)
    ts = batched_train_states(net, tx, jax.random.key(5), 1, dummy)

    bad_inputs = (jnp.full((2, 1, BELIEF_DIM), 0.25).at[0, 0, 0].set(jnp.nan),)
    actions = jnp.zeros((2, 1, UTTERANCE_DIM))
    z = jnp.zeros((2, 1))
    decision_mask = jnp.array([[True], [False]])

    _, metrics = update_population(
        jax.random.key(6), ts, bad_inputs, actions, z, z, z, z, decision_mask, PPOConfig(update_epochs=1, num_minibatches=1)
    )
    assert np.isnan(metrics["total_loss"]), "active-step NaN must surface, never be hidden"


def test_missing_apply_fn_and_eval_fn_raises():
    tx = OptimizerConfig().build()
    ts = init_population(lambda k: {"w": jnp.array(0.0)}, tx, jax.random.key(0), num_agents=1)
    z = jnp.zeros((2, 1))
    with pytest.raises(ValueError, match="eval_fn is required"):
        update_population(jax.random.key(1), ts, z, z, z, z, z, z, jnp.ones((2, 1), dtype=bool), PPOConfig(num_minibatches=1))
