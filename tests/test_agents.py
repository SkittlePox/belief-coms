"""Tests for the s0_primary networks (agents/s0_primary/) and the single-module population
executor (agents/rl/ppo_update.py).

Run with::

    uv run pytest tests/test_agents.py
"""

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.rl.ppo_update import execute_agents
from agents.s0_primary.l0_belief_proposals import L0BeliefProposalConfig
from agents.s0_primary.l0_pragmatic_listener import L0PragmaticListener, joint_log_prob
from agents.s0_primary.s0_utterance_agents import S0UtteranceAgentConfig

BELIEF_DIM = 5
UTTERANCE_ACTION_DIM = 12
NUM_AGENTS = 3
NUM_PROPOSALS = 4


def _beliefs(key, batch_shape):
    """Three belief levels (b_e, b̄_o, b̿_e) with the given leading batch axes."""
    return tuple(jax.random.dirichlet(k, jnp.ones(BELIEF_DIM), shape=batch_shape) for k in jax.random.split(key, 3))


def _s0_utterance_agent(key, batch_shape):
    agent = S0UtteranceAgentConfig(trunk_dims=(16,)).build(utterance_action_dim=UTTERANCE_ACTION_DIM)
    return agent, _beliefs(key, batch_shape)[:1], UTTERANCE_ACTION_DIM  # b_e only


@pytest.mark.parametrize("batch_shape", [(), (4,)], ids=["unbatched", "batched"])
def test_s0_output_shapes(batch_shape):
    """S0UtteranceAgent accepts any leading batch axes, including none (what execute_agents passes)."""
    init_key, input_key, sample_key = jax.random.split(jax.random.key(0), 3)
    agent, inputs, action_dim = _s0_utterance_agent(input_key, batch_shape)
    params = agent.init(init_key, *inputs)
    pi, value = agent.apply(params, *inputs)
    action, log_prob = pi.sample_and_log_prob(seed=sample_key)

    assert action.shape == (*batch_shape, action_dim)
    assert log_prob.shape == batch_shape
    assert value.shape == batch_shape


def test_execute_agents_runs_each_agent_on_its_own_row():
    """Each agent's executor output matches running that agent's params on its row alone."""
    init_key, input_key, rng = jax.random.split(jax.random.key(3), 3)
    agent, inputs, action_dim = _s0_utterance_agent(input_key, (NUM_AGENTS,))
    row0 = [x[0] for x in inputs]
    params = jax.vmap(lambda k: agent.init(k, *row0))(jax.random.split(init_key, NUM_AGENTS))

    train_states = types.SimpleNamespace(apply_fn=agent.apply, params=params)
    actions, log_probs, values = execute_agents(rng, train_states, *inputs)

    assert actions.shape == (NUM_AGENTS, action_dim)
    assert log_probs.shape == values.shape == (NUM_AGENTS,)
    for i in range(NUM_AGENTS):
        pi, value = agent.apply(jax.tree.map(lambda x: x[i], params), *(x[i] for x in inputs))
        np.testing.assert_allclose(values[i], value, rtol=1e-5, atol=1e-7)  # atol: values can sit near zero
        np.testing.assert_allclose(log_probs[i], pi.log_prob(actions[i]), rtol=1e-4)


# --- L0 belief proposal network ------------------------------------------------------------


def _l0_proposal_network():
    return L0BeliefProposalConfig(num_proposals=NUM_PROPOSALS, trunk_dims=(16,)).build()


@pytest.mark.parametrize("batch_shape", [(), (4,)], ids=["unbatched", "batched"])
def test_l0_proposals_are_k_beliefs_with_prior_logits(batch_shape):
    init_key, input_key, sample_key = jax.random.split(jax.random.key(7), 3)
    beliefs = _beliefs(input_key, batch_shape)
    network = _l0_proposal_network()
    pi, prior_logits, value = network.apply(network.init(init_key, *beliefs), *beliefs)
    proposals = pi.sample(seed=sample_key)

    assert proposals.shape == (*batch_shape, NUM_PROPOSALS, BELIEF_DIM)
    assert prior_logits.shape == (*batch_shape, NUM_PROPOSALS)
    assert value.shape == batch_shape
    np.testing.assert_allclose(proposals.sum(-1), 1.0, atol=1e-5)


def test_l0_proposals_are_distinct():
    """Each of the K Dirichlets has its own logits, so their concentrations differ."""
    init_key, input_key = jax.random.split(jax.random.key(8))
    beliefs = _beliefs(input_key, ())
    network = _l0_proposal_network()
    concentration = network.apply(network.init(init_key, *beliefs), *beliefs)[0].concentration  # [K, S]
    assert not np.allclose(concentration[0], concentration[1:])


# --- L0 pragmatic listener -----------------------------------------------------------------


def _l0_setup(batch_shape, key):
    """An L0 listener with initialized weights, the listener's belief levels and an utterance."""
    speaker = S0UtteranceAgentConfig(trunk_dims=(16,)).build(utterance_action_dim=UTTERANCE_ACTION_DIM)
    proposals = _l0_proposal_network()
    speaker_key, proposal_key, belief_key, utterance_key = jax.random.split(key, 4)
    beliefs = _beliefs(belief_key, batch_shape)
    speaker_params = speaker.init(speaker_key, beliefs[0])
    proposal_params = proposals.init(proposal_key, *beliefs)
    utterance = jax.random.uniform(utterance_key, (*batch_shape, UTTERANCE_ACTION_DIM))
    return L0PragmaticListener(speaker=speaker, proposals=proposals), speaker_params, proposal_params, beliefs, utterance


@pytest.mark.parametrize("batch_shape", [(), (4,)], ids=["unbatched", "batched"])
def test_l0_is_a_distribution_over_the_k_proposals(batch_shape):
    listener, speaker_params, proposal_params, beliefs, utterance = _l0_setup(batch_shape, jax.random.key(9))
    speaker_beliefs, posterior, proposal_pi, value = listener(speaker_params, proposal_params, *beliefs, utterance, jax.random.key(10))

    assert speaker_beliefs.shape == (*batch_shape, NUM_PROPOSALS, BELIEF_DIM)
    assert posterior.probs.shape == (*batch_shape, NUM_PROPOSALS)
    assert proposal_pi.batch_shape == (*batch_shape, NUM_PROPOSALS)
    assert value.shape == batch_shape
    np.testing.assert_allclose(posterior.probs.sum(-1), 1.0, atol=1e-5)


def test_l0_matches_the_equation():
    """L_0(j | u) = σ(u | b_j) w_j / Σ_j' σ(u | b_j') w_j', computed directly in float64."""
    listener, speaker_params, proposal_params, beliefs, utterance = _l0_setup((4,), jax.random.key(11))
    seed = jax.random.key(12)
    speaker_beliefs, posterior, _, _ = listener(speaker_params, proposal_params, *beliefs, utterance, seed)

    proposal_pi, prior_logits, _ = listener.proposals.apply(proposal_params, *beliefs)
    np.testing.assert_array_equal(speaker_beliefs, proposal_pi.sample(seed=seed))  # same b_S^(j)
    prior_logits = np.asarray(prior_logits, dtype=np.float64)
    weights = np.exp(prior_logits - prior_logits.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    speaker_pi, _ = listener.speaker.apply(speaker_params, speaker_beliefs)
    log_likelihood = np.asarray(speaker_pi.log_prob(utterance[:, None, :]), dtype=np.float64)
    likelihood = np.exp(log_likelihood - log_likelihood.max(-1, keepdims=True))  # common factor cancels
    expected = likelihood * weights / (likelihood * weights).sum(-1, keepdims=True)

    np.testing.assert_allclose(posterior.probs, expected, rtol=1e-4, atol=1e-6)


def test_l0_gradients_reach_both_networks():
    """log L_0(j | u) is differentiable in the speaker weights and the proposal weights,
    including the prior-logit head."""
    listener, speaker_params, proposal_params, beliefs, utterance = _l0_setup((), jax.random.key(13))
    seed = jax.random.key(14)

    def log_l0(speaker_params, proposal_params):
        _, posterior, _, _ = listener(speaker_params, proposal_params, *beliefs, utterance, seed)
        return posterior.logits[0]

    speaker_grads, proposal_grads = jax.grad(log_l0, argnums=(0, 1))(speaker_params, proposal_params)
    assert any(np.abs(g).sum() > 0 for g in jax.tree.leaves(speaker_grads))
    prior_head = proposal_grads["params"]["Dense_2"]  # Dense_0 trunk, Dense_1 Dirichlet head, Dense_2 prior head
    assert prior_head["kernel"].shape[-1] == NUM_PROPOSALS
    assert np.abs(prior_head["kernel"]).sum() > 0


def test_l0_evaluate_reproduces_call_on_the_same_proposals():
    """Re-running L0 on stored proposals (the PPO recompute) gives the same posterior,
    value and gradients as the sampling call."""
    listener, speaker_params, proposal_params, beliefs, utterance = _l0_setup((4,), jax.random.key(15))
    seed = jax.random.key(16)
    speaker_beliefs, sampled_posterior, _, sampled_value = listener(speaker_params, proposal_params, *beliefs, utterance, seed)
    stored_posterior, _, stored_value = listener.evaluate(speaker_params, proposal_params, *beliefs, utterance, speaker_beliefs)

    np.testing.assert_array_equal(stored_posterior.logits, sampled_posterior.logits)
    np.testing.assert_array_equal(stored_value, sampled_value)

    choice = jnp.zeros((4,), dtype=jnp.int32)

    def sampled_objective(p):
        beliefs_k, posterior, proposal_pi, _ = listener(speaker_params, p, *beliefs, utterance, seed)
        return joint_log_prob(proposal_pi, beliefs_k, posterior, choice).sum()

    def stored_objective(p):
        posterior, proposal_pi, _ = listener.evaluate(speaker_params, p, *beliefs, utterance, speaker_beliefs)
        return joint_log_prob(proposal_pi, speaker_beliefs, posterior, choice).sum()

    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7),
        jax.grad(sampled_objective)(proposal_params),
        jax.grad(stored_objective)(proposal_params),
    )


def test_l0_joint_log_prob():
    """Σ_k log Dir_k(b_k) + log L_0(j | u), and its gradient trains the Dirichlet heads and
    the prior head."""
    listener, speaker_params, proposal_params, beliefs, utterance = _l0_setup((4,), jax.random.key(17))
    speaker_beliefs, posterior, proposal_pi, _ = listener(speaker_params, proposal_params, *beliefs, utterance, jax.random.key(18))
    choice = posterior.sample(seed=jax.random.key(19))

    log_prob = joint_log_prob(proposal_pi, speaker_beliefs, posterior, choice)
    expected = proposal_pi.log_prob(speaker_beliefs).sum(-1) + posterior.log_prob(choice)
    np.testing.assert_allclose(log_prob, expected, rtol=1e-6)
    assert log_prob.shape == (4,)

    def objective(p):
        posterior, proposal_pi, _ = listener.evaluate(speaker_params, p, *beliefs, utterance, speaker_beliefs)
        return joint_log_prob(proposal_pi, speaker_beliefs, posterior, choice).sum()

    grads = jax.grad(objective)(proposal_params)["params"]
    assert np.abs(grads["Dense_1"]["kernel"]).sum() > 0  # Dirichlet head
    assert np.abs(grads["Dense_2"]["kernel"]).sum() > 0  # prior head
