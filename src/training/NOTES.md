# Training notes (revised 2026-12-01)

Open questions about the training code, to look at more closely.

## Truncation: rollouts train only on completed episodes

A rollout usually ends partway through an episode. Instead of bootstrapping the
decisions in that cut-off episode, we drop them. `in_completed_episode` in
`advantages.py` keeps only the steps up to and including the rollout's last episode
boundary. The e2e model ANDs this into its decision masks (`decision_masks` in
`agents/e2e/e2e_communication_model.py`), so GAE, PPO and the advantage metrics all skip
the cut-off episode. Every kept decision's return is fully observed, so GAE needs no
bootstrap value and is exact for every agent, whichever stage the rollout ends on.

Steps at the start of a rollout belong to an episode begun in the previous rollout. That
episode ends inside this rollout, so their returns are complete and they are kept.

This replaced `FinalStep`, the untaken step after a rollout that used to be passed to
`update` for bootstrapping. It only bootstrapped the population that acts on that step;
the other population got 0.

### Cost 1: the cut-off steps are never trained on

The next rollout picks the episode up after them, so they are lost. That is half an
episode per rollout on average, and up to one episode less a step.

With the defaults (10 acts per episode, `rollout_length=128`):
- `a_to_b`: 20 steps per episode, about 10 of 128 steps lost on average.
- `a_to_b_thrice`: 60 steps per episode, about 30 lost on average, up to 59.

A longer rollout, relative to the episode length in steps, makes this smaller.

### Cost 2: a rollout with no episode boundary trains on nothing, silently

If `rollout_length` is shorter than an episode in steps, a rollout can contain no
boundary. Every decision mask is then empty, and nothing raises. The masked means in
`_ppo_loss` (`ppo_update.py`) and `_masked_mean` (e2e model) guard against an empty mask
with `max(count, 1)`. The update therefore does nothing and reports zero losses and
metrics, not NaN.

Episode length in steps is not static (blocks can have different `total_num_rounds`), so
this can't be checked once from the config.

Options, not decided:
- Let an empty mask produce NaN, as a tripwire.
- Log the fraction of decisions trained on (e.g. `trained_fraction`) as a metric.
