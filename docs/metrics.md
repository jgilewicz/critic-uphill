# Online metrics (wandb)

Every run logs `config.protocol = 5` against `env_steps` (`wandb.define_metric("*", step_metric="env_steps")`). Metrics draw from their own RNG (`schedule.metric_key`) and use no budget steps. The final evaluation is stored in the run summary as `perf/eval_final`. Code: `src/metrics/`.

## Budget (every iteration)

- `budget/steps_total`, `budget/steps_rl`, `budget/steps_pop`: cumulative steps.
- `budget/real_frac`: share of population members scored by a real episode (`1` for `full`, `0` for `td3`, `0` during warmup).
- `budget/generation`, `budget/rl_updates` (EvoRainbow only, `budget/generation` counts from 1 with warmup).

## Performance (every `eval.interval=5000` steps, `eval.episodes=10`)

- `perf/eval_rl`, `perf/eval_rl_std`: deterministic RL actor return.
- `perf/train_return`: mean training episode return since the last eval.
- `perf/eval_champion`, `perf/champion_beats_actor` (EvoRainbow): best head of the last generation versus the RL actor.
- `perf/eval_final` in the run summary.

## Critic and actor

- `critic/td_loss`, `critic/q_mean`, `actor/loss`: means over each update call.
- `critic/overestimation`: `Q1(s0, pi(s0))` minus the discounted eval return.
- XQC logs `xqc/*` training statistics and `xqc/reward_scale` instead.

## Surrogate quality (EvoRainbow, per evaluated generation)

- `pop/dist_to_actor`, `pop/diversity`, `pop/actor_rank`: population geometry around the RL actor.
- `surr/rank_corr`, `surr/top1_regret`, `surr/elite_overlap`, `surr/dist_corr`: surrogate versus real return on the members with a real episode (needs at least 3).
  - In `full` mode a metrics-only `Q1` surrogate scores every member, so these are logged every generation.
  - `dist_corr` is the Spearman of the surrogate versus `-dist_to_actor`.
- `surr/critic_share` (`hboot` only): share of the score that comes from the bootstrap term.

## Degeneration (every `deg.interval=50_000` steps)

Setup: `40` perturbed actor heads per sigma in `deg.sigmas=[0.05, 0.2]`, `2000` buffer states. Code: `DegenerationProbe.measure(agent, buffer, key)`, the schedule lives outside.

- The `Q1` change of a perturbed head splits into a first-order term `t1` and a second-order term `t2` (`dS ~ t1 + t2`, `t2 = -dist_H`).
- `deg/ratio`: median `|t1|` over median `|t2|`. Small means the actor sits at a critic maximum, so `Q1` only sees distance.
- `deg/rho_H`: Spearman of `dS` versus `t2`. `deg/frac_critic_better`: share of perturbations with `dS > 0`.
- Pooled over sigmas, plus `_s0`, `_s1` per sigma. `deg/grad_norm`, `deg/action_grad_norm`: critic gradient norms at the actor.
- With the shadow critic: the same heads and states scored by `Q2` (`deg_q2/*`) and by the shadow (`shadow/*`).

## Truth probe (every `probe.interval=100_000` steps)

Setup: `8` perturbed heads, `3` paired real episodes on `eval_env`. Code: `TruthProbe`.

- `probe/top1_true_gain`, `probe/frac_true_better`: real return gain over the actor of the critic's top pick and of all picks.
- With the shadow critic: picks are top-1 by `Q1`, `Q2`, shadow, the nearest head and random heads, logged as `probe/gain_{q1,q2,shadow,nearest,random}` and `probe/pick_*` indices.

## Reset (`td3-reset` only)

- `reset/index`, `reset/event` (actual reset step), `reset/eval_before`, `reset/eval_after`, `reset/drop`.
- `reset/deg_offset`: tags the `deg/*` rows of a reset: `-1` before, `0` right after, then `5000`, `20000`, `50000` steps later.
- `reset/recovery_steps`: steps until an eval reaches `eval_before`. `reset/recovered` is `1` when it did and `0` when the run ended first (censored `recovery_steps`).

## Notes

- XQC runs compute no in-training `deg/*`, `probe/*` or `surr/*`. Use the offline measurements ([offline.md](offline.md)).
- `deg/*` of the offline pipeline for XQC stays in normalized reward units, see [architecture.md](architecture.md).
