# Analysis

Scripts in `src/analysis/` turn measurement JSONs and wandb runs into tables. They run from `src/` or through `just`. Every interval is a 95% bootstrap CI with `10_000` draws and a fixed RNG seed, so reruns give the same numbers.

## Modules

- `stats.py`: seed bootstrap, Spearman, OLS slope, IQM, stratified IQM CI, `iqm_diff` (two-sided p plus Bonferroni CI), `holm`, `prob_improvement`, `mean_ci`.
- `records.py`: loads measurement JSONs (`<cond>_<env>_s<seed>_p<pct>.json`). `SeedTable`: per env median over checkpoints, seed bootstrap CI.
- `signals.py`, `extra.py`, `pairs.py`: `SignalAnalysis` (rng 0, `deg_ratio` rng 1), `ExtraAnalysis` (rng 2), `PairAnalysis` (rng 3). The RNG order is fixed, reordering changes the numbers.
- `offline.py`: CLI that writes `signals.json`, `extra.json`, `pairs.json`.
- `spec.py`: `SuiteSpec` from `specs/<suite>.toml` (tags, condition labels, reference, env groups, primary and secondary comparisons, margin).
- `wandb_runs.py`: `RunCache`. Finished runs of the spec tags, duplicate names resolve to the first spec tag then the newest. Caches the history of `history_keys` and `slurm_job` from wandb metadata.
- `slurm_logs.py`: final eval from `done |` log lines for runs without `perf/eval_final`, matched to runs by `slurm_job` only.
- `final_scores.py`: `FinalScoreAnalysis` (IQM normalized by the reference per env, Holm on tested groups, verdict `equivalent` within `+-margin`, AUC, surrogate key means after warmup).

## Offline tables

```bash
just analyze-offline data/signals data/tables --extra data/extra --pairs data/pairs
```

| Output | Content |
|---|---|
| `signals.json` | Per env: median Spearman and top-1 gain of every signal on TD3 perturbations, ERL and SC-ERL populations, and actor perturbations of ERL checkpoints. Gradient table, `deg` ratio per sigma, share of picks equal to the nearest head, cost. |
| `signals.json` → `verdicts` | Rules fixed in code: `q1_no_better_than_nearest` (gain CI covers 0 and Spearman not above distance in at least 3 of 4 core envs), `independent_critic_helps` (`Q2` or FQE gain above 0 in at least 2), `fresh_states_help` (`own_q1` above buffer `Q1` in at least 2), `ratio_falls_like_1_over_sigma`, `gradient_step_helps_2_envs`. |
| `extra.json` | Curvature (ranking by `dS`, by `t2`, by distance), own-state `Q1` versus prefix return, gradient noise floor. |
| `pairs.json` | Spearman and slope of truth on `Q1` for the odd and even parts, the odd share of the true gain, and a check that pairs and signals used the same seed set B. |

Medians pool all checkpoints of an env, CIs resample seeds.

## Final scores

```bash
just fetch-runs                                          # cache finished runs of the spec tags into data/runs
just analyze-final data/surrogate.json                   # runs with perf/eval_final in the summary
just analyze-final data/surrogate.json logs/slurm-*.out  # older runs: final eval from SLURM logs
```

- The suite spec (`src/analysis/specs/surrogate.toml`) lists wandb tags, condition labels, the reference, env groups and the comparisons.
- A run name found under several tags resolves to the first tag in the spec. A SLURM log fills in only the run whose wandb metadata names that log's array job and task, so logs of other suites cannot leak in.
- Scores are divided by the reference's (TD3) IQM per env. Per condition: IQM with a stratified bootstrap CI, probability of improvement over the reference, normalized AUC of `perf/eval_rl` (only conditions whose runs reach the budget, so matched runs get none).
- Primary comparisons: IQM difference, two-sided bootstrap p, Holm at `alpha=0.05`. Verdict `equivalent` if the CI lies within `±0.10`, else `better` or `worse` if Holm rejects, else `inconclusive`. A Bonferroni CI bounds the Holm interval.
- Secondary comparisons get the same numbers without a verdict. Surrogate keys (`surr/*`, `budget/real_frac`, `perf/champion_beats_actor`) are averaged per run after warmup (`surrogate_after_steps`).

## Known data pitfalls

- The final evaluation of older runs lives only in the SLURM `.out` as `done | ... | eval=X`, not in wandb. Newer runs carry `perf/eval_final` in the summary.
- `budget/real_frac` is `0` during warmup, so filter `env_steps > 11k` before averaging it.
- `budget/generation` counts from 1 and includes the warmup generations.
- Matched runs end before the budget, so their AUC is not available.
