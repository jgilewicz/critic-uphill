# Offline measurements

`measure_offline` reads one checkpoint dir and writes one JSON. It uses no env budget, its own RNG stream (`fold_in(key(seed), OFFLINE_STREAM)` then `env_steps`), and its output is deterministic. Code: `src/offline/` (never imported by training).

```bash
just offline <ckpt>/p050 data/signals/<run>_p050.json
just offline <ckpt>/p100 data/extra/<run>_p100.json measurement=extra
just offline <ckpt>/p100 data/pairs/<run>_p100.json measurement=pairs
```

- Settings: `src/conf/offline.yaml` (`OfflineConfig`).
- Output files are named `<cond>_<env>_s<seed>_p<percent>.json`. The analysis relies on that name.
- Checkpoints come from training with `checkpoint.dir` set, see [training.md](training.md).
- Run on CPU only on the cluster, see [cluster.md](cluster.md).

## Modules

- `setup.py`: `OfflineSetup` loads the checkpoint, buffer states and actor episodes on seed set B, writes the JSON header. Shared by all measurements.
- `rollouts.py`: `HeadRunner` runs every stacked head on every seed, chunked over `max_envs` envs, sums `Q1` over visited states. No buffer, no budget.
- `signals.py`: `SignalScorer` with signals `q1`, `q2`, `shadow`, `fqe`, `own_q1`, `prefix_return`, `dist_action`, `dist_weight` (higher is better).
- `gradient.py`: `GradientProbe` compares the `Q1` head gradient on buffer states against fresh actor states and steps along the fresh gradient.
- `measurement.py`: `SignalMeasurement`.
  - Own stream `fold_in(key(seed), OFFLINE_STREAM)` then `env_steps`. Seed sets A and B are disjoint.
  - `deg` via `metrics.degeneration.measure_terms` and `term_metrics`.
  - Truth picks, population and cost.
- `extra.py`: `ExtraMeasurement`. `dS`, `t1`, `t2` of the same perturbed heads, gradient noise floor on buffer versus fresh state halves.
- `pairs.py`: `PairMeasurement`. Antithetic `+-eps` pairs per `pair_sigmas`, `Q1` and truth on seed set B.

## `measurement=signals` (all checkpoints)

- Perturbed heads: `40` per sigma in `[0.02, 0.05, 0.1, 0.2]`, noise scaled by each leaf's std. For EvoRainbow checkpoints also every saved population member.
- Signals per head, higher is better:
  - `q1`, `q2`, `shadow` (if trained), `fqe`: mean critic value over `2000` buffer states. `fqe` is a fresh twin critic fit for `100_000` steps to the frozen actor.
  - `own_q1`: mean `Q1` over the head's own states (seed set A, `200`-step prefixes). `prefix_return`: return of those prefixes.
  - `dist_action`, `dist_weight`: minus the distance to the actor in action space and in weight space.
- Truth: per sigma, top-1 of every signal plus random heads up to `20`, each run for `30` full episodes on seed set B, paired with the actor. Gain is the mean return difference.
- Per signal: Spearman with truth, top-1 gain, and top-1 gain minus the gain of the nearest head (`top1_minus_nearest_action`).
- `deg`: the online degeneration terms for `q1`, `q2`, `shadow`, `fqe` per sigma.
- `gradient`: `Q1` head gradient on buffer versus fresh actor states and the real gain of three steps along it (`step_sigmas=[0.02, 0.05, 0.1]`).
- `cost`: env steps and seconds per phase.

## `measurement=extra` (TD3 checkpoints)

- `terms`: `dS`, `t1`, `t2` of the same perturbed heads (same key and buffer states as `signals`, checked against its `q1`).
- `noise`: mean `Q1` gradient on two disjoint halves of buffer states and of fresh states, cosine and norm ratio within and across halves. This is the noise floor for the `gradient` result.

## `measurement=pairs` (TD3 checkpoints)

- `20` antithetic pairs `+eps`, `-eps` per sigma in `[0.05, 0.1]`, each scored by `Q1` and by truth on the same seed set B.
- The odd part `(f(+eps) - f(-eps)) / 2` is the linear response, the even part the curvature.

## Other `offline.yaml` keys

- `n_states=2000`, `truth_heads=20`, `truth_episodes=30`, `prefix_seeds=5`, `prefix_h=200`, `fqe_steps=100_000`, `fqe_batch_size=256`, `max_envs=256`.
- `measurement` selects `signals`, `extra` or `pairs`. `checkpoint` and `out` are required.

## XQC checkpoints

- The same pipeline runs on XQC checkpoints through `XQCOfflineAgent`. Signal mapping, BatchNorm modes and reward units: [architecture.md](architecture.md).
- `shadow` is skipped for XQC and recorded as unavailable in the JSON header.
