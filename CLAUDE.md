# CLAUDE.md - critic-uphill

Extends `~/.claude/CLAUDE.md`. Overrides the global "functional JAX style" rule: this repository uses modular, class-based Python with one responsibility per class, keeping pure jitted JAX math inside focused helper functions called by the classes.

## Study context

- **Question**: why do critic surrogates in evolutionary RL (ERL) fail to beat plain TD3 under a fair step budget?
- **Thesis**: the TD3 actor is trained to sit at the top of its own critic's estimate, so the critic sees every change to the actor as worse and ranks population members only by their distance from the actor, not by whether they are actually better.
- **Discipline**: simple clean code, every population step counted in the budget, one frozen commit per run series, no hyperparameter changes mid-run.
- **Public repo, paper not out**: do not write experiment results, verdicts, numbers or report links into the README, `docs/` or this file.

## Stack and quality tools

- Python 3.12+, JAX + Equinox + Optax, Gymnasium MuJoCo v5, DMC suite via shimmy (`mujoco==3.6.0`, `dm_control==1.0.38`, `shimmy==2.0.1`), Hydra, wandb.
- Package manager: `uv`. Linters and type check: `ruff check .`, `ruff format --check .`, `ty check src`.
- Verify with `just check` and `just smoke` (for example `just smoke td3 Hopper-v5`, `just smoke evorainbow Hopper-v5 algorithm.eval.mode=critic`). There is no test suite.

## Docs map

- `docs/architecture.md`: module map, agents, XQC port, environments.
- `docs/training.md`: algorithms, Hydra keys, presets, budget, warmup, matched runs, resets, shadow critic, generation order.
- `docs/metrics.md`: online wandb key groups.
- `docs/offline.md`: offline measurements, seed sets, RNG streams, outputs.
- `docs/analysis.md`: analysis CLIs, suite specs, final scores, data pitfalls.
- `docs/cluster.md`: WCSS suites, tags, seed lists, offline jobs.
- Update the matching `docs/` page when a module, key or recipe changes.

## Conventions an agent must not break

- **Budget**: every real env step goes through one `Budget` instance (`rl_steps + pop_steps == env_steps <= total_steps`). Rollouts stop stepping finished envs and stop at `budget.remaining == 0` as truncation (`done=False`).
- **Metrics and measurements** use no budget steps and no training RNG (`schedule.metric_key`, own `fold_in` streams). Reset keys come from `fold_in(key(seed), stream)`.
- **Replay buffer**: `add` donates the buffer arrays, never keep `buffer.data` across an `add`.
- **Defaults are inert**: `reset.enabled`, `shadow.enabled` and `checkpoint.dir` default to off and leave logs bit-identical. The shadow critic is never in the actor loss or in fitness. Checkpointing is read-only.
- **Config**: frozen dataclasses in `src/config.py` mirror `src/conf/` 1:1, unknown keys fail fast. Env ids must not contain `_` (run-name regex).
- **Offline code** (`src/offline/`) is never imported by training.
- **Analysis**: RNG order in `src/analysis/` is fixed, reordering changes the numbers. Output JSON names `<cond>_<env>_s<seed>_p<pct>.json` are relied on.
- **XQC**: keep `gamma = 0.995` on all envs, BatchNorm mode split and reward normalizer as in `docs/architecture.md`. Offline `shadow` stays unavailable, never faked.
- **Logging**: runs log `config.protocol = 5` and x-axis `env_steps`. Add new keys to `docs/metrics.md`.
- **Style**: 80-char line length, absolute imports only, type annotations everywhere, at most 100 lines and cyclomatic complexity 8 per function, at most 5 positional parameters. No em dashes or semicolons in prose.
