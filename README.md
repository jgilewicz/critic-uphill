<h1 align="center">Critic Uphill</h1>
<p align="center"><em>Why do critic surrogates in evolutionary RL fail to beat plain TD3 under a fair step budget?</em></p>

<p align="center">
  <a href="https://github.com/google/jax"><img alt="JAX" src="https://img.shields.io/badge/JAX-0.11+-blue.svg"></a>
  <a href="https://github.com/patrick-kidger/equinox"><img alt="Equinox" src="https://img.shields.io/badge/Equinox-0.13+-9cf.svg"></a>
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue.svg"></a>
</p>

![Schematic of the thesis: the critic score peaks at the actor and falls with distance, the true return does not](docs/assets/hero.svg)

Evolutionary RL (ERL) can replace real population rollouts with a cheap fitness under a shared step budget, for example the mean `Q1` of the RL critic. Cheaper fitness buys more CEM generations. In practice these surrogates do not beat TD3, and this repository asks why.

> The TD3 actor is trained to sit at the top of its own critic's estimate, so the critic sees every change to the actor as worse and ranks population members only by their distance from the actor, not by whether they are actually better.

The figure above is a schematic of that claim, not data. The code tests it in three ways:

- **Online**, during training: `deg/*` measures how flat or curved `Q1` is around the actor, `probe/*` checks the critic's top pick against real episodes, `surr/*` scores the surrogate's ranking of the population.
- **Offline**, on checkpoints: every candidate signal (`Q1`, `Q2`, an independent shadow critic, FQE, own-state `Q1`, prefix return, plain distance to the actor) ranks the same perturbed heads and population members, and real episodes say which one is right.
- **Training suites**: final scores of TD3, ERL and surrogate variants under the same budget, compared with pre-registered tests.

## What is in the repo

- **Algorithms** (MuJoCo v5 and DeepMind Control tasks, JAX and Equinox):
  - `td3`: standalone TD3 with the EvoRainbow networks.
  - `td3-reset`: TD3 with full network resets at fixed steps.
  - `evorainbow`: CEM population plus a TD3 agent, with fitness mode `full`, `critic`, `hboot` or `prefix`.
  - `xqc`: JAX port of XQC (BatchNorm, categorical critics).
- **Online metrics**: budget, performance, critic, surrogate quality, degeneration, truth probe and reset keys logged to wandb ([docs/metrics.md](docs/metrics.md)).
- **Offline measurements**: `signals`, `extra` and `pairs` on saved checkpoints, written as JSON ([docs/offline.md](docs/offline.md)).
- **Analysis**: bootstrap statistics, offline tables, wandb run cache and final-score comparisons ([docs/analysis.md](docs/analysis.md)).
- **Budget accounting**: every population step counts against one `total_steps` budget, so ERL and TD3 are compared at equal environment steps.

## Quickstart

```bash
uv sync
just check                                  # ruff check, ruff format --check, ty check src

just train td3 Hopper-v5                    # standalone TD3
just train td3-reset Hopper-v5              # TD3 with full network resets
just train xqc Hopper-v5                    # XQC port
just train evorainbow HalfCheetah-v5        # EvoRainbow, default eval.mode=hboot
just train evorainbow Walker2d-v5 algorithm.eval.mode=critic
```

Smoke runs (`total_steps=3000`, warmup `1000`, one eval episode, wandb off):

```bash
just smoke td3 Hopper-v5
just smoke evorainbow Hopper-v5 algorithm.eval.mode=critic
just smoke-xqc dmc-cheetah-run /tmp/xqc-smoke   # XQC, 3 checkpoints in /tmp/xqc-smoke
```

Offline measurement of one checkpoint (needs a run with `checkpoint.dir` set):

```bash
just offline checkpoints/run/p050 results/run_p050.json
```

Any Hydra key can be appended as an override. Configs live in `src/conf/` and are validated into frozen dataclasses in `src/config.py`, unknown keys fail fast.

## Reproducing experiments

- Experiments run as SLURM arrays on WCSS Lem: `slurm_run_array.sh` runs one condition and seed per task, `scripts/submit_suite.sh <suite> <env>...` submits a suite (`main`, `reset`, `measure`, `surrogate`, `xqc`).
- Each suite logs to wandb under the tag `critic-uphill-<suite>-v1`. One frozen commit per run series, no hyperparameter changes mid-run.
- Offline measurements run on CPU and write one JSON per checkpoint, `just analyze-offline` and `just analyze-final` turn them into tables.
- Details, seed lists and cluster settings: [docs/cluster.md](docs/cluster.md). Analysis commands: [docs/analysis.md](docs/analysis.md).

## Repo layout

```text
README.md, CLAUDE.md         # this page, rules for coding agents
docs/                        # reference pages (architecture, training, metrics, offline, analysis, cluster)
scripts/                     # submit_suite.sh, make_hero.py (hero figure)
slurm_run_array.sh           # one SLURM array task per condition and seed
justfile, pyproject.toml     # recipes, dependencies and tool settings
src/
├── train.py                 # Hydra entrypoint: training
├── measure_offline.py       # Hydra entrypoint: offline measurement of one checkpoint
├── runner.py                # config validation, presets, wandb init, trainer dispatch
├── config.py                # frozen config dataclasses mirroring src/conf/
├── conf/                    # Hydra configs, algorithm/ and algorithm/env/ presets
├── agents/                  # OfflineAgent and RLAgent bases, TD3 (reset, shadow critic)
├── algos/                   # RLTrainer (td3) and EvoRainbowTrainer
├── common/                  # replay buffer, budget and rollouts, TD3 math, resets, checkpoints
├── environments/            # MuJoCo v5 and DMC registry, DmcStateEnv, EnvPool
├── fitness/                 # full, critic, hboot, prefix fitness and the p_real gate
├── metrics/                 # perf, surrogate, degeneration, truth probe, schedules
├── modules/                 # Equinox embedding, actor head, critic, CEM
├── xqc/                     # XQC port: networks, learner, agent, trainer, checkpointer
├── offline/                 # signals, extra and pairs measurements on checkpoints
└── analysis/                # offline tables, wandb fetch, SLURM log parser, final scores
```

Module-level detail: [docs/architecture.md](docs/architecture.md). Training options and Hydra keys: [docs/training.md](docs/training.md).

## Citation

To be filled at submission.

```bibtex
@misc{critic_uphill,
  title  = {TODO},
  author = {TODO},
  year   = {TODO}
}
```

## License

- No top-level license file yet.
- `src/xqc/` is a port of [XQC](https://github.com/danielpalenicek/xqc) (Palenicek et al., commit `9a6832b`) and keeps the MIT notice in [`src/xqc/LICENSE`](src/xqc/LICENSE).
