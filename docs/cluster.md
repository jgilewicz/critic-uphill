# Cluster (WCSS Lem)

Training runs as SLURM arrays on WCSS Lem. Each task is one condition and one seed of one env.

## Scripts

- `slurm_run_array.sh`: one condition and seed per array task (`lem-gpu`, 1 GPU, 2 cores, `--mem=16gb`, 12 h).
  - Task ID = condition index × number of seeds + seed position.
  - `SEEDS` (default `0 1 2 3 4 5 6 7 8 9`) swaps the seed list, for example `SEEDS="10 11 12 13 14"`.
  - `SUITE`, `TARGET_ENV`, `TAG`, `TOTAL_STEPS` and `EXTRA` (more Hydra overrides) come from the environment.
- `scripts/submit_suite.sh <suite> <env>...`: submits one array per env with the array range of the suite and tag `critic-uphill-<suite>-v1` (override with `TAG`).
- `WANDB_API_KEY` comes from the environment or `wandb login`.
- Run names are `<condition>_<env>_s<seed>`, wandb tags are `[<TAG>, <condition>, <env>]`.

## Suites

| Suite | Array | Conditions | Purpose |
|---|---|---|---|
| `main` | `0-39` | `td3`, `evorainbow-td3-{full,critic,hboot}` | Baseline comparison |
| `reset` | `0-19` | `td3`, `td3-reset` | Do resets break degeneration? |
| `measure` | `0-29` | `td3`, `evorainbow-td3-full` (ERL), `evorainbow-td3-critic` (SC-ERL), all with shadow critic and checkpoints | Online metrics and checkpoints for the offline measurements |
| `surrogate` | `0-49` | `evorainbow-td3-critic-p0`, `evorainbow-td3-prefix-h{100,200,400}`, `evorainbow-td3-prefix-h200-matched` | Surrogate type and budget |
| `xqc` | `0-(seeds-1)` | `xqc`, checkpoints on, `--mem=48gb` | XQC runs and offline measurements |

```bash
./scripts/submit_suite.sh main HalfCheetah-v5 Hopper-v5 Walker2d-v5 Ant-v5 Swimmer-v5
SEEDS="10 11 12 13 14" ./scripts/submit_suite.sh measure Hopper-v5
MATCH_GENERATIONS=<G> MATCH_UPDATES=<U> ./scripts/submit_suite.sh surrogate Hopper-v5
SEEDS="0 1 2" ./scripts/submit_suite.sh xqc Hopper-v5 dmc-dog-run
```

- `main` and `reset`: task ID = condition index × 10 + seed.
- `surrogate` takes one env per call. The matched condition needs that env's median generations and RL updates of the `measure` ERL runs.
- `measure` and `xqc` set `checkpoint.dir=<PD>/checkpoints/<TAG>/<run>` (checkpoints at 10%, 50% and 100% of the budget). `xqc` runs one seed per task and needs `--mem=48gb` because of the 1M-step replay buffers (`Humanoid-v5` about 28 GB).
- `evorainbow-td3-*` conditions use `algorithm=evorainbow` with the TD3 agent. `measure` and `surrogate` add `algorithm.shadow.enabled=true`.
- `evorainbow-td3-critic` uses the per-env `p_real` gate. `evorainbow-td3-critic-p0` sets `algorithm.eval.p_real=0` (always the surrogate).

## Resources

- Training jobs request `-c 2`. Measured 0.8-1.1 busy cores per job, same speed as `-c 4` within noise. Billing counts allocated cores.
- DMC tasks need no GL backend, `environments/dmc_env.py` sets `MUJOCO_GL=disable`.
- Data goes to the PD directory when writable (`/lustre/pd03/<account>`), otherwise to the checkout.

## Offline jobs

- Offline measurements run on CPU only (`-p lem-cpu`). GPU gives different FQE numbers.
- `signals` is run with `-c 4` (it uses about 2.35 cores). `extra` and `pairs` give identical JSON at `-c 2` and `-c 4`, so `-c 2` is enough.
- Output JSONs are named `<cond>_<env>_s<seed>_p<percent>.json`, see [offline.md](offline.md).

## Gotchas

- Jobs from a second worktree need `PYTHONPATH=<worktree>/src` because the venv `.pth` points at the main checkout.
- SLURM limits the queue to 500 submitted tasks per user.
