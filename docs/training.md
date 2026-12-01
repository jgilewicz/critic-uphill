# Training

Algorithms, configs, budget accounting and optional features. Hydra configs live in `src/conf/` and are validated into the frozen dataclasses of `src/config.py`. Unknown keys fail fast. Any key can be appended as an override, for example `just train td3 Hopper-v5 seed=3`.

## Algorithms

| `algorithm` | Fitness of a population member | Real pop steps per generation |
|---|---|---|
| `td3` | Standalone TD3, no population | `0` |
| `td3-reset` | `td3` with full network resets at `reset.at_steps=[200k, 400k, 600k]` | `0` |
| `evorainbow`, `eval.mode=full` | Return of one full episode (up to `1000` steps) | up to `pop_size * 1000` |
| `evorainbow`, `eval.mode=critic` | Mean `Q1(s, pi_i(s))` over `50_000` replay states, or a full episode with probability `p_real` | `0` (+ full episodes) |
| `evorainbow`, `eval.mode=hboot` | `H=200`-step discounted return plus `gamma^H Q1(s_H, pi_i(s_H))`, or a full episode with probability `p_real` | up to `pop_size * 200` (+ full episodes) |
| `evorainbow`, `eval.mode=prefix` | Undiscounted return of the first `eval.h` real steps, no critic | up to `pop_size * h` |
| `xqc` | Standalone XQC (BatchNorm, categorical critics), no population | `0` |

`evorainbow` builds a TD3 agent for its RL side. The default `eval.mode` is `hboot`.

## Defaults

From `src/conf/algorithm/{td3,evorainbow}.yaml`:

- `horizon=1000`, `embedding_dim=300`, `gamma=0.99`, `tau=0.005`, `batch_size=128`.
- `warmup_steps=10_000`, `train_ratio=1.0`, `actor_lr=critic_lr=1e-3`, grad-norm clip `10`.
- `policy_noise=0.2`, `noise_clip=0.5`, `policy_freq=2`, `exploration_noise=0.1`, `buffer_capacity=1_000_000`, `critic_hidden_dims=[400, 300]`.
- EvoRainbow adds `pop_size=5`, `cem.sigma_init=1e-3`, `cem.damp=1e-3`, `cem.damp_limit=1e-5`, `cem.elitism=false`, `rl_to_ea.period=1`, `ea_to_rl.tau=0.3`.
- `eval.h=200`, `eval.critic_states=50_000`, `eval.p_real=0.5`.

Top-level keys of `src/conf/config.yaml`:

- `protocol` (`5`), `seed`, `total_steps` (`1_000_000`), `env.id`, `eval_env.id`.
- `eval.{episodes=10, interval=5000}`.
- `deg.{interval=50_000, n_states=2000, n_perturbations=40, sigmas=[0.05, 0.2]}`.
- `probe.{enabled=true, interval=100_000, n_perturbations=8, episodes=3}`.
- `checkpoint.{dir=null, fractions=[0.1, 0.5, 1.0], buffer_tail=200_000, generations=4}`.
- `wandb.{enabled, project, entity, name, tags}`.

## Per-env presets

`src/conf/algorithm/env/<env.id>.yaml` is applied to `evorainbow` from `env.id` unless the value is set on the CLI.

| Environment | `cem.damp` | `ea_to_rl.tau` | `eval.p_real` | `rl_to_ea.period` |
|---|---|---|---|---|
| `Ant-v5` | `1e-4` | `0.1` | `0.2` | `1` |
| `HalfCheetah-v5` | `1e-3` | `0.3` | `0.5` | `1` |
| `Hopper-v5` | `1e-3` | `0.3` | `0.5` | `1` |
| `Humanoid-v5` | `1e-2` | `0.1` | `0.8` | `1` |
| `Swimmer-v5` | `1e-3` | `0.3` | `0.4` | `10` |
| `Walker2d-v5` | `1e-1` | `0.1` | `0.6` | `1` |

- `Humanoid-v5` values are carried over from the official `Humanoid-v2` entries in `run.sh` (`-damp=1e-2 -EA_tau=0.1 -theta=0.8`) and `parameters.py` (sync period 1).
- The DMC tasks have no official preset, so `evorainbow` keeps the defaults above for them.

## Step budget

- `total_steps` (default `1_000_000`) is a hard cap kept by one `Budget` counter: `rl_steps + pop_steps == env_steps <= total_steps`.
- Every real env step goes through that one instance. Finished envs in `EnvPool` stop stepping (no auto-reset). A rollout that hits `budget.remaining == 0` stops as truncation (`done=False`), so the final `env_steps <= total_steps` holds strictly.
- Evaluation, `deg/*`, `probe/*`, reset measurements and offline measurements step a separate `eval_env` or no env at all, never the budget.

## Standalone TD3 and RL parity

- Standalone `td3` runs episode by episode: collect one RL episode, then run `int(train_ratio * ep_steps)` updates. This matches EvoRainbow's RL side (`embedding_dim=300`, `batch_size=128`, grad-norm clip `10`, separate embedding optimizer, `0.1`-scaled `ActorHead` and `Critic` outputs, `eval.episodes=10`).
- Warmup: standalone `td3` collects uniform-random RL episodes until `len(buffer) >= rl.warmup_steps`.
- `evorainbow` matches the official `agent.py`: while `rl_steps < rl.warmup_steps` it runs CEM `ask` and `tell(zeros)` plus uniform-random RL episodes, with no population rollouts or RL updates.

## EvoRainbow generation order

Implemented in `src/algos/evorainbow.py`, matching the official implementation:

1. Warmup (`rl_steps < 10_000`) as described above.
2. CEM `ask`: sample `pop_size` heads, keeping the injected RL slot (the RL actor head is written into the slot chosen at the previous injection).
3. Population fitness with the selected mode, plus the per-individual `p_real` gate.
4. CEM `tell`: update mean and diagonal covariance.
5. EA to RL: genetic soft update (`ea_to_rl.tau`) of the online and target actor heads toward the generation's best (skipped when the best is the injected RL slot).
6. One RL exploration episode, then `int(rl.train_ratio * gen_steps)` jitted TD3 updates (matched runs: `(U - done) // (G - g)`).
7. RL to EA: every `rl_to_ea.period` generations, inject the RL head into `argmin(fitness)`.

## Optional features (all off by default)

**Full network resets** (`algorithm=td3-reset`, sets `algorithm.reset.enabled=true`)

- `td3.yaml` has `reset.enabled=false`, bit-identical to TD3 before resets existed.
- Resets fire between updates, at the first episode/update boundary past each `reset.at_steps`. They keep the buffer, step counter, noise and the running episode, and re-initialize embedding, actor, critics, targets and all optimizers.
- Fresh keys come from `fold_in(key(seed), stream)`, so the training RNG is untouched.
- `enabled=true` with `evorainbow`, or `at_steps >= total_steps`, fails fast.
- Logs `reset/*`, see [metrics.md](metrics.md). Reset rows carry no `perf/*`. The regular eval at the reset step logs `perf/eval_rl` from the cached post-reset eval.

**Shadow critic** (`algorithm.shadow.enabled=true`, standalone `td3` or `evorainbow` with the TD3 agent)

- Trains a second twin critic next to the TD3 critic: own init, own targets, same batches and next action, never in the actor loss or in selection. Pure measurement.
- Logs `deg_q2/*`, `shadow/*`, `probe/gain_*`.

**Matched runs** (`algorithm.matched.generations=G algorithm.matched.rl_updates=U`)

- Both or neither (`0` is off). EvoRainbow stops after `G` generations (warmup included) with exactly `U` RL updates, post-warmup generation `g` runs `(U - done) // (G - g)` updates.
- Used to match ERL's generations and updates under a cheaper fitness. Logged as `budget/generation` and `budget/rl_updates` (EvoRainbow only, so TD3 logs stay unchanged).

**Checkpoints** (`checkpoint.dir=<path>`)

- Saves `p010`, `p050`, `p100` at the fractions in `checkpoint.fractions` of the budget: `state.eqx` (full `TD3State`), `data.npz` (last `200_000` transitions, for EvoRainbow also the last 4 generations of population heads and fitness), `meta.json`.
- Read-only: logs are bit-identical with or without it. XQC checkpoint format: [architecture.md](architecture.md).

## XQC

- `algorithm=xqc`, defaults in `src/conf/algorithm/xqc.yaml`: `actor_lr=critic_lr=3e-4`, `lr_end=3e-5`, `policy_delay=3`, `tau=0.005`, `init_temperature=0.01`, 101 bins on `[-5, 5]`, `updates_per_step=2`, `batch_size=256`, `start_training=5000`.
- Port details, BatchNorm modes and the reward normalizer: [architecture.md](architecture.md).
