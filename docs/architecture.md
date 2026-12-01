# Architecture

Module map of `src/`. Training code is modular and class-based (one responsibility per class), with pure jitted JAX math in focused helper functions that the classes call.

## Entrypoints

- `src/train.py`: thin Hydra entrypoint, delegates to `runner.run_training`.
- `src/measure_offline.py`: thin Hydra entrypoint (`conf/offline.yaml`, `OfflineConfig`). Runs `measurement=signals|extra|pairs` (`SignalMeasurement`, `ExtraMeasurement`, `PairMeasurement`) on one checkpoint dir and writes JSON.
- `src/runner.py`: validates the Hydra `DictConfig` into `config.RunConfig` and applies `algorithm/env/<env.id>.yaml` presets (unless overridden on the CLI, envs without a file such as DMC keep the `evorainbow.yaml` values). Initializes wandb (`env_steps` metric, final eval in summary `perf/eval_final`) and dispatches `RLTrainer`, `EvoRainbowTrainer` or `XQCTrainer`.
- `src/config.py`: frozen dataclasses (`TD3RLConfig`, `ResetConfig`, `ShadowConfig`, `RLAlgoConfig`, `XQCConfig`, `CEMConfig`, `RLToEAConfig`, `EAToRLConfig`, `EvalConfig`, `MatchedConfig`, `EvoRainbowAlgoConfig`, `DegConfig`, `ProbeConfig`, `CheckpointConfig`, `RunConfig`, plus `OfflineConfig` for `conf/offline.yaml`). Mirrored 1:1 by `src/conf/config.yaml`, `src/conf/algorithm/{td3,td3-reset,evorainbow,xqc}.yaml` and `src/conf/algorithm/env/<env>.yaml`. Unknown keys fail fast.

## System sketch (EvoRainbow with a TD3 agent)

```text
               ┌──────────────────────────────────────────────────┐
               │           SharedStateEmbedding  Z(s)             │
               │        (Linear->LN->tanh x2, dim=300)            │
               └────────────────────────┬─────────────────────────┘
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
     ┌───────────────────────┐                     ┌───────────────────────┐
     │       TD3 agent       │◄─ ea_to_rl (soft) ──┤   CEM ES Population   │
     │ (Actor head, 0.1x)    ├── rl_to_ea (period)►│  (5x ActorHead, 1.0x) │
     └───────────┬───────────┘                     └───────────┬───────────┘
                 │ (1x Env, up to H=1000)                      │ (5x EnvPool)
                 ▼                                             ▼
     ┌───────────────────────┐                     ┌───────────────────────┐
     │  Replay Buffer (1M)   │◄─ real pop steps ───┤ Fitness Evaluation:   │
     └───────────┬───────────┘                     │ • full (H=1000)       │
                 │ jitted TD3 updates              │ • critic (Q1 buffer)  │
                 ▼                                 │ • hboot (H=200 + Q1)  │
     ┌───────────────────────┐                     │ • prefix (first h)    │
     │ Twin Critic Q1 / Q2   ├────────────────────►│   (+ p_real gate)     │
     └───────────────────────┘                     └───────────────────────┘
```

## Environments

- `src/environments/`: registry plus `EnvPool` (steps only active envs, no auto-reset). Any id outside the registry fails fast.
- MuJoCo v5 (`mujoco_env.py`): `HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`, `Ant-v5`, `Swimmer-v5`, `Humanoid-v5`.
- DMC suite via shimmy (`dmc_env.py`): `dmc-cheetah-run`, `dmc-quadruped-run`, `dmc-humanoid-run`, `dmc-dog-run`. Ids follow `dmc-<domain>-<task>`, with no `_` and no `/` because ids end up in run names and file names (run-name regex).
- `DmcStateEnv` wraps shimmy:
  - Observation dict concatenated in sorted-key order as one float32 vector.
  - Actions in `[-1, 1]` mapped affinely onto the task bounds (`quadruped` has non-unit bounds).
  - 1000-step episodes ending by truncation only (a termination raises), no action repeat.
  - `reset(seed=...)` seeds the task's RNG.
  - State only: `MUJOCO_GL=disable` is set (overriding any inherited value) before the lazy `dm_control` import, so no GL backend is loaded on headless nodes.
- Pins: `mujoco==3.6.0`, `dm_control==1.0.38` (the newest release that accepts it), `shimmy==2.0.1`. Newer `dm_control` needs `mujoco>=3.7`, and `mujoco==4.0.1` changes fixed-seed MuJoCo v5 trajectories.

## Modules and common code

- `src/modules/`: Equinox `SharedStateEmbedding`, `ActorHead`, `Critic`, plus `CEM` with pure jitted `_cem_ask` and `_cem_tell`.
- `src/common/`:
  - `replay_buffer.py`: `ReplayBuffer`, `Transition`, `sample_batch`. `add` donates the buffer arrays (in-place scatter), so never keep `buffer.data` across an `add`.
  - `td3.py`: pure jitted TD3 training loop (`make_td3_train`). Optional `ShadowState` (`init_shadow`) in `TD3State.shadow`: TD-trained on the same batches and next action, own targets, never in the actor loss. `make_fqe_train` uses `FQESettings` and `TargetPolicy` (same twin-critic TD update for a frozen policy, offline FQE).
  - `rollout.py`: `Budget`, `rollout_single_episode`, `rollout_population`.
  - `training.py`: `run_warmup`, `print_summary`.
  - `reset.py`: `ResetController` (standalone TD3 only). Fires resets at the first episode/update boundary past `reset.at_steps`, measures eval and `deg/*` before, after and at +5k/+20k/+50k via `Diagnostics.measure_deg`, logs `reset/*`. Reset keys come from `fold_in(key(seed), stream)`, never from the training key.
  - `checkpoint.py`: `Checkpointer` (`checkpoint.dir`). Writes `state.eqx`, buffer tail plus last EvoRainbow generations (`data.npz`) and `meta.json` at `checkpoint.fractions` of the budget. `load_checkpoint` dispatches on `meta["algo"]` (`td3`, `xqc`, lazy import of `xqc.agent`). Read-only.
  - `utils.py`: `make_adam`, `critic_point`, `critic_loss`, `genetic_soft_update`.

## Agents and trainers

- `src/agents/base.py`: `OfflineAgent` / `RLAgent` split.
  - `OfflineAgent` is the read-only offline view: `embedding`, `actor_head`, `critic1`, `critic2`, `shadow_critic`, `signal_mapping`, `fqe`, deterministic action and Q helpers.
  - `RLAgent(OfflineAgent)` adds `set_actor_head`, `init_cem_head`, `act`, `update`, `soft_update_actor_from`.
- `src/agents/td3.py`: `TD3(RLAgent)` owns networks, targets, optimizers, noisy exploration and fused updates.
  - `reset(key)`: fresh networks, targets and optimizer states.
  - `soft_update_actor_from`: online and target actor heads.
  - `critic2`, and with `shadow=True` also `shadow_critic` (first online shadow head, init key `fold_in(key, stream)`).
- `src/algos/`: `RLTrainer` (generic episode-by-episode RL trainer) and `EvoRainbowTrainer`, both building a `TD3` agent.
- `src/fitness/estimators.py`: `FitnessEstimator` protocol plus
  - `FullEpisodeFitness`,
  - `CriticBufferFitness` (Q1 over `eval.critic_states`, the shadow head with `shadow=True`),
  - `HStepBootstrapFitness` (H-step discounted return plus `gamma^H * Q1`),
  - `PrefixFitness` (`eval.mode=prefix`, undiscounted return of the first `eval.h` steps, no critic),
  - `IndividualControlFitness` (per-individual `eval.p_real` gate).

## XQC port (`src/xqc/`)

JAX/Equinox port of [XQC](https://github.com/danielpalenicek/xqc) (Palenicek et al.) at commit `9a6832b`. MIT notice in `src/xqc/LICENSE`.

- `layers.py`: orthogonal `Dense`, explicit running-stat `BatchNorm` (momentum `0.99`, eps `1e-3`), `trainable` mask, `project_unit_norm`.
- `networks.py`: `Block`, `Trunk`, `Actor` (tanh-Gaussian with `sample_tanh_gaussian`), `Critic`, `CriticEnsemble` (2 independent 101-bin categorical critics on `[-5, 5]`).
- `learner.py`: `discount_for_horizon`, `make_optimizers` (linear `lr -> lr_end` over `total_steps * updates_per_step`, delayed actor and temperature via `conditionally_mask`), `categorical_td_loss`, `update_step`, `make_xqc_train` (UTD-2 `lax.scan`).
- `normalizer.py`: `RewardNormalizer` (float64 running moments of the discounted return).
- `agent.py`: `XQCOfflineAgent(OfflineAgent)` and `XQCAgent(XQCOfflineAgent)`.
- `trainer.py` and `checkpoint.py`: `XQCTrainer` (step-by-step training loop) and `XQCCheckpointer` (scales stored `buffer_action` to env bounds, records `gamma`, `reward_scale` and library versions in `meta.json`).

Network and update details:

- Actor: BatchNorm embedder, 4 x `Dense(256, no bias) -> BN -> ReLU`, tanh-Gaussian head (mean, `log_std` clipped to `[-10, 2]`). `sample_tanh_gaussian` uses the stable pre-tanh log-det form (`-2 * (log 2 - x - softplus(-2x))`) instead of the original `tfp` `atanh` round trip (intentional, numerically equal within the measured tolerance).
- Critic: 2 independent members (BatchNorm embedder, 4 x `Dense(512, no bias) -> BN -> ReLU`, 101-bin categorical value on `[-5, 5]`).
- Weight-norm projection of every Dense kernel after each update. Update order per step: critic, target (`tau=0.005`), actor, temperature. Actor and temperature update every 3rd step with lr `3e-4 -> 3e-5` linear, UTD `2`, batch `256`, random actions until `start_training=5000`.
- BatchNorm modes:
  - Running statistics (`training=False`): actor inference, all offline `Q` calls and the actor loss's critic.
  - Batch statistics (`training=True`, momentum `0.99`, eps `1e-3`): critic updates (joint `(s, s')` CrossQ forward) and the actor forward inside the actor loss, as in the original.

Budget and loop:

- `XQCTrainer` uses one `Budget` (`rl_steps == env_steps <= total_steps`). Step-by-step env interaction: random policy-scale actions while `step + 1 < start_training` (`5000`), then `updates_per_step` (`2`) fused updates per step once `step + 1 > start_training`.
- Evaluates deterministic `tanh(mean)` every `eval.interval` (`perf/eval_rl`, 10 episodes). Also logs `xqc/*` training statistics and `xqc/reward_scale`. No in-training `deg/*`, `probe/*` or `surr/*` (offline measurement only).

Reward normalizer and discount:

- `RewardNormalizer` tracks the float64 discounted-return variance (`G = gamma * (1 - done) * G + r`, `done = terminated or truncated`) per env step. The buffer stores raw rewards, training scales sampled rewards by `1 / (sqrt(var) + 1e-8)`. The critic lives in normalized reward units.
- Terminal mask in the buffer is `terminated and not truncated` (`done=False` on truncation).
- `gamma = clip((T/5 - 1) / (T/5), 0.95, 0.995)` with `horizon=1000` gives `0.995` on every env. The original DMC runs use action repeat 2 (`T=500`, `gamma=0.99`). Here DMC runs without action repeat and keeps `0.995` deliberately.

Checkpoints and offline signals:

- `state.eqx` holds actor, both critics (BN statistics included), targets, temperature, optimizer states and RNG. `data.npz` holds the last `checkpoint.buffer_tail` (`200_000`) transitions needed by FQE (instead of a 2000-state snapshot, actions in env scale). `meta.json` has `algo="xqc"`, `gamma`, `reward_scale` and library versions.
- Offline signal mapping (recorded as `signal_mapping` in the measurement JSON header): `q1` = min over the 2 critics, `q2` = critic member 0, `shadow` unavailable (skipped cleanly, never faked), `fqe` = the same twin-critic FQE as for TD3 (`FQESettings`, `gamma=0.99`, versus XQC training `gamma=0.995`).
- Perturbed head = the mean output layer, embedding = actor trunk with running BN statistics.
- `q1_at_actor` is rescaled to raw reward units by `reward_scale`. Offline `deg/*` and the `q1`/`q2` perturbation deltas stay in normalized reward units, so they are not directly comparable with TD3 numbers without rescaling by `reward_scale`.

## Metrics, offline and analysis packages

- `src/metrics/`: one class per metric group. None consume training RNG (`schedule.metric_key`) or budget steps. See [metrics.md](metrics.md).
- `src/offline/` (never imported by training): see [offline.md](offline.md).
- `src/analysis/` (CLIs run from `src/` or via `just`): see [analysis.md](analysis.md).

## Style limits

- 80-char line length, absolute imports only, type annotations everywhere.
- At most 100 lines and cyclomatic complexity 8 per function, at most 5 positional parameters.
