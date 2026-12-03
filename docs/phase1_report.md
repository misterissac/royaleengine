# RoyaleEngine Phase 1 Report: Core RL Environment, Backbone A, SearchTeacher & Eval Pipeline

**Date:** 2026-12-03  
**Target Data Version:** `17.456.261206` (`voonhous/crforge` `7e0a30f0...`)  
**Host Verified:** Apple Silicon M1 Air (`arm64`, 8 cores, 8 GB RAM, Python 3.12.3, Adoptium OpenJDK 21, PyTorch 2.15.0)

---

## 1. Phase 1 Summary & Post–September 29, 2025 Rules Compliance

All Phase 1 modules, YAML configs, deterministic tactical micro-tests, clean-room `SearchTeacher`, Recurrent CTDE PPO pipeline, and automated evaluation daemon are implemented and verified locally:

- **Post–September 29, 2025 Champion & Hero Mechanics:**
  - **No 3-Card Cycle:** [sim/fog_of_war.py](../sim/fog_of_war.py) enforces `CYCLE_LENGTH = 4` uniformly for all cards, including active Champions (`MightyMiner`, `ArcherQueen`, `SkeletonKing`) and Hero slots. Verified by `test_fow_four_card_cycle_with_live_mighty_miner` and `mighty_miner_4card_cycle_multi_deploy`.
  - **Simultaneous Multi-Champion Deployment & Latest-Copy Ability Control:** Verified by `mighty_miner_latest_copy_ability_retarget`, where two `MightyMiner` copies coexist alive on the arena and `CHAMP_ABILITY_0` retargets strictly to the newest deployed copy (`id2`) while leaving `id1` on its original lane.
  - **Dual Ability Slots (`ABILITY_SLOTS = 2`):** [sim/action_space.py](../sim/action_space.py), [features/encoder.py](../features/encoder.py), [models/action_heads.py](../models/action_heads.py), [teachers/search_teacher.py](../teachers/search_teacher.py), and `dual_ability_champion_plus_hero_control` natively expose and exercise both `CHAMP_ABILITY_0` and `CHAMP_ABILITY_1`.
- **Clean-Room Isolation:** [teachers/search_teacher.py](../teachers/search_teacher.py) and all `sim/`, `features/`, `models/`, `training/`, `eval/`, and `infra/` modules rely strictly on `crforge` tables, `VectorBattle`, and `SnapshotManager`; `third_party/FirstLight_CR` remains completely isolated behind [teachers/fl_royale_adapter.py](../teachers/fl_royale_adapter.py).

---

## 2. Implemented Module Inventory & Architecture Verification

| Package | Module | Responsibility & Verified Properties |
| :--- | :--- | :--- |
| `sim/` | [action_space.py](../sim/action_space.py) | Factorized `(a_type, slot, tile)` ↔ flat `0..2306` mapping (`WAIT`, `PLAY_CARD`, `CHAMP_ABILITY_0/1`) + strict per-slot legality masks. |
| `sim/` | [fog_of_war.py](../sim/fog_of_war.py) | Actor-only opponent belief tracker (`enemy_elixir`, `enemy_seen`, ring-buffer 4-card cycle tracking, evolution diamonds). |
| `sim/` | [delay_wrapper.py](../sim/delay_wrapper.py) | Optional 3–7 tick stochastic reaction delay + 6-dim Markov pending state (disabled in Phase 1–2). |
| `sim/` | [crforge_env.py](../sim/crforge_env.py) | Vectorized `VectorBattle` wrapper (`decision_ticks=5`, exact elixir leak tracker, 15s stall safeguard, autoreset mask handling). |
| `features/` | [card_stats.py](../features/card_stats.py) | Pure-Python JSON extractor producing 24 normalized stats across all 92 deck cards, evolutions (`_EV1`), Champions, and Heroes. |
| `features/` | [encoder.py](../features/encoder.py) | Vectorized CTDE encoder: `(B, 24, 32, 18)` spatial tensor + vocab ID maps, `126`-dim Actor scalars, and `56`-dim + card-ID Critic privileged tensors. Verified bit-for-bit Actor/`V_obs` invariance to hidden opponent state. |
| `models/` | [action_heads.py](../models/action_heads.py) | Autoregressive `ActionType(4) -> CardSlot(4) -> FiLM Spatial(18x32)` with NaN-safe masking and ONNX-exportable `flat_log_probs`. |
| `models/` | [critic.py](../models/critic.py) | Dual CTDE value heads: `V_obs` (strictly Actor-only, `[-1, 1]`) and `V_full` (privileged opponent conditioning). |
| `models/` | [dilated_resnet_gru.py](../models/dilated_resnet_gru.py) | Backbone A (`DilatedResNetGRU`): **2,380,452** default params ([phase1_default.yaml](../configs/phase1_default.yaml)); **546,036** smoke preset ([phase1_smoke.yaml](../configs/phase1_smoke.yaml)); 25% Card-ID embedding dropout; per-step & sequence GRU resets. |
| `training/` | [reward.py](../training/reward.py) | Potential-based tower HP shaping ($\beta=0.20$), leak penalty, one-shot premature King activation penalty (with tick-0 `awake` guard), stall penalty, and linear annealing. |
| `training/` | [ppo_learner.py](../training/ppo_learner.py) | Recurrent CTDE PPO with chunked GRU backpropagation, GAE truncation bootstrapping, value clipping, `CheckpointSyncer` integration, and `--resume`. |
| `teachers/` | [search_teacher.py](../teachers/search_teacher.py) | Clean-room depth 0 (heuristic), depth 1 (`SnapshotManager.batched_lookahead`), and depth 2 (`SnapshotManager.fork_fair_determinized` minimax) teacher across 25 meta decks. |
| `eval/` | [micro_tests.py](../eval/micro_tests.py) | 28 deterministic Hog 2.6 EQ drills across 8 categories restored via `SnapshotManager.resync_from_replay`. |
| `eval/` | [replay_export.py](../eval/replay_export.py) | Exports LibGDX-compatible `crforge` `replay.json` + step-by-step `V_obs` win-probability `analysis.json`. |
| `eval/` | [gauntlet.py](../eval/gauntlet.py) | `PolicyWrapper` (PyTorch/ONNX/callable), balanced-seat gauntlet runner, and anchored logistic MLE `EloTracker`. |
| `infra/` | [oci_eval_daemon.py](../infra/oci_eval_daemon.py) | Polls `CheckpointSyncer`, exports ONNX INT8 (with clean PyTorch CPU fallback when `onnxruntime` is absent), runs gauntlet + micro-tests + sample replay, logs `elo_history.jsonl` + `elo_leaderboard.json`. |

---

## 3. Deterministic Micro-Tests Suite (`eval/micro_tests.py` — 28/28 Verified)

| Category | Drills | Reference Policy Pass | Passive `wait_opponent` Pass |
| :--- | :---: | :---: | :---: |
| `A_anti_eq_cannon` | 4 | **4 / 4** | 0 / 4 |
| `B_barb_barrel` | 4 | **4 / 4** | 0 / 4 |
| `C_skeletons_micro` | 4 | **4 / 4** | 0 / 4 |
| `D_evo_king_discipline` | 3 | **3 / 3** | 0 / 3 |
| `E_espirit_reset` | 3 | **3 / 3** | 0 / 3 |
| `F_hog_eq_offense` | 4 | **4 / 4** | 0 / 4 |
| `G_mighty_miner_post2025` | 4 | **4 / 4** | 0 / 4 |
| `H_dual_ability_economy` | 2 | **2 / 2** | 0 / 2 |
| **Total** | **28** | **28 / 28 (100%)** | **0 / 28 (0%)** |

Key post–Sept 29, 2025 drills verified: `mighty_miner_4card_cycle_multi_deploy`, `mighty_miner_latest_copy_ability_retarget`, `mighty_miner_lane_switch_bomb_vs_swarm`, `mighty_miner_melt_tank`, and `dual_ability_champion_plus_hero_control`.

---

## 4. Local Smoke Verification & Test Results

- **Full Test Suite:** `.venv/bin/pytest tests/ -v` — **33 passed** (22 Phase 0 tests + 11 new Phase 1 tests, 0 failures, 0 faults).
- **Linter:** `.venv/bin/ruff check sim teachers features models training eval infra scripts tests` — **All checks passed!**
- **End-to-End Local CLI Pipeline Verified:**
  1. `ppo_learner` ran 8 updates (8,192 decisions in 71.0s on M1 Air) via [phase1_smoke.yaml](../configs/phase1_smoke.yaml) and synced a verified checkpoint archive to the local `CheckpointSyncer` mirror.
  2. `oci_eval_daemon --once` pulled the checkpoint, ran 12 gauntlet episodes (`random`, `scripted`, `search_d0`, 0 faults) + 28 micro-tests + sample replay export, and wrote `elo_history.jsonl` and `elo_leaderboard.json`.
  3. The exported `replay.json` (1,197 ticks, 240 decision frames in `analysis.json`) reloaded cleanly mid-match via `SnapshotManager.resync_from_replay`.

---

## 5. Remaining Cloud Exit Gate (Kaggle T4)

After pushing to your private repository and running [kaggle_bootstrap.sh](../scripts/kaggle_bootstrap.sh), run the Phase 1 cloud smoke gate on Kaggle T4 (completes in `<1 hour` to clear `>95%` win rate vs `random_opponent`):

```bash
python -m training.ppo_learner \
  --config configs/phase1_smoke.yaml \
  --updates 250 \
  --out-dir runs/kaggle_smoke \
  --sync-local-dir runs/kaggle_smoke_remote
```

Point [oci_eval_daemon.py](../infra/oci_eval_daemon.py) at the matching HF Hub or Cloudflare R2 store (`--backend hf` or `--backend r2`) on your Oracle Always Free ARM VM to track Elo and `micro_tests` automatically during Phase 2.
