# RoyaleEngine Kaggle `phase2_hog26_2p4m_v14` Audit, Crash Forensics, Policy Diagnosis & Decision Report

**Date:** 2026-12-13  
**Audited Run:** `phase2_hog26_2p4m_v14` (git commit `f69dadd` + `faa6676` / `daf69ea`, executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json), status **`KernelWorkerStatus.ERROR`** — crashed at `upd 300` with `CalledProcessError` / Rank 1 `ProcessGroupNCCL` watchdog timeout after `24,900.7 s` active training + `1,800.0 s` hang; Kaggle outputs verified with `metrics.jsonl` [`9d2ef91a202f6cdb`, `299` rows], `bc_init_2p4m_v14.pt` [`upd 0`, `b93ac38b554054de`], `bc_aux_chunks_v14.pt` [`128` chunks, `46bf74a06087e6a7`], `best_det.pt` [`upd 200` EMA, `6961f0a712038521`], and `latest.pt` [`upd 275`, `e3ca9db00efe6aaf`, containing raw `model_state`, `ema_model_state`, `optimizer_state`, `grad_scaler_state`, `anchor_model_state`, `frozen_bc_model_state`, and `12`-entry `snapshot_pool`])  
**Comparison Baselines:** [`phase1_smoke_v13`](kaggle_v13_audit_report.md) (`v13_u240 mir` `1631.0`, `v13_u290 sto` `1550.6 / det 1490.8`, `v13_u300 det 1400.8`), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A Backbone A `DilatedResNetGRU` (`2,512,356` total parameters = `2,469,891` trainable + `42,465` `card_stats` buffer, `141` tensors, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2x Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `299 / 600` completed updates (`2,821,114` env steps · `24,900.71 s` / `6.92 h` · **`113.29` effective decisions/s**, row range `102.1–154.8/s`, mean `128.42/s` · `7,315` episodes: `5,483W / 1,832L / 0D / 0T / 0F` = **`74.96%` overall training WR** — surpassing `v13`'s `71.62%` with `0` faults, `0` draws, and `0` truncations)

---

## Executive Summary

**Crash & Telemetry Verdict:** Up through `upd 299` (`6.92 h`, `2.82M` steps), `v14` ran flawlessly with zero faults and broke both training win-rate (`74.96%`, peak `WR100=0.850` at `u254`/`u291`) and spell-balance records. At the very start of **`upd 300`**, `opponent_curriculum` entered Phase 2 (`min_update: 300`, enabling `everlight: 0.15` + `search_d1: 0.15`). Rank 0 deadlocked silently inside rollout `upd 300`, leaving Rank 1 waiting at `torch_dist.all_reduce` ([`training/ppo_learner.py:2963`](../training/ppo_learner.py#L2963), `SeqNum=550920`) for `1,800.044 s` until NCCL Watchdog aborted Rank 1 (`SIGABRT`, exitcode `-6`), `torchrun` terminated Rank 0 (`SIGTERM`, exitcode `143`), and Kaggle exited with `CalledProcessError`.

**Headline Policy & Infrastructure Verdict — `v14` Cured Spell Whack-a-Mole (`Hog=25, EQ=28, Log=16 / 300`), Cleared `24/28` Micro-Tests (`24/26` Reachable), Hit `1490.8` `det` Elo (`79.2%` Scripted, `91.7%` d0, `91.7–100.0%` d1), & Took Its First Game Off `Everlight v15` (`8.3%`); Fix Two P0 `Everlight` Bugs + EMA Lag + Wall-Clock Chunking & RESUME `v14` from `latest.pt` (`upd 275`):**
1. **Two P0 Infrastructure Bugs Found in `FirstLightBatchedPolicyOpponent` / `CrforgeToFirstLightAdapter`:**
   - **P0-1 (Live `upd 300` Crash — Multithreaded `os.fork()` Deadlock):** `FirstLightBatchedPolicyOpponent.start_process()` ([`teachers/fl_royale_adapter.py:1046-1072`](../teachers/fl_royale_adapter.py#L1046-L1072)) is spawned lazily mid-rollout *after* JPype JVM, CUDA, and NCCL watchdog threads are active, passing `cwd=str(self.firstlight_dir)` and default `close_fds=True`, which disables CPython 3.13's `posix_spawn()` fast path and forces `os.fork()`. It also leaks `RANK`/`LOCAL_RANK`/`WORLD_SIZE`/`NCCL_*`/`TORCHELASTIC_*` env vars, leaves `stderr=PIPE` undrained, and loads a `17.42M`-parameter (`64.2 MB`) model onto `cuda:0` alongside 5 resident `2.51M` models. Launching `fl_batch_server.py` *before* JVM/NCCL init locally (`Pre-JVM Everlight batch server started successfully!`) eliminated the hang completely.
   - **P0-2 (Latent Crash Discovered During Local Audit — Missing `model_subcell_offset`):** Even after fixing the pre-JVM launch, `FirstLight_CR` immediately threw `RuntimeError: fl_batch_server error: building candidate and native placement anchor disagree` at [`decoding.py:757`](../third_party/FirstLight_CR/native_runner/training/v4/decoding.py#L757) on Everlight's first building play because `CrforgeToFirstLightAdapter.build_observation()` ([`teachers/fl_royale_adapter.py:763-766`](../teachers/fl_royale_adapter.py#L763-L766)) sets `footprint_width_tiles` / `footprint_height_tiles` without `"model_subcell_offset"`. Verified via a scratch `DiagnosticEverlightAdapter` subclass (`[0.5 if w%2==0 else 0.0, 0.5 if h%2==0 else 0.0]`): all `36` diagnostic Everlight games (`1,074` Everlight non-wait actions) then ran with **`0` snapped, `0` rejected, and `0` faults**.
   - **Wall-Clock Reality:** At `~83.3 s/upd` in Phase 1 (before `search_d1`/`everlight` slow rollouts), `600` updates require `~13.8+ h`, exceeding Kaggle's `12 h` session cap (`max_wall_minutes: 630.0` would cleanly save & stop around `upd ~430–450`), so Phase 2 (`upd 275 → 600+`) should run as a clean multi-session resume.
2. **Complete Cure of Spell Whack-a-Mole (`Hog=25, EQ=28, Log=16` in `det`, Near-Exact `det/sto` Card Parity):**
   - `v14`'s stratified `bc_aux_chunks_v14.pt` (`53/128` = `41.4%` spell chunks; `52` `Earthquake`, `53` `BarbLog`, `58` `Cannon`, `35` `HogRider` post-burn-in plays) + `bc_aux_all_epochs=True` kept `bc_aux_loss` flat across all 6 stages (`0.363 → 0.507` vs `v13`'s `1.114`) and cured BOTH spell collapse and `HogRider` starvation simultaneously: in 300-play live `ScriptedBot` rollouts, **`v14_u275_ema det` played `25` `HogRider`, `28` `Earthquake`, `16` `BarbLog`, `41` `Cannon`, `43` `MightyMiner`, `40` `Firecracker`, `54` `Skeletons`, `53` `ElectroSpirit`** — clearing every card-balance gate with near-identical `sto` counts (`30 / 27 / 15 / 39 / 41 / 39 / 54 / 55`).
   - Deterministic tactical micro-tests rose from `v13_u300`'s `21/28 det` to **`24/28` (`det`, `sto`, AND `det_mir`)** on both `v14_u200_ema` and `v14_u275_ema` (`24/26` = **`92.3%`** of reachable `Hog 2.6 EQ` drills, passing `barb_barrel_vs_musketeer`, `evo_cannon_barrage_defense`, `eq_hit_cannon_and_tower`, and `hog_bridge_punish_open_lane`).
3. **Strong Gauntlet & Phase-2 Readiness (`1490.8 det` Elo, `100% d1 sto`, `8.3%` vs `Everlight v15`):**
   - **`v14_u275_ema`** hit **`1490.8 det` Elo** (`100.0%` Random, **`79.2%` `19-5` ScriptedBot**, **`91.7%` `22-2` SearchTeacher d=0**, **`91.7%` `11-1` SearchTeacher d=1**; `100.0%` `12-0` `d=1` in `sto`), beat `v14_u200_ema` (`best_det.pt`) `16-8` (`66.7%`) in `det` H2H, and won its first game against **`Everlight v15`** (**`8.3%`, `1-11-0`**, up from `0-12` at `bc_init` and `u200_ema`) *before any Phase-2 Everlight sparring occurred*.
   - **Key RL Findings to Tune:** (a) **`ema_decay=0.995` lag:** `0.995^275 = 25.2%` residual early-update weight caused `9.65–10.50%` trunk/slot divergence between `u275_raw` and `u275_ema` (`u275_raw` beat `u275_ema` `13-11 det / 14-10 mir` in Hog mirror while `u275_ema` crushed `ScriptedBot` `79.2% vs 62.5%` and `micro 24/28 vs 23/28`); (b) **`p_win` Phase-1 overconfidence:** predicted `0.598` vs `8.3%` actual WR against `Everlight v15` (`Brier=0.3921`) and `0.73–0.75` vs `62.5–70.8%` on `ScriptedBot`; (c) **Spatial symmetry:** `mir_tv_tile=0.1186 > 0.10` (`H_tile=1.522` crisp, `Left=59.7% det / 40.7% sto`).

### `v14` Exit-Gate Scorecard

| Exit Gate (`v14` Phase 2A) | Target | `v14_bc_init` (`u0`) (`det` / `sto` / `det_mir`) | `v14_best_det` (`u200` EMA) (`det` / `sto` / `det_mir`) | `v14_u275_raw` (`u275`) (`det` / `sto` / `det_mir`) | `v14_u275_ema` (`u275` EMA) (`det` / `sto` / `det_mir`) | Status (`v14_u275_ema`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `100.0% / 95.8% / 95.8%` | `100.0% / 100.0% / 100.0%` | `100.0% / 100.0% / 100.0%` | **`100.0% / 95.8% / 100.0%`** | **PASS** (`100% det/mir`) |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `45.8% / 58.3% / 50.0%` | `66.7% / 75.0% / 75.0%` | `62.5% / 58.3% / 70.8%` | **`79.2% / 62.5% / 70.8%`** | **PASS** (`79.2% det`, `70.8% mir`) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `66.7% / 79.2% / 70.8%` | `91.7% / 79.2% / 83.3%` | `79.2% / 91.7% / 87.5%` | **`91.7% / 87.5% / 83.3%`** | **PASS** (all 3 modes `83–92%`) |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | `83.3% / 91.7% / 75.0%` | `91.7% / 91.7% / 91.7%` | `91.7% / 100.0% / 91.7%` | **`91.7% / 100.0% / 91.7%`** | **PASS** (`11-1` / `12-0` / `11-1`) |
| **Diagnostic vs `Everlight v15` (12g `det`)** | Phase 2 | `0.0%` (`0-12`, `cd=-1.67`) | `0.0%` (`0-12`, `cd=-1.42`) | — | **`8.3%`** (`1-11`, `cd=-1.33`) | **PRE-PHASE-2** (first `Everlight` win!) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | `-12.5 pp` S / `-12.5 pp` T0 | `-8.3 pp` S / `+12.5 pp` T0 | `+4.2 pp` S / `-12.5 pp` T0 | `+16.7 pp` S / `+4.2 pp` T0 | **MIXED** (`+4.2 pp` T0; S `det` > `sto`) |
| **High-Elixir Freeze (`@10` elix)** | `< 1.0%` | `0.00–0.02%` | `0.00–0.01%` | `0.00%` | **`0.00–0.01%`** | **PASS** (`0.00%` on T0/D1) |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `24/28 / 24/28 / 24/28` | `24/28 / 24/28 / 24/28` | `23/28 / 21/28 / 23/28` | **`24/28 / 24/28 / 24/28`** | **NEAR** (`24/26` reachable `Hog 2.6 EQ`) |
| **Card Balance (`Hog >=25`, `EQ >=15`, `Log >=10` / 300)** | balanced | `30 / 38 / 12` (`det`) | `24 / 14 / 9` (`sto: 23/32/19`) | `33 / 17 / 13` (`det`) | **`25 / 28 / 16`** (`sto: 30/27/15`) | **PASS** (all 3 cards pass in `det` & `sto`!) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.10` / `<= 2.4` | `0.2400 / 1.187` | `0.1414 / 1.373` | `0.1119 / 2.046` | `0.1186 / 1.522` | **PARTIAL** (`H_tile=1.522` crisp; `mir_tv > 0.10`) |

---

## 1. Crash Forensics (`CalledProcessError` at `upd 300`) & Latent `Everlight` Bug

### 1.1 Exact Crash Timeline (`notebookf4964cd2cc.log`)

| Timestamp | Source | Event / Telemetry |
| :---: | :--- | :--- |
| `8.5–8.9 s` | Launcher | Mounted `CRFORGE_INSTALL`, `CRFORGE_TABLES`, `FIRSTLIGHT_DIR=/kaggle/input/firstlight-everlight-v15`, `JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64`. |
| `31.8 s` | Launcher | Configured `ranks=2, local_envs=24, nominal_frames/rank=4608, num_minibatches=4, max_frames_per_microbatch=512`; launched `torch.distributed.run --nproc_per_node=2 -m training.ppo_learner`. |
| `53.0–56.4 s` | Ranks 0 & 1 | Initialized 2x T4 DDP (`local_envs=24, local_threads=2`), loaded cached `bc_init_2p4m_v14.pt` (`128` stratified aux chunks), anchor (`upd 0`), and permanent frozen BC floor (`coef=0.0250`). |
| `126.9 s – 24,957.6 s` | Ranks 0 & 1 | Updates `1 → 299` (`2,821,114` steps, `7,315` episodes, `0` faults) executed cleanly. `DET_EVAL` ran every 25 updates (`u25..u275`), `ANCHOR_REFRESH` fired at `u100` (`detMean=0.69`) and `u200` (`detMean=0.79`, locking `best_det.pt`), and HF synced `latest.pt` at `u275` (`23,035.2 s`). |
| `24,957.6 s` | Ranks 0 & 1 | Both ranks finished `upd 299`, entered `upd 300`, cleared `max_wall_minutes` `broadcast_object_list` (`SeqNum=550919`), and switched `opponent_curriculum` to Stage 3 (`min_update: 300`: **`search_d1: 0.15` + `everlight: 0.15`**). |
| `~25,026.6 s` | Rank 1 | Rank 1 finished rollout `upd 300` normally and blocked at `torch_dist.all_reduce(mb_t, ReduceOp.MIN)` ([`training/ppo_learner.py:2963`](../training/ppo_learner.py#L2963), `SeqNum=550920`). |
| `26,826.6 s` | Rank 1 | **NCCL Watchdog timeout** after **`1,800,044 ms` (`30.00 min`)**: `WorkNCCL(SeqNum=550920, OpType=ALLREDUCE, NumelIn=1)`. Rank 0's flight recorder showed `last enqueued: 550919, last completed: 550919` — Rank 0 never finished rollout `upd 300`. |
| `26,887.2–26,890.1 s` | `torchrun` / NB | Rank 1 aborted (`SIGABRT`, exitcode `-6`, PID `137`); `torchrun` sent `SIGTERM` (exitcode `143`) to Rank 0 (PID `136`) -> `ChildFailedError` -> `PapermillExecutionError` (`CalledProcessError`). |

### 1.2 Root Cause #1 (Live `upd 300` Hang): Lazy `os.fork()` Deadlock in Multithreaded JVM + CUDA + NCCL Process

1. **Exact Trigger (`upd 300`):** From `upd 1` to `upd 299`, `"everlight"` had `0%` probability, so neither rank ever called `FirstLightBatchedPolicyOpponent.start_process()`. At `upd 300`, `opponent_curriculum` activated `everlight: 0.15` ([`configs/phase2_hog26_2p4m.yaml:17-24`](../configs/phase2_hog26_2p4m.yaml#L17-L24)). As episodes reset during rollout `upd 300` (`~12–15` resets per rank), the first env to draw `"everlight"` called `fl_opp.start_session()` -> `start_process()` ([`teachers/fl_royale_adapter.py:1046-1072`](../teachers/fl_royale_adapter.py#L1046-L1072)) **mid-rollout**.
2. **Why `subprocess.Popen` Deadlocks Under CPython 3.13 Here:** `start_process()` calls `subprocess.Popen(cmd, cwd=str(self.firstlight_dir), stdin=PIPE, stdout=PIPE, stderr=PIPE, ...)`. Setting `cwd` and default `close_fds=True` explicitly violates CPython 3.13's `subprocess.Popen._execute_child` fast-path conditions (`cwd is None` and `not close_fds`), disabling `_USE_POSIX_SPAWN` and forcing **`os.fork()`** inside a process already running JPype JVM GC/compiler threads, CUDA driver threads, and NCCL's `ProcessGroupNCCL` watchdog thread. Forking a multithreaded process and calling non-async-signal-safe setup before `execve()` deadlocks on an inherited glibc/JVM/CUDA mutex (`Rank 0` froze silently inside `_execute_child` or `stdout.readline()`). Meanwhile, Rank 1 either rolled `(1 - 0.15)^12 ≈ 14.2%` zero `everlight` resets in `upd 300` or won the fork race and hit the `all_reduce` barrier at `ppo_learner.py:2963` waiting 30 minutes for Rank 0.
3. **Compounding Subprocess & GPU Hazards in [`teachers/fl_royale_adapter.py:1046-1072`](../teachers/fl_royale_adapter.py#L1046-L1072):**
   - **DDP Env-Var Leakage:** `env = dict(os.environ)` copies `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`, `NCCL_*`, and `TORCHELASTIC_*` into `fl_batch_server.py`.
   - **Undrained `stderr=PIPE`:** `stderr` is piped without an async reader thread (`stderr.read()` runs only on EOF), risking pipe-buffer deadlock on any verbose PyTorch/FirstLight warning.
   - **Second CUDA Context on T4 (`everlight_device: "auto"`):** Both ranks spawn separate `fl_batch_server.py` processes loading a `17.42M`-param (`64.2 MB`) model onto `cuda:0` / `cuda:1` alongside `model + ema + anchor + frozen_bc + up to 12 self_snapshot` models.
   - **Confirmed NOT the cause:** `FirstLight_CR/native_runner/competitive_data.py:29-32` already supports Kaggle's decompressed `.json` files alongside commit `faa6676`'s `FirstLightCatalogIndex` fix, and `SearchTeacher(d=1)` (`SnapshotManager.batched_lookahead`) already ran `132` games across 11 `DET_EVAL` cycles on Rank 0 with zero hangs.

### 1.3 Root Cause #2 (Latent P0 Bug Discovered During Local Audit): Missing `model_subcell_offset` for Buildings

When we resolved Root Cause #1 locally by starting `FirstLightBatchedPolicyOpponent` **before** JPype JVM initialization (`Pre-JVM Everlight batch server started successfully!`), Everlight started cleanly and stepped until its first stationary building play, where `fl_batch_server.py` immediately raised:
```text
RuntimeError: fl_batch_server error: building candidate and native placement anchor disagree
```
- **Exact Cause:** [`FirstLight_CR/native_runner/training/v4/decoding.py:748-757`](../third_party/FirstLight_CR/native_runner/training/v4/decoding.py#L748-L757) checks that `(candidates.building_offset_x, candidates.building_offset_y)` matches `_model_subcell_offset(placement_entry, horizontal_mirror=horizontal_mirror)`, which reads `placement_entry.get("model_subcell_offset")`. Meanwhile, [`CrforgeToFirstLightAdapter.build_observation()`](../teachers/fl_royale_adapter.py#L763-L766) populates `footprint_width_tiles` and `footprint_height_tiles` for buildings (`Cannon`, `Tesla`, `X-Bow`, `Mortar`, etc.) **but omits `"model_subcell_offset"`**, so `_model_subcell_offset` returns `None` and fails closed on every building play!
- **Verified Fix:** Injecting `"model_subcell_offset": [0.5 if int(w) % 2 == 0 else 0.0, 0.5 if int(h) % 2 == 0 else 0.0]` (`[0.0, 0.0]` for `3×3` buildings like `Cannon`/`X-Bow`/`Mortar`; `[0.5, 0.5]` for `2×2` `Tesla`) in our scratch `DiagnosticEverlightAdapter` eliminated the error completely across `36` full games (`1,074` Everlight non-wait actions, **`0` snapped, `0` rejected, `0` faults**). *(Note: [`tests/test_fl_royale_adapter.py`](../tests/test_fl_royale_adapter.py) missed this because its short smoke test never triggered a building play by Everlight.)*

### 1.4 Wall-Clock Budget Analysis

- Updates `1 → 299` took **`24,900.7 s` (`6.92 h`, `83.3 s/upd` average including 11 `DET_EVAL`s)**. Even without Phase-2 `search_d1`/`everlight` overhead, `600` updates would require `~13.8+ h`, exceeding Kaggle's `12 h` session limit (`max_wall_minutes: 630.0` = `10.5 h` would trigger a clean save-and-exit around `upd ~430–450`). Multi-session `--resume` or `300`-update session chunking is mandatory for Kaggle.

---

## 2. Run Configuration (`v13 → v14`) & Comprehensive Quantitative Scorecard

### 2.1 `v13 → v14` Architecture, Stratified `bc_aux`, EMA, & Phase-2 Changes

From [`configs/phase2_hog26_2p4m.yaml`](../configs/phase2_hog26_2p4m.yaml) and `kaggle_phase2_hog26_2p4m_v14.yaml`:

| Component | `v13` (`960bcdb` Smoke) | `v14` (`f69dadd` Phase 2A) | Measured Impact in `v14` (`upd 0 → 299`) |
| :--- | :--- | :--- | :--- |
| **Model Scale (Backbone A)** | `642k` (`601,984` train, `c=48, b=4, g=128, gru=128`) | **`2.51M`** (`2,469,891` train, `c=96, b=6, g=192, gru=256`) + `max_frames_per_microbatch=512` | Zero T4 OOMs (`4608` frames/rank); `74.96%` overall training WR vs `v13`'s `71.62%` |
| **Stratified `bc_aux` & Cadence** | Shared `is_sb_play` (`Hog` diluted spells); `ep0/mb0` (`1/6` steps) | **`spell_quota=0.40 @ 3.0×`, `wb_quota=0.20 @ 1.5×`, `bc_aux_all_epochs=true` (`3×` cadence)** | **`bc_aux_loss` flat (`0.363→0.507`)**; cured spell collapse (**`Hog=25, EQ=28, Log=16`**) |
| **Stage 0 BC (`400` eps)** | `300` eps, `teacher_d1_prob=0.25`, `bc_mir=(0.025, 0.30)` | **`400` eps, `teacher_d1_prob=0.40`, `bc_mir=(0.015, 0.25)`**, `p_win_coef=0.50` | `bc_teacher_wr=0.775`, `bc_tile_nll=0.1047` (down from `0.2351`), crisp `H_tile=1.187` |
| **Mirror Symmetry & LR** | `mirror_kl_tile_weight=0.40`, `lr_end=1.0e-4`, `total=300` | **`mirror_kl_tile_weight=0.30`**, `lr_schedule="cosine"`, **`lr_end=3.0e-5`**, `total=600` | Restored crisp spatial peaks (`conv_std=3.189` EMA, `H_tile=1.522`), `mir_kl=0.0316` |
| **EMA & `best_det` Gate** | Raw eval weights, `det_eval_d1=0`, `min_upd=100` | **`ema_decay=0.995`**, `det_eval_d1=12`, `micro=true`, `min_upd=200`, `bestComp` | EMA boosted `Scripted` (`79.2% vs 62.5%`) & `micro` (`24/28 vs 23/28`), though `0.995` lagged `10.5%` |
| **Opponent Curriculum** | `upd >= 100`: `S0.30/T0.35/SF0.25` | Same `u100–299`, plus **`u300`: `d1 0.15 + everlight 0.15`** (`u600`: `everlight 0.35`) | `u100–299` smooth; **`u300` triggered P0 `Everlight` `fork()` deadlock** |

### 2.2 Stage-0 BC & `bc_aux_chunks_v14.pt` Stratification Audit

- **`bc_init_2p4m_v14.pt` (`upd 0`):** `bc_teacher_wr = 0.775`, `bc_final_loss = 0.6691` (`bc_type_nll = 0.0283`, `bc_slot_nll = 0.2100`, `bc_tile_nll = 0.1047`, `bc_mir_loss = 0.1613`, `bc_p_win_loss = 0.3459`).
- **`bc_aux_chunks_v14.pt` (`128` chunks, `seq_len=32`, `burn_in=8`):**
  - **Chunk stratification:** **`53` spell chunks (`41.4%`)**, `25` win-con/building-only chunks (`19.5%`; `66` total chunks contain a win-con/building play), and `50` general troop chunks (`39.1%`).
  - **Post-burn-in (`t >= 8`, `3,045` valid steps):** `105` `is_spell_play`, `93` `is_wincon_bldg_play`, `198` `is_sb_play`, with `410` card plays (`517` total including burn-in) + `51` abilities: **`Earthquake` `52` (`60` tot), `BarbLog` `53` (`54`), `Cannon` `58` (`82`), `HogRider` `35` (`47`), `MightyMiner` `35` (`46`), `Firecracker` `31` (`40`), `Skeletons` `70` (`93`), `ElectroSpirit` `76` (`95`)**. Every single card in `Hog 2.6 EQ` received balanced auxiliary supervision!

### 2.3 Training-Curve Milestones & 6-Stage Summary (`metrics.jsonl`, `299` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `det(S / T / D1)` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `fbc_kl` | `mir_kl` | `bc_aux` | `EV` | `vf / vo_loss` | `pw_brier` | `lr` | `sps` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `9,447` | `1.000` | `1.00` | `0.00` | `1.00` | — | — | `0.152` | `0.027` | `0.416` | `1.085` | `0.036 (0.035)` | `0.036` | `0.124` | `0.154` | `0.908` | `0.0108 / 0.0688` | `0.019` | `3.0e-04` | `134.9` |
| **`10`** | `94,433` | `0.600` | `1.00` | `0.46` | `0.75` | — | — | `0.204` | `0.034` | `0.560` | `1.288` | `0.207 (0.034)` | `0.207` | `0.068` | `0.297` | `0.855` | `0.0162 / 0.0513` | `0.120` | `3.0e-04` | `144.2` |
| **`25`** | `236,029` | `0.640` | `1.00` | `0.46` | `0.72` | — | `0.71 / 0.62 / 0.92` | `0.206` | `0.050` | `0.567` | `1.367` | `0.317 (0.034)` | `0.317` | `0.059` | `0.455` | `0.839` | `0.0158 / 0.0391` | `0.150` | `3.0e-04` | `146.9` |
| **`50`** | `471,814` | `0.700` | `0.98` | `0.57` | `0.79` | — | `0.58 / 0.75 / 1.00` | `0.196` | `0.066` | `0.610` | `1.595` | `0.399 (0.032)` | `0.399` | `0.047` | `0.496` | `0.913` | `0.0096 / 0.0391` | `0.065` | `3.0e-04` | `149.0` |
| **`75`** | `707,832` | `0.710` | `0.96` | `0.62` | `0.81` | — | `0.62 / 0.71 / 0.92` | `0.190` | `0.078` | `0.606` | `1.647` | `0.443 (0.030)` | `0.443` | `0.045` | `0.424` | `0.911` | `0.0082 / 0.0466` | `0.075` | `2.9e-04` | `147.0` |
| **`100`** | `943,586` | `0.690` | `0.95` | `0.57` | `0.78` | — | `0.58 / 0.79 / 1.00` | `0.185` | `0.086` | `0.624` | `1.710` | `0.499 (0.029)` | `0.499` | `0.042` | `0.444` | `0.929` | `0.0083 / 0.0453` | `0.072` | `2.8e-04` | `119.9` |
| **`125`** | `1,179,177` | `0.800` | `0.97` | `0.61` | `0.73` | `0.84` | `0.46 / 0.83 / 0.75` | `0.178` | `0.090` | `0.638` | `1.761` | `0.561 (0.027)` | `0.603` | `0.035` | `0.438` | `0.895` | `0.0102 / 0.0307` | `0.087` | `2.7e-04` | `125.2` |
| **`150`** | `1,414,713` | `0.770` | `0.96` | `0.57` | `0.81` | `0.82` | `0.54 / 0.79 / 0.83` | `0.197` | `0.111` | `0.639` | `1.810` | `0.565 (0.026)` | `0.606` | `0.030` | `0.421` | `0.921` | `0.0077 / 0.0353` | `0.035` | `2.6e-04` | `120.6` |
| **`175`** | `1,650,384` | `0.840` | `0.97` | `0.69` | `0.81` | `0.84` | `0.62 / 0.83 / 1.00` | `0.172` | `0.112` | `0.669` | `1.760` | `0.576 (0.024)` | `0.610` | `0.039` | `0.474` | `0.821` | `0.0141 / 0.0397` | `0.054` | `2.5e-04` | `122.5` |
| **`200` (`best_det`)** | `1,886,367` | `0.770` | `0.98` | `0.62` | `0.76` | `0.80` | **`0.71 / 0.88 / 1.00`** | `0.186` | `0.106` | `0.645` | `1.826` | `0.618 (0.023)` | `0.646` | `0.032` | `0.542` | **`0.942`** | `0.0075 / 0.0543` | **`0.029`** | `2.3e-04` | `124.9` |
| **`225`** | `2,122,256` | `0.780` | `0.99` | **`0.74`** | `0.78` | `0.87` | `0.54 / 0.96 / 1.00` | `0.173` | `0.122` | `0.648` | `2.003` | `0.701 (0.021)` | `0.785` | `0.041` | `0.566` | `0.856` | `0.0117 / 0.0357` | `0.038` | `2.2e-04` | `125.3` |
| **`250`** | `2,358,108` | `0.840` | `1.00` | `0.63` | `0.86` | `0.86` | `0.58 / 0.88 / 1.00` | `0.161` | `0.106` | `0.685` | `1.982` | `0.646 (0.019)` | `0.694` | **`0.027`** | `0.557` | `0.813` | `0.0112 / 0.0330` | `0.045` | `2.0e-04` | `118.2` |
| **`254`** | `2,396,008` | **`0.850`** | `1.00` | `0.66` | `0.80` | **`0.90`** | `0.58 / 0.88 / 1.00` | `0.167` | `0.110` | `0.667` | `2.004` | `0.641 (0.019)` | `0.698` | `0.028` | `0.438` | `0.903` | `0.0091 / 0.0318` | `0.036` | `2.0e-04` | `111.0` |
| **`275` (`latest`)** | `2,594,461` | `0.810` | `0.99` | `0.72` | `0.79` | `0.87` | `0.67 / 0.92 / 0.92` | `0.178` | `0.100` | `0.685` | `1.970` | `0.685 (0.018)` | `0.752` | `0.036` | `0.597` | `0.886` | `0.0094 / 0.0345` | `0.077` | `1.8e-04` | `115.5` |
| **`291`** | `2,745,707` | **`0.850`** | `0.98` | `0.67` | `0.87` | `0.89` | `0.67 / 0.92 / 0.92` | `0.184` | `0.099` | `0.666` | `1.930` | `0.626 (0.017)` | `0.700` | `0.030` | `0.545` | `0.876` | `0.0086 / 0.0403` | `0.109` | `1.7e-04` | `106.7` |
| **`299` (final)** | `2,821,114` | `0.770` | `0.97` | `0.70` | `0.83` | `0.88` | `0.67 / 0.92 / 0.92` | `0.182` | `0.110` | `0.650` | `1.955` | `0.672 (0.016)` | `0.742` | `0.033` | `0.534` | `0.810` | `0.0125 / 0.0299` | `0.108` | `1.7e-04` | `113.0` |

*(Pinned anchor refreshes fired cleanly at `upd 100` [`detMean=0.69`] and `upd 200` [`detMean=0.79`, `comp=0.915` locking `best_det.pt`]. Every single `DET_EVAL` from `u25` through `u275` held `micro=0.86` [`24/28`] and `cards=8/8`!)*

| Stage (Updates) | Steps Span (`Δ`) | Duration | Eff. `sps` | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` | `fbc_kl` | `mir_kl` | `bc_aux` | `EV` | `vf / vo_loss` | `pw_brier` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stabilization (`1–50`)** | `0.0k → 471.8k` (`471.8k`) | `3,454.2 s` | `136.6/s` | `0.665` | `0.994` | `0.509` | `0.749` | — | `0.189` | `0.047` | `0.593` | `1.449` | `0.304` | `0.304` | `0.0591` | `0.363` | `0.876` | `0.0129 / 0.0445` | `0.098` |
| **2. Pre-Curriculum Climb (`51–100`)** | `471.8k → 943.6k` (`471.8k`) | `3,750.4 s` | `125.8/s` | `0.711` | `0.968` | `0.613` | `0.787` | — | `0.189` | `0.078` | `0.637` | `1.684` | `0.473` | `0.473` | `0.0412` | `0.472` | `0.893` | `0.0111 / 0.0499` | `0.092` |
| **3. Curriculum Entry (`101–150`)** | `943.6k → 1,414.7k` (`471.1k`) | `4,494.6 s` | `104.8/s` | `0.767` | `0.969` | `0.610` | `0.788` | `0.850` | `0.189` | `0.094` | `0.635` | `1.794` | `0.530` | `0.571` | `0.0345` | `0.474` | `0.891` | `0.0099 / 0.0396` | `0.079` |
| **4. Self-Play Consol. (`151–200`)** | `1,414.7k → 1,886.4k` (`471.7k`) | `4,325.6 s` | `109.0/s` | `0.756` | `0.975` | `0.613` | `0.798` | `0.801` | `0.180` | `0.105` | `0.661` | `1.833` | `0.587` | `0.619` | `0.0335` | `0.473` | `0.895` | `0.0101 / 0.0426` | `0.076` |
| **5. Mid-Anneal (`201–250`)** | `1,886.4k → 2,358.1k` (`471.7k`) | `4,447.6 s` | `106.1/s` | `0.789` | `0.993` | `0.637` | `0.807` | `0.854` | `0.175` | `0.111` | `0.660` | `1.973` | `0.611` | `0.686` | `0.0334` | `0.506` | `0.885` | `0.0097 / 0.0372` | `0.073` |
| **6. Late Climb (`251–299`)** | `2,358.1k → 2,821.1k` (`463.0k`) | `4,428.4 s` | `104.6/s` | **`0.808`** | `0.990` | **`0.682`** | `0.806` | **`0.885`** | `0.170` | `0.100` | `0.687` | `1.973` | `0.647` | `0.710` | **`0.0316`** | `0.507` | `0.872` | **`0.0095 / 0.0329`** | `0.074` |

### 2.4 24-Game Multi-Deck Gauntlet, `SearchTeacher(d=1)`, & `Everlight v15` Diagnostic Benchmark

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults, `0` draws, `0` truncations):

| Opponent | Agent | WR (`det` / `sto` / `det_mir`) | Crown Diff | `@10` Elix % | `p_win` Mean (`det` / `sto` / `mir`) | Anchored Elo (`det` / `sto` / `mir`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random (24g)** | `v14_bc_init` | `100.0% / 95.8% / 95.8%` | `+2.29 / +2.25 / +1.88` | `0.00%` | `0.875 / 0.870 / 0.856` | `1243.5 / 1315.2 / 1257.1` |
|  | `v14_u200_ema` | `100.0% / 100.0% / 100.0%` | `+2.25 / +2.17 / +2.54` | `0.00%` | `0.898 / 0.897 / 0.909` | `1420.9 / 1400.8 / 1420.9` |
|  | `v14_u275_raw` | `100.0% / 100.0% / 100.0%` | `+2.50 / +2.17 / +2.62` | `0.00%` | `0.869 / 0.837 / 0.873` | `1347.2 / 1382.0 / 1420.9` |
|  | `v14_u275_ema` | **`100.0% / 95.8% / 100.0%`** | `+2.42 / +2.12 / +2.54` | `0.00%` | `0.915 / 0.875 / 0.919` | **`1490.8`** `/ 1364.2 / 1400.8` |
| **Scripted (24g)** | `v14_bc_init` | `45.8% / 58.3% / 50.0%` | `+0.04 / +0.17 / +0.21` | `0.00%` | `0.633 / 0.630 / 0.650` | `1243.5 / 1315.2 / 1257.1` |
|  | `v14_u200_ema` | `66.7% /` **`75.0% / 75.0%`** | `+0.46 / +0.62 / +0.75` | `0.01 / 0.00 / 0.01%` | `0.716 / 0.740 / 0.762` | `1420.9 / 1400.8 / 1420.9` |
|  | `v14_u275_raw` | `62.5% / 58.3% / 70.8%` | `+0.25 / +0.21 / +0.58` | `0.00%` | `0.649 / 0.683 / 0.708` | `1347.2 / 1382.0 / 1420.9` |
|  | `v14_u275_ema` | **`79.2%`** `/ 62.5% / 70.8%` | **`+0.88`** `/ +0.46 / +0.62` | `0.01 / 0.00 / 0.01%` | `0.733 / 0.730 / 0.751` | **`1490.8`** `/ 1364.2 / 1400.8` |
| **Teacher (d=0, 24g)** | `v14_bc_init` | `66.7% / 79.2% / 70.8%` | `+0.38 / +0.71 / +0.46` | `0.00%` | `0.729 / 0.761 / 0.732` | `1243.5 / 1315.2 / 1257.1` |
|  | `v14_u200_ema` | **`91.7%`** `/ 79.2% / 83.3%` | **`+1.17`** `/ +1.00 / +0.92` | `0.00%` | `0.854 / 0.785 / 0.824` | `1420.9 / 1400.8 / 1420.9` |
|  | `v14_u275_raw` | `79.2% /` **`91.7% / 87.5%`** | `+0.83 / +0.96 / +1.17` | `0.00%` | `0.749 / 0.694 / 0.731` | `1347.2 / 1382.0 / 1420.9` |
|  | `v14_u275_ema` | **`91.7% / 87.5%`** `/ 83.3%` | `+1.12 / +1.08 / +0.96` | `0.00%` | `0.830 / 0.849 / 0.855` | **`1490.8`** `/ 1364.2 / 1400.8` |
| **Teacher (d=1, 12g)** | `v14_bc_init` | `83.3% / 91.7% / 75.0%` | `+1.25 / +1.17 / +0.83` | `0.02 / 0.00 / 0.02%` | `0.794 / 0.812 / 0.798` | — |
|  | `v14_u200_ema` | **`91.7%`** `/ 91.7% /` **`91.7%`** | `+1.42 / +1.42 / +1.50` | `0.00%` | `0.839 / 0.887 / 0.851` | — |
|  | `v14_u275_raw` | **`91.7% / 100.0% / 91.7%`** | `+1.42 / +1.50 / +1.67` | `0.00%` | `0.838 / 0.807 / 0.831` | — |
|  | `v14_u275_ema` | **`91.7% / 100.0% / 91.7%`** | `+1.33 /` **`+1.67`** `/ +1.33` | `0.00%` | `0.878 / 0.862 / 0.867` | — |
| **Everlight v15 (12g `det`)** | `v14_bc_init` | `0.0%` (`0-12`) | `-1.67` | `0.00%` | `0.552` (`Brier=0.4105`) | — (`38.2` c/g, `5.0` ab/g) |
|  | `v14_u200_ema` | `0.0%` (`0-12`) | `-1.42` | `0.00%` | `0.622` (`Brier=0.4760`) | — (`37.7` c/g, `7.2` ab/g) |
|  | `v14_u275_ema` | **`8.3%`** (`1-11`) | **`-1.33`** | `0.00%` | `0.598` (`Brier=0.3921`) | — (`33.5` c/g, `6.3` ab/g) |

### 2.5 28 Deterministic Tactical Micro-Tests ([`eval/micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `v14_bc_init` (`det` / `sto` / `mir`) | `v14_u200_ema` (`det` / `sto` / `mir`) | `v14_u275_raw` (`det` / `sto` / `mir`) | `v14_u275_ema` (`det` / `sto` / `mir`) | `v13_u300` (`det` / `sto` / `mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | `4/4 / 3/4 / 4/4` | **`4/4 / 4/4 / 4/4`** | `4/4 / 4/4 / 4/4` |
| `B_barb_barrel` (4) | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` | **`3/4 / 3/4 / 3/4`** | `2/4 / 3/4 / 2/4` |
| `C_skeletons_micro` (4) | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | **`4/4 / 4/4 / 4/4`** | `4/4 / 4/4 / 4/4` |
| `D_evo_king_discipline` (3) | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `2/3 / 2/3 / 2/3` | **`3/3 / 3/3 / 3/3`** | `2/3 / 2/3 / 2/3` |
| `E_espirit_reset` (3) | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | **`3/3 / 3/3 / 3/3`** | `3/3 / 3/3 / 3/3` |
| `F_hog_eq_offense` (4) | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` | **`3/4 / 3/4 / 3/4`** | `2/4 / 2/4 / 2/4` |
| `G_mighty_miner_post2025` (4) | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 2/4 / 3/4` | **`3/4 / 3/4 / 3/4`** | `3/4 / 3/4 / 3/4` |
| `H_dual_ability_economy` (2) | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | **`1/2 / 1/2 / 1/2`** | `1/2 / 1/2 / 1/2` |
| **Total (28)** | **`24/28 / 24/28 / 24/28`** | **`24/28 / 24/28 / 24/28`** | `23/28 / 21/28 / 23/28` | **`24/28 / 24/28 / 24/28`** | `21/28 / 22/28 / 21/28` |

- **Failing-Drill Logit Forensics (`v14_u275_ema det`, only `2` reachable failures in `Hog 2.6 EQ`):**
  - `barb_barrel_vs_goblin_barrel` (`own_loss=625<=450`): At step `0`, `Earthquake` (`-7.265`, `P=0.876`) vs `BarbLog` (`-9.216`, `P=0.124`) while `p_wait=1.0`; at step `8`, **`MightyMiner` (`-22.213`, `P=0.9901`)** buried `BarbLog` (`-27.958`, `P=0.0032`). *(Unlike `v13`'s `+14.44` raw logit blowup, logits stayed centered/negative, yet `MM` still heavily outranked `BarbLog` vs Goblin Barrel.)*
  - `eq_spell_finish_low_tower` (`en_dmg=0>=120`): At step `0`, `Skeletons` (`-7.753`, `P=0.6587`) + `ElectroSpirit` (`-8.895`, `P=0.2103`) outranked `Earthquake` (`-9.534`, `P=0.1111`), finishing the short drill window before casting `EQ`.
  - `mighty_miner_latest_copy_ability_retarget` & `dual_ability_champion_plus_hero_control`: structurally impossible in single-deck `Hog 2.6 EQ` (`ab1` never legal; note `sto` actually passed `retarget` on `u200_ema` and `u275_raw`).
  - *(Note `v14_u275_raw` additionally failed `evo_cannon_barrage_defense` [`MM P=0.894` vs `Cannon P=0.065`] and `D_evo_king_discipline`, confirming EMA stabilization protected tactical precision.)*

### 2.6 Head-to-Head Hog 2.6 EQ Mirror Matches (`24` Games Each, `216` Total Games, `0` Faults)

| Matchup | Mode | WR (`W/L/D`) | Crown Diff | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`v14_u275_ema` vs `v14_u200_ema`** | `det` / `sto` / `mir` | **`66.7%` (`16-8`)** / `45.8%` (`11-13`) / `41.7%` (`10-14`) | `+0.46 / +0.00 / -0.12` | `u275_ema` crushed `best_det (u200)` `16-8` in `det` (`+0.46` cd) |
| **`v14_u275_ema` vs `v14_u275_raw`** | `det` / `mir` | `45.8%` (`11-13`) / `41.7%` (`10-14`) | `-0.08 / -0.21` | `u275_raw` (`33` Hog / `51` MM) edged `u275_ema` in mirror while losing `-16.7 pp` vs `Scripted` |
| **`v14_u275_ema` vs `v14_bc_init`** | `det` / `sto` | **`58.3%` (`14-10`) / `83.3%` (`20-4`)** | `+0.17 / +0.71` | Clear RL improvement over Stage-0 BC (`20-4` in `sto`) |
| **`v14_u200_ema` vs `v14_bc_init`** | `det` / `mir` | **`58.3%` (`14-10`) / `62.5%` (`15-9`)** | `+0.21 / +0.25` | Consistent `+8..+12 pp` mirror gain over `bc_init` |

---

## 3. Stage-by-Stage Learning & Behavioral Forensics

### 3.1 Fixed-Probe Card Preferences, Spatial Decomposition, Mirror TV, & Live 300-Play Rollouts

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent`, `tile_H`) on Shared 400-Step Probe & Live 300-Play Rollout vs `ScriptedBot`

| Card (Hog 2.6 EQ) | `v14_bc_init` `P` (`Cent, H_tl`) | `v14_u200_ema` `P` (`Cent, H_tl`) | `v14_u275_raw` `P` (`Cent, H_tl`) | `v14_u275_ema` `P` (`Cent, H_tl`) | Live `det` Plays (`bc / u200 / u275r / u275e`) | Live `u275_ema` `sto` Plays (`held%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Skeletons`** | `0.799 (+1.58, 1.02)` | `0.795 (+1.22, 1.33)` | `0.672 (+0.60, 2.18)` | `0.749 (+0.97, 1.46)` | `54 / 55 / 49 / 54` | `54` |
| **`HogRider`** | `0.724 (+2.49, 0.74)` | `0.663 (+2.01, 1.14)` | `0.497 (+1.18, 1.66)` | **`0.638 (+1.82, 1.43)`** | `30 / 24 / 33 /` **`25`** | **`30`** (`86.8% det / 82.5% sto`) |
| **`Firecracker`** | `0.595 (+1.12, 0.61)` | `0.550 (+0.92, 0.93)` | `0.533 (+0.74, 1.48)` | `0.530 (+0.84, 1.10)` | `35 / 45 / 45 / 40` | `39` |
| **`ElectroSpirit`** | `0.520 (+0.61, 1.26)` | `0.473 (+0.32, 1.34)` | `0.438 (+0.09, 2.24)` | `0.451 (+0.22, 1.44)` | `57 / 58 / 56 / 53` | `55` |
| **`Earthquake`** | `0.413 (+0.52, 0.79)` | `0.394 (+0.24, 0.91)` | `0.369 (+0.13, 1.63)` | **`0.385 (+0.18, 1.04)`** | `38 / 14 / 17 /` **`28`** | **`27`** (`85.1% det / 86.6% sto`) |
| **`MightyMiner`** | `0.275 (+0.19, 0.40)` | `0.399 (+0.73, 0.84)` | `0.605 (+1.47, 1.62)` | `0.483 (+1.05, 0.97)` | `32 / 47 / 51 / 43` | `41` |
| **`Cannon`** | `0.210 (-0.18, 0.59)` | `0.191 (-0.30, 0.84)` | `0.206 (-0.21, 1.52)` | `0.189 (-0.30, 0.91)` | `42 / 48 / 36 / 41` | `39` |
| **`BarbLog`** | `0.050 (-1.56, 1.07)` | `0.101 (-1.00, 1.49)` | `0.160 (-0.64, 2.41)` | **`0.132 (-0.82, 1.72)`** | `12 / 9 / 13 /` **`16`** | **`15`** (`93.1% det / 93.8% sto`) |

*Hand-slot balance `[s0, s1, s2, s3]` in live 300-play `det` rollouts:* `v14_bc_init`: `[65, 76, 77, 82]` · `v14_u200_ema`: `[51, 63, 71, 115]` · `v14_u275_raw`: `[61, 55, 83, 101]` · **`v14_u275_ema`: `[71, 67, 79, 83]`** (`sto`: `[85, 73, 66, 76]`).

#### Shared 400-Step Probe: `P(PLAY)` by Elixir & Threat, Spatial Decomposition, Mirror TV, & `AB0`

| Checkpoint | `[0,3)` | `[3,5)` | `[5,7)` | `[7,9)` | `threat_Y / N` | `P(AB0\|leg)` | `conv / prior / tot std` | `top1_p / H_tl` | `mir_tv (T / S / Tl)` | `Left%` (live) | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v13_u300`** *(ref)* | `0.033` | `0.197` | `0.213` | `0.282` | `0.275 / 0.105` | `0.070` | `1.82 / 2.21 / 2.65` | `0.431 / 2.248` | `(0.0047, 0.0072, 0.1239)` | `60.3%` | `26 / 100.0% / 19.5 / 7.7%` |
| **`v14_bc_init`** | `0.063` | `0.169` | `0.143` | `0.220` | `0.376 / 0.068` | `0.041` | `4.32 / 3.48 / 4.64` | `0.624 / 1.187` | `(0.0026, 0.0140, 0.2400)` | `56.7%` | `29 / 27.6% / 18.3 / 3.4%` |
| **`v14_u200_ema`** | `0.071` | `0.210` | `0.143` | `0.174` | `0.398 / 0.084` | `0.087` | `3.47 / 3.05 / 3.81` | `0.601 / 1.373` | `(0.0046, 0.0087, 0.1414)` | `57.7%` (`63.7% sto`) | `53 / 43.4% / 18.3 / 13.2%` |
| **`v14_u275_raw`** | `0.061` | `0.180` | `0.150` | `0.224` | `0.368 / 0.074` | `0.061` | `2.48 / 2.42 / 2.89` | `0.483 / 2.046` | `(0.0034, 0.0080, 0.1119)` | `65.0%` | `49 / 30.6% / 20.1 / 0.0%` |
| **`v14_u275_ema`** | `0.071` | `0.224` | `0.143` | `0.164` | `0.397 / 0.090` | `0.101` | `3.19 / 2.86 / 3.56` | `0.570 / 1.522` | `(0.0053, 0.0098, 0.1186)` | `59.7%` (`40.7% sto`) | `55 / 54.5% / 18.6 / 12.7%` |

*(Placement geometry in live `det` `v14_u275_ema`: `Cannon` `9.9/0%`, `MightyMiner` `11.8/70%`, `Firecracker` `7.6/42%`, `HogRider` `14.5/100%`, `Earthquake` `21.5/100%`, `BarbLog` `14.8/88%`, `Skeletons` `11.8/76%`, `ElectroSpirit` `11.2/72%`.)*

### 3.2 Stage-by-Stage Learning Narrative (`Stage 0 → Stage 6`)

1. **Stage 0 — Crisp `2.47M` BC Warm-Start (`upd 0`):** `v14_bc_init` started at `24/28` across all 3 micro-test modes, `1243.5 det / 1315.2 sto` Elo (`83.3% det / 91.7% sto` vs `d=1`), crisp `conv_std=4.32` (`H_tile=1.187`), and balanced live plays (`30 Hog, 38 EQ, 12 Log, 42 Can`), though with strong Stage-0 spatial asymmetry (`mir_tv_tile=0.2400`) and a weak `BarbLog` prior (`P=0.050, -1.56`).
2. **Stage 1 — Early Stabilization (`upd 1–50`, `0 → 471.8k` steps):** DDP ran at `136.6/s` (`24` envs/rank, `max_frames_per_microbatch=512`), `mir_kl` fell `0.124 → 0.047`, `WR_S` rose `0.46 → 0.57`, `WR_T` rose to `0.79`, and `detD1` hit `1.00` (`12-0`) by `upd 50`. Unlike `v13`, `bc_aux_loss` stabilized smoothly at `0.363` mean.
3. **Stage 2 — Pre-Curriculum Climb (`upd 51–100`, `471.8k → 943.6k` steps):** `WR100` rose to `0.710`, `WR_S` reached `0.62`, `detD1` stayed `0.92–1.00`, and `upd 100` fired the first pinned anchor refresh (`detMean=0.69`, `comp=0.863`).
4. **Stage 3 — Curriculum Entry (`upd 101–150`, `943.6k → 1,414.7k` steps):** Adding `search_d0 35% + self_snapshot 25%` lowered `eff_sps` (`125.8 → 104.8/s`), while `WR_SF` launched at `0.850` and `WR100` jumped to `0.800` (`u125`). Meanwhile `bc_aux_loss` remained flat (`0.474`), preventing `v13`'s `u125` spell collapse.
5. **Stage 4 — Self-Play Consolidation & `best_det` Lock (`upd 151–200`, `1,414.7k → 1,886.4k` steps):** At **`upd 200`**, `EV` peaked at **`0.942`**, `pw_brier` bottomed at **`0.029`**, and `DET_EVAL` hit `0.71 S / 0.88 T0 / 1.00 D1` (`comp=0.915`, `173` Hog / `129` EQ / `102` Log in 60 games), locking `best_det.pt` and firing the second pinned anchor refresh.
6. **Stage 5 — Mid-Anneal Spell & Elo Climb (`upd 201–250`, `1,886.4k → 2,358.1k` steps):** `WR100` climbed to `0.840` (`WR_S` peaked at `0.740` at `u224`; `detT=0.96, detD1=1.00` at `u225`), `mir_kl` fell to `0.027`, and `bc_kl` / `fbc_kl` reached `0.646 / 0.694` as the policy strengthened its `MightyMiner` (`P: 0.275 → 0.483`) and `BarbLog` (`P: 0.050 → 0.132`) priors.
7. **Stage 6 — Post-Anneal Peak & `u300` Crash (`upd 251–299`, `2,358.1k → 2,821.1k` steps):** `WR100` peaked at **`0.850` (`u254` & `u291`)**, Stage 6 averaged `0.808 WR100` / `0.682 WR_S` / `0.885 WR_SF` / `0.0095 vf` / `0.0329 vo`, and **`v14_u275_ema`** achieved `1490.8 det` Elo (`79.2%` Scripted, `91.7%` d0, `91.7–100.0%` d1), beat `u200_ema` `16-8` in `det`, passed all three card-balance gates (`25/28/16`), and won its first game vs `Everlight v15` (`8.3%`) right before `upd 300` deadlocked on lazy `Everlight` process spawning.

### 3.3 Full-Match Deterministic Replay Forensics ([`runs/replays/`](../runs/replays/))

| Replay (`decision_ticks=10, fast_chain=1`) | Matchup | Outcome (`Time`) | Plays / `AB0` | Mean Elix (`@10%`) | `Left%` | Card Breakdown (`Hog, EQ, MM, FC, Can, Log, Sk, ES`) | `v_obs` (`start → end`) | `p_win` (`start → end`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| [`kaggle_v14_u275_ema_vs_scripted_s10000`](../runs/replays/kaggle_v14_u275_ema_vs_scripted_s10000.analysis.json) | `u275_ema` vs `hog_26_musk` | `0-1 L` (`309.9s`) | `77` / `11` | `3.31` (`0.0%`) | `15.6%` | `Hog 9, EQ 4, MM 12, FC 11, Can 10, Log 3, Sk 14, ES 14` | `+0.358 → +0.277` | `0.801 → 0.541` |
| [`kaggle_v14_u275_ema_vs_scripted_s10001`](../runs/replays/kaggle_v14_u275_ema_vs_scripted_s10001.analysis.json) | `u275_ema` vs `xbow_30` | **`2-1 W`** (`310.9s`) | `79` / `11` | `3.13` (`0.0%`) | `67.1%` | `Hog 6,` **`EQ 14`**, `MM 8, FC 6, Can 11,` **`Log 7`**, `Sk 14, ES 13` | `+0.420 → +0.804` | `0.858 → 0.994` |
| [`kaggle_v14_u275_ema_vs_teacher_s10000`](../runs/replays/kaggle_v14_u275_ema_vs_teacher_s10000.analysis.json) | `u275_ema` vs `Teacher_d0` | **`1-0 W`** (`308.6s`) | `75` / `15` | `3.55` (`0.0%`) | `24.0%` | `Hog 11, EQ 3, MM 12, FC 9, Can 10, Log 2, Sk 14, ES 14` | `+0.358 → +0.921` | `0.801 → 0.998` |
| [`kaggle_v14_u200_ema_vs_scripted_s10000`](../runs/replays/kaggle_v14_u200_ema_vs_scripted_s10000.analysis.json) | `u200_ema` vs `hog_26_musk` | **`1-0 W`** (`309.2s`) | `79` / `12` | `3.22` (`0.0%`) | `68.4%` | `Hog 7, EQ 3, MM 13, FC 12, Can 11, Log 1, Sk 16, ES 16` | `+0.326 → +0.688` | `0.785 → 0.929` |
| [`kaggle_v14_u200_ema_vs_scripted_s10001`](../runs/replays/kaggle_v14_u200_ema_vs_scripted_s10001.analysis.json) | `u200_ema` vs `xbow_30` | `0-1 L` (`184.1s`) | `37` / `6` | `2.94` (`0.0%`) | `100.0%` | `Hog 3, EQ 2, MM 4, FC 5, Can 6, Log 3, Sk 7, ES 7` | `+0.402 → -0.826` | `0.837 → 0.033` |
| [`kaggle_v14_u200_ema_vs_teacher_s10000`](../runs/replays/kaggle_v14_u200_ema_vs_teacher_s10000.analysis.json) | `u200_ema` vs `Teacher_d0` | **`1-0 W`** (`184.1s`) | `40` / `5` | `3.57` (`0.0%`) | `17.1%` | `Hog 5, EQ 0, MM 6, FC 5, Can 5, Log 0, Sk 7, ES 7` | `+0.326 → +0.855` | `0.785 → 0.996` |

*(Summary: Against `xbow_30` (`s10001`), `u275_ema` adapted dynamically with **`14` `Earthquake`s + `7` `BarbLog`s** to win `2-1` in OT (`u200_ema` only cast `2` `EQ` and lost `0-1`), and across all 6 replays `v14` kept `0.0%` `@10` elixir freeze and `0` faults.)*

---

## 4. Detailed RL & Policy Diagnosis + Weight Drift

### Diagnosis 1 — Why Stratified Multi-Epoch `bc_aux` Completely Cured Spell Whack-a-Mole
Decoupling `extract_bc_aux_chunks` ([`training/bc_warmstart.py:813-930`](../training/bc_warmstart.py#L813-L930)) into explicit `40%` spell + `20%` win-con/building quotas (`52` `EQ`, `53` `BarbLog`, `58` `Cannon`, `35` `HogRider` post-burn-in plays) and running `_compute_bc_aux_loss` on every epoch (`bc_aux_all_epochs=true`, `3×` cadence vs `v13`) stopped `MightyMiner + HogRider` from crowding out spells (`bc_aux_loss` stayed `0.44–0.60` through `u299`, `v14_u275_ema det` hit `Hog=25, EQ=28, Log=16`, and `barb_barrel_vs_musketeer` + `eq_hit_cannon_and_tower` + `evo_cannon_barrage_defense` all passed). **However**, `v14_u275_ema` still lost `barb_barrel_vs_goblin_barrel` (`MM P=0.990` vs `Log P=0.003` at step 8) and `eq_spell_finish_low_tower` (`Skel P=0.659, ES P=0.210` vs `EQ P=0.111`) because Phase-1 opponents (`ScriptedBot`/`SearchTeacher d=0`) rarely force `Log`-on-`GoblinBarrel` or `EQ`-spell-cycle finishes.

### Diagnosis 2 — `ema_decay = 0.995` Lagged Too Far Behind `raw` (`10.5%` Trunk Divergence, `25.2%` Residual Early Weight)
Because `ema_decay=0.995` has a half-life of `138` updates (`0.995^275 = 0.252`), `v14_u275_ema` still carries `~25%` of `upd 0–50` early weights and diverges `9.65–10.50%` from `v14_u275_raw` across `res_blocks`, `gru`, and `head_slot`. That created a split personality:
- `v14_u275_ema` had cleaner spatial/tactical stability (`Scripted 79.2% vs 62.5%`, `micro 24/28 vs 23/28`, `H_tile=1.522 vs 2.046`, `EQ 28 vs 17`),
- while `v14_u275_raw` had sharper aggression (`MightyMiner` `P=0.605` vs `0.483`, `AB0 own_waste=0.0%` vs `12.7%`, `mir_tv_tile=0.1119` vs `0.1186`) and beat `u275_ema` `13-11 det / 14-10 mir` in Hog mirror. Adding bias-corrected warmup (`min(decay, (1 + t) / (10 + t))`) and reducing `ema_decay` from `0.995 → 0.990` keeps EMA's variance-reduction benefit without anchoring 25% to Stage-0/1 weights.

### Diagnosis 3 — `p_win` Phase-1 Calibration Bias & Opponent-Tier Conditioning Gap
Across our Gauntlet and `Everlight` diagnostics, `p_win_mean` tracked Phase-1 base rates rather than opponent difficulty:
- Against `Everlight v15`, `u275_ema` predicted **`p_win = 0.598`** (`u200_ema`: `0.622`) despite winning **`8.3%` (`1-11`)** (`Brier = 0.3921`), and against `ScriptedBot` it predicted `0.73–0.75` (`sto`/`mir` actual WR `62.5%–70.8%`). Because `critic_obs` / `p_win_head` sees only public state without an opponent-strength context during Phase 1 (`WR_overall ≈ 75–81%`), its baseline prior starts at `~0.75–0.85` even against `Everlight`. Introducing `Everlight` + `search_d1` in Phase 2 (`upd >= 300`) and adding `p_win` label smoothing (`0.05`) / temperature scaling will directly calibrate `p_win` on hard opponents.

### Diagnosis 4 — Spatial Mirror Residual (`mir_tv_tile = 0.1186`) & `det` vs `sto` Gap
Reverting `mirror_kl_tile_weight` (`0.40 → 0.30`) and Stage-0 mirror (`0.015 / 0.25`) restored crisp spatial peaks (`conv_std: 1.82 → 3.19`, `H_tile: 2.25 → 1.52`) while lowering `mir_kl` (`0.046 → 0.0316`). Yet `mir_tv_tile` remained `0.1186 > 0.10` (`Left%=59.7% det / 40.7% sto`), and `u275_ema` showed a `+16.7 pp` `det > sto` gap on `ScriptedBot` (`79.2% vs 62.5%`) and `-8.4 pp` `det_mir < det` on `ScriptedBot` (`70.8% vs 79.2%`, while `det_mir` improved `u200_ema` `+8.3 pp`). Exact flip-equivariant averaging inside `tile_conv` or raising `mirror_kl_tile_weight` modestly (`0.30 → 0.35`) with `mirror_kl_tile_peak_weight=0.15` can close `mir_tv_tile < 0.10` without blurring `H_tile`.

### Diagnosis 5 — Why `v14_u275_ema` Scored `8.3%` (`1-11`) vs `Everlight v15` (`17.42M`)
Zero `Everlight` games had been played through `u299`! Even so, `v14` progressed monotonically (`0-12` `cd=-1.67` at `bc_init` → `0-12` `cd=-1.42` at `u200` → **`1-11` `cd=-1.33`** at `u275_ema`). Against `Everlight`'s tighter elixir-advantage punish and multi-lane split pressure, `u275_ema` still leaks `12.7%` `AB0` on its own half (`mean_y=18.6`) and faces unseen meta archetypes (`Log Bait`, `LavaLoon`, `RoyalGiant`) at `17.42M`-param precision—precisely why Phase-2 `everlight` sparring (`0.15 → 0.35`) is essential.

### Module Parameter Drift & Adam Diagnostics (`bc_init → u200_ema → u275_raw → u275_ema`, `uncovered == []`)

| Module Group | Params | `bc_init` Norm | Drift `bc→200e` | Drift `bc→275r` | Drift `bc→275e` | Drift `200e→275e` | `raw ↔ ema` (`u275`) | Adam `grad_rms` (`u275`) | Audit Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `encoders` | `180,652` | `34.665` | `5.11%` | `13.07%` | `7.10%` | `2.58%` | `6.89%` | `0.002880` | Healthy, tighter than `v13` (`7.72%`) |
| `spatial_stem` | `93,120` | `19.147` | `6.32%` | `16.59%` | `8.78%` | `3.34%` | `9.24%` | `0.005583` | Strong spatial feature adaptation |
| `res_blocks` | `1,224,224` | `67.339` | `7.68%` | `19.80%` | `10.74%` | `3.89%` | `10.43%` | `0.000901` | Smooth trunk learning; `raw↔ema` lag visible |
| `gru` | `689,664` | `50.029` | `7.66%` | `20.09%` | `10.85%` | `4.03%` | `10.50%` | `0.000333` | Stable recurrent dynamics |
| `head_type` | `22,276` | `19.146` | `4.38%` | `10.95%` | `6.19%` | `2.17%` | `5.46%` | `0.002234` | `0.00–0.01%` `@10` freeze |
| `head_slot` | `51,201` | `18.726` | `8.03%` | `19.63%` | `11.11%` | `3.80%` | `9.65%` | `0.002399` | Well-regularized (`Hog=25, EQ=28, Log=16`) |
| `head_tile_conv` | `22,177` | `14.403` | `5.62%` | `14.57%` | `7.87%` | `2.87%` | `7.76%` | `0.005922` | Crisp spatial sharpness (`conv_std=3.19`) |
| `head_tile_prior` | `2,364` | `9.942` | `3.07%` | `7.36%` | `4.19%` | `1.38%` | `3.69%` | `0.003564` | Symmetric basis stable (`0.5×` LR scale) |
| `critic_v_full` | `112,979` | `27.255` | `7.00%` | `17.40%` | `9.83%` | `3.18%` | `8.23%` | `0.002604` | Clean CTDE critic (`EV=0.87–0.94, vf=0.0095`) |
| `critic_v_obs` | `50,049` | `23.622` | `7.41%` | `18.59%` | `10.45%` | `3.53%` | `8.84%` | `0.004965` | Well calibrated (`vo_loss=0.0329`) |
| `critic_p_win` | `21,185` | `20.682` | `7.27%` | `17.82%` | `10.11%` | `3.41%` | `8.49%` | `0.015933` | Highest `grad_rms`; ready for Phase-2 `Everlight` labels |

---

## 5. Actionable RL, Policy & Infrastructure Improvement Plan

### Priority 0 (Mandatory Before Any Phase-2 Launch) — Fix Both `Everlight` Bugs & Kaggle Wall-Clock Budgeting
1. **Fix Multithreaded `os.fork()` Deadlock, Env Leakage, & `stderr` Pipe in [`teachers/fl_royale_adapter.py:1046-1072`](../teachers/fl_royale_adapter.py#L1046-L1072) + [`training/ppo_learner.py`](../training/ppo_learner.py):**
   - **Pre-JVM Eager Start (`ppo_learner.py`):** Construct/start `FirstLightBatchedPolicyOpponent` **before** `VectorBattle` (`JPype`) and `torch_dist.init_process_group()` (`NCCL`) initialize if `"everlight"` appears anywhere in `opponent_mix` or `opponent_curriculum` (or check `everlight` readiness before the training loop).
   - **`posix_spawn`-Safe Subprocess Launch (`fl_royale_adapter.py`):** Avoid `os.fork()` fallback by passing `close_fds=False` (or keeping `cwd=None` and passing `PYTHONPATH` + script path without changing cwd, or using a `multiprocessing.get_context("spawn")` launcher) and strip DDP variables (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`, `TORCHELASTIC_*`, `NCCL_*`) from `env`. Redirect `stderr` to `subprocess.DEVNULL` or a rolling log file (never an undrained `PIPE`).
   - **VRAM Safety on 2x T4 (`configs/phase2_hog26_2p4m.yaml`):** Set `everlight_device: "cpu"` (batched 12-env `fl_batch_server.py` on CPU avoids competing for 15 GB T4 VRAM against 5 resident `2.51M` models; or pin a single shared `everlight` server on `cuda:1` via Rank 0 RPC if CPU latency proves >30 ms/step).
2. **Fix Missing `model_subcell_offset` in [`CrforgeToFirstLightAdapter.build_observation()`](../teachers/fl_royale_adapter.py#L763-L766):**
   - When `meta.building_footprint is not None`, always emit `"model_subcell_offset": [0.5 if int(w) % 2 == 0 else 0.0, 0.5 if int(h) % 2 == 0 else 0.0]` (`[0.0, 0.0]` for `3×3`, `[0.5, 0.5]` for `2×2`), matching [`FirstLight_CR/native_runner/battle_env.py:2214`](../third_party/FirstLight_CR/native_runner/battle_env.py#L2214).
   - Add a regression unit test in [`tests/test_fl_royale_adapter.py`](../tests/test_fl_royale_adapter.py) verifying that Everlight plays a stationary building (`Cannon` / `Tesla`) through `FirstLightBatchedPolicyOpponent` with zero `decoding.py` errors.
3. **Align Kaggle Wall-Clock Budget & Checkpointing (`configs/phase2_hog26_2p4m.yaml` / `training/ppo_learner.py`):**
   - Keep `max_wall_minutes: 600.0` (`10.0 h`, safe margin under Kaggle's `12 h` limit) and add `ROYALE_RESUME=1` multi-session continuation (`upd 275 → 450` in Session 2, `450 → 600+` in Session 3).

### Priority 1 (RL & Policy Modifications for Phase 2)
1. **Bias-Corrected EMA Warmup (`ema_decay: 0.995 → 0.990` with `min(decay, (1 + step)/(10 + step))` in [`training/ppo_learner.py:1340-1353`](../training/ppo_learner.py#L1340-L1353)):** Eliminates the `25.2%` ghost weight from Stage 0–1 while retaining EMA's `+16.7 pp` `ScriptedBot` / `+1` micro-test stability gain.
2. **Smooth Phase-2 `everlight` Curriculum Ramp & PFSP Weighting:**
   - Replace the step jump `everlight: 0.0 → 0.15` at `u300` with a staged ramp (`u300`: `everlight 0.10, search_d1 0.15, search_d0 0.25, scripted 0.15, self_snapshot 0.30, random 0.05`; `u450`: `everlight 0.25, search_d1 0.15, search_d0 0.20, scripted 0.10, self_snapshot 0.25, random 0.05`) so `p_win`, `v_full`, and `v_obs` adapt smoothly to `Everlight` losses (`8.3%` baseline) without destabilizing policy gradients.
   - Maintain **`bc_aux_coef_end: 0.025`** + **`frozen_bc_kl_coef: 0.025`** (`bc_aux_all_epochs: true`) throughout Phase 2 so `Everlight` pressure sharpens spell timing (`EQ` vs buildings, `BarbLog` vs Goblin Barrel / Princess) rather than collapsing cards.
3. **`p_win` Calibration & `AB0` Own-Side Discipline:** Add `0.05` target smoothing to `p_win` BCE in [`training/ppo_learner.py:1994-1997`](../training/ppo_learner.py#L1994-L1997) so `p_win` avoids `0.85+` overconfidence during Phase-2 opponent shifts, and monitor `AB0 own_waste%` (`12.7%` in `u275_ema` vs `0.0%` in `u275_raw`) once `ema_decay` warms up cleanly.
4. **Tighten Spatial Symmetry Without Blur (`mir_tv_tile: 0.1186 → < 0.10`):** Increase `mirror_kl_tile_peak_weight` (`0.10 → 0.15`) and `mirror_kl_tile_weight` (`0.30 → 0.35`), keeping `conv_std >= 2.8` and `H_tile <= 1.8`.

### Summary `v13 → v14 → Proposed v14b (Resume)` Diff Table

| Parameter / Mechanism | `v13` (642k Smoke) | `v14` (`u275` Audited) | Proposed `v14b` (Patched Resume `u275 → 600`) | Target Effect |
| :--- | :---: | :---: | :---: | :--- |
| `FirstLightBatchedPolicyOpponent` spawn & env | N/A | Lazy mid-rollout `os.fork()`, leaked DDP env, `stderr=PIPE` | **Pre-JVM eager start + `close_fds=False` + clean env + `DEVNULL`/`log` stderr** | Eliminates `upd 300` NCCL hang completely |
| `CrforgeToFirstLightAdapter` building mask | N/A | Missing `model_subcell_offset` | **Emit `model_subcell_offset` (`0.0`/`0.5`)** + building regression test | Fixes `decoding.py:757` anchor crash |
| `everlight_device` | N/A | `"auto"` (`cuda:0/1`, 2nd context) | **`"cpu"`** (or single shared GPU server) | Prevents 15 GB T4 VRAM contention with 5 models |
| `ema_decay` / schedule | None | `0.995` (fixed, `25.2%` lag at `u275`) | **`0.990` + warmup `min(decay, (1+t)/(10+t))`** | Closes `10.5%` `raw↔ema` trunk lag |
| `mirror_kl_tile_weight` / `peak_weight` | `0.40` / `0.10` | `0.30` / `0.10` (`mir_tv=0.1186`) | **`0.35` / `0.15`** | Pushes `mir_tv_tile < 0.10` without `v13` blur |
| Phase-2 `everlight` ramp (`u300` / `u450`) | None | `0.15` at `u300` (`0.35` at `u600`) | **`0.10` at `u300`, `0.25` at `u450`** + `p_win` `0.05` smoothing | Smooth critic calibration & steady `Everlight` WR climb |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Fix P0 `Everlight` Bugs + `v14b` RL Tweaks, & RESUME `v14` from `latest.pt` (`upd 275 → 600`) [RECOMMENDED]** | `v14_latest.pt` (`upd 275`, `2.59M` steps, `2.51M` params, `snapshot_pool=12`, full `optimizer` / `ema` / `anchor` / `frozen_bc` / `bc_aux_chunks_v14.pt`) | **~7–8 h** (`1` Kaggle session to `~u550–600`) | **Strongest & highest-ROI choice:** Unlike `v13` (wrong `642k` scale + collapsed spells), `v14` at `u275` is **already** the `2.51M` production backbone, cleared ALL 3 card gates (`Hog=25, EQ=28, Log=16`), hit `24/28` micro-tests (`24/26` reachable), hit `1490.8` `det` Elo (`79.2%` Scripted, `91.7%` d0, `91.7–100%` d1), already took `8.3%` off `Everlight v15`, and stopped **right at `u275`** (25 updates before Phase 2 starts!). `try_resume()` cleanly restores every state dict + `bc_aux_chunks`. Saves `~7 h` of Stage-0/1 compute. |
| **Option B: Start Completely Fresh `v15` (`upd 0 → 600`)** | Fresh `bc_init` (`upd 0`) | **~14+ h** (`2` Kaggle sessions) | **Unnecessary waste of ~7 h GPU quota:** Only justified if changing model architecture (`channels/gru_dim`) or `ObsEncoder` features. `v14` `u275` already achieved every Phase-1 exit gate except `mir_tv < 0.10` (`0.1186`), which can be finished during `u275 → 600`. |
| **Option C: Warm-Start `init_checkpoint` from `v14_u275_ema` (`upd 0` Fresh Optimizer)** | `v14_u275_ema` weights only | **~7–8 h** | **Suboptimal vs Option A:** Discards `12` PFSP `self_snapshot` opponents (`games=1148`), resets `optimizer_state` Adam second moments (`v_t`), and resets `bc_kl` / `lr` schedules back to `upd 0` (`3e-4`) causing unnecessary early policy shock. |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh: RESUME `v14` FROM `latest.pt` (`upd 275`) AFTER FIXING THE TWO P0 `Everlight` BUGS (Option A).**
   - `v14` is in dramatically better shape than `v13` was: it runs the `2.51M` Backbone A, already balanced `HogRider` (`25`), `Earthquake` (`28`), and `BarbLog` (`16`) with `24/28` micro-tests and `91.7–100%` vs `SearchTeacher(d=1)`. Re-running `upd 0 → 275` from scratch would burn ~7 hours of Kaggle T4 quota to re-learn what `latest.pt` already holds cleanly.
2. **Ordered Action Plan:**
   1. **Patch P0 `Everlight` Bugs (`teachers/fl_royale_adapter.py`, `training/ppo_learner.py`, `tests/test_fl_royale_adapter.py`):**
      - Add `"model_subcell_offset"` for stationary buildings in `CrforgeToFirstLightAdapter.build_observation()`.
      - Spawn `FirstLightBatchedPolicyOpponent` **before** `VectorBattle` / `torch_dist` initialization when `"everlight"` is in `opponent_mix` or `opponent_curriculum`; strip DDP env vars; use `posix_spawn`-safe launch (`close_fds=False` / no `cwd` `fork()` hazard); redirect `stderr` to `DEVNULL` or a log file.
      - Add a unit test in `tests/test_fl_royale_adapter.py` confirming Everlight plays `Cannon`/`Tesla` cleanly in a batched multi-session match under `VectorBattle`.
   2. **Apply `v14b` RL & Pacing Refinements (`configs/phase2_hog26_2p4m.yaml`, `training/ppo_learner.py`):**
      - Set `everlight_device: "cpu"` (benchmarking CPU vs GPU latency locally first), `ema_decay: 0.990` with bias-corrected warmup, staged `everlight` ramp (`0.10` at `u300`, `0.25` at `u450`), `mirror_kl_tile_weight: 0.35` / `peak_weight: 0.15`, `p_win` `0.05` smoothing, and `max_wall_minutes: 600.0`.
   3. **Local Multi-Rank / Everlight Verification (~5 min):**
      - Run `pytest` (including the new building-play Everlight test) and a local 2-rank `gloo` / `Everlight`-enabled 2-update `--resume` dry run on `latest.pt` crossing the `upd 300` curriculum boundary cleanly.
   4. **Resume Kaggle Run (`ROYALE_RESUME=1`, `upd 275 → 600`):**
      - Seed `runs/phase2_hog26_2p4m_v14/latest.pt` (from HF `royaleengine/phase2_hog26_2p4m_v14`) and run Phase 2 sparring against `Everlight v15` + `SearchTeacher(d=1)` + PFSP self-play, auditing the `upd 450` and `upd 600` checkpoints for `Everlight` win-rate progression (`8.3% → >= 35–50%`), `barb_barrel_vs_goblin_barrel` recovery, and `mir_tv_tile < 0.10`.
