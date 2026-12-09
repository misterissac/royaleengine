# RoyaleEngine Kaggle `phase1_smoke_v11` Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-09  
**Audited Run:** `phase1_smoke_v11` (git commit `574561a`, executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json) on **2x Nvidia Tesla T4 DDP**, 4 vCPUs; synced to Hugging Face `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v11`, final sync `2026-12-08T20:23:01Z`; Kaggle worker status reported `CANCEL_ACKNOWLEDGED` with an empty Kaggle output directory, while HF artifacts verify all `300/300` updates completed and synced cleanly with `metrics.jsonl` SHA-256 prefix `d52782dca70580ef`, `manifest.json`, `bc_init.pt`, `best_det.pt` [`upd 75`], and tarballs for `upd 210` [`001320397`], `upd 220` [`001383856`], and `upd 300` [`001887248`])  
**Comparison Baselines:** [`phase1_smoke_v10`](kaggle_v10_audit_report.md) (`v10_bc_init`, `v10_upd290` [`1518.8` Elo], `v10_latest` [`1465.4` Elo]), [`phase1_smoke_v9`](kaggle_v9_audit_report.md) (`v9_upd480`, `v9_upd500`), [`phase1_smoke_v8`](kaggle_v8_audit_report.md) (`v8_upd500`), `SearchTeacher(depth=0/1)`  
**Model Preset:** Compact `DilatedResNetGRU` (`642,136` total parameters = `601,984` trainable + `40,152` `card_stats` buffer, `103` tensors, `encoder_version: v3.0`; **2x T4 DDP**, `32` total envs / `4` threads, `steps_per_rollout=192`, `num_minibatches=2` per rank, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `300 / 300` updates · `1,887,248` env steps · `11,905.24 s` (`3.31 h` PPO) · **`158.5` effective decisions/s** (`131.7–224.0/s`, mean `176.8/s`) · `4,888` episodes (`3,291W / 1,597L / 0D / 0T / 0 faults`, **`67.33%`** overall training WR vs `v10`'s `70.29%`)

---

## Executive Summary

**Telemetry & Artifact Status:** Although Kaggle returned `KernelWorkerStatus.CANCEL_ACKNOWLEDGED` with no local kernel output files, all `300` PPO updates completed and synced to Hugging Face (`misterissac/royaleengine-ckpts/royaleengine/smoke_v11`, `metrics.jsonl` `300` rows, SHA-256 prefix `d52782dca70580ef`) with `0` faults, `0` draws, and `0` truncations across `4,888` training episodes (`67.33%` training WR vs `v10`'s `70.29%`).

**Headline Verdict — Partial Fix, Overall Policy Regression vs `v10` (HOLD Next-Phase Promotion):** `v11` successfully solved three targeted `v10` diagnostics—restoring critic **`EV` (`0.772 → 0.9211`)**, reviving **`Earthquake` (`0 → 34/300`)** and **`BarbLog` (`4 → 30/300`)** live plays, hitting a record **`24/28`** on [`micro_tests.py`](../eval/micro_tests.py) (`u210`), and cutting initial `bc_init` mirror asymmetry (`mir_tv_tile: 0.352 → 0.095`). However, **two newly introduced `v11` mechanisms (`peak_weight=0.5` mirror MSE and unannealed, play-biased `bc_aux`) degraded spatial sharpness, elixir discipline, and H2H strength**, causing `v11_latest (u300)` to lose **every cross-version H2H mirror series against `v10`, `v9`, and `v8`** (`25.0%–45.8%`) and even lose `25.0%` (`6–18`) to its own `u75` checkpoint:

1. **Unscaled `peak_weight = 0.5` Mirror MSE Severely Blurred `tile_conv` (`H_tile: 1.75 → 2.72–3.16`, Failing `<= 2.4`):** In [`training/bc_warmstart.py:67-105`](../training/bc_warmstart.py#L67-L105), `masked_centered_logit_mse` combines `uniform_mse` (normalized by `1 / n_legal`, `~1/300`) with `peak_mse = 0.5 * sum(p_mix * diff^2)` (`~75×` larger per-tile gradient on peak tactical tiles). Starting from `v11_bc_init`, `conv_std` halved (`5.45 → 2.65`) and `H_tile` jumped `+0.966` nats (`1.452 → 2.418`), crashing `v11_bc_init sto` to `1178.7` Elo (`29.2%` Scripted). During PPO, `conv_std` collapsed to `1.71` (`H_tile = 3.156`) at `u75` and ended at `H_tile = 2.717` (`2.707` logged), widening `u300` `det-vs-sto` to **`+150.2` Elo (`1465.4` vs `1315.2`)**, dropping `u300 det_mir` **`-101.2` Elo below `det` (`1364.2` vs `1465.4`)**, and causing `u220 mir` to freeze `@10` elixir `1.90%` of the time.
2. **Unannealed, `3.0×` Play-Biased, Zero-GRU-Init `bc_aux` Caused Low-Elixir Over-Spam (`P(PLAY|[5,7)) = 0.750`) & Mirror Collapse:** `_compute_bc_aux_loss` ([`training/ppo_learner.py:1254-1344`](../training/ppo_learner.py#L1254-L1344)) pulled `model` every single update (`bc_aux_coef = 0.05`, `bc_aux_loss` climbed `0.368 → 1.938`, Stage 6 mean `1.403`) toward `1250`-Elo `SearchTeacher(d=0)` chunks with zero-initialized GRU state (`aux_hx = 0` on mid-episode slices) and **`3.0×` weight on `PLAY_CARD` vs `WAIT`** in `type_nll`. That drove `v11_u300` to play at `2.58–2.74` mean elixir in H2H mirrors (vs `2.88–3.18` for opponents), losing `41.7% det / 29.2% sto / 33.3% mir` vs `v10_u290`, `45.8% det / 29.2% sto / 29.2% mir` vs `v10_u300`, `25.0%` vs `v11_u75`, `33.3%–50.0%` vs `v9`, `37.5%` vs `v8`, and going **`1–4`** on full-match deterministic replays (`1–3` on the exact 4 matches where `v10` went `4–0`).
3. **Asymmetric Slot Protection Let `MightyMiner` Spike to `+2.68` (`P = 0.799`), Squeezing `HogRider` (`22/300`):** Because `bc_aux` prioritized spells & buildings (`sb_cap = 75%`, `sb_weight = 2.0`) while cutting card-blind `slot_uniform_kl` (`0.030 → 0.010`) and `slot_logit_l2` (`0.006 → 0.002`), `MightyMiner` surged unchecked in Stage 6 (`+1.60` @ `u220` → **`+2.68`, `P = 0.799`** @ `u300`), pushing `HogRider` live plays down to `22/300` (`P = 0.130`).
4. **Premature `best_det` Lock at `upd 75` & `anchor_refresh` Deadlock at `upd 200`:** `best_det.pt` locked early at `upd 75` (`detMean = 0.7917`, before self-play began at `u100`), preventing `_maybe_refresh_anchor` ([`training/ppo_learner.py:1186-1210`](../training/ppo_learner.py#L1186-L1210)) from firing at `u200` (`_det_improved_since_anchor_refresh == False`).

### `v11` Exit-Gate Scorecard

| Exit Gate (`v11` Smoke) | Target | `v11_best_det` (`u75`) (`det` / `sto` / `det_mir`) | `v11_u210` (`upd 210`) (`det` / `sto` / `det_mir`) | `v11_u220` (`upd 220`) (`det` / `sto` / `det_mir`) | `v11_latest` (`u300`) (`det` / `sto` / `det_mir`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `100%` / `91.7%` / `100%` | **`100% / 100%`** / `95.8%` | **`100% / 100% / 100%`** | **`95.8% / 95.8% / 95.8%`** | **PASS** (`u210`/`u220`/`u300` all modes) |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `62.5%` / `66.7%` / `79.2%` | `50.0%` / `66.7%` / `62.5%` | `58.3%` / `58.3%` / `66.7%` | **`87.5% / 70.8% / 70.8%`** | **PASS** at `u300` (FAIL at `u75 det`, `u210`, `u220`) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | **`87.5% / 79.2% / 91.7%`** | **`79.2% / 75.0% / 83.3%`** | **`91.7% / 79.2% / 75.0%`** | **`83.3%`** / `66.7%` / **`79.2%`** | **PARTIAL** (`u300 sto` dipped to `66.7%`) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | `-4.2 pp` S / `+8.3 pp` T | `-16.7 pp` S / **`+4.2 pp`** T | **`0.0 pp`** S / `+12.5 pp` T | `+16.7 pp` S / `+16.6 pp` T | **FAIL** (`u300`: `+150.2` Elo gap) |
| **`det_mir >= det`** | `>= det` | **`+108.8` Elo** (`1490.8` vs `1382.0`) | **`+47.2` Elo** (`1347.2` vs `1300.0`) | `-34.8` Elo (`1347.2` vs `1382.0`) | **`-101.2` Elo** (`1364.2` vs `1465.4`) | **FAIL** (regressed from `v10`'s `0.0` parity) |
| **High-Elixir Freeze (`@10` elix)** | `< 1.0%` | **`0.01% / 0.00% / 0.00%`** | **`0.25% / 0.00% / 0.05%`** | `0.03% / 0.00%` / `1.90%` | **`0.00% / 0.00% / 0.00%`** | **PASS** at `u300` (`u220 mir` failed) |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `23/28` / `24/28` / `23/28` | **`24/28 / 24/28 / 24/28`** | `22/28` / `21/28` / `22/28` | `23/28` / `21/28` / `23/28` | **PARTIAL** (record `24/28` @ `u210`, `1` shy) |
| **Card Balance (`Hog .15–.45`, `EQ >= .15`, `Log >= .10`)** | balanced | `Hog .559 (35)`, `EQ .386 (6)`, `Log .253 (6)` | **`Hog .192 (36)`, `EQ .395 (13)`, `Log .327 (24)`** | `Hog .208 (38)`, `EQ .302 (7)`, `Log .369 (29)` | `Hog .130 (22)`, **`EQ .436 (34)`, `Log .312 (30)`** | **PARTIAL** (`EQ`/`Log` restored; `Hog` squeezed at `u300`) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.08–0.10` / `<= 2.4` | **`0.096`** / `3.156` | `0.125` / `2.631` | `0.133` / `2.415` | `0.118` / `2.717` (`2.707` log) | **FAIL** (`H_tile > 2.4` due to `peak_weight=0.5` blur) |

---

## 1. Run Configuration & `v10 → v11` Evolution

### 1.1 `v10 → v11` Regularization, Symmetry, & Replay Changes

From [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml) and commit `574561a`:

| Component | `v10` (`700e3f9`) | `v11` (`574561a`) | Measured Impact in `v11` |
| :--- | :--- | :--- | :--- |
| **Mirror Tile MSE (`peak_weight`)** | Uniform `logit_mse`, `peak_weight=0.0`, no Stage 0 mirror | **`mirror_kl_tile_peak_weight=0.5`**, **`bc_mirror_logit_mse_coef=0.05`**, `bc_mirror_tile_peak_weight=0.5` | Cut `bc_init` `mir_tv_tile` `0.352 → 0.095` and `u1` `mir_kl` `0.636 → 0.052`, **but** `~75×` peak gradient blurred `conv_std` (`5.45 → 2.65 → 1.71`) and raised `H_tile` (`1.45 → 2.42 → 3.16 → 2.72`) |
| **Card-Blind Slot Reg & Anchor Weight** | `slot_uniform_kl=0.030`, `slot_logit_l2=0.006`, `anchor_kl_slot_weight=0.5` | **`slot_uniform_kl=0.010`**, **`slot_logit_l2=0.002`**, **`anchor_kl_slot_weight=1.5`** | Tightened `h_slot_multi` (`0.857 → 0.582`) and cut `head_slot` drift (`18.21% → 12.16%`), **but** allowed `MightyMiner` to spike to `+2.68` (`P = 0.799`) late in Stage 6 |
| **BC Auxiliary Replay (`bc_aux`)** | Disabled | **`bc_aux_coef=0.05`**, `interval=1`, `max_chunks=128`, `batch=8`, `sb_weight=2.0` | Restored `EQ` (`0 → 34/300`) & `BarbLog` (`4 → 30/300`) + `24/28` drills (`u210`), **but** unannealed `3.0×` `PLAY` bias drove `P(PLAY|[5,7))=0.750` and `2.58–2.74` elixir over-spam |
| **Reward Shaping & Eval Episodes** | `beta_hp=0.40`, `det_eval_episodes=16` | **`beta_hp=0.35`**, **`det_eval_episodes=24`** | Restored critic `EV` (`0.772 → 0.9211`, Stage 6 `0.888`); `best_det` still locked early at `u75` (`detMean=0.7917`) |

### 1.2 BC Warm-Start (`Stage 0`)

From `bc_init.pt` (`update=0`) and [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml):
- **Dataset:** `300` raw episodes (`600` post-mirror across `2` DDP ranks, `12` epochs, `lr=1.0e-3`, `teacher_depth=0`, `teacher_d1_prob=0.25`, `opponent_mix`: `random 0.30 / scripted 0.45 / search_d0 0.25`, `bc_mirror_logit_mse_coef=0.05`, `bc_mirror_tile_peak_weight=0.5`).
- **Final BC Metrics (`bc_init.pt`):** `bc_teacher_wr = 0.700`, `bc_final_loss = 0.5778` (`bc_type_nll = 0.0315`, `bc_slot_nll = 0.2225`, `bc_tile_nll = 0.2366`, **`bc_mir_loss = 0.1529`**).
- **Immediate `v11_bc_init` Gauntlet Baseline:** **`1315.2` `det` / `1178.7` `sto` / `1330.9` `det_mir`** Elo (`100%/58.3%/75.0%` `det`, `95.8%/29.2%/66.7%` `sto`, `100%/54.2%/83.3%` `det_mir`), `22/28 det / 22/28 sto / 23/28 det_mir` micro-tests, `36/300` live `Earthquake` plays, `17/300` `BarbLog`, `41/300` `Cannon`, and **`mir_tv_tile = 0.0951`** (down `3.7×` from `v10_bc_init`'s `0.3519`), **but** `H_tile = 2.418` (`+0.966` nats vs `v10_bc_init`'s `1.452`) already crashed `sto` vs `Scripted` to `29.2%`.

---

## 2. Comprehensive Quantitative Scorecard

### 2.1 Training-Curve Milestones & 6-Stage Summary (`metrics.jsonl`, `300` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `det(S / T)` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `fbc_kl` | `mir_kl` | `bc_aux` | `EV` | `vf` / `vo_loss` | `lr` | `sps` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `6,303` | `1.000` | `0.00` | `1.00` | `0.00` | `—` | `—` | `0.151` | `0.039` | `0.427` | `2.449` | `0.020 (0.035)` | `0.020` | `0.052` | `0.368` | `0.893` | `0.0092 / 0.0876` | `3.0e-04` | `215.0` |
| **`10`** | `62,753` | `0.600` | `1.00` | `0.42` | `0.64` | `—` | `—` | `0.182` | `0.045` | `0.501` | `2.624` | `0.167 (0.034)` | `0.167` | `0.072` | `0.722` | `0.890` | `0.0141 / 0.0658` | `2.9e-04` | `216.6` |
| **`25`** | `157,003` | `0.570` | `0.98` | `0.54` | `0.73` | `—` | `0.54 / 0.79` | `0.198` | `0.055` | `0.535` | `2.563` | `0.215 (0.033)` | `0.215` | `0.053` | `0.737` | `0.884` | `0.0106 / 0.0457` | `2.8e-04` | `212.8` |
| **`50`** | `314,150` | `0.530` | `0.98` | `0.44` | `0.69` | `—` | `0.67 / 0.75` | `0.197` | `0.077` | `0.584` | `2.796` | `0.432 (0.030)` | `0.432` | `0.050` | `0.848` | `0.772` | `0.0204 / 0.0397` | `2.7e-04` | `211.4` |
| **`75`** | `471,465` | `0.630` | `0.96` | `0.53` | `0.68` | `—` | **`0.67 / 0.92`** | `0.182` | `0.107` | `0.624` | **`3.056`** | `0.532 (0.028)` | `0.532` | `0.045` | `1.524` | `0.897` | `0.0106 / 0.0428` | `2.5e-04` | `214.1` |
| **`84`** | `528,207` | `0.690` | `0.93` | **`0.63`** | `0.71` | `—` | `—` | `0.167` | `0.110` | `0.623` | `3.049` | `0.552 (0.027)` | `0.552` | **`0.033`** | `1.245` | `0.894` | `0.0099 / 0.0486` | `2.4e-04` | `216.0` |
| **`100`** | `628,832` | `0.660` | `0.93` | `0.42` | `0.70` | `—` | `0.54 / 0.79` | `0.193` | `0.105` | `0.561` | `2.927` | `0.513 (0.025)` | `0.513` | `0.039` | `1.326` | `0.903` | `0.0088 / 0.0561` | `2.3e-04` | `202.0` |
| **`125`** | `785,815` | `0.710` | `0.96` | `0.52` | `0.67` | `0.83` | `0.67 / 0.83` | `0.210` | `0.081` | `0.656` | `2.434` | `0.518 (0.023)` | `0.577` | `0.052` | `1.103` | `0.877` | `0.0130 / 0.0678` | `2.2e-04` | `162.9` |
| **`150`** | `942,574` | `0.710` | `0.96` | `0.52` | `0.77` | `0.76` | `0.62 / 0.67` | `0.180` | `0.103` | `0.647` | `2.654` | `0.623 (0.020)` | `0.690` | `0.052` | **`1.938`** | `0.872` | `0.0110 / 0.0303` | `2.0e-04` | `152.9` |
| **`175`** | `1,100,149` | `0.750` | `0.99` | `0.56` | `0.66` | `0.81` | `0.67 / 0.79` | `0.186` | `0.119` | `0.647` | `2.923` | `0.578 (0.018)` | `0.632` | `0.037` | `0.965` | `0.898` | `0.0090 / 0.0241` | `1.8e-04` | `165.6` |
| **`200`** | `1,257,313` | `0.660` | `0.95` | `0.51` | `0.63` | `0.79` | `0.71 / 0.79` | `0.186` | `0.133` | `0.674` | `2.723` | `0.690 (0.015)` | `0.733` | `0.049` | `1.308` | `0.744` | `0.0140 / 0.0329` | `1.7e-04` | `153.6` |
| **`210`** | `1,320,397` | `0.740` | `0.95` | `0.60` | `0.73` | `0.74` | `—` | `0.184` | `0.140` | `0.672` | `2.528` | `0.620 (0.014)` | `0.661` | `0.064` | `1.491` | `0.720` | `0.0115 / 0.0241` | `1.6e-04` | `146.2` |
| **`220`** | `1,383,856` | `0.710` | `0.94` | `0.63` | `0.72` | `0.78` | `—` | `0.175` | `0.172` | `0.691` | `2.336` | `0.684 (0.013)` | `0.736` | `0.064` | `1.507` | `0.900` | `0.0084 / 0.0373` | `1.5e-04` | `137.1` |
| **`225`** | `1,415,389` | `0.690` | `0.94` | `0.56` | `0.66` | `0.82` | `0.62 / 0.75` | `0.220` | `0.158` | `0.660` | **`2.264`** | `0.676 (0.013)` | `0.724` | `0.069` | `1.743` | `0.890` | `0.0115 / 0.0507` | `1.5e-04` | `160.5` |
| **`250`** | `1,572,493` | `0.710` | `0.94` | `0.52` | `0.71` | `0.82` | `0.67 / 0.88` | `0.224` | `0.184` | `0.636` | `2.642` | `0.691 (0.010)` | `0.745` | `0.064` | `1.471` | `0.893` | `0.0149 / 0.0534` | `1.3e-04` | `155.4` |
| **`275`** | `1,730,059` | `0.640` | `0.99` | `0.42` | `0.72` | `0.78` | `0.67 / 0.88` | `0.189` | `0.157` | `0.623` | `2.544` | `0.800 (0.010)` | `0.829` | `0.067` | `1.311` | `0.904` | `0.0115 / 0.0498` | `1.2e-04` | `163.5` |
| **`286`** | `1,799,352` | **`0.830`** | `0.99` | `0.56` | `0.75` | `0.82` | `—` | `0.198` | `0.122` | `0.585` | `2.660` | `0.568 (0.010)` | `0.603` | `0.069` | `1.413` | `0.748` | `0.0110 / 0.0433` | `1.1e-04` | `160.7` |
| **`290`** | `1,824,460` | `0.810` | `1.00` | `0.55` | `0.79` | `0.81` | `—` | `0.204` | `0.124` | `0.579` | `2.854` | `0.537 (0.010)` | `0.571` | `0.060` | `1.077` | **`0.921`** | `0.0088 / 0.0471` | `1.1e-04` | `170.2` |
| **`300`** | `1,887,248` | `0.770` | `1.00` | `0.61` | **`0.80`** | **`0.87`** | `0.54 / 0.88` | `0.206` | `0.141` | `0.582` | `2.707` | `0.613 (0.010)` | `0.654` | `0.048` | `1.055` | **`0.921`** | **`0.0056 / 0.0361`** | `1.0e-04` | `151.8` |

*(Peak `win_rate_100 = 0.830` after `upd 20` occurred at `upd 286`; peak `wr100_scripted = 0.630` occurred at `upd 84` and `upd 220`. One `anchor_refresh` fired at `upd 100` [`bc_kl` dropped `0.5128 → 0.4310` at `u101` vs `fbc_kl` `0.5245`], while `upd 200` was **skipped** [`bc_kl` `0.6896 → 0.6679` vs `fbc_kl` `0.7326 → 0.7161`] because `best_det` locked at `upd 75` [`detMean = 0.7917`] and `_det_improved_since_anchor_refresh` remained `False`.)*

| Stage (Updates) | Steps Span (`Δ`) | Duration | Eff. `sps` | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` | `fbc_kl` | `mir_kl` | `bc_aux` | `EV` | `vf` / `vo_loss` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stabilization (`1–50`)** | `0 → 314.2k` (`314.2k`) | `1,581.1 s` | `198.7/s` | `0.614` | `0.966` | `0.466` | `0.678` | `—` | `0.199` | `0.058` | `0.520` | `2.589` | `0.262` | `0.262` | `0.059` | `0.861` | `0.871` | `0.0141 / 0.0598` |
| **2. Pre-Curriculum Peak (`51–100`)** | `314.2k → 628.8k` (`314.7k`) | `1,659.8 s` | `189.6/s` | `0.617` | `0.952` | `0.510` | `0.688` | `—` | `0.184` | `0.100` | `0.606` | `2.904` | `0.514` | `0.514` | **`0.040`** | `1.247` | `0.885` | `0.0128 / 0.0526` |
| **3. Curriculum & PFSP Entry (`101–150`)** | `628.8k → 942.6k` (`313.7k`) | `2,108.0 s` | `148.8/s` | `0.683` | `0.951` | `0.526` | `0.677` | `0.796` | `0.204` | `0.088` | `0.613` | `2.693` | `0.481` | `0.547` | `0.048` | `1.262` | **`0.890`** | `0.0118 / 0.0500` |
| **4. Mid-Run Consolidation (`151–200`)** | `942.6k → 1,257.3k` (`314.7k`) | `2,170.3 s` | `145.0/s` | `0.695` | `0.973` | `0.529` | `0.699` | `0.790` | `0.198` | `0.115` | `0.647` | `2.716` | `0.643` | `0.702` | `0.046` | `1.223` | `0.862` | `0.0123 / 0.0418` |
| **5. KL Anneal Completion (`201–250`)** | `1,257.3k → 1,572.5k` (`315.2k`) | `2,211.9 s` | `142.5/s` | `0.716` | `0.941` | **`0.558`** | `0.699` | `0.798` | `0.193` | `0.164` | `0.673` | **`2.460`** | `0.681` | `0.732` | `0.066` | `1.373` | `0.854` | `0.0120 / 0.0363` |
| **6. Post-Anneal Floor (`251–300`)** | `1,572.5k → 1,887.2k` (`314.8k`) | `2,174.1 s` | `144.8/s` | **`0.717`** | **`0.982`** | `0.510` | **`0.713`** | **`0.816`** | `0.189` | `0.145` | `0.623` | `2.656` | `0.665` | `0.701` | `0.061` | **`1.403`** | `0.888` | `0.0110 / 0.0449` |

### 2.2 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Probe

Evaluated via vectorized `VectorBattle(24, 2)` / `VectorBattle(12, 2)` across `24` games per matchup (`12` games vs `SearchTeacher(d=1)`, `META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults, `0` draws, `0` truncations; `V_full` is CTDE-training-only and omitted during evaluation):

| Opponent | Agent | WR (`det` / `sto` / `mir`) | Crown Diff | `@10` Elix (`S`) | Cards/G (`S`) | Ab/G (`S`) | `V_obs` (`Actual`) (`S`) | Anchored Elo (`det` / `sto` / `mir`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random (24g)** | `v11_bc_init` | `100% / 95.8% / 100%` | `—` | `—` | `—` | `—` | `—` | `1315.2 / 1178.7 / 1330.9` |
| | `v11_best_det` (`u75`) | `100% / 91.7% / 100%` | `—` | `—` | `—` | `—` | `—` | `1382.0 / 1330.9 /` **`1490.8`** |
| | `v11_u210` | `100% / 100% / 95.8%` | `—` | `—` | `—` | `—` | `—` | `1300.0 / 1347.2 / 1347.2` |
| | `v11_u220` | `100% / 100% / 100%` | `— / +2.04 / +2.08` | `—` | `—` | `—` | `—` | `1382.0 / 1330.9 / 1347.2` |
| | `v11_latest` (`u300`) | `95.8% / 95.8% / 95.8%` | `+2.04 / +2.04 / +1.96` | `—` | `—` | `—` | `—` | **`1465.4`** / `1315.2 / 1364.2` |
| **Scripted (24g)** | `v11_bc_init` | `58.3% / 29.2% / 54.2%` | `+0.21 / -0.54 / +0.38` | `0.00%` | `42.6 / 41.9 / 45.8` | `5.2 / 5.2 / 5.4` | `+.22(+.17) / +.09(-.42) / +.23(+.08)` | `1315.2 / 1178.7 / 1330.9` |
| | `v11_best_det` (`u75`) | `62.5% / 66.7% /` **`79.2%`** | `+0.46 / +0.58 / +0.92` | `0.01 / 0 / 0%` | `36.5 / 40.5 / 37.1` | `4.9 / 7.5 / 6.1` | `+.22(+.25) / +.22(+.33) / +.30(+.58)` | `1382.0 / 1330.9 /` **`1490.8`** |
| | `v11_u210` | `50.0% / 66.7% / 62.5%` | `-0.08 / +0.62 / +0.17` | `0.25 / 0 / 0.05%` | `39.8 / 41.2 / 33.2` | `5.2 / 7.5 / 5.0` | `+.23(+.00) / +.29(+.33) / +.29(+.25)` | `1300.0 / 1347.2 / 1347.2` |
| | `v11_u220` | `58.3% / 58.3% / 66.7%` | `+0.38 / +0.21 / +0.42` | `0.03 / 0 /` **`1.90%`** | `37.2 / 39.3 / 34.5` | `5.9 / 6.6 / 5.5` | `+.21(+.17) / +.19(+.17) / +.24(+.33)` | `1382.0 / 1330.9 / 1347.2` |
| | `v11_latest` (`u300`) | **`87.5%`** / `70.8% / 70.8%` | **`+1.42`** / `+0.75 / +0.75` | **`0.00%`** | `37.1 / 42.2 / 39.4` | `7.0 / 6.2 / 7.0` | `+.41(+.75) / +.33(+.42) / +.40(+.42)` | **`1465.4`** / `1315.2 / 1364.2` |
| **Teacher (d=0, 24g)** | `v11_bc_init` | `75.0% / 66.7% / 83.3%` | `+0.79 / +0.38 / +0.92` | `—` | `—` | `—` | `—` | `1315.2 / 1178.7 / 1330.9` |
| | `v11_best_det` (`u75`) | `87.5% / 79.2% /` **`91.7%`** | `+0.96 / +0.79 / +1.12` | `—` | `—` | `—` | `—` | `1382.0 / 1330.9 /` **`1490.8`** |
| | `v11_u210` | `79.2% / 75.0% / 83.3%` | `+0.58 / +0.62 / +1.00` | `—` | `—` | `—` | `—` | `1300.0 / 1347.2 / 1347.2` |
| | `v11_u220` | **`91.7%`** / `79.2% / 75.0%` | **`+1.21`** / `+0.71 / +0.75` | `—` | `—` | `—` | `—` | `1382.0 / 1330.9 / 1347.2` |
| | `v11_latest` (`u300`) | `83.3% / 66.7% / 79.2%` | `+1.08 / +0.46 / +0.88` | `—` | `—` | `—` | `—` | **`1465.4`** / `1315.2 / 1364.2` |
| **Teacher (d=1, 12g)** | `v11_best_det` (`u75`) | `75.0% / 83.3% /` **`91.7%`** (`11/1`) | `+0.83 / +1.00 / +1.08` | `0.00%` | `31.3 / 35.4 / 39.2` | `6.3 / 7.7 / 5.6` | `—` | `—` |
| | `v11_u220` | `83.3% / 75.0% / 83.3%` | **`+1.25`** / `+0.58 / +0.83` | `0.00%` | `31.1 / 43.5 / 32.1` | `6.1 / 8.6 / 5.6` | `—` | `—` |
| | `v11_latest` (`u300`) | `75.0% / 66.7% / 83.3%` | `+1.00 / +0.25 / +1.08` | `0.00%` | `37.0 / 44.8 / 41.9` | `6.2 / 7.0 / 6.4` | `—` | `—` |

### 2.3 28 Deterministic Tactical Micro-Tests ([`micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `v11_bc_init` (`det` / `sto` / `mir`) | `v11_best_det` (`u75`) (`det` / `sto` / `mir`) | `v11_u210` (`det` / `sto` / `mir`) | `v11_u220` (`det` / `sto` / `mir`) | `v11_latest` (`u300`) (`det` / `sto` / `mir`) | `v10_upd290` (`det` / `sto` / `mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | **`4/4 / 4/4 / 4/4`** | `4/4 / 4/4 / 4/4` |
| `B_barb_barrel` (4) | `2/4 / 2/4 / 2/4` | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 2/4 / 3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` |
| `C_skeletons_micro` (4) | `4/4 / 3/4 / 4/4` | `3/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | **`4/4 / 4/4 / 4/4`** | `4/4 / 4/4 / 4/4` |
| `D_evo_king_discipline` (3) | `3/3 / 3/3 / 3/3` | `2/3 / 3/3 / 2/3` | **`3/3 / 3/3 / 3/3`** | `2/3 / 2/3 / 2/3` | **`3/3`** / `2/3` / **`3/3`** | `2/3 / 2/3 / 2/3` |
| `E_espirit_reset` (3) | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` |
| `F_hog_eq_offense` (4) | `3/4 / 4/4 / 3/4` | **`3/4 / 3/4 / 3/4`** | **`3/4`** / `2/4` / **`3/4`** | `2/4 / 2/4 / 2/4` | `2/4 / 2/4 / 2/4` | `2/4 / 2/4 / 2/4` |
| `G_mighty_miner_post2025` (4) | `2/4 / 2/4 / 3/4` | **`4/4`** / `3/4 / 3/4` | `3/4` / **`4/4`** / `3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 2/4 / 3/4` | `3/4 / 3/4 / 3/4` |
| `H_dual_ability_economy` (2) | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` |
| **Total (28)** | `22/28 / 22/28 / 23/28` | `23/28` / **`24/28`** / `23/28` | **`24/28 / 24/28 / 24/28`** | `22/28 / 21/28 / 22/28` | **`23/28`** / `21/28` / **`23/28`** | `22/28 / 22/28 / 22/28` |

- **Restored vs `v10`:** `v11_u210` (`det`/`sto`/`mir`) and `v11_latest (u300)` (`det`/`mir`) restored **`evo_cannon_barrage_defense`** (`3/3` `D_evo_king_discipline`), `v11_u75` (`det`/`sto`/`mir`) and `v11_u210` (`det`/`mir`) restored **`eq_hit_cannon_and_tower`** (`3/4` `F_hog_eq_offense`), and `v11_u75 det` / `v11_u210 sto` briefly passed **`mighty_miner_latest_copy_ability_retarget`** (`4/4` `G_mighty_miner_post2025`), reaching a record **`24/28`** across all three modes at `upd 210`.
- **Remaining `5` failing drills in `v11_latest (u300)` (`det`):** `barb_barrel_vs_goblin_barrel` (`own_loss=625<=450`), `eq_hit_cannon_and_tower` (`en_dmg=0>=120`), `eq_spell_finish_low_tower` (`en_dmg=0>=120`), `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control`.

### 2.4 Head-to-Head Hog 2.6 EQ Mirror Matches (24 Games Each, `528` Total Games, `0` Faults)

| Matchup | Mode | WR (`W/L/D`) | Crown Diff | Mean Elix (`A / B`) | Cards/G (`A / B`) | Ab/G (`A / B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v11_u300` vs `v11_bc_init`** | `det` / `sto` | **`58.3%`** (`14/10/0`) / `54.2%` (`13/11/0`) | `+0.25 / +0.08` | `2.82/2.81` / `2.76/2.88` | `42.5/44.2` / `49.8/50.4` | `6.6/4.8` / `8.2/5.3` |
| **`v11_u300` vs `v11_best_det (u75)`** | `det` / `sto` | **`25.0%`** (`6/18/0`) / `33.3%` (`8/16/0`) | `-0.54 / -0.42` | `2.66/3.18` / `2.68/3.08` | `51.3/48.0` / `53.7/49.7` | `6.8/5.7` / `6.5/8.7` |
| **`v11_u300` vs `v11_u220`** | `det` / `sto` | `41.7%` (`10/14/0`) / **`62.5%`** (`15/9/0`) | `-0.12 / +0.33` | `2.71/3.10` / `2.68/2.86` | `47.9/47.3` / `48.6/47.1` | `5.9/4.7` / `6.5/6.8` |
| **`v11_u300` vs `v10_u300`** | `det` / `sto` / `mir` | `45.8%` (`11/13`) / `29.2%` (`7/17`) / `29.2%` (`7/17`) | `-0.17 / -0.58 / -0.46` | `2.64/3.07` / `2.66/2.93` / `2.59/3.10` | `50.3/45.5` / `44.4/41.7` / `53.3/47.8` | `5.8/7.8` / `5.3/7.9` / `5.5/8.1` |
| **`v11_u300` vs `v10_u290`** | `det` / `sto` / `mir` | `41.7%` (`10/14`) / `29.2%` (`7/17`) / `33.3%` (`8/16`) | `+0.04 / -0.50 / -0.38` | `2.59/2.88` / `2.74/2.96` / `2.62/2.94` | `39.7/37.0` / `56.9/54.1` / `50.7/47.2` | `5.3/6.6` / `6.5/10.0` / `5.5/8.0` |
| **`v11_best_det (u75)` vs `v10_u290`** | `det` / `mir` | `37.5%` (`9/15/0`) / **`54.2%`** (`13/11/0`) | `-0.29 / +0.12` | `2.99/2.99` / `3.03/2.88` | `46.1/45.8` / `41.9/42.1` | `5.7/7.9` / `4.7/6.5` |
| **`v11_u220` vs `v10_u290`** | `det` / `mir` | `25.0%` (`6/18/0`) / `29.2%` (`7/17/0`) | `-0.50 / -0.54` | `2.92/2.94` / `2.91/2.89` | `47.5/45.7` / `42.5/40.9` | `4.2/7.0` / `4.1/6.5` |
| **`v11_u300` vs `v9_u500`** | `det` / `sto` / `mir` | `50.0%` (`12/12`) / `25.0%` (`6/18`) / `41.7%` (`10/14`) | `+0.04 / -0.50 / -0.25` | `2.66/3.09` / `2.64/3.05` / `2.62/3.10` | `49.7/48.4` / `47.5/46.6` / `46.6/45.9` | `5.9/8.7` / `6.1/8.4` / `5.9/7.0` |
| **`v11_u300` vs `v9_u480`** | `det` / `mir` | `33.3%` (`8/16/0`) / `50.0%` (`12/12/0`) | `-0.33 / +0.08` | `2.62/3.09` / `2.58/3.13` | `45.7/44.8` / `42.9/41.8` | `5.8/8.6` / `5.4/7.0` |
| **`v11_u300` vs `v8_u500`** | `det` | `37.5%` (`9/15/0`) | `-0.21` | `2.65 / 2.76` | `50.5 / 51.0` | `5.6 / 7.8` |

*(Universal mirror signature: `v11_u300` played every H2H mirror at **`2.58–2.74` mean elixir** and **`50.3–56.9` cards/g** vs `2.88–3.18` mean elixir for disciplined opponents—consistently dumping elixir early at the bridge/mid and getting counter-pushed.)*

---

## 3. Stage-by-Stage Learning & Behavioral Forensics

### 3.1 Fixed-Probe Card Preferences, Spatial Decomposition, Mirror TV, & Live 300-Play Rollouts

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent`, `tile_H`) on Shared 400-Step Probe & Live 300-Play `det` Rollout vs `ScriptedBot`

| Card (Hog 2.6 EQ) | `v10_u290` `P` (`Cent, H_tl`) | `v11_bc_init` `P` (`Cent, H_tl`) | `v11_u75` `P` (`Cent, H_tl`) | `v11_u210` `P` (`Cent, H_tl`) | `v11_u220` `P` (`Cent, H_tl`) | `v11_u300` `P` (`Cent, H_tl`) | Live `det` Plays (`bc` / `u75` / `u210` / `u220` / `u300`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MightyMiner`** | `0.632 (+1.59, 1.99)` | `0.192 (-0.37, 1.25)` | `0.342 (+0.95, 2.28)` | `0.578 (+1.65, 1.29)` | `0.564 (+1.60, 1.14)` | **`0.799 (+2.68, 1.19)`** | `30 / 51 / 52 / 50 / 38` |
| **`Skeletons`** | `0.410 (+0.29, 2.54)` | `0.671 (+1.59, 2.44)` | `0.616 (+1.07, 2.94)` | `0.553 (+0.84, 2.48)` | `0.534 (+0.79, 2.28)` | `0.451 (+0.63, 2.69)` | `55 / 60 / 57 / 59 / 58` |
| **`ElectroSpirit`** | `0.417 (+0.22, 2.70)` | `0.549 (+0.97, 2.20)` | `0.516 (+0.51, 3.02)` | `0.422 (+0.16, 2.74)` | `0.410 (+0.13, 2.39)` | `0.474 (+0.28, 2.84)` | `52 / 58 / 54 / 52 / 52` |
| **`HogRider`** | `0.212 (+0.04, 0.89)` | `0.633 (+1.75, 0.56)` | `0.559 (+1.44, 0.64)` | `0.192 (+0.30, 0.65)` | `0.208 (+0.29, 0.61)` | `0.130 (+0.25, 0.69)` | `31 / 35 / 36 / 38 /` **`22`** |
| **`BarbLog`** | `0.328 (-0.33, 2.23)` | `0.235 (-0.73, 2.33)` | `0.253 (-0.58, 3.68)` | `0.327 (-0.19, 2.96)` | `0.369 (-0.04, 2.59)` | `0.312 (-0.36, 2.82)` | `17 / 6 / 24 / 29 /` **`30`** |
| **`Earthquake`** | `0.364 (-0.49, 3.02)` | `0.509 (+0.28, 2.39)` | `0.386 (-0.42, 3.50)` | `0.395 (-0.52, 2.36)` | `0.302 (-0.87, 2.51)` | **`0.436 (-0.53, 3.02)`** | `36 / 6 / 13 / 7 /` **`34`** |
| **`Firecracker`** | `0.204 (-0.52, 2.12)` | `0.326 (+0.10, 1.29)` | `0.249 (-0.56, 2.44)` | `0.255 (-0.52, 1.41)` | `0.260 (-0.43, 1.37)` | `0.222 (-0.63, 2.12)` | `38 / 39 / 25 / 30 /` **`27`** |
| **`Cannon`** | `0.339 (+0.03, 1.07)` | `0.138 (-1.11, 1.00)` | `0.236 (-0.41, 1.22)` | `0.206 (-0.68, 1.12)` | `0.183 (-0.85, 1.05)` | `0.199 (-0.78, 1.23)` | `41 / 45 / 39 / 35 / 39` |

*Hand slot balance `[s0, s1, s2, s3]` in live 300-play `det` rollouts:* `v11_bc_init = [69, 120, 50, 61]`, `v11_u75 = [74, 100, 37, 89]`, `v11_u210 = [55, 67, 103, 75]`, `v11_u220 = [50, 107, 83, 60]`, `v11_u300 = [40, 100, 72, 88]`.

#### `P(PLAY)` by Elixir Bucket, Threat Responsiveness, Spatial Decomposition, Mirror TV, & `AB0`

| Checkpoint | `[0,3)` | `[3,5)` | `[5,7)` | `[7,9)` | `threat_Y` / `threat_N` | `P(AB0\|leg)` | `conv/prior/tot std` | `top1_p` / `H_tl` | `mir_tv (T / S / Tl)` | `Left%` (live) | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v10_bc_init`** | `0.209` | `0.382` | `0.348` | `0.365` | `.497 / .199` | `0.201` | **`5.45 / 1.98 / 5.51`** | **`0.583 / 1.452`** | `(.018, .026, .352)` | `—` | `—` |
| **`v10_u290`** | `0.346` | `0.417` | `0.450` | `0.542` | `.582 / .298` | `0.322` | `2.42 / 1.76 / 2.84` | `0.359 / 2.446` | `(.025, .013, .170)` | `—` | `—` |
| **`v11_bc_init`** | `0.147` | `0.406` | `0.453` | `0.437` | `.422 / .218` | `0.220` | `2.65 / 1.92 / 3.24` | `0.430 / 2.418` | `(.008, .020,` **`.095`**`)` | `70.3%` | `27 / 100% / 18.8 / 0.0%` |
| **`v11_u75`** | `0.194` | `0.298` | `0.390` | `0.402` | `.464 / .159` | `0.214` | **`1.71`** / `1.58 / 2.32` | **`0.298 / 3.156`** | `(.019, .022,` **`.096`**`)` | `47.3%` | `45 / 97.8% / 19.5 / 0.0%` |
| **`v11_u210`** | `0.165` | `0.372` | `0.538` | `0.515` | `.455 / .207` | `0.103` | `2.38 / 1.73 / 2.96` | `0.386 / 2.631` | `(.016, .027, .125)` | `46.7%` | `55 / 100% / 20.1 / 0.0%` |
| **`v11_u220`** | `0.194` | `0.387` | `0.542` | `0.561` | `.487 / .225` | `0.124` | `2.49 / 1.79 / 3.07` | `0.427 / 2.415` | `(.021, .024, .133)` | `47.3%` | `44 / 86.4% / 18.8 / 0.0%` |
| **`v11_u300`** | `0.221` | `0.475` | **`0.750`** | `0.579` | `.523 /` **`.302`** | `0.182` | `2.11 / 1.65 / 2.84` | `0.381 / 2.717` | `(.019, .021, .118)` | `48.7%` | `47 / 97.9% / 20.0 / 0.0%` |

*(Notice `v11_bc_init` already eliminated `v10_bc_init`'s `21.4%` own-wasted `AB0`s [`0.0%` across all `v11` checkpoints], **but** `P(PLAY|[5,7))` inflated to **`0.750`** and `P(PLAY|threat_N)` climbed to **`0.302`** at `u300`.)*

#### Placement Geometry Shifts (`mean_row` / `bridge >= 12 %` in 300-Play Live `det` Rollouts)

| Card | `v11_bc_init` | `v11_u75` | `v11_u210` | `v11_u220` | `v11_u300` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Cannon`** | `10.24 / 2.4%` (`n=41`) | `10.00 / 0.0%` (`n=45`) | `10.03 / 0.0%` (`n=39`) | `10.03 / 0.0%` (`n=35`) | `10.49 / 2.6%` (`n=39`) |
| **`MightyMiner`** | `12.20 / 76.7%` (`n=30`) | `13.00 / 90.2%` (`n=51`) | `13.13 / 86.5%` (`n=52`) | `13.10 / 90.0%` (`n=50`) | `13.97 / 97.4%` (`n=38`) |
| **`Firecracker`** | `7.21 / 36.8%` (`n=38`) | `5.54 / 23.1%` (`n=39`) | `6.00 / 28.0%` (`n=25`) | `6.43 / 30.0%` (`n=30`) | `7.44 / 40.7%` (`n=27`) |
| **`HogRider`** | `14.00 / 100%` (`n=31`) | `14.00 / 100%` (`n=35`) | `14.00 / 100%` (`n=36`) | `14.00 / 100%` (`n=38`) | `14.55 / 100%` (`n=22`) |
| **`Earthquake`** | `21.61 / 94.4%` (`n=36`) | `21.50 / 83.3%` (`n=6`) | `23.23 / 100%` (`n=13`) | `23.29 / 100%` (`n=7`) | `22.53 / 100%` (`n=34`) |
| **`BarbLog`** | `13.59 / 88.2%` (`n=17`) | `15.83 / 100%` (`n=6`) | `14.08 / 91.7%` (`n=24`) | `13.59 / 86.2%` (`n=29`) | `13.40 / 76.7%` (`n=30`) |
| **`Skeletons`** | `11.31 / 69.1%` (`n=55`) | `11.53 / 73.3%` (`n=60`) | `11.79 / 71.9%` (`n=57`) | `11.88 / 66.1%` (`n=59`) | `11.64 / 62.1%` (`n=58`) |
| **`ElectroSpirit`** | `11.65 / 71.2%` (`n=52`) | `12.02 / 74.1%` (`n=58`) | `11.61 / 68.5%` (`n=54`) | `11.71 / 73.1%` (`n=52`) | `11.79 / 69.2%` (`n=52`) |

### 3.2 Stage-by-Stage Learning Progression (`Stage 0 → Stage 6`)

1. **Stage 0 — Mirror-Regularized BC Warm-Start (`upd 0`):**
   - `300` raw / `600` mirrored teacher episodes across `12` epochs achieved `bc_final_loss = 0.5778` (`bc_mir_loss = 0.1529`). `bc_mirror_logit_mse_coef=0.05` + `peak_weight=0.5` slashed initial `mir_tv_tile` from `0.3519` (`v10`) down to **`0.0951`**, lifting `v11_bc_init det` to `1315.2` Elo (`58.3%` Scripted) and eliminating wasted own-side `AB0`s (`0.0%`). **However**, the unscaled `peak_mse` penalty halved `conv_std` (`5.45 → 2.65`) and inflated `H_tile` (`1.452 → 2.418`), immediately hurting `sto` (`1178.7` Elo, `29.2%` Scripted) and reducing `bc_init` micro-tests from `v10`'s `24/28` to `22/28`.
2. **Stage 1 — Early Spatial Blur & Fast `det_mir` Rise (`upd 1–50`, `0 → 314.2k` steps):**
   - DDP ran at `198.7/s`. `mir_kl` started low at `0.052` (vs `v10`'s `0.636`) and stayed `0.050–0.072`, while `EV` held strong at `0.871` mean (`beta_hp = 0.35`). Meanwhile `bc_aux_loss` doubled (`0.368 → 0.848`) and `h_tile` crept up `2.449 → 2.796` as `tile_conv` logits flattened under `peak_weight = 0.5`.
3. **Stage 2 — Pre-Curriculum Peak, Premature `best_det` Lock, & First Refresh (`upd 51–100`, `314.2k → 628.8k` steps):**
   - `mir_kl` hit its run minimum `0.033` at `upd 84` (where `wr100_scripted` peaked at `0.630`). At **`upd 75`**, `det_eval` hit `16/24` Scripted + `22/24` Teacher (`detMean = 0.7917`), locking `best_det.pt` (`1490.8` `det_mir` Elo, `91.7%` `Teacher_d1`, `54.2%` H2H vs `v10_u290 mir`), **even though `conv_std` bottomed out at `1.71` (`H_tile = 3.156`)** and `EQ`/`BarbLog` temporarily dipped to `6/300`. At `upd 100`, `_maybe_refresh_anchor` fired (`ema=0.85`), nudging `bc_kl` `0.513 → 0.431` at `u101`.
4. **Stage 3 — Curriculum & PFSP Entry (`upd 101–150`, `628.8k → 942.6k` steps):**
   - Adding `search_d0 35% + self_snapshot 25%` slowed throughput `189.6/s → 148.8/s`. Unlike `v10` (whose `EV` dipped to `0.706`), `v11` kept `EV = 0.890` (`0.872` @ `u150`) and jumped `WR100` `0.617 → 0.683` (`WR_SF = 0.796`). However, `bc_aux_loss` surged to its run peak **`1.938`** at `u150`, pulling `p_play` up to `0.204` (`0.210` @ `u125`).
5. **Stage 4 — Mid-Run Consolidation & Skipped Refresh (`upd 151–200`, `942.6k → 1,257.3k` steps):**
   - `WR_R` reached `0.973` and `det_eval` recovered to `0.71 / 0.79` (`detMean = 0.750`) at `u200`, **but** because `0.750 < 0.7917` (`u75`), `best_det` did not update and **`_maybe_refresh_anchor` silently skipped `upd 200`**, leaving `anchor_model` at `85%` `bc_init` while `fbc_kl` reached `0.733`.
6. **Stage 5 — KL Anneal Completion & Micro-Test Peak (`upd 201–250`, `1,257.3k → 1,572.5k` steps):**
   - `bc_kl_coef` finished annealing `0.035 → 0.010` at `u250`. At `upd 210`, `v11` hit its tactical peak of **`24/28` micro-tests across all 3 modes** (`13` `EQ`, `24` `BarbLog`, `36` `HogRider`, `39` `Cannon`, `3/3` Evo/King, `3/4` Hog/EQ), and at `upd 220` `H_tile` tightened briefly to `2.336` (`2.264` @ `u225`, `83.3%` `Teacher_d1`), **yet** `v11_u220` still lost `25.0% det / 29.2% mir` H2H to `v10_u290` as `bc_aux` (`1.51–1.74`) kept `p_play` elevated (`0.220–0.224`).
7. **Stage 6 — Post-Anneal Floor, `MightyMiner` Surge, & Over-Play Collapse (`upd 251–300`, `1,572.5k → 1,887.2k` steps):**
   - `WR100` peaked at `0.830` (`u286`), `WR_SF` reached `0.87` (`u300`), `EV` peaked at **`0.9211`**, `u300 det` scored `87.5%` vs `ScriptedBot` (`1465.4` Elo), and live `det` plays restored **`34` `EQ` and `30` `BarbLog`**. Yet under `bc_aux = 1.403` mean and weak slot cap (`slot_uniform_kl=0.010`), **`MightyMiner` surged to `+2.68` (`P=0.799`)**, **`P(PLAY|[5,7))` hit `0.750`**, `H_tile` drifted back to **`2.717`**, `det_mir` dropped to `1364.2` Elo (`-101.2` vs `det`), and `v11_u300` lost H2H mirrors to `v11_u75`, `v10`, `v9`, and `v8`.

### 3.3 Full-Match Deterministic Replay Forensics ([`runs/replays/`](../runs/replays/))

| Replay (`decision_ticks=10, fast_chain=1`) | Matchup | Outcome (`Time`) | Plays / `AB0` | Mean Elix (`@10%`) | `Left%` | Card Breakdown (`Hog`, `EQ`, `MM`, `FC`, `Can`, `Log`, `Sk`, `ES`) | `v_obs` (`start → end`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| [`kaggle_v11_smoke_latest_vs_scripted_s10000`](../runs/replays/kaggle_v11_smoke_latest_vs_scripted_s10000.analysis.json) | `v11_u300` vs `hog_26_musk` (`10000`) | **0–1 L** (`184.1s`) | `35` / `2` (`37`) | `3.44` (`0.0%`) | `68.6%` | `Hog 4, EQ 1, MM 6, FC 4, Can 6, Log 1, Sk 6, ES 7` | `+0.326 → +0.022` |
| [`kaggle_v11_smoke_latest_vs_scripted_s10001`](../runs/replays/kaggle_v11_smoke_latest_vs_scripted_s10001.analysis.json) | `v11_u300` vs `xbow_30` (`10001`) | **1–0 W** (`184.1s`) | `34` / `8` (`42`) | `2.44` (`0.0%`) | `52.9%` | `Hog 2, EQ 6, MM 5, FC 1, Can 5, Log 5, Sk 5, ES 5` | `+0.240 → +0.794` |
| [`kaggle_v11_smoke_best_det_vs_scripted_s10000`](../runs/replays/kaggle_v11_smoke_best_det_vs_scripted_s10000.analysis.json) | `v11_u75` vs `hog_26_musk` (`10000`) | **0–1 L** (`207.2s`) | `42` / `4` (`46`) | `3.57` (`0.0%`) | `38.1%` | `Hog 6, EQ 0, MM 7, FC 5, Can 7, Log 0, Sk 8, ES 9` | `+0.140 → -0.132` |
| [`kaggle_v11_smoke_u210_vs_scripted_s10000`](../runs/replays/kaggle_v11_smoke_u210_vs_scripted_s10000.analysis.json) | `v11_u210` vs `hog_26_musk` (`10000`) | **0–1 L** (`245.5s`) | `57` / `6` (`63`) | `2.95` (`0.0%`) | `31.6%` | `Hog 1, EQ 10, MM 7, FC 4, Can 7, Log 7, Sk 11, ES 10` | `+0.325 → -0.175` |
| [`kaggle_v11_smoke_latest_vs_teacher`](../runs/replays/kaggle_v11_smoke_latest_vs_teacher.analysis.json) | `v11_u300` vs `Teacher_d0` (`10000`) | **1–2 L** (`284.7s`) | `66` / `13` (`79`) | `3.26` (`0.0%`) | `22.7%` | `Hog 6, EQ 10, MM 11, FC 8, Can 5, Log 6, Sk 11, ES 9` | `+0.326 → -0.673` |

*(Whereas `v10` swept `4–0` on the exact same 4 deterministic replay matchups, `v11` went `1–3` on those 4 matchups [`1–4` overall]: `u300` beat `xbow_30` in `184.1s` using `6` `EQ`s and `5` `BarbLog`s, but lost to `hog_26_musk` and `Teacher_d0` while burning `10` `EQ`s at `u210`/`u300` and pushing `HogRider` down to `1–4` plays vs `hog_26_musk`.)*

---

## 4. Detailed Root-Cause Diagnosis & Weight Drift

### Cause 1 — Unscaled `peak_weight = 0.5` Mirror MSE Blurred `tile_conv` (`H_tile: 1.45 → 2.42 → 3.16 → 2.72`)
- **Exact mechanism ([`training/bc_warmstart.py:67-105`](../training/bc_warmstart.py#L67-L105), [`1212-1236`](../training/bc_warmstart.py#L1212-L1236), [`training/ppo_learner.py:2330-2358`](../training/ppo_learner.py#L2330-L2358)):**
  1. `uniform_mse` divides `(c_cur - c_mir)^2` by `n_legal` (`~300`), so each tile receives gradient `~1/300`. By contrast, `peak_mse = 0.5 * sum(p_mix * diff^2)` weights the top 1–2 tiles by `p_mix ~ 0.25`, yielding **`~75×` stronger per-tile symmetry gradient** than `uniform_mse`!
  2. Because `mir_dist` is computed inside `torch.no_grad()` (`bc_warmstart.py:1109`, `ppo_learner.py:2291`) and `mir_tl_logits_unflip` is detached, pushing `cur_tile` toward a noisy/blurred `mir_tile` target via centered logit MSE flattens both peaks toward zero (`conv_std` collapsed `5.45 → 2.65` in `v11_bc_init`, then `2.65 → 1.71` by `u75`, leaving `H_tile = 3.156` at `u75` and `2.717` at `u300` — failing `<= 2.4`).
  3. Moreover, Stage 0 applies `mir_tile` across **all `play_legal` steps** (including ~88% `WAIT` steps!) with full weight `1.0` (`mir_loss = mir_type + 0.5 * mir_slot + mir_tile`, `bc_warmstart.py:1236`), diluting tactical placement sharpness before RL even starts.

### Cause 2 — Unannealed, `3.0×` Play-Biased, Zero-GRU-Init `bc_aux` Drove Low-Elixir Over-Spam & Mirror Losses
- **Exact mechanism ([`training/ppo_learner.py:1254-1345`](../training/ppo_learner.py#L1254-L1345), [`2400-2411`](../training/ppo_learner.py#L2400-L2411)):**
  1. `bc_aux` runs **every update** (`bc_aux_interval=1`) at fixed `bc_aux_coef=0.05` against `SearchTeacher(d=0)` (`~1250` Elo) without annealing. By Stage 6, `bc_aux_loss = 1.403` (`0.05 * 1.403 = 0.070` raw objective), dwarfing `pg_loss` (`-0.004`).
  2. Inside `_compute_bc_aux_loss` (`line 1328`), `w_type = policy_valid * where(is_play, 1.5 * sb_w, 1.0)` assigns **`3.0×` weight to `PLAY_CARD` over `WAIT`** on spell/building plays (and `1.5×` on other plays), systematically inflating `P(PLAY)` (`P(PLAY|[5,7))` surged `0.450` in `v10_u290` → **`0.750`** in `v11_u300`; `threat_N` `0.298 → 0.302`) and driving `v11_u300` to dump cards at `2.58–2.74` mean elixir in H2H mirrors.
  3. `aux_hx = self.model.init_hidden(b_aux, self.device)` (`line 1310`) starts every 32-step mid-episode slice with **zero GRU hidden state**, feeding out-of-distribution recurrent states into `gru`, `type_head`, `slot_head`, and `tile_conv`.

### Cause 3 — Asymmetric Slot Protection Let `MightyMiner` Surge to `+2.68` (`P = 0.799`), Squeezing `HogRider`
- **Exact mechanism ([`training/bc_warmstart.py:279-292`](../training/bc_warmstart.py#L279-L292), [`configs/phase1_smoke.yaml:127-128`](../configs/phase1_smoke.yaml#L127-L128)):**
  - `extract_bc_aux_chunks` reserves `75%` of cached chunks for spell/building plays (`sb_cap = 0.75 * max_chunks`, `sb_weight = 2.0`), protecting `Earthquake` (`34/300`) and `BarbLog` (`30/300`). Meanwhile, cutting `slot_uniform_kl_coef` (`0.030 → 0.010`) and `slot_logit_l2_coef` (`0.006 → 0.002`) removed the upper cap on `MightyMiner` (`+0.95` @ `u75` → `+1.65` @ `u210` → **`+2.68`, `P = 0.799`** @ `u300`), starving `HogRider` (`36–38/300` → **`22/300`**) and `Firecracker` (`27/300`).

### Cause 4 — Premature `best_det` Lock at `upd 75` & `anchor_refresh` Deadlock at `upd 200`
- **Exact mechanism ([`training/ppo_learner.py:1186-1210`](../training/ppo_learner.py#L1186-L1210), [`2691-2696`](../training/ppo_learner.py#L2691-L2696)):**
  - `best_det` compares `(det_mean_wr, det_min_wr)` starting at `upd 25`. A noisy pre-curriculum spike at `upd 75` (`detMean = 0.7917`, `0.67 / 0.92`) set `_best_det_key` permanently above every post-curriculum `det_eval` (`0.646–0.771`), locking `best_det.pt` before `self_snapshot` even entered at `u100` and setting `_det_improved_since_anchor_refresh = False` so `anchor_refresh` at `upd 200` never fired.

### Module Parameter Drift & Adam Diagnostics (`bc_init → u75 (best_det) → u220 → u300 (latest)`)

| Module Group | Params | `bc_init` Norm | Drift `bc→75` | Drift `bc→220` | Drift `bc→300` | Drift `220→300` | Adam `grad_rms` (`u300`) | Audit Takeaway vs `v10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `encoders` *(incl. `hand_slot_enc`)* | `92,036` | `28.933` | `5.33%` | `7.52%` | `7.82%` | `2.87%` | `0.000964` | Tight & well-anchored |
| `spatial_stem` | `25,824` | `10.711` | `7.68%` | `10.75%` | `11.64%` | `4.83%` | `0.001963` | Slightly higher late drift (`4.83%` vs `2.51%`) |
| `res_blocks` | `153,216` | `28.823` | `9.42%` | `13.47%` | `14.29%` | `4.86%` | `0.000843` | Healthy trunk evolution |
| `gru` | `197,376` | `33.983` | `8.62%` | `12.36%` | `13.04%` | `4.04%` | `0.000812` | Larger late drift (`4.04%` vs `2.18%`) from zero-init `bc_aux` |
| `head_type` | `13,828` | `15.170` | `4.60%` | `7.66%` | `7.77%` | `2.61%` | `0.000499` | Shifted toward `PLAY` (`P(PLAY\|[5,7))=0.750`) |
| `head_slot` | `23,617` | `14.663` | `8.28%` | `12.12%` | **`12.16%`** | `3.82%` | `0.001695` | Drift cut `18.21% → 12.16%`, but `MM +2.68` |
| `head_tile_conv` | `20,425` | `13.259` | `8.12%` | `10.40%` | `10.82%` | `3.78%` | `0.003729` | Blurred (`conv_std 2.65 → 1.71 → 2.11`) |
| `head_tile_prior` | `1,852` | `9.327` | `3.09%` | `4.40%` | `5.36%` | `2.26%` | **`0.003919`** | **`4.64×` higher RMS** than `v10` (`0.000844`) from `peak_mse`! |
| `critic_v_full` | `40,401` | `22.313` | `7.76%` | `11.91%` | `13.16%` | `2.76%` | **`0.000143`** | **Very clean (`EV = 0.9211`, `vf = 0.00565`)** |
| `critic_v_obs` | `33,409` | `18.925` | `8.43%` | `11.73%` | `13.07%` | `3.54%` | **`0.000203`** | **Well calibrated (`vo_loss = 0.0361`)** |

*(Total trainable parameters: `601,984`, plus `40,152` non-trainable `card_stats` buffer = `642,136` total parameters.)*

---

## 5. Actionable RL & Policy Improvement Plan (`v12` Fixes)

### Priority 0 — Eliminate Spatial Blur While Preserving Mirror Symmetry
1. **Attenuate `peak_weight` & Stage 0 Mirror Tile Weight ([`training/bc_warmstart.py`](../training/bc_warmstart.py), [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`configs/phase1_default.yaml`](../configs/phase1_default.yaml)):**
   - Lower `mirror_kl_tile_peak_weight: 0.5 → 0.10` and `mirror_kl_tile_weight: 0.50 → 0.30` in PPO (keeping `mirror_kl_coef = 0.12`, `mirror_kl_mb_stride = 1`) so peak tactical tiles get balanced emphasis without the `~75×` gradient spike that collapsed `conv_std` and pushed `H_tile` to `2.72–3.16`.
   - In `bc_warmstart.py`, lower `bc_mirror_logit_mse_coef: 0.05 → 0.015`, `bc_mirror_tile_peak_weight: 0.5 → 0.10`, weight `mir_tile` by `0.25` inside `mir_loss` (not `1.0`), and compute `mir_tile` on `is_play` steps (or weight non-play `WAIT` steps down by `0.1×`) so `bc_init` retains `conv_std >= 4.0` and `H_tile <= 1.40` with `mir_tv_tile ~ 0.12–0.15` before PPO pulls it `< 0.10`.

### Priority 1 — De-Bias, Anneal, & Burn-In `bc_aux`
1. **Remove `PLAY_CARD` Bias & Anneal `bc_aux` ([`training/ppo_learner.py:1254-1344`](../training/ppo_learner.py#L1254-L1344)):**
   - Set **`type_nll` weight to `0.0`** inside `_compute_bc_aux_loss` so `bc_aux` never pushes `P(PLAY)` upward toward `SearchTeacher(d=0)`'s over-playing cadence (`P(PLAY|[5,7)) = 0.750`); let on-policy PPO + `frozen_bc_kl` govern `type_head`.
   - Linearly anneal `bc_aux_coef: 0.030 → 0.008` over `250` updates (`bc_aux_interval: 1 → 2`), lower `bc_aux_sb_weight: 2.0 → 1.5`, balance chunk selection (`sb_cap: 0.75 → 0.50` so `HogRider` and cycle cards stay equally represented), lower `tile_nll` weight inside `bc_aux` (`0.5 → 0.2`), and mask out the first `8` burn-in timesteps (or store `hx0`) so zero-initialized `aux_hx` does not corrupt `gru`.

### Priority 2 — Rebalance Slot Cap & Unblock Post-Curriculum `best_det` / `anchor_refresh`
1. **Mild Slot Ceiling + Post-Curriculum Model Selection ([`training/ppo_learner.py:1186-1210`](../training/ppo_learner.py#L1186-L1210), [`2691-2696`](../training/ppo_learner.py#L2691-L2696)):**
   - Raise `slot_uniform_kl_coef: 0.010 → 0.015` and `slot_logit_l2_coef: 0.002 → 0.003` (keeping `anchor_kl_slot_weight = 1.5` and `frozen_bc_kl_coef = 0.015`) to cap `MightyMiner` `< +1.6` and preserve `HogRider >= 30/300` alongside `EQ >= 20/300` and `BarbLog >= 20/300`.
   - Gate `best_det.pt` selection to post-curriculum updates (`update >= 100`, or reset `_best_det_key` at curriculum entry) and allow `_maybe_refresh_anchor` whenever `_last_det_mean_wr >= anchor_refresh_min_wr` so an early lucky `upd 75` eval never deadlocks `upd 200` anchor refresh.
   - Keep `reward.beta_hp = 0.35` and `det_eval_episodes = 24` (already proved `EV = 0.9211`).

### Summary `v10 → v11 → Proposed v12` Diff Table

| Parameter / Fix | `v10` | `v11` (Audited) | Proposed `v12` (`phase1_smoke`) | Target Fix |
| :--- | :---: | :---: | :---: | :--- |
| `mirror_kl_tile_peak_weight` / `tile_weight` | `0.0` / `0.50` | `0.50` / `0.50` | **`0.10`** / **`0.30`** | Stops `conv_std` collapse & restores `H_tile <= 2.0`, `det_mir >= det` |
| Stage 0 BC mirror (`coef` / `peak_w` / `tile_w`) | `0.0` / `—` / `—` | `0.05` / `0.50` / `1.0` | **`0.015`** / **`0.10`** / **`0.25`** (`is_play`) | Prevents `bc_init` blur (`H_tile <= 1.40`) & `sto` crash (`1178.7 → 1300+`) |
| `bc_aux` (`coef` / `interval` / `type_w` / `sb_cap`) | Off | `0.05` / `1` / `0.25 (3x PLAY)` / `0.75` | **`0.030 → 0.008`** / **`2`** / **`0.0`** / **`0.50`** (+8-step GRU burn-in) | Keeps `EQ`/`Log` drills (`>= 24/28`) without `P(PLAY)` over-spam |
| Slot reg (`unif_kl` / `l2` / `anchor_slot_w`) | `0.030` / `0.006` / `0.5` | `0.010` / `0.002` / `1.5` | **`0.015`** / **`0.003`** / `1.5` | Caps `MightyMiner` `< +1.6` & keeps `HogRider >= 30/300` |
| `best_det` & `anchor_refresh` gate | `upd >= 25`, `_det_improved` | `upd >= 25`, `_det_improved` | **`upd >= 100`** (`best_det`), **`detMean >= min_wr`** (`refresh`) | Prevents pre-curriculum `u75` lock & `u200` refresh deadlock |
| `reward.beta_hp` & `det_eval_episodes` | `0.40` / `16` | `0.35` / `24` | `0.35` / `24` *(keep)* | Preserves restored `EV = 0.89–0.92` |

---

## 6. Continue vs. Restart Decision, Next Steps, & Phase-Promotion Verdict

### Quantitative Option Comparison

| Option | Starting Weights | Expected Outcome | Critical Assessment / Verdict |
| :--- | :--- | :--- | :--- |
| **A. Continue `v11` (`642k`, `upd 300 → 500`)** | `v11_latest` (`1465.4` `det`, `1315.2` `sto`, `1364.2` `mir`) | **Poor / Unrecoverable** | `lr` is already at `1.0e-4`, `tile_conv` is blurred (`H_tile = 2.717`), `MightyMiner` is locked at `+2.68` (`P = 0.799`), `v11_u300` loses `29%–46%` H2H to `v10`, and `642k` weights cannot transfer to `2.42M`. **Do NOT continue `v11`.** |
| **B1. Start Fresh `v12` `642k` Smoke (`300` upd)** | Fresh `bc_init` + `v12` Priorities 0–2 (`~3.3 h` on 2x T4 DDP) | **High (`>= 1500` Elo, `det_mir >= det`, `< 5 pp` gap, `H_tile <= 2.0`, `>= 24–25/28` drills, `>= 55%` H2H vs `v10_u290`)** | **Recommended gate:** validates attenuated `peak_weight=0.10` + de-biased/annealed `bc_aux` (`type_w=0`) in `3.3 h` before spending `~10–12 h` on `2.42M`. |
| **B2. Promote Now to `2.42M` `phase1_default` / Phase 2** | Fresh `bc_init` (`2.42M`) | **Premature / High Risk** | `v11` failed 5/9 exit gates (`H_tile`, `mir_tv_tile`, `det_mir < det`, `det-vs-sto`, and H2H vs `v10`). Promoting before `v12` fixes are verified risks burning a `10–12 h` `2.42M` run on the same `peak_mse` blur & `bc_aux` over-spam bugs. |

### Final Decisions

1. **Continue vs. Start Fresh: START A NEW ROUND FROM SCRATCH (`v12`) — Do NOT Continue `v11`.**
   - Extending `v11` from `upd 300` cannot undo the Stage 0/PPO spatial blur (`H_tile = 2.717`), `MightyMiner` dominance (`+2.68`), or `2.58–2.74` elixir over-spam bias, and `642k` weights do not transfer to `2.42M`. *(If an immediate `642k` inference checkpoint is needed right now, **`v10_upd290`** [`1518.8` Elo, `0.0` mirror gap] or **`v10_latest` with `mirror_average=True`** [`100%` vs `Teacher_d1`] remains stronger than `v11_u300`, while `v11_best_det (u75)` with `mirror_average=True` [`1490.8` Elo, `91.7%` vs `Teacher_d1`] is the strongest `v11` artifact.)*
2. **Proceed to Next Phase (`2.42M` `phase1_default` / Phase 2 `Everlight` Curriculum)? NO — HOLD Promotion Until `v12` Smoke Passes.**
   - **Recommended Best Next Steps:**
     1. **Implement `v12` Fixes & Unit Tests:** Apply Priority 0 (`peak_weight=0.10`, `tile_weight=0.30`, Stage 0 `bc_mirror_logit_mse_coef=0.015`, `mir_tile` weight `0.25` on `is_play`), Priority 1 (`bc_aux` `type_nll=0.0`, anneal `0.030 → 0.008`, `interval=2`, `sb_cap=0.50`, `8`-step GRU burn-in), and Priority 2 (`slot_uniform_kl=0.015`, `slot_logit_l2=0.003`, `best_det` `upd >= 100`, unblocked `anchor_refresh`) across [`training/bc_warmstart.py`](../training/bc_warmstart.py), [`training/ppo_learner.py`](../training/ppo_learner.py), [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), and [`configs/phase1_default.yaml`](../configs/phase1_default.yaml), then verify locally with `pytest`.
     2. **Run `phase1_smoke_v12` (`642k`, `300` updates, `~3.3 h` on Kaggle 2x T4 DDP):** Confirm all 9 smoke exit gates clear (`>= 1500` Elo, `det_mir >= det`, `det-vs-sto < 5 pp`, `H_tile <= 2.0`, `mir_tv_tile < 0.10`, `EV >= 0.85`, `>= 24–25/28` drills, balanced `Hog/EQ/BarbLog`, and `>= 55%` H2H vs `v10_upd290`).
     3. **Promote to `2.42M` `phase1_default.yaml` & Phase 2 Curriculum:** Immediately after `v12` smoke clears all gates, launch fresh `2.42M` training (`1000` updates on 2x T4 DDP) followed by Phase 2 (`SearchTeacher d=1/2` + `Everlight` sparring).
