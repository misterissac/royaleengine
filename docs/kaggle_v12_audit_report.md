# RoyaleEngine Kaggle `phase1_smoke_v12` Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-09  
**Audited Run:** `phase1_smoke_v12` (git commit `442b1e1`, executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json) on **2x Nvidia Tesla T4 DDP**, 4 vCPUs; synced to Hugging Face `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v12`, final sync `2026-12-09T07:57:31Z`; Kaggle worker status reported `CANCEL_ACKNOWLEDGED` with an empty Kaggle output directory, while HF artifacts verify all `300/300` updates completed and synced cleanly with `metrics.jsonl` SHA-256 prefix `424723a1929685fd`, `manifest.json`, `bc_init.pt`, `best_det.pt` [`upd 200`], and tarballs for `upd 260` [`001646563`], `upd 270` [`001710131`], and `upd 300` [`001901384`])  
**Comparison Baselines:** [`phase1_smoke_v11`](kaggle_v11_audit_report.md) (`v11_u75` [`1490.8` `mir` Elo], `v11_u300` [`1465.4 det / 1315.2 sto / 1364.2 mir`]), [`phase1_smoke_v10`](kaggle_v10_audit_report.md) (`v10_upd290` [`1518.8` Elo], `v10_u300` [`1465.4` Elo]), [`phase1_smoke_v9`](kaggle_v9_audit_report.md) (`v9_u500`), [`phase1_smoke_v8`](kaggle_v8_audit_report.md) (`v8_u500`), `SearchTeacher(depth=0/1)`  
**Model Preset:** Compact `DilatedResNetGRU` (`642,136` total parameters = `601,984` trainable + `40,152` `card_stats` buffer, `103` tensors, `encoder_version: v3.0`; **2x T4 DDP**, `32` total envs / `4` threads, `steps_per_rollout=192`, `num_minibatches=2` per rank, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `300 / 300` updates · `1,901,384` env steps · `11502.60 s` (`3.20 h` PPO) · **`165.3` effective decisions/s** (`139.1–238.7/s`, mean `185.19/s`) · `4,847` episodes (`3,374W / 1,473L / 0D / 0T / 0 faults`, **`69.61%`** overall training WR vs `v11`'s `67.33%` and `v10`'s `70.29%`)

---

## Executive Summary

**Telemetry & Artifact Status:** Although Kaggle returned `KernelWorkerStatus.CANCEL_ACKNOWLEDGED` with no local kernel output files, all `300` PPO updates completed and synced cleanly to Hugging Face (`misterissac/royaleengine-ckpts/royaleengine/smoke_v12`, `metrics.jsonl` `300` rows, SHA-256 prefix `424723a1929685fd`, all manifest SHA-256 digests verified) with `0` faults, `0` draws, and `0` truncations across `4,847` training episodes (`69.61%` training WR).

**Headline Verdict — Major Strength, Sharpness, & H2H Breakthrough (`v12` Is Our Strongest `642k` Policy Yet), But Severe `Earthquake` (`0/300`) & `HogRider` (`6/300`) Dead-Slot Collapse Regressed Micro-Tests (`20/28`); HOLD Next-Phase Promotion Pending One Final `v13` Smoke Gate:**
`v12` successfully fixed every single `v11` regression we targeted—restoring `tile_conv` spatial sharpness, eliminating `bc_aux` low-elixir over-spam, unblocking `best_det` (`upd 200`) and both `u100`/`u200` anchor refreshes, crushing `v11_u300` and beating `v10_u290`, `v9_u500`, and `v8_u500` in Hog 2.6 EQ H2H mirrors, and going `10-2 det / 11-1 mir` (`91.7%`) against `SearchTeacher(d=1)`. However, **weakening `bc_aux` slot supervision `12.5×` by Stage 6 + refreshing `anchor_model` at `u200` (which already had `EQ=0`) allowed PPO to discover a 6-card `MightyMiner + AB0` beatdown equilibrium that abandoned `Earthquake` (`0/300` live `det` plays, `97.6%` hand-held) and starved `HogRider` (`6/300` live `det` plays)**, dropping tactical micro-tests from `v12_bc_init`'s `23/28 det / 25/28 sto` to `20/28 det / 22/28 sto`:

1. **Spatial Sharpness & `det-vs-sto` Consistency Fully Restored (`H_tile: 2.707 → 1.879`, Gap: `16.7 pp → 4.2 pp`):** Attenuating `mirror_kl_tile_peak_weight` (`0.50 → 0.10`), `mirror_kl_tile_weight` (`0.50 → 0.30`), and Stage 0 `bc_mirror_logit_mse_coef` (`0.05 → 0.015` with `0.25` tile weight on `is_play` steps) lifted `v12_bc_init sto` by **`+168.5` Elo** (`1178.7 → 1347.2`, `62.5%` Scripted, `83.3%` Teacher_d0, **`25/28`** micro-tests). Across PPO, logged `H_tile` stayed crisp (`1.31 → 1.88`, ending at **`1.879`** vs `v11`'s `2.707`; shared-probe `H_tile = 1.472` vs `v11_u300`'s `2.226`, `conv_std = 2.48` vs `1.72`), logged `mir_kl` fell to a record **`0.0338`**, and `v12_u300` slashed the `det-vs-sto` gap to **`+4.2 pp` Scripted / `+4.2 pp` Teacher** (`1490.8 det` vs `1442.3 sto`), passing the `< 5.0 pp` gate.
2. **Elixir Discipline, Cross-Version H2H Dominance, & Replay Sweeps Hit New Highs:** Removing `PLAY_CARD` bias from `bc_aux` (`bc_aux_type_weight=0.0`, `8`-step GRU burn-in) dropped `p_play` (`0.206 → 0.167`) and restored disciplined H2H pacing (`2.96–3.27` mean elixir vs `v11`'s `2.58–2.74`). `v12_u300` swept all intra-`v12` mirrors, beat `v11_u300` (`62.5% det / 58.3% sto / 79.2% mir`), `v10_u290` (`58.3% det / 75.0% sto`), `v9_u500` (`58.3% det / 54.2% mir`), and `v8_u500` (`58.3% det`), hit `10-2 det / 11-1 mir` (`91.7%`) vs `SearchTeacher(d=1)`, and swept `4-0` vs `ScriptedBot` on full-match deterministic replays (`5-1` overall, including `3-0` wins in `103.1s` and `134.2s`). `v12_u260 mir` tied our all-time `1518.8` Elo record (`11-1` `d1`, `66.7%` H2H vs `v10_u290`).
3. **CRITICAL FAILURE — "6-Card `MightyMiner` Beatdown" Dead-Slot Collapse (`EQ=0/300`, `Hog=6/300`, `20/28` Micro-Tests):** Lowering `bc_aux_coef` (`0.030 → 0.008`), running `bc_aux_interval=2` on only `1/12` minibatches (`epoch 0, mb 0`), and firing `_maybe_refresh_anchor` at `u200` (which already played `0/300` `EQ`, locking `EQ=0` into `anchor_model`) allowed PPO vs Phase 1 bots to overfit to `MightyMiner + AB0 (10.9/g)` + `Firecracker/Skeletons/Spirit/Log`. `v12_u300` held `Earthquake` in hand for **`97.6%`** of all live `det` steps (`3,044/3,118`, **`0/300` plays**, `0` plays across all 6 full-match replays) and `HogRider` for **`79.9%`** of steps (`2,491/3,118`, **`6/300` plays**). On tactical drills, `MightyMiner` (`+2.82`, `P=0.96`) suppressed `Earthquake` (`-1.50`, `P=0.01`) and `Evo Cannon` (`-3.21`, `P=0.02`), failing all 3 Hog/EQ offensive drills + `evo_cannon_barrage_defense` (`20/28 det / 22/28 sto`).
4. **Residual Left-Lane Drift (`68.3%` `Left%`, `mir_tv_tile=0.1356`) & `AB0` Own-Side Waste (`9.1%`):** Despite sharp `H_tile` (`1.47–1.88`) and low `mir_kl` (`0.0338`), `v12_u300` favored the left lane (`68.3%`), leaving `mir_tv_tile=0.1356 > 0.10` and `u300 det_mir = 1420.9` below `1490.8 det` (though `mir` still beat `det` `11-1` vs `10-2` on `SearchTeacher(d=1)`), while `AB0` spiked to `10.9/g` (`77` in 300-play rollout, `9.1%` wasted on own side `y <= 15`).

### `v12` Exit-Gate Scorecard

| Exit Gate (`v12` Smoke) | Target | `v12_best_det` (`u200`) (`det` / `sto` / `det_mir`) | `v12_u260` (`upd 260`) (`det` / `sto` / `det_mir`) | `v12_u270` (`upd 270`) (`det` / `sto` / `det_mir`) | `v12_latest` (`u300`) (`det` / `sto` / `det_mir`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `100.0% / 100.0% / 100.0%` | `95.8% / 95.8% / 100.0%` | `100.0% / 100.0% / 100.0%` | `100.0% / 100.0% / 100.0%` | **PASS** (100% at `u200/u270/u300`) |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `79.2% / 75.0% / 75.0%` | `70.8% / 58.3% / 83.3%` | `79.2% / 66.7% / 66.7%` | `83.3% / 79.2% / 70.8%` | **PASS** (`u200` & `u300` clear all 3 modes) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `87.5% / 83.3% / 83.3%` | `87.5% / 79.2% / 91.7%` | `87.5% / 87.5% / 83.3%` | `87.5% / 83.3% / 87.5%` | **PASS** (all 12 modes `79.2%–91.7%`) |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | `66.7% / 75.0% / 58.3%` | `58.3% / 50.0% / 91.7%` | `83.3% / 66.7% / 58.3%` | **`83.3% / 75.0% / 91.7%`** | **PASS** at `u300` (`10-2 / 9-3 / 11-1`) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | `+4.2 pp` S / `+4.2 pp` T | `+12.5 pp` S / `+8.3 pp` T | `+12.5 pp` S / `+0.0 pp` T | **`+4.2 pp` S / `+4.2 pp` T** | **PASS** (`u200` & `u300` `4.2 pp`) |
| **`det_mir >= det`** | `>= det` | `-44.5` Elo (`1420.9` vs `1465.4`) | **`+118.0` Elo (`1518.8` vs `1400.8`)** | `-83.4` Elo (`1382.0` vs `1465.4`) | `-69.9` Elo (`1420.9` vs `1490.8`) | **PARTIAL** (`u260 mir` `+118.0` Elo; `u300 mir` `-69.9` Elo on S) |
| **High-Elixir Freeze (`@10` elix)** | `< 1.0%` | `0.00 / 0.00 / 0.01%` | `0.00%` | `0.00%` | `0.02 / 0.00 / 0.02%` | **PASS** (`0.00%–0.02%` across all runs) |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `20/28 / 19/28 / 20/28` | `21/28 / 23/28 / 20/28` | `19/28 / 20/28 / 20/28` | `20/28 / 22/28 / 20/28` | **FAIL** (`bc_init` `25/28` `sto` regressed to `20–22/28`) |
| **Card Balance (`Hog .15–.45`, `EQ >= .15`, `Log >= .10`)** | balanced | `Hog .327 (27)`, `EQ .404 (0)`, `Log .154 (10)` | `Hog .251 (19)`, `EQ .374 (1)`, `Log .172 (15)` | `Hog .198 (6)`, `EQ .364 (2)`, `Log .215 (27)` | `Hog .210 (6)`, `EQ .392 (0)`, `Log .203 (31)` | **FAIL** (`EQ=0–2/300`, `Hog=6/300` at `u270/u300`) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.10` / `<= 2.4` | `0.129` / **`1.335`** | `0.156` / **`1.437`** | `0.156` / **`1.454`** | `0.136` / **`1.472`** (`1.879` log) | **PARTIAL** (`H_tile` PASS with huge margin; `mir_tv_tl > 0.10`) |

---

## 1. Run Configuration & `v11 → v12` Evolution

### 1.1 `v11 → v12` Regularization, Mirror MSE, `bc_aux`, & Selection Changes

From [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml) and commit `442b1e1`:

| Component | `v11` (`574561a`) | `v12` (`442b1e1`) | Measured Impact in `v12` |
| :--- | :--- | :--- | :--- |
| **PPO & Stage 0 Mirror MSE** | `mirror_kl_tile_peak_weight=0.50`, `tile_weight=0.50`; Stage 0 `bc_mirror_logit_mse_coef=0.05`, `peak=0.50`, `tile_w=1.0` (all steps) | **`mirror_kl_tile_peak_weight=0.10`**, **`tile_weight=0.30`**; Stage 0 **`coef=0.015`**, **`peak=0.10`**, **`tile_w=0.25`** (`is_play` steps) | Eliminated `tile_conv` blur (`bc_init conv_std=4.27, H_tile=0.782`; PPO `H_tile=1.472` probe / `1.879` log vs `v11` `2.707`), lifted `bc_init sto` `+168.5` Elo (`1178.7 → 1347.2`), cut `mir_kl` to `0.0338`, but left `mir_tv_tile=0.1356` (`68.3%` `Left%`) |
| **De-Biased, Annealed, Burn-In `bc_aux`** | `coef=0.05` (flat), `interval=1`, `3.0× PLAY` bias in `type_nll`, `sb_cap=0.75`, `sb_weight=2.0`, `tile_w=0.5`, `burn_in=0` | **`coef=0.030 → 0.008`** (`250` upd), **`interval=2`**, **`type_weight=0.0`**, **`sb_cap=0.50`**, **`sb_weight=1.5`**, **`tile_weight=0.2`**, **`burn_in=8`** | Eliminated over-playing spam (`p_play` `0.206 → 0.167`, H2H elix `2.96–3.27`), **but** `12.5×` weaker Stage 6 slot pull (`0.008` × `1/2` updates × `1/6` epoch/mb) failed to prevent `EQ=0 / Hog=6` collapse |
| **Card-Blind Slot Reg & Anchor Refresh** | `slot_uniform_kl=0.010`, `slot_logit_l2=0.002`, `best_det_min_update=25`, `_det_improved` gate | **`slot_uniform_kl=0.015`**, **`slot_logit_l2=0.003`**, **`best_det_min_update=100`**, unblocked `_maybe_refresh_anchor` (`detMean >= 0.60`) | Restored post-curriculum `best_det` (`upd 200`, `0.875`) and fired `anchor_refresh` at both `u100` and `u200`, **but** `u200` refresh baked `EQ=0` into `anchor_model` |
| **Reward Shaping & Eval** | `beta_hp=0.35`, `det_eval_episodes=24` | `beta_hp=0.35`, `det_eval_episodes=24` *(kept)* | Maintained clean critic calibration (`EV = 0.850–0.936`, `vo_loss = 0.0368`, `vf_loss = 0.0127`) |

### 1.2 BC Warm-Start (`Stage 0`)

From `bc_init.pt` (`update=0`) and [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml):
- **Dataset:** `300` raw episodes (`600` post-mirror across `2` DDP ranks, `12` epochs, `lr=1.0e-3`, `teacher_depth=0`, `teacher_d1_prob=0.25`, `opponent_mix`: `random 0.30 / scripted 0.45 / search_d0 0.25`, `bc_mirror_logit_mse_coef=0.015`, `bc_mirror_tile_peak_weight=0.10`, `bc_mirror_tile_weight=0.25` on `is_play` steps).
- **Final BC Metrics (`bc_init.pt`):** `bc_teacher_wr = 0.700`, `bc_final_loss = 0.5787` (`bc_type_nll = 0.0291`, `bc_slot_nll = 0.2205`, `bc_tile_nll = 0.2228`, **`bc_mir_loss = 0.2324`**).
- **Immediate `v12_bc_init` Gauntlet Baseline:** **`1285.4` `det` / `1347.2` `sto` / `1300.0` `det_mir`** Elo (`100%/58.3%/66.7%` `det`, **`95.8%/62.5%/83.3%`** `sto`, `100%/54.2%/75.0%` `det_mir`), **`23/28 det / 25/28 sto / 23/28 det_mir`** micro-tests, balanced live `det` plays (`25` `HogRider`, `53` `Earthquake`, `32` `BarbLog`, `38` `Cannon`, `24` `MightyMiner`), sharp `conv_std = 4.27` (`H_tile = 0.782` on shared probe vs `v11_bc_init` `2.418`), and clean `det-vs-sto` parity (`sto` actually outperformed `det` by `+61.8` Elo).

---

## 2. Comprehensive Quantitative Scorecard

### 2.1 Training-Curve Milestones & 6-Stage Summary (`metrics.jsonl`, `300` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `det(S / T)` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `fbc_kl` | `mir_kl` | `bc_aux` | `EV` | `vf` / `vo_loss` | `lr` | `sps` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `6,281` | `0.667` | `1.00` | `0.00` | `0.00` | — | — | `0.162` | `0.036` | `0.406` | `0.882` | `0.031 (0.035)` | `0.031` | `0.161` | `0.246` | `0.894` | `0.0078 / 0.0777` | `3.0e-04` | `235.9` |
| **`10`** | `62,902` | `0.550` | `1.00` | `0.47` | `0.62` | — | — | `0.187` | `0.049` | `0.565` | `1.146` | `0.280 (0.034)` | `0.280` | `0.082` | `0.000` *(skip)* | `0.869` | `0.0158 / 0.0554` | `2.9e-04` | `238.7` |
| **`25`** | `157,376` | `0.620` | `1.00` | `0.44` | `0.60` | — | `0.71 / 0.83` | `0.185` | `0.056` | `0.650` | `1.221` | `0.430 (0.033)` | `0.430` | `0.071` | `0.848` | `0.793` | `0.0211 / 0.0612` | `2.8e-04` | `217.3` |
| **`50`** | `315,297` | `0.730` | `0.99` | `0.57` | `0.78` | — | `0.67 / 0.92` | `0.195` | `0.074` | `0.709` | `1.468` | `0.559 (0.030)` | `0.559` | `0.059` | `0.000` *(skip)* | `0.760` | `0.0164 / 0.0478` | `2.7e-04` | `227.2` |
| **`75`** | `472,936` | `0.620` | `0.98` | `0.57` | `0.70` | — | `0.58 / 0.92` | `0.189` | `0.066` | `0.692` | `1.627` | `0.650 (0.028)` | `0.650` | `0.052` | `1.347` | `0.809` | `0.0130 / 0.0473` | `2.5e-04` | `234.1` |
| **`100`** | `630,835` | `0.610` | `0.97` | `0.60` | `0.72` | — | `0.58 / 0.71` | `0.200` | `0.095` | `0.685` | `1.752` | `0.718 (0.025)` | `0.718` | `0.046` | `0.000` *(skip)* | `0.876` | `0.0113 / 0.0471` | `2.3e-04` | `201.0` |
| **`125`** | `788,658` | `0.650` | `0.95` | `0.50` | `0.62` | `0.73` | `0.50 / 0.75` | `0.182` | `0.097` | `0.713` | `1.874` | `0.676 (0.023)` | `0.795` | `0.045` | `0.940` | `0.873` | `0.0098 / 0.0411` | `2.2e-04` | `173.7` |
| **`150`** | `947,207` | `0.650` | `0.96` | `0.58` | `0.64` | `0.72` | `0.38 / 0.71` | `0.172` | `0.147` | `0.703` | `1.776` | `0.829 (0.020)` | `0.912` | `0.053` | `0.000` *(skip)* | `0.791` | `0.0180 / 0.0424` | `2.0e-04` | `159.2` |
| **`175`** | `1,106,474` | `0.740` | `0.98` | `0.49` | `0.79` | `0.80` | `0.67 / 0.83` | `0.145` | `0.136` | `0.702` | `1.550` | `0.865 (0.018)` | `0.963` | `0.047` | `0.837` | `0.936` | `0.0063 / 0.0542` | `1.8e-04` | `157.9` |
| **`200`** | `1,265,152` | `0.770` | `0.97` | `0.60` | `0.84` | `0.74` | **`0.83 / 0.92`** | `0.178` | `0.121` | `0.668` | `1.668` | `0.691 (0.015)` | `0.789` | `0.055` | `0.000` *(skip)* | `0.851` | `0.0066 / 0.0263` | `1.7e-04` | `166.9` |
| **`202`** | `1,277,835` | **`0.830`** | `0.97` | `0.59` | `0.84` | `0.74` | `0.83 / 0.92` | `0.160` | `0.122` | `0.679` | `1.616` | `0.541 (0.015)` | `0.733` | `0.050` | `0.000` *(skip)* | `0.902` | `0.0088 / 0.0476` | `1.7e-04` | `166.5` |
| **`225`** | `1,423,844` | `0.780` | `0.98` | `0.58` | `0.84` | `0.75` | `0.67 / 0.88` | `0.161` | `0.111` | `0.669` | `1.604` | `0.619 (0.013)` | `0.848` | `0.058` | `1.490` | `0.893` | `0.0081 / 0.0305` | `1.5e-04` | `167.0` |
| **`250`** | `1,582,918` | `0.730` | `0.97` | `0.63` | `0.82` | `0.67` | `0.79 / 0.92` | `0.168` | `0.104` | `0.714` | `1.699` | `0.646 (0.010)` | `0.857` | `0.039` | `0.000` *(skip)* | `0.776` | `0.0118 / 0.0365` | `1.3e-04` | `158.6` |
| **`260`** | `1,646,563` | `0.810` | `0.97` | `0.66` | `0.80` | `0.72` | `0.79 / 0.92` | `0.159` | `0.110` | `0.702` | `1.764` | `0.626 (0.010)` | `0.816` | `0.041` | `0.000` *(skip)* | `0.936` | `0.0085 / 0.0672` | `1.3e-04` | `158.8` |
| **`266`** | `1,684,700` | `0.780` | `0.97` | **`0.69`** | `0.81` | `0.74` | `0.79 / 0.92` | `0.171` | `0.110` | `0.693` | `1.703` | `0.711 (0.010)` | `0.891` | `0.045` | `0.000` *(skip)* | `0.758` | `0.0164 / 0.0503` | `1.2e-04` | `159.1` |
| **`270`** | `1,710,131` | `0.770` | `0.96` | `0.67` | `0.79` | `0.77` | `0.79 / 0.92` | `0.174` | `0.100` | `0.667` | `1.764` | `0.713 (0.010)` | `0.930` | `0.046` | `0.000` *(skip)* | `0.851` | `0.0115 / 0.0367` | `1.2e-04` | `150.3` |
| **`275`** | `1,742,012` | `0.700` | `0.97` | `0.68` | `0.81` | `0.73` | `0.79 / 0.83` | `0.178` | `0.116` | `0.663` | `1.779` | `0.753 (0.010)` | `0.957` | `0.041` | `1.462` | `0.887` | `0.0097 / 0.0462` | `1.2e-04` | `152.5` |
| **`290`** | `1,837,691` | `0.740` | `0.97` | `0.60` | `0.79` | `0.69` | `0.79 / 0.83` | `0.180` | `0.090` | `0.670` | `1.746` | `0.659 (0.010)` | `0.858` | `0.042` | `0.000` *(skip)* | `0.887` | `0.0106 / 0.0535` | `1.1e-04` | `167.4` |
| **`300`** | `1,901,384` | `0.800` | `0.96` | `0.66` | `0.76` | `0.69` | `0.67 / 0.92` | `0.167` | `0.097` | `0.664` | `1.879` | `0.712 (0.010)` | `0.933` | `0.034` | `0.000` *(skip)* | `0.850` | `0.0127 / 0.0368` | `1.0e-04` | `160.5` |

*(Peak `win_rate_100 = 0.830` after `upd 20` occurred at `upd 202`; peak `wr100_scripted = 0.690` occurred at `upd 266`. Because `bc_aux_interval = 2`, even updates log `bc_aux_loss = 0.000` and odd updates execute `_compute_bc_aux_loss`. Unlike `v11` where `upd 200` was deadlocked, `_maybe_refresh_anchor` fired cleanly at BOTH **`upd 100`** [`bc_kl` `0.7180 → 0.6861` vs `fbc` `0.8110`] AND **`upd 200`** [`bc_kl` `0.6913 → 0.5080` vs `fbc` `0.7382`], and `best_det.pt` updated cleanly at `upd 100` → `upd 175` → **`upd 200` [`detMean = 0.875`]**.)*

| Stage (Updates) | Steps Span (`Δ`) | Duration | Eff. `sps` | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` | `fbc_kl` | `mir_kl` | `bc_aux` (`all / active`) | `EV` | `vf` / `vo_loss` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stabilization (`1–50`)** | `0.0k → 315.3k` (`315.3k`) | `1,482.9 s` | `212.6/s` | `0.621` | `0.996` | `0.476` | `0.648` | — | `0.185` | `0.054` | `0.617` | `1.312` | `0.401` | `0.401` | `0.0782` | `0.339 / 0.678` | `0.839` | `0.0149 / 0.0575` |
| **2. Pre-Curriculum Climb (`51–100`)** | `315.3k → 630.8k` (`315.5k`) | `1,547.0 s` | `204.0/s` | `0.668` | `0.979` | `0.581` | `0.727` | — | `0.196` | `0.076` | `0.696` | `1.686` | `0.699` | `0.699` | `0.0504` | `0.529 / 1.058` | `0.849` | `0.0132 / 0.0525` |
| **3. Curriculum & PFSP Entry (`101–150`)** | `630.8k → 947.2k` (`316.4k`) | `2,068.5 s` | `152.9/s` | `0.668` | `0.958` | `0.554` | `0.638` | `0.728` | `0.187` | `0.104` | `0.690` | `1.872` | `0.717` | `0.825` | `0.0466` | `0.521 / 1.043` | `0.835` | `0.0134 / 0.0478` |
| **4. Consolidation & `u200` Peak (`151–200`)** | `947.2k → 1265.2k` (`317.9k`) | `2,144.4 s` | `148.3/s` | `0.715` | `0.969` | `0.555` | `0.733` | `0.775` | `0.156` | `0.128` | `0.693` | `1.610` | `0.797` | `0.890` | `0.0473` | `0.783 / 1.567` | `0.846` | `0.0123 / 0.0485` |
| **5. KL Anneal Completion (`201–250`)** | `1265.2k → 1582.9k` (`317.8k`) | `2,120.4 s` | `149.9/s` | `0.749` | `0.974` | `0.613` | `0.820` | `0.732` | `0.164` | `0.113` | `0.685` | `1.612` | `0.625` | `0.835` | `0.0483` | `0.890 / 1.780` | `0.826` | `0.0117 / 0.0379` |
| **6. Post-Anneal Floor (`251–300`)** | `1582.9k → 1901.4k` (`318.5k`) | `2,139.4 s` | `148.8/s` | `0.743` | `0.968` | `0.638` | `0.802` | `0.704` | `0.167` | `0.101` | `0.679` | `1.755` | `0.685` | `0.884` | `0.0406` | `0.897 / 1.794` | `0.856` | `0.0110 / 0.0453` |

### 2.2 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Probe

Evaluated via vectorized `VectorBattle(24, 2)` / `VectorBattle(12, 2)` across `24` games per matchup (`12` games vs `SearchTeacher(d=1)`, `META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults, `0` draws, `0` truncations; `V_full` is CTDE-training-only and omitted during evaluation):

| Opponent | Agent | WR (`det` / `sto` / `mir`) | Crown Diff | `@10` Elix (`det/sto/mir`) | Cards/G (`det/sto/mir`) | Ab/G (`det/sto/mir`) | `V_obs` (`Actual`) | Anchored Elo (`det` / `sto` / `mir`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random (24g)** | `v12_bc_init` | `100.0% / 95.8% / 100.0%` | `+2.12 / +1.79 / +2.08` | `0.01 / 0.01 / 0.01%` | `31.8 / 33.4 / 29.8` | `4.4 / 4.7 / 4.3` | `+0.49(+1.00) / +0.46(+0.92) / +0.52(+1.00)` | `1285.4 / 1347.2 / 1300.0` |
|  | `v12_best_det` (`u200`) | `100.0% / 100.0% / 100.0%` | `+2.46 / +2.21 / +2.29` | `0.00%` | `25.4 / 29.2 / 28.9` | `6.9 / 7.2 / 7.8` | `+0.50(+1.00) / +0.54(+1.00) / +0.53(+1.00)` | `1465.4 / 1420.9 / 1420.9` |
|  | `v12_u260` | `95.8% / 95.8% / 100.0%` | `+2.08 / +2.21 / +2.29` | `0.00%` | `27.8 / 28.0 / 28.3` | `6.8 / 7.5 / 7.2` | `+0.51(+0.92) / +0.50(+0.92) / +0.52(+1.00)` | `1400.8 / 1315.2 / 1518.8` |
|  | `v12_u270` | `100.0% / 100.0% / 100.0%` | `+2.46 / +2.29 / +2.04` | `0.00%` | `30.7 / 31.8 / 31.8` | `7.5 / 7.6 / 7.4` | `+0.57(+1.00) / +0.57(+1.00) / +0.59(+1.00)` | `1465.4 / 1400.8 / 1382.0` |
|  | `v12_latest` (`u300`) | `100.0% / 100.0% / 100.0%` | `+2.54 / +2.00 / +2.54` | `0.00%` | `27.8 / 30.7 / 28.3` | `6.8 / 8.1 / 7.4` | `+0.57(+1.00) / +0.55(+1.00) / +0.58(+1.00)` | `1490.8 / 1442.3 / 1420.9` |
| **Scripted (24g)** | `v12_bc_init` | `58.3% / 62.5% / 54.2%` | `+0.04 / +0.38 / +0.12` | `0.00%` | `43.8 / 43.3 / 48.8` | `5.3 / 4.6 / 5.0` | `+0.25(+0.17) / +0.22(+0.25) / +0.27(+0.08)` | `1285.4 / 1347.2 / 1300.0` |
|  | `v12_best_det` (`u200`) | `79.2% / 75.0% / 75.0%` | `+1.12 / +0.88 / +0.92` | `0.00 / 0.00 / 0.01%` | `33.9 / 34.9 / 37.5` | `8.9 / 9.0 / 10.2` | `+0.46(+0.58) / +0.41(+0.50) / +0.46(+0.50)` | `1465.4 / 1420.9 / 1420.9` |
|  | `v12_u260` | `70.8% / 58.3% / 83.3%` | `+0.46 / +0.38 / +1.21` | `0.00%` | `40.5 / 37.0 / 37.2` | `10.1 / 9.8 / 9.1` | `+0.35(+0.42) / +0.31(+0.17) / +0.37(+0.67)` | `1400.8 / 1315.2 / 1518.8` |
|  | `v12_u270` | `79.2% / 66.7% / 66.7%` | `+0.79 / +0.75 / +0.42` | `0.00%` | `40.8 / 38.3 / 42.7` | `10.0 / 9.2 / 10.3` | `+0.44(+0.58) / +0.43(+0.33) / +0.46(+0.33)` | `1465.4 / 1400.8 / 1382.0` |
|  | `v12_latest` (`u300`) | `83.3% / 79.2% / 70.8%` | `+0.96 / +1.04 / +0.62` | `0.02 / 0.00 / 0.02%` | `40.8 / 40.8 / 39.6` | `10.9 / 9.9 / 9.6` | `+0.46(+0.67) / +0.43(+0.58) / +0.42(+0.42)` | `1490.8 / 1442.3 / 1420.9` |
| **Teacher (d=0, 24g)** | `v12_bc_init` | `66.7% / 83.3% / 75.0%` | `+0.46 / +0.67 / +0.62` | `0.00%` | `41.1 / 37.5 / 42.0` | `5.4 / 5.3 / 5.5` | `+0.32(+0.33) / +0.40(+0.67) / +0.36(+0.50)` | `1285.4 / 1347.2 / 1300.0` |
|  | `v12_best_det` (`u200`) | `87.5% / 83.3% / 83.3%` | `+1.04 / +0.96 / +1.21` | `0.00%` | `35.2 / 35.5 / 35.1` | `9.5 / 9.2 / 9.3` | `+0.46(+0.75) / +0.48(+0.67) / +0.50(+0.67)` | `1465.4 / 1420.9 / 1420.9` |
|  | `v12_u260` | `87.5% / 79.2% / 91.7%` | `+1.08 / +1.00 / +1.21` | `0.00%` | `36.7 / 37.8 / 39.4` | `8.5 / 9.8 / 9.1` | `+0.48(+0.75) / +0.46(+0.58) / +0.47(+0.83)` | `1400.8 / 1315.2 / 1518.8` |
|  | `v12_u270` | `87.5% / 87.5% / 83.3%` | `+0.88 / +1.46 / +0.83` | `0.00%` | `42.2 / 34.4 / 33.8` | `10.3 / 8.4 / 8.4` | `+0.54(+0.75) / +0.52(+0.75) / +0.54(+0.67)` | `1465.4 / 1400.8 / 1382.0` |
|  | `v12_latest` (`u300`) | `87.5% / 83.3% / 87.5%` | `+0.96 / +1.00 / +1.38` | `0.14 / 0.00 / 0.18%` | `41.1 / 38.1 / 35.9` | `10.3 / 10.0 / 9.2` | `+0.45(+0.75) / +0.41(+0.67) / +0.47(+0.75)` | `1490.8 / 1442.3 / 1420.9` |
| **Teacher (d=1, 12g)** | `v12_best_det` (`u200`) | `66.7% / 75.0% / 58.3%` | `+0.50 / +0.83 / +0.42` | `0.00%` | `36.8 / 39.5 / 32.0` | `9.5 / 9.7 / 7.6` | `+0.37(+0.33) / +0.45(+0.50) / +0.34(+0.17)` | — |
|  | `v12_u260` | `58.3% / 50.0% / 91.7%` | `+0.50 / +0.25 / +1.25` | `0.11 / 0.05 / 0.12%` | `40.2 / 30.8 / 43.9` | `9.8 / 6.4 / 10.2` | `+0.28(+0.17) / +0.27(+0.00) / +0.37(+0.83)` | — |
|  | `v12_u270` | `83.3% / 66.7% / 58.3%` | `+1.08 / +0.67 / +0.50` | `0.12 / 0.00 / 0.06%` | `42.2 / 34.2 / 39.4` | `9.9 / 7.9 / 10.2` | `+0.40(+0.67) / +0.41(+0.33) / +0.42(+0.17)` | — |
|  | `v12_latest` (`u300`) | `83.3% / 75.0% / 91.7%` | `+1.00 / +0.75 / +1.00` | `0.00 / 0.13 / 0.00%` | `41.3 / 41.9 / 45.0` | `10.2 / 10.5 / 9.2` | `+0.36(+0.67) / +0.31(+0.50) / +0.41(+0.83)` | — |

### 2.3 28 Deterministic Tactical Micro-Tests ([`micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `v12_bc_init` (`det` / `sto` / `mir`) | `v12_best_det` (`u200`) (`det` / `sto` / `mir`) | `v12_u260` (`det` / `sto` / `mir`) | `v12_u270` (`det` / `sto` / `mir`) | `v12_latest` (`u300`) (`det` / `sto` / `mir`) | `v11_u300` / `v10_u290` (`det`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4 / 4/4 / 4/4` | `3/4 / 3/4 / 3/4` | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | `4/4 / 4/4 / 4/4` | `4/4` / `4/4` |
| `B_barb_barrel` (4) | `2/4 / 3/4 / 2/4` | `3/4 / 2/4 / 3/4` | `3/4 / 3/4 / 3/4` | `2/4 / 2/4 / 2/4` | `3/4 / 3/4 / 3/4` | `3/4` / `3/4` |
| `C_skeletons_micro` (4) | `4/4 / 4/4 / 4/4` | `3/4 / 4/4 / 3/4` | `4/4 / 4/4 / 3/4` | `3/4 / 4/4 / 4/4` | `3/4 / 4/4 / 3/4` | `4/4` / `4/4` |
| `D_evo_king_discipline` (3) | `3/3 / 3/3 / 3/3` | `2/3 / 2/3 / 2/3` | `2/3 / 3/3 / 2/3` | `2/3 / 2/3 / 2/3` | `2/3 / 2/3 / 2/3` | `3/3` / `2/3` |
| `E_espirit_reset` (3) | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3 / 3/3 / 3/3` | `3/3` / `3/3` |
| `F_hog_eq_offense` (4) | `3/4 / 4/4 / 3/4` | `2/4 / 2/4 / 2/4` | `1/4 / 2/4 / 1/4` | `1/4 / 1/4 / 1/4` | `1/4 / 1/4 / 1/4` | `2/4` / `2/4` |
| `G_mighty_miner_post2025` (4) | `3/4 / 3/4 / 3/4` | `3/4 / 2/4 / 3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 3/4 / 3/4` | `3/4 / 4/4 / 3/4` | `3/4` / `3/4` |
| `H_dual_ability_economy` (2) | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2 / 1/2 / 1/2` | `1/2` / `1/2` |
| **Total (28)** | **`23/28 / 25/28 / 23/28`** | `20/28 / 19/28 / 20/28` | `21/28 / 23/28 / 20/28` | `19/28 / 20/28 / 20/28` | `20/28 / 22/28 / 20/28` | `23/28` / `22/28` |

- **Stage 0 Peak (`25/28` `sto`):** `v12_bc_init sto` passed `4/4` `F_hog_eq_offense` and `3/3` `D_evo_king_discipline`, failing only `barb_barrel_vs_goblin_barrel`, `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control`.
- **PPO Regression (`8` failing drills in `v12_latest_u300` `det`):** `barb_barrel_vs_goblin_barrel` (`own_loss=625<=450`), `skeletons_distract_mini_pekka` (`own_loss=755<=500`), `evo_cannon_barrage_defense` (`own_loss=611<=400, plays=1`), `hog_bridge_punish_open_lane` (`en_dmg=0>=500`), `eq_hit_cannon_and_tower` (`en_dmg=0>=120`), `eq_spell_finish_low_tower` (`en_dmg=0>=120`), `mighty_miner_latest_copy_ability_retarget` (`retarget=False, bomb=False`), and `dual_ability_champion_plus_hero_control` (`ab0=False, ab1=False` — `ab1` is never legal in `Hog 2.6 EQ`). *(Note: `v12_u300 sto` recovered `4/4` `C_skeletons_micro` and `4/4` `G_mighty_miner_post2025` for `22/28`, but still failed `1/4` `F_hog_eq_offense` and `evo_cannon_barrage_defense`.)*

### 2.4 Head-to-Head Hog 2.6 EQ Mirror Matches (24 Games Each, `528` Total Games, `0` Faults)

| Matchup | Mode | WR (`W/L/D`) | Crown Diff | Mean Elix (`A / B`) | Cards/G (`A / B`) | Ab/G (`A / B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v12_u300` vs `v12_bc_init`** | `det` / `sto` | **`62.5%`** (`15/9/0`) / **`75.0%`** (`18/6/0`) | `+0.42` / `+0.58` | `3.22/2.74` / `3.19/2.80` | `51.2/54.0` / `50.9/54.3` | `11.9/4.8` / `12.5/5.0` |
| **`v12_u300` vs `v12_best_det (u200)`** | `det` / `sto` | `54.2%` (`13/11/0`) / **`58.3%`** (`14/10/0`) | `+0.08` / `+0.29` | `3.27/3.23` / `3.10/3.09` | `52.9/50.7` / `51.4/50.5` | `11.5/10.5` / `11.4/10.8` |
| **`v12_u300` vs `v12_u270`** | `det` / `sto` | **`75.0%`** (`18/6/0`) / `50.0%` (`12/12/0`) | `+0.54` / `+0.00` | `3.06/3.01` / `3.03/3.02` | `45.7/46.2` / `56.1/56.3` | `9.5/6.9` / `12.6/11.7` |
| **`v12_u300` vs `v11_u300`** | `det` / `sto` / `mir` | **`62.5%`** (`15/9/0`) / **`58.3%`** (`14/10/0`) / **`79.2%`** (`19/5/0`) | `+0.25` / `+0.29` / `+0.71` | `3.19/2.69` / `3.08/2.70` / `3.13/2.67` | `54.8/55.7` / `51.1/53.7` / `47.3/48.1` | `12.1/5.8` / `12.0/7.3` / `9.8/5.7` |
| **`v12_u300` vs `v10_u290`** | `det` / `sto` / `mir` | **`58.3%`** (`14/10/0`) / **`75.0%`** (`18/6/0`) / `45.8%` (`11/13/0`) | `+0.17` / `+0.58` / `+0.00` | `3.04/2.90` / `3.10/2.89` / `3.02/2.88` | `48.0/45.9` / `53.5/53.8` / `45.7/43.9` | `10.0/7.2` / `12.2/9.1` / `9.2/7.2` |
| **`v12_u300` vs `v10_u300`** | `det` / `sto` / `mir` | `45.8%` (`11/13/0`) / **`62.5%`** (`15/9/0`) / `41.7%` (`10/14/0`) | `-0.08` / `+0.38` / `-0.29` | `3.07/2.98` / `3.03/2.87` / `2.96/2.89` | `52.2/49.4` / `47.3/46.4` / `43.6/41.0` | `10.5/7.8` / `10.0/8.8` / `8.3/7.5` |
| **`v12_best_det (u200)` vs `v10_u290`** | `det` / `mir` | `37.5%` (`9/15/0`) / `45.8%` (`11/13/0`) | `-0.04` / `-0.12` | `2.99/2.91` / `2.94/2.88` | `45.4/45.6` / `42.2/41.8` | `9.5/7.3` / `9.0/7.4` |
| **`v12_u260` vs `v10_u290`** | `det` / `mir` | **`58.3%`** (`14/10/0`) / **`66.7%`** (`16/8/0`) | `+0.21` / `+0.46` | `3.03/2.91` / `3.00/2.86` | `50.0/48.8` / `46.2/45.7` | `9.7/7.6` / `9.9/6.5` |
| **`v12_u300` vs `v9_u500`** | `det` / `mir` | **`58.3%`** (`14/10/0`) / `54.2%` (`13/11/0`) | `+0.29` / `+0.17` | `3.14/3.07` / `3.08/3.07` | `52.9/53.8` / `52.2/53.3` | `10.9/8.2` / `11.1/8.3` |
| **`v12_u300` vs `v8_u500`** | `det` | **`58.3%`** (`14/10/0`) | `+0.21` | `3.07/2.75` | `53.4/54.9` | `10.4/8.8` |

*(Complete reversal of `v11`: `v12_u300` played every H2H mirror at **`2.96–3.27` mean elixir** [vs `v11`'s `2.58–2.74`], crushed `v11_u300` [`62.5% / 58.3% / 79.2%`], beat `v10_u290` [`58.3% det / 75.0% sto`], `v9_u500` [`58.3% / 54.2%`], and `v8_u500` [`58.3%`], and swept all intra-`v12` matches. Notice only `v12_u300 mir` vs `v10_u290` [`45.8%`] and `v10_u300` [`41.7%`] dipped slightly below `50%`, whereas `v12_u260 mir` beat `v10_u290` **`66.7%` (`16-8`)**.)*

---

## 3. Stage-by-Stage Learning & Behavioral Forensics

### 3.1 Fixed-Probe Card Preferences, Spatial Decomposition, Mirror TV, & Live 300-Play Rollouts

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent`, `tile_H`) on Shared 400-Step Probe & Live 300-Play `det` Rollout vs `ScriptedBot`

| Card (Hog 2.6 EQ) | `v10_u290` `P` (`Cent, H_tl`) | `v11_u300` `P` (`Cent, H_tl`) | `v12_bc_init` `P` (`Cent, H_tl`) | `v12_u200` `P` (`Cent, H_tl`) | `v12_u260` `P` (`Cent, H_tl`) | `v12_u270` `P` (`Cent, H_tl`) | `v12_u300` `P` (`Cent, H_tl`) | Live `det` Plays (`bc / u200 / u260 / u270 / u300`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MightyMiner`** | `0.581 (+1.47, 2.74)` | `0.598 (+1.82, 2.20)` | `0.232 (+0.25, 1.22)` | `0.579 (+1.44, 2.11)` | `0.737 (+1.92, 2.35)` | `0.772 (+2.08, 2.48)` | `0.611 (+1.63, 2.55)` | `24 / 58 / 54 / 57 / 54` |
| **`Skeletons`** | `0.426 (+0.24, 2.53)` | `0.626 (+1.00, 2.31)` | `0.764 (+2.53, 0.82)` | `0.667 (+0.97, 1.68)` | `0.643 (+0.99, 1.91)` | `0.617 (+0.94, 1.70)` | `0.652 (+1.13, 2.18)` | `47 / 60 / 59 / 58 / 58` |
| **`ElectroSpirit`** | `0.411 (+0.78, 0.59)` | `0.341 (+0.57, 2.08)` | `0.598 (+1.89, 0.26)` | `0.359 (+0.53, 0.71)` | `0.378 (+0.63, 1.30)` | `0.435 (+0.90, 1.16)` | `0.386 (+0.82, 1.60)` | `51 / 59 / 61 / 62 / 60` |
| **`HogRider`** | `0.462 (+0.91, 0.63)` | `0.602 (+1.90, 0.67)` | `0.742 (+2.66, 0.41)` | `0.327 (+0.52, 0.46)` | `0.251 (+0.19, 0.56)` | `0.198 (-0.10, 0.58)` | `0.210 (-0.20, 0.57)` | `25 / 27 / 19 / 6 / 6` |
| **`BarbLog`** | `0.259 (-0.26, 2.05)` | `0.106 (-0.67, 3.28)` | `0.080 (-1.09, 0.83)` | `0.154 (-0.58, 1.19)` | `0.172 (-0.48, 1.42)` | `0.215 (-0.23, 1.41)` | `0.203 (-0.30, 1.42)` | `32 / 10 / 15 / 27 / 31` |
| **`Earthquake`** | `0.283 (-0.34, 1.23)` | `0.475 (+0.23, 1.70)` | `0.466 (+0.47, 0.86)` | `0.404 (+0.06, 1.69)` | `0.374 (-0.13, 1.66)` | `0.364 (-0.17, 1.69)` | `0.392 (-0.06, 1.65)` | `53 / 0 / 1 / 2 / 0` |
| **`Firecracker`** | `0.295 (+0.03, 1.31)` | `0.206 (-0.32, 1.92)` | `0.245 (-0.48, 0.54)` | `0.261 (-0.06, 1.06)` | `0.279 (+0.09, 0.96)` | `0.271 (+0.05, 1.17)` | `0.230 (-0.19, 1.33)` | `30 / 48 / 53 / 52 / 53` |
| **`Cannon`** | `0.295 (+0.06, 1.28)` | `0.149 (-0.76, 1.34)` | `0.185 (-0.71, 0.86)` | `0.252 (-0.13, 1.13)` | `0.240 (-0.14, 1.14)` | `0.197 (-0.43, 1.08)` | `0.250 (-0.15, 1.00)` | `38 / 38 / 38 / 36 / 38` |

*Hand slot balance `[s0, s1, s2, s3]` in live 300-play `det` rollouts:*
- `v12_bc_init`: `[69, 67, 75, 89]`
- `v12_best_det`: `[73, 104, 76, 47]`
- `v12_u260`: `[91, 96, 56, 57]`
- `v12_u270`: `[90, 88, 37, 85]`
- `v12_latest_u300`: `[116, 98, 24, 62]`
- *Hand-stuckness audit (`v12_u300` live 300-play rollout vs `ScriptedBot`):* In `det` (`3,118` macro steps), `Earthquake` sat unplayed in hand for **`3,044` steps (`97.6%`, `0` plays)** and `HogRider` sat for **`2,491` steps (`79.9%`, `11` plays in that seed set / `6` in probe seed set)**; even in `sto` (`2,897` macro steps), `Earthquake` sat **`2,678` steps (`92.4%`, `5` plays)** and `HogRider` sat **`2,127` steps (`73.4%`, `16` plays)**.

#### Shared 400-Step Probe: `P(PLAY)` by Elixir & Threat, Spatial Decomposition, Mirror TV, & `AB0`

| Checkpoint | `[0,3)` | `[3,5)` | `[7,9)` | `threat_Y / threat_N` | `P(AB0\|leg)` | `conv / prior / tot std` | `top1_p / H_tl` | `mir_tv (T / S / Tl)` | `Left%` (live) | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v10_u290`** | `0.103` | `0.268` | `0.500` | `0.270 / 0.119` | `0.106` | `2.12 / 2.31 / 3.04` | `0.512 / 1.706` | `(0.0125, 0.0124, 0.1294)` | — | — |
| **`v11_u300`** | `0.139` | `0.315` | `0.498` | `0.327 / 0.144` | `0.074` | `1.72 / 2.00 / 2.76` | `0.426 / 2.226` | `(0.0122, 0.0143, 0.1035)` | — | — |
| **`v12_bc_init`** | `0.106` | `0.241` | `0.500` | `0.292 / 0.081` | `0.038` | `4.27 / 2.47 / 4.88` | `0.718 / 0.782` | `(0.0060, 0.0232, 0.1764)` | `61.3%` | `36 / 100.0% / 17.5 / 13.9%` |
| **`v12_best_det`** | `0.094` | `0.173` | `0.498` | `0.230 / 0.066` | `0.158` | `3.06 / 1.98 / 3.57` | `0.568 / 1.335` | `(0.0093, 0.0178, 0.1291)` | `57.3%` | `70 / 91.4% / 19.4 / 5.7%` |
| **`v12_u260`** | `0.098` | `0.168` | `0.500` | `0.229 / 0.066` | `0.120` | `2.67 / 2.10 / 3.37` | `0.556 / 1.437` | `(0.0092, 0.0151, 0.1556)` | `62.7%` | `67 / 89.6% / 19.5 / 4.5%` |
| **`v12_u270`** | `0.092` | `0.192` | `0.500` | `0.226 / 0.082` | `0.104` | `2.81 / 2.10 / 3.54` | `0.550 / 1.454` | `(0.0078, 0.0154, 0.1561)` | `60.3%` | `72 / 94.4% / 19.5 / 4.2%` |
| **`v12_latest_u300`** | `0.104` | `0.172` | `0.499` | `0.242 / 0.065` | `0.122` | `2.48 / 2.10 / 3.25` | `0.550 / 1.472` | `(0.0069, 0.0138, 0.1356)` | `68.3%` | `77 / 97.4% / 18.9 / 9.1%` |

*(Note: All 7 rows above were evaluated on the identical 400-step shared trajectory; `[5,7)` bucket was near-empty [`0.000–0.033`] on that trajectory. On `v12_u300`'s live 300-play `det` trajectory, `49.9%` of macro steps were in `[0,3)` and `39.7%` in `[3,5)`, with `0.00–0.02%` `@10` freeze across all gauntlets.)*

#### Placement Geometry Shifts (`mean_row / bridge >= 12%` in 300-Play Live `det` Rollouts)

| Card | `v12_bc_init` | `v12_best_det (u200)` | `v12_u260` | `v12_u270` | `v12_latest (u300)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Cannon`** | `10.05 / 0.0%` (`n=38`) | `10.26 / 2.6%` (`n=38`) | `10.53 / 0.0%` (`n=38`) | `10.86 / 0.0%` (`n=36`) | `10.84 / 0.0%` (`n=38`) |
| **`MightyMiner`** | `13.54 / 95.8%` (`n=24`) | `11.53 / 70.7%` (`n=58`) | `12.37 / 83.3%` (`n=54`) | `13.26 / 91.2%` (`n=57`) | `12.39 / 79.6%` (`n=54`) |
| **`Firecracker`** | `6.90 / 36.7%` (`n=30`) | `9.04 / 54.2%` (`n=48`) | `8.77 / 50.9%` (`n=53`) | `8.38 / 50.0%` (`n=52`) | `8.77 / 45.3%` (`n=53`) |
| **`HogRider`** | `14.00 / 100.0%` (`n=25`) | `14.00 / 100.0%` (`n=27`) | `14.00 / 100.0%` (`n=19`) | `14.00 / 100.0%` (`n=6`) | `14.00 / 100.0%` (`n=6`) |
| **`Earthquake`** | `20.81 / 92.5%` (`n=53`) | `0.00 / 0.0%` (`n=0`) | `19.00 / 100.0%` (`n=1`) | `20.00 / 100.0%` (`n=2`) | `0.00 / 0.0%` (`n=0`) |
| **`BarbLog`** | `13.84 / 87.5%` (`n=32`) | `16.90 / 100.0%` (`n=10`) | `16.87 / 100.0%` (`n=15`) | `15.78 / 100.0%` (`n=27`) | `15.61 / 100.0%` (`n=31`) |
| **`Skeletons`** | `11.40 / 66.0%` (`n=47`) | `12.12 / 70.0%` (`n=60`) | `11.93 / 72.9%` (`n=59`) | `12.36 / 77.6%` (`n=58`) | `12.09 / 77.6%` (`n=58`) |
| **`ElectroSpirit`** | `11.25 / 70.6%` (`n=51`) | `11.75 / 67.8%` (`n=59`) | `11.36 / 65.6%` (`n=61`) | `11.82 / 69.4%` (`n=62`) | `12.38 / 78.3%` (`n=60`) |

### 3.2 Stage-by-Stage Learning Progression (`Stage 0 → Stage 6`)

1. **Stage 0 — Balanced Mirror-Regularized BC Warm-Start (`upd 0`):**
   - Attenuating `bc_mirror_logit_mse_coef` (`0.05 → 0.015`), `bc_mirror_tile_peak_weight` (`0.50 → 0.10`), and `bc_mirror_tile_weight` (`1.0 → 0.25` on `is_play` steps) completely prevented `v11`'s Stage 0 spatial collapse. `v12_bc_init` retained sharp `tile_conv` logits (`conv_std = 4.27`, `H_tile = 0.782` on shared probe vs `v11` `2.418`), jumped **`+168.5` Elo in `sto`** (`1178.7 → 1347.2`, `62.5%` Scripted, `83.3%` Teacher_d0), passed **`25/28` `sto` micro-tests**, and played all 8 cards cleanly (`Hog 25, EQ 53, Log 32, MM 24, Cannon 38`).
2. **Stage 1 — Fast Stabilization & Sharp Policy Preservation (`upd 1–50`, `0 → 315.3k` steps):**
   - DDP ran at **`212.6/s`** (`+7%` faster than `v11` thanks to `bc_aux_interval=2`). `mir_kl` dropped `0.161 → 0.059`, `H_tile` stayed razor-sharp (`0.882 → 1.468`), `p_play` remained disciplined (`0.185` mean), `EV` averaged `0.839`, and `det_eval` hit `0.67 / 0.92` by `upd 50`.
3. **Stage 2 — Pre-Curriculum Climb & First Anchor Refresh (`upd 51–100`, `315.3k → 630.8k` steps):**
   - `WR_S` rose `0.476 → 0.581` and `WR_T` `0.648 → 0.727` while `H_tile` held `1.686` mean (`1.752` at `u100`). Because `best_det_min_update=100` blocked noisy early spikes (`u50` `0.7917` was ignored), `best_det.pt` initialized cleanly at `u100`, and `_maybe_refresh_anchor` fired on schedule at `u100` (`bc_kl` `0.7180 → 0.6861` vs `fbc` `0.8110` at `u101`).
4. **Stage 3 — Curriculum & PFSP Entry (`upd 101–150`, `630.8k → 947.2k` steps):**
   - Introducing `search_d0 35% + self_snapshot 25%` slowed throughput `204.0/s → 153.0/s`. `WR_SF` started strong (`0.728` mean), `H_tile` peaked modestly at `1.874` (`u125`) before tightening back to `1.776` (`u150`), and active `bc_aux_loss` stayed `1.043` (`u125–150` `det` dipped temporarily to `0.50–0.38 / 0.71–0.75` during initial self-play adjustment).
5. **Stage 4 — Consolidation, `u200` `best_det` Peak, & `EQ=0` Anchor Contamination (`upd 151–200`, `947.2k → 1,265.2k` steps):**
   - `WR100` climbed to `0.715` (`WR_SF = 0.775`), `p_play` tightened to **`0.156`**, `H_tile` dropped to `1.610`, and `upd 200` hit **`0.8333` Scripted / `0.9167` Teacher (`detMean = 0.875`)**, locking `best_det.pt` (`1465.4 det / 1420.9 sto / 1420.9 mir`) and triggering the `u200` anchor refresh (`bc_kl` `0.6913 → 0.5080` at `u201`). **Crucially**, live rollouts reveal `v12_u200` had already stopped playing `Earthquake` (`0/300`) in favor of `MightyMiner` (`58/300`, `AB0 8.9/g`) + `Firecracker` (`48/300`) — so the `u200` anchor refresh permanently relaxed `slot` protection for `Earthquake`.
6. **Stage 5 — KL Anneal Completion & `1518.8` Mirror Elo Peak (`upd 201–250`, `1,265.2k → 1,582.9k` steps):**
   - `WR100` peaked at **`0.830` (`upd 202`)** and averaged **`0.749`** (`WR_T = 0.820`), `bc_kl_coef` finished annealing `0.035 → 0.010` at `u250`, `bc_aux_coef` annealed toward `0.008`, and `mir_kl` fell to `0.0387`. Right after Stage 5 (`upd 260`), `v12_u260 mir` tied the all-time **`1518.8` Elo** record (`83.3% S / 91.7% T0 / 91.7% T1` [`11-1`], `66.7%` H2H vs `v10_u290`).
7. **Stage 6 — Post-Anneal Floor, `HogRider` Starvation, & Beatdown Dominance (`upd 251–300`, `1,582.9k → 1,901.4k` steps):**
   - `WR_S` peaked at **`0.690` (`upd 266`)** (`0.638` stage mean), `mir_kl` reached its run-best **`0.0338`** (`u300`), `EV` averaged `0.856`, and `v12_u300` reached **`1490.8 det / 1442.3 sto` Elo** (`4.2 pp` gap, `10-2 det / 11-1 mir` `d1`, beating `v11`, `v10_u290`, `v9`, and `v8` in H2H). Under `bc_aux_coef = 0.008` + `interval=2` and the `u200` `EQ=0` anchor, however, `HogRider` live plays fell `19 (u260) → 6 (u270) → 6 (u300)` alongside `EQ=0/300` and `Left% = 68.3%`.

### 3.3 Full-Match Deterministic Replay Forensics ([`runs/replays/`](../runs/replays/))

| Replay (`decision_ticks=10, fast_chain=1`) | Matchup | Outcome (`Time`) | Plays / `AB0` | Mean Elix (`@10%`) | `Left%` | Card Breakdown (`Hog`, `EQ`, `MM`, `FC`, `Can`, `Log`, `Sk`, `ES`) | `v_obs` (`start → end`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| [`kaggle_v12_smoke_latest_vs_scripted_s10000`](../runs/replays/kaggle_v12_smoke_latest_vs_scripted_s10000.analysis.json) | `v12_u300` vs `hog_26_musk` (`10000`) | **`3-0 W`** (`103.1s`) | `17` / `5` (`22`) | `3.66` (`0.0%`) | `41.2%` | `Hog 0, EQ 0, MM 3, FC 3, Can 2, Log 2, Sk 3, ES 4` | `+0.296 → +0.945` |
| [`kaggle_v12_smoke_latest_vs_scripted_s10001`](../runs/replays/kaggle_v12_smoke_latest_vs_scripted_s10001.analysis.json) | `v12_u300` vs `xbow_30` (`10001`) | **`1-0 W`** (`184.1s`) | `37` / `10` (`47`) | `3.23` (`0.0%`) | `51.4%` | `Hog 1, EQ 0, MM 6, FC 6, Can 4, Log 5, Sk 7, ES 8` | `+0.329 → +0.766` |
| [`kaggle_v12_smoke_best_det_vs_scripted_s10000`](../runs/replays/kaggle_v12_smoke_best_det_vs_scripted_s10000.analysis.json) | `v12_u200` vs `hog_26_musk` (`10000`) | **`3-0 W`** (`134.2s`) | `21` / `6` (`27`) | `3.33` (`0.0%`) | `14.3%` | `Hog 2, EQ 0, MM 4, FC 3, Can 2, Log 1, Sk 4, ES 5` | `+0.312 → +0.855` |
| [`kaggle_v12_smoke_u270_vs_scripted_s10000`](../runs/replays/kaggle_v12_smoke_u270_vs_scripted_s10000.analysis.json) | `v12_u270` vs `hog_26_musk` (`10000`) | **`2-0 W`** (`184.1s`) | `36` / `7` (`43`) | `3.50` (`0.0%`) | `27.8%` | `Hog 2, EQ 0, MM 7, FC 7, Can 3, Log 2, Sk 7, ES 8` | `+0.343 → +0.891` |
| [`kaggle_v12_smoke_latest_vs_teacher`](../runs/replays/kaggle_v12_smoke_latest_vs_teacher.analysis.json) | `v12_u300` vs `Teacher_d0` (`10000`) | `0-1 L` (`184.1s`) | `35` / `7` (`42`) | `3.52` (`1.3%`) | `42.9%` | `Hog 1, EQ 0, MM 7, FC 6, Can 5, Log 2, Sk 7, ES 7` | `+0.296 → -0.754` |
| [`kaggle_v12_smoke_best_det_vs_teacher`](../runs/replays/kaggle_v12_smoke_best_det_vs_teacher.analysis.json) | `v12_u200` vs `Teacher_d0` (`10000`) | **`1-0 W`** (`184.1s`) | `34` / `11` (`45`) | `3.71` (`0.0%`) | `38.2%` | `Hog 2, EQ 0, MM 7, FC 5, Can 5, Log 2, Sk 6, ES 7` | `+0.312 → +0.849` |

*(Complete turnaround vs `v11`'s `1–4` replay record: `v12` went **`5–1` overall (`4–0` vs `ScriptedBot`, with `3–0` sweeps in `103.1s` and `134.2s`)** and `v12_u200` beat `Teacher_d0` `1–0`. Yet **`Earthquake` was played `0` times across all 6 full matches**, and `HogRider` only `0–2` times per match—confirming `v12` wins Phase 1 games purely via `MightyMiner + AB0 (5–11/match)` + `Firecracker/Skeletons/Spirit` pressure.)*

---

## 4. Detailed Root-Cause Diagnosis & Weight Drift

### Cause 1 — `12.5×` Weakened `bc_aux` Slot Pull + `u200` `EQ=0` Anchor Refresh Caused Dead-Slot Collapse (`EQ=0/300`, `Hog=6/300`)
- **Exact mechanism ([`training/ppo_learner.py:1210-1382`](../training/ppo_learner.py#L1210-L1382), [`2440-2450`](../training/ppo_learner.py#L2440-L2450), [`training/bc_warmstart.py:801-862`](../training/bc_warmstart.py#L801-L862)):**
  1. In `v12`, `bc_aux_coef` annealed `0.030 → 0.008`, `bc_aux_interval` doubled (`1 → 2`), and `_aux_loss_fn` only ran on `epoch_idx == 0 and mb_idx == 0` (`1/6` minibatches per active update = **`1/12` minibatches overall**), reducing late slot-supervision strength by **`12.5×`** vs `v11`. Meanwhile, `extract_bc_aux_chunks` only prioritized spells/buildings (`sb_cap = 0.50`) and gave no priority to `HogRider`.
  2. Against Phase 1 bots (`Random`, `Scripted`, `SearchTeacher d=0`), walking `MightyMiner` + firing `AB0` + `Firecracker`/`Skeletons`/`Spirit` yields higher immediate win rate and shaping reward than spending `4` elixir on `HogRider` or `3` elixir on `Earthquake`. By `upd 200`, live `det` already had `EQ=0/300` (`slot_logit` gap on drills: `MightyMiner +2.82 [P=0.96]` vs `Earthquake -1.50 [P=0.01]` on `eq_hit_cannon_and_tower`; `Earthquake -3.06 [P=0.02]` on `eq_spell_finish_low_tower`; `MightyMiner +0.79 [P=0.90]` vs `Cannon -3.21 [P=0.02]` on `evo_cannon_barrage_defense`; `Firecracker +0.50` vs `HogRider -1.51 [P=0.10]` on `hog_bridge_punish_open_lane`).
  3. When `_maybe_refresh_anchor` fired at `upd 200` (`ema=0.85` on the entire model including `action_head.slot_*`), it baked `u200`'s `EQ=0` slot logits into `anchor_model`, removing the `bc_kl` restoring force on `Earthquake` (`Stage 6` `EQ=0/300`, `Hog=6/300`, `slots=[116, 98, 24, 62]`).

### Cause 2 — Residual Left-Lane Spatial Asymmetry (`mir_tv_tile = 0.1356`, `Left% = 68.3%`)
- **Exact mechanism:** Lowering Stage 0 `bc_mirror_logit_mse_coef` (`0.05 → 0.015`) + `tile_w=0.25` and PPO `mirror_kl_tile_weight` (`0.50 → 0.30`) kept `H_tile` crisp (`1.472` probe / `1.879` log — `0.5–0.9` nats below the `2.4` ceiling), **but** left `bc_init` at `mir_tv_tile = 0.1764` and `v12_u300` at `mir_tv_tile = 0.1356` (`68.3%` left-lane live plays). That asymmetry explains why `u300 det_mir` dipped `-69.9` Elo vs `det` on `ScriptedBot` even while `u300 mir` beat `det` `11-1` vs `10-2` against `SearchTeacher(d=1)`.

### Cause 3 — `AB0` Over-Firing (`10.9/g`, `9.1%` Own-Side Waste) & Single-Deck `ab1` Ceiling
- `AB0` activations jumped from `5.2–7.0/g` in `v11` to `8.9–10.9/g` in `v12` (`77` activations in `300` live plays, `9.1%` own-side `y <= 15`, `mighty_miner_latest_copy_ability_retarget` failing intermittently in `det`/`mir` while passing in `sto`). Meanwhile `dual_ability_champion_plus_hero_control` remains structurally unreachable in single-deck `Hog 2.6 EQ` (`ab1` is never legal during Phase 1 training) until Phase 2 multi-deck / Hero sparring.

### Module Parameter Drift & Adam Diagnostics (`bc_init → u200 (best_det) → u260 → u270 → u300 (latest)`)

| Module Group | Params | `bc_init` Norm | Drift `bc→200` | Drift `bc→260` | Drift `bc→270` | Drift `bc→300` | Drift `200→300` | Adam `grad_rms` (`u300`) | Audit Takeaway vs `v11` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `encoders` | `92,036` | `28.654` | `7.90%` | `8.44%` | `8.43%` | `8.45%` | `3.25%` | `0.000955` | Tight & well-anchored |
| `spatial_stem` | `25,824` | `10.602` | `11.82%` | `12.52%` | `12.54%` | `12.25%` | `5.46%` | `0.001813` | Clean (`0.001813` vs `0.001963`) |
| `res_blocks` | `153,216` | `28.767` | `13.12%` | `13.77%` | `13.87%` | `13.97%` | `5.64%` | `0.000758` | Healthy trunk evolution |
| `gru` | `197,376` | `34.209` | `11.88%` | `12.65%` | `12.72%` | `12.90%` | `4.88%` | `0.000644` | Lower late drift (`1.97%` `270→300`) via `burn_in=8` |
| `head_type` | `13,828` | `14.991` | `8.07%` | `8.58%` | `8.62%` | `8.88%` | `2.21%` | `0.000491` | Disciplined (`p_play=0.167`, `4.2 pp` gap) |
| `head_slot` | `23,617` | `14.337` | `15.51%` | `16.50%` | `16.61%` | `16.48%` | `4.39%` | `0.001478` | **Largest drift (`16.48%`)** from `MM` vs `EQ/Hog` collapse |
| `head_tile_conv` | `20,425` | `13.323` | `10.51%` | `11.05%` | `11.19%` | `11.48%` | `4.61%` | `0.004143` | Sharp (`conv_std=2.48, H_tile=1.879`) |
| `head_tile_prior` | `1,852` | `9.377` | `4.07%` | `4.12%` | `4.03%` | `3.99%` | `1.62%` | `0.004045` | Still elevated RMS (`0.004045`), `3.99%` drift |
| `critic_v_full` | `40,401` | `22.373` | `10.82%` | `11.59%` | `11.66%` | `11.89%` | `3.01%` | `0.000163` | Clean (`EV=0.850–0.936, vf=0.0127`) |
| `critic_v_obs` | `33,409` | `18.573` | `12.97%` | `14.27%` | `14.48%` | `15.02%` | `3.94%` | `0.000197` | Well calibrated (`vo_loss=0.0368`) |

*(Total trainable parameters: `601,984`, plus `40,152` non-trainable `card_stats` buffer = `642,136` total parameters.)*

---

## 5. Actionable RL & Policy Improvement Plan (`v13` Fixes)

### Priority 0 — Eliminate `Earthquake`/`HogRider` Dead-Slot Collapse Without Reintroducing Over-Spam
1. **Keep `bc_aux` De-Biased, Restore Cadence & Floor ([`training/ppo_learner.py:1274-1382`](../training/ppo_learner.py#L1274-L1382), [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml)):**
   - Keep **`bc_aux_type_weight = 0.0`** and **`bc_aux_burn_in = 8`** (proven to preserve `p_play = 0.16–0.17` and `3.0–3.2` elixir discipline).
   - Restore `bc_aux_interval: 2 → 1`, raise `bc_aux_coef: 0.030 → 0.045`, and raise **`bc_aux_coef_end: 0.008 → 0.025`** (`6.25×` stronger late slot anchor).
   - Update `extract_bc_aux_chunks` ([`training/bc_warmstart.py:801-862`](../training/bc_warmstart.py#L801-L862)) to prioritize **win-condition (`HogRider`) + spells (`Earthquake`, `BarbLog`) + building (`Cannon`)** plays (`sb_cap: 0.50 → 0.65`, `sb_weight: 1.5 → 1.75`).
2. **Pin `slot` Head Anchor to `bc_init` During `_maybe_refresh_anchor` ([`training/ppo_learner.py:1210`](../training/ppo_learner.py#L1210)):**
   - When refreshing `anchor_model` at `u100`/`u200`, refresh backbone/GRU/`type_head`/`tile_head` at `ema=0.90` **while pinning `action_head.slot_enc` and `action_head.slot_head` to `bc_init`**, preventing a single-bot beatdown policy (`u200` `EQ=0`) from erasing `Earthquake`/`HogRider` slot priors. Raise `frozen_bc_kl_coef: 0.015 → 0.025` and `slot_logit_l2_coef: 0.003 → 0.005`.

### Priority 1 — Close Residual Symmetry & Left-Lane Bias (`mir_tv_tile < 0.10`, `Left% ~50%`)
1. **Moderate Symmetry Bump Using `H_tile` Headroom ([`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`configs/phase1_default.yaml`](../configs/phase1_default.yaml)):**
   - Raise Stage 0 `bc_mirror_logit_mse_coef: 0.015 → 0.025` and `bc_mirror_tile_weight: 0.25 → 0.30` (keeping `bc_mirror_tile_peak_weight = 0.10`).
   - Raise PPO `mirror_kl_tile_weight: 0.30 → 0.40` (keeping `mirror_kl_tile_peak_weight = 0.10`, `mirror_kl_coef = 0.12`, `mb_stride = 1`), pulling `mir_tv_tile` `< 0.10` and `Left%` to `48–52%` while keeping `H_tile <= 2.0`.

### Priority 2 — Preserve Verified `v12` Wins & Phase 2 Opponent Escalation
- Keep `reward.beta_hp = 0.35`, `det_eval_episodes = 24`, and `best_det_min_update = 100`.
- Once promoted to Phase 2, mixing in `SearchTeacher(d=1)` (`10–15%`) and `Everlight` sparring will naturally punish `MightyMiner`-only bridge spam and reward `Hog + EQ` combos and `Evo Cannon` defense.

### Summary `v11 → v12 → Proposed v13` Diff Table

| Parameter / Fix | `v11` | `v12` (Audited) | Proposed `v13` (`phase1_smoke`) | Target Fix |
| :--- | :---: | :---: | :---: | :--- |
| `bc_aux` (`coef` / `interval` / `type_w`) | `0.05` / `1` / `0.25` | `0.030 → 0.008` / `2` / `0.0` | **`0.045 → 0.025`** / **`1`** / `0.0` | Restores `EQ >= 15/300` & `Hog >= 25/300` without `PLAY` spam |
| `bc_aux` chunk mix (`sb_cap` / `sb_w` / `wincon`) | `0.75` / `2.0` / No | `0.50` / `1.5` / No | **`0.65`** / **`1.75`** / **`Hog+Spells+Bldg`** | Keeps `HogRider`, `Earthquake`, `BarbLog`, `Cannon` active |
| Anchor refresh & slot protection (`frozen_bc_kl` / `l2`) | `0.015` / `0.002` | `0.015` / `0.003` (`u200` unpinned) | **`0.025`** / **`0.005`** (**pin `slot_*` to `bc_init`**) | Stops `u200` anchor refresh from baking in `EQ=0` |
| PPO `mirror_kl_tile_weight` / `peak_w` | `0.50` / `0.50` | `0.30` / `0.10` | **`0.40`** / `0.10` | Pulls `mir_tv_tile < 0.10` & `det_mir >= det` while `H_tile <= 2.0` |
| Stage 0 BC mirror (`coef` / `peak_w` / `tile_w`) | `0.05` / `0.50` / `1.0` | `0.015` / `0.10` / `0.25` | **`0.025`** / `0.10` / **`0.30`** | Eliminates `bc_init` left-lane drift (`mir_tv_tl: 0.176 → <0.12`) |
| `beta_hp` / `det_eval_ep` / `best_det_min_upd` | `0.35` / `24` / `25` | `0.35` / `24` / `100` | `0.35` / `24` / `100` *(keep)* | Preserves `EV = 0.85–0.94` & post-curriculum selection |

---

## 6. Continue vs. Restart Decision, Next Steps, & Phase-Promotion Verdict

### Quantitative Option Comparison

| Option | Starting Weights | Expected Outcome | Critical Assessment / Verdict |
| :--- | :--- | :--- | :--- |
| **A. Continue `v12` (`642k`, `upd 300 → 500`)** | `v12_latest` (`1490.8 det / 1442.3 sto / 1420.9 mir`, `11-1` `d1`) | **Poor for Dead-Slot Recovery** | `anchor_model` already baked in `EQ=0`, `lr` is decayed to `1.0e-4`, `bc_aux_coef=0.008` at `interval=2` cannot revive `Earthquake` (`-1.50..-3.06`, `0/300`) or `HogRider` (`6/300`), and `642k` weights cannot transfer to `2.42M`. **Do NOT continue `v12`.** |
| **B1. Start Fresh `v13` `642k` Smoke Gate (`300` upd, `~3.2 h`) [RECOMMENDED]** | Fresh `bc_init` + `v13` Priorities 0–1 (`~3.2 h` on 2x T4 DDP) | **High (`>= 1500` Elo, `< 5 pp` gap, `det_mir >= det`, `H_tile <= 2.0`, `mir_tv_tl < 0.10`, `>= 24–25/28` drills, `EQ >= 15/300`, `Hog >= 25/300`)** | **Recommended final smoke gate:** low-cost `3.2 h` validation that Priorities 0–1 cure `v12`'s `EQ=0 / Hog=6` collapse & `Left%` drift while keeping all of `v12`'s Elo, sharpness, and H2H gains. |
| **B2. Promote Now to `2.42M` `phase1_default` / Phase 2** | Fresh `bc_init` (`2.42M`) | **Premature / High Risk Without `v13` Check** | `v12` failed micro-tests (`20/28`) and deck balance (`EQ=0/300`, `Hog=6/300`). Promoting before confirming Priorities 0–1 risks burning a `10–12 h` `2.42M` run on a 6-card `EQ=0` beatdown policy that `Everlight` building decks will punish. |

### Final Decisions

1. **Continue vs. Start Fresh: START A NEW ROUND FROM SCRATCH (`v13`) — Do NOT Continue `v12`.**
   - Extending `v12` from `upd 300` cannot undo the `u200` `EQ=0` anchor refresh or entrenched `MightyMiner` dead-slot equilibrium, and `642k` weights do not transfer to `2.42M`. *(If an immediate `642k` inference checkpoint is needed right now, **`v12_latest (u300)`** [`1490.8 det / 1442.3 sto`, `4.2 pp` gap, `10-2 det / 11-1 mir` `d1`, H2H winner over `v8–v11`] or **`v12_u260` with `mirror_average=True`** [`1518.8` Elo, `11-1` `d1`, `66.7%` vs `v10_u290`] is now our strongest `642k` policy for raw match win rate, noting its `EQ=0 / Hog=6` deck-balance caveat.)*
2. **Proceed to Next Phase (`2.42M` `phase1_default` / Phase 2 `Everlight` Curriculum)? NO — HOLD Promotion for One Final `3.2 h` `v13` Smoke Gate.**
   - **Recommended Best Next Steps:**
     1. **Implement `v13` Priorities 0–1 & Unit Tests:** Apply `bc_aux` cadence/floor/wincon fixes (`0.045 → 0.025`, `interval=1`, `sb_cap=0.65`, Hog+Spell+Building chunk priority), pin `anchor_model.action_head.slot_*` to `bc_init` during `_maybe_refresh_anchor`, raise `frozen_bc_kl_coef=0.025` & `slot_logit_l2_coef=0.005`, and bump symmetry (`mirror_kl_tile_weight=0.40`, Stage 0 `bc_mirror_logit_mse_coef=0.025`, `tile_weight=0.30`) across [`training/ppo_learner.py`](../training/ppo_learner.py), [`training/bc_warmstart.py`](../training/bc_warmstart.py), [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), and [`configs/phase1_default.yaml`](../configs/phase1_default.yaml), then verify with `pytest`.
     2. **Run `phase1_smoke_v13` (`642k`, `300` updates, `~3.2 h` on Kaggle 2x T4 DDP):** Confirm all 10 exit gates pass (`>= 1500` Elo, `< 5 pp` gap, `det_mir >= det`, `H_tile <= 2.0`, `mir_tv_tile < 0.10`, `>= 24–25/28` drills, `EQ >= 15/300`, `Hog >= 25/300`, and `>= 55%` H2H vs `v12_u300`).
     3. **Promote to `2.42M` `phase1_default.yaml` & Phase 2 Curriculum:** Immediately once `v13` clears all gates, launch fresh `2.42M` training (`1,000` updates on 2x T4 DDP) followed by Phase 2 (`SearchTeacher d=1/2` + `Everlight` sparring).
