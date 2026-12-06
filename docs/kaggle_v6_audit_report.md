# RoyaleEngine Kaggle `phase1_smoke_v6` Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-06  
**Audited Run:** `phase1_smoke_v6` (git commit `3ee44b5`, Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json), status `COMPLETE`, 2x Nvidia Tesla T4 DDP, 4 vCPUs)  
**Comparison Baselines:** `phase1_smoke_v5` (commit `b53b363`), `SearchTeacher(depth=0)` (v6 patched), `v6_bc_init` (`upd 0`)  
**Model Preset:** Compact `DilatedResNetGRU` (`564,144` trainable parameters; `32` total envs / `4` threads split `16` envs / `2` threads per GPU rank, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `500 / 500` updates · `2,078,696` env steps · `7,856.27 s` (`2.18 h` PPO + `~8.4 min` BC warm-start = `~2.32 h` total) · `~257` decisions/s end (`250–306/s` range)  

---

## Executive Summary

**Telemetry & Artifact Status:** Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json) completed cleanly with `0` faults, `0` draws, and `0` truncations across `5,435` training episodes (`3,252W / 2,183L`). Downloaded outputs in `/tmp/kaggle_v6_out/` include the full execution log (`notebookf4964cd2cc.log`), full 500-update `metrics.jsonl`, resolved config (`kaggle_phase1_smoke_v6.yaml`), `bc_init.pt` (`upd 0`), and `latest.pt` (`upd 500`). Note that `HF_TOKEN` is not configured in the local environment, so the 23 intermediate archives uploaded to `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v6` (including the `upd 363–379` training peak) were not pulled locally; providing `HF_TOKEN` would allow direct evaluation of the `upd 363` checkpoint if desired.

**Headline Verdict:** Every `v6` engineering fix worked as intended on its immediate target — **high-elixir `WAIT` paralysis is completely eliminated (`@10 elixir = 0.0%–0.2%`)**, **duplicate `CHAMP_ABILITY_0` spam dropped from `28.6%–38.7%` to `0.0%`**, **remainder 1-sequence minibatch noise dropped from `19.7%` to `0.0%`** (`adam_optim_steps = 2,998` for `500 × 3 × 2` batches), **stochastic Elo jumped to `1364.2`** (`66.7%` vs `ScriptedBot`, `83.3%` vs `SearchTeacher(d=0)`), and **training peaked dramatically higher than `v5`** (`wr100_scripted = 0.640 @ upd 363`, `wr100_search_d0 = 0.810 @ upd 379`).

**However, `v6_upd500` STILL FAILS its audit exit gates due to three severe, interconnected policy pathologies:**
1. **Total `HogRider` Extinction (`0.895 → 0.008`):** `v6_bc_init` inherited an over-aggressive `HogRider` slot logit (`+14.41`, `P = 0.895`) from the patched `SearchTeacher(d=0)`. Punished early against `ScriptedBot` and `SearchTeacher`, PPO drove `HogRider`'s conditional slot probability down **112×** to **`0.0080` (`-3.13` logit)**. Across `12 envs × 300 steps` vs `ScriptedBot` and **all 3 full-match deterministic replays (`159` total card plays)**, `v6_upd500_det` played **`0` HogRiders** (`1` in stochastic rollouts), effectively degenerating into a **7-card Hog-less MightyMiner + Firecracker bridge-spam deck** and collapsing `F_hog_eq_offense` micro-tests from `3/4` to **`1/4`** (failing even the open-lane `hog_bridge_punish_open_lane` drill!).
2. **`-37.5 pp` Deterministic-vs-Stochastic Collapse (`29.2%` vs `66.7%` vs `ScriptedBot`):** Despite `@10 elixir = 0.0%`, `v6_upd500_det` (`1178.7` Elo) underperformed `v6_upd500_sto` (`1364.2` Elo) by **`-37.5` percentage points** vs `ScriptedBot` and **`-16.6` pp** vs `SearchTeacher(d=0)`. Deterministic argmax locked onto a **`76.7%` left-lane bias** (`mir_tv_tile = 0.345`), played **`0` HogRiders**, and suppressed `CHAMP_ABILITY_0` (`P(AB0|legal) = 0.162`, firing `3.1` vs `6.5` abilities/game in `sto`). Even worse, test-time `mirror_average` (`det_mir`) dropped `SearchTeacher(d=0)` WR from `66.7%` to **`37.5%`** (`1129.2` Elo) because averaging asymmetric distributions across lanes flattened spatial commitment.
3. **Post-Peak Pullback (`upd 363 → 500`):** After peaking at `wr100_scripted = 0.640` (`upd 363`) and `wr100_search_d0 = 0.810` (`upd 379`), training regressed to `0.450` and `0.700` by `upd 500` as the frozen `bc_kl_coef_end = 0.015` (`anchor_refresh_interval = 0`) dragged the policy back toward the weaker `bc_init` anchor while `lr` decayed to `1e-4`.

### `v6` Exit-Gate Scorecard (Gates Defined in [`kaggle_v5_audit_report.md`](kaggle_v5_audit_report.md))

| Exit Gate (`v6` Smoke) | Target | `v6_upd500` Measured (`det` / `sto`) | Status |
| :--- | :---: | :---: | :---: |
| **Gauntlet vs `Random` (24g)** | `>= 95%` (det & sto) | **`95.8%`** / **`95.8%`** (`100.0%` `det_mir`) | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` (det & sto) | **`29.2%`** (`det`) / `66.7%` (`sto`) | **FAIL** |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` (det & sto) | `66.7%` (`det`) / **`83.3%`** (`sto`) | **PARTIAL** (`sto` PASS, `det` FAIL) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | **`37.5 pp`** vs `ScriptedBot` / **`16.6 pp`** vs `Teacher` | **FAIL** |
| **High-Elixir Freeze (`@10` elix det)** | `< 1.0%` | **`0.0%–0.2%`** (`0.0%` vs `Random`/`Scripted`) | **PASS** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | **`21 / 28` (`75.0%`)** (det & sto) | **FAIL** |
| **Gate Drills (`cannon_pull_hog`, `eq_hit_cannon`, `mm_4card`)** | All 3 `PASS` | `mm_4card` `PASS`; `cannon_pull_hog` & `eq_hit_cannon` `FAIL` | **FAIL** |
| **Card Balance (`Earthquake` cond. pref)** | `>= 0.15` | **`0.230`** (and `BarbLog` `0.066`, **`HogRider` `0.008`**) | **PARTIAL** (`EQ` fixed, `Hog` extinct) |
| **Duplicate `AB0` Spam & `H_tile` & `mir_tv_tl`** | `0.0%` / `<= 2.4` / `< 0.10` | **`0.0%` dup** · **`H_tile = 2.32` fixed (`2.23` log)** · **`mir_tv_tl = 0.345`** | **PARTIAL** (`dup` & `H_tile` PASS, `mir_tv` FAIL) |

---

## 1. Run Configuration & `v5 → v6` Evolution

### 1.1 `v5 → v6` Architectural, Training, & Hardware Changes

From [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`kaggle_phase1_smoke_v6.yaml`](/tmp/kaggle_v6_out/kaggle_phase1_smoke_v6.yaml), and commit `3ee44b5`:

| Component | `v5` (`b53b363`) | `v6` (`3ee44b5`) | Measured Impact in `v6` |
| :--- | :--- | :--- | :--- |
| **Compute & DDP** | 1x T4 (`32` envs / `4` threads) | **2x T4 DDP** (`16` envs / `2` threads per rank) | **+2.1% throughput only** (`257.2/s` vs `251.8/s` — CPU-bound on 4 vCPUs); halved per-rank batch to `~16` envs (`~8` per minibatch) |
| **Opponent Mix** | `R 0.70 / S 0.20 / W 0.10` | `R 0.25 / S 0.45 / T_d0 0.30` → **`upd>=100`: `R 0.10 / S 0.30 / T_d0 0.35 / self_snapshot 0.25`** | Eliminated `80%` weak-bot distortion; revived `Earthquake` (`0.035 → 0.230`), but exposed `HogRider` to constant counters |
| **Critics & `priv_scalars`** | No opp-tier ID; `v_obs` coupled (`detach_v_obs=false`) | **4-dim `opp_tier` one-hot** in `V_full` + **per-tier `_masked_norm`** + **`detach_v_obs=true`** | Cut `critic_v_obs` `grad_rms` **13.2×** (`0.00428 → 0.000324`); `V_full` calibrated cleanly (`+0.68` vs R, `-0.03` vs S) |
| **Spatial Head & LR** | `tile_prior_lr_scale=0.20` on all 17 spatial tensors; `pg_tile=0.15`, `spatial_grad=0.15` | `0.50×` LR on **`tile_prior_basis` only** (`1.0×` on `tile_conv/spatial_proj/slot_film`); `pg_tile=0.60`, `spatial_grad=0.40` | Unfroze spatial decoder (`head_tile_conv` drift `5.08% → 12.63%`); kept `H_tile` bounded (`2.23` log / `2.32` fixed) |
| **Entropy & Leak Shaping** | `ent: 0.015 → 0.005`, `ent_tile=0.015`, `lambda_leak=0.03`, `hew=0.0` | `ent: 0.005 → 0.001`, `ent_tile=0.005`, `lambda_leak=0.10`, `lambda_high_elixir_wait=0.005` | Solved `@10` elixir freeze (`26.4% → 0.0%`), but weakened `ent_slot` (`0.00075 → 0.00015`), letting `HogRider` collapse to `0.008` |
| **BC Anchor & Minibatch** | `bc_kl: 0.05 → 0.005` (`250` upd), stale `mb_hx0`; `range` minibatch remainder bug | `bc_kl: 0.05 → 0.015` (`400` upd, `anchor_refresh=0`), true **`anc_hx0`**; **`np.array_split`** | `0` remainder noise (`2,998` Adam steps); but `bc_kl_coef_end=0.015` pulled `upd 363–400` peak back down |
| **Ability Mask & `type_head`** | Unmasked when `ab_cmd > 0`; `type_head` got `[:19]` | Masked when `ab_cmd > 0`; **`[61:79]` ability ctx** passed to `type_head` ([`dilated_resnet_gru.py:340-348`](../models/dilated_resnet_gru.py#L340-L348)) | Duplicate `AB0` spam dropped **`38.7% → 0.0%`**; `P(AB0|legal)` dropped `0.55–0.93 → 0.162` |
| **Slot Equivariance** | Slot-indexed hand inputs | Permutation-equivariant hand summary + `DeepSets` slot head ([`action_heads.py:114-126`](../models/action_heads.py#L114-L126)) | Hand slot distribution balanced in `bc_init` (`[92, 80, 84, 78]`); `mirror_kl_coef` left at `0.0` |
| **`SearchTeacher(d=0)` + BC** | Hog `elix>=6.0`, `AB0` base `0.4`, `pos_w` on `AB0` | Hog `elix>=4.0` (`4.4–4.5`), `AB0` gated `-1.0` unless swarmed/low-HP/deep, `pos_w` on `PLAY_CARD` only | `bc_init` cured `AB0` waste (`0.0%` own-half), but over-imprinted `HogRider` (`+14.41` logit!) |

### 1.2 BC Warm-Start Curve (`Stage 0`, DDP 2 Ranks)

From [`notebookf4964cd2cc.log`](/tmp/kaggle_v6_out/notebookf4964cd2cc.log):
- **Data Collection:** `80` raw episodes/rank (`160` post-mirror/rank; `320` total raw / `640` post-mirror across 2 GPUs) in `129.2 s` against `random 0.30 / scripted 0.45 / search_d0 0.25`. Teacher `win_rate = 65.0%`, `play_rate = 11.2%`, `forced = 0.01%`.
- **Training Trajectory (`8` epochs, `lr = 1e-3` cosine → `1e-4`, `~44.6 s/epoch`):**
  - Epoch 1: `loss=2.7051` (`type_nll=0.358, slot_nll=0.785, tile_nll=2.355, vf=0.194, vo=0.254`)
  - Epoch 4: `loss=0.9750` (`type_nll=0.126, slot_nll=0.224, tile_nll=0.791, vf=0.161, vo=0.216`)
  - Epoch 8: `loss=0.5155` (`type_nll=0.075, slot_nll=0.068, tile_nll=0.482, vf=0.115, vo=0.170`)

---

## 2. Comprehensive Quantitative Scorecard

### 2.1 Training-Curve Milestones & 5-Stage Summary (`metrics.jsonl`, `500` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `EV` | `v_loss` / `v_obs_loss` | `kl (T, S, Tl)` | `clip / clipT` | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `4,200` | `1.000` | `1.000` | `0.000` | `0.000` | `—` | `0.169` | `0.090` | `0.197` | `1.555` | `0.046 (.050)` | `0.915` | `.0086 / .0688` | `(.0035, .0190, .0898)` | `.025 / .157` | `3.0e-4` |
| **`10`** | `41,578` | `0.544` | `0.926` | `0.325` | `0.480` | `—` | `0.206` | `0.060` | `0.172` | `1.777` | `0.263 (.049)` | `0.834` | `.0123 / .0453` | `(.0032, .0138, .0157)` | `.007 / .091` | `3.0e-4` |
| **`50`** | `207,471` | `0.470` | `0.910` | `0.260` | `0.550` | `—` | `0.214` | `0.118` | `0.200` | `2.026` | `0.375 (.046)` | `0.846` | `.0135 / .0435` | `(.0013, .0138, .0101)` | `.012 / .075` | `2.8e-4` |
| **`100`** | `415,065` | `0.470` | `0.960` | `0.460` | `0.520` | `—` | `0.257` | `0.123` | `0.288` | `1.932` | `0.428 (.041)` | `0.805` | `.0144 / .0341` | `(.0014, .0066, .0103)` | `.012 / .094` | `2.6e-4` |
| **`150`** | `622,496` | `0.570` | `0.930` | `0.470` | `0.510` | `0.600` | `0.230` | `0.171` | `0.303` | `2.090` | `0.627 (.037)` | `0.843` | `.0176 / .0582` | `(.0014, .0041, .0120)` | `.012 / .116` | `2.4e-4` |
| **`200`** | `830,139` | `0.550` | `0.920` | `0.380` | `0.510` | `0.560` | `0.234` | `0.145` | `0.329` | `2.794` | `0.689 (.033)` | `0.853` | `.0172 / .0661` | `(.0015, .0038, .0080)` | `.011 / .084` | `2.2e-4` |
| **`241`** | `1,001,131` | `0.590` | `0.920` | `0.440` | `0.580` | `0.690` | `0.201` | `0.152` | `0.323` | **`3.163`** | `0.823 (.029)` | `0.834` | `.0213 / .0660` | `(.0009, .0073, .0044)` | `.008 / .054` | `2.0e-4` |
| **`250`** | `1,038,724` | `0.640` | `0.920` | `0.430` | `0.610` | `0.700` | `0.224` | `0.138` | `0.362` | `2.658` | `0.728 (.028)` | `0.780` | `.0226 / .0448` | `(.0014, .0096, .0050)` | `.017 / .063` | `2.0e-4` |
| **`300`** | `1,246,666` | `0.560` | `0.910` | `0.380` | `0.560` | `0.600` | `0.202` | `0.128` | `0.299` | `2.624` | `0.811 (.024)` | `0.906` | `.0124 / .0749` | `(.0004, .0008, .0079)` | `.004 / .070` | `1.8e-4` |
| **`363`** | `1,508,897` | **`0.790`** | `0.900` | **`0.640`** | `0.780` | `0.770` | `0.237` | `0.162` | `0.336` | `2.192` | `1.377 (.018)` | `0.801` | `.0112 / .0335` | `(.0003, .0005, .0058)` | `.002 / .058` | `1.6e-4` |
| **`379`** | `1,575,533` | `0.750` | `0.920` | `0.600` | **`0.810`** | `0.750` | `0.211` | `0.142` | `0.305` | `2.451` | `1.280 (.017)` | `0.925` | `.0076 / .0636` | `(.0006, .0013, .0060)` | `.007 / .063` | `1.5e-4` |
| **`400`** | `1,663,024` | `0.620` | `0.950` | `0.550` | `0.730` | `0.770` | `0.256` | `0.123` | `0.318` | `2.382` | `1.313 (.015)` | `0.867` | `.0179 / .0499` | `(.0004, .0018, .0056)` | `.003 / .064` | `1.4e-4` |
| **`450`** | `1,870,859` | `0.650` | `0.940` | `0.430` | `0.630` | `0.670` | `0.293` | `0.165` | `0.397` | `2.464` | `1.286 (.015)` | `0.868` | `.0186 / .0566` | `(.0002, .0028, .0022)` | `.002 / .029` | `1.2e-4` |
| **`500`** | `2,078,696` | `0.660` | `0.940` | `0.450` | `0.700` | `0.700` | `0.243` | `0.159` | `0.287` | `2.233` | `1.327 (.015)` | `0.796` | `.0126 / .0386` | `(.0004, .0051, .0018)` | `.003 / .015` | `1.0e-4` |

| Stage (Updates) | Steps Span | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_tile` | `bc_kl` | `EV` | `v_loss` / `v_obs_loss` | Chain Rate | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Dip (`1–50`)** | `0 → 207k` | `0.535` | `0.909` | `0.296` | `0.460` | `—` | `0.229` | `0.092` | `1.938` | `0.276` | `0.865` | `.0135 / .0438` | `6.5%` | `295.1/s` |
| **2. Curriculum Recovery (`51–150`)** | `207k → 622k` | `0.546` | `0.956` | `0.411` | `0.540` | `0.323` | `0.229` | `0.134` | `2.010` | `0.493` | `0.846` | `.0138 / .0460` | `4.1%` | `280.5/s` |
| **3. Spatial Spike (`151–300`)** | `622k → 1.25M` | `0.570` | `0.921` | `0.439` | `0.560` | `0.614` | `0.225` | `0.148` | `2.609` | `0.721` | `0.860` | `.0133 / .0496` | `2.7%` | `261.4/s` |
| **4. Breakout Surge (`301–400`)** | `1.25M → 1.66M` | **`0.702`** | `0.909` | **`0.523`** | **`0.714`** | **`0.733`** | `0.218` | `0.140` | `2.357` | **`1.269`** | `0.854` | `.0127 / .0434` | `4.2%` | `260.6/s` |
| **5. Post-Peak Pullback (`401–500`)** | `1.66M → 2.08M` | `0.623` | `0.938` | `0.428` | `0.686` | `0.672` | `0.249` | `0.140` | `2.452` | `1.214` | `0.861` | `.0133 / .0412` | `5.1%` | `259.6/s` |

### 2.2 24-Game Multi-Deck Gauntlet (All Meta Decks, Balanced Seats, `decision_ticks=10`)

Evaluated via vectorized `VectorBattle(12, 4)` across 24 games per matchup (rotating through `META_OPPONENT_DECKS`, alternating seats `0/1`, `0` faults, `0` truncations, `0` illegal actions):

| Opponent | Agent | WR (`W/L/D`) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G | `V_obs` / `V_full` (`Actual Out`) | Anchored Elo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `SearchTeacher(d=0)` | `95.8%` (`23/1/0`) | `+1.96` | `2.82` | `0.0%` | `33.2` | `3.8` | `—` | — |
| | `v6_bc_init` (`det` / `sto`) | `95.8%` / `91.7%` | `+1.58` / `+1.54` | `2.78` / `2.68` | `0.1%` / `0.0%` | `36.3` / `35.8` | `2.7` / `2.8` | `+0.46`/`+0.72` (`+0.92`) / `+0.43`/`+0.70` (`+0.83`) | `1217.0` / `1243.5` |
| | `v6_bc_init` (`det_mir`) | `95.8%` (`23/1/0`) | `+1.67` | `2.71` | `0.0%` | `37.0` | `2.0` | `+0.44`/`+0.72` (`+0.92`) | `1178.7` |
| | `v6_upd500` (`det` / `sto`) | `95.8%` / `95.8%` | `+1.79` / `+1.50` | `2.76` / `2.75` | `0.0%` / `0.0%` | `36.1` / `39.8` | `3.8` / `6.8` | `+0.43`/`+0.68` (`+0.92`) / `+0.41`/`+0.67` (`+0.92`) | `1178.7` / **`1364.2`** |
| | `v6_upd500` (`det_mir`) | **`100.0%`** (`24/0/0`) | `+1.83` | `2.74` | `0.0%` | `35.5` | `4.0` | `+0.43`/`+0.68` (`+1.00`) | `1129.2` |
| **Scripted** | `SearchTeacher(d=0)` | `45.8%` (`11/13/0`) | `-0.25` | `2.72` | `0.0%` | `40.4` | `2.2` | `—` | — |
| | `v6_bc_init` (`det` / `sto`) | `50.0%` / `45.8%` | `+0.04` / `-0.17` | `2.73` / `2.63` | `0.0%` / `0.0%` | `45.0` / `40.4` | `2.6` / `2.6` | `+0.19`/`+0.01` (`+0.00`) / `+0.31`/`+0.15` (`-0.08`) | `1217.0` / `1243.5` |
| | `v6_bc_init` (`det_mir`) | `37.5%` (`9/15/0`) | `-0.62` | `2.73` | `0.0%` | `41.0` | `2.4` | `+0.14`/`+0.02` (`-0.25`) | `1178.7` |
| | `v6_upd500` (`det` / `sto`) | **`29.2%`** / **`66.7%`** | `-0.62` / **`+0.50`** | `2.81` / `2.69` | `0.0%` / `0.0%` | `48.5` / `45.5` | `3.1` / `6.5` | `+0.09`/`-0.03` (`-0.42`) / `+0.29`/`+0.13` (`+0.33`) | `1178.7` / **`1364.2`** |
| | `v6_upd500` (`det_mir`) | `37.5%` (`9/15/0`) | `-0.29` | `2.84` | `0.1%` | `44.9` | `2.9` | `+0.11`/`-0.03` (`-0.25`) | `1129.2` |
| **Teacher (d=0)** | `v6_bc_init` (`det` / `sto`) | `58.3%` / `75.0%` | `+0.04` / `+0.42` | `2.70` / `2.76` | `0.0%` / `0.0%` | `44.9` / `46.8` | `3.2` / `3.6` | `+0.16`/`+0.40` (`+0.17`) / `+0.19`/`+0.42` (`+0.50`) | `1217.0` / `1243.5` |
| | `v6_bc_init` (`det_mir`) | `58.3%` (`14/10/0`) | `+0.12` | `2.74` | `0.0%` | `50.0` | `3.4` | `+0.15`/`+0.39` (`+0.17`) | `1178.7` |
| | `v6_upd500` (`det` / `sto`) | `66.7%` / **`83.3%`** | `+0.46` / **`+0.79`** | `2.87` / `2.71` | `0.2%` / `0.0%` | `49.0` / `43.4` | `3.6` / `6.4` | `+0.22`/`+0.26` (`+0.33`) / `+0.28`/`+0.31` (`+0.67`) | `1178.7` / **`1364.2`** |
| | `v6_upd500` (`det_mir`) | **`37.5%`** (`9/15/0`) | `-0.08` | `2.88` | `0.2%` | `56.2` | `4.2` | `+0.20`/`+0.24` (`-0.25`) | `1129.2` |

*(For reference, `v5_upd500` scored `95.8%/33.3%/45.8%` `det` and `87.5%/33.3%/62.5%` `sto`, with `v5_upd470` at `12.5%` `det` and `26.4%` `@10` elixir. Thus `v6_upd500_sto` leaped `+33.4 pp` vs `ScriptedBot` and `+20.8 pp` vs `Teacher(d=0)`, while `v6_upd500_det` improved `+20.9 pp` vs `Teacher(d=0)` yet stagnated at `29.2%` vs `ScriptedBot`.)*

### 2.3 28 Deterministic Tactical Micro-Tests ([`micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `Reference` | `Teacher_d0` | `v6_bc_init` (`det` / `sto`) | `v6_upd500` (`det` / `sto` / `det_mir`) | `v5_upd050` (`det`) / `v5_upd500` (`det`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4` | `4/4` | `4/4` / `4/4` | **`3/4`** / `3/4` / `3/4` | `3/4` / `3/4` |
| `B_barb_barrel` (4) | `4/4` | `3/4` | `2/4` / `2/4` | **`3/4`** / `3/4` / `3/4` | `4/4` / `3/4` |
| `C_skeletons_micro` (4) | `4/4` | `4/4` | `3/4` / `4/4` | **`4/4`** / `4/4` / `4/4` | `4/4` / `3/4` |
| `D_evo_king_discipline` (3) | `3/3` | `3/3` | `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` |
| `E_espirit_reset` (3) | `3/3` | `3/3` | `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` |
| `F_hog_eq_offense` (4) | `4/4` | `3/4` | `3/4` / `3/4` | **`1/4`** / **`1/4`** / **`1/4`** | `3/4` / `2/4` |
| `G_mighty_miner_post2025` (4) | `4/4` | `3/4` | `2/4` / `4/4` | **`3/4`** / `3/4` / `3/4` | `3/4` / `3/4` |
| `H_dual_ability_economy` (2) | `2/2` | `1/2` | `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `2/2` / `1/2` |
| **Total (28)** | **`28/28`** | **`24/28`** | `21/28` / `24/28` | **`21/28 (75.0%)`** across all 3 | **`25/28`** / `21/28` |

**Exact Drill Regression Map (`v6_bc_init → v6_upd500`):**
- **Drills gained:** `barb_barrel_vs_musketeer`, `skeletons_surround_musketeer`, and `mighty_miner_lane_switch_bomb_vs_swarm` (`FAIL → PASS`).
- **Drills lost:** `cannon_pull_hog_center` (`own_loss=634 > 600`), **`hog_bridge_punish_open_lane` (`en_dmg=0 < 500`)**, and **`eq_hit_cannon_and_tower` (`en_dmg=0 < 120`)** (`PASS → FAIL`).
- **Persistent teacher-inherited failures:** `barb_barrel_vs_goblin_barrel` (`own_loss=625 > 450`), `eq_spell_finish_low_tower` (`en_dmg=0`), `mighty_miner_latest_copy_ability_retarget` (`retarget=False`), and `dual_ability_champion_plus_hero_control` (`ab1=False`).

### 2.4 Head-to-Head (`v6_upd500` vs `v6_bc_init`, 24 Hog 2.6 EQ Mirror Games)

| Mode | WR (`W/L/D`) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic (`det`)** | `54.2%` (`13/11/0`) | `+0.08` | `2.77` | `0.0%` | `52.2` | `4.8` |
| **Stochastic (`sto`)** | `41.7%` (`10/14/0`) | `-0.25` | `2.70` | `0.0%` | `45.7` | `7.0` |

In Hog 2.6 EQ mirrors, `v6_upd500_sto` loses `10W/14L` to `v6_bc_init_sto` despite beating `ScriptedBot` (`66.7%` vs `45.8%`) and `SearchTeacher` (`83.3%` vs `75.0%`), because `v6_upd500` lacks `HogRider` pressure (`48` vs `1` play) and over-fires abilities (`7.0` vs `2.8` Ab/G) into mirror defensive Cannons.

---

## 3. Stage-by-Stage Analysis: What the Model Learned & Behavioral Patterns

### 3.1 Cross-Stage Behavioral Telemetry (`bc_init` vs `upd 500`)

#### Conditional Card Preference `P(slot = card | legal & >= 2 slots legal)` & Live Plays (`12 envs × 300 steps` vs `ScriptedBot`)

| Card (Hog 2.6 EQ) | `bc_init` Cond. `P` (`Logit`) | `upd500` Cond. `P` (`Logit`) | Shift (`bc → 500`) | Live Plays (`Teacher` / `bc_det` / `u500_det` / `u500_sto`) |
| :--- | :---: | :---: | :---: | :---: |
| **`MightyMiner`** | `0.577 (+5.94)` | **`0.924 (+5.80)`** | **+1.60×** (primary win-con) | `18` / `16` / **`58`** / **`49`** |
| **`Skeletons`** | `0.553 (+2.78)` | **`0.645 (+1.35)`** | +1.17× | `55` / `58` / `67` / `66` |
| **`ElectroSpirit`** | `0.635 (+3.16)` | `0.600 (+1.18)` | -0.94× | `65` / `62` / `70` / `69` |
| **`Firecracker`** | `0.628 (+4.09)` | `0.505 (+0.71)` | -0.80× | `26` / `21` / **`39`** / **`39`** |
| **`Cannon`** | `0.226 (-1.61)` | `0.265 (-0.14)` | +1.17× | `43` / `41` / **`56`** / **`52`** |
| **`Earthquake`** | `0.388 (+0.44)` | `0.230 (-1.35)` | -1.69× (healthy vs `v5`'s `0.035`) | `54` / `54` / `32` / `25` |
| **`BarbLog`** | `0.013 (-6.34)` | `0.066 (-1.99)` | **+5.08×** (improved vs `bc`) | `34` / `34` / `25` / `40` |
| **`HogRider`** | **`0.895 (+14.41)`** | **`0.0080 (-3.13)`** | **-112× EXTINCTION** | `43` / `48` / **`0`** / **`1`** |

*Hand slot balance across `[slot 0, slot 1, slot 2, slot 3]` in live 300-step rollouts:* `Teacher_d0 = [89, 98, 94, 57]`, `bc_init_det = [92, 80, 84, 78]` (perfect equivariance), `upd500_det = [98, 113, 91, 45]` (one slot stagnates holding unplayed `HogRider`), `upd500_sto = [95, 63, 108, 75]`.

#### `P(PLAY)` by Elixir Bucket, Threat Responsiveness, & Game State (Identical 12-env × 250-step Trajectories vs `ScriptedBot`)

| Checkpoint | `[0, 3)` | `[3, 5)` | `[5, 7)` | `[7, 9)` | `[9, 9.9)` (`supp`) | `threat_Y` (`e>=4`) | `threat_N` (`e>=4`) | `ahead` / `even` / `behind` | `P(AB0 \| legal)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v6_bc_init`** | `0.100 (9.9%)` | `0.285 (28.1%)` | `0.106 (7.4%)` | `0.246 (19.7%)` | `0.237 (24.4%)` | `0.361` | `0.312` | `.145 / .193 / .197` | `0.094` |
| **`v6_upd500`** | `0.102 (9.7%)` | `0.304 (30.2%)` | `0.439 (51.9%)` | **`0.400 (44.7%)`** | `0.240 (22.0%)` | **`0.459`** | `0.466` | `.188 / .231 / .189` | **`0.162`** |

*(Note: in the supplementary probe driving elixir artificially higher via forced waits, `[7.0, 9.0)` reached `0.798 (91.8% >= 0.5)` for `upd500` vs `0.607 (61.4%)` for `bc_init`, and `n=41` samples in `[9.0, 9.9)` were mixed with early wait-release ticks; in live 24-game deterministic gauntlet play, `@10` elixir was **`0.0%–0.2%`** across all opponents, confirming no greedy freeze.)*

#### Placement Geometry (`mean_row` / `bridge >= 12 %` / `left_lane %`) & Mirror Equivariance

| Card | `Teacher_d0` (`row / br% / L%`) | `v6_bc_init_det` (`row / br% / L%`) | `v6_upd500_det` (`row / br% / L%`) | `v6_upd500_sto` (`row / br% / L%`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Firecracker`** | `6.50 / 34.6% / 42.3%` | `6.10 / 33.3% / 81.0%` | **`12.85 / 84.6% / 87.2%`** | `11.85 / 71.8% / 69.2%` |
| **`MightyMiner`** | `13.28 / 88.9% / 50.0%` | `13.75 / 100.0% / 93.8%` | `14.26 / 98.3% / 86.2%` | `15.39 / 95.9% / 49.0%` |
| **`Skeletons`** | `11.16 / 63.6% / 41.8%` | `11.17 / 60.3% / 84.5%` | `12.79 / 83.6% / 77.6%` | `12.76 / 78.8% / 53.0%` |
| **`ElectroSpirit`** | `10.51 / 58.5% / 41.5%` | `10.52 / 56.5% / 85.5%` | `12.94 / 84.3% / 78.6%` | `12.78 / 73.9% / 52.2%` |
| **`Cannon`** | `10.07 / 0.0% / 41.9%` | `10.10 / 2.4% / 75.6%` | `10.75 / 5.4% / 66.1%` | `10.31 / 1.9% / 55.8%` |
| **`Earthquake`** | `19.22 / 85.2% / 40.7%` | `22.04 / 94.4% / 83.3%` | `19.66 / 93.8% / 65.6%` | `20.08 / 88.0% / 64.0%` |
| **`BarbLog`** | `13.29 / 88.2% / 35.3%` | `12.97 / 79.4% / 85.3%` | `13.44 / 80.0% / 68.0%` | `14.90 / 95.0% / 60.0%` |
| **Overall Left Lane %** | `41.1%` | **`83.2%`** | **`76.7%`** | **`56.0%`** |

#### Spatial Tile Logit Decomposition, Mirror TV, Ability Timing, & BC-KL Breakdown

| Checkpoint | `conv_std` | `prior_std` | `tot_std` | `corr(c,p)` | `top1_p` | `H_tile` (fixed) | `sp_norm` / `gru_norm` | `mir_tv (T / S / Tl)` | `AB0` (`tot / dup / waste / near% / y`) | `Premature King` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher_d0`** | — | — | — | — | — | — | — | — | `28 / 0% / 0% / 78.6% / 19.6` | `1 / 12` |
| **`v6_bc_init`** | `2.988` | `1.221` | `3.161` | `-0.140` | `0.549` | `1.803` | `119.4 / 8.31` | `(.004, .009, .273)` | `13 / 0% / 0% / 100% / 18.5` | `2 / 12` |
| **`v6_upd500_det`** | `1.995` | `1.146` | `2.412` | `+0.045` | `0.449` | `2.319` | `137.9 / 9.02` | **`(.010, .017, .345)`** | `20 / 0% / 0% / 85.0% / 19.8` | `2 / 12` |
| **`v6_upd500_sto`** | — | — | — | — | — | — | — | — | `55 / 0% / 0% / 43.6% / 19.1` | **`0 / 12`** |

*Exact BC-KL component decomposition (`KL(bc_init || upd500)` on identical trajectories):* `kl_bc_type = 0.117`, **`kl_bc_slot = 0.683`**, **`kl_bc_tile = 1.435`**, weighted `bc_kl_total = 0.829` (confirming that slot inversion + spatial bridge shift account for **86%** of `bc_kl`).

---

### 3.2 Stage-by-Stage Progression (`Stage 0 → Stage 5`)

1. **Stage 0 — BC Warm-Start (`upd 0`):**
   - `bc_init` achieved strong immediate baseline play (`1217.0 det / 1243.5 sto` Elo, `58.3% det / 75.0% sto` vs `Teacher_d0`, `24/28 sto` micro-tests, `0.0%` own-half `AB0` waste, near-perfect slot balance `[92, 80, 84, 78]`).
   - **Hidden flaw implanted:** Because `SearchTeacher` now scored `HogRider` at `4.4–4.5` starting at `4.0` elixir, `bc_init` learned a **`+14.41` centered slot logit (`P = 0.895`) for `HogRider`** while suppressing `BarbLog` (`-6.34`, `0.013`). Meanwhile, despite 50% mirror augmentation, `mir_tv_tile = 0.273` left `bc_init_det` preferring the left lane **`83.2%`** of the time.

2. **Stage 1 — Early PPO Dip (`upd 1–50`, `0 → 207k` steps):**
   - Unlike `v5` (which jumped to `46.7%` vs `ScriptedBot` by `upd 10` on easy `70%` Random rollouts), `v6` faced **`75%` competent opponents (`45%` Scripted + `30%` SearchTeacher)** from `upd 1`.
   - When `bc_init` blindly slammed `HogRider` at `4.0` elixir into `ScriptedBot`/`SearchTeacher` buildings and swarms, `V_full` saw negative outcomes and `wr100_scripted` dipped **`0.389 (upd 5) → 0.230 (upd 31) → 0.260 (upd 50)`**, while `bc_kl` rose `0.046 → 0.375` as PPO began pruning naked Hog rushes.

3. **Stage 2 — Curriculum Recovery (`upd 51–150`, `207k → 622k` steps):**
   - `wr100_random` crossed `0.95` (peaking at `0.99` at `upd 79`), triggering `random_cap_prob = 0.10`. At `upd 100`, `opponent_curriculum` shifted to `random 0.10 / scripted 0.30 / search_d0 0.35 / self_snapshot 0.25`.
   - `wr100_scripted` climbed steadily from `0.260` (`upd 50`) to **`0.470` (`upd 150`)** and `wr100_self_snapshot` debuted at **`0.600` (`upd 150`)**. `h_tile` remained crisp (`1.93–2.09`).

4. **Stage 3 — Spatial Exploration Spike & Plateau (`upd 151–300`, `622k → 1.25M` steps):**
   - With `spatial_grad_scale=0.40`, `pg_tile=0.60`, and `1.0×` spatial conv LR active, the spatial head went through a broad re-exploration phase: `h_tile` spiked from `2.09` (`upd 150`) to **`3.163` (`upd 241`)** before re-focusing to `2.62` (`upd 300`).
   - Meanwhile `wr100_scripted` stalled in a choppy `0.38–0.46` plateau (`wr100_self_snapshot` `0.56–0.70`), and at `upd 200` the `self_snapshot` pool hit `max_snapshots = 8` and began shifting list indices.

5. **Stage 4 — Breakout Surge (`upd 301–400`, `1.25M → 1.66M` steps):**
   - As `h_tile` re-sharpened (`2.62 → 2.17–2.38`) and `bc_kl_coef` dropped below `0.024`, the policy broke away from `bc_init` (`bc_kl` surged **`0.811 → 1.636` @ `upd 361`**).
   - Win rates surged across every non-random opponent simultaneously: `wr100_scripted` peaked at **`0.640` (`upd 363`)**, `wr100_search_d0` peaked at **`0.810` (`upd 379`)**, `wr100_self_snapshot` hit **`0.780` (`upd 355–360`)**, and `win_rate_100` hit **`0.790` (`upd 363`)**. Across `upd 100–500`, **`corr(bc_kl, wr100_search_d0) = +0.86`** (`+0.72` with `win_rate_100`).

6. **Stage 5 — Post-Peak Pullback & Hog-less Convergence (`upd 401–500`, `1.66M → 2.08M` steps):**
   - At `upd 400`, `bc_kl_coef` hit its floor **`0.015`** and stopped annealing, while `lr` kept decaying toward **`1.0e-4`**.
   - Over the final 100 updates, the frozen forward KL toward `bc_init` overpowered the shrinking PPO policy gradient (`approx_kl` fell to `0.0002–0.0004`, `clip_frac` fell to `0.002–0.003`), pulling `bc_kl` back from `1.636` (`upd 361`) to `1.20–1.33`.
   - `wr100_scripted` fell back **`0.640 → 0.422` mean (`0.450` at `upd 500`)**, `wr100_search_d0` dipped `0.810 → 0.700`, and `p_play` drifted up (`0.218 → 0.25–0.30`). By `upd 500`, the policy had converged to a **zero-HogRider MightyMiner + Firecracker bridge-spam strategy** (`Firecracker` `84.6%` bridge, `Skeletons` `83.6%` bridge, `ElectroSpirit` `84.3%` bridge) that still crushed opponents stochastically (`1364.2` Elo) but collapsed deterministically (`1178.7` Elo).

### 3.3 Replay Forensics ([`runs/replays/`](../runs/replays/))

Inspecting all 3 exported deterministic replays (`decision_ticks=10, fast_chain_ticks=1, max_fast_chain=3`):

1. **Win vs `ScriptedBot` ([`kaggle_v6_upd500_vs_scripted_win.analysis.json`](../runs/replays/kaggle_v6_upd500_vs_scripted_win.analysis.json), vs `splashyard`, `184.1 s`, `1–0`):**
   - `37` card plays + `10` `CHAMP_ABILITY_0` triggers; `mean_elix = 2.95`, **`0.0%` `@10`**, `max_play_gap = 11.5 s`, `37.8%` left lane.
   - **Card mix:** `ElectroSpirit 8, Skeletons 7, MightyMiner 7, Firecracker 6, Earthquake 4, Cannon 3, BarbLog 2`, **`HogRider 0`**.
   - Even when winning cleanly against `splashyard` (`v_obs` climbed `+0.331 → +0.813` at the end), it won entirely via MightyMiner tank + ability lane-switches (`10` bombs) + Firecracker/EQ chip without playing `HogRider` once.
2. **Loss vs `ScriptedBot` ([`kaggle_v6_upd500_vs_scripted_loss.analysis.json`](../runs/replays/kaggle_v6_upd500_vs_scripted_loss.analysis.json), vs `hog_26_musk`, `310.2 s` full OT, `0–1`):**
   - `84` card plays + `3` abilities; `mean_elix = 3.02`, **`0.0%` `@10`**, `max_play_gap = 11.5 s`.
   - **Card mix:** `Skeletons 16, ElectroSpirit 16, MightyMiner 13, Cannon 12, Earthquake 12, BarbLog 8, Firecracker 7`, **`HogRider 0`**. Meanwhile `ScriptedBot` played `6` HogRiders, broke through in overtime at `310.2 s`, and won `1–0` because `v6_upd500` had no fast building-targeting win condition to race towers in double/triple elixir. Note `v_obs` oscillated accurately (`+0.34 → -0.32 → +0.54 → -0.07`).
3. **Loss vs `SearchTeacher(d=0)` ([`kaggle_v6_upd500_vs_teacher.analysis.json`](../runs/replays/kaggle_v6_upd500_vs_teacher.analysis.json), vs `hog_26_musk`, `184.1 s`, `0–1`):**
   - `38` card plays + `1` ability; `mean_elix = 3.10`, **`0.0%` `@10`**, **`26.3%` left lane** (stuck right-lane opening against mirror); `Skeletons 8, ElectroSpirit 7, MightyMiner 6, Cannon 6, Firecracker 5, Earthquake 4, BarbLog 2`, **`HogRider 0`**. `Teacher` played `3` HogRiders and took the left tower (`0–1`, `v_obs = -0.438`).

---

## 4. Detailed Root-Cause Diagnosis

### Cause 1 — `HogRider` Extinction Spiral (`+14.41` BC Over-Bias → Unchecked Slot Collapse to `0.008`)
- **BC origin:** In [`teachers/search_teacher.py:389-403`](../teachers/search_teacher.py#L389-L403), `v6` patched `SearchTeacher(d=0)` to play `HogRider` at `score = 4.4–4.5` whenever `elixir >= 4.0` and `len(threats) == 0`. Against `ScriptedBot` and `SearchTeacher` in `bc_warmstart`, `bc_init` learned **`HogRider` logit `+14.41` (`P = 0.895`)** — blindly slamming HogRider almost every time it was legal.
- **RL collapse:** In PPO, `75%` of opponents (`ScriptedBot`, `SearchTeacher`, and later `self_snapshot`) immediately countered naked 4-elixir `HogRider` pushes with `Cannon`/`Tesla`/swarms (`A < 0`). Because [`configs/phase1_smoke.yaml:106-108`](../configs/phase1_smoke.yaml#L106-L108) dropped `ent_coef` to `0.005 → 0.001` with `ent_slot_weight = 0.15` (effective slot entropy weight = **`0.00075 → 0.00015`**) while setting `pg_slot_weight = 1.2`, nothing stopped `slot_head` from pushing `HogRider`'s logit down to **`-3.13` (`P = 0.0080`)** — a dead zone where `HogRider` was never sampled (`1 / 342` in `sto`, `0 / 347` in `det`) and never received positive credit again (even in an empty lane in `hog_bridge_punish_open_lane`!).

### Cause 2 — `-37.5 pp` Deterministic-vs-Stochastic Collapse & Broken `mirror_average`
Why did `v6_upd500_det` score `29.2%` vs `ScriptedBot` (`1178.7` Elo) while `v6_upd500_sto` scored `66.7%` (`1364.2` Elo) with **`0.0%` elixir freeze**? Four compounding mechanisms:
1. **Left-lane argmax lock (`76.7%` left vs `56.0%` in `sto`):** With `mirror_kl_coef = 0.0` ([`configs/phase1_smoke.yaml:22`](../configs/phase1_smoke.yaml#L22)), `Conv2d` + `GRU` retained strong spatial asymmetry (`mir_tv_tile = 0.345`, **3.5× above** the `< 0.10` exit gate; `83.2%` left in `bc_init_det`, `76.7%` in `upd500_det`). Deterministic argmax sends `Firecracker` (`87.2%` left), `MightyMiner` (`86.2%` left), and `Skeletons` (`77.6%` left) down the same predictable lane regardless of enemy pressure, whereas stochastic sampling splits lanes (`49.0%` left for `MightyMiner`).
2. **`HogRider` total lockout:** `det` plays **`0`** HogRiders (`sto` plays occasional `HogRider` / `BarbLog` `40` vs `25`).
3. **Under-used Champion ability in `det`:** `P(AB0 | legal)` is `0.162` (`< 0.50` threshold most of the time), so `det` fires only `3.1` abilities/game vs **`6.5`** in `sto` (missing defensive/counterpush lane-switches).
4. **Why test-time `mirror_average` (`det_mir`) hurt (`66.7% → 37.5%` vs `Teacher`):** In [`eval/gauntlet.py:311-316`](../eval/gauntlet.py#L311-L316), `det_mir` averages `0.5 * (p(s) + mirror(p(mirror(s))))` when `mir_tv_tile = 0.345` is huge! When `p(s)` wants left bridge and `mirror(p(mirror(s)))` disagrees or puts mass on a counter tile, averaging two non-equivariant asymmetric policies cancels out tactical peaks (`cards/G` jumped to `56.2` spammy plays). Test-time mirror averaging only helps when training already keeps `mir_tv_tile < 0.05–0.10`.

### Cause 3 — Frozen `bc_kl_coef_end = 0.015` + `anchor_refresh_interval = 0` Forward-KL Drag
- In [`configs/phase1_smoke.yaml:26-29`](../configs/phase1_smoke.yaml#L26-L29) and [`training/ppo_learner.py:1242-1258, 1858-1885`](../training/ppo_learner.py#L1242-L1258), `bc_kl_coef` annealed to `0.015` at `upd 400` and stayed at `0.015` against the **frozen `bc_init` anchor (`upd 0`)** because `anchor_refresh_interval = 0` ([`ppo_learner.py:1029-1042`](../training/ppo_learner.py#L1029-L1042)).
- Across `upd 100–500`, `corr(bc_kl, wr100_search_d0) = +0.86` — proving the policy **had** to diverge from `bc_init` to reach `64.0%` vs `ScriptedBot` and `81.0%` vs `Teacher` at `upd 363–379`. Once `lr` decayed below `1.5e-4` (`upd 400–500`), the constant `0.015 * KL(bc_init || pi)` pull outweighed `pg_loss`, dragging `bc_kl` down from `1.636` (`upd 361`) to `1.21–1.33` and dropping `wr100_scripted` from `0.64` back to `0.42–0.45`!

### Cause 4 — PFSP `self_snapshot` Pool Index-Shift & Mid-Episode Model-Swap Bugs
Inspecting [`training/ppo_learner.py:986-1027, 1227-1232, 2037-2039`](../training/ppo_learner.py#L986-L1027):
1. **Pool slicing shifts all PFSP indices after `upd 200`:** In `_maybe_push_snapshot()` (`line 996`), once `len(self._snapshot_pool) > max_snapshots (8)` (at `upd 225` since `interval=25`), `self._snapshot_pool = self._snapshot_pool[-max_snaps:]` deletes index `0` and shifts indices `1..8 → 0..7`. However, `_active_snap_idx` and `_env_snap_idx` are **not decremented/remapped**! Active episodes started on `self._env_snap_idx[ei] = k` credit their win/loss to the **wrong** shifted snapshot `k` (`line 2038`), and if `cur_snap_idx == old_idx`, `_prepare_pfsp_snapshot()` (`line 1023`) skips reloading even though `self._snapshot_pool[snap_idx]` now points to a newer snapshot!
2. **Single shared `_opp_model` mutated mid-episode (`lines 1014-1027`):** `self._prepare_pfsp_snapshot()` picks ONE `cur_snap_idx` per update and overwrites `self._opp_model` in-place. Any `self_snapshot` environment still mid-episode from a previous update silently switches opponent weights mid-game while preserving its old `_opp_hx` and crediting its old `_env_snap_idx`.

### Cause 5 — 2x T4 DDP CPU-Bound Throughput & Halved Per-Tier Minibatch Noise
- **Zero throughput gain from 2nd T4:** `v6` on 2x T4 DDP ran at **`257.2` decisions/s** (`7,856 s`) vs `v5` on 1x T4 at **`251.8` decisions/s** (`8,376 s`). Because Kaggle provides only **4 vCPUs total**, splitting `32` envs / `4` threads into two processes (`16` envs / `2` threads each) hits the JVM simulation & CPU feature-encoding ceiling (`~260/s`) while paying NCCL `all_reduce` + `all_gather` overhead.
- **Noisier per-tier advantage normalization:** With `local_envs = 16` per rank and `num_minibatches = 2`, each minibatch contains only `~8` seats split across **4 opponent tiers** (`random 10%`, `scripted 30%`, `search_d0 35%`, `self_snapshot 25%`). In [`training/ppo_learner.py:307-335`](../training/ppo_learner.py#L307-L335), `_masked_norm(..., min_tier_samples=8)` frequently normalizes `random` (`~0.8` seats/mb) or `slot_act_mask` subsets (`~15–25%` active play steps) across very small counts, adding gradient variance to `slot_head` and `tile_head`.

### Cause 6 — Persistent Bridge-Spam Overfitting & Detached `v_obs` Under-Capacity
- **Bridge spam (`84.6%` Firecracker, `83.6%` Skeletons, `84.3%` ElectroSpirit):** Even against `ScriptedBot`/`SearchTeacher`, placing cheap cycle units directly at the bridge (`row 12–14`) generates immediate tower-chip potential (`beta_hp = 0.30`) against bots that don't punish overcommitted bridges cleanly, causing `v6_upd500` to lose `cannon_pull_hog_center` (`634` dmg) and `eq_hit_cannon_and_tower`.
- **Detached `v_obs` (`35.6%` drift, `3×` higher loss than `v_full`):** From [`v6_log_analysis.json`](/Users/issaccheung/.gemini/antigravity/brain/fd9d2b95-703b-448c-bd20-615acce47844/scratch/v6_log_analysis.json), detaching `v_obs` ([`models/dilated_resnet_gru.py:378, 469`](../models/dilated_resnet_gru.py#L378)) successfully protected `gru` (`grad_rms` of `critic_v_obs` fell `0.00428 → 0.000324`), **but** `v_obs_loss` averaged **`0.041–0.050`** (vs `v_loss = 0.013`) because `v_obs_head` (`64`-dim 2-layer MLP on frozen `gru_out`) lacks capacity and tries to predict `ret_obs_target` without `opp_tier` (which `v_full` has), causing `V_obs` to lag behind `V_full` (`+0.43` vs `+0.68` against Random).

### Module Parameter Drift & Adam RMS Gradients (`bc_init → upd 500`)

| Module Group | Params | `bc_init` Norm | Drift `bc → 500` (`rel%`) | Adam `grad_rms` | Adam `\|m\|/sqrt(v)` | Audit Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `spatial_stem` | `25,824` | `7.967` | `1.406` (`17.64%`) | `0.002951` | `0.221` | Healthy co-adaptation |
| `res_blocks` | `153,216` | `24.789` | `4.277` (`17.25%`) | `0.000966` | `0.233` | Cleaner than `v5` (`20.4%`) |
| `gru` | `197,376` | `27.470` | `4.482` (`16.32%`) | `0.000785` | `0.157` | Un-hijacked (`v5`: `20.3%`) |
| `encoders` (trainable) | `82,924` | `25.646` | `2.499` (`9.75%`) | `0.000987` | `0.121` | Stable embeddings |
| `head_slot` | `32,017` | `13.478` | **`2.912` (`21.60%`)** | `0.002393` | `0.214` | **Over-rotated** (`HogRider` `+14.41 → -3.13`) |
| `head_type` | `12,036` | `13.751` | `1.069` (`7.78%`) | `0.000535` | `0.419` | Clean gating (`@10 = 0.0%`) |
| `head_tile_conv` | `12,025` | `10.004` | **`1.264` (`12.63%`)** | **`0.004175`** | `0.275` | **Fixed vs `v5`** (`5.08%`) |
| `head_tile_prior` | `1,852` | `5.650` | **`0.455` (`8.04%`)** | `0.004072` | `0.226` | **Fixed vs `v5`** (`3.00%`) |
| `critic_v_full` | `38,553` | `20.135` | `2.858` (`14.19%`) | `0.000119` | `0.235` | Well-calibrated (`EV ≈ 0.86`) |
| `critic_v_obs` | `8,321` | `6.581` | **`2.345` (`35.64%`)** | **`0.000324`** | `0.243` | Detached cleanly (`13×` lower `grad_rms` than `v5`) |

---

## 5. Actionable Improvement Plan (`v7` Blueprint)

### Priority 0 — Fix Bugs Before Next Run

1. **Fix `SearchTeacher(d=0)` Hog-Spam Bias & `bc_warmstart` Calibration:**
   - In [`teachers/search_teacher.py:389-403`](../teachers/search_teacher.py#L389-L403), stop unconditional naked `4.0`-elixir `HogRider` bridge slams when enemy has full elixir or a building/counter in cycle; require `elixir >= 5.0` (or `elixir >= 4.0` only with a defensive/elixir lead or `MightyMiner`/`Firecracker` support) and score `HogRider` at `3.6–4.0` instead of `4.4–4.5`, preventing the `+14.41` BC logit spike.
   - Generate `bc_warmstart` with **Depth-1 `SearchTeacher(depth=1)`** (`200–300` episodes, or `d=0` + `25%` `d=1`) so `bc_init` learns **situational** Hog+EQ timing and `eq_spell_finish_low_tower` rather than blind Hog bridge plays.
2. **Fix PFSP `self_snapshot` Pool Indexing & Snapshot Continuity ([`training/ppo_learner.py:986-1027, 1227-1232, 2037-2039`](../training/ppo_learner.py#L986-L1027)):**
   - When `_snapshot_pool` trims its oldest entry (`len > max_snapshots`), decrement `_active_snap_idx` and `_env_snap_idx` (`-= 1`, clamping `< 0` to `-1`) — or store monotonic `snap_id` keys in a `dict[int, dict]` instead of list indices!
   - Do **not** swap `self._opp_model` mid-episode on an already-running `self_snapshot` env; assign `cur_snap_idx` only when `_env_snap_idx[ei] < 0` or keep a small cached pool of `max_snapshots` CPU/GPU state dicts and only pick a new snapshot when episodes reset.
3. **Fix Checkpoint Selection & HF Artifact Syncing:**
   - In [`training/ppo_learner.py:2228-2244`](../training/ppo_learner.py#L2228-L2244), add a periodic **deterministic 16-game mini-gauntlet score** (vs `ScriptedBot` + `SearchTeacher(d=0)`) or track `min(wr100_scripted, wr100_search_d0)` as `sync_primary_metric`, and retain the best deterministic checkpoint as `best_det.pt` so late-stage pullbacks never overwrite the peak model.

### Priority 1 — Eliminate `HogRider` Extinction, `-37.5 pp` Det/Sto Gap, & Post-Peak Pullback

1. **Prevent Card/Slot Extinction (Raise Slot Entropy Floor):**
   - Raise `ent_slot_weight: 0.15 → 0.50` (with `entropy_coef: 0.008 → 0.002` and `ent_tile_weight: 0.005`), OR add a mild **minimum-slot-probability / KL-to-uniform slot regularizer** (`-0.01 * log(p_slot)` or `ent_slot_weight=0.50`) so no card in Hog 2.6 EQ (`HogRider`, `BarbLog`, `Earthquake`) can be driven to `P < 0.02`.
2. **Eliminate Left-Lane Argmax Lock (`mir_tv_tile: 0.345 → < 0.05`):**
   - Enable **`mirror_kl_coef: 0.0 → 0.05`** ([`configs/phase1_smoke.yaml:22`](../configs/phase1_smoke.yaml#L22), already implemented in [`ppo_learner.py:1888-1935`](../training/ppo_learner.py#L1888-L1935)!) and verify throughput impact (adds one no-grad mirrored forward during PPO update, minimal cost on T4). Once `mir_tv_tile < 0.05`, deterministic argmax stops locking `76.7%` into one lane, and test-time `mirror_average` becomes strictly helpful instead of destructive!
3. **Stop Post-Peak Forward-KL Pullback:**
   - Set `bc_kl_coef_end: 0.015 → 0.0` (annealed over `350` updates) **and** enable **`anchor_refresh_interval: 100`** (`anchor_refresh_min_wr: 0.50`, [`configs/phase1_smoke.yaml:29-30`](../configs/phase1_smoke.yaml#L29-L30)) — refreshing only when **deterministic** evaluation improves, so the anchor tracks the `upd 363` breakout instead of dragging the policy backward toward `upd 0`.
4. **Fix `det` vs `sto` Ability & Tile Sharpness:**
   - Why did `P(AB0 | legal)` stay `0.162` while `sto` fired `6.5` abilities/game and won `66.7%` vs `ScriptedBot`? Because `SearchTeacher` gated `AB0` to `-1.0` unless triggered, giving `AB0` sparse positives; add a small bonus or allow `type_head` to reach `P(AB0) > 0.50` cleanly when `MightyMiner` is across the river (`uy > 16_000`) or under tower fire, closing the `3.1` vs `6.5` `Ab/G` gap between `det` and `sto`.
   - Use **single-GPU T4 (`num_envs=32`, `steps_per_rollout=192–256`)** for Kaggle's 4-vCPU box instead of 2x T4 DDP (which gave `+2.1%` speed while halving per-rank minibatch size and adding per-tier `_masked_norm` variance), OR increase `num_minibatches: 2 → 1` under 2x DDP so each GPU processes `16` full envs per gradient step!

### Priority 2 — Architecture & Scaling (After `v7` Smoke Gate Passes)

1. **Promote to [`configs/phase1_default.yaml`](../configs/phase1_default.yaml) (`2.38M` params):** Once `v7` smoke passes all exit gates (`det` & `sto` both `>= 70%` vs `ScriptedBot`, `< 5%` det/sto gap, `>= 25/28` micro-tests), scale to `channels=96, num_blocks=6, gru_dim=256`, `steps_per_rollout=256`, `total_updates=1000+`.
2. **Add `opp_tier` / Matchup Uncertainty to `v_obs` Head Capacity:** Give `v_obs_head` a 2-layer hidden MLP (`hidden_dim=128`, LayerNorm) so it fits observable win-probability smoothly without fighting `v_full`.

### Summary `v6 → v7` Diff Table

| Parameter / Fix | `v6` (`phase1_smoke`) | Proposed `v7` (`phase1_smoke`) | Mechanism Addressed |
| :--- | :---: | :---: | :--- |
| `SearchTeacher` Hog / BC | Hog `elix>=4.0` (`4.4–4.5`), `d=0` | Gate Hog (`elix>=5.0` or advantage), `d=1` mix | Stops `+14.41` BC Hog spam & `0.008` backlash |
| `ent_slot_weight` / `ent_coef` | `0.15` / `0.005 → 0.001` | **`0.50`** / **`0.008 → 0.002`** | Prevents `HogRider` slot extinction (`P >= 0.05`) |
| `mirror_kl_coef` | `0.0` | **`0.05`** | Cuts `mir_tv_tile` (`0.345 → <0.05`); fixes `76.7%` left lock & `det_mir` |
| `bc_kl_coef` & `anchor_refresh` | `0.05 → 0.015` (`400` upd), `refresh=0` | `0.05 → 0.000` (`350` upd), **`refresh=100`** (best det) | Eliminates Stage 5 pullback from `upd 363` peak |
| `self_snapshot` PFSP | List-slice index shift + shared `_opp_model` | Stable `snap_id` dict + episode-boundary load | Fixes PFSP credit assignment & mid-game swaps |
| Kaggle Batching (4 vCPUs) | 2x DDP (`16` envs/rank, `2` mb) | **1x GPU (`32` envs, `2` mb)** or 2x DDP w/ **`1` mb** | Doubles per-step tier sample count for `_masked_norm` |

### `v7` Exit Gates (Required Before `phase1_default` Scaling)
1. **Gauntlet (`det` AND `sto`):** `>= 95%` vs `Random`, **`>= 70%`** vs `ScriptedBot`, **`>= 75%`** vs `SearchTeacher(d=0)`, **`< 5%` det-vs-sto gap**, `det_mir >= det`.
2. **Card Balance & Symmetry:** `HogRider` conditional pref `0.15–0.45` (`>= 4` plays/game), `Earthquake >= 0.15`, `BarbLog >= 0.10`, `mir_tv_tile < 0.08`, `@10 elixir < 1.0%`.
3. **Micro-Tests:** **`>= 25 / 28`** (recovering `cannon_pull_hog_center`, `hog_bridge_punish_open_lane`, `eq_hit_cannon_and_tower`).

---

## 6. Continue Training vs. Start a New Round Decision

### Quantitative Option Comparison

| Option | Starting Weights | Expected Outcome | Critical Blockers / Verdict |
| :--- | :--- | :--- | :--- |
| **A. Continue from `v6_upd500`** | `latest.pt` (`564k`, `upd 500`) | **Poor (`< 45%` det WR ceiling)** | `HogRider` is already dead (`P = 0.0080`, `-3.13` logit), `lr` is annealed to `1e-4`, `head_slot` drifted `21.6%` into a Hog-less local optimum, and `bc_init` anchor is still `upd 0`. Continuing will **not** revive `HogRider` or undo the `76.7%` left-lane lock cleanly. |
| **B. Resume from HF Peak (`upd 363–379`)** | `smoke_v6` HF archive `~1.51M` steps | **Moderate (`~55–65%` sto, untested `det`)** | Requires `HF_TOKEN` + downloading `upd 363`; still inherits the `v6` `SearchTeacher` Hog over-bias, `564k` smoke size, and `mir_tv_tile` asymmetry unless re-trained with `mirror_kl_coef=0.05`. Worth inspecting **read-only** if `HF_TOKEN` is supplied, not worth building Phase 2 on. |
| **C. Start a New `v7` Round (Fresh)** | Fresh `bc_init` (patched Teacher + fixes) | **High (`> 70%` det & sto, `< 5%` gap)** | **Cleanest, fastest path.** Fixes `HogRider` extinction (`SearchTeacher` + `ent_slot_weight=0.50`), lane lock (`mirror_kl_coef=0.05`), Stage 5 pullback (`bc_kl → 0` + anchor refresh), and PFSP indexing from `upd 0`. |

### Final Decision: **START A NEW `v7` ROUND FROM SCRATCH (Do NOT Continue `v6_upd500`)**

1. **Do NOT continue training from `v6_upd500`:** `v6_upd500` has converged into a **Hog-less local optimum** (`0` HogRider plays across `3` full replays and `12` test games; `1/4` on `F_hog_eq_offense` micro-tests) and suffers a **`-37.5 pp` deterministic-vs-stochastic gap** (`29.2%` vs `66.7%` vs `ScriptedBot`). Fine-tuning from a collapsed `slot_head` at `lr=1e-4` with `P(HogRider)=0.008` wastes GPU hours trying to unlearn `2.08M` steps of bias.
2. **Run a fresh 500-update `v7` smoke validation (`564k` params, `~2.2 h` on Kaggle)** after applying the Priority 0 + Priority 1 fixes (`SearchTeacher` Hog gating, `ent_slot_weight=0.50`, `mirror_kl_coef=0.05`, `bc_kl_coef_end=0.0` + `anchor_refresh=100`, PFSP `snap_id` fix, and single-GPU or 1-minibatch DDP).
3. **Only promote to [`configs/phase1_default.yaml`](../configs/phase1_default.yaml) (`2.38M` params, `1,000+` updates)** once the `v7` 500-update smoke run passes the `< 5%` det-vs-sto gap and `>= 70%` deterministic `ScriptedBot` exit gates. *(Optional: if you want to check whether `v6` already had strong `det` play at its `upd 363` peak before starting `v7`, provide `HF_TOKEN` to run a 2-minute read-only gauntlet on that HF snapshot — but start `v7` fresh regardless for final weights.)*
