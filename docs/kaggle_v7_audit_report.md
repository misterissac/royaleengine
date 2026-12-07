# RoyaleEngine Kaggle `phase1_smoke_v7` Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-07  
**Audited Run:** `phase1_smoke_v7` (git commit `8bb5ce6`, executed online interactively on Kaggle on 1x Nvidia Tesla T4, 4 vCPUs; synced to Hugging Face `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v7`, completed `2026-12-07T09:48:59Z`)  
**Comparison Baselines:** [`phase1_smoke_v6`](kaggle_v6_audit_report.md) (`564k` params, commit `3ee44b5`), `SearchTeacher(depth=0)` (`v7` patched), `v7_bc_init` (`upd 0`), `v7_best_det` (`upd 350`), `v7_upd420` (`upd 420`)  
**Model Preset:** Compact `DilatedResNetGRU` (`642,136` trainable parameters, `103` tensors, `encoder_version: v3.0`; `32` envs / `4` threads on 1x T4 GPU, `steps_per_rollout=192`, `num_minibatches=4`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `500 / 500` updates · `3,157,219` env steps · `22,783.72 s` (`6.33 h` PPO + BC warm-start) · `138.6` effective decisions/s (`123.5–183.7/s` range) · `8,174` episodes (`5,527W / 2,647L / 0D / 0T / 0 faults`)

---

## Executive Summary

**Telemetry & Artifact Status:** The latest interactive Kaggle run (`phase1_smoke_v7`) completed all `500` PPO updates cleanly with `0` faults, `0` draws, and `0` truncations across `8,174` training episodes (`67.6%` overall rolling training WR). Because the run executed interactively on Kaggle, the batch kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json) (`CANCEL_ACKNOWLEDGED`) still hosts stale `v6` batch outputs, while all `v7` artifacts were synced to `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v7` and downloaded to `/tmp/kaggle_v7_out/`: `manifest.json`, `metrics.jsonl` (`500` rows), `bc_init.pt` (`upd 0`), `best_det.pt` (`upd 350`, `2,215,367` steps), and four tarball checkpoints (`upd 410`, `upd 420`, `upd 480`, `upd 500`).

**Headline Verdict:** `v7` achieved a **major breakthrough** over `v6`, fixing `HogRider` total extinction (`0.008 → 0.238` at `upd 350`, `0.082` at `upd 500`), eliminating the `76.7%` left-lane deterministic lock (`36.8%–45.3%` left-lane split), turning test-time `mirror_average` (`det_mir`) from destructive (`-16.6 pp` in `v6`) into **constructive (`1420.9` Elo at `best_det`, `70.8%` vs `ScriptedBot`, `87.5%` vs `Teacher_d0`)**, cutting `v_obs_loss` in half (`0.041–0.050 → 0.021–0.025`), and peaking at **`1400.8` det / `1420.9` sto Elo at `upd 420`** (with **`75.0%–91.7%`** win rates against `SearchTeacher(depth=1)`).

**However, `v7` STILL misses several exit gates at `upd 500` due to four late-stage and structural pathologies:**
1. **Stage 6 Regression (`upd 420 → upd 500`, `-115.4` det Elo / `-90.0` sto Elo):** After peaking at `upd 400–434` (`win_rate_100 = 0.880 @ upd 405`, `wr100_scripted = 0.730 @ upd 415`, `wr100_search_d0 = 0.880 @ upd 400`, `wr100_self_snapshot = 0.880 @ upd 434`; 24-game gauntlet `1400.8` det / `1420.9` sto Elo at `upd 420`), the final 80 updates (`bc_kl_coef = 0.0`) degraded `v7_upd500` to **`1285.4` det / `1330.9` sto Elo** (`50.0% det / 62.5% sto` vs `ScriptedBot`). In 24-game Hog 2.6 EQ mirrors, `v7_upd500_det` lost `37.5%` (`9W/15L`) to `v7_best_det` (`upd 350`) and `41.7%` (`10W/14L`) to `v7_bc_init` (`upd 0`); on identical seed `10000` vs `hog_26_musk`, `v7_best_det` **3-crowned `ScriptedBot` `3–0` in `137.1 s`**, whereas `v7_upd500` **lost `0–1` in `184.1 s`**.
2. **`MightyMiner` Monopolization (`0.919`) & `HogRider`/`Earthquake` Erosion (`0.082` / `0.116`):** While `slot_uniform_kl_coef=0.005` + `ent_slot_weight=0.50` prevented total `HogRider` extinction, `MightyMiner` surged to `cond_p = 0.9188 (+4.64` logit) and `Firecracker` to `0.4861 (+1.19)`, starving `HogRider` (`0.238 @ upd 350 → 0.135 @ upd 420 → 0.082 @ upd 500`), `Earthquake` (`0.116`, `0–7` plays in live 300-step deterministic rollouts), and `BarbLog`. Simultaneously, `P(AB0 | legal)` climbed to **`0.664`** (`43.6%` non-near triggers) and `Cannon` crept toward the bridge (`mean_row = 11.95`, **`37.2%` bridge**).
3. **One-Sided `mirror_kl` Decay & High `H_tile` (`2.91–3.31`):** `mir_tv_tile` stayed at `0.215–0.262` (`> 0.10` gate) and `mir_kl` doubled in Stage 6 (`0.0595 @ upd 400 → 0.1499 @ upd 450 → 0.1201 @ upd 500`), while `H_tile` climbed from `1.67` (`upd 1`) to **`3.31`** (`upd 381`) and `2.91` (`upd 500`), well above the `<= 2.4` gate.
4. **Throughput Bottleneck (`138.6/s`, `6.33 h`) & `F_hog_eq_offense` Micro-Tests (`1/4`):** `mirror_kl` + `self_snapshot` cut throughput nearly in half vs `v6` (`257/s → 139/s`), making 1,000-update `phase1_default` (`2.42M` params) infeasible inside a 9–12h Kaggle session without optimization. Meanwhile `F_hog_eq_offense` stayed at `1/4` (`22–23/28` total micro-tests), partly because `SearchTeacher`'s `SpellFacts` assigns `Earthquake` `damage=0, tower_damage=0`!

### `v7` Exit-Gate Scorecard (Gates Defined in [`kaggle_v6_audit_report.md`](kaggle_v6_audit_report.md))

| Exit Gate (`v7` Smoke) | Target | `v7_best_det` (`upd 350`) (`det` / `sto` / `det_mir`) | `v7_upd420` (`det` / `sto`) | `v7_upd500` (`det` / `sto`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | **`100%` / `100%` / `100%`** | **`95.8%` / `100%`** | **`100%` / `95.8%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `66.7%` / `50.0%` / **`70.8%`** | `66.7%` / **`75.0%`** | `50.0%` / `62.5%` | **PARTIAL** (`best_det det_mir` & `u420 sto` PASS; `u500` FAIL) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | **`83.3%`** / `70.8%` / **`87.5%`** | **`91.7%` / `83.3%`** | **`75.0%` / `79.2%`** | **PASS** (at `u420` & `u500`) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | `+16.7 pp` (`det > sto`) | `-8.3 pp` vs `S` / `+8.4 pp` vs `T` | `-12.5 pp` vs `S` / `-4.2 pp` vs `T` | **FAIL** (much better than `v6`'s `37.5 pp`) |
| **`det_mir >= det`** | `>= det` | **`+38.9` Elo** (`1420.9` vs `1382.0`) | `-18.8` Elo (`1382.0` vs `1400.8`) | `+29.8` Elo (`1315.2` vs `1285.4`) | **PARTIAL** (`PASS` at `best_det` & `u500`) |
| **High-Elixir Freeze (`@10` elix det)** | `< 1.0%` | **`0.00%–0.01%`** | **`0.00%`** | **`0.00%–0.09%`** | **PASS** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `22 / 28` / `22 / 28` / `22 / 28` | `22 / 28` (`det`) | `22 / 28` / **`23 / 28`** | **FAIL** (`A_anti_eq_cannon` fixed `4/4`; `F` at `1/4`) |
| **Card Balance (`Hog`, `EQ`, `BarbLog`)** | `Hog .15–.45`, `EQ >= .15`, `Log >= .10` | **`Hog 0.238`**, `EQ 0.137`, `Log 0.141` | `Hog 0.135`, `EQ 0.147`, **`Log 0.276`** | `Hog 0.082`, `EQ 0.116`, **`Log 0.291`** | **PARTIAL** (`best_det` near target; eroded by `u500`) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.08–0.10` / `<= 2.4` | `mir_tv_tl = 0.251` / `H_tile = 2.99` | `mir_tv_tl = 0.215` / `H_tile = 2.79` | `mir_tv_tl = 0.262` / `H_tile = 2.66` (`2.91` log) | **FAIL** (left-lane play balanced `37–45%`, `tv` still high) |

---

## 1. Run Configuration & `v6 → v7` Evolution

### 1.1 `v6 → v7` Architectural, Feature, & Training Changes

From [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`upd 500` resolved `train_config`](/tmp/kaggle_v7_out/ckpts/003157219/latest.pt), and commits `4dfbb9c` / `ceb049a` / `8bb5ce6`:

| Component | `v6` (`3ee44b5`) | `v7` (`8bb5ce6`) | Measured Impact in `v7` |
| :--- | :--- | :--- | :--- |
| **Hardware & Batching** | 2x T4 DDP (`16` envs/rank, `steps=128`, `mb=2`) | **1x T4** (`n_cpus=4 < 8` disabled DDP in [`train_royaleengine.py:175-177`](../scripts/kaggle_kernel/train_royaleengine.py#L175-L177); `32` envs, **`steps=192`**, **`mb=4`**) | **1.52× more steps** (`3.16M` vs `2.08M`), doubled per-mb tier counts (`8 → 16` seqs/mb), **but throughput dropped `257/s → 139/s`** (`6.33 h`) |
| **Observation & Critic (`v3.0`)** | `564,144` params; `v_obs` 1-layer `64`-dim MLP; scalar `ability_state` | **`642,136` params**: **15-class one-hot `ability_state`**, **DeepSets `enemy_seen_enc`** + 5-way cycle distance ([`encoder.py:40-48`](../features/encoder.py#L40-L48)), **`v_obs` 2-layer `128`-dim MLP + LayerNorm** ([`critic.py:34-46`](../models/critic.py#L34-L46)) | **`v_obs_loss` halved** (`0.041–0.050 → 0.021–0.025`); `V_obs` calibrated tightly to `V_full` and `actual_outcome` (`0.388` vs `0.323` vs `0.333` at `best_det`) |
| **`SearchTeacher` + BC** | Hog `elix>=4.0` (`4.4–4.5`), `d=0` only | Hog gated (`elix>=5.0` or lead/support, `3.6–4.1` score; [`search_teacher.py:393-420`](../teachers/search_teacher.py#L393-L420)), **`teacher_d1_prob=0.25`** (`200` eps), streaming mirror chunks | Fixed `+14.41` BC Hog logit (`+3.18`, `0.849` in `v7_bc_init`); `BarbLog` raised `0.013 → 0.116`; Teacher `bc_teacher_wr = 72.5%` |
| **Slot Entropy & Uniform KL** | `ent: 0.005 → 0.001`, `ent_slot_weight=0.15`, `slot_uniform_kl=0.0` | **`ent: 0.008 → 0.002`**, **`ent_slot_weight=0.50`**, **`slot_uniform_kl_coef=0.005`** ([`ppo_learner.py:2010-2023`](../training/ppo_learner.py#L2010-L2023)) | Prevented `HogRider` extinction (`0.008 → 0.082–0.238`), though `MightyMiner` still rose to `0.919` |
| **Mirror Symmetry KL** | `mirror_kl_coef = 0.0` | **`mirror_kl_coef = 0.05`** (one-sided `KL(stopgrad(mir) || cur)`, `0.25×` tile weight; [`ppo_learner.py:1957-2007`](../training/ppo_learner.py#L1957-L2007)) | Eliminated `76.7%` left-lane lock (`36.8–45.3%` left) and made `det_mir` help at `best_det` (`+38.9` Elo); `mir_tv_tile` only fell to `0.215–0.262` |
| **BC Anchor & Refresh** | `bc_kl: 0.05 → 0.015` (`400` upd), `anchor_refresh=0` | **`bc_kl: 0.05 → 0.0`** (**`350`** upd), **`anchor_refresh_interval=100`** (`min_wr=0.50`), **`det_eval_interval=50`** (`8` eps) | Refreshed cleanly at `upd 100` & `300`, enabling `upd 350` breakout (`best_det.pt`); zero anchor after `upd 350` allowed Stage 6 drift |
| **PFSP `self_snapshot`** | List-slice index shift + shared `_opp_model` | **Monotonic `snap_id` dict** + cached `_opp_models` ([`ppo_learner.py:1007-1065`](../training/ppo_learner.py#L1007-L1065)) | Clean PFSP credit assignment; added CPU/GPU encoding cost (`177/s → 127/s` after `upd 100`) |

### 1.2 BC Warm-Start (`Stage 0`)

From `bc_init.pt` metadata and [`configs/phase1_smoke.yaml:68-85`](../configs/phase1_smoke.yaml#L68-L85):
- **Dataset:** `200` raw episodes (`400` post-mirror via streaming mirrored chunks) with `75%` `SearchTeacher(d=0)` / `25%` `SearchTeacher(d=1)` against `random 0.30 / scripted 0.45 / search_d0 0.25`.
- **Teacher & Final BC Metrics:** `bc_teacher_wr = 0.725`, `bc_final_loss = 0.7509` (`bc_type_nll = 0.0837`, `bc_slot_nll = 0.2576`, `bc_tile_nll = 0.3376`).
- **Immediate `v7_bc_init` Gauntlet Baseline:** **`1243.5` det / `1217.0` sto / `1204.1` `det_mir` Elo** (`100.0%/41.7%/70.8%` `det`, `91.7%/54.2%/58.3%` `sto`, `21/28` det / `24/28` sto micro-tests) — notably `v7_bc_init` already beat `SearchTeacher(d=0)` `70.8%` deterministically!

---

## 2. Comprehensive Quantitative Scorecard

### 2.1 Training-Curve Milestones & 6-Stage Summary (`metrics.jsonl`, `500` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `det(S/T)` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `mir_kl` | `EV` | `v_loss` / `vo_loss` | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `6,295` | `0.500` | `1.00` | `0.00` | `0.00` | `—` | `—` | `0.159` | `0.068` | `0.431` | `1.673` | `0.042 (.050)` | `0.129` | `0.952` | `.0060 / .1038` | `3.0e-4` |
| **`10`** | `63,183` | `0.650` | `0.97` | `0.52` | `0.59` | `—` | `—` | `0.165` | `0.072` | `0.451` | `2.012` | `0.199 (.049)` | `0.085` | `0.901` | `.0104 / .0490` | `3.0e-4` |
| **`25`** | `158,021` | `0.720` | `0.98` | `0.56` | `0.72` | `—` | `—` | `0.175` | `0.112` | `0.492` | `1.958` | `0.291 (.047)` | `0.086` | `0.917` | `.0089 / .0518` | `2.9e-4` |
| **`50`** | `316,228` | `0.660` | `0.99` | `0.60` | `0.72` | `—` | `.625 / 1.00` | `0.156` | `0.112` | `0.575` | `2.198` | `0.430 (.043)` | `0.090` | `0.898` | `.0107 / .0510` | `2.8e-4` |
| **`100`** | `632,675` | `0.600` | `0.97` | `0.45` | `0.74` | `—` | `.500 / .875` | `0.164` | `0.109` | `0.600` | `2.426` | `0.441 (.036)` | `0.066` | `0.886` | `.0136 / .0324` | `2.6e-4` |
| **`150`** | `949,493` | `0.670` | `0.96` | `0.56` | `0.70` | `0.70` | `.625 / .375` | `0.155` | `0.145` | `0.569` | `2.347` | `0.433 (.029)` | `0.074` | `0.876` | `.0142 / .0429` | `2.4e-4` |
| **`200`** | `1,267,800` | `0.640` | `0.97` | `0.32` | `0.60` | `0.66` | `.500 / .875` | `0.160` | `0.172` | `0.491` | `2.667` | `0.647 (.021)` | `0.073` | `0.866` | `.0104 / .0435` | `2.2e-4` |
| **`250`** | `1,586,076` | `0.670` | `0.96` | `0.50` | `0.67` | `0.67` | `.625 / .875` | `0.168` | `0.152` | `0.583` | `2.814` | `0.590 (.014)` | `0.107` | `0.916` | `.0108 / .0506` | `2.0e-4` |
| **`300`** | `1,901,652` | `0.540` | `0.96` | `0.51` | `0.59` | `0.47` | `.750 / .750` | `0.162` | `0.191` | `0.652` | `3.081` | `0.767 (.007)` | `0.094` | `0.829` | `.0210 / .0596` | `1.8e-4` |
| **`350`** | `2,215,367` | `0.730` | `0.93` | `0.59` | `0.74` | `0.70` | **`1.00 / .875`** | `0.190` | `0.130` | `0.537` | `3.126` | `0.000 (.000)` | `0.061` | `0.875` | `.0100 / .0333` | `1.6e-4` |
| **`381`** | `2,409,847` | `0.800` | `0.97` | `0.59` | `0.73` | `0.71` | `1.00 / .875` | `0.146` | `0.108` | `0.584` | **`3.315`** | `0.000 (.000)` | `0.059` | `0.825` | `.0104 / .0277` | `1.5e-4` |
| **`400`** | `2,529,475` | `0.790` | `0.98` | `0.68` | **`0.88`** | `0.71` | `.750 / 1.00` | `0.163` | `0.093` | `0.630` | `3.063` | `0.000 (.000)` | `0.060` | `0.900` | `.0074 / .0282` | `1.4e-4` |
| **`405`** | `2,560,949` | **`0.880`** | `0.99` | `0.70` | `0.85` | `0.73` | `.750 / 1.00` | `0.168` | `0.085` | `0.632` | `2.778` | `0.000 (.000)` | `0.076` | `0.717` | `.0105 / .0185` | `1.4e-4` |
| **`415`** | `2,623,898` | `0.720` | `0.97` | **`0.73`** | `0.77` | `0.77` | `.750 / 1.00` | `0.169` | `0.095` | `0.574` | `2.781` | `0.000 (.000)` | `0.088` | `0.863` | `.0115 / .0281` | `1.3e-4` |
| **`420`** | `2,655,312` | `0.810` | `0.97` | `0.70` | `0.77` | `0.83` | `.750 / 1.00` | `0.174` | `0.096` | `0.594` | `2.864` | `0.000 (.000)` | `0.078` | `0.833` | `.0120 / .0213` | `1.3e-4` |
| **`450`** | `2,843,367` | `0.780` | `0.98` | `0.66` | `0.79` | `0.82` | `.500 / .750` | `0.164` | `0.098` | `0.612` | `2.828` | `0.000 (.000)` | **`0.150`** | `0.870` | `.0095 / .0307` | `1.2e-4` |
| **`480`** | `3,031,623` | `0.810` | `1.00` | `0.70` | `0.77` | `0.77` | `.500 / .750` | `0.174` | `0.104` | `0.583` | `2.761` | `0.000 (.000)` | `0.108` | `0.884` | `.0112 / .0306` | `1.1e-4` |
| **`500`** | `3,157,219` | `0.770` | `0.98` | `0.59` | `0.80` | `0.78` | `.750 / .750` | `0.194` | `0.115` | `0.570` | `2.906` | `0.000 (.000)` | `0.120` | `0.912` | `.0099 / .0254` | `1.0e-4` |

| Stage (Updates) | Steps Span | Duration | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_tile` | `bc_kl` | `mir_kl` | `EV` | `v_loss` / `vo_loss` | Eff. `sps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stabilization (`1–50`)** | `0 → 316k` | `1,814 s` | `0.660` | `0.975` | `0.550` | `0.650` | `—` | `0.169` | `0.096` | `2.034` | `0.291` | `0.078` | `0.879` | `.0122 / .0499` | `174.3/s` |
| **2. Pre-Curriculum Drift (`51–100`)** | `316k → 633k` | `1,833 s` | `0.643` | `0.989` | `0.535` | `0.737` | `—` | `0.170` | `0.115` | `2.297` | `0.445` | `0.075` | `0.893` | `.0121 / .0454` | `172.6/s` |
| **3. Curriculum & PFSP Entry (`101–200`)** | `633k → 1.27M` | `5,000 s` | `0.630` | `0.968` | `0.458` | `0.672` | `0.676` | `0.155` | `0.158` | `2.364` | `0.436` | `0.074` | `0.879` | `.0129 / .0443` | `127.0/s` |
| **4. Mid-Run Dip & Spatial Spike (`201–300`)** | `1.27M → 1.90M` | `5,059 s` | `0.621` | `0.964` | `0.482` | `0.630` | `0.628` | `0.163` | `0.153` | `2.875` | `0.632` | `0.091` | `0.888` | `.0128 / .0469` | `125.3/s` |
| **5. Anchor Release & Breakout (`301–434`)** | `1.90M → 2.74M` | `6,210 s` | `0.720` | `0.956` | `0.591` | `0.741` | `0.706` | `0.162` | `0.127` | `3.056` | `0.145` | `0.070` | `0.871` | `.0115 / .0360` | `135.5/s` |
| **6. Late Decay & Symmetry Drift (`435–500`)** | `2.74M → 3.16M` | `2,868 s` | **`0.768`** | `0.985` | **`0.661`** | **`0.784`** | **`0.792`** | `0.169` | `0.105` | `2.725` | `0.000` | **`0.115`** | `0.887` | `.0102 / .0306` | `144.3/s` |

### 2.2 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Probe

Evaluated via vectorized `VectorBattle(12, 4)` across `24` games per matchup (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults, `0` illegal actions, `0` draws, `0` truncations):

| Opponent | Agent | WR (`W/L/D`) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G | `V_obs` / `V_full` (`Actual`) | Anchored Elo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `SearchTeacher(d=0)` | `100.0%` (`24/0/0`) | `+1.96` | `2.84` | `0.0%` | `34.5` | `4.6` | `—` | — |
| | `v7_bc_init` (`det` / `sto` / `mir`) | `100%` / `91.7%` / `95.8%` | `+1.92 / +1.92 / +1.75` | `2.85 / 2.86 / 2.87` | `0.0%` | `31.9 / 32.7 / 36.1` | `2.7 / 4.1 / 2.5` | `+.43/+.74` / `+.42/+.74` / `+.43/+.74` | `1243.5 / 1217.0 / 1204.1` |
| | `v7_best_det` (`upd 350`) (`det`/`sto`/`mir`) | **`100%` / `100%` / `100%`** | `+2.08 / +1.92 / +2.17` | `2.99 / 2.85 / 3.02` | `0.01%` | `30.9 / 33.1 / 28.5` | `5.2 / 6.7 / 5.1` | `+.55/+.79` / `+.52/+.77` / `+.56/+.79` | `1382.0 / 1271.1` / **`1420.9`** |
| | `v7_upd420` (`det` / `sto` / `mir`) | `95.8%` / `100%` / `100%` | `+2.08 / +2.25 / +2.29` | `2.79 / 2.77 / 2.77` | `0.0%` | `28.3 / 26.7 / 27.3` | `5.1 / 4.9 / 4.0` | `+.56/+.72` / `+.54/+.72` / `+.56/+.72` | **`1400.8` / `1420.9`** / `1382.0` |
| | `v7_upd500` (`det` / `sto` / `mir`) | `100%` / `95.8%` / `100%` | `+2.33 / +1.63 / +1.96` | `2.88 / 2.84 / 2.91` | `0.0%` | `28.4 / 30.9 / 30.0` | `3.5 / 5.6 / 4.2` | `+.57/+.72` / `+.51/+.69` / `+.52/+.70` | `1285.4 / 1330.9 / 1315.2` |
| **Scripted** | `SearchTeacher(d=0)` | `54.2%` (`13/11/0`) | `+0.25` | `2.86` | `0.0%` | `42.1` | `5.6` | `—` | — |
| | `v7_bc_init` (`det` / `sto` / `mir`) | `41.7%` / `54.2%` / `37.5%` | `-0.17 / +0.00 / -0.25` | `2.92 / 2.93 / 2.93` | `0.02%` | `41.1 / 42.3 / 41.0` | `1.8 / 4.4 / 2.2` | `+.09/-.11` (`-.17`) / `+.10/-.06` (`+.08`) | `1243.5 / 1217.0 / 1204.1` |
| | `v7_best_det` (`upd 350`) (`det`/`sto`/`mir`) | `66.7%` / `50.0%` / **`70.8%`** | `+0.29 / -0.21 / +0.46` | `2.97 / 2.86 / 3.06` | `0.0%` | `36.2 / 36.9 / 40.5` | `8.0 / 7.8 / 9.2` | `+.39/+.32` (`+.33`) / `+.23/+.23` (`+.00`) | `1382.0 / 1271.1` / **`1420.9`** |
| | `v7_upd420` (`det` / `sto` / `mir`) | `66.7%` / **`75.0%`** / **`70.8%`** | `+0.33` / **`+0.71`** / `+0.50` | `2.83 / 2.83 / 2.83` | `0.0%` | `36.3 / 40.5 / 36.3` | `7.1 / 8.4 / 8.0` | `+.46/+.35` (`+.33`) / `+.38/+.29` (`+.50`) | **`1400.8` / `1420.9`** / `1382.0` |
| | `v7_upd500` (`det` / `sto` / `mir`) | **`50.0%`** / `62.5%` / `66.7%` | `-0.08 / +0.38 / +0.50` | `2.88 / 2.90 / 2.87` | `0.0%` | `40.5 / 46.4 / 37.8` | `8.8 / 9.9 / 7.5` | `+.29/+.26` (`+.00`) / `+.34/+.30` (`+.25`) | `1285.4 / 1330.9 / 1315.2` |
| **Teacher (d=0)** | `v7_bc_init` (`det` / `sto` / `mir`) | `70.8%` / `58.3%` / `66.7%` | `+0.46 / +0.29 / +0.50` | `2.92 / 2.89 / 2.98` | `0.0%` | `40.0 / 44.1 / 40.5` | `2.9 / 6.0 / 3.2` | `+.23/+.28` (`+.42`) / `+.19/+.23` (`+.17`) | `1243.5 / 1217.0 / 1204.1` |
| | `v7_best_det` (`upd 350`) (`det`/`sto`/`mir`) | `83.3%` / `70.8%` / **`87.5%`** | `+0.79 / +0.50 / +0.92` | `3.00 / 2.83 / 2.94` | `0.0%` | `36.7 / 38.0 / 35.8` | `7.3 / 8.2 / 8.1` | `+.46/+.49` (`+.67`) / `+.39/+.42` (`+.42`) | `1382.0 / 1271.1` / **`1420.9`** |
| | `v7_upd420` (`det` / `sto` / `mir`) | **`91.7%`** / `83.3%` / `79.2%` | **`+1.29`** / `+1.08 / +0.92` | `2.80 / 2.79 / 2.79` | `0.0%` | `32.7 / 34.5 / 36.5` | `5.6 / 7.2 / 8.2` | `+.52/+.51` (`+.83`) / `+.43/+.44` (`+.67`) | **`1400.8` / `1420.9`** / `1382.0` |
| | `v7_upd500` (`det` / `sto` / `mir`) | `75.0%` / `79.2%` / `66.7%` | `+0.71 / +0.71 / +0.54` | `2.99 / 2.88 / 2.95` | `0.09%` | `41.7 / 37.6 / 35.7` | `8.3 / 7.9 / 7.2` | `+.44/+.47` (`+.50`) / `+.41/+.48` (`+.58`) | `1285.4 / 1330.9 / 1315.2` |
| **Teacher (d=1, 12g)** | `v7_best_det` (`det` / `sto`) | `75.0%` (`9/3`) / **`91.7%`** (`11/1`) | `+0.75 / +0.75` | `2.99 / 2.90` | `0.02% / 0%` | `34.0 / 32.6` | `7.8 / 7.9` | `+.41/+.43` (`+.50`) / `+.49/+.52` (`+.83`) | — |
| | `v7_upd500` (`det` / `sto`) | **`83.3%`** (`10/2`) / `66.7%` (`8/4`) | `+1.08 / +0.50` | `2.97 / 2.89` | `0.0%` | `35.1 / 45.2` | `7.0 / 10.2` | `+.40/+.44` (`+.67`) / `+.27/+.33` (`+.33`) | — |

### 2.3 28 Deterministic Tactical Micro-Tests ([`micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `Teacher_d0` (`v7`) | `v7_bc_init` (`det` / `sto`) | `v7_best_det` (`det` / `sto` / `mir`) | `v7_upd420` (`det`) | `v7_upd500` (`det` / `sto` / `mir`) | `v6_upd500` (`det`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4` | `4/4` / `4/4` | **`4/4`** / `4/4` / `4/4` | **`4/4`** | **`4/4`** / `4/4` / `4/4` | `3/4` |
| `B_barb_barrel` (4) | `3/4` | `1/4` / `2/4` | **`3/4`** / `3/4` / `3/4` | **`3/4`** | **`3/4`** / `3/4` / `3/4` | `3/4` |
| `C_skeletons_micro` (4) | `4/4` | `4/4` / `4/4` | `4/4` / `4/4` / `4/4` | `4/4` | `4/4` / `4/4` / `4/4` | `4/4` |
| `D_evo_king_discipline` (3) | `3/3` | `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` | `3/3` / `3/3` / `3/3` | `3/3` |
| `E_espirit_reset` (3) | `3/3` | `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` | `3/3` / `3/3` / `3/3` | `3/3` |
| `F_hog_eq_offense` (4) | `3/4` | `3/4` / `3/4` | **`1/4`** / `1/4` / `1/4` | **`1/4`** | **`1/4`** / `1/4` / `1/4` | `1/4` |
| `G_mighty_miner_post2025` (4) | `3/4` | `2/4` / `4/4` | `3/4` / `3/4` / `3/4` | `3/4` | `3/4` / **`4/4`** / `3/4` | `3/4` |
| `H_dual_ability_economy` (2) | `1/2` | `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `1/2` | `1/2` / `1/2` / `1/2` | `1/2` |
| **Total (28)** | **`24/28`** | `21/28` / `24/28` | **`22/28`** / `22/28` / `22/28` | **`22/28`** | **`22/28`** / **`23/28`** / `22/28` | `21/28` |

**Exact Drill Changes (`v7_bc_init_det → v7_upd500_det` & `v6 → v7`):**
- **Recovered vs `v6`:** `cannon_pull_hog_center` (`PASS` across all `v7` checkpoints, `A_anti_eq_cannon = 4/4`); `barb_barrel_vs_goblin_gang` and `barb_barrel_vs_musketeer` both recovered from `v7_bc_init_det` (`1/4 → 3/4`).
- **Regressed (`v7_bc_init → v7_best_det / upd420 / upd500`):** `hog_bridge_punish_open_lane` (`en_dmg=0` in `best_det`/`upd500`, `en_dmg=317 < 500` in `upd420`) and `eq_hit_cannon_and_tower` (`en_dmg=0 < 120`).
- **Teacher-inherited failures:** `barb_barrel_vs_goblin_barrel` (`own_loss=625 > 450`), `eq_spell_finish_low_tower` (`en_dmg=0`), `mighty_miner_latest_copy_ability_retarget` (`retarget=False` in `det`, passed in `upd500_sto`), and `dual_ability_champion_plus_hero_control` (`ab1=False`).

### 2.4 Head-to-Head Hog 2.6 EQ Mirror Matches (24 Games Each)

| Matchup | Mode | WR (`W/L/D`) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7_upd500` vs `v7_bc_init`** | `det` / `sto` | `41.7%` (`10/14/0`) / `54.2%` (`13/10/1`) | `-0.17 / +0.21` | `2.94 / 2.91` | `0.0% / 0.0%` | `50.8 / 52.8` | `12.3 / 12.3` |
| **`v7_upd500` vs `v7_best_det`** | `det` / `sto` | **`37.5%`** (`9/15/0`) / `45.8%` (`11/13/0`) | `-0.17 / +0.08` | `2.90 / 2.89` | `0.0% / 0.0%` | `55.9 / 52.5` | `13.0 / 12.6` |
| **`v7_best_det` vs `v7_upd420`** | `det` / `sto` | `45.8%` (`11/13/0`) / `45.8%` (`11/13/0`) | `-0.29 / -0.17` | `2.82 / 2.85` | `0.0% / 0.0%` | `39.2 / 50.2` | `8.8 / 11.5` |

---

## 3. Stage-by-Stage Learning & Behavioral Forensics

### 3.1 Cross-Checkpoint Card Preferences, Spatial Stats, & Mirror Symmetry

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`tile_H`) & Live 300-Step Plays vs `ScriptedBot`

| Card (Hog 2.6 EQ) | `v7_bc_init` `P` (`Logit`, `H_tl`) | `v7_best_det` (`upd 350`) `P` (`Logit`, `H_tl`) | `v7_upd420` `P` (`Logit`, `H_tl`) | `v7_upd500` `P` (`Logit`, `H_tl`) | Live `det` Plays (`T` / `bc` / `u350` / `u420` / `u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MightyMiner`** | `0.202 (-0.20, 0.94)` | **`0.862 (+4.21, 2.15)`** | **`0.886 (+4.71, 1.41)`** | **`0.919 (+4.64, 1.10)`** | `25 / 34 /` **`60 / 60 / 59`** |
| **`Firecracker`** | `0.515 (+1.04, 1.25)` | `0.483 (+1.16, 3.04)` | `0.451 (+1.07, 2.57)` | `0.486 (+1.19, 2.37)` | `33 / 33 /` **`54 / 58 / 52`** |
| **`ElectroSpirit`** | `0.562 (+0.95, 1.58)` | `0.550 (+0.74, 3.19)` | `0.393 (+0.18, 2.48)` | `0.355 (-0.11, 2.44)` | `58 / 59 / 60 / 58 / 58` |
| **`Skeletons`** | `0.600 (+1.15, 1.40)` | `0.458 (+0.36, 2.99)` | `0.344 (-0.06, 2.35)` | `0.307 (-0.26, 2.40)` | `55 / 57 / 54 / 57 / 50` |
| **`BarbLog`** | `0.116 (-1.10, 2.03)` | `0.141 (-1.60, 2.83)` | `0.276 (-1.03, 3.03)` | **`0.291 (-0.77, 2.97)`** | `38 / 17 /` **`0 / 7 / 19`** |
| **`Cannon`** | `0.114 (-1.14, 0.96)` | `0.209 (-0.41, 2.31)` | `0.189 (-0.60, 1.37)` | `0.206 (-0.33, 1.49)` | `40 / 43 / 45 / 43 / 43` |
| **`Earthquake`** | `0.338 (-0.28, 2.47)` | `0.137 (-1.54, 3.79)` | `0.147 (-1.78, 3.00)` | `0.116 (-1.80, 3.03)` | `47 / 43 /` **`0 / 0 / 7`** |
| **`HogRider`** | **`0.849 (+3.18, 0.69)`** | **`0.238 (+1.11, 1.94)`** | `0.135 (+0.59, 1.09)` | **`0.082 (-0.66, 1.11)`** | `34 / 38 /` **`29 / 27 / 19`** |

*Hand slot balance `[s0, s1, s2, s3]` in live 300-step `det` rollouts:* `Teacher_d0 = [72, 92, 74, 92]`, `bc_init = [115, 69, 71, 69]`, `best_det = [78, 59, 79, 86]`, `upd420 = [88, 38, 106, 78]`, `upd500 = [87, 72, 93, 55]` (`v6_upd500` had `slot 3 = 45` holding dead `HogRider`).

#### `P(PLAY)` by Elixir Bucket, Threat Responsiveness, Spatial Decomposition, Mirror TV, & `AB0`

| Checkpoint | `[0,3)` | `[3,5)` | `[5,7)` | `[7,9)` | `threat_Y` / `threat_N` | `P(AB0\|leg)` | `conv/prior/tot std` | `top1_p` / `H_tl` | `mir_tv (T / S / Tl)` | `Left%` (live) | `AB0` (`tot / near% / y`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7_bc_init`** | `0.082` | `0.183` | `0.217` | `0.254` | `.399 / .225` | `0.104` | `3.33 / 1.46 / 3.46` | `0.535 / 1.629` | `(.011, .012, .294)` | `71.6%` | `16 / 93.8% / 19.3` |
| **`v7_best_det`** | `0.077` | `0.314` | `0.640` | `0.485` | `.611 / .637` | `0.471` | `1.91 / 1.42 / 2.71` | `0.265 / 2.988` | `(.021, .015, .251)` | **`36.8%`** | `60 / 76.7% / 16.1` |
| **`v7_upd420`** | `0.071` | `0.295` | `0.665` | `0.567` | **`.631 / .596`** | `0.507` | `2.82 / 1.34 / 3.43` | `0.270 / 2.793` | `(.021, .018, .215)` | **`40.0%`** | `40 / 67.5% / 17.1` |
| **`v7_upd500`** | `0.080` | `0.323` | `0.682` | `0.500` | **`.574 / .658`** | **`0.664`** | `2.64 / 1.46 / 3.32` | `0.292 / 2.656` | `(.017, .021, .262)` | **`36.8%`** | `55 / 56.4% / 16.2` |

#### Placement Geometry Shifts (`mean_row` / `bridge >= 12 %` in Live `det` Rollouts)

| Card | `Teacher_d0` | `v7_bc_init_det` | `v7_best_det_det` | `v7_upd420_det` | `v7_upd500_det` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Cannon`** | `9.97 / 0.0%` | `10.35 / 0.0%` | `11.00 / 6.7%` | `11.23 / 20.9%` | **`11.95 / 37.2%`** (bridge creep!) |
| **`MightyMiner`** | `12.32 / 84.0%` | `12.03 / 73.5%` | `13.25 / 80.0%` | `14.27 / 96.7%` | **`15.32 / 96.6%`** |
| **`Firecracker`** | `5.76 / 27.3%` | `4.61 / 15.2%` | `9.81 / 24.1%` | `10.16 / 12.1%` | `10.46 / 7.7%` (good anti-bridge!) |
| **`HogRider`** | `14.00 / 100%` | `14.00 / 100%` | `13.66 / 93.1%` | `14.59 / 100%` | `14.32 / 100%` |

*(Note: `0.0%` `AB0` duplicate spam and `0.0%` `AB0` own-half waste across ALL `v7` checkpoints!)*

### 3.2 Stage-by-Stage Progression (`Stage 0 → Stage 6`)

1. **Stage 0 — Calibrated BC Warm-Start (`upd 0`):**
   - Mixing `25%` `SearchTeacher(d=1)` and gating `HogRider` reduced `HogRider`'s BC logit from `v6`'s `+14.41` to **`+3.18` (`0.849`)** and raised `BarbLog` `0.013 → 0.116`. `v7_bc_init_det` already defeated `SearchTeacher(d=0)` `70.8%` (`1243.5` Elo), though `mir_tv_tile = 0.294` still gave `71.6%` left-lane bias.
2. **Stage 1 — Early Stabilization (`upd 1–50`, `0 → 316k` steps):**
   - Unlike `v6`'s early crash (`wr100_scripted` dipped to `0.230`), `v7` stabilized smoothly: `wr100_scripted` climbed to `0.60`, `wr100_search_d0` hit `0.72`, `det_eval @ upd 50` scored `0.625 / 1.000`, and `mir_kl` dropped `0.129 → 0.090`.
3. **Stage 2 — Pre-Curriculum Drift (`upd 51–100`, `316k → 633k` steps):**
   - `wr100_random` saturated at `0.99`, capping random opponents to `10%`. `bc_kl` plateaued at `0.44` until **`upd 100` triggered the first `anchor_refresh`**, slashing `bc_kl` `0.441 → 0.147` at `upd 101` as the anchor absorbed the `upd 100` policy.
4. **Stage 3 — Curriculum & PFSP Self-Play Entry (`upd 101–200`, `633k → 1.27M` steps):**
   - Entering `search_d0 35% + self_snapshot 25%` cut throughput from `172.6/s` to `127.0/s` (due to PyTorch inference & encoding for `self_snapshot` opponents) and temporarily pulled `wr100_scripted` down to `0.32` (`upd 200`), while `wr100_self_snapshot` opened strong (`0.66–0.70`). Because `det_eval @ upd 200` (`0.500 / 0.875`) did not beat `upd 50` (`0.625 / 1.000`), `anchor_refresh` correctly **skipped** `upd 200`.
5. **Stage 4 — Mid-Run Dip & Spatial Re-Exploration (`upd 201–300`, `1.27M → 1.90M` steps):**
   - `h_tile` expanded from `2.67` (`upd 200`) to `3.08` (`upd 300`) while `bc_kl` diverged to `0.767` (`bc_kl_coef = 0.007`). At `upd 300`, `det_eval` hit `0.750 / 0.750` (`det_min=0.75 > 0.625`), triggering the **second `anchor_refresh`** (`bc_kl` dropped `0.767 → 0.300` at `upd 301`).
6. **Stage 5 — Anchor Release & Breakout Surge (`upd 301–434`, `1.90M → 2.74M` steps):**
   - At `upd 350`, `bc_kl_coef` hit `0.000` and `det_eval` peaked at `1.000 / 0.875`, saving **`best_det.pt`** (`1382.0 det / 1420.9 det_mir` Elo).
   - Once freed from the BC anchor, the policy surged over `upd 350–434`: `h_tile` peaked at `3.315` (`upd 381`) then re-sharpened (`conv_std: 1.91 → 2.82`, `H_tile: 2.99 → 2.79` at `upd 420`), pushing `wr100_search_d0 = 0.880` (`upd 400`), `win_rate_100 = 0.880` (`upd 405`), `wr100_scripted = 0.730` (`upd 415`), `wr100_self_snapshot = 0.880` (`upd 434`), and **24-game Elo `1400.8 det / 1420.9 sto`** at `upd 420`.
7. **Stage 6 — Late Decay, Over-Aggressive Drift & Symmetry Erosion (`upd 435–500`, `2.74M → 3.16M` steps):**
   - Without BC anchoring (`bc_kl_coef = 0.0`) and with `lr` decaying `1.26e-4 → 1.0e-4`, two things decayed simultaneously:
     - `MightyMiner` (`0.919`), `AB0` (`p_ab0_legal: 0.507 → 0.664`, `near_pct: 67.5% → 56.4%`), and bridge `Cannon` (`20.9% → 37.2%` bridge) crowded out `HogRider` (`0.135 → 0.082`) and `Earthquake` (`0.147 → 0.116`).
     - `mir_kl` nearly doubled (`0.060 @ upd 400 → 0.150 @ upd 450 → 0.120 @ upd 500`) as `MightyMiner` `left_mass` drifted to `0.639`, pulling 24-game Elo down **-115.4 det / -90.0 sto** (`1285.4 det / 1330.9 sto` at `upd 500`).

### 3.3 Full-Match Deterministic Replay Forensics ([`runs/replays/`](../runs/replays/))

| Replay (`decision_ticks=10, fast_chain=1`) | Matchup | Outcome (`Time`) | Plays / `AB0` | Mean Elix (`@10%`) | `Left%` | Card Breakdown (`HogRider`, `EQ`, `MM`, `FC`, `Can`, `Log`) | `v_obs` (`start → end`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| [`kaggle_v7_upd500_vs_scripted_win`](../runs/replays/kaggle_v7_upd500_vs_scripted_win.analysis.json) | `v7_u500` vs `xbow_30` (seed `10001`) | **1–0 W** (`184.1s`) | `36` / `2` | `3.10` (`0.0%`) | `47.2%` | `MM 7, FC 7, ES 7, Sk 6, Can 6, Log 2,` **`Hog 1`**, `EQ 0` | `+0.317 → +0.761` |
| [`kaggle_v7_upd500_vs_scripted_loss`](../runs/replays/kaggle_v7_upd500_vs_scripted_loss.analysis.json) | `v7_u500` vs `hog_26_musk` (seed `10000`) | **0–1 L** (`184.1s`) | `34` / **`10`** | `2.79` (`0.0%`) | `26.5%` | `ES 7, MM 7, FC 7, Sk 6, Can 6, Log 1,` **`Hog 0`**, `EQ 0` | `+0.246 → -0.646` |
| [`kaggle_v7_best_det_vs_scripted`](../runs/replays/kaggle_v7_best_det_vs_scripted.analysis.json) | `v7_u350` vs `hog_26_musk` (**same `10000`**) | **3–0 W** (`137.1s`) | `21` / **`2`** | **`3.40`** (`0.0%`) | `33.3%` | `ES 5, MM 4, FC 4, Sk 3, Can 3,` **`Hog 2`**, `Log 0, EQ 0` | `+0.186 → +0.949` |
| [`kaggle_v7_upd500_vs_teacher`](../runs/replays/kaggle_v7_upd500_vs_teacher.analysis.json) | `v7_u500` vs `Teacher_d0` (`hog_26_musk`) | **0–1 L** (`274.9s`) | `63` / **`15`** | `3.20` (`0.0%`) | `12.7%` | `ES 12, MM 11, FC 11, Sk 11, Can 9,` **`Hog 3, Log 3, EQ 3`** | `+0.246 → -0.435` |

The side-by-side comparison on seed `10000` vs `ScriptedBot` (`hog_26_musk`) is smoking-gun evidence: **`v7_best_det` (`upd 350`) held `3.40` mean elixir, deployed `2` HogRiders, spent only `2` elixir on `AB0`, and 3-crowned in `137.1 s`**, whereas **`v7_upd500` played `0` HogRiders, burned `10` elixir on `AB0` lane switches, stayed at `2.79` elixir, and lost `0–1`!**

---

## 4. Detailed Root-Cause Diagnosis & Weight Drift

### Cause 1 — `MightyMiner` Greedy Crowding & `HogRider`/`Earthquake` Erosion (`0.238 → 0.082`)
- **Mechanism:** Although `ent_slot_weight=0.50` + `slot_uniform_kl_coef=0.005` ([`configs/phase1_smoke.yaml:110-112`](../configs/phase1_smoke.yaml#L110-L112)) prevented `HogRider` from collapsing to `0.008` as in `v6`, `slot_uniform_kl_coef=0.005` only penalizes `-log(p_s)/K` weakly once `MightyMiner` (`+4.64`) and `Firecracker` (`+1.19`) dominate `slot_head` (`24.0%` drift). Under deterministic argmax, whenever `MightyMiner` (`0.919`) or `Firecracker` (`0.486`) is in hand, `HogRider` (`-0.66`, `0.082`) and `Earthquake` (`-1.80`, `0.116`) lose the slot argmax — causing `Earthquake` to drop to `0–7` plays in 300-step live rollouts and causing `F_hog_eq_offense` to stay at `1/4`.
- **Teacher `Earthquake` bug (`SpellFacts`):** Inspecting [`teachers/search_teacher.py`](../teachers/search_teacher.py) and running `SearchTeacher` on `crforge` reveals that `Earthquake` (`id=382`) parses as **`SpellFacts(radius=3500, damage=0, tower_damage=0, ...)`** because `Earthquake` deals multi-tick area damage rather than instant `InstantDamage`. Thus `SearchTeacher(d=0)` **never finishes a low tower with `Earthquake`** (`eq_spell_finish_low_tower` fails for `Teacher_d0` itself!), starving `bc_init` of `Earthquake` finishing examples.

### Cause 2 — Stage 6 Over-Aggressive Drift (`AB0 = 0.664`, `Cannon = 37.2%` Bridge, `bc_kl = 0`)
- **Unanchored drift after `upd 350`:** In `v7`, `bc_kl_anneal_updates = 350` decayed `bc_kl_coef` to `0.0` at `upd 350`, **so `anchor_refresh` never acted after `upd 300`** (`ppo_learner.py:1289-1309`). After `upd 420`, without any behavioral regularizer against a strong refreshed anchor, `p_ab0_legal` drifted from `0.471` (`upd 350`) → `0.507` (`upd 420`) → **`0.664` (`upd 500`)** (`43.6%` of `AB0` fires had no nearby enemy or tower!), `Cannon` drifted forward to `mean_row = 11.95` (`37.2%` at bridge), and `threat_y` fell (`0.631 → 0.574`) below `threat_n` (`0.658`).
- **Why `best_det.pt` missed `upd 420`:** [`configs/phase1_smoke.yaml:135-136`](../configs/phase1_smoke.yaml#L135-L136) used `det_eval_episodes = 8` (`16` games total) every `50` updates. `upd 350` scored `1.00 / 0.875` (`det_min=0.875`), which locked `_best_det_key` permanently even though **`upd 420` scored higher on 24-game evaluation (`1400.8 / 1420.9` vs `1382.0 / 1271.1` Elo)** and won `54.2%` H2H against `upd 350` (and `upd 420` was not even on a `det_eval` multiple of 50!).

### Cause 3 — One-Sided `mirror_kl` Under-Weighting & Late-Stage Symmetry Drift
- In [`training/ppo_learner.py:1957-2007`](../training/ppo_learner.py#L1957-L2007), `mir_kl_t = kl_mir_t + 0.5 * kl_mir_s + 0.25 * kl_mir_tl` computes **one-sided** `KL(stopgrad(mir) || cur)` with `0.25` weight on `tile` (`0.05 * 0.25 = 0.0125` effective tile symmetry weight). That was strong enough to fix the `76.7%` left-lane lock (`36.8%–45.3%` left), **but too weak** to push `mir_tv_tile` below `0.10` (`0.215` at `upd 420`, bouncing back to `0.262` at `upd 500` as `mir_kl` doubled from `0.060` to `0.150` in Stage 6).

### Cause 4 — High Spatial Entropy (`H_tile = 2.66–3.31`) on Spells & Cycle Cards
- `ent_tile_weight = 0.005` (`ent_coef: 0.008 → 0.002`) inflated `H_tile` across `576` tiles (max entropy `ln(576)=6.36` vs `ln(4)=1.39` for slots), peaking at `3.315` (`upd 381`). Per-card `tile_H` in `v7_upd500` shows high dispersion on `Earthquake` (`3.03`), `BarbLog` (`2.97`), `ElectroSpirit` (`2.44`), `Skeletons` (`2.40`), and `Firecracker` (`2.37`), while `HogRider` (`1.11`), `MightyMiner` (`1.10`), and `Cannon` (`1.49`) stayed sharper.

### Cause 5 — Compute Bottleneck (`138.6` eff steps/s, `6.33 h`)
- Single-T4 `192`-step rollouts with `mirror_kl_coef=0.05` (running `12` extra `forward_sequence` passes per update) and `self_snapshot` (`25%` of envs after `upd 100`) dropped effective throughput from `174/s` (`Stage 1–2`) to `125–136/s` (`Stage 3–5`). Scaling directly to [`configs/phase1_default.yaml`](../configs/phase1_default.yaml) (`2.42M` params, `64 × 256 × 1000 = 16.4M` steps) at this ratio would exceed Kaggle's interactive/batch session wall-clock limit unless `mirror_kl` overhead is reduced (e.g., applying `mirror_kl` on `1` of `3` PPO epochs or `50%` of minibatches).

### Module Parameter Drift & Adam Diagnostics (`bc_init → best_det (u350) → upd420 → upd500`)

| Module Group | Params | `bc_init` Norm | Drift `bc→350` (`%`) | Drift `bc→420` (`%`) | Drift `bc→500` (`%`) | Drift `420→500` (`%`) | Adam `grad_rms` (`u500`) | Audit Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `encoders` | `92,036` | `27.604` | `12.37%` | `12.81%` | `13.23%` | `3.53%` | `0.001774` | Healthy DeepSets + card embeddings |
| `spatial_stem` | `25,824` | `8.832` | `21.44%` | `22.73%` | `23.92%` | `6.62%` | `0.008833` | Highest spatial adaptation |
| `res_blocks` | `153,216` | `25.448` | `23.01%` | `24.20%` | `25.18%` | `6.45%` | `0.001400` | Steady trunk evolution |
| `gru` | `197,376` | `28.938` | `21.20%` | `22.16%` | `22.76%` | `5.01%` | `0.000226` | Clean temporal memory |
| `head_type` | `13,828` | `14.386` | `8.92%` | `9.14%` | `9.54%` | `2.19%` | `0.001081` | Clean elixir gating; `AB0` drifted late |
| `head_slot` | `32,017` | `13.751` | `21.69%` | `22.56%` | **`24.00%`** | **`5.33%`** | `0.002963` | **Crowded by `MM` (`0.92`) vs `Hog` (`0.08`)** |
| `head_tile_conv` | `12,025` | `10.666` | `15.17%` | `15.65%` | `16.46%` | `4.30%` | `0.003665` | Active spatial decoder (`v5`: `5.1%`) |
| `head_tile_prior` | `1,852` | `6.257` | `10.18%` | `10.67%` | `11.28%` | `2.00%` | `0.000491` | Stable symmetric tile prior |
| `critic_v_full` | `40,401` | `20.739` | `16.29%` | `16.76%` | `16.92%` | `2.59%` | `0.000985` | Well-calibrated (`EV ≈ 0.87–0.91`) |
| `critic_v_obs` | `33,409` | `16.354` | **`24.99%`** | `25.52%` | **`26.25%`** | `4.47%` | `0.001359` | **Fixed vs `v6`** (`vo_loss` halved) |

---

## 5. Actionable Improvement Plan (`v8` / Full-Scale Blueprint)

### Priority 0 — Fix Code & Teacher Bugs Before Next Training Run

1. **Fix `Earthquake` `SpellFacts` Damage in [`teachers/search_teacher.py`](../teachers/search_teacher.py):**
   - `Earthquake` currently parses as `damage=0, tower_damage=0`, causing `SearchTeacher(d=0)` to fail `eq_spell_finish_low_tower` and omit finishing-EQ plays from BC warm-start. Add an explicit fallback/area-effect damage lookup (`crforge` `AreaEffectObjects` / `spells_other` duration × tick damage, or known table values for `Earthquake` / `Poison`) so `SearchTeacher` uses `Earthquake` to finish low towers and hit buildings+towers.
2. **Fix `det_eval` Selection Noise & Late-Stage Anchor Floor:**
   - Increase `det_eval_episodes: 8 → 16` (or `12` every `25` updates) and track `det_mean_wr` / `det_min_wr` across `ScriptedBot` + `SearchTeacher(d=0)` so single-update variance (`upd 350`) doesn't block saving a genuinely stronger `upd 420` peak (`1400.8/1420.9` Elo).
   - Keep a **small refreshed-anchor floor** (`bc_kl_coef_end: 0.0 → 0.01`, `anchor_refresh_interval: 50`, `anchor_refresh_min_wr: 0.60`, refreshing to `0.5 * anchor + 0.5 * model` only when `det_eval` improves). Unlike `v6`'s frozen `upd 0` anchor, a **refreshed `0.01` anchor** prevents Stage 6 forgetting/drift (`upd 420 → 500`) without pulling backward!

### Priority 1 — Fix Card Monopolization, Symmetry `mir_tv`, Spatial Crispness, & Throughput

1. **Re-Balance Card Slot Selection (`MightyMiner 0.92` vs `HogRider 0.08` / `EQ 0.12`):**
   - Raise `slot_uniform_kl_coef: 0.005 → 0.015` (or `0.020`) while keeping `ent_slot_weight=0.50`, preventing `MightyMiner` (`+4.64`) from pushing `HogRider` (`0.082`) and `Earthquake` (`0.116`) below `0.15`.
   - Slightly lower `SearchTeacher` `AB0` aggression or add a mild cost-aware check (`near_pct` dropped to `56.4%` in `upd 500`) — e.g. penalize `AB0` slightly or ensure `SearchTeacher` only fires `AB0` when `uhp < 0.55` or `nearby_enemies >= 1`, keeping `P(AB0 | legal)` near `0.40–0.50` instead of `0.664`.
2. **Strengthen Tile Symmetry (`mir_tv_tile: 0.26 → < 0.08`) Without Hurting Throughput:**
   - In [`training/ppo_learner.py:1957-2007`](../training/ppo_learner.py#L1957-L2007), change `mir_kl_t` tile weight from `0.25` to **`0.50`** (`kl_mir_t + 0.5 * kl_mir_s + 0.5 * kl_mir_tl`) and raise `mirror_kl_coef: 0.05 → 0.10`, **AND** apply `mirror_kl` only on the first PPO epoch (or every 2nd minibatch, scaled by `update_epochs` / `2×`) so `mirror_kl` compute overhead drops by **67%** (`~185/s` instead of `139/s`) while **doubling** effective tile-symmetry pressure!
3. **Cap Spatial Entropy Inflation (`H_tile: 2.91–3.31 → <= 2.3`):**
   - Reduce `ent_tile_weight: 0.005 → 0.0015` (and `entropy_coef_end: 0.002 → 0.0015`). This keeps `HogRider`/`Cannon` crisp (`tile_H ~ 1.0–1.4`) while stopping `Earthquake`/`BarbLog`/`Firecracker` from drifting above `H_tile = 3.0`.
4. **Fix `phase1_default.yaml` Minibatching for 1x T4 GPU:**
   - Note [`configs/phase1_default.yaml:120`](../configs/phase1_default.yaml#L120) currently sets `num_envs: 64, steps_per_rollout: 256, num_minibatches: 16` (`4` envs/mb, `1,024` steps/mb). On 1x T4 (15 GB VRAM), `num_minibatches: 8` (`8` envs/mb, `2,048` steps/mb) gives cleaner per-tier `_masked_norm` statistics while avoiding OOM (`v7` ran `mb=4` on `32` envs cleanly).

### Summary `v7 → v8 / Full-Scale` Diff Table

| Parameter / Fix | `v7` (`phase1_smoke`) | Proposed `v8` / `phase1_default` | Target Metric / Fix |
| :--- | :---: | :---: | :--- |
| `SearchTeacher` `Earthquake` | `tower_damage=0` (`SpellFacts`) | Add AoE tick/total tower dmg for `EQ` | Fixes `eq_spell_finish_low_tower` (`23 → 25+/28`) |
| `bc_kl_coef_end` & `anchor_refresh` | `0.0` (`350` upd), `refresh=100` | **`0.01`** (`350` upd), **`refresh=50`** (`min_wr=0.60`) | Stops Stage 6 drift (`upd 420 → 500`) cleanly |
| `det_eval_episodes` / `interval` | `8` eps / `50` upd | **`12` eps / `25` upd** | Captures true peaks like `upd 420` |
| `slot_uniform_kl_coef` | `0.005` | **`0.015`** | Keeps `HogRider >= 0.15` & `EQ >= 0.15` vs `MM` |
| `ent_tile_weight` | `0.005` | **`0.0015`** | Caps `H_tile <= 2.3` (`<= 2.4` gate) |
| `mirror_kl` (`coef`, `tile_w`, cadence) | `0.05`, `0.25`, all epochs | **`0.10`**, **`0.50`**, **epoch 0 only** (3× faster) | Cuts `mir_tv_tile < 0.08` & boosts speed `139 → ~185/s` |
| Model Scale | `642k` (`channels=48, gru=128`) | **`2.42M` (`phase1_default`, `1000` upd)** after 200-upd smoke check | Unlocks full tactical ceiling & `>= 25/28` drills |

---

## 6. Continue Training vs. Start a New Round Decision

### Quantitative Option Comparison

| Option | Starting Weights | Expected Outcome | Critical Assessment / Verdict |
| :--- | :--- | :--- | :--- |
| **A1. Continue from `v7_upd500`** | `latest.pt` (`642k`, `upd 500`, `1285.4` det Elo) | **Poor** | Already regressed `-115.4` det Elo from `upd 420`, `lr` annealed to `1e-4`, `HogRider` down to `0.082`, `Cannon` creeping to bridge (`37.2%`), `AB0` over-firing (`0.664`). Worse than `upd 420` and `upd 350` in H2H mirrors (`37.5%`). **Do NOT resume `upd 500`.** |
| **A2. Continue from `v7_upd420` (or `v7_best_det`)** | `upd 420` (`642k`, **`1400.8` det / `1420.9` sto Elo**) | **Moderate (`~1420–1450` Elo)** | `upd 420` is a legitimately strong `642k` checkpoint (`91.7%` vs `Teacher_d0`, `75%` sto vs `ScriptedBot`, `54.2%` H2H over `best_det`), usable if you just want a quick 200-update `642k` polish with `slot_uniform_kl=0.015`, `mir_kl=0.10`, and `lr=1.5e-4` — **but** it still caps out at the compact `642k` smoke capacity and lacks `EQ` tower-finishing priors from `bc_init`. |
| **B. Start New `v8` Run From Scratch** | Fresh `bc_init` (fixed `EQ` Teacher + `v8` PPO fixes) | **High (`>= 75%` Scripted, `< 5%` gap, `>= 25/28` drills)** | **Recommended.** Cleanly fixes `Earthquake` `SpellFacts` in `bc_init`, stabilizes Stage 6 via refreshed `0.01` anchor + `slot_uniform_kl=0.015`, cuts `mir_tv_tile < 0.08` & `H_tile <= 2.3`, and runs **~30% faster** (`epoch 0` `mirror_kl`), allowing promotion to **`configs/phase1_default.yaml` (`2.42M` params)**! |

### Final Decision: **START A NEW ROUND FROM SCRATCH (Do NOT Continue `v7_upd500`)**

1. **Do NOT continue from `v7_upd500`:** `v7_upd500` suffered a clear **-115.4 det Elo** Stage 6 regression (`1400.8 → 1285.4`), lost `37.5%` H2H to `upd 350`, over-fired `AB0` (`0.664`, `43.6%` non-near), crept `Cannon` to the bridge (`37.2%`), and eroded `HogRider` to `0.082`. *(If you need an immediate interim evaluation artifact right now, use **`v7_upd420`** [`checkpoint_step_002655312`] or **`v7_best_det`** [`upd 350`] — never `upd 500`.)*
2. **Recommended path — Start a fresh `v8` round with the Priority 0 + Priority 1 fixes:**
   - Apply the `Earthquake` `SpellFacts` fix in [`teachers/search_teacher.py`](../teachers/search_teacher.py), `slot_uniform_kl_coef=0.015`, `ent_tile_weight=0.0015`, `bc_kl_coef_end=0.01` + `anchor_refresh_interval=50`, `det_eval_episodes=12` every `25` updates, and epoch-0 `mirror_kl` (`coef=0.10`, `tile_w=0.50`).
   - Run a fast **250–300 update `v8` smoke verification** (`~2.5 h` on 1x T4 with epoch-0 `mirror_kl`) to confirm all exit gates pass (`>= 70%` `det` & `sto` vs `ScriptedBot`, `< 5%` gap, `mir_tv_tile < 0.08`, `H_tile <= 2.4`, `>= 25/28` micro-tests), then immediately launch the full **`configs/phase1_default.yaml` (`2.42M` params)** run.
