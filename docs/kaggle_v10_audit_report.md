# RoyaleEngine Kaggle `phase1_smoke_v10` Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-08  
**Audited Run:** `phase1_smoke_v10` (git commit `700e3f9`, executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json) on **2x Nvidia Tesla T4 DDP**, 4 vCPUs; synced to Hugging Face `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v10`, completed `2026-12-08T14:35:25Z`)  
**Comparison Baselines:** [`phase1_smoke_v9`](kaggle_v9_audit_report.md) (`642k` params, commit `e7442e9`, `v9_best_det` @ `upd 400`, `v9_upd480`, `v9_upd500`), [`phase1_smoke_v8`](kaggle_v8_audit_report.md) (`642k` params, `v8_upd500`), [`phase1_smoke_v7`](kaggle_v7_audit_report.md) (`642k` params, `v7_upd420`), `SearchTeacher(depth=0)`, `v10_bc_init` (`upd 0`), `v10_best_det` (`upd 275`), `v10_upd290` (`upd 290`, HF `001828589`), `v10_latest` (`upd 300`)  
**Model Preset:** Compact `DilatedResNetGRU` (`642,136` total parameters = `601,984` trainable + `40,152` `card_stats` buffer, `103` tensors, `encoder_version: v3.0`; **2x T4 DDP**, `16` envs / `2` threads per rank = `32` total envs, `steps_per_rollout=192`, `num_minibatches=2` per rank, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `300 / 300` updates · `1,891,640` env steps · `11,509.44 s` (`3.20 h` PPO + `~1,340 s` BC warm-start) · **`164.4` effective decisions/s** (`138.3–228.8/s`, mean `178.8/s`) · `4,995` episodes (`3,511W / 1,484L / 0D / 0T / 0 faults`, **`70.3%`** overall training WR)

---

## Executive Summary

**Telemetry & Artifact Status:** `phase1_smoke_v10` completed all `300` PPO updates cleanly on 2x T4 DDP with `0` faults, `0` draws, and `0` truncations across `4,995` training episodes (`70.29%` training WR across `300` updates vs `v9`'s `70.7%` across `500` updates). All artifacts match byte-for-byte between Kaggle output and Hugging Face (`misterissac/royaleengine-ckpts/royaleengine/smoke_v10`, `metrics.jsonl` SHA-256 `d384bc560c16b0f6` verified): `manifest.json`, `metrics.jsonl` (`300` rows), `bc_init.pt` (`upd 0`), `best_det.pt` (`upd 275`, `1,734,101` steps), `latest.pt` (`upd 300`, `1,891,640` steps), and intermediate HF tarballs (`upd 30`, `upd 270`, `upd 290`, `upd 300`).

**Headline Verdict:** `v10` produced the **strongest deterministic `642k` policy across `v1–v10`** in `40%` fewer updates (`300` vs `500`), **completely eliminating the `det-vs-det_mir` Elo gap (`0.0` Elo at both `upd 290` and `upd 300`)**, lifting `v10_upd290 det` to **`1518.8` Elo** (**`87.5%`** vs `ScriptedBot`, `87.5%` vs `Teacher_d0`, `91.7%` vs `Teacher_d1`), lifting `v10_latest det_mir` to a **`12–0` (`100.0%`, `+1.83` crown diff) sweep** vs `SearchTeacher(d=1)`, crushing `v9` in H2H mirrors (`66.7%–79.2%` vs `v9_upd480`, `58.3%–70.8%` vs `v9_upd500`, `70.8%` vs `v8_upd500`), restoring `Cannon` (`11 → 37–54/300`) and `HogRider` (`9–33 → 34–40/300`), and raising micro-tests from `20/28` (`v9`) to **`22/28`** (`4/4` `A_anti_eq_cannon`, restoring `cannon_pull_hog_center` and `hog_bridge_punish_open_lane`). However, **three specific RL/regularization bottlenecks remain before full-scale `2.42M` promotion**:
1. **State-Insensitive Spell Compression & `MightyMiner` Dominance (`EQ: 7 → 2 → 0`, `BarbLog: 28 → 11 → 4`, `22/28` Drills):** Raising `slot_logit_l2_coef = 0.006` + `slot_uniform_kl_coef = 0.030` + `frozen_bc_kl_coef = 0.015` compressed the slot logit spread from `v9`'s `4.22` down to **`2.54`** (`+1.92` to `-0.62`) and raised conditional `P(EQ)` from `0.129` (`v9`) to **`0.339`**. However, `Earthquake` (`-0.62`, lowest ranked) and `BarbLog` (`-0.44`) still lost `argmax` tie-breaks to `MightyMiner` (`+1.92`, `P = 0.745`), `Skeletons` (`+0.29`), and `ElectroSpirit` (`+0.25`) in live `det` play: `EQ` decayed across late training (`51` `bc_init` → `7` `u275` → `2` `u290` → `0/300` `u300`, appearing `1` time each in full-match `s10000`/`s10001` replays) and `BarbLog` slid to `4/300`, keeping `eq_hit_cannon_and_tower`, `eq_spell_finish_low_tower`, `barb_barrel_vs_goblin_barrel`, and `evo_cannon_barrage_defense` failing.
2. **Uniform 576-Tile `logit_mse` Still Leaves `mir_tv_tile = 0.168–0.217`:** Fixing `mirror_kl_mb_stride = 1` + `0.12/0.50` `logit_mse` halved `mir_kl` (`0.092 → 0.041`), cut `mir_tv_tile` from `v9`'s `0.261–0.282` down to **`0.168–0.217`**, and brought `det` Elo into exact parity with `det_mir` (`0.0` Elo gap). Yet `mir_tv_tile` remained above the `< 0.08–0.10` gate because `_masked_centered_logit_mse` ([`training/ppo_learner.py:404-419`](../training/ppo_learner.py#L404-L419)) weights ~300 zero-probability background tiles equally with peak tactical tiles, `mir_dist` is detached ([`line 2160`](../training/ppo_learner.py#L2160)), and `bc_init` starts unregularized at `mir_tv_tile = 0.323`.
3. **`Det-vs-Sto` Elo Gap (`+101` to `+155` Elo) & Critic `EV` Dip (`0.88 → 0.77`):** Heavy card-blind slot regularization (`slot_uniform_kl=0.030 + slot_logit_l2=0.006`) combined with the shorter `300`-update schedule kept `h_slot_multi = 0.857` (vs `v9`'s `0.742`) and `h_tile = 2.089` (vs `1.759`), inflating stochastic `AB0` rate (`8.0–8.6/g` vs `6.5/g`) and widening `det-vs-sto` gaps (`+20.8 pp` vs `Scripted` at `u290`, `+16.7 pp` vs `Teacher_d0` at `u300`, though `u300` Scripted gap itself passed at `+4.2 pp`). Simultaneously, `beta_hp = 0.40` raised step-shaping return variance and dipped critic `EV` from `v9`'s `0.87–0.88` to `0.772` (`0.783` Stage 6 mean).

### `v10` Exit-Gate Scorecard

| Exit Gate (`v10` Smoke) | Target | `v10_best_det` (`upd 275`) (`det` / `sto` / `det_mir`) | `v10_upd290` (`upd 290`) (`det` / `sto` / `det_mir`) | `v10_latest` (`upd 300`) (`det` / `sto` / `det_mir`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | **`95.8%`** / `91.7%` / **`100%`** | **`100%`** / `91.7%` / **`100%`** | **`100% / 100% / 100%`** | **PASS** (`u300` all; `u275/u290` `det` & `mir`) |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | **`70.8%`** / `66.7%` / **`70.8%`** | **`87.5%`** / `66.7%` / **`79.2%`** | **`75.0% / 70.8% / 75.0%`** | **PASS** (`u300` all modes; `u290 det` **`87.5%`**) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | **`95.8% / 79.2% / 87.5%`** | **`87.5% / 87.5% / 95.8%`** | **`91.7% / 75.0% / 91.7%`** | **PASS** (`100%` pass across all ckpts/modes) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | **`+4.1 pp`** vs `S` / `+16.6 pp` vs `T` | `+20.8 pp` vs `S` / **`0.0 pp`** vs `T` | **`+4.2 pp`** vs `S` / `+16.7 pp` vs `T` | **PARTIAL** (`u300` `S` & `u290` `T` pass; `sto` lags `-101` to `-155` Elo) |
| **`det_mir >= det`** | `>= det` | `-21.4` Elo (`1420.9` vs `1442.3`) | **`0.0` Elo parity** (**`1518.8` vs `1518.8`**) | **`0.0` Elo parity** (**`1465.4` vs `1465.4`**) | **PASS** (full Elo parity at `u290` & `u300`) |
| **High-Elixir Freeze (`@10` elix det)** | `< 1.0%` | **`0.00%`** | **`0.00%–0.02%`** | **`0.00%`** | **PASS** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `21 / 28` / `20 / 28` / `21 / 28` | `22 / 28` / `22 / 28` / `22 / 28` | `22 / 28` / `21 / 28` / `21 / 28` | **PARTIAL** (`+2` over `v9`; `bc_init` `24/28 det`, `25/28 det_mir`) |
| **Card Balance (`Hog`, `EQ`, `BarbLog`)** | `Hog .15–.45`, `EQ >= .15`, `Log >= .10` | `Hog .210 (36)`, `EQ .351 (7)`, `Log .267 (11)` | `Hog .191 (34)`, `EQ .358 (2)`, `Log .288 (11)` | `Hog .099 (40)`, `EQ .339 (0)`, `Log .242 (4)` | **PARTIAL** (probe `P` passes at `u275/u290`, live `EQ`/`Log` fade by `u300`) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.08–0.10` / `<= 2.4` | `0.171` / **`1.613`** | `0.168` / **`1.798`** | `0.217` / **`1.753`** (`2.089` log) | **PARTIAL** (`H_tile` **PASS**, `mir_tv_tl` improved `0.282 → 0.168` but `> 0.10`) |

---

## 1. Run Configuration & `v9 → v10` Evolution

### 1.1 `v9 → v10` Architectural, Symmetry, & Regularization Changes

From [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`kaggle_phase1_smoke_v10.yaml`](/tmp/kaggle_v10_out/kaggle_phase1_smoke_v10.yaml), and commit `700e3f9`:

| Component | `v9` (`e7442e9`) | `v10` (`700e3f9`) | Measured Impact in `v10` |
| :--- | :--- | :--- | :--- |
| **`mirror_kl` Cadence & Weight** | `logit_mse`, `coef=0.08`, `tile_w=0.25`, `epochs=0`, **`mb_stride=2`** | **`mb_stride=1`**, **`coef=0.12`**, **`tile_w=0.50`** (`epochs=0`) | Fixed `mb_idx=1` symmetry skip on 2-minibatch DDP: `mir_kl` fell `0.092 → 0.041`, `mir_tv_tile` fell `0.282 → 0.168`, **`det` vs `det_mir` Elo gap hit `0.0`** (`H_tile` stayed `1.61–1.80`) |
| **BC KL Anchor & Refresh** | `bc_kl` `0.05 → 0.015` (`350` upd); `refresh` `0.50/0.50` @ `50` (`93.75%` erased) | `bc_kl` `0.035 → 0.010` (`250` upd); **`frozen_bc_kl_coef=0.015`**; `refresh` **`ema=0.85 @ 100`** | Retained **`72.25%`** `bc_init` in `anchor_model` (`2` refreshes @ `100, 200`) + `100%` permanent floor (`fbcKL=0.747`); lifted micro-tests `20/28 → 22/28` and restored `Cannon` (`11 → 43–54`) |
| **Slot Regularization & PG Weight** | `slot_uniform_kl=0.025`, `slot_logit_l2=0.002`, `pg_slot_weight=1.2` | **`slot_uniform_kl=0.030`**, **`slot_logit_l2=0.006`**, **`pg_slot_weight=1.0`** | Cut centered slot spread `4.22 → 2.54`, raised `P(EQ)` `0.129 → 0.339`, kept `EQ` alive (`7` plays @ `u275`), **but** raised `h_slot_multi` (`0.742 → 0.857`) & `sto` variance |
| **Reward Shaping & Horizon** | `beta_hp=0.30`, `total_updates=500` | **`beta_hp=0.40`**, **`total_updates=300`** | Faster convergence (`1518.8` Elo in `300` upd vs `500`), **but** higher return variance dipped critic `EV` (`0.88 → 0.77`) & left `EQ`/`BarbLog` slipping at `u300` |

### 1.2 BC Warm-Start (`Stage 0`)

From `bc_init.pt` metadata and [`notebookf4964cd2cc.log`](/tmp/kaggle_v10_out/notebookf4964cd2cc.log):
- **Dataset:** `150` raw episodes/rank × `2` ranks = `300` raw episodes (`600` post-mirror, `341.6 s` collection; `play=11.7%`, `forced=0.22%`) with `75%` `SearchTeacher(d=0)` / `25%` `SearchTeacher(d=1)` against `random 0.30 / scripted 0.45 / search_d0 0.25`.
- **Teacher & Final BC Metrics (`12` epochs, `~999 s`):** `bc_teacher_wr = 0.700`, `bc_final_loss = 0.5999` (`bc_type_nll = 0.0298`, `bc_slot_nll = 0.2189`, `bc_tile_nll = 0.2296`, `vf = 0.105`, `vo = 0.204`).
- **Immediate `v10_bc_init` Gauntlet Baseline:** `1257.1` `det` / `1285.4` `sto` / `1230.1` `det_mir` Elo (`100%/41.7%/75.0%` `det`, `100%/54.2%/70.8%` `sto`, `100%/45.8%/62.5%` `det_mir`), **`24/28` `det` / `23/28` `sto` / `25/28` `det_mir`** micro-tests (`4/4` `A_anti_eq_cannon`, `4/4` `F_hog_eq_offense`, `3/3` `D_evo_king_discipline`), `51/300` live `Earthquake` plays, `39/300` `Cannon` plays, and `H_tile = 0.967` (`mir_tv_tile = 0.323` before PPO symmetry regularization).

---

## 2. Comprehensive Quantitative Scorecard

### 2.1 Training-Curve Milestones & 6-Stage Summary (`metrics.jsonl`, `300` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `det(S / T)` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `fbc_kl` | `mir_kl` | `EV` | `v_loss` / `vo_loss` | `lr` | `sps` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `6,295` | `0.500` | `1.00` | `0.00` | `0.00` | `—` | `—` | `0.156` | `0.034` | `0.445` | `1.219` | `0.025 (0.035)` | `0.025` | `0.636` | `0.913` | `0.0063 / 0.1003` | `3.0e-04` | `214.3` |
| **`10`** | `63,004` | `0.690` | `1.00` | `0.52` | `0.74` | `—` | `—` | `0.187` | `0.047` | `0.637` | `1.477` | `0.211 (0.034)` | `0.211` | `0.202` | `0.813` | `0.0177 / 0.0831` | `2.9e-04` | `215.1` |
| **`25`** | `157,781` | `0.680` | `1.00` | `0.60` | `0.73` | `—` | `0.56 / 0.88` | `0.162` | `0.065` | `0.808` | `1.735` | `0.442 (0.033)` | `0.442` | `0.126` | `0.903` | `0.0089 / 0.0779` | `2.8e-04` | `220.2` |
| **`50`** | `316,010` | `0.610` | `0.99` | `0.42` | `0.67` | `—` | `0.62 / 0.81` | `0.183` | `0.084` | `0.885` | `1.927` | `0.538 (0.030)` | `0.538` | `0.088` | `0.788` | `0.0214 / 0.0867` | `2.7e-04` | `215.3` |
| **`75`** | `473,726` | `0.600` | `0.97` | `0.53` | `0.69` | `—` | `0.69 / 0.88` | `0.182` | `0.085` | `0.817` | `1.895` | `0.535 (0.028)` | `0.535` | `0.068` | `0.880` | `0.0121 / 0.0940` | `2.5e-04` | `216.6` |
| **`100`** | `631,409` | `0.680` | `0.95` | `0.51` | `0.74` | `0.00` | `0.62 / 0.62` | `0.178` | `0.097` | `0.859` | `1.884` | `0.510 (0.025)` | `0.510` | `0.064` | `0.711` | `0.0120 / 0.0458` | `2.3e-04` | `197.4` |
| **`125`** | `789,077` | `0.690` | `0.98` | `0.62` | `0.67` | `0.80` | `0.62 / 0.94` | `0.200` | `0.096` | `0.824` | `1.625` | `0.481 (0.023)` | `0.568` | `0.077` | `0.534` | `0.0208 / 0.0416` | `2.2e-04` | `163.5` |
| **`150`** | `946,589` | `0.690` | `1.00` | `0.50` | `0.75` | `0.71` | `0.75 / 0.81` | `0.185` | `0.097` | `0.846` | `1.918` | `0.488 (0.020)` | `0.567` | `0.061` | `0.671` | `0.0170 / 0.0401` | `2.0e-04` | `164.9` |
| **`175`** | `1,104,022` | `0.640` | `0.98` | `0.52` | `0.71` | `0.78` | `0.88 / 0.75` | `0.191` | `0.100` | `0.834` | `1.743` | `0.560 (0.018)` | `0.630` | `0.081` | `0.716` | `0.0193 / 0.0558` | `1.8e-04` | `168.7` |
| **`200`** | `1,261,621` | `0.730` | `0.97` | `0.60` | `0.69` | `0.81` | `0.75 / 0.62` | `0.171` | `0.094` | `0.868` | `1.917` | `0.473 (0.015)` | `0.534` | `0.053` | `0.678` | `0.0103 / 0.0368` | `1.7e-04` | `143.4` |
| **`225`** | `1,419,103` | `0.720` | `0.97` | `0.56` | `0.80` | `0.84` | `0.69 / 0.88` | `0.184` | `0.102` | `0.887` | `2.006` | `0.558 (0.013)` | `0.712` | `0.062` | `0.599` | `0.0240 / 0.0605` | `1.5e-04` | `162.8` |
| **`250`** | `1,576,445` | `0.720` | `0.96` | `0.54` | `0.76` | `0.69` | `0.56 / 0.69` | `0.206` | `0.115` | `0.830` | `1.771` | `0.546 (0.010)` | `0.708` | `0.079` | `0.642` | `0.0169 / 0.0497` | `1.3e-04` | `160.2` |
| **`263`** | `1,658,449` | `0.780` | `0.95` | **`0.72`** | `0.75` | `0.79` | `—` | `0.201` | `0.119` | `0.815` | `1.878` | `0.566 (0.010)` | `0.719` | `0.065` | `0.745` | `0.0141 / 0.0456` | `1.2e-04` | `140.7` |
| **`275`** | `1,734,101` | `0.700` | `0.96` | `0.58` | `0.77` | `0.75` | **`0.88 / 0.81`** | `0.191` | `0.122` | `0.854` | `1.950` | `0.543 (0.010)` | `0.698` | `0.051` | `0.824` | `0.0109 / 0.0564` | `1.2e-04` | `158.2` |
| **`290`** | `1,828,589` | `0.830` | `0.95` | `0.65` | `0.80` | `0.74` | `—` | `0.195` | `0.116` | `0.868` | `2.123` | `0.612 (0.010)` | `0.751` | `0.047` | `0.776` | `0.0102 / 0.0411` | `1.1e-04` | `145.0` |
| **`291`** | `1,834,904` | **`0.840`** | `0.95` | `0.64` | `0.80` | `0.78` | `—` | `0.191` | `0.114` | `0.858` | `2.165` | `0.564 (0.010)` | `0.709` | `0.043` | `0.779` | `0.0151 / 0.0575` | `1.1e-04` | `151.8` |
| **`300`** | `1,891,640` | `0.820` | `0.96` | `0.63` | **`0.89`** | `0.81` | **`0.69 / 1.00`** | `0.169` | `0.112` | `0.857` | `2.089` | `0.605 (0.010)` | `0.747` | **`0.041`** | `0.772` | `0.0144 / 0.0462` | `1.0e-04` | `178.7` |

*(Peak `win_rate_100 = 0.840` occurred at `upd 291`; peak `wr100_scripted = 0.720` occurred at `upd 263`. Two `anchor_refresh` events (`ema=0.85 @ 100`) fired at `upd 100` [`bc_kl` `0.510 → 0.476` vs `fbc_kl` `0.568`] and `upd 200` [`bc_kl` `0.473 → 0.438` vs `fbc_kl` `0.589`].)*

| Stage (Updates) | Steps Span | Duration | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` | `fbc_kl` | `mir_kl` | `EV` | `v_loss` / `vo_loss` | Eff. `sps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stabilization (`1–50`)** | `0k → 316k` | `1,525.8 s` | `0.647` | `0.998` | `0.528` | `0.713` | `—` | `0.180` | `0.068` | `0.737` | `1.686` | `0.362` | `0.362` | `0.160` | `0.834` | `0.0145 / 0.0783` | `207.1/s` |
| **2. Pre-Curriculum Drift (`51–100`)** | `316k → 631k` | `1,581.1 s` | `0.638` | `0.970` | `0.519` | `0.702` | `—` | `0.187` | `0.088` | `0.816` | `1.912` | `0.512` | `0.512` | `0.077` | `0.842` | `0.0137 / 0.0837` | `199.5/s` |
| **3. Curriculum & PFSP Entry (`101–150`)** | `631k → 947k` | `2,056.3 s` | `0.718` | `0.975` | `0.549` | `0.756` | `0.760` | `0.189` | `0.095` | `0.843` | `1.756` | `0.470` | `0.549` | `0.073` | `0.706` | `0.0147 / 0.0480` | `153.3/s` |
| **4. Mid-Run Consolidation (`151–200`)** | `947k → 1,262k` | `2,101.7 s` | `0.712` | `0.982` | `0.548` | `0.726` | `0.773` | `0.188` | `0.100` | `0.843` | `1.859` | `0.545` | `0.617` | `0.074` | `0.770` | `0.0143 / 0.0577` | `149.9/s` |
| **5. KL Anneal Completion (`201–250`)** | `1,262k → 1,576k` | `2,097.3 s` | `0.722` | `0.969` | `0.571` | **`0.789`** | **`0.792`** | `0.184` | `0.106` | `0.848` | `2.006` | `0.510` | `0.666` | `0.063` | `0.763` | `0.0141 / 0.0552` | `150.1/s` |
| **6. Post-Anneal Floor (`251–300`)** | `1,576k → 1,892k` | `2,147.2 s` | **`0.763`** | `0.956` | **`0.638`** | `0.773` | `0.755` | `0.183` | `0.117` | `0.848` | `1.956` | `0.582` | `0.732` | **`0.056`** | `0.783` | `0.0130 / 0.0575` | `146.8/s` |

### 2.2 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Probe

Evaluated via vectorized `VectorBattle(12, 4)` across `24` games per matchup (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults, `0` draws, `0` truncations; `V_full` is CTDE-training-only and omitted during single-seat evaluation):

| Opponent | Agent | WR (`W/L/D`) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G | `V_obs` (`Actual`) | Anchored Elo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `v10_bc_init` (`det` / `sto` / `mir`) | `100% / 100% / 100%` | `+2.17 / +1.92 / +2.17` | `2.75 / 2.80 / 2.78` | `0.00%` | `29.8 / 31.9 / 28.8` | `3.8 / 4.5 / 4.2` | `+.36 / +.37 / +.36 (+1.00)` | `1257.1 / 1285.4 / 1230.1` |
| | `v10_best_det` (`u275`) (`det`/`sto`/`mir`) | `95.8% / 91.7% / 100%` | `+2.25 / +1.88 / +2.54` | `2.81 / 2.76 / 2.79` | `0.00%` | `25.6 / 30.0 / 23.3` | `3.7 / 5.8 / 3.6` | `+.32 (+.92) / +.32 (+.83) / +.33 (+1.00)` | `1442.3 / 1330.9 / 1420.9` |
| | `v10_upd290` (`u290`) (`det`/`sto`/`mir`) | **`100%`** / `91.7%` / **`100%`** | `+2.67 / +1.75 / +2.50` | `2.76 / 2.79 / 2.82` | `0.00%` | `24.0 / 31.1 / 23.2` | `3.9 / 5.8 / 3.8` | `+.44 (+1.00) / +.43 (+.83) / +.43 (+1.00)` | **`1518.8`** / `1364.2` / **`1518.8`** |
| | `v10_latest` (`u300`) (`det`/`sto`/`mir`) | **`100% / 100% / 100%`** | `+2.67 / +2.29 / +2.50` | `2.79 / 2.84 / 2.79` | `0.00%` | `23.1 / 27.0 / 23.0` | `3.6 / 5.3 / 3.3` | `+.44 / +.45 / +.46 (+1.00)` | **`1465.4`** / `1364.2` / **`1465.4`** |
| **Scripted** | `v10_bc_init` (`det` / `sto` / `mir`) | `41.7% / 54.2% / 45.8%` | `-0.04 / +0.12 / -0.04` | `2.87 / 2.92 / 2.86` | `0.12/0/0.12%` | `46.3 / 42.8 / 46.5` | `5.3 / 5.1 / 5.5` | `+.27 (-.17) / +.25 (+.08) / +.25 (-.08)` | `1257.1 / 1285.4 / 1230.1` |
| | `v10_best_det` (`u275`) (`det`/`sto`/`mir`) | **`70.8%`** / `66.7%` / **`70.8%`** | `+0.88 / +0.75 / +0.79` | `2.89 / 2.84 / 2.88` | `0.00%` | `33.0 / 39.8 / 34.4` | `6.1 / 7.8 / 6.9` | `+.30 (+.42) / +.29 (+.33) / +.29 (+.42)` | `1442.3 / 1330.9 / 1420.9` |
| | `v10_upd290` (`u290`) (`det`/`sto`/`mir`) | **`87.5%`** / `66.7%` / **`79.2%`** | **`+1.38`** / `+0.62` / **`+1.33`** | `2.86 / 2.85 / 2.89` | `0.00%` | `33.3 / 39.3 / 33.5` | `6.5 / 8.0 / 7.2` | `+.42 (+.75) / +.39 (+.33) / +.43 (+.58)` | **`1518.8`** / `1364.2` / **`1518.8`** |
| | `v10_latest` (`u300`) (`det`/`sto`/`mir`) | **`75.0% / 70.8% / 75.0%`** | **`+1.33`** / `+0.71 / +0.92` | `2.91 / 2.85 / 2.88` | `0.00%` | `31.3 / 33.3 / 31.0` | `6.5 / 8.4 / 6.7` | `+.41 (+.50) / +.41 (+.42) / +.42 (+.50)` | **`1465.4`** / `1364.2` / **`1465.4`** |
| **Teacher (d=0)** | `v10_bc_init` (`det` / `sto` / `mir`) | `75.0% / 70.8% / 62.5%` | `+0.58 / +0.58 / +0.38` | `2.91 / 2.95 / 2.83` | `0.00%` | `43.3 / 39.7 / 42.4` | `6.3 / 5.5 / 5.8` | `+.36 (+.50) / +.30 (+.42) / +.35 (+.25)` | `1257.1 / 1285.4 / 1230.1` |
| | `v10_best_det` (`u275`) (`det`/`sto`/`mir`) | **`95.8%`** / `79.2%` / **`87.5%`** | **`+1.54`** / `+0.83` / **`+1.46`** | `2.99 / 2.95 / 2.94` | `0.00%` | `35.5 / 39.6 / 31.1` | `6.1 / 6.9 / 5.2` | `+.32 (+.92) / +.30 (+.58) / +.32 (+.75)` | `1442.3 / 1330.9 / 1420.9` |
| | `v10_upd290` (`u290`) (`det`/`sto`/`mir`) | **`87.5% / 87.5% / 95.8%`** | `+1.12 / +1.21 / +1.38` | `2.95 / 2.86 / 2.90` | `0.02/0/0%` | `31.8 / 34.3 / 31.5` | `6.0 / 7.0 / 6.0` | `+.41 (+.75) / +.42 (+.75) / +.43 (+.92)` | **`1518.8`** / `1364.2` / **`1518.8`** |
| | `v10_latest` (`u300`) (`det`/`sto`/`mir`) | **`91.7%`** / `75.0%` / **`91.7%`** | **`+1.50`** / `+0.62` / **`+1.46`** | `2.99 / 2.95 / 3.03` | `0.00%` | `32.7 / 35.8 / 31.2` | `5.8 / 8.6 / 6.4` | `+.44 (+.83) / +.44 (+.50) / +.44 (+.83)` | **`1465.4`** / `1364.2` / **`1465.4`** |
| **Teacher (d=1, 12g)** | `v10_best_det` (`det` / `sto` / `mir`) | `83.3% / 83.3% /` **`91.7%`** (`11/1`) | `+1.17 / +1.00 / +1.25` | `—` | `0.00%` | `—` | `—` | `—` | `—` |
| | `v10_upd290` (`det` / `sto` / `mir`) | **`91.7%`** (`11/1`) / `75.0% / 83.3%` | **`+1.50`** / `+0.83 / +1.00` | `—` | `0.00%` | `—` | `—` | `—` | `—` |
| | `v10_latest` (`det` / `sto` / `mir`) | `83.3% / 83.3% /` **`100.0%`** (`12/0`) | `+1.17 / +0.92 /` **`+1.83`** | `—` | `0.00%` | `—` | `—` | `—` | `—` |

### 2.3 28 Deterministic Tactical Micro-Tests ([`micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `v10_bc_init` (`det` / `sto` / `mir`) | `v10_best_det` (`u275`) (`det` / `sto` / `mir`) | `v10_upd290` (`det` / `sto` / `mir`) | `v10_latest` (`u300`) (`det` / `sto` / `mir`) | `v9_upd500` (`det` / `sto` / `mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4` / `4/4` / `4/4` | **`4/4`** / `3/4` / **`4/4`** | **`4/4 / 4/4 / 4/4`** | **`4/4 / 4/4 / 4/4`** | `3/4` / `3/4` / `3/4` |
| `B_barb_barrel` (4) | `2/4` / `2/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` |
| `C_skeletons_micro` (4) | `4/4` / `3/4` / `4/4` | `3/4` / `4/4` / `3/4` | **`4/4 / 4/4 / 4/4`** | **`4/4 / 4/4`** / `3/4` | `4/4` / `4/4` / `4/4` |
| `D_evo_king_discipline` (3) | `3/3` / `3/3` / `3/3` | `2/3` / `2/3` / `2/3` | `2/3` / `2/3` / `2/3` | `2/3` / `2/3` / `2/3` | `2/3` / `2/3` / `2/3` |
| `E_espirit_reset` (3) | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` / `3/3` |
| `F_hog_eq_offense` (4) | **`4/4 / 4/4 / 4/4`** | `2/4` / `2/4` / `2/4` | **`2/4 / 2/4 / 2/4`** | **`2/4 / 2/4 / 2/4`** | `1/4` / `2/4` / `1/4` |
| `G_mighty_miner_post2025` (4) | `3/4` / `2/4` / `3/4` | `3/4` / `2/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `2/4` / `3/4` | `3/4` / `2/4` / `3/4` |
| `H_dual_ability_economy` (2) | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` / `1/2` |
| **Total (28)** | `24/28` / `23/28` / **`25/28`** | `21/28` / `20/28` / `21/28` | **`22/28 / 22/28 / 22/28`** | **`22/28`** / `21/28` / `21/28` | `20/28` / `20/28` / `20/28` |

**Exact Drill Improvements (`v9 → v10`) & Remaining Failures:**
- **Restored (`2` drills fixed vs `v9`):** Both `v10_upd290` (`det`/`sto`/`mir`) and `v10_latest` (`det`) restored **`cannon_pull_hog_center`** (`4/4` `A_anti_eq_cannon`) and **`hog_bridge_punish_open_lane`** (`2/4` `F_hog_eq_offense`), lifting total micro-tests from `20/28` (`v9`) to **`22/28`**. `v10_upd290` also kept `3/4` `G_mighty_miner_post2025` across all modes (`det`/`sto`/`mir`).
- **Remaining `6` failing drills in `v10_upd290` / `v10_latest` (`det`):** `barb_barrel_vs_goblin_barrel` (`own_loss=625<=450`), `evo_cannon_barrage_defense` (`own_loss=611<=400`), `eq_hit_cannon_and_tower` (`en_dmg=0>=120`), `eq_spell_finish_low_tower` (`en_dmg=0>=120`), `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control`. (Notice `bc_init` passed both `eq_*` drills and `evo_cannon_barrage_defense` in all 3 modes!)

### 2.4 Head-to-Head Hog 2.6 EQ Mirror Matches (24 Games Each, Including Cross-Version `v9`, `v8`, & `v7`)

| Matchup | Mode | WR (`W/L/D`) | Crown Diff | Mean Elix (`A / B`) | Cards/G (`A / B`) | Ab/G (`A / B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v10_latest` vs `v10_bc_init`** | `det` / `sto` | **`87.5%`** (`21/3/0`) / **`79.2%`** (`19/5/0`) | `+0.92 / +0.67` | `3.11 / 2.72` / `2.97 / 2.76` | `43.6 / 48.7` / `43.9 / 48.2` | `7.0 / 4.8` / `10.2 / 4.9` |
| **`v10_latest` vs `v10_best_det`** | `det` / `sto` | `41.7%` (`10/14/0`) / `41.7%` (`10/14/0`) | `-0.29 / -0.12` | `2.83 / 2.90` / `2.87 / 2.85` | `38.4 / 38.9` / `44.4 / 45.9` | `6.0 / 3.9` / `9.0 / 7.2` |
| **`v10_latest` vs `v10_upd290`** | `det` / `sto` | **`70.8%`** (`17/7/0`) / `54.2%` (`13/11/0`) | `+0.67 / +0.12` | `2.85 / 2.83` / `2.97 / 2.90` | `43.3 / 44.2` / `53.2 / 54.9` | `6.2 / 7.0` / `9.9 / 9.6` |
| **`v10_best_det` vs `v10_upd290`** | `det` / `sto` | `54.2%` (`13/11/0`) / `37.5%` (`9/15/0`) | `+0.08 / -0.04` | `2.85 / 2.81` / `2.89 / 2.88` | `39.1 / 39.4` / `45.5 / 45.9` | `5.5 / 6.2` / `7.5 / 8.1` |
| **`v10_latest` vs `v9_upd500`** | `det` / `sto` / `mir` | **`58.3%`** (`14/10`) / `37.5%` (`9/15`) / **`70.8%`** (`17/7`) | `+0.38 / -0.38 / +0.54` | `2.79/2.97` / `2.86/2.96` / `2.86/3.03` | `36.0/38.8` / `47.8/50.0` / `43.1/46.5` | `5.7/5.6` / `9.4/8.5` / `7.2/6.2` |
| **`v10_latest` vs `v9_upd480`** | `det` / `sto` / `mir` | **`66.7%`** (`16/8`) / **`58.3%`** (`14/10`) / **`79.2%`** (`19/5`) | `+0.54 / +0.21 /` **`+0.75`** | `2.78/3.11` / `2.86/3.05` / `2.81/3.07` | `39.0/42.6` / `46.1/48.2` / `39.0/42.1` | `6.5/6.6` / `10.1/7.5` / `7.0/6.1` |
| **`v10_best_det` vs `v9_upd480`** | `det` / `sto` / `mir` | **`79.2%`** (`19/5`) / `50.0%` (`12/12`) / **`66.7%`** (`16/8`) | **`+0.88`** / `+0.08 / +0.38` | `2.83/3.16` / `2.81/2.99` / `2.77/3.09` | `38.5/41.3` / `42.9/43.6` / `36.8/38.4` | `5.7/5.6` / `6.8/7.2` / `5.1/5.8` |
| **`v10_best_det` vs `v9_best_det`** | `det` / `sto` | **`62.5%`** (`15/9/0`) / `41.7%` (`10/14/0`) | `+0.38 / -0.21` | `2.87 / 2.90` / `2.90 / 2.98` | `42.9 / 47.0` / `49.0 / 50.6` | `6.7 / 8.1` / `7.5 / 10.0` |
| **`v10_upd290` vs `v9_upd480`** | `det` / `mir` | `54.2%` (`13/11/0`) / **`75.0%`** (`18/6/0`) | `+0.21 /` **`+0.79`** | `2.77 / 3.06` / `2.77 / 3.09` | `41.0 / 43.5` / `43.3 / 45.8` | `6.0 / 6.1` / `7.8 / 6.9` |
| **`v10_latest` vs `v8_upd500`** | `det` / `sto` | **`70.8%`** (`17/7/0`) / **`62.5%`** (`15/9/0`) | `+0.58 / +0.38` | `2.90 / 2.69` / `2.92 / 2.73` | `42.3 / 46.5` / `52.0 / 56.0` | `6.0 / 5.4` / `10.0 / 6.8` |
| **`v10_latest` vs `v7_upd420`** | `det` / `sto` | `50.0%` (`12/12/0`) / `41.7%` (`10/14/0`) | `-0.04 / -0.25` | `2.97 / 2.85` / `2.97 / 2.86` | `47.9 / 47.8` / `51.0 / 49.4` | `7.1 / 11.7` / `10.3 / 11.7` |
| **`v10_best_det` vs `v7_upd420`** | `det` / `sto` | `41.7%` (`10/14/0`) / `33.3%` (`8/16/0`) | `-0.21 / -0.42` | `2.93 / 2.84` / `2.87 / 2.81` | `49.2 / 47.8` / `50.0 / 47.0` | `6.3 / 11.4` / `8.2 / 10.5` |

*(Zero faults and zero truncations across all `648` H2H mirror games. Notice `v10` decisively beats `v9` in `det` & `det_mir` [`66.7%–79.2%` vs `v9_upd480`], yet `v10_latest sto` dropped to `37.5%` vs `v9_upd500 sto` due to `v10`'s elevated `h_slot_multi` / `h_tile` entropy and `9.4` `AB0`/g stochastic spam.)*

---

## 3. Stage-by-Stage Learning & Behavioral Forensics

### 3.1 Fixed-Probe Card Preferences, Spatial Decomposition, Mirror TV, & Live 300-Play Rollouts

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent`, `tile_H`) on Shared 400-Step Probe & 300-Play Live `det` Rollout vs `ScriptedBot`

| Card (Hog 2.6 EQ) | `v10_bc_init` `P` (`Cent, H_tl`) | `v10_best_det` (`u275`) `P` (`Cent, H_tl`) | `v10_upd290` `P` (`Cent, H_tl`) | `v10_latest` (`u300`) `P` (`Cent, H_tl`) | Live `det` Plays (`T` / `bc` / `u275` / `u290` / `u300`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MightyMiner`** | `0.060 (-1.15, 0.63)` | **`0.577 (+1.27, 1.49)`** | **`0.521 (+0.99, 1.84)`** | **`0.745 (+1.92, 1.49)`** | `23 / 25 / 50 / 50 / 56` |
| **`Skeletons`** | `0.514 (+0.33, 1.02)` | `0.459 (+0.23, 1.37)` | `0.479 (+0.24, 1.74)` | `0.490 (+0.29, 1.72)` | `52 / 54 / 55 / 54 / 59` |
| **`ElectroSpirit`** | `0.474 (+0.75, 0.93)` | `0.403 (+0.34, 1.53)` | `0.405 (+0.27, 1.74)` | `0.372 (+0.25, 1.84)` | `53 / 54 / 58 / 57 / 58` |
| **`Earthquake`** | **`0.784 (+1.79, 0.67)`** | `0.351 (-0.57, 1.35)` | `0.358 (-0.45, 1.51)` | **`0.339 (-0.62, 1.39)`** | `53 / 51 /` **`7 / 2 / 0`** |
| **`Cannon`** | `0.135 (-0.89, 0.63)` | `0.244 (-0.50, 1.06)` | `0.283 (-0.19, 1.09)` | `0.241 (-0.42, 1.15)` | `36 / 39 /` **`37 / 54 / 43`** |
| **`BarbLog`** | `0.580 (+0.88, 0.94)` | `0.267 (-0.34, 1.68)` | `0.288 (-0.24, 1.86)` | `0.242 (-0.44, 1.87)` | `31 / 28 / 11 / 11 /` **`4`** |
| **`Firecracker`** | `0.234 (-0.41, 0.71)` | `0.251 (-0.22, 1.32)` | `0.231 (-0.35, 1.71)` | `0.211 (-0.43, 1.50)` | `23 / 30 / 46 / 38 / 40` |
| **`HogRider`** | **`0.730 (+2.60, 0.56)`** | `0.210 (+0.02, 0.72)` | `0.191 (-0.15, 0.74)` | `0.099 (-0.51, 0.72)` | `29 / 19 /` **`36 / 34 / 40`** |

*Hand slot balance `[s0, s1, s2, s3]` in live 300-play `det` rollouts:* `Teacher_d0 = [61, 65, 104, 70]`, `v10_bc_init = [84, 94, 56, 66]`, `v10_best_det = [53, 71, 104, 72]`, `v10_upd290 = [67, 50, 79, 104]`, `v10_latest = [93, 52, 69, 86]`.

#### `P(PLAY)` by Elixir Bucket, Threat Responsiveness, Spatial Decomposition, Mirror TV, & `AB0`

| Checkpoint | `[0,3)` | `[3,5)` | `[5,7)` | `[7,9)` | `threat_Y` / `threat_N` | `P(AB0\|leg)` | `conv/prior/tot std` | `top1_p` / `H_tl` | `mir_tv (T / S / Tl)` | `Left%` (live) | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v10_bc_init`** | `0.213` | `0.258` | `0.196` | `0.247` | `.503 / .114` | `0.191` | `5.67 / 2.91 / 5.94` | **`0.683 / 0.967`** | `(.002, .014, .323)` | `59.3%` | `42 / 100% / 16.9 / 21.4%` |
| **`v10_best_det`** | `0.205` | `0.289` | `0.407` | `0.483` | `.493 / .201` | `0.174` | `2.44 / 2.59 / 3.37` | `0.511 / 1.613` | `(.005, .009, .171)` | `48.3%` | `63 / 96.8% / 19.2 / 3.2%` |
| **`v10_upd290`** | `0.180` | `0.268` | `0.423` | `0.480` | `.467 / .191` | `0.195` | `2.37 / 2.57 / 3.32` | `0.462 / 1.798` | `(.005, .008,` **`.168`**`)` | `58.0%` | `67 / 98.5% / 19.2 /` **`0.0%`** |
| **`v10_latest`** | `0.151` | `0.293` | `0.459` | `0.500` | `.426 / .223` | `0.196` | **`2.39 / 2.57 / 3.37`** | **`0.494 / 1.753`** | `(.007, .010, .217)` | **`54.0%`** | `50 / 100% / 19.9 /` **`0.0%`** |

*(Notice `AB0` `own_wasted%` dropped from `21.4%` in `bc_init` to **`0.0%`** at `upd 290` & `upd 300` with `98.5–100%` `near_enemy%` and `mean_y = 19.2–19.9`; `dup_ticks` stayed low at `5–8` across 300 plays.)*

#### Placement Geometry Shifts (`mean_row` / `bridge >= 12 %` in 300-Play Live `det` Rollouts)

| Card | `Teacher_d0` | `v10_bc_init` | `v10_best_det` (`u275`) | `v10_upd290` | `v10_latest` (`u300`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Cannon`** | `10.19 / 0.0%` | `10.00 / 0.0%` | `10.38 / 0.0%` | `10.17 / 1.9%` (`n=54`) | **`10.21 / 0.0%`** (`n=43`) |
| **`MightyMiner`** | `13.13 / 87.0%` | `12.88 / 88.0%` | `13.60 / 94.0%` | `13.36 / 92.0%` | `13.82 / 100.0%` |
| **`Firecracker`** | `7.13 / 39.1%` | `7.83 / 43.3%` | `9.09 / 52.2%` | `7.08 / 31.6%` | **`7.18 / 37.5%`** (exact match to Teacher) |
| **`HogRider`** | `14.00 / 100%` | `14.00 / 100%` | `14.00 / 100%` (`n=36`) | `14.00 / 100%` (`n=34`) | `14.00 / 100%` (`n=40`) |
| **`Earthquake`** | `20.74 / 92.5%` | `22.25 / 100%` | `22.86 / 100%` (`n=7`) | `24.50 / 100%` (`n=2`) | `— (n=0)` |

### 3.2 Stage-by-Stage Learning Progression (`Stage 0 → Stage 6`)

1. **Stage 0 — Expanded BC Warm-Start (`upd 0`):**
   - `300` raw / `600` mirrored teacher episodes across `12` epochs reached `bc_final_loss = 0.5999` (`type_nll = 0.030`, `slot_nll = 0.219`, `tile_nll = 0.230`). `v10_bc_init` immediately scored `1257.1` `det` / `1285.4` `sto` Elo, `24/28` `det` / `25/28` `det_mir` micro-tests (`4/4` `F_hog_eq_offense`), `51/300` live `Earthquake`s, and `39/300` `Cannon`s, but started with unregularized spatial symmetry (`mir_tv_tile = 0.323`) and `21.4%` own-side wasted `AB0`s.
2. **Stage 1 — Early Stabilization & Fast Mirror Convergence (`upd 1–50`, `0k → 316k` steps):**
   - DDP ran at `207.1/s` (`1,525.8 s`). With `mb_stride=1` + `0.12/0.50` `logit_mse`, `mir_kl` plunged **`0.636 → 0.088`** by `upd 50` (twice as fast as `v9`), while `h_tile` stabilized smoothly at `1.927` (`detS/T` reached `0.62 / 0.81`). Meanwhile `slot_head` adjusted `MightyMiner`/`AB0` timing (`bc_kl` climbed `0.025 → 0.538`).
3. **Stage 2 — Pre-Curriculum Drift & First `0.85` Anchor Refresh (`upd 51–100`, `316k → 631k` steps):**
   - `mir_kl` compressed further (`0.088 → 0.064`) while `det_eval @ upd 75` hit `detMean = 0.78` (`0.69 / 0.88`). At `upd 100`, `_maybe_refresh_anchor` fired with `ema = 0.85` (retaining `85%` of `bc_init` inside `anchor_model` alongside the `100%` `frozen_bc_kl_coef = 0.015` floor), nudging `bc_kl` `0.510 → 0.476` while `fbc_kl` rose to `0.568`.
4. **Stage 3 — Curriculum & PFSP Entry (`upd 101–150`, `631k → 947k` steps):**
   - Entering `search_d0 35% + self_snapshot 25%` slowed throughput `199.5/s → 153.3/s`. `WR100` jumped `0.638 → 0.718` (`wr100_self_snapshot = 0.760`, `wr100_search_d0 = 0.756`), and `det_eval` reached `0.75 / 0.81` (`detMin = 0.75`) at `upd 150`. Privileged/obs value `EV` dipped transiently (`0.84 → 0.71`) as non-stationary `self_snapshot` opponents entered the mix.
5. **Stage 4 — Mid-Run Consolidation & Second Refresh (`upd 151–200`, `947k → 1,262k` steps):**
   - `wr100_self_snapshot` climbed to `0.773` (`0.81` @ `u200`), `det_eval @ upd 175` hit `0.88 / 0.75` (`detMean = 0.81`), and `upd 200` triggered the **second `anchor_refresh`** (`ema = 0.85`, leaving `72.25%` of `bc_init` in `anchor_model`), dropping `bc_kl` `0.473 → 0.438` while `fbc_kl` reached `0.589` and `mir_kl` fell to `0.053`.
6. **Stage 5 — KL Anneal Completion (`upd 201–250`, `1,262k → 1,576k` steps):**
   - `bc_kl_coef` completed its linear anneal from `0.035 → 0.010` at `upd 250`, leaving `bc_kl_coef = 0.010` + `frozen_bc_kl_coef = 0.015` (`0.025` combined KL anchor). `wr100_search_d0` averaged `0.789` and `wr100_self_snapshot` averaged `0.792` (`0.84` @ `u225`), while `det_eval` dipped noisily at `upd 250` (`0.56 / 0.69`).
7. **Stage 6 — Post-Anneal Peak & Late Spell Erosion (`upd 251–300`, `1,576k → 1,892k` steps):**
   - `WR100` surged to `0.763` mean (peaking at **`0.840`** at `upd 291`; `wr100_scripted` peaked at **`0.720`** at `upd 263`), and `mir_kl` reached its run minimum **`0.041`** at `upd 300`. `upd 275` locked `best_det.pt` (`0.88 / 0.81`, `detMean = 0.844`, `1442.3` Elo, **`7` live `EQ` plays**), **`upd 290` achieved peak `1518.8` Elo** (`87.5%` Scripted, `0.0` mirror gap, `22/28` micro-tests, `54` `Cannon` plays, `2` `EQ` plays, `mir_tv_tile = 0.168`), and `upd 300` swept `Teacher_d0` `1.00` (`det_eval`) / `Teacher_d1` `12–0` (`det_mir`) — **yet** `MightyMiner` (`+1.92`) pushed `EQ` to `0/300` and `BarbLog` to `4/300` in live `det` rollouts as `lr` hit `1.0e-4`.

### 3.3 Full-Match Deterministic Replay Forensics ([`runs/replays/`](../runs/replays/))

| Replay (`decision_ticks=10, fast_chain=1`) | Matchup | Outcome (`Time`) | Plays / `AB0` | Mean Elix (`@10%`) | `Left%` | Card Breakdown (`Hog`, `EQ`, `MM`, `FC`, `Can`, `Log`, `Sk`, `ES`) | `v_obs` (`start → end`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| [`kaggle_v10_smoke_latest_vs_scripted_s10000`](../runs/replays/kaggle_v10_smoke_latest_vs_scripted_s10000.analysis.json) | `v10_u300` vs `hog_26_musk` (`10000`) | **1–0 W** (`294.1s`) | `73` / `15` (`88`) | `3.31` (`0.0%`) | `54.8%` | `Hog 9,` **`EQ 1`**, `MM 12, FC 9, Can 9, Log 7, Sk 12, ES 14` | `+0.305 → +0.736` |
| [`kaggle_v10_smoke_latest_vs_scripted_s10001`](../runs/replays/kaggle_v10_smoke_latest_vs_scripted_s10001.analysis.json) | `v10_u300` vs `xbow_30` (`10001`) | **2–0 W** (`184.1s`) | `33` / `6` (`39`) | `3.07` (`0.0%`) | `45.5%` | `Hog 6,` **`EQ 1`**, `MM 6, FC 5, Can 2, Log 1, Sk 6, ES 6` | `+0.264 → +0.492` |
| [`kaggle_v10_smoke_best_det_vs_scripted_s10000`](../runs/replays/kaggle_v10_smoke_best_det_vs_scripted_s10000.analysis.json) | `v10_u275` vs `hog_26_musk` (`10000`) | **1–0 W** (`184.1s`) | `34` / `5` (`39`) | `3.26` (`0.0%`) | `44.1%` | `Hog 5, EQ 0, MM 6, FC 5, Can 5, Log 0, Sk 6, ES 7` | `+0.204 → +0.514` |
| [`kaggle_v10_smoke_latest_vs_teacher`](../runs/replays/kaggle_v10_smoke_latest_vs_teacher.analysis.json) | `v10_u300` vs `Teacher_d0` (`10000`) | **1–0 W** (`195.3s`) | `37` / `4` (`41`) | `2.88` (`0.0%`) | `43.2%` | `Hog 5, EQ 0, MM 7, FC 5, Can 5, Log 1, Sk 7, ES 7` | `+0.305 → +0.598` |

`v10` swept **4–0** across all deterministic replay benchmarks (`0` faults, `0.0%` `@10` elixir, balanced `43.2%–54.8%` left-lane usage, `2.88–3.31` elixir control). Unlike `v9` (`0` `EQ` plays in all 4 replays), `v10_latest` played **`Earthquake` once against `hog_26_musk` (`s10000`) and once against `xbow_30` (`s10001`)**, alongside healthy `Cannon` (`5–9` vs `hog_26_musk` / `Teacher_d0`) and `HogRider` (`5–9`) volumes — though `EQ` and `BarbLog` still appear far below `SearchTeacher`'s cadence.

---

## 4. Detailed Root-Cause Diagnosis & Weight Drift

### Cause 1 — Why `Earthquake` Had `P = 0.339` on Probe Yet `0/300` Live `det` Plays at `upd 300` (and `BarbLog` Dropped `28 → 4`)
- **Exact mechanism ([`training/ppo_learner.py:1220`](../training/ppo_learner.py#L1220), [`2228-2264`](../training/ppo_learner.py#L2228-L2264), [`training/reward.py:230-237`](../training/reward.py#L230-L237)):**
  1. **Card-blind slot compression vs. state-conditional spikes:** Raising `slot_uniform_kl_coef` (`0.025 → 0.030`) and `slot_logit_l2_coef` (`0.002 → 0.006`) pushed all slot logits toward the hand mean regardless of board state. On the 400-step probe, that halved slot spread (`4.22 → 2.54`) and kept `P(EQ) = 0.339` (up from `v9`'s `0.129`), **but** also compressed `Earthquake` and `BarbLog`'s *high-conviction* tactical spikes (`eq_hit_cannon_and_tower`, `barb_barrel_vs_goblin_barrel`).
  2. **Weak slot KL weighting inside `frozen_bc_kl`:** `_compute_anchor_kl` weights `kl_type + 0.5 * kl_slot + 0.25 * kl_tile` ([`training/ppo_learner.py:1220`](../training/ppo_learner.py#L1220)). At `frozen_bc_kl_coef = 0.015`, the effective slot KL coefficient against `bc_init` is only **`0.0075`**, whereas card-blind `slot_uniform_kl + slot_logit_l2` exerts **`0.036`** (`4.8×` stronger!), flattening `slot_logits` (`head_slot` still drifted `18.21%`) toward uniform rather than toward `bc_init`'s sharp conditional spell decisions.
  3. **GAE asymmetry + `argmax` cutoff:** Under `beta_hp = 0.40`, `MightyMiner` (`+1.92`, `P=0.745`) generates multi-step defensive/offensive HP swings plus zero-board-cost `AB0` lane switches, while `Earthquake` (`3` elixir, zero unit on board) and `BarbLog` (`2` elixir) sit below `MightyMiner` (`+1.92`), `Skeletons` (`+0.29`), and `ElectroSpirit` (`+0.25`) in average `logit_cent` (`-0.62` and `-0.44`). Whenever `MightyMiner`, `Skeletons`, or `ElectroSpirit` is legal in hand, deterministic `argmax` selects them first (`EQ` fades `7 @ u275 → 2 @ u290 → 0 @ u300`; `BarbLog` fades `28 @ bc_init → 11 @ u275/u290 → 4 @ u300`).

### Cause 2 — Why `mb_stride=1` Closed the Elo Gap (`0.0` Elo) Yet Left `mir_tv_tile = 0.168–0.217`
- **Exact mechanism ([`training/ppo_learner.py:404-419`](../training/ppo_learner.py#L404-L419), [`2160-2225`](../training/ppo_learner.py#L2160-L2225), [`models/action_heads.py:234-235`](../models/action_heads.py#L234-L235)):**
  1. `_masked_centered_logit_mse` computes an **unweighted mean** `0.5 * mean((c_cur - c_mir)^2)` across all ~300 legal tiles per slot. In Clash Royale, ~90% of legal tiles are low-probability background (`p < 0.002`) where centering suppresses small logit differences, while the top 1–5 tactical tiles (where `p > 0.10`) can still differ by `0.5–1.0` logits and produce `TV = 0.17–0.22` (`0.5 * sum |p - p_mir|`) with little MSE penalty.
  2. `mir_dist` is computed inside `torch.no_grad()` (`line 2160`), `spatial_grad_scale = 0.40` dampens tile-head gradients (`action_heads.py:234`), and Stage 0 `bc_warmstart.py` has **no** mirror logit MSE penalty (`v10_bc_init` starts at `mir_tv_tile = 0.323`!). Even with `mb_stride=1`, `300` PPO updates only pulled `0.323 → 0.168` (`u290`) and `0.217` (`u300`).

### Cause 3 — `Det-vs-Sto` Gap (`+101` to `+155` Elo) & Critic `EV` Dip (`0.88 → 0.77`)
- **Entropy inflation in `sto`:** Because `slot_uniform_kl = 0.030 + slot_logit_l2 = 0.006` intentionally pushed slot logits closer together (`h_slot_multi = 0.857` vs `v9`'s `0.742`) and `300` updates ended while `h_tile` was still `2.089` (`v9`: `1.759`), stochastic sampling frequently picks suboptimal card slots (`sto` Elo `1364.2` vs `1518.8`/`1465.4` `det`) and fires extra `AB0`s (`8.0–8.6/g` vs `6.5/g` `det`).
- **Shaping variance & `642k` capacity:** Increasing `beta_hp: 0.30 → 0.40` amplified noisy mid-episode potential deltas (`phi_delta`), dropping `explained_variance` from `v9`'s `0.87–0.88` to `0.772` (`0.783` Stage 6 mean). Meanwhile, `det_eval` over `16` episodes selected `upd 275` (`1442.3` Elo) over `upd 290` (`1518.8` Elo, `87.5%` Scripted), showing 16-episode eval noise at `642k` scale.

### Module Parameter Drift & Adam Diagnostics (`bc_init → upd 275 (best_det) → upd 290 → upd 300 (latest)`)

| Module Group | Params | `bc_init` Norm | Drift `bc→275` | Drift `bc→290` | Drift `bc→300` | Drift `275→300` | Adam `grad_rms` (`u300`) | Audit Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `encoders` *(incl. `pool_proj`)* | `92,036` | `28.629` | `8.47%` | `8.57%` | `8.65%` | `1.59%` | `0.000916` | Tight & well-anchored |
| `spatial_stem` | `25,824` | `10.693` | `12.35%` | `12.54%` | `12.61%` | `2.51%` | `0.001656` | Smooth spatial feature adaptation |
| `res_blocks` | `153,216` | `28.836` | `14.64%` | `14.79%` | `14.90%` | `2.47%` | `0.000835` | Healthy trunk evolution |
| `gru` | `197,376` | `33.993` | `12.82%` | `12.90%` | `12.99%` | `2.18%` | `0.000704` | Stable temporal state (0.00% `@10` freeze) |
| `head_type` | `13,828` | `15.136` | `6.94%` | `6.96%` | `6.94%` | `0.99%` | `0.000500` | Very well calibrated (`AB0` `0.0%` own-wasted) |
| `head_slot` | `23,617` | `14.320` | `18.02%` | `18.13%` | **`18.21%`** | `1.86%` | `0.001304` | Still largest relative drift; `MM +1.92` vs `EQ -0.62` |
| `head_tile_conv` | `20,425` | `13.523` | `12.53%` | `12.53%` | `12.59%` | `1.71%` | **`0.004969`** | Crisp & unblurred (`H_tile = 1.75`) |
| `head_tile_prior` | `1,852` | `9.902` | `4.60%` | `4.58%` | `4.55%` | `0.51%` | `0.000844` | Strictly symmetric low-rank prior |
| `critic_v_full` | `40,401` | `22.435` | `11.13%` | `11.36%` | `11.55%` | `1.37%` | `0.000315` | Clean (`v_loss = 0.013` Stage 6) |
| `critic_v_obs` | `33,409` | `18.072` | `13.11%` | `13.29%` | `13.48%` | `1.96%` | `0.001056` | `V_obs` well ordered (`+.41–.44` vs `+.25–.36` `bc`) |

*(Total trainable parameters: `601,984`, plus `40,152` non-trainable `card_stats` buffer = `642,136` total parameters.)*

---

## 5. Actionable RL & Policy Improvement Plan (`v11` Fixes → `2.42M` Production)

### Priority 0 — Preserve State-Conditional Spell Spikes & Close `Det-vs-Sto` Gap
1. **Replace Heavy Card-Blind Slot Flattening with Teacher-Anchored Slot Control ([`configs/phase1_default.yaml`](../configs/phase1_default.yaml), [`training/ppo_learner.py`](../training/ppo_learner.py)):**
   - Lower `slot_uniform_kl_coef: 0.030 → 0.010` and `slot_logit_l2_coef: 0.006 → 0.002` so conditional `SearchTeacher` spell/building logit spikes (`Earthquake` on tower+building, `BarbLog` vs Goblin Barrel) are NOT flattened toward uniform, and `h_slot_multi` tightens from `0.857 → ~0.62–0.68` (closing the `det-vs-sto` gap).
   - Raise the `kl_slot` weight inside `_compute_anchor_kl` ([`training/ppo_learner.py:1220`](../training/ppo_learner.py#L1220)) from `0.5 → 1.5` (and keep `frozen_bc_kl_coef = 0.015`) so `frozen_bc_kl` acts directly on `slot_logits` against `bc_init`'s `24–25/28` tactical drills (`0.0225` effective slot KL vs `0.012` card-blind penalty).
   - Add a lightweight **periodic BC auxiliary loss** (`bc_aux_coef = 0.05` on cached `SearchTeacher` replay chunks, prioritizing spell/building play steps) during PPO so rare tactical states (`Earthquake`, `Evo Cannon`, `BarbLog`) stay sharpened throughout RL.

### Priority 1 — Close Residual Tile Asymmetry (`mir_tv_tile: 0.168 → < 0.08`) Without Blur
1. **Peak-Weighted Centered Logit MSE + Stage 0 BC Mirror Loss ([`training/ppo_learner.py:404-419`](../training/ppo_learner.py#L404-L419), [`training/bc_warmstart.py`](../training/bc_warmstart.py)):**
   - Replace uniform-only `_masked_centered_logit_mse` with a **50/50 blend of uniform centered MSE and probability-weighted peak-tile MSE**: `0.5 * uniform_mse + 0.5 * sum(p_mix * diff^2)` where `p_mix = 0.5 * (p_cur.detach() + p_mir.detach())`. This focuses symmetry gradients directly on the high-probability tactical tiles without causing probability blur.
   - Add `bc_mirror_logit_mse_coef = 0.05` in Stage 0 `bc_warmstart.py` so `bc_init` starts symmetric (`mir_tv_tile < 0.10` instead of `0.323`), removing the initial asymmetry deficit before PPO begins.

### Priority 2 — Stabilize Critic `EV`, Reduce `best_det` Selection Noise, & Scale to `2.42M`
1. **Reward & Eval Tuning:** Set `reward.beta_hp: 0.40 → 0.35` to restore critic `EV` (`0.77 → 0.85+`) while keeping sufficient immediate shaping for `Earthquake` tower chip; increase `det_eval_episodes: 16 → 24` so checkpoint selection reliably captures peaks like `upd 290` (`1518.8` Elo vs `upd 275`'s `1442.3`).
2. **Scale to `configs/phase1_default.yaml` (`2.42M` Params):** Promote from the `642k` compact backbone (`channels=48, gru=128`) to `channels=96, num_blocks=6, gru_dim=256` (`2.42M` params, `1000` updates on 2x T4 DDP) so the policy has ample capacity to hold both `1500+` Elo macro play and all `>= 25/28` tactical drills simultaneously.

### Summary `v10 → v11 / phase1_default` Diff Table

| Parameter / Fix | `v10` (`phase1_smoke`) | Proposed `v11` / `phase1_default` | Target Metric / Fix |
| :--- | :---: | :---: | :--- |
| Card-blind slot reg (`unif_kl` / `l2`) | `0.030` / `0.006` | **`0.010`** / **`0.002`** | Stops flattening spell spikes; cuts `Det-vs-Sto` gap `< 5 pp` |
| Anchor `kl_slot` weight & BC aux | `0.5 * kl_slot`, no `bc_aux` | **`1.5 * kl_slot`** + **`bc_aux_coef = 0.05`** | Preserves `bc_init` `EQ`/`BarbLog`/`EvoCannon` drills (`>= 25/28`, `EQ >= 20/300`) |
| `mirror_kl` tile loss & Stage 0 | Uniform `logit_mse`, no BC mirror | **50/50 uniform + `p_mix` weighted `logit_mse`** + **BC mirror `0.05`** | Cuts `mir_tv_tile` `0.168–0.217 → < 0.08` without spatial blur |
| `beta_hp` & `det_eval_episodes` | `0.40` / `16` | **`0.35`** / **`24`** | Restores critic `EV` `>= 0.85`; reduces `best_det` selection noise |
| Model Scale (`phase1_default.yaml`) | `642k` (`channels=48, gru=128`) | **`2.42M` (`channels=96, gru=256`, `6` blocks, `1000` upd)** | Eliminates compact capacity trade-off across 25 meta decks |

---

## 6. Continue Training vs. Start a New Round Decision

### Quantitative Option Comparison

| Option | Starting Weights | Expected Outcome | Critical Assessment / Verdict |
| :--- | :--- | :--- | :--- |
| **A. Continue `v10` (`642k`, `upd 300 → 500`)** | `v10_latest.pt` (`1465.4` Elo, `100%` `d=1`) or `v10_upd290` (`1518.8` Elo, `87.5%` Scripted) | **Limited / Diminishing** | `lr` is already annealed to `1.0e-4`, `Earthquake` (`7→2→0`) and `BarbLog` (`28→11→4`) are already suppressed under active card-blind `slot_uniform_kl=0.030 + slot_logit_l2=0.006`, `mir_tv_tile` drifted back up (`0.168 → 0.217` from `u290→u300`), and `642k` weights cannot transfer to `2.42M` `phase1_default`. **Do NOT continue `v10`.** |
| **B1. Start Fresh `v11` `642k` Smoke (`250–300` upd)** | Fresh `bc_init` + Priority 0 & 1 fixes (`~3.2–3.5 h` on 2x T4 DDP) | **High (`>= 1500` Elo, `< 5 pp` gap, `>= 25/28` drills, `EQ >= 20`, `mir_tv_tl < 0.08`)** | **Lowest-risk validation gate:** confirms `p_mix` `logit_mse`, BC mirror, reduced card-blind slot penalties, and `1.5 * kl_slot` / `bc_aux` clear all 9 smoke gates before investing `~10–12 h` in `2.42M`. |
| **B2. Start Fresh Directly on `2.42M` `phase1_default`** | Fresh `bc_init` (`2.42M`) + Priority 0, 1, 2 fixes (`1000` upd on 2x T4 DDP) | **Highest ceiling, moderate risk** | Reasonable only if skipping the 3.2 h `642k` gate, since `v10` already proved `0.0` Elo mirror gap, `1518.8` Elo, and `100%` `Teacher_d1` (`det_mir`). However, validating `p_mix` `logit_mse` + `bc_aux` on `v11` smoke first avoids burning a full `2.42M` run if any coefficient needs tuning. |

### Final Decision: **START A NEW ROUND FROM SCRATCH (Do NOT Continue `v10`)**

1. **Do NOT continue training `v10` past `upd 300`:** `v10` achieved its mission as a `642k` validation gate—proving `mb_stride=1` + `0.12/0.50` `logit_mse` + `frozen_bc_kl=0.015` delivers **`1518.8` Elo (`upd 290`)**, **`0.0` Elo mirror gap**, **`100%` (`12–0`) `det_mir` vs `SearchTeacher(d=1)` (`upd 300`)**, and **`66.7%–79.2%` H2H dominance over `v9`**. However, extending `v10` at `lr=1e-4` with card-blind `slot_logit_l2=0.006` / `slot_uniform_kl=0.030` will not restore `Earthquake` (`0/300`) or `BarbLog` (`4/300`), nor can `642k` weights transfer to `2.42M`. *(If an immediate `642k` inference checkpoint is needed right now, deploy **`v10_upd290` [`1518.8` Elo, `87.5%` Scripted, `0.0` mirror gap]** or **`v10_latest` with `mirror_average=True` [`100%` vs `Teacher_d1`, `79.2%` H2H vs `v9_upd480`]**.)*
2. **Recommended Best Next Steps:**
   - **Step 1 (Code & Unit Tests):** Implement Priority 0 (`slot_uniform_kl: 0.010`, `slot_logit_l2: 0.002`, `1.5 * kl_slot` in `_compute_anchor_kl`, optional `bc_aux_coef = 0.05` in `ppo_learner.py`) and Priority 1 (hybrid `uniform + p_mix` `_masked_centered_logit_mse` + `bc_mirror_logit_mse_coef = 0.05` in `bc_warmstart.py` + `beta_hp = 0.35`, `det_eval_episodes = 24`), and run `pytest` locally to verify loss shapes, gradients, and symmetry.
   - **Step 2 (`v11` `642k` Gate Check — Recommended before `2.42M`):** Run a fast `250–300` update `phase1_smoke_v11` on Kaggle 2x T4 DDP (`~3.2 h`) to verify the final 3 gates clear simultaneously (`mir_tv_tile < 0.08`, `Micro-Tests >= 25/28` with `Earthquake >= 20/300` & `BarbLog >= 20/300`, and `Det-vs-Sto` Elo/WR gap `< 5 pp`).
   - **Step 3 (`2.42M` Full-Scale Production):** Once `v11` smoke passes, immediately launch fresh training on [`configs/phase1_default.yaml`](../configs/phase1_default.yaml) (`2.42M` params, `1000` updates on 2x T4 DDP).
