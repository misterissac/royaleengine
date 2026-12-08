# RoyaleEngine Kaggle `phase1_smoke_v9` Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-08  
**Audited Run:** `phase1_smoke_v9` (git commit `e7442e9`, executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json) on **2x Nvidia Tesla T4 DDP**, 4 vCPUs; synced to Hugging Face `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v9`, completed `2026-12-08T08:10:38Z`)  
**Comparison Baselines:** [`phase1_smoke_v8`](kaggle_v8_audit_report.md) (`642k` params, commit `189a79f`, `v8_best_det` @ `upd 375`, `v8_upd490`, `v8_upd500`), [`phase1_smoke_v7`](kaggle_v7_audit_report.md) (`642k` params, `v7_best_det` @ `upd 350`, `v7_upd420`), `SearchTeacher(depth=0)`, `v9_bc_init` (`upd 0`), `v9_best_det` (`upd 400`), `v9_upd480` (`upd 480`)  
**Model Preset:** Compact `DilatedResNetGRU` (`642,136` total parameters, `103` tensors, `encoder_version: v3.0`; **2x T4 DDP**, `16` envs / `2` threads per rank = `32` total envs, `steps_per_rollout=192`, `num_minibatches=2` per rank, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `500 / 500` updates · `3,169,228` env steps · `18,760.13 s` (`5.21 h` PPO + `~1,363 s` BC warm-start) · **`168.9` effective decisions/s** (`135.1–273.1/s`) · `8,002` episodes (`5,655W / 2,347L / 0D / 0T / 0 faults`, **`70.7%`** overall training WR)

---

## Executive Summary

**Telemetry & Artifact Status:** `phase1_smoke_v9` completed all `500` PPO updates cleanly on 2x T4 DDP with `0` faults, `0` draws, and `0` truncations across `8,002` training episodes (`70.7%` training WR vs `v8`'s `66.1%`). All artifacts match byte-for-byte between Kaggle output and Hugging Face (`misterissac/royaleengine-ckpts/royaleengine/smoke_v9`, `metrics.jsonl` SHA-256 `1b3521fd1685e145` verified): `manifest.json`, `metrics.jsonl` (`500` rows), `bc_init.pt` (`upd 0`), `best_det.pt` (`upd 400`, `2,534,553` steps), `latest.pt` (`upd 500`, `3,169,228` steps), and intermediate HF tarballs (`upd 400`, `upd 430`, `upd 480`, `upd 500`).

**Headline Verdict:** `v9` **completely cured `v8`'s spatial blur (`H_tile: 3.38 → 1.79`), boosted `bc_init` to `1330.9 det` Elo (`25/28` drills), eliminated `v8`'s `16.7%–37.5%` H2H mirror deficit vs `v7` (`v9_best_det` scored `50.0%–58.3%` vs `v7` and `91.7%` vs `SearchTeacher(d=1)`), and lifted `v9_upd480 det_mir` to `1518.8` Elo (`79.2%` vs `ScriptedBot`, `95.8%` vs `Teacher_d0`). However, three key regressions persisted and blocked exit-gate clearance:**
1. **Incomplete Mirror Symmetry (`mir_tv_tile = 0.261–0.282` despite `logit_mse`):** Setting `mirror_kl_mb_stride: 2` alongside `num_minibatches: 2` on 2x T4 DDP meant `(epoch_idx * 2 + mb_idx) % 2 == 0` **only applied `mirror_kl` on `mb_idx == 0` and skipped `mb_idx == 1` in every epoch**. Because the final minibatch of every epoch ran unconstrained PPO (combined with weak effective weight `0.08 × 0.25 = 0.02`), `mir_tv_tile` stayed `0.261–0.282` (`> 0.08–0.10` gate), leaving a **`+83.4` to `+154.6` Elo** gap between `det` and `det_mir` at `upd 480–500` (`1364.2 → 1518.8` at `upd 480`; `1382.0 → 1465.4` at `upd 500`).
2. **`Earthquake` Deterministic Extinction (`0/300` Live Plays) & `Cannon` Drop (`40 → 11` Live Plays):** Although `v9`'s expanded BC warm-start (`300` eps, `12` epochs) gave `v9_bc_init det` **`25/28` micro-tests** (`eq_hit_cannon_and_tower` & `eq_spell_finish_low_tower` both PASS, `47/300` live `EQ` plays, `40/300` `Cannon` plays), PPO still pushed `Earthquake` (`logit_cent = -1.32`) and `HogRider` (`-2.15`) below `MightyMiner` (`+2.07`) and `Firecracker` (`+0.38`). While `slot_logit_l2_coef = 0.002 + slot_uniform_kl_coef = 0.025` halved the slot logit spread (`9.15 → 4.22`) and kept `HogRider` alive (`33/300` plays at `upd 500`), **`Earthquake` hit `0/300` live `det` plays** at `upd 400`, `480`, and `500` (and `0` plays across all 4 exported replays), and `Cannon` fell from `40/300` (`bc_init`) to `11/300` (`upd 500`). Crucially, `anchor_refresh` fired 4 times (`upd 50, 100, 200, 400`), overwriting **`93.75%`** of `bc_init` in `anchor_model` and locking `Earthquake` suppression and tactical forgetting into the KL anchor itself.
3. **Micro-Test Erosion (`25/28 bc_init → 20/28` across RL) & Persistent `Det-vs-Sto` Variance:** Every RL checkpoint (`upd 400, 480, 500`) dropped to `20/28` micro-tests (losing `eq_hit_cannon_and_tower`, `eq_spell_finish_low_tower`, `cannon_pull_hog_center`, `evo_cannon_barrage_defense`, and `hog_bridge_punish_open_lane`), and `Det-vs-Sto` gaps stayed above the `< 5.0 pp` gate (`-12.5 pp` vs `Scripted` and `+12.5 pp` vs `Teacher_d0` at `upd 400`; `+8.3 pp` vs `Scripted` and `-16.6 pp` vs `Teacher_d1` at `upd 500`).

### `v9` Exit-Gate Scorecard

| Exit Gate (`v9` Smoke) | Target | `v9_best_det` (`upd 400`) (`det` / `sto` / `det_mir`) | `v9_upd480` (`upd 480`) (`det` / `sto` / `det_mir`) | `v9_upd500` (`upd 500`) (`det` / `sto` / `det_mir`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | **`100%` / `100%` / `100%`** | **`100%` / `95.8%` / `100%`** | **`100%` / `100%` / `100%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `58.3%` / **`70.8%`** / `66.7%` | `58.3%` / `66.7%` / **`79.2%`** | **`70.8%`** / `62.5%` / **`79.2%`** | **PARTIAL** (`u500 det/mir`, `u480 mir`, `u400 sto` PASS) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | **`91.7%` / `79.2%` / `79.2%`** | **`87.5%` / `87.5%` / `95.8%`** | **`79.2%` / `75.0%` / `87.5%`** | **PASS** (100% pass across all ckpts/modes) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | `-12.5 pp` vs `S` / `+12.5 pp` vs `T` | `-8.4 pp` vs `S` / **`0.0 pp`** vs `T` | `+8.3 pp` vs `S` / **`+4.2 pp`** vs `T` (`-16.6` `d1`) | **FAIL** |
| **`det_mir >= det`** | `>= det` | `-17.8` Elo (`1364.2` vs `1382.0`) | **`+154.6` Elo** (`1518.8` vs `1364.2`) | **`+83.4` Elo** (`1465.4` vs `1382.0`) | **PARTIAL** (`u480`/`u500` strong pass) |
| **High-Elixir Freeze (`@10` elix det)** | `< 1.0%` | **`0.00%`** | **`0.00%`** | **`0.01%`** | **PASS** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `20 / 28` / `20 / 28` / `20 / 28` | `20 / 28` / `20 / 28` / `20 / 28` | `20 / 28` / `20 / 28` / `20 / 28` | **FAIL** (`bc_init` was **`25/28`**, eroded in PPO) |
| **Card Balance (`Hog`, `EQ`, `BarbLog`)** | `Hog .15–.45`, `EQ >= .15`, `Log >= .10` | `Hog .025 (9)`, `Log .375`, **`EQ .122 (0 live!)`** | `Hog .029 (29)`, `Log .329`, **`EQ .131 (0 live!)`** | `Hog .023 (33)`, `Log .310`, **`EQ .129 (0 live!)`** | **FAIL** (`0` live `EQ` plays across RL) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.08–0.10` / `<= 2.4` | `0.261` / **`1.811`** | `0.277` / **`1.881`** | `0.282` / **`1.785`** (`1.759` log) | **PARTIAL** (`H_tile` **PASS**, `mir_tv_tl` **FAIL**) |

---

## 1. Run Configuration & `v8 → v9` Evolution

### 1.1 `v8 → v9` Architectural, Symmetry, & Regularization Changes

From [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`kaggle_phase1_smoke_v9.yaml`](/tmp/kaggle_v9_out/kaggle_phase1_smoke_v9.yaml), and commit `e7442e9`:

| Component | `v8` (`189a79f`) | `v9` (`e7442e9`) | Measured Impact in `v9` |
| :--- | :--- | :--- | :--- |
| **`mirror_kl` Tile Mode & Cadence** | Forward KL (`0.12`, `tile_w=0.50`, `epochs=1`) | **`logit_mse`** (`_masked_centered_logit_mse`), `coef=0.08`, `tile_w=0.25`, `epochs=0`, **`mb_stride=2`** | **Cured spatial blur** (`H_tile: 3.38 → 1.79`, `conv_std: 1.86 → 2.24`), **but** `mb_stride=2` + `n_mb=2` skipped `mb_idx=1` every epoch (`mir_tv_tile = 0.282`) |
| **Slot Regularization** | `slot_uniform_kl_coef=0.015`, no logit L2 | **`slot_uniform_kl_coef=0.025`** + **`slot_logit_l2_coef=0.002`** ([`ppo_learner.py:2106-2113`](../training/ppo_learner.py#L2106-L2113)) | Halved slot logit spread (`9.15 → 4.22`), restored H2H vs `v7` (`50–58%`), kept `Hog` live (`33` plays @ `u500`), **but** `EQ` stayed `-1.32` (`0` live plays) |
| **BC Warm-Start (`Stage 0`)** | `200` eps/rank (`400` total), `8` epochs | **`300` eps/rank (`600` total)**, **`12` epochs** (`~1,363 s`) | **`bc_init det` Elo `1204.1 → 1330.9`**, micro-tests `22/28 →` **`25/28` `det`** (`4/4` `F_hog_eq_offense`, `47` live `EQ` plays) |
| **BC KL Anchor & `best_det`** | `bc_kl_coef_end=0.01`, `det_min_wr` (`12` eps) | **`bc_kl_coef_end=0.015`**, **`det_mean_wr`** (`16` eps, `det_eval_interval=25`) | Selected stronger `upd 400` (`detMean=0.88`, `91.7%` vs `d1`); `4` anchor refreshes (`50, 100, 200, 400`) overwrote `93.75%` of `bc_init` |

### 1.2 BC Warm-Start (`Stage 0`)

From `bc_init.pt` metadata and [`notebookf4964cd2cc.log`](/tmp/kaggle_v9_out/notebookf4964cd2cc.log):
- **Dataset:** `150` raw episodes/rank × `2` ranks = `300` raw episodes (`600` post-mirror, `334.5 s` collection; `play=11.7%`, `forced=0.22%`) with `75%` `SearchTeacher(d=0)` / `25%` `SearchTeacher(d=1)` against `random 0.30 / scripted 0.45 / search_d0 0.25`.
- **Teacher & Final BC Metrics (`12` epochs, `~998 s`):** `bc_teacher_wr = 0.700`, `bc_final_loss = 0.5496` (`bc_type_nll = 0.0288`, `bc_slot_nll = 0.2191`, `bc_tile_nll = 0.2275`, `vf = 0.074`, `vo = 0.139` — huge drop from `v8`'s `0.7815` total loss and `0.4151` tile NLL).
- **Immediate `v9_bc_init` Gauntlet Baseline:** **`1330.9` `det` / `1243.5` `sto` / `1364.2` `det_mir` Elo** (`100%/58.3%/79.2%` `det`, `95.8%/58.3%/58.3%` `sto`, **`25/28` `det` & `25/28` `sto`** micro-tests — `bc_init_det` passed `4/4` `F_hog_eq_offense` including `eq_hit_cannon_and_tower` and `eq_spell_finish_low_tower`!).

---

## 2. Comprehensive Quantitative Scorecard

### 2.1 Training-Curve Milestones & 6-Stage Summary (`metrics.jsonl`, `500` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `det(S/T)` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `mir_kl` | `EV` | `v_loss` / `vo_loss` | `lr` | `sps` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `6,284` | `0.000` | `0.00` | `0.00` | `0.00` | `—` | `—` | `0.153` | `0.030` | `0.486` | `0.962` | `0.033 (0.050)` | `0.576` | `0.902` | `0.0087 / 0.0863` | `3.0e-04` | `252.5` |
| **`10`** | `62,991` | `0.640` | `0.97` | `0.54` | `0.62` | `—` | `—` | `0.210` | `0.049` | `0.612` | `1.186` | `0.199 (0.049)` | `0.214` | `0.921` | `0.0109 / 0.0649` | `3.0e-04` | `252.1` |
| **`25`** | `157,675` | `0.650` | `0.96` | `0.45` | `0.71` | `—` | `0.62 / 0.75` | `0.198` | `0.061` | `0.699` | `1.279` | `0.330 (0.048)` | `0.163` | `0.927` | `0.0068 / 0.0430` | `2.9e-04` | `252.4` |
| **`50`** | `315,214` | `0.620` | `0.96` | `0.55` | `0.73` | `—` | `0.62 / 0.81` | `0.165` | `0.092` | `0.738` | `1.782` | `0.409 (0.045)` | `0.118` | `0.902` | `0.0132 / 0.0523` | `2.8e-04` | `251.7` |
| **`100`** | `631,031` | `0.610` | `0.99` | `0.48` | `0.75` | `0.00` | `0.75 / 0.75` | `0.175` | `0.076` | `0.733` | `1.896` | `0.414 (0.040)` | `0.097` | `0.884` | `0.0124 / 0.0553` | `2.6e-04` | `220.6` |
| **`150`** | `948,311` | `0.710` | `0.99` | `0.55` | `0.78` | `0.74` | `0.62 / 0.88` | `0.192` | `0.093` | `0.722` | `1.900` | `0.288 (0.035)` | `0.105` | `0.871` | `0.0156 / 0.0535` | `2.4e-04` | `152.9` |
| **`200`** | `1,265,216` | `0.780` | `0.99` | `0.63` | `0.77` | `0.83` | `0.75 / 0.81` | `0.185` | `0.113` | `0.778` | `2.066` | `0.542 (0.030)` | `0.120` | `0.894` | `0.0094 / 0.0514` | `2.2e-04` | `154.5` |
| **`250`** | `1,582,187` | `0.670` | `0.99` | `0.55` | `0.78` | `0.70` | `0.81 / 0.75` | `0.194` | `0.114` | `0.753` | `1.799` | `0.405 (0.025)` | `0.132` | `0.868` | `0.0124 / 0.0398` | `2.0e-04` | `153.6` |
| **`300`** | `1,899,882` | `0.700` | `0.97` | `0.56` | `0.76` | `0.72` | `0.81 / 0.69` | `0.174` | `0.119` | `0.833` | `1.984` | `0.489 (0.020)` | `0.120` | `0.902` | `0.0126 / 0.0461` | `1.8e-04` | `177.3` |
| **`350`** | `2,217,424` | `0.780` | `0.96` | `0.55` | `0.77` | `0.73` | `0.69 / 0.75` | `0.187` | `0.126` | `0.793` | `1.889` | `0.480 (0.015)` | `0.082` | `0.839` | `0.0167 / 0.0511` | `1.6e-04` | `216.3` |
| **`400`** | `2,534,553` | `0.740` | `0.99` | `0.69` | `0.74` | `0.61` | **`0.88 / 0.88`** | `0.210` | `0.120` | `0.781` | `1.950` | `0.418 (0.015)` | `0.067` | `0.913` | `0.0099 / 0.0428` | `1.4e-04` | `183.0` |
| **`425`** | `2,693,268` | `0.730` | `0.99` | `0.67` | `0.72` | `0.72` | `0.62 / 0.94` | `0.195` | `0.103` | `0.749` | `1.777` | `0.238 (0.015)` | `0.102` | `0.884` | `0.0115 / 0.0378` | `1.3e-04` | `164.3` |
| **`450`** | `2,852,341` | `0.730` | `1.00` | `0.59` | `0.76` | `0.72` | `0.75 / 0.94` | `0.192` | `0.104` | `0.729` | `1.962` | `0.352 (0.015)` | `0.088` | `0.893` | `0.0099 / 0.0399` | `1.2e-04` | `169.7` |
| **`473`** | `2,998,109` | `0.840` | `0.98` | **`0.72`** | **`0.87`** | `0.70` | `—` | `0.206` | `0.111` | `0.734` | `1.979` | `0.359 (0.015)` | `0.092` | `0.888` | `0.0098 / 0.0401` | `1.1e-04` | `166.3` |
| **`480`** | `3,042,428` | `0.750` | `0.98` | **`0.72`** | `0.80` | `0.76` | `—` | `0.198` | `0.119` | `0.759` | `1.908` | `0.462 (0.015)` | `0.106` | `0.927` | `0.0084 / 0.0349` | `1.1e-04` | `163.2` |
| **`490`** | `3,105,926` | `0.740` | `0.98` | `0.66` | `0.74` | `0.75` | `—` | `0.201` | `0.107` | `0.792` | `1.746` | `0.362 (0.015)` | `0.099` | `0.822` | `0.0122 / 0.0371` | `1.0e-04` | `163.9` |
| **`500`** | `3,169,228` | `0.760` | `0.98` | `0.66` | `0.81` | `0.72` | `0.81 / 0.75` | `0.184` | `0.095` | `0.742` | **`1.759`** | `0.355 (0.015)` | `0.092` | `0.827` | `0.0134 / 0.0373` | `1.0e-04` | `176.9` |

*(Peak `win_rate_100 = 0.860` occurred at `upd 155`; anchor refreshes dropped `bc_kl` immediately after `upd 50` [`0.409 → 0.178`], `upd 100` [`0.414 → 0.139`], `upd 200` [`0.542 → 0.208`], and `upd 400` [`0.418 → 0.139`].)*

| Stage (Updates) | Steps Span | Duration | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_tile` | `bc_kl` | `mir_kl` | `EV` | `v_loss` / `vo_loss` | Eff. `sps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stabilization (`1–50`)** | `0k → 315k` | `1,304 s` | `0.641` | `0.941` | `0.530` | `0.670` | `—` | `0.192` | `0.061` | `1.400` | `0.303` | `0.200` | `0.884` | `0.0128 / 0.0529` | `241.7/s` |
| **2. Pre-Curriculum Drift (`51–100`)** | `315k → 631k` | `1,415 s` | `0.672` | `0.978` | `0.557` | `0.755` | `—` | `0.177` | `0.088` | `1.834` | `0.307` | `0.121` | `0.886` | `0.0120 / 0.0468` | `223.2/s` |
| **3. Curriculum & PFSP Entry (`101–200`)** | `631k → 1,265k` | `4,106 s` | `0.731` | `0.987` | `0.589` | `0.755` | **`0.765`** | `0.178` | `0.086` | `1.849` | `0.319` | `0.110` | `0.870` | `0.0108 / 0.0403` | `154.4/s` |
| **4. Recovery & Anchor Refreshes (`201–350`)** | `1,265k → 2,217k` | `6,101 s` | `0.689` | `0.978` | `0.525` | `0.726` | `0.719` | `0.185` | `0.115` | `1.838` | `0.399` | `0.114` | `0.878` | `0.0115 / 0.0467` | `156.1/s` |
| **5. Post-Anneal Peak & Best Det (`351–425`)** | `2,217k → 2,693k` | `2,895 s` | `0.715` | `0.979` | `0.611` | `0.754` | `0.683` | `0.196` | `0.110` | `1.902` | `0.346` | `0.080` | `0.878` | `0.0111 / 0.0395` | `164.4/s` |
| **6. Late Stage Under `0.015` Anchor (`426–500`)** | `2,693k → 3,169k` | `2,938 s` | **`0.751`** | **`0.988`** | **`0.660`** | **`0.775`** | `0.720` | `0.194` | `0.105` | `1.938` | `0.340` | `0.092` | `0.872` | `0.0108 / 0.0384` | `162.0/s` |

### 2.2 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Probe

Evaluated via vectorized `VectorBattle(12, 4)` across `24` games per matchup (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults, `0` draws, `0` truncations):

| Opponent | Agent | WR (`W/L/D`) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G | `V_obs` / `V_full` (`Actual`) | Anchored Elo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `Teacher_d0` | `100.0%` (`24/0/0`) | `+2.04` | `2.78` | `0.00%` | `31.3` | `4.5` | `—` | `1169.6` |
| | `v9_bc_init` (`det` / `sto` / `mir`) | `100% / 95.8% / 95.8%` | `+2.04 / +1.71 / +1.75` | `2.81 / 2.82 / 2.80` | `0.00%` | `31.8 / 33.4 / 32.9` | `4.0 / 3.6 / 3.9` | `+.45/+.69 / +.42/+.69 / +.45/+.69` | `1330.9 / 1243.5 / 1364.2` |
| | `v9_best_det` (`upd 400`) (`det`/`sto`/`mir`) | **`100% / 100% / 100%`** | `+2.58 / +1.79 / +2.29` | `2.98 / 2.90 / 2.97` | `0.00%` | `29.1 / 35.0 / 30.4` | `6.2 / 7.0 / 5.9` | `+.54/+.76 / +.50/+.75 / +.54/+.76` | `1382.0 / 1382.0 / 1364.2` |
| | `v9_upd480` (`det` / `sto` / `mir`) | `100% / 95.8% / 100%` | `+2.62 / +1.96 / +2.33` | `2.92 / 2.90 / 2.91` | `0.00%` | `27.1 / 32.2 / 29.1` | `5.9 / 6.5 / 5.8` | `+.55/+.80 / +.52/+.79 / +.53/+.79` | `1364.2 / 1382.0` / **`1518.8`** |
| | `v9_upd500` (`det` / `sto` / `mir`) | **`100% / 100% / 100%`** | `+2.29 / +2.12 / +2.29` | `2.92 / 2.95 / 2.92` | `0.00%` | `29.0 / 30.0 / 30.2` | `5.6 / 5.5 / 5.5` | `+.55/+.79 / +.49/+.77 / +.53/+.79` | `1382.0 / 1330.9` / **`1465.4`** |
| **Scripted** | `Teacher_d0` | `50.0%` (`12/12/0`) | `+0.12` | `2.78` | `0.00%` | `43.3` | `5.4` | `—` | `1169.6` |
| | `v9_bc_init` (`det` / `sto` / `mir`) | `58.3% / 58.3% / 62.5%` | `+0.29 / +0.04 / +0.25` | `2.84 / 2.87 / 2.84` | `0.01/0/0%` | `44.6 / 47.2 / 44.2` | `5.1 / 5.9 / 5.2` | `+.22/+.03 (+.17) / +.30/+.11 (+.17) / +.20/+.02 (+.25)` | `1330.9 / 1243.5 / 1364.2` |
| | `v9_best_det` (`upd 400`) (`det`/`sto`/`mir`) | `58.3%` / **`70.8%`** / `66.7%` | `+0.54 / +0.38 / +0.46` | `3.00 / 2.88 / 2.96` | `0.00%` | `46.3 / 40.3 / 44.2` | `10.4 / 8.1 / 9.4` | `+.36/+.27 (+.17) / +.35/+.25 (+.42) / +.34/+.24 (+.33)` | `1382.0 / 1382.0 / 1364.2` |
| | `v9_upd480` (`det` / `sto` / `mir`) | `58.3% / 66.7%` / **`79.2%`** | `+0.29 / +0.46` / **`+0.88`** | `2.99 / 2.99 / 2.94` | `0.00%` | `38.7 / 41.2 / 34.2` | `8.0 / 8.7 / 8.1` | `+.27/+.22 (+.17) / +.30/+.26 (+.33) / +.37/+.30 (+.58)` | `1364.2 / 1382.0` / **`1518.8`** |
| | `v9_upd500` (`det` / `sto` / `mir`) | **`70.8%`** / `62.5%` / **`79.2%`** | `+0.67 / +0.42` / **`+1.12`** | `3.00 / 2.90 / 2.98` | `0.00%` | `36.8 / 40.0 / 35.4` | `7.4 / 8.3 / 7.5` | `+.32/+.28 (+.42) / +.31/+.30 (+.25) / +.31/+.32 (+.58)` | `1382.0 / 1330.9` / **`1465.4`** |
| **Teacher (d=0)** | `v9_bc_init` (`det` / `sto` / `mir`) | `79.2% / 58.3% / 87.5%` | `+0.88 / +0.21 / +1.00` | `2.88 / 2.87 / 2.87` | `0.00%` | `43.1 / 43.1 / 36.6` | `5.6 / 6.3 / 4.9` | `+.36/+.22 (+.58) / +.25/+.19 (+.17) / +.36/+.21 (+.75)` | `1330.9 / 1243.5 / 1364.2` |
| | `v9_best_det` (`upd 400`) (`det`/`sto`/`mir`) | **`91.7%`** / `79.2% / 79.2%` | `+1.08 / +0.83 / +0.96` | `3.03 / 2.94 / 2.98` | `0.00%` | `42.5 / 36.8 / 38.3` | `8.6 / 7.9 / 8.0` | `+.39/+.39 (+.83) / +.35/+.36 (+.58) / +.40/+.40 (+.58)` | `1382.0 / 1382.0 / 1364.2` |
| | `v9_upd480` (`det` / `sto` / `mir`) | `87.5% / 87.5%` / **`95.8%`** | `+1.08 / +1.21` / **`+1.29`** | `3.01 / 3.01 / 2.99` | `0.00%` | `39.7 / 37.7 / 36.0` | `7.9 / 7.1 / 7.2` | `+.41/+.46 (+.75) / +.34/+.40 (+.75) / +.45/+.49 (+.92)` | `1364.2 / 1382.0` / **`1518.8`** |
| | `v9_upd500` (`det` / `sto` / `mir`) | `79.2% / 75.0%` / **`87.5%`** | `+0.88 / +0.79 / +1.17` | `2.99 / 2.98 / 2.98` | `0.01/0/0%` | `38.6 / 35.3 / 35.7` | `7.8 / 7.0 / 7.7` | `+.39/+.47 (+.58) / +.29/+.35 (+.50) / +.41/+.48 (+.75)` | `1382.0 / 1330.9` / **`1465.4`** |
| **Teacher (d=1, 12g)** | `v9_best_det` (`det` / `sto`) | **`91.7%`** (`11/1`) / `75.0%` (`9/3`) | **`+1.17`** / `+0.75` | `3.00 / 2.97` | `0.00%` | `41.2 / 41.6` | `9.1 / 7.1` | `+.45/+.45 (+.83) / +.31/+.32 (+.50)` | `—` |
| | `v9_upd480` (`det` / `sto`) | **`91.7%`** (`11/1`) / `75.0%` (`9/3`) | `+0.83 / +0.58` | `3.03 / 3.06` | `0.00%` | `37.8 / 40.0` | `8.3 / 8.6` | `+.38/+.43 (+.83) / +.29/+.40 (+.50)` | `—` |
| | `v9_upd500` (`det` / `sto`) | `66.7%` (`8/4`) / **`83.3%`** (`10/2`) | `+0.42` / **`+0.92`** | `3.07 / 3.05` | `0.00%` | `39.8 / 40.2` | `9.0 / 7.8` | `+.33/+.43 (+.33) / +.28/+.36 (+.67)` | `—` |

### 2.3 28 Deterministic Tactical Micro-Tests ([`micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `Teacher_d0` | `v9_bc_init` (`det` / `sto`) | `v9_best_det` (`u400`) (`det` / `sto` / `mir`) | `v9_upd480` (`det` / `sto` / `mir`) | `v9_upd500` (`det` / `sto` / `mir`) | `v8_upd490` / `v8_upd500` (`det`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4` | `4/4` / `4/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `4/4` / `4/4` |
| `B_barb_barrel` (4) | `3/4` | `3/4` / `4/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` |
| `C_skeletons_micro` (4) | `4/4` | `4/4` / `4/4` | `4/4` / `4/4` / `4/4` | `4/4` / `4/4` / `4/4` | `4/4` / `4/4` / `4/4` | `4/4` / `4/4` |
| `D_evo_king_discipline` (3) | `3/3` | `3/3` / `3/3` | `2/3` / `2/3` / `2/3` | `2/3` / `2/3` / `2/3` | `2/3` / `2/3` / `2/3` | `3/3` / `2/3` |
| `E_espirit_reset` (3) | `3/3` | `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` |
| `F_hog_eq_offense` (4) | **`4/4`** | **`4/4`** / `3/4` | `1/4` / `1/4` / `1/4` | `1/4` / `1/4` / `1/4` | `1/4` / `2/4` / `1/4` | `2/4` / `2/4` |
| `G_mighty_miner_post2025` (4) | `3/4` | `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `3/4` / `3/4` | `3/4` / `2/4` / `3/4` | `3/4` / `1/4` |
| `H_dual_ability_economy` (2) | `1/2` | `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` |
| **Total (28)** | **`25/28`** | **`25/28` / `25/28`** | `20/28` / `20/28` / `20/28` | `20/28` / `20/28` / `20/28` | `20/28` / `20/28` / `20/28` | `23/28` / `20/28` |

**Exact Drill Trajectory (`v9_bc_init → v9_best_det / v9_upd480 / v9_upd500`):**
- **`v9_bc_init det` Matched `Teacher_d0` at `25/28`:** `v9_bc_init det` passed **`4/4` `F_hog_eq_offense`** (including `eq_hit_cannon_and_tower` and `eq_spell_finish_low_tower`), `4/4` `A_anti_eq_cannon`, and `3/3` `D_evo_king_discipline`, failing only `barb_barrel_vs_musketeer` (`own_loss=651<=550`), `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control`.
- **Uniform `5`-Drill RL Erosion (`25/28 → 20/28` across `u400`, `u480`, `u500`):** Every RL checkpoint failed the exact same 8 drills (`det` & `det_mir`): `cannon_pull_hog_center` (`own_loss=634<=600`), `barb_barrel_vs_goblin_barrel` (`own_loss=625<=450`), `evo_cannon_barrage_defense` (`own_loss=611<=400`), `hog_bridge_punish_open_lane` (`en_dmg=317–320>=500`), `eq_hit_cannon_and_tower` (`en_dmg=0>=120`), `eq_spell_finish_low_tower` (`en_dmg=0>=120`), `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control`. Unlike `v8_upd500`, `v9_upd500 det` preserved `3/4` `G_mighty_miner_post2025` (`mighty_miner_lane_switch_bomb_vs_swarm` and `mighty_miner_4card_cycle_multi_deploy` both passed in `det`).

### 2.4 Head-to-Head Hog 2.6 EQ Mirror Matches (24 Games Each, Including Cross-Version `v8` & `v7`)

| Matchup | Mode | WR (`W/L/D`) | Crown Diff | Mean Elix (`A / B`) | Cards/G (`A / B`) | Ab/G (`A / B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v9_upd500` vs `v9_bc_init`** | `det` / `sto` | **`70.8%`** (`17/7/0`) / **`70.8%`** (`17/7/0`) | `+0.58 / +0.54` | `3.13 / 2.71` / `3.12 / 2.82` | `42.5 / 45.4` / `48.1 / 50.9` | `8.3 / 4.6` / `8.9 / 4.4` |
| **`v9_upd500` vs `v9_best_det`** | `det` / `sto` | `37.5%` (`9/15/0`) / **`70.8%`** (`17/7/0`) | `-0.17 / +0.42` | `3.09 / 3.01` / `3.05 / 2.95` | `52.0 / 53.2` / `54.6 / 55.9` | `8.9 / 9.6` / `10.0 / 9.1` |
| **`v9_upd500` vs `v9_upd480`** | `det` / `sto` | `37.5%` (`9/15/0`) / `33.3%` (`8/16/0`) | `-0.21 / -0.29` | `3.00 / 3.00` / `3.08 / 2.99` | `45.5 / 45.2` / `48.3 / 48.1` | `7.0 / 7.8` / `8.0 / 9.2` |
| **`v9_best_det` vs `v9_upd480`** | `det` / `sto` | `58.3%` (`14/10/0`) / `66.7%` (`16/8/0`) | `+0.29 / +0.33` | `3.03 / 3.10` / `2.95 / 3.10` | `50.3 / 48.5` / `55.9 / 54.8` | `8.5 / 8.1` / `10.1 / 10.1` |
| **`v9_upd500` vs `v8_upd500`** | `det` / `sto` | `37.5%` (`9/15/0`) / **`62.5%`** (`15/9/0`) | `-0.17 / +0.33` | `3.00 / 2.70` / `2.99 / 2.70` | `46.7 / 47.8` / `52.1 / 53.9` | `7.3 / 5.0` / `8.9 / 6.7` |
| **`v9_upd500` vs `v8_upd490`** | `det` / `sto` | `58.3%` (`14/10/0`) / **`62.5%`** (`15/9/0`) | `+0.21 / +0.29` | `3.03 / 2.66` / `3.05 / 2.69` | `47.0 / 49.0` / `49.9 / 52.3` | `7.4 / 6.1` / `9.0 / 7.1` |
| **`v9_best_det` vs `v8_upd500`** | `det` / `sto` | `50.0%` (`12/12/0`) / **`70.8%`** (`17/7/0`) | `+0.08 / +0.42` | `3.07 / 2.74` / `2.94 / 2.74` | `57.4 / 58.6` / `53.4 / 53.8` | `11.2 / 7.0` / `9.7 / 7.1` |
| **`v9_best_det` vs `v8_upd490`** | `det` / `sto` | `45.8%` (`11/13/0`) / `58.3%` (`14/10/0`) | `0.00 / +0.25` | `3.04 / 2.74` / `3.00 / 2.73` | `61.7 / 62.5` / `59.4 / 60.4` | `11.6 / 8.9` / `11.3 / 9.4` |
| **`v9_best_det` vs `v8_best_det`** | `det` / `sto` | `54.2%` (`13/11/0`) / **`66.7%`** (`16/8/0`) | `+0.08 / +0.38` | `3.09 / 2.83` / `2.95 / 2.74` | `60.3 / 61.2` / `56.4 / 57.5` | `12.5 / 7.0` / `10.9 / 7.7` |
| **`v9_upd500` vs `v7_upd420`** | `det` / `sto` | `45.8%` (`11/13/0`) / `41.7%` (`10/14/0`) | `-0.17 / -0.17` | `3.13 / 2.82` / `3.06 / 2.81` | `47.8 / 43.9` / `47.1 / 43.7` | `7.1 / 9.9` / `8.8 / 10.8` |
| **`v9_best_det` vs `v7_upd420`** | `det` / `sto` | **`50.0%`** (`12/12/0`) / **`58.3%`** (`14/10/0`) | `-0.04 / +0.17` | `3.11 / 2.87` / `3.02 / 2.86` | `54.4 / 48.6` / `52.2 / 47.4` | `9.8 / 11.7` / `9.6 / 11.2` |
| **`v9_best_det` vs `v7_best_det`** | `det` / `sto` | **`58.3%`** (`14/10/0`) / **`54.2%`** (`13/11/0`) | `+0.29 / +0.21` | `3.09 / 2.82` / `3.02 / 2.83` | `53.0 / 47.1` / `48.8 / 45.0` | `10.2 / 10.8` / `9.6 / 9.6` |

*(Zero faults and `0.00%` `@10` elixir freeze across all `576` H2H mirror games. Notice `v9` holds `~3.00–3.13` mean elixir vs `v8`'s `2.66–2.83` and `v7`'s `2.81–2.87`, eliminating `v8`'s over-cycling deficit and recovering `+25–33 pp` H2H against `v7`!)*

---

## 3. Stage-by-Stage Learning & Behavioral Forensics

### 3.1 Fixed-Probe Card Preferences, Spatial Decomposition, Mirror TV, & Live 300-Play Rollouts

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent`, `tile_H`) on Shared 400-Step Probe & 300-Play Live `det` Rollout vs `ScriptedBot`

| Card (Hog 2.6 EQ) | `v9_bc_init` `P` (`Cent, H_tl`) | `v9_best_det` (`u400`) `P` (`Cent, H_tl`) | `v9_upd480` `P` (`Cent, H_tl`) | `v9_upd500` `P` (`Cent, H_tl`) | Live `det` Plays (`T` / `bc` / `u400` / `u480` / `u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MightyMiner`** | `0.121 (-1.04, 0.67)` | **`0.681 (+1.88, 1.19)`** | **`0.618 (+1.71, 1.34)`** | **`0.678 (+2.07, 1.46)`** | `28 / 26 / 53 / 50 / 54` |
| **`ElectroSpirit`** | `0.355 (+0.45, 0.75)` | `0.346 (+0.13, 1.95)` | `0.372 (+0.18, 2.07)` | `0.364 (+0.17, 1.88)` | `52 / 51 / 60 / 58 / 57` |
| **`BarbLog`** | `0.332 (-0.16, 1.19)` | `0.375 (+0.11, 1.82)` | `0.329 (-0.02, 1.77)` | `0.310 (-0.16, 1.63)` | `31 / 26 / 45 / 33 / 29` |
| **`Skeletons`** | `0.595 (+2.01, 0.56)` | `0.330 (+0.19, 1.50)` | `0.276 (-0.02, 1.67)` | `0.303 (+0.06, 1.49)` | `51 / 53 / 57 / 60 / 59` |
| **`Firecracker`** | `0.170 (-0.70, 0.81)` | `0.256 (+0.11, 1.76)` | `0.320 (+0.40, 1.52)` | `0.294 (+0.38, 1.56)` | `25 / 29 / 51 / 57 / 57` |
| **`Cannon`** | `0.308 (-0.09, 0.76)` | `0.166 (-1.00, 0.99)` | `0.180 (-1.01, 1.06)` | `0.198 (-0.97, 1.02)` | `33 / 40 / 25 /` **`13 / 11`** |
| **`Earthquake`** | **`0.609 (+1.10, 0.99)`** | `0.122 (-1.16, 1.10)` | `0.131 (-1.31, 1.56)` | **`0.129 (-1.32, 1.52)`** | `48 / 47 /` **`0 / 0 / 0`** |
| **`HogRider`** | **`0.895 (+3.24, 0.48)`** | `0.025 (-1.74, 0.59)` | `0.029 (-1.85, 0.48)` | `0.023 (-2.15, 0.43)` | `32 / 28 /` **`9`** `/ 29 /` **`33`** |

*Hand slot balance `[s0, s1, s2, s3]` in live 300-play `det` rollouts:* `Teacher_d0 = [94, 65, 68, 73]`, `v9_bc_init = [56, 106, 53, 85]`, `v9_best_det = [49, 111, 63, 77]`, `v9_upd480 = [82, 108, 77, 33]`, `v9_upd500 = [72, 72, 100, 56]`.

#### `P(PLAY)` by Elixir Bucket, Threat Responsiveness, Spatial Decomposition, Mirror TV, & `AB0`

| Checkpoint | `[0,3)` | `[3,5)` | `[5,7)` | `[7,9)` | `threat_Y` / `threat_N` | `P(AB0\|leg)` | `conv/prior/tot std` | `top1_p` / `H_tl` | `mir_tv (T / S / Tl)` | `Left%` (live) | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v9_bc_init`** | `0.178` | `0.229` | `0.277` | `0.296` | `.656 / .105` | `0.204` | `5.82 / 2.39 / 6.20` | **`0.646 / 0.968`** | `(.003, .017, .232)` | `59.3%` | `37 / 94.6% / 18.5 / 0.0%` |
| **`v9_best_det`** | `0.177` | `0.339` | `0.403` | `0.466` | `.635 / .199` | `0.108` | `1.87 / 2.14 / 2.85` | `0.477 / 1.811` | `(.006, .009, .261)` | `38.3%` | `71 / 91.5% / 18.2 / 0.0%` |
| **`v9_upd480`** | `0.167` | `0.284` | `0.269` | `0.217` | `.594 / .140` | `0.104` | `2.12 / 2.22 / 3.12` | `0.452 / 1.881` | `(.006, .009, .277)` | `55.3%` | `74 / 87.8% / 18.5 / 4.1%` |
| **`v9_upd500`** | `0.169` | `0.284` | `0.276` | `0.160` | `.606 / .135` | `0.064` | **`2.24 / 2.30 / 3.26`** | **`0.475 / 1.785`** | `(.005, .008, .282)` | **`46.3%`** | `71 / 91.5% / 18.3 / 2.8%` |

*(Zero `AB0` duplicate-tick spam across all checkpoints; `AB0` `near_enemy%` jumped to `87.8–91.5%` vs `v8`'s `59.6–82.0%`.)*

#### Placement Geometry Shifts (`mean_row` / `bridge >= 12 %` in 300-Play Live `det` Rollouts)

| Card | `Teacher_d0` | `v9_bc_init` | `v9_best_det` (`u400`) | `v9_upd480` | `v9_upd500` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Cannon`** | `10.03 / 0.0%` | `9.93 / 0.0%` | `10.32 / 0.0%` | `10.38 / 0.0%` | `11.18 / 9.1%` (healthy vs `v7`'s `37.2%`) |
| **`MightyMiner`** | `13.04 / 92.9%` | `11.58 / 69.2%` | `13.32 / 94.3%` | `13.12 / 82.0%` | `12.98 / 75.9%` |
| **`Firecracker`** | `7.52 / 44.0%` | `6.17 / 27.6%` | `10.39 / 15.7%` | `11.07 / 22.8%` | **`11.53 / 35.1%`** (cleaner than `v8`'s `48.6%`) |
| **`HogRider`** | `14.00 / 100%` | `14.00 / 100%` | `14.67 / 100%` (`n=9`) | `14.00 / 100%` | `14.00 / 100%` (`n=33`) |
| **`Earthquake`** | `22.12 / 97.9%` | `21.89 / 97.9%` | `— (n=0)` | `— (n=0)` | `— (n=0)` |

### 3.2 Stage-by-Stage Progression (`Stage 0 → Stage 6`)

1. **Stage 0 — Expanded BC Warm-Start (`upd 0`):**
   - Raising `bc_warmstart` to `300` raw / `600` mirrored episodes across `12` epochs cut `bc_final_loss` from `v8`'s `0.7815` down to `0.5496` (`tile_nll: 0.415 → 0.228`). `v9_bc_init det` jumped `+126.8` Elo over `v8_bc_init` (`1204.1 → 1330.9`), passed **`25/28` micro-tests** (`4/4` `F_hog_eq_offense`), played `47/300` live `Earthquake`s and `40/300` `Cannon`s, and maintained crisp spatial precision (`H_tile = 0.968`, `conv_std = 5.82`, `top1_p = 0.646`).
2. **Stage 1 — Early Stabilization (`upd 1–50`, `0k → 315k` steps):**
   - DDP ran at `241.7/s` (`1,304 s`). Under `logit_mse`, `mir_kl` fell cleanly `0.576 → 0.118` while `h_tile` rose only to `1.782` (already staying well below `v8`'s `1.916`). `det_eval @ upd 50` (`0.62 / 0.81`, `detMean=0.72`) triggered the **first `anchor_refresh`** (`bc_kl 0.409 → 0.178`).
3. **Stage 2 — Pre-Curriculum Drift (`upd 51–100`, `315k → 631k` steps):**
   - `wr100_scripted` rose `0.530 → 0.557` and `wr100_search_d0` hit `0.755`. `det_eval @ upd 75` (`detMean=0.78`) set the improvement flag so `upd 100` (`0.75 / 0.75`) triggered the **second `anchor_refresh`** (`bc_kl 0.414 → 0.139`), locking early `slot_head` drift (`Earthquake`/`Cannon` suppression) partway into `anchor_model`.
4. **Stage 3 — Curriculum & PFSP Entry (`upd 101–200`, `631k → 1,265k` steps):**
   - Entering `search_d0 35% + self_snapshot 25%` slowed throughput `223/s → 154/s`. Unlike `v8` (which dipped at `upd 200`), `v9` surged early: `win_rate_100` peaked at **`0.860`** (`upd 155`), `wr100_self_snapshot` averaged **`0.765`** (`0.83` at `upd 200`), and `det_eval @ upd 175` (`detMean=0.81`) led to the **third `anchor_refresh`** at `upd 200` (`bc_kl 0.542 → 0.208`).
5. **Stage 4 — Mid-Run Pullback & Recovery (`upd 201–350`, `1,265k → 2,217k` steps):**
   - As `bc_kl_coef` annealed `0.030 → 0.015`, `wr100_scripted` dipped briefly to `0.525` (`detMean=0.56` at `upd 325`) before rebounding (`wr100 = 0.780` at `upd 350`). Notice `h_tile` remained rock-steady at **`1.838`** (zero spatial collapse!).
6. **Stage 5 — Post-Anneal Peak & `best_det` (`upd 351–425`, `2,217k → 2,693k` steps):**
   - With `bc_kl_coef = 0.015`, `upd 400` swept **`detS=0.88, detT=0.88` (`detMean=0.88`, `detMin=0.88`)**, locking `best_det.pt` and triggering the **fourth `anchor_refresh`** (`bc_kl 0.418 → 0.139`). `v9_best_det` beat `SearchTeacher(d=1)` **`91.7%`** (`det`) and defeated `v7_best_det` (`58.3%`) and `v7_upd420` (`50.0%–58.3%`), **but** had already dropped `Earthquake` to `0/300` live plays and `HogRider` to `9/300` live plays (`58.3%` `det` vs `ScriptedBot`).
7. **Stage 6 — Late Stage Under `0.015` Anchor (`upd 426–500`, `2,693k → 3,169k` steps):**
   - Training WR stayed strong (`0.751` mean `WR100`, `0.660` mean `WR_S`, peaking at `0.72` `WR_S` / `0.87` `WR_T` at `upd 473–480`). `v9_upd480` achieved **`1518.8` `det_mir` Elo** (`79.2%` Scripted, `95.8%` Teacher_d0, `91.7%` `det` vs Teacher_d1), and `v9_upd500` reached **`70.8%` `det` / `79.2%` `det_mir`** vs `ScriptedBot` (`1465.4` `det_mir` Elo), restored `HogRider` to `33/300` live plays, and held **`H_tile = 1.759`** (`conv_std = 2.24`). However, `Cannon` slid to `11/300`, `Earthquake` stayed at `0/300`, `mir_tv_tile` drifted to `0.282`, and `micro_tests` stayed stuck at `20/28`.

### 3.3 Full-Match Deterministic Replay Forensics ([`runs/replays/`](../runs/replays/))

| Replay (`decision_ticks=10, fast_chain=1`) | Matchup | Outcome (`Time`) | Plays / `AB0` | Mean Elix (`@10%`) | `Left%` | Card Breakdown (`Hog`, `EQ`, `MM`, `FC`, `Can`, `Log`, `Sk`, `ES`) | `v_obs` (`start → end`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| [`kaggle_v9_smoke_upd500_vs_scripted_s10000`](../runs/replays/kaggle_v9_smoke_upd500_vs_scripted_s10000.analysis.json) | `v9_u500` vs `hog_26_musk` (`10000`) | **2–0 W** (`184.1s`) | `39` / `8` | `3.03` (`0.0%`) | `43.6%` | `Hog 2,` **`EQ 0`**, `MM 5, FC 7, Can 4, Log 5, Sk 8, ES 8` | `+0.287 → +0.917` |
| [`kaggle_v9_smoke_upd500_vs_scripted_s10001`](../runs/replays/kaggle_v9_smoke_upd500_vs_scripted_s10001.analysis.json) | `v9_u500` vs `xbow_30` (`10001`) | **1–0 W** (`184.1s`) | `36` / `9` | `2.99` (`0.0%`) | `41.7%` | `Hog 3,` **`EQ 0`**, `MM 7, FC 6, Can 1, Log 5, Sk 7, ES 7` | `+0.287 → +0.808` |
| [`kaggle_v9_smoke_best_det_vs_scripted_s10000`](../runs/replays/kaggle_v9_smoke_best_det_vs_scripted_s10000.analysis.json) | `v9_u400` vs `hog_26_musk` (`10000`) | **2–1 W** (`184.1s`) | `38` / `10` | `3.23` (`0.0%`) | `39.5%` | `Hog 1,` **`EQ 0`**, `MM 8, FC 6, Can 2, Log 6, Sk 7, ES 8` | `+0.234 → +0.862` |
| [`kaggle_v9_smoke_upd500_vs_teacher`](../runs/replays/kaggle_v9_smoke_upd500_vs_teacher.analysis.json) | `v9_u500` vs `Teacher_d0` (`10000`) | **1–0 W** (`287.8s`) | `70` / `17` | `3.28` (`0.0%`) | `42.9%` | `Hog 7,` **`EQ 0`**, `MM 14, FC 14, Can 2, Log 5, Sk 14, ES 14` | `+0.287 → +0.771` |

`v9_upd500` swept **4–0** across all deterministic replay benchmarks (`0` faults, `0.0%` `@10` elixir, balanced `39.5%–43.6%` left-lane usage, `~3.0–3.3` elixir discipline), including a `287.8 s` overtime grind victory (`1–0`, `7` HogRiders, `17` `AB0`s) against `SearchTeacher(d=0)` — yet **`Earthquake = 0`** across all `183` card plays in all `4` matches.

---

## 4. Detailed Root-Cause Diagnosis & Weight Drift

### Cause 1 — Why `logit_mse` Cured Spatial Blur (`H_tile = 1.79`), Yet `mir_tv_tile` Stayed `0.282` (`+154.6` Elo `det_mir` Boost)
- **Exact mechanism ([`training/ppo_learner.py:1848-1865`](../training/ppo_learner.py#L1848-L1865), [`2017-2088`](../training/ppo_learner.py#L2017-L2088)):**
  1. **Blur solved:** Switching `mirror_kl_tile_mode` to `_masked_centered_logit_mse` (`0.5 * mean((c_cur - c_mir)^2)`) eliminated mode-covering probability smearing. `H_tile` dropped from `v8`'s **`3.376`** (`3.312` logged) to **`1.785`** (`1.759` logged), and `conv_std` recovered to `2.24` (`top1_p = 0.475` vs `v8`'s `0.272`).
  2. **Why symmetry still leaked (`mir_tv_tile = 0.282`):** In [`scripts/kaggle_kernel/train_royaleengine.py:179-184`](../scripts/kaggle_kernel/train_royaleengine.py#L179-L184), 2x T4 DDP halved `num_minibatches` from `4 → 2` (`n_mb = 2`). With `mirror_kl_mb_stride = 2` (`(epoch_idx * n_mb + mb_idx) % 2 == 0`), **`apply_mir_kl` ONLY fired on `mb_idx == 0` and NEVER on `mb_idx == 1` in all 3 epochs**. Every single epoch ended with an unconstrained PPO update (`mb_idx == 1`) that broke tile symmetry, while the `mb_idx == 0` penalty weight `mirror_kl_coef * mirror_kl_tile_weight = 0.08 * 0.25 = 0.02` was `30×` smaller than `pg_tile_weight = 0.60`. That residual asymmetry (`0.261–0.282`) is directly why test-time `mirror_average` (`det_mir`) jumped **`+154.6` Elo** at `upd 480` and **`+83.4` Elo** at `upd 500`.

### Cause 2 — Why `Earthquake` Still Died (`0/300` Live Plays) & `Cannon` Eroded (`40 → 11`) Despite `25/28` `bc_init`
- **Why `slot_uniform_kl=0.025 + slot_logit_l2=0.002` fixed `HogRider` (`33` plays) & `v7` H2H (`50–58%`), but NOT `Earthquake`:**
  1. **Card-blind compression:** On the 400-step probe, `slot_logit_l2_coef = 0.002` + `slot_uniform_kl_coef = 0.025` successfully compressed centered slot logits from `v8`'s `9.15` spread down to **`4.22`** (`MightyMiner +2.07`, `Firecracker +0.38`, `ElectroSpirit +0.17`, `Skeletons +0.06`, `BarbLog -0.16`, `Cannon -0.97`, `Earthquake -1.32`, `HogRider -2.15`). Because `HogRider` has unique bridge-push timing when `MightyMiner`/`Firecracker` aren't prioritized or legal, `HogRider` recovered to `33/300` live plays at `upd 500`.
  2. **Why `Earthquake` (`-1.32`) and `Cannon` (`-0.97`) lose GAE advantage in PPO ([`training/reward.py:230-237`](../training/reward.py#L230-L237)):** `Earthquake` costs `3` elixir immediately, leaves **zero** unit on the board, and under `beta_hp = 0.30` yields tiny immediate shaping (`~0.02` potential delta on a Princess tower) while the opponent spends their `3`-elixir lead on a counterpush. Meanwhile `MightyMiner` (`+2.07`) and `Firecracker` (`+0.38`) remain on the board, defend, and generate sustained HP swings. Under deterministic `argmax`, `Earthquake` loses whenever any higher-ranked card (`MM`, `FC`, `ES`, `Sk`, `Log`, `Cannon`) is legal in hand (`0/300` plays).
  3. **4x `anchor_refresh` erased `93.75%` of `bc_init` ([`training/ppo_learner.py:1119-1137`](../training/ppo_learner.py#L1119-L1137)):** Because `_maybe_refresh_anchor` gates solely on `det_mean_wr` (general win rate, not micro-tests or card balance) and overwrites `anchor_model = 0.5 * anchor_model + 0.5 * model`, refreshing at `upd 50, 100, 200, 400` left only **`(0.5)^4 = 6.25%`** of `bc_init`'s weights in `anchor_model`! Once PPO depressed `Earthquake` and `Cannon` in Stages 1–2, every refresh **baked that suppression into the KL anchor**, permanently locking out `eq_hit_cannon_and_tower`, `eq_spell_finish_low_tower`, `cannon_pull_hog_center`, and `evo_cannon_barrage_defense` (`25/28 → 20/28`).

### Cause 3 — `v9` Wins to Lock In (And Why `642k` Capacity Is Now Limiting)
- **What `v9` proved:** (1) `logit_mse` cleanly eliminates spatial blur (`H_tile = 1.79` vs `v8`'s `3.38`), (2) `bc_warmstart` (`300 eps / 12 epochs`) yields a `1330.9`-Elo, `25/28`-drill initialization, (3) `slot_logit_l2 = 0.002 + slot_uniform_kl = 0.025` prevents `v8`'s `9.15`-logit runaway, cures `v8`'s over-cycling (`mean_elix 2.98–3.13`), and restores H2H parity/wins vs `v7` (`50.0%–58.3%`), and (4) `det_mean_wr` over `16` eps picked a genuinely stronger `best_det` (`upd 400`: `91.7%` vs `Teacher_d1`, `50–58%` vs `v7`, `50–71%` vs `v8`) than `v8`'s noisy `upd 375`.
- **Remaining capacity & variance bottleneck:** Holding `25` meta-deck matchups (`79.2%` `det_mir` vs `ScriptedBot`) *and* rare tactical drills (`Cannon` center pulls, `Evo Cannon` barrages, `EQ` finishes) inside `642k` params (`channels=48, gru=128`) forces PPO to trade rare card utilities (`Cannon 40 → 11`, `EQ 47 → 0`) for general troop efficiency, amplifying `det-vs-sto` sensitivity (`±8–17 pp`).

### Module Parameter Drift & Adam Diagnostics (`bc_init → upd 400 (best_det) → upd 480 → upd 500`)

| Module Group | Params | `bc_init` Norm | Drift `bc→400` | Drift `bc→480` | Drift `bc→500` | Drift `400→500` | Adam `grad_rms` (`u500`) | Audit Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `encoders` | `92,036` | `28.832` | `9.65%` | `10.17%` | `10.25%` | `3.12%` | `0.001041` | Healthy & stable |
| `spatial_stem` | `25,824` | `10.614` | `14.77%` | `15.68%` | `15.94%` | **`5.10%`** | `0.001916` | Controlled adaptation (down from `v8`'s `19.31%`) |
| `res_blocks` | `153,216` | `28.909` | `17.60%` | `18.19%` | `18.25%` | **`4.95%`** | `0.000851` | Steady spatial trunk evolution |
| `gru` | `197,376` | `33.795` | `15.09%` | `15.67%` | `15.79%` | `4.46%` | `0.000615` | Clean temporal memory |
| `head_type` | `13,828` | `15.289` | `8.63%` | `9.26%` | `9.19%` | `1.94%` | `0.000504` | Calibrated gating (`0.00–0.01%` @10 freeze) |
| `head_slot` | `23,617` | `14.421` | `17.65%` | `18.51%` | **`18.47%`** | `3.93%` | `0.001471` | Curbed from `v8`'s `22.98%`, yet `EQ -1.32` still suppressed |
| `head_tile_conv` | `20,425` | `13.414` | `14.64%` | `15.05%` | `15.13%` | `3.65%` | **`0.004790`** | Sharp & unblurred (`conv_std = 2.24`) under `logit_mse` |
| `head_tile_prior` | `1,852` | `9.143` | `5.53%` | `5.46%` | `5.40%` | `1.57%` | `0.004335` | Stable symmetric prior (`prior_std = 2.30`) |
| `critic_v_full` | `40,401` | `22.456` | `14.20%` | `14.91%` | `15.01%` | `2.75%` | `0.000117` | Tightly calibrated (`EV = 0.83–0.93`) |
| `critic_v_obs` | `33,409` | `18.874` | `17.96%` | `18.40%` | `18.55%` | `3.03%` | `0.000192` | Healthy (`vo_loss 0.024–0.055`) |

---

## 5. Actionable Improvement Plan (`v10` Smoke Gate → `2.42M` Full-Scale)

### Priority 0 — Close Residual Mirror Asymmetry (`mir_tv_tile: 0.282 → < 0.08`)
1. **Fix `mirror_kl_mb_stride` & `logit_mse` Weighting ([`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`training/ppo_learner.py`](../training/ppo_learner.py)):**
   - Set `mirror_kl_mb_stride: 1` (since `n_mb = 2` on 2x T4 DDP caused `mb_stride: 2` to skip `mb_idx == 1` on every epoch!) and raise `mirror_kl_coef: 0.08 → 0.12`, `mirror_kl_tile_weight: 0.25 → 0.50` (`0.06` effective weight — completely safe now that `_masked_centered_logit_mse` preserves `H_tile ≈ 1.8`).
   - Also check `mir_hx` drift: zeroing or averaging `mir_hx0` and enforcing `mirror_kl` on every minibatch guarantees `mb_idx == 1` cannot undo symmetry, closing the `+83–155` Elo `det-vs-det_mir` gap.

### Priority 1 — Revive `Earthquake` (`0 → 25+` Live Plays) & Preserve `25/28` Tactical Drills
1. **Dual / Frozen-Floor KL Anchor (Stop Overwriting `93.75%` of `bc_init`):**
   - Keep a permanent **`frozen_bc_kl_coef: 0.015`** against `bc_init.pt` (which already passes `25/28` drills and `47` live `EQ` plays!) alongside or replacing the `0.5/0.5` `anchor_refresh`, **or** slow `anchor_refresh` to `0.85 * anc + 0.15 * cur` with `anchor_refresh_interval: 100` so `bc_init`'s spell/building skills (`Earthquake`, `Cannon`) are never wiped out.
2. **Prevent `Earthquake` & `Cannon` PPO Starvation:**
   - Raise `slot_logit_l2_coef: 0.002 → 0.006` and `slot_uniform_kl_coef: 0.025 → 0.030` (on `slot_logits` / `slot_head`) so `MightyMiner` (`+2.07`) cannot sit `3.4` logits above `Earthquake` (`-1.32`).
   - Optionally mix **10% `SearchTeacher(d=0)` BC replay batches** (`bc_aux_coef`) during PPO or increase `beta_hp: 0.30 → 0.40` so immediate spell chip damage (`Earthquake` on tower + Cannon) and defensive building holds (`Cannon` vs Hog) retain positive GAE credit.

### Priority 2 — Scale to `configs/phase1_default.yaml` (`2.42M` Params) Once `v10` Smoke Passes
- Run a fast **250–300 update `v10` smoke verification (`~2.8 h` on 2x T4 DDP)** confirming all 9 gates pass (`mir_tv_tile < 0.08`, `Earthquake >= 20/300` live plays, `Micro-Tests >= 25/28`, `Det-vs-Sto Gap < 5 pp`), then immediately promote to [`configs/phase1_default.yaml`](../configs/phase1_default.yaml) (`channels=96, gru_dim=256, 6 blocks`, `2.42M` params) to remove compact-model capacity bottlenecks.

### Summary `v9 → v10 / Full-Scale` Diff Table

| Parameter / Fix | `v9` (`phase1_smoke`) | Proposed `v10` / `phase1_default` | Target Metric / Fix |
| :--- | :---: | :---: | :--- |
| `mirror_kl` cadence & strength | `logit_mse`, `coef=0.08`, `tile_w=0.25`, **`mb_stride=2`** | **`mb_stride=1`**, **`coef=0.12`**, **`tile_w=0.50`** (`epochs=0`) | Fixes skipped `mb_idx=1`; cuts `mir_tv_tile` `0.282 → < 0.08` |
| Anchor retention | `0.5 * anc + 0.5 * cur` every `50` upd (`93.75%` erased) | **Frozen `bc_init` KL (`0.015`)** + `0.85/0.15` refresh @ `100` | Preserves `bc_init`'s `25/28` drills (`EQ` + `Cannon` pulls) |
| `slot_logit_l2_coef` / `slot_uniform_kl` | `0.002` / `0.025` | **`0.006`** / **`0.030`** (+ optional `10%` teacher BC aux) | Lifts `EQ` from `-1.32` (`0` live) to `>= 20/300` live plays |
| `beta_hp` & `pg_slot_weight` | `0.30` / `1.2` | **`0.40`** / **`1.0`** | Reduces GAE bias against `3`-elixir spells & buildings |
| Model Scale (`phase1_default.yaml`) | `642k` (`channels=48, gru=128`) | **`2.42M` (`channels=96, gru=256`, `6` blocks)** after `v10` gate | Resolves capacity tradeoff & `det-vs-sto` variance (`< 5 pp`) |

---

## 6. Continue Training vs. Start a New Round Decision

### Quantitative Option Comparison

| Option | Starting Weights | Expected Outcome | Critical Assessment / Verdict |
| :--- | :--- | :--- | :--- |
| **A1. Continue from `v9_upd500`** | `latest.pt` (`642k`, `upd 500`, `1382.0 det / 1465.4 mir` Elo) | **Poor** | `lr` is annealed to `1e-4`, `anchor_model` already lost `93.75%` of `bc_init`, `Earthquake` is extinct in live `det` play (`0/300`, `-1.32` logit), `Cannon` fell to `11/300`, micro-tests sit at `20/28`, and `mir_tv_tile = 0.282`. Resuming cannot revive `Earthquake` or `25/28` drills against a drifted anchor. **Do NOT resume `upd 500`.** |
| **A2. Continue from `v9_upd480` or `v9_best_det`** | `upd 480` (`1518.8 mir`, `79.2%` Scripted) or `upd 400` (`91.7%` vs `Teacher_d1`, `50–58%` vs `v7`) | **Limited (`~1400–1520` Elo)** | Useful as **interim `642k` inference checkpoints** (`v9_upd480` with `mirror_average=True` at `1518.8` Elo, or `v9_best_det` for `det` vs `Teacher_d1`), **but** both still have **`0/300` live `Earthquake` plays**, `20/28` micro-tests, `mir_tv_tile = 0.261–0.277`, and `642k` weights cannot transfer to `2.42M` `phase1_default`. |
| **B. Start a New `v10` Round From Scratch** | Fresh `bc_init` (`25/28`, `1330.9` Elo) + `mb_stride=1` `logit_mse` + frozen `bc_init` KL + `slot_logit_l2=0.006` | **High (`>= 75%` Scripted, `< 5 pp` gap, `>= 25/28` drills, `EQ >= 20` plays, `mir_tv_tl < 0.08`)** | **Recommended.** Locks in `v9`'s breakthroughs (`logit_mse` `H_tile=1.79`, `1330.9`-Elo `bc_init`, `50–58%` H2H vs `v7`) while fixing `mb_stride=2` symmetry leakage and `anchor_refresh` `Earthquake`/`Cannon` erasure from `upd 0`, before promoting to `2.42M` `phase1_default`. |

### Final Decision: **START A NEW ROUND FROM SCRATCH (Do NOT Continue `v9`)**

1. **Do NOT continue training `v9_upd500`, `v9_upd480`, or `v9_best_det`:** Although `v9` cured `v8`'s spatial blur (`H_tile: 3.38 → 1.79`), elevated `v9_bc_init` to `1330.9` Elo (`25/28` drills), and eliminated `v8`'s H2H deficit against `v7`, `mb_stride=2` on 2-minibatch DDP left `mir_tv_tile = 0.282` (`+83–155` Elo `det_mir` gap) and `4×` `anchor_refresh` wiped out `93.75%` of `bc_init`, leaving `Earthquake` at `0/300` live plays and micro-tests at `20/28`. *(If an immediate `642k` inference checkpoint is needed before `v10`, deploy **`v9_upd480` with `mirror_average=True`** [`1518.8` Elo, `79.2%` vs `ScriptedBot`, `95.8%` vs `Teacher_d0`].)*
2. **Recommended path — Start a fresh `v10` run from `Stage 0` with Priority 0 + Priority 1 fixes:**
   - Set `mirror_kl_mb_stride: 1`, `mirror_kl_coef: 0.12`, `mirror_kl_tile_weight: 0.50` (`logit_mse`) so every minibatch enforces symmetry (`mir_tv_tile < 0.08` without spatial blur).
   - Pin a frozen `bc_init` KL floor (`0.015`) alongside stronger `slot_logit_l2_coef: 0.006` / `slot_uniform_kl_coef: 0.030` (and `beta_hp: 0.40`) so `Earthquake` (`47` live plays in `bc_init`) and `Cannon` (`40` plays) survive PPO and keep micro-tests `>= 25/28`.
   - Validate all 9 gates in a **250–300 update `v10` smoke run (`~3 h` on 2x T4 DDP)**, then scale immediately to **`configs/phase1_default.yaml` (`2.42M` params)** on 2x T4 DDP.
