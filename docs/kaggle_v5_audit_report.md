# RoyaleEngine Kaggle `phase1_smoke_v5` Audit & Policy Improvement Report

**Date:** 2026-12-06  
**Audited Run:** `phase1_smoke_v5` (git commit `b53b363`, Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json), Nvidia Tesla T4)  
**Comparison Baselines:** `phase1_smoke_v3` (Kaggle v6), `phase1_smoke_v4` (Kaggle v8, commit `c6a0eb4`), `SearchTeacher(depth=0)`  
**Model Preset:** Compact `DilatedResNetGRU` (`564,296` trainable parameters; 32 envs / 4 threads, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `500 / 500` updates · `2,089,398` env steps · `8,376.45 s` (`2.33 h`) · `~245–252` decisions/s  

---

## Executive Summary

**Telemetry & Artifact Status:** Kaggle kernel versions 9 and 10 ended with status `CANCEL_ACKNOWLEDGED` and returned empty logs/files via the Kaggle API. However, [checkpoint_sync.py](../infra/checkpoint_sync.py) synced **4 intact `v5` checkpoints** to Hugging Face (`misterissac/royaleengine-ckpts`, prefix `royaleengine/smoke_v5`) covering early, peak, late, and final training: `upd 10` (`41,740` steps), `upd 50` (`208,746` steps), `upd 470` (`1,964,103` steps), and `upd 500` (`2,089,398` steps), alongside full 500-update logs from `v3` (Kaggle v6) and `v4` (Kaggle v8) and existing `crforge` replay analyses under [runs/replays/](../runs/replays/).

**Headline Verdict:** Introducing `SearchTeacher(depth=0)` BC warm-start, BC-KL anchoring, left-right mirror augmentation, and mixed-opponent PPO in `v5` delivered a **major breakthrough over `v4`**:
- `v4_upd500` collapsed into near-total greedy `WAIT` paralysis (`1 / 28` micro-tests, `0.0%` deterministic win rate across `0 / 24` vs Random, Scripted, and Teacher, `82.9%–91.9%` of ticks spent at 10 elixir).
- `v5_upd050` reached **`25 / 28` (`89.3%`)** on [micro_tests.py](../eval/micro_tests.py), **`95.8%`** (`23W/1L`) vs Random, **`50.0%`** (`12W/12L`) vs `ScriptedBot`, **`75.0%`** stochastic (`18W/6L`) vs `SearchTeacher(depth=0)`, and **`79.2%`** deterministic (`75.0%` stochastic) head-to-head over `v5_upd010`.

**However, between updates 50 and 500, `v5` suffered a severe late-stage policy regression:**
1. **Steady Collapse vs Competent Opponents:** Training `wr100_scripted` dropped monotonically across all four synced checkpoints (**`46.7%` → `38.0%` → `29.0%` → `23.0%`**). On our 24-game multi-deck gauntlet, deterministic win rate vs `ScriptedBot` plunged from **`54.2%`** (`upd 10`) and **`50.0%`** (`upd 50`) to **`12.5%`** (`upd 470`) and **`33.3%`** (`upd 500`), while micro-test pass rate fell from **`25 / 28`** (`upd 50`) to **`20 / 28`** (`upd 470`) and **`21 / 28`** (`upd 500`).
2. **High-Elixir Freeze Inversion:** Evaluated on identical trajectories, `P(PLAY | 9.9–10.1 elixir)` inverted from **`1.00`** (`upd 10`) and **`0.99`** (`upd 50`) down to **`0.13`** (`upd 470`) and **`0.20`** (`upd 500`). Because `ActionHead.greedy()` picks `WAIT` whenever `P(PLAY) < 0.50`, `v5_upd470` froze for up to **41 seconds at 10 elixir** in deterministic replays (`26.4%` ticks at 10 elixir vs `ScriptedBot`), while stochastic mode masked the rot via random draws at a `~2 s` defensive lag.
3. **Bridge-Spam Overfitting, Spell Extinction, & Spatial De-Focusing:** By `upd 500`, `Firecracker` bridge placements jumped from **`13.3%`** (`upd 50`) to **`83.3%`** (`upd 500`), `Earthquake` conditional slot probability collapsed **`0.321 → 0.035`** (vs Random/Scripted), `H_tile` widened by **`+1.0` nat** (`2.43 → 3.43` during training; `1.43 → 2.72` on fixed trajectories), and `CHAMP_ABILITY_0` duplicate-command spam spiked to **`38.7%`** (`upd 470`) / **`28.6%`** (`upd 500`).

---

## 1. Run Configuration & Historical Evolution (`v3 → v4 → v5`)

### 1.1 Historical Context (`v3` and `v4`)

| Run | Kaggle Ver. | Steps / Updates | End `wr100` (Train) | 24-Game Det Gauntlet (R / S / T) | Micro-Tests | Primary Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v3` (`smoke_v3`)** | v6 | `2,054,592` / 500 | `0.55` (vs random) | — | — | `pP=0.67`, `H_tile: 5.45 → 1.12`, plateaued ~55% vs random |
| **`v4` (`smoke_v4`)** | v8 | `2,058,991` / 500 | `0.26` (peak `0.49` @ upd 250) | **`0% / 0% / 0%`** (`0/24` each) | **`1 / 28` (`3.6%`)** | Greedy `WAIT` lock (`pP=0.24 < 0.50`, `@10=82.9%–91.9%`), `mir_tv_tl=0.906` |
| **`v5` (`smoke_v5`)** | v9/v10 (`b53b363`) | `2,089,398` / 500 | `0.81` (`0.89` R / `0.23` S) | **`95.8% / 33.3% / 45.8%`** | **`21 / 28` (`75.0%`)** | Peaked @ `upd 50` (`25/28`), then high-elixir `P(PLAY)` inversion & spatial drift |

In `v4`, `win_rate_100` vs `random_opponent` climbed from `0.33` (`upd 50`) to `0.49` (`upd 250`), then collapsed (`0.35 → 0.46 → 0.39 → 0.38 → 0.26`) as `p_play` fell from `0.528` (`upd 251–300`) to `0.102` (`upd 401–450`) and `0.207` (`upd 451–500`). With `p_play = 0.24` at `upd 500`, `v4_upd500_det` played only `0.1–0.2` cards/game and leaked to `0W/24L` against every opponent.

### 1.2 Exact `v4 → v5` Configuration & Code Changes

From inspecting the saved `train_config` dictionaries in `v4_upd500` and `v5_upd500` alongside [configs/phase1_smoke.yaml](../configs/phase1_smoke.yaml):

| Parameter / Component | `v4` (`c6a0eb4`) | `v5` (`b53b363`) | Intended Effect |
| :--- | :--- | :--- | :--- |
| **BC Warm-Start** | Disabled | `160` raw eps (`320` w/ mirror), `8` epochs, `lr=1e-3`, `random 0.65 / scripted 0.35` | Seed tactical policy & calibrated critics before PPO |
| **BC KL Anchor** | None | `0.05 → 0.005` over `250` updates (`kl_type + 0.5*kl_slot + 0.25*kl_tile`) | Prevent early RL policy collapse |
| **Opponent Mix** | `random` (`1.0`) | `mixed`: `random 0.70`, `scripted 0.20`, `wait 0.10` | Add defense/elixir pressure vs `ScriptedBot` |
| **Mirror Augmentation** | None | `mirror_augment=true` (random 50% L/R flip per seat episode) | Enforce horizontal symmetry ([features/mirror.py](../features/mirror.py)) |
| **Decision Cadence** | `decision_ticks=5` (250 ms) | `decision_ticks=10` (500 ms), `fast_chain_ticks=1`, `max_fast_chain=3` | Longer credit horizon per rollout |
| **Spatial Head & Grad** | `tile_prior_rank=16` (default), `pg_tile=1.0`, `wait_bias=1.0` | `tile_prior_rank=4`, `tile_prior_lr_scale=0.20`, `spatial_grad_scale=0.15`, `pg_tile_weight=0.15`, `pg_type=1.0`, `pg_slot=1.2`, `wait_bias=0.0` | Stabilize spatial head; prevent tile gradient clipping |
| **Entropy & Shaping** | `ent_slot=0.4`, `ent_tile=0.03`, `beta_hp=0.2`, `lambda_leak=0.005`, `gamma=0.999` | `ent_slot=0.15`, `ent_tile=0.015`, `beta_hp=0.3`, `lambda_leak=0.03`, `gamma=0.998` | Stronger tower shaping + 6× higher leak penalty |
| **Minibatches** | `num_minibatches=4` | `num_minibatches=2` | Larger sequence batches per gradient step |

---

## 2. Comprehensive Quantitative Scorecard Across All `v5` Stages

### 2.1 Training-Log Checkpoint Metrics (`royaleengine/smoke_v5` + `v4` Baseline)

| Metric | `v5` `upd 10` | `v5` `upd 50` | `v5` `upd 470` | `v5` `upd 500` | `v4` `upd 500` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`env_steps`** | `41,740` | `208,746` | `1,964,103` | `2,089,398` | `2,058,991` |
| **`elapsed_s` / `steps_per_sec`** | `171.5 s` / `251.8` | `847.9 s` / `245.4` | `7,877.9 s` / `247.2` | `8,376.5 s` / `251.8` | `5,251.1 s` / `387.2` |
| **Adam `optim_steps`** | `68` | `358` | `3,516` | `3,735` | `5,736` |
| **`win_rate_100` (Mixed)** | `0.8557` | **`0.8800`** | `0.8500` | `0.8100` | `0.2600` |
| **`wr100_random`** | `0.9155` | **`0.9400`** | `0.9300` | `0.8900` | — |
| **`wr100_scripted`** | **`0.4667`** | `0.3800` | `0.2900` | `0.2300` | — |
| **`mean_step_reward`** | `+0.00167` | `+0.00185` | `+0.00304` | `+0.00176` | `-0.00058` |
| **`explained_variance` / `v_loss` / `v_obs_loss`** | `0.859` / `0.0113` / `0.0163` | `0.819` / `0.0106` / `0.0135` | `0.788` / `0.0143` / `0.0188` | `0.897` / `0.0113` / `0.0132` | `0.976` / `0.0027` / `0.0151` |
| **`bc_kl` / `bc_kl_coef`** | `0.1826` / `0.0484` | `0.5419` / `0.0411` | `1.4889` / `0.0050` | `1.4828` / `0.0050` | — |
| **`p_play` (Rollout Mean)** | `0.1867` | `0.1901` | `0.1636` | `0.1631` | `0.2408` |
| **`h_type` / `h_slot_multi` / `h_tile`** | `0.074` / `0.140` / `2.460` | `0.147` / `0.314` / `2.429` | `0.245` / `0.259` / `3.256` | `0.318` / `0.328` / `3.434` | `0.540` / — / `1.152` |
| **`approx_kl` `(type, slot, tile)`** | `(.0032, .0099, .0074)` | `(.0032, .0103, .0060)` | `(.0004, .0029, .0023)` | `(.0008, .0031, .0044)` | `(.0003, .0000, .0170)` |
| **`clip_frac` / `clip_tile`** | `0.0205` / `0.0515` | `0.0333` / `0.0612` | `0.0026` / `0.0286` | `0.0067` / `0.0373` | `0.0000` / `0.1230` |
| **`chain_plays / chain_opps`** | `8 / 65` (`12.3%`) | `14 / 89` (`15.7%`) | `36 / 123` (`29.3%`) | `16 / 85` (`18.8%`) | `3 / 10` (`30.0%`) |
| **`lr` (Base Group)** | `0.000296` | `0.000280` | `0.000112` | `0.000100` | `0.000100` |

### 2.2 24-Game Multi-Deck Gauntlet (All Meta Decks, Balanced Seats, `decision_ticks=10`)

Evaluated locally across 24 games per matchup (rotating through [META_OPPONENT_DECKS](../sim/deck_pool.py), alternating seats `0/1`) in both deterministic (`type -> slot -> tile` greedy) and stochastic (sampled) modes:

| Opponent | Agent | WR (W/L/D) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G | `V_obs` / `V_full` (Actual Out) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `SearchTeacher(d=0)` | `95.8%` (`23/1/0`) | `+1.71` | `2.39` | `0.0%` | `34.6` | `5.0` | — |
| | `v5_upd010` (`det` / `sto`) | `95.8%` / **`100.0%`** | `+1.67` / `+2.04` | `2.26` / `2.19` | `0.0%` / `0.0%` | `35.8` / `31.2` | `7.1` / `6.2` | `+0.66`/`+0.63` (`+0.92`) |
| | `v5_upd050` (`det` / `sto`) | `95.8%` / `95.8%` | `+1.79` / `+1.92` | `2.50` / `2.33` | `0.0%` / `0.0%` | `31.0` / `34.8` | `5.4` / `6.1` | `+0.61`/`+0.62` (`+0.92`) |
| | `v5_upd470` (`det` / `sto`) | `91.7%` / `91.7%` | `+1.71` / `+1.50` | `3.76` / `2.56` | `6.3%` / `0.2%` | `26.9` / `33.8` | `8.2` / `8.7` | `+0.59`/`+0.58` (`+0.83`) |
| | `v5_upd500` (`det` / `sto`) | `95.8%` / `87.5%` | `+1.92` / `+1.67` | `3.54` / `2.54` | `1.4%` / `0.0%` | `27.2` / `32.2` | `8.5` / `7.9` | `+0.65`/`+0.64` (`+0.92`) |
| | `v4_upd500` (`det`) | `0.0%` (`0/24/0`) | `-2.71` | `9.84` | **`91.9%`** | `0.1` | `0.0` | `-0.41`/`-0.37` (`-1.00`) |
| **Scripted** | `SearchTeacher(d=0)` | `50.0%` (`12/12/0`) | `+0.04` | `2.38` | `0.0%` | `50.7` | `6.1` | — |
| | `v5_upd010` (`det` / `sto`) | **`54.2%`** / `50.0%` | `-0.12` / `-0.12` | `2.14` / `2.16` | `0.0%` / `0.0%` | `44.0` / `41.8` | `7.2` / `7.4` | `+0.20`/`+0.21` (`+0.08`) |
| | `v5_upd050` (`det` / `sto`) | `50.0%` / `50.0%` | `-0.12` / `-0.25` | `2.71` / `2.35` | `0.9%` / `0.0%` | `39.5` / `42.8` | `6.5` / `7.8` | `+0.21`/`+0.26` (`+0.00`) |
| | `v5_upd470` (`det` / `sto`) | **`12.5%`** / `25.0%` | `-2.00` / `-1.00` | `5.42` / `2.81` | **`26.4%`** / `0.3%` | `15.8` / `36.4` | `5.0` / `9.5` | `-0.01`/`+0.04` (`-0.75`) |
| | `v5_upd500` (`det` / `sto`) | `33.3%` / `33.3%` | `-0.79` / `-0.71` | `4.28` / `2.73` | `5.4%` / `0.1%` | `30.0` / `35.5` | `10.4` / `8.2` | `+0.10`/`+0.11` (`-0.33`) |
| | `v4_upd500` (`det`) | `0.0%` (`0/24/0`) | `-2.67` | `9.76` | **`88.1%`** | `0.2` | `0.0` | `-0.55`/`-0.46` (`-1.00`) |
| **Teacher (d=0)** | `v5_upd010` (`det` / `sto`) | **`58.3%`** / `54.2%` | `+0.21` / `+0.08` | `2.23` / `2.21` | `0.0%` / `0.0%` | `47.6` / `53.0` | `10.7` / `11.4` | `+0.54`/`+0.53` (`+0.17`) |
| | `v5_upd050` (`det` / `sto`) | `41.7%` / **`75.0%`** | `-0.17` / `+0.54` | `2.64` / `2.44` | `0.3%` / `0.0%` | `43.2` / `40.5` | `8.0` / `7.7` | `+0.43`/`+0.45` (`-0.17`) |
| | `v5_upd470` (`det` / `sto`) | `25.0%` / `41.7%` | `-1.04` / `+0.00` | `4.42` / `2.70` | `13.0%` / `0.1%` | `22.1` / `37.2` | `6.6` / `10.9` | `+0.23`/`+0.26` (`-0.50`) |
| | `v5_upd500` (`det` / `sto`) | `45.8%` / `62.5%` | `-0.46` / `+0.08` | `3.85` / `2.69` | `2.5%` / `0.0%` | `30.0` / `37.9` | `10.0` / `9.0` | `+0.33`/`+0.34` (`-0.08`) |
| | `v4_upd500` (`det`) | `0.0%` (`0/24/0`) | `-3.00` | `9.66` | **`82.9%`** | `0.2` | `0.0` | `-0.54`/`-0.46` (`-1.00`) |

### 2.3 28 Deterministic Tactical Micro-Tests ([eval/micro_tests.py](../eval/micro_tests.py))

| Category (Drills) | `Teacher_d0` | `v5_upd010` (`det`/`sto`) | `v5_upd050` (`det`) | `v5_upd470` (`det`) | `v5_upd500` (`det`/`sto`) | `v4_upd500` (`det`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4` | `4/4` / `4/4` | `3/4` | `3/4` | `3/4` / `3/4` | `0/4` |
| `B_barb_barrel` (4) | `3/4` | `3/4` / `2/4` | **`4/4`** | `3/4` | `3/4` / `3/4` | `0/4` |
| `C_skeletons_micro` (4) | `4/4` | `4/4` / `4/4` | `4/4` | **`2/4`** | `3/4` / `4/4` | `1/4` |
| `D_evo_king_discipline` (3) | `3/3` | `3/3` / `3/3` | `3/3` | `3/3` | `3/3` / `2/3` | `0/3` |
| `E_espirit_reset` (3) | `3/3` | `3/3` / `3/3` | `3/3` | `3/3` | `3/3` / `3/3` | `0/3` |
| `F_hog_eq_offense` (4) | `3/4` | `2/4` / `3/4` | `3/4` | **`2/4`** | `2/4` / `2/4` | `0/4` |
| `G_mighty_miner_post2025` (4) | `4/4` | `4/4` / `4/4` | `3/4` | `3/4` | `3/4` / `3/4` | `0/4` |
| `H_dual_ability_economy` (2) | `1/2` | `1/2` / `2/2` | **`2/2`** | `1/2` | `1/2` / `2/2` | `0/2` |
| **Total (28)** | **`25/28 (89.3%)`** | `24/28` / **`25/28`** | **`25/28 (89.3%)`** | **`20/28 (71.4%)`** | `21/28` / `22/28` | **`1/28 (3.6%)`** |

Specific tactical drills lost after early training (`upd 10/50 → upd 470/500`):
- **`cannon_pull_hog_center`** (`PASS` @ upd 10 → `FAIL` @ upd 50, 470, 500 det & sto)
- **`mighty_miner_4card_cycle_multi_deploy`** (`PASS` @ upd 10 → `FAIL` @ upd 50, 470, 500 det & sto)
- **`eq_hit_cannon_and_tower`** (`PASS` @ upd 10, 50 → `FAIL` @ upd 470, 500 det & sto — directly mirrors `Earthquake` slot extinction)
- **`skeletons_kite_pekka_center`** (`PASS` @ upd 10, 50 → `FAIL` @ upd 470, 500 det)
- **`skeletons_block_prince_charge`** (`PASS` @ upd 10, 50 → `FAIL` @ upd 470 det, recovered @ upd 500 det)

### 2.4 Stage-vs-Stage Head-to-Head Matrix (24 Games Each, Swapped Seats)

| Matchup | Deterministic WR (W/L/D) | Det Crown Diff / `@10` | Stochastic WR (W/L/D) | Sto Crown Diff / `@10` |
| :--- | :---: | :---: | :---: | :---: |
| `v5_upd050` vs `v5_upd010` | **`79.2%`** (`19/5/0`) | `+0.71` / `0.0%` | **`75.0%`** (`18/6/0`) | `+0.71` / `0.0%` |
| `v5_upd470` vs `v5_upd010` | `58.3%` (`14/10/0`) | `+0.04` / `8.0%` | `66.7%` (`16/8/0`) | `+0.50` / `0.4%` |
| `v5_upd500` vs `v5_upd010` | `62.5%` (`15/9/0`) | `+0.12` / `3.6%` | **`75.0%`** (`18/6/0`) | `+0.71` / `0.0%` |
| `v5_upd500` vs `v5_upd050` | **`33.3%`** (`8/16/0`) | `-0.75` / `4.1%` | `50.0%` (`12/12/0`) | `-0.08` / `0.1%` |
| `v5_upd500` vs `v5_upd470` | `62.5%` (`15/9/0`) | `+0.42` / `30.6%` | `58.3%` (`14/10/0`) | `+0.21` / `0.0%` |

Under deterministic evaluation (how a real agent is deployed), **`v5_upd050` crushes `v5_upd500` 16–8 (`66.7%`)** while `v5_upd500` beats `v5_upd470` (`62.5%`) primarily because `v5_upd470` froze at 10 elixir for `30.6%` of steps.

---

## 3. Stage-by-Stage Analysis: What the Model Learned & Behavioral Patterns

### 3.1 Cross-Stage Behavioral Telemetry Tables

#### Conditional Card Preference `P(slot = card | card legal & >= 2 slots legal)` (and centered slot logit)
Measured on 8 environments × 180 steps vs `ScriptedBot`:

| Card (Hog 2.6 EQ) | `u010` | `u050` | `u470` | `u500` | Behavioral Shift (`u010 → u500`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `MightyMiner` | `0.721 (+6.08)` | `0.727 (+4.22)` | **`0.820 (+5.94)`** | `0.688 (+4.67)` | Strongest slot preference throughout |
| `HogRider` | `0.233 (+0.53)` | `0.401 (+2.19)` | `0.604 (+4.00)` | **`0.665 (+3.46)`** | **+2.85×** — learned to overcome Teacher's under-use |
| `ElectroSpirit` | `0.568 (+2.14)` | `0.654 (+2.06)` | `0.656 (+2.33)` | `0.648 (+1.82)` | Consistently favored cycle card |
| `Skeletons` | `0.539 (+2.32)` | `0.545 (+2.01)` | `0.521 (+1.97)` | `0.516 (+1.61)` | Stable cycle/distraction card |
| `Firecracker` | `0.559 (+3.72)` | **`0.638 (+3.55)`** | `0.489 (+3.32)` | `0.407 (+2.16)` | Peaked at `u050`, weakened late |
| `Cannon` | `0.133 (-1.52)` | `0.276 (-0.48)` | `0.369 (+0.45)` | **`0.426 (+0.43)`** | Learned defensive building priority (+3.2×) |
| `BarbLog` | `0.043 (-3.88)` | `0.070 (-3.04)` | `0.067 (-3.02)` | `0.101 (-2.29)` | Chronically under-picked small spell |
| `Earthquake` | **`0.321 (-1.13)`** | `0.109 (-1.99)` | **`0.034 (-3.60)`** | **`0.035 (-2.93)`** | **-9.2× collapse** — spell extinction |

#### `P(PLAY)` by Elixir Bucket & Game State on Identical Trajectory States
Evaluated across identical 12-env × 250-step trajectories vs `ScriptedBot` (format: `mean P(PLAY) (% with P >= 0.5)`):

| Stage | `[0, 3)` | `[3, 5)` | `[5, 7)` | `[7, 9)` | `[9, 9.9)` | `[9.9, 10.1)` | `threat_Y` (`e>=4`) | `threat_N` (`e>=4`) | `ahead` / `even` / `behind` | `P(AB0\|legal)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`u010`** | `0.17 (18%)` | `0.48 (48%)` | `0.78 (85%)` | `0.95 (98%)` | **`1.00 (100%)`** | **`1.00 (100%)`** | **`0.942`** | `0.532` | `.736 / .631 / .733` | `0.768` |
| **`u050`** | `0.12 (11%)` | `0.38 (36%)` | `0.57 (53%)` | `0.77 (74%)` | **`0.99 (100%)`** | **`0.99 (100%)`** | **`0.909`** | **`0.303`** | `.545 / .459 / .620` | **`0.925`** |
| **`u470`** | `0.04 (3%)` | `0.17 (12%)` | `0.16 (6%)` | `0.36 (26%)` | **`0.17 (0%)`** | **`0.13 (0%)`** | **`0.264`** | `0.160` | `.187 / .289 / .149` | `0.640` |
| **`u500`** | `0.04 (2%)` | `0.16 (9%)` | `0.14 (3%)` | `0.27 (26%)` | **`0.14 (0%)`** | **`0.20 (0%)`** | **`0.204`** | `0.169` | `.178 / .264 / .129` | `0.547` |

#### Spatial Tile Logit Decomposition (`tile_logits = conv_logits + prior_logits`, Chunk `t=64..95`)

| Stage | `conv_std` | `prior_std` | `tot_std` | `corr(conv, prior)` | `top1_p` | `H_tile` (fixed) | `spatial` norm | `gru_out` norm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`u010`** | **`3.687`** | `1.955` | **`4.237`** | `+0.037` | `0.569` | **`1.426`** | `5.27` | `7.86` |
| **`u050`** | `3.189` | **`1.977`** | `3.853` | `+0.029` | **`0.578`** | `1.510` | `5.48` | `8.03` |
| **`u470`** | `2.358` | `1.540` | `2.867` | `+0.058` | `0.358` | `2.511` | `5.32` | `8.83` |
| **`u500`** | `2.418` | `1.320` | `2.761` | `+0.028` | **`0.335`** | **`2.715`** | `5.17` | `8.68` |

#### Mighty Miner Ability Usage & Premature King Activation (12 Games × 300 Steps vs `ScriptedBot`)

| Agent | `CHAMP_ABILITY_0` Total | Duplicate Queued (`ab_cmd > 0`) | Wasted on Own Half (`y<14, hp>.7, near=0`) | Near Enemy (`r <= 4.5` tiles) | Mean `y` (tiles) | Premature King Envs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Teacher_d0`** | `33` | `4` (`12.1%`) | `10` (`30.3%`) | `8` (`24.2%`) | `13.7` | `1 / 12` |
| **`v5_upd010`** | `58` | `9` (`15.5%`) | `20` (`34.5%`) | `15` (`25.9%`) | `12.8` | `1 / 12` |
| **`v5_upd050`** | `56` | `9` (`16.1%`) | `11` (`19.6%`) | `15` (`26.8%`) | `12.9` | `3 / 12` |
| **`v5_upd470`** | `75` | **`29` (`38.7%`)** | `21` (`28.0%`) | `23` (`30.7%`) | `13.0` | `2 / 12` |
| **`v5_upd500`** | `63` | **`18` (`28.6%`)** | `16` (`25.4%`) | **`29` (`46.0%`)** | `13.0` | **`0 / 12`** |

---

### 3.2 Stage 0: BC Warm-Start (`SearchTeacher(d=0)`, `160` Raw / `320` Mirrored Episodes, `8` Epochs)

BC warm-start gave the network immediate Clash Royale competence that `v4` never reached in 2M RL steps: crisp elixir spending (`mean_elix ≈ 2.2`, `0.0%` @ 10 elixir), clean anti-EQ Cannon pulls (`4/4`), Skeleton micro (`4/4`), King-activation discipline (`3/3`), and strong `V_obs` / `V_full` calibration (`EV = 0.859` by `upd 10`).

However, the policy inherited **two structural biases directly from `SearchTeacher` + `bc_warmstart.py`**:
1. **Hog Rider Starvation:** In [search_teacher.py:390](../teachers/search_teacher.py#L390), `SearchTeacher` gates offensive `attack_cards` behind `elixir >= 60_000` (6.0 elixir) while `HogRider` loses to defense (`5.4 - 0.35*cost` at `elixir < 6.0`), support (`3.4+`), and spells (`3.0–25.0`). Consequently, `Teacher_d0` played only `49` Hog Riders across 24 games vs `ScriptedBot` (`~2.0/game`), and `u010` played only `23` (`~0.96/game`, `P(slot=Hog)=0.233`).
2. **Unconditional Mighty Miner Ability Spam:** In [search_teacher.py:206,234](../teachers/search_teacher.py#L206-L234), `CHAMP_ABILITY_0` starts with default score `0.4 > ACTION_WAIT (0.05)` whenever legal, and [bc_warmstart.py:731](../training/bc_warmstart.py#L731) applies `type_play_pos_weight=1.5` to `acts_flat != ACTION_WAIT` (including `ABILITY_0`). Thus the BC anchor learned `P(AB0 | legal) ≈ 0.89–0.95`, popping Mighty Miner's bomb immediately on the own half (`34.5%` wasted safe own-half triggers) and re-issuing duplicate commands (`15.5%`).

### 3.3 Stage 1: Early PPO Consolidation (`upd 1 → 10`, `41,740` Steps, `bc_kl_coef = 0.0484`)

- **What it did:** Closely anchored to `bc_init` (`bc_kl = 0.1826`, `H_type = 0.0743`, `H_slot_multi = 0.140`, `H_tile = 2.460`), `upd 10` achieved **`54.2%` det** vs `ScriptedBot`, **`58.3%` det** vs `Teacher_d0`, **`100.0%` sto / `95.8%` det** vs `Random`, and **`24/28` det (`25/28` sto)** micro-tests.
- **Pattern:** Played fast cycle (`44.0` cards/game vs Scripted, `mean_elix=2.14`, `0.0%` @ 10 elixir), placed `Firecracker` defensively (`mean_row=6.8`, `31.6%` bridge), `Cannon` in the anti-EQ center (`mean_row=10.5`, `0.7%` bridge), and `Earthquake` on enemy towers (`mean_row=19.1`, `161` casts/24g vs Scripted).
- **Critic accuracy:** `V_obs = +0.20` (`actual=+0.08`) vs Scripted, and **`+0.54`** (`actual=+0.17`) vs `Teacher_d0` — already showing opponent-blind optimism when facing stronger opponents.

### 3.4 Stage 2: Early-Mid RL Peak (`upd 10 → 50`, `208,746` Steps, `bc_kl_coef = 0.0411`)

This was the **golden window of genuine RL improvement** before mixed-opponent distortion took over:
- **Strategic upgrades over BC:**
  - **Hog Rider frequency tripled (`23 → 70` plays vs Scripted):** `P(slot=Hog)` nearly doubled (`0.233 → 0.401`), turning the passive teacher into an active Hog cycle deck.
  - **Defensive vs proactive elixir discipline sharpened:** On identical trajectories, `P(PLAY | threat_Y, elix>=4)` stayed **`0.909`** while `P(PLAY | threat_N, elix>=4)` dropped from `0.532` to **`0.303`** — a `+0.606` threat-responsiveness gap (`P(PLAY | behind)` also rose to `0.620`).
  - **Placement & slot precision peaked:** `Firecracker` moved deeper behind towers (`mean_row: 6.8 → 4.8`, `bridge%: 31.6% → 13.3%`), `Earthquake` tightened onto enemy towers (`mean_row: 19.1 → 21.8`, `0%` bridge), `Cannon` stayed locked (`mean_row: 10.3`), left/right lane balance hit **`49.5%–49.6%`**, slot usage was nearly uniform (`252 / 223 / 248 / 226`), `top1_p` on spatial tiles peaked at **`0.578`**, and wasted own-half `AB0` triggers dropped (`34.5% → 19.6%`).
  - **Peak Strength:** **`25 / 28` (`89.3%`)** micro-tests (best across all NN checkpoints, including `4/4` BarbLog and `2/2` Dual Ability), **`75.0%` (`18W/6L`)** stochastic vs `Teacher_d0`, and **`79.2%` det / `75.0%` sto** H2H over `upd 10`.
- **First Warning Signs Already Visible at `upd 50`:**
  - `wr100_scripted` had already slipped from **`46.7%`** (`upd 10`) to **`38.0%`** (`upd 50`), while `wr100_random` climbed to **`94.0%`**.
  - `Earthquake` conditional selection dropped **`3×`** (`0.321 → 0.109`), and `68` casts vs `161` in `upd 10`.
  - `P(PLAY | 9.5+ elix)` in vs-Scripted evaluation showed its first cracks (`pP95 = 0.44–0.46 < 0.50`, `W95 = 85%–97%`), opening a **`33.3%` deterministic-vs-stochastic gap** against `Teacher_d0` (`41.7% det` vs `75.0% sto`).

### 3.5 Stage 3: Late-Stage Drift & Collapse (`upd 50 → 470`, `1,964,103` Steps, `bc_kl_coef` decayed to `0.0050`)

Once `bc_kl_coef` annealed down to `0.005` (`upd 250`) and the model completed ~`3,158` gradient steps mostly against Random (`70%`) and Wait (`10%`) bots, the policy underwent four simultaneous degradations:
1. **Elixir & Threat-Response Inversion:** `P(PLAY | 9.9–10.1 elix)` collapsed from `0.99` to **`0.13` (`0%` ≥ 0.5)**; `P(PLAY | threat_Y)` collapsed from `0.909` to **`0.264`**; and `P(PLAY | behind)` collapsed from `0.620` to **`0.149`**. In deterministic games vs `ScriptedBot`, the agent sat at 10 elixir **`26.4%` of all ticks**, played only **`15.8` cards/game** (down from `44.0`), and lost **`3W/21L (12.5%, crown diff -2.00)`**.
   - **Replay Forensics ([`kaggle_v5_step1964103_vs_scripted.analysis.json`](../runs/replays/kaggle_v5_step1964103_vs_scripted.analysis.json)):** Seat 0 opened aggressively (`t=90..116`), then **froze completely for 35.0 seconds (`t=240..890`)**, leaking at `10.0` elixir while `ScriptedBot` took `1,085` tower HP; after a brief flurry at `t=890..970`, it **froze permanently at `10.0` elixir for the last 46.5 seconds (`t=975..1951`)** while `ScriptedBot` 3-crowned it (`34.1%` total steps at `10.0` elixir, only `6` card plays in the entire match).
2. **Bridge-Spam Overfitting:** `Firecracker` transformed from a backline support (`13.3%` bridge @ `upd 50`) into a bridge-spam card (**`71.4%` bridge** @ `upd 470`); `MightyMiner` (`65.7% → 91.2%` bridge) and `Skeletons` (`35.5% → 64.3%` bridge) followed suit, because dumping troops at the bridge farms fast crowns against `random`/`wait` bots.
3. **Spell Extinction & Ability Queue Spam:** `Earthquake` fell to **`0.034`** conditional probability (**5 casts in 24 games** vs Scripted), `BarbLog` fell to **7 casts in 24 games**, and `CHAMP_ABILITY_0` duplicate command spam (`ab_cmd > 0`) jumped to **`38.7%`**, driving `chain_plays/chain_opps` to `36/123` (`29.3%`).
4. **Spatial De-Focusing:** `conv_std` fell `-36%` (`3.687 → 2.358`), `prior_std` fell `-21%` (`1.955 → 1.540`), `top1_p` fell `0.578 → 0.358`, and `H_tile` widened (`2.43 → 3.26`), costing `5` micro-test drills (`25/28 → 20/28`).

### 3.6 Stage 4: Final Polish / Late-Training Erosion (`upd 470 → 500`, `2,089,398` Steps, `lr → 1e-4`)

Between `upd 470` and `upd 500`, `lr` annealed down to `1e-4` and `v5_upd500` partially recovered from `upd 470`'s worst deterministic freeze (`@10` vs Scripted improved `26.4% → 5.4%`, Scripted det WR `12.5% → 33.3%`, Teacher sto WR `41.7% → 62.5%`, micro-tests `20/28 → 21/28`, `HogRider` conditional prob hit `0.665`, `near_enemy` `AB0` timing improved `25.9% → 46.0%`, and `premature_king_envs` hit `0/12`).

**Yet the underlying pathology worsened in key respects:**
- `wr100_scripted` hit a run low of **`23.0%`** (and `wr100_random` dipped to `89.0%`; `sto` vs Random fell to `87.5%`).
- `P(PLAY | 9.9–10.1 elix)` remained broken at **`0.20` (`0%` ≥ 0.5)**, leaving a `+16.7%` det-vs-sto gap vs `Teacher_d0` (`45.8% det` vs `62.5% sto`) and causing `upd 500` to lose **`8W/16L (33.3%)`** head-to-head against `upd 050` in deterministic play.
- `H_type` (`0.318` training / `0.44` vs Scripted) and `H_tile` (`3.434` training / `2.715` fixed, `top1_p=0.335`) hit run-high uncertainty, `Firecracker` bridge spam hit **`83.3%`**, left-lane bias drifted to **`59.5%`**, and hand `slot 2` clogged with unplayed spells (`slot_dist={0: 219, 1: 235, 2: 89, 3: 176}` vs Scripted).

---

## 4. Detailed Root-Cause Diagnosis (8 Interlocking Mechanisms)

### Cause 1 — Opponent-Mix Distortion (80% Weak Bots) & Opponent-Blind Critic Advantage Inversion
In [configs/phase1_smoke.yaml:6-9](../configs/phase1_smoke.yaml#L6-L9), `80%` of training games are against `random (70%)` or `wait (10%)` and only `20%` against `scripted`. Meanwhile, `CriticHead.v_full` ([features/encoder.py:229-309](../features/encoder.py#L229-L309), [models/critic.py:66-76](../models/critic.py#L66-L76)) receives the opponent's cards and elixir, **but zero indicator of opponent policy strength/type**, and `ppo_learner.py` normalizes advantages across the mixed batch ([ppo_learner.py:184-193](../training/ppo_learner.py#L184-L193)).
- **Direct Evidence (`V_full` vs Actual Outcome in Table 2.2):**
  - vs `Random`: `V_full = +0.58 to +0.64` vs actual outcome `+0.83 to +0.92` → **`+0.28` positive surprise (`A > 0`)**. Because bridge-spamming `Firecracker`/`MightyMiner` wins effortlessly vs Random, `A > 0` systematically reinforces reckless bridge plays.
  - vs `ScriptedBot`: `V_full = +0.04 to +0.26` vs actual outcome `-0.75 to +0.00` → **`-0.26 to -0.79` negative surprise (`A < 0`)**. Even competent defensive plays (like `Cannon` + `Skeletons` + `Earthquake`) end in losses or negative returns relative to the mixed-opponent critic baseline, so **`A < 0` actively punishes defensive placements and `Earthquake`!**
  - Whenever `V_full` overestimates the state value on a `ScriptedBot` trajectory (especially at high elixir when defending a push), `A < 0` on the `PLAY` action pushes `type_head` toward `WAIT`, directly explaining why `P(PLAY | threat_Y)` fell from `0.942` to `0.204` and `P(PLAY | behind)` fell to `0.129`!

### Cause 2 — High-Elixir Visitation Starvation + Flat-Rate Stochastic Escape + Greedy Threshold Cliff
At `decision_ticks=10` (2 Hz), normal 1× elixir fills `1.0` bar every `5.6` steps (`2.8 s`). During rollout sampling, if the policy maintains a nearly state-invariant `p_play ≈ 0.16–0.20`, it plays a card roughly once every `5–6` steps (`~1.1` plays per `3`-elixir regen), keeping stochastic `@10 elixir` near **`0.0%–0.3%`** (`mean_elix ≈ 2.5–2.8`).
- **Why `lambda_leak=0.03` failed to prevent the freeze:** Because stochastic rollouts almost never hit `10.0` elixir (`0.1%–0.3%`), the total elixir-leak penalty per game is `< 0.006`, so the policy escapes the leak penalty without ever learning `P(PLAY | 9–10 elix) → 1.0`.
- **Why `P(PLAY | 9.9–10)` fell from `1.00` to `0.13–0.20`:** The rare on-policy visits to `9–10` elixir occur disproportionately in late losing/stalled frames against `ScriptedBot` (`A < 0`), while the `-ent_coef * h_type` bonus (`0.015 → 0.005`) pulls `P(PLAY)` toward `0.5` and away from `1.0` (`h_type` climbed `0.074 → 0.318`). Once `P(PLAY | 9.5–10)` crosses below `0.50`, `ActionHead.greedy()` selects `WAIT` **100% of the time**, creating a fatal **greedy threshold cliff**: `upd 470` had `0.3%` `@10` stochastically, yet **`26.4%` `@10`** deterministically (`12.5%` WR)! Even in stochastic mode, `P(PLAY) ≈ 0.20` implies an average `5`-step (`2.5 s`) delay to react at full elixir.

### Cause 3 — Shared-Trunk vs Semi-Frozen Tile-Head Representation Drift
Inspecting parameter L2 drift from `upd 10 → upd 500` and Adam optimizer `sqrt(exp_avg_sq)` RMS gradients across the 4 checkpoints reveals a stark optimization imbalance ([ppo_learner.py:536-560](../training/ppo_learner.py#L536-L560), [action_heads.py:211-212](../models/action_heads.py#L211-L212)):

| Module Group | Params | Base Norm (`u10`) | Drift `10→500` (`rel%`) | Adam `grad_rms` (`u500`) | Adam `|m|/sqrt(v)` (`u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `spatial_stem` | `25,824` | `8.167` | `1.502` (`18.40%`) | **`0.011054`** | `0.271` |
| `res_blocks` | `153,216` | `24.626` | **`5.017` (`20.37%`)** | `0.001733` | `0.214` |
| `gru` | `197,376` | `27.258` | **`5.531` (`20.29%`)** | `0.000336` | `0.140` |
| `global_encoder` | `57,036` | `24.035` | `3.011` (`12.53%`) | `0.001447` | `0.246` |
| `critic_v_obs` | `8,321` | `6.050` | **`1.194` (`19.73%`)** | **`0.004284`** | `0.114` |
| `critic_v_full` | `44,097` | `22.459` | `2.256` (`10.04%`) | `0.001546` | `0.114` |
| `head_slot` | `16,897` | `14.332` | `2.132` (`14.88%`) | `0.001886` | `0.231` |
| `head_type` | `11,524` | `13.629` | `1.143` (`8.39%`) | `0.002460` | `0.123` |
| `head_tile_conv` (`tile_conv`, `spatial_proj`, `slot_film`) | `20,209` | `11.438` | **`0.581` (`5.08%`)** | `0.002228` | `0.163` |
| `head_tile_prior` (`tile_prior_proj/basis`) | `1,852` | `5.940` | **`0.178` (`3.00%`)** | `0.000664` | `0.379` |

Two bugs combined here:
1. **`_build_optimizer()` in [ppo_learner.py:536-560](../training/ppo_learner.py#L536-L560) throttled ALL 17 spatial-head tensors** (`tile_conv`, `spatial_proj`, `slot_film`, `tile_prior_proj`, `tile_prior_basis`) to `0.20×` LR, **on top of** `pg_tile_weight = 0.15` ([configs/phase1_smoke.yaml:93](../configs/phase1_smoke.yaml#L93)) and `spatial_grad_scale = 0.15` ([action_heads.py:211-212](../models/action_heads.py#L211-L212)). Thus `res_blocks` (`20.4%` drift) and `gru` (`20.3%` drift) rotated rapidly under `critic_v_obs` (`grad_rms=0.00428`, 13× larger than `gru` itself!), `type_head`, and `slot_head` gradients, while the spatial head barely moved (`3.0%–5.1%` drift) and could not re-align to the drifting trunk features!
2. Meanwhile, `ent_tile_weight=0.015` actively pushed `tile_logits` flatter whenever `pg_tile` was weak (`kl_tile` fell to `0.0023`), explaining why `conv_std` shrank `3.69 → 2.42`, `prior_std` shrank `1.96 → 1.32`, and `H_tile` ballooned `1.43 → 2.72` (and `3.43` in training).

### Cause 4 — Minibatch Remainder Bug Injecting `19.7%` Single-Sequence Noise Steps
In [ppo_learner.py:1181,1220](../training/ppo_learner.py#L1181-L1220):
```python
mb_size = max(1, n_seq // max(1, self.config.num_minibatches))
for start_idx in range(0, n_seq, mb_size):
```
Because fast-chain sub-steps vary the trajectory length per seat (`128..~160` steps across 32 seats), `n_seq` is frequently odd (e.g., `n_seq = 129` or `131` with `seq_len=32`). `129 // 2 = 64`, so `range(0, 129, 64)` produces **3 minibatches of sizes `[64, 64, 1]`**! Over `500` updates × `3` epochs with `num_minibatches=2`, expected full steps = `3,000`, yet `optim_steps = 3,735` — meaning **`735 / 3,735` (`19.7%`) of all Adam updates were noisy 1-sequence gradient steps (~3–6 card plays!) taken at full LR**.

### Cause 5 — Unmasked Duplicate Ability Spam & Missing Type-Head Ability Context
1. **Legality mask omits pending ability command:** When `CHAMP_ABILITY_0` is played, `ability_command_ticks` becomes `> 0`, yet `crforge`'s raw mask keeps `FIRST_ABILITY_ACTION` open until the command executes (`~20` ticks), and [sim/action_space.py:164-175](../sim/action_space.py#L164-L175) only suppresses `tile_mask` via `hand_pending`, not `ability_command_ticks`. As a result, `v5_upd470` queued duplicate ability commands **`38.7%`** of the time (`28.6%` at `upd 500`), wasting decisions and triggering `max_fast_chain` loops.
2. **Type-head skip-connection is blind to abilities:** [models/dilated_resnet_gru.py:333](../models/dilated_resnet_gru.py#L333) passes only `global_scalars[:, :19]` (`TYPE_GLOBAL_CTX_DIM=19`) directly to `type_head`, omitting the ability block `[65:83]` (champion alive, `(x, y)`, cooldown, charges, pending `command_ticks`). `type_head` must infer ability readiness through the drifted GRU.

### Cause 6 — Premature BC-KL Decay & Anchor Hidden-State (`mb_hx0`) Corruption
1. **Schedule too short/weak for weak-bot mix:** `bc_kl_coef` decayed `0.05 → 0.005` by `upd 250` (`configs/phase1_smoke.yaml:14-16`), after which `bc_kl` surged `0.183 → 1.489` without strong opponents to replace the teacher anchor.
2. **Hidden-state mismatch in anchor KL ([ppo_learner.py:1317-1319](../training/ppo_learner.py#L1317-L1319)):** `anchor_model.forward_sequence(mb_batch, mb_hx0, ...)` feeds the **current policy's** rollout hidden state `mb_hx0` into the frozen `anchor_model` instead of the anchor's own hidden trajectory. Our chunk diagnostic (`t=32..127`) measured an anchor self-error of `t=0.010–0.039`, `s=0.003–0.042`, `tl=0.029–0.055` (`~2–4%` KL distortion) even using `u010` as proxy — a discrepancy that grows as `gru` drifts further (`20.3%` L2 drift by `upd 500`).

### Cause 7 — Residual Mirror Asymmetry & Spell Extinction
- Despite `mirror_augment=true`, `DilatedResNetGRU` (`Conv2d` + `GRU` + `tile_prior_proj`) is not strictly equivariant by architecture (`mir_tv_tl = 0.24–0.36` across `v5` stages, though vastly better than `v4`'s `0.906`). In `v5_upd500`, left-lane preference crept to `59.5%` vs Scripted (`54.8%` vs Random).
- Against `70%` Random and `10%` Wait opponents (which rarely place defensive buildings cleanly or punish Hog riders with Cannon), `Earthquake` rarely earned positive returns and became almost extinct (`0.321 → 0.035`), breaking the Hog+EQ synergy (`eq_hit_cannon_and_tower` failed).

### Cause 8 — Telemetry, Retention, & Rollout Horizon Blind Spots
- `metrics.jsonl` and `bc_init.pt` were not uploaded by [infra/checkpoint_sync.py](../infra/checkpoint_sync.py) to HF, leaving intermediate updates `51..469` unobservable when Kaggle v9/v10 cancelled.
- `CheckpointSyncer` retained checkpoints by mixed `win_rate_100` (`89%` Random-dominated), rather than `wr100_scripted` or gauntlet Elo, and `steps_per_rollout=128` (`64 s` at `decision_ticks=10`) covers only `~35%` of a full 3-minute Clash Royale match, increasing GAE bootstrap reliance on `V_full`.

---

## 5. Actionable Improvement Plan (`v6` Policy Upgrade Blueprint)

### Priority 0 — Bug Fixes & Clean Teacher / Telemetry Hygiene (Do Before Next Run)

1. **Eliminate Remainder 1-Sequence Minibatches ([training/ppo_learner.py:1181,1220](../training/ppo_learner.py#L1181-L1220)):**
   Replace `range(0, n_seq, mb_size)` with `for idx in np.array_split(perm, max(1, self.config.num_minibatches)):` (or drop/balance remainder). Eliminates `19.7%` noisy single-sequence Adam updates immediately.
2. **Mask Pending Ability Commands & Feed Ability Context to `type_head`:**
   - In [sim/action_space.py:149-182](../sim/action_space.py#L149-L182) (or [features/encoder.py:328](../features/encoder.py#L328)), pass `ability_command_ticks` into `factorize_masks` so `type_mask[:, ACTION_ABILITY_0/1]` is `False` whenever `ability_command_ticks > 0` (drives duplicate ability spam from `28.6%–38.7%` to **`0%`**).
   - In [models/dilated_resnet_gru.py:333](../models/dilated_resnet_gru.py#L333) and [models/action_heads.py:25,103](../models/action_heads.py#L25-L103), concatenate the compact ability-slot state (`global_scalars[:, 65:83]`, 18 dims) into `type_head`'s `global_ctx` so `type_head` directly sees Champion alive/position/cooldown/charge state without relying on the drifted GRU.
3. **Fix `SearchTeacher(d=0)` & `bc_warmstart.py` Before Re-Generating `bc_init.pt`:**
   - In [teachers/search_teacher.py:390-400](../teachers/search_teacher.py#L390-L400): allow `HogRider` (and Hog+EQ pushes) starting at `elixir >= 40_000` (`4.0` elixir) when `len(threats) == 0` (scoring `~4.4` so Hog cycles naturally instead of waiting for `6.0` elixir).
   - In [teachers/search_teacher.py:234-251](../teachers/search_teacher.py#L234-L251): set default `score = -1.0` (`< ACTION_WAIT`) for abilities and require genuine triggers (`uhp < 0.45`, `nearby_enemies >= 2`, or lane-switch `uy > 16_000` with enemy defender nearby), cutting own-half ability waste from `30%` to `<5%`.
   - In [training/bc_warmstart.py:730-734](../training/bc_warmstart.py#L730-L734): apply `type_play_pos_weight` strictly to `acts_flat == ACTION_PLAY_CARD` (`not ABILITY_0/1`) so BC does not over-weight `CHAMP_ABILITY_0` by `1.5×`.
4. **Fix Anchor Hidden State & Sync Diagnostics:**
   - Track `anchor_hx` during rollout (or burn-in / zero-masked short-horizon KL) so `anchor_model` never evaluates on the policy's drifted `mb_hx0`.
   - Sync `metrics.jsonl` and `bc_init.pt` in `CheckpointSyncer`, and key `keep_top_k` on **`wr100_scripted`** (or periodic 16-game deterministic gauntlet score) rather than random-dominated `wr100`.

### Priority 1 — Eliminate Collapse & High-Elixir Paralysis (Highest Expected Elo Impact)

1. **Overhaul Opponent Curriculum (Stop 80% Weak-Bot Overfitting):**
   - **Phase 1 / Early RL (`upd 1–100`):** `random: 0.25, scripted: 0.45, search_d0: 0.30, wait: 0.00`. Once `wr100_random > 0.95`, drop `random` to `0.10`.
   - **Mid/Late RL (`upd 100–500+`):** `random: 0.10, scripted: 0.30, search_d0: 0.35, self_snapshot (PFSP): 0.25` (then scale to `search_d1` and `Everlight` in Phase 2). Removing `wait` and capping `random` at `10%–25%` preserves `Earthquake`, `BarbLog`, and defensive `Cannon` discipline.
2. **Fix Opponent-Blind Critic (`V_full`) Advantage Inversion:**
   - Pass a one-hot **opponent-policy ID** (`[random, scripted, search_d0, self/other]`) into `priv_scalars` ([features/encoder.py:229](../features/encoder.py#L229)) — visible **strictly to Critic `V_full`**, completely hidden from Actor and `V_obs` (preserving bit-for-bit FoW/CTDE fairness!).
   - Additionally, normalize advantages **within opponent tier** (when minibatch count ≥ 8 per tier) so `Scripted`/`SearchTeacher` defensive transitions are compared against peers rather than inflated `Random` baselines.
3. **Unfreeze the Spatial Head & Prevent `v_obs` Trunk Hijacking:**
   - In [training/ppo_learner.py:536-560](../training/ppo_learner.py#L536-L560): apply `tile_prior_lr_scale` **only** to `tile_prior_basis` (at `0.50`, not `0.20`), leaving `tile_conv`, `spatial_proj`, and `slot_film` at **`1.0×` LR** so the spatial decoder co-adapts with `res_blocks` and `gru`!
   - Raise `pg_tile_weight: 0.15 → 0.60` and `spatial_grad_scale: 0.15 → 0.40` (while keeping `target_kl=0.02` per-stage freeze).
   - **Detach `v_obs` from the shared trunk** (`self.critic_head.forward_obs(gru_out.detach())` in [models/dilated_resnet_gru.py:341,427](../models/dilated_resnet_gru.py#L341) or reduce `v_obs_coef: 0.50 → 0.10`). Right now `critic_v_obs` has the 2nd highest Adam `grad_rms` (`0.004284`) in the entire network and distorts `gru` (`20.3%` drift) away from policy control.
4. **Fix High-Elixir Freeze & Entropy Flattening:**
   - Tighten entropy annealing: `entropy_coef_start: 0.005 → entropy_coef_end: 0.001` (with `ent_tile_weight: 0.005`), stopping `h_type` from flattening (`0.074 → 0.318`) and `H_tile` from expanding (`1.43 → 3.43`).
   - Raise `lambda_leak: 0.03 → 0.10` (plus a small anti-stall shaping term when `elixir >= 9.7` with ≥2 legal non-spell plays) so high-elixir waiting is explicitly penalized even during stochastic rollouts.
   - Maintain a stronger, longer KL anchor (`bc_kl_coef: 0.05 → 0.015` over `400` updates), or refresh the anchor via an **EMA / best-gauntlet checkpoint** every 100 updates once the policy surpasses `SearchTeacher(d=0)` in deterministic play.

### Priority 2 — Architecture & Rollout Scaling (After Smoke Gate Passes)

1. **Promote to `phase1_default.yaml` Capacity & Rollout Length:** Scale to `channels=96`, `num_blocks=6`, `gru_dim=256` (`2.38M` params), `num_envs=64`, and `steps_per_rollout=256` (`128 s` per rollout ≈ `70%` of a full match, reducing GAE bootstrap error).
2. **Enforce Exact Inference Symmetry:** Add optional **test-time mirror averaging** (`0.5 * (pi(s) + mirror(pi(mirror(s))))` in [eval/gauntlet.py](../eval/gauntlet.py)) for exact `0.000` horizontal equivariance, and optionally a lightweight training mirror-consistency penalty `KL(pi(s) || mirror(pi(mirror(s))))` to cut `mir_tv_tl` from `0.26` to `< 0.05`.
3. **Depth-1 `SearchTeacher` BC / `ExIt` Refresh:** Once `SearchTeacher(d=0)` rules are patched, generate `300–500` `SearchTeacher(d=1)` lookahead episodes against `scripted` + `search_d0` so the BC anchor starts with clean Hog+EQ offense and counter-pushes.

### Summary `v5 → v6` Hyperparameter & Code Diff

| Parameter / Fix | `v5` (`phase1_smoke`) | Proposed `v6` (`phase1_smoke`) | Mechanism Addressed |
| :--- | :---: | :---: | :--- |
| `opponent_mix` | `R 0.70 / S 0.20 / W 0.10` | `R 0.25 / S 0.45 / T_d0 0.30` (then `0.10/0.30/0.35/0.25 self`) | Stops bridge-spam & spell extinction |
| `priv_scalars` opp-tier ID | Absent | 4-dim one-hot opp tier (Critic `V_full` only) | Fixes `+0.44..+0.79` advantage inversion |
| `v_obs` trunk grad | Coupled (`v_obs_coef=0.50`) | Detached (`gru_out.detach()`) or `v_obs_coef=0.10` | Stops `v_obs` from rotating `gru` |
| Spatial LR & grad scales | `tile_prior_lr_scale=0.20` on 17 tensors, `pg_tile=0.15`, `spatial_grad=0.15` | `1.0×` LR on `tile_conv/spatial_proj/slot_film` (`0.50×` on `tile_prior_basis`), `pg_tile=0.60`, `spatial_grad=0.40` | Re-couples spatial head to trunk; stops `H_tile` drift |
| `entropy_coef` / `ent_tile_weight` | `0.015 → 0.005` / `0.015` | `0.005 → 0.001` / `0.005` | Keeps `P(PLAY \| 9.5+)` crisp (`>0.85`) |
| `bc_kl_coef` | `0.05 → 0.005` (250 upd) | `0.05 → 0.015` (400 upd, w/ true `anchor_hx`) | Prevents premature anchor collapse |
| `reward.lambda_leak` | `0.03` | `0.10` | Punishes 9.8–10 elixir hovering |
| Minibatch slicing | `range(0, n_seq, n_seq // 2)` | `np.array_split(perm, num_minibatches)` | Eliminates `19.7%` 1-seq noise steps |
| Ability mask & `type_head` ctx | Unmasked while pending; no `[65:83]` ctx | Mask on `ability_command_ticks > 0`; pass `[65:83]` to `type_head` | Eliminates `28.6%–38.7%` dup `AB0` spam |
| `SearchTeacher(d=0)` + BC | Hog `elix>=6.0`, `AB0=0.4`, `pos_w` on `AB0` | Hog `elix>=4.0`, gated `AB0`, `pos_w` on `PLAY_CARD` only | Fixes BC Hog starvation & `AB0` waste |

### Verification Exit Gates for `v6` (500-Update Smoke)
A `v6` smoke run passes audit only if **all** of the following hold at `upd 250` and `upd 500` (with **no** regression after `upd 50`):
1. **24-Game Gauntlet (Deterministic AND Stochastic):** `>= 95%` vs `Random`, **`>= 70%`** vs `ScriptedBot`, **`>= 75%`** vs `SearchTeacher(d=0)`, and **`< 5%`** deterministic-vs-stochastic win-rate gap.
2. **High-Elixir Responsiveness:** `P(PLAY | 9.5–10.1 elixir) > 0.85` (`>= 95%` states with `P >= 0.50`) and `< 1.0%` ticks at `10.0` elixir in deterministic evaluation.
3. **Micro-Tests & Card Balance:** **`>= 25 / 28`** on [micro_tests.py](../eval/micro_tests.py) at `upd 500` (recovering `cannon_pull_hog_center`, `eq_hit_cannon_and_tower`, and `mighty_miner_4card_cycle_multi_deploy`), `Earthquake` conditional selection `>= 0.15`, `dup_cmd = 0.0%`, `H_tile <= 2.4` nats, and `mir_tv_tl < 0.10`.
