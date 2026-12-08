# RoyaleEngine Kaggle `phase1_smoke_v8` Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-07  
**Audited Run:** `phase1_smoke_v8` (git commit `189a79f`, executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json) on **2x Nvidia Tesla T4 DDP**, 4 vCPUs; synced to Hugging Face `misterissac/royaleengine-ckpts` under `royaleengine/smoke_v8`, completed `2026-12-07T17:02:49Z`)  
**Comparison Baselines:** [`phase1_smoke_v7`](kaggle_v7_audit_report.md) (`642k` params, commit `8bb5ce6`, `v7_best_det` @ `upd 350`, `v7_upd420`, `v7_upd500`), `SearchTeacher(depth=0)` (`v8` AoE-patched), `v8_bc_init` (`upd 0`), `v8_best_det` (`upd 375`), `v8_upd490` (`upd 490`)  
**Model Preset:** Compact `DilatedResNetGRU` (`642,136` total parameters, `103` tensors, `encoder_version: v3.0`; **2x T4 DDP**, `16` envs / `2` threads per rank = `32` total envs, `steps_per_rollout=192`, `num_minibatches=2` per rank, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span:** `500 / 500` updates · `3,139,180` env steps · `17,157.85 s` (`4.77 h` PPO + `~654 s` BC warm-start) · **`183.0` effective decisions/s** (`150.0–276.4/s`, `+32.0%` faster than `v7`) · `8,037` episodes (`5,313W / 2,724L / 0D / 0T / 0 faults`)

---

## Executive Summary

**Telemetry & Artifact Status:** `phase1_smoke_v8` completed all `500` PPO updates cleanly on 2x T4 DDP with `0` faults, `0` draws, and `0` truncations across `8,037` training episodes (`66.1%` overall training WR). All artifacts match byte-for-byte between Kaggle output and Hugging Face (`misterissac/royaleengine-ckpts/royaleengine/smoke_v8`, `metrics.jsonl` SHA-256 verified): `manifest.json`, `metrics.jsonl` (`500` rows), `bc_init.pt` (`upd 0`), `best_det.pt` (`upd 375`, `2,355,980` steps), `latest.pt` (`upd 500`, `3,139,180` steps), and intermediate HF tarballs (`upd 290`, `upd 300`, `upd 490`).

**Headline Verdict:** `v8` **cured `v7`'s Stage 6 multi-deck collapse, restored `HogRider`, fixed `Cannon` bridge creep & `AB0` spam, and boosted throughput `+32%`**, pushing `upd 500` to **`1420.9` det / `1518.8` `det_mir` Elo** (`75.0%` det / **`87.5%` `det_mir`** vs `ScriptedBot`, **`83.3%`** det & sto vs `SearchTeacher(d=1)`), and `upd 490` to **`1442.3` det / `1465.4` `det_mir` Elo** (`75.0%` vs `ScriptedBot`, `91.7%` vs `Teacher_d0`). **However, `v8` introduced two severe regression modes that caused it to lose `62.5%–83.3%` of Hog 2.6 EQ mirror matches against `v7` and fall to `18–20/28` on micro-tests at `upd 500`:**
1. **`Earthquake` Deterministic Extinction (`0` Live Plays in `best_det`, `upd 490`, and `upd 500`):** Even though `v8`'s AoE `SpellFacts` patch fixed `SearchTeacher(d=0)` (`25/28` drills, `F_hog_eq_offense = 4/4`, `49` live `EQ` plays) and `v8_bc_init` (`26/28` sto, `46` live `EQ` plays), PPO pushed `Earthquake` to the **lowest mean slot logit (`-1.56`) of all 8 cards** (vs `MightyMiner +7.59`, `Cannon +0.99`, `ElectroSpirit +0.90`, `Skeletons +0.82`). While `slot_uniform_kl_coef=0.015` masked this under softmax (`cond_p = 0.241`), deterministic argmax **never selected `Earthquake`** in 300-play live rollouts (`0/300`) or in any of the 4 exported deterministic replays (`0` plays), causing `eq_hit_cannon_and_tower` and `eq_spell_finish_low_tower` to fail across every RL checkpoint.
2. **Mode-Covering `mirror_kl` Spatial Blur (`H_tile = 3.31–3.38`, `conv_std: 3.45 → 1.86`) & Epoch-0 Symmetry Leakage (`mir_tv_tile = 0.239`):** Raising `mirror_kl_coef` (`0.05 → 0.12`) and `mirror_kl_tile_weight` (`0.25 → 0.50`) amplified the one-sided forward KL penalty `KL(stopgrad(p_mir) || p_cur)` by **`4.8×`** (`0.0125 → 0.060`). Because forward KL is **mode-covering**, it smeared `tile_conv` spatial logits (`conv_std` collapsed from `3.45` at `bc_init` to `1.86` at `upd 500`, `top1_p: 0.504 → 0.272`) and pushed `H_tile` to **`3.312`** logged / **`3.376`** probe (`> v7`'s `2.91` despite cutting `ent_tile_weight` `0.005 → 0.0015`). Meanwhile `mirror_kl_epochs=1` let epochs 1–2 re-break tile symmetry (`mir_tv_tile = 0.239`), which explains why test-time `mirror_average` (`det_mir`) jumped **`+97.9` Elo** (`1420.9 → 1518.8`) at `upd 500`!
3. **Cross-Version H2H Deficit vs `v7` (`16.7%–37.5%`) & Late-Stage Micro-Test Drop (`23/28 @ u490 → 18–20/28 @ u500`):** In 24-game Hog 2.6 EQ mirrors, `v8_upd500` lost `4W/20L` (`16.7%` det) and `5W/19L` (`20.8%` sto) to `v7_upd420`, and `v8_best_det` lost `9W/15L` (`37.5%` det) to `v7_upd420` and `6W/18L` (`25.0%`) to `v7_best_det`. `v8` over-cycled low-cost cards (`48.5–60.7` vs `v7`'s `43.6–54.4` cards/g), held lower elixir (`2.75–2.84` vs `2.83–2.94`), crept `Firecracker` to the bridge (`48.6–53.3%` vs `v7`'s `7.7–12.1%`), played `0` `Earthquake`s, and blurred tile precision at `upd 500` (`evo_cannon_barrage_defense` and `mighty_miner_*` drills broke between `upd 490` and `upd 500`).
4. **Noisy `best_det.pt` Selection (`upd 375`):** `upd 375` locked `best_det.pt` on a 24-game `det_eval` spike (`detS=0.92, detT=0.83`), yet on the full 24g multi-deck gauntlet `upd 375 det` scored **`45.8%` vs `ScriptedBot`** (`1347.2` Elo, `-25.0 pp` behind `sto` `70.8%`), clearly trailing `upd 490` (`1442.3 det`) and `upd 500` (`1420.9 det`).

### `v8` Exit-Gate Scorecard (Gates Defined in [`kaggle_v7_audit_report.md`](kaggle_v7_audit_report.md))

| Exit Gate (`v8` Smoke) | Target | `v8_best_det` (`upd 375`) (`det` / `sto` / `det_mir`) | `v8_upd490` (`det` / `sto` / `det_mir`) | `v8_upd500` (`det` / `sto` / `det_mir`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | **`100%` / `100%` / `100%`** | **`95.8%`** / `91.7%` / **`100%`** | **`100%` / `100%` / `95.8%`** | **PASS** (`u490 sto` 91.7%) |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `45.8%` / **`70.8%` / `75.0%`** | **`75.0%` / `70.8%` / `75.0%`** | **`75.0%`** / `62.5%` / **`87.5%`** | **PARTIAL** (`u490` & `u500 det/mir` PASS; `u375 det` & `u500 sto` FAIL) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | **`95.8%` / `91.7%` / `83.3%`** | **`91.7%` / `75.0%` / `91.7%`** | **`83.3%` / `83.3%` / `91.7%`** | **PASS** (100% pass across all ckpts/modes) |
| **Det-vs-Sto Win-Rate Gap** | `< 5.0 pp` | `-25.0 pp` vs `S` / `+4.1 pp` vs `T` | `+4.2 pp` vs `S` / **`+16.7 pp`** vs `T` | **`+12.5 pp`** vs `S` / `0.0 pp` vs `T` | **FAIL** (severe `det` variance across ckpts) |
| **`det_mir >= det`** | `>= det` | **`+73.7` Elo** (`1420.9` vs `1347.2`) | **`+23.1` Elo** (`1465.4` vs `1442.3`) | **`+97.9` Elo** (`1518.8` vs `1420.9`) | **PASS** (constructive everywhere) |
| **High-Elixir Freeze (`@10` elix det)** | `< 1.0%` | **`0.00%`** | **`0.10%`** | **`0.02%`** | **PASS** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `21 / 28` / `22 / 28` / `21 / 28` | `23 / 28` (`det`) | `20 / 28` / `18 / 28` / `20 / 28` | **FAIL** (`Teacher_d0 = 25/28`, `bc_sto = 26/28`) |
| **Card Balance (`Hog`, `EQ`, `BarbLog`)** | `Hog .15–.45`, `EQ >= .15`, `Log >= .10` | `Hog 0.186`, `Log 0.304` / **`0` EQ live!** | `Hog 0.219`, `Log 0.318` / **`0` EQ live!** | `Hog 0.252`, `Log 0.326` / **`0` EQ live!** | **FAIL** (`EQ = -1.56` logit -> `0` live det plays) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.08–0.10` / `<= 2.4` | `mir_tv_tl = 0.235` / `H_tile = 2.81` | `mir_tv_tl = 0.242` / `H_tile = 3.25` | `mir_tv_tl = 0.239` / `H_tile = 3.38` (`3.31` log) | **FAIL** (`H_tile` worsened `2.91 → 3.31`) |

---

## 1. Run Configuration & `v7 → v8` Evolution

### 1.1 `v7 → v8` Architectural, Teacher, & Training Changes

From [`configs/phase1_smoke.yaml`](../configs/phase1_smoke.yaml), [`kaggle_phase1_smoke_v8.yaml`](/tmp/kaggle_v8_out/kaggle_phase1_smoke_v8.yaml), and commit `189a79f`:

| Component | `v7` (`8bb5ce6`) | `v8` (`189a79f`) | Measured Impact in `v8` |
| :--- | :--- | :--- | :--- |
| **Hardware & DDP** | 1x T4 (`n_cpus=4 < 8` blocked DDP; `32` envs, `mb=4`) | **2x T4 DDP** (`16` envs/`2` threads per rank, **`num_minibatches=2`** per rank -> `6` opt steps/upd) | **Throughput `+32.0%`** (`138.6 → 183.0/s`, `6.33 h → 4.77 h`), zero DDP/AMP/NCCL faults |
| **`SearchTeacher` `Earthquake`** | `SpellFacts` had `damage=0, tower_damage=0` | `_populate_aoe_spell_facts` reads `AreaEffectObjects` + `character_buffs` ([`search_teacher.py:114-179`](../teachers/search_teacher.py#L114-L179)) | **`Teacher_d0` drills `24 → 25/28` (`F_hog_eq_offense = 4/4`)**, `bc_init_sto = 26/28`, yet `EQ` still died in PPO (`0` live plays) |
| **BC Anchor Floor & Refresh** | `bc_kl: 0.05 → 0.0` (`350` upd), `refresh=100` (`min_wr=0.50`) | **`bc_kl_coef_end=0.01`**, **`anchor_refresh_interval=50`**, **`min_wr=0.60`** | Refreshed at `upd 50`, `300`, `400`; **prevented `v7`'s `-115` Elo Stage 6 collapse** (`upd 500 = 1420.9 det / 1518.8 mir`) |
| **`det_eval` Cadence** | `det_eval_interval=50`, `8` eps (`16` total) | **`det_eval_interval=25`**, **`12` eps** (`24` total) | Caught `upd 375` (`detMin=0.833`) & triggered `upd 400` refresh, though `12` eps still suffered selection noise |
| **Slot Uniform KL** | `slot_uniform_kl_coef=0.005` | **`slot_uniform_kl_coef=0.015`** (`3×`) | Restored `HogRider` (`0.082 → 0.252`, `25` live plays), curbed `MM` (`9.48 → 7.59` logit); masked `EQ` `-1.56` argmax death |
| **Tile Entropy Weight** | `ent_tile_weight=0.005`, `ent_end=0.002` | **`ent_tile_weight=0.0015`**, **`ent_end=0.0015`** | **Overwhelmed by `mirror_kl`**: `H_tile` still rose to `3.312` logged / `3.376` probe |
| **Mirror Symmetry KL** | `coef=0.05`, `tile_w=0.25`, all `3` epochs (`0.0125` eff) | **`coef=0.12`**, **`tile_w=0.50`**, **`mirror_kl_epochs=1`** (`0.060` eff, `4.8×` on epoch 0) | Saved compute (`183/s`), **but mode-covering forward KL collapsed `conv_std` (`3.45 → 1.86`)** while epochs 1–2 left `mir_tv_tile=0.239` |

### 1.2 BC Warm-Start (`Stage 0`)

From `bc_init.pt` metadata, Kaggle log, and [`configs/phase1_smoke.yaml:70-86`](../configs/phase1_smoke.yaml#L70-L86):
- **Dataset:** `100` raw episodes/rank × `2` ranks = `200` raw episodes (`400` post-mirror, `220.9 s` collection; `play=11.5%`, `forced=0.20%`) with `75%` `SearchTeacher(d=0)` / `25%` `SearchTeacher(d=1)` against `random 0.30 / scripted 0.45 / search_d0 0.25`.
- **Teacher & Final BC Metrics (`8` epochs, `~433.6 s`):** `bc_teacher_wr = 0.700`, `bc_final_loss = 0.7815` (`bc_type_nll = 0.0826`, `bc_slot_nll = 0.2690`, `bc_tile_nll = 0.4151`, `vf = 0.074`, `vo = 0.145`).
- **Immediate `v8_bc_init` Gauntlet Baseline:** `1204.1` `det` / `1257.1` `sto` / `1243.5` `det_mir` Elo (`95.8%/45.8%/58.3%` `det`, `95.8%/54.2%/66.7%` `sto`, **`22/28` `det` / `26/28` `sto`** micro-tests — `bc_init_sto` passed `eq_hit_cannon_and_tower`, `mighty_miner_lane_switch_bomb_vs_swarm`, and `mighty_miner_latest_copy_ability_retarget`!).

---

## 2. Comprehensive Quantitative Scorecard

### 2.1 Training-Curve Milestones & 6-Stage Summary (`metrics.jsonl`, `500` Updates)

| Update | `env_steps` | `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `det(S/T)` | `p_play` | `h_type` | `h_slot_m` | `h_tile` | `bc_kl` (`coef`) | `mir_kl` | `EV` | `v_loss` / `vo_loss` | `lr` | `sps` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `6,297` | `0.000` | `0.00` | `0.00` | `0.00` | `—` | `—` | `0.144` | `0.074` | `0.474` | `1.460` | `0.030 (.050)` | `0.248` | `0.883` | `.0095 / .0668` | `3.0e-4` | `262.2` |
| **`10`** | `62,867` | `0.680` | `0.97` | `0.52` | `0.57` | `—` | `—` | `0.189` | `0.089` | `0.546` | `1.885` | `0.232 (.049)` | `0.221` | `0.834` | `.0187 / .0462` | `3.0e-4` | `263.5` |
| **`25`** | `157,181` | `0.490` | `0.95` | `0.35` | `0.67` | `—` | `.42 / .75` | `0.195` | `0.088` | `0.636` | `1.937` | `0.352 (.047)` | `0.179` | `0.791` | `.0169 / .0389` | `2.9e-4` | `263.6` |
| **`50`** | `314,442` | `0.520` | `0.97` | `0.38` | `0.66` | `—` | `.58 / 1.00` | `0.193` | `0.116` | `0.669` | `1.916` | `0.441 (.044)` | `0.236` | `0.841` | `.0162 / .0659` | `2.8e-4` | `259.7` |
| **`100`** | `629,497` | `0.530` | `0.96` | `0.46` | `0.63` | `—` | `.58 / .75` | `0.170` | `0.127` | `0.846` | `2.427` | `0.425 (.039)` | `0.151` | `0.864` | `.0155 / .0586` | `2.6e-4` | `249.7` |
| **`150`** | `943,229` | `0.760` | `0.95` | `0.45` | `0.74` | `0.71` | `.42 / .83` | `0.169` | `0.137` | `0.818` | `2.158` | `0.484 (.033)` | `0.161` | `0.934` | `.0073 / .0478` | `2.4e-4` | `189.6` |
| **`200`** | `1,257,354` | `0.570` | `0.92` | `0.43` | `0.59` | `0.61` | `.50 / .58` | `0.224` | `0.134` | `0.757` | `2.555` | `0.581 (.027)` | `0.135` | `0.856` | `.0153 / .0346` | `2.2e-4` | `165.4` |
| **`250`** | `1,571,914` | `0.620` | `0.96` | `0.57` | `0.72` | `0.64` | `.50 / .58` | `0.215` | `0.146` | `0.782` | `2.525` | `0.650 (.021)` | `0.151` | `0.845` | `.0158 / .0493` | `2.0e-4` | `183.7` |
| **`290`** | `1,823,076` | `0.780` | `0.99` | `0.66` | `0.70` | `0.72` | `.75 / .58` | `0.198` | `0.153` | `0.692` | `2.762` | `0.706 (.017)` | `0.178` | `0.831` | `.0094 / .0325` | `1.8e-4` | `190.2` |
| **`300`** | `1,885,843` | `0.800` | `0.99` | `0.64` | `0.82` | `0.80` | `.67 / .92` | `0.208` | `0.175` | `0.725` | `2.824` | `0.661 (.016)` | `0.153` | `0.770` | `.0129 / .0362` | `1.8e-4` | `178.0` |
| **`350`** | `2,199,121` | `0.640` | `0.99` | `0.46` | `0.76` | `0.67` | `.75 / .67` | `0.219` | `0.129` | `0.714` | `2.679` | `0.315 (.010)` | `0.225` | `0.887` | `.0116 / .0379` | `1.6e-4` | `203.5` |
| **`354`** | `2,224,200` | `0.660` | `0.99` | `0.48` | `0.73` | `0.68` | `.75 / .67` | `0.233` | `0.125` | `0.746` | `2.597` | `0.323 (.010)` | **`0.296`** | `0.887` | `.0117 / .0456` | `1.6e-4` | `196.7` |
| **`375`** | `2,355,980` | `0.710` | `0.98` | `0.60` | `0.78` | `0.72` | **`.92 / .83`** | `0.237` | `0.150` | `0.643` | `2.511` | `0.428 (.010)` | `0.172` | `0.866` | `.0120 / .0246` | `1.5e-4` | `177.5` |
| **`400`** | `2,512,745` | `0.730` | `0.99` | `0.61` | `0.79` | `0.67` | `.83 / .92` | `0.254` | `0.139` | `0.685` | `2.982` | `0.463 (.010)` | `0.155` | `0.753` | `.0149 / .0288` | `1.4e-4` | `171.7` |
| **`425`** | `2,669,427` | `0.720` | `0.97` | `0.63` | `0.78` | `0.71` | `.67 / 1.00` | `0.221` | `0.146` | `0.737` | `2.893` | `0.204 (.010)` | `0.158` | `0.874` | `.0103 / .0334` | `1.3e-4` | `183.8` |
| **`450`** | `2,826,187` | `0.740` | `0.98` | `0.56` | `0.77` | `0.79` | `.67 / .92` | `0.249` | `0.187` | `0.731` | `3.003` | `0.319 (.010)` | `0.166` | `0.939` | `.0054 / .0418` | `1.2e-4` | `167.9` |
| **`482`** | `3,026,432` | `0.710` | `0.96` | **`0.68`** | `0.75` | `0.60` | `.67 / .83` | `0.252` | `0.160` | `0.680` | `3.012` | `0.382 (.010)` | `0.147` | `0.852` | `.0109 / .0222` | `1.1e-4` | `209.9` |
| **`488`** | `3,064,013` | `0.730` | `0.98` | `0.64` | `0.76` | `0.63` | `.67 / .83` | `0.216` | `0.147` | `0.747` | **`3.321`** | `0.343 (.010)` | `0.110` | `0.850` | `.0078 / .0225` | `1.0e-4` | `196.0` |
| **`490`** | `3,076,551` | `0.800` | `0.98` | `0.64` | `0.79` | `0.64` | `.67 / .83` | `0.252` | `0.156` | `0.724` | `3.190` | `0.377 (.010)` | `0.128` | `0.882` | `.0065 / .0274` | `1.0e-4` | `158.0` |
| **`492`** | `3,089,075` | **`0.830`** | `0.98` | `0.61` | `0.78` | `0.68` | `.67 / .83` | `0.236` | `0.149` | `0.757` | `3.125` | `0.373 (.010)` | `0.122` | `0.896` | `.0112 / .0323` | `1.0e-4` | `189.1` |
| **`500`** | `3,139,180` | `0.710` | `0.98` | `0.56` | **`0.84`** | `0.68` | `.83 / .67` | `0.215` | `0.138` | `0.718` | `3.312` | `0.356 (.010)` | `0.131` | `0.867` | `.0090 / .0397` | `1.0e-4` | `194.3` |

*(Note: `mir_kl` in `v8` reflects `mirror_kl_tile_weight=0.50` vs `v7`'s `0.25`, so raw `mir_kl` numbers are roughly `~1.7–2.0×` larger for the same underlying tile divergence.)*

| Stage (Updates) | Steps Span | Duration | Mean `WR100` | `WR_R` | `WR_S` | `WR_T` | `WR_SF` | `p_play` | `h_type` | `h_tile` | `bc_kl` | `mir_kl` | `EV` | `v_loss` / `vo_loss` | Eff. `sps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stabilization (`1–50`)** | `0 → 314k` | `1,257 s` | `0.555` | `0.946` | `0.391` | `0.638` | `—` | `0.188` | `0.102` | `1.907` | `0.317` | `0.195` | `0.862` | `.0141 / .0487` | **`250.2/s`** |
| **2. Pre-Curriculum Drift (`51–100`)** | `314k → 629k` | `1,295 s` | `0.571` | `0.943` | `0.427` | `0.601` | `—` | `0.182` | `0.146` | `2.282` | `0.339` | `0.219` | `0.882` | `.0133 / .0567` | **`243.4/s`** |
| **3. Curriculum & PFSP Entry (`101–200`)** | `629k → 1.26M` | `3,594 s` | `0.605` | `0.951` | `0.416` | `0.669` | `0.630` | `0.204` | `0.152` | `2.251` | `0.518` | `0.174` | `0.864` | `.0133 / .0467` | `174.7/s` |
| **4. Recovery & Anchor Refreshes (`201–350`)** | `1.26M → 2.20M` | `5,482 s` | `0.693` | `0.971` | `0.544` | `0.729` | `0.698` | `0.209` | `0.149` | `2.589` | `0.511` | `0.161` | `0.888` | `.0112 / .0415` | `171.8/s` |
| **5. Post-Anneal Peak & Best Det (`351–425`)** | `2.20M → 2.67M` | `2,785 s` | `0.721` | `0.984` | **`0.589`** | **`0.781`** | `0.688` | `0.234` | `0.134` | `2.844` | `0.320` | `0.171` | `0.864` | `.0114 / .0340` | `168.8/s` |
| **6. Late Stage Under `0.01` Anchor (`426–500`)** | `2.67M → 3.14M` | `2,745 s` | **`0.725`** | `0.973` | `0.585` | `0.772` | **`0.700`** | `0.235` | `0.157` | **`3.016`** | `0.317` | `0.143` | `0.874` | `.0114 / .0352` | `171.1/s` |

### 2.2 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Probe

Evaluated via vectorized `VectorBattle(12, 4)` across `24` games per matchup (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults, `0` draws [except `1` draw in `upd490 sto vs Random`], `0` truncations):

| Opponent | Agent | WR (`W/L/D`) | Crown Diff | Mean Elix | `@10 Elix` | Cards/G | Ab/G | `V_obs` / `V_full` (`Actual`) | Anchored Elo |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | `Teacher_d0` (`v8`) | `91.7%` (`22/2/0`) | `+1.62` | `2.76` | `0.0%` | `35.8` | `4.8` | `—` | `1129.0` |
| | `v8_bc_init` (`det` / `sto` / `mir`) | `95.8% / 95.8% / 100%` | `+1.67 / +1.88 / +2.00` | `2.89 / 2.82 / 2.91` | `0.06/0/0.05%` | `36.3 / 36.0 / 33.3` | `3.2 / 5.3 / 2.7` | `+.42/+.41 / +.49/+.43 / +.51/+.48` | `1204.1 / 1257.1 / 1243.5` |
| | `v8_best_det` (`upd 375`) (`det`/`sto`/`mir`) | **`100% / 100% / 100%`** | `+2.21 / +2.04 / +1.96` | `2.69 / 2.64 / 2.74` | `0.0%` | `29.9 / 30.4 / 32.2` | `4.0 / 4.9 / 5.2` | `+.48/+.51 / +.50/+.52 / +.50/+.51` | `1347.2 / 1442.3 / 1420.9` |
| | `v8_upd490` (`det` / `sto` / `mir`) | `95.8% / 91.7% (22/1/1) / 100%` | `+2.25 / +1.83 / +2.38` | `2.68 / 2.65 / 2.70` | `0.0/0/0.06%` | `26.5 / 31.5 / 27.1` | `4.5 / 5.5 / 4.6` | `+.53/+.55 / +.57/+.59 / +.56/+.58` | `1442.3 / 1338.9 / 1465.4` |
| | `v8_upd500` (`det` / `sto` / `mir`) | `100% / 100% / 95.8%` | `+2.50 / +2.00 / +1.79` | `2.73 / 2.63 / 2.66` | `0.0%` | `27.2 / 29.4 / 31.3` | `4.3 / 5.0 / 4.4` | `+.47/+.48 / +.43/+.46 / +.48/+.50` | `1420.9 / 1364.2` / **`1518.8`** |
| **Scripted** | `Teacher_d0` (`v8`) | `50.0%` (`12/12/0`) | `+0.17` | `2.77` | `0.0%` | `44.1` | `5.4` | `—` | `1129.0` |
| | `v8_bc_init` (`det` / `sto` / `mir`) | `45.8% / 54.2% / 41.7%` | `-0.25 / +0.42 / -0.29` | `3.05 / 2.83 / 2.97` | `0.03/0.01/0.14%` | `43.0 / 40.7 / 45.9` | `2.8 / 4.7 / 3.6` | `+.13/+.18 (-.08) / +.15/+.19 (+.08)` | `1204.1 / 1257.1 / 1243.5` |
| | `v8_best_det` (`upd 375`) (`det`/`sto`/`mir`) | `45.8%` / **`70.8%` / `75.0%`** | `-0.08 / +0.83 / +0.71` | `2.76 / 2.66 / 2.78` | `0.0%` | `46.3 / 43.8 / 48.8` | `6.5 / 6.6 / 7.3` | `+.22/+.27 (-.08) / +.36/+.38 (+.42)` | `1347.2 / 1442.3 / 1420.9` |
| | `v8_upd490` (`det` / `sto` / `mir`) | **`75.0%` / `70.8%` / `75.0%`** | `+1.12 / +0.71 / +1.12` | `2.75 / 2.67 / 2.72` | `0.10/0/0%` | `41.4 / 41.2 / 33.4` | `7.2 / 7.0 / 6.4` | `+.49/+.50 (+.50) / +.40/+.43 (+.42)` | `1442.3 / 1338.9 / 1465.4` |
| | `v8_upd500` (`det` / `sto` / `mir`) | **`75.0%`** / `62.5%` / **`87.5%`** | `+0.75 / +0.54` / **`+1.38`** | `2.66 / 2.68 / 2.65` | `0.02/0/0%` | `38.5 / 44.0 / 41.3` | `6.7 / 6.4 / 7.0` | `+.38/+.39 (+.50) / +.25/+.29 (+.25)` | `1420.9 / 1364.2` / **`1518.8`** |
| **Teacher (d=0)** | `v8_bc_init` (`det` / `sto` / `mir`) | `58.3% / 66.7% / 70.8%` | `+0.46 / +0.58 / +0.42` | `2.95 / 2.92 / 3.02` | `0.48/0.25/0.49%` | `39.8 / 39.1 / 40.9` | `3.2 / 4.6 / 3.8` | `+.19/+.25 (+.17) / +.20/+.20 (+.33)` | `1204.1 / 1257.1 / 1243.5` |
| | `v8_best_det` (`upd 375`) (`det`/`sto`/`mir`) | **`95.8%` / `91.7%`** / `83.3%` | `+1.17 / +1.00 / +1.12` | `2.74 / 2.69 / 2.78` | `0.0%` | `41.2 / 46.1 / 44.3` | `7.3 / 7.4 / 5.8` | `+.42/+.43 (+.92) / +.38/+.41 (+.83)` | `1347.2 / 1442.3 / 1420.9` |
| | `v8_upd490` (`det` / `sto` / `mir`) | **`91.7%`** / `75.0%` / **`91.7%`** | `+1.25 / +0.62 / +1.25` | `2.70 / 2.70 / 2.69` | `0.0%` | `40.3 / 49.3 / 35.8` | `6.8 / 8.2 / 6.3` | `+.46/+.50 (+.83) / +.46/+.50 (+.50)` | `1442.3 / 1338.9 / 1465.4` |
| | `v8_upd500` (`det` / `sto` / `mir`) | **`83.3%` / `83.3%` / `91.7%`** | `+1.04 / +0.88` / **`+1.38`** | `2.74 / 2.68 / 2.74` | `0.0%` | `38.4 / 38.3 / 38.6` | `6.9 / 6.4 / 5.9` | `+.34/+.38 (+.67) / +.33/+.38 (+.67)` | `1420.9 / 1364.2` / **`1518.8`** |
| **Teacher (d=1, 12g)** | `v8_best_det` (`det` / `sto`) | **`83.3%`** (`10/2`) / `50.0%` (`6/6`) | `+1.08 / +0.33` | `2.85 / 2.63` | `0.02% / 0%` | `43.4 / 40.2` | `6.3 / 6.8` | `+.34/+.37 (+.67) / +.35/+.40 (.00)` | — |
| | `v8_upd490` (`det` / `sto`) | `75.0%` (`9/3`) / `66.7%` (`8/4`) | `+0.83 / +0.58` | `2.73 / 2.66` | `0.0%` | `32.5 / 42.5` | `5.9 / 6.1` | `+.48/+.52 (+.50) / +.35/+.40 (+.33)` | — |
| | `v8_upd500` (`det` / `sto`) | **`83.3%`** (`10/2`) / **`83.3%`** (`10/2`) | **`+1.25 / +1.17`** | `2.84 / 2.68` | `0.58% / 0%` | `34.4 / 46.9` | `6.6 / 8.0` | `+.36/+.41 (+.67) / +.31/+.35 (+.67)` | — |

### 2.3 28 Deterministic Tactical Micro-Tests ([`micro_tests.py`](../eval/micro_tests.py))

| Category (Drills) | `Teacher_d0` (`v8`) | `v8_bc_init` (`det` / `sto`) | `v8_upd300` (`det`) | `v8_best_det` (`det` / `sto` / `mir`) | `v8_upd490` (`det`) | `v8_upd500` (`det` / `sto` / `mir`) | `v7_upd500` (`det` / `sto`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4/4` | `3/4` / `4/4` | `4/4` | `4/4` / `4/4` / `4/4` | `4/4` | `4/4` / `4/4` / `4/4` | `4/4` / `4/4` |
| `B_barb_barrel` (4) | `3/4` | `2/4` / `4/4` | `3/4` | `3/4` / `3/4` / `3/4` | `3/4` | `3/4` / `2/4` / `3/4` | `3/4` / `3/4` |
| `C_skeletons_micro` (4) | `4/4` | `4/4` / `4/4` | `4/4` | `4/4` / `4/4` / `4/4` | `4/4` | `4/4` / `3/4` / `3/4` | `4/4` / `4/4` |
| `D_evo_king_discipline` (3) | `3/3` | `3/3` / `3/3` | `2/3` | `3/3` / `3/3` / `3/3` | `3/3` | `2/3` / `3/3` / `2/3` | `3/3` / `3/3` |
| `E_espirit_reset` (3) | `3/3` | `3/3` / `3/3` | `3/3` | `3/3` / `3/3` / `3/3` | `3/3` | `3/3` / `3/3` / `3/3` | `3/3` / `3/3` |
| `F_hog_eq_offense` (4) | **`4/4`** (`+1` vs `v7`) | `3/4` / `3/4` | `1/4` | `1/4` / `2/4` / `1/4` | `2/4` | `2/4` / `1/4` / `2/4` | `1/4` / `1/4` |
| `G_mighty_miner_post2025` (4) | `3/4` | `3/4` / `4/4` | `2/4` | `2/4` / `2/4` / `2/4` | `3/4` | **`1/4`** / **`1/4`** / `2/4` | `3/4` / `4/4` |
| `H_dual_ability_economy` (2) | `1/2` | `1/2` / `1/2` | `1/2` | `1/2` / `1/2` / `1/2` | `1/2` | `1/2` / `1/2` / `1/2` | `1/2` / `1/2` |
| **Total (28)** | **`25/28`** | `22/28` / **`26/28`** | `20/28` | `21/28` / `22/28` / `21/28` | **`23/28`** | **`20/28` / `18/28` / `20/28`** | `22/28` / `23/28` |

**Exact Drill Trajectory (`Teacher_d0 → v8_bc_init → v8_upd490 → v8_upd500`):**
- **Teacher AoE Patch Worked, Then Eroded in PPO:** `Teacher_d0` passed **`4/4`** `F_hog_eq_offense` (fixing `eq_spell_finish_low_tower`, `en_dmg=144>=120`), and `v8_bc_init_sto` hit **`26/28`** (`eq_hit_cannon_and_tower`, `mighty_miner_lane_switch_bomb_vs_swarm`, and `mighty_miner_latest_copy_ability_retarget` all passed!). Yet by `upd 300`, `eq_hit_cannon_and_tower` and `eq_spell_finish_low_tower` **both failed (`en_dmg=0`) across every RL checkpoint (`upd 300`, `375`, `490`, `500`)**.
- **Late `upd 490 → upd 500` Micro-Test Collapse (`23/28 → 20/28 det, 18/28 sto`):** Between `upd 490` and `upd 500`, `upd500_det` additionally broke `evo_cannon_barrage_defense` (`own_loss=611<=400, plays=1`), `mighty_miner_lane_switch_bomb_vs_swarm` (`bomb=False, ab0=False`), and `mighty_miner_4card_cycle_multi_deploy` (`two_alive=False`), while `upd500_sto` also dropped `barb_barrel_vs_musketeer`, `skeletons_surround_musketeer`, and `hog_bridge_punish_open_lane` (`en_dmg=0`).

### 2.4 Head-to-Head Hog 2.6 EQ Mirror Matches (24 Games Each, Including Cross-Version `v7`)

| Matchup | Mode | WR (`W/L/D`) | Crown Diff | Mean Elix (`A / B`) | Cards/G (`A / B`) | Ab/G (`A / B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v8_upd500` vs `v8_bc_init`** | `det` / `sto` | **`87.5%`** (`21/3/0`) / `62.5%` (`15/9/0`) | `+0.83 / +0.29` | `2.78 / 2.75` / `2.77 / 2.71` | `49.8 / 51.2` / `47.7 / 49.0` | `8.7 / 4.4` / `7.9 / 4.7` |
| **`v8_upd500` vs `v8_best_det`** | `det` / `sto` | `45.8%` (`11/13/0`) / `50.0%` (`12/12/0`) | `-0.29 / +0.04` | `2.74 / 2.73` / `2.69 / 2.71` | `45.6 / 45.5` / `51.8 / 52.3` | `4.8 / 5.9` / `7.5 / 7.1` |
| **`v8_upd500` vs `v8_upd490`** | `det` / `sto` | `54.2%` (`13/11/0`) / `58.3%` (`14/10/0`) | `+0.04 / +0.21` | `2.72 / 2.72` / `2.73 / 2.68` | `54.5 / 54.3` / `56.0 / 56.1` | `5.6 / 7.2` / `8.0 / 8.9` |
| **`v8_best_det` vs `v8_upd490`** | `det` / `sto` | **`66.7%`** (`16/8/0`) / `58.3%` (`14/10/0`) | `+0.38 / +0.21` | `2.80 / 2.69` / `2.79 / 2.74` | `59.8 / 59.9` / `67.8 / 67.1` | `7.0 / 8.5` / `9.4 / 11.3` |
| **`v8_best_det` vs `v7_upd420`** | `det` / `sto` | **`37.5%`** (`9/15/0`) / **`29.2%`** (`7/17/0`) | `-0.29 / -0.42` | `2.84 / 2.91` / `2.75 / 2.83` | `60.7 / 54.4` / `52.0 / 46.7` | `7.5 / 13.3` / `7.2 / 11.2` |
| **`v8_upd500` vs `v7_upd420`** | `det` / `sto` | **`16.7%`** (`4/20/0`) / **`20.8%`** (`5/19/0`) | `-0.71 / -0.62` | `2.76 / 2.87` / `2.75 / 2.88` | `48.5 / 43.6` / `52.3 / 47.1` | `5.5 / 9.2` / `6.7 / 10.9` |
| **`v8_best_det` vs `v7_best_det`** | `det` / `sto` | **`25.0%`** (`6/18/0`) / **`25.0%`** (`6/18/0`) | `-0.46 / -0.50` | `2.81 / 2.94` / `2.77 / 2.81` | `53.6 / 47.7` / `56.6 / 51.0` | `5.3 / 11.2` / `7.7 / 10.9` |

*(Zero faults and zero `@10%` elixir freeze across all 336 H2H mirror games; `0.00–0.01%` `@10` elixir.)*

---

## 3. Stage-by-Stage Learning & Behavioral Forensics

### 3.1 Fixed-Probe Card Preferences, Spatial Decomposition, Mirror TV, & Live 300-Play Rollouts

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit`, `tile_H`) on Shared 400-Step Probe & 300-Play Live `det` Rollout vs `ScriptedBot`

| Card (Hog 2.6 EQ) | `v8_bc_init` `P` (`Logit, H_tl`) | `v8_upd300` `P` (`Logit, H_tl`) | `v8_best_det` (`u375`) `P` (`Logit, H_tl`) | `v8_upd490` `P` (`Logit, H_tl`) | `v8_upd500` `P` (`Logit, H_tl`) | Live `det` Plays (`T` / `bc` / `u300` / `u375` / `u490` / `u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MightyMiner`** | `0.348 (-4.00, 0.37)` | **`0.839 (+8.56, 1.31)`** | **`0.909 (+9.48, 0.93)`** | **`0.908 (+6.96, 1.38)`** | **`0.885 (+7.59, 1.26)`** | `26 / 25 / 47 / 46 / 42 / 45` |
| **`Skeletons`** | `0.549 (-1.63, 1.48)` | `0.464 (+0.25, 2.93)` | `0.612 (+1.29, 2.41)` | `0.618 (+0.54, 3.22)` | `0.613 (+0.82, 3.35)` | `50 / 53 / 55 / 61 / 60 / 60` |
| **`ElectroSpirit`** | `0.491 (-1.58, 1.43)` | `0.418 (+0.52, 3.01)` | `0.462 (+1.41, 2.63)` | `0.453 (+0.41, 3.05)` | `0.436 (+0.90, 3.12)` | `51 / 55 / 56 / 58 / 59 / 57` |
| **`BarbLog`** | `0.064 (-5.93, 2.67)` | `0.299 (-0.77, 3.21)` | `0.304 (+0.04, 3.11)` | `0.318 (-0.67, 3.34)` | `0.326 (-0.40, 3.44)` | `29 / 25 / 28 / 36 / 43 / 43` |
| **`Cannon`** | `0.125 (-5.45, 0.78)` | `0.293 (+0.66, 1.79)` | `0.356 (+1.83, 1.69)` | `0.356 (+0.73, 1.95)` | `0.295 (+0.99, 1.93)` | `36 / 37 / 38 / 41 / 44 / 35` |
| **`Firecracker`** | `0.144 (-5.45, 0.86)` | `0.438 (+0.72, 3.17)` | `0.399 (+1.41, 2.46)` | `0.274 (-0.60, 3.05)` | `0.294 (+0.13, 3.24)` | `30 / 34 / 40 / 45 / 28 / 35` |
| **`HogRider`** | `0.306 (-3.85, 0.84)` | `0.438 (+2.01, 1.27)` | `0.186 (+0.78, 1.26)` | `0.219 (-0.87, 1.29)` | **`0.252 (-0.05, 1.22)`** | `29 / 25 / 33 / 13 / 24 /` **`25`** |
| **`Earthquake`** | **`0.701 (-4.98, 2.09)`** | `0.241 (-1.69, 2.60)` | `0.191 (-1.31, 2.71)` | `0.229 (-1.86, 3.22)` | **`0.241 (-1.56, 3.53)`** | `49 / 46 /` **`3 / 0 / 0 / 0`** |

*Hand slot balance `[s0, s1, s2, s3]` in live 300-play `det` rollouts:* `Teacher_d0 = [69, 72, 92, 67]`, `bc_init = [59, 92, 97, 52]`, `upd300 = [61, 83, 58, 98]`, `best_det = [104, 48, 85, 63]`, `upd490 = [79, 55, 79, 87]`, `upd500 = [64, 68, 73, 95]`.

#### `P(PLAY)` by Elixir Bucket, Threat Responsiveness, Spatial Decomposition, Mirror TV, & `AB0`

| Checkpoint | `[0,3)` | `[3,5)` | `[5,7)` | `[7,9)` | `threat_Y` / `threat_N` | `P(AB0\|leg)` | `conv/prior/tot std` | `top1_p` / `H_tl` | `mir_tv (T / S / Tl)` | `Left%` (live) | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v8_bc_init`** | `0.050` | `0.389` | `0.207` | `0.207` | `.437 / .289` | `0.167` | **`3.45 / 1.02 / 3.56`** | **`0.504 / 1.773`** | `(.022, .020, .271)` | `45.7%` | `28 / 89.3% / 17.5 / 3.6%` |
| **`v8_upd300`** | `0.041` | `0.163` | `0.093` | `0.270` | `.397 / .117` | `0.033` | `2.29 / 1.04 / 2.60` | `0.314 / 3.012` | `(.007, .015, .221)` | `43.0%` | `47 / 80.9% / 17.8 / 4.3%` |
| **`v8_best_det`** | `0.081` | `0.219` | `0.093` | `0.433` | `.560 / .184` | `0.050` | `2.61 / 0.98 / 2.85` | `0.319 / 2.813` | `(.016, .020, .235)` | `31.7%` | `50 / 82.0% / 18.3 / 6.0%` |
| **`v8_upd490`** | `0.082` | `0.260` | `0.128` | `0.535` | `.591 / .224` | `0.042` | `1.94 / 1.04 / 2.31` | `0.283 / 3.251` | `(.017, .010, .242)` | `38.3%` | `52 / 59.6% / 18.5 / 17.3%` |
| **`v8_upd500`** | `0.085` | `0.222` | `0.100` | `0.504` | `.576 / .195` | `0.031` | **`1.86 / 1.05 / 2.24`** | **`0.272 / 3.376`** | `(.016, .011, .239)` | **`41.3%`** | `41 / 78.0% / 19.8 / 2.4%` |

#### Placement Geometry Shifts (`mean_row` / `bridge >= 12 %` in 300-Play Live `det` Rollouts)

| Card | `Teacher_d0` | `v8_bc_init` | `v8_upd300` | `v8_best_det` (`u375`) | `v8_upd490` | `v8_upd500` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Cannon`** | `10.08 / 0.0%` | `10.08 / 0.0%` | `10.68 / 10.5%` | `11.22 / 26.8%` | `10.55 / 0.0%` | **`10.17 / 2.9%`** (fixed vs `v7`'s `37.2%`!) |
| **`MightyMiner`** | `13.65 / 96.2%` | `13.16 / 84.0%` | `13.28 / 89.4%` | `13.85 / 97.8%` | `13.98 / 100.0%` | `13.93 / 100.0%` |
| **`Firecracker`** | `7.47 / 40.0%` | `8.74 / 50.0%` | `8.65 / 35.0%` | `11.40 / 53.3%` | `10.89 / 46.4%` | **`11.31 / 48.6%`** (bridge creep vs `v7`'s `7.7%`) |
| **`HogRider`** | `14.00 / 100%` | `14.00 / 100%` | `14.00 / 100%` | `14.00 / 100%` | `14.00 / 100%` | `14.00 / 100%` |
| **`Earthquake`** | `20.59 / 91.8%` | `19.85 / 91.3%` | `23.00 / 100%` (`n=3`) | `— (n=0)` | `— (n=0)` | `— (n=0)` |

*(Zero `AB0` duplicate spam across all checkpoints; `Earthquake` `n=0` in live `det` rollouts from `upd 375` onward.)*

### 3.2 Stage-by-Stage Progression (`Stage 0 → Stage 6`)

1. **Stage 0 — AoE-Patched BC Warm-Start (`upd 0`):**
   - `SearchTeacher` (`25%` `d=1` / `75%` `d=0`) achieved `70.0%` WR in BC collection (`200` raw / `400` post-mirror across 2 ranks). `v8_bc_init` preserved `Earthquake` (`cond_p = 0.701`, `46` live plays, `eq_hit_cannon_and_tower = PASS`) and achieved `26/28` stochastic micro-tests (`1257.1` sto Elo), with sharp `tile_conv` (`conv_std = 3.45`, `H_tile = 1.773`).
2. **Stage 1 — Early Stabilization (`upd 1–50`, `0 → 314k` steps):**
   - DDP ran at **`250.2/s`** (`1,257 s`). `bc_kl` climbed `0.030 → 0.441` until `det_eval @ upd 50` (`0.58 / 1.00`, `det_mean = 0.79 > 0.60`) triggered the **first `anchor_refresh`** (`bc_kl 0.441 → 0.160` at `upd 51`). However, `mir_kl` stayed elevated (`0.195` mean) under `0.12 × 0.50` epoch-0 pressure.
3. **Stage 2 — Pre-Curriculum Drift (`upd 51–100`, `314k → 629k` steps):**
   - `wr100_scripted` rose slowly (`0.391 → 0.427`) while `h_tile` expanded `1.92 → 2.43` and `h_slot_multi` rose `0.67 → 0.85` as `slot_uniform_kl_coef=0.015` pushed against `MightyMiner` slot dominance. `det_eval @ upd 100` (`0.58 / 0.75`) did not improve on `upd 50`, skipping anchor refresh.
4. **Stage 3 — Curriculum & PFSP Entry (`upd 101–200`, `629k → 1.26M` steps):**
   - Entering `search_d0 35% + self_snapshot 25%` cut throughput `243/s → 175/s`. `wr100_self_snapshot` averaged `0.630` and `wr100` climbed to `0.760` at `upd 150` before dipping to `0.570` (`detS=0.50, detT=0.58`) at `upd 200`. `bc_kl` drifted up to `0.581`.
5. **Stage 4 — Mid-Run Recovery & Anchor Refresh (`upd 201–350`, `1.26M → 2.20M` steps):**
   - Strong recovery: `wr100_scripted` climbed from `0.43` (`upd 200`) to `0.66` (`upd 290`), `wr100` hit `0.800` at `upd 300`, and `det_eval @ upd 300` (`0.67 / 0.92`) triggered the **second `anchor_refresh`** (`bc_kl 0.661 → 0.237`). By `upd 300`, however, `Earthquake` had already fallen to `-1.69` logit (`3/300` live plays) and `conv_std` had dropped `3.45 → 2.29` (`H_tile = 3.01`).
6. **Stage 5 — Post-Anneal Peak & `best_det` (`upd 351–425`, `2.20M → 2.67M` steps):**
   - `bc_kl_coef` hit its `0.01` floor at `upd 350`. At `upd 375`, `det_eval` spiked to **`0.92 / 0.83`** (`detMin=0.833`), saving `best_det.pt`, and `upd 400` (`0.83 / 0.92`) triggered the **third `anchor_refresh`** (`bc_kl 0.463 → 0.122`). Crucially, `upd 375` had `25.0 pp` `det-vs-sto` variance vs `ScriptedBot` (`45.8% det` vs `70.8% sto` / `75.0% det_mir`), and `Earthquake` hit `0` live plays.
7. **Stage 6 — Late Stage Under `0.01` Anchor (`upd 426–500`, `2.67M → 3.14M` steps):**
   - Unlike `v7`'s `-115` Elo crash, the `0.01` refreshed anchor held general-deck win rates high: `wr100_scripted` peaked at `0.68` (`upd 482`), `win_rate_100` peaked at **`0.830`** (`upd 492`), `upd 490` reached **`1442.3 det / 1465.4 det_mir`** (`23/28` drills), and `upd 500` reached **`1420.9 det / 1518.8 det_mir`** and **`83.3%` vs `SearchTeacher(d=1)`** (`det` & `sto`). Yet underneath, `H_tile` rose to **`3.312`** (`3.376` probe), `conv_std` sank to **`1.86`**, `upd500` micro-tests fell to `20/28 det` / `18/28 sto`, and `upd 500` lost `16.7%` H2H to `v7_upd420`.

### 3.3 Full-Match Deterministic Replay Forensics ([`runs/replays/`](../runs/replays/))

| Replay (`decision_ticks=10, fast_chain=1`) | Matchup | Outcome (`Time`) | Plays / `AB0` | Mean Elix (`@10%`) | `Left%` | Card Breakdown (`Hog`, `EQ`, `MM`, `FC`, `Can`, `Log`, `Sk`, `ES`) | `v_obs` (`start → end`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| [`kaggle_v8_smoke_upd500_vs_scripted_s10000`](../runs/replays/kaggle_v8_smoke_upd500_vs_scripted_s10000.analysis.json) | `v8_u500` vs `hog_26_musk` (`10000`) | **2–0 W** (`184.1s`) | `34` / `7` | `3.23` (`0.0%`) | `52.9%` | `Hog 4,` **`EQ 0`**, `MM 5, FC 5, Can 2, Log 5, Sk 6, ES 7` | `+0.221 → +0.823` |
| [`kaggle_v8_smoke_upd500_vs_scripted_s10001`](../runs/replays/kaggle_v8_smoke_upd500_vs_scripted_s10001.analysis.json) | `v8_u500` vs `xbow_30` (`10001`) | **2–0 W** (`184.1s`) | `37` / `6` | `2.50` (`0.0%`) | `40.5%` | `Hog 2,` **`EQ 0`**, `MM 5, FC 4, Can 5, Log 7, Sk 7, ES 7` | `+0.218 → +0.769` |
| [`kaggle_v8_smoke_best_det_vs_scripted_s10000`](../runs/replays/kaggle_v8_smoke_best_det_vs_scripted_s10000.analysis.json) | `v8_u375` vs `hog_26_musk` (`10000`) | **3–0 W** (`60.0s`) | `8` / `2` | `3.76` (`0.0%`) | `0.0%` | `Hog 1,` **`EQ 0`**, `MM 2, FC 1, Can 0, Log 1, Sk 1, ES 2` | `+0.206 → +0.854` |
| [`kaggle_v8_smoke_upd500_vs_teacher`](../runs/replays/kaggle_v8_smoke_upd500_vs_teacher.analysis.json) | `v8_u500` vs `Teacher_d0` (`10000`) | **1–0 W** (`184.1s`) | `35` / `9` | `2.78` (`0.0%`) | `37.1%` | `Hog 3,` **`EQ 0`**, `MM 7, FC 4, Can 3, Log 4, Sk 7, ES 7` | `+0.221 → +0.723` |

On the exact `seed=10000` vs `hog_26_musk` benchmark where `v7_upd500` lost `0–1` (`0` HogRiders, `10` AB0s), **`v8_upd500` won `2–0`** (`4` HogRiders, `7` AB0s, `3.23` elixir, `52.9%` left), and **`v8_best_det` 3-crowned in `60.0 s`** — yet **`Earthquake = 0`** in all 4 matches!

---

## 4. Detailed Root-Cause Diagnosis & Weight Drift

### Cause 1 — Mode-Covering `mirror_kl` Spatial Blur (`H_tile = 3.38`, `conv_std: 3.45 → 1.86`) & `mir_tv_tile = 0.239`
- **Exact mechanism ([`training/ppo_learner.py:1963-2016`](../training/ppo_learner.py#L1963-L2016)):** `v8` raised `mirror_kl_coef` (`0.05 → 0.12`) and `mirror_kl_tile_weight` (`0.25 → 0.50`), multiplying effective tile symmetry penalty by **`4.8×`** (`0.0125 → 0.060`), while setting `mirror_kl_epochs: 1`. Because `kl_mir_tl = _categorical_forward_kl(mir_tl_unflip, lp_tile_cur)` computes $\text{KL}(\text{stopgrad}(p_{\text{mir}}) \| p_{\text{cur}})$, whenever `p_cur` and `p_mir` place mass on slightly different tiles (`mir_tv_tile = 0.22–0.24`), minimizing forward KL forces `p_cur` to **cover both its own mode and the mirrored policy's mode**, flattening `tile_conv` logits (`conv_std: 3.45 [bc_init] → 2.61 [u375] → 1.94 [u490] → 1.86 [u500]`; `top1_p: 0.504 → 0.272`) and driving `H_tile` up to `3.312` logged / `3.376` probe.
- **Why `mir_tv_tile` didn't drop below `0.22`:** With `mirror_kl_epochs=1`, epochs `1` and `2` run pure PPO without any symmetry penalty, undoing epoch-0 tile alignment. That residual asymmetry (`0.239`) explains why test-time `mirror_average` (`det_mir`) gave a massive **`+97.9` Elo** boost at `upd 500` (`1420.9 → 1518.8`) and **`+73.7` Elo** at `upd 375` (`1347.2 → 1420.9`).

### Cause 2 — `Earthquake` Deterministic Extinction (`0` Live Plays) & `MightyMiner` Logit Dominance (`+7.59` vs `-1.56`)
- **Why `Teacher_d0` (`25/28`) & `bc_init_sto` (`26/28`) didn't save `Earthquake` in PPO:**
  1. **Spatial blur kills spell credit:** A spell like `Earthquake` (`radius=3.5` tiles) must hit a Princess Tower + defensive building simultaneously to return positive damage advantage over its `3` elixir cost. Under `tile_H = 3.22–3.53` (`upd 490–500`), `Earthquake` placements disperse across the opponent's half (`std` collapsed to `1.86`), yielding negative PPO advantage vs troops/buildings (`Cannon`, `MightyMiner`, `Skeletons`) that have forgiving placement zones (`tile_H = 1.2–1.9`).
  2. **Softmax KL masks argmax death:** `slot_uniform_kl_coef=0.015` kept `Earthquake`'s softmax probability at `cond_p = 0.241`, hiding the fact that `MightyMiner` (`+7.59`), `Cannon` (`+0.99`), `ElectroSpirit` (`+0.90`), `Skeletons` (`+0.82`), `Firecracker` (`+0.13`), `HogRider` (`-0.05`), and `BarbLog` (`-0.40`) **all outranked `Earthquake` (`-1.56`)** in `slot_head`! Under deterministic argmax, `Earthquake` loses to every other legal card in hand (`0` plays in `live300` and all `4` replays), failing `eq_hit_cannon_and_tower`, `eq_spell_finish_low_tower`, and crippling `v8` in Hog 2.6 EQ mirrors vs `v7` (`16.7%–37.5%`).

### Cause 3 — Why `v8` Lost H2H Mirrors to `v7` (`16.7%–37.5%`) & Dropped Micro-Tests at `upd 500`
- **Mirror-match mismatch (`v8` vs `v7_upd420`):** In Hog 2.6 EQ mirrors, `v8` played more cards at lower elixir (`mean_elix 2.75–2.84` vs `v7`'s `2.83–2.94`; `48.5–60.7` vs `43.6–54.4` cards/g), triggered fewer `AB0` abilities (`5.3–7.5` vs `v7`'s `9.2–13.3`), pushed `Firecracker` forward (`48.6–53.3%` bridge vs `v7`'s `7.7–12.1%`), and played **`0` `Earthquake`s** while `v7` used `Earthquake` (`0.116–0.147`) to punish `v8`'s `Cannon` and `Firecracker`.
- **Late `upd 490 → upd 500` micro-test erosion (`23/28 → 20/28 det, 18/28 sto`):** As `conv_std` fell to `1.86` and `p_ab0_legal` dropped to `0.031` (`0.167` at `bc_init`), `upd 500` stopped firing `AB0` in `mighty_miner_lane_switch_bomb_vs_swarm` (`ab0=False`), failed `mighty_miner_4card_cycle_multi_deploy`, and mis-placed `Evo Cannon` in `evo_cannon_barrage_defense` (`own_loss=611<=400`).

### Cause 4 — What `v8` Unambiguously Fixed (And `det_eval` Selection Noise)
- **Major wins to preserve:** (1) **2x T4 DDP + `mirror_kl_epochs=1`** boosted throughput `+32%` (`138.6 → 183.0/s`, `4.77 h`), (2) **`bc_kl_coef_end=0.01` + `anchor_refresh=50`** stopped `v7`'s Stage 6 Elo collapse (`1285.4 → 1420.9 det / 1518.8 det_mir`, **`83.3%` vs `SearchTeacher(d=1)`**), (3) **`slot_uniform_kl_coef=0.015`** cured `HogRider` collapse (`0.082 → 0.252`, `25` live plays), (4) **`Cannon` bridge creep** dropped `37.2% → 2.9%` (`mean_row = 10.17`), and (5) **`AB0` spam** dropped (`near_pct` `56.4% → 78.0%`, `own_waste` `2.4%`).
- **`det_eval` selection:** `upd 375` (`detMin=0.833`) locked `best_det.pt` on a 24-game sample despite having `45.8% det` vs `ScriptedBot` on the full gauntlet (`-25.0 pp` det/sto gap). Using `det_mean_wr` (or evaluating with `mirror_average=True` / `16` eps) avoids locking noisy `det`-only spikes.

### Module Parameter Drift & Adam Diagnostics (`bc_init → upd 300 → best_det (375) → upd 490 → upd 500`)

| Module Group | Params | `bc_init` Norm | Drift `bc→300` | Drift `bc→375` | Drift `bc→490` | Drift `bc→500` | Drift `375→500` | Adam `grad_rms` (`u500`) | Audit Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `encoders` | `90,860` | `27.304` | `9.22%` | `9.59%` | `10.15%` | `10.21%` | `3.19%` | `0.000929` | Healthy & stable |
| `spatial_stem` | `25,824` | `8.647` | `17.67%` | `18.85%` | `19.19%` | `19.31%` | **`7.08%`** | `0.002139` | Most active feature adaptation |
| `res_blocks` | `154,392` | `25.310` | `17.79%` | `18.69%` | `19.75%` | `19.83%` | **`6.54%`** | `0.000975` | Steady trunk evolution |
| `gru` | `197,376` | `27.825` | `15.46%` | `16.21%` | `17.07%` | `17.09%` | `5.03%` | `0.000803` | Clean temporal memory |
| `head_type` | `13,828` | `13.972` | `7.31%` | `8.25%` | `8.91%` | `9.09%` | `2.57%` | `0.000542` | Well-calibrated gating (`0%` @10 freeze) |
| `head_slot` | `23,617` | `12.183` | `20.13%` | `21.58%` | `23.22%` | **`22.98%`** | `4.69%` | `0.001464` | **`MM +7.59` vs `EQ -1.56` logit spread** |
| `head_tile_conv` | `20,425` | `11.577` | `13.99%` | `14.89%` | `15.74%` | `15.83%` | `5.02%` | **`0.004423`** | **Flattened by `4.8×` forward `mir_kl` (`std 3.45→1.86`)** |
| `head_tile_prior` | `1,852` | `6.252` | `5.71%` | `5.75%` | `5.97%` | `6.05%` | `2.31%` | `0.003437` | Stable symmetric tile prior |
| `critic_v_full` | `40,401` | `20.752` | `13.81%` | `14.70%` | `15.69%` | `15.71%` | `2.91%` | `0.000102` | Tightly calibrated (`EV ≈ 0.87`) |
| `critic_v_obs` | `33,409` | `16.071` | `18.57%` | `19.51%` | `20.44%` | `20.56%` | `4.27%` | `0.000157` | Healthy (`vo_loss 0.022–0.040`) |

---

## 5. Actionable Improvement Plan (`v9` / Full-Scale Blueprint)

### Priority 0 — Eliminate Spatial Blur & Enforce True Symmetry (`H_tile <= 2.4`, `mir_tv_tile < 0.08`)
1. **Replace Forward `KL(stopgrad(p_mir) || p_cur)` on `tile` with Symmetric JS / Logit-MSE (or Architectural Logit Averaging):**
   - In [`training/ppo_learner.py:1963-2016`](../training/ppo_learner.py#L1963-L2016), replace `_categorical_forward_kl(mir_tl_unflip, lp_tile_cur)` (which blurs multi-modal tiles into high entropy `3.38`) with either:
     - **Logit-MSE on legal tiles:** `0.5 * ((mir_tile_logits_unflip - cur_tile_logits)**2 * tile_mask).mean()` (zero entropy inflation!), **or**
     - **Reverse / JS divergence (`0.5*(KL(cur || mir) + KL(mir || cur))`)** with `mirror_kl_tile_weight: 0.50 → 0.25` and `mirror_kl_coef: 0.12 → 0.08`, applied across **all `3` epochs** on `50%` of minibatches (`~0%` net compute increase vs `epochs=1`, while preventing epochs 1–2 from un-mirroring!).
   - Alternatively, for deployment/training parity, test **in-forward logit symmetrization** (`0.5 * (logits(s) + unflip(logits(mir(s))))`) on `phase1_smoke` (`mir_tv_tile = 0.000` guaranteed, zero `mir_kl` loss needed!).

### Priority 1 — Revive `Earthquake` in PPO & Preserve `bc_init` Micro-Skills (`>= 25/28` Drills)
1. **Prevent `Earthquake` Logit Starvation (`-1.56 → >= 0.0`):**
   - Raise `slot_uniform_kl_coef: 0.015 → 0.025` (or add a small `slot_logit_l2_coef = 0.002` on centered legal `slot_logits`) so `MightyMiner` (`+7.59`) cannot push `Earthquake` (`-1.56`) 9 logits below the top slot and starve it under `det` argmax.
   - Increase `bc_warmstart.epochs: 8 → 12` (or `episodes: 200 → 300`) so `eq_spell_finish_low_tower` passes deterministically in `bc_init` before PPO starts.
2. **Preserve Tactical Micro-Test Discipline (`bc_init_sto 26/28 → upd500 25+/28`):**
   - Keep `anchor_refresh_interval: 50`, `bc_kl_coef_end: 0.015` (slightly firmer than `0.01` to preserve `AB0` swarm bombs & `Evo Cannon` defense), and gate `anchor_refresh` on **`det_mean_wr`** (across `ScriptedBot` + `SearchTeacher(d=0)` with `det_eval_episodes: 16`) rather than `det_min_wr` alone, so noisy `12`-episode spikes like `upd 375` (`45.8%` full gauntlet) don't lock `best_det.pt` or pollute the anchor.
   - Slightly curb `Firecracker` forward creep (`11.31 / 48.6%` bridge) and low-elixir over-cycling (`2.66` elixir) by nudging `SearchTeacher` / reward (`lambda_high_elixir_wait` unchanged at `0.005`, `ent_tile_weight` kept low at `0.0015`).

### Summary `v8 → v9 / Full-Scale` Diff Table

| Parameter / Fix | `v8` (`phase1_smoke`) | Proposed `v9` / `phase1_default` | Target Metric / Fix |
| :--- | :---: | :---: | :--- |
| `mirror_kl` formulation & cadence | Forward KL, `coef=0.12`, `tile_w=0.50`, `epoch 0` | **Logit-MSE or JS**, `coef=0.08`, `tile_w=0.25`, **`50%` mbs all epochs** | Cuts `mir_tv_tile < 0.08` & restores `H_tile <= 2.3` (`conv_std >= 2.8`) |
| `slot_uniform_kl_coef` (+ logit reg) | `0.015` (no logit cap) | **`0.025`** (+ optional `slot_logit_l2=0.002`) | Stops `EQ -1.56` deterministic death (`EQ` live plays `0 → 25+`) |
| `bc_warmstart` (`episodes` / `epochs`) | `200` / `8` | **`300` / `12`** (`2x T4` takes only `+2 min`) | Locks `eq_spell_finish_low_tower` into `bc_init_det` |
| `bc_kl_coef_end` & `best_det` key | `0.01`, `det_min_wr` (`12` eps) | **`0.015`**, **`det_mean_wr`** (`16` eps, `det_eval_interval=25`) | Eliminates `upd 375` `best_det` noise (`45.8%` Scripted) & late drill drop |
| Model Scale (`configs/phase1_default.yaml`) | `642k` (`channels=48, gru=128`) | **`2.42M` (`channels=96, gru=256`, `6` blocks)** after `v9` 250-upd gate | Fixes `det-vs-sto` gap & unlocks `>= 25/28` tactical capacity |

---

## 6. Continue Training vs. Start a New Round Decision

### Quantitative Option Comparison

| Option | Starting Weights | Expected Outcome | Critical Assessment / Verdict |
| :--- | :--- | :--- | :--- |
| **A1. Continue from `v8_upd500`** | `latest.pt` (`642k`, `upd 500`, `1420.9 det / 1518.8 mir` Elo) | **Poor** | `conv_std` is already collapsed to `1.86` (`H_tile = 3.38`), `Earthquake` is extinct in live `det` play (`0/300`, `-1.56` logit), micro-tests fell to `20/28 det / 18/28 sto`, `lr` is annealed to `1e-4`, and `v8_upd500` loses **`16.7%`** H2H to `v7_upd420`. Resuming cannot revive `Earthquake` against an `upd 400` anchor that already dropped it. **Do NOT resume `upd 500`.** |
| **A2. Continue from `v8_upd490` (or `v8_best_det`)** | `upd 490` (`642k`, `1442.3 det / 1465.4 mir`, `23/28` drills) | **Limited (`~1450–1480` Elo)** | `upd 490` is a decent `642k` interim artifact if deploying with `mirror_average=True` (`1465.4` Elo, `75%` Scripted, `91.7%` Teacher_d0), **but** it still has **`0` live `Earthquake` plays** (`-1.86` logit), `H_tile = 3.25`, `mir_tv_tile = 0.242`, loses `66.7%` det H2H to `v8_best_det` & `~62–83%` to `v7_upd420`, and `642k` weights cannot transfer to `2.42M` `phase1_default`. |
| **B. Start a New `v9` Round From Scratch** | Fresh `bc_init` + symmetric/non-blurring `mirror_kl` + `slot_uniform_kl=0.025` | **High (`>= 75%` Scripted, `< 5%` gap, `>= 25/28` drills, `H_tile <= 2.3`)** | **Recommended.** Fixes both `v8` regressions (`mirror_kl` forward-KL spatial blur and `Earthquake` argmax death) at the root, preserves `v8`'s `183/s` (`4.77 h`) 2x T4 DDP pipeline and Stage 6 stability, passes a fast 250–300 upd `v9` smoke gate (`~2.8 h`), and then scales directly to [`configs/phase1_default.yaml`](../configs/phase1_default.yaml) (`2.42M` params). |

### Final Decision: **START A NEW ROUND FROM SCRATCH (Do NOT Continue `v8`)**

1. **Do NOT continue training `v8_upd500` or `v8_best_det`:** Although `v8_upd500` (`det_mir = 1518.8` Elo, `83.3%` vs `SearchTeacher(d=1)`) and `v8_upd490` (`det = 1442.3`, `23/28` drills) solved `v7`'s Stage 6 collapse, `v8`'s `4.8×` mode-covering `mirror_kl` collapsed spatial sharpness (`conv_std: 3.45 → 1.86`, `H_tile = 3.38`) and left `Earthquake` dead under deterministic argmax (`0` live plays, `-1.56` logit), causing `v8` to lose **`62.5%–83.3%`** of H2H Hog 2.6 EQ mirrors to `v7`. *(If an immediate interim `642k` inference checkpoint is needed before `v9`, use **`v8_upd500` with `mirror_average=True`** [`1518.8` Elo] for general meta opponents or **`v8_upd490`** for raw `det` [`1442.3` Elo, `23/28` drills].)*
2. **Recommended path — Start a fresh `v9` run from `Stage 0` with the Priority 0 + Priority 1 fixes:**
   - Replace forward-KL `mirror_kl` on `tile` with **logit-MSE (or JS)** at `tile_w=0.25, coef=0.08` across `50%` of minibatches in all `3` epochs so `mir_tv_tile < 0.08` without flattening `tile_conv`.
   - Raise `slot_uniform_kl_coef: 0.015 → 0.025`, `bc_warmstart` to `300 eps / 12 epochs`, `bc_kl_coef_end: 0.015`, and select `best_det` by `det_mean_wr` over `16` episodes.
   - Verify all 9 exit gates in a **250–300 update `v9` smoke run (`~2.8 h` on 2x T4 DDP)**, then promote immediately to **`configs/phase1_default.yaml` (`2.42M` params)** on 2x T4 DDP.
