# Kaggle T4 Run Audit Report — `phase2b_hog26_2p4m_v25` (`u1 → u250`, 2.39M Steps) & Phase A Gate / Search Validation

**Run ID / Kernel:** `izyghk/notebookf4964cd2cc` (`phase2b_hog26_2p4m_v25`, commit [`c6d9084`](https://github.com/misterissac/royaleengine/commit/c6d9084)) · `KernelWorkerStatus.COMPLETE`  
**Parallel TPU Kernel:** `izyghk/royaleengine-tpu-v3-1-exit` (`phase3_tpu_v31_exit_v2`) · `KernelWorkerStatus.CANCELLED` *(Dec 25 stale queue entry cancelled on 2026-12-27; pre-`f7ecaae` / pre-`c6d9084`; `0` output files, `0` logs)*  
**Audit Date:** 2026-12-27 *(Synthesized against [`implementation_plan.md`](file:///Users/issaccheung/Code/royaleengine/docs/implementation_plan.md) v2.1 and [`post_v24_project_audit_report.md`](file:///Users/issaccheung/Code/royaleengine/docs/post_v24_project_audit_report.md))*  
**Artifacts Verified Locally:** [runs/phase2b_hog26_2p4m_v25/](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v25/) (`13` verified files including `latest.pt`, `best_det.pt`, `best_el.pt`, `kaggle_phase2b_hog26_2p4m_v25.yaml`, `metrics.jsonl`, and `kaggle_u1_u250.log`)

> **Verified Artifacts (`runs/phase2b_hog26_2p4m_v25/`):**
> - **Checkpoints (`raw` / `ema` / `anc` / `frz` sha256 prefixes):**
>   - `best_det.pt` (`ee9cc0b8e5eaacb1`, `101.87 MB`), `best_el.pt` (`9981119231148384`, `101.87 MB`), and `top_det_u75.pt` (`e6d5a3cfff5082ce`, `101.88 MB`): `u75`, `714,907` steps (`raw=ema=91ad54d5938417f2`, `anc=8f640f9b3f5e7734`, `frz=bda4fb0cfa385df7`, `9` snapshots `[0..8]` with `246/475 = 51.79%`, `ada_mult=0.75`).
>   - `ckpt_u100.pt` (`989cb2e700132171`, `106.75 MB`): `u100`, `952,745` steps (`raw=ema=f8894345f769e2f3`, `anc=8e3ed55eede4c031`, `frz=bda4fb0cfa385df7`, `10` snapshots `[0..9]` with `313/632 = 49.53%`, `ada_mult=0.75`). `top_det_u100.pt` (`57174c35e827614a`, `106.75 MB`) has identical `raw/ema` and pre-refresh `anc=8f640f9b3f5e7734`.
>   - `ckpt_u200.pt` (`ae46d442e5d6cf9a`, `116.48 MB`): `u200`, `1,908,788` steps (`raw=ema=56392d9a2d4bb1e6`, `anc=f8df7f79452272dc`, `frz=bda4fb0cfa385df7`, `12` snapshots `[2..13]` with `457/971 = 47.06%`, `ada_mult=0.75`). `top_det_u200.pt` (`d19a081f9870cc46`, `116.49 MB`) has pre-refresh `anc=cc1b8cc19a181437`.
>   - `latest.pt` (`d2951589b9b33566`, `116.45 MB`): `u250`, `2,386,227` steps (`raw=0cd90ea0b33b9b97`, `ema=20b00ed7602b1c7c`, `anc=b8a86fff62fe8102`, `frz=bda4fb0cfa385df7` [`v24_u250_ema`], `12` snapshots `[4..15]` with `435/964 = 45.12%` cumulative WR, `2,529,475` params, `encoder_version=v3.0`, `ada_mult=0.75`).
> - **Buffers, Logs & Config:**
>   - `bc_aux_chunks_v25.pt` (`68c5b3bfcb85a907`, `72.34 MB`): `70` chunks (`38` `is_micro_drill`, `32` static `d0/d1`, `0` `el_relabel`), `1,608` post-burn valid frames (`1,864` total), `144` post-burn play frames (`162` total), `17` post-burn `ab` frames (`28` total), **`bad_mask=0`**, and **`is_eq_play` present in `70/70` chunks with `0` mismatches against 1-based `build_is_eq_lut` (`31` post-burn EQ plays)**.
>   - `sil_chunks.pt` (`0becdfb9facba88b`, `132.51 MB`): `80` `everlight` (`1,850` post-burn valid, `254` play, `24` `ab`, `18` EQ) + `48` `mirror` (`1,082` post-burn valid, `136` play, `23` `ab`, `6` EQ), **`bad_mask=0`**, **`0` `is_eq_play` vs LUT mismatches**.
>   - `metrics.jsonl` (`826aeb0ddb89a06f`, `0.40 MB`, `250` rows `u1..u250`, exact byte parity between root output and `runs/phase2b_hog26_2p4m_v25/metrics.jsonl`).
>   - `kaggle_phase2b_hog26_2p4m_v25.yaml` (`33b45e6c598f344c`, `0.01 MB`) & `kaggle_u1_u250.log` (`6d05011a9c43c97f`, `0.69 MB`, `12,369` lines).

---

## Executive Summary

`phase2b_hog26_2p4m_v25` served as the **final `2.53M` `v3.0` `2× T4` bridge run** (`c6d9084`), warm-started from `v24/latest.pt` (`u250_ema`) with `build_is_eq_lut` fixed for 1-based `hand_ids`, `mirror_kl_coef: 0.20` (`peak_weight: 0.30`), `bc_aux_drill_tile_weight: 0.50` + `bc_aux_drill_paired_mirror: true`, `bc_aux_eq_weight: 5.5`, `bc_aux_drill_ab_type_weight: 3.0`, calmer `lr: 8e-5 → 2.5e-5`, ZPD Meta PFSP (`EL=0.52`, `S=0.10`, `pfsp_floor=0.35`, `focus_min_wr=0.10`), and `48g` `DET_EVAL` (`24` Meta + `24` Mirror). Under `max_wall_minutes: 690.0` (`11.58h` total wall), it completed **`2,386,227` steps (`u250`)** at **`58.94 sps`** (`0` faults).

**What `v25` Improved:**
- **Micro-Test Record & `bc_aux_drills` Tile Fit:** Hit **`27/29` (`93.1%`)** at `u75`/`u100` (`det` & `mir`) and **`26/29` (`89.7%`)** at `u200`/`u250` (up from `24/29` in `v24`), solving `anti_eq_high_cannon_vs_hog_eq`, `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control` (`8/8` on `G+H` post-2025/dual-ability drills). `bc_aux_drills tile_nll` dropped **`5.388 → 4.013`** (`EQ tile_nll` `4.097 → 2.744`, `AB type_nll` `1.408 → 0.454`).
- **Mirror Asymmetry & `Self-Cycle` Stability:** `355`-step `mir_tv_tile` fell **`-15.9%`** (`0.0687 → 0.0578`), `Self-Cycle` slot flips collapsed to **`0.0%`**, Gauntlet `mir` Elo recovered **`1580.9 → 1666.7`**, `v25_u250_ema (det)` beat `v23_u253_ema` **`75.0%` (`18-6, +0.583 cd`)** and `v25_u75_ema` **`79.2% mir` (`19-5`)**, and live Meta losses recorded **`3.1%–4.6%`** high Cannons (`y >= 12`, vs `0/182 = 0.0%` in `v24`).
- **Clean `@10` Discipline & Zero Spikes:** `0` `bc_aux` spikes (`max = 3.0214`) and `0/0` clean `@10` stalls in `v25_u250_ema`.

**Why `v25` Missed the Exit Gates (Confirmed by Powered `eval/rl_gate.py` & Phase A Search Check):**
1. **`v25_u250_ema (mir)` Regressed Against `Everlight v15` Meta (`25.0%` on `19k`, `18.75%` on `48g` `rl_gate` `30k`):** Despite `T=0.5` hitting `54.2% (13-11)` on `19k` (`21%` on Kaggle `s20k`) and `v25_u250_raw (det)` hitting `45.8%`, `v25_u250_ema` dropped from `v24_u250_ema`'s `50.0% (19k)` / `25.0% (30k)` down to **`25.0% mir / 33.3% det (19k)`** and **`9/48 = 18.75%`** in `eval/rl_gate.py` (`delta_score = -0.0625`, 95% cluster CI `[-0.2083, +0.0833]`, McNemar `p = 0.607`; `0/4` vs `split_lane`, `0/4` vs `bridge_spam`, `0/2` vs `bait`). Meanwhile `48g` `DET_EVAL` still mis-selected **`u75` (`best_det.pt`)**, which scored only **`20.8%`** (`19k` Meta) and lost **`5-19` (`20.8% mir`)** to `u250`.
2. **Drill-to-Live Anti-EQ Transfer Failed (`(9, 10)` Persistence):** Step-by-step tracing of `anti_eq_high_cannon_vs_hog_eq` proved **`u75`, `u100`, and `u250` all still played Cannon at `(9, 10)` on step 0** (`u100`/`u250` only "passed" because `Skeletons` + `ElectroSpirit` + `BarbLog` kept tower loss under threshold), while live Meta losses still had **`95.4%–96.9%`** low-center Cannons (`4/87 det`, `3/96 mir`) and `32` (`det`) / `191` (`mir`) `missedEQ` windows.
3. **`bc_aux_drill_ab_type_weight=3.0` Induced Live `AB0` Over-Triggering & `EQ` Displacement:** Live Meta ability usage tripled (`1.08 → 3.12 ab/g` in `mir`, `0.79 → 2.42` in `det`), while Hog Mirror losses cast **`0 EQ + 0 Log`** in `6/6 det` and `4/4` early `mir` losses.
4. **Structural `v3.0` Blockers (`B1–B7`) & Phase A `rollout_search.py` Finding:** Stacked-unit decks (`recruits_fireball_bait 0.0020`, `3m_pump_bait 0.0253`, `giant_double_prince 0.0284`, `mk_ram_rider 0.0484`, `goblin_giant_sparky 0.0646`) remain unplayable under `ObsEncoder v3.0` winner-take-all tile overwrites (`B1`). Furthermore, benchmarking Phase A's initial **`search/rollout_search.py` v1** (`2` worlds × `6` candidates, `mean = 57.8 ms`) directly on `v24_u250_ema` (`16g` paired vs 0-ply via `eval/rl_gate.py`) exposed a critical leaf-critic flaw: **`v24`'s noisy `P_win`/`V_obs` (`Brier = 0.1645–0.1948`) rated `ACTION_WAIT` higher than `PLAY` at 10 elixir, triggering `72.2%` (`13/18`) clean `@10` stalls and scoring `37.5%` vs `43.75%` (`delta = -0.0625`, `p = 1.0`)**. Adding the `@10` anti-stall guard (`anti_stall_elixir=9.8`), `"auto"`/`"heuristic"` opponent-reply resolution, and `min_override_margin=0.03` in `v1.1` eliminated clean `@10` stalls (`0/0 = 0.0%`) and lifted `v24_u250_ema + search` to **`50.0%` (`8/16`) vs `43.75%` (`7/16`)** (`delta = +0.0625`, `audit.passed=true`).

**Verdict:** Enforce the [`implementation_plan.md`](file:///Users/issaccheung/Code/royaleengine/docs/implementation_plan.md) v2.1 hard stop: **zero `v26+` tweaks on `2.53M v3.0`**. The stale Dec 25 Kaggle TPU job has been **cancelled**, Phase A hardening (`rollout_search.py` v1.1 `@10` / `opp_reply` / margin guards + batched `PolicyWrapper` in `eval/rl_gate.py`) is verified and committed on `phase-a`, and the project now moves cleanly into **Phase B (`EntitySpatialZ2Net` `v3.2` + `1× Regular-Rep Z_2` + zero-pro-replay `Colab L4` shards → offline `TPU v5e-8` BF16 pretraining + `8×` Ghost Review)**.

### Exit-Gate Scorecard (`v16 → v25` + Phase A Gate/Search)

| Metric | `v19` (`u280`) | `v20` (`u200`) | `v22` (`u216`, `hp_off`) | `v23` (`u253`, `hp_off`) | `v24` (`u250`, `det` / `mir`) | `v25` (`u250`, `det` / `mir`) | Target |
|---|---:|---:|---|---|---|---|---:|
| Throughput (`sps`) | `64.61` | `63.94` | `63.51` | `59.66` | `58.64` (`2.39M`) | `58.94` (`2.39M`) | `>= 150–200` *(Ph C)* |
| Random / Search (`24g det`) | `95.8% / 79.2%` | `100% / 83.3%` | `100% / 79.2%` | `100% / 91.7%` | `100% / 70.8%` (`83.3% mir`) | `100% / 75.0%` (`79.2% mir`) | `100% / >= 85%` |
| `D0` / `D1` (`24g/12g det`) | `91.7% / 100%` | `91.7% / 100%` | `91.7% / 100%` | `95.8% / 100%` | `91.7% / 100%` | `91.7% / 100%` (`100%/100% mir`) | `>= 95% / 100%` |
| Gauntlet `Elo` (`det` / `mir`) | `1804 mir` | **`1872.4 mir`** | `1606.6 / 1634.9` | `1746.7 / 1580.9` | `1557.5 / 1580.9` (`1703.3 raw`) | `1580.9 / 1666.7` (`1634.9 u75`) | **`>= 1800+`** |
| `Everlight v15` Meta (`24g 19k`) | `29.2%` | `33.3%` | `37.5%` | `41.7%` | `29.2%` / **`50.0%`** | `33.3%` / `25.0%` (**`54.2% T0.5`**, `45.8% raw`) | **`>= 50%`** *(Ph B `>=62%`)* |
| `Everlight v15` Meta (`48g 30k`) | — | — | — | — | `25.0% mir` (`12/48`) | `18.75% mir` (`9/48`) | **`>= 62–68%`** *(Ph A/B)* |
| `Everlight v15` Mirror (`24g 19k`) | `37.5%` | `20.8%` | **`50.0%`** | `33.3%` | `37.5%` / **`50.0%`** | `37.5%` / `45.8%` (`+0.208 cd`) | **`>= 55%`** |
| Micro-Tests (`29` drills, `det/sto/mir`) | `24–25/28` *(orig)* | `24/28` *(orig)* | `21/20/21` *(28 upg)* | `22/29 det` | `24/24/24` (`25/29 u100`) | **`26/23/26`** (**`27/29` `u75/u100`**) | **`>= 27/29` (`32/32`)** |
| Clean `@10` Wait (`w10_cln`) | `0.000` | `0.000` | `3/4 = 0.750` | `0/1 = 0.000` | **`0/0 = 0.000`** *(search v1.1 `0/0`)* | **`0/0 = 0.000`** | **`<= 0.02`** |

---

## 1. Operational Timeline, Seed Hydration, Buffers, `build_is_eq_lut` & TPU Status

### 1.1 `phase2b_hog26_2p4m_v25` Timeline (`u1 → u250`) & Buffer Forensics

- **Run Duration & Timing Breakdown:** `250` PPO updates · `2,386,227` env steps · `40,488.5 s` (`11.25 h`) metrics clock · `41,705.9 s` (`11.58 h`) kernel wall clock (**`58.94 sps` overall**).
  - Non-`u25`-modulo updates averaged **`163.29 s`** (`58.79 sps`), `u25`-modulo eval intervals averaged `130.47 s`, and `u50`-modulo milestones averaged `129.17 s` (`bc_aux_el_relabel_interval: 0` skipped relabel overhead). `max_wall_minutes: 690.0` (`11.5h`) triggered cleanly after `u250` `DET_EVAL` (`41,659.3 s`), syncing `latest.pt` at `41,691.6 s` (`11.58h`).
- **Warm-Start & Seed Hydration:** Initialized weights (`init_use_ema: true`), `anchor_model`, and `frozen_bc_model_state` (`bda4fb0cfa385df7`, `0.004 → 0.001`) from `v24/latest.pt` (`u250_ema`, `soup_alpha: 0.00`), seeded `6` historical snapshots (`v21/best_det`, `v22/latest`, `v23/latest`, `v24/ckpt_u100`, `v24/ckpt_u200`, `v24/latest`), and reset cosine LR (`8.0e-5 → 2.5e-5` over `290` updates).
- **Startup & Online Buffers (`bc_aux_chunks_v25.pt`, `sil_chunks.pt`):**
  - Startup built `70` initial `bc_aux` chunks (`144` post-burn play frames, `56` [`38.9%`] spell frames, `11` post-burn `ab` frames):
    - `is_micro_drill` (`38` chunks): `840` post-burn valid (`840` total), `40` post-burn play (`Earthquake=11, Cannon=9, BarbLog=7, Skeletons=4, HogRider=4, Firecracker=2, ElectroSpirit=2, MightyMiner=1`), `10` post-burn `ab`, **`bad_mask=0`**.
    - Static `d0/d1` (`32` chunks): `768` post-burn valid (`1,024` total), `104` post-burn play (`Earthquake=20, BarbLog=18, Skeletons=15, Cannon=15, ElectroSpirit=14, HogRider=10, MightyMiner=10, Firecracker=2`), `7` post-burn `ab`, **`bad_mask=0`**.
  - `sil_chunks.pt` (`132.51 MB`, **`bad_mask=0`**):
    - `everlight` (`80` chunks): `1,850` post-burn valid (`2,475` total), `254` post-burn play (`BarbLog=69, ElectroSpirit=47, Skeletons=43, Firecracker=29, Cannon=20, MightyMiner=19, Earthquake=18 [7.1%], HogRider=9`), `24` post-burn `ab`; AWR `p25=1.1902, med=1.4702, mean=1.5096, p75=1.8764, cap2%=21.26%`.
    - `mirror` (`48` chunks): `1,082` post-burn valid (`1,455` total), `136` post-burn play (`Cannon=27, Skeletons=22, BarbLog=20, ElectroSpirit=18, Firecracker=17, HogRider=16, MightyMiner=10, Earthquake=6 [4.4%]`), `23` post-burn `ab`; AWR `p25=1.1326, med=1.2937, mean=1.4169, p75=1.6469, cap2%=19.12%`.
- **Verified `build_is_eq_lut` Fix (`c6d9084`):** Every chunk in `bc_aux_chunks_v25.pt` (`70/70`) and `sil_chunks.pt` (`80/80` EL, `48/48` Mirror) now stores `is_eq_play` aligned to 1-based `hand_ids` (`0` = pad), with **`0` mismatches** against `build_is_eq_lut` (`31/31` in `bc_aux`, `18/18` in `sil_everlight`, `6/6` in `sil_mirror`).

### 1.2 Parallel TPU `v5e-8` Kernel (`izyghk/royaleengine-tpu-v3-1-exit`) Status

- **Current State:** **`KernelWorkerStatus.CANCELLED`** (cancelled on 2026-12-27; previously stuck `QUEUED` since `2026-12-25 09:15:02 UTC` with `0` output files and `0` logs). Because that queue entry predated both `f7ecaae` (`autoreset`/gate fixes) and `c6d9084` (`build_is_eq_lut`), **and** [`tpu_exit_trainer.py`](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py) suffers from interactive JVM/CPU rollout bottlenecks (`>80%` TPU idle time), `reset_trackers()` leaf wipes, stale pre-rollout `hx`, and `40`-tick horizons (`B7`), cancelling it prevents wasted TPU quota ahead of Phase B's offline static-shape `BF16` shard workflow (`training/tpu_xla_worker.py`).

---

## 2. Quantitative Benchmark Scorecard

### 2.1 Key Config & Mechanism Diff (`v24 → v25`)

| Lever | `v24` (`f7ecaae`) | `v25` ([kaggle_phase2b_hog26_2p4m_v25.yaml](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v25/kaggle_phase2b_hog26_2p4m_v25.yaml)) | Observed Impact in `v25` |
|---|---|---|---|
| `init_checkpoint` / `frozen_bc` | `v23/latest.pt` | **`v24/latest.pt` (`u250_ema`)** | Clean warm-start; `0` slot shocks |
| `lr` / `lr_end` | `1.0e-4 → 3.0e-5` | **`8.0e-5 → 2.5e-5`** (`290` upd) | Calmer drift (`5.46%` blocks vs `6.71%` in `v24`) |
| `mirror_kl_coef` / `peak_weight` | `0.12` / `0.15` | **`0.20`** / **`0.30`** + `bc_aux_drill_paired_mirror: true` | Cut `mir_tv_tile` `-15.9%` (`0.0687 → 0.0578`), but `mir` still `25.0%` Meta |
| `bc_aux_drill_tile_weight` | `0.10` (global) | **`0.50`** (`0.10` non-drill) | Collapsed `bc_aux_drills tile_nll` `5.388 → 4.013`, **failed** live Cannon transfer |
| `bc_aux_coef_end` / `eq_w` / `ab_mult` | `0.005` / `4.5` / `2.0` | **`0.008`** / **`5.5`** / **`3.0`** | Hit **`27/29`** drills (`u75/u100`), **tripled live `AB0` spam** (`1.08 → 3.12/g`) |
| `opponent_mix` & ZPD PFSP | `EL=0.60, S=0.06, D0=0.05, D1=0.03`, `floor=0.25, min_wr=0.0` | **`EL=0.52, S=0.10, D0=0.07, D1=0.05, R=0.01`**, `floor=0.35, min_wr=0.10` | Lifted `train_wr` `35.6% → 45.6%`, `Gauntlet` `D0` `91.7→100%`, **didn't lift Meta** |
| `everlight_sample_prob` / `ent_tile` | `0.50` / `0.0005` | **`0.65`** / **`0.0002`** (`ent_end=0.0015`) | Tightened `h_tile` (`2.61 → 2.45`), left `T=0.5` noisy (`54% [19k]` vs `21% [20k]`) |
| `DET_EVAL` `everlight_episodes` | `24` | **`48`** (`24` Meta + `24` Mirror, `mir=true`) | Reduced `48g` variance slightly, still picked `u75` on `s20k` `best_det`/`best_el` |

### 2.2 Run-Wide & 11-Stage Telemetry (`metrics.jsonl`)

**Run-Wide Totals (`250` updates, `2,386,227` env steps, `40,488.5 s` metrics clock, `41,705.9 s` kernel wall, `58.94 sps` overall):**
- **Episodes:** `6,220` (`2,835 W / 3,385 L / 0 D / 0 T / 0 F` = **`45.58%`** training WR, up `+9.96 pp` from `v24`'s `35.62%` due to `EL 0.60 → 0.52`, `S/D0/D1 0.14 → 0.22`, and ZPD PFSP).
- **`wr100_everlight`:** mean **`0.2223`**, active (`u11–250`) range **`0.1000–0.3500`** (peak `0.3500` at `u242`).
- **`wr100_self_snapshot`:** mean `0.5429`, max `0.8889` (`snapshot_pool` `435/964 = 45.12%` at `u250`).
- **Chaining:** `3,480 / 82,835` (**`4.20%`**, down from `7.24%` in `v24` and `27.00%` in `v23`).
- **Losses (`u11–250`):** `policy_loss` mean `-0.01257`, `0 / 240` positive (`pg_type` `19 / 240 > 0`); `value_loss` `0.00514–0.02123`; `v_obs_loss` `0.02844–0.07453`; `p_win_brier` `0.03082–0.27258`; `frozen_bc_kl` `0.01495–0.42873` (mean `0.2695`); `mir_kl` `0.01964–0.04513` (mean **`0.0265`**, down from `0.0356` in `v24`).
- **`bc_aux_loss` (`240` active updates):** **`0` spikes** (`min = 1.3766`, `median = 2.0952`, `mean = 2.0991`, `max = 3.0214`). `ada_mult` remained locked at its **`0.75` floor for `238/240` active updates** (`max = 0.8696`).

| Stage | `dSteps` | `dt (s)` | `sps` | `ep (WR)` | `WR100` | Train WR `R/S/D0/D1/EL/SF` | `pg (type/slot/tile)` | `pPl / ch%` | `H (t/sm/tl)` | `bcKL (coef, mult)` | `frz / mir` | `aux` | `EV` | `kl_app` | `lr` |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `u1–10` | `95.3k` | `1225.2` | `77.75` | `233 (47.2%)` | `0.450` | `0.60/0.83/0.87/0.90/0.31/0.57` | `0.00000 (warmup)` | `0.145 / 6.2%` | `0.092/0.918/2.57` | `0.000 (.0119, 1.00)` | `0.000 / .044` | `0.00` | `0.924` | `.00000` | `7.99e-5` |
| `u11–25` | `143.0k` | `1825.6` | `78.35` | `383 (42.3%)` | `0.460` | `1.00/0.82/0.90/1.00/0.22/0.52` | `-0.01913 (-.0003/-.0110/-.0141)` | `0.149 / 5.1%` | `0.098/0.931/2.63` | `0.085 (.0089, 0.76)` | `0.085 / .037` | `2.45` | `0.922` | `.00159` | `7.91e-5` |
| `u26–50` | `238.6k` | `3967.7` | `60.13` | `620 (39.2%)` | `0.320` | `1.00/0.82/0.90/0.99/0.19/0.47` | `-0.01664 (-.0005/-.0093/-.0115)` | `0.156 / 5.4%` | `0.097/0.945/2.60` | `0.223 (.0081, 0.75)` | `0.223 / .031` | `2.42` | `0.924` | `.00099` | `7.62e-5` |
| `u51–75` | `238.0k` | `4111.9` | `57.89` | `608 (41.1%)` | `0.520` | `1.00/0.73/0.88/0.99/0.15/0.43` | `-0.01364 (-.0004/-.0075/-.0095)` | `0.159 / 5.6%` | `0.101/0.939/2.50` | `0.174 (.0076, 0.75)` | `0.245 / .027` | `2.23` | `0.920` | `.00079` | `7.16e-5` |
| `u76–100` | `237.8k` | `4120.2` | `57.72` | `612 (45.6%)` | `0.410` | `1.00/0.72/0.87/0.98/0.22/0.55` | `-0.01363 (-.0004/-.0074/-.0097)` | `0.158 / 5.4%` | `0.097/0.932/2.52` | `0.180 (.0070, 0.75)` | `0.236 / .026` | `2.16` | `0.924` | `.00070` | `6.56e-5` |
| `u101–125` | `238.3k` | `4190.5` | `56.87` | `612 (49.8%)` | `0.550` | `1.00/0.79/0.89/0.97/0.23/0.60` | `-0.01398 (-.0006/-.0071/-.0105)` | `0.153 / 4.1%` | `0.100/0.895/2.39` | `0.154 (.0064, 0.75)` | `0.261 / .027` | `2.12` | `0.922` | `.00060` | `5.86e-5` |
| `u126–150` | `239.0k` | `4120.8` | `57.99` | `636 (46.9%)` | `0.540` | `1.00/0.85/0.94/0.98/0.23/0.55` | `-0.01165 (-.0003/-.0060/-.0089)` | `0.145 / 2.5%` | `0.107/0.909/2.37` | `0.184 (.0058, 0.75)` | `0.293 / .025` | `2.12` | `0.921` | `.00057` | `5.12e-5` |
| `u151–175` | `239.2k` | `4179.8` | `57.23` | `628 (44.7%)` | `0.380` | `1.00/0.84/0.92/0.98/0.22/0.62` | `-0.01175 (-.0005/-.0060/-.0088)` | `0.146 / 3.3%` | `0.111/0.922/2.50` | `0.128 (.0052, 0.75)` | `0.305 / .024` | `2.02` | `0.926` | `.00036` | `4.38e-5` |
| `u176–200` | `239.6k` | `4210.1` | `56.90` | `634 (46.2%)` | `0.420` | `1.00/0.83/0.90/0.98/0.21/0.53` | `-0.00989 (-.0003/-.0050/-.0077)` | `0.144 / 3.5%` | `0.113/0.915/2.45` | `0.166 (.0046, 0.75)` | `0.348 / .025` | `1.85` | `0.926` | `.00029` | `3.71e-5` |
| `u201–225` | `238.7k` | `4360.2` | `54.75` | `623 (46.5%)` | `0.500` | `1.00/0.83/0.90/0.97/0.23/0.55` | `-0.00905 (-.0004/-.0045/-.0070)` | `0.148 / 3.7%` | `0.112/0.898/2.50` | `0.120 (.0040, 0.75)` | `0.306 / .023` | `1.86` | `0.924` | `.00033` | `3.16e-5` |
| `u226–250` | `238.7k` | `4176.4` | `57.16` | `631 (51.3%)` | `0.460` | `1.00/0.82/0.90/0.97/0.29/0.60` | `-0.00894 (-.0005/-.0041/-.0074)` | `0.147 / 3.4%` | `0.112/0.881/2.45` | `0.182 (.0035, 0.75)` | `0.319 / .024` | `1.89` | `0.918` | `.00023` | `2.76e-5` |

### 2.3 Kaggle `DET_EVAL` Trajectory (`s20k`, `48g` EL Meta + Mirror)

| Update | Wall (`s`) | `detS` | `detT` | `detD1` | `detEL` (`M` / `Mir`) | `rawEL` | `T0.5` | `mic` | `w10` (`cln` / `unc`) | `comp` | Milestone / Anchor Event |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| `u25` | `4,123.1` | `0.83` | `0.96` | `1.00` | `0.23` (`M=0.25, Mir=0.21`) | `0.17` | **`0.38`** | `0.86` | `1.000 (2/2)` (`0/0` / `.0000`) | `0.773` | `best_det_min_update=50` |
| `u50` | `8,188.9` | `0.79` | **`1.00`** | `1.00` | `0.27` (`M=0.25, Mir=0.29`) | `0.21` | `0.29` | `0.90` | `0.900 (9/10)` (`0/1` / `.0000`) | `0.792` | `best_det`, `best_el`, `[ANCHOR_REFRESH] detMean=0.90` |
| **`u75`** | `12,276.2` | `0.83` | `0.96` | `1.00` | **`0.38` (`M=0.33, Mir=0.42`)** | `0.25` | `0.21` | **`0.93`** | `0.952 (20/21)` (`7/8=.875` / `.0002`) | **`0.828`** | **`best_det`**, **`best_el=0.38`**, `top_det_u75` |
| `u100` | `16,472.9` | `0.83` | `0.96` | `1.00` | `0.31` (`M=0.21, Mir=0.42`) | `0.17` | `0.25` | **`0.93`** | `1.000 (14/14)` (`0/0` / `.0000`) | `0.810` | `top_det_u100`, `[ANCHOR_REFRESH] detMean=0.90` |
| `u125` | `20,572.5` | `0.79` | `0.92` | `1.00` | `0.33` (`M=0.33, Mir=0.33`) | `0.33` | `0.21` | `0.90` | `1.000 (4/4)` (`0/0` / `.0000`) | `0.796` | — |
| `u150` | `24,709.4` | **`0.92`** | `0.92` | `1.00` | `0.27` (`M=0.25, Mir=0.29`) | `0.12` | **`0.38`** | `0.90` | `0.889 (16/18)` (`1/3=.333` / `.0000`) | `0.798` | `[ANCHOR_REFRESH] detMean=0.92` |
| `u175` | `28,884.7` | `0.83` | `0.79` | `1.00` | `0.23` (`M=0.21, Mir=0.25`) | `0.25` | `0.17` | `0.90` | `1.000 (11/11)` (`0/0` / `.0000`) | `0.753` | `detT` dipped |
| `u200` | `33,174.9` | `0.88` | **`1.00`** | `1.00` | `0.31` (`M=0.21, Mir=0.42`) | `0.29` | `0.21` | `0.90` | `0.926 (25/27)` (`3/5=.600` / `.0001`) | `0.817` | `top_det_u200`, `[ANCHOR_REFRESH] detMean=0.94` |
| `u225` | `37,464.8` | `0.88` | `0.88` | `1.00` | `0.31` (`M=0.29, Mir=0.33`) | **`0.38`** | `0.25` | `0.90` | `1.000 (4/4)` (`0/0` / `.0000`) | `0.797` | — |
| `u250` | `41,659.3` | `0.79` | `0.88` | `1.00` | `0.31` (`M=0.12, Mir=0.50`) | `0.25` | `0.21` | `0.90` | `0.000 (0/0)` (`0/0` / `.0000`) | `0.783` | `[ANCHOR_REFRESH] detMean=0.83` |

- **Another `DET_EVAL` Gate Mis-Selection (`u75` over `u250`):** Just as `v24` mis-selected `u200` on `s20k` `24g` noise, `v25`'s `24g+24g` `DET_EVAL` saved `u75` (`detEL=0.38`, `comp=0.828`) as `best_det.pt`/`best_el.pt`, even though `u250` crushed `u75` **`15-9` (`62.5% det`) / `19-5` (`79.2% mir`)** H2H and outperformed `u75` on `19k` Meta (`33.3%/25.0%` vs `20.8%/20.8%`), `19k` Mirror (`45.8%` vs `37.5%`), and Gauntlet `mir` Elo (`1666.7` vs `1634.9`). Notice also at `u250` how `detEL_meta` collapsed to **`0.12` (`3/24`)** on `s20k` while `detEL_mirror` hit **`0.50` (`12/24`)**.

### 2.4 Local Multi-Deck Gauntlet (`seed_base=10_000`, `24g` R/S/D0 + `12g` D1)

| Checkpoint (Mode) | `R` (`cd`) | `S` (`cd`) | `D0` (`cd`) | `D1` (`cd`) | Gauntlet Elo | `w10_cln` *(S)* | `e90` `(n, dur, cd)` *(S)* | `pw` *(S)* | `brier` *(S)* |
|---|---|---|---|---|---:|---|---|---|---|
| `v23_u253_ema` (`det`, ref) | `100.0% (+2.79)` | `91.7% (+1.50)` | `95.8% (+1.79)` | `100.0% (+1.75)` | **`1746.7`** | `0/0` | `(77, 173.2s, +1.909)` *(all)* | `.613` | `.2008` |
| `v24_u250_ema` (`det` / `mir`, ref) | `100.0% (+2.62/+2.75)` | `70.8% / 83.3%` | `91.7% / 83.3%` | `100.0% / 100.0%` | `1557.5 / 1580.9` | `0/0` | `(23, 180.9s) / (23, 180.4s)` | `.530 / .561` | `.2645 / .2721` |
| `v25_u75_ema` (`det`) | `100.0% (+2.667)` | `75.0% (+0.792)` | **`100.0% (+1.667)`** | **`100.0% (+2.000)`** | `1634.9` | `0/0` | `(23, 190.8s, +0.696)` | — | — |
| `v25_u75_ema` (`mir`) | `100.0% (+2.542)` | `79.2% (+1.000)` | **`100.0% (+1.667)`** | `91.7% (+1.833)` | `1634.9` | `0/0` | `(24, 186.2s, +1.000)` | — | — |
| `v25_u250_raw` (`det`) | `100.0% (+2.542)` | `83.3% (+1.042)` | `87.5% (+1.708)` | **`100.0% (+2.167)`** | `1606.6` | `0/0` | `(23, 181.3s, +0.957)` | — | — |
| `v25_u250_ema` (`det`) | `100.0% (+2.583)` | `75.0% (+1.167)` | `91.7% (+1.583)` | **`100.0% (+2.333)`** | `1580.9` | `0/0` | `(23, 186.9s, +1.087)` | — | — |
| **`v25_u250_ema` (`mir`)** | **`100.0% (+2.625)`** | `79.2% (+1.250)` | **`100.0% (+1.917)`** | **`100.0% (+2.333)`** | **`1666.7`** | `0/0` | `(24, 178.1s, +1.250)` | — | — |

### 2.5 `Everlight v15` Meta & Hog Mirror Benchmarks (`24g`, `seed_base=19_000`)

#### A. `Everlight v15` Meta (`24` Archetype Decks)

| Checkpoint (Mode) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` (`self/opp`) | `ab/g` (`self/opp`) | `EQ / Log` | `w10` (`cln`) | Opening (`t / elix`) | `pw (brier)` |
|---|---|---:|---:|---|---|---|---|---|---|
| `v24_u250_ema` (`mir`, ref) | `50.0% (12-12-0)` | `-0.125` | `174.0s` | `32.9 / 23.4` | `1.08 / 0.29` | `10 / 30` | `2/2 (0/0)` | `144.2t / 8.57e` | `.363 (.1645)` |
| `v25_u75_ema` (`det`) | `20.8% (5-19-0)` | `-1.167` | `178.5s` | `34.0 / 23.6` | `1.50 / 0.29` | `10 / 37` | `0/0 (0/0)` | `144.6t / 8.57e` | `.373 (.1397)` |
| `v25_u75_ema` (`mir`) | `20.8% (5-19-0)` | `-0.958` | `185.0s` | `36.4 / 24.7` | `0.79 / 0.46` | `8 / 28` | `5/5 (0/0)` | `144.6t / 8.57e` | `.308 (.1245)` |
| `v25_u100_ema` (`mir`) | `8.3% (2-22-0)` | `-1.417` | `174.4s` | `33.1 / 22.9` | `1.17 / 0.25` | `3 / 36` | `0/0 (0/0)` | `155.4t / 8.77e` | `.307 (.0977)` |
| `v25_u200_ema` (`mir`) | `16.7% (4-20-0)` | `-1.000` | `178.0s` | `33.8 / 22.5` | `1.54 / 0.38` | `9 / 32` | `3/3 (0/0)` | `141.7t / 8.52e` | `.350 (.1219)` |
| `v25_u250_raw` (`det`) | `45.8% (11-13-0)` | `-0.125` | `176.1s` | `32.8 / 21.0` | `2.54 / 0.21` | `2 / 35` | `1/1 (0/0)` | `155.8t / 8.77e` | `.422 (.1606)` |
| `v25_u250_ema` (`det`) | `33.3% (8-16-0)` | `-0.500` | `169.5s` | `31.3 / 21.4` | `2.42 / 0.12` | `4 / 35` | `0/0 (0/0)` | `152.1t / 8.71e` | `.431 (.1253)` |
| `v25_u250_ema` (`mir`) | `25.0% (6-18-0)` | `-0.958` | `171.9s` | `32.1 / 23.6` | **`3.12`** `/ 0.29` | **`13 / 43`** | `1/1 (0/0)` | `152.1t / 8.71e` | `.453 (.1734)` |
| **`v25_u250_ema` (`T0.5`)** | **`54.2% (13-11-0)`** | **`+0.125`** | `160.6s` | `29.3 / 20.2` | `2.79 / 0.17` | `9 / 40` | `0/0 (0/0)` | `150.8t / 8.69e` | `.502 (.1435)` |
| `v25_u250_ema` (`sto`) | `37.5% (9-15-0)` | `-0.667` | `179.2s` | `34.8 / 22.4` | `3.58 / 0.29` | `16 / 56` | `0/0 (0/0)` | `152.1t / 8.71e` | `.432 (.1530)` |

- **Opening Card Hist (`v25_u250_ema det/mir`):** `{MightyMiner: 15, HogRider: 3, Skeletons: 3, ElectroSpirit: 3}` — identical `15/24` (`62.5%`) `MightyMiner` opening lock as `v22–v24`.
- **Paired Meta Episode Flips:**
  - `v24_u250_ema (mir) → v25_u250_ema (mir)`: `W→W (4)`: `lavaloon, mortar_bait, egiant_control, giant_skeleton_clone` | `L→W (2)`: `royal_hogs_eq, splashyard` | **`W→L (8)`**: `hog_26_musk, golem_beatdown, goblin_giant_sparky, drill_cycle, giant_double_prince, giant_graveyard, egolem_battle_healer, miner_wb_magic_archer` | `L→L (10)`: `xbow_30, log_bait_classic, miner_poison, pekka_bridge_spam, royal_giant, balloon_cycle, mk_ram_rider, recruits_fireball_bait, lumberloon_freeze, 3m_pump_bait`.
  - `v25_u250_ema (det) → v25_u250_ema (mir)`: `W→W (4)` | `L→W (2)`: `lavaloon, mortar_bait` | `W→L (4)`: `giant_double_prince, giant_graveyard, egolem_battle_healer, miner_wb_magic_archer` | `L→L (14)`.
  - `v25_u75_ema (mir) → v25_u250_ema (mir)`: `W→W (2)` | `L→W (4)` | `W→L (3)` | `L→L (15)`.
  - `v24_u250_ema (mir) → v25_u250_ema (T0.5)`: `W→W (6)` | `L→W (7)`: `miner_poison, royal_hogs_eq, pekka_bridge_spam, royal_giant, balloon_cycle, recruits_fireball_bait, lumberloon_freeze` | `W→L (6)` | `L→L (5)`.
- **Training `meta_deck_ema_wr` at `u250`:** Weakest: `recruits_fireball_bait (0.0020)`, `mortar_bait (0.0231)`, `3m_pump_bait (0.0253)`, `giant_double_prince (0.0284)`, `mk_ram_rider (0.0484)`, `goblin_giant_sparky (0.0646)`, `pekka_bridge_spam (0.0824)`, `hog_26_musk (0.1093)`, `prince_log_bait (0.1156)`, `balloon_cycle (0.1526)`, `royal_giant (0.1607)`; Strongest: `egiant_control (0.5647)`, `lavaloon (0.5295)`, `egolem_battle_healer (0.5272)`, `splashyard (0.5000)`, `miner_wb_magic_archer (0.4956)`, `drill_cycle (0.4940)`.

#### B. `Everlight v15` Hog 2.6 Mirror (`24g`, `seed_base=19_000`)

| Checkpoint (Mode) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` | `ab/g` | `EQ / Log` | `w10` (`cln`) | Opening (`t / elix`) | `pw (brier)` |
|---|---|---:|---:|---|---|---|---|---|---|
| `v24_u250_ema` (`mir`, ref) | **`50.0% (12-12-0)`** | **`+0.292`** | `185.3s` | `34.4 / 29.6` | `0.58 / 1.00` | `3 / 8` | `2/2 (0/0)` | `144.2t / 8.57e` | `.368 (.2413)` |
| `v25_u75_ema` (`det`) | `25.0% (6-18-0)` | `-0.333` | `185.7s` | `34.8 / 31.0` | `0.62 / 0.75` | `0 / 10` | `2/2 (0/0)` | `144.6t / 8.57e` | `.345 (.1434)` |
| `v25_u75_ema` (`mir`) | `37.5% (9-15-0)` | `-0.292` | `186.1s` | `34.4 / 29.8` | `0.54 / 0.71` | `1 / 10` | `3/3 (0/0)` | `144.6t / 8.57e` | `.376 (.1356)` |
| `v25_u250_ema` (`det`) | `37.5% (9-15-0)` | `-0.083` | `179.5s` | `32.5 / 30.4` | `1.58 / 0.92` | `0 / 4` | `0/0 (0/0)` | `152.1t / 8.71e` | `.463 (.0931)` |
| `v25_u250_ema` (`mir`) | `45.8% (11-13-0)` | `+0.208` | `179.2s` | `32.4 / 29.5` | `1.42 / 0.83` | `2 / 12` | `0/0 (0/0)` | `152.1t / 8.71e` | `.470 (.1340)` |
| `v25_u250_ema` (`T0.5`) | `37.5% (9-15-0)` | `-0.333` | `186.9s` | `34.4 / 31.0` | `0.83 / 1.12` | `1 / 12` | `0/0 (0/0)` | `154.2t / 8.75e` | `.400 (.1699)` |

### 2.6 `29` Micro-Tests (`det / sto / mir`), `t=0` Logit Forensics, & `anti_eq` Trace

**`29`-Drill Suite (`seed=2025`):**
- `v24_u250_ema` (`det/sto/mir`, ref): `24/29` / `24/29` / `24/29` (`82.8%`)
- `v25_u75_ema` (`det/sto/mir`): **`27/29` (`93.1%`)** / `23/29` / **`27/29` (`93.1%`)** — `det/mir` failed only `anti_eq_high_cannon_vs_hog_eq` & `hog_then_optimal_eq` (`A:3/4, B:4/4, C:4/4, D:3/3, E:3/3, F:4/5, G:4/4, H:2/2`).
- `v25_u100_ema` (`det/sto/mir`): **`27/29` (`93.1%`)** / `24/29` / **`27/29` (`93.1%`)** — `det/mir` failed `hog_then_optimal_eq` & `eq_spell_finish_low_tower` (`A:4/4, F:3/5`).
- `v25_u200_ema` (`det/sto/mir`): `26/29` (`89.7%`) / `21/29` / `26/29` (`89.7%`) — `det/mir` failed `barb_barrel_vs_goblin_barrel`, `hog_then_optimal_eq`, & `eq_spell_finish_low_tower` (`A:4/4, B:3/4, F:3/5`).
- `v25_u250_raw` (`det`): `26/29` (`89.7%`).
- **`v25_u250_ema` (`det/sto/mir`):** **`26/29` (`89.7%`) / `23/29` (`79.3%`) / `26/29` (`89.7%`)** — `det/mir`: `A:4/4, B:3/4, C:4/4, D:3/3, E:3/3, F:3/5, G:4/4, H:2/2` (`100%` on `A, C, D, E, G, H`).

**Key Drill Forensics (`t=0` Logits & Multi-Step Trace on `v25_u250_ema det`):**
- **`anti_eq_high_cannon_vs_hog_eq` (Illusory Pass):** `elix=5.61, P(W)=0.0063, P(P)=0.9937, Cannon=0.9675 (+4.533) @ (9, 10)`. Multi-step trace confirms **`u75`, `u100`, and `u250` ALL still played `Cannon @ (9, 10)` on step 0** — NOT high anti-EQ `(9, 13)`! `u100`/`u250` only passed (`own_left=3052, own_right=2908` vs `u75` `2834`) because `Skeletons (9, 11)` → `ElectroSpirit (10, 12)` → `BarbLog (10, 9)` tanked enough damage to clear the drill threshold.
- **`barb_barrel_vs_goblin_barrel` (Projectile Blindness `B1`):** `elix=3.34, P(W)=0.9642, P(P)=0.0358` (`BarbLog 0.5119 @ (3, 14)`, `EQ 0.4881`). Because `crforge` masks enemy `E_AIM_X == -1` in flight and `v3.0` lacks kinematic projectile rays, `v25` waits `96.4%` at `t=0` instead of preempting the barrel.
- **`hog_then_optimal_eq`:** `elix=7.54, P(W)=0.0589, P(P)=0.9411, HogRider 0.8547 (-2.32) @ (16, 14) >> EQ 0.0677 (-4.85) @ (9, 18)`. Plays `HogRider @ (16, 14)`, but does not hit optimal `(11, 22)`.
- **`eq_spell_finish_low_tower`:** `elix=7.60, P(W)=0.6513, P(P)=0.3487` (`EQ 0.2675 @ (3, 25)` > `Skeletons 0.2625` > `ElectroSpirit 0.2573`), vs `v25_u75_ema` `P(P)=0.5542` (`PASS`).
- **`mighty_miner_latest_copy_ability_retarget` & `dual_ability_champion_plus_hero_control`:** Solved cleanly (`P(AB0)=0.9160` and `P(AB0)=0.8443`, vs `0.2506` and `0.3057` in `v24`).

### 2.7 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24g`, `seed_base=15_000`)

| Matchup | Mode | `WR` | `W-L-D` | `cd` | `len` | `ab/g` (`A/B`) | `EQ / Log` (`A` vs `B`) |
|---|---|---:|---|---:|---:|---|---|
| `v25_u250_ema vs v24_u250_ema` | `det` | **`54.2%`** | `13-11-0` | `+0.083` | `194.1s` | `2.29 / 0.67` | `3 / 9` vs `2 / 6` |
| `v25_u250_ema vs v24_u250_ema` | `mir` | `41.7%` | `10-14-0` | `-0.208` | `190.6s` | `1.21 / 1.79` | `2 / 8` vs `11 / 13` |
| `v25_u75_ema vs v24_u250_ema` | `det` | `50.0%` | `12-12-0` | `+0.000` | `193.8s` | `1.04 / 1.04` | `5 / 20` vs `3 / 11` |
| `v25_u75_ema vs v24_u250_ema` | `mir` | `33.3%` | `8-16-0` | `-0.333` | `213.5s` | `0.79 / 1.00` | `3 / 22` vs `7 / 12` |
| `v25_u75_ema vs v25_u250_ema` | `det` | `37.5%` | `9-15-0` | `-0.417` | `211.3s` | `0.58 / 1.83` | `1 / 14` vs `1 / 9` |
| `v25_u75_ema vs v25_u250_ema` | `mir` | `20.8%` | `5-19-0` | `-0.708` | `224.1s` | `0.88 / 2.25` | `7 / 28` vs `1 / 5` |
| **`v25_u250_ema vs v23_u253_ema`** | **`det`** | **`75.0%`** | **`18-6-0`** | **`+0.583`** | `212.2s` | `2.92 / 1.75` | `4 / 16` vs `0 / 10` |
| `v25_u75_ema vs v23_u253_ema` | `det` | `66.7%` | `16-8-0` | `+0.458` | `210.6s` | `0.67 / 1.42` | `0 / 21` vs `0 / 5` |

### 2.8 Phase A v2.1 Validation: `eval/rl_gate.py` & `search/rollout_search.py` v1 (`Everlight v15` Meta, `seed=30_000`)

| Paired Gate Run | `n_games` (`pairs`) | Cand `WR` (`cd`) | Base `WR` (`cd`) | `delta_score` (`95%` Cluster CI) | McNemar `(b, c, p)` | Audit (`opp c/g`, `ppm_ratio`, `w10_cln`, `faults`) | Latency (`mean / p95 ms`, `trig%`) |
|---|---:|---|---|---|---|---|---|
| `v25_u250_ema` vs `v24_u250_ema` (`rl_gate` CLI, `mir`) | `16` (`8`) | `12.5%` (`2/16`, `-1.125`) | `43.75%` (`7/16`) | `-0.3125` (`[-0.5625, -0.0625]`) | `(1, 6, 0.125)` | `25.1 c/g`, `1.007×`, `0/0`, `0` | `20.2 / 55.3 ms` (`0%`) |
| `v25_u250_ema` vs `v24_u250_ema` (**batched `batch=8` MPS**, `mir`, `9m15s`) | `16` (`8`) | `12.5%` (`2/16`, `-1.125`) | `43.75%` (`7/16`) | `-0.3125` (`[-0.5625, -0.0625]`) | `(1, 6, 0.125)` | `25.1 c/g`, `1.007×`, `0/0`, `0` | `53.0 / 95.3 ms` *(batch)* (`0%`) |
| **`v25_u250_ema` vs `v24_u250_ema` (`batch=8` MPS, `mir`)** | **`48` (`24`)** | **`18.75%` (`9/48`)** | **`25.00%` (`12/48`)** | **`-0.0625` (`[-0.2083, +0.0833]`)** | **`(6, 9, 0.607)`** | `23.1 c/g`, `1.013×`, `0/0`, `0` | `—` (`0%`) |
| `v24_u250_ema` + `rollout_search` v1 vs `0-ply` (`mir`) | `8` (`4`) | `50.0%` (`4/8`, `+0.25`) | `37.5%` (`3/8`) | `+0.1250` (`[-0.2500, +0.5000]`) | `(2, 1, 1.000)` | `28.5 c/g`, `1.046×`, `0/1`, `0` | `50.9 / 169.9 ms` (`25.4%`) |
| `v24_u250_ema` + `rollout_search` v1 vs `0-ply` (`mir`) | `16` (`8`) | `37.5%` (`6/16`, `-0.625`) | `43.75%` (`7/16`) | `-0.0625` (`[-0.3125, +0.1875]`) | `(3, 4, 1.000)` | `23.5 c/g`, `1.008×`, **`13/18 = 72.2%`**, `0` | `57.8 / 215.5 ms` (`30.9%`) |
| **`v24_u250_ema` + `rollout_search` v1.1 (`@10` guard + `auto` opp, `batch=8` MPS)** | **`16` (`8`)** | **`50.0%` (`8/16`, `+0.0625`)** | **`43.75%` (`7/16`)** | **`+0.0625` (`[-0.1875, +0.3125]`)** | **`(3, 2, 1.000)`** | `23.3 c/g`, `1.046×`, **`0/0 = 0.0%`**, `0` | `72.6 / 269.7 ms` (`27.0%`) |

- **48g `rl_gate` Archetype Breakdown (`v25_u250_ema`):** `bait 0% (0/2)`, `bridge_spam 0% (0/4, -2.25 cd)`, `split_lane 0% (0/4, -2.75 cd)`, `control 16.7% (1/6)`, `beatdown 25.0% (4/16)`, `cycle 25.0% (3/12)`, `siege 25.0% (1/4)`.

---

## 3. Stage-by-Stage Learning Narrative, Deep Probes & Replay Forensics

### 3.1 What the Model Was Doing & Learning Stage-by-Stage (`u1 → u250`)

1. **Stage 1 (`u1–u10`): Critic Warmup & Initial `mir_kl` Tightening.**
   - Policy weights stayed frozen (`pg=0.000`) while `V_full`/`V_obs`/`P_win` warmed up (`EV=0.924`). Raising `mirror_kl_coef` (`0.12 → 0.20`) and `peak_weight` (`0.15 → 0.30`) immediately pulled `mir_kl` down from `0.044 → 0.037` by `u25`.
2. **Stage 2 (`u11–u50`): Aggressive Drill Tile + Ability Rewiring & `ada_mult` Floor Lock (`u13`).**
   - With `bc_aux_drill_tile_weight=0.50`, `bc_aux_eq_weight=5.5`, `bc_aux_drill_ab_type_weight=3.0`, and `bc_aux_drill_paired_mirror=true` firing on all `3` epochs every update, `bc_aux_loss` fell (`2.45 → 2.42`) and `u50` hit `90%` (`26/29`) micro-tests (`detT=1.00`, `detMean=0.90`). Simultaneously, `bc_kl` stayed below `0.28`, pinning `ada_mult` at **`0.75` from `u13` through `u250` (`238/240` updates)**.
3. **Stage 3 (`u51–u100`): Drill Peak (`27/29` at `u75/u100`) & `DET_EVAL` `best_*` Capture (`u75`).**
   - `u75` reached **`27/29` (`93.1%`)** micro-tests (`det` & `mir`) and spiked to `detEL=0.38` (`M=0.33, Mir=0.42`, `comp=0.828`) on Kaggle `s20k` — locking `best_det.pt` and `best_el.pt` onto `u75`. Yet local `19k` benchmarks showed `u75` scored only `20.8%` Meta (`det` & `mir`) and `u100` plunged to **`8.3%` (`2-22`) `mir`** (`ab_mult=3.0` + `0.50` drill tile weight destabilized Meta generalization even as `bc_aux_drills` NLL fell).
4. **Stage 4 (`u101–u150`): Spatial Sharpening (`H_tile: 2.52 → 2.37`) & `S`/`D0` Gauntlet Recovery.**
   - `train_wr` climbed to `49.8%` (`u101–125`), `wr100_scripted` recovered (`0.72 → 0.85`), `wr100_search_d0` hit `0.94`, `h_tile` reached its tightest point (`2.37`), and `ch_pct` fell to `2.5%`.
5. **Stage 5 (`u151–u200`): `bc_aux` Decay, `mir_kl` Stabilization (`0.024–0.025`), & `raw` Divergence.**
   - `frozen_bc_kl` drifted upward (`0.293 → 0.348`), `bc_aux_loss` fell (`2.12 → 1.85`), and `u200` reached `detS=0.88, detT=1.00, comp=0.817` (`31%` EL), though `20.8%` Meta `mir` remained weak.
6. **Stage 6 (`u201–u250`): High Training WR (`51.3%`) vs. `AB0` Over-Triggering & Meta/Eval Paradox.**
   - `u226–250` hit the highest training WR (`51.3%`, `wr100_everlight` peaking at `0.35` at `u242`), `v25_u250_ema` reached `1666.7` Gauntlet `mir` Elo and `45.8%` Hog Mirror `mir`, and `v25_u250_ema (T0.5)` spiked to `54.2%` (`19k`). However, **`3.0×` `ab_type_weight` tripled live Meta ability calls (`1.08 → 3.12 ab/g` `mir`)**, `s20k detEL_meta` collapsed to `0.12`, `19k` Meta `mir` stayed at `25.0%` (`det 33.3%`), and `48g` `rl_gate` confirmed `18.75%` (`9/48`) vs `v24`'s `25.00%`.

### 3.2 Shared `355`-Step Probe (`seed=7777`) & `Live300` Rollouts (`seed=3333`)

| Checkpoint | `P(PLAY)` (`<4 / [4,7) / [7,9)`) | `top1 / H_tl` | `raw_sl` (`μ ± σ`) | `mir_tv` (`t / s / tl`) | `Live300 Det` (`MM/Hog/ES/Sk/FC/Can/Log/EQ`, `L%`) | `Live300 Sto` (`EQ/Log`) | Key Slot `P` (`logit`) |
|---|---|---|---|---|---|---|---|
| `v24_u250_ema` *(ref)* | `.0891 / .2774 / .2147` | `.395 / 2.60` | `-0.27 ± 1.37` | `.0021/.0022/.0687` | `5/2/5/5/4/5/0/ 0`, `53.8%` | `0 / 1` | `MM .568 (+0.36)`, `Hog .480 (+1.50)`, `Can .383 (+0.70)`, `EQ .252 (-0.96)` |
| `v25_u75_ema` | `.1263 / .1627 / .1258` | `.421 / 2.27` | `-0.11 ± 1.19` | `.0049/.0080/.0636` | `4/4/4/5/4/3/1/ 1`, `53.8%` | `0 / 0` | `MM .525 (+0.83)`, `Hog .357 (+0.51)`, `Can .277 (-0.25)`, `EQ .205 (-0.77)` |
| `v25_u100_ema` | `.1132 / .1644 / .1668` | `.365 / 2.48` | `-0.27 ± 1.31` | `.0070/.0096/.0767` | `5/4/4/4/4/2/0/ 1`, `41.7%` | `0 / 0` | `MM .486 (+0.55)`, `Hog .447 (+1.01)`, `Can .229 (-0.41)`, `EQ .222 (-0.71)` |
| `v25_u200_ema` | `.1038 / .1740 / .1758` | `.398 / 2.33` | `-0.00 ± 1.38` | `.0044/.0094/.0722` | `5/3/4/5/5/4/0/ 0`, `38.5%` | `0 / 0` | `MM .491 (+1.15)`, `Hog .383 (+0.63)`, `Can .254 (-0.36)`, `EQ .212 (-0.61)` |
| `v25_u250_raw` | `.1397 / .1636 / .1833` | `.464 / 2.28` | `-0.12 ± 1.29` | `.0044/.0058/.0676` | `5/3/5/5/4/4/0/ 0`, `65.4%` | `0 / 0` | `MM .509 (+0.95)`, `Hog .345 (+0.34)`, `Can .301 (+0.11)`, `EQ .215 (-0.83)` |
| `v25_u250_ema` | `.1149 / .1716 / .1267` | `.412 / 2.35` | `-0.11 ± 1.10` | `.0029/.0059/` **`0.0578`** | `4/2/4/5/5/4/3/ 0`, `55.6%` | `1 / 1` | `MM .478 (+0.99)`, `Hog .396 (+0.41)`, `Can .268 (-0.07)`, `EQ .213 (-0.66)` |

### 3.3 `Self-Cycle` Ablation (`steps=200, seeds=7777..7779`) & Module Parameter Drift

| Checkpoint | `self_cycle_proj` L2 | `d_slot_logit` | `tv_slot` | `slot_flip%` |
|---|---:|---:|---:|---:|
| `v25_u75_ema` | `8.7293` | `0.01133` | `0.00188` | **`0.00%`** |
| `v25_u100_ema` | `8.7251` | `0.00695` | `0.00071` | **`0.00%`** |
| `v25_u200_ema` | `8.7146` | `0.00844` | `0.00107` | `0.62%` |
| `v25_u250_ema` | `8.7139` | `0.00760` | `0.00117` | **`0.00%`** |

**Module Parameter Drift (`v24_ema → v25_u75_ema` | `v24_ema → v25_u250_ema` | `raw ↔ ema @ u250` | `v24_ema ↔ anc @ u250`):**
- Trunk & Temporal: `blocks` `3.84% | 5.46% | 0.69% | 3.20%`; `spatial_stem` `3.83% | 5.07% | 0.70% | 3.03%`; `pool_proj` `4.79% | 6.42% | 0.76% | 3.85%`; `gru` `3.53% | 5.32% | 0.59% | 3.10%`.
- Encoders & Heads: `hand_slot_enc` `2.49% | 3.01% | 0.47% | 1.83%`; `self_cycle_proj` `2.97% | 3.78% | 0.62% | 2.23%`; `action_head.type` `2.19% | 3.77% | 0.34% | 2.17%`; `action_head.slot` `3.33% | 4.70% | 0.61% | 2.76%`; `tile_conv` `3.20% | 4.23% | 0.61% | 2.51%`; `critic.v_full` `2.42% | 4.36% | 0.49% | 2.41%`; `v_obs` `2.40% | 4.49% | 0.50% | 2.52%`; `p_win` `1.70% | 3.67% | 0.65% | 2.04%`; `prior` `1.46% | 2.03% | 0.23% | 1.19%`.

### 3.4 `bc_aux` & `SIL` NLL Diagnostics (`slot / tile / p<0.2% / type` on `v25` Buffers)

| Subset | `v24_u250_ema` *(on `v25` buf)* | `v25_u75_ema` | `v25_u100_ema` | `v25_u200_ema` | `v25_u250_raw` | `v25_u250_ema` |
|---|---|---|---|---|---|---|
| `bc_aux_all` (`70`) | `0.751 / 4.060 / 27.1% / 1.304` | `0.752 / 3.469 / 24.3% / 1.103` | `0.740 / 3.332 / 21.5% / 1.046` | `0.691 / 3.469 / 17.4% / 0.958` | `0.742 / 3.816 / 20.1% / 0.902` | **`0.720 / 3.754 / 20.1% / 0.910`** |
| **`bc_aux_drills` (`38`)** | `0.770 / 5.388 / 55.0% / 1.800` | `0.694 / 4.634 / 37.5% / 1.235` | `0.666 / 4.404 / 30.0% / 1.124` | `0.586 / 4.117 / 20.0% / 0.942` | `0.649 / 3.953 / 20.0% / 0.997` | **`0.622 / 4.013 / 20.0% / 0.990`** |
| `  └─ EQ (11)` / `AB (10)` | `EQ 0.88 / 4.10 / 1.44` · `AB 1.34` | `EQ 0.71 / 3.07 / 1.00` · `AB 1.00` | `EQ 0.76 / 2.92 / 1.04` · `AB 0.86` | `EQ 0.70 / 2.75 / 1.19` · `AB 0.53` | `EQ 0.67 / 2.82 / 1.26` · `AB 0.42` | `EQ 0.68 / 2.74 / 1.32` · `AB 0.45` |
| `bc_aux_static` (`32`) | `0.743 / 3.549 / 16.3% / 1.081` | `0.777 / 3.021 / 19.2% / 1.044` | `0.773 / 2.920 / 18.3% / 1.011` | `0.737 / 3.220 / 16.3% / 0.965` | `0.784 / 3.763 / 20.2% / 0.860` | `0.763 / 3.654 / 20.2% / 0.873` |
| **`sil_everlight` (`80`)** | `0.863 / 2.006 / 5.9% / 0.423` | `0.593 / 1.384 / 2.4% / 0.363` | `0.575 / 1.382 / 2.8% / 0.297` | `0.588 / 1.016 / 0.4% / 0.304` | `0.540 / 0.910 / 0.0% / 0.222` | **`0.498 / 0.877 / 0.4% / 0.206`** |
| `sil_mirror` (`48`) | `0.382 / 1.514 / 5.1% / 0.402` | `0.325 / 1.102 / 2.9% / 0.181` | `0.417 / 0.961 / 0.7% / 0.168` | `0.308 / 0.851 / 0.0% / 0.212` | `0.315 / 0.769 / 0.0% / 0.152` | **`0.286 / 0.725 / 0.0% / 0.144`** |

### 3.5 Loss Replay Forensics (`v25_u250_ema` & `v25_u75_ema` Traced `Everlight v15` Losses)

- **Live Anti-EQ Cannon Rate (`y >= 12`):** Across Meta losses, `v25_u250_ema` placed `4 / 87` (`4.6%`, `det`: `miner_poison`, `lavaloon`, `mortar_bait`, `balloon_cycle` at `(8, 13)`) and `3 / 96` (`3.1%`, `mir`: `xbow_30` at `(8, 13), (9, 13)`, `miner_poison` at `(8, 13)`), while `v25_u75_ema` placed `5 / 101` (`5.0% det`) / `9 / 122` (`7.4% mir`). Across Mirror losses, `v25_u250_ema` placed `0 / 91` (`0.0% det`) and `2 / 78` (`2.6% mir`). While slightly above `v24`'s `0 / 182`, **93%–97% of live Cannons remained pinned to `(8, 10)/(9, 10)/(9, 11)`**.
- **Continued `missedEQ` Windows & Low-Elixir Spam:** `v25_u250_ema (mir)` suffered **`191` `missedEQ` windows** in Meta losses (`golem_beatdown` `50`, `3m_pump_bait` `41` at `96 HP`, `recruits_fireball_bait` `37` at `198 HP`, `hog_26_musk` `36`, `egolem_battle_healer` `16`, `royal_giant` `10` at `275 HP`) and `180` in Mirror losses, alongside heavy `<4.0`-elixir cycle spam (`hog_26_musk` `53/76`, `giant_double_prince` `27/35` `meanE=2.99`, `recruits_fireball_bait` `22/33` `meanE=3.42`).
- **Mirror Losses (`EQ=0, Log=0` Paralysis Returns):** In `6/6` sampled `v25_u250_ema (det)` Mirror losses (`ep1,2,3,4,8,9`) and `4/4` `mir` Mirror losses (`ep0,3,4,7`), `v25` cast **`0 EQ + 0 Log`** while Everlight cast `3–6 EQ + 2–6 Log` and won `0-1` on spell cycle.
- **Blitz & Stacked Beatdown Collapse:** `goblin_giant_sparky` (`ep11`) ended **`0-3` in `61.0 s`** (`EQ=0, Log=0, AB=0`); `giant_graveyard` (`ep17`) ended `0-3` in `105.0 s`; `lumberloon_freeze` (`ep21`) ended `0-3` in `122.3–131.4 s`; `pekka_bridge_spam` (`ep7`) ended `0-3` in `140.7–161.6 s`.

---

## 4. Detailed RL & Architectural Diagnosis: Why `v25` Missed the Exit Gates

Combining `v25`'s empirical failures with the 7 structural blockers (`B1–B7`) audited in [`post_v24_project_audit_report.md`](file:///Users/issaccheung/Code/royaleengine/docs/post_v24_project_audit_report.md) reveals **exact root causes** across both `v25` tuning and the underlying `2.53M v3.0` RL pipeline:

1. **(`v25` Specific) `bc_aux_drill_ab_type_weight=3.0` + `bc_aux_coef_end=0.008` Over-Drove `AB0` Without Fixing Live `EQ`:** Pushing `bc_aux_drills AB type_nll` down `1.408 → 0.454` nailed the static drills (`26–27/29`) but inflated live Meta `ab/g` **`1.08 → 3.12`** (even `2.29–2.92 ab/g` in H2H), burning elixir on premature Mighty Miner lane swaps while `v24_u250_ema (mir)` out-cast `EQ` **`11` vs `2`** in H2H (`14-10`).
2. **(`v25` Specific) Drill Tile Supervision Failed to Transfer to Live Play:** Raising `bc_aux_drill_tile_weight` `0.10 → 0.50` lowered `bc_aux_drills tile_nll` (`5.388 → 4.013`), yet `anti_eq_high_cannon_vs_hog_eq` still opened with `Cannon @ (9, 10)` and `95–97%` of live loss Cannons stayed low-center. Why? `bc_aux_static` + `sil_everlight` + `sil_mirror` + `SearchTeacher(h<=60)` all reinforce `(8, 10)/(9, 10)` (`B2`), and `spatial_grad_scale=0.40` throttles 60% of spatial gradients into `tile_conv`.
3. **(`v25` Specific) Soft `mirror_kl=0.20` (`2×` Cost) Hit a Diminishing-Return Wall (`B3`):** `mir_tv_tile` only moved `0.0687 → 0.0578` (`-15.9%`), `mir < det` inverted on `19k` Meta (`25.0%` vs `33.3%`), and `raw` (`45.8%`) / `T=0.5` (`54.2%`) swung wildly vs `ema_mir` (`25.0%`). Only exact **1×-FLOP Regular-Representation $\mathbb{Z}_2$ equivariance** (`mir_tv == 0.0000` identically) + lane-aware GRU `(h+, h-)` solves this cleanly while removing `mirror_kl` and `track_mir`.
4. **(`v25` Specific) Rollout-vs-Eval Gap, ZPD PFSP Mirage, & `24g/48g` Gate Variance (`B4`, `B7`):** `train_wr` rose (`35.6% → 45.6%`) only because `EL` was trimmed `0.60 → 0.52` and easy bots rose `0.14 → 0.22`; `wr100_everlight` averaged `0.2223` (`~78%` EL loss trajectories at `T=1.0`, `9.2k` raw steps / `~3k` choice frames per update). Meanwhile `48g` `rl_gate` proved `24g` swings of `±25 pp` (`v24` `50.0%` on `19k` vs `25.0%` on `30k`), and `s20k` mis-selected `u75`.
5. **(Blocker `B1`) `ObsEncoder v3.0` Winner-Take-All Overwrite & Projectile Blindness:** `v25`'s worst `meta_deck_ema_wr` matchups (`recruits_fireball_bait 0.0020`, `mortar_bait 0.0231`, `3m_pump_bait 0.0253`, `giant_double_prince 0.0284`, `mk_ram_rider 0.0484`, `goblin_giant_sparky 0.0646`) are almost all **stacked multi-unit pushes or split-lane swarms** where `if prio > ...: grid_ids = emb_id` erases trailing units (`Sparky`, `3M`, `DoublePrince`) and omits `Schema v4` combat fields (`E_LOAD_MS`, `E_STATE`, `E_BUFFS`, `F_CHARGED`, `F_BUILDING`, `H_ENEMY_PLAYS`). Simultaneously, `barb_barrel_vs_goblin_barrel` `t=0` (`96.42% WAIT`) directly confirms projectile blindness where `crforge` sets `E_AIM_X == -1`.
6. **(Blocker `B5` & `B6`) 16s Recurrent Amnesia & 30-Knob `bc_aux` Patchwork:** `seq_len=32` (`16 s` at `500 ms`) forgets multi-minute opponent counters, while the 30+ interacting `bc_aux`/`SIL`/`bc_kl` knobs compensate for missing pro replays by anchoring `v25` to `v24`/`SearchTeacher(h<=60)` without ever severing tethers.
7. **(Phase A Search Finding) Why `rollout_search.py` v1 Stalled `@10` (`72.2%`) on `v24`:** Wrapping `v24_u250_ema` in 2-ply lookahead without upgrading the critic/value calibration exposed that `v24`'s `P_win(s_obs)` (`Brier = 0.1645–0.1948`) and `opp_reply_mode="model"` (using Hog 2.6 EQ to simulate `X-Bow`/`Royal Hogs`/`PEKKA`) over-valued `ACTION_WAIT` at `10` elixir (`13/18` clean `@10` stalls), neutralizing search gains (`37.5%` vs `43.75%` across `16g`).

---

## 5. Detailed RL & Policy Improvement Plan (Aligned with `implementation_plan.md` v2.1)

Every intervention below follows [`implementation_plan.md`](file:///Users/issaccheung/Code/royaleengine/docs/implementation_plan.md) v2.1 under the **Zero-Pro-Replay Constraint** (100% self-sufficient using `crforge`, `Everlight v15` subprocess RPC, and self-generated data):

1. **Finish Phase A Hardening (`search/rollout_search.py` + `eval/rl_gate.py`):**
   - Fix `rollout_search.py` v1's `@10` regression by adding an explicit **`@10` elixir anti-stall guard** (never allow `WAIT` to win search leaf selection when `elixir >= 9.8` with `pending_count == 0` and legal `PLAY` unless a threat requires immediate holding) and switching `opp_reply_mode` away from Hog-mirror self-modeling when facing non-mirror meta decks (or using heuristic/Generalist `B` replies in Phase B).
   - Add **batched `PolicyWrapper` inference** inside `eval/rl_gate.py` so `150g` paired MPS gates run in `~10–12 min` instead of `55 min`.
2. **Phase B1 — Upgrade to `ObsEncoder v3.2` & `EntitySpatialZ2Net` (`models/entity_spatial_z2.py`, `~6.5M–10M`):**
   - **Fix `B1`:** Expose unused `Schema v4` combat/area fields (`E_STATE`, `E_ATTACK_MS`, `E_LOAD_MS`, `E_TARGET_X/Y`, `E_BUFF_0..2`, `F_CHARGED`, `F_BUILDING`, `E_TIME_LEFT_MS`, `E_RADIUS`, `H_ENEMY_PLAYS`), add **strict-FoW forward kinematic projectile rays** where `E_AIM_X == -1` (`GoblinBarrel`, `Fireball`, `Rocket`), and run a **2-layer Pre-Scatter Entity Self-Attention block (`N <= 48` + 6 towers) → FP32 bilinear scatter** onto `18×32` (eliminating winner-take-all overwrites on `GG Sparky`, `3M`, `Recruits`, `LavaLoon`).
   - **Fix `B3`:** Replace `2×` soft `mirror_kl` and `v3.1`'s lane-amnesic GRU with **1×-FLOP Regular-Representation $\mathbb{Z}_2$ convs** ($W_{\text{reg}} = [[W_a, W_b], [\text{flip}(W_b), \text{flip}(W_a)]]$) + **lane-aware equivariant GRU `(h+, h-)`** (`mir_tv == 0.0000` identically while preserving left/right lane memory in `hx`).
   - **Fix `B2`:** Replace `tile_conv` (`spatial_grad_scale=0.40`) with **FP32 GRU + FiLM scaled dot-product spatial pointer (`1.0×` spatial grad, `0.01×` near-uniform init)**, trunk-to-head skips, **Residual Potential Critic** ($V_{\text{eff}} = \alpha\beta\Phi + s_v V_{\text{net}}$) with `hp_point_weighted` tiebreaker potential, and an annealable geometric `sim/doctrine.py` prior (`2 * spell_radius` anti-EQ building zones, `0.20 → 0.0`).
3. **Phase B2 — Zero-Pro-Replay Clean-Room Bootstrap & `8×` Self-Generated Ghost Review (`Colab L4` → Offline `TPU v5e-8`):**
   - Collect `10k–25k` tick-exact `17.456` episodes via local `Everlight v15` (`yes-delay` RPC) + `SearchTeacher` across `100–180+` `crforge` decks & 4 tower troops on `Colab Pro L4`, and pretrain **Generalist `B`** & **Specialist `A`** on **100% offline static-shape `TPU v5e-8` BF16 shards** (zero JVM in XLA loop, single compile, `>80%` utilization).
   - Run **`training/ghost_review.py` (`8×` Self-Generated Counterfactual Ghost Review)** on `1k–3k` of `A`'s *own lost `crforge` matches* + **self-mined contrastive OT `EQ` finishes** (`target >= 25%` live high anti-EQ Cannons and `>= 75%` OT lethal `EQ` finishes).
4. **Phase C — Fast `2× T4` Co-Evolving Dual-League (`training/league.py`) + Sparse CRN `cf_credit` + `MatchMemory`:**
   - Vectorized `ObsEncoder` + Regular-Rep $\mathbb{Z}_2$ + deleting `mirror_kl`/`track_mir`/`4×` rollout passes restores **`~150–200 sps`** on `2× T4`, enabling **`seq_len=128`** (via row-chunked CNN checkpointing), **`rollout_accum=3`** (`30k–50k` choice frames/update), **clean `T=1.0` PPO**, zero-init **`MatchMemoryEncoder`** (`64–128` causal events + 10s outcomes), and **`training/league.py`** (`50%` `A` vs co-evolving `B` w/ 5-axis style perturb + `25%` fresh **PSRO Hard-Counter Exploiters** targeting `Recruits`/`3M`/`GG Sparky`/`MK Ram`/`Balloon` + `15%` past PFSP + `10%` frozen anchors).
   - Add **sparse CRN counterfactual branching (`training/cf_credit.py`)** (`~0.15–0.25` triggers/game, `K=2..4`, zero spent-elixir charge, Bayes shrinkage $w = \Delta^2/(\Delta^2 + \text{SE}^2)$).
5. **Phase D — `250 ms` Zero-Tether Graduation + Offline `6–10s` Neural `ExIt` + Anti-Exploit PUCT:**
   - Switch to `decision_ticks=5` (`250 ms`) with time-invariant **`gamma=0.9997–0.9998`**, reset optimizer, and **sever all tethers (`alpha_stage = bc_kl = frozen_bc_kl = bc_aux = doctrine_frac = 0.0`)**.
   - Fix [`tpu_exit_trainer.py`](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py)'s leaf `hx`, `reset_trackers()`, and `40`-tick (`→ 120–160` ticks) horizon bugs; collect `6–10s` Exploiter-loss shards on `Colab L4` and distill on offline `TPU v5e-8`. Apply Bradley-Terry temperature sweep + **Quantal-Response / Regret-Matching PUCT mixing** to defeat #1 human pros.

---

## 6. Decision: Continue Training vs. Start Fresh & Ordered Optimal Next Steps

| Option | Verdict | Empirical Justification |
|---|---|---|
| **A. Plain `--resume` from `v25/latest.pt` (`u250`)** | **Reject** | Resumes decayed LR (`2.76e-5`), `18.75%` `48g` Meta WR, `ab/g=3.12` spam, `mir_tv_tile=0.0578`, and `95–97%` low-center Cannons. |
| **B. Launch `v26` on `2.53M v3.0` (`2× T4`)** | **Reject** | `12` consecutive `v3.0` T4 runs (`v14–v25`, `~126+` GPU-hours, `~34.3M` steps) proved `2.53M v3.0` hits a hard ceiling (`18.75%–25.0%` on `48g` Meta `30k`; `<10%` on stacked-unit decks). Violates [`implementation_plan.md`](file:///Users/issaccheung/Code/royaleengine/docs/implementation_plan.md) v2.1 hard stop. |
| **C. Fresh `2.53M v3.0` run from scratch** | **Reject** | Same `B1–B7` architectural ceiling (`ObsEncoder v3.0` overwrite, projectile blindness, soft `mirror_kl`, `spatial_grad_scale=0.40`). |
| **D. Un-queue legacy interactive-JVM `v3.1` TPU (`izyghk/royaleengine-tpu-v3-1-exit`)** | **Reject** | Pre-`f7ecaae` / pre-`c6d9084` stale queue; `v3.1` has GRU lane amnesia (`nhx_orig == nhx_mir`), `>80%` TPU idle time from host-CPU JVM rollouts, and `tpu_exit_trainer.py` leaf `hx` / tracker / `40`-tick bugs (`B3`, `B7`). |
| **E. Stop `v3.0` T4 permanently, finish Phase A (`rollout_search` `@10` fix + batched `rl_gate`), & start fresh on Phase B (`EntitySpatialZ2Net` `v3.2`)** | **RECOMMENDED** | Cuts losses on `v3.0`, fixes the Phase A search `@10` stall & `rl_gate` batching immediately, cancels the broken Dec 25 TPU queue, and channels Tri-Pool compute (`Colab L4` + offline `TPU v5e-8` BF16 + fast `~150–200 sps` `2× T4`) into the verified 5-pillar super-human stack. |

### Ordered Next Steps

1. **Cancel Stale Dec 25 Kaggle TPU Job (`izyghk/royaleengine-tpu-v3-1-exit`) — DONE:** Cancelled on 2026-12-27 so pre-`f7ecaae` / interactive-JVM `v3.1` code cannot consume TPU quota.
2. **Finish & Commit Phase A (`phase-a` branch) — DONE:**
   - Hardened `search/rollout_search.py` (`v1.1`: `@10` elixir anti-stall guard at `elixir >= 9.8`, `"auto"`/`"heuristic"` opp-reply resolution, `min_override_margin=0.03`, `wait_override_margin=0.06`), verified on `v24_u250_ema` (`0/0 = 0.0%` `w10_cln`, `0` faults, `+0.0625` paired delta at `50.0%` vs `43.75%`).
   - Added stream-safe `TowerResourceTracker` slot indexing (`slot_ids`) and batched `PolicyWrapper.act_batch` wired into `eval/rl_gate.py`, achieving bit-exact parity (`2/16` vs `7/16`, `delta=-0.3125`, `9m15s` for 32 games on M1 MPS + Everlight CPU).
3. **Implement Phase B1 `EntitySpatialZ2Net` + `ObsEncoder v3.2` (Days 3–7):**
   - Build `models/entity_spatial_z2.py` (2-layer Pre-Scatter Entity Attention `N<=48` + 6 towers → FP32 bilinear scatter → `1×`-FLOP Regular-Rep $\mathbb{Z}_2$ convs + lane-aware equivariant GRU `(h+, h-)` → FP32 FiLM dot-product pointer at `1.0×` grad + residual critic $V_{\text{eff}}$), upgrade `features/encoder.py` to `v3.2` (`Schema v4` fields + fair kinematic projectile rays), expand `sim/deck_pool.py` to `100–180+` decks across 4 tower troops, and assert `mir_tv == 0.0000` + preserved L/R `hx` lane memory in pytest.
4. **Execute Phase B2 Zero-Pro-Replay Pretrain & `8×` Ghost Review (`Colab L4` → Offline `TPU v5e-8`, Days 8–14):**
   - Generate `10k–25k` `Everlight v15` + `SearchTeacher` multi-deck shards on `Colab Pro L4`, train Clean-Room Generalist `B` and Specialist `A` on **100% offline `TPU v5e-8` BF16 shards** (`training/tpu_xla_worker.py`, zero JVM), then run `training/ghost_review.py` (`8×` replay on `A`'s own lost matches + `sim/doctrine.py` anti-EQ prior + contrastive OT `EQ`) until `A >= 62–68%` vs `Everlight v15` (`rl_gate` `>= 150g`), `>= 25%` live high Cannons, and `>= 75%` OT lethal `EQ` before launching Phase C's `~150–200 sps` `2× T4` PSRO League.
