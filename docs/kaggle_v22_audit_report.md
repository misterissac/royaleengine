# Kaggle T4 Run Audit Report — `phase2b_hog26_2p4m_v22` (`u1 → u216`, 2.06M Steps)

**Run ID / Kernel:** `izyghk/notebookf4964cd2cc` (`phase2b_hog26_2p4m_v22`, commit `dccd208`) · `KernelWorkerStatus.COMPLETE`  
**Audit Date:** 2026-12-24  
**Artifacts Verified Locally:** [runs/phase2b_hog26_2p4m_v22/](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v22/) (`11` Kaggle run files + `kaggle_phase2b_hog26_2p4m_v22.yaml` + `kaggle_u1_u216.log`)  
**Completed Post-Audit Repo Updates:**
- Reset future T4 wall-clock limit to **11.5h (`690.0` min)** in [phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml#L285) and [test_reward_and_ppo.py](file:///Users/issaccheung/Code/royaleengine/tests/test_reward_and_ppo.py#L1848).
- Upgraded `anti_eq_high_cannon_vs_hog_eq` in [micro_tests.py](file:///Users/issaccheung/Code/royaleengine/eval/micro_tests.py#L261-L283) and [test_micro_tests_and_eval.py](file:///Users/issaccheung/Code/royaleengine/tests/test_micro_tests_and_eval.py#L51-L130) to use optimal center-river EQ (`s1 (6, 22)` → `s0 (11, 9)`), anti-EQ Cannon (`(7, 13)`, 8th from left, 2nd from river), and push unit (`Skeletons` at `(15, 13)`, 3rd from right, 2nd from river) with `max_own_tower_loss=200`.

> **Verified Artifacts (`runs/phase2b_hog26_2p4m_v22/`):**
> - **Checkpoints (`raw` / `ema` / `anc` sha256 prefixes):**
>   - `best_det.pt` (`99085c9d0b79f5d6`, `96.85 MB`): `u50`, `477,202` steps (`raw=ema=0607abe95a12241a`, `anc=cfc97219d808dee9`, `8` snapshots, `ada_mult=0.5`) — identical weights to `top_det_u50.pt` (`400e8609791f8aee`, `96.85 MB`).
>   - `best_el.pt` (`d977a0e42205b7e4`, `106.58 MB`): `u100`, `953,225` steps (`raw=ema=3e78978aaf459007`, `anc=aa10b192edefd89b`, `10` snapshots, `ada_mult=4.0`) — identical weights to `top_det_u100.pt` (`506caf257b1bb5b6`, `106.59 MB`).
>   - `ckpt_u100.pt` (`d1adb716b4c7df27`, `106.59 MB`): `u100`, `953,225` steps (`raw=ema=3e78978aaf459007`, `anc=20c8da6f7e422b18`, `10` snapshots, `ada_mult=4.0`; saved right after `u100` `[ANCHOR_REFRESH]`).
>   - `top_det_u125.pt` (`c830ab0008da1c41`, `111.46 MB`): `u125`, `1,191,826` steps (`raw=ema=3a7d839a4af9abd2`, `anc=20c8da6f7e422b18`, `11` snapshots, `ada_mult=4.0`).
>   - `ckpt_u200.pt` (`8a031ce637e3f76d`, `116.40 MB`): `u200`, `1,908,052` steps (`raw=ema=a5f767f301a5da09`, `anc=20c8da6f7e422b18`, `12` snapshots, `ada_mult=4.0`).
>   - `latest.pt` (`3b6aafae2495f704`, `116.37 MB`): `u216`, `2,060,403` steps (`raw=9c19c4301729e72e`, `ema=22dbfd027b438e22`, `anc=20c8da6f7e422b18`, `12` snapshots `sid=2..13` with `566/1,118 = 50.63%` cumulative WR, `2,529,475` params, `encoder_version=v3.0`, `ada_mult=4.0`).
> - **Buffers, Logs & Config:**
>   - `bc_aux_chunks_v22.pt` (`2bec27c28e706d09`, `82.70 MB`): `80` chunks (`15 el_win`, `33 drill`, `32 d0/d1`), `2,224` valid frames, `203` play (`58` spell / `30 EQ` / `28 BarbLog`, `53` wb), `29` ab, **`bad_mask=2`** (chunk `67`, `t=20, 21`, `act=2305` with `type_mask[2]=False`).
>   - `sil_chunks.pt` (`6e7de735468de197`, `132.51 MB`): `80` `everlight` + `48` `mirror` chunks (`0` `bad_mask` frames).
>   - `metrics.jsonl` (`6b072e52528fcc77`, `0.31 MB`, `216` unique rows `u1..u216`).
>   - `kaggle_phase2b_hog26_2p4m_v22.yaml` (`6f062809fc2aa600`, `7.65 KB`) & `kaggle_u1_u216.log` (`96586673f970c782`, `1.16 MB`, `8,575` JSON log entries).
> - **Parallel TPU Status (`izyghk/royaleengine-tpu-v3-1-exit`):** Still `KernelWorkerStatus.QUEUED` on Kaggle (`lastRunTime 2026-12-24 06:45:10 UTC`).

---

## Executive Summary

`phase2b_hog26_2p4m_v22` tested the `v22` safeguard bundle (`FirstLight-Zero` two-tier overflow, `30/40/30` stratified Meta deck buckets, `anchor_refresh_max_wait10_rate = 0.02`, adaptive `bc_kl`, `critic_warmup_updates = 10`, `T=0.5` Meta eval logging, and win-filtered `Everlight` `bc_aux`) warm-started from `v21/best_det.pt` (`u225`, `1662.6` mir Elo) under a `9.0h` (`540.0` min) wall-clock limit, reaching **`2,060,403` steps (`u216`)** at **`63.51 sps`**.

Local evaluations reveal a crucial twist: **`v22/latest.pt` (`u216_ema`) actually achieved `v22`'s strongest overall performance—and the highest Gauntlet Elo and `Everlight` Hog Mirror score of the entire `v16–v22` lineage—but was discarded on Kaggle by a tiny-denominator gating bug and strangled mid-run by three interacting RL bugs**:

- **True Peak Performance at `u216_ema` (`v22/latest.pt`):** Reached **`1703.3` mir Elo** (`1666.7` det Elo, `87.5%` Search, `95.8%` D0, `100.0%` D1) in the local Gauntlet, **`37.5%` (`9-15-0, -0.500 cd`)** in `Everlight v15` Meta (`det`), **`50.0%` (`12-12-0, +0.375 cd`)** in `Everlight v15` Hog Mirror (`det`), and **`66.7%` (`16-8-0`)** H2H vs `v20_u200_ema`, while `v22/best_det.pt` (`u50`) reached **`41.7%` (`10-14-0, -0.625 cd`)** in `Everlight v15` Meta (`mir`).
- **Why `v22` Still Missed the Exit Gates (`>= 1800+` Elo, `>= 50%` EL Meta, `>= 55%` EL Mirror, `>= 26/28` Micro-Tests):**
  1. **`bc_aux_loss` `7.27M–13.33M` Explosion (`18/103` active updates):** `collect_win_filtered_everlight_bc_aux_chunks` recorded `act=2305` (`AB0`) on `chunk=67` (`t=20, 21`) while `type_mask[2]==False` (`ab_cmd > 0`), and `_compute_bc_aux_loss` did not intersect `is_ab_act` with `dist_f.type_mask`. Because `_masked_log_softmax` fills masked logits with `-1e9`, each illegal frame injected `+8e7` into `type_nll`, corrupting `bc_aux` gradients on `17.5%` of `bc_aux` updates while out-of-distribution `bc_aux_el_win` (`tile_nll = 9.01`) and `SIL` memorization degraded tactical drill `slot_nll` (`2.05 → 2.38`, `70.37% < 0.2`).
  2. **Tiny-Denominator `w10_cln` Gate Bug (`eval/gauntlet.py:1200-1219`):** `wait10_clean_rate` divides only over `@10`-elixir clean frames (`n = 0–4` across `84` eval games / `~20,000` steps). At `u200` and `u216`, **`w10_cln = 3/4 = 0.750`** (all `4` frames inside `search_d1`, `0/0` vs Scripted/D0/Everlight) triggered `det_eval_wait10_hard_gate` and `[ANCHOR_REFRESH_SKIP]`, discarding `u175` (`detEL=0.38`) and `u216_ema` (`1703.3` mir Elo) in favor of `u50` (`0/0` `w10_cln`, `1557.5` det Elo).
  3. **`_maybe_refresh_anchor` `pin_slot=True` Slot-Head Overwrite (`ppo_learner.py:2444-2447`):** Because `frozen_bc_checkpoint` was `v20/ckpt_u200.pt` while `init_checkpoint`/`anchor_model` was `v21/best_det.pt`, the `u50` `[ANCHOR_REFRESH]` copied `v20_u200`'s slot head (`4.34%` jump in `action_head.slot`) into `anchor_model`, spiking `bc_kl` (`0.202 → 0.382`) and yanking slot priorities backward toward `v20_u200` (`EQ/Log` dropped to `0/11` in `EL Meta det` and `2/10` at `u200` in `Live300`).
  4. **Adaptive KL Hysteresis Lock-In (`ppo_learner.py:5423-5436`):** `adaptive_bc_kl_mult` dropped to `0.50` (`u15–70`), surged to `4.00` by `u85` after the `u50` slot-head shock, and stayed **pinned at `4.00` for `131` straight updates (`u85–216`)**, collapsing `kl_type` (`0.00174 → 0.00013`) and `policy_loss` (`-0.022 → -0.008`).

### Exit-Gate Scorecard (`v16 → v22`)

| Metric | `v16` (`u267`) | `v18` (`u350`) | `v19` (`u280`) | `v20` (`u279` / `u200`) | `v21` (`u297` / `u225`) | `v22` (`u50 best_det` / `u216_ema`) | Target |
|---|---:|---:|---:|---:|---:|---:|---|
| Throughput (`sps`) | `28.51` | `~65` | `64.61` | `63.94` | `68.55` (`2.84M`) | `63.51` (`2.06M` / `u216`) | `>= 65` |
| Random / Search (`24g det`) | `100% / 58.3%` | `95.8% / 75.0%` | `95.8% / 79.2%` | `95.8% / 75.0%` (`83.3%` `u200`) | `95.8% / 70.8%` (`100% / 79.2%` `u225`) | `100% / 70.8%` (`u50`) · **`100% / 83.3%`** (`u216 det`) | `100% / >= 85%` |
| `D0` / `D1` (`det`) | `91.7% / 75.0%` | `91.7% / 91.7%` | `91.7% / 100%` | `91.7% / 100%` | `79.2% / 100%` (`91.7% / 100%` `u225`) | `91.7% / 100%` (`u50`) · **`95.8% / 100%`** (`u216`) | `>= 95% / 100%` |
| Gauntlet `Elo` (`mir` / `det`) | — | — | `1804` mir | **`1872.4`** mir (`1515` `u279` det) | `1515.4 / 1492.6` (`1662.6 / 1606.6` `u225`) | `1535.7 / 1557.5` (`u50`) · **`1703.3 / 1666.7`** (`u216`) | **`>= 1800+`** |
| `Everlight v15` Meta (`24g`) | `25.0%` | `20.8%` | `29.2%` | `33.3%` (`u200`) / `16.7%` (`u279`) | `20.8%` det / `33.3%` mir (`29.2%` `u225`) | `25.0%` det / **`41.7%` mir** (`u50`) · **`37.5%` det** (`u216`) | **`>= 50%`** |
| `Everlight v15` Hog Mirror (`24g`) | `20.8%` | `—` | `37.5%` | `20.8%` (`-0.833 cd`) | `45.8%` (`+0.250 cd`) | `45.8%` (`u50`) · **`50.0%` (`12-12-0, +0.375 cd`)** (`u216`) | **`>= 55%`** |
| `28` Micro-Tests (`det/sto/mir`) | `25` | `24` | `24–25` | `24` (`u25`) → `22` (`u279`) | `22 / 22 / 23` | `23 / 22 / 23` (`u50`) · `22 / 22 / 22` (`u216`) *(orig)* | **`>= 26/28`** |
| Clean `@10` Wait (`DET_EVAL w10_cln`) | `—` | `0.000` | `0.000` | `0.000` | `0.600–0.944` | `0.000` (`u50,u100,u125`) · `3/4=0.750` (`u200,u216`) | **`<= 0.02`** |

---

## 1. Operational Timeline, Seed Hydration & TPU Queue Status

### 1.1 `phase2b_hog26_2p4m_v22` Timeline (`u1 → u216`)

- **Run Duration & Throughput:** `216` PPO updates · `2,060,403` env steps · `32,441.09 s` update clock (`9.01 h`) · **`63.51 sps`** (`-7.4%` vs `v21`'s `68.55 sps` due to `Everlight` `bc_aux` startup + `DET_EVAL` overhead). Startup + `bc_aux` collection finished at `331.1s`, and final `DET_EVAL` + `latest.pt` HF sync exited cleanly at `33,532.0s` (`9.31h`) under `max_wall_minutes = 540.0`.
- **Warm-Start & Seed Hydration:** Initialized weights (`ema=True`) and `anchor_model` from `v21/best_det.pt` (`u225`), set `frozen_bc_checkpoint` to `v20/ckpt_u200.pt` (`coef=0.0040`), and pre-seeded `6` snapshots (`v18/ckpt_u350.pt`, `v19/latest.pt`, `v20/ckpt_u200.pt`, `v20/latest.pt`, `v21/best_det.pt`, `v21/latest.pt`), with a fresh cosine LR schedule (`1e-4 → 3e-5` over `230` updates).
- **Startup Data Pipeline (`bc_aux_chunks_v22.pt`) & `SIL` Buffers:**
  - `bc_aux_chunks_v22.pt` (`82.70 MB`, `80` chunks): `15` `el_win` chunks (collected `13/16` wins vs `SearchTeacher(d=0)` at `324.7s`), `33` micro-drill chunks, and `32` `d0/d1` chunks. Totals: `valid=2,224`, `play=203` (`EQ=30, BarbLog=28, Cannon=30, HogRider=23, Skeletons=25, ElectroSpirit=35, Firecracker=15, MightyMiner=17`), `ab=29`, **`bad_mask=2`** (chunk `67`, `t=20, 21`, `act=2305`, `tm=[True, True, False, False]`).
  - `sil_chunks.pt` (`132.51 MB`):
    - `sil_everlight` (`80` chunks): `valid=2,456`, `play=254`, `spell=59` (`EQ=13 [5.1%]`, `BarbLog=46`), `wb=55`, `ab=25`, `bad_mask=0`; AWR `p25=1.24, med=1.62, mean=1.60, p75=2.00`, `cap2%=34.6%`.
    - `sil_mirror` (`48` chunks): `valid=1,481`, `play=162`, `spell=43` (`EQ=10 [6.2%]`, `BarbLog=33`), `wb=33`, `ab=43`, `bad_mask=0`; AWR `p25=1.07, med=1.25, mean=1.35, p75=1.54`, `cap2%=10.5%`.

### 1.2 Parallel TPU `v5e-8` Kernel (`izyghk/royaleengine-tpu-v3-1-exit`) Status

- Re-checked via `kaggle kernels status izyghk/royaleengine-tpu-v3-1-exit`: still **`KernelWorkerStatus.QUEUED`** (`lastRunTime 2026-12-24 06:45:10 UTC`, `0` HF files). Both `v22` and TPU `v3.1` safeguards were committed in `dccd208`, and `train_tpu_exit.py` retains the `9c72a5a` dependency fixes awaiting TPU capacity.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 Key Config & Mechanism Diff (`v21 → v22`)

| Lever | `v21` | `v22` ([phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml)) | Observed Impact in `v22` |
|---|---|---|---|
| Opponent Mix (`R/S/T0/D1/EL/SF`) | `2/8/6/2/54/28` | **`2 / 12 / 8 / 2 / 48 / 28`** | Re-anchored `Search` (`87.5%` mir) & `D0` (`95.8%`) |
| Meta Deck Sampling | `PFSP(power=2.0, floor=0.05)` | **`stratified_30_40_30` (`power=1.0, floor=0.25`)** | Eliminated `PFSP` collapse (`MK_Ram 0.09`, `Giant_DP 0.16`, `PBS 0.28`, `EGiant 0.80`) |
| `everlight_sample_prob` | `0.35` | **`0.45`** | Balanced Meta (`37.5%` det) & Mirror (`50.0%`) |
| Elixir Overflow / Open Shaping | `9.85/9.90` + `early_heavy_open=0.025` | **`FirstLight-Zero` two-tier (`0.0225` after `4.0` grace + `0.075` unilat)**, `early_heavy=0.0` | Clean `@10` stall eliminated in Gauntlet (`0/0`) & Meta (`0/0` at `u216 det`) |
| `frozen_bc_kl` / `bc_kl` | `0.0` / `0.006→0.001` | **`0.004` (`v20_u200`)** / **`0.012→0.003` + `adaptive_bc_kl_target=0.20`** | **Backfired:** `pin_slot=True` overwrote anchor slot with `v20_u200` at `u50`; `mult` locked at `4.0` (`u85–216`) |
| `det_eval_wait10_hard_gate` | `false` | **`true`** + `anchor_refresh_max_wait10_rate=0.02` | **Backfired:** `w10_cln = 3/4` (`0.750`) discarded `u175`/`u200`/`u216` & skipped `u150`/`u200` anchor refreshes |
| `critic_warmup_updates` | `0` | **`10`** | Stabilized `EV = 0.911–0.926` across init transition |
| `bc_aux_el_win_episodes/chunks` | `0 / 0` | **`16 / 16`** (`el_win` vs `d0`) | **Bug:** `chunk=67` `act=2305` w/ `tm[2]=False` caused **`18` `1e7` `bc_aux` spikes**; OOD `tile_nll=9.01` |
| `max_wall_minutes` / `total_updates` | `690.0` / `500` | `540.0` / `230` *(reset to **`690.0`** post-run)* | Clean `9.01h` stop at `u216` |

### 2.2 Run-Wide & 10-Stage Telemetry (`metrics.jsonl`)

**Run-Wide Totals (`216` updates, `2,060,403` env steps, `32,441.09 s` update clock, `63.51 sps`):**
- **Episodes:** `5,494` (`2,331 W / 3,162 L / 1 D / 0 T / 0 F` = **`42.43%`** training WR under `48%` `Everlight` + `28%` `self_snapshot`).
- **`wr100_everlight`:** mean **`0.1831`** (`+1.44 pp` vs `v21`'s `0.1687`), max `0.2800` (`u167`).
- **`wr100_self_snapshot`:** mean `0.5286`, max `0.7333` (`u3`; `snapshot_pool` `566/1,118 = 50.63%`).
- **Chaining:** `6,015 / 70,353` (`8.55%`, up from `7.73%` in `v21`).
- **Losses (`u11–216`):** `policy_loss` mean `-0.01522`, median `-0.01470`, min `-0.03113`, max `-0.00450`, `0 / 206` positive (`pg_type` `10 / 206 > 0`); `value_loss` `0.00336–0.02025`; `v_obs_loss` `0.03139–0.07444`; `p_win_brier` `0.03128–0.24786`; `frozen_bc_kl` `0.47027–0.92485` (mean `0.6684`).
- **`bc_aux_loss` (`103` active updates):** `85` normal updates (`mean = 2.6557`, `min = 1.320`, `max = 4.781`) + **`18` explosion updates (`7,272,730` to `13,333,336`)**.

| Stage | `dSteps` | `dt (s)` | `sps` | `ep (WR)` | `WR100` | Train WR `R/S/T0/D1/EL/SF` | `pg (type/slot/tile)` | `pPl / ch%` | `H (t/sm/tl)` | `bcKL (coef, mult)` | `frz / mir` | `aux_norm (n_sp)` | `EV` | `kl (t/s/tl)` | `lr` |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---|---:|
| `u1–10` | `95.4k` | `1188.3` | `80.2` | `230 (48.3%)` | `0.459` | `0.80/0.79/0.83/0.90/0.18/0.57` | `0.00000 (warmup)` | `0.151 / 10.3%` | `0.124/0.893/2.30` | `0.000 (.0118, 1.00)` | `0.598 / 0.042` | `0.00 (0)` | `0.921` | `0.0/0.0/0.0` | `9.99e-5` |
| `u11–25` | `142.9k` | `1755.4` | `81.4` | `380 (44.2%)` | `0.440` | `1.00/0.76/0.91/1.00/0.23/0.49` | `-0.02232 (-.0008/-.0130/-.0177)` | `0.150 / 8.8%` | `0.134/0.919/2.45` | `0.100 (.0067, 0.56)` | `0.623 / 0.043` | `2.49 (1/8)` | `0.911` | `.00174/.00672/.01931` | `9.90e-5` |
| `u26–50` | `238.9k` | `3710.9` | `64.4` | `635 (42.8%)` | `0.432` | `1.00/0.73/0.89/0.99/0.17/0.51` | `-0.02064 (-.0008/-.0101/-.0167)` | `0.145 / 8.4%` | `0.134/0.895/2.43` | `0.205 (.0053, 0.50)` | `0.723 / 0.046` | `2.83 (3/12)` | `0.921` | `.00113/.00352/.01203` | `9.54e-5` |
| `u51–75` | `238.0k` | `3781.2` | `62.9` | `640 (41.2%)` | `0.421` | `1.00/0.70/0.85/0.95/0.16/0.55` | `-0.01890 (-.0007/-.0090/-.0153)` | `0.155 / 10.2%` | `0.136/0.855/2.49` | `0.259 (.0051, 0.56)` | `0.680 / 0.033` | `2.70 (4/13)` | `0.917` | `.00087/.00300/.00941` | `8.80e-5` |
| `u76–100` | `238.0k` | `3826.5` | `62.2` | `648 (38.9%)` | `0.382` | `1.00/0.62/0.85/0.93/0.17/0.51` | `-0.01671 (-.0007/-.0073/-.0145)` | `0.148 / 9.5%` | `0.133/0.856/2.42` | `0.288 (.0273, 3.34)` | `0.641 / 0.038` | `2.85 (3/12)` | `0.914` | `.00069/.00188/.00698` | `7.78e-5` |
| `u101–125` | `238.6k` | `3862.2` | `61.8` | `639 (42.7%)` | `0.426` | `1.00/0.63/0.85/0.94/0.15/0.54` | `-0.01515 (-.0006/-.0069/-.0128)` | `0.147 / 7.8%` | `0.137/0.866/2.46` | `0.244 (.0304, 4.00)` | `0.707 / 0.033` | `2.75 (0/13)` | `0.918` | `.00053/.00173/.00492` | `6.62e-5` |
| `u126–150` | `238.5k` | `3875.1` | `61.6` | `634 (41.8%)` | `0.425` | `0.99/0.66/0.87/0.95/0.19/0.52` | `-0.01337 (-.0006/-.0057/-.0119)` | `0.148 / 8.5%` | `0.143/0.853/2.28` | `0.230 (.0265, 4.00)` | `0.597 / 0.038` | `2.74 (1/12)` | `0.919` | `.00046/.00112/.00461` | `5.44e-5` |
| `u151–175` | `239.0k` | `3873.8` | `61.7` | `634 (42.9%)` | `0.424` | `0.99/0.68/0.91/0.94/0.21/0.54` | `-0.01156 (-.0004/-.0048/-.0106)` | `0.143 / 7.0%` | `0.127/0.873/2.36` | `0.267 (.0225, 4.00)` | `0.738 / 0.039` | `2.28 (1/13)` | `0.914` | `.00034/.00087/.00362` | `4.39e-5` |
| `u176–200` | `238.7k` | `3842.4` | `62.1` | `638 (43.3%)` | `0.428` | `0.99/0.68/0.87/0.93/0.19/0.50` | `-0.01030 (-.0004/-.0041/-.0098)` | `0.145 / 7.7%` | `0.121/0.875/2.39` | `0.255 (.0186, 4.00)` | `0.670 / 0.038` | `2.31 (2/12)` | `0.921` | `.00028/.00065/.00259` | `3.58e-5` |
| `u201–216` | `152.4k` | `2725.2` | `55.9` | `416 (42.8%)` | `0.433` | `0.99/0.71/0.85/0.92/0.19/0.60` | `-0.00838 (-.0003/-.0034/-.0079)` | `0.149 / 9.0%` | `0.119/0.854/2.25` | `0.272 (.0154, 4.00)` | `0.634 / 0.040` | `2.51 (3/8)` | `0.926` | `.00020/.00049/.00207` | `3.16e-5` |

*(Note: `aux_norm (n_sp)` reports the mean `bc_aux_loss` on non-explosion updates, alongside `(explosion_count / active_bc_aux_updates)`.)*

### 2.3 Kaggle `DET_EVAL` Trajectory (`s20k`) & Exact `w10` Denominator Audit

| Update | Wall (`s`) | `detS` | `T` | `D1` | `EL` | `rawEL` | `T0.5` | `mic` | `w10` (`cln`) | `comp` | Milestone / Anchor Event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `u25` | `3,949.8` | `0.75` | `0.92` | `1.00` | `0.33` | `0.21` | `0.21` | `0.79` | `0.857` (**`0.600`**) | `0.617` | Rejected by `hard_gate` |
| `u50` | `7,703.3` | `0.71` | `0.92` | `1.00` | `0.29` | `0.29` | `0.25` | **`0.82`** | `1.000` (`0.000`) | **`0.756`** | **`best_det`**, `best_el`; `[ANCHOR_REFRESH] detMean=0.81` (**copied `v20_u200` slot!**) |
| `u75` | `11,469.2` | `0.79` | `0.79` | `0.92` | `0.21` | `0.29` | `0.08` | `0.75` | `0.875` (**`0.500`**) | `0.545` | Post-slot-overwrite `bcKL` surge (`mult` → `1.01`) |
| `u100` | `15,296.8` | `0.75` | `0.88` | `1.00` | `0.33` | `0.17` | `0.17` | `0.75` | `1.000` (`0.000`) | `0.753` | **`best_el=0.33`**, `[ANCHOR_REFRESH] detMean=0.81` (`mult=4.00`) |
| `u125` | `19,160.3` | `0.71` | `0.92` | `1.00` | `0.29` | `0.12` | `0.21` | `0.75` | `1.000` (`0.000`) | `0.742` | Saved `top_det_u125` |
| `u150` | `23,023.2` | `0.79` | **`0.96`** | `1.00` | `0.25` | **`0.33`** | `0.25` | `0.79` | `0.909` (**`0.500`**) | `0.607` | `[ANCHOR_REFRESH_SKIP] w10_cln=0.500 > 0.020` |
| `u175` | `26,894.9` | `0.71` | `0.92` | `1.00` | **`0.38`** | `0.29` | **`0.29`** | `0.79` | `0.929` (**`0.750`**) | `0.622` | **Peak `detEL=0.38` discarded** by `w10_cln` gate! |
| `u200` | `30,725.3` | `0.71` | `0.92` | `1.00` | `0.25` | **`0.33`** | `0.21` | `0.79` | `0.909` (**`0.750`**) | `0.587` | `[ANCHOR_REFRESH_SKIP] w10_cln=0.750 > 0.020` |
| `u216` | `33,512.5` | **`0.88`** | `0.83` | `1.00` | `0.33` | `0.25` | `0.17` | `0.79` | `0.900` (**`0.750`**) | `0.624` | Peak `detS=0.88` discarded; clean wall stop at `33,532.0s` |

**Local `s20k` (`84` games: `24` Scripted + `24` Search D0 + `12` Search D1 + `24` Everlight, `mir`) Exact `w10` / `w10_cln` Counts:**
- `v22_u50_best_det`: `w10 = 3/3` (`0/0 S, 1/1 D0, 2/2 D1, 0/0 EL`), **`w10_cln = 0/0` (`0.000`)**.
- `v22_u100_best_el`: `w10 = 4/4` (`0/0 S, 0/0 D0, 0/0 D1, 4/4 EL`), **`w10_cln = 0/0` (`0.000`)**.
- `v22_u200_ema`: `w10 = 10/11` (`0/0 S, 0/0 D0, 5/6 D1, 5/5 EL`), **`w10_cln = 3/4` (`0.750` — all `4` clean `@10` frames in `D1`!)**.
- `v22_u216_ema`: `w10 = 9/10` (`0/0 S, 0/0 D0, 5/6 D1, 4/4 EL`), **`w10_cln = 3/4` (`0.750` — literally `3` hesitant frames out of `84` games / `~20,000` steps!)**.

### 2.4 Local Multi-Deck Gauntlet (`seed_base=10_000`, `24g` R/S/D0 + `12g` D1)

| Checkpoint (Mode) | `R` (cd) | `S` (cd) | `D0` (cd) | `D1` (cd) | Gauntlet Elo | `w10_cln` / `w10` | `e90` `(n, dur, cd)` | `pw` `(R/S/D0)` | `brier` `(R/S/D0)` |
|---|---|---|---|---|---:|---|---|---|---|
| `v21_u225_best_det` (`det`) | `100.0% (+2.88)` | `79.2% (+1.33)` | `91.7% (+1.54)` | `100.0% (+1.92)` | `1606.6` | `0/0` / `0/0` | — | — | — |
| `v22_u50_best_det` (`det`) | `100.0% (+2.50)` | `70.8% (+0.88)` | `91.7% (+1.29)` | `100.0% (+2.08)` | `1557.5` | `0/0` / `0/0` | `(26, 176.3s, +1.308)` | `.667/.547/.590` | `.1204/.1425/.1783` |
| `v22_u50_best_det` (`mir`) | `100.0% (+2.50)` | `70.8% (+1.00)` | `87.5% (+1.38)` | `100.0% (+2.17)` | `1535.7` | `0/0` / `0/0` | `(26, 172.3s, +1.654)` | `.661/.510/.580` | `.1260/.1504/.1674` |
| `v22_u100_best_el` (`det`) | `100.0% (+2.62)` | `83.3% (+1.42)` | `91.7% (+1.54)` | `100.0% (+2.08)` | `1634.9` | `0/0` / `0/0` | `(21, 165.7s, +1.810)` | `.643/.521/.567` | `.1345/.1609/.1711` |
| `v22_u125_top_det` (`det`) | `100.0% (+2.62)` | `83.3% (+1.25)` | `91.7% (+1.62)` | `100.0% (+2.33)` | `1634.9` | `0/0` / `0/0` | `(29, 165.7s, +1.862)` | `.652/.512/.615` | `.1312/.2148/.1316` |
| `v22_u200_ema` (`det`) | `100.0% (+2.54)` | `66.7% (+0.96)` | `95.8% (+1.67)` | `100.0% (+2.25)` | `1557.5` | `0/0` / `0/0` | `(28, 161.1s, +1.786)` | `.681/.519/.602` | `.1115/.1512/.1626` |
| `v22_u216_raw` (`det`) | `100.0% (+2.67)` | `79.2% (+1.21)` | `95.8% (+1.75)` | `100.0% (+1.92)` | `1634.9` | `0/0` / `0/0` | `(32, 157.3s, +1.594)` | `.664/.534/.591` | `.1248/.1490/.1618` |
| `v22_u216_ema` (`det`) | `100.0% (+2.58)` | `83.3% (+1.54)` | `95.8% (+1.67)` | `100.0% (+2.17)` | **`1666.7`** | `0/0` / `0/0` | `(29, 161.2s, +1.896)` | `.681/.593/.617` | `.1117/.1300/.1430` |
| `v22_u216_ema` (`sto`) | `100.0% (+2.54)` | `75.0% (+1.12)` | **`100.0% (+1.67)`** | `100.0% (+2.42)` | `1634.9` | `0/0` / `0/0` | `(19, 155.5s, +1.790)` | `.683/.582/.641` | `.1060/.1190/.1420` |
| **`v22_u216_ema` (`mir`)** | **`100.0% (+2.71)`** | **`87.5% (+1.58)`** | `95.8% (+1.50)` | **`100.0% (+2.25)`** | **`1703.3`** | `0/0` / `0/0` | `(28, 165.6s, +2.035)` | `.698/.582/.613` | `.0975/.1526/.1590` |

### 2.5 `Everlight v15` Meta & Hog Mirror Benchmarks (`24g`, `seed_base=19_000`)

#### A. `Everlight v15` Meta (`24` Archetype Decks)

| Checkpoint (Mode) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` (`self/opp`) | `ab/g` (`self/opp`) | `EQ / Log` | `w10` (`cln`) | Opening (`t / elix`) | `pw (brier)` | Opening Card Hist |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| `v20_u200_ema` (`det`) | `33.3% (8-16-0)` | `-0.750` | `166.0s` | `30.0/20.9` | `4.0/0.4` | `8 / 11` | `2/2 (0/0)` | `157.5t/8.80e` | `.413 (.1704)` | `{MM:15, Hog:3, Sk:3, Can:2, ES:1}` |
| `v21_u225_best_det` (`det`) | `29.2% (7-17-0)` | `-0.750` | `174.8s` | `32.5/23.5` | `3.2/0.1` | `2 / 19` | `0/0 (0/0)` | `132.5t/8.36e` | `.303 (.1316)` | `{MM:13, ES:4, Sk:4, Hog:3}` |
| `v22_u50_best_det` (`det`) | `25.0% (6-18-0)` | `-0.917` | `177.6s` | `32.8/22.2` | `3.2/0.3` | `7 / 22` | `0/0 (0/0)` | `141.7t/8.52e` | `.326 (.1157)` | `{MM:15, Hog:3, Sk:3, ES:3}` |
| **`v22_u50_best_det` (`mir`)** | **`41.7% (10-14-0)`** | `-0.625` | `178.7s` | `33.3/23.6` | `3.6/0.3` | `12 / 22` | `0/0 (0/0)` | `141.7t/8.52e` | `.348 (.1892)` | `{MM:15, Hog:3, Sk:3, ES:3}` |
| `v22_u50_best_det` (`T0.5`) | `25.0% (6-18-0)` | `-1.000` | `182.9s` | `34.5/24.5` | `4.0/0.2` | `14 / 31` | `0/0 (0/0)` | `140.0t/8.49e` | `.360 (.1546)` | `{MM:14, Sk:3, Hog:3, ES:2, Can:1, FC:1}` |
| `v22_u100_best_el` (`det`) | `20.8% (5-19-0)` | `-1.000` | `179.0s` | `34.1/23.4` | `1.5/0.4` | `4 / 10` | `2/3 (0/1)` | `135.4t/8.41e` | `.310 (.1506)` | `{MM:15, Hog:3, Sk:3, ES:3}` |
| **`v22_u100_best_el` (`T0.5`)** | **`37.5% (9-15-0)`** | **`-0.458`** | `174.7s` | `32.9/21.9` | `2.4/0.0` | `6 / 31` | `5/6 (0/1)` | `132.1t/8.35e` | `.359 (.1282)` | `{MM:15, Hog:3, ES:3, Sk:2, Log:1}` |
| `v22_u200_ema` (`det`) | `25.0% (6-18-0)` | `-1.125` | `167.8s` | `31.5/22.2` | `1.2/0.1` | **`0 / 3`** | `2/2 (0/0)` | `142.5t/8.54e` | `.333 (.1371)` | `{MM:15, Hog:3, Sk:3, ES:3}` |
| **`v22_u216_ema` (`det`)** | **`37.5% (9-15-0)`** | `-0.500` | `176.7s` | `33.4/22.2` | **`0.8/0.2`** | **`0 / 11`** | `2/2 (0/0)` | `142.1t/8.53e` | `.378 (.1652)` | `{MM:15, Hog:3, Sk:3, ES:3}` |
| `v22_u216_ema` (`mir`) | `20.8% (5-19-0)` | `-0.875` | `177.3s` | `33.5/23.5` | `1.4/0.1` | `0 / 4` | `2/2 (0/0)` | `142.1t/8.53e` | `.345 (.1159)` | `{MM:15, Hog:3, Sk:3, ES:3}` |
| `v22_u216_ema` (`T0.5`) | `25.0% (6-18-0)` | `-0.958` | `171.7s` | `32.0/21.9` | `1.5/0.5` | `5 / 19` | `3/4 (1/2)` | `141.2t/8.50e` | `.353 (.1018)` | `{MM:14, Hog:4, ES:3, Sk:2, Log:1}` |
| `v22_u216_ema` (`sto`) | `33.3% (8-16-0)` | `-0.625` | `169.8s` | `31.7/21.9` | `3.2/0.3` | **`22 / 38`** | `0/0 (0/0)` | `126.2t/8.25e` | `.411 (.1546)` | `{MM:10, Hog:5, Can:3, Log:2, FC:1, Sk:1, EQ:1, ES:1}` |

**Paired Episode Flips (`det`):**
- `v21_u225_best_det → v22_u50_best_det`: `W→W=2` (`miner_poison, royal_hogs_eq`) | `L→W=4` (`xbow_30, egiant_control, egolem_battle_healer, miner_wb_magic_archer`) | `W→L=5` (`lavaloon, golem_beatdown, mortar_bait, giant_double_prince, recruits_fireball_bait`) | `L→L=13`
- `v21_u225_best_det → v22_u216_ema`: `W→W=2` (`golem_beatdown, royal_hogs_eq`) | **`L→W=7`** (`lavaloon, log_bait_classic, mortar_bait, goblin_giant_sparky, egolem_battle_healer, miner_wb_magic_archer, giant_double_prince`) | `W→L=5` (`xbow_30, miner_poison, mk_ram_rider, 3m_pump_bait, giant_graveyard`) | `L→L=10`
- `v20_u200_ema → v22_u216_ema`: `W→W=4` (`lavaloon, log_bait_classic, mortar_bait, egolem_battle_healer`) | **`L→W=5`** (`golem_beatdown, royal_hogs_eq, goblin_giant_sparky, miner_wb_magic_archer, giant_double_prince`) | `W→L=4` (`xbow_30, miner_poison, egiant_control, splashyard`) | `L→L=11`

#### B. `Everlight v15` Hog 2.6 Mirror (`24g`, `seed_base=19_000`)

| Checkpoint (Mode) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` | `ab/g` | `EQ / Log` | `w10` (`cln`) | Opening | `pw (brier)` |
|---|---|---:|---:|---|---|---|---|---|---|
| `v21_u225_best_det` (`det`) | `41.7% (10-14-0)` | `+0.125` | `175.7s` | `32.1/28.1` | `2.4/1.5` | `2 / 12` | `0/0 (0/0)` | `132.5t/8.36e` | `.370 (.1493)` |
| `v22_u50_best_det` (`det`) | `45.8% (11-13-0)` | `+0.375` | `185.2s` | `34.8/30.5` | `2.9/1.2` | `1 / 13` | `0/0 (0/0)` | `141.7t/8.52e` | `.382 (.1621)` |
| `v22_u100_best_el` (`det`) | **`50.0% (12-12-0)`** | `-0.042` | `179.6s` | `33.0/29.0` | `1.0/1.2` | `1 / 3` | `4/5 (0/1)` | `135.4t/8.41e` | `.341 (.1577)` |
| **`v22_u216_ema` (`det`)** | **`50.0% (12-12-0)`** | **`+0.375`** | `185.8s` | `35.0/30.1` | `1.3/1.0` | `0 / 5` | `2/2 (0/0)` | `142.1t/8.53e` | `.436 (.1510)` |
| `v22_u216_ema` (`mir`) | `37.5% (9-15-0)` | `-0.083` | `182.7s` | `33.9/30.6` | `1.2/1.0` | `0 / 3` | `2/2 (0/0)` | `142.1t/8.53e` | `.402 (.1836)` |

### 2.6 `28` Micro-Tests (`det / sto / mir`) & `t=0` Logit Forensics

**Original 28-Drill Suite (Apples-to-Apples vs `v16–v21`):**
- `v22_u50_best_det`: **`23 / 22 / 23`** (`A:4/4, B:3/4, C:4/4, D:2/3, E:3/3, F:2/4, G:4/4, H:1/2`)
- `v22_u100_best_el`: `22 / 21 / 21` (`G:3/4`, lost `mighty_miner_latest_copy_ability_retarget`)
- `v22_u125_top_det`: `21 / 22 / 21` (`G:2/4`, also lost `mighty_miner_lane_switch_bomb_vs_swarm`)
- `v22_u200_ema`: `22 / 20 / 22` · `v22_u216_raw`: `22 / 22 / 22` · **`v22_u216_ema`: `22 / 22 / 22`** (`A:4/4, B:3/4, C:4/4, D:2/3, E:3/3, F:2/4, G:3/4, H:1/2`).

**Post-Audit Stricter `anti_eq_high_cannon_vs_hog_eq` Drill (`EQ (6, 22)`, `Can(7, 13)+Sk(15, 13)`, `max_loss=200`):**
- Both `v22_u50_best_det` (`own_loss=736 > 200, plays=4`) and `v22_u216_ema` (`own_loss=736 > 200, plays=3`) **FAIL** the upgraded anti-EQ drill (dropping their true post-upgrade scores to **`22/28`** and **`21/28`**), proving the old `(4, 24)` / `max_loss=1100` drill masked center-cannon EQ exposure.

**`v22_u216_ema (det)` Failing-Drill `t=0` Logit Forensics:**
- `barb_barrel_vs_goblin_barrel`: `P(W)=1.0000`, `slot`: `BarbLog 0.5102 (+0.171) > EQ 0.4898 (+0.130)` — full wait instead of playing BarbLog.
- `evo_cannon_barrage_defense`: `P(W)=0.3350, P(P)=0.6650`, `slot`: `MightyMiner 0.7948 (+0.301) >> Cannon 0.1554 (-1.331)` — plays Hero instead of Cannon.
- `eq_hit_cannon_and_tower`: `P(W)=0.6128, P(P)=0.3872`, `slot`: `HogRider 0.5091 (-1.815) > Cannon 0.2803 (-2.412) > MM 0.1292 > EQ 0.0814 (-3.649)` — `EQ` suppressed behind `Hog` & `Cannon`.
- `eq_spell_finish_low_tower`: `P(W)=0.7938, P(P)=0.2062`, `slot`: `Skeletons 0.4982 (+0.585) > ES 0.3811 (+0.317) >> EQ 0.0502 (-1.711)` — waits/cycles instead of finishing `20`-HP tower with `EQ`.
- `mighty_miner_latest_copy_ability_retarget`: `P(W)=0.9995, P(AB0)=0.0003` — completely suppresses `AB0` activation (`u50` passed this at `4/4`, lost by `u100`).
- `dual_ability_champion_plus_hero_control`: `P(W)=0.5271, P(P)=0.1133, P(AB0)=0.0020, P(AB1)=0.3576`, `slot`: `HogRider 0.8771 (+1.307)` — triggers `AB1` / waits instead of `AB0`.

### 2.7 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24g`, `seed_base=15_000`)

| Matchup | Mode | `WR` | `sr` (excl. draws) | `W-L-D-T` | `cd` | `len` | `ab/g` (`A/B`) | `EQ / Log` (`A`) |
|---|---|---:|---:|---|---:|---:|---|---|
| `v22_u216_ema vs v21_u225_best_det` | `det` | `50.0%` | `50.00%` | `12-12-0-0` | `+0.083` | `211.6s` | `2.00 / 5.63` | `1 / 9` |
| **`v22_u216_ema vs v21_u225_best_det`** | **`sto`** | **`58.3%`** | **`58.33%`** | `14-10-0-0` | `+0.042` | `229.1s` | `4.42 / 6.54` | `18 / 39` |
| **`v22_u216_ema vs v21_u225_best_det`** | **`mir`** | **`54.2%`** | **`54.17%`** | `13-11-0-0` | **`+0.167`** | `220.4s` | `2.79 / 5.08` | `2 / 11` |
| `v22_u216_ema vs v21_u297_ema` | `det` | `41.7%` | `41.67%` | `10-14-0-0` | `-0.292` | `214.6s` | `1.38 / 3.50` | `0 / 2` |
| **`v22_u216_ema vs v20_u200_ema`** | **`det`** | **`66.7%`** | **`66.67%`** | `16-8-0-0` | **`+0.292`** | `209.3s` | `2.42 / 9.13` | `1 / 6` |
| `v22_u50_best_det vs v21_u225_best_det` | `det` | `54.2%` | `54.17%` | `13-11-0-0` | `+0.083` | `212.4s` | `3.42 / 4.29` | `6 / 11` |
| `v22_u50_best_det vs v22_u216_ema` | `det` | `33.3%` | `33.33%` | `8-16-0-0` | `-0.375` | `216.7s` | `3.92 / 2.46` | `7 / 9` |
| **`v22_u100_best_el vs v22_u216_ema`** | **`det`** | **`62.5%`** | **`62.50%`** | `15-9-0-0` | **`+0.167`** | `215.8s` | `3.54 / 2.00` | `4 / 13` |

*(Note: `w10_cln = 0/0` across every single H2H matchup; `w10` was `0/0` everywhere except `v22_u216 vs v20_u200` `1/1` and `v22_u100 vs v22_u216` `1/1`.)*

---

## 3. Stage-by-Stage Learning Narrative & Deep Probe Forensics

### 3.1 What Happened Stage-by-Stage (`u1 → u216`)

1. **Stage 1 (`u1–u10`): Critic Warmup (`critic_warmup_updates = 10`).**
   - Policy stayed frozen (`pg=0.000, kl=0.000`) while the critic heads adapted cleanly to the new `two-tier overflow` reward and `30/40/30` Meta mix (`vf_loss=0.0108, EV=0.921`).
2. **Stage 2 (`u11–u50`): Fast Initial Adaptation & `u50` Anchor Overwrite (`best_det`).**
   - Once policy updates unblocked at `u11`, PPO stepped aggressively (`pg=-0.0223, kl_tile=0.0193`, `bc_kl=0.100`) and `adaptive_bc_kl_mult` dropped to its `0.50` floor because `bc_kl < 0.133`.
   - At `u50`, `det_eval` passed with `w10_cln=0.000` (`detS=0.71, detT=0.92, detD1=1.00, micro=0.82, comp=0.756`), claiming `best_det.pt`, `best_el.pt`, and firing `[ANCHOR_REFRESH] ema=0.90 pin_slot=True`. **Crucially**, `pin_slot=True` overwrote `anchor_model`'s `v21_u225` slot head with `frozen_bc_model` (`v20_u200`). Meanwhile `u50` achieved `41.7%` `EL Meta mir` (`EQ/Log=12/22`) and `45.8%` `EL Hog Mirror`, while `v22` suffered `bc_aux` `1e7` spikes on `u23, u27, u33, u35`.
3. **Stage 3 (`u51–u100`): Slot-Head Shock, `mult → 4.00` Lock-In & `u100` `best_el`.**
   - Pulled between PPO/SIL and the freshly overwritten `v20_u200` anchor slot head, `bc_kl` surged (`0.202` at `u60` → `0.302` at `u70` → **`0.382` at `u75`**), driving `adaptive_bc_kl_mult` from `0.57` (`u70`) → `1.01` (`u75`) → `2.02` (`u80`) → **`4.00` (`u85`)**.
   - By `u100`, Gauntlet Elo climbed to **`1634.9`** (`S=83.3%`), `EL Hog Mirror` hit **`50.0%` (`12-12-0`)**, and `u100` beat `u216` **`15-9` (`62.5%`)** H2H, though `EL Meta det` dipped (`20.8%` vs **`37.5%` at `T=0.5`**) and `mighty_miner_latest_copy_ability_retarget` flipped `pass → fail` (`23 → 22/28`).
4. **Stage 4 (`u101–u150`): Over-Constrained Plateau & First `[ANCHOR_REFRESH_SKIP]`.**
   - With `mult=4.00` (`bc_kl_coef ≈ 0.025–0.030`) AND `frozen_bc_kl_coef=0.004` (`frz ~ 0.65`), `kl_type` shrank to `0.00046` and `pg` weakened to `-0.0134`. At `u150`, `w10_cln=0.500` triggered `[ANCHOR_REFRESH_SKIP]`, freezing `anchor_model` at its `u100` state permanently for the rest of the run.
5. **Stage 5 (`u151–u216`): Discarded `u175`/`u216` Peaks & `EQ`/`AB0` Argmax Suppression.**
   - Despite `mult=4.00`, `policy_loss` stayed negative and continued grinding general skill upward: `u175` hit Kaggle peak `detEL=0.38`, `u216_ema` hit **`1703.3` mir Elo** (`1666.7` det Elo, `87.5%` Search, `95.8%` D0, `100.0%` D1), **`37.5%` `EL Meta det`**, and **`50.0%` (`+0.375 cd`) `EL Hog Mirror`**.
   - Yet `w10_cln = 3/4 (0.750)` at `u175`, `u200`, and `u216` caused Kaggle to discard all late checkpoints, while `v20_u200` slot-tethering + `bc_aux` spikes drove `ab/g` in `EL Meta det` down to `0.8/g` and deterministic `EQ` casts in `EL Meta det` down to **`0 / 11`** (recovered to `22 / 38` in `sto` and `5 / 19` in `T=0.5`).

### 3.2 Shared `400`-Step Probe (`seed=7777`) & `Live300` Rollouts (`seed=3333`)

| Checkpoint | `P(PLAY)` (`<4 / [4,7) / [7,9)`) | `top1 / H_tl` | `raw_sl` (`μ ± σ`) | `mir_tv` (`t / s / tl`) | `Live300 Det` (`MM/Hog/ES/Sk/FC/Can/Log/EQ`, `L%`) | `Live300 Sto` (`EQ/Log`) | Key Slot `P` (`logit, std`) |
|---|---|---|---|---|---|---|---|
| `v21_u225_best_det` | `.1273 / .1807 / .1166` | `.444 / 2.19` | `+0.11 ± 1.39` | `.0096/.0071/.0877` | `53/24/51/55/46/37/24/10`, `52.3%` | `26 / 39` | `MM .627 (+2.00)`, `Hog .347 (+0.38)`, `Can .263 (+0.20)`, `EQ .206 (-0.56)` |
| `v22_u50_best_det` | `.0834 / .1844 / .1337` | `.378 / 2.43` | `+0.01 ± 1.24` | `.0057/.0059/.0785` | `48/21/54/55/47/39/22/14`, `54.0%` | `21 / 30` | `MM .509 (+1.19)`, `Hog .449 (+0.66)`, `Can .226 (-0.20)`, `EQ .169 (-0.59)` |
| `v22_u100_best_el` | `.1180 / .1867 / .1422` | `.465 / 2.12` | `+0.09 ± 1.17` | `.0091/.0057/.0818` | `52/31/54/54/44/34/18/13`, `52.3%` | `20 / 29` | `MM .526 (+1.21)`, `Hog .427 (+0.85)`, `Can .282 (+0.34)`, `EQ .178 (-0.67)` |
| `v22_u200_ema` | `.1186 / .1699 / .1035` | `.440 / 2.33` | `+0.08 ± 1.20` | `.0076/.0043/.0743` | `55/26/56/56/48/47/10/ 2`, `53.0%` | `16 / 25` | `MM .513 (+1.30)`, `Hog .437 (+1.03)`, `Can .359 (+0.40)`, `EQ .208 (-0.58)` |
| `v22_u216_raw` | `.1206 / .1850 / .2030` | `.484 / 2.01` | `-0.07 ± 1.22` | `.0091/.0069/.0923` | `52/33/54/56/44/41/13/ 7`, `47.3%` | `16 / 36` | — |
| `v22_u216_ema` | `.0959 / .1254 / .1550` | `.466 / 2.12` | `+0.01 ± 1.24` | `.0081/.0068/.0749` | `52/26/56/56/45/42/15/ 8`, `48.7%` | `16 / 31` | — |

### 3.3 `Self-Cycle` Ablation (`steps=200, seeds=7777..7779`) & Parameter Drift

| Checkpoint | `self_cycle_proj` L2 | `d_slot_logit` | `tv_slot` | `action_flip%` |
|---|---:|---:|---:|---:|
| `v21_u225_best_det (u0)` | `8.8469` | `0.02520` | `0.00342` | `0.26%` |
| `v22_u50_best_det` | `8.8251` | `0.03610` | `0.00494` | `0.26%` |
| `v22_u100_best_el` | `8.8270` | `0.02523` | `0.00421` | `0.60%` |
| `v22_u125_top_det` | `8.8187` | `0.01805` | `0.00316` | `1.23%` |
| `v22_u200_ema` | `8.8171` | `0.02937` | `0.00502` | `0.82%` |
| `v22_u216_raw` | `8.8143` | `0.01640` | `0.00281` | `0.00%` |
| `v22_u216_ema` | `8.8155` | `0.02626` | `0.00515` | `1.01%` |

*(Note: `self_cycle_proj` total L2 norm includes `self_cycle_proj.0` (~8.8); decision impact remained negligible at `<= 1.23%` slot flips.)*

**Module Parameter Drift (`v21_u225 → v22_u216_ema` | `raw ↔ ema @ u216` | `u0 ↔ anc@u216`):**
- Encoders: `card_encoder (66,920)` `0.33% | 0.03% | 0.05%`; `hand_slot_enc (7,168)` `2.88% | 0.46% | 0.44%`; `self_cycle_proj (15,712)` `4.02% | 0.47% | 0.58%`.
- Trunk & Temporal: `spatial_stem (93,120)` `5.81% | 0.66% | 0.83%`; `blocks (1,221,120)` `6.10% | 0.70% | 0.87%`; `pool_proj (3,104)` `6.86% | 0.90% | 1.05%`; `gru (689,664)` `5.42% | 0.59% | 0.80%`.
- Heads & Critics: `action_head.type` `2.44% | 0.27% | 0.34%`, **`action_head.slot` `5.16% | 0.56% | 4.34%`** *(anchor slot spike from `u50` `pin_slot=True` overwrite!)*, `tile_conv` `4.90% | 0.54% | 0.67%`, `prior` `2.11% | 0.20% | 0.29%`; `critic.v_full` `4.35%`, `v_obs` `4.45%`, `p_win` `3.23%`; `other` `3.47%`.

### 3.4 `bc_aux` & `SIL` NLL Diagnostics

| Subset (`chunks / plays / bad_t`) | `v21_u225_best_det` (`slot / tile / p<0.2 / ltype`) | `v22_u50_best_det` | `v22_u216_ema` |
|---|---|---|---|
| `bc_aux_all` (`80 / 165 / 2`) | `1.973 / 5.427 / 43.7% / 1.249` | `1.945 / 5.515 / 42.2% / 1.500` | `1.970 / 5.345 / 46.7% / 1.265` |
| `bc_aux_drills` (`33 / 29 / 0`) | `2.300 / 5.894 / 63.0% / 1.525` | **`2.052 / 5.296`** `/ 66.7% / 1.976` | **`2.384`** `/ 5.697 /` **`70.4%`** `/ 1.679` |
| **`bc_aux_el_win` (`15 / 42 / 2`)** | `2.821 /` **`9.641`** `/ 57.1% / 2.559` | `2.836 /` **`10.218`** `/ 57.1% / 2.743` | `2.791 /` **`9.014`** `/ 61.9% / 2.404` |
| `bc_aux_d0_d1` (`32 / 94 / 0`) | `1.299 / 3.400 / 27.3% / 0.379` | `1.334 / 3.480 / 22.7% / 0.475` | `1.278 / 3.597 / 27.3% / 0.345` |
| `sil_everlight` (`80 / 205 / 0`) | `0.605 / 1.629 / 13.1% / 0.240` | `0.647 / 1.589 / 13.9% / 0.274` | **`0.435 / 0.796 / 8.5% / 0.123`** |
| `sil_mirror` (`48 / 132 / 0`) | `0.588 / 1.671 / 8.8% / 0.284` | `0.802 / 1.671 / 18.7% / 0.375` | **`0.534 / 0.960 / 8.8% / 0.165`** |

---

## 4. Detailed RL & Policy Diagnosis: Why `v22` Missed the Exit Gates

### 4.1 Root Cause #1 (P0): `bc_aux_loss` `7.27M–13.33M` Explosion & `Everlight` OOD / `SIL` Interference
- **Exact Bug:** `collect_win_filtered_everlight_bc_aux_chunks` ([bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L1450-L1530)) recorded `act=2305` (`AB0`) on **`chunk=67`, `t=20, 21`**, where `type_mask[2] == False` (`ab_cmd > 0`). In `_compute_bc_aux_loss` ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L3264-L3282)), `hi_mask = policy_valid & (... | is_ab_act | ...)` **did not intersect `is_ab_act` with `dist_f.type_mask`**. Since `_masked_log_softmax` ([action_heads.py](file:///Users/issaccheung/Code/royaleengine/models/action_heads.py#L30-L43)) sets masked log-probs to `-1e9`, every time `chunk=67` was sampled in the `8`-chunk `bc_aux` batch (**`18 / 103` updates**), `type_nll` exploded by `~1e8` (`* 0.08 = 7.27M–13.33M` raw `bc_aux_loss`).
- **Secondary `bc_aux` Dilution:** `bc_aux_el_win` (`15` chunks) had `tile_nll = 9.01–10.22` and `slot_nll = 2.79–2.84`, because `Everlight`'s policy acts differently from our `Hog` distribution, while `SIL` (`35%` of `bc_aux`) drove `sil_everlight` `tile_nll` from `1.63 → 0.80` as **`bc_aux_drills` `slot_nll` regressed from `2.05 → 2.38` (`70.4% < 0.2`)**!
- **Exact Fix:**
  1. During `bc_aux` collection, filter/verify every action against `type_mask`, `slot_mask`, and `tile_mask` (`0` illegal frames allowed); in `_compute_bc_aux_loss` (and `tpu_exit_trainer.py`), intersect `is_ab_act` / `is_play` with `dist_f.type_mask` / `slot_mask` / `tile_mask` legality before computing NLL.
  2. Stop training raw `bc_aux` directly on un-relabeled `Everlight` trajectories (`tile_nll=9.01`); instead use `SearchTeacher` / neural-lookahead relabeled states and upweight tactical micro-drills (separate `drill` quota so `SIL` cannot crowd out `eq_finish`, `evo_cannon`, `barb_log`, and `anti_eq`).

### 4.2 Root Cause #2 (P0): Tiny-Denominator `w10_cln` Gate Discarded `u175`/`u216` & Blocked Anchor Refreshes
- **Exact Bug:** In `run_fast_det_eval` ([gauntlet.py](file:///Users/issaccheung/Code/royaleengine/eval/gauntlet.py#L1200-L1219)), `wait10_clean_rate = wait10_clean_count / wait10_clean_total` counts only decision steps with `elixir >= 9.95`, a playable card, AND `pending_count == 0`. Because `v22`'s two-tier overflow shaping keeps the agent active below `9.95`, across `84` eval games (`~20,000` steps) `wait10_clean_total` was literally **`0` to `4` frames**! At `u200` and `u216`, **`3/4 = 0.750`** (all `4` frames in `search_d1`, `0/0` vs Scripted, D0, and Everlight) tripped `det_eval_wait10_hard_gate` (`> 0.02`), penalized `comp` by `-0.15`, discarded `u175` (`detEL=0.38`) and `u216_ema` (`1703.3` mir Elo, `37.5%` EL Meta det, `50.0%` EL Mirror), and fired `[ANCHOR_REFRESH_SKIP]` at `u150` & `u200`.
- **Exact Fix:** Require a minimum denominator (`wait10_clean_total >= 20`) OR gate on **unconditional `wait10_clean_count / total_eval_decisions <= 0.005`** (or mean unilateral elixir leaked per game `<= 1.5`), and always log raw `c/n` counts in `[DET_EVAL]`.

### 4.3 Root Cause #3 (P0): `_maybe_refresh_anchor` `pin_slot=True` Copied `v20_u200`'s Slot Head Into Anchor
- **Exact Bug:** In `_maybe_refresh_anchor` ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L2444-L2447)), when `pin_slot=True` and `frozen_bc_model` is present, it executes `p_anc.data.copy_(frozen_params[name].data)`. In `v22`, `init_checkpoint` was `v21/best_det.pt`, while `frozen_bc_checkpoint` was **`v20/ckpt_u200.pt`** (an older, weaker checkpoint with `4.0–9.1 ab/g` spam and `20.8%` EL Mirror). At `u50`, `[ANCHOR_REFRESH]` silently **overwrote `anchor_model`'s `v21` slot head with `v20_u200`'s slot head** (`4.34%` jump in `action_head.slot` between `u0` and `anc@u216`). Combined with `anchor_kl_slot_weight=1.5` and `mult=4.0`, this yanked slot decisions back toward `v20_u200`, suppressing deterministic `EQ` casts (`0/11` in `EL Meta det`, `2/10` at `u200` in `Live300`, `0.83 ab/g` in `EL Meta det`).
- **Exact Fix:** Never overwrite `anchor_model`'s slot head from `frozen_bc_model` when `init_checkpoint != frozen_bc_checkpoint` (set `anchor_refresh_pin_slot: false` OR copy from initial `anchor_model`, better yet set `frozen_bc_checkpoint = init_checkpoint` and anneal `frozen_bc_kl_coef: 0.004 → 0.001`).

### 4.4 Root Cause #4 (P0): Adaptive KL Hysteresis Lock-In (`mult = 4.00` for `131` Updates)
- **Exact Behavior:** `adaptive_bc_kl_target = 0.20` with `1.5×` hysteresis ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L5423-L5436)) lowered `mult` to `0.50` early (`u15–70`), spiked to `4.00` by `u85` right after the `u50` slot-head overwrite, and stayed **pinned at `4.00` for `u85–216`** because `bc_kl ∈ [0.21, 0.30]` never dropped below `0.20 / 1.5 = 0.133` (especially once `[ANCHOR_REFRESH_SKIP]` froze `anchor_model` at `u100`). As a result, `kl_type` collapsed `13×` (`0.00174 → 0.00013`) and `policy_loss` fell `-0.0223 → -0.0084`, starving late-run policy improvement.
- **Exact Fix:** Remove the `1.5×` downward deadband (symmetric proportional control around `target=0.25–0.30` with `max_mult=2.0`), fix `w10_cln` so `anchor_model` refreshes on schedule (`ema=0.80`), and stop pinning `anchor` slot weights to an outdated `v20` checkpoint.

### 4.5 Secondary Findings (P1)
- **Argmax Tightness vs. Stochastic / Temperature Sampling:** `v22_u100_best_el` jumped from `20.8%` (`det`) → **`37.5%` (`T=0.5`)** in `EL Meta` (`EQ/Log 4/10 → 6/31`), and `v22_u216_ema` jumped from `0 / 11` (`det`) → `22 / 38` (`sto`) `EQ/Log` and won `58.3%` H2H (`sto`) vs `v21_u225_best_det`. Meanwhile, `v22_u50_best_det` jumped from `25.0%` (`det`) → **`41.7%` (`mir`)** while `v22_u216_ema` dropped `37.5%` (`det`) → `20.8%` (`mir`) — meaning `argmax` logit margins on spells (`EQ: -0.58 to -1.71`, `BarbLog: +0.05` vs `EQ: +0.05`) remain too tight and sensitive to mirror averaging.
- **`Self-Cycle` Under-Utilization (`<= 1.23%` flip):** Under `seq_len=32` (`~16s`) and pure PPO, `self_cycle_meta` alters slot argmax on only `0.00%–1.23%` of steps. Longer horizon (`seq_len=64`) + `ExIt` lookahead (`v3.1` TPU) or `self_cycle` auxiliary cycle-prediction targets are needed.

---

## 5. Detailed RL & Policy Improvement Plan

### Track A (Primary Strategic Compute): TPU `v5e-8` `v3.1 Z_2` + Neural `ExIt` ([phase3_tpu_v31_exit.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase3_tpu_v31_exit.yaml))
1. **Monitor/re-push `izyghk/royaleengine-tpu-v3-1-exit`** (currently `QUEUED` with `9c72a5a` dependency fixes).
2. **Apply the same P0 safeguards + `hand_pending` wakeup to [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1020-L1035) before any long TPU run:** intersect all `bc_aux`/ExIt type/slot/tile masks with `dist_f` legality masks, fix `w10_cln` tiny-denominator gating (`wait10_clean_total >= 20` or unconditional rate `<= 0.005`), regenerate drill buffers with the upgraded `anti_eq_high_cannon_vs_hog_eq` drill, and keep `decision_ticks=10` (`500ms`) + `fast_chain_ticks=1` (`50ms`) with an event-driven **`hand_pending` `1 → 0` wakeup** on sub-steps (allowing instant card-return play at `dt = +21t / 1050ms` without halving `seq_len` horizon or doubling rollout cost).

### Track B (Next Kaggle T4 `11.5h` Round — `v23`)
With `max_wall_minutes: 690.0` (`11.5h`) now restored, `~63–68 sps` yields **`~280–300` updates (`~2.7M–2.9M` steps)**.

| Parameter / Component | `v22` (Audited) | Proposed `v23` (`11.5h` / `690.0` min T4 Round) |
|---|---|---|
| **Warm-Start Init** | `v21/best_det.pt` | **Warm-start weights + fresh optimizer from `v22/latest.pt` (`u216_ema`)** (`1703.3` mir Elo, `37.5%` EL Meta det, `50.0%` EL Mirror) *(or `50/50` weight soup `v22_u216_ema + v22_u100_best_el`)* — **NOT** raw `--resume`! |
| **Wall Clock & LR Budget** | `540.0 min` / `230` upd | **`max_wall_minutes: 690.0`** *(already set)* + **`total_updates: 290`** |
| **P0-1: `bc_aux` Safety & Mix** | `el_win=16` (`chunk=67` illegal `AB0`, `tile_nll=9.01`), `SIL` `0.35` | **Mask-validate collection + intersect `dist_f` legality masks in `_compute_bc_aux_loss`**; drop raw `el_win` (`bc_aux_el_win_episodes: 0`) in favor of **`SearchTeacher(d=1)` relabel + upgraded tactical drills (`anti_eq_high_cannon_vs_hog_eq`, `eq_spell_finish_low_tower`, `evo_cannon_barrage_defense`, `barb_barrel_vs_goblin_barrel`)** with dedicated drill floor (`>= 25%`) |
| **P0-2: Clean `@10` Gate** | `w10_cln <= 0.02` with `n=4` (`3/4 = 0.750`) | **Require `wait10_clean_total >= 20` or gate on unconditional `wait10_clean_count / total_steps <= 0.005`** + log `c/n` |
| **P0-3: Anchor & Frozen BC** | `frozen_bc = v20_u200` + `pin_slot=True` overwrite | **Set `frozen_bc_checkpoint = init_checkpoint` (`v22_u216_ema`)**, **`anchor_refresh_pin_slot: false`**, anneal `frozen_bc_kl_coef: 0.004 → 0.001` |
| **P0-4: Adaptive KL Control** | `target=0.20, 1.5× deadband, max_mult=4.0` | **`target=0.28`, symmetric update (`1.15` up/down when `>0.32` / `<0.24`), `max_mult=2.0`**, `anchor_refresh_ema: 0.80` |
| **Cadence & `hand_pending` Wakeup** | `decision_ticks=10`, `fast_chain` only after non-WAIT | Keep **`decision_ticks=10` (`500ms`) + `fast_chain_ticks=1` (`50ms`)** (defer `250ms` to Phase 3B) and add **event-driven `hand_pending` `1 → 0` wakeup** on sub-steps (`dt = +21t / 1050ms` instant card-return play) |
| **Meta & Mirror Balance** | `30/40/30` (`power=1.0, floor=0.25`), `el_prob=0.45` | Keep `30/40/30` buckets (`power=1.0, floor=0.25`), `critic_warmup_updates: 10`, `el_prob=0.45` |

---

## 6. Decision: Continue Training vs. Start Fresh & Ordered Next Steps

| Option | Verdict | Rationale |
|---|---|---|
| **A. Plain `--resume` from `v22/latest.pt` (`u216`)** | **Reject** | Resumes decayed LR (`3.06e-5`), pinned `ada_mult=4.0`, poisoned `bc_aux_chunks_v22.pt` (`chunk=67` `1e7` spikes), `v20_u200` `frozen_bc` slot anchor, and tiny-denominator `w10_cln` gate. |
| **B. Fresh `2.49M` T4 run from scratch** | **Reject for T4** | Wastes `11.5h` re-learning `Search`/`Mirror` basics when `v22_u216_ema` already sits at `1703.3` mir Elo and `50.0%` EL Hog Mirror. |
| **C. Warm-start `v23` on T4 (`11.5h` / `690.0` min) from `v22/latest.pt` (`u216_ema`)** | **Recommended for T4 (`v23`)** | Preserves `v22_u216_ema`'s all-time-best `1703.3` mir Elo, `37.5%` EL Meta det, and `50.0%` EL Mirror (`+0.375 cd`), while fixing all 4 P0 bugs (`bc_aux` mask/OOD, `w10_cln` gate, `anchor` slot overwrite, `mult=4.0` lock-in) with fresh `1e-4→3e-5` LR over `290` updates. |
| **D. Fresh `v3.1` `6.21M` `Z_2 + neural ExIt` on TPU `v5e-8`** | **Recommended PRIMARY** | `ExIt` + `8x` TPU batch + `Z_2` symmetry directly breaks the `2.49M` T4 capacity ceiling and trains `self_cycle` over `seq_len=64` lookahead targets. |

### Ordered Next Steps
1. **Done (`2026-12-24`):**
   - Reset `max_wall_minutes: 690.0` (`11.5h`) for future T4 runs in [phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml#L285) and [test_reward_and_ppo.py](file:///Users/issaccheung/Code/royaleengine/tests/test_reward_and_ppo.py#L1848).
   - Upgraded `anti_eq_high_cannon_vs_hog_eq` (`EQ (6, 22)`, `Cannon (7, 13)` + `Skeletons (15, 13)`, `max_own_tower_loss=200`) in [micro_tests.py](file:///Users/issaccheung/Code/royaleengine/eval/micro_tests.py#L261-L283) and verified with [test_micro_tests_and_eval.py](file:///Users/issaccheung/Code/royaleengine/tests/test_micro_tests_and_eval.py#L51-L130).
2. **Code Fixes for `v23` & TPU `v3.1` (before next Kaggle push):**
   - Patch `collect_win_filtered_everlight_bc_aux_chunks` & `_compute_bc_aux_loss` (mask-validate & intersect `dist_f` legality masks; disable raw `el_win` in favor of `d1`/neural-lookahead relabel + upgraded drill floor).
   - Patch `eval/gauntlet.py` (`wait10_clean_total >= 20` or unconditional `wait10_clean_count / total_steps <= 0.005`), `_maybe_refresh_anchor` (`anchor_refresh_pin_slot: false`, `frozen_bc = init_checkpoint`), and adaptive KL (`target=0.28`, symmetric step, `max_mult=2.0`).
   - Add **`hand_pending` `1 → 0` event-driven wakeup** inside the `50ms` `fast_chain` sub-step loop across [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L4595-L4625), [gauntlet.py](file:///Users/issaccheung/Code/royaleengine/eval/gauntlet.py#L1230-L1255), and [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1020-L1035) (keeping `decision_ticks=10` until Phase 3B `250ms` fine-tuning, while capturing exact `dt = +21t / 1050ms` card-return plays).
   - Update `scripts/kaggle_kernel/train_royaleengine.py` (and `.ipynb`) to hydrate `v22/latest.pt` (`u216_ema`) as `v23` `init_checkpoint` + `frozen_bc_checkpoint` (`total_updates: 290`).
3. **Launch & Monitor:**
   - Monitor `izyghk/royaleengine-tpu-v3-1-exit` (or re-push once `bc_aux`/masking & `w10_cln` fixes land) as primary strategic run, and launch `v23` (`11.5h` T4) in parallel.
