# RoyaleEngine Kaggle `phase2b_hog26_2p4m_v16` (`u1 → u268`) Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-16  
**Audited Run:** `phase2b_hog26_2p4m_v16` (git commit `4e02636`, config [`configs/phase2b_hog26_2p4m.yaml`](../configs/phase2b_hog26_2p4m.yaml), executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json), launched `2026-12-15` (`9.51 h` / `34,231.24 s` learner wall time, `34,526.5 s` total kernel log time), stopped cleanly at `max_wall_minutes: 570.0` right after `upd 268`, ending with **`KernelWorkerStatus.COMPLETE`** and full artifact retention in both `/kaggle/working/` and HF Hub)  
**Verified Artifacts (`runs/phase2b_hog26_2p4m_v16/`):**
- `metrics.jsonl` (`3a5287a8c9917285`, `268` unique monotonic rows `u1..u268`)
- `top_det_u75.pt` (`6e078912ca153e8c`, `u75`, `710,528` steps, `model_state` `3abe8fbb444d906d`, `detS=0.92, detT=0.92, detD1=0.92, detEL=0.25, micro=0.79, comp=0.754`)
- `best_det.pt` (`6683ea48b99719d8`), `best_el.pt` (`d5cfafd6e15e7024`), `ckpt_u100.pt` (`cb4d611a77cd790b`), `top_det_u100.pt` (`95d9c2aee35bd892`) — all at `u100`, `947,972` steps, sharing identical EMA `model_state` hash **`c2a98be1d66fbb19`** (`detS=0.71, detT=0.96, detD1=1.00, detEL=0.38, micro=0.75, comp=0.772`)
- `ckpt_u200.pt` (`cdee61b10ebbd476`, `u200`, `1,896,408` steps, EMA `f5a9485385e556ba`, `detS=0.67, detT=0.96, detD1=1.00, detEL=0.25, micro=0.79, comp=0.737`)
- `top_det_u225.pt` (`99b05cc7444dc35c`, `u225`, `2,132,510` steps, EMA `2b01135620642b2f`, `detS=0.88, detT=0.96, detD1=1.00, detEL=0.17, micro=0.79, comp=0.747`)
- `latest.pt` (`325524694e15f362`, `u268`, `2,539,650` steps, `raw` `fdd27a707cc6cfeb` / `ema` `2f54b9089ed4128b` + optimizer + anchor + PFSP pool)
- `bc_aux_chunks_v16_d1.pt` (`b935a2b347424f6d`, `48` targeted `SearchTeacher(d=1)` chunks)
- `sil_chunks.pt` (`2eb495d925c4cff2`, `80` `everlight` + `48` `mirror` online SIL chunks)
**Comparison Baselines:** [`phase2b_hog26_2p4m_v15`](kaggle_v15_audit_report.md) (`v15_u293_ema` `1650.3 det` Elo, `37.5%` vs `EL` Hog Mirror, `12.5% det / 16.7% sto` vs `EL` Meta; `v15_u125_best` `25.0% det` vs `EL` Meta), [`phase2_hog26_2p4m_v14b`](kaggle_v14b_audit_report.md) (`v14_u275_ema` `1490.8 det`, `33.3%` vs `EL`; `v14b_u599_ema` `1442.3 det`, `20.8%` Meta / `29.2%` Hog mirror), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A/2B Backbone A `DilatedResNetGRU` (`2,512,356` total parameters = `2,469,891` trainable + `42,465` `card_stats` buffer, `141` tensors, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2× Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span & Stability:** `268` updates · `2,539,650` env steps (cumulative `10,964,845` from `u0`) · `34,231.24 s` (`9.51 h`) · **`74.19` effective decisions/s** (`90.4/s` in `u1–25` → `65.6/s` in `u251–268` at `45%` `Everlight`) · `6,769` episodes (`3,560W / 3,209L / 0D / 0T / 0F` = `52.59%` training WR, **`0` faults**, `0` truncations).

---

## Executive Summary

**Infrastructure & `v15` Fix Verdict:** `v16` (`4e02636`) cured `v15`'s core advantage-centering bug cleanly and ran with **zero faults, zero truncations, zero OOMs, and a clean `max_wall_minutes: 570.0` completion** across `6,769` episodes: (1) `center_stage_advantages` immediately eliminated the `+0.16` anti-PLAY PG bias (`policy_loss` dropped from `v15`'s `+0.05355` [`max +0.37706`] to **`-0.01794`**, with `pg_type=-0.00012, pg_slot=-0.00905, pg_tile=-0.01462` and exact `pg_r1 == 0.0000`); (2) the soft micro penalty + `24g` `best_el.pt` + `top-3` retention captured `v16_u100_best` (`detEL=37.5%` on `s20k`) and `v16_u225_top` rather than silently discarding them; and (3) `v16_u268_ema` improved **`Everlight` Meta** `det` (`12.5% → 20.8%`), `raw` (`8.3% → 25.0%`), and `sto` (`16.7% → 25.0%` vs `EL det`), hit **all-time best `Everlight` `p_win` Brier (`0.1817 det / 0.1736 sto`, crossing `<0.18`!)**, boosted intra-window chaining (`7.99% → 10.41%`, `15.9%` in `u251–268`), and kept `0.00%` `@10` freeze in `u200–268`. **However**, three new RL/data-pipeline pathologies caused a severe second-half regression in general strength and Hog mirror dominance.

**Policy & Phase-2B Learning Verdict — Peak `Everlight` Gains at `u100`/`u225` (`33.3%` Meta `mir`, `41.7%` Hog Mirror, `29.2%` Meta `det`) Were Followed by Noisy-`SIL` Entropy Inflation, Spell Starvation, and a `-115` Elo / `6-17` Mirror Regression by `u268`:**
1. **`Everlight` Peaks (`u100_best` & `u225_top`) & `u268` Calibration Gains:**
   - **`v16_u100_best`** reached **`37.5%` (`9-15-0, cd=-0.71`)** vs `Everlight det` on the `DET_EVAL` `s20k` seed (`24g`), **`33.3% mir` (`8-16-0, cd=-0.88`)** and **`25.0% det` (`6-18-0, cd=-1.08`)** on `s19k`, and **`41.7% det` (`10-14-0, cd=-0.08`)** in `Everlight` Hog 2.6 EQ Mirror (all-time best vs `Everlight` Hog Mirror, `+4.2 pp` over `v15_u293_ema`'s `37.5%`), while playing **`10-11-0 (cd=+0.042)`** dead-even vs `v15_u293_ema det` in H2H mirror.
   - **`v16_u225_top det`** scored **`29.2%` (`7-17-0, cd=-1.21, Brier=0.2028`)** vs `Everlight det` on `s19k` (beating `pekka_bridge_spam`, `xbow_30`, `hog_26_musk`, `royal_hogs_eq`, `miner_poison`, `egiant_control`, `drill_cycle`), held `<0.10` `mir_tv_tile` (`0.0993`), and scored `22/28 det` / `23/28 sto` micro-tests.
   - **`v16_u268_ema`** lifted `Everlight` Meta `det` (`12.5% → 20.8%`), `sto` vs `EL det` (`16.7% → 25.0%`), `raw` (`8.3% → 25.0%`), and achieved **all-time best `Everlight` `p_win` Brier (`0.1817 det`, `0.1736 sto`, `0.1732` Hog mirror)** — yet collapsed to **`12.5%` (`3-21-0, cd=-1.12`)** in `Everlight` Hog Mirror.
2. **Why `v16` Regressed in `u101–268` (`1650.3 → 1535.7` Gauntlet Elo, `6-17` H2H vs `v15_u293_ema`, `21/28` Micro) & Why `wr100_everlight` Flatlined at `17.4%`:**
   - **P0-1 Unfiltered Stochastic `SIL` Memorized Tail Noise & Inflated Entropy (`training/ppo_learner.py:2026-2288`):** `_harvest_sil_chunks` stored *every* play frame from won `Everlight`/`self_snapshot` sequences without gating on `advantage > 0` or `p_old` confidence. Our forward-pass audit of `sil_chunks.pt` proved **`25.1–26.1%` of `SIL` slot targets had `p_slot < 0.20`** and **`21.3–32.3%` of `SIL` tile targets had `p_tile < 0.01`** at `u100` (`bc_aux_loss = 2.5365` on `EL SIL`, `2.9964` on `Mirror SIL`), with `spell` `mean_slot_nll = 2.01–2.29`! Running `65%` of `bc_aux` (`all_epochs=true`, every update) on noisy exploratory plays forced the policy to memorize stochastic mistakes, driving `h_slot_multi` to **`0.867–0.903`**, `h_tile` to **`2.39`**, `wr100_self_snapshot` from `0.59 → 0.38`, `train_wr` from `59.6% → 45.3%`, Gauntlet Elo down **`-114.6`** (`1650.3 → 1535.7` at `u268_ema`), and H2H Hog Mirror to **`6-17-0` (`25.0%`, `cd=-0.583`)** vs `v15_u293_ema`.
   - **P0-2 `bc_aux_chunks_v16_d1.pt` Contained Zero Spells (`0 EQ, 0 BarbLog` in 48 chunks, `training/bc_warmstart.py:992-1052`):** Replacing `v14`'s `d0` chunks with `SearchTeacher(d=1, horizon_ticks=10)` left **`spell_frames = 0`** across all `1,109` post-burn-in frames (`0 Earthquake, 0 BarbLog`) because a `0.5 s` lookahead never values `3.0 s` DoT `Earthquake` or `BarbLog`! Without any teacher spell anchor, `EQ` starved in `det` (`EQ=5, Log=1` at `u100` `det300`; `EQ=2..9` in 24 `EL` games; `EQ=0` in 24 `EL` Hog Mirrors) and `F_hog_eq_offense` fell to **`1/4`** (`eq_hit_cannon_and_tower`, `eq_spell_finish_low_tower`, and `hog_bridge_punish_open_lane` all failed at `u268`).
   - **P0-3 Cross-Tier Leakage in `center_stage_advantages` + Microbatch Sequence Weighting (`training/ppo_learner.py:574-606, 3719-3742, 3840`):** In `v16_adv_diag.json`, while global `pg_r1 == 0.0000`, pooling all `opp_tier`s inside `center_stage_advantages` left **`E[adv_slot | Everlight] = -0.110..-0.117`** and **`E[adv_tile | Everlight] = -0.095..-0.123`** while **`E[adv_slot | Scripted/Snapshot] = +0.22..+0.26`**; and microbatch accumulation weighted by sequence count (`micro_w = len(micro_idx)/len(idx)`) rather than play-frame count produced `pg=+0.0433` on `upd=1` even at `lr=0.0`.
   - **P1-1 `Everlight 45%` Curriculum Shock (`u150`) + Excess Slot Entropy (`slot_uniform_kl_coef=0.015`, `ent_slot_weight=0.50`):** Cutting `Scripted`/`d0` down to `5%/10%` while noisy `SIL` ran at `65%` accelerated mirror erosion (`u151–268`: `train_wr=45–48%`, `wr100_self_snapshot=0.38`).
   - **P1-2 `2.51M` On-Policy Exploration & Capacity Wall vs `17.4M` `Everlight v15`:** Across `v15` (`17.9%` `wr100_everlight`) and `v16` (`17.4%` `wr100_everlight`), `5.3M` Phase-2B PPO steps (`10.96M` cumulative) have hit a hard on-policy ceiling against `Everlight`'s `252k`-replay pro prior.
3. **Continue vs. Start Fresh Verdict:** **DO NOT resume from `v16_u268_ema` (noisy-SIL entropy damage), and DO NOT start completely fresh from `upd 0` on `2× T4`. Launch a patched `v17` Phase-2B Continuation (`u1 → u350`, ~9.5 h on `2× T4`) warm-started from `v15_u293_ema` (or a locally verified `v15_u293_ema + v16_u100_best/u225_top` weight soup) with Advantage-/Prob-gated AWR-SIL, spell-rich teacher `bc_aux`, per-tier stage centering, and play-weighted microbatches — while executing the `ObsEncoder v3.1` (`17.456.261210`) + `TPU v5e-8` `ExIt`/architecture-scaling (`5M–10M` / `Z_2`) track in parallel.**

### `v14b → v15 → v16` Exit-Gate Scorecard

| Exit Gate (`v16` Phase 2B) | Target | `v14b_u599_ema` (`det`) | `v15_u293_ema` (`det / sto / mir`) | `v16_u75_top` (`det`) | `v16_u100_best` (`det / sto / mir`) | `v16_u200_ema` (`det`) | `v16_u225_top` (`det`) | `v16_u268_raw` (`det`) | `v16_u268_ema` (`det / sto / mir`) | Status (`v16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `95.8%` | `95.8 / 100.0 / 95.8%` | `95.8%` | `95.8 / 100.0 / 100.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `95.8 / 100.0 / 100.0%` | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `79.2%` | **`83.3`** `/ 70.8 / 83.3%` | `79.2%` | `66.7 / 79.2 / 79.2%` | `79.2%` | `70.8%` | `70.8%` | `70.8 / 75.0 / 75.0%` | **PASS (regressed `-12.5 pp`)** |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `83.3%` | **`95.8`** `/ 79.2 / 87.5%` | `79.2%` | `91.7 / 83.3 / 91.7%` | **`95.8%`** | `91.7%` | `91.7%` | **`95.8`** `/ 83.3 / 87.5%` | **PASS** |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | `100.0%` | **`100.0 / 100.0 / 100.0%`** | **`100.0%`** | **`100.0 / 100.0`** `/ 91.7%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `91.7 / 91.7 /` **`100.0%`** | **PASS** |
| **Anchored Gauntlet Elo** | climb | `1442.3` | **`1650.3`** `/ 1525.4 / 1580.9` | `1515.4` | `1515.4 / 1557.5 / 1580.9` | `1634.9` | `1557.5` | `1557.5` | `1535.7 / 1515.4 / 1557.5` | **REGRESSED (`-114.6` vs `v15`)** |
| **vs `Everlight v15` Meta (24g, `s=19k`)** | `>= 45–50%` | `20.8%` | `12.5 / 16.7 / 8.3%` | `12.5%` | `25.0 / 12.5 /` **`33.3%`** | `8.3%` | **`29.2%`** | `25.0%` | `20.8 /` **`25.0`** `/ 16.7%` | **PROGRESS (`33.3% mir`, `<45%`)** |
| **vs `Everlight v15` Hog Mirror (24g)** | `>= 45–50%` | `29.2%` | `37.5%` (`-0.25`) | — | **`41.7%`** (`10-14-0, -0.08`) | — | — | — | `12.5%` (`3-21-0, -1.12`) | **PEAKED `41.7% @ u100`, CRASHED `u268`** |
| **Det-vs-Sto Gap (`Scripted` / `EL`)** | `< 5.0 pp` | `-8.3 / +16.6` | `+12.5 / -4.2 pp` | — | `-12.5 / +12.5 pp` | — | — | — | **`-4.2 / -4.2 pp`** | **PASS (`<5 pp` at `u268`)** |
| **High-Elixir Freeze (`@10` elix cond)** | `< 1.0%` | `0.00%` | **`0.00%`** (`0/0`) | `85.7%` (`6/7`) | `100.0%` (`5/5`, `0` in `sto`) | **`0.00%`** (`0/0`) | **`0.00%`** (`0/0`) | **`0.00%`** (`0/0`) | **`0.00%`** (`0/0`) | **PASS (`u200–u268`)** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `22 / 22 / 20` | `22 / 22 / 22` | `22 / 22 / 22` | `21 / 21 / 21` | `22 / 22 / 22` | `22 /` **`23`** `/ 22` | `21 /` **`23`** `/ 21` | `21 / 20 / 21` | **FAIL (`21/28`, `F=1/4`)** |
| **Card Balance (`Hog/EQ/Log` / 300 `det`)** | balanced | `26 / 30 / 19` | `30 / 21 / 17` | `26 / 20 / 17` | `30 / 5 / 1` (`sto: 26/17/15`) | `29 / 14 / 21` | `29 / 12 / 18` | `32 / 14 / 10` | `28 / 7 / 10` (`sto: 26/23/21`) | **FAIL (`EQ/Log` starved `det`)** |
| **Symmetry (`mir_tv_tl`) & `H_tile` (probe)** | `< 0.10 / <= 2.4` | `0.0904 / 1.75` | `0.1104 / 1.50` | `0.1106 / 1.63` | `0.1111 / 1.66` | `0.1061 / 1.65` | **`0.0993 / 1.70`** | `0.1361 / 1.54` | `0.1131 / 1.56` | **PARTIAL (`u225 <0.10`; `u268 0.113`)** |
| **`p_win` Brier (`Scripted / d0 / EL det`)** | `< 0.18` | `.101 / .117 / .274` | `.137 / .124 / .245` | `.175 / .181 / .232` | `.235 / .137 / .278` | `.161 / .125 / .245` | `.153 / .161 / .203` | `.191 / .190 / .195` | `.179 / .162 /` **`.1817`** (`sto: .1736`) | **IMPROVED (`EL` `<0.18 sto`)** |

*(Note: Probe & live 300-play `ScriptedBot` numbers for `v15_u293_ema` above were re-evaluated alongside all `v16` checkpoints on the `v16_u268_ema`-driven 400-step shared probe [`seed=7777`] and `seed=3333` rollouts for exact cross-run parity. `@10` elixir freeze reports conditional wait rate over `@10` windows `(wait / total @10 windows)`.)*

---

## 1. Operational Timeline, Wall-Clock Budget & Clean Completion Forensics

| Kernel Time (`s`) | Source | Event / Telemetry |
| :---: | :--- | :--- |
| `43.2 s` | `train_royaleengine.py` | Hydrated `v15` & `v14` seeds (`init=v15_u293_ema`, `frozen_bc=v15_u125_best`, `snaps=[v14b_u599, v15_u125_best, v15_u293]`) and launched 2-rank DDP `torchrun`. |
| `67.4 s` | Ranks 0 & 1 | Pre-started `FirstLightBatchedPolicyOpponent` (`device=cuda:0`, `v15-general-il100-kl5e-2-v80.pt`) cleanly **before** JPype/NCCL init. |
| `84.4–263.5 s` | Ranks 0 & 1 | Loaded `v15_u293_ema`, pre-seeded `snapshot_pool` (`3` checkpoints), collected `48` targeted `SearchTeacher(d=1)` chunks (`bc_aux_chunks_v16_d1.pt`, **`0` spells**), initialized `anchor` (`v15_u293_ema`) and `frozen_bc` (`v15_u125_best`, `0.0050 → 0.0000`). |
| `u1 → u100` (`380–12,469 s`) | Ranks 0 & 1 | `90.4 → 76.7 dec/s`. `SIL` filled (`80/48` by `u50`). `u50` fired `[ANCHOR_REFRESH] detMean=0.85`. `u75` hit `detS=0.92, detEL=0.25, micro=0.79, comp=0.754` (`top_det_u75.pt`). **`u100`** (`947,972` steps) hit **`detEL=0.38, comp=0.772` (`micro=0.75`)**, locking `best_det.pt`, `best_el.pt`, `top_det_u100.pt`, and `ckpt_u100.pt` (identical `model_state` hash `c2a98be1d66fbb19`), and fired `[ANCHOR_REFRESH] detMean=0.83`. |
| `u101 → u200` (`15,628–25,473 s`) | Ranks 0 & 1 | `u125` (`1.19M` steps) fell to `detEL=0.21, comp=0.738`; `u150` hit `detEL=0.21, comp=0.705` and fired `[ANCHOR_REFRESH] detMean=0.85` while curriculum ramped `everlight: 0.35 → 0.45` (`scripted: 0.10→0.05`, `search_d0: 0.15→0.10`). **`u200`** (`1.90M` steps) saved `ckpt_u200.pt` (`detEL=0.25, comp=0.737`, `1634.9` Gauntlet Elo) and fired `[ANCHOR_REFRESH] detMean=0.81`. |
| `u201 → u268` (`28,911–34,526.5 s`) | Ranks 0 & 1 | **`u225`** (`2.13M` steps) hit `detS=0.88, detT=0.96, detD1=1.00, detEL=0.17, micro=0.79, comp=0.747` (`top_det_u225.pt`, later scoring `29.2% det` on `s19k` `Everlight`). `u250` fired `[ANCHOR_REFRESH] detMean=0.85`. At `upd=268` (`2,539,650` steps, `elapsed_s=34,231.24 s = 570.52 min >= max_wall_minutes=570.0`), Rank 0 saved & synced `latest.pt`, `metrics.jsonl`, and `sil_chunks.pt`; Kaggle exited cleanly with **`KernelWorkerStatus.COMPLETE`**. |

- **Operational Takeaway:** `v16` completed `268` updates vs `v15`'s `293` in the same `9.51 h` wall budget (`74.19` vs `80.94` effective `dec/s`) because `24`-game `DET_EVAL` `Everlight` (`2×` `v15`) and the `u150` `everlight: 0.35 → 0.45` curriculum ramp increased `FirstLight` inference load (`65.6 dec/s` in `u251–268`). Zero faults and zero truncations across `6,769` episodes.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 `v15 → v16` Config & Code Diff (`4e02636`) & Measured Impact

| Component | `v15` (`u1 → u293`, `b931ab6`) | `v16` (`u1 → u268`, `4e02636`) | Measured Impact in `v16` |
| :--- | :---: | :---: | :--- |
| **Stage-Centered Adv Norm** | Global `normalize_rollout_advantages` only (`normalize_adv=False`, `-0.107` SM bias) | **`center_stage_advantages` per stage (`slot`/`tile` `scale_std=True`, `float32` MPS-safe)** | **MOSTLY FIXED (P0-3 remains):** `pg_loss` dropped `+0.0536 → -0.0179`, `pg_r1 == 0.0000`, **but cross-tier pooling left `E[adv_slot \| EL] = -0.114`** |
| **Online `SIL` + `d1` `bc_aux`** | `128` `d0` + `32` `d1` static chunks (`aux: 0.025→0.010`, rose to `0.765`) | **`48` `d1` chunks + `80` `EL` / `48` `Mirror` `SIL` (`65%` `SIL`, `aux: 0.015→0.005`)** | **BROKEN (P0-1 & P0-2):** `48` `d1` chunks had **`0` spells** (`EQ` starved), and unfiltered `SIL` had **`25–26%` `p_slot<0.2`** (`aux=1.28`, `H_slot_multi→0.903`) |
| **Init / Anchor / `frozen_bc`** | `init=u599`, `anc=u599 (.02→.005)`, `fbc=u275 (.015→.005)` | **`init=v15_u293_ema`, `anc=u293 (.015→.003, ref@50)`, `fbc=v15_u125 (.005→.000)`** | **MIXED:** Unlocked `u100_best` (`37.5%` `EL s20k`, `41.7%` `EL` Hog mirror), but unblocked noisy-`SIL` drift in `u151–268` |
| **LR / Entropy / Curriculum** | `1.2e-4 → 3.5e-5` (`400u`), `ent_tl=0.0008`, `EL 0.30→0.35` | **`1.0e-4 → 5.0e-5` (`350u`), `ent_tl=0.0005`, `EL 0.35→0.45 @ u150`** | **MIXED:** `Brier` improved (`0.1817` `EL`), chaining rose (`7.99%→10.41%`), **but `u150` `EL 45%` cut `Scripted/d0` and hurt mirror (`6-17`)** |
| **`DET_EVAL` Gating & Top-K** | `12g` `EL`, hard `micro >= 0.785` (`u225` dropped!) | **`24g` `EL`, `best_el.pt`, soft micro penalty (`-0.10` if `<0.75`), `top_k=3`** | **FIXED:** Cleanly saved `u100` (`best_det`/`best_el`), `u75`, and `u225` (`top_det`) |

### 2.2 Full 9-Stage Training Telemetry (`metrics.jsonl`, `268` Updates) & `DET_EVAL` Milestones

| Stage (Updates) | `ΔSteps` | Dur (`s`) | Eff `sps` | Ep (`W%`) | `WR100` | `R / S / T0 / D1 / EL / SF` | `pg_loss` (`t / s / tl`) | `pPl` | `ch%` | `hT / hSm / hTl` | `bc / fbc` | `mir` | `aux` | `EV` | `vf / vo` | `pwB` | `kl (t / s / tl)` | `lr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Adapt (`1–25`)** | `236.6k` | `2,617` | `90.4` | `616 (59.6%)` | `.582` | `1.0/.67/.89/.96/.16/.51` | **`-.0203`** (`-.000/-.011/-.016`) | `.167` | `6.7%` | `.087/.776/1.98` | `.065/.266` | `.035` | `1.217` | `.943` | `.0094/.0708` | `.095` | `.00062/.00185/.00554` | `9.98e-5` |
| **2. Early Mid (`26–50`)** | `236.8k` | `3,034` | `78.1` | `636 (55.5%)` | `.555` | `1.0/.69/.88/.99/.16/.53` | **`-.0163`** (`-.000/-.008/-.013`) | `.164` | `6.8%` | `.099/.797/2.03` | `.148/.335` | `.037` | `1.216` | `.939` | `.0101/.0701` | `.094` | `.00059/.00158/.00600` | `9.86e-5` |
| **3. EL Climb (`51–75`)** | `237.1k` | `3,104` | `76.4` | `621 (56.5%)` | `.564` | `.98/.68/.88/.95/.20/`**`.59`** | **`-.0141`** (`+.001/-.006/-.014`) | `.167` | `8.3%` | `.101/.791/2.05` | `.171/.370` | `.041` | `1.095` | `.932` | `.0105/.0598` | `.087` | `.00056/.00173/.00697` | `9.62e-5` |
| **4. `u100` Peak (`76–100`)** | `237.4k` | `3,097` | `76.7` | `629 (56.4%)` | `.575` | `.98/.67/.88/.95/.19/.53` | **`-.0127`** (`+.000/-.007/-.011`) | `.164` | `9.1%` | `.112/.807/1.99` | `.262/.441` | `.042` | `1.159` | `.941` | `.0099/.0634` | `.069` | `.00073/.00175/.00537` | `9.27e-5` |
| **5. Post-Anc1 (`101–125`)** | `237.9k` | `3,138` | `75.8` | `637 (55.4%)` | `.554` | `.98/.70/.84/.95/.20/.45` | **`-.0196`** (`+.000/-.010/-.017`) | `.159` | `9.5%` | `.115/.805/2.14` | `.264/.498` | `.036` | `1.282` | `.934` | `.0108/.0697` | `.099` | `.00069/.00149/.00508` | `8.83e-5` |
| **6. Mid Dip (`126–150`)** | `237.5k` | `3,176` | `74.8` | `620 (51.8%)` | `.517` | `1.0/.72/.86/.95/`**`.13`**`/.44` | **`-.0182`** (`-.001/-.008/-.015`) | `.166` | `9.5%` | `.118/.842/2.01` | `.275/.486` | `.036` | `1.248` | `.947` | `.0088/.0744` | `.091` | `.00056/.00141/.00438` | `8.33e-5` |
| **7. Pre-Ramp (`151–200`)** | `473.0k` | `6,680` | `70.8` | `1269 (48.1%)` | `.481` | `1.0/.64/.90/.96/.19/`**`.43`** | **`-.0176`** (`-.000/-.010/-.013`) | `.178` | `11.5%` | `.120/.829/2.17` | `.283/.489` | `.031` | `1.271` | `.934` | `.0106/.0670` | `.099` | `.00054/.00132/.00371` | `7.50e-5` |
| **8. EL 45% E (`201–250`)** | `472.8k` | `6,790` | `69.6` | `1280 (50.1%)` | `.500` | `1.0/.71/.87/.97/.16/.53` | **`-.0207`** (`+.000/-.011/-.017`) | `.175` | `14.2%` | `.130/.833/2.18` | `.318/.529` | `.030` | `1.442` | `.944` | `.0098/.0687` | `.078` | `.00043/.00109/.00344` | `6.42e-5` |
| **9. EL 45% L (`251–268`)** | `170.4k` | `2,598` | `65.6` | `461 (45.3%)` | `.459` | `1.0/.77/.89/.92/.17/.44` | **`-.0204`** (`-.001/-.010/-.015`) | `.176` | **`15.9%`** | `.121/`**`.856`**`/1.94` | `.306/.564` | `.035` | **`1.562`** | `.939` | `.0106/.0681` | `.088` | `.00037/.00092/.00291` | `5.79e-5` |

*(Run-wide telemetry: `policy_loss` mean `-0.01794`, median `-0.01872`, min `-0.05353` at `u120`, max `+0.00995` at `u105`; `pg_type` mean `-0.00012`, `pg_slot` mean `-0.00905`, `pg_tile` mean `-0.01462`; `wr100_everlight` [`u10..268`]: min `0.050` at `u145`, max `0.260` at `u91`, mean `0.174`; `wr100_self_snapshot` [`u10..268`]: min `0.370` at `u266`, max `0.650` at `u59`, mean `0.494`; `bc_aux_loss` min `0.703` at `u66`, max `2.190` at `u203`, mean `1.284`; `h_slot_multi` min `0.719` at `u2`, max `0.903` at `u250`; `h_tile` min `1.876` at `u142`, max `2.390` at `u218`; cumulative chaining `7,339 / 70,511 = 10.41%`.)*

#### 25-Update `DET_EVAL` Milestones (`u1 → u268`)

| Update | `env_steps` | `WR100` | `WR_S / T0 / D1 / EL / SF` | `DET_EVAL` (`S / T0 / D1 / EL` · `mic` · `comp`) | `pg_loss` (`t / s / tl`) | `bc_kl` (`coef`) | `fbc_kl` (`coef`) | `aux` (`coef`) | `EV` | `vf / vo` | `kl (t / s / tl)` (`clip_tl`) | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `9,467` | `.333` | `—` | `—` | `-.0353` (`-.000/-.020/-.025`) | `.004 (.015)` | `.224 (.005)` | `.856 (.015)` | `.967` | `.0041 / .0982` | `.00093/.00471/.01662 (.117)` | `1.00e-4` |
| **`25`** | `236,610` | **`.620`** | `.73 / .91 / .99 / .10 / .56` | `0.75 / 0.83 / 1.00 / 0.12 · 22/28 · 0.696` | `-.0180` (`-.000/-.009/-.014`) | `.108 (.014)` | `.291 (.005)` | `1.379 (.014)` | `.946` | `.0091 / .0698` | `.00044/.00225/.00488 (.047)` | `9.94e-5` |
| **`50`** | `473,443` | `.600` | `.68 / .87 / .99 / .16 / .58` | `0.75 / 0.96 / 1.00 / 0.17 · 21/28 · 0.720` | `-.0156` (`-.004/-.005/-.011`) | `.183 (.013)` | `.360 (.004)` | `1.418 (.014)` | `.949` | `.0081 / .0722` | `.00046/.00122/.00692 (.039)` | `9.76e-5` |
| **`75`** | `710,528` | `.590` | `.68 / .90 / .93 / .15 / .53` | **`0.92`** `/ 0.92 / 0.92 / 0.25 · 22/28 · 0.754` | `+.0010` (`+.012/-.001/-.018`) | `.183 (.012)` | `.398 (.004)` | `1.003 (.013)` | `.947` | `.0090 / .0645` | `.00069/.00164/.00574 (.060)` | `9.47e-5` |
| **`100` (`best`)** | `947,972` | `.500` | `.66 / .87 / .97 / .13 / .45` | `0.71 / 0.96 / 1.00 /` **`0.38`** `· 21/28 ·` **`0.772`** | `-.0001` (`-.000/+.002/-.002`) | `.279 (.012)` | `.465 (.004)` | `1.153 (.012)` | `.946` | `.0109 / .0864` | `.00050/.00196/.00376 (.043)` | `9.07e-5` |
| **`125`** | `1,185,911` | `.540` | `.73 / .83 / .95 / .19 / .44` | `0.79 / 0.96 / 1.00 / 0.21 · 21/28 · 0.738` | `+.0048` (`+.007/+.005/-.013`) | `.326 (.011)` | `.558 (.003)` | `1.055 (.011)` | `.940` | `.0114 / .0868` | `.00119/.00113/.00755 (.068)` | `8.60e-5` |
| **`150`** | `1,423,390` | `.560` | `.68 / .89 / .96 /` **`.07`** `/.45` | `0.75 / 0.96 / 0.83 / 0.21 · 22/28 · 0.706` | `+.0070` (`+.007/+.003/-.005`) | `.252 (.010)` | `.437 (.003)` | `1.321 (.011)` | `.944` | `.0099 / .0755` | `.00040/.00108/.00418 (.044)` | `8.07e-5` |
| **`175`** | `1,660,201` | `.530` | `.65 / .91 / .97 / .22 / .46` | `0.83 / 0.92 / 0.92 / 0.12 · 22/28 · 0.706` | `-.0219` (`+.001/-.015/-.014`) | `.326 (.009)` | `.522 (.003)` | `1.135 (.010)` | `.932` | `.0105 / .0763` | `.00061/.00103/.00342 (.035)` | `7.51e-5` |
| **`200`** | `1,896,408` | `.530` | `.65 / .88 / .97 / .17 / .45` | `0.67 / 0.96 / 1.00 / 0.25 · 22/28 · 0.737` | `-.0169` (`-.002/-.011/-.008`) | `.295 (.008)` | `.482 (.002)` | **`1.743`** `(.009)` | `.919` | `.0127 / .0635` | `.00032/.00114/.00267 (.025)` | `6.95e-5` |
| **`225`** | `2,132,510` | `.480` | `.71 / .86 / .97 / .17 / .49` | `0.88 / 0.96 / 1.00 / 0.17 · 22/28 · 0.747` | `-.0038` (`+.011/-.004/-.017`) | `.298 (.007)` | `.491 (.002)` | `1.408 (.009)` | **`.961`** | `.0076 / .0496` | `.00041/.00112/.00240 (.026)` | `6.42e-5` |
| **`250`** | `2,369,235` | `.550` | `.78 / .85 / .96 / .19 / .53` | `0.79 / 0.92 / 1.00 / 0.21 · 22/28 · 0.739` | `-.0246` (`-.001/-.012/-.019`) | `.368 (.006)` | `.583 (.001)` | `1.389 (.008)` | `.959` | `.0070 / .0714` | `.00027/.00075/.00351 (.031)` | `5.95e-5` |
| **`268`** | `2,539,650` | **`.450`** | `.74 / .89 / .88 / .14 /` **`.38`** | `0.79 / 0.92 / 1.00 / 0.21 · 22/28 · 0.739` | `-.0071` (`+.004/-.004/-.011`) | `.316 (.006)` | `.582 (.001)` | `1.693 (.007)` | `.958` | `.0091 / .0595` | `.00038/.00051/.00205 (.021)` | `5.65e-5` |

### 2.3 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Benchmark

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `seed_base=10_000`, `0` faults):

| Checkpoint (Mode) | `Random` (24g, `cd`) | `Scripted` (24g, `cd`) | `Search d=0` (24g, `cd`) | `Search d=1` (12g, `cd`) | `@10` Wait / Tot | `p_win` Mean (`S / T0 / D1`) | `p_win` Brier (`S / T0 / D1`) | Anchored Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v15_u293_ema` (`det`)** *(ref)* | `95.8% (+2.54)` | **`83.3% (+1.13)`** | **`95.8% (+1.33)`** | **`100.0% (+1.75)`** | `0/0 (0.0%)` | `.718 / .730 / .789` | `.137 / .124 / .087` | **`1650.3`** |
| **`v16_u75_top` (`det`)** | `95.8% (+2.46)` | `79.2% (+1.08)` | `79.2% (+0.96)` | **`100.0% (+1.92)`** | `6/7 (85.7%)` | `.650 / .681 / .790` | `.175 / .181 / .081` | `1515.4` |
| **`v16_u100_best` (`det`)** | `95.8% (+2.33)` | `66.7% (+0.62)` | `91.7% (+1.25)` | **`100.0% (+2.17)`** | `5/5 (100.0%)` | `.672 / .726 / .834` | `.235 / .137 / .061` | `1515.4` |
| **`v16_u100_best` (`sto`)** | `100.0% (+1.96)` | `79.2% (+0.88)` | `83.3% (+1.08)` | **`100.0% (+2.17)`** | **`0/0 (0.0%)`** | `.684 / .693 / .870` | `.155 / .121 / .043` | `1557.5` |
| **`v16_u100_best` (`mir`)** | `100.0% (+2.58)` | `79.2% (+0.96)` | `91.7% (+1.62)` | `91.7% (+2.08)` | `5/5 (100.0%)` | `.710 / .735 / .853` | `.209 / .123 / .092` | `1580.9` |
| **`v16_u200_ema` (`det`)** | `100.0% (+2.58)` | `79.2% (+1.17)` | **`95.8% (+1.38)`** | **`100.0% (+2.17)`** | **`0/0 (0.0%)`** | `.696 / .726 / .798` | `.161 / .125 / .092` | **`1634.9`** |
| **`v16_u225_top` (`det`)** | `100.0% (+2.62)` | `70.8% (+1.04)` | `91.7% (+1.50)` | **`100.0% (+1.83)`** | **`0/0 (0.0%)`** | `.675 / .677 / .814` | `.153 / .161 / .074` | `1557.5` |
| **`v16_u268_raw` (`det`)** | `100.0% (+2.62)` | `70.8% (+0.96)` | `91.7% (+1.50)` | **`100.0% (+1.42)`** | **`0/0 (0.0%)`** | `.585 / .659 / .738` | `.191 / .190 / .131` | `1557.5` |
| **`v16_u268_ema` (`det`)** | `95.8% (+2.42)` | `70.8% (+0.79)` | **`95.8% (+1.54)`** | `91.7% (+1.58)` | **`0/0 (0.0%)`** | `.602 / .699 / .733` | `.179 / .162 / .107` | `1535.7` |
| **`v16_u268_ema` (`sto`)** | `100.0% (+2.54)` | `75.0% (+0.71)` | `83.3% (+0.92)` | `91.7% (+1.25)` | **`0/0 (0.0%)`** | `.641 / .561 / .720` | `.178 / .238 / .122` | `1515.4` |
| **`v16_u268_ema` (`mir`)** | `100.0% (+2.46)` | `75.0% (+1.04)` | `87.5% (+1.38)` | **`100.0% (+1.67)`** | **`0/0 (0.0%)`** | `.577 / .635 / .816` | `.208 / .193 / .073` | `1557.5` |

### 2.4 24-Game `Everlight v15` Progression, Stochastic Parity & Hog Mirror Forensics

Evaluated via `FirstLightBatchedPolicyOpponent` (`seed_base=19_000`, `24` games each, `0` faults, plus `s=20k` `DET_EVAL` repro):

| Matchup (`24` Games Each) | WR (`W-L-D`) | Crown Diff | Avg Len | `c/g` (Own / Opp) | `ab/g` (Own / Opp) | `EQ / Log` (24g) | `p_win` (`Brier`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v15_u125_best det` vs `EL det`** *(ref)* | `25.0%` (`6-17-1`) | `-1.04` | `169.6s` | `31.4 / 21.7` | `5.1 / 0.3` | `23 / 16` | `0.459 (0.2767)` |
| **`v15_u293_ema det` vs `EL det`** *(ref)* | `12.5%` (`3-21-0`) | `-1.29` | `167.6s` | `31.4 / 23.0` | `6.4 / 0.3` | `14 / 18` | `0.459 (0.2449)` |
| **`v15_u293_ema sto` vs `EL det`** *(ref)* | `16.7%` (`4-19-1`) | `-1.38` | `163.7s` | `30.5 / 21.5` | `5.9 / 0.2` | `27 / 34` | `0.459 (0.2390)` |
| **`v15_u293_ema det` (`Hog 2.6 EQ`)** *(ref)* | `37.5%` (`9-15-0`) | `-0.25` | `177.7s` | `32.6 / 28.0` | `5.0 / 1.1` | `5 / 4` | `0.428 (0.2114)` |
| **`v16_u75_top det` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.38` | `176.7s` | `32.7 / 23.2` | `6.2 / 0.1` | `8 / 9` | `0.424 (0.2317)` |
| **`v16_u100_best det` vs `EL det`** | `25.0%` (`6-18-0`) | `-1.08` | `154.8s` | `27.4 / 18.2` | `4.3 / 0.3` | **`2 / 13`** | `0.510 (0.2784)` |
| **`v16_u100_best mir` vs `EL det`** | **`33.3%`** (`8-16-0`) | **`-0.88`** | `158.4s` | `28.7 / 19.0` | `4.8 / 0.0` | **`4 / 11`** | `0.510 (0.2527)` |
| **`v16_u100_best mir` vs `EL det` (`s20k` repro)** | **`37.5%`** (`9-15-0`) | **`-0.71`** | `158.0s` | `28.6 / 18.3` | `4.5 / 0.3` | **`2 / 6`** | `0.472 (0.2121)` |
| **`v16_u100_best sto` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.75` | `162.7s` | `30.2 / 21.2` | `5.5 / 0.5` | `25 / 46` | `0.420 (0.2316)` |
| **`v16_u100_best sto` vs `EL sto`** | `8.3%` (`2-22-0`) | `-1.75` | `166.2s` | `30.3 / 23.2` | `5.6 / 0.1` | `22 / 34` | `0.439 (0.2432)` |
| **`v16_u200_ema det` vs `EL det`** | `8.3%` (`2-22-0`) | `-1.46` | `161.5s` | `29.5 / 20.9` | `4.7 / 0.2` | **`3 / 21`** | `0.422 (0.2453)` |
| **`v16_u225_top det` vs `EL det`** | **`29.2%`** (`7-17-0`) | `-1.21` | `158.5s` | `29.0 / 20.6` | `4.8 / 0.3` | `7 / 29` | `0.451 (0.2028)` |
| **`v16_u268_raw det` vs `EL det`** | `25.0%` (`6-18-0`) | `-1.04` | `171.6s` | `33.1 / 22.2` | `4.4 / 0.4` | `8 / 41` | `0.360 (0.1952)` |
| **`v16_u268_ema det` vs `EL det`** | `20.8%` (`5-19-0`) | `-1.00` | `168.1s` | `31.0 / 21.0` | `3.9 / 0.4` | `9 / 26` | `0.390 (`**`0.1817`**`)` |
| **`v16_u268_ema mir` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.33` | `165.5s` | `30.5 / 20.9` | `4.4 / 0.3` | `4 / 22` | `0.343 (0.2236)` |
| **`v16_u268_ema sto` vs `EL det`** | **`25.0%`** (`6-18-0`) | `-1.08` | `160.0s` | `29.9 / 20.6` | `5.0 / 0.0` | `23 / 53` | `0.419 (0.2487)` |
| **`v16_u268_ema sto` vs `EL sto`** | `16.7%` (`4-20-0`) | `-1.38` | `162.1s` | `30.9 / 23.3` | `4.6 / 0.3` | `24 / 59` | `0.375 (`**`0.1736`**`)` |
| **`v16_u100_best det` (`Hog 2.6 EQ`)** | **`41.7%`** (`10-14-0`) | **`-0.08`** | `176.6s` | `32.6 / 28.7` | `4.6 / 0.7` | **`0 / 3`** | `0.458 (0.2198)` |
| **`v16_u268_ema det` (`Hog 2.6 EQ`)** | **`12.5%`** (`3-21-0`) | **`-1.12`** | `185.7s` | `35.6 / 32.4` | `3.7 / 1.4` | **`0 / 21`** | `0.302 (`**`0.1732`**`)` |

- **Per-Deck & Card-Usage Pattern vs `Everlight v15` (`24` Meta Decks):**
  - `v16_u100_best` (`mir s19k`: `log_bait_classic`, `miner_poison`, `royal_hogs_eq`, `mortar_bait`, `egiant_control`, `giant_skeleton_clone`, `lumberloon_freeze`, `miner_wb_magic_archer`; `s20k`: `hog_26_musk`, `xbow_30`, `log_bait_classic`, `splashyard`, `drill_cycle`, `balloon_cycle`, `giant_graveyard`, `egolem_battle_healer`, `miner_wb_magic_archer`) won `33–37.5%` on unit spacing despite casting only **`EQ=2..4`** across 24 games!
  - `v16_u225_top det` (`7-17-0`) beat heavy/meta archetypes including `pekka_bridge_spam`, `xbow_30`, `hog_26_musk`, `miner_poison`, `royal_hogs_eq`, `egiant_control`, `drill_cycle`, and `v16_u268_raw det` beat `royal_giant` (`6-18-0`), while `v16_u268_ema sto` (`6-18-0`, `EQ=23, Log=53`) beat `xbow_30`, `miner_poison`, `royal_hogs_eq`, `pekka_bridge_spam`, `egiant_control`, `miner_wb_magic_archer`.
  - In **Hog 2.6 EQ Mirror**, `v16_u100_best det` surged to **`41.7%` (`10-14-0, cd=-0.08`)** with `0 EQ / 3 Log` (losing by just `0.08` crowns/game while ignoring spells), whereas `v16_u268_ema det` over-corrected `Log` (`21`) at the expense of Hog-mirror macro and crashed to **`12.5%` (`3-21-0, cd=-1.12`)**.

### 2.5 28 Deterministic Tactical Micro-Tests & Failing-Drill Logit Forensics

| Category (Drills) | `v15_u293_ema` (`det / sto / mir`) | `v16_u75_top` (`det / sto / mir`) | `v16_u100_best` (`det / sto / mir`) | `v16_u200_ema` (`det / sto / mir`) | `v16_u225_top` (`det / sto / mir`) | `v16_u268_raw` (`det / sto / mir`) | `v16_u268_ema` (`det / sto / mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `3 / 4 / 3` | **`4 / 3 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 3 / 4`** |
| `B_barb_barrel` (4) | `3 / 3 / 3` | `3 / 3 / 3` | `2 / 2 / 2` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` |
| `C_skeletons_micro` (4) | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 3 / 4`** |
| `D_evo_king_discipline` (3) | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 3 / 2` | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 3 / 2` | `2 / 2 / 2` |
| `E_espirit_reset` (3) | **`3 / 3 / 3`** | **`3 / 3 / 3`** | **`3 / 3 / 3`** | **`3 / 3 / 3`** | **`3 / 3 / 3`** | **`3 / 3 / 3`** | **`3 / 3 / 3`** |
| `F_hog_eq_offense` (4) | `3 / 2 / 3` | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 3 / 2` | **`1 / 2 / 1`** | **`1 / 2 / 1`** |
| `G_mighty_miner_post2025` (4) | `3 / 3 / 3` | `3 / 4 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` |
| `H_dual_ability_economy` (2) | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` |
| **Total (28)** | `22 / 22 / 22` | `22 / 22 / 22` | `21 / 21 / 21` | `22 / 22 / 22` | `22 /` **`23`** `/ 22` | `21 /` **`23`** `/ 21` | `21 / 20 / 21` |

- **Failing-Drill Logit Forensics (`v16_u100_best`, `v16_u225_top`, `v16_u268_ema` `det`):**
  - `cannon_pull_hog_center` (**FIXED across all `v16` `det`/`mir`**): Restored `A_anti_eq_cannon` to **`4/4`** everywhere (`3/4` at `v15_u293_ema`).
  - `barb_barrel_vs_goblin_gang` (**Transiently regressed at `u100_best`**, fixed at `u200+`): At `u100_best` `t=0`, `BarbLog` (`-1.462`) lost to `Skeletons` (`+0.880`, `P=0.806`).
  - `eq_hit_cannon_and_tower` (**NEW persistent failure across all `v16`!**): Passed in `v15_u293_ema`, failed in every `v16` checkpoint! At `t=0`, `Earthquake` `P=0.017` (`-4.23` at `u100`), `0.008` (`-7.09` at `u225`), `0.025` (`-4.52` at `u268_ema`), losing heavily to `MightyMiner` (`P=0.56–0.77`) and `Cannon` (`P=0.20–0.36`).
  - `hog_bridge_punish_open_lane` (**Regressed at `u268`**): `u268_ema` waited at `t=0` (`pPl=0.491`, `act=0`) and `t=2` (`pPl=0.472`, `act=0`, even with `HogRider` `P=0.839`), dealing only `317 < 500` damage.
  - `eq_spell_finish_low_tower` (**Worsened vs `v15`**): `Earthquake` dropped from `P=0.045` (`v15_u293`) to `P=0.010` (`u225`, `EQ -2.37` vs `Sk +2.07`) and `0.028` (`u268_ema`, `t=2`: `EQ -11.13` vs `ES -6.45`!).
  - `evo_cannon_barrage_defense` (**Worsened vs `v15`**): `Cannon` dropped from `P=0.492` (`v15_u293`) to `0.166` (`u225`, `Cannon -4.10` vs `MM -2.49`) and `0.181` (`u268_ema`, `Cannon -2.35` vs `MM -0.85`).
  - `barb_barrel_vs_goblin_barrel`, `mighty_miner_latest_copy_ability_retarget`, `dual_ability_champion_plus_hero_control`: Persistent `v15` failures (`EQ 0.55 > Log 0.44` on Goblin Barrel; `x1=4784, x2=4274`; `ab0=False, ab1=False`).

### 2.6 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24` Games Each, `max_ticks=6000`, `seed_base=15_000`, `0` Faults)

| Matchup | Mode | WR (`W-L-D-T`) | Score Rate | Crown Diff | Avg Len | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v16_u100_best` vs `v15_u293_ema`** | `det` | `41.7%` (`10-11-0-3`) | `47.6%` | **`+0.042`** | `201.7s` | Dead-even (`+0.042` cd edge) at peak before noisy `SIL` eroded mirror |
| **`v16_u225_top` vs `v15_u293_ema`** | `det` | `41.7%` (`10-13-0-1`) | `43.5%` | `-0.292` | `196.0s` | Clear `-0.292` cd erosion by `u225` |
| **`v16_u268_ema` vs `v15_u293_ema`** | `det` | **`25.0%` (`6-17-0-1`)** | **`26.1%`** | **`-0.583`** | `205.3s` | **Severe Hog-mirror collapse (`6-17`)** under noisy `SIL` + `45%` `EL` |
| **`v16_u268_ema` vs `v15_u293_ema`** | `sto` | `33.3%` (`8-13-0-3`) | `38.1%` | `-0.292` | `211.7s` | Better in `sto` (`EQ=37, Log=76`) than `det`, still loses cleanly |
| **`v16_u268_ema` vs `v16_u100_best`** | `det` | `45.8%` (`11-11-0-2`) | `50.0%` | `+0.083` | `206.0s` | Even against `u100` (`u268` casts `EQ=8, Log=25`) |
| **`v16_u268_ema` vs `v16_u225_top`** | `det` | `37.5%` (`9-13-0-2`) | `40.9%` | `-0.167` | `217.8s` | `u268` regressed even relative to `u225` |

---

## 3. Stage-by-Stage Learning Narrative (`Stage 0 → Stage 9`) & Fixed-Probe Forensics

### 3.1 Fixed 400-Step Probe (`seed=7777`, Driver: `v16_u268_ema`) & Live 300-Play `ScriptedBot` Rollouts (`seed=3333`)

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent, tile_H`) on Shared 400-Step Probe

| Card (`Hog 2.6 EQ`) | `v15_u293_ema` | `v16_u75_top` | `v16_u100_best` | `v16_u200_ema` | `v16_u225_top` | `v16_u268_raw` | `v16_u268_ema` | Trend (`v15_u293 → v16_u268`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HogRider`** | `.573 (+1.3, 0.48)` | `.508 (+1.1, 0.56)` | `.512 (+1.2, 0.54)` | `.516 (+1.1, 0.59)` | `.527 (+1.2, 0.59)` | `.426 (+0.8, 0.62)` | **`.472 (+0.9, 0.60)`** | More selective bridge pressure (`0.57 → 0.47`) |
| **`Firecracker`** | `.343 (+0.3, 1.72)` | `.352 (+0.4, 1.65)` | `.373 (+0.4, 1.78)` | `.328 (+0.2, 1.76)` | `.322 (+0.2, 1.82)` | `.316 (+0.2, 1.92)` | `.311 (+0.2, 1.94)` | Slightly wider tile spread (`1.72 → 1.94`) |
| **`Cannon`** | `.243 (-0.0, 1.18)` | `.248 (-0.0, 1.12)` | `.254 (-0.0, 1.23)` | `.257 (-0.1, 1.17)` | `.262 (-0.1, 1.17)` | `.250 (-0.3, 1.25)` | **`.272 (-0.1, 1.25)`** | Steady defensive anchor (`0.243 → 0.272`) |
| **`Skeletons`** | `.534 (+0.8, 1.69)` | `.583 (+1.0, 1.65)` | `.612 (+1.3, 1.73)` | `.575 (+1.0, 1.98)` | `.562 (+1.0, 2.10)` | `.578 (+0.9, 1.89)` | `.555 (+0.9, 1.97)` | Spiked at `u100` (`0.612`), settled `0.555` |
| **`ElectroSpirit`** | `.567 (+0.1, 2.44)` | `.518 (+0.0, 2.35)` | `.521 (+0.0, 2.23)` | `.499 (-0.0, 2.56)` | `.501 (+0.0, 2.54)` | `.507 (+0.0, 2.24)` | `.504 (+0.0, 2.12)` | Stable `1`-elixir cycle |
| **`Earthquake`** | `.267 (-0.4, 1.73)` | `.238 (-0.5, 2.13)` | **`.218 (-0.6, 2.09)`** | `.221 (-0.5, 1.55)` | `.214 (-0.6, 1.60)` | `.226 (-0.5, 1.49)` | **`.226 (-0.5, 1.48)`** | **Depressed (`0.267 → 0.214–0.226`, `-0.5` cent)** |
| **`BarbLog`** | `.162 (-0.6, 1.57)` | `.195 (-0.5, 1.69)` | `.195 (-0.5, 1.70)` | `.223 (-0.4, 2.18)` | `.230 (-0.3, 2.23)` | **`.257 (-0.2, 1.73)`** | **`.242 (-0.3, 1.77)`** | **Climbed `+50%` (`0.162 → 0.242`) via `SIL`** |
| **`MightyMiner`** | `.689 (+2.3, 1.31)` | `.690 (+2.4, 1.37)` | `.659 (+2.2, 1.41)` | `.677 (+2.3, 1.33)` | `.684 (+2.4, 1.41)` | `.665 (+2.2, 1.26)` | `.657 (+2.2, 1.34)` | Strong dominant tank priority (`+2.2..+2.4`) |

#### Shared Probe (`P(PLAY)`, Spatial Decomposition, Raw Logit Mean, Mirror TV) & Live 300-Play `ScriptedBot` Rollouts

| Checkpoint | `[0,3) / [3,5) / [5,7) / [7,9)` | `ab0` | `conv / prior / tot std` | `top1 / H_tl` | `raw_sl_mean ± std` | `mir_tv (T / S / Tl)` | Live `det` (`Hog/FC/Can/Sk/ES/EQ/Log/MM`) | `Left%` | Live `sto` (`EQ / Log`) | `AB0` (`tot / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **`v15_u293_ema`** | `.099 / .239 / .248 / .391` | `.086` | `2.48 / 2.59 / 3.25` | `.545 / 1.50` | `-0.11 ± 0.84` | `(.0067, .0125, .1104)` | `30 / 37 / 36 / 57 / 54 /` **`21 / 17`** `/ 48` | `55.3%` | `29 / 33` | `79 / 18.9 / 7.6%` |
| **`v16_u75_top`** | `.097 / .247 / .079 / .300` | `.067` | `2.41 / 2.72 / 3.31` | `.505 / 1.63` | `-0.04 ± 0.77` | `(.0065, .0107, .1106)` | `26 / 44 / 36 / 56 / 54 / 20 / 17 / 47` | `47.7%` | `23 / 25` | `70 / 19.0 / 4.3%` |
| **`v16_u100_best`** | `.098 / .238 / .074 /` **`.125`** | `.078` | `2.35 / 2.75 / 3.21` | `.503 / 1.66` | **`-0.33 ± 0.76`** | `(.0082, .0113, .1111)` | `30 / 54 / 44 / 60 / 54 /` **`5 / 1`** `/ 52` | `55.7%` | `17 / 15` | `68 / 19.6 / 2.9%` |
| **`v16_u200_ema`** | `.098 / .264 / .330 / .226` | `.065` | `2.17 / 2.84 / 3.23` | `.505 / 1.65` | `+0.19 ± 0.64` | `(.0085, .0134, .1061)` | `29 / 38 / 40 / 58 / 50 / 14 / 21 / 50` | `49.0%` | `22 / 25` | `68 / 19.3 / 4.4%` |
| **`v16_u225_top`** | `.098 / .263 / .238 / .209` | `.073` | `2.13 / 2.78 / 3.19` | `.498 / 1.70` | `+0.36 ± 0.64` | `(.0087, .0135,` **`.0993`**`)` | `29 / 40 / 42 / 59 / 51 / 12 / 18 / 49` | `54.7%` | `14 / 30` | `58 / 19.7 /` **`0.0%`** |
| **`v16_u268_raw`** | `.095 / .243 / .157 / .181` | `.058` | `2.36 / 2.70 / 3.26` | `.524 / 1.54` | `+0.64 ± 0.52` | `(.0084, .0130, .1361)` | `32 / 43 / 40 / 56 / 52 / 14 / 10 / 53` | `50.7%` | `25 / 27` | `59 / 19.8 /` **`0.0%`** |
| **`v16_u268_ema`** | `.094 / .243 / .171 / .198` | `.063` | `2.33 / 2.69 / 3.26` | `.526 / 1.56` | **`+0.57 ± 0.55`** | `(.0088, .0133, .1131)` | `28 / 48 / 44 / 57 / 56 /` **`7 / 10`** `/ 50` | `54.7%` | `23 / 21` | `53 / 19.9 / 3.8%` |

*(Notice how `raw_slot_logits std` compressed monotonically from `0.84` [`v15_u293`] → `0.55` [`v16_u268_ema`] / `0.52` [`u268_raw`] under noisy `SIL` + `slot_uniform_kl_coef=0.015`, explaining why `h_slot_multi` inflated `0.776 → 0.867–0.903` while `det` spells collapsed!)*

### 3.2 What the Model Learned & Did in Each Stage (`Stage 0 → Stage 9`)

1. **Stage 0 — Initialization & Data Defect (`u0`):** Warm-started from `v15_u293_ema` (`1650.3` Elo), `anchor = v15_u293_ema`, `frozen_bc = v15_u125_best` (`0.005→0.000`), `snapshot_pool = [v14b_u599, v15_u125_best, v15_u293]`, fresh cosine `lr = 1.0e-4 → 5.0e-5`, and `48` `SearchTeacher(d=1)` chunks (`bc_aux_chunks_v16_d1.pt`). **Fatal hidden flaw:** those `48` `d1` chunks contained **`0` spells** (`0 EQ, 0 BarbLog`), leaving `bc_aux` with zero teacher spell anchor once `v14`'s `d0` chunks were removed.
2. **Stage 1 — Immediate Anti-PLAY Bias Cure & `SIL` Ingestion (`u1 → u25`, `0 → 236.6k` steps):** Stage-centered advantage normalization instantly flipped `policy_loss` from `v15`'s `+0.05..+0.30` to **`-0.0203`** (`pg_type=-0.0004, pg_slot=-0.0089, pg_tile=-0.0144`), fixing `cannon_pull_hog_center` (`A_anti_eq_cannon` → `4/4`). Meanwhile, `SIL` rapidly populated (`46/48` chunks by `u25`) and `bc_aux_loss` surged `0.856 → 1.379` as the policy was forced to fit stochastic exploratory plays in won `Everlight`/`Mirror` trajectories.
3. **Stage 2 — `SIL` Pool Saturation & First Anchor Refresh (`u26 → u50`, `236.6k → 473.4k` steps):** `SIL` saturated at `80/48`, `detT` climbed to `0.96`, `detD1` held `1.00`, `wr100_everlight` rose `0.10 → 0.16`, and `u50` fired `[ANCHOR_REFRESH] detMean=0.85`.
4. **Stage 3 — Peak Self-Play Mirror & Strong Gauntlet (`u51 → u75`, `473.4k → 710.5k` steps):** `wr100_self_snapshot` peaked at **`0.59` stage mean (`0.65` at `u59`)**. `u75_top` hit `detS=0.92, detT=0.92, detD1=0.92, detEL=0.25, comp=0.754` with balanced `det300` spells (`EQ=20, Log=17`), though `5/7` `@10` elixir freezes appeared transiently in Gauntlet.
5. **Stage 4 — `Everlight` Breakthrough at `u100` Amid Spell Collapse (`u76 → u100`, `710.5k → 948.0k` steps):** `wr100_everlight` reached its run peak **`0.260` at `u91`**. At `u100`, `best_det.pt` / `best_el.pt` achieved **`37.5%` (`9-15-0, cd=-0.71`)** on `s20k` `Everlight` Meta, **`33.3% mir` (`8-16-0, cd=-0.88`)** on `s19k` `Everlight` Meta, **`41.7%` (`10-14-0, cd=-0.08`)** vs `Everlight` Hog Mirror, and `10-11-0 (cd=+0.042)` H2H vs `v15_u293_ema` — **yet** `det300` spells crashed (`EQ=5, Log=1`) and `P(PLAY | [7,9))` dipped to `0.125` (`@10` `5/5` waits) because `d1` chunks had 0 spells while `SIL` NLLs (`2.54` EL / `3.00` Mirror) hadn't yet pulled `BarbLog` back up.
6. **Stage 5 — Early Noisy-`SIL` Entropy Drift (`u101 → u125`, `948.0k → 1.19M` steps):** After `u100` `[ANCHOR_REFRESH]`, `h_tile` jumped `1.99 → 2.14`, `wr100_self_snapshot` fell `0.53 → 0.45` (`0.44` at `u125`), and `detEL` slipped `0.38 → 0.21` (`approx_kl` spiked briefly to `0.00119` at `u125`).
7. **Stage 6 — Mid-Run Trough (`u126 → u150`, `1.19M → 1.42M` steps):** `wr100_everlight` hit its run low **`0.050` at `u145`** (`0.13` stage mean), `train_wr` slipped to `51.8%`, `h_slot_multi` jumped `0.805 → 0.842`, and `u150` triggered `[ANCHOR_REFRESH] detMean=0.85` right as the curriculum stepped `everlight: 0.35 → 0.45`.
8. **Stage 7 — `Everlight 45%` Shock, Chaining Surge & `u200` Elo Peak (`u151 → u200`, `1.42M → 1.90M` steps):** Cutting `Scripted`/`d0` (`10%/15% → 5%/10%`) dropped `train_wr` to `48.1%` and `wr100_self_snapshot` to its stage trough (`0.43`). At the same time, intra-window chaining jumped `9.5% → 11.5%`, `BarbLog` recovered (`det300: 21`, `EL: 21`), `@10` elixir freezes dropped permanently to **`0/0` (`0.00%`)**, and `u200_ema` hit `v16`'s highest Gauntlet Elo (**`1634.9`**, `100% R / 95.8% D0 / 100% D1`). However, `h_tile` spiked to **`2.38`** (`bc_aux_loss=1.74`) and `u200_ema` dipped to `8.3%` vs `Everlight` Meta.
9. **Stage 8 — `u225` Balanced Recovery vs Peak `SIL` NLL (`u201 → u250`, `1.90M → 2.37M` steps):** Chaining climbed to `14.2%`, `v16_u225_top` achieved **`29.2% det` vs `Everlight` Meta (`Brier=0.2028`)**, `<0.10` `mir_tv_tile` (**`0.0993`**), `22/28 det / 23/28 sto` micro-tests, and `0.0%` `AB0` own-side waste — yet `bc_aux_loss` hit its run max **`2.190` (`u203`)**, `h_tile` peaked at **`2.390` (`u218`)**, and `h_slot_multi` peaked at **`0.903` (`u250`)**.
10. **Stage 9 — Late-Stage `SIL` Overfitting, Mirror Collapse & `p_win` Calibration (`u251 → u268`, `2.37M → 2.54M` steps):** With `lr` decaying `5.95e-5 → 5.65e-5` (`approx_kl=0.00037`) while `bc_aux_coef=0.0074` still ran on **every update & epoch** (`65%` noisy `SIL`), `raw_slot_logits std` compressed to `0.52–0.55`, `train_wr` dropped to **`45.3%`**, `wr100_self_snapshot` fell to **`0.38`**, `F_hog_eq_offense` fell to `1/4`, `u268_ema` lost **`6-17` H2H** to `v15_u293_ema` and **`3-21` (`12.5%`)** to `Everlight` Hog Mirror, even while chaining reached **`15.9%`**, `sto` vs `EL det` rose to **`25.0%` (`Log=53, EQ=23`)**, and `Everlight` `p_win` Brier reached an all-time best **`0.1817 det / 0.1736 sto`**.

---

## 4. Detailed RL & Policy Diagnosis + Drift, Snapshot & `SIL` Forensics

### Diagnosis 1 (P0) — Unfiltered Stochastic `SIL` Memorized Tail Noise & Inflated Entropy ([`training/ppo_learner.py:2026-2288`](../training/ppo_learner.py#L2026-L2288))
`_harvest_sil_chunks` stored all `PLAY` frames from won `Everlight` (`80` chunks) and `self_snapshot` (`48` chunks) sequences—many generated by **stochastic exploration (`p_slot < 0.20`, `p_tile < 0.01`)**—and `_compute_bc_aux_loss` trained **every update, every epoch (`bc_aux_all_epochs: true`)** with `1.5 * slot_nll + 0.25 * tile_nll` and `3.0×` spell / `1.5×` wincon-building weighting.
- **Empirical Proof (`sil_chunks.pt` & `d1` forward-pass audit in `v16_telemetry_forensics.json`):**

| Pool (`chunks` / `valid` / `play` / `spell` / `wb`) | Model | `w_slot_nll` | `w_tile_nll` | `bc_aux_loss` | `p_slot < 0.2` | `p_tile < 0.05` | `p_tile < 0.01` | `spell` (`s / tl` NLL) | `wb` (`s / tl` NLL) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`everlight_sil`** (`80 / 1876 / 230 / 39 / 44`) | `v15_u293_ema` | `1.097` | `2.393` | `2.244` | `22.9%` | `30.9%` | `22.6%` | `1.56 / 2.75` | `0.81 / 0.99` |
| **`everlight_sil`** (`80` unique) | `v16_u100_best` | **`1.318`** | **`2.241`** | **`2.537`** | **`25.1%`** | **`31.3%`** | **`21.3%`** | **`2.01 / 2.27`** | `0.88 / 1.24` |
| **`everlight_sil`** (`80` unique) | `v16_u268_ema` | `0.969` | `1.377` | `1.797` | `16.0%` | `14.8%` | `5.2%` | `1.42 / 1.75` | `0.73 / 0.50` |
| **`mirror_sil`** (`48 / 1119 / 164 / 26 / 35`) | `v16_u100_best` | **`1.447`** | **`3.301`** | **`2.996`** | **`26.1%`** | **`39.6%`** | **`32.3%`** | **`2.29 / 3.06`** | `0.58 / 1.45` |
| **`mirror_sil`** (`48` unique) | `v16_u268_ema` | `1.022` | `1.626` | `1.939` | `15.1%` | `23.2%` | `12.8%` | `1.67 / 1.47` | `0.31 / 0.68` |
| **`d1_static`** (`48 / 1109 / 105 /` **`0`** `/ 29`) | `v16_u100_best` | `0.375` | `1.251` | `0.874` | `3.3%` | `15.2%` | `8.6%` | **`cnt = 0`** | `0.60 / 1.00` |
| **`d1_static`** (`48` unique, `0` spells) | `v16_u268_ema` | `0.402` | `1.579` | `0.997` | `7.8%` | `21.0%` | `11.4%` | **`cnt = 0`** | `0.59 / 0.97` |

- **Consequence:** `1.7–3.0` NLL cross-entropy on `25–39%` off-policy/stochastic actions acts as a **targeted entropy-maximization regularizer** on `slot_logits` and `tile_logits` (`raw_slot_logits std` collapsed `0.84 → 0.52`, `h_slot_multi` inflated `0.72 → 0.903`, `h_tile` spiked to `2.39`), flattening slot preferences (`BarbLog` rose `0.162 → 0.242` indiscriminately) and destroying deterministic Hog-mirror precision (`1650 → 1536` Elo; `6-17` vs `v15_u293_ema`).

### Diagnosis 2 (P0) — `bc_aux_chunks_v16_d1.pt` Contained Zero Spells ([`training/bc_warmstart.py:992-1052`](../training/bc_warmstart.py#L992-L1052))
In `v16`, `bc_aux_chunks_path` was cleared so all `48` static chunks came from `collect_targeted_d1_aux_chunks` (`SearchTeacher(d=1, horizon_ticks=10)` = `0.5 s` lookahead). Because `Earthquake` deals damage over `3.0 s` and `BarbLog` rolls slowly before spawning its Barbarian, a `10`-tick horizon values instant-value troops (`Skeletons: 21`, `MightyMiner: 21`, `ElectroSpirit: 20`, `HogRider: 15`, `Cannon: 14`, `Firecracker: 14`) and recorded **`0` spells across all `48` chunks**. That directly caused `EQ` logit depression (`-4.5..-11.1` on `micro_tests.py`), `F_hog_eq_offense` regression (`1/4` at `u268`), and `EQ=2..9` across 24 `Everlight` Meta games (`0` in 24 `EL` Hog mirrors).

### Diagnosis 3 (P0) — Cross-Tier Leakage in `center_stage_advantages` + Microbatch Sequence Weighting ([`training/ppo_learner.py:574-606, 3719-3742, 3840`](../training/ppo_learner.py#L574-L606))
`v16` fixed global `E[adv_slot] == 0` and `E[adv_tile] == 0` (`pg_r1 == 0.0000`), **but** `center_stage_advantages` normalized across *all opponent tiers combined*, while `normalize_rollout_advantages` kept `Everlight` (`opp_tier=3`) negative in loss-heavy rollouts.
- **Empirical Proof (`v16_adv_diag.json`, 2 controlled rollouts at `lr=0` from `v16_u268_ema` with `EL=0.45, SF=0.20`):**
  - **Rollout 1 (`0` completed eps, `valid=2366, play=183, sm=136`):** `pg_r1 = 0.0000`, yet **`E[adv_slot | Everlight] = -0.1105`** and **`E[adv_tile | Everlight] = -0.1227`** while **`E[adv_slot | Scripted] = +0.2208`** and **`E[adv_slot | SelfSnapshot] = +0.2592`**! Even worse, `upd=1` logged **`pg=+0.0433`** at `lr=0.0` because `micro_w = len(micro_idx)/len(idx)` (`training/ppo_learner.py:3840`) averages microbatch `_masked_clipped_pg` means by *sequence count* rather than *active play-frame count*!
  - **Rollout 2 (`10` eps, `EL: win=198, loss=644`):** `E[adv_slot | Everlight]` remained **`-0.1173`** (`win=+0.6005, loss=-0.4320`), while `Scripted` (`+0.2460`) and `Search` (`+0.0839`) remained systematically positive (`upd=2` logged `pg=+0.0090` at `lr=0.0`). Thus `slot`/`tile` heads still received a small net negative gradient on `Everlight` plays relative to easy-tier plays.

### Diagnosis 4 (P1) — `Everlight 45%` Curriculum Shock (`u150`) & Excess Slot Uniformity Pressure
Raising `everlight` to `0.45` at `u150` cut `scripted` (`0.10 → 0.05`) and `search_d0` (`0.15 → 0.10`), while `slot_uniform_kl_coef=0.015` + `ent_slot_weight=0.50` + `65%` noisy `SIL` over-flattened `slot_logits` (`std 0.84 → 0.52`). Meanwhile, `wr100_everlight` (`0.174` mean) never broke past `v15`'s `0.179`, confirming **`2.51M` on-policy PPO has hit an exploration/capacity ceiling against `Everlight v15` (`17.4M` params, `252k` pro replays)** that requires `TPU v5e-8` `ExIt` / architecture scaling (`5M–10M` or `Z_2`-equivariant) to cross `45–50%+` Meta WR.

### Module Parameter Drift (`v15_u293_ema → u75 → u100 → u200 → u225 → u268`), `snapshot_pool` & `SIL` Forensics

| Module Group | Params | `293e→u75` | `293e→u100` | `293e→u200` | `293e→u225` | `293e→u268e` | `u100→u268e` | `r↔e @ 268` | `293e→anc268` | `v15_125b→fbc268` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `card_encoder` | `66,920` | `0.26%` | `0.29%` | `0.39%` | `0.40%` | `0.42%` | `0.30%` | `0.07%` | `0.14%` | `0.00%` |
| `encoders` | `146,716` | `3.26%` | `3.82%` | `4.97%` | `5.26%` | `5.70%` | `4.18%` | `1.05%` | `1.76%` | `0.00%` |
| `hand_slot_enc` | `7,168` | `2.66%` | `3.22%` | `4.20%` | `4.47%` | `4.70%` | `2.94%` | `0.77%` | `1.49%` | `0.00%` |
| `spatial_stem` | `93,120` | `4.59%` | `5.10%` | `6.95%` | `7.28%` | `7.66%` | `5.72%` | `1.54%` | `2.41%` | `0.00%` |
| `blocks` *(ResNet)* | `1,221,120` | `4.92%` | `5.80%` | `7.76%` | `8.12%` | `8.58%` | `6.02%` | `1.51%` | `2.70%` | `0.00%` |
| `pool_proj` | `3,104` | `5.66%` | `6.98%` | `8.93%` | `9.21%` | **`9.71%`** | `6.24%` | `1.65%` | `3.14%` | `0.00%` |
| `gru` | `689,664` | `4.15%` | `4.88%` | `6.76%` | `7.09%` | `7.54%` | `5.35%` | `1.27%` | `2.34%` | `0.00%` |
| `action_head.type` | `22,276` | `1.80%` | `2.22%` | `3.11%` | `3.23%` | `3.32%` | `2.29%` | `0.57%` | `1.08%` | `0.00%` |
| `action_head.slot` | `51,201` | `4.16%` | `4.78%` | `6.57%` | `6.84%` | **`7.17%`** | `4.82%` | `1.14%` | `2.28%` | `0.00%` |
| `action_head.tile_conv` | `18,945` | `3.46%` | `3.91%` | `5.12%` | `5.36%` | `5.61%` | `4.10%` | `0.95%` | `1.78%` | `0.00%` |
| `action_head.tile_prior` | `2,364` | `1.21%` | `1.44%` | `1.99%` | `1.99%` | `2.03%` | `1.34%` | `0.34%` | `0.67%` | `0.00%` |
| `action_head` *(shared)* | `3,232` | `4.08%` | `4.67%` | `6.15%` | `6.38%` | `6.70%` | `4.53%` | `1.11%` | `2.16%` | `0.00%` |
| `critic_head.v_full` | `112,979` | `2.30%` | `2.64%` | `3.99%` | `4.21%` | `4.60%` | `3.21%` | `0.75%` | `1.37%` | `0.00%` |
| `critic_head.v_obs` | `50,049` | `2.93%` | `3.56%` | `6.08%` | `6.48%` | **`7.05%`** | `5.00%` | `1.04%` | `2.07%` | `0.00%` |
| `critic_head.p_win` | `21,185` | `2.89%` | `3.36%` | `5.12%` | `5.53%` | `6.15%` | `4.70%` | `1.14%` | `1.77%` | `0.00%` |

- **`snapshot_pool` Forensics:** At `u100`: `236 / 507 = 46.55%` (`sid=0 [v14b_u599]: 40.15%`, `sid=1 [v15_u125]: 41.38%`, `sid=2 [v15_u293]: 66.25%`); at `u200`: `523 / 1,023 = 51.12%`; at `u268`: `608 / 1,149 = 52.92%` cumulative (`sid=1..12`), with `sid=11` (`37.93%`) and `wr100_self_snapshot=0.38` confirming late-stage Hog mirror degradation (`sid=0` had already been evicted at `max_snapshots=12`).

---

## 5. Actionable RL, Policy & Infrastructure Improvement Plan (`v17` & `TPU v5e-8`)

### Priority 0 (Mandatory Before Next `2× T4` Training Round)

1. **Replace Unfiltered `SIL` With Advantage- & Probability-Gated `AWR-SIL` ([`training/ppo_learner.py:2026-2288`](../training/ppo_learner.py#L2026-L2288)):**
   - Gate `_harvest_sil_chunks` on **`adv_base > 0.0`** AND **`exp(old_lp_slot) >= 0.15`** (when `slot_multi`) AND **`exp(old_lp_tile) >= 0.03`** so `SIL` only reinforces *high-advantage, intentional* winning plays—never stochastic tail noise!
   - Weight `SIL` NLL per step by clipped AWR weight `min(5.0, exp(beta * adv_base))`, cap `bc_aux_sil_sample_frac: 0.35` (down from `0.65`), cut `bc_aux_coef: 0.008 → 0.002`, `bc_aux_tile_weight: 0.10`, `bc_aux_interval: 2`, and `bc_aux_all_epochs: false` (1 pass per 2 updates instead of 3 passes every update = `6×` lower NLL pressure).
2. **Restore Spell-Rich Teacher Supervision in Static `bc_aux` ([`training/bc_warmstart.py:992-1052`](../training/bc_warmstart.py#L992-L1052)):**
   - Mix `SearchTeacher(d=0)` spell-filtered chunks (or `SearchTeacher(d=1, horizon_ticks=40)` + explicit `Earthquake`/`BarbLog` micro-drill chunks) into `bc_aux_chunks_v17.pt` so static teacher chunks maintain **`>= 35%` spell play share** (`EQ` + `BarbLog`), directly fixing `F_hog_eq_offense` (`1/4 → 4/4`) and restoring `det` spell casts (`EQ=18–25, Log=18–25` per 300 plays).
3. **Per-Tier Stage Advantage Centering & Play-Count-Weighted Microbatch Accumulation ([`training/ppo_learner.py:574-606, 2545-2636, 3719-3742, 3840`](../training/ppo_learner.py#L574-L606)):**
   - Center `advantages_slot` and `advantages_tile` **within each `opp_tier`** (when `tier_play_frames >= 16` and `tier_win_frames >= min_tier_win_frames`, preserving the loss-tier guard on `Everlight` without subtracting `Scripted` / `SelfSnapshot` means across tiers!).
   - Accumulate `pg_slot` and `pg_tile` across `max_frames_per_microbatch=512` slices weighted by each microbatch's active `slot_act_mask.sum()` / `tile_act_mask.sum()` (normalized by the full minibatch mask count) rather than sequence count `len(micro_idx)/len(idx)`, eliminating the `+0.0433` `lr=0` microbatch distortion.

### Priority 1 (Curriculum Rebalance & Parallel `TPU v5e-8` / `ObsEncoder v3.1` Track)

4. **Reduce Slot Entropy Flattening & Cap `Everlight` at `0.35`:**
   - Lower `slot_uniform_kl_coef: 0.015 → 0.005` and `ent_slot_weight: 0.50 → 0.25` to let `raw_slot_logits std` recover from `0.52 → 0.75–0.85` (`h_slot_multi` `0.87 → 0.65–0.72`).
   - Keep `everlight: 0.35` steady (removing the `0.45` shock at `u150`) with `self_snapshot: 0.25, search_d1: 0.15, search_d0: 0.10, scripted: 0.10, random: 0.05` so Hog mirror (`1650+` Elo) never erodes.
5. **Execute the Bridge (`vocab_names` remap + `ObsEncoder v3.1` + `17.456.261210`) & `TPU v5e-8` `ExIt`/Scaling Track ([`implementation_plan.md`](implementation_plan.md), [`tower_troop_obs_design.md`](tower_troop_obs_design.md)):**
   - Since both `v15` (`17.9%`) and `v16` (`17.4%`) flatlined on `wr100_everlight` across `5.3M` Phase-2B steps, use the separate `20 h/wk` `TPU v5e-8` quota to train a **`5M–10M` or exact `Z_2`-equivariant Backbone A** on **`ObsEncoder v3.1` (`17.456.261210`)** using **Clean-Room Multi-Deck BC + `SearchTeacher` `ExIt` distillation over losing `Everlight` states**.

### Summary `v15 → v16 → Proposed v17` Diff Table

| Parameter / Mechanism | `v15` (`u1–293`) | `v16` (`u1–268`) | Proposed `v17` (`u1–350` from `v15_u293_ema` / Soup) | Target Effect |
| :--- | :---: | :---: | :--- | :--- |
| **Init / Anchor** | `init=u599, anc=u599` | `init=v15_u293_ema, anc=u293` | **`init=v15_u293_ema` (or `v15_u293 + v16_u100/u225` soup), `anc=init (.015→.003)`** | Restores `1650` Elo & mirror base without `u268` entropy bloat |
| **`SIL` Harvesting & Weighting** | Off | Unfiltered all-play (`65%`, every epoch/upd) | **Gated (`adv>0`, `p_s>=.15, p_tl>=.03`), AWR weight, `35%`, `int=2, all_ep=false`, `coef=.008→.002`** | Stops noisy-`SIL` entropy collapse (`h_slot_multi ~0.68`) |
| **Static `bc_aux` Source** | `128` `d0` + `32` `d1` | `48` `d1` (`0` spells!) | **`d0` spell chunks + `d1` (`horizon=40`) + micro-drill chunks (`>=35%` spells)** | Cures `EQ`/`BarbLog` starvation (`F_hog_eq_offense` `1/4→4/4`) |
| **Advantage Centering & MB** | Global all-valid only | Global cross-tier `center_stage`, seq-weighted MB | **Per-tier `center_stage_advantages` + play-frame-weighted microbatch accumulation** | Eliminates `-0.114` `Everlight` play bias & `lr=0` MB bias |
| **Slot Reg & Curriculum** | `unif=.015, ent_s=.50, EL=.30→.35` | `unif=.015, ent_s=.50, EL=.35→.45` | **`unif=.005, ent_s=.25, EL=0.35 steady, SF=0.25, S=0.10`** | Sharpens slot logits (`std ~0.80`) & preserves `60%+` mirror |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Patched `v17` Continuation Warm-Started From `v15_u293_ema` (or Verified `v15_u293 + v16_u100/u225` Soup) [RECOMMENDED Immediate `2× T4`]** | `v15_u293_ema` (`1650.3` Elo, `62.5%` H2H vs `v14b`, `37.5%` `EL` Hog Mirror, `22/28` micro, `EQ=21/Log=17`), optionally souped with `v16_u100_best` (`41.7%` `EL` Hog Mirror, `33.3%` `EL` Meta `mir`) or `v16_u225_top` (`29.2%` `EL` Meta `det`) | **~9.5 h** (`1` Kaggle `2× T4` session) | **Highest-ROI immediate `2× T4` step:** Discards `u268`'s noisy-SIL damage while preserving `v15_u293_ema`'s `1650` Elo + `u100/u225`'s `Everlight` gains, fixes the 3 `v16` RL bugs (`AWR-SIL`, spell `bc_aux`, per-tier stage centering), and cleanly isolates the true `2.51M` ceiling. |
| **Option B: Continue / `--resume` From `v16_u268_ema` [REJECTED]** | `v16_u268_ema` (`1535.7` Elo, `6-17` H2H vs `v15_u293_ema`, `12.5%` `EL` Hog Mirror, `21/28` micro, `h_slot_multi=0.87`) | **~3.5–9.5 h** | **Starts in a degraded basin:** `u268_ema` has already suffered `268` updates of unfiltered `SIL` logit compression (`std 0.55`) and spell starvation (`EQ=7`); resuming from `u268` wastes T4 hours unlearning `u101–268`. |
| **Option C: Start Completely Fresh From `upd 0` (`bc_init`) on Same `2.51M` Architecture (`2× T4`) [REJECTED]** | Fresh `bc_init` (`u0`) | **~17–19 h** (`2+` sessions) | **Unnecessary waste of `~35 h` of cumulative T4 training:** `v15_u293_ema` / `v16_u100` / `v16_u225` have healthy weights and zero structural collapse; restarting `2.51M` from scratch won't solve the `2.51M` on-policy `Everlight` exploration wall. |
| **Option D: Start Fresh ONLY on `TPU v5e-8` for `5M–10M` / `Z_2`-Equivariant + `ObsEncoder v3.1` + `ExIt` [RECOMMENDED Strategic Track]** | Fresh scaled backbone (`20 h/wk` separate TPU quota) | **~9 h** (`$0` T4 cost) | **Right place for a fresh start:** Both `v15` (`17.9%`) and `v16` (`17.4%`) flatlined on `wr100_everlight` over `5.3M` PPO steps. Only a larger (`5M–10M`) / `Z_2`-equivariant network trained with Multi-Deck BC + `SearchTeacher` `ExIt` on `ObsEncoder v3.1` (`17.456.261210`) justifies starting from `u0`. |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh Verdict:** **DO NOT continue from `v16_u268_ema`, and DO NOT restart the same `2.51M` model from `upd 0` on T4. Warm-start `v17` on `2× T4` from `v15_u293_ema` (or a locally verified `v15_u293_ema + v16_u100_best / v16_u225_top` weight soup) with the `AWR-SIL`, spell-rich `bc_aux`, and per-tier stage-centering fixes, while preparing `ObsEncoder v3.1` (`17.456.261210`) + `TPU v5e-8` `ExIt`/architecture scaling for the parallel fresh-start track.**
2. **Ordered Next Steps:**
   1. **Local 5-Min Checkpoint Soup Check:** Evaluate `(1-α)*v15_u293_ema + α*v16_u225_top` (and `v16_u100_best`) for `α ∈ {0.0, 0.3, 0.5}` on `MicroTestSuite` + 24g `Everlight` Meta/Mirror + 24g H2H vs `v15_u293_ema` to pick the strictly strongest `v17` seed (`v15_u293_ema` alone vs souped init).
   2. **Implement P0/P1 `v17` RL Patches (`training/ppo_learner.py`, `training/bc_warmstart.py`, `configs/phase2b_hog26_2p4m.yaml`, `tests/test_reward_and_ppo.py`):**
      - Gate `_harvest_sil_chunks` (`adv_base > 0`, `p_old_slot >= 0.15`, `p_old_tile >= 0.03`) + AWR weighting + lower `bc_aux` cadence (`sil_sample_frac: 0.35`, `bc_aux_coef: 0.008 → 0.002`, `interval=2`, `all_epochs=false`).
      - Build spell-rich `bc_aux_chunks_v17.pt` (`>= 35%` `EQ`/`BarbLog` via `d0` spell-targeted + `d1` `horizon=40` + micro-drill chunks).
      - Update `center_stage_advantages` to center **per `opp_tier`** (with tier win/sample guard) and weight microbatch `pg_slot`/`pg_tile` gradients by active play-frame count (`slot_act_mask.sum()` / `tile_act_mask.sum()`).
      - Set `slot_uniform_kl_coef: 0.005`, `ent_slot_weight: 0.25`, steady `everlight: 0.35`, `self_snapshot: 0.25`.
   3. **Local Verification (`~5 min`):** Run `pytest tests/ -v`, `ruff check`, and a 3-rollout `adv_diag` confirming `E[adv_slot | tier] == 0` for every non-guard tier, `pg_r1 == 0.0`, and `upd=1` `pg == 0.0` at `lr=0.0`.
   4. **Launch `v17` on Kaggle `2× T4` (`u1 → u350`, `max_wall_minutes: 570.0`):** Exit gate targets: `>= 1650+` Elo, `>= 50%` H2H vs `v15_u293_ema`, `>= 24/28` micro (`4/4` `F_hog_eq_offense`), `>= 35%` `Everlight` Meta `det`, `>= 45%` `Everlight` Hog Mirror.
   5. **Parallel Strategic Track (`v3.1` + `17.456.261210` + `TPU v5e-8`):** Land `vocab_names` remapping, `ObsEncoder v3.1` ([`tower_troop_obs_design.md`](tower_troop_obs_design.md)), and `261210` deck expansion while `v17` runs, then launch the fresh `5M–10M` / `Z_2`-equivariant Multi-Deck BC + `SearchTeacher` `ExIt` pipeline on `TPU v5e-8`.
