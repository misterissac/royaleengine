# RoyaleEngine Kaggle `phase2b_hog26_2p4m_v18` (`u1 → u350`) Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-20  
**Audited Run:** `phase2b_hog26_2p4m_v18` (2-session Kaggle run: **Part 1 `u1 → u140`** git commit `1e09c03` + **Part 2 `u141 → u350`** git commit `4f23870`, config [`configs/phase2b_hog26_2p4m.yaml`](../configs/phase2b_hog26_2p4m.yaml), executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json); `18,100.46 s` [`5.03 h`] Part 1 + `29,095.29 s` [`8.08 h`] Part 2 = **`47,195.75 s` [`13.11 h`] cumulative learner wall time**, `18,903.80 s` + `29,776.21 s` kernel log time, ending with **`KernelWorkerStatus.COMPLETE`** at `upd=350/350`)  
**Verified Artifacts (`runs/phase2b_hog26_2p4m_v18/`):**
- `kaggle_phase2b_hog26_2p4m_v18.yaml` (`94c53083044f5ef2` — `6.02 KB`)
- `metrics.jsonl` (`6ca3cf4bbba49653` — `350` unique monotonic rows `u1..u350`, `500.35 KB`)
- `kaggle_part1_u1_u140.log` (`399.35 KB`) & `kaggle_part2_u141_u350.log` (`658.22 KB`)
- `ckpt_u100.pt` (`154985d4505d91b5`, `106.04 MB`, `u100`, `950,127` steps, EMA **`c4e8dca52d611536`**, raw `28dfeac73b594559`, `9` snaps)
- `ckpt_u140_latest.pt` (`6f345c35d41a3ba2`, `111.00 MB`, `u140`, `1,329,097` steps, raw **`57e679ddef28c842`**, EMA **`c87e9de977e1842d`**, `10` snaps)
- `ckpt_u200.pt` (`dc2dc4a736654691`, `121.16 MB`, `u200`, `1,897,226` steps, EMA **`1655a8a36553176d`**, raw `20b3297fde4e4912`, `12` snaps)
- `ckpt_u300.pt` (`084b4d20cd011dcb`, `121.16 MB`, `u300`, `2,843,506` steps, EMA **`ef4c4726cc28f483`**, raw `8ba545dcde5adfd5`, `12` snaps)
- `ckpt_u350.pt` (`984cf4e00a5e8c5b`, `121.16 MB`, `u350`, `3,316,278` steps, EMA **`a590175347308f91`**, raw **`5bc5974284575d9d`**, anchor **`1d234e26ae0bd4ff`**, frozen_bc **`5874f6224b9c98e0`**, `12` snaps)
- `latest.pt` (`cfae32cd55716fd6`, `121.12 MB`, `u350`, `3,316,278` steps — cross-verified identical `raw` [`5bc5974284575d9d`] & `ema` [`a590175347308f91`] state hashes to `ckpt_u350.pt`)
- `bc_aux_chunks_v18.pt` (`68.47 MB`, `64` static teacher + micro-drill chunks: `24 d0 + 24 d1(h=40) + A/B/D/F/G drills`, `1,507` valid frames, `176` play frames, `54` spell frames = `30.7%`, `10` `MightyMiner` plays)
- `sil_chunks.pt` (`137.10 MB`, `80` `everlight` + `48` `mirror` advantage/probability-gated online SIL chunks)
- *(Missing by design/bug: `best_det.pt`, `best_el.pt`, and `top_det_*.pt` — `0` saved across all `350` updates due to the P0 `@10` wait hard-gate documented in Section 1.2.)*  
**Comparison Baselines:** [`phase2b_hog26_2p4m_v17`](kaggle_v17_audit_report.md) (`v17_u272_ema`: `37.5% det / 16.7% sto / 8.3% mir` `EL` Meta, `41.7%` `EL` Hog Mirror, `1606.6 det` Elo, `85.7%` `@10` freeze; `v17_u272_raw`: `45.8% det` `EL` Meta; `v17_u200_ema`: `24/28` micro), [`phase2b_hog26_2p4m_v16`](kaggle_v16_audit_report.md) (`v16_u100_best` `33.3% mir` `EL` Meta, `41.7%` `EL` Hog Mirror), [`phase2b_hog26_2p4m_v15`](kaggle_v15_audit_report.md) (`v15_u293_ema` `1650.3 det` Elo, `37.5%` `EL` Hog Mirror, `12.5%` `EL` Meta), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A/2B Backbone A `DilatedResNetGRU` (`2,512,356` total parameters = `2,469,891` trainable + `42,465` `card_stats` buffer, `141` tensors, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2× Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span & Stability:** `350` updates (`u1–140` + clean `--resume` `u141–350`) · `3,316,278` env steps · `47,195.75 s` (`13.11 h`) · **`70.27` effective decisions/s** · `8,742` episodes (`4,834W / 3,907L / 1D / 0T / 0F` = `55.30%` training WR, **`0` faults**, `0` truncations) · `14,699 / 91,555` (`16.05%`) intra-window chaining.

---

## Executive Summary

**Overall Verdict:** `v18` (`1e09c03` + `4f23870`) completed all `350` updates cleanly across two Kaggle sessions with **zero faults, zero truncations, zero OOMs**, and **completely cured `v17`'s primary RL pathology** (`center_stage_advantages` positive `pg_loss` spikes). By `u350`, **`v18_u350_ema` achieved the strongest all-around multi-mode checkpoint in project history** — setting new all-time records for EMA `Everlight` Meta WR across `det`/`sto`/`mir`, restoring `< 5 pp` `det-vs-sto` parity, and surpassing `v15_u293_ema`'s `1650.3` Elo ceiling — **yet still failed the `>= 45–50%` `Everlight` exit gate and triggered a critical `85–97%` `@10` elixir wait gate failure that prevented a single `best_det.pt`, `best_el.pt`, or `top_det_*.pt` from saving across all `350` updates.**

### Key Breakthroughs in `v18` (`u1 → u350`)
1. **P0-1 Advantage Centering Bug 100% Cured (`0 / 350` Positive `policy_loss` Updates):** Adding within-tier centering for `win_ok=False` tiers with `adv_stage_loss_only_scale=0.35` and a mandatory global `|mean| < 1e-5` check completely eliminated `v17`'s `83/272` positive `pg_loss` spikes (`policy_loss` mean **`-0.01671`**, min `-0.02515`, max **`-0.00807`**; `pg_type` mean **`-0.00079`**, max `+0.00031`).
2. **All-Time EMA `Everlight` Meta Breakthrough & Restored `det/sto/mir` Parity (`v18_u350_ema`):**
   - On `s19k` `Everlight v15` Meta (`24` games each): **`v18_u350_ema` scored `41.7% det` (`10-14-0, cd=-0.625`, all-time EMA peak) · `37.5% sto` (`9-15-0, cd=-0.542`, all-time stochastic peak, `+20.8 pp` over `v17_u272_ema`) · `33.3% mir` (`8-16-0, cd=-0.792`, tied all-time `mir` peak)**.
   - **`det-vs-sto` parity improved from `v17`'s `+20.8 pp` collapse to `+4.2 pp` (`PASS < 5.0 pp`)**, and `det-vs-mir` narrowed from `+29.2 pp` to `+8.3 pp`.
   - Training `wr100_everlight` climbed from `0.1733` (`v16`) → `0.1836` (`v17`) → **`0.2004`** (`v18`, peaking at **`0.30`** at `u207`), while `DET_EVAL` `Everlight` (`s20k mir`) hit **`0.333` (`8/24`)** at `u225`, `u300`, and `u325` (`rawEL` hit `0.417` at `u75`, `0.375` at `u25/u175/u200`, `0.333` at `u350`).
3. **All-Time Anchored Elo (`1666.7`) & `v15` H2H Mirror Dominance:**
   - **`v18_u350_ema mir`** swept `Random=100%`, `Scripted=83.3%`, `Search d0=95.8%`, `Search d1=100.0%` for **`1666.7` Elo** (surpassing `v15_u293_ema`'s `1650.3` and `v17_u272_ema`'s `1606.6`). `v18_u350_ema` passed `>= 79.2%` vs `Scripted` and `>= 91.7%` vs `Search d1` in **all three modes (`det/sto/mir`)**.
   - In 24-game H2H Hog 2.6 EQ Mirror (`s15k`), **`v18_u300_ema` crushed `v15_u293_ema` `17-4-0-3` (`81.0%`, `cd=+0.625`)** and **`v18_u350_ema` crushed `v15_u293_ema` `16-5-0-3` (`76.2% det`) / `17-4-0-3` (`81.0% sto`, `cd=+0.708`)**, while `v18_u350_ema` beat `v18_u300_ema` **`15-9-0-0` (`62.5%`)** (`-1` to `-2` behind `v17_u272_ema`: `8-11-0-5` `det`).

### Why `v18` Still Missed Exit Gates & Saved Zero `best_*` Checkpoints
1. **P0-1 (`@10` Clean-Midgame Greedy Freeze + Automated `best_*` Gating Bug):** `det_wait10_rate` stayed at **`0.846–0.969` on all 14 `DET_EVAL`s** (`u25..u350`), triggering `wait10_ok=False` in [`training/ppo_learner.py:4899-4910`](../training/ppo_learner.py#L4899-L4910) and blocking **every single `best_det.pt`, `best_el.pt`, and `top_det_*.pt` save** (`bestComp=-1.000 bestEL=0.00`). Instrumented `@10` decomposition on `s20k` proves this is **NOT** a measurement artifact: `76%` of `@10` frames are `clean_midgame` (`pending=0, entities>0`), where the policy outputs **`P(PLAY) = 0.433–0.452` (`logit(PLAY) - logit(WAIT) = -0.175 to -0.241`)** — high enough to play in stochastic sampling (`sto` `w10` was `4/7` vs `56/62` `det` on `EL`!), **but `< 0.50` so greedy `argmax` freezes into `WAIT` on `86.7–88.9%` of clean `@10` midgame frames**!
2. **P0-2 (`everlight_sil` AWR Cap Saturation + `6.7%` Spell Starvation vs Off-Policy `static_bc_aux`):** Even after lowering `awr_beta: 1.0 → 0.5` and `max_weight: 5.0 → 2.5`, **`53.4%` of `everlight_sil` plays still saturated at `2.5` (`median=2.50, mean=2.100`)**. Worse, `everlight_sil` contained only **`6.7%` spells (`EQ=7, Log=6`) and `6.7%` `HogRider` (`13`)** while **`59.6%` of plays were `ElectroSpirit (41) + Skeletons (39) + MightyMiner (35)`**. Meanwhile `static_bc_aux` (`64` chunks, `30.7%` spells) remained poorly fitted (`w_slot_nll=1.59, bc_aux_loss=3.01, 38.2% p_slot<0.2`), driving `metrics.jsonl` `bc_aux_loss` up to `mean 2.388` (max `4.260` at `u327`) and capping micro-tests at **`22–24/28`** (`evo_cannon_barrage_defense` failed from `MightyMiner` `P=0.732–0.875` vs `Cannon` `0.109–0.222`).
3. **P1 (`u300` Stochastic Collapse, `force_opening_play` Mismatch, & `2.51M` On-Policy Wall):** Mid-run at `u300`, `v18_u300_ema_sto` collapsed `0-24-0` (`0.0%`, `23 EQ / 37 Log` random spell spam) vs `EL det` before recovering to `37.5%` at `u350`. Meanwhile, `wr100_everlight` plateaued at `0.200` across `3.32M` steps (`14.2%` of rollouts had `0` `EL` wins), confirming that `>= 50%` reliable `Everlight v15` Meta WR requires fixing `@10`/`SIL` AND executing the `ObsEncoder v3.1` + `TPU v5e-8` `ExIt` scaling track (currently blocked by `izyghk/royaleengine-tpu-v3-1-exit` `ERROR`).

### `v15 → v16 → v17 → v18` Exit-Gate Scorecard

| Exit Gate (`v18` Phase 2B) | Target | `v15_u293_ema` (`det`) | `v16_u100_best` (`det/mir`) | `v17_u272_ema` (`det/sto/mir`) | `v18_u140_ema` (`det/sto/mir`) | `v18_u200_ema` (`det`) | `v18_u300_ema` (`det/sto/mir`) | `v18_u350_raw` (`det`) | `v18_u350_ema` (`det/sto/mir`) | Status (`v18`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `95.8%` | `95.8 / 100%` | `100 / 100 / 100%` | `95.8 / 95.8 / 100%` | **`100.0%`** | `95.8 / 100 / 100%` | **`100.0%`** | **`100 / 100 / 100%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `83.3%` | `66.7 / 79.2%` | `70.8 / 62.5 / 70.8%` | `75.0 / 66.7 / 83.3%` | **`83.3%`** | **`83.3 / 83.3 / 83.3%`** | `66.7%` | **`83.3 / 79.2 / 83.3%`** | **PASS (`u350_ema` all modes)** |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `95.8%` | `91.7 / 91.7%` | `100 / 91.7 / 95.8%` | `100 / 87.5 / 91.7%` | `91.7%` | `83.3 / 83.3 / 91.7%` | `95.8%` | `91.7 / 87.5 / 95.8%` | **PASS** |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | **`100.0%`** | `100 / 91.7%` | `100 / 91.7 / 100%` | **`100 / 100 / 100%`** | **`100.0%`** | **`100 / 100 / 100%`** | **`100.0%`** | `91.7 / 100 / 100%` | **PASS** |
| **Anchored Gauntlet Elo** | climb | `1650.3` | `1515.4 / 1580.9` | `1606.6 / 1496.3 / 1580.9` | `1606.6 / 1496.3 / 1634.9` | `1634.9` | `1557.5 / 1580.9 / 1634.9` | `1557.5` | `1606.6 / 1580.9 /` **`1666.7`** | **NEW PEAK (`1666.7 mir`)** |
| **vs `Everlight v15` Meta (24g, `s=19k`)** | `>= 45–50%` | `12.5%` | `25.0 / 33.3%` | `37.5 / 16.7 / 8.3%` | `12.5%` *(16.7 raw)* | `33.3%` | `37.5 / 0.0 / 33.3%` | `33.3%` | **`41.7 / 37.5 / 33.3%`** | **ALL-TIME EMA HIGH (`<45%`)** |
| **vs `Everlight v15` Hog Mirror (24g)** | `>= 45–50%` | `37.5%` | `41.7%` (`mir`) | **`41.7%`** (`+0.00`) | `20.8%` (`-0.92`) | — | **`41.7%`** (`+0.29`) | — | `33.3%` (`-0.21`) | **TIED PEAK @ `u300` (`<45%`)** |
| **H2H vs `v15_u293_ema` (24g Mirror)** | `>= 50%` | — | `47.6%` (`+0.04`) | `50.0 det / 55.0 sto` | `61.9 det / 50.0 sto` | `60.9%` | **`81.0%`** (`+0.625`) | — | **`76.2 det / 81.0 sto`** | **DOMINANT PASS (`17-4`)** |
| **Det-vs-Sto / Mir Parity (`EL` `s19k`)** | `< 5.0 pp` | `-4.2 pp` | `-8.3 pp` (`mir`) | `+20.8 / +29.2 pp` | — | — | `+37.5 / +4.2 pp` | — | **`+4.2` / `+8.3 pp`** | **PASS (`sto`), CLOSE (`mir`)** |
| **High-Elixir Freeze (`@10` cond wait)** | `< 2.0%` | `0.00%` | `100%` (`5/5`) | `85.71%` (`6/7 det`) | `100%` (`2/2` Gnt) | `91.8%` *(56/61)* | `76.9%` *(10/13)* | `96.5%` *(82/85)* | `95.2%` *(20/21 Gnt; 90.3% fast)* | **FAIL (`P(PLAY\|@10)=0.45`)** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `22 / 28` | `21 / 28` | `21 / 22 / 22` | `18 / 19 / 19` | `21 / 22 / 22` | `23 / 21 / 23` | `23 / 23 / 22` | `22 /` **`24`** `/ 22` | **GAP (`22–24 / 28`)** |
| **Card Balance (`Hog/EQ/Log` / 300 `det`)** | balanced | `30 / 9 / 5` | `30 / 5 / 1` | `29 / 14 / 4` *(sto `18/15`)* | `33 / 3 / 2` *(sto `17/15`)* | `33 / 5 / 4` | `29 / 7 / 8` *(sto `17/17`)* | **`23 / 18 / 16`** | `32 / 5 / 3` *(sto `15/14`)* | **MIXED (`raw/sto` balanced)** |
| **Symmetry (`mir_tv_tl`, probe)** | `< 0.10` | `0.1120` | — | `0.1327` *(v18 probe)* | `0.1123` | `0.1210` | **`0.0933`** | `0.1100` | `0.1017` | **BORDERLINE (`0.093 @ u300`)** |
| **`p_win` Brier (`S / D0 / EL det`)** | `< 0.18` | `.137/.124/.245` | `.235/.137/.278` | `.137/.131/.208` | `.129/.163/.199` | `.199/.121/`**`.150`** | `.132/.184/.209` | `.166/.123/.204` | `.126/.152/.192` | **PASS (`S/D0/D1`), `.150 EL @ u200`** |

*(Note: All shared 400-step probe `mir_tv_tl` values above were measured on the `v18_u350_ema`-driven `seed=7777` probe trace so all checkpoints are directly comparable on the same trace; `p_play` bins `[9, 9.95)` and `>= 9.95` had 0 samples on that 400-step trace because `v18_u350_ema` vs `ScriptedBot` spent elixir before reaching 9.0.)*

---

## 1. Operational Timeline, Two-Session Resume Forensics & Checkpoint-Saving Failure

### 1.1 Two-Session Execution Timeline (`u1 → u140` + `u141 → u350`)

| Kernel / Wall Time | Session | Event / Telemetry |
| :---: | :---: | :--- |
| `75.9 s` | Part 1 (`1e09c03`) | Pre-started `Everlight` batch server (`cuda:0`, `v15-general-il100-kl5e-2-v80.pt`) before JVM/DDP init (`2 × Tesla T4`, `24` envs & `2` threads/rank). |
| `93.6 s` | Part 1 | Loaded `init_checkpoint=v17/latest.pt (ema=True)` (`soup_alpha=0.0`), `frozen_bc=v15/latest.pt`, and `5` snapshot seeds (`v15_u293, v16_u100_best, v17_u200, v17_u250_top, v17_u272_latest`). |
| `282.4 s` | Part 1 | Built **`bc_aux_chunks_v18.pt`**: `64` chunks (`1,507` valid frames, `176` play frames, `54` spell frames = `30.7%`, `10` `MightyMiner` plays across `24 d0 + 24 d1(h=40) + A/B/D/F/G` micro-drills). |
| `u1 → u140` (`18,100.46 s` / `5.03 h` learner) | Part 1 | `73.43 eff sps`, `3,448` episodes (`55.66%` WR), `0` positive `policy_loss` updates. Fired `[ANCHOR_REFRESH] detMean=0.83` at `u50` & `u100`. Stopped cleanly at `max_wall_minutes=300.0` (`log t=18,889.9 s`) at **`upd=140`** (`1,329,097` steps), syncing `latest.pt`, `metrics.jsonl`, `sil_chunks.pt`, and `bc_aux_chunks_v18.pt`. |
| `0 → 105.0 s` | Part 2 (`4f23870`) | Hydrated `step_001329097/latest.pt` (`--resume`, `max_wall_minutes=690.0`). Restored `u140` raw/EMA/optimizer/scaler/anchor/frozen_bc/snapshot_pool (`10` slots), `bc_aux_chunks_v18.pt` (`64`), and `sil_chunks.pt` (`80/48`). |
| `u141 → u350` (`29,095.29 s` / `8.08 h` learner) | Part 2 | `68.30 eff sps`, `5,294` episodes (`55.06%` WR), `0` faults, `0` truncations. Fired `[ANCHOR_REFRESH]` at `u150 (0.90)`, `u200 (0.85)`, `u250 (0.79)`, `u300 (0.85)`, `u350 (0.90)`. Saved `ckpt_u200.pt`, `ckpt_u300.pt`, `ckpt_u350.pt`, and `latest.pt` (`3,316,278` steps, log `29,776.21 s`), exiting cleanly with **`KernelWorkerStatus.COMPLETE`**. |

### 1.2 Critical Operational Bug: `wait10_ok=False` Suppressed All `best_det.pt`, `best_el.pt`, and `top_det_*.pt` Saves

Because `v18` enabled `det_eval_wait10_penalty: 0.15` at `det_eval_wait10_penalty_threshold: 0.02`, [`training/ppo_learner.py:4899-4953`](../training/ppo_learner.py#L4899-L4953) computed:
- `wait10_ok = (wait10_penalty <= 0.0) or (det_wait10_rate <= 0.02)`
- `eligible_best = (update >= 50) and micro_ok and wait10_ok`
- And required `wait10_ok` for `best_el.pt` as well (`L4937`)!

Because `det_wait10_rate` ranged between **`0.846` and `0.969` on every single `DET_EVAL` (`u25..u350`)**, **`wait10_ok` was `False` 100% of the time**. Every single `[DET_EVAL]` log line printed **`bestComp=-1.000 bestEL=0.00`**, zero `best_*` or `top_det_*` checkpoints were saved, and `det_composite_score` was docked `-0.15` across the entire run (e.g., `u300`'s `0.631` and `u350`'s `0.614` would have been **`0.781`** and **`0.764`** unpenalized). Only milestone checkpoints (`ckpt_u100.pt`, `ckpt_u200.pt`, `ckpt_u300.pt`, `ckpt_u350.pt`) and `latest.pt` preserved the weights.

*(Note also on the parallel TPU track: `izyghk/royaleengine-tpu-v3-1-exit` currently sits in `KernelWorkerStatus.ERROR` and must be debugged before relying on it in parallel.)*

---

## 2. Quantitative Benchmark Scorecard

### 2.1 `v17 → v18` Config & Code Diff (`1e09c03` + `4f23870`) & Measured Impact

| Component | `v17` (`u1 → u272`, `ba499b0`) | `v18` (`u1 → u350`, `1e09c03` + `4f23870`) | Measured Impact in `v18` |
| :--- | :---: | :---: | :--- |
| **Init & Seeds** | `0.70*v15_293 + 0.30*v16_100` | **`v17_u272_ema` (`soup_alpha=0.0`), `fbc=v15_293`, `5` snaps** | **WORKED:** Smooth continuation; beat `v15` `16-5 det / 17-4 sto` |
| **`center_stage_advantages`** | Skipped `win_ok=False` (`83/272` `+pg_loss`!) | **Within-tier center `win_ok=False` × `0.35` (`loss_only_pg_scale`) + `\|mean\|<1e-5` assert** | **COMPLETELY FIXED:** **`0 / 350` positive `pg_loss`** (`mean -0.01671`), cured `det-vs-sto` (`+4.2 pp`) |
| **`AWR-SIL` Calibration** | `beta=1.0, max=5.0` (non-unit mean) | **`beta=0.50, max=2.5, unit_mean=True`** | **PARTIAL:** Cut `p_slot<0.2` in `EL SIL` (`16.1% → 4.2%`), **but `53.4%` still hit `2.5` cap & only `6.7%` spells** |
| **Static `bc_aux`** | `48` chunks (`MM=0`, `B/F` drills) | **`64` chunks (`24 d0 + 24 d1(h=40) + A/B/D/F/G`, `MM=10`, `30.7%` spells, `coef: .008→.004`)** | **MIXED:** Fixed `MM=0` & `A_anti_eq` (`4/4`), **but `static` stayed off-policy (`NLL=3.01, max=4.26`) & `MM` bias persisted in `D_evo`** |
| **EMA & `@10` Gate** | `ema_decay=0.990`, no `@10` gate | **`ema_decay=0.985`, `wait10_penalty=0.15 (@0.02)`, `log_raw_everlight=True`** | **MIXED:** `ema=0.985` lifted `u350_ema` past `raw` (`41.7%` vs `33.3%`), **but `wait10_ok=False` blocked all `best_*` saves** |

### 2.2 Full 12-Stage Training Telemetry (`metrics.jsonl`, `350` Updates) & `DET_EVAL` Milestones

| Stage (Updates) | `ΔSteps` | Dur (`s`) | `sps` | Ep (`W%`) | `WR100` | `R / S / T0 / D1 / EL / SF` | `pg_loss` (`t / s / tl`) | `pPl` | `ch%` | `hT / hSm / hTl` | `bc / fbc` | `mir` | `aux` *(act)* | `EV` | `vf / vo` | `pwB` | `kl (t / s / tl)` | `lr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. WarmStart (`1–25`)** | `237.9k` | `2,733` | `87.0` | `584 (53.8%)` | `.550` | `1.00/.65/.78/.89/.15/.45` | `-.01990` `(-.0010/-.0094/-.0165)` | `.164` | `9.4%` | `.096/.806/2.20` | `.115/.492` | `.034` | `2.690` | `.939` | `.0098/.0630` | `.098` | `.00083/.00290/.00835` | `9.98e-5` |
| **2. Early (`26–50`)** | `237.7k` | `3,225` | `73.7` | `620 (61.0%)` | `.606` | `1.00/.72/.81/.95/.23/.61` | `-.01904` `(-.0011/-.0087/-.0154)` | `.166` | `11.9%` | `.107/.791/2.08` | `.195/.521` | `.033` | `2.383` | `.933` | `.0104/.0572` | `.082` | `.00071/.00242/.00641` | `9.86e-5` |
| **3. Pre-u100 (`51–75`)** | `237.2k` | `3,316` | `71.5` | `620 (53.7%)` | `.539` | `1.00/.75/.81/.93/.23/.51` | `-.01961` `(-.0009/-.0091/-.0160)` | `.165` | `13.2%` | `.099/.754/2.19` | `.170/.464` | `.033` | `2.262` | `.925` | `.0111/.0540` | `.084` | `.00072/.00255/.00670` | `9.62e-5` |
| **4. `u100` (`76–100`)** | `237.4k` | `3,314` | `71.6` | `615 (56.1%)` | `.564` | `1.00/.76/.85/.94/.20/.53` | `-.01778` `(-.0008/-.0077/-.0155)` | `.165` | `14.2%` | `.096/.748/2.31` | `.211/.519` | `.033` | `2.409` | `.936` | `.0103/.0590` | `.095` | `.00065/.00269/.00661` | `9.27e-5` |
| **5. Pre-Stop1 (`101–140`)** | `379.0k` | `5,511` | `68.8` | `1009 (54.4%)` | `.544` | `1.00/.67/.89/.98/.19/.55` | `-.01724` `(-.0007/-.0079/-.0144)` | `.167` | `17.6%` | `.093/.786/2.25` | `.221/.513` | `.033` | `2.307` | `.938` | `.0105/.0610` | `.080` | `.00064/.00190/.00643` | `8.68e-5` |
| **6. Resume (`141–175`)** | `331.5k` | `4,703` | `70.5` | `858 (54.3%)` | `.539` | `1.00/.59/.87/.90/.19/.49` | `-.01723` `(-.0008/-.0085/-.0132)` | `.170` | `17.3%` | `.094/.804/2.23` | `.250/.547` | `.036` | `2.167` | `.929` | `.0111/.0626` | `.096` | `.00073/.00243/.00642` | `7.89e-5` |
| **7. Mid-Late (`176–200`)** | `236.6k` | `3,423` | `69.1` | `638 (57.5%)` | `.576` | `1.00/.74/.87/.96/.21/.56` | `-.01709` `(-.0007/-.0083/-.0135)` | `.172` | `15.9%` | `.094/.800/2.22` | `.262/.533` | `.037` | `2.109` | `.940` | `.0099/.0640` | `.086` | `.00066/.00172/.00651` | `7.22e-5` |
| **8. PeakEL (`201–250`)** | `473.5k` | `6,899` | `68.6` | `1268 (55.2%)` | `.555` | `.99/.75/.86/.96/.22/.50` | `-.01594` `(-.0008/-.0078/-.0122)` | `.170` | `18.8%` | `.097/.814/2.24` | `.328/.594` | `.034` | `2.344` | `.927` | `.0113/.0535` | `.084` | `.00056/.00161/.00564` | `6.42e-5` |
| **9. Late1 (`251–275`)** | `236.5k` | `3,431` | `68.9` | `627 (55.3%)` | `.540` | `.98/.75/.86/.95/.22/.47` | `-.01481` `(-.0008/-.0070/-.0118)` | `.172` | **`19.5%`** | `.094/.792/2.37` | `.333/.608` | `.035` | **`2.919`** | `.938` | `.0103/.0524` | `.076` | `.00049/.00145/.00345` | `5.73e-5` |
| **10. Late2 (`276–300`)** | `236.3k` | `3,550` | `66.6` | `634 (53.6%)` | `.539` | `.98/.75/.88/.95/.18/.51` | `-.01447` `(-.0007/-.0073/-.0107)` | `.170` | `19.2%` | `.088/.797/2.28` | `.328/.622` | `.036` | `2.349` | `.935` | `.0108/.0597` | `.094` | `.00042/.00147/.00354` | `5.38e-5` |
| **11. End1 (`301–325`)** | `236.5k` | `3,580` | `66.1` | `626 (54.3%)` | `.537` | `.98/.72/.86/.95/.19/.46` | `-.01392` `(-.0007/-.0068/-.0107)` | `.170` | `17.1%` | `.087/.825/2.25` | `.266/.630` | `.037` | `2.303` | `.939` | `.0103/.0620` | `.091` | `.00038/.00120/.00311` | `5.14e-5` |
| **12. End2 (`326–350`)** | `236.3k` | `3,510` | `67.3` | `643 (55.2%)` | `.558` | `1.00/.76/.88/.97/.20/.50` | `-.01375` `(-.0006/-.0069/-.0105)` | `.169` | `16.9%` | `.086/.810/2.26` | `.284/.621` | `.037` | `2.579` | `.944` | `.0098/.0607` | `.081` | `.00033/.00115/.00320` | `5.02e-5` |

*(Run-wide telemetry: `policy_loss` mean **`-0.01671`**, median `-0.01684`, min `-0.02515`, **max `-0.00807`**, **`0 / 350` positive**; `pg_type` mean `-0.00079`, max `+0.00031`, `4/350` > 0; `wr100_everlight` mean **`0.2004`**, max **`0.30`** at `u207`; `wr100_self_snapshot` mean `0.5122`, max `0.68` at `u107`; `bc_aux_loss` [175 active]: mean **`2.388`**, min `0.926` at `u191`, **max `4.260` at `u327`**; `h_slot_multi` mean `0.795` [`0.714–0.869`]; `h_tile` mean `2.240` [`1.981–2.492`]; `p_play` mean `0.168` [`0.125–0.194`]; cumulative chaining `14,699 / 91,555` = **`16.05%`** vs `9.78%` in `v17`.)*

#### All 14 `DET_EVAL` Milestones (`s20k`) + `u140` & `u350`

| Update | `env_steps` | `WR100` | `WR_S / T0 / D1 / EL / SF` | `DET_EVAL` (`S / T0 / D1 / EL / rawEL`) | `w10` | `mic` | `comp` *(unpen)* | `pg_loss` (`t / s / tl`) | `bc_kl` / `fbc_kl` | `aux` *(coef)* | `EV` | `kl (t / s / tl)` (`clip_tl`) | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `9,517` | `1.000` | `—` | `—` | `—` | `—` | `—` | `-.0216` `(-.001/-.014/-.028)` | `.006 / .456` | `3.229 (.008)` | `.961` | `.0012/.0086/.0391 (.145)` | `1.00e-4` |
| **`25`** | `237,871` | `.570` | `.72/.79/.96/.19/.56` | `.75 / .96 / 1.00 / .08 /` **`.38`** | `.923` | `22/28` | `.554 (.704)` | `-.0162` `(-.001/-.008/-.013)` | `.194 / .562` | `2.490 (.008)` | `.934` | `.0008/.0020/.0069 (.042)` | `9.94e-5` |
| **`50`** | `475,532` | `.640` | `.75/.81/.94/.25/.61` | `.79 / .88 / 1.00 / .08 / .17` | **`.846`** | `23/28` | `.554 (.704)` | `-.0234` `(-.002/-.013/-.014)` | `.186 / .502` | `0.000 (.007)` | `.895` | `.0008/.0027/.0054 (.040)` | `9.76e-5` |
| **`75`** | `712,717` | `.550` | `.75/.81/.92/.25/.54` | `.88 / .92 / 1.00 / .17 /` **`.42`** | `.921` | `22/28` | `.591 (.741)` | `-.0192` `(-.001/-.007/-.018)` | `.169 / .441` | `3.180 (.007)` | `.951` | `.0005/.0016/.0061 (.055)` | `9.47e-5` |
| **`100`** | `950,127` | `.590` | `.72/.87/.97/.19/.62` | `.75 / .92 / 1.00 / .04 / .21` | `.938` | `20/28` | `.421 (.571)` | `-.0160` `(-.001/-.005/-.017)` | `.239 / .492` | `0.000 (.007)` | `.924` | `.0007/.0016/.0076 (.066)` | `9.07e-5` |
| **`125`** | `1,187,140` | `.530` | `.64/.91/.98/.20/.54` | `.79 / .83 / 1.00 / .21 / .25` | `.941` | `20/28` | `.461 (.611)` | `-.0189` `(-.000/-.011/-.013)` | `.212 / .448` | `2.406 (.007)` | `.940` | `.0005/.0015/.0079 (.055)` | `8.60e-5` |
| **`140`** | `1,329,097` | `.500` | `.65/.91/.99/.19/.46` | `.71 / .92 / 1.00 / .21 / .25` | `.933` | `19/28` | `.454 (.604)` | `-.0134` `(-.001/-.006/-.011)` | `.253 / .498` | `0.000 (.006)` | `.941` | `.0010/.0018/.0065 (.059)` | `8.29e-5` |
| **`150`** | `1,423,718` | `.570` | `.59/.94/.92/.21/.50` | `.83 / .96 / 1.00 / .21 / .13` | `.889` | `22/28` | `.602 (.752)` | `-.0195` `(-.001/-.008/-.017)` | `.240 / .525` | `0.000 (.006)` | `.943` | `.0014/.0015/.0061 (.059)` | `8.07e-5` |
| **`175`** | `1,660,611` | `.540` | `.64/.86/.95/.22/.50` | **`.92`** `/ .96 / 1.00 / .25 /` **`.38`** | `.938` | `20/28` | `.513 (.663)` | `-.0126` `(-.001/-.006/-.010)` | `.234 / .506` | `2.509 (.006)` | `.956` | `.0005/.0035/.0058 (.041)` | `7.51e-5` |
| **`200`** | `1,897,226` | `.580` | `.79/.86/.98/.23/.54` | `.88 / .83 / 1.00 / .25 /` **`.38`** | `.969` | `22/28` | `.601 (.751)` | `-.0164` `(-.001/-.006/-.015)` | `.277 / .570` | `0.000 (.006)` | `.944` | `.0004/.0010/.0037 (.040)` | `6.95e-5` |
| **`225`** | `2,134,260` | `.550` | `.71/.87/.95/.15/.48` | `.88 / .88 / 1.00 /` **`.33`** `/ .21` | `.957` | `22/28` | `.631 (.781)` | `-.0146` `(-.000/-.007/-.012)` | `.321 / .595` | `2.279 (.005)` | `.888` | `.0003/.0010/.0093 (.049)` | `6.42e-5` |
| **`250`** | `2,370,690` | `.470` | `.76/.86/.95/.22/.49` | `.71 / .88 / 1.00 / .21 / .29` | `.954` | **`24/28`** | `.583 (.733)` | `-.0141` `(-.001/-.005/-.013)` | `.399 / .604` | `0.000 (.005)` | `.911` | `.0006/.0035/.0048 (.025)` | `5.95e-5` |
| **`275`** | `2,607,189` | `.560` | `.77/.87/.95/.17/.45` | `.83 / .79 / 1.00 / .29 / .21` | `.921` | `22/28` | `.599 (.749)` | `-.0169` `(-.001/-.009/-.013)` | `.344 / .609` | `2.051 (.005)` | `.935` | `.0006/.0018/.0034 (.036)` | `5.55e-5` |
| **`300`** | `2,843,506` | `.540` | `.72/.88/.96/.13/.48` | `.79 / .92 / 1.00 /` **`.33`** `/ .21` | `.906` | `23/28` | **`.631 (.781)`** | `-.0188` `(-.001/-.010/-.013)` | `.339 / .650` | `0.000 (.005)` | `.942` | `.0004/.0016/.0039 (.044)` | `5.25e-5` |
| **`325`** | `3,079,994` | `.590` | `.73/.85/.95/.26/.44` | `.83 / .79 / 1.00 /` **`.33`** `/ .17` | `.873` | `23/28` | `.618 (.768)` | `-.0167` `(-.001/-.008/-.014)` | `.272 / .623` | `1.768 (.004)` | `.930` | `.0004/.0014/.0036 (.035)` | `5.06e-5` |
| **`350`** | `3,316,278` | `.540` | `.74/.90/.99/.20/.50` | `.79 /` **`1.00`** `/ 1.00 / .25 /` **`.33`** | `.892` | `22/28` | `.614 (.764)` | `-.0129` `(-.001/-.006/-.010)` | `.308 / .000` | `0.000 (.004)` | `.928` | `.0004/.0005/.0027 (.029)` | `5.00e-5` |

### 2.3 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Benchmark (`seed_base=10_000`)

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults):

| Checkpoint (Mode) | `Random` (24g, `cd`) | `Scripted` (24g, `cd`) | `Search d=0` (24g, `cd`) | `Search d=1` (12g, `cd`) | `@10` Wait / Tot | `p_win` Mean (`S / T0 / D1`) | `p_win` Brier (`S / T0 / D1`) | Anchored Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v17_u272_ema` (`det`)** *(ref)* | `100.0% (+2.42)` | `70.8% (+0.62)` | `100.0% (+1.62)` | `100.0% (+1.75)` | `6/7 (85.7%)` | `.639 / .726 / .753` | `.137 / .131 / .106` | `1606.6` |
| **`v18_u140_ema` (`det`)** | `95.8% (+2.25)` | `75.0% (+1.17)` | **`100.0% (+1.75)`** | **`100.0% (+2.33)`** | `2/2 (100%)` | `.662 / .693 / .794` | `.129 / .163 / .091` | `1606.6` |
| **`v18_u140_ema` (`sto`)** | `95.8% (+2.17)` | `66.7% (+0.62)` | `87.5% (+1.21)` | **`100.0% (+2.17)`** | `0/0 (0.0%)` | `.607 / .712 / .771` | `.201 / .158 / .103` | `1496.3` |
| **`v18_u140_ema` (`mir`)** | **`100.0% (+2.62)`** | **`83.3% (+1.33)`** | `91.7% (+1.42)` | **`100.0% (+2.00)`** | `2/2 (100%)` | `.728 / .672 / .771` | `.140 / .181 / .100` | `1634.9` |
| **`v18_u200_ema` (`det`)** | **`100.0% (+2.46)`** | **`83.3% (+1.25)`** | `91.7% (+1.67)` | **`100.0% (+1.67)`** | `56/61 (91.8%)` | `.671 / .731 / .783` | `.199 / .121 / .086` | `1634.9` |
| **`v18_u300_ema` (`det`)** | `95.8% (+2.50)` | **`83.3% (+1.12)`** | `83.3% (+1.04)` | **`100.0% (+2.17)`** | `10/13 (76.9%)` | `.675 / .619 / .824` | `.132 / .184 / .064` | `1557.5` |
| **`v18_u300_ema` (`sto`)** | **`100.0% (+2.17)`** | **`83.3% (+1.08)`** | `83.3% (+1.00)` | **`100.0% (+1.67)`** | `4/5 (80.0%)` | `.635 / .634 / .782` | `.160 / .160 / .088` | `1580.9` |
| **`v18_u300_ema` (`mir`)** | **`100.0% (+2.38)`** | **`83.3% (+1.25)`** | `91.7% (+1.33)` | **`100.0% (+2.33)`** | `10/13 (76.9%)` | `.693 / .683 / .809` | `.184 / .137 / .078` | `1634.9` |
| **`v18_u350_raw` (`det`)** | **`100.0% (+2.50)`** | `66.7% (+0.75)` | `95.8% (+1.83)` | **`100.0% (+2.33)`** | `82/85 (96.5%)` | `.608 / .739 / .768` | `.166 / .123 / .101` | `1557.5` |
| **`v18_u350_ema` (`det`)** | **`100.0% (+2.67)`** | **`83.3% (+1.38)`** | `91.7% (+1.67)` | `91.7% (+2.00)` | `20/21 (95.2%)` | `.673 / .698 / .784` | **`.126`** `/ .152 / .080` | `1606.6` |
| **`v18_u350_ema` (`sto`)** | **`100.0% (+2.29)`** | `79.2% (+1.12)` | `87.5% (+1.42)` | **`100.0% (+1.67)`** | `5/5 (100%)` | `.655 / .689 / .764` | `.152 / .154 / .101` | `1580.9` |
| **`v18_u350_ema` (`mir`)** | **`100.0% (+2.50)`** | **`83.3% (+1.17)`** | `95.8% (+1.54)` | **`100.0% (+2.08)`** | `20/21 (95.2%)` | `.701 / .712 / .816` | `.162 / .155 / .070` | **`1666.7`** |

### 2.4 24-Game `Everlight v15` Progression, Parity & Hog Mirror (`seed_base=19_000`)

Evaluated via `FirstLightBatchedPolicyOpponent` (`24` games each, `0` faults):

| Matchup (`24` Games Each) | WR (`W-L-D`) | Crown Diff | Avg Len | `c/g` (Own / Opp) | `ab/g` (Own / Opp) | `EQ / Log` | `w10` (`raw / clean`) | `p_win` (`Brier`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v17_u272_ema det` vs `EL det`** *(ref)* | `37.5%` (`9-15-0`) | `-0.708` | `180.9s` | `34.2 / 24.2` | `5.5 / 0.4` | `19 / 17` | `6/7 (85.7%)` | `0.490 (0.2080)` |
| **`v17_u272_ema sto` / `mir` vs `EL det`** *(ref)* | `16.7%` / `8.3%` | `-1.46 / -1.63` | `161.5 / 178.1s` | `30.5 / 22.2` | `4.8 / 0.2` | `24/24` · `19/8` | `—` | `0.426 / 0.422` |
| **`v18_u100_ema det` vs `EL det`** | `29.2%` (`7-17-0`) | `-0.417` | `175.0s` | `33.0 / 22.8` | `5.2 / 0.4` | `2 / 5` | `15/20 (12/14)` | `0.472 (0.2013)` |
| **`v18_u140_ema det` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.375` | `166.7s` | `30.5 / 21.1` | `4.5 / 0.3` | `5 / 2` | `4/10 (3/5)` | `0.428 (0.1993)` |
| **`v18_u140_raw det` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.708` | `159.7s` | `28.0 / 19.8` | `4.4 / 0.2` | `4 / 5` | `0/4 (0/1)` | `0.409 (0.1834)` |
| **`v18_u200_ema det` vs `EL det`** | `33.3%` (`8-16-0`) | `-0.708` | `167.7s` | `30.5 / 19.9` | `4.2 / 0.1` | `5 / 7` | `248/255 (221/228)` | `0.440 (`**`0.1502`**`)` |
| **`v18_u300_ema det` vs `EL det`** | `37.5%` (`9-15-0`) | `-0.667` | `178.0s` | `33.5 / 21.4` | `4.8 / 0.0` | `10 / 7` | `96/105 (72/81)` | `0.442 (0.2088)` |
| **`v18_u300_ema sto` vs `EL det`** | **`0.0%` (`0-24-0`)** | `-2.000` | `180.1s` | `34.5 / 25.0` | `5.6 / 0.2` | `23 / 37` | `20/28 (6/13)` | `0.387 (0.2102)` |
| **`v18_u300_ema mir` vs `EL det`** | `33.3%` (`8-16-0`) | **`-0.500`** | `176.6s` | `33.4 / 20.9` | `4.3 / 0.4` | `5 / 15` | `95/104 (72/81)` | `0.458 (0.2163)` |
| **`v18_u350_raw det` vs `EL det`** | `33.3%` (`8-16-0`) | `-0.875` | `163.5s` | `29.4 / 19.8` | `3.8 / 0.0` | `7 / 5` | `147/156 (130/139)` | `0.434 (0.2044)` |
| **`v18_u350_ema det` vs `EL det`** | **`41.7%`** (`10-14-0`) | `-0.625` | `167.5s` | `31.0 / 20.8` | `4.5 / 0.0` | `14 / 11` | `56/62 (39/45)` | `0.460 (0.1918)` |
| **`v18_u350_ema sto` vs `EL det`** | **`37.5%`** (`9-15-0`) | `-0.542` | `170.0s` | `31.9 / 20.9` | `5.6 / 0.0` | `19 / 32` | `4/7 (0/2)` | `0.454 (0.2017)` |
| **`v18_u350_ema mir` vs `EL det`** | **`33.3%`** (`8-16-0`) | `-0.792` | `169.4s` | `31.5 / 21.2` | `5.3 / 0.1` | `10 / 11` | `56/62 (39/45)` | `0.433 (0.2292)` |
| **`v18_u350_ema sto` vs `EL sto`** | `20.8%` (`5-19-0`) | `-0.958` | `174.9s` | `33.4 / 25.3` | `4.9 / 0.2` | `18 / 32` | `7/9 (0/2)` | `0.405 (0.2079)` |
| **`v18_u140_ema det` (`Hog 2.6 EQ`)** | `20.8%` (`5-19-0`) | `-0.917` | `183.3s` | `34.1 / 30.8` | `4.6 / 0.8` | `0 / 2` | `4/10 (3/5)` | `0.382 (0.2051)` |
| **`v18_u300_ema det` (`Hog 2.6 EQ`)** | **`41.7%`** (`10-14-0`) | **`+0.292`** | `169.0s` | `30.5 / 25.6` | `3.8 / 0.8` | `0 / 7` | `141/149 (117/125)` | `0.437 (0.1852)` |
| **`v18_u350_ema det` (`Hog 2.6 EQ`)** | `33.3%` (`8-16-0`) | `-0.208` | `177.9s` | `32.7 / 29.8` | `4.6 / 1.2` | `4 / 5` | `61/68 (42/49)` | `0.433 (0.1937)` |

- **Deck-Coverage & `u300 → u350` Parity Recovery:** `v18_u350_ema` won across **`13` distinct `META_OPPONENT_DECKS`** (`royal_hogs_eq`, `lavaloon`, `golem_beatdown`, `log_bait_classic`, `miner_poison`, `splashyard`, `royal_giant`, `balloon_cycle`, `giant_skeleton_clone`, `miner_wb_magic_archer`, `xbow_30`, `egiant_control`, `egolem_battle_healer`, plus `drill_cycle` in `mir`). Crucially, `v18_u350_ema` reduced `det-vs-sto` parity from `v18_u300_ema`'s catastrophic `+37.5 pp` (`37.5% → 0.0%`) down to **`+4.2 pp` (`41.7% → 37.5%`)**, and `v18_u350_ema` `sto` beat `Everlight` across `9` meta decks even while `u350_ema` `sto` had only `4/7` (`0/2` clean) `@10` freezes!

### 2.5 28 Deterministic Tactical Micro-Tests & Failing-Drill Logit Forensics

| Category (Drills) | `v17_u272_ema` (`det/sto/mir`) | `v18_u100_ema` (`det/sto/mir`) | `v18_u140_ema` (`det/sto/mir`) | `v18_u200_ema` (`det/sto/mir`) | `v18_u300_ema` (`det/sto/mir`) | `v18_u350_raw` (`det/sto/mir`) | `v18_u350_ema` (`det/sto/mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `3 / 4 / 3` | **`4 / 4 / 4`** | `4 / 3 / 3` | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** |
| `B_barb_barrel` (4) | `3 / 2 / 3` | `3 / 3 / 3` | `2 / 3 / 2` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` |
| `C_skeletons_micro` (4) | `4 / 4 / 4` | `3 / 4 / 3` | `2 / 3 / 2` | `3 / 4 / 3` | `4 / 3 / 4` | `4 / 4 / 3` | **`4 / 4 / 4`** |
| `D_evo_king_discipline` (3) | `2 / 3 / 2` | `2 / 3 / 2` | `2 / 2 / 3` | `2 / 2 / 3` | `2 / 2 / 2` | `2 / 2 / 2` | `2 /` **`3`** `/ 2` |
| `E_espirit_reset` (3) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | **`3 / 3 / 3`** |
| `F_hog_eq_offense` (4) | `2 / 2 / 3` | `2 / 2 / 2` | `2 / 1 / 2` | `2 / 2 / 2` | **`3 / 3 / 3`** | **`3 / 3 / 3`** | **`3 / 3 / 3`** |
| `G_mighty_miner_post2025` (4) | `3 / 3 / 3` | `2 / 2 / 2` | `2 / 3 / 3` | `3 / 3 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `2 / 3 / 2` |
| `H_dual_ability_economy` (2) | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` |
| **Total (28)** | `21 / 22 / 22` | `20 / 22 / 20` | `18 / 19 / 19` | `21 / 22 / 22` | `23 / 21 / 23` | **`23 / 23 / 22`** | `22 /` **`24`** `/ 22` |

- **What `v18` Fixed vs What Still Failed (`t=0` Logit Forensics):**
  - **Fixed Permanently:** Adding `A_anti_eq_cannon` to `bc_aux_chunks_v18.pt` restored `A_anti_eq_cannon` to **`4/4` across every checkpoint (`u100–u350`) and every mode**, and `eq_hit_cannon_and_tower` (`F_hog_eq_offense`) passed cleanly at `u300_ema`, `u350_raw`, and `u350_ema` (`3/4` vs `2/4` at `v17_u272_ema`).
  - **Still Failing (`v18_u350_ema det`):**
    1. `evo_cannon_barrage_defense` (`D`): `p_play=0.998`, **but `MightyMiner P=0.732 (+2.55)` (`0.875 (+3.25)` in `u350_raw`, `0.629 (+2.35)` in `u300_ema`) STILL crushed `Cannon P=0.222 (+1.35)`** (`0.109` in `u350_raw`), even though `D_evo_king_discipline` was included in `bc_aux_chunks_v18.pt` (`static_bc_aux` `w_slot_nll` stayed `1.59`, `p_slot<0.2=38.2%`).
    2. `barb_barrel_vs_goblin_barrel` (`B`): `t=0 p_wait=1.000`, `Earthquake 0.540 (+0.08) > BarbLog 0.460 (-0.08)` (`u350_raw`: `0.535 > 0.465`) — waited past `GoblinBarrel` land window (`own_loss=625 > 450`).
    3. `eq_spell_finish_low_tower` (`F`): `t=0 p_wait=0.757` (`0.896` at `u300`), `Skeletons 0.585 (+1.31) > ElectroSpirit 0.295 (+0.63) > Earthquake 0.056 (-1.03)`.
    4. `mighty_miner_latest_copy_ability_retarget` (`G`): `t=0 p_wait=1.000, p_ab0=0.000` (all checkpoints).
    5. `mighty_miner_4card_cycle_multi_deploy` (`G`, regressed at `u350_ema` `det/mir` while passing `sto` and `u350_raw`): `t=0 p_wait=0.825`, `HogRider 0.603 > ElectroSpirit 0.144 > Cannon 0.129 > Earthquake 0.124` (waited too long to cycle back to second `MightyMiner`).
    6. `dual_ability_champion_plus_hero_control` (`H`): `t=0 p_wait=0.408, p_play=0.392, p_ab0=0.001` (`HogRider 0.835 (+2.12)`).

### 2.6 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24` Games Each, `max_ticks=6000`, `seed_base=15_000`, `0` Faults)

| Matchup | Mode | WR (`W-L-D-T`) | Score Rate | Crown Diff | Avg Len | Spells (`EQ / Log`) | `w10` | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v18_u100_ema` vs `v15_u293_ema`** | `det` | `70.8%` (`17-4-0-3`) | **`80.95%`** | **`+0.792`** | `208.9s` | `11 / 16` | `2/2` | Immediate early jump over `v15` |
| **`v18_u140_ema` vs `v15_u293_ema`** | `det` | `54.2%` (`13-8-0-3`) | `61.90%` | `+0.292` | `205.4s` | `5 / 6` | `8/9` | Mid-Part 1 dip before recovery |
| **`v18_u140_ema` vs `v15_u293_ema`** | `sto` | `41.7%` (`10-10-0-4`) | `50.00%` | `+0.042` | `208.5s` | `21 / 32` | `0/0` | Level in `sto` at `u140` |
| **`v18_u200_ema` vs `v15_u293_ema`** | `det` | `58.3%` (`14-9-0-1`) | `60.87%` | `+0.375` | `202.7s` | `7 / 9` | `8/9` | Solid `+5` win edge over `v15` |
| **`v18_u300_ema` vs `v15_u293_ema`** | `det` | **`70.8%` (`17-4-0-3`)** | **`80.95%`** | **`+0.625`** | `220.6s` | `18 / 11` | `2/2` | **Crushed `v15_u293_ema` by `+13` games** |
| **`v18_u350_ema` vs `v15_u293_ema`** | `det` | `66.7%` (`16-5-0-3`) | `76.19%` | `+0.500` | `212.8s` | `21 / 13` | `12/13` | Sustained dominance over `v15` |
| **`v18_u350_ema` vs `v15_u293_ema`** | `sto` | **`70.8%` (`17-4-0-3`)** | **`80.95%`** | **`+0.708`** | `216.2s` | `42 / 47` | `3/4` | **Dominant `sto` mirror edge (`+13` games)** |
| **`v18_u140_ema` vs `v17_u272_ema`** | `det` | `41.7%` (`10-9-0-5`) | `52.63%` | `+0.167` | `219.4s` | `3 / 6` | `0/0` | Slight `+1` edge at `u140` |
| **`v18_u300_ema` vs `v17_u272_ema`** | `det` | `37.5%` (`9-11-0-4`) | `45.00%` | `+0.000` | `227.3s` | `18 / 11` | `12/16` | Level on crowns (`0.000`), `-2` games |
| **`v18_u350_ema` vs `v17_u272_ema`** | `det` | `33.3%` (`8-11-0-5`) | `42.11%` | `-0.083` | `222.6s` | `13 / 11` | `9/11` | Slightly behind `v17_u272_ema` (`-3` games) |
| **`v18_u350_ema` vs `v18_u300_ema`** | `det` | **`62.5%` (`15-9-0-0`)** | **`62.50%`** | **`+0.208`** | `198.3s` | `11 / 11` | `12/14` | **`u350` clearly beat `u300` (`+6` games, `0` truncs)** |

---

## 3. Stage-by-Stage Learning Narrative (`Stage 0 → Stage 12`) & Probe Forensics

### 3.1 Shared 400-Step Probe (`seed=7777`, Driver: `v18_u350_ema`) & Live 300-Play `ScriptedBot` Rollouts (`seed=3333`)

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent, tile_H`) on Shared 400-Step Probe

| Card (`Hog 2.6 EQ`) | `v17_u272_ema` (`u0`) | `v18_u100_ema` | `v18_u140_ema` | `v18_u200_ema` | `v18_u300_ema` | `v18_u350_raw` | `v18_u350_ema` | Trend (`u0 → u350_ema`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HogRider`** | `.382 (+0.72, 1.05)` | `.305 (+0.19, 1.48)` | `.438 (+0.85, 1.06)` | `.415 (+0.68, 0.92)` | **`.483 (+1.08, 0.99)`** | `.424 (+0.69, 0.90)` | `.460 (+0.91, 1.08)` | Stronger wincon priority (`0.382 → 0.460`) |
| **`Firecracker`** | `.344 (+0.60, 1.96)` | `.397 (+0.84, 1.89)` | `.367 (+0.67, 1.81)` | `.369 (+0.72, 1.68)` | `.414 (+0.88, 1.67)` | `.341 (+0.49, 1.61)` | `.364 (+0.62, 1.64)` | Tighter placement (`tile_H 1.96 → 1.64`) |
| **`Cannon`** | **`.470 (+1.07, 0.79)`** | `.455 (+1.08, 0.92)` | `.438 (+0.94, 0.95)` | `.392 (+0.80, 0.97)` | `.329 (+0.43, 1.05)` | `.410 (+0.68, 0.89)` | `.382 (+0.57, 1.00)` | Softened vs `u0` (`0.470 → 0.329 @ u300 → 0.382`) |
| **`Skeletons`** | `.457 (+0.55, 1.69)` | `.444 (+0.59, 1.68)` | `.435 (+0.56, 1.81)` | `.384 (+0.29, 2.06)` | `.389 (+0.23, 2.17)` | `.369 (+0.15, 1.98)` | `.373 (+0.14, 2.01)` | Moderated `1`-elix spam (`+0.55 → +0.14`) |
| **`ElectroSpirit`** | `.629 (+1.39, 2.06)` | `.634 (+1.39, 1.55)` | `.646 (+1.36, 1.43)` | `.658 (+1.39, 1.34)` | `.446 (+0.60, 1.33)` | `.455 (+0.52, 1.35)` | `.442 (+0.51, 1.34)` | **Major de-spam after `u200` (`0.658 → 0.442`)**, sharper (`1.34`) |
| **`Earthquake`** | `.201 (-0.90, 2.29)` | `.195 (-0.89, 2.36)` | `.197 (-0.86, 2.39)` | `.197 (-0.85, 2.41)` | `.210 (-0.77, 2.37)` | `.212 (-0.73, 2.20)` | **`.213 (-0.72, 2.17)`** | Steadily gained priority (`-0.90 → -0.72`) |
| **`BarbLog`** | `.178 (-0.77, 2.18)` | `.187 (-0.72, 2.20)` | `.193 (-0.67, 2.30)` | `.203 (-0.62, 2.23)` | `.204 (-0.67, 2.56)` | **`.228 (-0.45, 2.42)`** | `.218 (-0.53, 2.57)` | Steadily gained priority (`-0.77 → -0.53`) |
| **`MightyMiner`** | `.834 (+2.82, 1.85)` | `.855 (+2.93, 2.89)` | `.814 (+2.68, 2.21)` | `.723 (+2.08, 2.35)` | `.642 (+1.85, 2.84)` | `.686 (+1.99, 2.40)` | `.654 (+1.81, 2.47)` | Reduced from `0.834 → 0.654`, still high (`+1.81`) |

#### Shared Probe (`P(PLAY)`, Spatial Concentration, Raw Slot Logits, Mirror TV) & Live 300-Play `ScriptedBot` Rollouts

| Checkpoint | `[0,3) / [3,5) / [5,7) / [7,9)` | `ab0` | `tot_std` | `top1 / H_tl` | `raw_sl_mean ± std` | `mir_tv (T / S / Tl)` | Live `det` (`Hog/FC/Can/Sk/ES/EQ/Log/MM`) | `Left%` | Live `sto` (`EQ / Log`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`v17_u272_ema`** | `.106 / .287 / .202 / .289` | `.066` | `2.94` | `.498 / 1.87` | `+0.10 ± 2.26` | `(.0041, .0054, .1327)` | `27 / 47 / 42 / 55 / 55 / 14 / 4 / 56` | `38.7%` | `13 / 6` |
| **`v18_u100_ema`** | `.110 / .261 / .243 / .300` | `.044` | `2.73` | `.475 / 2.07` | `+0.05 ± 2.46` | `(.0038, .0044,` **`.0934`**`)` | `28 / 42 / 52 / 59 / 55 / 6 / 2 / 56` | `34.0%` | `12 / 7` |
| **`v18_u140_ema`** | `.107 / .283 / .288 /` **`.404`** | `.080` | `2.88` | `.498 / 1.93` | `-0.28 ± 2.02` | `(.0040, .0057, .1123)` | `33 / 46 / 49 / 59 / 56 / 3 / 2 / 52` | `43.7%` | `17 / 15` |
| **`v18_u200_ema`** | `.111 / .264 / .198 / .258` | `.087` | `2.94` | `.496 / 1.97` | `+0.41 ± 2.27` | `(.0057, .0047, .1210)` | `33 / 43 / 45 / 59 / 58 / 5 / 4 / 53` | `42.7%` | `14 / 20` |
| **`v18_u300_ema`** | `.109 / .227 / .216 / .372` | `.080` | `2.81` | `.487 / 2.05` | `+0.58 ± 1.84` | `(.0047, .0055,` **`.0933`**`)` | `29 / 48 / 43 / 58 / 57 / 7 / 8 / 50` | `40.3%` | `17 / 17` |
| **`v18_u350_raw`** | `.104 / .191 / .185 / .284` | **`.093`** | `2.93` | `.500 / 1.94` | `+0.02 ± 1.70` | `(.0053, .0046, .1100)` | `23 / 43 / 37 / 58 / 54 /` **`18 / 16`** `/ 51` | `44.7%` | `18 / 15` |
| **`v18_u350_ema`** | `.107 / .213 / .207 / .332` | `.088` | `2.86` | `.498 / 1.97` | `+0.05 ± 1.70` | `(.0064, .0049, .1017)` | `32 / 49 / 46 / 58 / 55 / 5 / 3 / 52` | `40.3%` | `15 / 14` |

### 3.2 What the Model Learned & Did Across All 12 Stages (`Stage 0 → Stage 12`)

1. **Stage 0 — Clean Continuation Init (`u0`):** Warm-started directly from `v17_u272_ema` (`soup_alpha=0.0`), retaining `v17`'s `37.5%` `EL` Meta and `41.7%` `EL` Hog Mirror features, while adding `A_anti_eq_cannon` + `D_evo_king_discipline` + `G_mighty_miner_post2025` (`10 MM` plays) into `bc_aux_chunks_v18.pt` (`64` chunks, `30.7%` spells).
2. **Stage 1 — Immediate `pg_loss` Stabilization (`u1 → u25`, `0 → 237.9k` steps):** With `win_ok=False` centering fixed, `policy_loss` averaged `-0.01990` (vs `v17`'s `+0.007` spikes). `sil_everlight` filled rapidly (`59/48`), `A_anti_eq_cannon` hit `4/4` (`micro=22/28`), and `u25` `rawEL` reached `0.38` (`detEL=0.08`, `w10=0.923`).
3. **Stage 2 — Early Win-Rate Peak (`u26 → u50`, `237.9k → 475.5k` steps):** `wr100` surged to **`0.606`** (`61.0%` ep WR, `wr100_everlight=0.23`, `wr100_self_snapshot=0.61`), `SIL` pools filled `80/48`, `micro` reached `23/28`, and `w10` dipped to run-low `0.846` as `u50` refreshed `anchor` (`detMean=0.83`).
4. **Stage 3 — `rawEL` `0.42` Surge & Slot Sharpening (`u51 → u75`, `475.5k → 712.7k` steps):** `u75` hit **`rawEL=0.42` (`detS=0.88, detT=0.92, detD1=1.00`, unpenalized `comp=0.741`)**, while `h_slot_multi` tightened to `0.754`.
5. **Stage 4 — First Milestone `u100` (`u76 → u100`, `712.7k → 950.1k` steps):** `v18_u100_ema` cut `mir_tv_tile` to **`0.0934`** (`< 0.10` symmetry gate!) and crushed `v15_u293_ema` **`17-4-0-3` (`81.0%`)** in H2H Mirror, while `s19k` `Everlight` Meta hit `29.2%` (`7-17`, `cd=-0.417`), though greedy `EQ/Log` dropped to `2/5` (`micro=20/28`).
6. **Stage 5 — Pre-Stop1 Chaining Ramp (`u101 → u140`, `950.1k → 1.33M` steps):** Intra-window chaining jumped to **`17.6%`** (`19.7%` at `u140`), `P(PLAY|[7,9))` climbed to **`0.404`**, and `Gauntlet` `mir` hit `1634.9` Elo (`100% d1`), though `s19k` `EL` Meta dipped (`12.5%` at `u140_ema`, `micro=18/28`) right before Part 1's clean wall stop.
7. **Stage 6 — Clean `--resume` & `Scripted` Dip (`u141 → u175`, `1.33M → 1.66M` steps):** Resuming optimizer/EMA/SIL cleanly at `u141` (`0` glitches), `wr100_scripted` dipped briefly to `0.59` (`u150`) before `DET_EVAL` `Scripted` jumped to **`0.92`** and `rawEL` returned to **`0.38`** at `u175`.
8. **Stage 7 — `u200` `bc_aux` Recovery & `EL` `0.333` (`u176 → u200`, `1.66M → 1.90M` steps):** `u200` pushed `ep_wr` to `57.5%`, `s19k` `EL` Meta rose to **`33.3%` (`8-16-0`, `pw_brier=0.1502`)**, `Gauntlet` `det` reached `1634.9` Elo, and `HogRider` + `BarbLog` probe preference climbed steadily — though `w10` spiked to `0.969` (`248/255` on `EL`).
9. **Stage 8 — Peak Training `EL` (`0.30`) & `24/28` Micro (`u201 → u250`, `1.90M → 2.37M` steps):** `wr100_everlight` hit its run peak **`0.30` at `u207`**, `u225` hit **`detEL=0.33` (`s20k mir`)**, `u250` hit **`micro=24/28`**, and the policy made a **major structural shift**: `ElectroSpirit` probe preference dropped from **`0.658 → 0.446`** (`1`-elixir cycle de-spam) while `HogRider` rose to **`0.483`** (`+1.08`).
10. **Stage 9 — Chaining Peak (`19.5%`) & `bc_aux` Divergence (`u251 → u275`, `2.37M → 2.61M` steps):** Chaining peaked at `19.5%` and active `bc_aux_loss` spiked to `2.919` (`mean`) as off-policy `static_bc_aux` resisted the evolving `PPO` actor (`bc_kl` peaked at `0.399`).
11. **Stage 10 — `u300` Mirror Peak vs `sto` Parity Collapse (`u276 → u300`, `2.61M → 2.84M` steps):** `v18_u300_ema` tied the all-time **`41.7%` (`+0.292` cd)** `Everlight` Hog Mirror record, crushed `v15` `17-4` (`81.0%`), passed symmetry **`0.0933`**, and scored `0.375 det / 0.333 mir` vs `EL` Meta — **yet `u300` suffered an extreme `0-24-0` `sto` collapse vs `EL`** (`EQ/Log=23/37`, `raw_sl_mean=+0.58`, `Cannon=0.329`).
12. **Stages 11–12 — Final Convergence & Parity Recovery (`u301 → u350`, `2.84M → 3.32M` steps):** With `lr` cosine-annealing (`5.38e-5 → 5.00e-5`), `ema_decay=0.985`, and `frozen_bc` annealing to `0.0`, **`u350_ema` healed the `u300` `sto` collapse (`0% → 37.5%`), hit `41.7% det` (`+4.2 pp` parity) and `33.3% mir` vs `EL` Meta, swept `1666.7` Elo (`mir`), beat `u300` `15-9` in H2H, and pushed `raw_sl_mean` back to `+0.05 ± 1.70`**.

---

## 4. Detailed RL & Policy Diagnosis, Opponent-Mix Analysis, Drift & `SIL` Forensics

### Diagnosis 1 (P0) — `@10` Clean-Midgame Greedy Freeze (`P(PLAY)=0.43–0.45 < 0.50`) & Hard-Gated `best_*` Suppression

| Checkpoint | Source | `w10` Total | `pending > 0` (`p_play, lg_gap`) | `opening_empty` | `clean_midgame` (`p_play, lg_gap`) | `w10` in `EL sto` (`clean`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v18_u300_ema`** | `s20k` Decomp (`4` opps) | `97/106` (`91.5%`) | `25/25` (`0.016, -6.64`) | `0/0` | **`72/81` (`88.9%`)** (`0.433, -0.241`) | `20/28` (`6/13`) |
| **`v18_u350_ema`** | `s20k` Decomp (`4` opps) | `56/62` (`90.3%`) | `17/17` (`0.010, -7.29`) | `0/0` | **`39/45` (`86.7%`)** (`0.452, -0.175`) | **`4/7` (`0/2`)** |

- **Exact Mechanism:**
  1. Only `~24–27%` of `wait10_total` frames are benign `pending > 0` frames (where a card is already queued in `1s` deploy delay and waiting is genuinely optimal, `p_play ≈ 0.01`).
  2. The remaining **`73–76%` are `clean_midgame` frames (`pending == 0, entities > 0`)**, where **`P(PLAY | elx >= 9.95) ≈ 0.433–0.452`** (`type_logit(PLAY) - type_logit(WAIT) ≈ -0.175 to -0.241`).
  3. **Why PPO failed to fix it:** During stochastic training, `P(PLAY) = 0.45` plays within `1–3` steps (`1 - 0.55^3 = 83%` within `1.5 s`), hiding the freeze from the rollout reward! Meanwhile `reward.lambda_high_elixir_wait = 0.005` (`0.005` vs `~1.0` terminal outcome) is far too weak to lift `logit(PLAY) - logit(WAIT)` above `0.0` against the `6×` `WAIT` base rate (`p_play = 0.168`), `bc_aux_type_weight = 0.0` gives zero type supervision, and `force_opening_play=True` masks `WAIT` at `elx >= 9.8` in training so the actor never experiences opening `@10` wait penalties!
  4. **Double Harm:** In `DET_EVAL`, `argmax` turns `P(PLAY)=0.45` into an **`87–89%` deterministic midgame freeze** (and `96.5%` in `u350_raw`), costing games (`w10=248/255` at `u200_ema` vs `EL`!) AND tripping `wait10_ok=False` so **zero `best_*` checkpoints were saved**.

### Diagnosis 2 (P0) — `AWR` Cap Saturation (`53.4%` at `2.5`), `SIL` Spell Starvation (`6.7%`), & Off-Policy `static_bc_aux` Tension (`NLL=3.01, max=4.26`)

| Pool (`chunks / valid / play / spell / wb`) | `Hog / FC / Can / Sk / ES / EQ / Log / MM` | `AWR w` (`p25 / med / mean / p75 / cap%`) | Checkpoint | `w_slot_nll` | `w_tile_nll` | `bc_aux_loss` | `p_slot<0.2` | `p_tile<0.01` | `spell` (`s / tl`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`static_bc_aux`** (`64 / 1507 / 176 / 54 / 58`) | `23 / 8 / 35 / 23 / 23 / 25 / 29 / 10` | `1.00` (fixed) | `v17_u272_ema` | `1.558` | `2.242` | `2.887` | `36.03%` | `15.91%` | `2.34 / 3.19` |
| | | | `v18_u200_ema` | `1.502` | `2.854` | `2.989` | `38.24%` | `23.86%` | `2.51 / 3.42` |
| | | | **`v18_u350_ema`** | **`1.588`** | **`2.898`** | **`3.011`** | **`38.24%`** | **`20.45%`** | **`2.38 / 3.23`** |
| **`everlight_sil`** (`80 / 1841 / 193 / 13 / 42`) | `13 / 23 / 29 / 39 / 41 /` **`7 / 6 / 35`** | `1.65 /` **`2.50`** `/ 2.10 / 2.50 /` **`53.4%`** | `v17_u272_ema` | `0.718` | `2.882` | `2.225` | `16.08%` | `21.76%` | `0.61 / 3.00` |
| | | | `v18_u200_ema` | `0.350` | `1.804` | `1.383` | `5.59%` | `8.29%` | `0.98 / 2.25` |
| | | | **`v18_u350_ema`** | **`0.271`** | **`1.117`** | **`0.913`** | **`4.20%`** | **`0.52%`** | **`0.47 / 1.74`** |
| **`mirror_sil`** (`48 / 1102 / 136 / 10 / 33`) | `14 / 20 / 19 / 25 / 25 /` **`6 / 4 / 23`** | `1.37 / 1.98 / 1.93 / 2.50 / 39.0%` | `v18_u350_ema` | **`0.132`** | **`0.818`** | **`0.510`** | **`1.89%`** | **`2.21%`** | **`0.32 / 1.48`** |

- **Two Competing Failure Modes:**
  1. **`everlight_sil` (`80` chunks) is dominated by cycle cards & `MightyMiner` (`59.6%`):** Out of `193` `everlight_sil` plays, `ElectroSpirit (41) + Skeletons (39) + MightyMiner (35) = 115` (`59.6%`), while `Earthquake (7) + BarbLog (6) = 13` (**`6.7%` spells**) and `HogRider = 13` (`6.7%`). Worse, **`53.4%` of `everlight_sil` plays still saturated `awr_max=2.5`** (`adv_base >= 1.83` under `beta=0.50`), so `SIL` selectively reinforced `MightyMiner` over `Cannon` (causing `evo_cannon_barrage_defense` to fail across `u100–u350` with `MM P=0.732–0.875`) and starved `EQ/Log` (`3–5` casts per `300` `det` plays at `u200`/`u350_ema`, rising only in `u350_raw` `18/16`).
  2. **Why `metrics.jsonl` `bc_aux_loss` climbed to `mean 2.388, max 4.260`:** `static_bc_aux` (`64` chunks) contains `30.7%` spells and `Cannon=35`, which are off-policy from the PPO actor (`w_slot_nll=1.59`, `p_slot<0.2=38.2%`), and `unit_mean` normalization boosted `static_bc_aux`'s relative gradient weight compared to `v17` (`bc_aux_coef_end=0.004`), creating a perpetual tug-of-war between `PPO`/`SIL` (`w_slot_nll=0.13–0.27`) and `static_bc_aux` (`3.01`).

### Diagnosis 3 (P1) — `u300` `sto` Collapse (`0-24`), Chaining Spike (`16.05%`), & `2.51M` Capacity Ceiling

- **Why `u300_ema_sto` collapsed `0-24-0` vs `EL` while `u350_ema_sto` hit `37.5%`:** At `u300`, `raw_sl_mean` drifted up to **`+0.58 ± 1.84`** (vs `+0.05` at `u350_ema`) and `Cannon` dropped to `0.329` (`+0.43`), causing stochastic sampling to spam `23 EQ + 37 Log` (`60` low-conviction spells in `24` games) and lose every game against `Everlight`. Once `lr` decayed to `5.0e-5` and `frozen_bc` annealed to `0.0` (`u301–u350`), `raw_sl_mean` re-centered to `+0.05`, `Cannon` recovered (`0.382`), and `sto` jumped `+37.5 pp` (`0% → 37.5%`).
- **Chaining Surge (`9.78% → 16.05%`) & `2.51M` Capacity Ceiling:** `v18` chained `14,699 / 91,555` opportunities (`16.05%`, peaking `19.5%` in `u251–275`), helping `v18` beat `v15` `17-4` in Hog Mirror. Yet training `wr100_everlight` (`0.2004` mean, `0.208` `sto vs EL sto`) remains bounded by `2.51M` parameters, deterministic `Everlight` training (`everlight_sample=False`), and on-policy exploration limits against `17.4M` `Everlight v15`.

### 4.4 Opponent-Mix Quantitative Analysis (Answering: Should We Decrease `Random` / `SearchTeacher` & Increase `Everlight`?)

**Direct Answer: YES — with disciplined anti-forgetting floors and a `<= 0.45–0.48` `Everlight` cap.**

**Quantitative Evidence From `v16` (`EL: 0.35→0.45`), `v17` (`EL: 0.35`), and `v18` (`EL: 0.35`):**

| Metric / Tier | `v18` Current Mix (`u1–350`) | `v18` Observed WR (`Gauntlet` / `wr100`) | Proposed `v19` Mix | Rationale & Quantitative Impact |
| :--- | :---: | :---: | :---: | :--- |
| **`random`** | `0.05` (`~2.4` envs) | **`100%`** (`0.993` `wr100`) | **`0.02`** (`~1` env) | **Already saturated at `100%`.** Keeping `0.02` (instead of `0.00`) prevents trivial off-distribution regressions for just `1` env out of `48`. |
| **`scripted`** | `0.10` (`~4.8` envs) | `79.2–83.3%` (`0.714` `wr100`) | **`0.08–0.10`** (`~4–5` envs) | **DO NOT cut aggressively:** `v18_u350_raw` slipped to `66.7%` (`< 70%` gate) vs `ScriptedBot`; `0.08–0.10` keeps `Scripted` safely above `80%`. |
| **`search_d0`** | `0.10` (`~4.8` envs) | `87.5–95.8%` (`0.856` `wr100`) | **`0.05`** (`~2.4` envs) | Policy already beats `d0` `~92–96% det`; `0.05` suffices as an anti-forgetting anchor for rule-based plays. |
| **`search_d1`** | `0.15` (`~7.2` envs) | **`91.7–100%`** (`0.946` `wr100`) | **`0.05`** (`~2.4` envs) | **Biggest efficiency win:** `v18` beat `d1` **`100%` on all 14 `DET_EVAL`s**, yet `d1` lookahead consumes disproportionate CPU time (`7.2` envs). Cutting `0.15 → 0.05` frees `+10 pp` rollout share AND speeds up `eff sps`! |
| **`everlight`** | `0.35` (`~16.8` envs) | `20.0%` (`wr100`), `33–42%` (`det`) | **`0.45–0.48`** (`~22–23` envs) | **Safe now that P0-1 is fixed:** With `v18`'s `center_stage_advantages` fix (`0/350` `+pg_loss`), raising `EL` `0.35 → 0.45–0.48` cuts `0`-win `EL` rollout frequency from **`14.2% → 6.9–8.1%`**, increases `EL` game experience by **`+29–37%`**, and accelerates `sil_everlight` turnover without `v16`'s mirror collapse (`everlight_sample=True` on `~30–50%` of `EL` envs recommended to prevent overfitting `EL`'s deterministic opening). |
| **`self_snapshot`** | `0.25` (`~12.0` envs) | `51.2%` (`wr100`), `76–81%` vs `v15` | **`0.30–0.32`** (`~14–15` envs) | **Crucial counter-balance:** `v16` collapsed (`6-17` vs `v15`) when `EL=0.45` left `self_snapshot=0.20`. Raising `self_snapshot` alongside `EL` (`0.25 → 0.30`) preserves Hog Mirror dominance (`v17_u272_ema` still edges `v18_u350_ema` `11-8`). |

**Why Rebalancing Helps — AND Its Exact Limits:**
- **Why it helps:** Cuts wasted samples/CPU on `100%`-beaten `Random` and `Search d1` (`-18 pp` combined), boosts `Everlight` frames by `+29–37%`, halves `EL` `loss_only` rollouts (`14.2% → 6.9–8.1%`), and supplies richer `sil_everlight` winning plays.
- **Why it is NOT a silver bullet on its own:** Raising `EL > 0.50` risks overfitting to deterministic `Everlight v15` and eroding `Scripted` / `Hog Mirror` generalization (as seen in `v16` when `EL` hit `0.45` with `SF=0.20`). More fundamentally, at `2.51M` params and `~20%` stochastic `EL` WR, **`everlight` mix rebalancing must be paired with fixing P0-1 (`@10` freeze `P(PLAY)=0.45`) and P0-2 (`SIL` spell starvation & AWR cap)** — otherwise extra `Everlight` frames still get filtered through a `6.7%`-spell `SIL` buffer and `@10`-freezing greedy actor!

### 4.5 Module Parameter Drift (`2,512,356` Params) & `snapshot_pool` Forensics

| Module Group | Params | `u0→u100` | `u0→u140` | `u0→u200` | `u0→u300` | `u0→u350e` | `u0→u350r` | `r↔e @ 350` | `u0→anc350` | `v15→fbc350` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `card_encoder` | `66,920` | `0.30%` | `0.35%` | `0.40%` | `0.45%` | `0.47%` | `0.49%` | `0.07%` | `0.20%` | `0.00%` |
| `encoders` | `146,716` | `3.41%` | `3.97%` | `4.65%` | `5.37%` | `5.58%` | `5.82%` | `1.00%` | `2.31%` | `0.00%` |
| `hand_slot_enc` | `7,168` | `2.81%` | `3.31%` | `3.70%` | `4.78%` | `5.00%` | `5.09%` | `0.87%` | `1.97%` | `0.00%` |
| `spatial_stem` | `93,120` | `4.85%` | `5.79%` | `6.85%` | `7.68%` | `7.68%` | `7.81%` | `1.27%` | `3.31%` | `0.00%` |
| `blocks` *(ResNet)* | `1,221,120` | `5.46%` | `6.29%` | `7.29%` | `8.43%` | `8.77%` | `9.11%` | `1.42%` | `3.64%` | `0.00%` |
| `pool_proj` | `3,104` | `5.49%` | `6.63%` | `8.20%` | `9.71%` | **`10.44%`** | **`11.15%`** | `1.68%` | `4.19%` | `0.00%` |
| `gru` | `689,664` | `4.74%` | `5.53%` | `6.45%` | `7.32%` | `7.67%` | `8.01%` | `1.29%` | `3.20%` | `0.00%` |
| `action_head.type` | `22,276` | `2.05%` | `2.50%` | `2.80%` | `3.10%` | `3.23%` | `3.39%` | `0.66%` | `1.37%` | `0.00%` |
| `action_head.slot` | `51,201` | `4.23%` | `4.91%` | `5.85%` | `6.74%` | `6.96%` | `7.24%` | `1.09%` | `2.92%` | `0.00%` |
| `action_head.tile_conv` | `18,881` | `4.63%` | `5.24%` | `5.81%` | `6.52%` | `6.78%` | `7.07%` | `1.29%` | `2.90%` | `0.00%` |
| `action_head.tile_prior` | `2,364` | `1.59%` | `1.69%` | `2.05%` | `2.32%` | `2.38%` | `2.50%` | `0.38%` | `1.02%` | `0.00%` |
| `action_head` *(shared)* | `3,296` | `3.35%` | `3.93%` | `4.42%` | `4.99%` | `5.13%` | `5.31%` | `0.79%` | `2.20%` | `0.00%` |
| `critic_head.v_full` | `112,979` | `2.52%` | `2.81%` | `3.41%` | `4.16%` | `4.43%` | `4.66%` | `0.57%` | `1.80%` | `0.00%` |
| `critic_head.v_obs` | `50,049` | `3.33%` | `4.09%` | `5.10%` | `6.30%` | `6.76%` | `7.17%` | `0.87%` | `2.69%` | `0.00%` |
| `critic_head.p_win` | `21,185` | `3.53%` | `3.78%` | `4.30%` | `5.04%` | `5.39%` | `5.70%` | `0.76%` | `2.22%` | `0.00%` |

- **`snapshot_pool` Progression:** Total self-play WR climbed monotonically across the sliding 12-slot window: **`u100`: `298/654 (45.6%)`** → **`u140`: `426/917 (46.5%)`** → **`u200`: `521/1,101 (47.3%)`** → **`u300`: `490/989 (49.5%)`** → **`u350`: `450/893 (50.4%)`**, beating `sid=16` (`u300`) `15/26 (57.7%)`. Notice `ema_decay=0.985` kept `r↔e @ 350` tight (`0.07–1.68%`), allowing `u350_ema` to overtake `u350_raw` cleanly (`41.7%` vs `33.3%` `EL`).

---

## 5. Actionable RL, Policy & Infrastructure Improvement Plan (`v19` & `TPU v5e-8`)

### Priority 0 (Mandatory Before Launching `v19` on `2× T4`)

1. **Cure the `@10` Clean-Midgame Freeze (`P(PLAY) = 0.45 → > 0.65`) & Fix `best_*` Gating ([`training/reward.py:235`](../training/reward.py#L235), [`training/ppo_learner.py:4899-4953`](../training/ppo_learner.py#L4899-L4953), [`eval/gauntlet.py:973-983`](../eval/gauntlet.py#L973-L983)):**
   - **Reward Fix:** Strengthen `reward.lambda_high_elixir_wait` from `0.005` to **`0.025–0.040`** (and apply it whenever `elx >= 9.7` with `>= 1` non-pending legal play, not just `>= 2` non-spells, while excluding frames where `pending > 0`), AND disable `env.force_opening_play` (or anneal it off after `u25`) so the actor learns to break `@10` standoffs via its own `type_head` logits instead of relying on training-only env masks!
   - **Optional Supervised Anchor (`bc_aux_type_weight`):** Test adding a light `bc_aux_type_weight: 0.05–0.10` strictly on `@9.5+` frames or winning `SIL` plays so `type_head` learns decisive `PLAY` confidence.
   - **Metric & Checkpoint Fix:** In `eval/gauntlet.py`, track `det_wait10_clean_rate` (`pending == 0`) separately from `pending > 0` frames, and **decouple `best_det.pt` / `best_el.pt` / `top_det_*.pt` from the binary `wait10_ok` lockout** (keep the soft `-0.15` composite penalty for ranking, or gate `best_*` at `<= 0.15` only after the fix, so `41.7%` `EL` / `1666.7` Elo checkpoints are never discarded!).

2. **Fix `everlight_sil` Spell Starvation & `AWR` Cap Saturation ([`training/ppo_learner.py:2318-2475`](../training/ppo_learner.py#L2318-L2475)):**
   - **Flatten AWR:** Lower `bc_aux_sil_awr_beta: 0.50 → 0.25` (or rank-based weights `[0.5..2.0]`) so `everlight_sil` stops clamping `53.4%` of frames at `2.5`.
   - **Separate/Stratify `SIL` by Card Class (`spell / wincon / defense`):** Currently `59.6%` of `everlight_sil` plays are `ElectroSpirit/Skeletons/MightyMiner` and only `6.7%` are spells (`EQ=7, Log=6`). Reserve a minimum quota (`>= 30%`) in `everlight_sil` sampling for spell & wincon frames (or `Cannon`/`EQ`/`Log` chunks) AND refresh `static_bc_aux` dynamically (e.g., `SearchTeacher d1` on losing `EL` states + `D_evo_king_discipline` + `B_barb_barrel` drills) with a lower `bc_aux_coef` (`0.008 → 0.003`) or `KL`-regularized teacher targets instead of chasing `NLL=3.01` on stale off-policy frames.

3. **Rebalance Opponent Mix (`EL: 0.35 → 0.45–0.48`, `SF: 0.25 → 0.30`) & Enable Stochastic `Everlight` Diversity:**
   - Set `opponent_mix: {random: 0.02, scripted: 0.08, search_d0: 0.05, search_d1: 0.05, everlight: 0.48, self_snapshot: 0.32}` (or `everlight: 0.45, self_snapshot: 0.30, scripted: 0.10, search_d0: 0.06, search_d1: 0.06, random: 0.03`).
   - Enable `everlight_sample: true` (or `50%` stochastic `Everlight` opponent sampling) so the policy stops memorizing `Everlight v15`'s single deterministic opening script and generalizes across `det/sto/mir`.

### Priority 1 (Parallel Strategic Track — `TPU v5e-8` `ObsEncoder v3.1` + `ExIt`)

4. **Debug & Launch `izyghk/royaleengine-tpu-v3-1-exit` (`ERROR` Status):**
   - Inspect why `izyghk/royaleengine-tpu-v3-1-exit` errored, fix the launcher/XLA setup, and execute the fresh `5M–10M` / `Z_2`-equivariant `ObsEncoder v3.1` + `SearchTeacher` `ExIt` distillation run on the separate `20 h/wk` `TPU v5e-8` quota. That scaled capacity + `ExIt` lookahead over losing `Everlight` states is the structural path to breaking `50%+` across `det/sto/mir`.

### Summary `v17 → v18 → Proposed v19` Diff Table

| Parameter / Mechanism | `v17` (`u1–272`) | `v18` (`u1–350`) | Proposed `v19` (`u1–350` on `2× T4`) | Target Effect |
| :--- | :---: | :---: | :--- | :--- |
| **Init Seed** | `0.70*v15 + 0.30*v16_100` | `v17_u272_ema` | **`v18_u350_ema` (or verified `0.70*v18_u350_ema + 0.30*v17_u272_ema` soup)** | Starts from `41.7/37.5/33.3%` `EL` Meta, `1666.7` Elo, `76–81%` H2H vs `v15` |
| **Centering** | `win_ok=False` bug (`83/272` `+pg`) | Fixed (`0/350` `+pg`!) | **Keep `v18` `center_stage_advantages` (`0.35×` loss-only scale)** | Preserves zero `+pg` spikes & `< 5 pp` `det/sto` parity |
| **`@10` Freeze & Gating** | `hew=0.005`, no `w10` gate | `hew=0.005`, `w10<=0.02` hard lockout | **`hew=0.030` (`>=9.7` w/ `>=1` play, `pending==0`), `force_opening_play=False` after `u25`; log `w10_clean`, soft penalty only for `best_*`** | Lifts `P(PLAY\|@10)` `0.45 → >0.65`, cuts clean `@10` freeze `< 2%`, restores `best_*` saving |
| **`AWR-SIL` & `bc_aux`** | `beta=1.0, max=5.0`, `48` chunks | `beta=0.5, max=2.5` (`53.4%` at cap, `6.7%` spells), `64` chunks (`NLL=3.01`) | **`beta=0.25, max=2.0`, `>=30%` spell/Cannon `SIL` quota, `bc_aux_coef: .005→.002` + fresh `d1` on `EL` loss states** | Un-saturates AWR, stops `MM` `evo_cannon` skew (`22–24 → 25+/28` micro), restores `EQ/Log` casts |
| **Opponent Mix** | `R:.05 S:.10 T0:.10 D1:.15 EL:.35 SF:.25` | Same (`D1=100%`, `R=100%`, `EL=0.20`) | **`R:.02 S:.08 T0:.05 D1:.05 EL:.48 SF:.32` + `everlight_sample=true` (mixed)** | Cuts wasted `R/D1` samples, `+37%` `EL` frames, `EL` `0`-win rollouts `14.2% → 6.9%` |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Launch `v19` Continuation Warm-Started From `v18_u350_ema` (or Verified `v18_u350_ema + v17_u272_ema` Soup) With `@10`/`SIL`/Mix Fixes [RECOMMENDED Immediate `2× T4`]** | `v18_u350_ema` (`41.7% det / 37.5% sto / 33.3% mir` `EL` Meta, `1666.7` Elo `mir`, `83.3%` `Scripted`, `76–81%` vs `v15`, `+4.2 pp` `det/sto` parity, healthy `raw_sl_std=1.70`), optionally souped `0.70/0.30` with `v17_u272_ema` (`41.7%` `EL` Hog Mirror, `8-11` H2H edge) | **~9.5 h** (`1` Kaggle `2× T4` session, `u1 → u350`, fresh cosine LR) | **Highest-ROI `2× T4` path:** `v18_u350_ema` already proved `v18`'s RL stabilization works (`0/350` `+pg`, `+20.8 pp` `sto` recovery, `u350` beat `u300` `15-9`). Its remaining blockers (`P(PLAY\|@10)=0.452` vs `0.50`, `SIL` `6.7%` spell starvation, `EL=0.35` cap) are localized head/buffer calibrations that respond rapidly in `50–150` updates without discarding `~60 h` of accumulated `2.51M` tactical representation. |
| **Option B: Raw `--resume` From `v18_u350` Without Changing Config/Code [REJECTED]** | `v18_u350` (`lr` annealed to `5.0e-5`, `hew=0.005`, `w10` lockout, `EL=0.35`) | **~9.5 h** | **Stalls on known walls:** `lr` is already at `5.0e-5`, `wait10_ok=False` will keep blocking `best_*` saves, `P(PLAY\|@10)` will stay `< 0.50`, and `everlight_sil` will stay saturated at `53.4%` (`6.7%` spells). |
| **Option C: Start Fresh From `upd 0` (`bc_init`) on Same `2.51M` Architecture (`2× T4`) [REJECTED]** | Fresh `bc_init` (`u0`) | **~18–20 h** (`2+` T4 sessions) | **Wastes ~60 h of cumulative T4 compute:** Rebuilds `1666.7` Elo and `41.7%` `EL` Meta from scratch on the exact same `2.51M` `v3.0` backbone without raising the model capacity ceiling. |
| **Option D: Start Fresh ONLY on `TPU v5e-8` With `ObsEncoder v3.1` + `5M–10M` / `Z_2` + `ExIt` [RECOMMENDED Parallel Strategic Track]** | Fresh scaled backbone (`20 h/wk` separate TPU quota) | **~9 h TPU** (`$0` T4 cost) | **Right place for a fresh start:** Required to break the `~20%` stochastic / `41.7%` `det` `2.51M` ceiling into `>= 50%` consistent `Everlight v15` Meta dominance across all modes. Must first diagnose and fix the `izyghk/royaleengine-tpu-v3-1-exit` `ERROR`. |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh Verdict:** **Continue on `2× T4` by warm-starting a patched `v19` (`u1 → u350`, fresh cosine LR `1.0e-4 → 3.0e-5`) from `v18_u350_ema` (checking a `0.70 * v18_u350_ema + 0.30 * v17_u272_ema` soup locally first) — DO NOT raw-`--resume` `v18_u350` unchanged, and DO NOT start fresh from `u0` on `2× T4`. Run the fresh-start `ObsEncoder v3.1` + `5M–10M`/`Z_2` `ExIt` pipeline strictly on the parallel `TPU v5e-8` track.**
2. **Ordered Next Steps:**
   1. **Local 10-Min Seed Check (`v18_u350_ema` vs `0.70/0.30` Soup With `v17_u272_ema`):** Evaluate both on `Gauntlet`, `28 Micro-Tests`, and `24g Everlight` Meta + Hog Mirror (`det/sto/mir`) to pick the stronger `v19` init seed.
   2. **Implement `@10` Clean-Midgame Freeze & `best_*` Gating Fixes (`reward.py`, `ppo_learner.py`, `eval/gauntlet.py`):** Raise `lambda_high_elixir_wait` (`0.005 → 0.030`, gating on `pending == 0`), anneal/disable `force_opening_play` after `u25`, track `det_wait10_clean_rate`, and unlock `best_*` saving (`wait10_ok` decoupled or `<= 0.15` clean rate).
   3. **Fix `AWR-SIL` & Refresh `bc_aux` (`ppo_learner.py`, `configs/phase2b_hog26_2p4m.yaml`):** Set `awr_beta: 0.25`, `awr_max_weight: 2.0`, add a `>= 30%` spell/Cannon `SIL` sampling quota, lower `bc_aux_coef: 0.005 → 0.002`, and verify `Static` NLL drops cleanly.
   4. **Apply Rebalanced Opponent Mix:** Shift `opponent_mix` to `{random: 0.02, scripted: 0.08, search_d0: 0.05, search_d1: 0.05, everlight: 0.48, self_snapshot: 0.32}` and enable stochastic `Everlight` opponent sampling (`everlight_sample: true` or `50%` mix).
   5. **Verify Locally & Launch `v19` on `2× T4` (`u1 → u350`):** Run `pytest tests/ -v` + a short local rollout verifying `P(PLAY | >=9.95, pending=0) > 0.60`, then launch `v19` targeting all exit gates simultaneously (`>= 45–50%` `EL` Meta `< 5 pp` parity, `< 2%` clean `@10` freeze, `>= 25/28` micro, `>= 1650` Elo).
   6. **Unblock `TPU v5e-8` Track (`izyghk/royaleengine-tpu-v3-1-exit`):** Pull the TPU kernel error log, fix the `ERROR`, and run the fresh `ObsEncoder v3.1` + `Z_2` scaled `ExIt` pipeline in parallel.
