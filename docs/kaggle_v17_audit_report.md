# RoyaleEngine Kaggle `phase2b_hog26_2p4m_v17` (`u1 → u272`) Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-17  
**Audited Run:** `phase2b_hog26_2p4m_v17` (git commit `ba499b0`, config [`configs/phase2b_hog26_2p4m.yaml`](../configs/phase2b_hog26_2p4m.yaml), executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json), `34,274.42 s` / `9.52 h` learner wall time, `34,569.32 s` total kernel log time, stopped cleanly at `max_wall_minutes: 570.0` at `upd=272`, ending with **`KernelWorkerStatus.COMPLETE`** and full artifact retention)  
**Verified Artifacts (`runs/phase2b_hog26_2p4m_v17/` & `runs/v17_seeds/`):**
- [`v17_soup_init.pt`](../runs/v17_seeds/v17_soup_init.pt) (`288f2da663e0daf2`, `20.16 MB`, `model_state` **`dbb53bc05f1dba49`**, `0.70 * v15_u293_ema + 0.30 * v16_u100_best`)
- `metrics.jsonl` (`fe87d0b11b6a6acf`, `272` unique monotonic rows `u1..u272`)
- `best_det.pt` (`daddb01955648684`), `ckpt_u100.pt` (`7452852c8a041f3d`), `top_det_u100.pt` (`72e6e62b96e0c782`) — all at `u100`, `949,284` steps, sharing identical EMA `model_state` hash **`79cb41980cd4bc2f`** (`detS=0.96, detT=0.88, detD1=1.00, detEL=0.21, micro=0.75, comp=0.752`)
- `best_el.pt` (`fe7de662abaf03ec`, `u150`, `1,423,453` steps, EMA **`947eac77221248d6`**, `detS=0.79, detT=0.88, detD1=0.92, detEL=0.29, micro=0.79, comp=0.739`)
- `ckpt_u200.pt` (`913bfed0484a4b6c`, `u200`, `1,897,182` steps, EMA **`a6b2791af0069a37`**, `detS=0.83, detT=0.79, detD1=1.00, detEL=0.17, micro=0.86 [24/28], comp=0.728`)
- `top_det_u225.pt` (`e22426cdf494f251`, `u225`, `2,133,852` steps, EMA **`4e8f9bd7aa3934df`**, `detS=0.79, detT=0.92, detD1=1.00, detEL=0.21, micro=0.82, comp=0.746`)
- `top_det_u250.pt` (`06f7b6f1f927fa71`, `u250`, `2,371,135` steps, EMA **`9c20b347dc720f8d`**, `detS=0.75, detT=0.92, detD1=1.00, detEL=0.25, micro=0.82, comp=0.751`)
- `latest.pt` (`9ec82b29dc833ae5`, `u272`, `2,580,498` steps, `raw` **`f8e0f2257a183857`** / `ema` **`b99ec13d323fb245`** + `anchor` **`324cc821d556d5a9`** + `frozen_bc` **`d9927132406ba2b9`** + `snapshot_pool` `12` slots)
- `bc_aux_chunks_v17.pt` (`031df33256fe8ee6`, `48` static teacher + micro-drill chunks: `24 d0 + 16 d1(h=40) + B/F drills`, `152` play frames, `63` spell frames = `41.45%`)
- `sil_chunks.pt` (`f3d71b9a78abeb7d`, `80` `everlight` + `48` `mirror` advantage/probability-gated online SIL chunks)
- `kaggle_phase2b_hog26_2p4m_v17.yaml` (`d7ac2e2311ddb589`)  
**Comparison Baselines:** [`phase2b_hog26_2p4m_v16`](kaggle_v16_audit_report.md) (`v16_u100_best` `33.3% mir / 25.0% det` `EL` Meta, `41.7%` `EL` Hog Mirror, `1515.4` Elo; `v16_u268_ema` `1535.7` Elo, `20.8%` `EL` Meta, `12.5%` `EL` Hog Mirror, `6-17` vs `v15`), [`phase2b_hog26_2p4m_v15`](kaggle_v15_audit_report.md) (`v15_u293_ema` `1650.3 det` Elo, `37.5%` vs `EL` Hog Mirror, `12.5% det / 16.7% sto` vs `EL` Meta), [`phase2_hog26_2p4m_v14b`](kaggle_v14b_audit_report.md), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A/2B Backbone A `DilatedResNetGRU` (`2,512,356` total parameters = `2,469,891` trainable + `42,465` `card_stats` buffer, `141` tensors, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2× Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span & Stability:** `272` updates · `2,580,498` env steps · `34,274.42 s` (`9.52 h`) · **`75.29` effective decisions/s** (`90.64/s` in `u1–25` → `71.59/s` in `u251–272`) · `6,808` episodes (`3,744W / 3,064L / 0D / 0T / 0F` = `54.99%` training WR, **`0` faults**, `0` truncations) · `7,281 / 74,416` (`9.78%`) intra-window chaining.

---

## Executive Summary

**Infrastructure & Algorithmic Recovery Verdict:** `v17` (`ba499b0`) ran with **zero faults, zero truncations, zero OOMs, and a clean `max_wall_minutes: 570.0` stop at `u272`**, and decisively fixed `v16`'s primary failure modes:
1. **Tail-Noise SIL Entropy Collapse Cured:** Advantage- and probability-gated `AWR-SIL` (`adv > 0`, `p_slot >= 0.15`, `p_tile >= 0.03`, `sample_frac: 0.65 → 0.35`, `interval=2`, `all_epochs=false`) slashed `p_slot < 0.20` tail targets in `everlight_sil` from `v16`'s `25.1%` down to **`3.68%`** (`u272_ema`) and **`3.19%`** in `mirror_sil`, holding `h_slot_multi` stable at `0.745–0.808` (`mean 0.776` vs `v16`'s `0.903` peak) and keeping `raw_slot_logits_std` sharp at `1.977` (vs `v16_u268_ema`'s `0.55`).
2. **Hog 2.6 EQ Mirror Completely Restored:** `wr100_self_snapshot` averaged `0.533` (`0.53–0.54` in `u151–272` vs `v16`'s `0.38` trough). In 24-game H2H Hog Mirror (`seed_base=15_000`), **`v17_u250_top` crushed `v15_u293_ema` `13-6-0-5 (68.4% score, cd=+0.292)`**, while **`v17_u272_ema` beat `v17_soup_init` `15-6-0-3 (71.4%, cd=+0.458)`**, beat `v17_u250_top` **`14-7-0-3 (66.7%, cd=+0.417)`**, and held `v15_u293_ema` level at **`9-9-0-6 (50.0% det, +0.083)`** and **`11-9-0-4 (55.0% sto, +0.042)`** (reversing `v16_u268_ema`'s `6-17` collapse).
3. **Symmetry Gate Passed (`< 0.10`):** Shared-probe `mir_tv_tile` fell monotonically from `0.1120` (`v15_u293_ema`) → `0.1022` (`v17_soup_init`) → **`0.0958` (`u250_top`) → `0.0925` (`u272_ema`)** (`Left%` balanced `59.0% → 54.7%`).
4. **All-Time `Everlight v15` Breakthrough & `24/28` Micro Peak:**
   - **`v17_u272_raw det` vs `Everlight v15 det` (`s19k`, `24` meta decks):** **`45.8%` (`11-13-0, cd=-0.167, EQ=19, Log=13`)** — the **first checkpoint in project history to cross the `45%` Meta gate in deterministic mode**!
   - **`v17_u272_ema det` vs `Everlight v15 det`:** **`37.5%` (`9-15-0, cd=-0.708, EQ=19, Log=17`)** (all-time best EMA `det`, `+16.7 pp` over `v16_u268_ema`) AND **`41.7%` (`10-14-0, cd=+0.000`)** in `Everlight` Hog 2.6 EQ Mirror (matching `v16_u100_best`'s all-time Hog Mirror peak with zero late-run collapse).
   - **`v17_u200_ema`** hit an all-time micro-test peak of **`24/28` across all three modes (`det / sto / mir`)**, including `3/3 D_evo_king_discipline` and `3/4 F_hog_eq_offense` (`eq_hit_cannon_and_tower` + `evo_cannon_barrage_defense` both passing).

**Why `v17` Still Failed Overall Exit Gates (No Single Checkpoint Cleared All Gates Simultaneously):**
1. **P0-1 — `center_stage_advantages` `win_ok=False` Asymmetry Re-Introduced Anti-PLAY `pg_type` Spikes ([`training/ppo_learner.py:685-720`](../training/ppo_learner.py#L685-L720)):** When `Everlight` had `0` winning reference frames in a rollout (`win_ok=False`), line `690` (`if not win_ok: continue`) skipped tier centering for `Everlight` (`44%` of rollout frames) while zero-centering all other tiers (`Random`, `Scripted`, `Search`, `SelfSnapshot`). Leaving negative-mean `Everlight` advantages `(a - g_mean) < 0` mixed into a supposedly zero-centered batch caused **`83 / 272` (`30.5%`) positive-`pg_loss` spikes** (`policy_loss` mean `+0.00603`, max **`+0.27592` at `u238`**, reproduced at **`pg = +0.16757` at `lr=0.0, kl=0.0000`** on `Rollout 3`). Because `(1 - p(PLAY)) ≈ 0.84` is ~5× larger than `(1 - p(WAIT)) ≈ 0.16`, uniform negative `adv_type` depressed `P(PLAY | [7,9))` from **`0.5216` (`u150_el`) → `0.2414` (`u272_ema`) / `0.1674` (`u272_raw`)**, resurrected **`@10` elixir freezes (`85.71%` at `u272_ema`, `82.35%` at `u272_raw`)**, eroded `Scripted` WR (`0.833 u200/u250 → 0.708 u272_ema / 0.667 u272_raw`, `1606.6` Elo vs `1650.3` `v15`), and triggered a **`-20.8 pp` `det-vs-sto` (`37.5% → 16.7%`) and `-29.2 pp` `det-vs-mir` (`37.5% → 8.3%`) `Everlight` parity collapse** at `u272_ema`.
2. **P0-2 — `static_bc_aux` `MightyMiner=0` Imbalance + Saturated `AWR` Cap (`median=5.0`, `mean=4.04`):** `bc_aux_chunks_v17.pt` (`48` chunks, `152` plays) had `BarbLog=33, Earthquake=30, Cannon=26` and **`MightyMiner=0`** (`35.45%` `p_slot<0.2`, `NLL=2.8256` at `u272_ema`), whereas `everlight_sil` had `32` `MightyMiner` plays clipped at `awr_max=5.0` (**over 50% hit the cap**, `median=5.0, mean=4.038`). Consequently, late-run `MightyMiner` over-selection (`P=0.641` vs `Cannon=0.097` on `cannon_pull_hog_center`; `P=0.769` vs `Cannon=0.215` on `evo_cannon_barrage_defense`; `P=0.455` vs `Earthquake=0.374` on `eq_hit_cannon_and_tower`) regressed micro-tests from **`24/28` (`u200_ema`) → `21/28 det` (`u250_top`, `u272_ema`)**.
3. **P1 — Slow EMA Decay (`0.990`) Lag & `2.51M` On-Policy Exploration/Capacity Wall:** `u272_raw` (`45.8%` `EL` Meta, `20` `EQ`) outran `u272_ema` (`37.5%` `EL` Meta, `14` `EQ`), while stochastic `wr100_everlight` averaged **`0.183`** (`0.28` peak at `u200` vs `v15` `0.179`, `v16` `0.174`).

**Continue vs. Start Fresh Verdict:** **DO NOT start completely fresh from `u0` on `2× T4`, and DO NOT raw-`--resume` `v17_u272` without fixing P0-1. Warm-start `v18` (`u1 → u350`, ~9.5 h on `2× T4`, fresh optimizer/cosine LR) from `v17_u272_ema` (or a locally verified `v17_u272_ema + v17_u200_ema` soup) with P0-1 (`win_ok=False` centering + attenuation/EMA baseline, `pg_r1 == 0.0` always), P0-2 (`awr_beta=0.5, max_weight=2.5`, `A+D` micro-drills + balanced `MightyMiner` in `bc_aux`), and `ema_decay=0.985` — while running `ObsEncoder v3.1` (`17.456.261210`) + `TPU v5e-8` `ExIt`/architecture scaling (`5M–10M` / `Z_2`) in parallel.**

### `v15 → v16 → v17` Exit-Gate Scorecard

| Exit Gate (`v17` Phase 2B) | Target | `v15_u293_ema` (`det / sto / mir`) | `v16_u100_best` (`det / sto / mir`) | `v16_u268_ema` (`det / sto / mir`) | `v17_soup_init` (`det`) | `v17_u100_best` (`det`) | `v17_u150_el` (`det / sto / mir`) | `v17_u200_ema` (`det`) | `v17_u250_top` (`det`) | `v17_u272_raw` (`det`) | `v17_u272_ema` (`det / sto / mir`) | Status (`v17`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `95.8 / 100 / 95.8%` | `95.8 / 100 / 100%` | `95.8 / 100 / 100%` | **`100.0%`** | **`100.0%`** | `100 / 95.8 / 100%` | **`100.0%`** | `95.8%` | **`100.0%`** | **`100 / 100 / 100%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | **`83.3`** `/ 70.8 / 83.3%` | `66.7 / 79.2 / 79.2%` | `70.8 / 75.0 / 75.0%` | `79.2%` | `62.5%` | `79.2 /` **`91.7`** `/ 79.2%` | **`83.3%`** | **`83.3%`** | `66.7%` | `70.8 / 62.5 / 70.8%` | **MARGINAL (`u272 sto/raw <70%`)** |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | **`95.8`** `/ 79.2 / 87.5%` | `91.7 / 83.3 / 91.7%` | **`95.8`** `/ 83.3 / 87.5%` | **`95.8%`** | `91.7%` | **`100`** `/ 83.3 / 91.7%` | `91.7%` | `91.7%` | `91.7%` | **`100 / 91.7 / 95.8%`** | **PASS (`100% det` at `u150, u272`)** |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | **`100 / 100 / 100%`** | **`100 / 100`** `/ 91.7%` | `91.7 / 91.7 /` **`100%`** | **`100.0%`** | **`100.0%`** | `91.7 / 91.7 /` **`100%`** | `83.3%` | `83.3%` | **`100.0%`** | **`100 / 91.7 / 100%`** | **PASS** |
| **Anchored Gauntlet Elo** | climb | **`1650.3`** `/ 1525.4 / 1580.9` | `1515.4 / 1557.5 / 1580.9` | `1535.7 / 1515.4 / 1557.5` | `1634.9` | `1515.4` | `1634.9 / 1580.9 / 1606.6` | `1580.9` | `1557.5` | `1535.7` | `1606.6 / 1496.3 / 1580.9` | **CAPPED (`1606.6 det`, `<1650.3`)** |
| **vs `Everlight v15` Meta (24g, `s=19k`)** | `>= 45–50%` | `12.5 / 16.7 / 8.3%` | `25.0 / 12.5 / 33.3%` | `20.8 / 25.0 / 16.7%` | `29.2%` | `8.3%` | `16.7 / 12.5 / 12.5%` | — | `16.7%` | **`45.8%`** | **`37.5`** `/ 16.7 / 8.3%` | **BREAKTHROUGH (`45.8% raw`, `37.5% ema`)** |
| **vs `Everlight v15` Hog Mirror (24g)** | `>= 45–50%` | `37.5%` (`-0.25`) | **`41.7%`** (`-0.08`) | `12.5%` (`-1.12`) | `25.0%` (`-0.67`) | — | `37.5%` (`-0.21`) | — | `29.2%` (`-0.62`) | — | **`41.7%`** (`+0.00`) | **MATCHED PEAK (`41.7%, cd=0.00` `<45%`)** |
| **H2H vs `v15_u293_ema` (24g Mirror)** | `>= 50%` | — | `47.6% det` (`+0.04`) | `26.1% det` (`-0.58`) | `54.5%` (`+0.12`) | `47.4%` (`-0.04`) | `40.9%` (`-0.04`) | — | **`68.4%`** (`+0.29`) | — | **`50.0 det / 55.0 sto`** | **PASS (`u250 13-6`, `u272 9-9/11-9`)** |
| **Det-vs-Sto / Mir Parity (`EL` `s19k`)** | `< 5.0 pp` | `-4.2 / +4.2 pp` | `+12.5 / -8.3 pp` | `-4.2 / +4.2 pp` | — | — | `+4.2 / +4.2 pp` | — | — | — | **`+20.8 / +29.2 pp`** | **FAIL (`u272_ema` `sto/mir` collapse)** |
| **High-Elixir Freeze (`@10` cond wait)** | `< 1.0%` | **`0.00%`** (`0/0`) | `100%` (`5/5 det`) | **`0.00%`** (`0/0`) | **`0.00%`** (`0/0`) | **`0.00%`** (`0/0`) | `100%` (`2/2`) | **`0.00%`** (`0/0`) | `100%` (`2/2`) | **`82.35%`** (`28/34`) | **`85.71%`** (`6/7 det`, `0/0 sto`) | **FAIL (resurfaced at `u272`)** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `22 / 22 / 22` | `21 / 21 / 21` | `21 / 20 / 21` | `22 / 21 / 22` | `21 / 21 / 21` | `23 / 22 / 22` | **`24 / 24 / 24`** | `21 / 21 / 23` | `22 / 22 / 23` | `21 / 22 / 22` | **PEAKED `24/28 @ u200`, REGRESSED** |
| **Card Balance (`Hog/EQ/Log` / 300 `det`)** | balanced | `30 / 9 / 5` *(v17 r300)* | `30 / 5 / 1` *(v16 r300)* | `28 / 7 / 10` *(v16 r300)* | `29 / 3 / 2` | `32 / 3 / 2` | `32 / 11 / 5` | `26 / 13 / 4` | `31 / 9 / 2` | **`28 / 20 / 10`** | `29 / 14 / 4` *(sto `28/18/15`)* | **PARTIAL (`EQ` recovered, `Log` low `det`)** |
| **Symmetry (`mir_tv_tl`) & `H_tile` (probe)** | `< 0.10 / <= 2.4` | `0.1120 / 1.93` | — | — | `0.1022 / 1.92` | `0.1030 / 2.01` | `0.1026 / 2.27` | `0.1012 / 2.22` | **`0.0958 / 2.21`** | `0.1064 / 2.26` | **`0.0925 / 2.21`** | **PASS (`u250 0.096`, `u272 0.092`)** |
| **`p_win` Brier (`S / D0 / EL det`)** | `< 0.18` | `.137 / .124 / .245` | `.235 / .137 / .278` | `.179 / .162 / .1817` | `.140 / .139 / .199` | `.215 / .186 / .222` | `.199 / .178 /` **`.185`** | `.190 / .125 / —` | `.118 / .139 / .230` | `.177 / .136 / .235` | `.137 / .131 / .208` | **PASS (`S/D0`), `.150 mir @ u150`** |

*(Note: Probe & live 300-play `ScriptedBot` rollouts [`seed=7777`, `seed=3333`] for `v15_u293_ema` and all 8 `v17` checkpoints were evaluated on the exact same `v17_u272_ema`-driven probe trace and CPU `VectorBattle(1,1, decision_ticks=10)` rollout harness; `v17_u225_top` micro-test scored `23/23/23` and probe `mir_tv_tl=0.1003, P(PLAY|[7,9))=0.4533, det300=26/10/9`.)*

---

## 1. Operational Timeline, Wall-Clock Budget & Clean Completion Forensics

| Kernel Time (`s`) | Source | Event / Telemetry |
| :---: | :--- | :--- |
| `31.20 s` | Rank 0 | Detected `2 × Tesla T4` GPUs (`4` CPUs), set microbatch guardrail (`ranks=2, local_envs=24, nominal_frames/rank=4608, num_minibatches=4, max_frames_per_microbatch=512, resume=True, everlight_device=auto`). |
| `42.71 s` | `train_royaleengine.py` | Hydrated `v15`/`v16`/`v14` seeds (`init=v17_soup_init.pt` [`soup_alpha=0.30`], `frozen_bc=v15_u293_ema`, `snaps=[v14b_u599, v15_u293, v16_u100_best, v16_u225_top]`). |
| `260.90 s` | Ranks 0 & 1 | Built **`bc_aux_chunks_v17.pt`**: `48` chunks, `152` play frames, **`63` spell frames (`41.4%`)** across `24` `d0` + `16` `d1(h=40)` + `B/F` micro-drills (`MightyMiner=0`). |
| `u1 → u100` (`~261–12,628 s`) | Ranks 0 & 1 | `90.64 → 75.95 eff dec/s`. `SIL` filled (`39/31` by `u25`, full `80/48` by `u50`). `u50` fired `[ANCHOR_REFRESH] detMean=0.79`. **`u100`** (`949,284` steps) hit **`detS=0.96, detT=0.88, detD1=1.00, detEL=0.21, micro=0.75, comp=0.752`** (`best_det.pt`, `top_det_u100.pt`, `ckpt_u100.pt` all sharing hash `79cb41980cd4bc2f`) and fired `[ANCHOR_REFRESH] detMean=0.92`. |
| `u101 → u200` (`15,819–25,539 s`) | Ranks 0 & 1 | `u125` dipped (`detS=0.67, detEL=0.08, comp=0.677`). **`u150`** (`1,423,453` steps) jumped to **`detEL=0.29, micro=0.79, comp=0.739`** (`best_el.pt`, hash `947eac77221248d6`) and fired `[ANCHOR_REFRESH] detMean=0.83`. `u175` & **`u200`** hit **`micro=0.86 (24/28)`** (`wr100_everlight` peak **`0.28` at `u200`**), firing `[ANCHOR_REFRESH] detMean=0.81`. |
| `u201 → u272` (`28,761–34,569.32 s`) | Ranks 0 & 1 | `u225` (`top_det_u225.pt`, `comp=0.746, micro=0.82`) and `u250` (`top_det_u250.pt`, `detEL=0.25, comp=0.751, micro=0.82`, `[ANCHOR_REFRESH] detMean=0.83`) pushed `policy_loss` spikes up to **`+0.27592` (`u238`)**. At **`upd=272`** (`2,580,498` steps, learner `34,274.42 s`, log `34,555.41 s >= max_wall_minutes=570.0`), Rank 0 saved & synced `latest.pt`, `metrics.jsonl`, and `sil_chunks.pt`; Kaggle exited cleanly with **`KernelWorkerStatus.COMPLETE` (`0` warnings/errors/faults)**. |

- **Operational Takeaway:** Keeping `everlight=0.35` steady (without `v16`'s `0.45` ramp) yielded `+4` updates over `v16` (`272` vs `268`, `75.29` vs `74.19 eff dec/s`, `6,808` vs `6,769` episodes) with zero faults and zero truncations. However, `u272` ran `22` updates past the last `DET_EVAL` (`u250`), missing `u272_raw`'s `45.8%` / `u272_ema`'s `37.5%` `Everlight` breakthrough in automated checkpoint selection.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 `v16 → v17` Config & Code Diff (`ba499b0`) & Measured Impact

| Component | `v16` (`u1 → u268`, `4e02636`) | `v17` (`u1 → u272`, `ba499b0`) | Measured Impact in `v17` |
| :--- | :---: | :---: | :--- |
| **Init Soup & Seeds** | `init=v15_u293_ema, fbc=v15_u125_best, 3 snaps` | **`init=0.70*v15_u293 + 0.30*v16_u100_best, fbc=v15_u293_ema, 4 snaps`** | **WORKED:** Started at `29.2%` `EL` Meta, `1634.9` Elo, `54.5%` H2H vs `v15` |
| **Gated `AWR-SIL`** | Unfiltered all-play (`65%`, `int=1, all_ep=true`, `aux=.015→.005, tile=.25`) | **Gated (`adv>0, p_s>=.15, p_tl>=.03`), AWR (`beta=1.0, max=5.0`), `35%`, `int=2, all_ep=false, .008→.002, tile=.10`** | **MOSTLY FIXED (`P0-2` AWR cap):** Slashed `p_slot<0.2` (`25.1% → 3.68%`), cured `h_slot_multi` & `6-17` mirror collapse; **`awr_max=5.0` saturated** |
| **Static `bc_aux`** | `48` `d1(h=10)` chunks (**`0` spells!**) | **`24 d0 + 16 d1(h=40) + B/F micro-drills` (`41.45%` spells, `0 MightyMiner`)** | **MIXED (`P0-2`):** Restored `EQ` (`3 → 14–20` `det300`, `19` `EL`), **but `MM=0` + `NLL=2.83–3.13` & `SIL` AWR skewed `MM` late** |
| **Per-Tier `center_stage`** | Pooled all tiers (`E[adv\|EL] = -0.114`), seq-weighted MB | **Per-tier `center_stage` (`min_tier_samples=16`) + play-frame `denom_override` MB** | **BACKFIRED ON `win_ok=False` (`P0-1`):** `Rollout 1–2` `pg=0.0000`, **but `win_ok=False` `EL` injected `83/272` `+pg_loss` spikes (`+0.1676 @ lr=0`)** |
| **Slot Reg & Curriculum** | `unif=.015, ent_s=.50, EL=.35→.45 @ u150, SF=.20` | **`unif=.005, ent_s=.25, EL=0.35 steady, SF=0.25, d0=0.10`** | **WORKED:** Kept `raw_slot_logits_std=1.98`, `mir_tv_tile=0.0925 < 0.10`, & `wr100_self_snapshot=0.533` |

### 2.2 Full 9-Stage Training Telemetry (`metrics.jsonl`, `272` Updates) & `DET_EVAL` Milestones

| Stage (Updates) | `ΔSteps` | Dur (`s`) | Eff `sps` | Ep (`W%`) | `WR100` | `R / S / T0 / D1 / EL / SF` | `pg_loss` (`t / s / tl`) | `pPl` | `ch%` | `hT / hSm / hTl` | `bc / fbc` | `mir` | `aux` *(act)* | `EV` | `vf / vo` | `pwB` | `kl (t / s / tl)` | `lr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Soup Adapt (`1–25`)** | `237.2k` | `2,617` | `90.6` | `611 (58.9%)` | `.577` | `1.0/.61/.90/.94/.21/.48` | **`-.00004`** `(+.006/-.001/-.008)` | `.160` | `9.4%` | `.101/.772/1.96` | `.065/.097` | `.034` | `1.585` | `.944` | `.0091/.0612` | `.077` | `.00066/.00173/.00636` | `9.98e-5` |
| **2. Early Mid (`26–50`)** | `237.3k` | `3,067` | `77.4` | `628 (57.0%)` | `.564` | `1.0/.72/.91/.98/.14/.59` | **`+.00701`** `(+.009/+.002/-.006)` | `.164` | `8.8%` | `.098/.793/2.03` | `.141/.169` | `.035` | `1.669` | `.946` | `.0091/.0675` | `.082` | `.00078/.00213/.00552` | `9.86e-5` |
| **3. Pre-Peak (`51–75`)** | `237.5k` | `3,168` | `75.0` | `636 (55.2%)` | `.557` | `1.0/.70/.85/.96/.18/.56` | **`+.00853`** `(+.010/+.001/-.003)` | `.161` | `9.4%` | `.103/.808/2.05` | `.165/.228` | `.040` | `2.096` | `.937` | `.0102/.0610` | `.077` | `.00071/.00172/.00624` | `9.62e-5` |
| **4. `u100` Comp (`76–100`)** | `237.2k` | `3,124` | `76.0` | `634 (56.3%)` | `.569` | `1.0/.68/.87/.96/.18/.55` | **`+.00408`** `(+.007/-.000/-.005)` | `.169` | `10.2%` | `.103/.801/2.03` | `.206/.270` | `.037` | **`2.108`** | `.940` | `.0100/.0619` | `.076` | `.00064/.00172/.00542` | `9.27e-5` |
| **5. Post-Anc1 (`101–125`)** | `237.5k` | `3,207` | `74.1` | `625 (51.8%)` | `.520` | `1.0/.75/.91/.95/.17/.50` | **`+.00048`** `(+.004/+.000/-.006)` | `.166` | `8.6%` | `.091/.794/2.17` | `.242/.334` | `.037` | `1.903` | `.938` | `.0101/.0659` | `.081` | `.00067/.00207/.00510` | `8.83e-5` |
| **6. `best_el` (`126–150`)** | `236.7k` | `3,203` | `73.9` | `624 (49.8%)` | `.494` | `1.0/.68/.87/.95/.16/.44` | **`-.00075`** `(+.005/-.001/-.008)` | `.174` | `10.5%` | `.096/.780/2.28` | `.237/.310` | `.033` | `1.700` | `.935` | `.0108/.0592` | `.091` | `.00053/.00223/.00540` | `8.33e-5` |
| **7. Micro Peak (`151–200`)** | `473.7k` | `6,519` | `72.7` | `1259 (54.2%)` | `.543` | `.98/.64/.87/.95/.18/.53` | **`+.01130`** `(+.010/+.004/-.004)` | `.166` | **`11.1%`** | `.092/.771/2.31` | `.267/.380` | `.036` | `1.857` | `.939` | `.0100/.0654` | `.089` | `.00047/.00193/.00578` | `7.50e-5` |
| **8. Late Spike (`201–250`)** | `474.0k` | `6,446` | `73.5` | `1244 (55.5%)` | `.558` | `.99/.70/.88/.97/.21/.54` | **`+.00910`** `(+.007/+.004/-.002)` | `.167` | `9.5%` | `.085/`**`.745`**`/2.25` | `.296/.436` | `.039` | `1.543` | `.933` | `.0106/.0631` | `.095` | `.00039/.00177/.00439` | `6.42e-5` |
| **9. Breakout (`251–272`)** | `209.4k` | `2,924` | `71.6` | `547 (56.7%)` | `.562` | `1.0/.70/.87/.94/`**`.22`**`/.53` | **`+.00631`** `(+.008/+.001/-.006)` | `.160` | `9.8%` | `.090/.760/2.24` | `.367/.574` | `.039` | `1.449` | `.931` | `.0109/.0602` | `.095` | `.00030/.00136/.00351` | `5.76e-5` |

*(Run-wide telemetry: `policy_loss` mean **`+0.00603`**, median `-0.01641`, min `-0.12162` at `u39`, **max `+0.27592` at `u238`**, **`83/272` (`30.5%`) positive** and **`64/272` `> +0.03`**; `pg_type` mean **`+0.00752`** [`74 > +0.01`, max `+0.09288`], `pg_slot` mean `+0.00143` [`66 > +0.01`, max `+0.11787`], `pg_tile` mean `-0.00485` [`55 > +0.01`, max `+0.10862`]; `wr100_everlight`: min `0.08` at `u29`, **max `0.28` at `u200`**, mean `0.183`; `wr100_self_snapshot`: min `0.38` at `u129`, max `0.64` at `u26`, mean `0.533`; `bc_aux_loss` [active updates]: min `0.741` at `u267`, max `3.132` at `u67`, mean `1.759`; `h_slot_multi`: min `0.708` at `u233`, max `0.836` at `u33`, mean `0.776`; `h_tile`: min `1.903` at `u15`, max `2.458` at `u149`, mean `2.171`; cumulative chaining `7,281 / 74,416 = 9.78%`.)*

#### 25-Update `DET_EVAL` Milestones (`u1 → u272`)

| Update | `env_steps` | `WR100` | `WR_S / T0 / D1 / EL / SF` | `DET_EVAL` (`S / T0 / D1 / EL` · `mic` · `comp`) | `pg_loss` (`t / s / tl`) | `bc_kl` (`coef`) | `fbc_kl` (`coef`) | `aux` (`coef`) | `EV` | `vf / vo` | `kl (t / s / tl)` (`clip_tl`) | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `9,461` | `.333` | `—` | `—` | `+.0196` `(+.013/+.010/-.005)` | `.005 (.015)` | `.033 (.005)` | `2.477 (.008)` | `.959` | `.0044 / .0710` | `.00161/.00535/.01444 (.087)` | `1.00e-4` |
| **`25`** | `237,219` | `.610` | `.71 / .93 / .98 / .15 / .63` | `0.75 / 0.88 / 0.92 / 0.21 · 20/28 · 0.595` | `-.0176` `(-.001/-.007/-.015)` | `.117 (.014)` | `.154 (.005)` | `1.354 (.008)` | `.954` | `.0073 / .0639` | `.00028/.00086/.00387 (.043)` | `9.94e-5` |
| **`50`** | `474,504` | `.590` | `.74 / .90 / .98 / .11 / .58` | `0.79 / 0.79 / 1.00 / 0.21 · 21/28 · 0.712` | `+.0048` `(+.010/+.000/-.010)` | `.167 (.013)` | `.199 (.004)` | `0.000 (.007)` | `.953` | `.0088 / .0674` | `.00092/.00151/.00672 (.066)` | `9.76e-5` |
| **`75`** | `712,050` | `.550` | `.67 / .86 / .95 / .21 / .55` | `0.79 / 0.92 / 0.92 / 0.25 · 22/28 · 0.734` | `+.0835` `(+.045/+.022/+.027)` | `.182 (.012)` | `.256 (.004)` | `2.399 (.007)` | `.934` | `.0083 / .0593` | `.00071/.00283/.00521 (.054)` | `9.47e-5` |
| **`100` (`best_det`)** | `949,284` | `.490` | `.71 / .91 / .97 / .19 / .47` | **`0.96`** `/ 0.88 / 1.00 / 0.21 · 21/28 ·` **`0.752`** | `-.0190` `(-.001/-.010/-.014)` | `.216 (.012)` | `.275 (.004)` | `0.000 (.006)` | `.930` | `.0114 / .0581` | `.00031/.00164/.00348 (.037)` | `9.07e-5` |
| **`125`** | `1,186,775` | `.430` | `.73 / .90 / .93 / .17 / .42` | `0.67 / 0.88 / 1.00 / 0.08 · 22/28 · 0.677` | `-.0276` `(-.002/-.013/-.021)` | `.249 (.011)` | `.328 (.003)` | `1.850 (.006)` | `.922` | `.0119 / .0671` | `.00060/.00128/.00482 (.039)` | `8.60e-5` |
| **`150` (`best_el`)** | `1,423,453` | `.500` | `.64 / .84 / .94 / .18 / .46` | `0.79 / 0.88 / 0.92 /` **`0.29`** `· 22/28 · 0.739` | `-.0193` `(-.001/-.009/-.016)` | `.271 (.010)` | `.359 (.003)` | `0.000 (.005)` | `.830` | `.0222 / .0584` | `.00026/.00138/.00502 (.052)` | `8.07e-5` |
| **`175`** | `1,660,298` | `.510` | `.65 / .89 / .94 / .13 / .46` | `0.83 / 0.92 / 1.00 / 0.12 ·` **`24/28`** `· 0.736` | `-.0164` `(-.001/-.008/-.012)` | `.242 (.009)` | `.354 (.003)` | `2.610 (.005)` | `.942` | `.0107 / .0717` | `.00032/.00108/.00604 (.051)` | `7.51e-5` |
| **`200`** | `1,897,182` | `.560` | `.69 / .91 / .97 /` **`.28`** `/.51` | `0.83 / 0.79 / 1.00 / 0.17 ·` **`24/28`** `· 0.728` | `-.0174` `(-.000/-.009/-.014)` | `.347 (.008)` | `.471 (.002)` | `0.000 (.005)` | `.932` | `.0101 / .0728` | `.00031/.00260/.00359 (.042)` | `6.95e-5` |
| **`225` (`top`)** | `2,133,852` | **`.670`** | `.70 / .90 / .97 / .27 / .60` | `0.79 / 0.92 / 1.00 / 0.21 · 23/28 · 0.746` | `-.0174` `(-.001/-.009/-.013)` | `.299 (.007)` | `.417 (.002)` | `1.791 (.004)` | `.913` | `.0122 / .0498` | `.00032/.00212/.00732 (.044)` | `6.42e-5` |
| **`250` (`top`)** | `2,371,135` | `.480` | `.67 / .86 / .99 / .17 / .56` | `0.75 / 0.92 / 1.00 / 0.25 · 23/28 · 0.751` | **`+.0395`** `(+.020/+.012/+.012)` | `.389 (.006)` | `.539 (.001)` | `0.000 (.004)` | `.941` | `.0092 / .0494` | `.00038/.00157/.00277 (.029)` | `5.95e-5` |
| **`272` (`latest`)** | `2,580,498` | `.500` | `.69 / .85 / .91 / .22 / .49` | `—` *(last eval @ `250`)* | **`+.0817`** `(+.057/+.021/+.006)` | `.384 (.006)` | `.595 (.001)` | `0.000 (.003)` | `.948` | `.0085 / .0620` | `.00023/.00172/.00415 (.044)` | `5.59e-5` |

### 2.3 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Benchmark

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `seed_base=10_000`, `0` faults):

| Checkpoint (Mode) | `Random` (24g, `cd`) | `Scripted` (24g, `cd`) | `Search d=0` (24g, `cd`) | `Search d=1` (12g, `cd`) | `@10` Wait / Tot | `p_win` Mean (`S / T0 / D1`) | `p_win` Brier (`S / T0 / D1`) | Anchored Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v15_u293_ema` (`det`)** *(ref)* | `95.8% (+2.54)` | **`83.3% (+1.13)`** | `95.8% (+1.33)` | **`100.0% (+1.75)`** | `0/0 (0.0%)` | `.718 / .730 / .789` | `.137 / .124 / .087` | **`1650.3`** |
| **`v17_soup_init` (`det`)** | **`100.0% (+2.25)`** | `79.2% (+1.08)` | `95.8% (+1.58)` | **`100.0% (+2.08)`** | `0/0 (0.0%)` | `.715 / .688 / .827` | `.140 / .139 / .063` | **`1634.9`** |
| **`v17_u100_best` (`det`)** | **`100.0% (+2.46)`** | `62.5% (+0.46)` | `91.7% (+1.12)` | **`100.0% (+1.58)`** | `0/0 (0.0%)` | `.602 / .634 / .766` | `.215 / .186 / .115` | `1515.4` |
| **`v17_u150_el` (`det`)** | **`100.0% (+2.58)`** | `79.2% (+0.83)` | **`100.0% (+1.42)`** | `91.7% (+1.33)` | `2/2 (100.0%)` | `.622 / .679 / .763` | `.199 / .178 / .095` | **`1634.9`** |
| **`v17_u150_el` (`sto`)** | `95.8% (+2.12)` | **`91.7% (+1.12)`** | `83.3% (+1.21)` | `91.7% (+1.42)` | `2/2 (100.0%)` | `.620 / .628 / .742` | `.225 / .168 / .164` | `1580.9` |
| **`v17_u150_el` (`mir`)** | **`100.0% (+2.42)`** | `79.2% (+1.04)` | `91.7% (+1.29)` | **`100.0% (+1.83)`** | `2/2 (100.0%)` | `.635 / .675 / .719` | `.172 / .169 / .139` | `1606.6` |
| **`v17_u200_ema` (`det`)** | **`100.0% (+2.29)`** | **`83.3% (+1.08)`** | `91.7% (+1.25)` | `83.3% (+1.67)` | **`0/0 (0.0%)`** | `.660 / .717 / .755` | `.190 / .125 / .101` | `1580.9` |
| **`v17_u250_top` (`det`)** | `95.8% (+2.38)` | **`83.3% (+0.96)`** | `91.7% (+1.62)` | `83.3% (+1.33)` | `2/2 (100.0%)` | `.667 / .699 / .710` | **`.118`** `/ .139 / .127` | `1557.5` |
| **`v17_u272_raw` (`det`)** | **`100.0% (+2.54)`** | `66.7% (+0.42)` | `91.7% (+1.25)` | **`100.0% (+1.67)`** | **`28/34 (82.35%)`** | `.623 / .683 / .821` | `.177 / .136 / .058` | `1535.7` |
| **`v17_u272_ema` (`det`)** | **`100.0% (+2.42)`** | `70.8% (+0.62)` | **`100.0% (+1.62)`** | **`100.0% (+1.75)`** | **`6/7 (85.71%)`** | `.639 / .726 / .753` | `.137 / .131 / .106` | `1606.6` |
| **`v17_u272_ema` (`sto`)** | **`100.0% (+2.42)`** | `62.5% (+0.46)` | `91.7% (+1.42)` | `91.7% (+1.42)` | **`0/0 (0.0%)`** | `.608 / .712 / .777` | `.147 / .152 / .098` | `1496.3` |
| **`v17_u272_ema` (`mir`)** | **`100.0% (+2.54)`** | `70.8% (+0.54)` | `95.8% (+1.25)` | **`100.0% (+1.58)`** | **`6/7 (85.71%)`** | `.669 / .702 / .761` | `.135 / .148 / .100` | `1580.9` |

*(Notice the exact correlation between late-run `@10` elixir freezes — `0/0` at `u200_ema` → `28/34` at `u272_raw` and `6/7` at `u272_ema` — and the `Scripted` / Elo dip `1634.9 → 1606.6 / 1535.7`.)*

### 2.4 24-Game `Everlight v15` Progression, Stochastic/Mirror Parity & Hog Mirror Forensics

Evaluated via `FirstLightBatchedPolicyOpponent` (`seed_base=19_000`, `24` games each, `0` faults, plus `s=20k` `DET_EVAL` repro):

| Matchup (`24` Games Each) | WR (`W-L-D`) | Crown Diff | Avg Len | `c/g` (Own / Opp) | `ab/g` (Own / Opp) | `EQ / Log` (24g) | `p_win` (`Brier`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v15_u293_ema det` vs `EL det`** *(ref)* | `12.5%` (`3-21-0`) | `-1.29` | `167.6s` | `31.4 / 23.0` | `6.4 / 0.3` | `14 / 18` | `0.459 (0.2449)` |
| **`v16_u100_best mir` vs `EL det`** *(ref)* | `33.3%` (`8-16-0`) | `-0.88` | `158.4s` | `28.7 / 19.0` | `4.8 / 0.0` | `4 / 11` | `0.510 (0.2527)` |
| **`v16_u268_ema det` vs `EL det`** *(ref)* | `20.8%` (`5-19-0`) | `-1.00` | `168.1s` | `31.0 / 21.0` | `3.9 / 0.4` | `9 / 26` | `0.390 (0.1817)` |
| **`v16_u268_ema det` (`Hog 2.6 EQ`)** *(ref)* | `12.5%` (`3-21-0`) | `-1.12` | `185.7s` | `35.6 / 32.4` | `3.7 / 1.4` | `0 / 21` | `0.302 (0.1732)` |
| **`v17_soup_init det` vs `EL det`** | **`29.2%`** (`7-17-0`) | **`-0.792`** | `173.1s` | `32.0 / 22.8` | `6.0 / 0.0` | `9 / 11` | `0.504 (0.1987)` |
| **`v17_u100_best det` vs `EL det`** | `8.3%` (`2-22-0`) | `-1.583` | `169.6s` | `31.2 / 21.0` | `7.4 / 0.3` | `12 / 21` | `0.368 (0.2215)` |
| **`v17_u150_el det` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.292` | `176.3s` | `32.7 / 21.6` | `6.0 / 0.5` | `5 / 18` | `0.358 (0.1847)` |
| **`v17_u150_el mir` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.292` | `170.5s` | `31.3 / 21.7` | `5.5 / 0.3` | `8 / 15` | `0.398 (`**`0.1502`**`)` |
| **`v17_u150_el mir` vs `EL det` (`s20k` repro)** | `25.0%` (`6-18-0`) | `-1.042` | `173.6s` | `31.6 / 20.8` | `5.5 / 0.2` | `8 / 12` | `0.369 (0.1625)` |
| **`v17_u150_el sto` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.417` | `168.4s` | `31.2 / 20.9` | `6.2 / 0.2` | `31 / 47` | `0.376 (0.2229)` |
| **`v17_u150_el sto` vs `EL sto`** | `12.5%` (`3-21-0`) | `-1.292` | `183.0s` | `36.0 / 27.1` | `6.9 / 0.2` | `35 / 48` | `0.415 (0.1901)` |
| **`v17_u250_top det` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.333` | `167.5s` | `30.8 / 20.9` | `5.4 / 0.2` | `10 / 10` | `0.409 (0.2301)` |
| **`v17_u272_raw det` vs `EL det`** | **`45.8%`** (`11-13-0`) | **`-0.167`** | `164.0s` | `29.4 / 18.7` | `3.0 / 0.3` | **`19 / 13`** | `0.517 (0.2348)` |
| **`v17_u272_ema det` vs `EL det`** | **`37.5%`** (`9-15-0`) | **`-0.708`** | `180.9s` | `34.2 / 24.2` | `5.5 / 0.4` | **`19 / 17`** | `0.490 (0.2080)` |
| **`v17_u272_ema mir` vs `EL det`** | **`8.3%`** (`2-22-0`) | `-1.625` | `178.1s` | `33.2 / 23.3` | `5.8 / 0.3` | `19 / 8` | `0.422 (0.2347)` |
| **`v17_u272_ema sto` vs `EL det`** | **`16.7%`** (`4-20-0`) | `-1.458` | `161.5s` | `30.5 / 22.2` | `4.8 / 0.2` | `24 / 24` | `0.426 (0.2262)` |
| **`v17_u272_ema sto` vs `EL sto`** | `12.5%` (`3-21-0`) | `-1.500` | `179.6s` | `34.2 / 25.6` | `6.0 / 0.2` | `37 / 41` | `0.411 (0.2013)` |
| **`v17_soup_init det` (`Hog 2.6 EQ`)** | `25.0%` (`6-18-0`) | `-0.667` | `190.3s` | `35.8 / 32.4` | `7.0 / 0.7` | `2 / 5` | `0.428 (0.2660)` |
| **`v17_u150_el det` (`Hog 2.6 EQ`)** | `37.5%` (`9-15-0`) | `-0.208` | `186.1s` | `34.6 / 30.8` | `6.4 / 0.8` | `10 / 5` | `0.403 (0.2200)` |
| **`v17_u250_top det` (`Hog 2.6 EQ`)** | `29.2%` (`7-17-0`) | `-0.625` | `182.9s` | `34.4 / 29.9` | `4.8 / 1.1` | `7 / 1` | `0.364 (0.1931)` |
| **`v17_u272_ema det` (`Hog 2.6 EQ`)** | **`41.7%`** (`10-14-0`) | **`+0.000`** | `181.2s` | `33.6 / 28.1` | `4.1 / 1.1` | `5 / 3` | `0.457 (0.1892)` |

- **Per-Deck Pattern & `det-vs-sto/mir` Paradox (`s19k`):**
  - **`v17_u272_raw det` (`11-13-0`, `-0.167` cd)** beat `mortar_bait`, `xbow_30`, `royal_giant`, `miner_poison`, `log_bait_classic`, `lumberloon_freeze`, `mk_ram_rider`, `egolem_battle_healer`, `miner_wb_magic_archer`, `drill_cycle`, and `egiant_control`.
  - **`v17_u272_ema det` (`9-15-0`, `-0.708` cd)** beat `lavaloon`, `golem_beatdown`, `xbow_30`, `royal_hogs_eq`, `log_bait_classic`, `giant_graveyard`, `balloon_cycle`, `egolem_battle_healer`, and `giant_skeleton_clone`. Combined, `u272_raw` and `u272_ema` beat **`16` distinct Meta archetypes**, missing only `goblin_giant_sparky`, `pekka_bridge_spam`, `hog_26_musk`, `splashyard`, `3m_pump_bait`, `recruits_fireball_bait`, `giant_double_prince`, and `hog_26_eq` across both checkpoints.
  - **Why did `u272_ema mir` (`8.3%`, `2-22`) and `sto` (`16.7%`, `4-20`) collapse relative to `u272_ema det` (`37.5%`)?** When P0-1 suppressed `P(PLAY | [7,9))` to **`0.2414` (`u272_ema`) / `0.1674` (`u272_raw`)**, `det` still cleared critical `P(PLAY) > 0.50` thresholds or waited only cleanly at `0.167`, whereas `sto` randomly sampled `WAIT` **~76% of the time** even at `7–9` elixir, and `mir` (`0.5 * (logp_orig + logp_flip)`) averaged asymmetric borderline `PLAY` logits with opposite-lane `WAIT` logits, collapsing `Log` casts (`17 → 8`) and tactical timing.

### 2.5 28 Deterministic Tactical Micro-Tests & Failing-Drill Logit Forensics

| Category (Drills) | `v17_soup_init` (`det/sto/mir`) | `v17_u100_best` (`det/sto/mir`) | `v17_u150_el` (`det/sto/mir`) | `v17_u200_ema` (`det/sto/mir`) | `v17_u225_top` (`det/sto/mir`) | `v17_u250_top` (`det/sto/mir`) | `v17_u272_raw` (`det/sto/mir`) | `v17_u272_ema` (`det/sto/mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | **`4 / 4 / 4`** | `4 / 4 / 4` | **`3 / 3`** `/ 4` | `4 / 3 / 4` | **`3`** `/ 4 /` **`3`** |
| `B_barb_barrel` (4) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 2 / 3` |
| `C_skeletons_micro` (4) | `4 / 3 / 4` | `3 / 2 / 3` | `4 / 4 / 4` | **`4 / 4 / 4`** | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` |
| `D_evo_king_discipline` (3) | `2 / 2 / 2` | `2 / 2 / 2` | **`3`** `/ 2 / 2` | **`3 / 3 / 3`** | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 3 / 2` | `2 / 3 / 2` |
| `E_espirit_reset` (3) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | **`3 / 3 / 3`** | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` |
| `F_hog_eq_offense` (4) | `2 / 3 / 2` | `2 / 2 / 2` | `2 / 3 / 2` | **`3`** `/ 2 /` **`3`** | `3 / 3 / 3` | `2 / 2 / 3` | `3 / 3 / 3` | `2 / 2 / 3` |
| `G_mighty_miner_post2025` (4) | `3 / 2 / 3` | `3 / 4 / 3` | `3 / 2 / 3` | `3 / 4 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `2 / 2 / 3` | `3 / 3 / 3` |
| `H_dual_ability_economy` (2) | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` |
| **Total (28)** | `22 / 21 / 22` | `21 / 21 / 21` | `23 / 22 / 22` | **`24 / 24 / 24`** | `23 / 23 / 23` | `21 / 21 / 23` | `22 / 22 / 23` | `21 / 22 / 22` |

- **Step-Level Failing-Drill Logit Forensics (`det`):** `u200_ema` reached **`24/28` across `det/sto/mir`**, failing only `barb_barrel_vs_goblin_barrel`, `eq_spell_finish_low_tower`, `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control`. By `u250_top` and `u272_ema`, **`MightyMiner` over-selection** (driven by P0-2's `MM=0` in `static_bc_aux` vs `32` `MM` plays capped at `awr_max=5.0` in `everlight_sil`) caused **3 avoidable regressions**:
  - `cannon_pull_hog_center` (**PASSED `u0–u225`, FAILED at `u250_top` & `u272_ema`**): At `t=0`, `MightyMiner` reached `P=0.610 (-4.40)` at `u250` and **`P=0.641 (-4.36)`** at `u272_ema`, suppressing `Cannon` to **`P=0.120 (-6.02)`** / **`0.097 (-6.24)`**.
  - `evo_cannon_barrage_defense` (**PASSED at `u150_el` & `u200_ema`, FAILED `u225+`**): At `u272_ema t=0`, **`MightyMiner P=0.769 (-4.34)`** crushed `Cannon` (`P=0.215 (-5.62)`), worse than `soup_init` (`MM 0.546` vs `Cannon 0.444`).
  - `eq_hit_cannon_and_tower` (**PASSED at `u200_ema` & `u225_top` & `u272_raw`, FAILED `u250_top` & `u272_ema`**): `Earthquake` climbed cleanly (`P=0.168 soup → 0.203 u150 → 0.374 u272_ema`), **yet `MightyMiner` surged `0.250 → 0.459` (`u250`) / `0.455` (`u272_ema`)** (`Cannon=0.148`), stealing slot 1 at `t=0`.
  - Persistent baseline failures: `barb_barrel_vs_goblin_barrel` (`u272_ema t=0`: `p_wait=1.000`, `Earthquake 0.562 > BarbLog 0.438` — improved from `0.650 > 0.350` at `soup_init`, still waited), `eq_spell_finish_low_tower` (`u272_ema t=0`: `Skeletons P=0.897 > EQ 0.005`), `mighty_miner_latest_copy_ability_retarget` (`t=0`: `p_wait=1.000`), and `dual_ability_champion_plus_hero_control` (`t=0`: `p_play=0.416`, `HogRider P=0.874`).

### 2.6 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24` Games Each, `max_ticks=6000`, `seed_base=15_000`, `0` Faults)

| Matchup | Mode | WR (`W-L-D-T`) | Score Rate | Crown Diff | Avg Len | Spells (`A EQ/Log` vs `B`) | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v17_soup_init` vs `v15_u293_ema`** | `det` | `50.0%` (`12-10-0-2`) | `54.55%` | `+0.125` | `201.0s` | `4/8` vs `9/15` | Soup init immediately beat `v15_u293_ema` |
| **`v17_u100_best` vs `v15_u293_ema`** | `det` | `37.5%` (`9-10-0-5`) | `47.37%` | `-0.042` | `218.0s` | `8/17` vs `6/8` | Dead-even (`-1` win, `5` draws) |
| **`v17_u150_el` vs `v15_u293_ema`** | `det` | `37.5%` (`9-13-0-2`) | `40.91%` | `-0.042` | `209.5s` | `15/5` vs `7/5` | Slight mid-run dip, `-0.042` cd |
| **`v17_u250_top` vs `v15_u293_ema`** | `det` | **`54.2%` (`13-6-0-5`)** | **`68.42%`** | **`+0.292`** | `230.8s` | `22/10` vs `5/6` | **Dominant mirror peak (`+7` wins over `v15`)** |
| **`v17_u272_ema` vs `v15_u293_ema`** | `det` | `37.5%` (`9-9-0-6`) | `50.00%` | **`+0.083`** | `224.5s` | `35/19` vs `6/4` | Even score (`9-9-6`) with `+0.083` cd (`v16` was `6-17`!) |
| **`v17_u272_ema` vs `v15_u293_ema`** | `sto` | `45.8%` (`11-9-0-4`) | **`55.00%`** | `+0.042` | `223.2s` | `41/35` vs `26/36` | Strong stochastic mirror win over `v15` |
| **`v17_u272_ema` vs `v17_soup_init`** | `det` | **`62.5%` (`15-6-0-3`)** | **`71.43%`** | **`+0.458`** | `214.7s` | `25/19` vs `0/4` | Huge `+9` win improvement over own start |
| **`v17_u272_ema` vs `v17_u250_top`** | `det` | **`58.3%` (`14-7-0-3`)** | **`66.67%`** | **`+0.417`** | `218.4s` | `30/12` vs `12/3` | `u272_ema` still gained over `u250_top` in H2H |
| **`v17_u272_ema` vs `v16_u100_best`** | `det` | `37.5%` (`9-13-0-2`) | `40.91%` | `-0.042` | `214.9s` | `32/19` vs `7/5` | Slightly behind `v16_u100_best` in macro mirror (`-0.042` cd) |

---

## 3. Stage-by-Stage Learning Narrative (`Stage 0 → Stage 9`) & Fixed-Probe Forensics

### 3.1 Fixed 400-Step Probe (`seed=7777`, Driver: `v17_u272_ema`) & Live 300-Play `ScriptedBot` Rollouts (`seed=3333`)

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent, tile_H`) on Shared 400-Step Probe

| Card (`Hog 2.6 EQ`) | `v15_u293_ema` | `v17_soup_init` | `v17_u100_best` | `v17_u150_el` | `v17_u200_ema` | `v17_u225_top` | `v17_u250_top` | `v17_u272_raw` | `v17_u272_ema` | Trend (`soup_init → u272_ema`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HogRider`** | `.407 (+0.92, 0.45)` | `.411 (+0.92, 0.48)` | `.451 (+1.31, 0.65)` | **`.459 (+1.22, 0.82)`** | `.446 (+1.12, 0.90)` | `.417 (+1.06, 0.97)` | `.403 (+0.96, 1.07)` | `.377 (+0.75, 1.06)` | `.394 (+0.87, 1.08)` | Peaked `u150` (`0.459`), slightly softer `u272` |
| **`Firecracker`** | `.313 (+0.15, 2.10)` | `.322 (+0.18, 2.04)` | `.251 (-0.15, 1.96)` | `.240 (-0.18, 2.12)` | `.273 (+0.04, 2.15)` | `.291 (+0.12, 2.14)` | `.291 (+0.14, 2.19)` | **`.322 (+0.28, 2.25)`** | `.296 (+0.17, 2.22)` | Dipped mid-run, recovered cleanly |
| **`Cannon`** | `.316 (+0.24, 1.00)` | `.316 (+0.24, 1.01)` | `.333 (+0.22, 0.84)` | **`.414 (+0.65, 0.87)`** | `.406 (+0.74, 0.82)` | `.372 (+0.59, 0.75)` | `.381 (+0.67, 0.77)` | `.345 (+0.48, 0.71)` | `.371 (+0.63, 0.75)` | **Much sharper placement (`tile_H 1.01 → 0.75`)** |
| **`Skeletons`** | `.537 (+0.67, 2.20)` | `.545 (+0.72, 2.21)` | `.518 (+0.75, 2.08)` | `.530 (+0.76, 2.37)` | `.547 (+0.80, 2.40)` | `.552 (+0.82, 2.34)` | `.552 (+0.84, 2.30)` | `.530 (+0.66, 2.34)` | `.544 (+0.77, 2.28)` | Stable cycle |
| **`ElectroSpirit`** | `.782 (+1.07, 1.97)` | `.765 (+1.04, 1.97)` | `.694 (+0.96, 2.05)` | `.725 (+1.14, 2.13)` | `.710 (+1.01, 2.01)` | `.710 (+0.98, 1.90)` | `.720 (+1.02, 1.92)` | `.694 (+0.84, 1.90)` | `.711 (+0.95, 1.90)` | Slightly moderated `1`-elix cycle (`0.77 → 0.71`) |
| **`Earthquake`** | `.320 (-0.35, 1.91)` | `.305 (-0.39, 1.95)` | `.280 (-0.47, 1.89)` | `.283 (-0.42, 2.24)` | `.280 (-0.46, 2.12)` | `.275 (-0.49, 2.04)` | `.278 (-0.48, 2.07)` | `.278 (-0.44, 2.29)` | `.280 (-0.45, 2.14)` | Steady `-0.45` probe, but **`EQ det300` rose `3 → 20`!** |
| **`BarbLog`** | `.202 (-0.55, 1.89)` | `.213 (-0.53, 1.88)` | **`0.262 (-0.40, 2.10)`** | `.239 (-0.52, 2.52)` | `.233 (-0.55, 2.49)` | `.233 (-0.54, 2.43)` | `.232 (-0.57, 2.45)` | `.244 (-0.50, 2.47)` | `.237 (-0.54, 2.42)` | Higher (`0.237` vs `0.202 v15`), wider `tile_H` |
| **`MightyMiner`** | `.541 (+1.36, 1.92)` | `.518 (+1.25, 1.92)` | `.526 (+1.24, 2.13)` | `.542 (+1.35, 2.39)` | `.508 (+1.17, 2.45)` | `.537 (+1.25, 2.41)` | `.535 (+1.26, 2.39)` | `.515 (+1.16, 2.43)` | `.528 (+1.23, 2.40)` | Strong tank bias (`+1.23` global, spiked in `A/D/F` drills) |

#### Shared Probe (`P(PLAY)`, Spatial Decomposition, Raw Logit Mean, Mirror TV) & Live 300-Play `ScriptedBot` Rollouts

| Checkpoint | `[0,3) / [3,5) / [5,7) / [7,9)` | `ab0` | `conv / prior / tot std` | `top1 / H_tl` | `raw_sl_mean ± std` | `mir_tv (T / S / Tl)` | Live `det` (`Hog/FC/Can/Sk/ES/EQ/Log/MM`) | `Left%` | Live `sto` (`EQ / Log`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`v15_u293_ema`** | `.094 / .208 / .257 / .501` | `.113` | `3.08 / 2.46 / 3.48` | `.494 / 1.93` | `-0.50 ± 2.43` | `(.0052, .0101, .1120)` | `30 / 48 / 45 / 56 / 56 /` **`9 / 5`** `/ 51` | `59.0%` | `5 / 8` |
| **`v17_soup_init`** | `.094 / .200 / .225 / .471` | `.132` | `3.06 / 2.49 / 3.47` | `.495 / 1.92` | `-0.41 ± 2.26` | `(.0067, .0094, .1022)` | `29 / 45 / 45 / 60 / 59 /` **`3 / 2`** `/ 57` | `61.7%` | `14 / 13` |
| **`v17_u100_best`** | `.094 / .187 / .196 / .408` | `.129` | `3.41 / 2.35 / 3.74` | `.475 / 2.01` | `-0.31 ± 1.79` | `(.0069, .0086, .1030)` | `32 / 46 / 47 / 60 / 57 /` **`3 / 2`** `/ 53` | `61.3%` | `10 / 11` |
| **`v17_u150_el`** | `.095 / .207 / .199 /` **`.522`** | `.120` | `3.31 / 2.35 / 3.62` | `.422 / 2.27` | `-0.41 ± 2.00` | `(.0073, .0108, .1026)` | `32 / 39 / 46 / 58 / 55 /` **`11 / 5`** `/ 54` | `58.0%` | `20 / 16` |
| **`v17_u200_ema`** | `.094 / .209 / .198 /` **`.519`** | `.122` | `3.41 / 2.27 / 3.70` | `.432 / 2.22` | `-0.20 ± 2.17` | `(.0055, .0103, .1012)` | `26 / 43 / 46 / 58 / 55 /` **`13 / 4`** `/ 55` | `57.7%` | `18 / 11` |
| **`v17_u225_top`** | `.094 / .216 / .198 / .453` | `.120` | `3.55 / 2.22 / 3.82` | `.440 / 2.19` | `-0.07 ± 2.13` | `(.0048, .0096, .1003)` | `26 / 43 / 50 / 57 / 55 /` **`10 / 9`** `/ 50` | `54.3%` | `17 / 10` |
| **`v17_u250_top`** | `.094 / .208 / .194 /` **`.335`** | `.101` | **`3.56`** `/ 2.21 /` **`3.82`** | `.434 / 2.21` | `+0.03 ± 2.09` | `(.0048, .0100,` **`.0958`**`)` | `31 / 41 / 50 / 59 / 56 / 9 / 2 / 52` | **`50.0%`** | `14 / 11` |
| **`v17_u272_raw`** | `.094 / .202 / .193 /` **`.167`** | `.064` | `3.41 / 2.26 / 3.76` | `.426 / 2.26` | `-0.05 ± 1.78` | `(.0048, .0100, .1064)` | `28 / 44 / 41 / 57 / 48 /` **`20 / 10`** `/ 52` | `53.3%` | `18 / 11` |
| **`v17_u272_ema`** | `.094 / .205 / .192 /` **`.241`** | `.084` | `3.49 / 2.23 / 3.78` | `.432 / 2.21` | `+0.05 ± 1.98` | `(.0053, .0098,` **`.0925`**`)` | `29 / 42 / 46 / 58 / 52 /` **`14 / 4`** `/ 55` | `54.7%` | `18 / 15` |

### 3.2 What the Model Learned & Did in Each Stage (`Stage 0 → Stage 9`)

1. **Stage 0 — Soup Init & Imbalanced `bc_aux` (`u0`):** Hydrated `v17_soup_init.pt` (`0.70 * v15_u293_ema + 0.30 * v16_u100_best`), which immediately inherited `v16_u100`'s **`29.2%` `EL` Meta `det`** and `v15_u293`'s **`1634.9` Elo** + `12-10-2` H2H edge over `v15`. Built `bc_aux_chunks_v17.pt` (`48` chunks, `41.45%` spells), **but `MightyMiner=0` across all `152` static play frames** (`EQ=30, Log=33, Cannon=26`).
2. **Stage 1 — Fast Soup Adaptation & `SIL` Filling (`u1 → u25`, `0 → 237.2k` steps):** `wr100_everlight` opened at **`0.207`**, `ep_wr` at **`58.9%`**, and `SIL` filled to `39/31` chunks while `mir_tv` improved toward `0.10`. Already at `u1`, `pg_type=+0.0125` signaled early `win_ok=False` centering asymmetry on `Everlight`.
3. **Stage 2 — Early Anchor & `SIL` Pool Saturation (`u26 → u50`, `237.3k → 474.5k` steps):** `SIL` saturated at `80/48` (`everlight`/`mirror`), `wr100_self_snapshot` surged to **`0.590`** (`0.64` at `u26`), and `u50` fired `[ANCHOR_REFRESH] detMean=0.79`, though positive `pg_type` spikes averaged `+0.00902` (`pg_loss=+0.00701`).
4. **Stage 3 — `pg_loss` Spikes vs Mirror Strength (`u51 → u75`, `474.5k → 712.1k` steps):** `bc_aux_loss` peaked (`mean 2.096`, max `3.132` at `u67`) as `v17` digested high-`AWR` `SIL` frames (`median=5.0`). Positive `pg_loss` spikes (`+0.18134` at `u62`, `+0.08354` at `u75`) pulled `u75` `detEL` up to `0.25` (`micro=0.79`).
5. **Stage 4 — First Composite Peak at `u100` (`u76 → u100`, `712.1k → 949.3k` steps):** `u100` hit `DET_EVAL` `Scripted=0.96, d0=0.88, d1=1.00, EL=0.21, comp=0.752` (`best_det.pt`), firing `[ANCHOR_REFRESH] detMean=0.92`. Locally on `s19k` Gauntlet & `Everlight`, however, `u100_best` temporarily dipped (`Scripted 62.5%`, `Elo 1515.4`, `EL Meta 8.3%`, `det300 EQ/Log=3/2`) as early `bc_aux` (`BarbLog` probe preference peaking at `0.262`) traded off against macro `Everlight` defense.
6. **Stage 5 — Post-Anchor Re-Calibration (`u101 → u125`, `949.3k → 1.19M` steps):** Shifting `anchor` to `u100` temporarily dropped `ep_wr` (`51.8%`) and `u125` `DET_EVAL` (`detS=0.67, detEL=0.08`), while `scripted` training WR peaked (`0.750`, max `0.79` at `u114`) and `Cannon` spatial sharpness improved.
7. **Stage 6 — `best_el` Recovery & Spatial Sharpening (`u126 → u150`, `1.19M → 1.42M` steps):** `u150` (`best_el.pt`) restored `Elo 1634.9` (`d0=100%, Scripted=79.2%`, `sto Scripted=91.7%`), **`Everlight` `DET_EVAL` peaked at `0.29` (`s20k mir=25.0%`, `s19k` Hog Mirror `37.5%`)**, `det300 EQ` jumped `3 → 11`, **`Cannon` probe preference peaked (`0.414`, `tile_H 0.87`)**, and `P(PLAY | [7,9))` reached **`0.522`**.
8. **Stage 7 — Micro-Test Peak `24/28` & `wr100_everlight` Peak `0.28` (`u151 → u200`, `1.42M → 1.90M` steps):** `v17_u200_ema` achieved **`24/28` across `det/sto/mir`** (passing `D=3/3`, `eq_hit_cannon_and_tower`, `0.0%` `@10` freeze, `83.3%` `Scripted`, `EQ=13` `det300`) and hit `v17`'s run-high `wr100_everlight=0.28` at `u200`, while `mir_tv_tile` neared `0.1012` — even as positive `pg_loss` spikes (`+0.17559` at `u161`, `+0.15177` at `u181`, `+0.14866` at `u194`) began eroding high-elixir `PLAY` probability.
9. **Stage 8 — Peak Hog Mirror vs `v15` Alongside Maximum `pg_loss` Spike (`u201 → u250`, `1.90M → 2.37M` steps):** `conv_std` peaked at **`3.56`** and `v17_u250_top` crossed Symmetry **`0.0958 < 0.10`** while crushing `v15_u293_ema` **`13-6-0-5` (`68.4%`, `cd=+0.292`, `EQ=22`)** in H2H Hog Mirror (`wr100=0.67` at `u225`, `det comp=0.751` at `u250`). Simultaneously, the P0-1 **`+0.27592` (`u238`)** spike drove `P(PLAY | [7,9))` down `0.519 → 0.335`, while P0-2's `MM` AWR skew regressed `micro_tests` (`24/28 → 21/28 det` at `u250`).
10. **Stage 9 — `Everlight` Meta Breakthrough & `@10` Freeze Divergence (`u251 → u272`, `2.37M → 2.58M` steps):** In the final `22` updates, **`u272_raw` broke through to `45.8% det` (`11-13-0, cd=-0.167, EQ=19`)** on `s19k` `Everlight` Meta and `u272_ema` reached **`37.5% det` Meta + `41.7% det` (`cd=0.000`) `Everlight` Hog Mirror + `0.0925` symmetry + `15-6` over `soup_init`**, aided by `EQ` climbing to `20` (`raw`) / `14` (`ema`) in `det300` — **yet** sustained `+pg_type` updates (`u250 +0.0205`, `u272 +0.0572`) collapsed `P(PLAY | [7,9))` to **`0.167` (`raw`) / `0.241` (`ema`)**, triggering **`82.35%` / `85.71%` `@10` freezes** and collapsing `u272_ema` `sto`/`mir` vs `Everlight` (`16.7%` / `8.3%`).

---

## 4. Detailed RL & Policy Diagnosis + Drift, Snapshot & `SIL` Forensics

### Diagnosis 1 (P0) — `center_stage_advantages` `win_ok=False` Asymmetry Re-Introduced Anti-PLAY `pg_type` Spikes ([`training/ppo_learner.py:685-720`](../training/ppo_learner.py#L685-L720))

In `v17`, `policy_loss` flipped back from `v16`'s clean `-0.01794` to **`+0.00603`**, with **`83 / 272` (`30.5%`) positive `policy_loss` updates**, `64 > +0.03`, and **`74 > +0.01` `pg_type` spikes** (peaking at `upd=238`: `pg=+0.27592, pg_type=+0.09288, pg_slot=+0.11787, pg_tile=+0.10862`). Why?
- Inside `center_stage_advantages`, `out` is initialized to global-centered `(a - g_mean) * m` (`L676`). The tier loop (`L683-706`) then overwrites each `opp_tier` with `(a - t_means[tid]) / t_std` **only if `win_ok` is `True`** (`t_win_frames[tid] >= 32` whenever `t_out_frames[tid] > 0`).
- Whenever an `Everlight` rollout chunk happens to contain **`0` winning outcome frames and `>0` losing frames (`win_ok=False`)**, line `690` (`if not win_ok: continue`) **leaves `Everlight` frames uncentered at `(a - g_mean) < 0`** while zero-centering `Random`, `Scripted`, `Search`, and `SelfSnapshot` to `0.0000`!
- Because `Everlight` accounts for `35–45%` of frames, the combined batch no longer has zero mean advantage — every epoch 1 step computes `r = 1` (`kl = 0.0000`) and evaluates `-E[adv] > 0`! Because `(1 - p(PLAY)) ≈ 0.84` vs `(1 - p(WAIT)) ≈ 0.16` in `softmax(type_logits)`, uniform negative `adv_type` pushes **`type_logit(PLAY)` down ~5× harder than `type_logit(WAIT)`**, directly shrinking `P(PLAY | [7,9))` (`0.522 → 0.167/0.241`), causing `@10` freezes (`82.4–85.7%`), and destroying `sto` (`16.7%`) / `mir` (`8.3%`) `Everlight` WR!
- **Controlled `lr=0.0` Proof (`v17_sil_adv_diag.json`, 3 rollouts from `v17_u272_ema`):**

| Rollout (`lr=0.0`) | `Everlight` (`win_ref / loss_ref`, `win_ok`) | `Everlight` Centered Mean (`type / slot / tile`) | Other Tiers Centered Mean | Global `pg_r1` (`t / s / tl`) | Logged `policy_loss` (`pg_type / pg_slot / pg_tile`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rollout 1 (`upd=1`)** | `0 / 0`, `win_ok=True` | `0.0000 / -0.0000 / -0.0000` | `0.0000` | `-0.0000 / 0.0000 / -0.0000` | **`0.00000`** (`-0.00000 / 0.00000 / 0.00000`) |
| **Rollout 2 (`upd=2`)** | `526 / 855`, `win_ok=True` | `-0.0000 / -0.0000 / 0.0000` | `0.0000` | `-0.0000 / 0.0000 / -0.0000` | **`-0.00000`** (`-0.00000 / -0.00000 / -0.00000`) |
| **Rollout 3 (`upd=3`)** | **`0 / 59`, `win_ok=False`** | **`-0.17860 / -0.12539 / -0.12781`** | `0.0000` | **`+0.07898 / +0.05382 / +0.05796`** | **`+0.16757`** (`+0.07897 / +0.05382 / +0.05796`, `kl=0.00000`) |

*(Note: Unlike `v16`, `Rollout 1` and `Rollout 2` confirm that `v17`'s `denom_override` microbatch fix eliminated microbatch-weighting distortion completely — `pg == 0.0000` whenever `win_ok=True` for all tiers! All `83/272` spikes came strictly from `win_ok=False`.)*

### Diagnosis 2 (P0) — `static_bc_aux` `MightyMiner=0` Imbalance, High `static_bc_aux` NLL, & Saturated `AWR` Cap (`median=5.0`) ([`training/ppo_learner.py:2222-2571`](../training/ppo_learner.py#L2222-L2571), [`training/bc_warmstart.py:1001-1210`](../training/bc_warmstart.py#L1001-L1210))

| Pool (`chunks / valid / play / spell / wb`) | `Hog / FC / Can / Sk / ES / EQ / Log / MM` | `AWR w` (`p25 / med / mean / p75`) | Checkpoint | `w_slot_nll` | `w_tile_nll` | `bc_aux_loss` | `p_slot < 0.2` | `p_tile < 0.01` | `spell` (`s / tl`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`everlight_sil`** (`80 / 1854 / 192 / 19 / 46`) | `25 / 23 / 21 / 41 / 31 / 13 / 6 /` **`32`** | `2.84 /` **`5.00`** `/ 4.04 / 5.00` | `v17_soup_init` | `0.697` | `3.198` | `1.366` | `12.27%` | `26.56%` | `1.46 / 2.77` |
| | | | `v17_u100_best` | `0.690` | `2.883` | `1.324` | `6.75%` | `25.52%` | `1.34 / 3.15` |
| | | | `v17_u272_ema` | **`0.282`** | `1.198` | **`0.543`** | **`3.68%`** | **`0.00%`** | `0.40 / 1.42` |
| **`mirror_sil`** (`48 / 1097 / 123 / 9 / 33`) | `10 / 19 / 23 / 26 / 24 / 6 / 3 /` **`12`** | `1.81 / 3.78 / 3.43 / 5.00` | `v17_soup_init` | `0.457` | `3.090` | `0.994` | `7.45%` | `30.89%` | `1.37 / 2.85` |
| | | | `v17_u272_ema` | **`0.214`** | `0.986` | **`0.419`** | **`3.19%`** | `3.25%` | `0.77 / 1.30` |
| **`static_bc_aux`** (`48 / 1132 / 152 / 63 / 43`) | `17 / 5 / 26 / 18 / 23 /` **`30 / 33`** `/`**`0`** | `1.00` (fixed) | `v17_soup_init` | `1.509` | `2.060` | `2.469` | **`31.82%`** | `9.87%` | `2.00 / 2.61` |
| | | | `v17_u100_best` | **`1.957`** | `1.937` | **`3.130`** | **`39.09%`** | `8.55%` | `2.59 / 2.49` |
| | | | `v17_u272_ema` | **`1.729`** | `2.318` | **`2.826`** | **`35.45%`** | `13.16%` | `2.09 / 2.75` |

- **Two Compounded Failure Modes:**
  1. **Saturated `AWR` Over-Weighted `everlight_sil` (`44 MM` SIL plays vs `0` in `static_bc_aux`):** With `awr_beta = 1.0` on unit-std `adv_base`, any `adv_base >= 1.61` saturates `exp(adv_base)` at `awr_max_weight = 5.0` (over 50% of `everlight_sil` frames!). `everlight_sil` (`32` `MM` plays) was weighted `~4.04×` per play vs `1.0×` for `static_bc_aux` (`0` `MM` plays), creating a massive `~180:0` effective gradient skew in `MightyMiner`'s favor and breaking `cannon_pull_hog_center`, `evo_cannon_barrage_defense`, and `eq_hit_cannon_and_tower` after `u225`.
  2. **`static_bc_aux` Stayed Poorly Fitted (`NLL = 2.83–3.13`, `35.45% p_slot<0.2`):** Unlike `everlight_sil`/`mirror_sil`, `static_bc_aux` slot NLL actually worsened (`1.51 → 1.73`, `spell_slot_nll=2.09`) because `65%` teacher sampling on deterministic/off-policy `SearchTeacher` & `B/F` drill states with weight `1.0` was outvoted by `4.04×`-weighted `everlight_sil` (`35%` sampling × `4.04×` weight ≈ `1.4×` larger weight per play!) and decaying `bc_aux_coef` (`0.008 → 0.0033` at `u272`).

### Diagnosis 3 (P1) — Slow EMA Lag (`ema_decay=0.990`) & `2.51M` On-Policy Exploration/Capacity Ceiling

- Because EMA half-life at `0.990` is `~69` updates (`~655k` steps), `v17_u272_ema` lagged `v17_u272_raw` by **`0.64–1.63%`** rel-L2 (`action_head.slot = 1.17%`), costing **`-8.3 pp` on `Everlight` Meta (`45.8% raw` vs `37.5% ema`)** and `-6` `EQ` casts (`20` vs `14` in `det300`), while simultaneously `u272_raw` carried worse `@10` freeze (`28/34` vs `6/7`) and `mir_tv_tl` (`0.1064` vs `0.0925`). Meanwhile, `wr100_everlight` (`0.183` mean vs `v15` `0.179`, `v16` `0.174`) confirms that breaking `>= 50%` reliably across `det/sto/mir` vs `17.4M` `Everlight` still requires the `ObsEncoder v3.1` (`17.456.261210`) + `TPU v5e-8` `ExIt`/architecture scaling track.

### 4.4 Module Parameter Drift (`2,512,356` Params) & `snapshot_pool` Forensics

| Module Group | Params | `293e→soup` | `soup→u100` | `soup→u150` | `soup→u200` | `soup→u225` | `soup→u250` | `soup→u272e` | `soup→u272r` | `r↔e @ 272` | `soup→anc272` | `293e→fbc272` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `card_encoder` | `66,920` | `0.09%` | `0.29%` | `0.37%` | `0.41%` | `0.43%` | `0.45%` | `0.46%` | `0.48%` | `0.08%` | `0.14%` | `0.00%` |
| `encoders` | `146,716` | `1.14%` | `3.87%` | `4.79%` | `5.29%` | `5.47%` | `5.65%` | `5.82%` | `6.11%` | `0.95%` | `1.82%` | `0.00%` |
| `hand_slot_enc` | `7,168` | `0.97%` | `2.92%` | `3.41%` | `4.03%` | `4.27%` | `4.37%` | `4.42%` | `4.48%` | `0.76%` | `1.36%` | `0.00%` |
| `spatial_stem` | `93,120` | `1.53%` | `4.63%` | `5.76%` | `6.63%` | `6.87%` | `7.06%` | `7.22%` | `7.56%` | `1.39%` | `2.24%` | `0.00%` |
| `blocks` *(ResNet)* | `1,221,120` | `1.74%` | `5.44%` | `6.69%` | `7.62%` | `8.00%` | `8.30%` | `8.54%` | `8.96%` | `1.49%` | `2.61%` | `0.00%` |
| `pool_proj` | `3,104` | `2.09%` | `6.68%` | `7.96%` | `8.60%` | `8.99%` | `9.28%` | **`9.51%`** | **`9.94%`** | `1.63%` | `2.95%` | `0.00%` |
| `gru` | `689,664` | `1.47%` | `4.99%` | `6.02%` | `6.75%` | `7.00%` | `7.21%` | `7.36%` | `7.69%` | `1.30%` | `2.32%` | `0.00%` |
| `action_head.type` | `22,276` | `0.67%` | `2.23%` | `2.62%` | `2.98%` | `3.17%` | `3.29%` | `3.39%` | `3.66%` | `0.71%` | `1.03%` | `0.00%` |
| `action_head.slot` | `51,201` | `1.43%` | `4.60%` | `5.50%` | `6.04%` | `6.30%` | `6.49%` | `6.61%` | `6.89%` | `1.17%` | `2.10%` | `0.00%` |
| `action_head.tile_conv` | `18,945` | `1.17%` | `3.74%` | `4.36%` | `4.88%` | `5.21%` | `5.53%` | `5.73%` | `6.04%` | `1.06%` | `1.74%` | `0.00%` |
| `action_head.tile_prior` | `2,364` | `0.43%` | `2.19%` | `2.44%` | `2.68%` | `2.77%` | `2.76%` | `2.78%` | `2.78%` | `0.38%` | `0.97%` | `0.00%` |
| `action_head` *(shared)* | `3,232` | `1.40%` | `4.32%` | `5.24%` | `5.94%` | `6.28%` | `6.58%` | `6.77%` | `7.10%` | `1.12%` | `2.09%` | `0.00%` |
| `critic_head.v_full` | `112,979` | `0.79%` | `2.55%` | `3.18%` | `3.68%` | `3.88%` | `4.10%` | `4.29%` | `4.59%` | `0.64%` | `1.29%` | `0.00%` |
| `critic_head.v_obs` | `50,049` | `1.07%` | `3.72%` | `4.79%` | `5.49%` | `5.90%` | `6.26%` | `6.53%` | `6.95%` | `0.82%` | `1.96%` | `0.00%` |
| `critic_head.p_win` | `21,185` | `1.01%` | `3.98%` | `4.94%` | `5.57%` | `5.97%` | `6.27%` | `6.52%` | `6.94%` | `0.89%` | `1.94%` | `0.00%` |

- **`snapshot_pool` Forensics:** At `u100`: `sid=0..7` (`627` games, model WR `62.87%` vs `sid=0` [`v14b_u599`] and `60.50%` vs `sid=1` [`v15_u293`]); at `u200`: `sid=0..11` (`1,168` games, beating `sid=10` at `62.50%`); at `u272`: `sid=2..13` (`1,219` cumulative games with `50.0–60.0%` model WR against recent `sid=8..13` snapshots), confirming healthy, sustained self-play progress across the entire run.

---

## 5. Actionable RL, Policy & Infrastructure Improvement Plan (`v18` & `TPU v5e-8`)

### Priority 0 (Mandatory Before `v18` `2× T4` Launch)

1. **Eliminate the `win_ok=False` Centering Hole in `center_stage_advantages` ([`training/ppo_learner.py:685-720`](../training/ppo_learner.py#L685-L720)):**
   - **Root Fix:** Never leave a `win_ok=False` tier uncentered at negative `(a - g_mean)` inside a zero-centered batch! Instead, either (a) **within-tier center** `win_ok=False` tiers AND apply an explicit tier weight scale (`loss_only_pg_scale: float = 0.35`, so `v_full` [`EV=0.94`] still separates good plays from bad plays within losing `Everlight` games without rewarding losses with full `+1.0` std or injecting global negative `adv` bias), OR (b) maintain a **cross-rollout per-tier EMA baseline** (`ema_mean[tid], ema_std[tid]`) followed by a mandatory **final global zero-mean assertion (`|E[adv_stage]| < 1e-5`)** on every stage (`type`, `slot`, `tile`).
   - Add a regression test in [`tests/test_reward_and_ppo.py`](../tests/test_reward_and_ppo.py) feeding `Everlight win_ref_frames=0, loss_ref_frames=64` alongside `win_ok=True` tiers and asserting exact **`pg_r1 == 0.0` at `lr=0.0`**!
2. **Re-Calibrate `AWR-SIL` & Rebalance `bc_aux_chunks_v18.pt` ([`training/ppo_learner.py:2222-2571`](../training/ppo_learner.py#L2222-L2571), [`training/bc_warmstart.py:1073-1210`](../training/bc_warmstart.py#L1073-L1210)):**
   - Un-saturate AWR weights: lower `bc_aux_sil_awr_beta: 1.0 → 0.50` and `bc_aux_sil_awr_max_weight: 5.0 → 2.5` (plus normalize AWR weights to unit mean per sampled batch so `SIL` cannot out-vote static teacher chunks by `4×`).
   - Add **`A_anti_eq_cannon`** (`cannon_pull_hog_center`) and **`D_evo_king_discipline`** (`evo_cannon_barrage_defense`) micro-drills plus a balanced `MightyMiner` quota (`SearchTeacher d0/d1`) into `bc_aux_chunks_v18.pt`, and soften `bc_aux_coef` decay floor (`0.008 → 0.004` rather than `0.002`) to pull `static_bc_aux` NLL down from `2.83 → <1.5` and lock **`>= 25/28` micro-tests**.
3. **Speed Up EMA & Gate `DET_EVAL` Against `@10` Freezes ([`configs/phase2b_hog26_2p4m.yaml:161`](../configs/phase2b_hog26_2p4m.yaml#L161)):**
   - Tighten `ema_decay: 0.990 → 0.985` (half-life `~46` updates instead of `~69`) so `ema` captures late-run `Everlight` gains like `u272_raw`'s `45.8%`, and log `@10` conditional wait rate + `raw` `Everlight` WR in `DET_EVAL` (penalizing `@10` freeze `> 2%` in `comp`).

### Priority 1 (Parity & Freeze Guardrails)

4. **Cure `det-vs-sto/mir` Parity (`< 5 pp`) & Prevent `@10` Freezes:**
   - Fixing P0-1 restores `P(PLAY | [7,9))` from `0.17–0.24 → 0.45–0.52`, removing the root driver of the `-20.8/-29.2 pp` `det-vs-sto/mir` collapse and `@10` freezes.
   - Add a mild `mir_kl_coef` (`0.005–0.01`) only if `det-vs-mir` parity stays `> 5 pp` after fixing P0-1, and include a quick `@10` wait assertion in `DET_EVAL`.

### Priority 2 (Parallel Strategic Track — `TPU v5e-8`)

5. **Execute `ObsEncoder v3.1` (`17.456.261210`) + `5M–10M` / `Z_2`-Equivariant `ExIt` Track:**
   - Use the separate `20 h/wk` `TPU v5e-8` quota to train a scaled (`5M–10M` or `Z_2`-equivariant) network on `ObsEncoder v3.1` (`17.456.261210`) with **Clean-Room Multi-Deck BC + `SearchTeacher` `ExIt` distillation** over losing `Everlight` states (`0.183 → 0.50+` `wr100_everlight`).

### Summary `v16 → v17 → Proposed v18` Diff Table

| Parameter / Mechanism | `v16` (`u1–268`) | `v17` (`u1–272`) | Proposed `v18` (`u1–350` on `2× T4`) | Target Effect |
| :--- | :---: | :---: | :--- | :--- |
| **Init Seed** | `v15_u293_ema` | `0.70*v15_293 + 0.30*v16_100` | **`v17_u272_ema` (or locally verified `v17_u272_ema + v17_u200_ema` soup)** | Keeps `41.7%` `EL` Hog Mirror, `37.5–45.8%` `EL` Meta, `0.092` sym, `24/28` micro |
| **Advantage Centering** | Pooled cross-tier (`-0.114` `EL`) | Per-tier (`win_ok=False` left negative -> `83/272` `+pg`!) | **Zero-mean every tier (attenuated `0.35×` loss-only scale) + `\|mean\| < 1e-5` assert** | Exact `pg_r1 == 0.0` ALWAYS; cures `P(PLAY \| [7,9))` (`0.24→0.50`) & `@10` freeze |
| **`AWR-SIL` & Static `bc_aux`** | Unfiltered `65%` `SIL`, `0` spells | Gated `SIL` (`awr_beta=1.0, max=5.0`), `MM=0` static (`41%` spells) | **`awr_beta=0.5, max=2.5` (unit-mean norm); add `A+D` drills + `MM` in `bc_aux_v18`; `coef: .008→.004`** | Stops `MM` over-selection; lifts micro-tests `21/28 → 25+/28` |
| **EMA & `DET_EVAL`** | `ema=0.990`, `eval @25` | `ema=0.990`, `eval @25` | **`ema=0.985`, track `@10` wait & `raw` `EL` in `DET_EVAL` (`u272/end` included)** | Captures `45.8% raw` `EL` ceiling cleanly in EMA without `@10` freeze |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Patched `v18` Continuation Warm-Started From `v17_u272_ema` (or Verified `u272_ema + u200_ema` Soup) [RECOMMENDED Immediate `2× T4`]** | `v17_u272_ema` (`37.5%` `EL` Meta, `41.7%` `EL` Hog Mirror `cd=0.00`, `0.0925` sym, `15-6` vs `soup`, `1606.6` Elo, healthy weights `raw_slot_std=1.98`), optionally souped `0.50/0.50` or `0.65/0.35` with `v17_u200_ema` (`24/28` micro, `0%` `@10` freeze, `83.3%` `Scripted`) | **~9.5 h** (`1` Kaggle `2× T4` session, `u1 → u350`) | **Highest-ROI immediate `2× T4` path:** Unlike `v16_u268_ema` (whose backbone suffered severe entropy collapse `std=0.55` and `6-17` mirror decay), `v17_u272_ema` has healthy spatial/slot features and only needs P0-1/P0-2/P0-3 to clear its superficial `type_head` anti-PLAY shift (`P(PLAY\|[7,9))=0.24`) and `MightyMiner` bias within ~25–50 updates. |
| **Option B: Raw `--resume` From `v17_u272` Without Fixing P0-1 [REJECTED]** | `v17_u272` with buggy `win_ok=False` `center_stage_advantages` | **~3.5–9.5 h** | **Compounds active degradation:** `@10` freezes (`82–86%`) and `sto`/`mir` parity loss (`16.7%`/`8.3%`) will worsen whenever `Everlight` hits `0` wins in a rollout. |
| **Option C: Start Fresh From `upd 0` (`bc_init`) on Same `2.51M` Architecture (`2× T4`) [REJECTED]** | Fresh `bc_init` (`u0`) | **~17–19 h** (`2+` T4 sessions) | **Wastes ~45 h of cumulative T4 compute:** Throws away `v17`'s `45.8%`/`37.5%` `EL` Meta, `41.7%` `EL` Hog Mirror, `0.0925` symmetry, and `15-6` H2H macro improvements without addressing `2.51M` capacity. |
| **Option D: Start Fresh ONLY on `TPU v5e-8` With `ObsEncoder v3.1` + `5M–10M` / `Z_2` + `ExIt` [RECOMMENDED Strategic Track]** | Fresh scaled backbone (`20 h/wk` separate TPU quota) | **~9 h TPU** (`$0` T4 cost) | **Right place for a fresh start:** Needed to push `wr100_everlight` past the `0.183` `2.51M` on-policy plateau into consistent `50%+` `Everlight` Meta WR across `det/sto/mir`. |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh Verdict:** **DO NOT start fresh from `u0` on `2× T4`, and DO NOT raw-resume `v17_u272` as-is. Launch a patched `v18` continuation (`u1 → u350`, ~9.5 h on `2× T4`) warm-started from `v17_u272_ema` (or a locally verified `v17_u272_ema + v17_u200_ema` soup) with the P0-1/P0-2/P0-3 fixes applied, while advancing the `ObsEncoder v3.1` (`17.456.261210`) + `TPU v5e-8` `ExIt`/scaling fresh-start track in parallel.**
2. **Ordered Next Steps:**
   1. **Local 10-Min Seed Soup Check:** Evaluate `v17_u272_ema`, `0.65 * v17_u272_ema + 0.35 * v17_u200_ema`, and `0.50 * v17_u272_ema + 0.50 * v17_u200_ema` on `Gauntlet` (`@10` wait & `Scripted`) + `28 Micro-Tests` + `24g Everlight` Meta/Mirror (`det/sto/mir`) to pick the strongest clean `v18` seed.
   2. **Land P0-1 `center_stage_advantages` Fix & Unit Test ([`training/ppo_learner.py`](../training/ppo_learner.py), [`tests/test_reward_and_ppo.py`](../tests/test_reward_and_ppo.py)):** Center `win_ok=False` tiers within-tier + apply `0.35×` loss-only PG scale (or per-tier EMA baseline) + assert `|E[adv_stage]| < 1e-5`; verify `pg_r1 == 0.0` at `lr=0.0` when `Everlight` has `0` winning frames.
   3. **Land P0-2 / P0-3 Fixes & Rebuild `bc_aux_chunks_v18.pt` ([`training/bc_warmstart.py`](../training/bc_warmstart.py), [`configs/phase2b_hog26_2p4m.yaml`](../configs/phase2b_hog26_2p4m.yaml)):** Set `bc_aux_sil_awr_beta: 0.5`, `bc_aux_sil_awr_max_weight: 2.5` (unit-mean normalized), `bc_aux_coef: 0.008 → 0.004`, `ema_decay: 0.985`, add `A_anti_eq_cannon` + `D_evo_king_discipline` + balanced `MightyMiner` chunks to `bc_aux_chunks_v18.pt`, and gate `DET_EVAL` on `@10` wait `< 2%` (plus final-update eval).
   4. **Verify Locally (`~5 min`):** Run `pytest tests/ -v`, `ruff check`, and a 5-rollout `lr=0.0` `adv_diag` confirming zero `+pg` spikes across both `win_ok=True` and `win_ok=False` rollouts.
   5. **Launch `v18` on Kaggle `2× T4` (`u1 → u350`, `max_wall_minutes: 570.0`):** Target all exit gates simultaneously: `>= 1650+` Elo, `0.0%` `@10` freeze, `>= 25/28` micro-tests, `mir_tv_tile < 0.10`, `>= 40–45%+` `Everlight` Meta (`< 5 pp` `det/sto/mir` parity), `>= 45%` `Everlight` Hog Mirror.
   6. **Parallel Strategic Track (`ObsEncoder v3.1` + `17.456.261210` + `TPU v5e-8`):** Execute the fresh `5M–10M` / `Z_2`-equivariant Multi-Deck BC + `SearchTeacher` `ExIt` run on `TPU v5e-8` (`20 h/wk` quota).
