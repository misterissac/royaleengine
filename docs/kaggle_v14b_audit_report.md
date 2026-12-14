# RoyaleEngine Kaggle `phase2_hog26_2p4m_v14b` (Phase 2 Resumed `u275 → u599`) Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-14  
**Audited Run:** `phase2_hog26_2p4m_v14` resumed as **`v14b`** (git commit `30e7a53`, executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json), launched `2026-12-13 11:32:41 UTC`, reached `max_wall_minutes: 600.0` cleanly right after `upd 599` at `elapsed_s = 36,092.4 s` / `10.03 h`, syncing `checkpoint_step_005654293.tar.gz`, `manifest.json`, and `metrics.jsonl` to Hugging Face Hub `misterissac/royaleengine-ckpts` at `2026-12-13 21:36:01–21:36:03 UTC`; Kaggle reported `KernelWorkerStatus.CANCEL_ACKNOWLEDGED` with empty `/kaggle/working/` output, making HF sync critical)  
**Verified HF Artifacts (`royaleengine/phase2_hog26_2p4m_v14/`):**
- `metrics.jsonl` (`2bc31869baf3f0a7`, `599` unique monotonic rows `u1..u599`)
- `bc_init_2p4m_v14.pt` (`b93ac38b554054de`, `u0`)
- `checkpoint_step_002594461.tar.gz` → `u275` (`e3ca9db00efe6aaf`, `2,594,461` steps, resume point)
- `ckpt_u300.pt` (`229c5ab118afdd53`, `u300`, `2,830,419` steps)
- `best_det.pt` (`30ad3dfad7ad82e4`, `u400`, `3,774,662` steps, `detS=0.958, detT=0.917, detD1=1.00, comp=0.972`)
- `ckpt_u450.pt` (`64872e017d1d2f1b`, `u450`, `4,247,214` steps)
- `checkpoint_step_004956147.tar.gz` → `u525` (`bc2c666cdbb2b53a`, `4,956,147` steps, `detS=0.792, detT=0.958, detD1=1.00, comp=0.941`)
- `checkpoint_step_005654293.tar.gz` → `u599` (`cd58f035a52248e9`, `5,654,293` steps, final checkpoint)
**Comparison Baselines:** [`phase2_hog26_2p4m_v14`](kaggle_v14_audit_report.md) (`u275_ema` `1490.8 det` Elo, `24/28` micro, `33.3%` `det` vs `Everlight v15` on `seed_base=19_000`), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A Backbone A `DilatedResNetGRU` (`2,512,356` total parameters = `2,469,891` trainable + `42,465` `card_stats` buffer, `141` tensors, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2× Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span & Stability:**
- **Resumed Phase (`u276 → u599`):** `324` updates · `3,059,832` env steps · `36,092.4 s` (`10.03 h`) · **`84.78` effective decisions/s** (row range `77.0–124.9/s`, mean `91.4/s`) · `8,110` episodes (`5,749W / 2,360L / 1D / 0T / 0F` = `70.89%` training WR, **`0` faults**, `0` truncations).
- **Cumulative Run (`u1 → u599`):** `599` updates · `5,654,293` env steps · `58,827.9 s` (`16.34 h`) · **`96.0` effective decisions/s** · `14,840` episodes (`10,757W / 4,082L / 1D / 0T / 0F` = `72.49%` training WR, **`0` faults**, `0` truncations).

---

## Executive Summary

**Infrastructure & Stability Verdict:** Both P0 `Everlight` fixes shipped in `v14b` (`30e7a53`) — pre-JVM `FirstLightBatchedPolicyOpponent` startup and building `model_subcell_offset` emission — held cleanly across **100% of Phase 2 (`u300` at `everlight=0.10` and `u450` at `everlight=0.25`)** with **zero hangs, zero OOMs, zero truncations, and zero faults** across `8,110` resumed episodes (`14,840` cumulative). `ema_decay=0.990` + bias-corrected warmup closed `raw ↔ ema` trunk divergence from **`10.43–10.50%` (`u275`) down to `1.06–1.23%` (`u599`)**, and `mirror_kl_tile_weight=0.35 / peak=0.15` finally broke the **`mir_tv_tile < 0.10` barrier (`0.0891 raw / 0.0909 ema`)** while preserving sharp spatial priors (`H_tile = 1.81–1.87`, `conv_std = 2.38`).

**Policy & Phase-2 Learning Verdict — `v14b` Hit All-Time High Gauntlet Elo (`1568.2 raw / 1465.4 sto`), Swept `SearchTeacher(d=1)` `36-0` (`100%`), Cut `Everlight` `p_win` Brier to `0.241–0.274`, and Won `29.2%` vs `Everlight` in Hog Mirror, BUT Stalled at `8–12%` Training WR vs `Everlight` Because 5 RL Bugs Blocked Phase-2 Adaptation:**
1. **Gauntlet & Calibration Breakthrough (`1568.2 det` Elo, `36-0` vs `d=1`, Tight 3-Mode Parity):**
   - **`v14b_u599_raw det`** reached an **all-time high deterministic Elo of `1568.2`** (`95.8%` Random, **`91.7%` Scripted**, **`91.7%` SearchTeacher d=0**, **`100.0%` SearchTeacher d=1**, `0.00%` `@10` freeze, **`p_win` Brier `0.0947 / 0.1025`**).
   - **`v14b_u599_ema`** achieved the tightest 3-mode Elo parity in project history (**`1442.3 det / 1465.4 sto / 1453.6 mir`**), sweeping **`SearchTeacher(d=1)` `36-0` (`100.0%` in `det`, `sto`, AND `mir`)**, clearing `79.2–87.5%` Scripted and `79.2–87.5%` `d=0`, maintaining `0.00%` `@10` freeze, and balancing live `ScriptedBot` card usage (`Hog=30, EQ=21, Log=15` in `det`; `23 / 27 / 25` in `sto`).
   - Against **`Everlight v15`** (`24` games, `seed_base=19_000`), `u599_ema` scored **`20.8%` (`5-19`, `cd=-1.29`)** across 24 meta decks and **`29.2%` (`7-17`, `cd=-0.71`)** in 24 Hog 2.6 EQ mirrors, while cutting `p_win` Brier on `Everlight` from `0.3570` (`u275_ema`) to **`0.2741` (`det`) / `0.2409` (`sto`)** (`pw_mean` calibrated from `0.647 → 0.523 det / 0.406 sto`).
2. **Why Phase 2 Stalled vs `Everlight v15` (`wr100_everlight` Flatlined at `8–12%`, `u275_ema` `33.3%` → `u400` `12.5%` → `u599` `20.8%`, Micro-Tests `24/28 → 20–22/28`):**
   - **P0-1 Broken `self_snapshot` OOD Decks (`25–30%` of Phase 2 Wasted):** `sim/crforge_env.py:504-524` + `training/ppo_learner.py:2315-2331` never swap the opponent deck to `HOG_26_EQ` when an env draws `self_snapshot`, forcing Hog 2.6 EQ specialist snapshots to pilot unseen meta decks (`X-Bow`, `Log Bait`, `LavaLoon`, `Golem`) where they won only **`17.8%` (`182/1,025`)** overall and **`9.6–10.5%`** on `u525–u575` snapshots (`82–90%` learner farming WR).
   - **P0-2 Per-Microbatch Advantage Normalization (`512` Frames) Corrupted `Everlight` Credit Assignment:** `_masked_norm(..., tier_ids=mb_opp_tier)` inside `_ppo_microbatch_backward` (`training/ppo_learner.py:1983, 2016-2039`) operates on `16`-sequence microbatches containing only `~1.6–4.0` `Everlight` sequences (`66–84%` all-loss microbatches!), re-centering losing Everlight trajectories to `mean=0, std=1` and positively reinforcing half of losing plays. Compounded by `v_full` observing `opp_tier=3` (`features/encoder.py:58-69`), which drove `EV = 0.950–0.976` while tripling `v_obs_loss` (`0.0321 → 0.1029`).
   - **P0-3 Cosine LR Collapse (`3e-5`) + Unreleased `bc_init` Imitation Brakes Froze `u450–u599`:** Cosine LR decayed to `6.97e-5` right as `everlight 0.25` started (`u450`) and hit `3.00e-5` at `u599`, while `frozen_bc_kl=0.025` (still pinned to `u0` `bc_init`), `bc_kl=0.010` (with `head_slot` pinned `0.00%` to `bc_init`!), and `bc_aux=0.025` (all epochs) overpowered PPO: `approx_kl` collapsed `30×` (`0.00303 → 0.00010`), `kl_tile` collapsed `40×` (`0.02501 → 0.00063`), `clip_frac` fell to `0.000`, `450e → 599e` policy head drift was only `0.9–2.6%`, and `frozen_bc_kl` actually **shrank back toward `bc_init` (`0.824` at `u350` → `0.696` at `u599`)**.
   - **P0-4 Context-Dependent Spell Starvation & `MightyMiner` Dominance Under Pressure:** Against `Everlight`, `u599_ema` played **`MM=133` vs `EQ=18, BarbLog=14`** in 24 meta games (**`MM=156` vs `EQ=9, BarbLog=6`** in 24 Hog mirrors!), whereas `u275_ema` cast `EQ=33, BarbLog=28, Hog=83` and won **`33.3% (8-16)`**. The same `MM` dominance (`P=0.90–0.98` over `BarbLog`/`Cannon`) caused regressions on `evo_cannon_barrage_defense` and `barb_barrel_vs_musketeer` (`24/28 → 20–22/28`), while raw `slot_logits` drifted to `-25..-30`.
   - **P0-5 `-16.6 pp` Stochastic Collapse vs `Everlight` (`20.8% det` → `4.2% sto`) & `best_det` Winner's Curse:** In the exact stochastic training regime (`everlight_sample=True` + stochastic learner), `u599_ema` scored only `4.2% (1-23)` vs `20.8% det`; meanwhile `best_det.pt` locked at `u400` on noisy single-seed `DET_EVAL` (`seed=20_400`, `comp=0.972`) despite scoring only `1373.0` Elo, `20/28` micro, and `12.5%` vs `Everlight`.
3. **Continue vs. Start Fresh Verdict:** **DO NOT start from `upd 0` (`bc_init`) and DO NOT naively `--resume` `u599 → u600` at `lr=3e-5`. Instead, patch the 5 RL bugs and launch a clean Phase-2B Continuation (`phase2b_hog26_2p4m_v15`, `u1 → u400`, 1 Kaggle session ~9.5h) warm-started (`init_checkpoint`) from `v14b_u599_ema` with Anchor Handoff (`frozen_bc` = `v14_u275_ema` at `0.015 → 0.005`), fresh cosine LR `1.2e-4 → 3.5e-5`, global rollout-level per-tier advantage normalization, true `HOG_26_EQ` mirror `self_snapshot` pool seeded with `[u275_ema, u599_ema]`, and fixed-seed `Everlight`-aware `best_det` gating.**

### `v14 → v14b` Exit-Gate Scorecard

| Exit Gate (`v14` Phase 2A) | Target | `v14_u275_ema` (`det / sto / mir`) | `v14b_u400_best` (`mir` / `20/28` mic) | `v14b_u525_ema` (`det`) | `v14b_u599_raw` (`det`) | `v14b_u599_ema` (`det / sto / mir`) | Status (`u599`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `100.0 / 95.8 / 100.0%` | `95.8% mir` | `100.0%` | `95.8%` | **`95.8% / 100.0% / 95.8%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `79.2 / 62.5 / 70.8%` | `66.7% mir` | `70.8%` | **`91.7%`** | **`79.2% / 87.5% / 79.2%`** | **PASS** (`+25 pp sto` vs `u275`) |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `91.7 / 87.5 / 83.3%` | `83.3% mir` | `87.5%` | **`91.7%`** | **`83.3% / 79.2% / 87.5%`** | **PASS** |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | `91.7 / 100.0 / 91.7%` | `100.0% mir` | `91.7%` | **`100.0%`** | **`100.0% / 100.0% / 100.0%`** | **PASS (`36-0` sweep!)** |
| **Anchored Gauntlet Elo** | climb | `1490.8 / 1364.2 / 1400.8` | `1373.0 mir` | `1453.6` | **`1568.2`** | **`1442.3 / 1465.4 / 1453.6`** | **PASS** (all-time `raw` & parity) |
| **vs `Everlight v15` Meta (24g, `s=19k`)** | `>= 45–50%` | **`33.3%`** (`8-16`, `cd=-0.75`) | `12.5% det` (`3-21`) | `16.7%` (`4-20`) | — | `20.8% det` (`5-19`) / `16.7% mir` / `4.2% sto` | **FAIL** (P2 RL stall) |
| **vs `Everlight v15` Hog Mirror (24g)** | `>= 45–50%` | — | — | — | — | **`29.2% det`** (`7-17`, `cd=-0.71`) | **PROGRESS** (`< 50%` target) |
| **Det-vs-Sto Gap (`Scripted` / `EL`)** | `< 5.0 pp` | `+16.7 pp` S / `+4.2 pp` T0 | — | — | — | `-8.3 pp` S / **`+16.6 pp` EL** | **MIXED** (`EL sto 4.2%`) |
| **High-Elixir Freeze (`@10` elix)** | `< 1.0%` | `0.00–0.01%` | `0.00%` | `0.00%` | `0.00%` | **`0.00%`** (all modes) | **PASS** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | **`24/28 / 23/28 / 24/28`** | `20/28 / 20/28 / 21/28` | `22/28 / 20/28 / 22/28` | `20/28 / 22/28 / 20/28` | `22/28 / 22/28 / 20/28` | **REGRESSED** (`-2` vs `u275`) |
| **Card Balance (`Hog >=25`, `EQ >=15`, `Log >=10` / 300 vs Scripted)** | balanced | `30 / 32 / 17` (`det`) | `28 / 27 / 12` (`sto: 23/20/20`) | `33 / 18 / 15` | `30 / 19 / 15` | **`30 / 21 / 15`** (`sto: 23/27/25`) | **PASS** vs Scripted (`EQ/Log` drop vs EL) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.10` / `<= 2.4` | `0.1137 / 1.54` | `0.0934 / 2.01` | `0.0926 / 2.01` | **`0.0891 / 1.81`** | **`0.0909 / 1.87`** | **PASS** (`< 0.10` achieved!) |
| **`p_win` Brier (`Scripted` / `d0` / `EL`)** | `< 0.18` | `— / — / 0.357` | `0.141 / 0.103 / 0.361` | `0.148 / 0.111 / 0.276` | **`0.095 / 0.102`** | `0.101 / 0.117 / 0.274` (`sto EL 0.241`) | **PARTIAL** (Gnt `<0.16`, EL `0.24–0.27`) |

*(Note: `v14_u275_ema` micro-test `sto` and 400-step probe numbers in this report were re-evaluated with the same fixed `seed=2025` / driver-trajectory script as `u300..u599` for exact apples-to-apples comparison across checkpoints, and `Everlight v15` 24-game evaluations used `seed_base=19_000` across all 24 decks in `META_OPPONENT_DECKS`.)*

---

## 1. Operational Timeline, Wall-Clock Budget & `CANCEL_ACKNOWLEDGED` Forensics

| Timestamp (`UTC` / `elapsed_s`) | Source | Event / Telemetry |
| :---: | :--- | :--- |
| `2026-12-13 11:32:41 UTC` (`0 s`) | Kaggle / Launcher | Kernel `izyghk/notebookf4964cd2cc` started with commit `30e7a53` (`ROYALE_RESUME=1`), pulled `latest.pt` (`upd 275`, `2,594,461` steps) + `metrics.jsonl` + `bc_aux_chunks_v14.pt` from HF Hub, and pre-started `FirstLightBatchedPolicyOpponent` **before** JPype/NCCL init. |
| `u276 → u300` (`0 → 2,063.4 s`) | Ranks 0 & 1 | Resumed smoothly at `lr=1.82e-4`, `109.8 eff dec/s`, `0` faults. Crossed `u300` (`2,830,419` steps) cleanly (`ckpt_u300.pt` saved & synced), entering Phase 2A (`everlight: 0.10, search_d1: 0.15, self_snapshot: 0.30`). |
| `u301 → u450` (`2,063.4 → 18,943.6 s`) | Ranks 0 & 1 | `everlight` (`0.10`) + `search_d1` (`0.15`) lowered `eff_sps` from `109.8/s` to `82.3–83.4/s` (`~112 s/upd` incl. evals) with zero hangs. `DET_EVAL` at `u400` locked `best_det.pt` (`comp=0.972`), and `u450` (`4,247,214` steps) saved `ckpt_u450.pt` and ramped `everlight: 0.10 → 0.25`. |
| `u451 → u599` (`18,943.6 → 36,092.4 s`) | Ranks 0 & 1 | Phase 2B (`everlight: 0.25`) ran cleanly at `80.8–81.1 eff dec/s` (`~115 s/upd`) with `0` faults, `0` truncations, and `1` draw across `3,766` episodes. |
| `2026-12-13 21:36:01–03 UTC` (`36,092.4 s`) | `checkpoint_sync` | At the end of `upd 599` (`5,654,293` steps, `elapsed_s = 36,092.4 s = 601.54 min >= max_wall_minutes=600.0`), Rank 0 saved `latest.pt`, uploaded `checkpoint_step_005654293.tar.gz` (`110,173,926 B`), updated `manifest.json`, and uploaded complete `599`-row `metrics.jsonl` (`720,884 B`) to HF Hub. |
| Post-`21:36:03 UTC` | Kaggle Worker | Because `u599` took `10.03 h`, `max_wall_minutes=600.0` would trigger right at the `u600` check (`ppo_learner.py:2333`), skipping `u600` (`ckpt_u600.pt` was never written). Kaggle recorded `KernelWorkerStatus.CANCEL_ACKNOWLEDGED` with empty `/kaggle/working/` output (likely wall/teardown timeout or manual stop during post-`u599` teardown/sync), confirming that **HF atomic sync before exit saved 100% of the run's state**. |

- **Operational Takeaways:**
  1. Pre-JVM `FirstLightBatchedPolicyOpponent` + `model_subcell_offset` completely solved both `v14` P0 crashes.
  2. At `everlight=0.25 + search_d1=0.15`, `eff_sps` stabilizes at **`~81 dec/s`** (`~320` updates per `10 h` Kaggle session). Lowering `max_wall_minutes` from `600.0 → 570.0` (`9.5 h`) gives extra margin for `torchrun`/JPype cleanup so Kaggle finalizes outputs cleanly.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 `v14 → v14b` Config Diff (`30e7a53`) & Measured Impact

| Component | `v14` (`u1 → u275`) | `v14b` (`u276 → u599`) | Measured Impact in `v14b` |
| :--- | :---: | :---: | :--- |
| **`Everlight` Subprocess & Offset** | Lazy `fork()` mid-rollout; missing `model_subcell_offset` | **Pre-JVM `posix_spawn` + `model_subcell_offset`** | **0 hangs, 0 crashes, 0 faults** across `8,110` Phase-2 episodes |
| **EMA Shadow Decay** | `ema_decay: 0.995` (no warmup, `10.5%` trunk lag) | **`ema_decay: 0.990` + warmup `(1+t)/(10+t)`** | Closed `raw ↔ ema` trunk lag from **`10.5% → 1.06–1.23%`** |
| **Mirror Symmetry MSE** | `tile_weight=0.30, peak_weight=0.10` (`mir_tv=0.1137`) | **`tile_weight=0.35, peak_weight=0.15`** | Broke `< 0.10` target (**`0.0891 raw / 0.0909 ema`**), kept `H_tile=1.81–1.87` |
| **Phase-2 `Everlight` Ramp** | Step `0.0 → 0.15` at `u300` | **Staged `0.10` at `u300`, `0.25` at `u450`** | Smooth throughput (`83 → 81/s`), but `everlight` WR plateaued (`8–12%`) |
| **`p_win` Calibration** | BCE `eps=0.0` (`Brier=0.357` vs `EL`) | **`p_win_label_smoothing: 0.05`** | Cut `EL` Brier (`0.357 → 0.241 sto / 0.274 det`); Gauntlet `0.095–0.156` |
| **Session Budget** | `630.0` min (`600` upd total) | **`600.0` min**, milestones `[300, 450, 600]` | Synced `u599` cleanly to HF at `601.5 min` (`u600` skipped) |

### 2.2 Full 11-Stage Training Telemetry (`metrics.jsonl`, `599` Updates) & KL/Chaining Decomposition

| Stage (Updates) | `ΔSteps` | Duration | Eff `sps` | Ep (`W%`) | `WR100` | `R / S / T0 / D1 / EL / SF` | `pPl` | `hT / hSm / hTl` | `bc / fbc` | `mir` | `aux` | `EV` | `vf / vo` | `pwB` | `lr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Stab (`1–50`)** | `462.4k` | `3,454s` | `133.9` | `1179 (65.9%)` | `0.665` | `.99/.51/.75/—/—/—` | `.189` | `.047/.59/1.45` | `.30/.30` | `.059` | `.363` | `.876` | `.013/.045` | `.098` | `2.99e-4` |
| **2. Pre-Curr (`51–100`)** | `462.3k` | `3,750s` | `123.3` | `1225 (70.9%)` | `0.711` | `.97/.61/.79/—/—/—` | `.189` | `.078/.64/1.68` | `.47/.47` | `.041` | `.472` | `.893` | `.011/.050` | `.092` | `2.89e-4` |
| **3. Curr Entry (`101–150`)** | `461.7k` | `4,495s` | `102.7` | `1230 (77.1%)` | `0.767` | `.97/.61/.79/—/—/.85` | `.189` | `.094/.64/1.79` | `.53/.57` | `.035` | `.474` | `.891` | `.010/.040` | `.079` | `2.72e-4` |
| **4. Self-Play (`151–200`)** | `462.3k` | `4,326s` | `106.9` | `1219 (75.6%)` | `0.756` | `.98/.61/.80/—/—/.80` | `.180` | `.105/.66/1.83` | `.59/.62` | `.034` | `.473` | `.895` | `.010/.043` | `.076` | `2.47e-4` |
| **5. Mid-Anneal (`201–250`)** | `462.3k` | `4,448s` | `103.9` | `1248 (79.0%)` | `0.789` | `.99/.64/.81/—/—/.85` | `.175` | `.111/.66/1.97` | `.61/.69` | `.033` | `.506` | `.885` | `.010/.037` | `.073` | `2.17e-4` |
| **6. Late P1 (`251–275`)** | `226.9k` | `2,263s` | `100.2` | `629 (80.6%)` | **`0.805`** | `1.0/.68/.78/—/—/.89` | `.166` | `.099/.69/2.00` | `.66/.71` | `.031` | `.517` | `.879` | `.010/.034` | `.070` | `1.91e-4` |
| **7. Resume (`276–300`)** | `226.5k` | `2,063s` | `109.8` | `600 (77.7%)` | `0.743` | `.96/.61/.74/—/—/.83` | `.170` | `.103/.66/2.00` | `.67/.74` | `.045` | `.568` | `.874` | `.010/.036` | `.106` | `1.74e-4` |
| **8. P2A EL10 E (`301–375`)** | `698.8k` | `8,383s` | `83.4` | `1878 (74.4%)` | `0.746` | `1.0/.68/.80/.95/.11/.81` | `.173` | `.110/.69/2.03` | `.68/.78` | `.038` | `.593` | `.868` | `.012/.032` | `.080` | `1.39e-4` |
| **9. P2A EL10 L (`376–450`)** | `699.1k` | `8,498s` | `82.3` | `1866 (75.9%)` | `0.759` | `.96/.66/.82/.94/.10/.85` | `.171` | `.110/.67/2.02` | `.65/.75` | `.031` | `.519` | `.895` | `.010/.043` | `.077` | `9.04e-5` |
| **10. P2B EL25 E (`451–525`)** | `699.4k` | `8,628s` | `81.1` | `1891 (66.2%)` | `0.664` | `.97/.62/.86/.94/.09/.85` | `.170` | `.102/.69/1.90` | `.60/.71` | `.027` | `.514` | **`0.952`** | `.008/.082` | `.078` | `5.34e-5` |
| **11. P2B EL25 L (`526–599`)** | `688.7k` | `8,521s` | `80.8` | `1875 (64.9%)` | `0.650` | `.96/.67/.86/.95/.10/.83` | `.176` | `.102/.69/1.81` | `.59/.71` | `.029` | `.496` | **`0.950`** | `.009/.087` | `.075` | **`3.34e-5`** |

#### Key 25-Update Milestones (`u275 → u599`) & KL/Chaining Collapse Diagnostics

| Update | `env_steps` | `WR100` | `WR_S / T0 / D1 / EL / SF` | `DET_EVAL` (`S / T0 / D1` · `mic` · `comp`) | `bc_kl` (`coef`) | `fbc_kl` | `aux` (`coef`) | `EV` | `vf / vo` | `kl_t / kl_s / kl_tl` (`clip / clip_tl`) | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`275`** | `2,594,461` | `0.810` | `.72 / .79 / — / — / .87` | `0.67 / 0.92 / 0.92 · 0.86 · 0.885` | `.685 (.018)` | `.752` | `.597 (.031)` | `.886` | `.0094 / .0345` | `.0005 / — / —` (`clip .006`) | `1.83e-4` |
| **`300`** | `2,830,419` | `0.790` | `.65 / .83 / — / — / .89` | `0.75 / 0.79 / 0.92 · 0.82 · 0.876` | `.647 (.016)` | `.712` | `.592 (.030)` | `.894` | `.0102 / .0347` | `.0007 / — / —` (`clip .009`) | `1.65e-4` |
| **`325`** | `3,066,346` | `0.750` | `.69 / .80 / .92 / .09 / .83` | `0.67 / 0.96 / 0.92 · 0.75 · 0.872` | `.639 (.015)` | `.739` | `.549 (.029)` | `.846` | `.0145 / .0423` | `.0004 / — / —` (`clip .005`) | `1.48e-4` |
| **`350`** | `3,302,431` | `0.750` | `.69 / .80 / .98 /` **`.15`** `/ .76` | `0.83 / 1.00 / 1.00 · 0.75 · 0.953` | `.710 (.013)` | **`.824`** | `.608 (.028)` | `.896` | `.0108 / .0210` | `.0008 / — / —` (`clip .010`) | `1.30e-4` |
| **`375`** | `3,538,652` | `0.700` | `.64 / .77 / .94 / .11 / .77` | `0.88 / 0.88 / 0.92 · 0.79 · 0.920` | `.706 (.012)` | `.788` | `.463 (.026)` | `.932` | `.0091 / .0328` | `.0005 / — / —` (`clip .005`) | `1.14e-4` |
| **`400` (`best`)** | `3,774,662` | `0.700` | `.65 / .83 / .93 / .08 / .86` | **`0.96 / 0.92 / 1.00`** `· 0.75 ·` **`0.972`** | `.683 (.010)` | `.788` | `.622 (.025)` | `.899` | `.0114 / .0454` | `.0004 / — / —` (`clip .005`) | `9.77e-5` |
| **`425`** | `4,010,793` | **`0.820`** | `.69 / .87 / .95 / .10 / .82` | `0.67 / 0.92 / 1.00 · 0.79 · 0.897` | `.628 (.010)` | `.722` | `.418 (.025)` | `.911` | `.0086 / .0595` | `.0002 / — / —` (`clip .002`) | `8.30e-5` |
| **`450`** | `4,247,214` | `0.730` | `.62 / .83 / .93 / .11 / .88` | `0.83 / 0.83 / 1.00 · 0.71 · 0.913` | `.595 (.010)` | `.704` | `.494 (.025)` | `.901` | `.0122 / .0540` | `.0003 / — / —` (`clip .003`) | `6.97e-5` |
| **`475`** | `4,483,771` | `0.530` | `.60 / .87 / .90 / .13 / .84` | `0.79 / 0.88 / 1.00 · 0.79 · 0.924` | `.663 (.010)` | `.773` | `.596 (.025)` | `.964` | `.0064 / .0799` | `.0002 / — / —` (`clip .002`) | `5.80e-5` |
| **`500`** | `4,719,991` | `0.720` | `.61 / .86 / .99 / .06 / .78` | `0.71 / 0.92 / 0.92 · 0.79 · 0.882` | `.614 (.010)` | `.723` | `.557 (.025)` | `.944` | `.0100 / .0988` | `.0003 / — / —` (`clip .003`) | `4.81e-5` |
| **`525`** | `4,956,147` | `0.650` | `.69 / .89 / .96 / .11 / .88` | `0.79 / 0.96 / 1.00 · 0.79 · 0.941` | `.554 (.010)` | `.677` | `.522 (.025)` | `.959` | `.0094 /` **`.1029`** | `.0001 / — / —` (`clip .001`) | `4.03e-5` |
| **`550`** | `5,191,891` | `0.670` | `.62 / .83 / .91 / .10 / .79` | `0.75 / 1.00 / 1.00 · 0.79 · 0.937` | `.621 (.010)` | `.728` | `.408 (.025)` | `.957` | `.0076 / .0801` | `.0001 / — / —` (`clip .000`) | `3.46e-5` |
| **`575`** | `5,427,706` | `0.690` | `.68 / .88 / .97 / .06 / .89` | `0.75 / 0.92 / 0.92 · 0.75 · 0.887` | `.573 (.010)` | `.688` | `.442 (.025)` | **`0.976`** | `.0050 / .0911` | `.0000 / — / —` (`clip .000`) | `3.12e-5` |
| **`599`** | `5,654,293` | `0.670` | `.66 / .85 / .97 / .10 / .76` | `0.75 / 0.92 / 0.92 · 0.75 · 0.887` | `.580 (.010)` | `.696` | `.412 (.025)` | `.946` | `.0092 / .0777` | `.0001 / — / —` (`clip .000`) | `3.00e-5` |

- **Span-averaged KL / Chaining / Reward shifts:**
  - `u1–100`: `kl=(.00303, .00870, .02501)`, `clip_tl=0.0734`, `chain=5.9%` (`1,316/22,262`), `rew=+0.00107`, `pwL=0.3070`.
  - `u201–275`: `kl=(.00105, .00456, .01323)`, `clip_tl=0.0909`, `chain=5.0%` (`863/17,116`), `rew=+0.00180`, `pwL=0.2373`.
  - `u301–375` (`EL 10%`): `kl=(.00080, .00268, .00745)`, `clip_tl=0.0691`, `chain=6.1%` (`1,047/17,225`), `rew=+0.00145`, `pwL=0.3223`.
  - `u451–525` (`EL 25%`): `kl=(.00021, .00062, .00141)`, `clip_tl=0.0148`, `chain=7.1%` (`1,275/17,952`), `rew=+0.00093`, `pwL=0.3153`.
  - `u526–599` (`EL 25% Late`): `kl=(.00010, .00030, .00063)`, `clip_tl=0.0061`, **`chain=7.8%`** (`1,280/16,385`), `rew=+0.00085`, `pwL=0.3075`.

### 2.3 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Benchmark

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `seed_base=10_000`, `0` faults, `0` draws):

| Checkpoint (Mode) | `Random` (24g, `cd`) | `Scripted` (24g, `cd`) | `Search d=0` (24g, `cd`) | `Search d=1` (12g, `cd`) | `@10` Elix % | `p_win` Mean (`S / T0 / D1`) | `p_win` Brier (`S / T0`) | Anchored Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v14_u275_ema` (`det`)** *(ref)* | `100.0% (+2.42)` | `79.2% (+0.88)` | **`91.7% (+1.12)`** | `91.7% (+1.33)` | `0.00–0.01%` | `.733 / .830 / .878` | — | `1490.8` |
| **`v14b_u400_ema` (`mir`)** | `95.8% (+2.21)` | `66.7% (+0.67)` | `83.3% (+1.12)` | **`100.0% (+2.08)`** | `0.00%` | `.761 / .759 / .888` | `0.141 / 0.103` | `1373.0` |
| **`v14b_u525_ema` (`det`)** | `100.0% (+2.46)` | `70.8% (+0.83)` | `87.5% (+1.38)` | `91.7% (+1.83)` | `0.00%` | `.742 / .766 / .810` | `0.148 / 0.111` | `1453.6` |
| **`v14b_u599_ema` (`det`)** | `95.8% (+2.50)` | `79.2% (+1.04)` | `83.3% (+1.00)` | **`100.0% (+1.83)`** | `0.00%` | `.744 / .724 / .843` | `0.101 / 0.117` | `1442.3` |
| **`v14b_u599_ema` (`sto`)** | `100.0% (+1.96)` | `87.5% (+1.17)` | `79.2% (+0.79)` | **`100.0% (+1.50)`** | `0.00%` | `.749 / .719 / .817` | `0.117 / 0.156` | **`1465.4`** |
| **`v14b_u599_ema` (`mir`)** | `95.8% (+2.50)` | `79.2% (+0.83)` | `87.5% (+1.46)` | **`100.0% (+1.75)`** | `0.00%` | `.720 / .763 / .828` | `0.151 / 0.099` | `1453.6` |
| **`v14b_u599_raw` (`det`)** | `95.8% (+2.46)` | **`91.7% (+1.33)`** | **`91.7% (+1.38)`** | **`100.0% (+1.75)`** | `0.00%` | `.762 / .772 / .815` | **`0.095 / 0.102`** | **`1568.2`** |

*(Wait-only `u400_ema det` and `sto` on an unseeded MPS pass earlier in the audit also scored `R=100% / S=66.7% / T0=79.2% / D1=100%` [`Elo=1373.0`, `Brier=0.203/0.125`] and `R=100% / S=66.7% / T0=79.2% / D1=75.0%` [`Elo=1382.0`, `Brier=0.165/0.146`], confirming `u400_ema` genuinely underperformed `u525_ema` and `u599_ema` despite holding `best_det.pt`.)*

### 2.4 24-Game `Everlight v15` Progression, Stochastic Parity & Hog Mirror Forensics

Evaluated with `FirstLightBatchedPolicyOpponent` (`seed_base=19_000`, `24` games each; note CPU vs MPS numerical parity of `FirstLightBatchedPolicyOpponent` was verified bit-identical on `seed=19000`: `non_wait=4, first_8=[(21, 747), (37, 832), (42, 832), (49, 1305)]`, `0` snapped / `0` rejected):

| Matchup (`24` Games Each) | WR (`W-L-D`) | Crown Diff | Avg Len / Elix | `c/g` (Own / Opp) | `ab/g` (Own / Opp) | Own Cards (`Hog, FC, Can, Sk, ES, EQ, Log, MM`) | `p_win` (`Brier`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`u275_ema det` vs `EL det`** *(pre-P2)* | **`33.3%`** (`8-16-0`) | **`-0.75`** | `170.4s / 3.15` | `31.6 / 19.5` | `5.4 / 0.4` | `Hog 83, FC 103, Can 101, Sk 146, ES 144,` **`EQ 33, Log 28, MM 120`** | `0.647 (0.3570)` |
| **`u400_ema det` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.50` | `166.6s / 3.09` | `30.3 / 21.3` | `5.0 / 0.2` | `Hog 75, FC 106, Can 108, Sk 139, ES 135, EQ 23, Log 13, MM 128` | `0.565 (0.3611)` |
| **`u525_ema det` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.38` | `163.9s / 3.09` | `29.9 / 21.1` | `4.7 / 0.1` | `Hog 70, FC 111, Can 112, Sk 138, ES 135,` **`EQ 13, Log 7, MM 131`** | `0.471 (0.2760)` |
| **`u599_ema det` vs `EL det`** | `20.8%` (`5-19-0`) | `-1.29` | `170.1s / 3.08` | `31.1 / 21.8` | `5.7 / 0.2` | `Hog 76, FC 121, Can 107, Sk 140, ES 137,` **`EQ 18, Log 14, MM 133`** | `0.523 (0.2741)` |
| **`u599_ema mir` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.29` | `173.0s / 3.05` | `31.6 / 22.3` | `5.0 / 0.3` | `Hog 78, FC 123, Can 114, Sk 142, ES 140,` **`EQ 13, Log 14, MM 134`** | `0.481 (0.2801)` |
| **`u599_ema sto` vs `EL sto`** *(train)* | **`4.2%`** (`1-23-0`) | `-1.67` | `170.3s / 2.95` | `31.9 / 24.8` | `6.2 / 0.2` | `Hog 66, FC 114, Can 108, Sk 144, ES 141, EQ 32, Log 39, MM 122` | `0.406 (0.2409)` |
| **`u599_ema det` vs `EL det` (`Hog 2.6 EQ`)** | **`29.2%`** (`7-17-0`) | **`-0.71`** | `185.8s / 3.06` | `34.9 / 30.8` | `5.1 / 0.7` | `Hog 95, FC 131, Can 122, Sk 160, ES 158,` **`EQ 9, Log 6, MM 156`** | `0.505 (0.2480)` |

- **Per-Deck Pattern vs `Everlight v15` (`24` Meta Decks):**
  - `u599_ema det` beat `royal_hogs_eq`, `xbow_30`, `giant_double_prince`, `lumberloon_freeze`, and `miner_wb_magic_archer` (`1-0`, `+1` cd each); `u599_ema mir` beat `lavaloon (+2)`, `golem_beatdown (+1)`, `miner_poison (+2)`, and `xbow_30 (+1)`.
  - Every `v14b` checkpoint went **`0-1` across all 24-game meta sweeps** against heavy beatdown/punish/swarm-bait decks (`goblin_giant_sparky`, `pekka_bridge_spam`, `royal_giant`, `mortar_bait`, `mk_ram_rider`, `3m_pump_bait`, `recruits_fireball_bait`, `egolem_battle_healer`, `giant_graveyard`, `drill_cycle`, `hog_26_musk`).
  - Notice `opp_c_per_g` climbed from `19.5` (`u275_ema`) → `21.8` (`u599_ema det`) → **`24.8` (`u599_ema sto` vs `EL sto`)**: `Everlight`'s stochastic rollout plays faster, higher-tempo pressure (`mean_elix` drops to `2.95`), exposing a **`-16.6 pp`** gap between `det` (`20.8%`) and `sto` (`4.2%`).

### 2.5 28 Deterministic Tactical Micro-Tests & Failing-Drill Logit Forensics

| Category (Drills) | `u275_ema` (`det / sto / mir`) | `u300_ema` (`det / sto / mir`) | `u400_best` (`det / sto / mir`) | `u450_ema` (`det / sto / mir`) | `u525_ema` (`det / sto / mir`) | `u599_raw` (`det / sto / mir`) | `u599_ema` (`det / sto / mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4 / 4 / 4` | `4 / 4 / 4` | `3 / 3 / 4` | `3 / 3 / 3` | `4 / 3 / 4` | `4 / 4 / 4` | **`4 / 4 / 4`** |
| `B_barb_barrel` (4) | **`3 / 3 / 3`** | `3 / 3 / 3` | `3 / 2 / 3` | `2 / 3 / 3` | `3 / 3 / 3` | `2 / 3 / 2` | `2 / 3 / 2` |
| `C_skeletons_micro` (4) | **`4 / 4 / 4`** | `4 / 4 / 4` | `3 / 4 / 3` | `4 / 4 / 3` | `4 / 4 / 4` | `3 / 4 / 3` | `4 / 4 / 3` |
| `D_evo_king_discipline` (3) | **`3 / 3 / 3`** | `2 / 2 / 2` | `2 / 3 / 2` | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 2 / 2` |
| `E_espirit_reset` (3) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | **`3 / 3 / 3`** |
| `F_hog_eq_offense` (4) | **`3 / 2 / 3`** | `3 / 2 / 3` | `2 / 2 / 2` | `3 / 3 / 2` | `2 / 2 / 2` | `2 / 2 / 2` | `3 / 1 / 2` |
| `G_mighty_miner_post2025` (4) | **`3 / 3 / 3`** | `2 / 3 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 4 / 3` |
| `H_dual_ability_economy` (2) | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` |
| **Total (28)** | **`24 / 23 / 24`** | `22 / 22 / 23` | `20 / 20 / 21` | `21 / 22 / 20` | `22 / 20 / 22` | `20 / 22 / 20` | `22 / 22 / 20` |

- **Failing-Drill Logit Forensics (`u400_best`, `u450_ema`, `u599_ema`):**
  - `evo_cannon_barrage_defense` (**new regression after `u275`**): At `t=0 (elix=4.61)`, all three checkpoints chose **`MightyMiner` (`P=0.935 / 0.931 / 0.899`, logit `-15.8 / -16.1 / -18.0`)** over **`Cannon` (`P=0.046 / 0.043 / 0.080`, logit `-18.8 / -19.1 / -20.4`)**, losing the evolved Cannon defense.
  - `barb_barrel_vs_musketeer` (**new regression at `u450`, `u599_raw`, `u599_ema`**): At `t=0 (elix=8.74)`, `u599_ema` chose **`MightyMiner` (`P=0.927`, logit `-23.53`)** over `BarbLog` (`P=0.023`, logit `-27.22`), then `Firecracker` (`P=0.899`) at `t=6`, then `Skeletons` (`P=0.978`) at `t=11`.
  - `barb_barrel_vs_goblin_barrel` (**persistent failure across `u275..u599`**): At `t=8 (elix=4.05)`, `MightyMiner` (`P=0.985 / 0.983 / 0.978`, logit `-24.38 / -25.75 / -25.03`) completely buried `BarbLog` (`P=0.004 / 0.005 / 0.007`, logit `-29.83 / -31.11 / -30.03`).
  - `eq_spell_finish_low_tower` (**persistent failure**): At `t=0..5`, `Skeletons` (`P=0.52–0.64`) + `ElectroSpirit` (`P=0.98`) outranked `Earthquake` (`P=0.10–0.13` at `t=0`, `0.001` at `t=5`).
  - `cannon_pull_hog_center` (`u400`/`u450` regression, recovered at `u525`/`u599` `det`): `u400`/`u450` burned `ElectroSpirit` + `MightyMiner` (`t=0, t=3`) before `Cannon` (`t=8`).
  - **Raw `slot_logits` Drift:** Notice uncentered slot logits across legal hands drifted monotonically negative from `-7..-9` (`u275`) down to **`-18..-31`** (`u400..u599`), while `slot_logit_l2_coef=0.005` only penalizes *centered* logits (`slot_logits - mean`).

### 2.6 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24` Games Each, `192` Games, `0` Faults)

Evaluated with `VectorBattle(12, 4)` (`max_ticks=6000`, balanced seats; note Hog 2.6 EQ mirrors frequently reach `6000` ticks when defensive spacing locks both lanes):

| Matchup | Mode | WR (`W-L-D`) | Crown Diff | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`u599_ema` vs `u275_ema`** | `det` / `sto` | **`50.0%` (`12-5-7`)** / `41.7%` (`10-9-5`) | **`+0.38` / `+0.00`** | `u599_ema` decisively leads `u275_ema` in decided `det` mirrors (`12-5`, `+0.38` cd) |
| **`u599_ema` vs `u400_ema`** | `det` / `mir` | `45.8%` (`11-10-3`) / **`58.3%` (`14-10-0`)** | **`+0.08` / `+0.12`** | `u599_ema` beats `best_det (u400)` in both `det` (`11-10`) and `mir` (`14-10`) |
| **`u400_ema` vs `u275_ema`** | `det` | **`54.2%` (`13-9-2`)** | `+0.17` | `u400` improved mirror play over `u275` (`13-9-2`) |
| **`u599_ema` vs `u525_ema`** | `det` | `37.5%` (`9-11-4`) | `-0.17` | `u525_ema` slightly edged `u599_ema` in mirror (`11-9-4`) |
| **`u599_ema` vs `u450_ema`** | `det` | `29.2%` (`7-14-3`) | `-0.33` | **`u450_ema` (`14-7-3`) was the strongest pure Hog mirror checkpoint** |
| **`u599_ema` vs `u599_raw`** | `det` | **`50.0%` (`12-9-3`)** | `+0.12` | `u599_ema` edged `u599_raw` (`12-9`) in mirror while `u599_raw` crushed Gauntlet (`1568.2`) |

---

## 3. Stage-by-Stage Learning Narrative (`Stage 0 → Stage 11`) & Fixed-Probe Forensics

### 3.1 Fixed 400-Step Probe & Live 300-Play Rollout Forensics (Driver: `u599_ema`)

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent, tile_H`) on Shared 400-Step Probe

| Card (`Hog 2.6 EQ`) | `bc_init` (`u0`) | `u275_ema` | `u300_ema` | `u400_ema` | `u450_ema` | `u525_ema` | `u599_ema` | Trend (`u275 → u599`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HogRider`** | `0.870 (+3.0, 0.4)` | `0.773 (+2.0, 0.6)` | `0.773 (+2.1, 0.6)` | `0.618 (+1.6, 0.7)` | `0.625 (+1.7, 0.8)` | `0.616 (+1.7, 0.7)` | **`0.549 (+1.5, 0.7)`** | Over-eager `0.87→0.55` selective bridge timing |
| **`Skeletons`** | `0.639 (+1.7, 1.3)` | `0.604 (+1.1, 1.8)` | `0.556 (+0.9, 2.0)` | `0.573 (+0.9, 1.8)` | `0.585 (+1.0, 2.0)` | `0.561 (+0.8, 2.0)` | `0.564 (+0.8, 1.8)` | Stable `1`-elix cycle anchor |
| **`ElectroSpirit`** | `0.437 (+0.6, 1.1)` | `0.420 (+0.3, 1.4)` | `0.394 (+0.2, 1.8)` | `0.448 (+0.4, 1.9)` | `0.468 (+0.5, 2.1)` | `0.442 (+0.3, 1.9)` | `0.460 (+0.4, 1.8)` | Mildly up (`+0.04`); crisp `3/3` micro |
| **`MightyMiner`** | `0.108 (-0.6, 0.6)` | `0.284 (+0.5, 0.8)` | `0.355 (+0.8, 1.3)` | `0.393 (+1.0, 1.9)` | `0.358 (+0.8, 2.2)` | `0.343 (+0.7, 2.2)` | **`0.401 (+1.0, 1.9)`** | **Largest climb (`0.108 → 0.401`)**, crowds spells |
| **`Earthquake`** | `0.558 (+1.1, 0.6)` | `0.456 (+0.4, 1.0)` | `0.421 (+0.3, 1.3)` | `0.403 (+0.2, 1.8)` | `0.408 (+0.2, 1.8)` | `0.405 (+0.1, 1.8)` | **`0.378 (+0.0, 1.7)`** | Gradual drift down (`+0.4 → +0.0` centered logit) |
| **`Firecracker`** | `0.274 (+0.1, 1.0)` | `0.305 (+0.1, 1.3)` | `0.313 (+0.1, 1.5)` | `0.310 (+0.0, 1.8)` | `0.319 (+0.1, 1.8)` | `0.319 (+0.1, 1.7)` | `0.346 (+0.2, 1.6)` | Slowly strengthens (`0.274 → 0.346`) |
| **`Cannon`** | `0.198 (-0.4, 0.6)` | `0.216 (-0.2, 0.7)` | `0.227 (-0.1, 1.0)` | `0.223 (-0.1, 1.7)` | `0.201 (-0.2, 1.7)` | `0.207 (-0.2, 1.5)` | `0.191 (-0.3, 1.3)` | Stable reactive building (`-0.2..-0.3`) |
| **`BarbLog`** | `0.050 (-1.5, 1.0)` | `0.089 (-1.0, 1.6)` | `0.108 (-0.9, 1.7)` | `0.116 (-0.9, 2.1)` | `0.118 (-0.8, 2.3)` | `0.135 (-0.7, 2.0)` | **`0.139 (-0.7, 1.8)`** | Improved `3×` on probe (`0.050 → 0.139`) |

#### Shared Probe (`P(PLAY)`, Spatial Decomposition, Mirror TV) & Live 300-Play `ScriptedBot` Rollouts

| Checkpoint | `[0,3) / [3,5) / [5,7) / [7,9)` | `thr Y / N` | `ab0` | `conv / prior / tot std` | `top1 / H_tl` | `mir_tv (T / S / Tl)` | Live `det` (`Hog/EQ/Log/Can/MM/FC/Sk/ES`) | `Left%` | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`v14_bc_init`** | `.058 / .223 / .400 / .189` | `.351 / .104` | `.112` | `3.90 / 3.34 / 4.29` | `.655 / 1.12` | `(.0084, .0131, .2065)` | `32 / 35 / 15 / 44 / 32 / 31 / 55 / 56` | `51.7%` | `29 / 100.0% / 17.4 / 20.7%` |
| **`v14_u275_ema`** | `.054 / .201 / .210 / .119` | `.333 / .070` | `.173` | `2.77 / 2.75 / 3.20` | `.562 / 1.54` | `(.0065, .0076, .1137)` | `30 / 32 / 17 / 36 / 44 / 35 / 54 / 52` | `39.7%` | `52 / 100.0% / 17.3 / 7.7%` |
| **`v14b_u300_ema`** | `.062 / .194 / .151 / .145` | `.347 / .061` | `.129` | `2.46 / 2.62 / 2.95` | `.541 / 1.71` | `(.0036, .0077,` **`.0968`**`)` | `26 / 19 / 9 / 44 / 51 / 40 / 55 / 56` | `60.3%` | `65 / 100.0% / 18.9 / 7.7%` |
| **`v14b_u400_ema`** | `.061 / .189 / .153 / .197` | `.341 / .063` | `.127` | `2.19 / 2.48 / 2.68` | `.481 / 2.01` | `(.0050, .0085,` **`.0934`**`)` | `28 / 27 / 12 / 38 / 48 / 39 / 55 / 53` | `45.7%` | `75 / 100.0% / 18.2 / 10.7%` |
| **`v14b_u450_ema`** | `.060 / .188 / .152 / .202` | `.337 / .063` | `.143` | `2.11 / 2.50 / 2.64` | `.461 / 2.11` | `(.0050, .0105,` **`.0916`**`)` | `27 / 17 / 10 / 43 / 51 / 42 / 54 / 56` | `55.7%` | `67 / 100.0% / 19.7 / 6.0%` |
| **`v14b_u525_ema`** | `.062 / .194 / .175 / .208` | `.347 / .068` | `.136` | `2.29 / 2.57 / 2.81` | `.476 / 2.01` | `(.0047, .0084,` **`.0926`**`)` | `33 / 18 / 15 / 36 / 49 / 42 / 51 / 56` | `54.0%` | `57 / 100.0% / 19.2 / 12.3%` |
| **`v14b_u599_raw`** | `.057 / .230 / .184 / .223` | `.336 / .091` | `.126` | `2.38 / 2.59 / 2.85` | `.524 / 1.81` | `(.0055, .0089,` **`.0891`**`)` | `30 / 19 / 15 / 32 / 53 / 45 / 53 / 53` | `55.7%` | `60 / 100.0% / 18.9 / 6.7%` |
| **`v14b_u599_ema`** | `.059 / .218 / .192 / .267` | `.342 / .087` | `.137` | `2.38 / 2.62 / 2.86` | `.504 / 1.87` | `(.0057, .0097,` **`.0909`**`)` | `30 / 21 / 15 / 32 / 48 / 43 / 53 / 58` | `59.3%` | `66 / 100.0% / 18.8 / 9.1%` |

*(Live 300-play `sto`: `u400_ema` = `23 Hog / 20 EQ / 20 Log / 42 Can / 48 MM / 38 FC / 52 Sk / 57 ES`, `Left=47.7%`; `u599_ema` = `23 Hog / 27 EQ / 25 Log / 30 Can / 46 MM / 40 FC / 54 Sk / 55 ES`, `Left=62.0%`.)*

### 3.2 What the Model Learned & Did in Each Stage (`Stage 0 → Stage 11`)

1. **Stages 0–6 — Crisp `2.47M` Warm-Start & Phase-1 Mastery (`u0 → u275`, `0 → 2.59M` steps):** As audited in [`kaggle_v14_audit_report.md`](kaggle_v14_audit_report.md), stratified `bc_aux` (`40%` spell / `20%` win-con+bldg) + all-epoch cadence kept spells healthy (`30 Hog / 32 EQ / 17 Log`, `24/28` micro-tests, `1490.8 det` Elo, and `33.3%` `8-16` vs `Everlight v15` on `seed_base=19_000`), though `ema_decay=0.995` lagged `10.5%` behind raw weights and `mir_tv_tile` stayed `0.1137`.
2. **Stage 7 — Resume & EMA/Mirror Transition (`u276 → u300`, `2.59M → 2.83M` steps):** Resuming `latest.pt` under `v14b` immediately applied `ema_decay=0.990` and `mirror_kl_tile_weight=0.35 / peak=0.15`. Within 25 updates, `ema` caught up toward the aggressive raw policy (`MightyMiner` jumped `44 → 51/300`, `EQ` dipped `32 → 19`, `BarbLog` `17 → 9`), micro-tests slipped `24/28 → 22/28`, and **`mir_tv_tile` broke `< 0.10` (`0.1137 → 0.0968`)** for the first time in the `2.51M` series. `p_win_loss` jumped `0.237 → 0.385` strictly due to switching `p_win_label_smoothing` from `0.0 → 0.05`.
3. **Stage 8 — Phase-2A Early `Everlight 10% + d1 15%` (`u301 → u375`, `2.83M → 3.54M` steps):** Entering Phase 2A (`u300`) introduced `search_d1` (where the model dominated immediately: **`WR_D1 = 95.4%`**, `1.00` at `u301`) and `everlight` (`10%`, where **`WR_EL` peaked at `15.0%` at `u347`**, stage mean `11.2%`). Against `Everlight`'s faster punishes, the policy learned quicker intra-window chaining (`chain_rate` rose **`4.3% → 6.1%`**) and pushed furthest from `bc_init` (`fbc_kl` peaked at **`0.824` at `u350`**, `det_eval = 0.83 / 1.00 / 1.00`, `comp=0.953`).
4. **Stage 9 — Phase-2A Late & Noisy `best_det` Lock (`u376 → u450`, `3.54M → 4.25M` steps):** Cosine LR halved (`1.14e-4 → 6.97e-5`) and `approx_kl` halved (`0.00080 → 0.00040`). At `u400`, `DET_EVAL` hit a lucky high (`0.96 S / 0.92 T0 / 1.00 D1`, `comp=0.972`) on `seed=20_400`, locking `best_det.pt`, yet held-out benchmarks show **`u400_ema` scored only `1373.0 mir` Elo, `20/28` micro, and `12.5%` (`3-21`) vs `Everlight`** (`conv_std` softened to `2.11–2.19`, `H_tile=2.01–2.11`). Meanwhile `u450` sharpened `mir_tv_tile` to `0.0916` and achieved peak `AB0` lane-switch discipline (`own_w=6.0%, mean_y=19.7`), becoming the strongest pure Hog 2.6 EQ mirror model (`14-7-3` vs `u599_ema`).
5. **Stage 10 — Phase-2B Early `Everlight 25%` Shock (`u451 → u525`, `4.25M → 4.96M` steps):** Ramping `everlight` to `25%` dropped `WR100` from `0.759 → 0.664` (`0.530` at `u475`; `WR_EL` fell to `8.8%` mean, `3.0%` min at `u488`). Because `v_full` sees `opp_tier=3` (`Everlight`), **`EV` surged to `0.952–0.964` (`vf=0.0064–0.0081`) while Fog-of-War `v_obs_loss` spiked `2.4×` (`0.0427 → 0.1029` at `u525`)**. Crucially, `p_win` calibrated sharply (`Everlight` Brier `0.361 → 0.276`), `P(PLAY)` at `[7,9)` elixir rose (`0.119 → 0.208`), `chain%` climbed to `7.1%`, and `u525_ema` jumped back to `1453.6` Elo (`22/28` micro).
6. **Stage 11 — Phase-2B Late Freeze (`u526 → u599`, `4.96M → 5.65M` steps):** With `lr` decaying from `4.0e-5 → 3.00e-5`, PPO updates nearly stopped (`approx_kl = 0.00010`, `kl_tile = 0.00063`, `clip_frac = 0.000`). Under constant `frozen_bc_kl=0.025` + `bc_aux=0.025`, the policy **contracted back toward `bc_init`** (`fbc_kl` fell `0.824 → 0.696`), re-sharpening `conv_std` (`2.11 → 2.38`, `H_tile: 2.11 → 1.81–1.87`), driving `u599_raw` to **`1568.2` Elo**, `u599_ema` to **`1442–1465` Elo + `36-0` vs `d=1` + `0.0909 mir_tv_tile`**, and `Everlight` `det` back up to **`20.8%` (`29.2%` Hog mirror)** — yet `wr100_everlight` stayed pinned at `9.5%` because gradient step size was too small and Phase-2 RL signals were distorted by the bugs below.

---

## 4. Detailed RL & Policy Diagnosis + Weight Drift & Snapshot Pool Forensics

### Diagnosis 1 (P0) — `self_snapshot` Forced Hog 2.6 EQ Snapshots to Play Unseen Meta Decks (`25–30%` of Phase 2 Wasted)
In [`training/ppo_learner.py:1750-1763`](../training/ppo_learner.py#L1750-L1763) and [`sim/crforge_env.py:504-524`](../sim/crforge_env.py#L504-L524), `_reset_env()` calls `reset_from_pool(..., opp_decks=META_OPPONENT_DECKS, mirror_prob=0.0)`, assigning every env a random deck from the 25 `META_OPPONENT_DECKS`. Then, whenever an episode resets and `_record_opp_outcome()` (`ppo_learner.py:2315-2331`) switches that env's opponent kind to `"self_snapshot"`, **it never overrides the opponent's deck to `HOG_26_EQ`!** Because `crforge` autoreset replays the initial deck assignment (`sim/crforge_env.py`), **100% of `self_snapshot` training games forced a Hog 2.6 EQ specialist snapshot to play `X-Bow`, `Log Bait`, `LavaLoon`, `Golem`, etc.!**
- **Empirical Proof (`snapshot_pool` at `u599`):** Across all `12` cached snapshots (`sid=12..23`, `1,025` games), snapshots won only **`182 / 1,025 = 17.8%`** (`82.2%` learner WR; `sid=21` won **`5/52 = 9.6%`**, `sid=23` won **`2/19 = 10.5%`**), versus `50%` expected in a true Hog mirror. That turned `25–30%` of Phase 2 into low-skill OOD farming instead of genuine Hog 2.6 EQ self-play.

### Diagnosis 2 (P0) — Per-Microbatch Per-Tier Advantage Normalization Corrupted `Everlight` Credit Assignment
In [`training/ppo_learner.py:1983, 2016-2039`](../training/ppo_learner.py#L1983), `_masked_clipped_pg(..., tier_ids=mb_opp_tier)` normalizes `advantages` **inside each `512`-frame microbatch** (`~16` sequences per microbatch, `min_tier_samples=8` steps in `ppo_learner.py:434-462`).
- At `everlight = 0.10–0.25`, a `16`-sequence microbatch contains on average only **`1.6–4.0` `Everlight` sequences**, and **`66–84%` of `Everlight` episodes are losses (`0.0` WR)**. Whenever a microbatch happens to hold `1–4` losing `Everlight` fragments, `_masked_norm` shifts their negative advantages to **`mean = 0.0, std = 1.0`**, turning half of bad plays in losing games into **positive policy-gradient reinforcement**!
- Meanwhile, `v_full` receives `opp_tier=3` (`features/encoder.py:58-69`), letting `v_full` memorize "`everlight` = negative return" (`EV = 0.950–0.976, vf=0.005–0.008`) while `v_obs` (which cannot see `opp_tier`) suffers a **`2.4×` spike in error (`vo_loss: 0.032 → 0.103`)**.

### Diagnosis 3 (P0) — Cosine LR Decay (`3e-5`) + Unreleased `bc_init` Imitation Brakes Froze Phase 2 (`u450–u599`)
Three simultaneous brakes starved PPO precisely when `everlight` scaled to `25%`:
1. **Cosine LR hit `6.97e-5` at `u450` and `3.00e-5` at `u599`** (`ppo_learner.py:2389-2401`), cutting `approx_kl` `30×` (`0.00303 → 0.00010`), `kl_tile` `40×` (`0.02501 → 0.00063`), and `clip_frac` to **`0.000`**.
2. **`frozen_bc_kl=0.025` stayed anchored to `u0` `bc_init`** (`77.5%` SearchTeacher WR, `0%` vs `Everlight`) and **`anchor_refresh_pin_slot=True`** (`ppo_learner.py:1537-1568`) kept `anchor_model`'s `head_slot` **0.00% identical to `bc_init`** (`anc275→599` `head_slot` drift = **`0.00%`**!).
3. **Permanent `bc_aux_coef_end=0.025` across all `3` epochs** out-pulled `3e-5` PPO gradients: `450e → 599e` trunk/head drift shrank to `0.90–3.36%` and `frozen_bc_kl` actually **decreased from `0.824` (`u350`) back down to `0.696` (`u599`)**.

### Diagnosis 4 (P0) — Context-Dependent Spell Starvation & `MightyMiner` Dominance Under `Everlight` Pressure
While `bc_aux` preserved balanced card counts against `ScriptedBot` (`30 Hog / 21 EQ / 15 Log`), **`Everlight` pressure exposed a severe `MightyMiner` over-priority**:
- Against `Everlight` (`24` games), `u599_ema det` cast **`133` `MightyMiner` vs only `18` `Earthquake` and `14` `BarbLog`** (and **`156` `MM` vs `9` `EQ` and `6` `BarbLog`** in 24 Hog mirrors!), whereas `u275_ema` cast `33` `EQ` / `28` `BarbLog` and won **`33.3% (8-16)`**.
- Why? `u599_ema`'s centered `MightyMiner` probe preference climbed from `0.108` (`u0`) → `0.284` (`u275`) → **`0.401 (+1.0)` (`u599`)**, while `Earthquake` slipped `0.558 → 0.378 (+0.0)` and `BarbLog` remained negative (`0.139, -0.7`). In micro-test drills, `MightyMiner` (`P=0.90–0.98`) hijacked `evo_cannon_barrage_defense`, `barb_barrel_vs_musketeer`, and `barb_barrel_vs_goblin_barrel`. Additionally, `slot_logits` lacked a zero-mean constraint (`slot_logit_l2` only penalizes centered variance), letting raw logits drift to `-25..-30`.

### Diagnosis 5 (P1) — `-16.6 pp` Stochastic Collapse vs `Everlight` (`20.8% det` → `4.2% sto`) & `best_det` Winner's Curse
- **Stochastic Gap Under `Everlight` (`4.2% sto` vs `20.8% det`):** `u599_ema` had `H_tile = 1.87` (`top1_p = 0.504`) and `h_slot_multi = 0.666` nats. When sampling stochastically against an aggressive `24.8 c/g` `Everlight` (`sample=True`), suboptimal tile/slot samples (`EQ=32, Log=39` mistimed casts) dropped WR to **`1-23 (4.2%)`**.
- **Noisy `best_det.pt` Selection (`u400`):** `run_fast_det_eval` (`eval/gauntlet.py:968-993`) uses `seed = 20_000 + update_step` (`ppo_learner.py:3477`), does not evaluate `Everlight`, and weights `detS/detT` `60%` over just `24` noisy games. Thus `u400` locked `best_det.pt` (`comp=0.972`) on a lucky seed draw despite trailing `u525` and `u599` on held-out Elo (`1373` vs `1454–1568`), micro-tests (`20/28` vs `22/28`), and `Everlight` (`12.5%` vs `16.7–20.8%`).

### Module Parameter Drift & EMA Lag (`bc_init → u275e → u400e → u599e/r`)

| Module Group | Params | `bc→275e` | `bc→400e` | `bc→599e` | `275e→400e` | `400e→599e` | `450e→599e` | `r↔e @ 275` | `r↔e @ 400` | `r↔e @ 599` | `anc275→599` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `card_encoder` | `66,920` | `0.71%` | `1.30%` | `1.37%` | `0.71%` | `0.30%` | `0.19%` | `0.66%` | `0.16%` | `0.07%` | `0.32%` |
| `encoders` | `146,716` | `7.35%` | `14.09%` | `14.91%` | `8.44%` | `3.52%` | `2.40%` | `7.12%` | `1.97%` | `0.84%` | `3.48%` |
| `hand_slot_enc` | `7,168` | `4.44%` | `8.80%` | `9.32%` | `5.96%` | `2.70%` | `1.76%` | `4.99%` | `1.54%` | `0.84%` | `2.21%` |
| `spatial_stem` | `93,120` | `8.78%` | `17.16%` | `18.06%` | `10.70%` | `4.97%` | `3.36%` | `9.24%` | `3.05%` | `1.33%` | `4.25%` |
| `res_blocks` | `1,221,120` | `10.73%` | `20.48%` | `21.60%` | `12.17%` | `4.92%` | `3.26%` | `10.43%` | `3.01%` | `1.23%` | `5.04%` |
| `pool_proj` | `3,104` | `12.26%` | `23.31%` | `24.78%` | `14.10%` | `5.72%` | `3.64%` | `11.26%` | `3.50%` | `1.46%` | `5.77%` |
| `gru` | `689,664` | `10.85%` | `20.80%` | `22.12%` | `12.19%` | `4.76%` | `3.13%` | `10.50%` | `2.80%` | `1.06%` | `5.15%` |
| `head_type` | `260` | `17.44%` | `27.34%` | `27.67%` | `11.64%` | `3.49%` | `2.63%` | `13.74%` | `1.69%` | `1.11%` | `6.53%` |
| `head_slot` | `12,417` | `11.43%` | `19.54%` | `20.44%` | `9.75%` | `3.64%` | `2.64%` | `8.89%` | `1.93%` | `0.72%` | **`0.00%`** |
| `head_tile_conv` | `18,945` | `7.66%` | `14.52%` | `15.17%` | `8.50%` | `3.29%` | `2.24%` | `7.53%` | `1.91%` | `0.78%` | `3.57%` |
| `head_tile_prior` | `2,364` | `4.19%` | `7.60%` | `7.75%` | `4.22%` | `1.36%` | `0.90%` | `3.69%` | `0.85%` | `0.30%` | `1.84%` |
| `action_head` *(shared)* | `64,032` | `8.33%` | `15.52%` | `16.31%` | `8.70%` | `3.35%` | `2.25%` | `7.68%` | `1.87%` | `0.79%` | `2.95%` |
| `critic_v_full` | `49,409` | `13.19%` | `24.92%` | `28.01%` | `13.54%` | `7.11%` | `4.72%` | `11.44%` | `3.26%` | `1.26%` | `6.25%` |
| `critic_v_obs` | `50,049` | `10.45%` | `19.16%` | `21.24%` | `9.97%` | `5.43%` | `4.11%` | `8.84%` | `2.11%` | `1.21%` | `4.76%` |
| `critic_p_win` | `21,185` | `10.11%` | `18.46%` | `20.11%` | `9.79%` | `4.30%` | `2.72%` | `8.49%` | `2.19%` | `0.72%` | `4.55%` |
| `critic_head` *(shared)* | `63,570` | `8.70%` | `15.96%` | `18.35%` | `8.57%` | `6.00%` | `3.73%` | `7.08%` | `2.62%` | `0.85%` | `3.99%` |

*(Key insight: `ema_decay=0.990` reduced `r↔e` trunk lag `8.5×` from `10.5%` → `1.06–1.23%`, while `450e→599e` policy heads moved only `0.9–2.6%` vs `4.7%` on `critic_v_full` — proof that Stage 10–11 critics updated aggressively on `Everlight` losses while policy updates froze.)*

---

## 5. Actionable RL, Policy & Infrastructure Improvement Plan (`v15` / Phase 2B)

### Priority 0 (Mandatory Before Next Kaggle Training Round)

1. **Fix `self_snapshot` Opponent Deck Assignment ([`training/ppo_learner.py`](../training/ppo_learner.py) + [`sim/crforge_env.py`](../sim/crforge_env.py)):**
   - Ensure whenever an environment transitions to `"self_snapshot"`, its opponent deck/slots/towers are explicitly reset to **`HOG_26_EQ`** (true mirror self-play), and when transitioning back to `"scripted"` / `"search_d0"` / `"search_d1"` / `"everlight"`, its opponent deck is re-sampled from `META_OPPONENT_DECKS` (fixing `sim/crforge_env.py` per-episode opponent deck persistence).
   - Seed the new Phase-2B `snapshot_pool` with **`[v14_u275_ema, v14b_u450_ema, v14b_u599_ema]`** so self-play immediately spars against strong, diverse Hog 2.6 EQ styles.
2. **Move Per-Tier Advantage Normalization to Global Rollout Level ([`training/ppo_learner.py:434-462, 1983`](../training/ppo_learner.py#L434-L462)):**
   - Compute DDP-synced per-tier advantage mean/std across the **entire `9,216`-frame rollout (`4,608`/rank)** inside `compute_gae_and_pack` / pre-epoch setup before splitting into `512`-frame microbatches, rather than inside `_ppo_microbatch_backward`.
   - For sparse or strongly losing tiers (`everlight` with `< 32` positive/decided frames in a rollout), fall back to global advantage centering or pure `(A - mean_all) / std_all` so losing `Everlight` games keep negative mean advantage instead of reinforcing `50%` of losing moves.
3. **Execute Phase-2B Anchor Handoff & Fresh LR Restart (`configs/phase2b_hog26_2p4m.yaml`):**
   - Warm-start (`init_checkpoint`) from **`v14b_u599_ema`**, reset `update_step = 0` (`total_updates: 400`), and set a fresh cosine LR schedule **`1.2e-4 → 3.5e-5`** (avoiding `u0` `3e-4` shock while restoring `~4×` higher adaptation capacity than `u599`'s `3e-5`).
   - **Anchor Handoff:** Set `frozen_bc` anchor to **`v14_u275_ema`** (instead of `u0` `bc_init` — `u275_ema` holds `24/28` micro-tests, `33.3%` `Everlight` WR, and `33/28` `EQ/Log` discipline) with **`frozen_bc_kl_coef: 0.015 → 0.005`** (`bc_kl_coef: 0.020 → 0.005`), **`anchor_refresh_pin_slot: false`**, and **`bc_aux_coef: 0.025 → 0.010`**.
4. **Fix `DET_EVAL` / `best_det.pt` Selection ([`eval/gauntlet.py:968-993`](../eval/gauntlet.py#L968-L993) + [`training/ppo_learner.py:3477`](../training/ppo_learner.py#L3477)):**
   - Pin `run_fast_det_eval` to a fixed seed (`20_000`) to remove update-to-update seed noise, include a `12`-game `Everlight v15` bracket (`0.35` weight in `wr_score`), and require `det_micro_pass_rate >= 22/28` for `best_det.pt` promotion.

### Priority 1 (Policy, Exploration & Curriculum Modifications for `>= 45–50%` vs `Everlight`)

5. **Cure `MightyMiner` Dominance, Recover `24/28 → 26/28` Micro-Tests, & Bound `slot_logits`:**
   - Add a tiny uncentered `mean(slot_logits)^2` term (`1e-4`) alongside `slot_logit_l2_coef=0.005` to stop `slot_logits` from drifting to `-25..-30`.
   - Keep `v14_u275_ema` as `frozen_bc` + add targeted `bc_aux` replay chunks generated from `SearchTeacher(d=1)` / `Everlight`-winning trajectories covering `BarbLog`-vs-`GoblinBarrel`/`Musketeer`, `EvoCannon` defense, and `Earthquake` tower finishes.
6. **Close `-16.6 pp` Stochastic Gap & Smooth Phase-2B Opponent Curriculum:**
   - Set **`everlight_sample: false`** (deterministic `Everlight v15`, matching evaluation and keeping opponent card tempo realistic) or `0.5/0.5` det/sto, and lower `ent_tile_weight: 0.0015 → 0.0008` (`ent_coef: 0.005 → 0.001`) so `H_tile` tightens back from `1.87 → 1.45–1.60` (reducing stochastic misplacements against `Everlight`).
   - Phase-2B curriculum (`400` updates): `random: 0.05`, `scripted: 0.10`, `search_d0: 0.15`, `search_d1: 0.15`, **`everlight: 0.30`**, **`self_snapshot (true HOG_26_EQ mirror): 0.25`** (`u200 → u400`: `everlight 0.35`, `self_snapshot 0.25`, `search_d1 0.15`).
7. **Operational Wall-Clock Safety:** Set `max_wall_minutes: 570.0` (`9.5 h`) so Kaggle finishes `~300–320` Phase-2B updates, exits cleanly before `10 h`, and persists both HF artifacts and `/kaggle/working/` logs.

### Summary `v14 → v14b → Proposed v15 (Phase 2B)` Diff Table

| Parameter / Mechanism | `v14` (`u1–275`) | `v14b` (`u276–599`) | Proposed `v15` (Phase 2B `u1–400` from `u599_ema`) | Target Effect |
| :--- | :---: | :---: | :---: | :--- |
| **`self_snapshot` Opponent Deck** | Random OOD meta deck (`17.8%` snap WR) | Random OOD meta deck (`9.6–21%` snap WR) | **True `HOG_26_EQ` mirror + per-ep meta reset**; seed `[u275, u450, u599]` | Restores real Hog mirror self-play (`~50%` parity) |
| **Advantage Norm Scope** | Per-512-frame microbatch | Per-512-frame microbatch (`~1.6–4` EL seqs) | **Global DDP-synced rollout norm (`9,216` frames)** + loss-tier guard | Fixes corrupted negative-game `Everlight` PG |
| **Init / Anchor / `frozen_bc`** | `bc_init` (`u0`), `fbc=0.025`, `pin_slot=True` | `bc_init` (`u0`), `fbc=0.025`, `pin_slot=True` | **`init=u599_ema`, `frozen_bc=u275_ema` (`0.015→0.005`), `pin_slot=False`** | Releases `bc_init` ceiling while restoring `24/28` micro |
| **LR / `bc_aux` / Entropy** | Cosine `3e-4 → 3e-5` (`600u`), `aux .045→.025` | Decayed to `3.0e-5`, `aux=0.025` (`kl=0.0001`) | **Cosine `1.2e-4 → 3.5e-5` (`400u`), `aux .025→.010`, `ent_tl=0.0008`** | Restores `kl ~0.001–0.002` & tightens `H_tile ~1.5` |
| **`Everlight` & `DET_EVAL` Gate** | `0%` (`u1–275`) / `best_det` no EL | `0.10→0.25` (`sample=True`), noisy `seed=20k+u` | **`everlight: 0.30→0.35`, `sample=False`, fixed `seed=20k` + 12g EL gate** | Eliminates `-16.6 pp` `sto` gap & locks true best ckpt |
| **`max_wall_minutes`** | `630.0` | `600.0` (`u599` synced, Kaggle `CANCEL_ACK`) | **`570.0`** (`9.5 h`) + clean teardown | Ensures clean Kaggle exit & full log retention |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Patch the 5 RL Bugs + Clean Phase-2B Continuation (`init_checkpoint = v14b_u599_ema`, `frozen_bc = v14_u275_ema`, fresh LR `1.2e-4 → 3.5e-5`, `u1 → u400`) [RECOMMENDED]** | `v14b_u599_ema` (`5.65M` steps, `2.51M` params, `mir_tv=0.0909`, `36-0` vs `d=1`, `29.2%` vs `EL` Hog mirror, `Brier 0.10–0.27`) | **~9.5 h** (`1` Kaggle 2× T4 session) | **Highest-ROI choice:** Preserves `16.34 h` of `2.51M` spatial/symmetry/`d=1`/`p_win` mastery, cleanly discards the OOD `snapshot_pool`, stale Adam moments, and `lr=3e-5` plateau, swaps `bc_init` for `u275_ema` to recover `24/28` micro + spell timing, and fixes `self_snapshot` + global tier norm so `Everlight` WR can climb from `20.8% → >= 45–50%`. |
| **Option B: Start Completely Fresh (`upd 0 → 600` from `bc_init`)** | Fresh `bc_init` (`u0`) | **~17–19 h** (`2` Kaggle sessions) | **Wastes ~16+ h of T4 quota:** Only warranted for an architecture change (e.g., exact `Z_2` equivariant backbone or `HybridEntitySpatialNet` per [`implementation_plan.md`](implementation_plan.md)). `u599` already solved `mir_tv < 0.10`, `d=1` (`100%`), and `p_win` Gauntlet calibration (`Brier 0.10–0.16`). |
| **Option C: Naive `--resume` from `u599` (`u599 → u800`) Without Fixes** | `u599` `latest.pt` as-is | **~7–10 h** | **Guaranteed stagnation:** `lr=3e-5` (`approx_kl=0.0001`, `clip=0.000`), OOD `self_snapshot` pool, microbatch tier-norm bug, and `bc_init` floor will keep `Everlight` WR flat near `10–20%`. |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh: DO NOT restart from `upd 0` and DO NOT naively `--resume` `u599`. Run a patched Phase-2B Continuation (`phase2b_hog26_2p4m_v15`, `u1 → u400`) warm-started from `v14b_u599_ema` with `v14_u275_ema` Anchor Handoff (Option A).**
2. **Ordered Action Plan:**
   1. **Implement the 5 P0/P1 RL Patches (`training/ppo_learner.py`, `sim/crforge_env.py`, `eval/gauntlet.py`, `configs/phase2b_hog26_2p4m.yaml`):**
      - Fix `self_snapshot` opponent deck override to `HOG_26_EQ` + per-episode meta-deck re-sampling on non-mirror resets + initial `[u275_ema, u450_ema, u599_ema]` pool seeding.
      - Move `_masked_norm` per-tier advantage normalization to global DDP-synced rollout level (`9,216` frames) with sparse/all-loss tier fallback.
      - Add `frozen_bc_checkpoint` path (supporting `u275_ema` handoff alongside `init_checkpoint=u599_ema`), uncentered `slot_logits` mean regularization (`1e-4`), and fixed-seed `Everlight`-weighted `DET_EVAL` gating.
   2. **Local Verification (`~5 min`):** Run `pytest tests/ -v`, `ruff check`, and a 2-rank local smoke verifying true `HOG_26_EQ` `self_snapshot` decks, global tier advantage stats, `u599_ema` + `u275_ema` warm-start/anchor loading, and `Everlight` `sample=False` stepping.
   3. **Launch `phase2b_hog26_2p4m_v15` on Kaggle 2× T4 (`u1 → u400`, `max_wall_minutes: 570.0`, `~9.5 h`):** Train against `everlight (0.30 → 0.35)` + true `HOG_26_EQ` `self_snapshot (0.25)` + `search_d1 (0.15)` at fresh cosine `lr: 1.2e-4 → 3.5e-5`.
   4. **Audit `u200` & `u400` Checkpoints:** Target **`>= 40–50%` WR vs `Everlight v15`** (meta & Hog mirror), **`>= 24/28` micro-tests** (`evo_cannon_barrage_defense` + `barb_barrel_vs_musketeer` restored), `mir_tv_tile < 0.10`, `det-vs-sto < 5 pp`, and `Everlight` `p_win` Brier `< 0.18`.
   5. **Advance to Phase 2B Multi-Deck Clean-Room Opponent & Phase 3B (`250 ms` + `ExIt`):** Once `Hog 2.6 EQ` clears `>= 45–50%` vs `Everlight`, execute the Phase 2B GPU-native Clean-Room Multi-Deck Opponent and `decision_ticks=5` (`250 ms`) + `ExIt` polish from [`implementation_plan.md`](implementation_plan.md).
