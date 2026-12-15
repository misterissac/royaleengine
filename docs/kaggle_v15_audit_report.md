# RoyaleEngine Kaggle `phase2b_hog26_2p4m_v15` (`u1 → u293`) Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-15  
**Audited Run:** `phase2b_hog26_2p4m_v15` (git commit `b931ab6`, config [`configs/phase2b_hog26_2p4m.yaml`](../configs/phase2b_hog26_2p4m.yaml), executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json), launched `2026-12-14` (`9.51 h` / `34,235.2 s` learner wall time, `34,479.8 s` total kernel log time), stopped cleanly at `max_wall_minutes: 570.0` right after `upd 293`, ending with **`KernelWorkerStatus.COMPLETE`** and full artifact retention in both `/kaggle/working/` and HF Hub)  
**Verified Artifacts (`runs/phase2b_hog26_2p4m_v15/`):**
- `metrics.jsonl` (`face1534fe5d82c2`, `293` unique monotonic rows `u1..u293`)
- `ckpt_u100.pt` (`966f8dd3835ba221`, `u100`, `946,554` steps, EMA milestone)
- `best_det.pt` (`34ec061b77175138`, `u125`, `1,183,148` steps, `detS=0.79, detT=0.92, detD1=1.00, detEL=0.25, micro=0.82, comp=0.758`)
- `ckpt_u200.pt` (`5c3b500f9122b400`, `u200`, `1,891,323` steps, EMA milestone)
- `latest.pt` (`42521fafd314083c`, `u293`, `2,770,902` steps, final raw + EMA + optimizer + anchor + PFSP pool)
- `bc_aux_chunks_v15.pt` (`50f0d43a9b884746`, `160` chunks = `128` base `v14` + `32` targeted `SearchTeacher(d=1)` chunks)
**Comparison Baselines:** [`phase2_hog26_2p4m_v14b`](kaggle_v14b_audit_report.md) (`v14_u275_ema` `1490.8 det` Elo, `33.3%` vs `Everlight v15`; `v14b_u599_ema` `1442.3 det / 1465.4 sto / 1453.6 mir` Elo, `20.8%` Meta / `29.2%` Hog mirror vs `Everlight v15`), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A/2B Backbone A `DilatedResNetGRU` (`2,512,356` total parameters = `2,469,891` trainable + `42,465` `card_stats` buffer, `141` tensors, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2× Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span & Stability:** `293` updates · `2,770,902` env steps (cumulative `8,425,195` from `u0`) · `34,235.16 s` (`9.51 h`) · **`80.94` effective decisions/s** (`96.4/s` in `u1–25` → `75.5/s` in `u251–293` at `35%` `Everlight`) · `7,306` episodes (`4,177W / 3,128L / 1D / 0T / 0F` = `57.17%` training WR, **`0` faults**, `0` truncations).

---

## Executive Summary

**Infrastructure & `v14b` Fix Verdict:** Four of the five `v14b` fixes shipped in `v15` (`b931ab6`) worked cleanly on first boot with **zero hangs, zero OOMs, zero truncations, and zero faults** across `7,306` episodes: (1) `self_snapshot` deck isolation (`sim/crforge_env.py:424-538, 799-805`) ended OOD meta-deck farming and turned `snapshot_pool` (`sid=2..13`) into balanced Hog 2.6 EQ self-play (**`46.15%` snapshot WR across `1,207` games**); (2) `slot_logit_mean_l2_coef: 1e-4` cured negative raw `slot_logits` drift (**`-13.51` → `+0.12..+0.36`**); (3) `max_wall_minutes: 570.0` delivered a clean `KernelWorkerStatus.COMPLETE` exit with full Kaggle output retention; and (4) `v14_u275_ema` + `v14b_u599_ema` warm-start/anchor handoff + fresh `1.2e-4` cosine LR unlocked substantial Gauntlet & Hog mirror gains. **However**, the new `normalize_rollout_advantages` refactor introduced a severe **PLAY-vs-WAIT advantage-centering bug** that pushed down chosen `slot`/`tile` log-probs on every rollout (`policy_loss` jumped `20×` to `+0.05355`, `max +0.37706`), while `wr100_everlight` doubled at launch (`0.08–0.10 → 0.17–0.19`, peak `0.27`) and then **completely flatlined across all `293` updates**.

**Policy & Phase-2B Learning Verdict — `v15_u293_ema` Shattered Gauntlet Elo (`1650.3 det`), Dominated Every Previous Checkpoint in Hog Mirrors (`54–67%`), Quadrupled Stochastic `Everlight` WR (`4.2% → 16.7%`), and Hit `37.5%` vs `Everlight` in Hog Mirror, YET Stalled at `12.5–25.0%` vs `Everlight` Meta Because of 3 P0 RL Bottlenecks:**
1. **Gauntlet, H2H Mirror, & `Everlight` Mirror Breakthroughs (`1650.3 det` Elo, `36-0` vs `d=1`, `37.5%` vs `EL` Hog Mirror):**
   - **`v15_u293_ema det`** hit an **all-time project-high `1650.3` Elo** (`95.8%` Random, `83.3%` Scripted, **`95.8%` SearchTeacher d=0**, **`100.0%` SearchTeacher d=1**, `0.00%` `@10` freeze, `p_win` Brier `0.137 / 0.124 / 0.087`), beating `v14b_u599_ema det` (`1442.3`) by **`+208.0` Elo** and `v14b_u599_raw det` (`1568.2`) by **`+82.1` Elo**, while sweeping `SearchTeacher(d=1)` **`36-0` (`100.0%`)** across `det`, `sto`, and `mir`.
   - In **24-game Head-to-Head Hog 2.6 EQ Mirrors**, `v15_u293_ema` decisively beat every prior checkpoint: **`54.2%` (`13-6-5, cd=+0.46`) `det` & `62.5%` (`15-4-5, cd=+0.58`) `sto` vs `v14b_u599_ema`**, **`66.7%` (`16-5-3, cd=+0.62`) vs `v14_u275_ema`**, and **`62.5%` (`15-8-1`)** vs both `v15_u125_best` and `v15_u200_ema`.
   - Against **`Everlight v15`** (`24` games, `seed_base=19_000`), `v15_u293_ema` surged to **`37.5% det` (`9-15-0, cd=-0.25`, Brier `0.2114`)** in Hog 2.6 EQ Mirror (`+8.3 pp` over `v14b_u599_ema`'s `29.2%`) and quadrupled stochastic Meta WR from `4.2%` (`v14b`) → **`16.7%` (`4-19-1` vs `EL det`, `4-20-0` vs `EL sto`, Brier `0.233–0.239`)**. Meanwhile **`v15_u125_best`** peaked at **`25.0% det` (`6-17-1, cd=-1.04`)** vs `Everlight` Meta (`23/28` micro-tests).
2. **Why `Everlight` Meta Flatlined at `17–19%` Training / `12.5–25.0%` Eval (and `u293 det` Slipped `20.8% → 12.5%`):**
   - **P0-1 Stage-Uncentered Advantage Normalization Bug (`training/ppo_learner.py:480-555, 2305-2328`):** `normalize_rollout_advantages` standardized `adv` globally across all `valid` frames (~`89–91%` `WAIT` + ~`9–11%` `PLAY`), and `_masked_clipped_pg(..., normalize_adv=False)` fed those uncentered advantages directly into `slot_act_mask` and `tile_act_mask` (PLAY-only masks). Because `E[norm_adv | PLAY] = -0.0532` and `E[norm_adv | SLOT_MULTI] = -0.1073` (measured across 3 controlled rollouts in `adv_diag.json`), `v15` applied a systematic negative policy gradient to *every played card and tile*: `policy_loss` jumped `20×` (`+0.00270 → +0.05355`, `max=+0.37706`), inflating `h_tile` (`1.75 → 2.01–2.08`), `h_slot_multi` (`0.688 → 0.808`), `mir_kl` (`0.0205 → 0.0455`), and `det-vs-sto` Gauntlet Elo gap (`1650.3 det` vs `1525.4 sto`), and causing `u293_ema` to starve `Earthquake`/`BarbLog` (`5`/`4` casts in 24 `EL` Hog mirrors; `14`/`18` in 24 `EL` Meta games). *(Bonus bug: `normalize_rollout_advantages` also hard-casts to `torch.float64`, breaking Apple MPS.)*
   - **P0-2 Backward Imitation Ceiling (`bc_kl` / `frozen_bc_kl` / `SearchTeacher` `bc_aux`) & LR Decay:** `bc_kl` stayed anchored to `v14b_u599_ema` (drifting only `0.55–1.68%` from `u599`), `frozen_bc_kl` pulled back toward `v14_u275_ema` (`0%` `Everlight` exposure), and `bc_aux` (`80%` `SearchTeacher(d=0)` + `20%` `d=1` vs `scripted/d0`) climbed monotonically from `0.453 → 0.765` as RL fought the stale teacher. Simultaneously, cosine LR decayed `1.20e-4 → 4.92e-5`, halving `approx_kl` (`0.00064 → 0.00024`) and `kl_tile` (`0.00575 → 0.00178`).
   - **P0-3 `Everlight` Sparse-Win Exploration Wall & Critic `opp_tier` Absorption:** On `META_OPPONENT_DECKS`, `v15` (`2.51M` params, `SearchTeacher`-bootstrapped, `500 ms` cadence) faces `Everlight v15` (`17.4M` params, pretrained on `252,238` human pro replays / `17.8M` actions) with zero positive imitation/distillation signal from winning anti-meta lines (`83%` of `Everlight` training rollouts end in losses where `v_full` memorizes `opp_tier=3` (`EV=0.935–0.967, vf=0.010` vs `vo=0.069–0.077`) and `normalize_rollout_advantages` falls back to negative global advantages without any `Self-Imitation Learning` / winning-`Everlight` replay buffer).
   - **P1-1 Hard `best_det_min_micro_rate: 0.785` Gate Rejected Both `Everlight` Peaks (`u100` & `u225`):** `u225` achieved **`detS=1.00, detT=0.92, detD1=0.92, detEL=0.42, comp=0.807`** (highest composite in the run), yet scored `micro=21/28 = 0.750 < 0.785` and was silently discarded, leaving `best_det.pt` locked at `u125` (`comp=0.758`).
3. **Continue vs. Start Fresh Verdict:** **DO NOT restart from `upd 0` (`bc_init`), DO NOT naively `--resume` `v15 u293` as-is, and DO NOT switch to a giant fresh-from-scratch run first. Execute a patched `v16` Phase-2B Continuation (`u1 → u400`, ~9.5h on `2× T4`) warm-started from `v15_u293_ema` (or a `0.5/0.5` soup / `u293_ema` init + `u125_best` anchor) that fixes stage-centered advantage normalization (`pg_loss ~ 0`), replaces stale `SearchTeacher` `bc_aux` with Winning-`Everlight` + `u125_best` Self-Imitation / `SearchTeacher(d=1)` replay (`SIL`), releases backward `bc_kl`/`frozen_bc_kl` brakes, softens the `best_det` micro gate, and runs `TPU v5e-8` in parallel for Multi-Deck BC + `ExIt` / architecture scaling (`5M–10M` or `Z_2`-equivariant) if `v16` confirms a `2.51M` ceiling.**

### `v14 → v14b → v15` Exit-Gate Scorecard

| Exit Gate (`v15` Phase 2B) | Target | `v14_u275_ema` (`det`) | `v14b_u599_ema` (`det / sto / mir`) | `v15_u100_ema` (`det`) | `v15_u125_best` (`det / mir`) | `v15_u200_ema` (`det`) | `v15_u293_raw` (`det`) | `v15_u293_ema` (`det / sto / mir`) | Status (`v15 u293`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `100.0%` | `95.8 / 100.0 / 95.8%` | — | `100.0 / 100.0%` | `100.0%` | `100.0%` | **`95.8 / 100.0 / 95.8%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `79.2%` | `79.2 / 87.5 / 79.2%` | — | `70.8 / 79.2%` | **`83.3%`** | **`83.3%`** | **`83.3 / 70.8 / 83.3%`** | **PASS (`+4.1 pp det`)** |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `91.7%` | `83.3 / 79.2 / 87.5%` | — | `91.7 / 91.7%` | `87.5%` | `87.5%` | **`95.8 / 79.2 / 87.5%`** | **PASS (`+12.5 pp det`)** |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | `91.7%` | `100.0 / 100.0 / 100.0%` | — | `91.7 / 75.0%` | **`100.0%`** | **`100.0%`** | **`100.0 / 100.0 / 100.0%`** | **PASS (`36-0` sweep!)** |
| **Anchored Gauntlet Elo** | climb | `1490.8` | `1442.3 / 1465.4 / 1453.6` | — | `1535.7 / 1546.4` | `1620.3` | `1620.3` | **`1650.3 / 1525.4 / 1580.9`** | **PASS (`+208` Elo `det`!)** |
| **vs `Everlight v15` Meta (24g, `s=19k`)** | `>= 45–50%` | **`33.3%`** | `20.8 / 4.2* / 16.7%` | `4.2%` (`1-23`) | **`25.0%`** (`6-17-1`) | `12.5%` (`3-21`) | `8.3%` (`2-22`) | `12.5 det / 16.7 sto / 8.3 mir` | **FAIL** (`sto` `4×` up; `det` stalled) |
| **vs `Everlight v15` Hog Mirror (24g)** | `>= 45–50%` | — | `29.2%` (`7-17-0`, `-0.71`) | — | `29.2%` (`7-17-0`) | — | — | **`37.5% det`** (`9-15-0`, **`-0.25`**) | **PROGRESS (`+8.3 pp`, `<50%`)** |
| **Det-vs-Sto Gap (`Scripted` / `EL`)** | `< 5.0 pp` | `+16.7 pp` S | `-8.3 pp` S / `+16.6 pp` EL | — | — | — | — | `+12.5 pp` S / **`-4.2 pp` EL** | **MIXED** (`H_tile=1.95` noisy `sto`) |
| **High-Elixir Freeze (`@10` elix)** | `< 1.0%` | `0.00–0.01%` | `0.00%` | — | `0.00%` | `0.00%` | `0.00%` | **`0.00%`** (all modes) | **PASS** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | **`24/28`** | `22 / 22 / 20` | `21 / 22 / 21` | **`23 / 23 / 23`** | `22 / 20 / 23` | `21 / 23 / 21` | `22 / 22 / 22` | **PARTIAL (`u125` `23/28`, `<25`)** |
| **Card Balance (`Hog/EQ/Log` / 300 vs Scr)** | balanced | `25 / 33 / 23` | `26 / 30 / 19` | `33 / 9 / 5` | `35 / 19 / 11` (`sto: 28/31/23`) | `29 / 17 / 13` | `31 / 14 / 11` | `29 / 13 / 12` (`sto: 33/16/17`) | **PARTIAL** (`EQ/Log` low in `det`) |
| **Symmetry (`mir_tv_tl`) & `H_tile`** | `< 0.10 / <= 2.4` | `0.1256 / 1.44` | `0.0904 / 1.75` | `0.1043 / 1.84` | `0.1052 / 1.99` | `0.1176 / 2.01` | `0.1175 / 1.99` | **`0.0928 / 1.95`** | **PASS** (`ema` `<0.10`, `raw` `0.118`) |
| **`p_win` Brier (`Scripted / d0 / EL`)** | `< 0.18` | `— / — / 0.357` | `0.101 / 0.117 / 0.274` | `— / — / 0.238` | `0.221 / 0.113 / 0.277` | `0.190 / 0.129 / 0.238` | `0.155 / 0.144 / 0.209` | **`0.137 / 0.124 / 0.245`** (`EL sto: 0.233`) | **PARTIAL** (Gnt `<0.14`, EL `0.21–0.24`) |

*(Note: `v14b_u599_ema` stochastic `Everlight` (`4.2%`) in [`kaggle_v14b_audit_report.md`](kaggle_v14b_audit_report.md) was `sto vs EL sto`; `v15_u293_ema` scored `16.7%` against both `EL det` (`4-19-1`) and `EL sto` (`4-20-0`). Probe & live 300-play ScriptedBot counts above were all re-evaluated identically with the `v15_u293_ema`-driven probe on `seed=7777`/`3333` for exact cross-checkpoint parity.)*

---

## 1. Operational Timeline, Wall-Clock Budget & Clean Completion Forensics

| Kernel Time (`s`) | Source | Event / Telemetry |
| :---: | :--- | :--- |
| `47.2 s` | `train_royaleengine.py` | Hydrated `v14` seeds from HF Hub (`init = u599`, `frozen_bc = u275`, `snaps = [u275, u450, u599]`, `aux = bc_aux_chunks_v14.pt`) and launched 2-rank DDP `torchrun`. |
| `69.4 s` | Ranks 0 & 1 | Pre-started `FirstLightBatchedPolicyOpponent` (`device=cuda:0`, `v15-general-il100-kl5e-2-v80.pt`) cleanly **before** JPype/NCCL init. |
| `86.5–232.0 s` | Ranks 0 & 1 | Loaded `u599_ema`, pre-seeded `snapshot_pool` (`3` checkpoints), collected `32` targeted `SearchTeacher(d=1)` chunks + merged into `160`-chunk `bc_aux_chunks_v15.pt`, initialized `anchor` (`u599_ema`) and `frozen_bc` (`u275_ema`, `0.015 → 0.005`). |
| `u1 → u100` (`2,453–11,408 s`) | Ranks 0 & 1 | `96.4 → 91.1 dec/s`. `u100` (`946,554` steps) hit `detEL=0.33, comp=0.763` (`micro=0.75 < 0.785` rejected for `best_det`), fired `[ANCHOR_REFRESH] upd=100 ema=0.90 pin_slot=False detMean=0.90`, and saved/synced `ckpt_u100.pt`. |
| `u101 → u200` (`14,331–23,216 s`) | Ranks 0 & 1 | `u125` (`1,183,148` steps) cleared `micro=0.82 >= 0.785` (`detEL=0.25, comp=0.758`) and locked `best_det.pt`. `u200` (`1,891,323` steps) triggered `[ANCHOR_REFRESH] upd=200 detMean=0.83`, saved `ckpt_u200.pt`, and ramped `everlight: 0.30 → 0.35` (`search_d0: 0.15 → 0.10`). |
| `u201 → u293` (`26,265–34,479.8 s`) | Ranks 0 & 1 | `u225` hit peak `DET_EVAL` (`detS=1.00, detT=0.92, detD1=0.92, detEL=0.42, comp=0.807`), rejected again by `micro=0.75 < 0.785`. At `upd=293` (`2,770,902` steps, `learner elapsed_s=34,235.16 s = 570.59 min >= max_wall_minutes=570.0`), Rank 0 saved & synced `latest.pt` + `metrics.jsonl` cleanly; Kaggle completed with **`KernelWorkerStatus.COMPLETE`** and full `/kaggle/working/` persistence. |

- **Operational Takeaway:** Lowering `max_wall_minutes` from `600.0 → 570.0` (`9.5 h`) completely eliminated `v14b`'s `CANCEL_ACKNOWLEDGED` teardown loss while delivering `293` full updates at `80.94` effective `dec/s` (`~117 s/upd` incl. 25-upd `DET_EVAL` + `micro_tests`).

---

## 2. Quantitative Benchmark Scorecard

### 2.1 `v14b → v15` Config & Code Diff (`b931ab6`) & Measured Impact

| Component | `v14b` (`u276 → u599`) | `v15` (`u1 → u293`, `b931ab6`) | Measured Impact in `v15` |
| :--- | :---: | :---: | :--- |
| **`self_snapshot` Deck Isolation** | Random OOD meta decks (`17.8%` snap WR) | **Explicit `HOG_26_EQ` override + per-ep meta reset**; `[u275, u450, u599]` seed | **FIXED:** `snapshot_pool` achieved **`46.15%` (`557/1,207`)** balanced Hog mirror WR (`u599` H2H `+13-6-5`) |
| **Advantage Normalization** | Per-512f microbatch per-tier (`normalize_adv=True`) | **Global DDP `normalize_rollout_advantages` + `normalize_adv=False` in `_masked_clipped_pg`** | **BROKEN (P0 Regression):** `adv` centered over ~`90%` WAIT frames left **`E[adv \| SLOT_MULTI] = -0.1073`**, spiking `pg_loss` `20×` (`+0.0536`, max `+0.377`) & inflating `H_tile`/`H_slot` |
| **Anchor / Init / `slot_mean_l2`** | `init=bc_init`, `fbc=bc_init(0.025)`, `pin_slot=True`, `mean_l2=0` | **`init=u599_ema`, `fbc=u275_ema (0.015→0.005)`, `pin_slot=False`, `mean_l2=1e-4`** | **MIXED:** `slot_mean_l2` cured `-13.51 → +0.12..+0.36`; `u599/u275` anchors still bounded meta drift (`0.55–1.68%`) |
| **LR / `bc_aux` / Entropy** | Cosine `3e-4 → 3e-5` (`u599=3.0e-5`), `aux=0.025` | **Cosine `1.2e-4 → 3.5e-5` (`400u`), `aux .025→.010` (`+32` d1 chunks), `ent_tl=0.0008`** | **MIXED:** Restored Gauntlet climb (`1650.3` Elo), but `bc_aux_loss` rose `0.453 → 0.765` fighting adaptation |
| **`Everlight` & `DET_EVAL` Gate** | `0.10→0.25`, `sample=True`, `seed=20k+u`, no EL/micro gate | **`0.30→0.35`, `sample=False`, `seed=20k`, `12g` EL (`0.35` wt), hard `micro>=0.785`** | **MIXED:** `EL sto` `4×` up (`4.2%→16.7%`), `EL` Hog mirror `37.5%`, **but hard `0.785` micro gate dropped `u100` & `u225` (`comp=0.807, EL=0.42`)** |
| **`max_wall_minutes`** | `600.0` (`CANCEL_ACK` on teardown) | **`570.0` (`9.5 h`)** | **FIXED:** Clean `KernelWorkerStatus.COMPLETE`, all artifacts saved |

### 2.2 Full 7-Stage Training Telemetry (`metrics.jsonl`, `293` Updates) & `policy_loss` / KL Decomposition

| Stage (Updates) | `ΔSteps` | Dur (`s`) | Eff `sps` | Ep (`W%`) | `WR100` | `R / S / T0 / D1 / EL / SF` | `pg_loss` | `pPl` | `ch%` | `hT / hSm / hTl` | `bc / fbc` | `mir` | `aux` | `EV` | `vf / vo` | `pwB` | `kl (t / s / tl)` | `lr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Early Adapt (`1–25`)** | `236.6k` | `2,453` | `96.4` | `590 (59.3%)` | `.579` | `.95/.67/.89/.94/.19/.58` | **`-.0117`** | `.166` | `7.5%` | `.100/.711/1.919` | `.073/.379` | `.028` | `.523` | `.926` | `.011/.069` | `.089` | `.00064/.00220/.00575` | `1.20e-4` |
| **2. Drift Peak (`26–50`)** | `236.6k` | `2,779` | `85.2` | `636 (55.3%)` | `.550` | `.98/.66/.82/.97/.17/.51` | **`+.0424`** | `.167` | `8.5%` | `.102/.727/1.903` | `.156/.442` | `.032` | `.548` | `.930` | `.011/.063` | `.094` | `.00066/.00216/.00498` | `1.18e-4` |
| **3. PG Spike (`51–100`)** | `473.3k` | `5,645` | `83.8` | `1249 (58.8%)` | `.586` | `.99/.67/.86/.96/.18/.54` | **`+.0887`** | `.168` | **`8.9%`** | `.111/.758/1.842` | `.217/.491` | `.031` | `.568` | `.929` | `.011/.063` | `.085` | `.00064/.00243/.00532` | `1.13e-4` |
| **4. Post-Anc1 (`101–150`)** | `472.6k` | `5,829` | `81.1` | `1251 (58.8%)` | `.586` | `1.0/.71/.87/.97/.17/.54` | **`+.0683`** | `.173` | `8.1%` | `.103/.768/2.071` | `.252/.542` | `.031` | `.629` | `.935` | `.011/.072` | `.084` | `.00061/.00204/.00528` | `1.01e-4` |
| **5. Pre-Ramp (`151–200`)** | `472.2k` | `5,969` | `79.1` | `1257 (58.2%)` | `.583` | `.99/.64/.88/.98/.17/.57` | **`+.0551`** | `.170` | `7.2%` | `.104/.755/2.083` | `.281/.570` | `.033` | `.706` | `.937` | `.010/.077` | `.085` | `.00047/.00107/.00462` | `8.58e-5` |
| **6. EL 35% E (`201–250`)** | `473.0k` | `6,173` | `76.6` | `1233 (55.3%)` | `.554` | `.99/.74/.86/.96/.19/.55` | **`+.0451`** | `.170` | `7.5%` | `.091/.750/2.011` | `.252/.581` | `.031` | **`0.765`** | `.934` | `.011/.073` | `.096` | `.00035/.00093/.00320` | `6.92e-5` |
| **7. EL 35% L (`251–293`)** | `406.6k` | `5,387` | `75.5` | `1090 (54.3%)` | `.541` | `1.0/.77/.85/.98/.18/.57` | **`+.0478`** | `.169` | `8.2%` | `.089/.765/2.004` | `.282/.619` | **`0.038`** | `.687` | `.935` | `.011/.073` | `.098` | **`.00026/.00067/.00251`** | **`5.49e-5`** |

*(Run-wide `policy_loss`: mean `+0.05355`, median `+0.04320`, min `-0.21602` at `u13`, max `+0.37706` at `u80`, `66.6% > 0`, vs `v14b` mean `+0.00270`; `wr100_everlight` (`u10..293`): min `0.100` at `u131`, max `0.270` at `u22`, mean `0.179`; cumulative chaining `5,706 / 71,416 = 7.99%`.)*

#### 25-Update `DET_EVAL` Milestones (`u1 → u293`)

| Update | `env_steps` | `WR100` | `WR_S / T0 / D1 / EL / SF` | `DET_EVAL` (`S / T0 / D1 / EL` · `mic` · `comp`) | `pg_loss` | `bc_kl` (`coef`) | `fbc_kl` (`coef`) | `aux` (`coef`) | `EV` | `vf / vo` | `kl (t / s / tl)` (`clip_tl`) | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `9,447` | `.000` | `.00 / .00 / .00 / .00 / .00` | `—` | `-.0128` | `.006 (.020)` | `.304 (.015)` | `.453 (.025)` | `.956` | `.0045 / .0925` | `.00135/.00534/.02095 (.121)` | `1.20e-4` |
| **`22`** | `208,129` | `.590` | `.69 / .89 / .97 /` **`.27`** `/ .64` | `—` | `+.1353` | `.117 (.019)` | `.453 (.014)` | `.505 (.024)` | `.956` | `.0063 / .0547` | `.00046/.00196/.00633 (.058)` | `1.19e-4` |
| **`25`** | `236,588` | `.540` | `.68 / .88 / .97 / .24 / .62` | `0.71 / 0.88 / 1.00 / 0.17 · 23/28 · 0.714` | `+.0203` | `.124 (.019)` | `.423 (.014)` | `.508 (.024)` | `.883` | `.0176 / .0780` | `.00029/.00139/.00547 (.052)` | `1.19e-4` |
| **`50`** | `473,232` | `.560` | `.64 / .81 / .98 / .21 / .49` | `0.79 / 0.92 / 1.00 / 0.25 · 20/28 · 0.736` | `+.0501` | `.204 (.018)` | `.445 (.014)` | `.478 (.023)` | `.948` | `.0080 / .0578` | `.00058/.00126/.00559 (.055)` | `1.17e-4` |
| **`75`** | `709,821` | `.550` | `.68 / .90 / .96 / .16 / .51` | `0.62 / 0.92 / 1.00 / 0.17 · 22/28 · 0.701` | `+.0752` | `.223 (.017)` | `.484 (.013)` | `.542 (.022)` | `.955` | `.0088 / .0789` | `.00136/.00244/.00614 (.061)` | `1.13e-4` |
| **`100`** | `946,554` | **`.630`** | `.68 / .86 / .94 / .19 / .62` | `0.88 / 0.92 / 0.92 /` **`0.33`** `· 21/28 · 0.763` | `+.1625` | `.271 (.016)` | `.546 (.013)` | `.723 (.021)` | `.945` | `.0090 / .0635` | `.00069/.00160/.00446 (.043)` | `1.08e-4` |
| **`125` (`best`)** | `1,183,148` | `.530` | `.72 / .89 / .98 / .12 / .51` | `0.79 / 0.92 / 1.00 / 0.25 · 23/28 ·` **`0.758`** | `+.0475` | `.268 (.015)` | `.523 (.012)` | `.602 (.020)` | `.949` | `.0092 / .0786` | `.00049/.00210/.00478 (.057)` | `1.01e-4` |
| **`150`** | `1,419,164` | **`.630`** | `.70 / .86 / .98 / .18 / .55` | `0.83 / 0.96 / 1.00 / 0.08 ·` **`24/28`** `· 0.731` | **`+.3049`** | `.243 (.014)` | `.480 (.011)` | `.513 (.019)` | `.937` | `.0089 / .0689` | `.00040/.00161/.00556 (.065)` | `9.40e-5` |
| **`175`** | `1,654,867` | `.580` | `.62 / .90 / .98 / .20 / .52` | `0.75 / 0.88 / 1.00 / 0.17 ·` **`24/28`** `· 0.728` | `+.0639` | `.303 (.013)` | `.625 (.011)` | `.648 (.018)` | **`.967`** | `.0061 / .0735` | `.00042/.00109/.00601 (.050)` | `8.60e-5` |
| **`200`** | `1,891,323` | `.560` | `.66 / .84 / .97 / .12 / .58` | `0.88 / 0.79 / 1.00 / 0.17 · 23/28 · 0.728` | `-.0369` | `.321 (.013)` | `.666 (.010)` | `.655 (.018)` | `.936` | `.0111 / .0583` | `.00098/.00063/.00871 (.074)` | `7.77e-5` |
| **`225`** | `2,127,884` | `.610` | `.74 / .86 / .97 / .23 / .55` | **`1.00 / 0.92 / 0.92 / 0.42`** `· 21/28 ·` **`0.807`** | `+.1645` | `.246 (.012)` | `.565 (.009)` | `.653 (.017)` | `.918` | `.0106 / .0676` | `.00045/.00068/.00462 (.046)` | `6.94e-5` |
| **`250`** | `2,364,316` | `.550` | `.76 / .89 / .95 / .21 / .60` | `0.75 / 0.92 / 1.00 / 0.08 · 23/28 · 0.704` | `+.2457` | `.268 (.011)` | `.605 (.009)` | `.797 (.016)` | `.955` | `.0075 / .0645` | `.00021/.00110/.00205 (.028)` | `6.14e-5` |
| **`275`** | `2,600,616` | `.550` | `.77 / .85 / .98 / .23 / .56` | `0.79 / 0.83 / 1.00 / 0.17 · 23/28 · 0.721` | `-.0481` | `.263 (.010)` | `.566 (.008)` | `.586 (.015)` | `.917` | `.0116 / .0715` | `.00020/.00029/.00219 (.025)` | `5.40e-5` |
| **`293`** | `2,770,902` | `.570` | **`0.78`** `/.83/.97/.13/.52` | `0.79 / 0.83 / 1.00 / 0.17 · 23/28 · 0.721` | `+.0920` | `.334 (.009)` | `.675 (.008)` | `.743 (.014)` | `.945` | `.0099 / .0687` | `.00024/.00045/.00178 (.019)` | `4.92e-5` |

### 2.3 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Benchmark

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats `0/1`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `seed_base=10_000`, `0` faults):

| Checkpoint (Mode) | `Random` (24g, `cd`) | `Scripted` (24g, `cd`) | `Search d=0` (24g, `cd`) | `Search d=1` (12g, `cd`) | `@10` Elix % | `p_win` Mean (`S / T0 / D1`) | `p_win` Brier (`S / T0 / D1`) | Anchored Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v14b_u599_ema` (`det`)** *(ref)* | `95.8% (+2.50)` | `79.2% (+1.04)` | `83.3% (+1.00)` | **`100.0% (+1.83)`** | `0.00%` | `.744 / .724 / .843` | `.101 / .117 / —` | `1442.3` |
| **`v14b_u599_raw` (`det`)** *(ref)* | `95.8% (+2.46)` | **`91.7% (+1.33)`** | `91.7% (+1.38)` | **`100.0% (+1.75)`** | `0.00%` | `.762 / .772 / .815` | `.095 / .102 / —` | `1568.2` |
| **`v15_u125_best` (`det`)** | `100.0% (+2.50)` | `70.8% (+0.83)` | `91.7% (+1.21)` | `91.7% (+1.58)` | `0.00%` | `.705 / .740 / .779` | `.221 / .113 / .128` | `1535.7` |
| **`v15_u125_best` (`mir`)** | `100.0% (+2.38)` | `79.2% (+1.00)` | `91.7% (+1.33)` | `75.0% (+0.58)` | `0.00%` | `.693 / .742 / .778` | `.168 / .121 / .145` | `1546.4` |
| **`v15_u200_ema` (`det`)** | `100.0% (+2.42)` | `83.3% (+1.21)` | `87.5% (+1.13)` | **`100.0% (+1.92)`** | `0.00%` | `.685 / .690 / .798` | `.190 / .129 / .088` | `1620.3` |
| **`v15_u293_raw` (`det`)** | `100.0% (+2.38)` | `83.3% (+1.04)` | `87.5% (+1.38)` | **`100.0% (+1.67)`** | `0.00%` | `.643 / .677 / .806` | `.155 / .144 / .079` | `1620.3` |
| **`v15_u293_ema` (`det`)** | `95.8% (+2.54)` | `83.3% (+1.13)` | **`95.8% (+1.33)`** | **`100.0% (+1.75)`** | `0.00%` | `.718 / .730 / .789` | `.137 / .124 / .087` | **`1650.3`** |
| **`v15_u293_ema` (`sto`)** | `100.0% (+2.50)` | `70.8% (+0.88)` | `79.2% (+0.96)` | **`100.0% (+1.67)`** | `0.00%` | `.641 / .723 / .807` | `.147 / .144 / .075` | `1525.4` |
| **`v15_u293_ema` (`mir`)** | `95.8% (+2.54)` | `83.3% (+1.00)` | `87.5% (+1.04)` | **`100.0% (+1.92)`** | `0.00%` | `.711 / .717 / .782` | `.106 / .139 / .092` | `1580.9` |

### 2.4 24-Game `Everlight v15` Progression, Stochastic Parity & Hog Mirror Forensics

Evaluated via `FirstLightBatchedPolicyOpponent(device="cpu")` (`seed_base=19_000`, `24` games each, `0` faults):

| Matchup (`24` Games Each) | WR (`W-L-D`) | Crown Diff | Avg Len / Elix | `c/g` (Own / Opp) | `ab/g` (Own / Opp) | Own Cards (`Hog, FC, Can, Sk, ES, EQ, Log, MM`) | `p_win` (`Brier`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`v14b_u599_ema det` vs `EL det`** *(ref)* | `20.8%` (`5-19-0`) | `-1.29` | `170.1s / 3.08` | `31.1 / 21.8` | `5.7 / 0.2` | `Hog 76, FC 121, Can 107, Sk 140, ES 137, EQ 18, Log 14, MM 133` | `0.523 (0.2741)` |
| **`v14b_u599_ema sto` vs `EL sto`** *(ref)* | `4.2%` (`1-23-0`) | `-1.67` | `170.3s / 2.95` | `31.9 / 24.8` | `6.2 / 0.2` | `Hog 66, FC 114, Can 108, Sk 144, ES 141, EQ 32, Log 39, MM 122` | `0.406 (0.2409)` |
| **`v14b_u599_ema det` (`Hog 2.6 EQ`)** *(ref)* | `29.2%` (`7-17-0`) | `-0.71` | `185.8s / 3.06` | `34.9 / 30.8` | `5.1 / 0.7` | `Hog 95, FC 131, Can 122, Sk 160, ES 158, EQ 9, Log 6, MM 156` | `0.505 (0.2480)` |
| **`v15_u100_ema det` vs `EL det`** | `4.2%` (`1-23-0`) | `-2.04` | `161.8s / 3.23` | `29.2 / 21.4` | `5.8 / 0.3` | `Hog 78, FC 115, Can 95, Sk 138, ES 137,` **`EQ 9, Log 4`**`, MM 124` | `0.412 (0.2383)` |
| **`v15_u125_best det` vs `EL det`** | **`25.0%`** (`6-17-1`) | **`-1.04`** | `169.6s / 3.06` | `31.4 / 21.7` | `5.1 / 0.3` | `Hog 84, FC 120, Can 94, Sk 146, ES 140,` **`EQ 23, Log 16`**`, MM 131` | `0.459 (0.2767)` |
| **`v15_u200_ema det` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.42` | `161.1s / 3.05` | `29.3 / 21.7` | `5.7 / 0.4` | `Hog 78, FC 111, Can 107, Sk 136, ES 132,` **`EQ 8, Log 7`**`, MM 125` | `0.427 (0.2376)` |
| **`v15_u293_ema det` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.29` | `167.6s / 3.06` | `31.4 / 23.0` | `6.4 / 0.3` | `Hog 73, FC 118, Can 111, Sk 145, ES 142, EQ 14, Log 18, MM 132` | `0.459 (0.2449)` |
| **`v15_u293_ema mir` vs `EL det`** | `8.3%` (`2-22-0`) | `-1.67` | `171.8s / 3.03` | `31.7 / 23.2` | `6.2 / 0.1` | `Hog 68, FC 128, Can 116, Sk 148, ES 145,` **`EQ 9, Log 8`**`, MM 139` | `0.449 (0.2386)` |
| **`v15_u293_ema sto` vs `EL det`** *(train)* | **`16.7%`** (`4-19-1`) | `-1.38` | `163.7s / 2.96` | `30.5 / 21.5` | `5.9 / 0.2` | `Hog 56, FC 111, Can 107, Sk 137, ES 138,` **`EQ 27, Log 34`**`, MM 122` | `0.459 (0.2390)` |
| **`v15_u293_ema sto` vs `EL sto`** | **`16.7%`** (`4-20-0`) | `-1.33` | `184.7s / 2.99` | `35.9 / 27.7` | `7.5 / 0.1` | `Hog 72, FC 133, Can 127, Sk 166, ES 160,` **`EQ 22, Log 34`**`, MM 147` | `0.443 (0.2334)` |
| **`v15_u293_raw det` vs `EL det`** | `8.3%` (`2-22-0`) | `-1.50` | `172.0s / 3.03` | `31.6 / 22.8` | `7.0 / 0.2` | `Hog 65, FC 118, Can 118, Sk 148, ES 142, EQ 12, Log 13, MM 142` | **`0.405 (0.2089)`** |
| **`v15_u125_best det` (`Hog 2.6 EQ`)** | `29.2%` (`7-17-0`) | `-0.71` | `188.2s / 3.12` | `35.7 / 32.3` | `5.7 / 0.8` | `Hog 99, FC 133, Can 123, Sk 164, ES 163, EQ 14, Log 8, MM 152` | `0.488 (0.2263)` |
| **`v15_u293_ema det` (`Hog 2.6 EQ`)** | **`37.5%`** (`9-15-0`) | **`-0.25`** | `177.7s / 3.08` | `32.6 / 28.0` | `5.0 / 1.1` | `Hog 90, FC 121, Can 119, Sk 150, ES 148,` **`EQ 5, Log 4`**`, MM 145` | `0.428 (**0.2114**)` |

- **Per-Deck & Card-Usage Pattern vs `Everlight v15` (`24` Meta Decks):**
  - `v15_u125_best det` beat `splashyard`, `mortar_bait`, `miner_poison`, `egolem_battle_healer`, `3m_pump_bait`, and `drill_cycle` (`6-17-1`, plus a `royal_hogs_eq` draw), casting **`EQ=23, Log=16`** vs `u293_ema det` casting only **`EQ=14, Log=18`** (`goblin_giant_sparky`, `log_bait_classic`, `egolem_battle_healer`, `3-21-0`).
  - Strikingly, in **`sto` mode (`v15_u293_ema sto` vs `EL det`)**, stochastic sampling actually **beat `det` (`16.7%` vs `12.5%`)** and quadrupled `v14b`'s stochastic score (`4.2% → 16.7%`), because sampling unlocked **`EQ=27, Log=34`** (`2.4×` more spells!) against `EL` (`miner_poison`, `hog_26_musk`, `egolem_battle_healer`, `giant_double_prince`, plus `xbow_30` draw).
  - In **Hog 2.6 EQ Mirror**, `v15_u293_ema det` jumped **`29.2% → 37.5%` (`9-15-0, cd=-0.25`)** while casting **`EQ=5, Log=4`** across `24` games (`0.2` spells/game!) — proving superior unit macro/spacing carried it to `-0.25` crown diff despite near-zero spell usage!

### 2.5 28 Deterministic Tactical Micro-Tests & Failing-Drill Logit Forensics

| Category (Drills) | `v14b_u599_ema` (`det / sto / mir`) | `v15_u100_ema` (`det / sto / mir`) | `v15_u125_best` (`det / sto / mir`) | `v15_u200_ema` (`det / sto / mir`) | `v15_u293_raw` (`det / sto / mir`) | `v15_u293_ema` (`det / sto / mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4 / 4 / 4` | `4 / 4 / 4` | **`4 / 4 / 4`** | **`4 / 4 / 4`** | `3 / 3 / 3` | `3 / 4 / 3` |
| `B_barb_barrel` (4) | `2 / 3 / 2` | `3 / 3 / 3` | **`3 / 3 / 3`** | `2 / 3 / 3` | `3 / 3 / 3` | **`3 / 3 / 3`** |
| `C_skeletons_micro` (4) | `4 / 4 / 3` | `3 / 4 / 3` | `3 / 4 / 3` | **`4 / 3 / 4`** | **`4 / 4 / 4`** | **`4 / 4 / 4`** |
| `D_evo_king_discipline` (3) | `2 / 2 / 2` | `2 / 2 / 2` | **`3 / 3 / 3`** | **`3 / 2 / 3`** | `2 / 3 / 2` | `2 / 2 / 2` |
| `E_espirit_reset` (3) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | **`3 / 3 / 3`** | `3 / 3 / 3` | **`3 / 3 / 3`** |
| `F_hog_eq_offense` (4) | `3 / 1 / 2` | `2 / 2 / 2` | **`3 / 2 / 3`** | `2 / 2 / 2` | `2 / 3 / 2` | **`3 / 2 / 3`** |
| `G_mighty_miner_post2025` (4) | `3 / 4 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 3 / 3` |
| `H_dual_ability_economy` (2) | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` |
| **Total (28)** | `22 / 22 / 20` | `21 / 22 / 21` | **`23 / 23 / 23`** | `22 / 20 / 23` | `21 / 23 / 21` | `22 / 22 / 22` |

- **Failing-Drill Logit Forensics (`v14b_u599_ema` vs `v15_u125_best` / `u200_ema` / `u293_ema`):**
  - **Raw `slot_logits` Drift Cured:** Uncentered `slot_logits` recovered from **`-12..-27`** (`v14b_u599_ema`) to **`-3..+1`** (`v15_u125..u293`) across all watched drills.
  - `barb_barrel_vs_musketeer` (**FIXED in `u100`, `u125`, `u293`**): Even though `MightyMiner` still fired at `t=0`, `BarbLog` recovery at `t=2` (`P=0.22–0.24`, logit `-0.52..-0.69` vs `v14b`'s `P=0.106`, logit `-13.51`) cleared the drill (`own_loss <= 550`), failing only transiently at `u200`.
  - `evo_cannon_barrage_defense` (**FIXED at `u125` & `u200`, missed by `0.01` logit at `u293`**): At `u200_ema`, `Cannon` surged past `MightyMiner` (**`P=0.614` vs `0.375`**, raw `-1.41` vs `-1.90`); at `u293_ema`, `Cannon` (`P=0.492`, `-2.04`) tied `MightyMiner` (`P=0.496`, `-2.03`), missing by `0.01` logit (`own_loss=611 > 400`).
  - `barb_barrel_vs_goblin_barrel` (**persistent failure, `BarbLog` improved `2×`**): At `t=0`, `Earthquake` (`P=0.680` at `u293`, down from `0.827` at `u599`) still outranked `BarbLog` (`P=0.320`, up from `0.173`), failing `own_loss=625 <= 450`.
  - `eq_spell_finish_low_tower` (**persistent failure**): `Skeletons` (`P=0.672`, logit `+0.06`) + `ElectroSpirit` (`P=0.231`) heavily outranked `Earthquake` (`P=0.045` at `t=0`, `0.005` at `t=2`), dealing `0` tower damage.
  - `cannon_pull_hog_center` (**regressed at `u293`**): At `t=2`, `u125` & `u200` waited (`pPl=0.0`) and pulled cleanly with `Cannon`, whereas `u293_ema` (`pPl=0.315`) dropped `MightyMiner` (`P=0.680` over `Cannon` `0.231`) and leaked `634 > 600`.
  - `mighty_miner_latest_copy_ability_retarget` & `dual_ability_champion_plus_hero_control`: Both persistent multi-unit ability drills (`x1=4784, x2=4274`; `ab0=False, ab1=False`) remained unsolved because standard `HOG_26_EQ` games rarely feature 2 simultaneous Champions/Heroes.

### 2.6 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24` Games Each, `192` Games, `0` Faults)

Evaluated via `VectorBattle(12, 4)` (`max_ticks=6000`, `seed_base=15_000`, balanced seats):

| Matchup | Mode | WR (`W-L-D`) | Crown Diff | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`v15_u293_ema` vs `v14b_u599_ema`** | `det` / `sto` | **`54.2%` (`13-6-5`)** / **`62.5%` (`15-4-5`)** | **`+0.458` / `+0.583`** | `v15_u293_ema` dominates `v14b_u599_ema` (`13-6` `det`, `15-4` `sto` decided) |
| **`v15_u293_ema` vs `v14_u275_ema`** | `det` | **`66.7%` (`16-5-3`)** | **`+0.625`** | Crushing `+0.625` crown-diff gap (`16-5` decided) over Phase-1 peak |
| **`v15_u293_ema` vs `v15_u125_best`** | `det` / `mir` | **`62.5%` (`15-8-1`)** / **`58.3%` (`14-10-0`)** | `+0.250` / `+0.208` | Clear monotonic Hog-mirror improvement after `u125` |
| **`v15_u293_ema` vs `v15_u200_ema`** | `det` | **`62.5%` (`15-8-1`)** | `+0.375` | Continued mirror gains in `u201–293` even as `lr` fell |
| **`v15_u293_ema` vs `v15_u293_raw`** | `det` | **`50.0%` (`12-10-2`)** | `+0.042` | `ema` (`12-10`) slightly edges `raw` in mirror while leading Elo by `+30` |
| **`v15_u125_best` vs `v14b_u599_ema`** | `det` | `45.8%` (`11-12-1`) | `-0.083` | `u125` was still roughly even with `u599` before `u126–293` mirror surge |

---

## 3. Stage-by-Stage Learning Narrative (`Stage 0 → Stage 7`) & Fixed-Probe Forensics

### 3.1 Fixed 400-Step Probe & Live 300-Play `ScriptedBot` Rollouts (Driver: `v15_u293_ema`, `seed=7777`)

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent, tile_H`) on Shared 400-Step Probe

| Card (`Hog 2.6 EQ`) | `v14_u275_ema` | `v14b_u599_ema` | `v15_u100_ema` | `v15_u125_best` | `v15_u200_ema` | `v15_u293_raw` | `v15_u293_ema` | Trend (`u599 → u293`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HogRider`** | `.638 (+1.4, 0.55)` | `.599 (+1.3, 0.59)` | `.522 (+1.0, 0.53)` | `.533 (+1.1, 0.57)` | `.477 (+0.8, 0.64)` | `.432 (+0.6, 0.71)` | **`.477 (+0.7, 0.72)`** | More selective bridge pressure (`0.60 → 0.48`) |
| **`Firecracker`** | `.489 (+1.0, 0.59)` | `.587 (+1.3, 0.73)` | `.450 (+0.7, 1.09)` | `.457 (+0.8, 1.28)` | `.461 (+0.8, 1.41)` | `.405 (+0.5, 1.78)` | `.508 (+0.9, 1.65)` | Wider spatial defense (`ht: 0.73 → 1.65`) |
| **`Skeletons`** | `.539 (+0.5, 1.47)` | `.560 (+0.6, 2.16)` | `.541 (+0.7, 2.03)` | `.516 (+0.5, 2.28)` | `.497 (+0.5, 2.21)` | `.505 (+0.5, 2.13)` | `.524 (+0.6, 2.06)` | Stable `1`-elixir distraction anchor |
| **`ElectroSpirit`** | `.402 (-0.1, 1.22)` | `.370 (-0.2, 1.90)` | `.341 (-0.2, 1.59)` | `.326 (-0.3, 1.79)` | `.319 (-0.2, 1.93)` | `.394 (-0.0, 1.86)` | `.408 (+0.0, 1.80)` | Rebounded in late stage (`0.32 → 0.41`) |
| **`Earthquake`** | `.504 (+0.6, 0.74)` | `.408 (+0.0, 1.41)` | `.368 (-0.1, 1.59)` | `.385 (-0.0, 1.50)` | `.360 (-0.2, 1.61)` | `.363 (-0.1, 1.49)` | **`.357 (-0.1, 1.38)`** | Slightly negative (`+0.0 → -0.1` cent) |
| **`MightyMiner`** | `.251 (+0.3, 0.73)` | `.327 (+0.6, 2.12)` | `.354 (+0.8, 2.11)` | `.378 (+0.9, 2.22)` | **`.423 (+1.0, 2.24)`** | `.341 (+0.6, 2.32)` | **`.303 (+0.5, 2.24)`** | Peaked at `u200` (`0.423`), cooled at `u293` (`0.303`) |
| **`BarbLog`** | `.153 (-0.8, 1.68)` | `.199 (-0.5, 1.81)` | `.246 (-0.5, 1.72)` | `.245 (-0.4, 1.95)` | `.248 (-0.5, 2.02)` | **`.257 (-0.4, 2.05)`** | **`.241 (-0.5, 2.06)`** | Probe share climbed (`0.199 → 0.241–0.257`) |
| **`Cannon`** | `.129 (-0.8, 0.73)` | `.124 (-0.7, 1.22)` | `.181 (-0.4, 1.28)` | `.167 (-0.5, 1.37)` | `.215 (-0.1, 1.22)` | **`.230 (-0.1, 1.21)`** | **`.213 (-0.1, 1.20)`** | Nearly doubled defensive priority (`0.124 → 0.213`) |

#### Shared Probe (`P(PLAY)`, Spatial Decomposition, Raw Logit Mean, Mirror TV) & Live 300-Play `ScriptedBot` Rollouts

| Checkpoint | `[0,3) / [3,5) / [5,7) / [7,9)` | `thr Y / N` | `ab0` | `conv / prior / tot std` | `top1 / H_tl` | `raw_sl_mean ± std` | `mir_tv (T / S / Tl)` | Live `det` (`Hog/FC/Can/Sk/ES/EQ/Log/MM`) | `Left%` | `AB0` (`tot / near% / y / own_w%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`v14_u275_ema`** | `.072 / .237 / .396 / .494` | `.347 / .147` | `.189` | `2.94 / 2.72 / 3.40` | `.585 / 1.44` | `-11.16 ± 0.69` | `(.0044, .0101, .1256)` | `25 / 32 / 39 / 55 / 53 / 33 / 23 / 40` | `52.0%` | `52 / 88.5% / 17.5 / 13.5%` |
| **`v14b_u599_ema`** | `.073 / .227 / .340 / .119` | `.356 / .124` | `.165` | `2.56 / 2.61 / 3.11` | `.520 / 1.75` | `-13.51 ± 0.58` | `(.0048, .0113,` **`.0904`**`)` | `26 / 40 / 33 / 55 / 50 / 30 / 19 / 47` | `61.0%` | `69 / 94.2% / 19.4 / 4.3%` |
| **`v15_u100_ema`** | `.072 / .155 / .188 / .066` | `.350 / .057` | `.171` | `2.53 / 2.52 / 3.02` | `.496 / 1.84` | **`+0.29 ± 0.48`** | `(.0036, .0095, .1043)` | `33 / 47 / 37 / 57 / 57 / 9 / 5 / 55` | `61.7%` | `72 / 91.7% / 19.4 / 0.0%` |
| **`v15_u125_best`** | `.073 / .164 / .230 / .066` | `.351 / .069` | `.168` | `2.31 / 2.60 / 2.98` | `.465 / 1.99` | **`+0.12 ± 0.49`** | `(.0040, .0094, .1052)` | `35 / 43 / 32 / 57 / 53 / 19 / 11 / 50` | `52.3%` | `72 / 91.7% / 18.4 / 2.8%` |
| **`v15_u200_ema`** | `.072 / .187 / .279 / .101` | `.345 / .092` | `.197` | `2.33 / 2.39 / 2.90` | `.470 / 2.01` | **`+0.22 ± 0.48`** | `(.0040, .0091, .1176)` | `29 / 42 / 41 / 55 / 56 / 17 / 13 / 47` | `50.0%` | `69 / 97.1% / 20.1 / 1.4%` |
| **`v15_u293_raw`** | `.072 / .172 / .233 / .170` | `.358 / .074` | `.226` | `2.43 / 2.20 / 2.81` | `.471 / 1.99` | **`+0.19 ± 0.38`** | `(.0056, .0115, .1175)` | `31 / 42 / 43 / 57 / 53 / 14 / 11 / 49` | `59.3%` | `64 / 95.3% / 19.5 / 3.1%` |
| **`v15_u293_ema`** | `.072 / .194 / .232 / .271` | `.360 / .090` | `.207` | `2.33 / 2.34 / 2.83` | `.492 / 1.95` | **`+0.36 ± 0.44`** | `(.0043, .0098,` **`.0928`**`)` | `29 / 44 / 41 / 56 / 54 / 13 / 12 / 51` | `46.3%` | `70 / 94.3% / 19.5 / 2.9%` |

*(Live 300-play `sto`: `u125_best` = `28 Hog / 43 FC / 29 Can / 53 Sk / 50 ES / 31 EQ / 23 Log / 43 MM`, `Left=48.0%`; `u200_ema` = `27 / 42 / 40 / 51 / 52 / 16 / 22 / 50`; `u293_ema` = `33 / 41 / 41 / 52 / 55 / 16 / 17 / 45`, `Left=55.7%`, `AB0 near=92.1%, y=19.8`.)*

### 3.2 What the Model Learned & Did in Each Stage (`Stage 0 → Stage 7`)

1. **Initialization & Anchor Handoff (`u0`):** Warm-started from `v14b_u599_ema` with fresh cosine `lr=1.20e-4` (fresh Adam moments), `bc_kl` anchored to `v14b_u599_ema`, `frozen_bc_kl` handed off to `v14_u275_ema`, `32` targeted `SearchTeacher(d=1)` chunks added to `bc_aux_chunks_v15.pt`, and `Everlight` set to `0.30` (`sample=False`) + `self_snapshot` set to `0.25` (true `HOG_26_EQ` mirrors seeded with `[u275, u450, u599]`).
2. **Stage 1 — Early Adaptation & Logit Re-Centering (`u1 → u25`, `0 → 236.6k` steps):** Immediately upon restart, `slot_logit_mean_l2_coef=1e-4` pulled `slot_logits` out of the `-13.5` basement toward `0.0`, `P(PLAY | no_threat)` tightened (`0.124 → 0.057`), `p_win` Brier on training rollouts settled to `0.089`, `self_snapshot` WR stabilized at `58%` (real mirror competition!), and **`wr100_everlight` jumped from `0.08–0.10` (`v14b`) to its run-high peak of `0.270` at `u22`** (`0.24` at `u25`). This was the ONLY stage with negative mean `policy_loss` (`-0.0117`).
3. **Stage 2 — Drift & PLAY-vs-WAIT Gradient Onset (`u26 → u50`, `236.6k → 473.2k` steps):** Once `Adam` warmed up against the `30%` `Everlight` loss stream, the stage-uncentered `normalize_rollout_advantages` bug flipped `policy_loss` positive (`+0.0424`), pushing down `slot`/`tile` log-probs on played cards (`h_slot_multi: 0.711 → 0.727`, `bc_kl: 0.073 → 0.156`). `wr100_everlight` slid `0.24 → 0.17` mean (`0.21` at `u50`).
4. **Stage 3 — `pg_loss` Peak & `u100` Anchor Refresh (`u51 → u100`, `473.2k → 946.6k` steps):** `policy_loss` peaked at **`+0.0887`** stage mean (**`+0.3771` max at `u80`**). The model learned tighter `AB0` lane-switch timing (`0.0%` own-side waste, `91.7%` near enemies) and higher intra-window chaining (**`8.9%`** peak), pushing `u100` to `detEL=0.33, comp=0.763` on `DET_EVAL`, **but** live `ScriptedBot` spell counts collapsed (`EQ=9, Log=5`), `u100` scored `4.2% (1-23)` on full 24g `Everlight` Meta, and `micro=21/28` failed the `0.785` `best_det` gate. At `u100`, `[ANCHOR_REFRESH]` blended `10%` of `u100` into `anchor_model`.
5. **Stage 4 — `best_det` Peak (`u125`) & Micro Recovery (`u101 → u150`, `946.6k → 1.42M` steps):** At `u125`, `bc_aux` + `u275_ema` anchor restored `EQ=19, Log=11` (`sto: 31/23`), clearing **`23/28` micro-tests** (`evo_cannon_barrage_defense` + `barb_barrel_vs_musketeer` both passed!) and achieving **`25.0% (6-17-1)` vs `Everlight` Meta** + **`1535.7` Elo**, locking `best_det.pt` (`comp=0.758`). By `u150`, micro-tests hit `24/28` (`u150`/`u175`), yet `h_tile` jumped `1.842 → 2.071` under persistent positive `pg_loss` (`+0.0683`).
6. **Stage 5 — Cannon/Mirror Surge & `bc_aux` Divergence (`u151 → u200`, `1.42M → 1.89M` steps):** As Hog mirror `self_snapshot` (`57%` WR) reinforced defensive fundamentals, `Cannon` probe preference nearly doubled (`0.124` at `u599` → **`0.215`** at `u200`), `evo_cannon_barrage_defense` flipped strongly to `Cannon` (`P=0.614` vs `MM 0.375`), `AB0` hit `97.1%` near enemies, and Gauntlet Elo surged to **`1620.3`** (`100%` `d=1`). However, `bc_aux_loss` climbed to `0.706` (`raw` `mir_tv_tile` drifted to `0.1176`), `H_tile` peaked at **`2.083`**, and `Everlight` Meta slipped to `12.5%` (`EQ=8, Log=7`). At `u200`, `[ANCHOR_REFRESH]` refreshed `anchor_model` (`0.90` EMA) and curriculum ramped `everlight: 0.30 → 0.35`.
7. **Stage 6 — `Everlight 35%` Shock & `u225` Peak Rejection (`u201 → u250`, `1.89M → 2.36M` steps):** Raising `everlight` to `0.35` dropped overall `WR100` (`0.583 → 0.554`), while `u225` hit a sharp `DET_EVAL` peak (**`detS=1.00, detT=0.92, detD1=0.92, detEL=0.42, comp=0.807`**) — again rejected by `micro=21/28 < 0.785`. `bc_aux_loss` hit its run peak (`0.765` stage mean, `0.797` at `u250`) as the RL policy diverged from the static `SearchTeacher` chunks (`frozen_bc_kl: 0.581`, `bc_kl: 0.252`).
8. **Stage 7 — Gauntlet & Hog-Mirror Mastery Amid LR Freeze (`u251 → u293`, `2.36M → 2.77M` steps):** With `lr` decaying `6.1e-5 → 4.92e-5` (`approx_kl: 0.00026`, `kl_tile: 0.00251`, `clip_frac: 0.0027`), `MightyMiner` over-dominance cooled (`0.423 → 0.303`), `ElectroSpirit` rebounded (`0.319 → 0.408`), `[7,9)` high-elixir play willingness normalized (`0.101 → 0.271`), and `ema` brought `mir_tv_tile` back under `<0.10` (**`0.0928`**). Consequently, **`u293_ema` hit `1650.3 det` Elo, `36-0` vs `d=1`, `54–67%` H2H over all prior checkpoints, and `37.5%` (`cd=-0.25`) vs `Everlight` Hog Mirror**, while `Everlight` Meta remained stuck (`12.5% det` / `16.7% sto`).

---

## 4. Detailed RL & Policy Diagnosis + Weight Drift & Snapshot Pool Forensics

### Diagnosis 1 (P0) — Stage-Uncentered Advantage Normalization Created a Systematic Anti-PLAY Gradient (`training/ppo_learner.py:480-555, 2305-2328`)
In `v15` (`b931ab6`), `normalize_rollout_advantages` (`training/ppo_learner.py:480-555, 3381-3390`) computes global (DDP-synced) advantage statistics over **all `valid` rollout frames** and passes `normalize_adv=False` to `_masked_clipped_pg` (`training/ppo_learner.py:2305-2328`) for all three stages (`policy_mask`, `slot_act_mask`, `tile_act_mask`).
- **Why this is mathematically wrong:** `~89–93%` of valid frames are `ACTION_WAIT`, while `slot_act_mask` (`~6–9%`) and `tile_act_mask` (`~7–11%`) are **strictly conditioned on `ACTION_PLAY_CARD`**. Because playing a card occurs disproportionately on defensive emergency frames or spends immediate state liquidity, `E[raw_adv | PLAY]` is systematically lower than `E[raw_adv | WAIT]`. When `normalize_rollout_advantages` forces `E[norm_adv | all_valid] = 0`, it leaves **`E[norm_adv | PLAY] < 0`** (and even worse on `slot_act_mask`)!
- **Empirical Proof (`adv_diag.json`, 3 controlled rollouts at `lr=0` from `v15_u293_ema`):**

| Metric (`adv_diag.json`) | Rollout 1 (`0 ep`, `valid=2362`) | Rollout 2 (`7 ep`, `valid=2367`) | Rollout 3 (`5 ep`, `valid=2382`) | **3-Rollout Mean** |
| :--- | :---: | :---: | :---: | :---: |
| **`PLAY %` (`WAIT / PLAY / SM`)** | `7.41%` (`2152 / 175 / 135`) | `11.11%` (`2054 / 263 / 202`) | `9.15%` (`2112 / 218 / 178`) | **`9.22%`** |
| **Raw `adv` (`WAIT` / `PLAY` / `SLOT_MULTI`)** | `+0.0040 / -0.0053 / -0.0108` | `-0.0096 / -0.0087 / -0.0208` | `-0.0042 / -0.0169 / -0.0267` | **`-0.0033 / -0.0103 / -0.0195`** |
| **Norm `adv` (`WAIT` / `PLAY` / `SLOT_MULTI`)** | `-0.0031 / -0.0908 / -0.1425` | `-0.0520 / -0.0419 / -0.1019` | `+0.0026 / -0.0268 / -0.0775` | **`-0.0175 / -0.0532 / -0.1073`** |
| **Decomposed `pg` (`type / slot / tile` → `total`)** | `-.0007 / +.1425 / +.0908` → **`+.1963`** | `+.0335 / +.1019 / +.0419` → **`+.1606`** | `+.0340 / +.0775 / +.0268` → **`+.1276`** | **`+.0223 / +.1073 / +.0532` → `+.1615`** |
| **Stage-Centered `pg_total` (`adv - mean\|mask`)** | **`0.00000`** | **`0.00000`** | **`0.00000`** | **`0.00000`** |

- **Consequence:** Instead of an unbiased baseline (`E[A | mask] = 0`) that reinforces better-than-average cards/tiles and suppresses worse-than-average ones, `v15` penalized **every taken card and tile** on average (`-0.107` on `slot`, `-0.053` on `tile`). That explains:
  1. Why `policy_loss` surged `20×` (`+0.00270` in `v14b` → `+0.05355` in `v15`, `max +0.37706`);
  2. Why `h_tile` rose (`1.75 → 2.01–2.08`) and `h_slot_multi` rose (`0.688 → 0.808`) even after cutting `ent_tile_weight` in half (`0.0015 → 0.0008`);
  3. Why `u293_ema` showed a `-125` Gauntlet Elo gap (`1650.3 det` vs `1525.4 sto`) while `v14b` had `+23` (`1442 det` vs `1465 sto`);
  4. **Portability Bug:** `normalize_rollout_advantages` (`training/ppo_learner.py:493-498`) casts `valid` and `adv` to `torch.float64`, raising `TypeError: Cannot convert a MPS Tensor to float64` on Apple Silicon.

### Diagnosis 2 (P0) — Stale `SearchTeacher` `bc_aux`, Backward-Looking KL Anchors, & LR Decay Suppressed Anti-Meta Adaptation
Even with `lr` restarted to `1.2e-4`, three imitation/schedule brakes pulled against `Everlight`-winning adaptation:
1. **`bc_aux_chunks_v15.pt` Remained `80%` `SearchTeacher(d=0)` + `20%` `d=1` vs `scripted/d0` (`bc_aux_loss: 0.453 → 0.765`):** The `128` base `v14` chunks + `32` `d=1` chunks (`11.2%` play rate, `988` valid frames) taught static `SearchTeacher` openings (`bc_aux_all_epochs: true` on every update). As `v15` learned stronger timing against `Everlight` and Hog mirrors, `bc_aux_loss` rose `+69%` (`0.453 → 0.765`), actively pulling `slot`/`tile` logits back toward `SearchTeacher` (`d=0` loses heavily to `Everlight`).
2. **Backward Anchors (`u599_ema` & `u275_ema`):** Weight drift from `v14b_u599_ema` to `anchor293` was only **`0.55–1.68%`**, meaning `bc_kl` (`0.020 → 0.009`) kept anchoring `v15` near `u599_ema` (`20.8%` `EL`), while `frozen_bc_kl` (`0.015 → 0.008`, `fbc_kl: 0.304 → 0.675`) pulled toward `v14_u275_ema` (`0%` `Everlight` training).
3. **Rapid Cosine Decay (`400` updates):** By `u250–293`, `lr` decayed to `6.1e-5 → 4.92e-5`, cutting `approx_kl` `2.7×` (`0.00064 → 0.00024`) and `kl_tile` `3.2×` (`0.00575 → 0.00178`).

### Diagnosis 3 (P0) — `Everlight` Sparse-Win Exploration Wall, `v_full` `opp_tier` Absorption, & Capacity/Pretraining Asymmetry
Against `Everlight v15` on 24 diverse meta decks (`12.5–25.0%` eval WR, `17–19%` training WR):
- **Why `Everlight` Mirror (`37.5%`) Outpaced Meta (`12.5–16.7%`):** In Hog mirror (`HOG_26_EQ` vs `HOG_26_EQ`), `v15` got `25%` dense self-play practice (`self_snapshot`, `54–67%` H2H) plus `35%` `Everlight` games, steadily improving defensive Cannon/unit spacing (`cd` `-0.71 → -0.25`). Against unfamiliar archetypes (`pekka_bridge_spam`, `goblin_giant_sparky`, `recruits_fireball_bait`, `royal_giant`, `lavaloon`), **`82–88%` of `Everlight` training episodes end in losses**, giving almost zero positive trajectory signal!
- **`v_full` `opp_tier=3` Absorption + Loss-Tier Fallback:** Because `v_full` sees `opp_tier=3` (`features/encoder.py:58-74`), `v_full` predicts negative match baselines for `Everlight` (`EV=0.935–0.967, vf=0.010` vs `vo=0.069–0.077`). When `Everlight` loses `>80%` of games (`win_frames < 32` in a rollout), `normalize_rollout_advantages` properly refuses to center `Everlight` to `0`, leaving negative advantages on losing games — **but without a Winning-`Everlight` Self-Imitation (`SIL`) / `ExIt` buffer**, the policy only gets "don't do what lost" (which Diagnosis 1 amplified into entropy inflation) without concrete examples of *what beats* `Everlight`'s beatdown/bridge-spam counters.
- **Architectural & Pretraining Gap (`2.51M` vs `17.4M`):** `Everlight v15` (`128ch` CNN + entity relations + `768` LSTM) was pre-trained on **`252,238` pro replays (`17.8M` actions)** across all `122` cards, whereas our `2.51M` model only ever saw `SearchTeacher(d=0/1)` imitation + `500 ms` (`decision_ticks=10`) cadence. Notice that even in `v15_u293_ema` vs `EL` Hog Mirror, it won `37.5%` despite casting only **`EQ=5, Log=4`** in 24 games — showing clear headroom once RL credit assignment & winning-line distillation are fixed, while flagging `5M–10M` / `Z_2`-equivariant scaling on `TPU v5e-8` if a capacity wall remains after `v16`.

### Diagnosis 4 (P1) — Hard `best_det_min_micro_rate: 0.785` Gate Discarded `u100` & `u225` (`comp=0.807, EL=0.42`)
In [`training/ppo_learner.py:3841-3850`](../training/ppo_learner.py#L3841-L3850), `micro_ok = det_micro_pass_rate >= 0.785` (`22/28`) acted as a hard cliff. At `u225`, the policy hit the highest `DET_EVAL` in the entire `v15` run (**`detS=1.00, detT=0.92, detD1=0.92, detEL=0.42, comp=0.807`**), yet scored `21/28 = 0.750` (`-1` drill below threshold!) and was never saved — locking `best_det.pt` at `u125` (`comp=0.758`). Conversely, `12`-game `DET_EVAL` `Everlight` variance (`u100` `detEL=0.33` → 24g `4.2%`; `u125` `detEL=0.25` → 24g `25.0%`) shows `12` games is too noisy for single-checkpoint selection without `24`-game `Everlight` validation + top-K checkpoint retention.

### Diagnosis 5 (P1) — Context-Dependent `EQ`/`BarbLog` Deficit in `det` vs `sto`
Against `Everlight` Meta (`24g`), `u293_ema sto` cast **`EQ=27, Log=34`** (`16.7%` WR), whereas `u293_ema det` cast **`EQ=14, Log=18`** (`12.5%` WR), and in `EL` Hog Mirror `u293_ema det` cast only **`EQ=5, Log=4`** (`MM=145, Hog=90`). In `micro_tests.py`, `u293_ema det` missed `evo_cannon_barrage_defense` by `0.01` logit (`Cannon` `-2.04` vs `MM` `-2.03`), failed `eq_spell_finish_low_tower` (`EQ P=0.045` vs `Sk 0.672`), and failed `barb_barrel_vs_goblin_barrel` (`EQ 0.680` vs `Log 0.320`). Fixing Diagnosis 1 (`slot`/`tile` uncentered negative PG) + adding targeted `SearchTeacher(d=1)` / winning-`Everlight` `SIL` chunks for spells & Hog Mirror will directly restore deterministic spell prioritization.

### Module Parameter Drift (`u275e → u599e → u100e → u200e → u293e/r`) & `snapshot_pool` Forensics

| Module Group | Params | `275e→599e` | `599e→100e` | `599e→125e` | `599e→200e` | `599e→293e` | `200e→293e` | `r↔e @ 293` | `599e→anc293` | `275e→fbc293` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `card_encoder` | `26,768` | `6.95%` | `3.02%` | `3.38%` | `3.98%` | `4.31%` | `1.44%` | `0.59%` | `0.67%` | `0.00%` |
| `encoders` | `146,716` | `9.65%` | `4.20%` | `4.62%` | `5.55%` | `6.22%` | `2.43%` | `0.99%` | `0.93%` | `0.00%` |
| `hand_slot_enc` | `7,168` | `6.68%` | `3.42%` | `4.07%` | `4.88%` | `4.90%` | `1.83%` | `0.95%` | `0.79%` | `0.00%` |
| `spatial_stem` | `93,120` | `12.15%` | `6.02%` | `6.72%` | `7.66%` | `8.36%` | `3.36%` | `1.42%` | `1.31%` | `0.00%` |
| `blocks` *(ResNet)* | `1,221,120` | `13.86%` | `6.36%` | `7.04%` | `8.45%` | `9.29%` | `3.49%` | `1.45%` | `1.41%` | `0.00%` |
| `pool_proj` | `3,104` | `16.08%` | `7.64%` | `8.53%` | `9.72%` | `10.43%` | `3.74%` | `1.90%` | `1.66%` | `0.00%` |
| `gru` | `689,664` | `14.10%` | `6.03%` | `6.57%` | `7.71%` | `8.44%` | `2.92%` | `1.14%` | `1.31%` | `0.00%` |
| `action_head.type` | `22,276` | `6.62%` | `2.62%` | `2.88%` | `3.24%` | `3.58%` | `1.42%` | `0.61%` | `0.55%` | `0.00%` |
| `action_head.slot` | `51,201` | `12.60%` | `7.89%` | `8.38%` | `9.50%` | **`10.38%`** | `2.91%` | `1.12%` | `1.68%` | `0.00%` |
| `action_head.tile_conv` | `18,881` | `10.44%` | `4.47%` | `4.96%` | `6.30%` | `7.22%` | `2.79%` | `1.12%` | `1.03%` | `0.00%` |
| `action_head.tile_prior` | `2,364` | `4.56%` | `2.07%` | `2.21%` | `2.51%` | `2.62%` | `0.74%` | `0.33%` | `0.43%` | `0.00%` |
| `action_head` *(shared)* | `3,296` | `8.33%` | `3.61%` | `3.96%` | `4.66%` | `5.25%` | `2.10%` | `0.77%` | `0.78%` | `0.00%` |
| `critic_head.v_full` | `49,409` | `17.59%` | `6.79%` | `8.14%` | `9.67%` | **`11.56%`** | `3.16%` | `0.98%` | `1.63%` | `0.00%` |
| `critic_head.v_obs` | `50,049` | `12.97%` | `4.99%` | `5.83%` | `7.34%` | `8.72%` | `2.75%` | `0.85%` | `1.23%` | `0.00%` |
| `critic_head.p_win` | `21,185` | `12.01%` | `4.53%` | `5.05%` | `6.56%` | `7.21%` | `2.17%` | `1.11%` | `1.11%` | `0.00%` |
| `critic_head` *(shared)* | `63,570` | `12.34%` | `3.62%` | `4.15%` | `4.69%` | `5.37%` | `1.40%` | `0.52%` | `0.82%` | `0.00%` |

*(Note: Milestone checkpoints `ckpt_u100.pt` & `ckpt_u200.pt` store `ema_model` via `model_override` (`ppo_learner.py:4006-4010`), so `r↔e` is reported from `latest.pt` (`u293`), confirming tight `0.59–1.90%` lag under `ema_decay=0.990`. Total `snapshot_pool` (`sid=2..13`): **`557 / 1,207 = 46.15%`** snapshot WR (`sid=2: 45.5%, sid=3: 47.5%, sid=4: 44.7%, sid=5: 41.0%, sid=6: 48.5%, sid=7: 51.0%, sid=8: 40.4%, sid=9: 54.2%, sid=10: 51.1%, sid=11: 41.7%, sid=12: 75.0%, sid=13: 57.1%`) — proving authentic, balanced Hog 2.6 EQ self-play.)*

---

## 5. Actionable RL, Policy & Infrastructure Improvement Plan (`v16`)

### Priority 0 (Mandatory Before Next Kaggle Training Round)

1. **Fix Stage-Centered Advantage Normalization & MPS `float64` Bug ([`training/ppo_learner.py:480-584, 2305-2328`](../training/ppo_learner.py#L480-L584)):**
   - Keep `normalize_rollout_advantages` for **global (`type` / `WAIT vs PLAY`) credit assignment**, but **re-center (and optionally scale) advantages within `slot_act_mask` and `tile_act_mask`** (either globally across the rollout over `is_play` / `slot_multi` frames, or via `_masked_norm(mb_adv, mask, tier_ids=None)` inside `_masked_clipped_pg` for `pg_slot` and `pg_tile`, or subtracting rollout `E[adv | slot_act_mask]` / `E[adv | tile_act_mask]` so `E[adv | PLAY] == 0` for conditional card & tile heads while preserving per-tier `Everlight` safety!).
   - Replace `torch.float64` in `normalize_rollout_advantages` with `torch.float32` (or `.cpu().double().to(dev)` when `dev.type == "mps"`), keeping DDP `all_reduce` exact on CUDA and portable on Mac.
   - **Expected Impact:** Immediately eliminates the `+0.16` anti-PLAY PG bias (`pg_loss` returns to `~0.00`), drops `H_tile` (`1.95 → 1.50–1.65`) and `H_slot_multi` (`0.81 → 0.65`), restores deterministic `EQ`/`BarbLog` selection, and closes the `-125` `det-vs-sto` Elo gap.
2. **Replace Stale `SearchTeacher` `bc_aux` With Online Winning-`Everlight` Self-Imitation (`SIL`) + `SearchTeacher(d=1)` Replay:**
   - Stop pulling toward `80%` `SearchTeacher(d=0)` chunks (`bc_aux_loss` climbed to `0.765`). Maintain a compact rolling GPU/CPU replay buffer (e.g., `64–128` chunks) of **won `Everlight` (`opp_tier=3, outcome=1.0`) and won high-tier `self_snapshot` sequences** (weighted toward spells & buildings, plus a `25%` anchor slice of `SearchTeacher(d=1)` tactical chunks for `BarbLog`-vs-`Barrel`/`Musketeer`, `EvoCannon`, `EQ` tower finishes).
   - Release backward anchors: initialize `v16` from **`v15_u293_ema`**, set `anchor_model` to **`v15_u293_ema`** (`bc_kl_coef: 0.015 → 0.003` with `anchor_refresh_interval: 50`), and drop `frozen_bc_kl_coef` from `0.015` (`u275`) → **`0.003 → 0.0`** (or hand off `frozen_bc` to `v15_u125_best` at `0.005 → 0.001`).
3. **Flatten Late LR Schedule & Seed `snapshot_pool` With `v15` Leaders:**
   - Use cosine **`lr: 1.0e-4 → 5.0e-5`** (`350` updates) so `approx_kl` stays in the healthy `0.0008–0.0015` band throughout Phase 2B rather than freezing below `5e-5`.
   - Seed `snapshot_seed_checkpoints` with `[v14b_u599_ema, v15_u125_best, v15_u293_ema]` so `self_snapshot` (`0.20`) starts at `1650`-Elo mirror strength.

### Priority 1 (Eval Gating, `Everlight` Credit Assignment, & Parallel `TPU v5e-8` Track)

4. **Soften `best_det` Micro Gate & Expand `DET_EVAL` `Everlight` Sample (`eval/gauntlet.py` + `training/ppo_learner.py:3841-3850`):**
   - Replace the hard `det_micro_pass_rate >= 0.785` cutoff with a **smooth penalty** (`composite_score` already weights `micro` `20%`; deduct `-0.10` if `micro < 0.75` rather than dropping `comp=0.807, EL=0.42` checkpoints like `u225`), save `best_el.pt` separately on `det_wr_everlight` (`24` fixed-seed `Everlight` episodes every `25` updates, `~25s` on T4), and retain top-3 checkpoints by `comp`.
5. **Prevent `v_full` `opp_tier=3` Over-Absorption & Tune `Everlight` Curriculum:**
   - Ablate masking/zeroing `opp_tier` or `beta_hp: 0.35 → 0.25` in late Phase 2B so terminal win/loss (`±1.0`) carries stronger relative GAE weight on `Everlight` trajectories (`everlight: 0.35` steady or `0.35 → 0.45` with `everlight_sample: false`, `search_d1: 0.15`, `self_snapshot: 0.20`, `search_d0: 0.10`, `scripted: 0.05–0.10`, `random: 0.05`).
6. **Parallel `TPU v5e-8` Track (`20 h/wk` Separate Quota) for `ExIt` / Clean-Room Multi-Deck Opponent & Architecture Scaling:**
   - Per [`implementation_plan.md`](implementation_plan.md), if `v16` (after fixing P0-1..3) still plateaus below `40–45%` vs `Everlight v15` Meta on `2× T4`, the bottleneck is **`2.51M` capacity + lack of `SearchTeacher` / `ExIt` anti-meta data** rather than `v15`'s PPO mechanics. Run the `TPU v5e-8` track in parallel to: (a) train the Clean-Room Multi-Deck Opponent (`25` meta decks), (b) run `search/rollout_search.py` `ExIt` distillation over losing `Everlight` positions, and (c) benchmark a `5M–10M` or exact `Z_2`-equivariant Backbone A in `BF16`.

### Summary `v14b → v15 → Proposed v16` Diff Table

| Parameter / Mechanism | `v14b` (`u276–599`) | `v15` (`u1–293`) | Proposed `v16` (`u1–350` from `v15_u293_ema`) | Target Effect |
| :--- | :---: | :---: | :--- | :--- |
| **`slot` / `tile` Adv Normalization** | Per-512f microbatch (`normalize_adv=True`) | Global all-valid only (`normalize_adv=False`, `-0.107` SM bias!) | **Global rollout norm for `type` + stage-centered `adv` on `slot_act_mask` & `tile_act_mask` (`float32` MPS-safe)** | Eliminates `+0.16` anti-PLAY PG bias & restores `det` spells |
| **`bc_aux` / Imitation Source** | `128` static `d0` chunks (`0.025`) | `128` `d0` + `32` `d1` static chunks (`0.025→0.010`, rose to `0.765`) | **Online Winning-`Everlight` / Mirror `SIL` buffer (`65%`) + targeted `d1` tactical drills (`35%`), `0.015→0.005`** | Replaces stale `d0` pull with real `Everlight`-beating lines |
| **Init / Anchor / `frozen_bc`** | `bc_init`, `fbc=bc_init (.025)` | `init=u599`, `anc=u599 (.02→.005)`, `fbc=u275 (.015→.005)` | **`init=u293_ema`, `anc=u293_ema (.015→.003, ref@50)`, `fbc=u125_best (.005→.000)`** | Unlocks adaptation past `u599` ceiling while guarding micro |
| **LR & Entropy Schedule** | `3e-4 → 3e-5` (`u599=3.0e-5`) | `1.2e-4 → 3.5e-5` (`400u`, `u293=4.9e-5`) | **`1.0e-4 → 5.0e-5` (`350u`), `ent_coef: .004→.001`, `ent_tl: 0.0005`** | Keeps `approx_kl ~0.001` & tightens `H_tile ~1.55` |
| **`DET_EVAL` & `best_det` Gate** | `seed=20k+u`, no EL, no micro gate | `seed=20k`, `12g` EL, hard `micro>=0.785` (dropped `u225`!) | **`24g` fixed-seed EL (`best_el.pt` + `best_det.pt`), soft micro penalty, top-3 retention** | Captures peak `Everlight` checkpoints (`>=0.42`) cleanly |
| **Curriculum & Wall Cap** | `EL 0.10→0.25`, `600m` | `EL 0.30→0.35`, `SF 0.25`, `570m` | **`EL 0.35→0.45`, `SF 0.20` (`[u599, u125, u293]`), `d1 0.15`, `570m`** | Focuses `60–65%` of rollouts on `EL` + top-Elo mirror |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Patch Stage-Centered Adv Norm + SIL/Anchor Release + `best_el` Gate & Continue (`v16` `u1 → u350` from `v15_u293_ema`) [RECOMMENDED]** | `v15_u293_ema` (`1650.3 det` Elo, `36-0` vs `d=1`, `62.5%` H2H vs `v14b`, `37.5%` vs `EL` Hog mirror, `mir_tv=0.0928`, `raw_sl=+0.36`, `Brier 0.12–0.21`) | **~9.5 h** (`1` Kaggle 2× T4 session) | **Highest-ROI immediate step:** Preserves `25.85 h` of cumulative mastery (`v14/v14b` `16.34h` + `v15` `9.51h` — `+208` Elo and `+8.3 pp` `EL` mirror gained in `v15`), immediately removes the P0 `+0.16` anti-PLAY gradient bug (`adv_diag.json`) and stale `d0` `bc_aux` ceiling, adds winning-`Everlight` `SIL`, and cleanly tests how high `2.51M` climbs vs `Everlight` Meta once RL credit assignment is unbiased. |
| **Option B: Start Completely Fresh (`upd 0 → 600` from `bc_init`)** | Fresh `bc_init` (`u0`) | **~17–19 h** (`2` Kaggle sessions) | **Unnecessary waste of ~26 h of T4 quota:** `v15_u293_ema` has zero structural damage (no logit collapse, `<0.10` mirror TV, `0.00%` `@10` freeze, all-time high `1650.3` Elo and `67%` H2H dominance). Only warranted for a **new backbone architecture** (`5M–10M` or `Z_2`-equivariant on `TPU v5e-8`). |
| **Option C: Naive `--resume` of `v15 u293` (`u293 → u400`) Without Patches** | `v15` `latest.pt` (`u293`) | **~3.5 h** | **Guaranteed plateau:** `lr` is already `4.9e-5 → 3.5e-5` (`approx_kl=0.00024`), uncentered `slot/tile` PG will keep pushing `policy_loss` `+0.05..+0.30` and starving `EQ`/`Log`, and `bc_aux=0.74` will keep fighting RL. |
| **Option D: Staged `TPU v5e-8` Track (Container Probe Now; Multi-Deck BC + `ExIt` / `5M–10M` `Z_2` Scaling on `v3.1` + `261210`)** | Separate `20 h/wk` TPU quota | **~9 h** (parallel, \$0 T4 cost) | **Stage behind `v3.1` readiness:** Run container probes while `v16` trains on T4, **but hold fresh TPU Multi-Deck / `ExIt` / larger-`Z_2` training until `ObsEncoder v3.1` (`tower_troop_obs_design.md`) + `17.456.261210` (Evo AQ, Barbarian King, tower troops) lands**, avoiding a double retrain a week later. |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh: DO NOT restart from `upd 0` and DO NOT naively `--resume` `v15 u293`. Launch a patched `v16` Phase-2B Continuation (`u1 → u350`, ~9.5h on `2× T4`) warm-started from `v15_u293_ema` on `v3.0` + `17.456.261206` (Option A), build `vocab_names` remapping + `ObsEncoder v3.1` locally while `v16` runs, and stage `v17` + the `TPU v5e-8` track (Option D) onto `v3.1` + `17.456.261210`.**
2. **Ordered Next Steps:**
   1. **Implement P0/P1 `v16` Patches on `v3.0` + `17.456.261206` (`training/ppo_learner.py`, `eval/gauntlet.py`, `configs/phase2b_hog26_2p4m.yaml`):**
      - Stage-center advantages over `slot_act_mask` and `tile_act_mask` (with `float32` MPS-safe `normalize_rollout_advantages`).
      - Add an online Winning-`Everlight`/Mirror `SIL` chunk buffer alongside targeted `d1` micro chunks, replacing static `SearchTeacher(d=0)` `bc_aux`.
      - Warm-start `init=v15_u293_ema`, `anchor=v15_u293_ema` (`0.015 → 0.003`, `refresh=50`), `frozen_bc=v15_u125_best` (`0.005 → 0.000`), flatten `lr: 1.0e-4 → 5.0e-5` (`350u`), soften `best_det` micro gate + add `24g` `best_el.pt`, and seed `[v14b_u599_ema, v15_u125_best, v15_u293_ema]`. Keep `v16` on `v3.0` + `17.456.261206` so RL fixes are unconfounded by vocab shifts or new obs branches (optionally refreshing `izyghk/crforge-prebuilt-17456` with `983fe22` JARs + existing `17.456.261206` tables).
   2. **Local Verification (`~5 min`):** Run `pytest tests/ -v`, `ruff check`, and a 3-update `adv_diag` verification confirming `pg_slot ≈ 0`, `pg_tile ≈ 0`, `policy_loss` centered near `0` (not `+0.15`), and `MPS` + `CPU` parity.
   3. **Launch `v16` on Kaggle `2× T4` (`u1 → u350`, `max_wall_minutes: 570.0`):** Audit `u150`, `u250`, and `u350` against targets: **`>= 35–45%` WR vs `Everlight v15` Meta**, **`>= 45–50%` vs `Everlight v15` Hog Mirror**, **`>= 24/28` micro-tests**, `det-vs-sto < 5 pp`, and `Everlight` Brier `< 0.18`.
   4. **Bridge Step While `v16` Runs — Portability, `ObsEncoder v3.1`, & `261210` Deck Expansion:**
      - Implement **name-keyed `vocab_names` checkpoint remapping** for `CardDualEncoder` (`id_embedding` + `card_stats`) so checkpoints migrate cleanly across `17.456.261206 → 17.456.261210` and future simulators (Null's Royale).
      - Implement simulator-agnostic **`ObsEncoder v3.1`** per [`tower_troop_obs_design.md`](tower_troop_obs_design.md): canonical `TowerTroopObs` contract (`archetype_id` + 11-dim physics/stats), Tier-1 `TowerResourceTracker` in [`sim/fog_of_war.py`](../sim/fog_of_war.py) (Dagger Duchess daggers + Royal Chef cook timer), zero-init `TowerContextEncoder` residual branch + spatial tower resource overlay (`KL == 0` at warm-start), Critic `V_full` exact counters, and [`features/mirror.py`](../features/mirror.py) `L↔R` princess swaps.
      - Expand [`sim/deck_pool.py`](../sim/deck_pool.py) with **Evo Archer Queen**, **Barbarian King**, and **Cannoneer / Dagger Duchess / Royal Chef** opponents, and repackage Kaggle's prebuilt dataset with `crforge` `983fe22` + `17.456.261210`.
   5. **Post-`v16` Follow-Up (`v17` & Parallel `TPU v5e-8` Track on `v3.1` + `17.456.261210`):**
      - Warm-start **`v17` (`2× T4`)** from `v16_ema` via name-keyed remap + zero-init `v3.1` with `15–25%` Cannoneer/Duchess/Chef & Evo AQ/Barbarian King opponents + observability dropout (`is_exact` / `known`) for Null's Royale transfer.
      - Launch the `TPU v5e-8` pipeline ([`implementation_plan.md`](implementation_plan.md)) — Clean-Room Multi-Deck BC + `SearchTeacher(d=1)` `ExIt` + `5M–10M` / `Z_2` scaling — **directly on `v3.1` + `17.456.261210`** once the bridge step is verified (keeping only quick `TpuV5E8` container/dependency probes earlier).

### Post-Audit Addendum (`2026-12-15`): `crforge 983fe22`, `17.456.261210` Vocab Shift, & `ObsEncoder v3.1` Assessment

- **Simulator Upgrade Completed (`7e0a30f → 983fe22`):** `third_party/crforge` was updated and rebuilt (`:env:installDist` + `~/.crforge/tables/17.456.261210/`, recorded in [`third_party/SOURCES.md`](../third_party/SOURCES.md)). Live `VectorBattle` verification confirmed **`fault=0`** on both `17.456.261206` and `17.456.261210` for **Evo Archer Queen** (`played=4, evo_form=2, ab_used=4`, spawning `ArcherQueen`, `ArcherQueen_EV1`, `ArcherQueen_EV1_Ranger`), **Barbarian King** (`played=3, ab_used=2`, rage quest + pull ability), and **all 4 tower troops** (`King_PrincessTowers`, `King_CannonTowers`, `King_KnifeTowers`, `King_ChefTowers`). Full repository suite passed (**`58 passed`**, `0` failures/skips).
- **Why `DEFAULT_DATA_VERSION` Remains `17.456.261206` for `v16`:** Comparing `17.456.261206` (`1,672` vocab rows) vs. `17.456.261210` (`1,677` rows) revealed **5 added rows** (`Cannon_EV1_barrage_flight_aeo_*`, `Earthquake_crazy3_tornado_aeo`, `buffed_bola`) that **shifted `1,382` vocabulary IDs** (e.g. `HogRider 826→830`, `Firecracker 543→547`, `Skeletons 1384→1388`, `ElectroSpirit 412→416`, `Earthquake 382→385`, `MightyMiner 1012→1016`). Because `crforge` `983fe22` retains backwards compatibility (`compatible=17.456.261206 17.456.261210`), keeping [`sim/jvm_utils.py`](../sim/jvm_utils.py#L9) on `17.456.261206` protects `v15_u293_ema` and `v16` from silent ID corruption until name-keyed `vocab_names` checkpoint remapping lands in the bridge step.
- **Why `v16` Is Unchanged vs. Why TPU & `v17` Shift:** `Everlight v15` and all `24` `META_OPPONENT_DECKS` currently use `King_PrincessTowers` without Evo AQ or Barbarian King, so `v15`'s Meta plateau (`12.5–25.0%`) stems purely from Diagnoses 1–4 rather than tower-troop blindness. Running `v16` on `v3.0` + `17.456.261206` isolates those RL fixes cleanly, while deferring **fresh `TPU v5e-8` training** onto `v3.1` + `17.456.261210` avoids training a throwaway `v3.0` multi-deck model right before adding [`tower_troop_obs_design.md`](tower_troop_obs_design.md)'s Cannoneer/Dagger Duchess/Royal Chef inputs.
