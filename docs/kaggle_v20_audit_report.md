# RoyaleEngine Kaggle `phase2b_hog26_2p4m_v20` (`u1 → u279`) Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-23  
**Audited Run:** `phase2b_hog26_2p4m_v20` (single-session Kaggle `2× Tesla T4 DDP` run `u1 → u279`, git commit `19861c0`, config [`configs/phase2b_hog26_2p4m.yaml`](../configs/phase2b_hog26_2p4m.yaml), executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json); **`41,403.25 s` [`11.50 h`] learner wall time**, `42,210.6 s` kernel log time, ending cleanly via graceful `max_wall_minutes=690.0` stop at **`upd=279/350`** with **`KernelWorkerStatus.COMPLETE`**)  
**Verified Artifacts (`runs/phase2b_hog26_2p4m_v20/`):**
- `kaggle_phase2b_hog26_2p4m_v20.yaml` (`d0b949254bc2b22f` — `0.01 MB`)
- `kaggle_u1_u279.log` (`aa4f352b97a2be7a` — `0.78 MB`, `11,940` lines)
- `metrics.jsonl` (`b7479c53b6002026` — `0.39 MB`, `279` unique monotonic rows `u1..u279`)
- `bc_aux_chunks_v20.pt` (`fd2d10f19a2140d8` — `65.29 MB`, `64` chunks = `25` micro-drill chunks + `24` `el_relabel` [`SearchTeacher(d=1)`] chunks + `15` static `d0/d1` chunks; `985` valid frames post-burn-in, `137` play frames, `36` spell frames = `26.3%`, `38` wincon/bldg frames, `16` ability frames)
- `sil_chunks.pt` (`b21725a8b61d855a` — `130.75 MB`, `80` `everlight` + `48` `mirror` advantage/probability-gated online SIL chunks)
- `best_det.pt` (`f36aa7d401b2923e`, `101.06 MB`, `u100`, `947,970` steps, `ema=c28384d16fa0daca`, `raw=c28384d16fa0daca`, `anc=5093d392a2d5c2f4`, `9` snaps)
- `best_el.pt` (`a0a3f234413cacf2`, `101.05 MB`, `u100`, `947,970` steps — cross-verified identical `raw`, `ema`, and `anchor` hashes to `best_det.pt`)
- `top_det_u75.pt` (`3f5e33470568405a`, `96.23 MB`, `u75`, `711,036` steps, `ema=bfb7f32ef1f5b804`, `raw=bfb7f32ef1f5b804`, `anc=5093d392a2d5c2f4`, `8` snaps)
- `top_det_u100.pt` (`f40fcb1eba5a2842`, `101.06 MB`, `u100`, `947,970` steps — cross-verified identical `raw`, `ema`, and `anchor` hashes to `best_det.pt`)
- `ckpt_u100.pt` (`7ccc7e0396dbc69b`, `101.06 MB`, `u100`, `947,970` steps, `ema=c28384d16fa0daca`, `raw=c28384d16fa0daca`, `anc=b1319c66a787940e`, `9` snaps — identical `ema`/`raw` weights to `best_det.pt`)
- `ckpt_u200.pt` (`6db07b40a324f2b4`, `115.55 MB`, `u200`, `1,897,724` steps, `ema=a3b900c0405489b5`, `raw=a3b900c0405489b5`, `anc=d370c3d8f8fcdade`, `12` snaps)
- `top_det_u275.pt` (`29f6bf7f4055c08c`, `115.55 MB`, `u275`, `2,609,082` steps, `ema=238ffbc3e6a30a39`, `raw=238ffbc3e6a30a39`, `anc=40a42ecac97c5cd1`, `12` snaps)
- `latest.pt` (`fb3249b34b50c8a1`, `115.51 MB`, `u279`, `2,647,221` steps, `ema=dcdc242441b8c56e`, `raw=3d4d7155c71e4a11`, `anc=40a42ecac97c5cd1`, `12` snaps)  
**Comparison Baselines:** [`phase2b_hog26_2p4m_v19`](kaggle_v19_audit_report.md) (`v19_u280_ema`: `25.0% det / 33.3% sto / 12.5% mir` [old flat mirror avg] → `16.7% mir` [factored mirror avg] `EL` Meta on `s19k`, `50.0%` `EL` Hog Mirror [`62.5%` at `u50`], `1666.7 sto` Elo, `24/28` micro), [`phase2b_hog26_2p4m_v18`](kaggle_v18_audit_report.md) (`v18_u350_ema`), [`phase2b_hog26_2p4m_v17`](kaggle_v17_audit_report.md) (`v17_u272_ema`), [`phase2b_hog26_2p4m_v16`](kaggle_v16_audit_report.md) (`v16_u100_best`), [`phase2b_hog26_2p4m_v15`](kaggle_v15_audit_report.md) (`v15_u293_ema`), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A/2B Backbone A `DilatedResNetGRU` (`2,512,356` total parameters, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2× Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span & Stability:** `279` updates · `2,647,221` env steps · `41,403.25 s` (`11.50 h`) · **`63.94` effective decisions/s** · `6,881` episodes (`3,293W / 3,587L / 1D / 0T / 0F` = `47.86%` training WR under `42%` `Everlight` + `36%` `self_snapshot` mix, **`0` faults**, `0` truncations) · `6,486 / 76,666` (`8.46%`) intra-window chaining.

---

## Executive Summary

**Overall Verdict:** `v20` (`19861c0`) executed cleanly for `279` updates (`11.50 h`) with **zero faults, zero truncations, zero positive `policy_loss` updates (`0/279`), zero clean `@10` freezes across all `12` Kaggle `DET_EVAL`s and every local benchmark, complete elimination of `raw_sl_mean` drift (`+0.55 → -0.06 ± 1.63`), new all-time records in training `Everlight` WR (`0.2206` mean, `0.34` peak at `u222`), total training WR (`47.86%`), Anchored Gauntlet Elo (`1872.4` via `latest_ema mir` with `100% R / 100% S / 95.8% D0 / 100% D1`!), and overwhelming H2H Hog 2.6 EQ Mirror dominance over every prior champion (`16-7 det / 17-7 sto / 16-7 mir` vs `v19_u280_ema`, `15-8` vs `v18_u350_ema`, `13-5` vs `v17_u272_ema`, `20-4` vs `v15_u293_ema`).** Nevertheless, **`v20` still failed the `>= 45–50%` `Everlight` Meta exit gate (`33.3%` peak at `ckpt_u200_ema_det`; decaying by `u279` to `16.7% det / 29.2% sto / 16.7% mir` on `s19k` and `0.25 det / 0.33 raw` on `s20k`), regressed sharply in `Everlight` Hog Mirror (`50.0–62.5%` in `v19` → `20.8–33.3%` in `v20`), regressed in Micro-Tests (`24/28 → 22/28 det / 23/28 mir`), and burned `370.7 s` on heuristic `el_relabel` (`u279/350` wall-stop).** Crucially, `v20` proved two decisive structural findings: (1) periodic `SearchTeacher(d=1)` relabeling on `Everlight` losses (`el_relabel`) **actively poisoned `bc_aux`**, doubling `AB0` ability spam (`3.8 → 6.9/g`) while starving spells (`Earthquake` fell to `1.8%` of `everlight_sil`), and (2) **five consecutive generations (`v16 → v20`, `~80+` T4 hours) on the `2.51M` `v3.0` backbone have hit a multi-matchup capacity & heuristic-teacher ceiling**, while the parallel `TPU v5e-8` `ObsEncoder v3.1` + `Z_2` `ExIt` kernel actually obtained a TPU slot and crashed at `68.4 s` solely from a 1-line missing `gymnasium` dependency in [`scripts/kaggle_tpu_kernel/train_tpu_exit.py`](../scripts/kaggle_tpu_kernel/train_tpu_exit.py#L173-L185).

### Key Breakthroughs in `v20` (`u1 → u279`)
1. **Factored Mirror Averaging Unlocked `1872.4` All-Time Gauntlet Elo & Ended `mir` Collapse:**
   - Replacing `2,307`-way flat probability averaging in [`_greedy_actions_with_mirror_avg`](../eval/gauntlet.py#L75-L120) with per-head factored averaging (`_factored_mirror_avg_probs`) lifted **`v20_latest_ema mir` to `1872.4` Elo** (`100% R / 100% S / 95.8% D0 / 100% D1`, `p_win` Brier `0.1557/0.1574/0.1086`), `ckpt_u200_ema mir` to `1746.7` Elo, `top_det_u75_ema det` to `1746.7` Elo, and `latest_raw det` to `1703.3` Elo — all beating `v19`'s `1666.7` ceiling. On `s19k` `EL` Meta, `v20_latest_ema mir` matched `det` (`16.7% == 16.7%`, casting *more* spells `7/10` vs `5/6`) instead of collapsing `-12.5 pp` below `det`.
2. **All-Time Training `Everlight` WR (`0.2206` Mean, `0.34` Peak) & `0%` Clean `@10` Freezes Maintained:**
   - Training `wr100_everlight` jumped `+25%` relative over `v19` (`0.1759 → 0.2206`, peaking at **`0.34`** at `u222`), overall training WR rose `42.62% → 47.86%`, `raw_sl_mean` drift centered cleanly (`+0.55 → -0.06 ± 1.63`), and **`w10_clean = [0, 0]` (`0.0%`)** held across all `12` Kaggle `DET_EVAL`s and every local Gauntlet and Everlight eval.
3. **Mid-Run `u200` Peak (`33.3%` `EL` Meta) & Overwhelming H2H Mirror Supremacy:**
   - `v20_ckpt_u200_ema` hit `33.3%` (`8-16-0, cd=-0.750, EQ/Log=9/11`) on `s19k` `EL` Meta and `1746.7` Gauntlet Elo (`mir`), while `v20_latest_ema` crushed every prior generation in 24-game H2H Hog 2.6 EQ Mirror (`s15k`): **`16-7-0-1` (`69.57% sr`) `det`**, **`17-7-0-0` (`70.83% sr`) `sto`**, and **`16-7-0-1` (`69.57% sr`) `mir` vs `v19_u280_ema`**; **`15-8-0-1` (`65.22% sr`) vs `v18_u350_ema`**; **`13-5-0-6` (`72.22% sr`) vs `v17_u272_ema`**; and **`20-4-0-0` (`83.33% sr, +1.00 cd`) vs `v15_u293_ema`**.

### Why `v20` Still Missed the `Everlight` Meta Exit Gate
1. **P0-1 — `el_relabel` (`SearchTeacher(d=1)`) Poisoned `bc_aux`, Doubled `AB0` Spam (`3.8 → 6.9/g`), & Regressed Micro-Tests (`24/28 → 22/28`):** Every `50` updates (`u0..u250`), `el_relabel` generated `24` `SearchTeacher(d=1)` chunks on losing `EL` episodes (`71` plays containing only **`6` spells [`8.5%`] vs `13` ability activations [`18.3%`]**, and evicting `24` static spell-rich `d0/d1` chunks so `bc_aux` spells fell `59 → 36`, `Earthquake 28 → 14`). Worse, `SearchTeacher(d=1)` is much weaker than the `v19/v20` policy, so `bc_aux` `w_tile_nll` stayed at `3.510` (`30.66% p_tile<0.01`, `spell_slot_nll=2.684`), `ab/g` nearly doubled (`3.8 → 6.9/g` in `s19k` Meta with destructive double-`AB0` plays), and `eq_hit_cannon_and_tower` + `evo_cannon_barrage_defense` regressed (`24/28 → 22/28 det / 23/28 mir`).
2. **P0-2 — `everlight_sil` `Earthquake` Extinction (`4/223 = 1.8%`) & Late-Run (`u200 → u279`) Self-Play Overfitting Collapse:** Pooling `BarbLog` (`16`) and `Earthquake` (`4`) under `bc_aux_sil_spell_quota=0.25` let `BarbLog` fill the `20`-chunk shield while **`Earthquake` collapsed to `4/223` (`1.8%`)** in `everlight_sil` and hit the lowest shared-probe logit of any card (`-0.83`). After `u200`, `self_snapshot=0.36` pulled `v20` toward winning Hog mirrors (`20-4` vs `v15`) while **collapsing `Live300 det EQ/Log` (`17/19 → 8/10`), `s19k` `EL` Meta `det` (`33.3% → 16.7%`, whereas `sto` stayed `29.2%` with `16/31 EQ/Log`!), and `EL` Hog Mirror (`v19`'s `50–62.5%` → `20.8%` with `0/3 EQ/Log`!)** — confirmed directly by `v20_u200_ema` beating `v20_latest_ema` `13-10` (`56.5% sr`) in H2H!
3. **P1-1 — Opening Discipline Unchanged (`15/24` `MightyMiner` at `7.5s / 8.68 elx`) & Chaining Halved (`12.96% → 8.46%`):** Raising `high_elixir_play_min_elixir` to `0.985` barely delayed openings (`139.2 → 150.4` ticks), leaving `MightyMiner` at `+2.07` centered slot logit (`P=0.598`) and `15/24` stereotyped openings, while intra-window chaining fell `13.4% → 6.1%`.
4. **P1-2 — `p_win` Brier Regressed (`EL` `0.141 → 0.191`) & `mir_tv_tile = 0.1213 > 0.10`:** Lowering `everlight_sample_prob` (`0.50 → 0.25`) degraded `EL` `p_win` Brier (`0.1410 → 0.1912`, overconfident `0.412` mean vs `16.7%` WR), and spatial mirror TV on the `v20` probe trace rose above `0.10` (`0.1213`).
5. **P0-3 (Structural Wall) — Five Generations at `2.51M`, Own-Cycle Blindness & TPU `gymnasium` Bug:** Across `v16 → v20`, `2.51M` `v3.0` on-policy PPO has never cleared `>= 45–50%` vs `17.4M` `Everlight v15` (`15/24` `s19k` decks lost in both `v19` and `v20`, `5 W→L` regressions offsetting `3 L→W` gains). In addition to capacity, `v3.0` exposed only an unordered `queue_mean` + `next_id` with no per-card `cards_until_hand` cycle counter (now implemented post-`v20` via FoW-compliant `SelfCycleTracker` + `self_cycle_enc`/`self_cycle_proj`). Breaking `>= 50%` requires **fixing `gymnasium` in the `TPU v5e-8` `ObsEncoder v3.1` + `Z_2` + self-cycle kernel** (`6.21M` `scaled_tpu_v31`, expandable to `~8M–10M`) and replacing heuristic `SearchTeacher(d=1)` relabeling with **neural `v_full + p_win` lookahead `ExIt` (plus optional full-episode `Everlight` trajectories) + PFSP over Meta decks**.

### `v16 → v17 → v18 → v19 → v20` Exit-Gate Scorecard

| Exit Gate (`v20` Phase 2B) | Target | `v16_u100` (`det/mir`) | `v17_u272` (`det/sto/mir`) | `v18_u350` (`det/sto/mir`) | `v19_u280` (`det/sto/mir`) | `v20_u100_best` (`det/mir`) | `v20_u200_ema` (`det/mir`) | `v20_u275` (`det`) | `v20_u279_raw` (`det`) | `v20_u279_ema` (`det/sto/mir`) | Status (`v20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `95.8 / 100%` | `100 / 100 / 100%` | `100 / 100 / 100%` | `100 / 100 / 100%` | `100 / 100%` | `100 / 100%` | `100.0%` | `95.8%` | **`100 / 100 / 100%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `66.7 / 79.2%` | `70.8 / 62.5 / 70.8%` | `83.3 / 79.2 / 83.3%` | `79.2 / 87.5 / 79.2%` | `75.0 / 83.3%` | `83.3 / 91.7%` | `87.5%` | `87.5%` | `91.7 / 79.2 /` **`100.0%`** | **PASS (100% `mir`)** |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `91.7 / 91.7%` | `100 / 91.7 / 95.8%` | `91.7 / 87.5 / 95.8%` | `91.7 / 91.7 / 95.8%` | `83.3 / 87.5%` | `91.7 /` **`95.8%`** | `91.7%` | **`100.0%`** | `79.2 / 87.5 /` **`95.8%`** | **PASS (all modes)** |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | `100 / 91.7%` | `100 / 91.7 / 100%` | `91.7 / 100 / 100%` | `100 / 100 / 100%` | `100 / 100%` | `100 / 100%` | **`100.0%`** | **`100.0%`** | `91.7 /` **`100 / 100%`** | **PASS (`100%` `sto/mir`)** |
| **Anchored Gauntlet Elo** | climb | `1515.4 / 1580.9` | `1606.6 / 1496.3 / 1580.9` | `1606.6 / 1580.9 / 1666.7` | `1606.6 / 1666.7 / 1634.9` | `1535.7 / 1606.6` | `1634.9 / 1746.7` | `1666.7` | `1703.3` | `1580.9 / 1580.9 /` **`1872.4`** | **ALL-TIME RECORD (`1872.4 mir`)** |
| **vs `Everlight v15` Meta (24g, `s=19k`)** | `>= 45–50%` | `25.0 / 33.3%` | `37.5 / 16.7 / 8.3%` | `16.7%` *(paired)* | `25.0 / 33.3 / 16.7%*` | `8.3%` *(det)* | **`33.3%`** `(det)` | — | `29.2%` | `16.7 /` **`29.2`** `/ 16.7%` | **GAP (`u200=33.3%`, late `det` fell)** |
| **vs `Everlight v15` Hog Mirror (24g)** | `>= 45–50%` | `41.7%` (`mir`) | `41.7%` | `33.3%` | **`50.0%`** *(`u50 62.5%`)* | `33.3%` `(det)` | — | — | — | `20.8%` `(det)` | **REGRESSED (`-29.2 pp` vs `v19`)** |
| **H2H Mirror vs Prior Champions (`s15k`)** | `>= 50%` | `47.6%` vs `v15` | `50/55%` vs `v15` | `76/81%` vs `v15` | `60.9%` vs `v18`, `65%` vs `v17` | `61.9%` vs `v19` | **`56.5%`** vs `v20_u279` | — | — | **`69.6/70.8/69.6%`** vs `v19` · **`65.2%`** `v18` · **`72.2%`** `v17` · **`83.3%`** `v15` | **ALL-TIME H2H RECORD** |
| **Det-vs-Sto / Mir Parity (`EL` `s19k`)** | `< 5.0 pp` | `-8.3 pp` | `+20.8 / +29.2 pp` | `+4.2 / +8.3 pp` | `-8.3 / +8.3 pp*` | — | — | — | — | `-12.5 /` **`0.0 pp`** (`mir==det`) | **PARITY (`mir==det`), `sto +12.5 pp`** |
| **High-Elixir Freeze (`@10` clean / raw)** | `< 2.0%` | `100%` (`5/5`) | `85.7%` (`6/7`) | `92.1%` (`35/38`) | `0/0 (0.0%)` | **`0/0 (0.0%)`** | **`0/0 (0.0%)`** | **`0/0`** | **`0/0`** | **`0/0 (0.0%)`** | **PASS (`0.0%` clean)** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `21 / 28` | `21 / 22 / 22` | `22 / 24 / 22` | **`24 / 24 / 24`** | `22 / 22 / 22` | `23 / 21 / 23` | `22 / 22 / 23` | `22 / 22 / 22` | `22 / 21 / 23` | **REGRESSED (`-2` `det`, `-1` `mir`)** |
| **Card Balance (`Hog/EQ/Log` / 300 `det`)** | balanced | `30 / 5 / 1` | `29 / 14 / 4` | `26 / 19 / 18` | `26 / 12 / 11` *(v20 probe)* | **`29 / 17 / 24`** | **`32 / 17 / 19`** | `26 / 10 / 13` | `27 / 6 / 8` | `29 /` **`8 / 10`** *(EL `5/6`)* | **STARVED LATE (`u100/u200` good → collapsed)** |
| **Symmetry (`mir_tv_tl`, probe `s7777`)** | `< 0.10` | — | — | — | `0.1243` *(v20 trace)* | **`0.1172`** | `0.1249` | `0.1203` | `0.1309` | `0.1213` | **GAP (`>0.10` on `v20` probe trace)** |
| **`p_win` Brier (`S / D0 / D1` · `EL det`)** | `< 0.18` | `.235/.137/— · .278` | `.137/.131/.106 · .208` | `.126/.152/.080 · .191` | `.195/.228/.189 ·` **`.141`** | `.181/.150/.116 · .225` | `.179/.151/.159 · .223` | `.222/.183/.130` | `.186/.203/.126 · .207` | `.213/.195/.131 · .191` | **MIXED (`D1` good, `S/D0/EL > 0.18`)** |

*(Note: `v19_u280_ema mir` on `s19k` was re-evaluated under `v20`'s factored `_greedy_actions_with_mirror_avg` [`4-20-0 = 16.7%` vs `12.5%` under `v19`'s old flat averaging]; `v19_u280_ema` `Live300` [`26/12/11`] and `mir_tv_tl` [`0.1243`] were re-measured on the `v20_latest_ema`-driven shared probe trace for exact pairing.)*

---

## 1. Operational Timeline, `el_relabel` Overhead, Throughput & TPU Track Diagnosis

### 1.1 Single-Session Execution Timeline (`u1 → u279`, `2× Tesla T4 DDP`)

| Kernel / Wall Time | Event / Telemetry |
| :---: | :--- |
| `35.6 s` | Detected `2 × Tesla T4` GPUs (`CPUs=4`), `24` local envs/rank (`4,608` frames/rank, `max_frames_per_microbatch=512`), `resume=True`. |
| `49.8 s` | Hydrated `v19 → v20` seeds (`init=v19/latest.pt` [`2,654,546` steps, `ema=True`, `soup_alpha=0.00`], `frozen_bc=v15_u293`, `5` snaps: `v15_u293, v17_u272, v18_u350, v19_u50, v19_u280`). |
| `74.9 s` | Pre-started `Everlight` batch server (`cuda:0`, `v15-general-il100-kl5e-2-v80.pt`) before JVM/DDP init. |
| `92.4 s` | Loaded `v19` `latest.pt (ema=True)` cleanly (`u0`). |
| `238.1 s` | Built initial `bc_aux_chunks_v20.pt`: `57` chunks (`117` play frames, `41` spell frames = `35.0%`, `9` ability frames). |
| `308.2 s` | **`[PPO] el_relabel bc_aux upd=0`:** `losses=3/8`, added `24` relabeled chunks (`total_aux=64`, `65.4 s`). |
| `u25` (`3,865.8 s`) | `[DET_EVAL]` `detS=0.79, detT=0.92, detD1=1.00, detEL=0.29, rawEL=0.12, micro=0.86, w10_cln=0.000, comp=0.776`. |
| `u50` (`7,401.9–7,461.6 s`) | First `best_det.pt`/`best_el.pt` saved (`comp=0.733, detEL=0.21`), `[ANCHOR_REFRESH] detMean=0.79`, `el_relabel upd=50: losses=7/8 (+24 chunks, 59.7 s)`. |
| `u75` (`11,093.3 s`) | `top_det_u75.pt` saved (`detS=0.92, detT=0.88, detEL=0.25, rawEL=0.38, comp=0.771, w10_cln=0.000`). |
| `u100` (`14,724.4–14,782.6 s`) | **`best_det.pt`, `best_el.pt`, `top_det_u100.pt`, `ckpt_u100.pt` saved** (`detEL=0.38, comp=0.779, w10_cln=0.000`), `[ANCHOR_REFRESH] detMean=0.83`, `el_relabel upd=100: losses=3/8 (+24 chunks, 58.2 s)`. |
| `u150` (`22,244.7–22,308.2 s`) | `[ANCHOR_REFRESH] detMean=0.77`, `el_relabel upd=150: losses=5/8 (+24 chunks, 63.4 s)`. |
| `u200` (`29,794.9–29,856.9 s`) | `ckpt_u200.pt` saved (`detEL=0.33, rawEL=0.33, micro=0.82, w10_cln=0.000`), `[ANCHOR_REFRESH] detMean=0.75`, `el_relabel upd=200: losses=3/8 (+24 chunks, 62.0 s)`. |
| `u250` (`37,393.7–37,455.6 s`) | `[ANCHOR_REFRESH] detMean=0.79`, `el_relabel upd=250: losses=6/8 (+24 chunks, 62.0 s)`. |
| `u275` (`41,175.9 s`) | `top_det_u275.pt` saved (`detS=0.83, detT=0.83, detEL=0.29, comp=0.763, w10_cln=0.000`). |
| `u279` (`42,195.7–42,210.6 s`) | Wall-stop `DET_EVAL` (`detS=0.71, detT=0.88, detEL=0.25, rawEL=0.33, micro=0.82, w10_cln=0.000, comp=0.738`); graceful `max_wall_minutes=690.0` stop saved & synced `latest.pt`, `metrics.jsonl`, `sil_chunks.pt` cleanly (`KernelWorkerStatus.COMPLETE`). |

### 1.2 Throughput Breakdown & Parallel `TPU v5e-8` Failure Forensics

- **Why `v20` Again Stopped Short (`u279/350` at `63.94 sps`):** Even though `v20` cut `everlight` mix (`0.48 → 0.42`) and `everlight_sample_prob` (`0.50 → 0.25`), two new overheads offset the speedup: (1) `6` calls to `_refresh_el_relabel_bc_aux` (`u0, 50, 100, 150, 200, 250`) burned **`370.7 s`** (`~61.8 s` each) running `SearchTeacher(d=1)` rollouts against `Everlight`, and (2) increasing `self_snapshot` (`0.32 → 0.36`) + longer tactical games slowed Stage 11 (`u251–279`) down to **`57.05 sps`**. Average speed was **`63.94 sps`** (`v19`: `63.92 sps`), halting `71` updates short of `u350` (`lr=3.69e-5` vs `3.00e-5`).
- **Exact `TPU v5e-8` Failure (`izyghk/royaleengine-tpu-v3-1-exit`, `KernelWorkerStatus.ERROR` at `68.4 s`):** The TPU kernel was no longer queued — it **allocated a `TpuV5E8` worker**, downloaded CRForge `261210` & FirstLight, installed `--no-deps`, and crashed inside [`training/tpu_exit_trainer.py`](../training/tpu_exit_trainer.py#L38) -> [`sim/deck_pool.py`](../sim/deck_pool.py#L9) -> `crforge_env/gym_env.py:10`:
  ```text
  ModuleNotFoundError: No module named 'gymnasium'
  ```
  Inspecting [`scripts/kaggle_tpu_kernel/train_tpu_exit.py`](../scripts/kaggle_tpu_kernel/train_tpu_exit.py#L173-L185) confirms `_ensure_tpu_light_deps()` checked only `jpype1`, `pyyaml`, `huggingface_hub`, `python-dotenv`, and `einops`, omitting `gymnasium` after `--no-deps` installation. Adding `("gymnasium", "gymnasium")` (plus checking all `training/tpu_exit_trainer.py` imports) immediately unblocks the entire `TPU v5e-8` `ObsEncoder v3.1` + `Z_2` `ExIt` pipeline.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 `v19 → v20` Config & Code Diff (`19861c0`) & Measured Impact

| Component | `v19` (`21bb7f6`) | `v20` (`19861c0`) | Measured Impact in `v20` |
| :--- | :---: | :---: | :--- |
| **Factored Mirror Avg** | Flat `2,307`-way prob avg | **`_factored_mirror_avg_probs` (per-head `type/slot/tile`)** | **HUGE WIN:** `latest_ema mir` hit **`1872.4` Elo** (`100% S`), `u200 mir` `1746.7`, ended `mir < det` collapse (`16.7% == 16.7%`) |
| **SIL Spell Protection & Relabeling** | `spell_wb_quota=0.40`, static `bc_aux` | **`sil_spell_quota=0.25`, `el_relabel_interval=50` (`d1`, `h=30`, `24` chunks), `slot_mean_l2=5e-4`** | **MIXED/HURT:** `raw_sl_mean` fixed (`+0.55 → -0.06`), **but `el_relabel` poisoned `bc_aux` (`24` chunks, `8.5%` spells, `18.3%` abilities) & `EL SIL` `EQ` fell to `4/223` (`1.8%`)** |
| **`@10` Standoff Refinement** | `hew=0.030`, `hi_margin=0.10 (@0.97)` | **`hew=0.018`, `hi_margin=0.04 (@0.985)`, empty `<9.90` exempt** | **MAINTAINED `0%` `@10`:** `0/0` clean `@10` freezes everywhere, **but openings stayed `150.4t / 8.68 elx` (`15/24` `MightyMiner`)** |
| **Opponent Mix** | `R:.02 S:.08 T0:.05 D1:.05 EL:.48 SF:.32`, `el_sto=0.50` | **`R:.02 S:.10 T0:.06 D1:.04 EL:.42 SF:.36`, `el_sto=0.25`** | **OVERFIT SELF-PLAY:** Training `wr100_everlight` rose (`0.2206`), H2H crushed `v15–v19` (`65–83%`), **but `EL` `p_win` Brier worsened (`0.141 → 0.191`) & `EL` Meta/Mirror collapsed after `u200`** |

### 2.2 Full 11-Stage Training Telemetry (`metrics.jsonl`, `279` Updates) & `DET_EVAL` Milestones

| Stage (Updates) | `ΔSteps` | Dur (`s`) | `sps` | Ep (`W%`) | `WR100` | `R / S / T0 / D1 / EL / SF` | `pg_loss` (`t / s / tl`) | `pPl` | `ch%` | `hT / hSm / hTl` | `bc / fbc` | `mir` | `aux` *(act)* | `EV` | `vf / vo` | `pwB` | `kl (t / s / tl)` | `lr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Init (`1–25`)** | `237.4k` | `3,058.9` | `77.60` | `599 (45.6%)` | `.434` | `.80/.74/.91/.90/.19/.46` | `-.01990` `(-.0009/-.0101/-.0152)` | `.154` | **`13.4%`** | `.117/.839/2.18` | `.090/.801` | `.038` | `2.596` | `.916` | `.0118/.0558` | `.112` | `.00092/.00381/.00862` | `9.92e-5` |
| **2. Early (`26–50`)** | `236.9k` | `3,553.9` | `66.67` | `620 (45.0%)` | `.456` | `1.00/.73/.91/.93/.24/.46` | `-.01956` `(-.0009/-.0100/-.0144)` | `.160` | `12.1%` | `.126/.824/2.17` | `.179/.784` | `.042` | `2.418` | `.905` | `.0128/.0494` | `.103` | `.00094/.00330/.00789` | `9.67e-5` |
| **3. Surge1 (`51–75`)** | `236.7k` | `3,653.5` | `64.80` | `626 (45.7%)` | `.454` | `1.00/.67/.90/.94/.22/.50` | `-.01949` `(-.0009/-.0092/-.0156)` | `.161` | `11.7%` | `.119/.800/2.15` | `.178/.737` | `.039` | `2.242` | `.912` | `.0121/.0532` | `.106` | `.00077/.00405/.00837` | `9.25e-5` |
| **4. `u100` (`76–100`)** | `236.9k` | `3,579.5` | `66.19` | `609 (49.1%)` | `.491` | `1.00/.71/.89/.95/.24/.52` | `-.01698` `(-.0008/-.0071/-.0151)` | `.162` | `8.1%` | `.121/.790/2.20` | `.223/.744` | `.039` | **`2.743`** | `.901` | `.0129/.0451` | `.105` | `.00060/.00197/.00743` | `8.70e-5` |
| **5. `u125` (`101–125`)** | `237.5k` | `3,844.7` | `61.78` | `610 (50.2%)` | `.500` | `1.00/.77/.90/.94/.24/.60` | `-.01806` `(-.0009/-.0078/-.0157)` | `.159` | `7.1%` | `.137/.807/2.26` | `.244/.883` | `.048` | `2.570` | `.905` | `.0127/.0485` | `.116` | `.00053/.00195/.00705` | `8.04e-5` |
| **6. Dip (`126–150`)** | `237.3k` | `3,756.3` | `63.18` | `617 (47.6%)` | `.488` | `1.00/.79/.90/.95/.22/.56` | `-.01731` `(-.0008/-.0080/-.0141)` | `.159` | `7.0%` | `.125/.813/2.31` | `.284/.849` | `.038` | `2.280` | `.913` | `.0118/.0492` | `.103` | `.00053/.00237/.00630` | `7.30e-5` |
| **7. Rebuild (`151–175`)** | `237.5k` | `3,785.6` | `62.73` | `611 (45.5%)` | `.452` | `1.00/.77/.90/.96/.18/.56` | `-.01624` `(-.0007/-.0074/-.0135)` | `.156` | `7.9%` | `.121/.835/2.38` | `.270/.816` | `.040` | `2.377` | `.928` | `.0107/.0554` | **`.088`** | `.00053/.00150/.00602` | `6.52e-5` |
| **8. `u200` (`176–200`)** | `237.4k` | `3,757.1` | `63.20` | `616 (49.0%)` | `.494` | `1.00/.77/.90/.96/.20/.60` | `-.01506` `(-.0006/-.0067/-.0128)` | `.154` | `7.5%` | `.115/.820/2.27` | `.317/.829` | `.044` | **`2.165`** | `.924` | `.0113/.0529` | `.101` | `.00050/.00181/.00486` | `5.73e-5` |
| **9. EL Peak (`201–225`)** | `237.2k` | `3,839.5` | `61.79` | `627 (48.0%)` | `.475` | `1.00/.73/.89/.98/`**`.25`**`/.52` | `-.01355` `(-.0005/-.0063/-.0112)` | `.154` | `6.4%` | `.113/.822/2.26` | `.261/.797` | `.037` | `2.470` | `.907` | `.0128/.0499` | `.104` | `.00033/.00136/.00385` | `4.99e-5` |
| **10. Late (`226–250`)** | `236.9k` | `3,747.2` | `63.21` | `623 (49.1%)` | `.480` | `1.00/.71/.89/.98/.19/.57` | `-.01163` `(-.0004/-.0051/-.0101)` | `.157` | `6.1%` | `.093/.818/2.25` | `.273/.744` | `.036` | `2.633` | `.921` | `.0117/.0513` | `.102` | `.00029/.00110/.00351` | `4.32e-5` |
| **11. Wall (`251–279`)** | `275.4k` | `4,827.1` | `57.05` | `723` (**`51.0%`**) | **`.522`** | `1.00/.74/.87/.97/.24/`**`.64`** | `-.01069` `(-.0005/-.0042/-.0100)` | `.154` | `6.5%` | `.088/.810/2.22` | `.241/.783` | `.037` | `2.496` | `.915` | `.0124/.0529` | `.106` | `.00032/.00077/.00292` | `3.69e-5` |

*(Run-wide telemetry: `policy_loss` mean **`-0.01614`**, median `-0.01647`, min `-0.02635`, **max `-0.00718`**, **`0 / 279` positive**; `pg_type` mean `-0.00074`, max `+0.00021`, `5/279` > 0; `wr100_everlight` mean **`0.2206`**, max **`0.34`** at `u222`, `1` zero count at `u1`; `wr100_self_snapshot` mean `0.5467`; `bc_aux_loss` [140 active]: mean **`2.4544`**, min `1.11669` at `u179`, **max `3.90888` at `u119`**; cumulative chaining `6,486 / 76,666` = **`8.46%`**.)*

#### All 12 Kaggle `DET_EVAL` Milestones (`s20k`) + `u1`

| Update | `env_steps` | `WR100` | `WR_S / T0 / D1 / EL / SF` | `DET_EVAL` (`S / T0 / D1 / EL / rawEL`) | `w10` (`cln`) | `mic` | `comp` | `pg_loss` | `bc_kl` / `fbc_kl` | `aux` *(coef)* | `EV` | `kl (t / s / tl)` (`clp_tl`) | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `9,495` | `.000` | `—` | `—` | `—` | `—` | `—` | `-.0221` | `.009 / .676` | `3.798 (.0050)` | `.935` | `.00279/.00572/.03408 (.179)` | `1.00e-4` |
| **`25`** | `237,357` | `.490` | `.78/.89/.93/.24/.42` | `.79 / .92 / 1.00 / .29 / .12` | `.000 (.000)` | **`.86`** | `.776` | `-.0177` | `.155 / .809` | `2.649 (.0048)` | `.915` | `.00055/.00313/.00804 (.049)` | `9.92e-5` |
| **`50`** | `474,305` | `.500` | `.67/.91/.94/.25/.50` | `.83 / .75 / 1.00 / .21 / .25` | `.000 (.000)` | **`.86`** | `.733` | `-.0215` | `.233 / .856` | `0.000 (.0046)` | `.890` | `.00167/.00347/.00830 (.064)` | `9.67e-5` |
| **`75`** | `711,036` | `.500` | `.69/.89/.95/.21/.52` | **`.92`** `/ .88 / 1.00 / .25 /` **`.38`** | `.000 (.000)` | `.82` | `.771` | `-.0172` | `.230 / .679` | `1.875 (.0044)` | `.934` | `.00052/.00176/.00566 (.050)` | `9.25e-5` |
| **`100`** | `947,970` | `.540` | `.73/.89/.94/.22/.57` | `.75 / .92 / 1.00 /` **`.38`** `/ .29` | `.000 (.000)` | `.79` | **`.779`** | `-.0204` | `.275 / .825` | `0.000 (.0042)` | `.922` | `.00116/.00227/.00550 (.054)` | `8.70e-5` |
| **`125`** | `1,185,504` | `.520` | `.77/.89/.94/.31/.58` | `.79 / .88 / .92 / .12 /` **`.38`** | `.000 (.000)` | `.82` | `.699` | `-.0153` | `.246 / .833` | `2.011 (.0039)` | `.895` | `.00031/.00128/.00451 (.046)` | `8.04e-5` |
| **`150`** | `1,422,835` | `.440` | `.78/.89/.96/.13/.58` | `.67 / .88 / 1.00 / .29 /` **`.38`** | `1.000 (.000)` | **`.86`** | `.750` | `-.0173` | `.265 / .761` | `0.000 (.0037)` | `.903` | `.00039/.00206/.00567 (.052)` | `7.30e-5` |
| **`175`** | `1,660,289` | `.460` | `.78/.89/.96/.16/.64` | `.71 / .92 / 1.00 / .21 / .29` | `.917 (.000)` | `.82` | `.733` | `-.0162` | `.281 / .790` | `2.529 (.0035)` | `.891` | `.00040/.00119/.00532 (.045)` | `6.52e-5` |
| **`200`** | `1,897,724` | `.400` | `.75/.92/.97/.17/.60` | `.62 / .88 / 1.00 / .33 / .33` | `1.000 (.000)` | `.82` | `.748` | `-.0163` | `.347 / .948` | `0.000 (.0033)` | `.902` | `.00045/.00289/.00362 (.034)` | `5.73e-5` |
| **`225`** | `2,134,965` | `.500` | `.70/.88/.99/.31/.54` | `.75 / .75 / .83 / .29 /` **`.38`** | `1.000 (.000)` | `.82` | `.703` | `-.0099` | `.259 / .804` | `2.565 (.0031)` | `.899` | `.00027/.00090/.00446 (.032)` | `4.99e-5` |
| **`250`** | `2,371,836` | **`.610`** | `.74/.87/.97/.19/.60` | `.75 / .83 / 1.00 / .17 / .25` | `1.000 (.000)` | `.82` | `.714` | `-.0106` | `.295 / .727` | `0.000 (.0029)` | `.949` | `.00030/.00125/.00468 (.042)` | `4.32e-5` |
| **`275`** | `2,609,082` | `.480` | `.79/.88/.97/.25/.61` | `.83 / .83 / 1.00 / .29 / .12` | `1.000 (.000)` | `.82` | `.763` | `-.0112` | `.256 / .815` | `3.432 (.0026)` | `.940` | `.00014/.00062/.00287 (.027)` | `3.77e-5` |
| **`279`** | `2,647,221` | `.430` | `.81/.89/.98/.22/.54` | `.71 / .88 / 1.00 / .25 / .33` | `1.000 (.000)` | `.82` | `.738` | `-.0101` | `.263 / .823` | `3.493 (.0026)` | `.929` | `.00012/.00069/.00289 (.024)` | `3.69e-5` |

### 2.3 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Benchmark (`seed_base=10_000`)

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults):

| Checkpoint (Mode) | `Random` (24g, `cd`) | `Scripted` (24g, `cd`) | `Search d=0` (24g, `cd`) | `Search d=1` (12g, `cd`) | `@10` Clean / Raw | `e90_97` (`n, pPl, gap`) | `p_win` Mean (`S / D0 / D1`) | `p_win` Brier (`S / D0 / D1`) | Anchored Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v19_u280_ema` (`det/sto/mir`)** *(ref)* | `100 / 100 / 100%` | `79.2 / 87.5 / 79.2%` | `91.7 / 91.7 / 95.8%` | `100 / 100 / 100%` | `0/0 (0.0%)` | — | `.559/.608/.669` (`det`) | `.195/.228/.189` (`det`) | `1606.6 / 1666.7 / 1634.9` |
| **`v20_u75_ema` (`det`)** | `100.0% (+2.58)` | `87.5% (+1.50)` | **`100.0% (+1.75)`** | **`100.0% (+2.50)`** | `0/0 (0.0%)` | `1, .591, +.368` | `.692 / .663 / .764` | `.1803 / .1771 /` **`.1030`** | **`1746.7`** |
| **`v20_u100_best` (`det`)** | `100.0% (+2.71)` | `75.0% (+1.12)` | `83.3% (+1.38)` | **`100.0% (+1.75)`** | `0/0 (0.0%)` | `12, .515, +.060` | `.700 / .682 / .749` | `.1810 / .1497 / .1164` | `1535.7` |
| **`v20_u100_best` (`mir`)** | `100.0% (+2.62)` | `83.3% (+1.38)` | `87.5% (+1.25)` | **`100.0% (+2.33)`** | `0/0 (0.0%)` | `12, .515, +.060` | `.709 / .713 / .752` | `.1539 / .1534 / .1174` | `1606.6` |
| **`v20_u200_ema` (`det`)** | `100.0% (+2.75)` | `83.3% (+1.12)` | `91.7% (+1.67)` | **`100.0% (+1.75)`** | `0/0 (0.0%)` | `55, .477, -.057` | `.685 / .638 / .691` | `.1785 / .1506 / .1587` | `1634.9` |
| **`v20_u200_ema` (`mir`)** | `100.0% (+2.62)` | `91.7% (+1.50)` | `95.8% (+1.58)` | **`100.0% (+2.17)`** | `0/0 (0.0%)` | `56, .482, -.039` | `.609 / .646 / .710` | `.2192 / .1714 / .1529` | **`1746.7`** |
| **`v20_u275_ema` (`det`)** | `100.0% (+2.71)` | `87.5% (+1.54)` | `91.7% (+1.58)` | **`100.0% (+2.50)`** | `0/0 (0.0%)` | `30, .504, +.156` | `.658 / .658 / .731` | `.2219 / .1831 / .1304` | `1666.7` |
| **`v20_u279_raw` (`det`)** | `95.8% (+2.67)` | `87.5% (+1.38)` | **`100.0% (+1.88)`** | **`100.0% (+2.33)`** | `0/0 (1/1)` | `40, .473, +.008` | `.591 / .624 / .720` | `.1860 / .2031 / .1261` | `1703.3` |
| **`v20_u279_ema` (`det`)** | `100.0% (+2.67)` | `91.7% (+1.54)` | `79.2% (+1.29)` | `91.7% (+2.08)` | `0/0 (0.0%)` | `32, .505, +.140` | `.667 / .620 / .686` | `.2132 / .1950 / .1312` | `1580.9` |
| **`v20_u279_ema` (`sto`)** | `100.0% (+2.75)` | `79.2% (+1.29)` | `87.5% (+1.33)` | **`100.0% (+2.42)`** | `0/0 (0.0%)` | `20, .551, +.517` | `.610 / .664 / .687` | `.1731 / .1845 / .1574` | `1580.9` |
| **`v20_u279_ema` (`mir`)** | `100.0% (+2.62)` | **`100.0% (+1.75)`** | **`95.8% (+1.79)`** | **`100.0% (+2.25)`** | `0/0 (0.0%)` | `32, .505, +.140` | `.686 / .688 / .758` | `.1557 / .1574 /` **`.1086`** | **`1872.4`** |

### 2.4 24-Game `Everlight v15` Meta & Hog Mirror (`seed_base=19_000`)

Evaluated via `FirstLightBatchedPolicyOpponent` (`24` games each on identical `19000..19023` seeds, `0` faults):

| Matchup (`24` Games Each) | WR (`W-L-D`) | Crown Diff | Avg Len | `c/g` (Own / Opp) | `ab/g` (Own / Opp) | `EQ / Log` | `w10` (`raw / clean`) | `open_t / open_e / play_e` | `p_win` (`Brier`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v19_u280_ema det` vs `EL det`** *(paired)* | `25.0%` (`6-18-0`) | `-1.458` | `163.5s` | `29.3 / 20.8` | `3.8 / 0.4` | `6 / 11` | `0/0 (0/0)` | `139.2 / 8.48 / 3.96` | `0.308 (`**`0.1410`**`)` |
| **`v19_u280_ema mir` vs `EL det`** *(factored)* | `16.7%` (`4-20-0`) | `-1.500` | — | — | — | `4 / 14` | `— (0/0)` | — | `— (0.1350)` |
| **`v20_u100_best det` vs `EL det`** | `8.3%` (`2-22-0`) | `-1.500` | — | — | — | `5 / 9` | `— (0/0)` | — | `— (0.2252)` |
| **`v20_u200_ema det` vs `EL det`** | **`33.3%`** (`8-16-0`) | **`-0.750`** | `164.9s` | `29.6 / 20.4` | `4.2 / 0.4` | **`9 / 11`** | `2/2 (0/0)` | `157.5 / 8.80 / 3.91` | `0.413 (0.2227)` |
| **`v20_u279_raw det` vs `EL det`** | `29.2%` (`7-17-0`) | `-0.917` | `172.5s` | `31.9 / 22.3` | `5.4 / 0.5` | `5 / 6` | `0/0 (0/0)` | `155.8 / 8.77 / 3.72` | `0.384 (0.2072)` |
| **`v20_u279_ema det` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.333` | `174.7s` | `32.0 / 22.2` | **`6.9`** `/ 0.1` | `5 / 6` | `0/0 (0/0)` | `150.4 / 8.68 / 3.65` | `0.412 (0.1912)` |
| **`v20_u279_ema sto` vs `EL det`** | **`29.2%`** (`7-17-0`) | `-1.042` | `166.8s` | `30.5 / 21.4` | `6.1 / 0.2` | **`16 / 31`** | `0/0 (0/0)` | `136.2 / 8.43 / 3.57` | `0.373 (0.1788)` |
| **`v20_u279_ema mir` vs `EL det`** | `16.7%` (`4-20-0`) | `-1.333` | `171.1s` | `31.2 / 22.6` | `6.2 / 0.1` | `7 / 10` | `0/0 (0/0)` | `150.4 / 8.68 / 3.64` | `0.392 (0.1862)` |
| **`v20_u279_ema sto` vs `EL sto`** | `16.7%` (`4-20-0`) | `-1.125` | `172.5s` | `32.1 / 24.4` | `5.9 / 0.3` | `12 / 24` | `0/0 (0/0)` | `140.0 / 8.49 / 3.58` | `0.422 (0.1937)` |
| **`v20_u100_best det` (`Hog 2.6 EQ`)** | `33.3%` (`8-16-0`) | `-0.208` | `181.8s` | `33.7 / 30.3` | `2.7 / 1.1` | `0 / 4` | `0/0 (0/0)` | `144.6 / 8.57 / 3.97` | `0.431 (0.2170)` |
| **`v20_u279_ema det` (`Hog 2.6 EQ`)** | `20.8%` (`5-19-0`) | `-0.833` | `187.6s` | `35.2 / 32.4` | `5.5 / 1.0` | `0 / 3` | `0/0 (0/0)` | `150.4 / 8.68 / 3.70` | `0.354 (0.1588)` |

- **Deck Coverage & Paired Flips (`v19_u280_ema → v20_u279_ema det` on `s19k`):** Across `v20`'s evaluated checkpoints/modes, `v20` won against `15` distinct `META_OPPONENT_DECKS`, yet no single checkpoint held more than `8/24` (`33.3%`). On paired `det` seeds (`v19_u280_ema → v20_u279_ema`), **`3` games flipped `L → W`** (`hog_26_musk`, `royal_hogs_eq`, `3m_pump_bait`), **`5` flipped `W → L`** (`xbow_30`, `lavaloon`, `royal_giant`, `egiant_control`, `giant_skeleton_clone`), `1` stayed `W` (`miner_wb_magic_archer`), and **`15` stayed `L`**.

### 2.5 28 Deterministic Tactical Micro-Tests & `t=0` Failing-Drill Logit Forensics

| Category (Drills) | `v19_u280_ema` (`det/sto/mir`) | `v20_u75_ema` (`det/sto/mir`) | `v20_u100_best` (`det/sto/mir`) | `v20_u200_ema` (`det/sto/mir`) | `v20_u275_ema` (`det/sto/mir`) | `v20_u279_raw` (`det/sto/mir`) | `v20_u279_ema` (`det/sto/mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | **`4 / 4 / 4`** |
| `B_barb_barrel` (4) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 2 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` |
| `C_skeletons_micro` (4) | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | **`4 / 4 / 4`** |
| `D_evo_king_discipline` (3) | **`3 / 3 / 3`** | `2 / 2 /` **`3`** | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 2 / 2` | `2 / 3 / 2` | `2 / 2 / 2` |
| `E_espirit_reset` (3) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | **`3 / 3 / 3`** |
| `F_hog_eq_offense` (4) | **`3 / 3 / 3`** | `2 / 2 / 2` | `2 / 2 / 2` | `3 / 3 / 3` | `2 / 2 / 3` | `2 / 2 / 2` | `2 / 1 /` **`3`** |
| `G_mighty_miner_post2025` (4) | `3 / 3 / 3` | `3 / 2 / 3` | `3 /` **`4`** `/ 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 2 / 3` | `3 / 3 / 3` |
| `H_dual_ability_economy` (2) | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` |
| **Total (28)** | **`24 / 24 / 24`** | `22 / 22 / 23` | `22 / 22 / 22` | `23 / 21 / 23` | `22 / 22 / 23` | `22 / 22 / 22` | **`22 / 21 / 23`** |

- **`t=0` Logit Forensics of the 2 Regressed Drills & 4 Chronic Failures (`v20_u279_ema det`):**
  1. `eq_hit_cannon_and_tower` (`F`, **regressed from `v19` PASS**): `v19_u280_ema` played `Earthquake` (`P=0.6727, +1.974` vs `MightyMiner 0.2620, +1.031`). By `v20_u100_best`, `Earthquake` crashed to **`0.0162 (-0.851)`** vs `MightyMiner 0.9459 (+3.214)`; `v20_u279_ema` recovered only to `Earthquake 0.3137 (+0.799) < MightyMiner 0.4911 (+1.247)` (`mir` passed `3/4 F` while `det` failed!).
  2. `evo_cannon_barrage_defense` (`D`, **regressed from `v19` PASS**): `v19_u280_ema` still held `MightyMiner 0.9617 > Cannon 0.0299` at `t=0` (winning on a later tick), whereas `v20` pushed `Cannon` up (`0.2786, +2.171`) yet `MightyMiner` (`0.7164, +3.116`) still won at `t=0` (`+0.95` gap) and failed defense.
  3. `eq_spell_finish_low_tower` (`F`): `v20_u279_ema` got slightly *more* passive (`p_wait: 0.0491 → 0.2089`) and still buried **`Earthquake` at `0.0175 (-1.628)`** behind `Skeletons 0.5795 (+1.873)` and `ElectroSpirit 0.3870 (+1.469)`.
  4. `barb_barrel_vs_goblin_barrel` (`B`): `p_wait=1.000`, `Earthquake 0.5243 (+0.049) > BarbLog 0.4757 (-0.049)` across all checkpoints.
  5. `mighty_miner_latest_copy_ability_retarget` (`G`): `p_wait=0.9998, p_ab0=0.0002` across all checkpoints.
  6. `dual_ability_champion_plus_hero_control` (`H`): `p_wait=0.4359, p_play=0.3305, p_ab1=0.2330, p_ab0=0.0007` (`HogRider 0.9333 (+2.879)` — `v20` raised `p_play` from `0.074 → 0.331` and `p_ab1` from `0.120 → 0.233`, yet `p_ab0` stayed dead at `0.0007`).

### 2.6 24-Game Head-to-Head Hog 2.6 EQ Mirror Matrix (`max_ticks=6000`, `seed_base=15_000`, `0` Faults)

| Matchup | Mode | WR (`W-L-D-T`) | Score Rate | Crown Diff | Avg Len | Spells (`EQ / Log`) | `w10` (`raw/clean`) | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v20_u279_ema` vs `v19_u280_ema`** | `det` | **`66.7%` (`16-7-0-1`)** | **`69.57%`** | **`+0.542`** | `199.9s` | `6 / 7` | `0/0 (0/0)` | **Crushed `v19` despite fewer spells** |
| **`v20_u279_ema` vs `v19_u280_ema`** | `sto` | **`70.8%` (`17-7-0-0`)** | **`70.83%`** | **`+0.417`** | `215.3s` | `10 / 18` | `1/1 (0/0)` | **Decisive `17-7` stochastic mirror win** |
| **`v20_u279_ema` vs `v19_u280_ema`** | `mir` | **`66.7%` (`16-7-0-1`)** | **`69.57%`** | **`+0.792`** | `196.2s` | `3 / 4` | `0/0 (0/0)` | **`+0.792 cd` mirror sweep** |
| **`v20_u279_ema` vs `v18_u350_ema`** | `det` | **`62.5%` (`15-8-0-1`)** | **`65.22%`** | **`+0.542`** | `194.7s` | `3 / 7` | `2/2 (0/0)` | **Extended `v19`'s lead (`+0.04 → +0.54 cd`)** |
| **`v20_u279_ema` vs `v17_u272_ema`** | `det` | **`54.2%` (`13-5-0-6`)** | **`72.22%`** | **`+0.708`** | `220.0s` | `6 / 7` | `2/2 (0/0)` | **Dominant `+7.2 pp` over `v19` vs `v17`** |
| **`v20_u279_ema` vs `v15_u293_ema`** | `det` | **`83.3%` (`20-4-0-0`)** | **`83.33%`** | **`+1.000`** | `196.0s` | `4 / 5` | `0/0 (0/0)` | **Blowout `20-4` vs `v15`** |
| **`v20_u100_best` vs `v19_u280_ema`** | `det` | **`54.2%` (`13-8-0-3`)** | **`61.90%`** | **`+0.250`** | `200.0s` | `7 / 9` | `0/0 (0/0)` | Already passed `v19` by `u100` |
| **`v20_u279_ema` vs `v20_u200_ema`** | `det` | `41.7%` (`10-13-0-1`) | `43.48%` | `-0.333` | `192.2s` | `4 / 5` | `2/2 (0/0)` | **`u200` beat `u279` (`13-10`) internally!** |

---

## 3. Stage-by-Stage Learning Narrative (`Stage 0 → Stage 11`), Shared Probe & Live Rollouts

### 3.1 Shared 400-Step Probe (`seed=7777`, Driver: `v20_latest_ema`) & Live 300-Play `ScriptedBot` (`seed=3333`)

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent, tile_H`) on Shared 400-Step Probe

| Card (`Hog 2.6 EQ`) | `v19_u280_ema` (`u0`) | `v20_u75_ema` | `v20_u100_best` | `v20_u200_ema` | `v20_u275_ema` | `v20_u279_raw` | `v20_u279_ema` | Trend (`u0 → u279_ema`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`MightyMiner`** | `.634 (+2.15, 1.67)` | `.639 (+2.09, 1.76)` | `.645 (+2.13, 2.01)` | **`.566 (+1.81, 2.04)`** | `.597 (+2.08, 1.96)` | `.600 (+2.04, 1.93)` | `.598 (+2.07, 1.96)` | Dominant priority (`+2.07`), relaxed slightly at `u200` |
| **`HogRider`** | `.407 (+0.71, 0.92)` | `.444 (+0.84, 1.32)` | `.403 (+0.75, 1.28)` | `.446 (+0.79, 1.33)` | `.452 (+0.89, 1.30)` | `.436 (+0.80, 1.26)` | **`.450 (+0.88, 1.29)`** | Stronger slot priority (`+0.71 → +0.88`) |
| **`ElectroSpirit`** | `.432 (+0.35, 2.23)` | `.392 (+0.10, 2.42)` | `.404 (+0.18, 2.58)` | `.412 (+0.09, 2.43)` | `.420 (+0.15, 2.55)` | `.430 (+0.18, 2.55)` | `.421 (+0.15, 2.55)` | Broader tiles (`2.23 → 2.55`) |
| **`Skeletons`** | `.369 (+0.11, 2.30)` | `.383 (+0.16, 2.40)` | `.379 (+0.17, 2.49)` | `.412 (+0.28, 2.28)` | `.423 (+0.38, 2.51)` | **`.487 (+0.67, 2.46)`** | `.429 (+0.40, 2.51)` | Climbed steadily (`+0.11 → +0.40`) |
| **`Firecracker`** | `.393 (+0.68, 1.89)` | `.407 (+0.67, 2.06)` | `.431 (+0.77, 2.24)` | `.341 (+0.46, 2.27)` | `.365 (+0.64, 2.15)` | `.345 (+0.60, 2.06)` | `.363 (+0.64, 2.14)` | Moderated (`0.393 → 0.363`) |
| **`Cannon`** | `.355 (+0.46, 1.21)` | `.328 (+0.50, 1.45)` | `.346 (+0.62, 1.23)` | **`.388 (+0.70, 0.97)`** | `.352 (+0.65, 0.96)` | `.384 (+0.77, 0.92)` | `.354 (+0.66, 0.95)` | Sharper tiles (`1.21 → 0.95`) |
| **`BarbLog`** | `.278 (-0.44, 2.20)` | `.278 (-0.41, 2.36)` | `.281 (-0.39, 2.66)` | **`.293 (-0.32, 2.54)`** | `.284 (-0.40, 2.41)` | `.279 (-0.41, 2.26)` | `.284 (-0.40, 2.39)` | Flat (`-0.44 → -0.40`) |
| **`Earthquake`** | `.222 (-0.67, 2.72)` | `.212 (-0.70, 2.61)` | `.203 (-0.79, 2.73)` | `.212 (-0.71, 2.79)` | `.205 (-0.83, 2.55)` | `.198 (-0.88, 2.44)` | **`.204 (-0.83, 2.54)`** | **Sank to dead last (`-0.67 → -0.83`)** |

#### Shared Probe (`P(PLAY)`, Spatial Concentration, Raw Slot Logits, Mirror TV) & Live 300-Play `ScriptedBot` Rollouts

| Checkpoint | `[0,3) / [3,5) / [5,7) / [7,9)` | `tot_std` | `top1 / H_tl` | `raw_sl_mean ± std` | `mir_tv (T / S / Tl)` | Live `det` (`Hog/FC/Can/Sk/ES/EQ/Log/MM`) | `Left%` | Live `sto` (`EQ / Log`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`v19_u280_ema`** | `.054 / .197 / .346 / .172` | `2.76` | `.417 / 2.17` | `+0.12 ± 1.64` | `(.0104, .0080, .1243)` | `26 / 47 / 40 / 57 / 56 / 12 / 11 / 51` | `52.0%` | `19 / 23` |
| **`v20_u75_ema`** | `.058 / .194 / .167 / .149` | `2.60` | `.395 / 2.29` | `-0.01 ± 1.51` | `(.0055, .0080, .1205)` | `24 / 46 / 41 / 56 / 55 / 14 / 12 / 52` | `60.7%` | `22 / 24` |
| **`v20_u100_best`** | `.057 / .199 / .159 / .145` | `2.53` | `.373 / 2.43` | `+0.03 ± 1.56` | `(.0073, .0098,` **`.1172`**`)` | `29 / 43 / 30 / 55 / 53 /` **`17 / 24`** `/ 49` | `54.0%` | **`23 / 36`** |
| **`v20_u200_ema`** | `.046 / .187 / .194 / .047` | `2.42` | `.380 / 2.39` | `+0.06 ± 1.52` | `(.0083, .0072, .1249)` | `32 / 38 / 35 / 53 / 53 /` **`17 / 19`** `/ 53` | **`46.7%`** | `22 / 27` |
| **`v20_u275_ema`** | `.054 / .234 / .207 / .122` | `2.52` | `.390 / 2.31` | `-0.05 ± 1.63` | `(.0088, .0093, .1203)` | `26 / 45 / 44 / 55 / 54 / 10 / 13 / 53` | `54.7%` | `14 / 18` |
| **`v20_u279_raw`** | `.052 / .238 / .187 / .086` | `2.60` | `.409 / 2.21` | `-0.09 ± 1.67` | `(.0091, .0086, .1309)` | `27 / 44 / 50 / 55 / 58 / 6 / 8 / 52` | `55.3%` | `15 / 21` |
| **`v20_u279_ema`** | `.054 / .234 / .203 / .117` | `2.53` | `.392 / 2.29` | **`-0.06 ± 1.63`** | `(.0087, .0095, .1213)` | `29 / 47 / 44 / 53 / 54 /` **`8 / 10`** `/ 55` | `56.3%` | `14 / 18` |

### 3.2 What the Model Learned & Did Across All 11 Stages (`Stage 0 → Stage 11`)

1. **Stage 0 — Continuation Init (`u0`):** Warm-started from `v19_u280_ema` with fresh cosine LR (`1.0e-4`), factored mirror averaging, `bc_aux_sil_spell_quota=0.25`, `slot_logit_mean_l2_coef=5e-4`, `high_elixir_play_margin=0.04 (@0.985, empty<9.90 exempt)`, and immediately ran `el_relabel upd=0` (`24` `Search d1` chunks added into `bc_aux_chunks_v20.pt`).
2. **Stages 1–2 — Early `EL` Jump (`0.19 → 0.24`) & `u25` `micro=0.86` (`u1 → u50`, `0 → 474.3k` steps):** Training `wr100_everlight` jumped immediately (`0.19` → `0.24`), `slot_logit_mean_l2` centered `raw_sl_mean` back near `0`, `u25` hit `comp=0.776, detEL=0.29, micro=0.86`, and `policy_loss` drove strongly (`-0.01990 / -0.01956`).
3. **Stages 3–4 — `u75` (`1746.7` Elo) & `u100` `best_det/best_el` Peak (`u51 → u100`, `474.3k → 948.0k` steps):** `v20_u75_ema` swept `100% R / 87.5% S / 100% D0 / 100% D1` (`1746.7` Elo) and `u100` saved `best_det.pt` / `best_el.pt` (`detEL=0.38, comp=0.779`, `Live300 det EQ/Log = 17/24`, `sto 23/36`). Yet **`el_relabel` (`upd=50, 100`) was already pulling `eq_hit_cannon_and_tower` down (`0.0162` at `u100`)** so `s19k` `EL` Meta `det` scored only `2-22` (`8.3%`) while `EL` Hog Mirror scored `33.3%` (`8-16`).
4. **Stages 5–6 — Mid-Run `WR100=0.500` & `rawEL=0.38` vs `detEL=0.12` Split (`u101 → u150`, `948.0k → 1.42M` steps):** `wr100_self_snapshot` climbed to `0.60`, `bc_aux_loss` peaked at `3.90888` (`u119`) right after `el_relabel u100`, `chain_pct` fell sharply (`11.7% → 7.0%`), and `rawEL` stayed `0.38` while EMA lagged (`0.12` at `u125`, `0.29` at `u150`).
5. **Stages 7–8 — `u200` Optimal Multi-Mode Tradeoff (`u151 → u200`, `1.42M → 1.90M` steps):** `v20_u200_ema` became the **best overall balanced checkpoint of the run**: hitting **`33.3%` (`8-16-0, cd=-0.750, EQ/Log=9/11`) on `s19k` `EL` Meta `det`**, **`1746.7` Elo (`mir`)**, **`17/19` `Live300` spells**, best spatial symmetry/balance (`Left=46.7%`, `MightyMiner` relaxed to `0.566`, `Cannon` sharpest at `H_tl=0.97`), and **`23/28` micro** — and later beating `v20_u279_ema` `13-10` in H2H!
6. **Stages 9–10 — Peak Training `EL` WR (`0.34` at `u222`) & Spell Erosion (`u201 → u250`, `1.90M → 2.37M` steps):** `wr100_everlight` averaged `0.25` (all-time peak **`0.34`** at `u222`), `wr100` hit `0.610` at `u250`, and `detD1` hit `0.98`, **while `el_relabel u200/u250` + `everlight_sil` (`EQ=4`) steadily eroded `Earthquake` logits (`-0.71 → -0.83`) and pushed `ab/g` upward**.
7. **Stage 11 — Self-Play & `Gauntlet` Elo Peak (`1872.4`) vs `Everlight` Meta/Mirror Collapse (`u251 → u279`, `2.37M → 2.65M` steps):** Training `wr100_self_snapshot` surged to **`0.64`** (`ep_wr=51.0%`), `v20_u279_ema mir` hit an all-time **`1872.4` Elo** and crushed `v15–v19` (`65–83%`) in H2H mirror, **yet `Live300 det EQ/Log` halved (`17/19 → 8/10`), `s19k` `EL` Meta `det` dropped `33.3% → 16.7%` (while `sto` held `29.2%`), and `EL` Hog Mirror fell to `20.8%` (`0/3 EQ/Log`)** before the `690`-minute wall limit halted the run at `u279/350`.

---

## 4. Detailed RL & Policy Diagnosis, `SIL` / `bc_aux` Forensics & Parameter Drift

### Diagnosis 1 (P0) — `el_relabel` (`SearchTeacher(d=1)`) Poisoned `bc_aux`, Doubled `AB0` Spam, & Regressed Micro-Tests

- **Verified Chunk Breakdown (`bc_aux_chunks_v20.pt`, `64` chunks):**
  - `25` micro-drill chunks (`23` play frames: `11` spell, `6` wb, `8` ability)
  - **`24` `el_relabel` chunks (`71` play frames: ONLY `6` spell frames [`8.45%`] vs `24` wb frames [`33.8%`] and `13` ability frames [`18.3%`])**
  - `15` surviving static `d0/d1` chunks (`43` play frames: `19` spell, `8` wb, `2` ability)
- **Three Destructive Effects:**
  1. **Displaced Static Spells With Weak Heuristic Plays:** Because [`_refresh_el_relabel_bc_aux`](../training/ppo_learner.py#L2634-L2650) kept `keep_static = 64 - 25 - 24 = 15`, `el_relabel` evicted `24` static `Search d0/d1` chunks (`bc_aux` spells dropped from `v19`'s `59` → `36`, `Earthquake` `28 → 14`). Worse, `SearchTeacher(d=1)` is far weaker than `v20` (`v20` beats `d=1` `100%`!), so relabeling real `Everlight` losses with `Search d1` injected suboptimal spatial tiles (`bc_aux` `w_tile_nll = 3.510`, `30.66% p_tile < 0.01`, `spell_slot_nll = 2.684`)!
  2. **Doubled `AB0` Ability Spam (`3.8 → 6.9 / game`):** `el_relabel` injected `13` ability frames (`18.3%` of its plays vs `4.7%` in static `d0/d1`), driving `ab/g` in `s19k` `EL` Meta from `3.8` (`v19`) → **`6.9/g` (`v20_u279_ema`)**, visibly manifesting as back-to-back `AB0` spam 1.0s apart (`2.81 → 3.16 elx` at `13.5s/14.5s` in `ep=1`, `2.27 → 2.63 elx` at `12.0s/13.0s` in `ep=6`, `2.07 → 2.43 elx` in `ep=12`, `1.84 → 2.20 elx` in `ep=19`).
  3. **Regressed Micro-Tests (`24/28 → 22/28`):** Training against `el_relabel` + losing `Earthquake` density caused `eq_hit_cannon_and_tower` (`u0` `0.673` → `u100` `0.016` → `u279` `0.314 < MightyMiner 0.491`) and `evo_cannon_barrage_defense` (`MightyMiner 0.716 > Cannon 0.279`) to fail.

### Diagnosis 2 (P0) — `everlight_sil` `Earthquake` Extinction (`1.8%`) & `u200 → u279` Self-Play Overfitting

| Pool (`chunks / valid / play / spell / wb`) | `Hog / FC / Can / Sk / ES / EQ / Log / MM` | `AWR w` (`p25 / med / mean / p75 / cap%`) | Checkpoint | `w_slot_nll` | `w_tile_nll` | `bc_aux_loss` | `p_slot<0.2` | `p_tile<0.01` | `spell` (`s / tl`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bc_aux_v20`** (`64 / 985 / 137 / 36 / 38`) | `27 / 5 / 11 / 29 / 13 /` **`14 / 22`** `/ 16` | `1.00` (fixed) | `v19_u280_ema` | `1.797` | `2.971` | `3.282` | `25.00%` | `25.55%` | `2.86 / 3.28` |
| | | | `v20_u100_best` | `1.881` | `3.155` | `3.459` | `23.15%` | `27.01%` | `3.32 / 3.29` |
| | | | `v20_u200_ema` | `1.484` | `3.580` | `3.274` | `21.30%` | `32.12%` | `2.41 / 3.64` |
| | | | **`v20_u279_ema`** | **`1.626`** | **`3.510`** | **`3.381`** | **`23.15%`** | **`30.66%`** | **`2.68 / 3.47`** |
| | | | `v20_u279_raw` | `1.685` | `3.531` | `3.451` | `25.00%` | `30.66%` | `2.83 / 3.41` |
| **`everlight_sil`** (`80 / 1859 / 223 / 20 / 66`) | `27 / 29 / 39 / 40 / 39 /` **`4 / 16`** `/ 29` | `1.32 / 1.72 / 1.64 / 2.00 / 35.0%` | `v19_u280_ema` | `0.654` | `2.775` | `2.041` | `11.59%` | `22.87%` | `1.49 / 1.26` |
| | | | `v20_u100_best` | `0.470` | `1.831` | `1.385` | `7.93%` | `13.90%` | `1.11 / 1.04` |
| | | | `v20_u200_ema` | `0.566` | `1.267` | `1.199` | `10.37%` | `5.38%` | `1.53 / 1.12` |
| | | | **`v20_u279_ema`** | **`0.357`** | **`0.780`** | **`0.747`** | **`5.49%`** | **`0.45%`** | **`1.25 / 0.88`** |
| | | | `v20_u279_raw` | `0.460` | `0.793` | `0.857` | `4.88%` | `1.79%` | `2.05 / 0.97` |
| **`mirror_sil`** (`48 / 1090 / 127 / 13 / 44`) | `15 / 10 / 29 / 26 / 23 /` **`6 / 7`** `/ 11` | `1.09 / 1.28 / 1.38 / 1.65 / 9.5%` | `v19_u280_ema` | `0.788` | `2.803` | `2.190` | `18.18%` | `25.20%` | `1.12 / 1.92` |
| | | | **`v20_u279_ema`** | **`0.414`** | **`1.181`** | **`1.004`** | **`4.55%`** | **`3.94%`** | **`1.09 / 2.19`** |

- **Why `u200 → u279` Collapsed on `Everlight` (`33.3% → 16.7%`) While Peaking in H2H (`69.6%` vs `v19`):**
  1. **Card-Blind Spell Quota Starved `Earthquake` (`4/223 = 1.8%`):** `bc_aux_sil_spell_quota=0.25` protected `20` spell chunks, but `BarbLog` (`16`) crowded out `Earthquake` (`4`).
  2. **Greedy Spell Starvation Re-emerged After `u200`:** On `ScriptedBot` (`Live300`), `det EQ/Log` collapsed **`17/19` (`u200`) → `8/10` (`u279_ema`) → `6/8` (`u279_raw`)**, while on `s19k` `EL` Meta, `u279_ema sto` cast **`16 EQ / 31 Log` (`29.2%` WR)** vs `u279_ema det`'s **`5 EQ / 6 Log` (`16.7%` WR)** — a `+12.5 pp` `sto > det` gap! And on `EL` Hog Mirror, `u279_ema det` cast **`0 EQ / 3 Log`** across 24 games (`20.8%` vs `v19`'s `50.0%`).
  3. **Self-Play Overfitting (`self_snapshot=0.36`):** In Stages 10–11, `wr100_self_snapshot` surged to `0.64`, tuning `v20_u279_ema` specifically to defeat `v15–v19` Hog mirrors (`20-4` vs `v15`, `16-7` vs `v19`) while **losing `10-13` internally to `v20_u200_ema`** and losing `5` `Everlight` Meta decks (`xbow_30`, `lavaloon`, `royal_giant`, `egiant_control`, `giant_skeleton_clone`) that `v19` (and `v20_u200_ema` on `lavaloon`, `royal_giant`, `egiant_control`) won!

### Diagnosis 3 (P1) — `MightyMiner` Opening Lock & Concrete `v19 W → v20 L` Replay Forensics

- **Opening Discipline:** Despite `high_elixir_play_min_elixir=0.985`, `high_elixir_empty_board_min_elixir=0.990`, and `hew=0.018`, `v20_u279_ema det` still opened at **`150.4` ticks (`7.5s`) / `8.68` elixir** with **`MightyMiner` in `15/24` (`62.5%`) `s19k` games** (`HogRider 3, ElectroSpirit 3, Skeletons 3`). In contrast, `v20_u279_ema sto` diversified openings (`MightyMiner 7, HogRider 6, BarbLog 3, ElectroSpirit 3, Skeletons 3, Firecracker 2`).
- **Concrete Play-by-Play Flipped Losses (`v19_u280_ema W → v20_u279_ema L` on `s19k`):**
  1. **`ep=1` (`xbow_30`, `v19 +3 [165.0s] → v20 -2 [184.1s]`):** Both opened `MightyMiner` + `HogRider`, but `v20` wasted two back-to-back `AB0`s at `13.5s/14.5s` (`2.81 → 3.16 elx`), defended `Xbow` `4.5s` later (`23.0s` vs `v19`'s `18.5s`), then double-spammed `AB0` again at `52.0s/53.0s` (`3.51 → 3.87 elx`), falling behind `1832 → 73 → 0` left HP (`-2` crowns).
  2. **`ep=6` (`lavaloon`, `v19 +1 [163.3s] → v20 -3 [105.2s]`):** `v19` played `ElectroSpirit [3,14] + Firecracker [8,10] + Skeletons [4,13]` at `18–20.5s`, melting `LavaHound` and taking an enemy tower before `60s` (`opp=[0, 799, 3497]`). `v20` again double-spammed `AB0` at `12.0s/13.0s` (`2.27 → 2.63 elx`), delayed `Firecracker` until `31.0s`, had zero air defense when `LavaLoon` hit, and got 3-crowned in `105.2s`!
  3. **`ep=12` (`egiant_control`, `v19 +1 [151.8s] → v20 -1 [184.1s]`):** `v19` pressed cleanly with `Firecracker` at `30.0s` (`[8,8]`) and `66.5s` (`[14,3]`), breaking `opp=[0, 1042, 769]` by `120s`; `v20` double-spammed `AB0` (`62.0s/63.0s`) and stalled out (`opp=[301, 1351, 4824]`, `-1`).
  4. **Contrast `L → W` (`ep=4`, `royal_hogs_eq`, `v19 -3 → v20 +2`):** `v20` skipped `AB0` early, played `Cannon [8,10]` (`28.5s`), and split `HogRider [16,14]` + `AB0` at `57.5s/59.5s` to snowball `opp=[0, 124, 4504]` at `120s`.

### Diagnosis 4 (P1/P0) — Module Parameter Drift, `snapshot_pool` & `2.51M` Capacity Wall

| Module Group | Params | `u0→u75e` | `u0→u100e` | `u0→u200e` | `u0→u275e` | `u0→u279e` | `u0→u279r` | `r↔e@279` | `u0→anc279` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `card_encoder` | `66,920` | `0.25%` | `0.28%` | `0.38%` | `0.40%` | `0.40%` | `0.41%` | `0.05%` | `0.13%` |
| `hand_slot_enc` | `7,168` | `3.25%` | `3.47%` | `4.49%` | `4.88%` | `4.88%` | `4.97%` | `0.51%` | `1.59%` |
| `spatial_stem` | `93,120` | `4.37%` | `4.91%` | `6.30%` | `6.75%` | `6.77%` | `7.03%` | `0.95%` | `2.20%` |
| `blocks` *(ResNet)* | `1,221,120` | `4.88%` | `5.49%` | `7.00%` | `7.61%` | `7.63%` | `7.85%` | `0.99%` | `2.48%` |
| `pool_proj` | `3,104` | `5.78%` | `6.18%` | `6.87%` | `7.49%` | **`7.51%`** | **`7.78%`** | `1.05%` | `2.52%` |
| `gru` | `689,664` | `4.22%` | `4.73%` | `6.03%` | `6.47%` | `6.48%` | `6.64%` | `0.78%` | `2.13%` |
| `action_head.type` | `22,276` | `2.02%` | `2.25%` | `2.93%` | `3.02%` | `3.02%` | `2.99%` | `0.46%` | `1.02%` |
| `action_head.slot` | `51,201` | `3.65%` | `4.22%` | `5.64%` | `6.04%` | `6.07%` | `6.30%` | `0.72%` | `1.97%` |
| `action_head.tile_conv` | `18,881` | `3.60%` | `4.13%` | `5.65%` | `6.04%` | `6.06%` | `6.28%` | `0.75%` | `1.95%` |
| `action_head.tile_prior` | `2,364` | `1.61%` | `2.08%` | `2.88%` | `2.75%` | `2.75%` | `2.73%` | `0.28%` | `0.98%` |
| `critic_head.v_full` | `49,409` | `2.91%` | `3.24%` | `4.58%` | `5.19%` | `5.21%` | `5.42%` | `0.65%` | `1.62%` |
| `critic_head.v_obs` | `50,049` | `2.82%` | `3.28%` | `5.29%` | `6.09%` | `6.12%` | `6.38%` | `0.58%` | `1.81%` |
| `critic_head.p_win` | `21,185` | `2.66%` | `3.09%` | `3.99%` | `4.50%` | `4.52%` | `4.68%` | `0.48%` | `1.42%` |
| `other` *(incl. encoders)* | `213,582` | `2.53%` | `2.85%` | `3.73%` | `4.00%` | `4.01%` | `4.12%` | `0.58%` | `1.29%` |

- **`snapshot_pool` & Persistent Multi-Matchup Capacity Ceiling:** Total self-play WR across the 12-slot sliding pool moved **`u100`: `434/868 (50.00%)`** → **`u200`: `711/1,498 (47.46%)`** → **`u275`: `606/1,336 (45.36%)`** → **`u279`: `625/1,372 (45.55%)`** (as older `v15..v19` seeds rotated out and stronger `v20` snapshots `4..15` rotated in). Yet across `v16 → v20`, the `2.51M` `v3.0` model has never held `>= 45%` against `17.4M` `Everlight v15` Meta (`15/24` `s19k` decks lost in both `v19` and `v20`). It lacked sufficient spatial/temporal capacity (`ObsEncoder v3.1` + `6.21M` `scaled_tpu_v31` `Z_2`, expandable to `~8M–10M`), explicit own-cycle tracking, and neural-value lookahead distillation to defend 25 distinct archetypes reliably.

### Diagnosis 5 (P1 — Resolved Post-`v20` & Operational Caveat) — Own-Cycle Blindness & Legacy Chunk-Cache Compatibility

- **Why Own-Cycle Blindness Handicapped `v16 → v20`:** Prior to the post-`v20` self-cycle patch, `ObsEncoder` fed only `next_id` plus `queue_mean` (an unordered average over the 4 out-of-hand cards) with no per-card `cards_until_hand` (`4 → 3 → 2 → 1 → 0`) counter. For a fast-cycle deck like `Hog 2.6 EQ`, winning hard Meta matchups (`lavaloon`, `xbow_30`, `royal_giant`, `drill_cycle`) hinges on knowing exact 4-card distance (e.g., cycling `Skeletons`/`ElectroSpirit` to bring `Firecracker` back in `ep=6 lavaloon`, or aligning `HogRider + Earthquake` together).
- **Post-`v20` Implementation (`sim/fog_of_war.py`, `features/encoder.py`, `models/dilated_resnet_gru.py`):**
  - Added FoW-compliant [`SelfCycleTracker`](../sim/fog_of_war.py) (tracks `played_queue` strictly from Actor-observable headers `hand_card`, `hand_pending`, `next_card`, `pending_card`/`pending_ticks`, never peeking at hidden `H_QUEUE` initial queue ordering; assigns `0` in hand, `1` for `next_card`, `4 → 3 → 2 → 1 → 0` across plays, and `-1` / `pos_known=0` for unrevealed initial queue cards until played or uniquely eliminated).
  - Wired `self_cycle_ids` `(B, 8)` + `self_cycle_meta` `(B, 8, 11)` into [`ObsEncoder`](../features/encoder.py) (and sanitized Actor `queue_ids` away from `H_QUEUE`), paired with permutation-invariant `self_cycle_enc` + `self_cycle_proj` in [`DilatedResNetGRU`](../models/dilated_resnet_gru.py) (`2,489,323` default params, `6,209,711` `scaled_tpu_v31` params, plus `from_checkpoint()` / `load_state_dict_compat()` for legacy `v15–v20` checkpoints).
- **Immediate Chunk-Cache Compatibility Hazard:** `_ACTOR_OBS_KEYS` in [`training/bc_warmstart.py`](../training/bc_warmstart.py) and `_ENCODER_KEYS` in [`training/ppo_learner.py`](../training/ppo_learner.py) now include `self_cycle_ids` and `self_cycle_meta`, and [`_compute_bc_aux_loss`](../training/ppo_learner.py#L2882-L2885) indexes `ch[k]` directly for every key in `_ACTOR_OBS_KEYS`. **Reusing pre-self-cycle `bc_aux_chunks_v20.pt` or `sil_chunks.pt` without regenerating them (or guarding missing keys) will raise `KeyError: 'self_cycle_ids'`.**

---

## 5. Detailed RL & Policy Improvement Plan (`TPU v5e-8` Primary + Optional `v21` T4 Track)

### Priority 0 (Primary Strategic Track — Unblock & Upgrade `TPU v5e-8` `ObsEncoder v3.1` + `Z_2` + Self-Cycle Fresh Start)

1. **Fix `gymnasium`, Guard Legacy Chunk Caches & Push Self-Cycle Code (`izyghk/royaleengine-tpu-v3-1-exit`):**
   - Add `("gymnasium", "gymnasium")` (and verify every runtime import of `training.tpu_exit_trainer`) inside `_ensure_tpu_light_deps()` in [`scripts/kaggle_tpu_kernel/train_tpu_exit.py`](../scripts/kaggle_tpu_kernel/train_tpu_exit.py#L173-L185) so `--no-deps` leaves `torch_xla` intact while giving `crforge_env/gym_env.py` `gymnasium`.
   - Guard or regenerate any cached `bc_aux` / `SIL` / `anchor` chunks lacking `self_cycle_ids` / `self_cycle_meta` (and use a fresh `sync_prefix`), then commit and push before triggering Kaggle kernels.
2. **Replace Heuristic `SearchTeacher(d=1)` Distillation With Neural `v_full + p_win` Lookahead `ExIt` (Plus Optional Full-Episode `Everlight` Data):**
   - `v20` proved that distilling `SearchTeacher(d=1)` (`el_relabel`) onto losing `Everlight` trajectories injects weak heuristic tiles, double-`AB0` spam, and spell starvation because `Search d1` is much weaker than the student—and `SearchTeacher(d=0/1)` does not plan around 4-card self-cycle timing.
   - **Caveat on `Everlight v15` mid-episode DAgger:** `FirstLightBatchedPolicyOpponent` is a stateful episode-long subprocess (`start_session` + step-by-step `step_batch`), not a single-state relabeler, and `Everlight` is not uniformly superhuman at `Hog 2.6 EQ` (`v19_u50_ema` beat it `62.5%` in Hog mirror). Therefore, prioritize **1-ply / 2-ply neural lookahead `ExIt` inside `VectorBattle` scored by `v_full + p_win`** (optionally supplemented by full-episode `Everlight`-played trajectories), which cleanly teaches the policy to exploit `self_cycle_meta` (`cards_until_hand`) and `ObsEncoder v3.1`.
3. **Prioritized Fictitious Self-Play (PFSP) Over `META_OPPONENT_DECKS`:**
   - Replace uniform cycling over the `25` Meta decks with **PFSP deck sampling** (`p(deck) ∝ (1 - ema_wr[deck])^2`), concentrating `Everlight` and `ExIt` rollouts on the `15` chronic losing matchups (`pekka_bridge_spam`, `goblin_giant_sparky`, `mk_ram_rider`, `balloon_cycle`, `recruits_fireball_bait`, `lumberloon_freeze`, etc.) without breaking `50/50` seat balance.
4. **Structural `Z_2` Equivariance, Per-Card `Earthquake` Quota, `AB0` Spam Guard & Self-Cycle Ablation Audit:**
   - Exact `Z_2` equivariance eliminates `mir_tv_tile = 0.121` structurally.
   - Protect `Earthquake` specifically (`min_eq_chunks >= 12` / dedicated `bc_aux_sil_eq_quota`) rather than pooling `EQ` with `BarbLog`.
   - Add an `AB0` duplicate-activation penalty / short cooldown (`ability_retrigger_min_ticks` or reward penalty when firing `AB0` within `2.0 s` of a previous `AB0` on the same champion without new damage) to cure `ep=1/6/12/19` double-`AB0` elixir waste.
   - Add a **sequential-rollout `self_cycle_meta` ablation check** (measuring `Δlogits` / `ΔP(slot)` when zeroing `self_cycle_meta` along a multi-step episode trace, plus `self_cycle_proj` drift) to confirm the policy actively uses `cards_until_hand`.

### Priority 1 (Optional Secondary `2× T4` `v21` Continuation Track — Only If Keeping Separate GPU Quota Active)

5. **Patch `v21` (`u1 → u350`) Warm-Started From `v20_u200_ema` via `load_state_dict_compat` (NOT `v20_u279_ema`):**
   - Self-cycle tracking (`2,489,323` params, `self_cycle_proj[-1]` zero-initialized on upgrade) raises `v21`'s upside over a plain `v3.0` continuation **provided legacy KL anchors are relaxed** so they do not suppress `self_cycle_proj` learning (`v20_u200_ema` and `v15_u293` anchors are blind to `self_cycle_meta`).
   - **Disable heuristic `el_relabel` (`bc_aux_el_relabel_interval: 0`)** and **never reuse `v20` `bc_aux`/`SIL` chunks**: generate fresh `bc_aux_chunks_v21.pt` (with `self_cycle_*` populated) and start with an empty `SIL` buffer.
   - **Relax KL anchors for self-cycle adaptation:** Set `frozen_bc_kl_coef: 0.0` and lighten `bc_kl_coef_start: 0.015 → 0.006 → 0.001` (refreshing the anchor every `50` updates so it absorbs `self_cycle_*` weights).
   - **Fix `opponent_mix` sum (`1.00`) & rebalance against self-play overfitting:** Cut `self_snapshot` (`0.36 → 0.28`), raise `everlight` (`0.42 → 0.54`) with PFSP over `META_OPPONENT_DECKS` and `everlight_sample_prob: 0.35` (`{R: 0.02, S: 0.08, T0: 0.06, D1: 0.02, EL: 0.54, SF: 0.28}`).
   - **Protect `Earthquake` separately in `SIL` (`bc_aux_sil_eq_quota: 0.15`, `bc_aux_sil_spell_quota: 0.30`)** and penalize back-to-back `AB0` spam + `MightyMiner` opening bias.

### Summary `v19 → v20 → Proposed TPU v3.1 / Optional v21` Diff Table

| Parameter / Mechanism | `v19` (`u1–280`) | `v20` (`u1–279`) | Proposed `TPU v3.1 ExIt` (Primary) / Optional `v21` (`2× T4`) | Target Effect |
| :--- | :---: | :---: | :--- | :--- |
| **Backbone & Init** | `2.51M v3.0`, `v18_u350` | `2.51M v3.0`, `v19_u280` | **Fresh `6.21M` `v3.1 Z_2 + self_cycle_obs` on `TPU v5e-8`** *(or `v20_u200_ema` via `load_state_dict_compat` on `T4`)* | Breaks `2.51M` capacity wall & adds explicit 4-card self-cycle tracking |
| **Relabel / `ExIt` Teacher** | Static `bc_aux` | `Search d1` `el_relabel` (`24` chunks) | **Neural `v_full/p_win` `ExIt` + optional full-ep `Everlight`** *(`v21`: `el_relabel=0`, fresh `bc_aux_chunks_v21.pt`)* | Eliminates `AB0` spam & weak `d1` tile poisoning; teaches `self_cycle_meta`; lifts `micro >= 25/28` |
| **KL Anchors & Caches** | `bc_kl=.035→.01`, `fbc=.025` | `bc_kl=.015→.003`, `fbc=.005→0` | **Fresh `u0` (no KL tether)** *(`v21`: `fbc=0.0`, `bc_kl=.006→.001`, empty `SIL`)* | Lets `self_cycle_proj` learn freely; avoids `KeyError` on legacy `v20` chunks |
| **SIL Spell Protection** | `spell_wb_quota=0.40` (`3.5% EQ`) | `spell_quota=0.25` (`1.8% EQ`) | **Per-card `EQ` quota (`>=15%`) + `spell_quota=0.30`** | Prevents `BarbLog` crowding out `Earthquake`; restores `EL` `EQ` |
| **Opponent Mix & Sampling** | `EL:.48 SF:.32 el_sto=.50` | `EL:.42 SF:.36 el_sto=.25` | **PFSP over `25` Meta decks + `EL:.54 SF:.28 el_sto=.35` (`1.00` sum)** | Attacks the `15` chronic losing Meta decks & fixes `EL` `p_win` Brier |
| **Mirror Averaging & `Z_2`** | Flat `2,307`-way avg | Factored `mir` avg (`1872.4` Elo!) | **Exact `Z_2` equivariant backbone (`mir_tv_tl == 0`)** | Keeps `1872+` Elo with zero inference mirror-avg cost |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Raw `--resume` From `v20_latest` (`u279 → u350`) Unchanged** | `v20/latest.pt` (`u279`, `16.7% EL Meta det`, `20.8% EL Hog Mirror`, `22/28 micro`, `EQ 1.8%` in `SIL`) | ~2.9 h (`2× T4`) | **REJECTED:** Resuming with heuristic `el_relabel`, `EQ`-starved `SIL`, and `self_snapshot=0.36` will worsen post-`u200` self-play overfitting (`u200` already beats `u279` `13-10` and `33.3% > 16.7%` vs `EL`), and legacy `v20` chunk caches lack `self_cycle_*` keys. |
| **Option B: Start Fresh From `u0` on Same `2.51M` `v3.0` (`2× T4`)** | Fresh `bc_init` (`u0`) | ~20 h (`2× T4`) | **REJECTED:** `v16 → v20` (`~80+ h` T4) already proved `2.51M` `v3.0` on-policy PPO hits a ceiling around `33–38%` `EL` Meta regardless of seed. |
| **Option C: Start Fresh on Scaled `TPU v5e-8` Track (`6.21M` `ObsEncoder v3.1` + `Z_2` + `self_cycle_obs` + Neural `ExIt` + PFSP) [PRIMARY RECOMMENDED]** | Fresh scaled `6.21M` `v3.1 Z_2` + self-cycle backbone (`20 h/wk` separate TPU quota) | ~9 h (`TPU v5e-8`) | **PRIMARY RECOMMENDED:** The TPU kernel already allocated `TpuV5E8` and failed only on missing `gymnasium`. Starting fresh learns `self_cycle_enc` natively from step 0 with zero legacy KL tether and directly resolves the capacity, lookahead, and Meta-deck coverage walls. |
| **Option D: Optional Patched `v21` Continuation From `v20_u200_ema` (`u1 → u350`) [SECONDARY PARALLEL TRACK]** | `v20/ckpt_u200.pt` via `load_state_dict_compat` (`33.3% EL Meta det`, `1746.7 mir Elo`, `17/19` `Live300` spells, `23/28` micro, `13-10` vs `v20_u279`) | ~10.5 h (`2× T4`) | **SECONDARY OPTIONAL (Separate T4 Quota Only):** Self-cycle tracking (`self_cycle_proj[-1]` zero-init) raises upside ONLY if `el_relabel=0`, fresh `bc_aux_chunks_v21.pt` + empty `SIL` are used, KL anchors are relaxed (`fbc=0.0, bc_kl=0.006→0.001`), `EQ` SIL quota + `AB0` guard are added, and `opponent_mix` sums to `1.00` (`EL: 0.54, SF: 0.28`). |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh Verdict:** **Start fresh on the scaled `TPU v5e-8` track (`6.21M` `ObsEncoder v3.1` + `Z_2` + `self_cycle_obs` + neural `v_full/p_win` `ExIt` + PFSP) as the PRIMARY path — DO NOT raw-resume `v20_u279` or start fresh on `2.51M` `v3.0` on T4. Self-cycle tracking strengthens the fresh-TPU decision (native step-0 learning with zero legacy KL tether) while raising optional `v21` (`2× T4` from `v20_u200_ema`) upside if legacy KL anchors and chunk caches are properly adjusted.**
2. **Ordered Next Steps:**
   1. **Unblock `TPU v5e-8`, Guard Chunk Caches & Push Code (`~15 min`):** Add `("gymnasium", "gymnasium")` to `_ensure_tpu_light_deps()` in [`scripts/kaggle_tpu_kernel/train_tpu_exit.py`](../scripts/kaggle_tpu_kernel/train_tpu_exit.py#L173-L185), verify all `training.tpu_exit_trainer` imports under `--no-deps`, add a legacy-chunk schema guard (missing `self_cycle_ids`/`self_cycle_meta`) in [`training/ppo_learner.py`](../training/ppo_learner.py) / [`training/tpu_exit_trainer.py`](../training/tpu_exit_trainer.py), and push the self-cycle changes before launching Kaggle kernels.
   2. **Upgrade & Launch `TPU v3.1 + Z_2 + Self-Cycle` (`izyghk/royaleengine-tpu-v3-1-exit`):** Replace heuristic `SearchTeacher(d=1)` relabeling with **neural `v_full + p_win` lookahead `ExIt`** (optionally supplemented by full-episode `Everlight` data) and add **PFSP sampling over the `25` `META_OPPONENT_DECKS`** so the `6.21M` policy learns to exploit `self_cycle_meta` across the `15` losing Meta decks.
   3. **Fix `Earthquake` `SIL` Starvation & `AB0` Double-Spam (`training/ppo_learner.py`):** Protect `Earthquake` with its own per-card `SIL` quota (`>= 15%`) separate from `BarbLog`, and penalize back-to-back `AB0` spam within `2.0 s` (`6.9/g → ~3.5/g`).
   4. **Optional Parallel `v21` on `2× T4` (Separate GPU Quota Only):** Warm-start from `v20/ckpt_u200.pt` via `load_state_dict_compat` (`zero_init_new_branches=True`), set `bc_aux_el_relabel_interval=0`, generate fresh `bc_aux_chunks_v21.pt` with an empty `SIL` buffer, relax KL anchors (`frozen_bc_kl_coef=0.0`, `bc_kl_coef_start=0.006→0.001`), set a valid `1.00`-sum `opponent_mix={R:0.02, S:0.08, T0:0.06, D1:0.02, EL:0.54, SF:0.28}` (with PFSP over Meta decks and `everlight_sample_prob=0.35`), and verify locally via `pytest tests/ -v`.
   5. **Evaluate With Sequential Self-Cycle Probes & Factored Mirror Averaging:** Keep factored `_greedy_actions_with_mirror_avg` enabled for `v3.0` (`v21`) evaluations until exact `Z_2` (`TPU v3.1`) ships, and include a sequential-rollout `self_cycle_meta` ablation check in the post-run audit.
