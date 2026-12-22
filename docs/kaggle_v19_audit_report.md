# RoyaleEngine Kaggle `phase2b_hog26_2p4m_v19` (`u1 → u280`) Audit, Policy Diagnosis & Decision Report

**Date:** 2026-12-22  
**Audited Run:** `phase2b_hog26_2p4m_v19` (single-session Kaggle `2× Tesla T4 DDP` run `u1 → u280`, git commit `21bb7f6`, config [`configs/phase2b_hog26_2p4m.yaml`](../configs/phase2b_hog26_2p4m.yaml), executed via Kaggle kernel [`izyghk/notebookf4964cd2cc`](../scripts/kaggle_kernel/kernel-metadata.json); **`41,528.65 s` [`11.54 h`] learner wall time**, `42,357.6 s` kernel log time, ending cleanly via graceful `max_wall_minutes=690.0` stop at **`upd=280/350`** with **`KernelWorkerStatus.COMPLETE`**)  
**Verified Artifacts (`runs/phase2b_hog26_2p4m_v19/`):**
- `kaggle_phase2b_hog26_2p4m_v19.yaml` (`07590d3263fc4244` — `0.01 MB`)
- `kaggle_u1_u280.log` (`7fa99c3dc61cc093` — `0.77 MB`, `13,434` lines)
- `metrics.jsonl` (`a7b7e8073d52f3dd` — `0.39 MB`, `280` unique monotonic rows `u1..u280`)
- `bc_aux_chunks_v19.pt` (`0a2e2e5962f20e65` — `65.32 MB`, `64` static teacher + micro-drill chunks: `24 d0 + 24 d1(h=40) + A/B/D/F/G` drills, `1,530` valid frames, `186` play frames, `59` spell frames = `31.7%`, `12` ability frames)
- `sil_chunks.pt` (`48736d5cb31d26af` — `130.77 MB`, `80` `everlight` + `48` `mirror` advantage/probability-gated online SIL chunks)
- `best_det.pt` (`4d270f6d9541792f`, `91.40 MB`, `u50`, `472,903` steps, `ema=4ad76bb77fe73466`, `raw=4ad76bb77fe73466`, `7` snaps)
- `best_el.pt` (`3bddeaecd9694720`, `91.39 MB`, `u50`, `472,903` steps — cross-verified identical `raw` & `ema` hashes to `best_det.pt`)
- `top_det_u50.pt` (`cae618d03ff4e70f`, `91.40 MB`, `u50`, `472,903` steps — cross-verified identical `raw` & `ema` hashes to `best_det.pt`)
- `ckpt_u100.pt` (`028ff00cb6ea4923`, `101.06 MB`, `u100`, `947,297` steps, `ema=fe58d6239b27235f`, `raw=fe58d6239b27235f`, `9` snaps)
- `top_det_u175.pt` (`22d3fd47a88146ef`, `115.55 MB`, `u175`, `1,658,577` steps, `ema=ec6eaafe4256e75e`, `raw=ec6eaafe4256e75e`, `12` snaps)
- `ckpt_u200.pt` (`bb4dbb6f81915afc`, `115.54 MB`, `u200`, `1,895,623` steps, `ema=0bb198f6f45020ae`, `raw=0bb198f6f45020ae`, `12` snaps)
- `top_det_u200.pt` (`486dea8560554989`, `115.55 MB`, `u200`, `1,895,623` steps — cross-verified identical `raw` & `ema` hashes to `ckpt_u200.pt`)
- `latest.pt` (`360979d305c1766e`, `115.51 MB`, `u280`, `2,654,546` steps, `ema=fb404b1263b67c25`, `raw=4558f569d744929d`, `anchor=267580344c6cd447`, `frozen_bc=5874f6224b9c98e0`, `12` snaps)  
**Comparison Baselines:** [`phase2b_hog26_2p4m_v18`](kaggle_v18_audit_report.md) (`v18_u350_ema`: `41.7% det / 37.5% sto / 33.3% mir` `EL` Meta in `v18` audit [`16.7% det` on paired `s19k` seeds below], `33.3%` `EL` Hog Mirror, `1666.7 mir` Elo, `90.3–95.2%` `@10` freeze, `22–24/28` micro), [`phase2b_hog26_2p4m_v17`](kaggle_v17_audit_report.md) (`v17_u272_ema`), [`phase2b_hog26_2p4m_v16`](kaggle_v16_audit_report.md) (`v16_u100_best`), [`phase2b_hog26_2p4m_v15`](kaggle_v15_audit_report.md) (`v15_u293_ema`), `SearchTeacher(depth=0/1)`, `Everlight v15` (`v15-general-il100-kl5e-2-v80.pt`, `17,423,923` params)  
**Model Preset:** Production Phase 2A/2B Backbone A `DilatedResNetGRU` (`2,512,356` total parameters, `channels=96, num_blocks=6, dilations=[1,2,4,1,2,4], global_dim=192, gru_dim=256`, `encoder_version: v3.0`; **2× Nvidia Tesla T4 DDP**, `48` total envs [`24`/rank] / `4` threads [`2`/rank], `steps_per_rollout=192`, `num_minibatches=4`, `max_frames_per_microbatch=512`, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`)  
**Run Span & Stability:** `280` updates · `2,654,546` env steps · `41,528.65 s` (`11.54 h`) · **`63.92` effective decisions/s** · `6,959` episodes (`2,966W / 3,991L / 2D / 0T / 0F` = `42.62%` training WR under `48%` `Everlight` mix, **`0` faults**, `0` truncations) · `9,692 / 74,773` (`12.96%`) intra-window chaining.

---

## Executive Summary

**Overall Verdict:** `v19` (`21bb7f6`) executed cleanly for `280` updates (`11.54 h`) with **zero faults, zero truncations, zero positive `policy_loss` updates (`0/280`)**, and **100% cured `v18`'s P0 `@10` clean-midgame freeze (`85–97% → 0.0%` across every local Gauntlet and Everlight eval and `10/12` Kaggle `DET_EVAL`s)** — unlocking `best_det.pt`, `best_el.pt`, and `top_det_*` saving and delivering **new all-time project records in `Everlight` Hog 2.6 EQ Mirror (`62.5%` at `u50`, `50.0%` at `u280`), H2H Hog Mirror supremacy (`14-9 det / 13-9 sto` vs `v18_u350_ema`, `13-7` vs `v17_u272_ema`, `12-9` vs `v15_u293_ema`), `24/28` Micro-Tests (`det & mir`, solving `evo_cannon_barrage_defense` and `mighty_miner_4card_cycle_multi_deploy`), and `Z_2` symmetry (`mir_tv_tile = 0.0771 < 0.10`), while tying the `1666.7` Elo peak (`u280_ema sto`)**. Despite those major tactical and mirror gains, **`v19` still failed the `>= 45–50%` `Everlight` Meta exit gate (`25.0% det / 33.3% sto / 12.5% mir` on paired `s19k` vs `v18_u350_ema`'s `16.7%` on the exact same seeds; `0.25–0.33` on Kaggle `s20k` `DET_EVAL`), suffered a `sto > det > mir` inversion (`33.3% → 25.0% → 12.5%`), degraded `p_win` Brier on `Scripted/d0/d1` (`0.195/0.228/0.189`), and hit the `690`-minute wall limit at `u280/350`.**

### Key Breakthroughs in `v19` (`u1 → u280`)
1. **`@10` Clean-Midgame Freeze 100% Cured (`85–97% → 0.0%`) & `best_*` Saving Restored:**
   - Combining `high_elixir_play_margin_coef=0.10` (`>=0.97`, `margin=1.0`), `lambda_high_elixir_wait=0.030` (any non-pending legal card), `bc_aux_type_weight=0.08` (`>=0.90`), and `force_opening_play=False` pushed `[9.0, 9.7)` `P(PLAY)` from `0.395 (g=-0.496)` at `u50` → **`0.604 (g=+0.431)`** at `u280_ema`.
   - Across all `10` Gauntlet evals (`s10k`) and all `14` `v19` Everlight evals (`s19k`), **zero clean frames ever reached `>= 9.7` elixir (`w10_clean = [0, 0]`)**, compared to `v18_u350_ema`'s `35/38` (`92.1%`) clean `@10` freezes on the exact same `s19k` seeds.
2. **All-Time `Everlight` Hog Mirror Record & H2H Supremacy Over Every Prior Champion:**
   - Against `Everlight v15` playing Hog 2.6 EQ Mirror (`s19k`, `24g`), **`v19_u50_ema det` scored `15-9-0` (`62.5%`, `cd=+0.667`)** and **`v19_u280_ema det` scored `12-12-0` (`50.0%`, `cd=+0.167`)**, surpassing `v17`/`v18`'s `41.7%` ceiling.
   - In 24-game H2H Hog 2.6 EQ Mirror (`s15k`), **`v19_u280_ema` defeated every prior champion**: **`14-9-0-1` (`60.9% sr`, `+0.042 cd`) `det` & `13-9-0-2` (`59.1% sr`, `+0.125 cd`) `sto` vs `v18_u350_ema`**, **`13-7-0-4` (`65.0% sr`, `+0.292 cd`) vs `v17_u272_ema`**, and **`12-9-0-3` (`57.1% sr`, `+0.167 cd`) vs `v15_u293_ema`**.
3. **28 Micro-Tests (`24/28` `det & mir`), `Z_2` Symmetry Pass (`0.0771`), & `1666.7` Elo:**
   - `v19_u280_ema` and `v19_u280_raw` both hit **`24/28` (`85.7%`) in `det` and `mir`**, permanently solving **`evo_cannon_barrage_defense`** (`u200+`) and **`mighty_miner_4card_cycle_multi_deploy`** (`u280`).
   - Shared-probe spatial mirror TV dropped below the `< 0.10` gate (`mir_tv_tile = 0.0560–0.0771`), and `v19_u280_ema_sto` swept `Random=100%`, `Scripted=87.5%`, `Search d0=91.7%`, `Search d1=100%` for **`1666.7` Elo**.

### Why `v19` Still Missed the `Everlight` Meta Exit Gate
1. **P0-1 — Greedy & Mirror-Average Spell Suppression (`sto 33.3% > det 25.0% > mir 12.5%` Inversion):** On `s19k` `Everlight` Meta, `v19_u280_ema sto` cast **`16 EQ / 41 Log`** (`33.3%` WR), whereas `det` dropped to **`6 EQ / 11 Log`** (`25.0%`) and `mir` collapsed to **`2 EQ / 13 Log`** (`12.5%`). Both `raw_sl_mean` drift (`+0.55 ± 1.30`, `HogRider +2.85` vs `Earthquake -0.21`) and flat `2307`-way probability averaging in [`_greedy_actions_with_mirror_avg`](../eval/gauntlet.py#L665-L698) suppress asymmetric flatter-tile spells (`H_tl=2.44`) relative to peaked troop tiles (`HogRider H_tl=0.55`).
2. **P0-2 — `everlight_sil` Still `Earthquake`-Starved (`3.5%` = `7/198` Plays) vs Diverging Off-Policy `static_bc_aux` (`w_slot_nll: 1.477 → 1.772`):** Because [`_is_sil_chunk_priority`](../training/ppo_learner.py#L2491-L2495) pooled `is_spell_play OR is_wincon_bldg_play`, `HogRider/Cannon` (`49` frames) filled the `0.40` quota while **`Earthquake` stayed at `7` frames (`3.5%`)**. Meanwhile `static_bc_aux` drifted further off-policy (`w_slot_nll=1.772`, active `bc_aux_loss` peaking at `4.3733` at `u227`).
3. **P1-1 — Premature/Stereotyped Openings (`15/24` `MightyMiner` Openings at `7.0s / 8.48 elx`) & Early Tempo Loss:** Disabling `force_opening_play` alongside `high_elixir_play_margin` (`>=0.97`) + `hew=0.030` pushed average opening plays `2.5s` earlier than `v18_u350` (`139.2` vs `189.6` ticks) with `MightyMiner` in `62.5%` of games, flipping `mortar_bait` and `drill_cycle` from `v18` wins into `v19` losses.
4. **P1-2 — `EL=0.48` Throughput Tax (`63.92 sps`, Early Wall-Stop at `u280`) & `p_win` Brier Inversion:** Raising `Everlight` mix `0.35 → 0.48` + `everlight_sample_prob=0.50` improved `EL` `p_win` Brier (`0.191 → 0.141`) while hurting `Scripted/d0/d1` Brier (`0.126/0.152/0.080 → 0.195/0.228/0.189`) and slowing `sps` by `9%` so the run hit `max_wall_minutes=690` at `u280/350`.
5. **P0-3 (Structural) — `2.51M` On-Policy PPO Capacity Wall vs `17.4M` `Everlight v15`:** Across `v16 → v19`, training `wr100_everlight` remained bounded at `0.17–0.20` (`0.1759` in `v19`) and `16/24` Meta decks lost in both `v18` and `v19` on `s19k`, confirming that breaking `>= 45–50%` consistently across `det/sto/mir` requires fixing spell/opening calibration on `2× T4` AND executing the `ObsEncoder v3.1` + `TPU v5e-8` `ExIt` scaling track (currently `KernelWorkerStatus.QUEUED`).

### `v15 → v16 → v17 → v18 → v19` Exit-Gate Scorecard

| Exit Gate (`v19` Phase 2B) | Target | `v15_u293_ema` (`det`) | `v16_u100_best` (`det/mir`) | `v17_u272_ema` (`det/sto/mir`) | `v18_u350_ema` (`det/sto/mir`) | `v19_u50_ema` (`det/mir`) | `v19_u200_ema` (`det/sto/mir`) | `v19_u280_raw` (`det`) | `v19_u280_ema` (`det/sto/mir`) | Status (`v19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gauntlet vs `Random` (24g)** | `>= 95%` | `95.8%` | `95.8 / 100%` | `100 / 100 / 100%` | `100 / 100 / 100%` | `100 / 100%` | `100 / 95.8 / 100%` | `100.0%` | **`100 / 100 / 100%`** | **PASS** |
| **Gauntlet vs `ScriptedBot` (24g)** | `>= 70%` | `83.3%` | `66.7 / 79.2%` | `70.8 / 62.5 / 70.8%` | `83.3 / 79.2 / 83.3%` | `79.2 / 79.2%` | `75.0 / 70.8 / 83.3%` | `79.2%` | `79.2 /` **`87.5`** `/ 79.2%` | **PASS (all modes)** |
| **Gauntlet vs `SearchTeacher(d=0)` (24g)** | `>= 75%` | `95.8%` | `91.7 / 91.7%` | `100 / 91.7 / 95.8%` | `91.7 / 87.5 / 95.8%` | `91.7 / 95.8%` | `87.5 / 70.8 / 91.7%` | `91.7%` | `91.7 / 91.7 /` **`95.8%`** | **PASS (all modes)** |
| **Gauntlet vs `SearchTeacher(d=1)` (12g)** | `>= 75%` | **`100.0%`** | `100 / 91.7%` | `100 / 91.7 / 100%` | `91.7 / 100 / 100%` | `100 / 91.7%` | `100 / 83.3 / 91.7%` | **`100.0%`** | **`100 / 100 / 100%`** | **PASS (`100%` all modes)** |
| **Anchored Gauntlet Elo** | climb | `1650.3` | `1515.4 / 1580.9` | `1606.6 / 1496.3 / 1580.9` | `1606.6 / 1580.9 /` **`1666.7`** | `1606.6 / 1606.6` | `1557.5 / 1413.3 / 1606.6` | `1606.6` | `1606.6 /` **`1666.7`** `/ 1634.9` | **TIED PEAK (`1666.7 sto`)** |
| **vs `Everlight v15` Meta (24g, `s=19k`)** | `>= 45–50%` | `12.5%` | `25.0 / 33.3%` | `37.5 / 16.7 / 8.3%` | `16.7%` *(paired; `v18` audit `41.7/37.5/33.3%`)* | **`33.3%`** `(det)` | `25.0 / 33.3 / 29.2%` | `20.8%` | `25.0 /` **`33.3`** `/ 12.5%` | **GAP (`sto` beats `v18` paired, `<45%`)** |
| **vs `Everlight v15` Hog Mirror (24g)** | `>= 45–50%` | `37.5%` | `41.7%` (`mir`) | `41.7%` | `33.3%` *(41.7 @ u300)* | **`62.5%`** `(+0.67)` | `20.8%` `(-1.21)` | — | **`50.0%`** `(+0.17)` | **NEW ALL-TIME PASS (`62.5% u50, 50.0% u280`)** |
| **H2H Mirror vs Prior Champions (`s15k`)** | `>= 50%` | — | `47.6%` vs `v15` | `50/55%` vs `v15` | `76/81%` vs `v15`, `42%` vs `v17` | `30.4%` vs `v18` | `36.4 det / 43.5 sto` vs `v18` | — | **`60.9 det / 59.1 sto`** vs `v18` · **`65.0%`** vs `v17` · **`57.1%`** vs `v15` | **DOMINANT PASS (beats all 3!)** |
| **Det-vs-Sto / Mir Parity (`EL` `s19k`)** | `< 5.0 pp` | `-4.2 pp` | `-8.3 pp` | `+20.8 / +29.2 pp` | `+4.2 / +8.3 pp` | `+12.5 pp` (`det>sto`) | `-8.3 / -4.2 pp` | — | `-8.3 / +12.5 pp` (`sto>det>mir`) | **INVERTED (`sto` best, `mir` `-12.5 pp`)** |
| **High-Elixir Freeze (`@10` clean / raw)** | `< 2.0%` | `0.00%` | `100%` (`5/5`) | `85.7%` (`6/7`) | `92.1%` (`35/38 cln` `EL s19k`) | **`0/0 (0.0%)`** | **`0/0 (0.0%)`** | **`0/0 (0.0%)`** | **`0/0 (0.0%)`** | **PASS (100% CURED)** |
| **Micro-Tests Total ([`micro_tests.py`](../eval/micro_tests.py))** | `>= 25 / 28` | `22 / 28` | `21 / 28` | `21 / 22 / 22` | `22 / 24 / 22` | `22 / 22 / 22` | `23 / 22 / 24` | **`24 / 22 / 24`** | **`24 / 22 / 24`** | **GAP (`24/28`, 1 short of `25`)** |
| **Card Balance (`Hog/EQ/Log` / 300 `det`)** | balanced | `30 / 9 / 5` | `30 / 5 / 1` | `29 / 14 / 4` | `26 / 19 / 18` *(paired `s3333`)* | `20 / 13 / 13` | `32 / 9 / 12` | `27 / 18 / 14` | **`27 / 18 / 16`** *(EL `6/11`)* | **BALANCED on `Scripted`, STARVED vs `EL det`** |
| **Symmetry (`mir_tv_tl`, probe `s7777`)** | `< 0.10` | `0.1120` | — | — | `0.0847` *(v19 probe)* | **`0.0655`** | **`0.0737`** | **`0.0766`** | **`0.0771`** | **PASS (`< 0.10` all ckpts)** |
| **`p_win` Brier (`S / D0 / D1` · `EL det`)** | `< 0.18` | `.137/.124/— · .245` | `.235/.137/— · .278` | `.137/.131/.106 · .208` | `.126/.152/.080 · .191` | `.174/.151/.071 · .238` | `.144/.198/.122 · .223` | `.221/.223/.178 · .170` | `.195/.228/.189 ·` **`.141`** | **MIXED (`EL` improved `.141`, `S/D0/D1` degraded)** |

*(Note: `v18_u350_ema` `s19k` `EL` Meta was re-run side-by-side on the exact same `v19` `s19k` seeds [`4-20-0 = 16.7%` vs `10-14-0 = 41.7%` in the `v18` audit's seed layout], confirming `24`-game `s19k` seed variance and giving an exact apples-to-apples paired baseline; `v18_u350_ema` `s7777` `mir_tv_tile=0.0847` and `s3333` `det` counts `26/19/18` were likewise measured on the `v19_u280_ema`-driven shared probe trace.)*

---

## 1. Operational Timeline, Checkpoint-Saving Recovery & Throughput Analysis

### 1.1 Single-Session Execution Timeline (`u1 → u280`, `2× Tesla T4 DDP`)

| Kernel / Wall Time | Event / Telemetry |
| :---: | :--- |
| `37.4 s` | Detected `2 × Tesla T4` GPUs (`CPUs=4`), hydrated seeds (`init=v18/ckpt_u350.pt`, `ema=True`, `soup_alpha=0.00`; `frozen_bc=v15/latest.pt`; `5` snapshots: `v15_u293, v16_u100_best, v17_u272, v18_u300, v18_u350`). |
| `77.1 s` | Pre-started `Everlight` batch server (`cuda:0`, `v15-general-il100-kl5e-2-v80.pt`) before JVM/DDP init (`24` envs & `2` threads/rank). |
| `93.8 s` | Loaded `init_checkpoint=v18/ckpt_u350.pt (ema=True)` cleanly (`resume=False`, fresh `update=0`). |
| `293.4 s` | Built **`bc_aux_chunks_v19.pt`**: `64` chunks (`1,530` valid frames, `186` play frames, `59` spell frames = `31.7%`, `12` ability frames across `24 d0 + 24 d1(h=40) + A/B/D/F/G` drills). |
| `u50` (`7,460.5 s`) | First `best_det.pt`, `best_el.pt`, and `top_det_u50.pt` saved (`detEL=0.33, comp=0.800, w10_cln=0.000`); fired `[ANCHOR_REFRESH] detMean=0.94`. |
| `u100` (`14,785.3 s`) | `ckpt_u100.pt` saved; `[ANCHOR_REFRESH] detMean=0.92`; only eval showing `w10_cln=0.500` alongside `u125`. |
| `u150` (`22,309.8 s`) | `[ANCHOR_REFRESH] detMean=0.88`; `w10_cln=0.000` restored, `micro=0.82`. |
| `u175` (`26,129.6 s`) | `top_det_u175.pt` saved (`detEL=0.25, comp=0.764, w10_cln=0.000`). |
| `u200` (`29,939.5 s`) | `ckpt_u200.pt` & `top_det_u200.pt` saved (`detEL=0.33, comp=0.781, micro=0.86, w10_cln=0.000`); `[ANCHOR_REFRESH] detMean=0.83`. |
| `u250` (`37,449.8 s`) | `[ANCHOR_REFRESH] detMean=0.79`; `detEL=0.29, rawEL=0.29, micro=0.86, w10_cln=0.000`. |
| `u280` (`42,342.2 s`) | Graceful `max_wall_minutes=690.0` stop at `upd=280` (`2,654,546` env steps, `41,528.65 s` learner elapsed); wall-stop `DET_EVAL` (`detEL=0.25, rawEL=0.12, comp=0.751`, preceding row in `metrics.jsonl` logged `u280` at `detEL=0.29, comp=0.763`); synced `latest.pt`, `metrics.jsonl`, `sil_chunks.pt` cleanly, ending **`KernelWorkerStatus.COMPLETE`** at `42,357.6 s`. |

### 1.2 Throughput, `best_*` Saving Recovery & TPU Track Status

- **Checkpoint-Saving Bug Fixed (`8/8` Expected Saves Produced):** Decoupling `best_*` saving from raw `det_wait10_rate` (`det_eval_wait10_hard_gate: false`, gating penalty on `det_wait10_clean_rate`) completely eliminated `v18`'s lockout: `best_det.pt`, `best_el.pt`, and `3` `top_det_*` checkpoints (`u50`, `u175`, `u200`) saved cleanly. (Note that `ckpt_u100.pt`, `top_det_u50.pt`, `top_det_u175.pt`, and `ckpt_u200.pt` all happened to align on `save_every_updates=25` / `EMA` sync boundaries where `raw_sha16 == ema_sha16`, whereas `latest.pt` at `u280` diverged cleanly between `raw` [`4558f569d744929d`] and `ema` [`fb404b1263b67c25`].)
- **Why `v19` Hit the `11.5h` Wall at `u280/350` (`-9.0%` `sps` vs `v18`):** Increasing `everlight` mix (`0.35 → 0.48`, `~23` envs vs `~16.8`) added more `17.4M`-parameter `FirstLight` subprocess IPC + `cuda:0` inference overhead than cutting `search_d1` (`0.15 → 0.05`) saved, dropping throughput from `70.27` (`v18`) to **`63.92` effective decisions/s** (and `58.3 sps` in `u251–280` as `EL` games lengthened). Thus `max_wall_minutes=690.0` stopped `v19` `70` updates (`~665k` steps) short of the `u350` cosine target (`lr` stopped at `3.67e-5` instead of `3.00e-5`).
- **Parallel TPU Track Status:** `izyghk/royaleengine-tpu-v3-1-exit` (`21bb7f6` Java fix) remains **`KernelWorkerStatus.QUEUED`** with `0` log lines and `0` output files, so the scaled `ObsEncoder v3.1` + `Z_2` `ExIt` track has not started executing yet.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 `v18 → v19` Config & Code Diff (`21bb7f6`) & Measured Impact

| Component | `v18` (`1e09c03` + `4f23870`) | `v19` (`21bb7f6`) | Measured Impact in `v19` |
| :--- | :---: | :---: | :--- |
| **Init & Seeds** | `v17_u272_ema`, `5` snaps (`v15..v17`) | **`v18_u350_ema` (`soup_alpha=0.0`), `fbc=v15`, `5` snaps (`v15..v18_u350`)** | **WORKED:** Beat `v18`, `v17`, and `v15` `57–65%` in H2H Hog Mirror by `u280` |
| **`@10` Standoff Fix** | `hew=0.005`, `force_opening_play=True`, no margin loss, `bc_aux_type_weight=0.0` | **`hew=0.030` (any non-pending), `force_opening_play=False`, `hi_margin=0.10 (@0.97, 1.0)`, `bc_aux_type_w=0.08 (@0.90)`** | **OVER-CURED:** `w10_clean = 0/0` everywhere (`[9.0, 9.7)` `P(PLAY)=0.604`), **but opened `2.5s` earlier (`15/24` `MightyMiner`)** |
| **Clean `w10` Gating** | Hard `w10 <= 0.02` lockout (`0` `best_*` saves) | **`det_wait10_clean_rate` tracked, `det_eval_wait10_hard_gate=false`** | **COMPLETELY FIXED:** `best_det.pt`, `best_el.pt`, `top_det_u50/175/200` saved cleanly |
| **`AWR-SIL` & `bc_aux`** | `beta=0.50, max=2.5`, unstratified SIL (`6.7%` spells), `bc_aux_coef: .008→.004` | **`beta=0.25, max=2.0`, `sil_spell_wb_quota=0.40`, `bc_aux_coef: .005→.002` (`sample_frac=0.35`)** | **PARTIAL:** AWR cap fell `53.4% → 33.3%`, `micro` hit **`24/28`**, **but `EL SIL` `EQ` stayed `7/198` (`3.5%`) & `static` NLL rose `1.477→1.772`** |
| **Opponent Mix** | `R:.05 S:.10 T0:.10 D1:.15 EL:.35 SF:.25`, `el_sample=False` | **`R:.02 S:.08 T0:.05 D1:.05 EL:.48 SF:.32`, `everlight_sample_prob=0.50`** | **MIXED:** Saved `D1/R` waste, lifted `EL` Hog Mirror to `62.5%/50.0%`, **but dropped `sps` `-9%` (`u280` stop) & degraded `S/D0/D1` `p_win` Brier** |

### 2.2 Full 11-Stage Training Telemetry (`metrics.jsonl`, `280` Updates) & `DET_EVAL` Milestones

| Stage (Updates) | `ΔSteps` | Dur (`s`) | `sps` | Ep (`W%`) | `WR100` | `R / S / T0 / D1 / EL / SF` | `pg_loss` (`t / s / tl`) | `pPl` | `ch%` | `hT / hSm / hTl` | `bc / fbc` | `mir` | `aux` *(act)* | `EV` | `vf / vo` | `pwB` | `kl (t / s / tl)` | `lr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Init (`1–25`)** | `236.4k` | `3,097` | `76.3` | `603 (44.1%)` | `.440` | `.80/.71/.69/.90/.19/.58` | `-.01919` `(-.0006/-.0098/-.0150)` | `.167` | **`14.6%`** | `.091/.838/2.28` | `.076/.608` | `.035` | `2.246` | `.914` | `.0115/.0618` | `.100` | `.00110/.00307/.01038` | `9.92e-5` |
| **2. Early (`26–50`)** | `236.5k` | `3,548` | `66.7` | `628` (**`47.3%`**) | `.468` | `1.00/.77/.82/.92/.18/.57` | `-.01885` `(-.0008/-.0096/-.0146)` | `.162` | `14.5%` | `.093/.851/2.14` | `.179/.613` | `.038` | `1.882` | `.927` | `.0104/.0562` | `.093` | `.00085/.00244/.00945` | `9.67e-5` |
| **3. Dip1 (`51–75`)** | `237.0k` | `3,636` | `65.2` | `612 (43.8%)` | `.448` | `1.00/.77/.89/.94/.17/.61` | `-.01796` `(-.0006/-.0089/-.0141)` | `.161` | `13.7%` | `.093/.859/2.29` | `.187/.608` | `.038` | `2.293` | `.938` | `.0098/.0498` | **`.084`** | `.00080/.00300/.00846` | `9.25e-5` |
| **4. `u100` (`76–100`)** | `237.4k` | `3,676` | `64.6` | `618 (40.9%)` | `.407` | `1.00/.74/.89/.95/.13/.60` | `-.01733` `(-.0008/-.0081/-.0141)` | `.158` | `11.9%` | `.102/.839/2.32` | `.226/.648` | `.037` | `2.460` | `.920` | `.0108/.0546` | `.093` | `.00075/.00250/.00706` | `8.70e-5` |
| **5. Trough (`101–125`)** | `237.2k` | `3,725` | `63.7` | `617 (43.3%)` | `.415` | `1.00/.68/.86/.96/.18/.52` | `-.01698` `(-.0008/-.0081/-.0133)` | `.157` | `13.7%` | `.106/.827/2.41` | `.211/.672` | `.039` | `2.174` | `.915` | `.0111/.0588` | `.090` | `.00066/.00254/.00766` | `8.04e-5` |
| **6. Mid (`126–150`)** | `237.1k` | `3,758` | `63.1` | `619 (41.0%)` | `.417` | `1.00/.67/.81/.95/.16/.54` | `-.01597` `(-.0008/-.0071/-.0135)` | `.157` | `13.9%` | `.108/.840/2.31` | `.261/.685` | `.039` | `2.244` | `.922` | `.0112/.0548` | `.086` | `.00072/.00198/.00672` | `7.30e-5` |
| **7. Rebuild (`151–175`)** | `237.0k` | `3,853` | `61.5` | `606 (39.8%)` | `.407` | `1.00/.62/.82/.95/.16/.50` | `-.01546` `(-.0008/-.0071/-.0126)` | `.163` | `13.1%` | `.102/.819/2.28` | `.237/.652` | `.040` | `2.380` | `.913` | `.0115/.0573` | `.091` | `.00048/.00160/.00531` | `6.52e-5` |
| **8. `u200` (`176–200`)** | `237.0k` | `3,808` | `62.2` | `620 (43.1%)` | `.419` | `1.00/.61/.83/.96/.18/.54` | `-.01486` `(-.0009/-.0067/-.0121)` | `.161` | `11.6%` | `.104/.847/2.30` | `.271/.692` | `.039` | `2.316` | `.923` | `.0114/.0567` | `.099` | `.00052/.00153/.00409` | `5.73e-5` |
| **9. Surge (`201–225`)** | `236.9k` | `3,791` | `62.5` | `621 (39.9%)` | `.416` | `1.00/.68/.84/.98/.19/.47` | `-.01300` `(-.0007/-.0058/-.0109)` | `.165` | `13.0%` | `.105/.836/2.20` | `.261/.668` | `.039` | `2.260` | `.913` | `.0119/.0574` | `.096` | `.00042/.00127/.00369` | `4.99e-5` |
| **10. Peak (`226–250`)** | `236.9k` | `3,745` | `63.3` | `642 (45.6%)` | `.438` | `1.00/.75/.88/.98/`**`.20`**`/.49` | `-.01252` `(-.0007/-.0054/-.0107)` | `.156` | `13.4%` | `.116/.806/2.11` | `.317/.754` | `.040` | **`2.687`** | `.919` | `.0118/.0547` | `.091` | `.00033/.00083/.00273` | `4.32e-5` |
| **11. Wall (`251–280`)** | `285.1k` | `4,890` | `58.3` | `773 (40.4%)` | `.416` | `1.00/.80/.92/.98/.19/.46` | `-.01188` `(-.0006/-.0058/-.0091)` | `.154` | `10.3%` | `.122/.831/2.06` | `.300/.824` | `.040` | `2.420` | `.921` | `.0116/.0588` | `.093` | `.00026/.00084/.00199` | `3.67e-5` |

*(Run-wide telemetry: `policy_loss` mean **`-0.01575`**, median `-0.01538`, min `-0.02397`, **max `-0.00803`**, **`0 / 280` positive**; `pg_type` mean `-0.00073`, max `+0.00064`, `3/280` > 0; `wr100_everlight` mean **`0.1759`**, max **`0.28`** at `u26`, `1` zero count; `wr100_self_snapshot` mean `0.5323`; `bc_aux_loss` [140 active]: mean **`2.3069`**, min `1.4199` at `u41`, **max `4.3733` at `u227`**; `h_slot_multi` mean `0.8355` [`0.7702–0.9183`]; `h_tile` mean `2.2438` [`1.9843–2.4851`]; `p_play` mean `0.1599` [`0.1356–0.1876`]; `bc_kl` mean `0.2310`, `frozen_bc_kl` mean `0.6776`, `mir_kl` mean `0.0385`; cumulative chaining `9,692 / 74,773` = **`12.96%`**.)*

#### All 12 Kaggle `DET_EVAL` Milestones (`s20k`) + `u1`

| Update | `env_steps` | `WR100` | `WR_S / T0 / D1 / EL / SF` | `DET_EVAL` (`S / T0 / D1 / EL / rawEL`) | `w10` (`cln`) | `mic` | `comp` | `pg_loss` (`t / s / tl`) | `bc_kl` / `fbc_kl` | `aux` *(coef)* | `EV` | `kl (t / s / tl)` (`clip_tl`) | `lr` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `9,464` | `.000` | `—` | `—` | `—` | `—` | `—` | `-.0145` `(-.0007/-.0103/-.0182)` | `.008 / .523` | `2.291 (.0050)` | `.952` | `.00382/.00431/.04447 (.121)` | `1.00e-4` |
| **`25`** | `236,399` | `.500` | `.78/.78/.91/.26/.51` | `.83 / .92 / 1.00 /` **`.33`** `/ .17` | `.000 (.000)` | `.82` | `.788` | `-.0236` `(-.0007/-.0129/-.0167)` | `.141 / .606` | `1.777 (.0048)` | `.882` | `.00068/.00360/.00844 (.063)` | `9.92e-5` |
| **`50`** | `472,903` | `.560` | `.78/.85/.93/.21/.66` | **`.92`** `/ .96 / 1.00 /` **`.33`** `/ .12` | `.667 (.000)` | `.79` | **`.800`** | `-.0114` `(-.0002/-.0077/-.0163)` | `.184 / .574` | `0.000 (.0046)` | `.918` | `.00038/.00160/.02998 (.069)` | `9.67e-5` |
| **`75`** | `709,853` | `.320` | `.75/.90/.94/.13/.63` | `.79 / .88 / 1.00 / .21 / .12` | `1.000 (.000)` | `.75` | `.725` | `-.0140` `(-.0007/-.0074/-.0099)` | `.199 / .639` | `2.906 (.0044)` | `.952` | `.00110/.00306/.00823 (.064)` | `9.25e-5` |
| **`100`** | `947,297` | `.310` | `.74/.88/.95/.18/.60` | **`.92`** `/ .92 / .92 / .25 / .17` | `.833 (.500)` | `.75` | `.597` | `-.0119` `(-.0004/-.0068/-.0078)` | `.237 / .631` | `0.000 (.0042)` | `.898` | `.00077/.00216/.00760 (.061)` | `8.70e-5` |
| **`125`** | `1,184,458` | `.460` | `.69/.85/.97/.18/.56` | `.88 /` **`1.00`** `/ .92 / .17 / .29` | `.667 (.500)` | `.75` | `.580` | `-.0176` `(-.0006/-.0088/-.0138)` | `.217 / .684` | `1.721 (.0039)` | `.916` | `.00074/.00204/.00622 (.058)` | `8.04e-5` |
| **`150`** | `1,421,598` | `.440` | `.63/.80/.95/.12/.57` | `.79 / .96 / 1.00 / .08 / .25` | `1.000 (.000)` | `.82` | `.718` | `-.0169` `(-.0004/-.0076/-.0149)` | `.240 / .659` | `0.000 (.0037)` | `.943` | `.00033/.00166/.00566 (.062)` | `7.30e-5` |
| **`175`** | `1,658,577` | `.450` | `.62/.82/.96/.19/.49` | `.79 / .96 / 1.00 / .25 / .17` | `.000 (.000)` | `.82` | `.764` | `-.0144` `(-.0006/-.0078/-.0100)` | `.251 / .656` | `2.844 (.0035)` | `.880` | `.00051/.00152/.00355 (.033)` | `6.52e-5` |
| **`200`** | `1,895,623` | `.420` | `.65/.84/.96/.23/.47` | `.79 / .88 / 1.00 /` **`.33`** `/ .25` | `1.000 (.000)` | **`.86`** | `.781` | `-.0123` `(-.0009/-.0062/-.0085)` | `.307 / .720` | `0.000 (.0033)` | `.895` | `.00058/.00125/.00425 (.044)` | `5.73e-5` |
| **`225`** | `2,132,485` | `.420` | `.69/.84/.99/.14/.49` | `.83 / .88 / 1.00 / .25 /` **`.38`** | `.000 (.000)` | `.82` | `.758` | `-.0124` `(-.0009/-.0057/-.0096)` | `.318 / .684` | `2.113 (.0031)` | `.921` | `.00019/.00073/.00197 (.023)` | `4.99e-5` |
| **`250`** | `2,369,401` | `.420` | `.79/.90/.97/.25/.53` | `.79 / .79 / 1.00 / .29 / .29` | `.000 (.000)` | **`.86`** | `.756` | `-.0111` `(-.0004/-.0063/-.0074)` | `.294 / .764` | `0.000 (.0029)` | `.920` | `.00034/.00090/.00208 (.025)` | `4.32e-5` |
| **`275`** | `2,607,009` | `.390` | `.81/.92/.98/.22/.46` | `.75 / .88 / 1.00 / .29 / .21` | `.000 (.000)` | **`.86`** | `.763` | `-.0113` `(-.0009/-.0056/-.0078)` | `.327 / .907` | `1.809 (.0026)` | `.904` | `.00049/.00069/.00165 (.015)` | `3.77e-5` |
| **`280`** | `2,654,546` | `.390` | `.77/.91/.98/.18/.51` | `.75 / .88 / 1.00 / .29 / .21` | `.000 (.000)` | **`.86`** | `.763` | `-.0097` `(-.0003/-.0045/-.0081)` | `.372 / .846` | `0.000 (.0026)` | `.936` | `.00013/.00047/.00153 (.015)` | `3.67e-5` |

*(Note: After `metrics.jsonl` logged `u280`, the wall-stop `DET_EVAL` in `kaggle_u1_u280.log` at `42,320.9 s` scored `detS=0.79, detT=0.83, detD1=1.00, detEL=0.25, detEL_raw=0.12, micro=0.86, w10=0.000(cln=0.000), comp=0.751`.)*

### 2.3 24-Game Multi-Deck Gauntlet & `SearchTeacher(d=1)` Benchmark (`seed_base=10_000`)

Evaluated locally via `VectorBattle(12, 4)` (`META_OPPONENT_DECKS`, balanced seats, `decision_ticks=10` + `fast_chain_ticks=1`, `max_fast_chain=3`, `0` faults):

| Checkpoint (Mode) | `Random` (24g, `cd`) | `Scripted` (24g, `cd`) | `Search d=0` (24g, `cd`) | `Search d=1` (12g, `cd`) | `@10` Clean / Raw | `p_win` Mean (`S / T0 / D1`) | `p_win` Brier (`S / T0 / D1`) | Anchored Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v18_u350_ema` (`det/mir`)** *(ref)* | `100 / 100%` | `83.3 / 83.3%` | `91.7 / 95.8%` | `91.7 / 100%` | `95.2% (20/21)` | `.673/.698/.784` (`det`) | **`.126 / .152 / .080`** | `1606.6 /` **`1666.7`** |
| **`v19_u50_ema` (`det`)** | **`100.0% (+2.50)`** | `79.2% (+1.08)` | `91.7% (+1.13)` | **`100.0% (+2.17)`** | **`0/0 (0.0%)`** | `.682 / .674 / .801` | `.1735 / .1509 / .0713` | `1606.6` |
| **`v19_u50_ema` (`mir`)** | **`100.0% (+2.71)`** | `79.2% (+1.33)` | **`95.8% (+1.75)`** | `91.7% (+2.08)` | **`0/0 (0.0%)`** | `.663 / .648 / .772` | `.1532 / .1663 / .0948` | `1606.6` |
| **`v19_u100_ema` (`det`)** | `95.8% (+2.63)` | `66.7% (+0.71)` | **`100.0% (+1.50)`** | **`100.0% (+2.33)`** | **`0/0 (0.0%)`** | `.542 / .633 / .712` | `.1777 / .2042 / .1512` | `1557.5` |
| **`v19_u200_ema` (`det`)** | **`100.0% (+2.63)`** | `75.0% (+1.13)` | `87.5% (+1.29)` | **`100.0% (+2.25)`** | **`0/0 (0.0%)`** | `.584 / .579 / .749` | `.1441 / .1980 / .1220` | `1557.5` |
| **`v19_u200_ema` (`sto`)** | `95.8% (+2.42)` | `70.8% (+0.71)` | `70.8% (+0.71)` | `83.3% (+1.08)` | **`0/0 (0.0%)`** | `.604 / .529 / .682` | `.2077 / .1991 / .1374` | `1413.3` |
| **`v19_u200_ema` (`mir`)** | **`100.0% (+2.58)`** | `83.3% (+1.17)` | `91.7% (+1.63)` | `91.7% (+1.92)` | **`0/0 (0.0%)`** | `.604 / .598 / .734` | `.1902 / .2636 / .1357` | `1606.6` |
| **`v19_u280_raw` (`det`)** | **`100.0% (+2.67)`** | `79.2% (+1.25)` | `91.7% (+1.33)` | **`100.0% (+2.17)`** | **`0/0 (0.0%)`** | `.578 / .601 / .687` | `.2208 / .2225 / .1783` | `1606.6` |
| **`v19_u280_ema` (`det`)** | **`100.0% (+2.71)`** | `79.2% (+1.29)` | `91.7% (+1.54)` | **`100.0% (+2.25)`** | **`0/0 (0.0%)`** | `.559 / .608 / .669` | `.1949 / .2277 / .1890` | `1606.6` |
| **`v19_u280_ema` (`sto`)** | **`100.0% (+2.67)`** | **`87.5% (+1.29)`** | `91.7% (+1.38)` | **`100.0% (+2.08)`** | **`0/0 (0.0%)`** | `.638 / .579 / .709` | `.2269 / .2168 / .1537` | **`1666.7`** |
| **`v19_u280_ema` (`mir`)** | **`100.0% (+2.71)`** | `79.2% (+1.21)` | **`95.8% (+1.46)`** | **`100.0% (+2.25)`** | **`0/0 (0.0%)`** | `.602 / .594 / .733` | `.1743 / .2389 / .1439` | `1634.9` |

### 2.4 24-Game `Everlight v15` Meta & Hog Mirror (`seed_base=19_000`)

Evaluated via `FirstLightBatchedPolicyOpponent` (`24` games each on identical `19000..19023` seeds, `0` faults):

| Matchup (`24` Games Each) | WR (`W-L-D`) | Crown Diff | Avg Len | `c/g` (Own / Opp) | `ab/g` (Own / Opp) | `EQ / Log` | `w10` (`raw / clean`) | `open_t / open_e / play_e` | `p_win` (`Brier`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v18_u350_ema det` vs `EL det`** *(paired)* | `16.7%` (`4-20-0`) | `-1.458` | `164.9s` | `29.6 / 21.6` | `4.3 / 0.2` | `10 / 8` | `47/51` (`35/38`) | `189.6 / 9.10 / 3.85` | `0.415 (0.1908)` |
| **`v19_u50_ema det` vs `EL det`** | **`33.3%`** (`8-16-0`) | **`-0.708`** | `170.6s` | `31.3 / 21.5` | `4.9 / 0.3` | `2 / 8` | **`0/0 (0/0)`** | `131.2 / 8.34 / 3.73` | `0.436 (0.2376)` |
| **`v19_u50_ema sto` vs `EL det`** | `20.8%` (`5-19-0`) | `-1.167` | `167.4s` | `30.5 / 21.7` | `5.1 / 0.0` | `24 / 40` | `0/0 (0/0)` | `129.6 / 8.31 / 3.65` | `0.402 (0.1919)` |
| **`v19_u100_ema det` vs `EL det`** | `20.8%` (`5-19-0`) | `-1.333` | `166.8s` | `30.1 / 21.2` | `4.8 / 0.2` | `2 / 5` | `0/0 (0/0)` | `139.6 / 8.48 / 3.84` | `0.360 (0.1738)` |
| **`v19_u200_ema det` vs `EL det`** | `25.0%` (`6-18-0`) | `-1.083` | `174.1s` | `32.7 / 22.8` | `5.5 / 0.1` | `2 / 10` | `0/0 (0/0)` | `152.5 / 8.71 / 3.82` | `0.356 (0.2233)` |
| **`v19_u200_ema sto` vs `EL det`** | **`33.3%`** (`8-16-0`) | `-1.000` | `172.0s` | `31.7 / 20.8` | `5.2 / 0.3` | `21 / 32` | `0/0 (0/0)` | `148.3 / 8.64 / 3.72` | `0.322 (0.1998)` |
| **`v19_u200_ema mir` vs `EL det`** | `29.2%` (`7-17-0`) | `-0.958` | `166.9s` | `31.1 / 21.1` | `4.4 / 0.2` | `4 / 13` | `0/0 (0/0)` | `152.5 / 8.71 / 3.72` | `0.380 (0.1811)` |
| **`v19_u280_raw det` vs `EL det`** | `20.8%` (`5-19-0`) | `-1.083` | `177.8s` | `33.2 / 23.8` | `3.9 / 0.3` | `13 / 12` | `0/0 (0/0)` | `140.0 / 8.49 / 4.07` | `0.294 (0.1696)` |
| **`v19_u280_ema det` vs `EL det`** | `25.0%` (`6-18-0`) | `-1.458` | `163.5s` | `29.3 / 20.8` | `3.8 / 0.4` | **`6 / 11`** | **`0/0 (0/0)`** | `139.2 / 8.48 / 4.05` | `0.308 (`**`0.1410`**`)` |
| **`v19_u280_ema sto` vs `EL det`** | **`33.3%`** (`8-16-0`) | `-0.792` | `172.0s` | `32.5 / 21.6` | `4.4 / 0.2` | **`16 / 41`** | `0/0 (0/0)` | `136.2 / 8.43 / 3.80` | `0.379 (0.1640)` |
| **`v19_u280_ema mir` vs `EL det`** | `12.5%` (`3-21-0`) | `-1.500` | `161.0s` | `29.0 / 21.1` | `3.9 / 0.2` | **`2 / 13`** | `0/0 (0/0)` | `139.2 / 8.48 / 4.07` | `0.310 (0.1316)` |
| **`v19_u280_ema sto` vs `EL sto`** | `16.7%` (`4-20-0`) | `-1.625` | `165.4s` | `30.4 / 23.5` | `4.2 / 0.2` | `27 / 30` | `0/0 (0/0)` | `137.1 / 8.44 / 3.71` | `0.319 (`**`0.1072`**`)` |
| **`v19_u50_ema det` (`Hog 2.6 EQ`)** | **`62.5%`** (`15-9-0`) | **`+0.667`** | `183.0s` | `33.8 / 29.4` | `4.5 / 0.8` | `0 / 5` | `0/0 (0/0)` | `131.2 / 8.34 / 3.89` | `0.507 (0.1890)` |
| **`v19_u200_ema det` (`Hog 2.6 EQ`)** | `20.8%` (`5-19-0`) | `-1.208` | `181.0s` | `33.2 / 30.8` | `4.2 / 0.9` | `1 / 5` | `0/0 (0/0)` | `152.5 / 8.71 / 4.04` | `0.322 (0.1027)` |
| **`v19_u280_ema det` (`Hog 2.6 EQ`)** | **`50.0%`** (`12-12-0`) | **`+0.167`** | `182.7s` | `33.6 / 29.9` | `4.6 / 1.2` | `2 / 7` | `0/0 (0/0)` | `139.2 / 8.48 / 4.20` | `0.366 (0.1829)` |

- **Deck Coverage & Paired Flips (`v18_u350_ema → v19_u280_ema det` on `s19k`):** Across `det/sto/mir`, `v19_u280_ema` won over `9` `META_OPPONENT_DECKS` (`drill_cycle`, `egiant_control`, `egolem_battle_healer`, `giant_skeleton_clone`, `lavaloon`, `miner_wb_magic_archer`, `royal_giant`, `splashyard`, `xbow_30`), while `v19_u50_ema det` beat `8` decks (`egiant_control`, `giant_skeleton_clone`, `golem_beatdown`, `lavaloon`, `log_bait_classic`, `royal_giant`, `royal_hogs_eq`, `xbow_30`). On exact paired `det` seeds (`v18_u350_ema → v19_u280_ema`), **`4` games flipped `L → W`** (`xbow_30`, `lavaloon`, `royal_giant`, `miner_wb_magic_archer`), **`2` flipped `W → L`** (`mortar_bait`, `drill_cycle`), `2` stayed `W` (`egiant_control`, `giant_skeleton_clone`), and `16` stayed `L`.

### 2.5 28 Deterministic Tactical Micro-Tests & `t=0` Failing-Drill Logit Forensics

| Category (Drills) | `v18_u350_ema` (`det/sto/mir`) | `v19_u50_ema` (`det/sto/mir`) | `v19_u100_ema` (`det/sto/mir`) | `v19_u200_ema` (`det/sto/mir`) | `v19_u280_raw` (`det/sto/mir`) | `v19_u280_ema` (`det/sto/mir`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_anti_eq_cannon` (4) | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | `4 / 4 / 4` | **`4 / 4 / 4`** |
| `B_barb_barrel` (4) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` |
| `C_skeletons_micro` (4) | `4 / 4 / 4` | `4 / 4 / 3` | `3 / 4 / 3` | `4 / 4 / 4` | `4 / 4 / 4` | **`4 / 4 / 4`** |
| `D_evo_king_discipline` (3) | `2 / 3 / 2` | `2 / 2 / 2` | `2 / 2 / 2` | **`3 / 3 / 3`** | **`3 / 3 / 3`** | **`3`** `/ 2 /` **`3`** |
| `E_espirit_reset` (3) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 3 / 3` | **`3 / 3 / 3`** |
| `F_hog_eq_offense` (4) | `3 / 3 / 3` | `3 / 3 / 3` | `3 / 2 / 3` | `3 / 2 / 3` | `3 / 3 / 3` | `3 / 2 / 3` |
| `G_mighty_miner_post2025` (4) | `2 / 3 / 2` | `2 / 2 / 3` | `2 / 2 / 2` | `2 / 2 / 3` | **`3`** `/ 2 /` **`3`** | **`3`** `/ 2 /` **`3`** |
| `H_dual_ability_economy` (2) | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` | `1 / 1 / 1` |
| **Total (28)** | `22 / 24 / 22` | `22 / 22 / 22` | `21 / 20 / 21` | `23 / 22 /` **`24`** | **`24`** `/ 22 /` **`24`** | **`24`** `/ 22 /` **`24`** |

- **Newly Solved in `v19` (`+2` `det` / `+2` `mir` over `v18_u350_ema`):**
  1. `evo_cannon_barrage_defense` (`D`): Finally solved cleanly by `u200_ema` (`det/sto/mir`), `u280_raw` (`det/sto/mir`), and `u280_ema` (`det/mir`) (breaking `v18`'s chronic `MightyMiner 0.73–0.88` override).
  2. `mighty_miner_4card_cycle_multi_deploy` (`G`): Solved by `u280_raw` & `u280_ema` (`det/mir`), lifting `v19_u280` to `24/28`.
- **The 4 Remaining Chronic Failures (`v19_u280_ema det` `t=0` Logit Forensics):**
  1. `eq_spell_finish_low_tower` (`F`): `t=0 p_play=0.9509` (plays immediately!), **but `Skeletons P=0.6322 (-0.874) > ElectroSpirit P=0.3345 (-1.510) > Firecracker P=0.0185 (-4.404) > Earthquake P=0.0148 (-4.631)`** (`u280_raw`: `EQ=0.0221`; `u50_ema`: `EQ=0.0340`). Even on a lethal finishing tower, `Earthquake` sits `-3.76` logits below `Skeletons`!
  2. `barb_barrel_vs_goblin_barrel` (`B`): `t=0 p_wait=1.000` (all checkpoints), `Earthquake 0.5331 (+0.234) > BarbLog 0.4669 (+0.101)`.
  3. `mighty_miner_latest_copy_ability_retarget` (`G`): `t=0 p_wait=0.9997, p_ab0=0.0003` (all checkpoints).
  4. `dual_ability_champion_plus_hero_control` (`H`): `t=0 p_wait=0.8053, p_play=0.0740, p_ab0=0.0004` (`HogRider 0.6789 (+0.592)` — got more passive than `u50_ema`'s `p_wait=0.1370`).

### 2.6 24-Game Head-to-Head Hog 2.6 EQ Mirror Matrix (`max_ticks=6000`, `seed_base=15_000`, `0` Faults)

| Matchup | Mode | WR (`W-L-D-T`) | Score Rate | Crown Diff | Avg Len | Spells (`EQ / Log`) | `w10` (`raw/clean`) | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v19_u50_ema` vs `v18_u350_ema`** | `det` | `29.2%` (`7-16-0-1`) | `30.43%` | `-0.542` | `202.4s` | `2 / 6` | `0/0 (0/0)` | Early `@10` fix lost mirror edge (`EQ=2`) |
| **`v19_u200_ema` vs `v18_u350_ema`** | `det` | `33.3%` (`8-14-0-2`) | `36.36%` | `-0.333` | `201.9s` | `5 / 3` | `0/0 (0/0)` | Still trailing `v18` mid-run (`EQ=5`) |
| **`v19_u200_ema` vs `v18_u350_ema`** | `sto` | `41.7%` (`10-13-0-1`) | `43.48%` | `-0.167` | `190.3s` | `24 / 26` | `0/0 (0/0)` | `sto` narrowed gap as spells came back |
| **`v19_u280_ema` vs `v18_u350_ema`** | `det` | **`58.3%` (`14-9-0-1`)** | **`60.87%`** | **`+0.042`** | `198.2s` | `9 / 9` | `0/0 (0/0)` | **Clear late breakout over `v18_u350` (`+5` games)** |
| **`v19_u280_ema` vs `v18_u350_ema`** | `sto` | **`54.2%` (`13-9-0-2`)** | **`59.09%`** | **`+0.125`** | `210.2s` | `41 / 47` | `0/0 (0/0)` | **Also beat `v18_u350` in `sto` (`+4` games)** |
| **`v19_u280_ema` vs `v17_u272_ema`** | `det` | **`54.2%` (`13-7-0-4`)** | **`65.00%`** | **`+0.292`** | `226.9s` | `19 / 15` | `0/0 (0/0)` | **Reversed `v18`'s `8-11` loss to `v17_u272`** |
| **`v19_u280_ema` vs `v15_u293_ema`** | `det` | **`50.0%` (`12-9-0-3`)** | **`57.14%`** | **`+0.167`** | `201.6s` | `17 / 13` | `0/0 (0/0)` | **Dominated `v15` cleanly (`+3` games)** |
| **`v19_u280_ema` vs `v19_u200_ema`** | `det` | `41.7%` (`10-10-0-4`) | `50.00%` | `-0.042` | `219.9s` | `8 / 8` | `0/0 (0/0)` | Even in direct `u280` vs `u200` mirror |

---

## 3. Stage-by-Stage Learning Narrative (`Stage 0 → Stage 11`), Shared Probe & Live Rollouts

### 3.1 Shared 400-Step Probe (`seed=7777`, Driver: `v19_u280_ema`) & Live 300-Play `ScriptedBot` Rollouts (`seed=3333`)

#### Conditional Card Preference `P(slot = card | legal & >=2 slots)` (`logit_cent, tile_H`) on Shared 400-Step Probe

| Card (`Hog 2.6 EQ`) | `v18_u350_ema` (`u0`) | `v19_u50_ema` | `v19_u100_ema` | `v19_u200_ema` | `v19_u280_raw` | `v19_u280_ema` | Trend (`u0 → u280_ema`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HogRider`** | `.893 (+2.46, 0.74)` | `.893 (+2.63, 0.66)` | `.861 (+2.37, 0.63)` | `.783 (+1.86, 0.64)` | **`.933 (+3.28, 0.55)`** | **`.899 (+2.85, 0.55)`** | Sharper wincon focus (`H_tl 0.74 → 0.55`, `+2.85` logit) |
| **`Firecracker`** | `.484 (+1.02, 1.18)` | `.290 (+0.14, 0.97)` | `.394 (+0.42, 1.03)` | `.326 (+0.14, 0.94)` | `.336 (+0.17, 1.06)` | `.323 (+0.17, 0.99)` | Moderated & tightened (`H_tl 1.18 → 0.99`) |
| **`Cannon`** | `.262 (+0.14, 1.38)` | `.332 (+0.14, 1.42)` | `.286 (+0.03, 1.48)` | `.299 (+0.01, 1.90)` | `.266 (-0.13, 1.60)` | `.285 (-0.04, 1.68)` | Slightly higher prob (`0.262 → 0.285`), broader tiles |
| **`Skeletons`** | `.366 (+0.30, 1.23)` | `.334 (+0.18, 1.53)` | `.303 (+0.08, 1.62)` | `.297 (+0.05, 1.36)` | `.342 (+0.20, 1.42)` | `.396 (+0.39, 1.37)` | Recovered late (`+0.39`) |
| **`Earthquake`** | `.234 (-0.65, 1.90)` | `.235 (-0.34, 1.97)` | `.248 (-0.29, 2.13)` | `.266 (-0.13, 2.54)` | `.283 (-0.06, 2.31)` | `.251 (-0.21, 2.44)` | Relative slot logit improved (`-0.65 → -0.21`), **but tile entropy spread (`1.90 → 2.44`)** |
| **`BarbLog`** | `.232 (-0.36, 2.98)` | `.293 (-0.01, 2.46)` | `.271 (-0.09, 2.40)` | `.278 (-0.07, 2.59)` | `.273 (-0.09, 2.36)` | `.277 (-0.06, 2.45)` | Gained relative preference (`-0.36 → -0.06`), sharper (`2.98 → 2.45`) |
| **`MightyMiner`** | `.253 (+0.06, 3.29)` | `.231 (-0.04, 3.15)` | `.262 (+0.10, 3.25)` | `.279 (+0.14, 3.10)` | `.299 (+0.20, 3.33)` | `.278 (+0.13, 3.32)` | Steady mid-pack priority (`+0.13`) |

*(Note: On the `v19_u280_ema`-driven `s7777` 400-step trace, `ElectroSpirit` had `n=0` multi-slot occurrences; `0` frames reached `>= 5.0` except `23` in `[7, 9)`, and `0` reached `>= 9.0`.)*

#### Shared Probe (`P(PLAY)`, Spatial Concentration, Raw Slot Logits, Mirror TV) & Live 300-Play `ScriptedBot` Rollouts

| Checkpoint | `[0,3) / [3,5) / [7,9)` | `tot_std` | `top1 / H_tl` | `raw_sl_mean ± std` | `mir_tv (T / S / Tl)` | Live `det` (`Hog/FC/Can/Sk/ES/EQ/Log/MM`) | `Left%` | Live `sto` (`EQ / Log`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`v18_u350_ema`** | `.018 / .109 / .078` | `3.18` | `.539 / 1.79` | `+0.15 ± 1.59` | `(.0033, .0111, .0847)` | `26 / 40 / 40 / 57 / 53 / 19 / 18 / 47` | `41.3%` | `25 / 32` |
| **`v19_u50_ema`** | `.017 / .046 / .091` | `2.98` | `.410 / 1.98` | `+0.01 ± 0.76` | `(.0009, .0075,` **`.0655`**`)` | `20 / 42 / 48 / 58 / 55 / 13 / 13 / 51` | `35.7%` | `16 / 23` |
| **`v19_u100_ema`** | `.017 / .034 / .046` | `2.85` | `.473 / 2.05` | `+0.15 ± 0.77` | `(.0005, .0035,` **`.0560`**`)` | `32 / 43 / 45 / 58 / 55 / 11 / 10 / 46` | `36.3%` | `22 / 23` |
| **`v19_u200_ema`** | `.017 / .025 / .029` | `3.02` | `.440 / 2.19` | `+0.05 ± 0.82` | `(.0007, .0040, .0737)` | `32 / 43 / 42 / 56 / 55 /` **`9 / 12`** `/ 51` | `45.7%` | `25 / 27` |
| **`v19_u280_raw`** | `.017 / .009 / .060` | `3.08` | `.452 / 2.08` | `+0.10 ± 0.81` | `(.0001, .0037, .0766)` | `27 / 47 / 33 / 55 / 56 / 18 / 14 / 50` | `45.0%` | `23 / 21` |
| **`v19_u280_ema`** | `.017 / .020 / .054` | `3.14` | `.444 / 2.08` | **`+0.55 ± 1.30`** | `(.0005, .0046, .0771)` | `27 / 46 / 35 / 53 / 52 /` **`18 / 16`** `/ 53` | `49.3%` | `22 / 23` |

### 3.2 What the Model Learned & Did Across All 11 Stages (`Stage 0 → Stage 11`)

1. **Stage 0 — Continuation Init (`u0`):** Warm-started from `v18_u350_ema` with fresh cosine LR (`1.0e-4`), `@10` margin/hew fixes, stratified SIL (`0.40`), `bc_aux_chunks_v19.pt` (`31.7%` spells), and the aggressive `EL=0.48 / SF=0.32` mix (`everlight_sample_prob=0.50`).
2. **Stage 1 — Immediate `@10` Cure & `u26` Training `EL` Peak (`u1 → u25`, `0 → 236.4k` steps):** `high_elixir_play_margin` + `hew=0.030` + `bc_aux_type_weight=0.08` immediately wiped out `@10` freezes (`u25` `w10=0.000(cln=0.000)`), `wr100_everlight` jumped to **`0.26`** (`0.28` peak at `u26`), `u25` `DET_EVAL` scored `detEL=0.33, comp=0.788`, and `policy_loss` stayed strictly negative (`-0.01919`).
3. **Stage 2 — `u50` `best_det/best_el` Peak & `62.5%` EL Hog Mirror (`u26 → u50`, `236.4k → 472.9k` steps):** Training WR hit its run peak **`47.3%`**, `u50` saved `best_det.pt` / `best_el.pt` (`detS=0.92, detT=0.96, detD1=1.00, detEL=0.33, comp=0.800, w10_cln=0.000`), and `v19_u50_ema` achieved **`33.3%` (`8-16`)** `EL` Meta and a record **`62.5%` (`15-9, cd=+0.667`)** `EL` Hog Mirror — **yet simultaneously lost `7-16` to `v18_u350_ema` in H2H Mirror** and saw `Scripted` `EQ/Log` dip (`19/18 → 13/13`) as `slot_logit_std` compressed (`1.59 → 0.76`).
4. **Stages 3–4 — Stochastic `EL` Adaptation Trough (`u51 → u100`, `472.9k → 947.3k` steps):** As stochastic `Everlight` (`everlight_sample_prob=0.50`) + `slot_logit_mean_l2` + `SIL` reweighted the policy away from `v18`'s deterministic script, `wr100_everlight` fell to **`0.13`** (`u75`), `s19k` `EL` Meta dropped to `20.8%` (`5-19`), `Scripted` Elo dipped to `1557.5`, and `u100` briefly showed `w10_cln=0.500` (`mir_tv_tile` hit its cleanest `0.0560`, `micro` dipped to `21/28`).
5. **Stages 5–6 — Mid-Run Trough & `evo_cannon` Recovery (`u101 → u150`, `947.3k → 1.42M` steps):** `Scripted` `wr100` dipped to `0.67` (`0.63` at `u150`), `detEL` bottomed at `0.08` (`u150`, `rawEL=0.25`), while `bc_kl` climbed to `0.261` and `micro` rebounded to **`0.82` (`23/28`)** as the actor stopped overriding `Cannon` with `MightyMiner`.
6. **Stages 7–8 — `u200` `evo_cannon` Fix & `0.33` `EL` Return (`u151 → u200`, `1.42M → 1.90M` steps):** `u200` restored `detEL=0.33`, pushed `micro` to **`23/28 det / 24/28 mir`** (first `3/3` sweep of `D_evo_king_discipline`), and lifted `s19k` `EL sto` back to `33.3%`, **though `det` `EQ/Log` dropped to `9/12` (`Scripted`) / `2/10` (`EL`)** and `EL` Hog Mirror collapsed temporarily (`5-19`, `20.8%`).
7. **Stages 9–10 — Peak `EL` Training WR (`0.20`) & `bc_aux` Divergence (`u201 → u250`, `1.90M → 2.37M` steps):** `wr100_everlight` climbed back to `0.20` (`0.25` at `u250`), `rawEL` hit `0.38` (`u225`), `ep_wr` surged to `45.6%`, `detD1` hit `0.99`, and `micro` stayed at `24/28` — while `static_bc_aux` diverged (`bc_aux_loss` peaked at `4.3733` at `u227`, stage mean `2.687`) and `frozen_bc_kl` climbed to `0.754`.
8. **Stage 11 — Late H2H & Mirror Breakout Cut Short at `u280` (`u251 → u280`, `2.37M → 2.65M` steps):** With `lr` annealing (`4.32e-5 → 3.67e-5`) and `clip_tl=0.015`, **`v19_u280_ema` achieved a sharp late breakout**: sweeping **`24/28` micro (`det & mir`)**, jumping to **`50.0%` (`12-12`) `EL` Hog Mirror**, **crushing `v18_u350` (`14-9 det / 13-9 sto`), `v17_u272` (`13-7`), and `v15_u293` (`12-9`) in H2H Mirror**, hitting **`1666.7` Elo (`sto`)**, and rebounding to `18/16` `EQ/Log` on `ScriptedBot` — before `max_wall_minutes=690.0` halted the run 70 updates short of `u350`.

---

## 4. Detailed RL & Policy Diagnosis, `SIL` Forensics & Loss Analysis

### Diagnosis 1 (P0) — Greedy & Mirror-Average Spell Suppression (`sto 33.3% > det 25.0% > mir 12.5%` Inversion)

- **Observed Anomaly:** On `ScriptedBot` (`s3333`), `v19_u280_ema det` cast a healthy `18 EQ / 16 Log` (`22/23` `sto`), yet against `Everlight v15` Meta (`s19k`) **`sto` cast `16 EQ / 41 Log` (`33.3%` WR), `det` fell to `6 EQ / 11 Log` (`25.0%`), and `mir` collapsed to `2 EQ / 13 Log` (`12.5%`)** — a `-20.8 pp` gap between `sto` and `mir`!
- **Two Compounding Causes:**
  1. **Flat-Logit/Tile-Entropy Spell Penalty in Greedy Argmax & `_greedy_actions_with_mirror_avg`:** On the shared probe (`v19_u280_ema`), `HogRider` has `P(slot)=0.899 (+2.85)` and ultra-sharp tiles (`H_tl = 0.55`), whereas **`Earthquake` has `P(slot)=0.251 (-0.21)` and diffuse tiles (`H_tl = 2.44`)**, and `BarbLog` has `P(slot)=0.277 (-0.06), H_tl = 2.45`. Furthermore, in `eq_spell_finish_low_tower` (`v19_micro.json`), `v19_u280_ema` assigns `P(Earthquake) = 0.0148 (-4.631)` vs `Skeletons = 0.6322 (-0.874)`! Whenever a card troop is legal alongside a spell in contested `Everlight` games, greedy `argmax` picks the higher-logit troop (`Hog`/`MightyMiner`/`Skeletons`).
  2. **Mirror-Average Flattening Bug ([`eval/gauntlet.py:665-698`](../eval/gauntlet.py#L665-L698)):** `_greedy_actions_with_mirror_avg` averages `0.5 * (exp(lp0) + exp(lp1[_MIRROR_ACTION_PERM]))` across **all `2,307` flat joint actions** before taking `_hierarchical_greedy_from_flat_lp` (`logsumexp` over tiles). Because asymmetric spell placements suffer slight left/right logit asymmetry (`mir_tv_tile = 0.0771`), flat `2307`-way averaging smears probability mass on diffuse spell tiles even further, turning `6/11` `EQ/Log` (`det`) into **`2/13` (`mir`)** and cutting `Everlight` Meta WR in half (`25.0% → 12.5%`).

### Diagnosis 2 (P0) — `everlight_sil` Still `Earthquake`-Starved (`3.5%`) vs Diverging Off-Policy `static_bc_aux` (`w_slot_nll: 1.477 → 1.772`)

| Pool (`chunks / valid / play / spell / wb`) | `Hog / FC / Can / Sk / ES / EQ / Log / MM` | `AWR w` (`p25 / med / mean / p75 / cap%`) | Checkpoint | `w_slot_nll` | `w_tile_nll` | `bc_aux_loss` | `p_slot<0.2` | `p_tile<0.01` | `spell` (`s / tl`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`static_bc_aux`** (`64 / 1530 / 186 / 59 / 53`) | `20 / 7 / 33 / 29 / 26 / 28 / 31 / 12` | `1.00` (fixed) | `v18_u350_ema` | `1.477` | `3.031` | `2.519` | `32.09%` | `24.19%` | `1.80 / 3.18` |
| | | | `v19_u50_ema` | `1.553` | `2.874` | `2.617` | `30.60%` | `24.19%` | `2.12 / 3.10` |
| | | | `v19_u200_ema` | `1.735` | `3.022` | `2.904` | `33.58%` | `27.96%` | `2.21 / 3.07` |
| | | | **`v19_u280_ema`** | **`1.772`** | **`3.028`** | **`2.961`** | **`35.07%`** | **`25.81%`** | **`2.07 / 2.92`** |
| | | | `v19_u280_raw` | `1.738` | `2.935` | `2.900` | `37.31%` | `23.66%` | `1.85 / 2.89` |
| **`everlight_sil`** (`80 / 1854 / 198 / 21 / 49`) | `24 / 27 / 25 / 38 / 32 /` **`7 / 14 / 31`** | `1.30 / 1.64 / 1.62 / 2.00 /` **`33.3%`** | `v18_u350_ema` | `0.532` | `2.028` | `1.000` | `8.97%` | `17.17%` | `1.05 / 1.70` |
| | | | `v19_u50_ema` | `0.440` | `1.555` | `0.816` | `4.83%` | `11.62%` | `1.19 / 1.34` |
| | | | `v19_u200_ema` | `0.313` | `1.012` | `0.571` | `4.83%` | `2.53%` | `1.10 / 1.11` |
| | | | **`v19_u280_ema`** | **`0.229`** | **`0.705`** | **`0.414`** | **`2.76%`** | **`1.01%`** | **`0.65 / 0.99`** |
| **`mirror_sil`** (`48 / 1091 / 139 / 30 / 31`) | `13 / 17 / 18 / 23 / 24 / 13 / 17 / 14` | `1.10 / 1.23 / 1.36 / 1.53 / 15.1%` | `v18_u350_ema` | `0.938` | `2.044` | `1.611` | `14.02%` | `17.27%` | `1.24 / 1.67` |
| | | | **`v19_u280_ema`** | **`0.540`** | **`0.967`** | **`0.906`** | **`7.48%`** | **`1.44%`** | **`0.86 / 1.06`** |

- **Exact Mechanisms:**
  1. Lowering `awr_beta: 0.50 → 0.25` and `max_weight: 2.5 → 2.0` worked as intended on calibration (cap saturation dropped `53.4% → 33.3%`, `mirror_sil` `15.1%`), and `bc_aux_sil_spell_wb_quota=0.40` raised `everlight_sil` spell share from `6.7% → 10.6%` and `mirror_sil` to `21.6%` (`EQ=13, Log=17`).
  2. **Why `everlight_sil` still had only `7` `Earthquake` plays (`3.5%`):** [`_is_sil_chunk_priority`](../training/ppo_learner.py#L2491-L2495) treats `has_sp OR has_wb` equally during eviction, and `everlight_sil` contains `49` `Hog/Cannon` (`wb`) frames vs `21` spell frames (`14 Log, 7 EQ`). Thus `wincon/bldg` chunks occupied the `0.40` priority shield and kept `EQ` starved (`7` plays across `80` chunks)!
  3. **Why `static_bc_aux` diverged (`1.477 → 1.772`):** Static `Search d0/d1` + micro-drill chunks stayed fixed (`NLL=2.961`, `35.1%` `p_slot<0.2`, `metrics.jsonl` active `bc_aux_loss` peaking at `4.3733` at `u227`) while `PPO` + `SIL` moved onto `Everlight`-winning trajectories (`NLL=0.414`).

### Diagnosis 3 (P1) — Premature/Stereotyped Openings (`15/24` `MightyMiner` at `7.0s / 8.48 elx`) & Concrete Loss Forensics

- **High-Elixir Bin Forensics (`v19_gauntlet_w10.json` & `v19_everlight.json`):**
  - On `s10k` Gauntlet (`e_90_97_clean`), `P(PLAY)` climbed from `0.395 (g=-0.496)` at `u50` → `0.486 (-0.103)` at `u100` → `0.540 (+0.169)` at `u200` → **`0.604 (g=+0.431)`** at `u280_ema`, and **`0` frames reached `>= 9.7` across all `10` Gauntlet and `14` `v19` Everlight runs**.
  - However, disabling `force_opening_play` alongside `hew=0.030` + `high_elixir_play_margin` (`>=0.97`, `coef=0.10`) caused `v19` to dump an opening play **`2.5 s` earlier than `v18_u350_ema`** (`139.2` vs `189.6` ticks; `8.48` vs `9.10` elixir), opening with **`MightyMiner` in `15/24` (`62.5%`) `s19k` games** (`u280_ema det`).
- **Concrete Play-by-Play Flipped Loss Forensics (`v18_u350_ema W → v19_u280_ema L` on `s19k`):**
  1. **`ep=10` (`mortar_bait`, `v18 +2 → v19 -2`):** `v18_u350` waited until `t=11.0s` (`9.92 elx`) to play `MightyMiner [3,14]` and immediately countered `Mortar` (`t=12.0s`) + `GoblinGang`, keeping `p_win=0.52–0.77` and winning `+2` crowns (`182.9s`). In contrast, `v19_u280_ema` dumped `MightyMiner [14,14]` early at `t=8.0s` (`8.85 elx`), immediately spent `ElectroSpirit` opposite lane at `t=10.5s` (`5.74 elx`) BEFORE `EL`'s `Mortar` (`t=11.0s`) + `GoblinGang` (`t=14.0s`) hit, then panicked at `1.13–4.52 elx` (`pw` crashed from `0.649 → 0.103` by `t=30.5s`) and lost `-2` crowns (`60s→120s→180s` left tower `2936→833→0`).
  2. **`ep=13` (`drill_cycle`, `v18 +1 → v19 -1`):** `v18_u350` opened `ElectroSpirit` at `t=9.0s` (`9.20 elx`) + `MightyMiner` at `t=10.5s` and held `Cannon` (`t=38.0s`) to defend `GoblinDrill`, maintaining `pw=0.31–0.40` and grinding a `+1` win. `v19_u280_ema` dumped `ElectroSpirit` at `t=6.5s` (`8.31 elx`), committed `MightyMiner` at `t=8.0s` (`4.85 elx`), played `Firecracker` at `t=17.0s` (`[6,6]`) and `Cannon` (`[8,10]`, `pw=0.181`), losing the right tower `3052→1282→0` (`-1` crown).

### Diagnosis 4 (P1) — `EL=0.48` + `everlight_sample_prob=0.50` Tradeoffs (`p_win` Brier Inversion & `sps` Drop)

- **Opponent-Mix Impact:** Shifting `opponent_mix` to `{R:0.02, S:0.08, T0:0.05, D1:0.05, EL:0.48, SF:0.32}` with `everlight_sample_prob=0.50` proved safe against mirror collapse (`v19_u280_ema` beat `v18/v17/v15` `57–65%` in H2H), eliminated `EL` `0`-win rollouts (`1/280` updates), and sharpened `EL` `p_win` Brier (`0.1908 → 0.1410 det`, `0.1072 vs EL sto`).
- **Two Side Effects:**
  1. Cutting `Scripted + Search d0 + Search d1` from `0.35 → 0.18` combined **degraded `p_win` Brier on `S/D0/D1` from `0.126/0.152/0.080` (`v18_u350_ema`) → `0.1949/0.2277/0.1890` (`v19_u280_ema det`)** (`Scripted` `wr100` also dipped to `0.61` mid-run before recovering to `0.80`).
  2. Raising `EL` from `0.35 → 0.48` reduced throughput (`70.27 → 63.92 sps`), preventing `v19` from reaching `u350` in one 11.5h Kaggle session.

### Diagnosis 5 (P0 Structural) — Module Drift, `snapshot_pool` Progression & the `2.51M` On-Policy Capacity Wall

| Module Group | Params | `u0→u50e` | `u0→u100e` | `u0→u175e` | `u0→u200e` | `u0→u280e` | `u0→u280r` | `r↔e@280` | `u0→anc280` | `v15→fbc280` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `card_encoder` | `66,920` | `0.21%` | `0.28%` | `0.34%` | `0.35%` | `0.39%` | `0.40%` | `0.06%` | `0.13%` | `0.00%` |
| `hand_slot_enc` | `7,168` | `2.04%` | `2.58%` | `3.28%` | `3.57%` | `3.99%` | `4.14%` | `0.70%` | `1.26%` | `0.00%` |
| `spatial_stem` | `93,120` | `3.58%` | `4.86%` | `6.17%` | `6.46%` | `7.10%` | `7.36%` | `1.05%` | `2.28%` | `0.00%` |
| `blocks` *(ResNet)* | `1,221,120` | `3.90%` | `5.29%` | `6.60%` | `6.89%` | `7.47%` | `7.71%` | `1.05%` | `2.43%` | `0.00%` |
| `pool_proj` | `3,104` | `4.00%` | `5.74%` | `7.34%` | `7.66%` | **`8.14%`** | **`8.39%`** | `1.07%` | `2.63%` | `0.00%` |
| `gru` | `689,664` | `3.39%` | `4.62%` | `5.84%` | `6.14%` | `6.73%` | `6.95%` | `0.94%` | `2.15%` | `0.00%` |
| `action_head.type` | `260` | `1.87%` | `3.56%` | `4.05%` | `4.44%` | `4.91%` | `5.04%` | `0.54%` | `1.59%` | `0.00%` |
| `action_head.slot` | `51,201` | `3.11%` | `4.03%` | `4.89%` | `5.12%` | `5.55%` | `5.75%` | `0.92%` | `1.80%` | `0.00%` |
| `action_head.tile_conv` | `18,881` | `2.88%` | `4.19%` | `4.91%` | `5.09%` | `5.55%` | `5.75%` | `0.86%` | `1.82%` | `0.00%` |
| `action_head.tile_prior` | `2,364` | `1.05%` | `1.46%` | `1.75%` | `1.86%` | `2.09%` | `2.26%` | `0.38%` | `0.66%` | `0.00%` |
| `action_head.shared` | `25,312` | `1.40%` | `1.98%` | `2.75%` | `2.90%` | `3.25%` | `3.40%` | `0.43%` | `1.01%` | `0.00%` |
| `critic_head.v_full` | `49,409` | `2.23%` | `3.36%` | `4.31%` | `4.57%` | `5.23%` | `5.50%` | `0.73%` | `1.61%` | `0.00%` |
| `critic_head.v_obs` | `50,049` | `2.37%` | `4.12%` | `5.13%` | `5.53%` | `6.26%` | `6.54%` | `0.64%` | `1.96%` | `0.00%` |
| `critic_head.p_win` | `21,185` | `1.83%` | `2.93%` | `3.54%` | `3.71%` | `4.38%` | `4.81%` | `0.79%` | `1.32%` | `0.00%` |
| `other` *(incl. encoders)* | `210,286` | `2.04%` | `2.84%` | `3.54%` | `3.69%` | `4.01%` | `4.16%` | `0.63%` | `1.30%` | `0.00%` |

- **`snapshot_pool` & Capacity Ceiling:** Total self-play WR climbed monotonically across the sliding 12-slot pool: **`u50`: `166/395 (42.03%)`** → **`u100`: `323/776 (41.62%)`** → **`u175`: `640/1,429 (44.79%)`** → **`u200`: `633/1,371 (46.17%)`** → **`u280`: `625/1,239 (50.44%)`**, beating `id=12` (`64.86%`) and `id=14` (`50.0%`). Yet across `v16 → v19`, `wr100_everlight` remained flat at `0.17–0.20` (`0.1759` in `v19`, `max=0.28`), and `16/24` Meta decks (`pekka_bridge_spam`, `goblin_giant_sparky`, `mk_ram_rider`, `lumberloon_freeze`, `recruits_fireball_bait`, `3m_pump_bait`, `prince_log_bait`, etc.) lost across both `v18` and `v19`. On-policy `PPO` at `2.51M` parameters (`v3.0`) lacks both the capacity/observation richness (`ObsEncoder v3.1`) and lookahead search distillation (`ExIt`) needed to counter 25 diverse meta matchups consistently above `45–50%`.

---

## 5. Detailed RL & Policy Improvement Plan (`v20` on `2× T4` & `TPU v5e-8 ExIt`)

### Priority 0 (Mandatory Before Launching `v20` on `2× T4`)

1. **Cure Greedy & Mirror-Average Spell Suppression & Fix `_greedy_actions_with_mirror_avg` ([`training/ppo_learner.py:2491-2605`](../training/ppo_learner.py#L2491-L2605), [`eval/gauntlet.py:665-698`](../eval/gauntlet.py#L665-L698)):**
   - **Decouple `SIL` Spell Quota from `wb`:** Split `bc_aux_sil_spell_wb_quota` into a dedicated **`bc_aux_sil_spell_quota >= 0.25`** (protecting `is_spell_play`, especially `Earthquake`, separately from `is_wincon_bldg_play` so `Hog/Cannon` cannot crowd `EQ` down to `7/198`).
   - **Replace Stale `static_bc_aux` With Periodic On-Policy `SearchTeacher(d=1)` / `ExIt` Relabeling on Losing `EL` States + Targeted 4-Fail Drills:** Because `static_bc_aux` drifted to `NLL=2.961`, periodically refresh `bc_aux` chunks on real losing `Everlight` Meta states scored by `SearchTeacher(d=1)` (plus targeted drills for `eq_spell_finish_low_tower`, `barb_barrel_vs_goblin_barrel`, `mighty_miner_latest_copy_ability_retarget`, and `dual_ability_champion_plus_hero_control`) and increase `slot_logit_mean_l2_coef` (`1e-4 → 5e-4`) to prevent `raw_sl_mean=+0.55` drift.
   - **Fix `_greedy_actions_with_mirror_avg` Factored Symmetry Averaging:** Average factored `type_probs`, `slot_probs`, and `tile_probs` per factorized head (or average factored logits) instead of averaging `2,307` flat joint probabilities, eliminating the `-12.5 pp` `mir` spell-dilution bug (`sto 33.3% / det 25.0% / mir 12.5%`). Also benchmark low-temperature inference (`tau=0.5–0.7` or `1`-ply `p_win` tiebreaking) locally.

2. **Refine High-Elixir Standoff Control (`0%` Clean Freeze Without `7.0s` Premature Openings) ([`training/ppo_learner.py:3337-3359`](../training/ppo_learner.py#L3337-L3359), [`sim/crforge_env.py:732-753`](../sim/crforge_env.py#L732-L753)):**
   - Raise `high_elixir_play_min_elixir: 0.97 → 0.985`, exempt empty-board openings (`entity_count == 0` when `elixir < 9.90`) from the margin hinge, and soften `high_elixir_play_margin_coef: 0.10 → 0.04` and `lambda_high_elixir_wait: 0.030 → 0.018` so `v20` retains `0%` `@10` freezes while restoring `v18`'s patient `9.0–9.9` reactive opening discipline.

3. **Rebalance Opponent Mix for `350`-Update Single-Session Completion & `p_win` Calibration:**
   - Adjust `opponent_mix` to **`{random: 0.02, scripted: 0.10, search_d0: 0.06, search_d1: 0.04, everlight: 0.42, self_snapshot: 0.36}`** and set **`everlight_sample_prob: 0.25`** (down from `0.50`). This restores `~68–70 sps` (finishing all `350` updates cleanly inside 11.5h), fixes `Scripted/d0/d1` `p_win` Brier (`0.195–0.228 → ~0.13`), and further strengthens Hog Mirror while keeping `42%` `Everlight` pressure.

### Priority 1 (Parallel Strategic Track — `TPU v5e-8` `ObsEncoder v3.1` + `Z_2` + `ExIt`)

4. **Unblock `izyghk/royaleengine-tpu-v3-1-exit` (`KernelWorkerStatus.QUEUED`):**
   - Check Kaggle TPU quota / accelerator slot availability and execute the fresh `5M–10M` `Z_2`-equivariant `ObsEncoder v3.1` + `SearchTeacher` `ExIt` distillation run in parallel. Breaking `>= 50%` reliably across `det/sto/mir` against `17.4M` `Everlight v15` requires this larger backbone + `ExIt` lookahead supervision over losing Meta trajectories.

### Summary `v18 → v19 → Proposed v20` Diff Table

| Parameter / Mechanism | `v18` (`u1–350`) | `v19` (`u1–280`) | Proposed `v20` (`u1–350` on `2× T4`) | Target Effect |
| :--- | :---: | :---: | :--- | :--- |
| **Init Seed** | `v17_u272_ema` | `v18_u350_ema` | **`v19_u280_ema` (or verified `0.70*v19_u280_ema + 0.30*v19_u50_ema` soup)** | Combines `u280`'s `24/28` micro + H2H dominance with `u50`'s `33.3%` Meta / `62.5%` EL Hog Mirror |
| **`@10` Standoff Control** | `hew=0.005`, `force_open=True`, no margin | `hew=0.030`, `force_open=False`, `hi_margin=0.10 (@0.97)` | **`hew=0.018`, `hi_margin=0.04 (@0.985)`, exempt empty `<9.90` openings** | Keeps `0%` clean `@10` freeze while stopping `7.0s` `MightyMiner` dumps |
| **`SIL` & `bc_aux`** | `beta=0.5, max=2.5`, unstratified | `beta=0.25, max=2.0`, `spell_wb_quota=0.40` (`3.5%` `EQ`), static `NLL=2.96` | **Dedicated `sil_spell_quota=0.25` (`EQ` protected), on-policy `d1` relabel on `EL` loss states, `slot_mean_l2=5e-4`, factored `mir` avg** | Cures `sto>det>mir` spell suppression (`EQ 6→18+`), targets `26+/28` micro |
| **Opponent Mix** | `R:.05 S:.10 T0:.10 D1:.15 EL:.35 SF:.25` | `R:.02 S:.08 T0:.05 D1:.05 EL:.48 SF:.32`, `el_sto=0.50` | **`R:.02 S:.10 T0:.06 D1:.04 EL:.42 SF:.36`, `el_sto=0.25`** | Restores `~68–70 sps` (completes `u350`), fixes `S/D0/D1` `p_win` Brier |

---

## 6. Continue Training vs. Start Fresh Decision & Ordered Next Steps

### Quantitative Option Comparison

| Option | Starting State | Compute Cost | Critical Assessment & Verdict |
| :--- | :--- | :---: | :--- |
| **Option A: Raw `--resume` From `v19_u280` (`u281 → u350`) Unchanged [OPTIONAL 3h Diagnostic]** | `v19/latest.pt` (`u280`, `24/28` micro, `14-9` vs `v18`, `50%` EL Hog Mirror, `lr=3.67e-5`) | **~2.9 h** (`70` updates) | **Finishes cosine schedule cheaply (`3.67e-5 → 3.00e-5`),** may yield slight H2H/mirror polish, **but will NOT fix `EQ` starvation (`7/198` `SIL`), `_greedy_actions_with_mirror_avg` (`12.5%` `mir`), or `7.0s` `MM` openings**, so it cannot clear `>= 45–50%` `EL` Meta. |
| **Option B: Continue by Warm-Starting Patched `v20` (`u1 → u350`) From `v19_u280_ema` (or Verified `u280/u50` Soup) [RECOMMENDED Immediate `2× T4`]** | `v19_u280_ema` (`24/28` micro, `0%` `@10` freeze, `0.0771` sym, `57–65%` H2H over `v15/v17/v18`, `50%` EL Hog Mirror, `1666.7` Elo `sto`), optionally souped `0.70/0.30` with `v19_u50_ema` (`62.5%` EL Hog Mirror, `33.3%` Meta `det`) | **~10.5 h** (`1` Kaggle `2× T4` session, `u1 → u350`) | **Highest-ROI `2× T4` path:** `v19_u280_ema` preserved zero `@10` freeze and reached all-time highs in H2H Mirror, Micro-Tests, and `EL` Hog Mirror while its exact remaining flaws (`sto>det>mir` spell suppression, `EQ` SIL crowding, `7.0s` opening margin, `EL=0.48` throughput) are concrete config/code fixes in `v20`. |
| **Option C: Start Fresh From `u0` (`bc_init`) on Same `2.51M` `v3.0` Architecture (`2× T4`) [REJECTED]** | Fresh `bc_init` (`u0`) | **~20 h** (`2` T4 sessions) | **Wastes `~70+ h` of cumulative T4 compute** rebuilding `24/28` micro and `1666.7` Elo on the exact same `2.51M` capacity ceiling. |
| **Option D: Start Fresh ONLY on `TPU v5e-8` With `ObsEncoder v3.1` + `Z_2` `5M–10M` + `ExIt` [RECOMMENDED Parallel Strategic Track]** | Fresh scaled backbone (`20 h/wk` separate TPU quota) | **~9 h TPU** (`$0` T4 cost) | **Right place for a fresh start:** Needed to overcome the `2.51M` `v3.0` capacity & on-policy exploration wall against `17.4M` `Everlight v15` Meta. |

### Final Verdict & Ordered Next Steps

1. **Continue vs. Start Fresh Verdict:** **Continue on `2× T4` by warm-starting a patched `v20` (`u1 → u350`) from `v19_u280_ema` (after a quick local check comparing `v19_u280_ema` vs a `0.70*v19_u280_ema + 0.30*v19_u50_ema` soup and testing the factored `_greedy_actions_with_mirror_avg` fix) — DO NOT start fresh from `u0` on `2× T4`, and run the fresh-start `ObsEncoder v3.1` + `Z_2` `5M–10M` `ExIt` pipeline strictly on the parallel `TPU v5e-8` track.**
2. **Ordered Next Steps:**
   1. **Local Eval of `_greedy_actions_with_mirror_avg` Fix & `u280/u50` Soup (`~10 min`):** Fix [`eval/gauntlet.py:665-698`](../eval/gauntlet.py#L665-L698) to average factored head probabilities instead of flat `2,307`-way probabilities, verify `v19_u280_ema mir` stops collapsing (`12.5% → >= 25%`) on `s19k` `EL` Meta, and compare `v19_u280_ema` vs `0.70*v19_u280_ema + 0.30*v19_u50_ema` on `s19k` Meta + Mirror + `28` Micro-Tests to pick the `v20` init seed.
   2. **Implement `v20` Spell-SIL & Opening-Margin Fixes ([`training/ppo_learner.py`](../training/ppo_learner.py), [`sim/crforge_env.py`](../sim/crforge_env.py)):** Add dedicated `bc_aux_sil_spell_quota: 0.25`, add periodic on-policy `SearchTeacher(d=1)` relabeling on losing `EL` Meta states (or refreshed `bc_aux` targeting the 4 remaining micro-drills), raise `slot_logit_mean_l2_coef: 1e-4 → 5e-4`, and gate `high_elixir_play_margin` to `>= 0.985` (`coef=0.04`, exempting empty-board `< 9.90` openings) with `lambda_high_elixir_wait=0.018`.
   3. **Apply Rebalanced `v20` Mix (`configs/phase2b_hog26_2p4m.yaml`):** Set `opponent_mix: {random: 0.02, scripted: 0.10, search_d0: 0.06, search_d1: 0.04, everlight: 0.42, self_snapshot: 0.36}` and `everlight_sample_prob: 0.25` so all `350` updates complete cleanly in one `11.5h` Kaggle session.
   4. **Verify Locally & Launch `v20` (`u1 → u350`):** Run `pytest tests/ -v` to validate all modified gates/quotas/averaging, then launch `v20` on `2× T4`.
   5. **Unblock `izyghk/royaleengine-tpu-v3-1-exit` (`TPU v5e-8`):** Check why the TPU kernel is stuck in `QUEUED` (TPU quota/region availability) and launch the fresh `ObsEncoder v3.1` + `Z_2` `ExIt` run in parallel.
