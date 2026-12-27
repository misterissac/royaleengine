# Kaggle T4 Run Audit Report — `phase2b_hog26_2p4m_v24` (`u1 → u250`, 2.39M Steps) & Parallel TPU `v3.1` Queue Audit

**Run ID / Kernel:** `izyghk/notebookf4964cd2cc` (`phase2b_hog26_2p4m_v24`, commit `f7ecaae`) · `KernelWorkerStatus.COMPLETE`  
**Parallel TPU Kernel:** `izyghk/royaleengine-tpu-v3-1-exit` (`phase3_tpu_v31_exit_v2`) · `KernelWorkerStatus.QUEUED` *(since `2026-12-25 09:15:02 UTC`, pre-`f7ecaae` queue entry; `0` output files, `0` logs)*  
**Audit Date:** 2026-12-26  
**Artifacts Verified Locally:** [runs/phase2b_hog26_2p4m_v24/](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v24/) (`13` verified files including `latest.pt`, `best_det.pt`, `best_el.pt`, `kaggle_phase2b_hog26_2p4m_v24.yaml`, `metrics.jsonl`, and `kaggle_u1_u250.log`)

> **Verified Artifacts (`runs/phase2b_hog26_2p4m_v24/`):**
> - **Checkpoints (`raw` / `ema` / `anc` sha256 prefixes):**
>   - `best_det.pt` (`7f3d65bdf4bce1b4`, `116.48 MB`), `best_el.pt` (`cf7fb4f82fd17fa6`, `116.47 MB`), and `top_det_u200.pt` (`ec90e4b1de8f2872`, `116.49 MB`): `u200`, `1,910,139` steps (`raw=ema=3cd391d8841590e7`, `anc=a9de84d59afc5e29`, `12` snapshots, `ada_mult=0.75`).
>   - `latest.pt` (`9d701a3c53831651`, `116.45 MB`): `u250`, `2,386,598` steps (`raw=d3f77d0a07bcb6f4`, `ema=318cfd1b051d485b`, `anc=ff5cac8a9df2684a`, `frz=759c6ef4a67628a3` [`v23_u253_ema`], `12` snapshots `sid=4..15` with `477/999 = 47.75%` cumulative WR, `2,529,475` params, `encoder_version=v3.0`, `ada_mult=0.75`).
>   - `top_det_u250.pt` (`9b21c51e591c50db`, `116.49 MB`): `u250`, `2,386,598` steps (`raw=ema=318cfd1b051d485b` identical to `latest.pt` EMA, `anc=ca9b0d5b76b2074c` pre-refresh).
>   - `ckpt_u100.pt` (`883b880d581fad14`, `106.71 MB`) & `top_det_u100.pt` (`ac2c1145da5224b0`, `106.71 MB`): `u100`, `957,209` steps (`raw=ema=55acd3636294be65`, `10` snapshots, `ada_mult=0.75`).
>   - `ckpt_u200.pt` (`b44b40c34164d321`, `116.48 MB`): `u200`, `1,910,139` steps (`raw=ema=3cd391d8841590e7`, `anc=ca9b0d5b76b2074c`, `12` snapshots, `ada_mult=0.75`).
> - **Buffers, Logs & Config:**
>   - `bc_aux_chunks_v24.pt` (`b458e7e4c71fed8c`, `72.34 MB`): `70` chunks (`38` `bc_aux_drills`, `32` `bc_aux_static`, `0` `el_relabel`), `1,608` post-burn valid frames (`1,864` total), `144` post-burn play frames (`162` total), `17` post-burn `ab` frames (`28` total), **`bad_mask=0`**.
>   - `sil_chunks.pt` (`05a4f1d99f1b565e`, `132.52 MB`): `80` `everlight` (`1,864` post-burn valid, `214` play, `34` `ab`) + `48` `mirror` (`1,109` post-burn valid, `135` play, `17` `ab`), **`bad_mask=0`**.
>   - `metrics.jsonl` (`7f8556cb0a5fb66a`, `0.38 MB`, `250` rows `u1..u250`, exact byte parity between root output and `runs/phase2b_hog26_2p4m_v24/metrics.jsonl`).
>   - `kaggle_phase2b_hog26_2p4m_v24.yaml` (`9ec7d2c423355b50`, `0.01 MB`) & `kaggle_u1_u250.log` (`7a41f4e60d30a6c9`, `0.82 MB`, `15,227` lines).

> [!IMPORTANT]
> **Macroscopic Project & Cross-Bot Audit:** For the project-wide strategic audit synthesizing `Phase 0 → v24` (`+ v25` prep) alongside architectural/training solutions from `FirstLight-Zero`, `FirstLight_CR`, `ClashAI`, and `RoyaleFish`, see [post_v24_project_audit_report.md](post_v24_project_audit_report.md) and the updated v2.0 master roadmap in [implementation_plan.md](implementation_plan.md).

---

## Executive Summary

`phase2b_hog26_2p4m_v24` deployed the `v24` P0/P1 bundle (`hand_pending_wakeup: false`, separated drill normalization with `bc_aux_drill_min_frac: 0.40`, `bc_aux_interval: 1` & `all_epochs: true`, `bc_aux_eq_weight: 4.5`, `bc_aux_drill_ab_type_weight: 2.0`, `bc_aux_type_weight: 0.35`, `bc_aux_el_relabel_interval: 0`, `opponent_mix.everlight: 0.60` with `1.5×` focus PFSP on 4 weak archetypes, `entropy_coef_end: 0.002`, and `adaptive_bc_kl_min_mult: 0.75`) warm-started from `v23/latest.pt` (`u253_ema`) under an `11.5h` (`690.0` min) wall-clock limit, completing **`2,386,598` steps (`u250`)** at **`58.64 sps`** overall (`58.26 sps` pure non-eval).

**`v24` validated almost every `v23 → v24` fix and achieved the first `>= 50%` `Everlight v15` Meta score in the entire `v16 → v24` lineage — `50.0%` (`12-12-0, cd=-0.125`) on `Everlight v15` Meta and `50.0%` (`12-12-0, cd=+0.292`) on `Everlight v15` Hog Mirror under mirror-averaged deterministic evaluation (`v24_u250_ema mir`)**, while also cutting sub-step chaining (`27.00% → 7.24%`), collapsing drill NLL (`slot 2.682 → 0.770`, `type 4.457 → 1.800`, `AB 7.284 → 1.408`), jumping `29` micro-tests from `22/29 → 24/29` (`25/29` at `u100 mir`), breaking deterministic `Earthquake` paralysis (`0 → 10` EL Meta, `0 → 7` H2H), dominating all prior runs `v20–v23` H2H (`62.5%–70.8%`), and maintaining `0/0` clean `@10` stalls.

**Yet `v24` still missed the full Exit Gates (`det` EL Meta `29.2%`, `det` EL Mirror `37.5%`, `Gauntlet` Elo `1557.5 det / 1580.9 mir / 1703.3 raw` vs `>= 1800+`, `24/29` micro-tests vs `>= 26/28` / `>= 27/29`, `EL Mirror` `50.0%` vs `>= 55%`) due to five concrete bottlenecks:**

1. **Severe Spatial Mirror Asymmetry (`mir_tv_tl: 0.1325 → 0.1811`):** Un-mirrored deterministic evaluation (`v24_u250_ema det`) lagged mirror-averaged evaluation (`v24_u250_ema mir`) by **`-20.8 pp` on `Everlight v15` Meta (`29.2%` vs `50.0%`)** and **`-12.5 pp` on `Everlight v15` Hog Mirror (`37.5%` vs `50.0%`)**, degrading both single-view `raw` rollouts (`20.8%`) and `det` Gauntlet (`1557.5`).
2. **Rollout-vs-Eval Collapse (`50.0%` `ema_mir` vs `16.8%` Train `wr100_everlight`) & Over-Aggressive `60%` EL Focus-PFSP:** Training rollouts use un-mirrored `raw` weights (`20.8%` Meta) + `T=1.0` sampling (`H_tile=2.61`, `ema_sto=20.8%`). Sending that noisy `~21%` policy into `60%` `Everlight` with `1.5×` focus PFSP on `0%`-WR brick walls (`goblin_giant_sparky 0.0000`, `mk_ram_rider 0.0000`, `balloon_cycle 0.0696`) trapped PPO in `~83%` loss trajectories (`train_wr=35.62%`, `ada_mult` floored at `0.75` for `238/240` updates), while cutting `scripted` to `0.06` dropped Gauntlet `S` from `91.7% → 70.8% det` (`Elo 1746.7 → 1557.5`).
3. **Tile NLL Starvation in `bc_aux_drills` (`bc_aux_tile_weight: 0.10` → `tile_nll: 5.968 → 5.388`):** While slot and type NLL collapsed, `tile_nll` barely budged — leaving **`0 / 182` (`0.0%`)** traced live Cannons planted at anti-EQ `y >= 12` (all placed at low-center `(8,10)/(9,10)`) and leaving `anti_eq_high_cannon_vs_hog_eq` (picks `Cannon 0.883` at `(9,10)` instead of `(9,13)`) and `hog_then_optimal_eq` (`EQ` aimed at `(9,20)` instead of `(11,22)`) unsolved.
4. **Residual `EQ`/`AB0` Hesitation, Late Drill Erosion (`u100 → u250`), & Latent `is_eq_lut` Off-by-One Bug:** `EQ` usage rose from `0` to `10` in EL Meta (`0.42/g`) and `4` in EL Mirror (`0.17/g`), yet still fell well short of Everlight (`egolem_battle_healer` `missedEQ=94` at `324 HP`; `eq_spell_finish_low_tower` `ES 0.363 > EQ 0.186`; `mm_retarget` `P(AB0)=0.251 < P(W)=0.749`). Annealing `bc_aux_coef` `0.012 → 0.005` let drill `p<0.2%` rebound from `8.6% (u200) → 17.1% (u250)`. Code inspection also uncovered a latent off-by-one bug in `is_eq_lut` across [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L1482-L1485), [bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L1257-L1261), and [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L384-L388) (accidentally masked for base `Earthquake` `vocab[382]→vocab[383]="Earthquake_EV1"`, but broken for `Earthquake_EV1` and `vocab[381]`).
5. **`2.49M` T4 Capacity/Symmetry Ceiling, `24g` `DET_EVAL` Mis-Selection (`u200` over `u250`), & Stale `QUEUED` TPU `v3.1`:** `s20k` `24g` variance saved `u200_ema` (`detEL=0.46`, `comp=0.797`) as `best_det.pt`/`best_el.pt`, even though `u250_ema` decisively beat `u200_ema` on every independent suite (`50.0%` vs `25.0%` Meta `mir`, `50.0%` vs `29.2%` Mirror `mir`, `19-5` H2H `det`, `24/29` vs `23/29` micro). Meanwhile TPU `v5e-8` stayed `QUEUED` since `2026-12-25 09:15 UTC`.

### Exit-Gate Scorecard (`v16 → v24`)

| Metric | `v16` (`u267`) | `v19` (`u280`) | `v20` (`u200`) | `v21` (`u225`) | `v22` (`u216_ema`, `hp_off`) | `v23` (`u253_ema`, `hp_off`) | `v24` (`u250_ema`, `det` / `mir`) | Target |
|---|---:|---:|---:|---:|---|---|---|---:|
| Throughput (`sps`) | `28.51` | `64.61` | `63.94` | `68.55` | `63.51` (`2.06M`) | `59.66` (`2.48M`) | `58.64` (`2.39M`) | `>= 65` |
| Random / Search (`24g det`) | `100% / 58.3%` | `95.8% / 79.2%` | `100% / 83.3%` | `100% / 79.2%` | `100% / 79.2%` (`87.5% mir`) | `100% / 91.7%` (`det`) | `100% / 70.8%` (`83.3% mir`, `83.3% raw`) | `100% / >= 85%` |
| `D0` / `D1` (`det`) | `91.7% / 75.0%` | `91.7% / 100%` | `91.7% / 100%` | `91.7% / 100%` | `91.7% / 100%` | `95.8% / 100%` | **`91.7% / 100%`** (`100%/100% raw`) | `>= 95% / 100%` |
| Gauntlet `Elo` (`det` / `mir`) | — | `1804 mir` | `1872.4 mir` | `1606.6 / 1662.6` | `1606.6 / 1634.9` *(hp_on)* | `1746.7 / 1580.9` | `1557.5 / 1580.9` (`1703.3 raw`) | **`>= 1800+`** |
| `Everlight v15` Meta (`24g`) | `25.0%` | `29.2%` | `33.3%` | `29.2%` | `37.5%` | `41.7%` (`45.8% u100 hp_on`) | `29.2%` / **`50.0%`** (`12-12-0`) | **`>= 50%`** |
| `Everlight v15` Hog Mirror (`24g`) | `20.8%` | `37.5%` | `20.8%` | `41.7%` | **`50.0%`** | `33.3%` (`50.0% u200 hp_off`) | `37.5%` / **`50.0%`** (`+0.292 cd`) | **`>= 55%`** |
| Micro-Tests (`det/sto/mir`) | `25/28` *(orig)* | `24–25/28` *(orig)* | `24/28` *(orig)* | `22/22/23` *(orig)* | `21/20/21` *(28 upg)* | `22/21/21` *(28 upg)* / `22/29 det` | **`24/24/24` of `29`** (`25/29` `u100 mir`) | **`>= 26/28` (`27/29`)** |
| Clean `@10` Wait (`w10_cln`) | `—` | `0.000` | `0.000` | `0.600–0.944` | `3/4 = 0.750` | `0/1 = 0.000` | **`0/0 = 0.000`** (`unc=0.0000`) | **`<= 0.02`** |

*(Note: `v24` added drill #29 `hog_then_optimal_eq` in [eval/micro_tests.py](file:///Users/issaccheung/Code/royaleengine/eval/micro_tests.py#L636-L659); `v23_u253_ema det` scored `22/29` on the exact same 29-drill suite.)*

---

## 1. Operational Timeline, Seed Hydration, Buffers & Parallel TPU Status

### 1.1 `phase2b_hog26_2p4m_v24` Timeline (`u1 → u250`) & Buffer Forensics

- **Run Duration & Timing Breakdown:** `250` PPO updates · `2,386,598` env steps · `40,697.8 s` (`11.30 h`) metrics clock · `41,695.3 s` (`11.58 h`) total kernel wall clock (`58.64 sps` overall).
  - Pure non-milestone update speed averaged **`58.26 sps`** (`163.86 s` mean `dt` across non-`u25` updates, vs `74.92 sps` in `v23` because `bc_aux` ran on all `3` epochs every update instead of epoch 0 every 2 updates), while `u25`-modulo eval intervals averaged `135.31 s` and `u50`-modulo milestones averaged `138.94 s` (since `el_relabel_interval=0` skipped the `345s` relabel overhead). `max_wall_minutes: 690.0` (`11.5h`) triggered cleanly after `u250` `DET_EVAL` (`41,663.9 s`), syncing `latest.pt` at `41,695.1 s`.
- **Warm-Start & Seed Hydration:** Initialized weights (`init_use_ema: true`), `anchor_model`, AND `frozen_bc_checkpoint` (`0.004 → 0.001`) all from `v23/latest.pt` (`u253_ema`), seeded `6` historical snapshots (`v20/ckpt_u200`, `v21/best_det`, `v22/latest`, `v23/ckpt_u100`, `v23/ckpt_u200`, `v23/latest`), and reset cosine LR (`1e-4 → 3e-5` over `290` updates).
- **Startup & Online Buffers (`bc_aux_chunks_v24.pt`, `sil_chunks.pt`):**
  - Startup built `70` initial chunks (`131.7 s`: `144` play frames, `38.9%` spells, `11` abilities), with `0` `el_relabel` chunks (`bc_aux_el_relabel_interval: 0`) so all `32` static `d0/d1` chunks remained intact:
    - `bc_aux_drills`: `38` chunks, `840` valid (all `840` post-burn `t >= 8`), `40` play (`Earthquake=11, Cannon=9, BarbLog=7, Skeletons=4, HogRider=4, Firecracker=2, ElectroSpirit=2, MightyMiner=1`), `10` `ab`, **`bad_mask=0`**.
    - `bc_aux_static`: `32` chunks, `1,024` valid (`768` post-burn), `104` post-burn play (`Earthquake=20, BarbLog=18, Skeletons=15, Cannon=15, ElectroSpirit=14, HogRider=10, MightyMiner=10, Firecracker=2`), `7` post-burn `ab`, **`bad_mask=0`**.
  - `sil_chunks.pt` (`132.52 MB`, **`bad_mask=0`**):
    - `sil_everlight` (`80` chunks): `2,490` valid (`1,864` post-burn), `214` post-burn play (`BarbLog=50, Skeletons=31, ElectroSpirit=27, Cannon=25, MightyMiner=22, Firecracker=21, HogRider=20, Earthquake=18 [8.4%]`), `34` `ab`; AWR `p25=1.227, med=1.571, mean=1.603, p75=2.000`, `cap2%=34.58%`.
    - `sil_mirror` (`48` chunks): `1,480` valid (`1,109` post-burn), `135` post-burn play (`Skeletons=21, BarbLog=20, ElectroSpirit=20, MightyMiner=17, Cannon=15, Firecracker=14, Earthquake=14 [10.4%], HogRider=14`), `17` `ab`; AWR `p25=1.109, med=1.359, mean=1.463, p75=1.984`, `cap2%=24.44%`.
- **Empirical `is_eq_lut` Off-by-One Verification:** `hand_ids` uses `vocab_idx + 1` (`0` = padding via [encoder.py](file:///Users/issaccheung/Code/royaleengine/features/encoder.py#L332-L334)), whereas `_sil_is_eq_lut` in [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L1482-L1485) and `is_eq_lut` in [bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L1257-L1261) / [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L384-L388) omitted leading `[False]` and padded at the end. In the crforge vocabulary, `vocab[382]="Earthquake"` maps to `hand_ids=383`, which accidentally hits `vocab[383]="Earthquake_EV1"` (`hero_or_evo_base_name == "Earthquake"`), so base `Earthquake` still tagged `11/11` in drills, `18/18` in `sil_everlight`, and `14/14` in `sil_mirror` — however `Earthquake_EV1` (`383→384="Earthquake_crazy1_spawner"`) and `vocab[381]="EV1_Witch_Projectile"` (`381→382="Earthquake"`) would mis-tag, and `extract_bc_aux_chunks` ([bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L904-L1115)) does not materialize `is_eq_play` at all.

### 1.2 Parallel TPU `v5e-8` Kernel (`izyghk/royaleengine-tpu-v3-1-exit`) Status

- **Current State:** `KernelWorkerStatus.QUEUED` continuously since `2026-12-25 09:15:02 UTC` (`0` output files, `0` log bytes). Because it was queued before commit `f7ecaae` (`autoreset` fix + `hand_pending` gate), it would run stale pre-`f7ecaae` code if it ever started. It should be cancelled, patched with the `is_eq_lut` `[False, ...]` fix in [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L384-L388), and re-pushed cleanly.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 Key Config & Mechanism Diff (`v23 → v24`)

| Lever | `v23` | `v24` ([kaggle_phase2b_hog26_2p4m_v24.yaml](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v24/kaggle_phase2b_hog26_2p4m_v24.yaml)) | Observed Impact in `v24` |
|---|---|---|---|
| `init_checkpoint` / `frozen_bc` | `v22/latest.pt` | **Both `v23/latest.pt` (`u253_ema`)** | Clean warm-start; `0` slot shocks |
| `hand_pending_wakeup` | `true` (`chain_pct=27.0%`) | **`false`** | **`chain_pct` fell `27.0% → 7.24%`**; stopped impulse spam |
| `bc_aux` cadence & coupling | `interval=2, all_epochs=false` (`4.17%`), `coef=.005→.002`, `type_w=0.08` | **`interval=1, all_epochs=true` (`25%`), `coef=.012→.005`, `type_w=0.35`** | Drill NLL plunged (`slot 2.68→0.77, type 4.46→1.80, AB 7.28→1.41`) |
| `bc_aux` normalization & weights | Joint norm, `drill_min_frac=0.25`, `eq_w=0.0` | **`separate_drill_norm=true`, `drill_min_frac=0.40`, `eq_w=4.5`, `ab_mult=2.0`** | **Broke `EQ` paralysis (`0→10` EL Meta, `0→7` H2H)**; `24/29` drills |
| `bc_aux_el_relabel_interval` | `50` (`24` ch, `h=30`, `1` EQ / `176`) | **`0` (disabled)**; full `32` static `d0/d1` (`h=60`) | Preserved `20` post-burn `EQ` in `bc_aux_static` |
| `bc_aux_sil_sample_frac` / `eq_q` | `0.35` / `0.20` | **`0.15` / `0.35`** | Cut `SIL` domination; `EQ` share in `SIL` rose `5.0% → 8.4%` |
| `opponent_mix` | `EL=0.48, SF=0.28, R/S/D0/D1=0.24` | **`EL=0.60, SF=0.25, R/S/D0/D1=0.15`** + `1.5×` focus on 4 decks | Helped hit **`50.0%` EL Meta (`mir`)**, but hurt `S` (`91.7%→70.8% det`) |
| `adaptive_bc_kl_min_mult` / `ent_end` | `0.50` / `0.001` | **`0.75`** / **`0.002`** | `ada_mult` floored at `0.75` (`u13–250`); `h_type` stayed `0.094–0.117` |

### 2.2 Run-Wide & 11-Stage Telemetry (`metrics.jsonl`)

**Run-Wide Totals (`250` updates, `2,386,598` env steps, `40,697.8 s` metrics clock, `58.64 sps`):**
- **Episodes:** `6,378` (`2,272 W / 4,106 L / 0 D / 0 T / 0 F` = **`35.62%`** training WR under `60%` `Everlight` + `25%` `self_snapshot`).
- **`wr100_everlight`:** mean **`0.1677`** (range `0.0000–0.2700`, peak at `u122`).
- **`wr100_self_snapshot`:** mean `0.5244`, max `0.6600` (`snapshot_pool` `477/999 = 47.75%`).
- **Chaining:** `6,031 / 83,260` (**`7.24%`**, down `3.73×` from `27.00%` in `v23`).
- **Losses (`u11–250`):** `policy_loss` mean `-0.01552`, `0 / 240` positive (`pg_type` `28 / 240 > 0`); `value_loss` `0.00389–0.02204`; `v_obs_loss` `0.03091–0.08200`; `p_win_brier` `0.03903–0.19370`; `frozen_bc_kl` `0.01292–0.42237` (mean `0.2875`); `mir_kl` `0.02241–0.05329` (mean `0.0356`).
- **`bc_aux_loss` (`240` active updates):** **`0` spikes** (`min = 1.4104`, `median = 2.0120`, `mean = 2.1520`, `max = 5.1870`).

| Stage | `dSteps` | `dt (s)` | `sps` | `ep (WR)` | `WR100` | Train WR `R/S/T0/D1/EL/SF` | `pg (type/slot/tile)` | `pPl / ch%` | `H (t/sm/tl)` | `bcKL (coef, mult)` | `frz / mir` | `aux (sp/n)` | `EV` | `kl_app` | `lr` |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `u1–10` | `95.7k` | `1319.2` | `72.57` | `233 (36.1%)` | `0.429` | `0.70/0.94/0.71/0.90/0.20/0.38` | `0.00000 (warmup)` | `0.139 / 5.3%` | `0.091/0.937/2.55` | `0.000 (.0119, 1.00)` | `0.000 / 0.030` | `0.00 (0/0)` | `0.914` | `.00000` | `9.98e-5` |
| `u11–25` | `143.4k` | `1936.6` | `74.06` | `379 (35.6%)` | `0.363` | `1.00/0.86/0.73/0.96/0.17/0.55` | `-0.01998 (-.0003/-.0109/-.0183)` | `0.147 / 5.0%` | `0.100/0.945/2.71` | `0.101 (.0089, 0.76)` | `0.101 / 0.032` | `3.82 (0/15)` | `0.909` | `.00181` | `9.88e-5` |
| `u26–50` | `238.9k` | `4009.5` | `59.59` | `630 (33.3%)` | `0.328` | `1.00/0.78/0.80/0.93/0.13/0.47` | `-0.01880 (-.0004/-.0093/-.0151)` | `0.148 / 5.5%` | `0.097/0.971/2.76` | `0.198 (.0081, 0.75)` | `0.198 / 0.031` | `2.62 (0/25)` | `0.923` | `.00104` | `9.52e-5` |
| `u51–75` | `239.3k` | `4091.4` | `58.49` | `644 (32.1%)` | `0.337` | `1.00/0.76/0.84/0.92/0.15/0.49` | `-0.01806 (-.0004/-.0095/-.0140)` | `0.145 / 5.3%` | `0.111/0.954/2.56` | `0.189 (.0076, 0.75)` | `0.242 / 0.036` | `2.47 (0/25)` | `0.911` | `.00087` | `8.93e-5` |
| `u76–100` | `239.8k` | `4144.4` | `57.86` | `625 (36.3%)` | `0.348` | `1.00/0.72/0.85/0.94/0.18/0.46` | `-0.01807 (-.0005/-.0085/-.0150)` | `0.145 / 6.1%` | `0.117/0.946/2.59` | `0.245 (.0070, 0.75)` | `0.288 / 0.037` | `2.08 (0/25)` | `0.909` | `.00066` | `8.16e-5` |
| `u101–125` | `238.3k` | `4109.8` | `57.99` | `642 (37.5%)` | `0.376` | `1.00/0.66/0.87/0.95/0.18/0.51` | `-0.01629 (-.0006/-.0077/-.0133)` | `0.154 / 8.3%` | `0.108/0.934/2.52` | `0.177 (.0064, 0.75)` | `0.274 / 0.032` | `2.01 (0/25)` | `0.916` | `.00066` | `7.27e-5` |
| `u126–150` | `238.4k` | `4192.0` | `56.87` | `650 (34.8%)` | `0.350` | `1.00/0.63/0.87/0.95/0.16/0.53` | `-0.01661 (-.0005/-.0084/-.0129)` | `0.147 / 10.8%` | `0.108/0.924/2.41` | `0.245 (.0058, 0.75)` | `0.331 / 0.039` | `1.85 (0/25)` | `0.919` | `.00052` | `6.33e-5` |
| `u151–175` | `237.9k` | `4106.1` | `57.93` | `642 (34.3%)` | `0.347` | `1.00/0.64/0.87/0.95/0.14/0.55` | `-0.01455 (-.0004/-.0079/-.0104)` | `0.152 / 11.5%` | `0.109/0.922/2.46` | `0.192 (.0052, 0.75)` | `0.312 / 0.042` | `1.70 (0/25)` | `0.926` | `.00053` | `5.40e-5` |
| `u176–200` | `238.3k` | `4283.1` | `55.64` | `651 (36.6%)` | `0.359` | `1.00/0.64/0.87/0.94/0.14/0.56` | `-0.01327 (-.0003/-.0065/-.0107)` | `0.148 / 8.1%` | `0.095/0.909/2.39` | `0.233 (.0046, 0.75)` | `0.348 / 0.038` | `1.91 (0/25)` | `0.921` | `.00046` | `4.55e-5` |
| `u201–225` | `238.2k` | `4281.5` | `55.64` | `639 (38.7%)` | `0.388` | `1.00/0.67/0.84/0.92/0.22/0.59` | `-0.01130 (-.0003/-.0056/-.0090)` | `0.148 / 7.2%` | `0.089/0.920/2.49` | `0.180 (.0040, 0.75)` | `0.356 / 0.034` | `1.92 (0/25)` | `0.902` | `.00041` | `3.84e-5` |
| `u226–250` | `238.2k` | `4224.2` | `56.40` | `643 (36.9%)` | `0.374` | `1.00/0.67/0.84/0.90/0.18/0.60` | `-0.01006 (-.0003/-.0052/-.0076)` | `0.148 / 5.6%` | `0.094/0.913/2.61` | `0.190 (.0035, 0.75)` | `0.350 / 0.035` | `1.80 (0/25)` | `0.926` | `.00032` | `3.33e-5` |

### 2.3 Kaggle `DET_EVAL` Trajectory (`s20k`) & Local Parity Check

| Update | Wall (`s`) | `detS` | `T` | `D1` | `EL` | `rawEL` | `T0.5` | `mic` | `w10` (`cln` / `unc`) | `comp` | Milestone / Anchor Event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `u25` | `4,245.8` | `0.88` | `0.92` | `1.00` | `0.25` | `0.29` | `0.29` | `0.76` | `1.000 (2/2)` (`0/0` / `.0000`) | `0.758` | `best_det_min_update=50` |
| `u50` | `8,256.2` | `0.75` | `0.88` | `1.00` | `0.25` | `0.25` | `0.29` | `0.79` | `0.944 (17/18)` (`9/10=.900` / `.0003`) | `0.739` | `best_det`, `best_el`, `[ANCHOR_REFRESH] detMean=0.81` |
| `u75` | `12,365.5` | `0.88` | `0.83` | `0.92` | `0.29` | `0.25` | `0.12` | `0.79` | `0.875 (7/8)` (`4/5=.800` / `.0001`) | `0.747` | `bestComp=0.747`, `bestEL=0.29` |
| `u100` | `16,492.9` | `0.79` | `0.92` | `1.00` | `0.29` | `0.25` | `0.29` | **`0.86`** | `0.750 (6/8)` (`1/3=.333` / `.0000`) | `0.777` | `top_det_u100`, `[ANCHOR_REFRESH] detMean=0.85` |
| `u125` | `20,606.6` | `0.79` | `0.92` | `1.00` | `0.25` | `0.21` | `0.12` | **`0.86`** | `1.000 (2/2)` (`0/0` / `.0000`) | `0.766` | Maintained `micro=0.86` |
| `u150` | `24,776.3` | `0.75` | `0.88` | `1.00` | `0.21` | `0.21` | **`0.38`** | `0.83` | `1.000 (6/6)` (`0/0` / `.0000`) | `0.734` | `[ANCHOR_REFRESH] detMean=0.81` |
| `u175` | `28,906.0` | `0.83` | **`0.96`** | `1.00` | `0.21` | `0.17` | `0.12` | `0.79` | `0.000 (0/0)` (`0/0` / `.0000`) | `0.754` | `detT=0.96` |
| **`u200`** | `33,213.4` | `0.75` | `0.88` | `1.00` | **`0.46`** | **`0.38`** | `0.33` | `0.79` | `1.000 (3/3)` (`0/0` / `.0000`) | **`0.797`** | **`best_det`**, **`best_el=0.46`**, `[ANCHOR_REFRESH] detMean=0.81` |
| `u225` | `37,463.4` | `0.88` | `0.92` | `1.00` | `0.29` | `0.25` | `0.29` | `0.79` | `1.000 (1/1)` (`0/0` / `.0000`) | `0.777` | `detEL` reverted to `0.29` |
| `u250` | `41,663.9` | `0.88` | **`0.96`** | `1.00` | `0.29` | `0.17` | `0.29` | `0.83` | `0.000 (0/0)` (`0/0` / `.0000`) | `0.791` | `top_det_u250`, `[ANCHOR_REFRESH] detMean=0.92` |

- **Local `s20k` Parity (`v24_u250_ema`, `eval_micro_tests=False`):** `detS=0.875, detT=0.958, detD1=1.000, detEL=0.292, w10_cln=0/0, unc=0.0000, active_cards=8, det_eq_plays=54, det_log_plays=104, comp=0.769` — exact match to Kaggle `u250` (`0.88/0.96/1.00/0.29`). Notice why `best_det.pt`/`best_el.pt` locked onto `u200`: `24g` variance on `s20k` gave `u200` `0.46`, even though `v24_u250_ema` outperforms `v24_u200_ema` across every independent 24g benchmark (`50.0%` vs `25.0%` Meta `mir`, `50.0%` vs `29.2%` Mirror `mir`, `19-5` H2H `det`, `24/29` vs `23/29` micro).

### 2.4 Local Multi-Deck Gauntlet (`seed_base=10_000`, `24g` R/S/D0 + `12g` D1, `hp_off`)

| Checkpoint (Mode) | `R` (cd) | `S` (cd) | `D0` (cd) | `D1` (cd) | Gauntlet Elo | `w10_cln` / `w10` | `e90` `(n, dur, cd)` *(S)* | `pw` `(R/S/D0)` | `brier` `(R/S/D0)` |
|---|---|---|---|---|---:|---|---|---|---|
| `v23_u253_ema` (`det`, ref) | `100.0% (+2.79)` | `91.7% (+1.50)` | `95.8% (+1.79)` | `100.0% (+1.75)` | **`1746.7`** | `0/0` / `0/0` | `(77, 173.2s, +1.909)` *(all)* | `.721/.613/.612` | `.1502/.2008/.2076` |
| `v24_u100_ema` (`det`) | `100.0% (+2.67)` | `83.3% (+1.29)` | `95.8% (+1.92)` | `100.0% (+2.17)` | `1666.7` | `0/0` / `3/3` | `(24, 178.1s, +1.292)` | `.692/.555/.678` | `.1653/.2088/.1641` |
| `v24_u200_ema` (`det`) | `100.0% (+2.75)` | `70.8% (+0.62)` | `95.8% (+1.42)` | `91.7% (+1.92)` | `1557.5` | `0/0` / `0/0` | `(23, 184.6s, +0.522)` | `.626/.511/.572` | `.2360/.2086/.2442` |
| `v24_u200_ema` (`mir`) | `100.0% (+2.54)` | `79.2% (+0.96)` | **`100.0% (+1.96)`** | **`100.0% (+2.25)`** | `1666.7` | `0/0` / `0/0` | `(24, 182.0s, +0.958)` | `.615/.449/.615` | `.2500/.2541/.2436` |
| **`v24_u250_raw` (`det`)** | **`100.0% (+2.58)`** | `83.3% (+1.50)` | **`100.0% (+1.96)`** | **`100.0% (+2.25)`** | **`1703.3`** | `0/0` / `0/0` | `(24, 175.6s, +1.500)` | `.630/.498/.614` | `.2211/.2854/.2407` |
| `v24_u250_ema` (`det`) | `100.0% (+2.62)` | `70.8% (+1.17)` | `91.7% (+1.71)` | **`100.0% (+2.33)`** | `1557.5` | `0/0` / `0/0` | `(23, 180.9s, +1.087)` | `.651/.530/.646` | `.2105/.2645/.2148` |
| `v24_u250_ema` (`sto`) | `100.0% (+2.50)` | **`87.5% (+1.12)`** | `91.7% (+1.50)` | **`100.0% (+2.08)`** | `1666.7` | `0/0` / `0/0` | `(24, 178.3s, +1.125)` | `.661/.529/.584` | `.2000/.2554/.2424` |
| `v24_u250_ema` (`mir`) | `100.0% (+2.75)` | `83.3% (+1.38)` | `83.3% (+1.38)` | **`100.0% (+2.42)`** | `1580.9` | `0/0` / `0/0` | `(23, 180.4s, +1.304)` | `.647/.561/.578` | `.2081/.2721/.2216` |

### 2.5 `Everlight v15` Meta & Hog Mirror Benchmarks (`24g`, `seed_base=19_000`, `hp_off`)

#### A. `Everlight v15` Meta (`24` Archetype Decks)

| Checkpoint (Mode) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` (`self/opp`) | `ab/g` (`self/opp`) | `EQ / Log` | `w10` (`cln`) | Opening (`t / elix`) | `pw (brier)` |
|---|---|---:|---:|---:|---:|---|---|---|---|
| `v23_u253_ema` (`det`, ref) | `41.7% (10-14-0)` | `-0.542` | `169.2s` | `32.0/21.2` | `1.75/0.42` | `1 / 26` | `0/0 (0/0)` | `140.4t/8.50e` | `.394 (.1835)` |
| `v24_u100_ema` (`det`)* | `20.8% (5-19-0)` | `-1.000` | `172.9s` | `32.1/22.2` | `1.72/0.20` | `13 / 23` | `7/7 (0/0)` | `144.4t/8.57e` | `.387 (.1768)` |
| `v24_u200_ema` (`det`) | `20.8% (5-19-0)` | `-1.125` | `172.0s` | `32.5/22.4` | `1.12/0.25` | `11 / 31` | `2/2 (0/0)` | `151.2t/8.69e` | `.317 (.1496)` |
| `v24_u200_ema` (`mir`) | `25.0% (6-18-0)` | `-0.750` | `170.8s` | `31.8/22.5` | `0.67/0.42` | `8 / 28` | `1/1 (0/0)` | `151.2t/8.69e` | `.315 (.1282)` |
| `v24_u250_raw` (`det`) | `20.8% (5-19-0)` | `-1.292` | `177.7s` | `33.1/22.3` | `1.25/0.17` | `6 / 16` | `1/1 (0/0)` | `140.0t/8.49e` | `.259 (.1165)` |
| `v24_u250_ema` (`det`) | `29.2% (7-17-0)` | `-0.583` | `171.3s` | `31.9/22.2` | `0.79/0.33` | `10 / 23` | `1/1 (0/0)` | `144.2t/8.57e` | `.323 (.1890)` |
| **`v24_u250_ema` (`mir`)** | **`50.0% (12-12-0)`** | **`-0.125`** | `174.0s` | `32.9/23.4` | `1.08/0.29` | **`10 / 30`** | `2/2 (0/0)` | `144.2t/8.57e` | `.362 (.1948)` |
| `v24_u250_ema` (`T0.5`) | `16.7% (4-20-0)` | `-0.958` | `177.7s` | `33.4/22.5` | `1.25/0.25` | `13 / 27` | `1/1 (0/0)` | `141.2t/8.51e` | `.294 (.1882)` |
| `v24_u250_ema` (`sto`) | `20.8% (5-19-0)` | `-0.875` | `177.4s` | `34.6/23.6` | `2.00/0.38` | `19 / 54` | `2/2 (0/0)` | `139.6t/8.48e` | `.325 (.1605)` |

*\*Note: `v24_u100_ema (det)` ran all `25` `META_OPPONENT_DECKS` (`5/25 = 20.0%`, `5/24 = 20.8%` on the standard 24g slice; aggregate `cd/len/cg/ab/open/pw` shown over its 25-game run, `EQ/Log` over the 24g slice).*

- **Opening Card Hist (`v24_u250_ema det/mir`):** `{MightyMiner: 15, ElectroSpirit: 4, HogRider: 3, Skeletons: 2}` (`15/24` `MightyMiner` bias unchanged from `v22`/`v23`).
- **Paired Meta Episode Flips:**
  - `v23_u253_ema (hp_off) → v24_u250_ema (mir)`: `W→W (4)`: `lavaloon, egiant_control, egolem_battle_healer, giant_graveyard` | **`L→W (8)`**: `golem_beatdown, hog_26_musk, goblin_giant_sparky, drill_cycle, mortar_bait, giant_skeleton_clone, miner_wb_magic_archer, giant_double_prince` | `W→L (6)`: `miner_poison, xbow_30, log_bait_classic, splashyard, royal_giant, recruits_fireball_bait` | `L→L (6)`: `pekka_bridge_spam, royal_hogs_eq, balloon_cycle, mk_ram_rider, 3m_pump_bait, lumberloon_freeze`.
  - `v24_u250_ema (det) → v24_u250_ema (mir)`: `W→W (5)` | **`L→W (7)`**: `hog_26_musk, goblin_giant_sparky, drill_cycle, egolem_battle_healer, giant_skeleton_clone, miner_wb_magic_archer, giant_double_prince` | `W→L (2)`: `xbow_30, log_bait_classic` | `L→L (10)`.
  - `v24_u200_ema (det) → v24_u250_ema (det)`: `W→W (0)` | `L→W (7)` | `W→L (5)` | `L→L (12)`.
- **Focus-Deck Outcomes (`v24_u250_ema mir` / `det`):** `lavaloon`: **`W (3-1)` / `W (3-1)`** | `goblin_giant_sparky`: **`W (3-2)`** / `L (0-1)` | `balloon_cycle`: `L (1-3)` / `L (0-2)` | `3m_pump_bait`: `L (0-3)` / `L (0-3)`.
- **Training `meta_deck_ema_wr` at `u250`:** Weakest: `goblin_giant_sparky (0.0000)`, `mk_ram_rider (0.0000)`, `recruits_fireball_bait (0.0001)`, `pekka_bridge_spam (0.0003)`, `hog_26_musk (0.0292)`, `balloon_cycle (0.0696)`, `miner_wb_magic_archer (0.0733)`, `3m_pump_bait (0.1035)`, `giant_double_prince (0.1241)`, `giant_graveyard (0.1404)`, `lavaloon (0.2398)`; Strongest: `drill_cycle (0.5818)`, `egolem_battle_healer (0.4539)`, `log_bait_classic (0.3991)`, `royal_hogs_eq (0.3866)`.

#### B. `Everlight v15` Hog 2.6 Mirror (`24g`, `seed_base=19_000`)

| Checkpoint (Mode) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` | `ab/g` | `EQ / Log` | `w10` (`cln`) | Opening (`t / elix`) | `pw (brier)` |
|---|---|---:|---:|---|---|---|---|---|---|
| `v23_u253_ema` (`det`, ref) | `33.3% (8-16-0)` | `-0.208` | `188.6s` | `35.2/30.5` | `0.92/1.00` | `0 / 4` | `5/5 (0/0)` | `—` | `.377 (.1710)` |
| `v24_u100_ema` (`det`) | `25.0% (6-18-0)` | `-0.458` | `186.1s` | `35.0/30.0` | `0.62/0.79` | `0 / 2` | `4/5 (0/1)` | `145.8t/8.60e` | `.295 (.1823)` |
| `v24_u200_ema` (`det`) | `29.2% (7-17-0)` | `-0.417` | `189.9s` | `35.5/32.2` | `0.79/1.17` | `2 / 10` | `4/4 (0/0)` | `151.2t/8.69e` | `.335 (.2470)` |
| `v24_u200_ema` (`mir`) | `29.2% (7-17-0)` | `-0.625` | `183.8s` | `34.0/31.2` | `0.54/0.58` | `0 / 7` | `6/6 (0/0)` | `151.2t/8.69e` | `.293 (.1464)` |
| `v24_u250_ema` (`det`) | `37.5% (9-15-0)` | `-0.250` | `187.2s` | `34.4/30.5` | `0.50/1.29` | `4 / 4` | `2/2 (0/0)` | `144.2t/8.57e` | `.353 (.1977)` |
| **`v24_u250_ema` (`mir`)** | **`50.0% (12-12-0)`** | **`+0.292`** | `185.3s` | `34.4/29.6` | `0.58/1.00` | `3 / 8` | `2/2 (0/0)` | `144.2t/8.57e` | `.368 (.2413)` |
| `v24_u250_ema` (`T0.5`) | `37.5% (9-15-0)` | `+0.000` | `183.3s` | `33.8/29.7` | `0.33/1.21` | `2 / 9` | `1/1 (0/0)` | `141.2t/8.51e` | `.310 (.1832)` |

### 2.6 `29` Micro-Tests (`det / sto / mir`) & `t=0` Logit Forensics

**`29`-Drill Suite (`seed=2025`):**
- `v23_u253_ema` (`det`): `22/29` (`75.9%`, `A:3/4, B:3/4, C:4/4, D:3/3, E:3/3, F:2/5, G:3/4, H:1/2`)
- `v24_u100_ema` (`det/sto/mir`): `24/29` / `23/29` / **`25/29` (`86.2%`, `A:4/4, B:4/4, C:4/4, D:3/3, E:3/3, F:3/5, G:3/4, H:1/2`)**
- `v24_u200_ema` (`det/sto/mir`): `23/29` / `22/29` / `23/29`
- `v24_u250_raw` (`det`): `24/29` (`82.8%`, `A:3/4, B:4/4, F:3/5`)
- **`v24_u250_ema` (`det/sto/mir`):** **`24/29` / `24/29` / `24/29` (`82.8%`)** — `det/mir`: `A:3/4, B:4/4, C:4/4, D:3/3, E:3/3, F:3/5, G:3/4, H:1/2`; `sto`: **`A:4/4`**, `B:3/4, C:3/4, D:3/3, E:3/3, F:2/5`, **`G:4/4, H:2/2`**.
- **Resolved vs `v23`:** `v24_u250_ema (det)` newly passed **`barb_barrel_vs_goblin_barrel`** (`B: 4/4`) and **`eq_hit_cannon_and_tower`** (`F: 2/5 → 3/5`).

**`v24_u250_ema (det)` Remaining 5 Failing Drills `t=0` Logit Forensics:**
- `anti_eq_high_cannon_vs_hog_eq` *(regressed from `u100_ema` `PASS`)*: `elix=5.61, P(W)=0.0618, P(P)=0.9382`, `slot`: **`Cannon 0.883 (+6.00)`** `>> Skeletons 0.061 (+3.33) > MM 0.050 (+3.13)` — slot selection is completely fixed (`v23`: `MM 0.841 > Can 0.029`), **only failed because tile was `(9, 10)` instead of high anti-EQ `(9, 13)`** (`u200` targeted `(9, 13)` but waited `P(W)=0.560`).
- `hog_then_optimal_eq`: `elix=7.54, P(W)=0.0110, P(P)=0.9890`, `slot`: `HogRider 0.612 (-2.70) > EQ 0.304 (-3.40) @ (9,20)` — plays `HogRider @ (16,14)`, then `EQ` does not hit optimal `(11, 22)`.
- `eq_spell_finish_low_tower`: `elix=7.60, P(W)=0.3151, P(P)=0.6849`, `slot`: `ElectroSpirit 0.363 (-0.02) > Skeletons 0.349 (-0.06) > EQ 0.186 (-0.69) @ (3, 25)` — `EQ` targets the right tile `(3, 25)` and `P(P)` flipped from `0.138 → 0.685`, but still trails cycle cards at `t=0`.
- `mighty_miner_latest_copy_ability_retarget`: `elix=2.04, P(W)=0.7489, P(AB0)=0.2506` (`u200: 0.3081`, vs `v23: 0.0000`) — huge recovery from `0.000` to `0.251`, passes in `sto`, just under `0.5` in `det`.
- `dual_ability_champion_plus_hero_control`: `elix=4.05, P(W)=0.3112, P(P)=0.0364, P(AB0)=0.3057, P(AB1)=0.3467` — near 3-way tie, triggers `AB1` slightly over `AB0` (`sto` passes `2/2`).

### 2.7 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24g`, `seed_base=15_000`, `hp_off`)

| Matchup | Mode | `WR` | `sr` | `W-L-D-T` | `cd` | `len` | `ab/g` (`A/B`) | `EQ / Log` (`A` vs `B`) |
|---|---|---:|---:|---|---:|---:|---|---|
| **`v24_u250_ema vs v23_u253_ema`** | **`det`** | **`66.7%`** | `66.7%` | **`16-8-0-0`** | **`+0.458`** | `201.2s` | `1.38 / 1.12` | **`7 / 12`** vs `0 / 2` |
| `v24_u250_ema vs v23_u253_ema` | `sto` | `54.2%` | `54.2%` | `13-11-0-0` | `+0.000` | `191.3s` | `2.42 / 2.08` | `11 / 32` vs `7 / 28` |
| `v24_u250_ema vs v23_u253_ema` | `mir` | `37.5%` | `37.5%` | `9-15-0-0` | `-0.375` | `210.5s` | `0.46 / 1.83` | `2 / 6` vs `0 / 9` |
| `v24_u200_ema vs v23_u253_ema` | `det` | `37.5%` | `37.5%` | `9-15-0-0` | `-0.292` | `212.7s` | `0.50 / 2.04` | `4 / 5` vs `0 / 7` |
| `v24_u200_ema vs v23_u253_ema` | `mir` | `58.3%` | `58.3%` | `14-10-0-0` | `+0.125` | `204.4s` | `1.04 / 1.33` | `7 / 18` vs `0 / 8` |
| `v24_u200_ema vs v24_u250_ema` | `det` | `20.8%` | `20.8%` | `5-19-0-0` | `-0.792` | `205.5s` | `0.79 / 1.25` | `4 / 16` vs `3 / 14` |
| `v24_u200_ema vs v24_u250_ema` | `mir` | `50.0%` | `50.0%` | `12-12-0-0` | `-0.042` | `207.6s` | `1.29 / 0.92` | `5 / 17` vs `4 / 9` |
| `v24_u100_ema vs v24_u250_ema` | `det` | `50.0%` | `50.0%` | `12-12-0-0` | `+0.000` | `210.3s` | `2.38 / 0.54` | `2 / 13` vs `1 / 2` |
| **`v24_u250_ema vs v22_u216_ema`** | **`det`** | **`62.5%`** | `62.5%` | `15-9-0-0` | `+0.208` | `210.0s` | `1.21 / 1.92` | `7 / 9` vs `0 / 4` |
| **`v24_u250_ema vs v21_u225_best_det`** | **`det`** | **`70.8%`** | `70.8%` | **`17-7-0-0`** | **`+0.417`** | `216.6s` | `1.08 / 4.71` | `8 / 8` vs `3 / 20` |
| **`v24_u250_ema vs v20_u200_ema`** | **`det`** | **`62.5%`** | `62.5%` | `15-9-0-0` | **`+0.417`** | `198.4s` | `1.50 / 7.29` | `6 / 12` vs `7 / 8` |
| `v24_u200_ema vs v22_u216_ema` | `det` | `70.8%` | `70.8%` | `17-7-0-0` | `+0.583` | `205.4s` | `1.62 / 1.29` | `7 / 11` vs `0 / 3` |

---

## 3. Stage-by-Stage Learning Narrative, Deep Probes & Replay Forensics

### 3.1 What the Model Was Doing & Learning Stage-by-Stage (`u1 → u250`)

1. **Stage 1 (`u1–u10`): Critic Warmup & Clean Macro Cadence.**
   - Policy remained frozen (`pg=0.000`) while critic heads adapted (`EV=0.914`). Disabling `hand_pending` wakeup immediately cut sub-step chaining from `26.7%` (`v23`) to **`5.3%`**.
2. **Stage 2 (`u11–u50`): Rapid `bc_aux` Drill/Type Rewiring & `ada_mult` Floor Lock-In (`u13`).**
   - Running `bc_aux` on all `3` epochs every update (`coef=0.012`, `type_w=0.35`, `eq_w=4.5`, `drill_min_frac=0.40`) immediately drove `bc_aux_loss` down (`3.82 → 2.62`) and reshaped `action_head.type` and `slot_logits`. Meanwhile `bc_kl` started low (`0.101 → 0.198 < target 0.28 ± 0.04`), locking `ada_mult` at its **`0.75` floor from `u13` onward for all `238` remaining updates**.
3. **Stage 3 (`u51–u100`): Drill Mastery Peak (`25/29 mir`) & Initial `EL` Recovery.**
   - At `u100`, `v24_u100_ema` hit **`25/29` (`mir`) / `24/29` (`det`)** micro-tests (passing `anti_eq_high_cannon_vs_hog_eq` and `barb_barrel_vs_goblin_barrel`), `1666.7` Gauntlet Elo (`83.3% S`, `100% D1`), and cast `13` `EQ` in EL Meta (`20.8%`), while `train_wr` remained low (`32.1%–36.3%`) under `60%` `Everlight`.
4. **Stage 4 (`u101–u150`): `EL` Focus-PFSP Loss-Sink & Mid-Run Chaining Spike (`10.8%`).**
   - `wr100_everlight` peaked at `0.2700` (`u122`), `h_tile` tightened (`2.76 → 2.41`), and sub-step `fast_chain` briefly rose (`8.3% → 10.8%`). However, `60%` `Everlight` with `1.5×` focus on `0%`-WR decks kept `~83%` of `EL` rollouts in loss states.
5. **Stage 5 (`u151–u200`): `u200` `s20k` Spike vs. Growing Spatial Mirror Asymmetry.**
   - `u200` hit `detEL=0.46` (`comp=0.797`) on Kaggle `s20k` (triggering `best_det.pt` and `best_el.pt`) and dropped `bc_aux_drills p<0.2%` to **`8.6%`**, yet local `24g` benchmarks revealed `u200_ema` only scored `20.8% det / 25.0% mir` Meta and lost `5-19` (`20.8%`) H2H to `u250_ema`. Meanwhile `mir_tv_tl` expanded (`0.1280 → 0.1640`).
6. **Stage 6 (`u201–u250`): `50.0% mir` Breakthrough vs. Late Drill Erosion & `EL` Rollout Dip.**
   - `u201–225` hit the highest training stage WR (`38.8%`, `wrEL=0.22`), and by `u250` `v24_u250_ema (mir)` reached **`50.0%` EL Meta (`12-12-0`)** and **`50.0%` EL Hog Mirror (`12-12-0`, `+0.292 cd`)**, sweeping `v20–v23` H2H (`62.5%–70.8%`). Simultaneously, however, `mir_tv_tl` reached `0.1811` (opening a `-20.8 pp` `mir→det` Meta gap), `bc_aux_coef` decay (`0.0035`) let drill `p<0.2%` rebound (`8.6% → 17.1%`), `S` Gauntlet slipped (`83.3% → 70.8% det`), and `wr100_everlight` dipped back to `0.11` (`u250`) as `h_tile` drifted back up (`2.39 → 2.61`).

### 3.2 Shared `355`-Step Probe (`seed=7777`) & `Live300` Rollouts (`seed=3333`)

| Checkpoint | `P(PLAY)` (`<4 / [4,7) / [7,9)`) | `top1 / H_tl` | `raw_sl` (`μ ± σ`) | `mir_tv` (`t / s / tl`) | `Live300 Det` (`MM/Hog/ES/Sk/FC/Can/Log/EQ`, `L%`) | `Live300 Sto` (`EQ/Log`) | Key Slot `P` (`logit`) |
|---|---|---|---|---|---|---|---|
| `v23_u253_ema` | `.1004 / .4430 / .7869` | `.458 / 2.04` | `-0.23 ± 1.96` | `.0077/.0122/.1325` | `5/3/5/5/4/3/1/ 0`, `57.7%` | `0 / 2` | `MM .753 (+2.12)`, `Hog .186 (-0.85)`, `Can .157 (-0.86)`, `EQ .101 (-1.45)` |
| `v24_u100_ema` | `.1105 / .2948 / .7405` | `.464 / 2.06` | `-0.39 ± 1.89` | `.0062/.0140/.1280` | `4/3/5/5/3/4/1/ 0`, `28.0%` | `0 / 2` | `MM .643 (+0.85)`, `Hog .211 (-1.22)`, `Can .203 (-0.56)`, `EQ .141 (-1.29)` |
| `v24_u200_ema` | `.1057 / .3030 / .7489` | `.472 / 1.97` | `-0.12 ± 2.11` | `.0069/.0173/.1640` | `4/3/4/4/3/4/0/ 0`, `54.5%` | `0 / 1` | `MM .616 (+0.98)`, `Hog .238 (-0.89)`, `Can .188 (-0.14)`, `EQ .133 (-1.10)` |
| `v24_u250_raw` | `.1021 / .3139 / .7858` | `.418 / 2.24` | `-0.11 ± 2.31` | `.0039/.0137/.1627` | `5/1/5/5/5/5/0/ 0`, `34.6%` | `1 / 2` | `MM .600 (+1.00)`, `Hog .267 (-0.60)`, `Can .201 (+0.19)`, `EQ .123 (-1.55)` |
| `v24_u250_ema` | `.1039 / .3074 / .7746` | `.443 / 2.11` | `-0.02 ± 2.27` | `.0051/.0164/.1811` | `5/2/5/5/4/5/0/ 0`, `38.5%` | `3 / 4` | `MM .600 (+1.09)`, `Hog .280 (-0.40)`, `Can .191 (+0.11)`, `EQ .127 (-1.28)` |

### 3.3 `Self-Cycle` Ablation (`steps=200, seeds=7777..7779`) & Module Parameter Drift

| Checkpoint | `self_cycle_proj` L2 | `d_slot_logit` | `tv_slot` | `slot_flip%` |
|---|---:|---:|---:|---:|
| `v24_u100_ema` | `8.7676` | `0.01440` | `0.00265` | `0.73%` |
| `v24_u200_ema` | `8.7464` | `0.01561` | `0.00263` | `0.71%` |
| `v24_u250_ema` | `8.7431` | `0.01062` | `0.00158` | `1.07%` |

**Module Parameter Drift (`v23_u253_ema → v24_u250_ema` | `raw ↔ ema @ u250` | `v23_ema ↔ anc@u250`):**
- Trunk & Temporal: `blocks` `6.71% | 0.83% | 3.89%`; `spatial_stem` `6.30% | 0.83% | 3.64%`; `pool_proj` `8.02% | 0.87% | 4.62%`; `gru` `6.57% | 0.72% | 3.79%`.
- Encoders & Heads: `hand_slot_enc` `3.82% | 0.52% | 2.25%`; `self_cycle_proj` `4.61% | 0.66% | 2.68%`; **`action_head.type` `19.06% | 1.15% | 10.77%`** *(reflects strong `bc_aux_type_weight=0.35` + `ab_mult=2.0` rewiring)*; `action_head.slot` `5.69% | 0.68% | 3.33%`; `tile_conv` `4.25% | 0.50% | 2.51%`; `critic.v_full` `5.18%`; `v_obs` `5.43%`; `p_win` `4.40%`; `prior` `2.36%`.

### 3.4 `bc_aux` & `SIL` NLL Diagnostics (`slot / tile / p<0.2% / type` + `EQ`/`AB`)

| Subset | `v23_u253_ema` | `v24_u100_ema` | `v24_u200_ema` | `v24_u250_raw` | `v24_u250_ema` |
|---|---|---|---|---|---|
| `bc_aux_all` (`70`) | `1.980 / 4.114 / 44.7% / 2.486` | `0.852 / 4.209 / 12.3% / 1.400` | `0.771 / 4.134 / 9.6% / 1.353` | `0.773 / 3.974 / 11.4% / 1.346` | **`0.751 / 4.060 / 12.3% / 1.304`** |
| **`bc_aux_drills` (`38`)** | `2.682 / 5.968 / 65.7% / 4.457` | `0.854 / 5.777 / 11.4% / 2.304` | `0.779 / 5.312 /` **`8.6%`** `/ 1.920` | `0.805 / 5.394 / 20.0% / 1.747` | **`0.770 / 5.388 / 17.1% / 1.800`** |
| `  └─ EQ (11)` / `AB (10)` | `EQ 2.48 / 4.49 / 4.23` · `AB 7.28` | `EQ 0.85 / 4.55 / 3.15` · `AB 2.04` | `EQ 0.82 / 3.83 / 1.68` · `AB 1.30` | `EQ 0.98 / 4.25 / 1.35` · `AB 1.30` | `EQ 0.87 / 4.10 / 1.44` · `AB 1.41` |
| `bc_aux_static` (`32`) | `1.669 / 3.401 / 35.4% / 1.599` | `0.851 / 3.607 / 12.7% / 0.993` | `0.768 / 3.680 / 10.1% / 1.097` | `0.759 / 3.428 / 7.6% / 1.165` | `0.743 / 3.549 / 10.1% / 1.081` |
| **`sil_everlight` (`80`)** | `0.972 / 2.132 / 23.4% / 0.861` | `0.756 / 1.975 / 12.4% / 0.474` | `0.654 / 1.017 / 11.0% / 0.259` | `0.621 / 1.082 / 13.1% / 0.272` | **`0.550 / 0.943 / 11.7% / 0.262`** |
| `sil_mirror` (`48`) | `0.872 / 2.084 / 15.2% / 1.063` | `0.864 / 2.342 / 11.4% / 0.638` | `0.615 / 1.232 / 10.5% / 0.265` | `0.528 / 1.090 / 10.5% / 0.252` | `0.520 / 1.033 / 6.7% / 0.239` |

### 3.5 Loss Replay Forensics (`v24_u250_ema det` Traced `Everlight v15` Losses)

- **Systemic `0 / 182` Anti-EQ Cannon Placement:** Across all `96` Cannon placements in `v24_u250_ema (det)` Meta losses and all `86` Cannon placements in Mirror losses, **`0 / 182` (`0.0%`) were placed high (`y >= 12`)**. Every Cannon clustered at low-center `(8, 10)/(9, 10)` (or `(8, 11)/(9, 11)`), giving opponent `EQ` spells free tower + Cannon value.
- **`egolem_battle_healer` (`ep20`, `1-3`, `173.3s`):** `opp_hps=[0, 324, 2730]`; `EQ=1, Log=4, AB=2`, yet `missedEQ=94` decision windows where enemy right princess tower was `<= 350 HP` while `EQ` was ready & affordable in hand; `26/39` plays at `<4.0` elixir (`meanE=3.45`).
- **`royal_hogs_eq` (`ep4`, `0-1`, `237.0s` OT):** Lost in deep overtime (`drop=233.0s`) casting **`EQ=0, Log=1, AB=0`** vs Everlight's **`EQ=5, AB=7`**, planting 6 Cannons at `(8,10)/(9,10)`.
- **`balloon_cycle` (`ep14`, `0-2`, `184.1s`) & `lumberloon_freeze` (`ep21`, `0-2`, `184.1s`):** Both cast `EQ=0, Log=0, AB=0`; `balloon_cycle` lost its first tower at `56.3s`; `lumberloon_freeze` left opponent's right tower at `380 HP` (`opp_hps=[1462, 380, 4824]`).
- **`goblin_giant_sparky` (`ep11`, `0-1`, `190.8s`) & `3m_pump_bait` (`ep23`, `0-3`, `177.5s`):** Against `goblin_giant_sparky` (`det` loss `0-1` at `190.8s`, won `3-2` in `mir`), `det` cast `EQ=0, Log=0, AB=0`; against `3m_pump_bait`, cast `EQ=2, Log=3, AB=1` (`meanE=3.67`, `21/35` `<4.0` elixir plays) and still got 3-crowned.
- **`mk_ram_rider` (`ep15`, `0-3`, `101.9s`) & `recruits_fireball_bait` (`ep18`, `0-3`, `92.8s`):** Early blitz losses (`drop=80.8s` / `40.9s`, `EQ=0, Log=0, AB=0`).
- **Hog Mirror (`ep0`, `ep1`, `ep2`, `ep4`, `ep6`, `ep13`):** Everlight Mirror cast `2–4 EQ + 0–4 Log + 0–5 AB` per loss while `v24_u250_ema (det)` cast **`0 EQ + 0 Log`** in `ep0, ep1, ep2, ep4, ep13` (`1 EQ` in `ep6`), always planting Cannons at `(8,10)/(9,10)`.

---

## 4. Detailed RL & Policy Diagnosis: Why `v24` Missed the Exit Gates

### 4.1 Root Cause #1 (P0): Spatial Mirror Asymmetry (`mir_tv_tl: 0.1325 → 0.1811`, `-20.8 pp` `mir→det` Gap)
- **Exact Mechanism:** `mirror_kl_coef=0.12` (`tile_weight=0.35`, `peak_weight=0.15`) was overwhelmed as `bc_aux` (`240` updates × `3` epochs) and single-sided rollouts pushed `tile_conv` (`4.25%` drift) and `pool_proj` (`8.02%` drift). `mir_tv_tl` climbed `37%` (`0.1325 → 0.1811`), creating a **`+20.8 pp` Meta (`50.0% mir` vs `29.2% det`)** and **`+12.5 pp` Mirror (`50.0% mir` vs `37.5% det`)** evaluation gap.

### 4.2 Root Cause #2 (P0): Rollout-vs-Eval Gap & Over-Aggressive `60%` EL Focus-PFSP
- **Exact Mechanism:** Training rollouts sample from `raw` weights (`20.8%` Meta) at `T=1.0` (`H_tile=2.61`, `ema_sto=20.8%` Meta) against `60%` `Everlight` with `1.5×` focus PFSP on `0%`-WR decks (`goblin_giant_sparky 0.0000`, `mk_ram_rider 0.0000`, `balloon_cycle 0.0696`). That kept `train_wr=35.62%` (`wr100_everlight=0.1677`) and depressed `bc_kl` (`0.10–0.24 < 0.28`), pinning `ada_mult=0.75` for `238/240` updates, while starving `scripted` (`0.06`) caused Gauntlet `S` to fall `91.7% → 70.8% det` (`Elo 1746.7 → 1557.5`).

### 4.3 Root Cause #3 (P0): Tile NLL Starvation in `bc_aux_drills` (`bc_aux_tile_weight: 0.10`)
- **Exact Mechanism:** [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L3446-L3449) applies a single global `bc_aux_tile_weight: 0.10` (vs `1.5` slot and `0.35` type), while `SIL` dominates tile gradients on general play (`tile_nll: 2.13 → 0.94`). Thus drill `tile_nll` stayed at `5.388` (`v23`: `5.968`), failing to move Cannon placements off `(8,10)/(9,10)` to anti-EQ `(7,13)/(10,13)` or aim `hog_then_optimal_eq` at `(11,22)`.

### 4.4 Root Cause #4 (P1): Residual `EQ`/`AB0` Hesitation, Late Drill Erosion & Latent `is_eq_lut` Bug
- **Exact Mechanism:** `bc_aux_coef` annealed `0.012 → 0.005` (`0.0035` mean in `u226–250`), allowing `bc_aux_drills` `p<0.2%` to rebound `8.6% (u200) → 17.1% (u250)` and `anti_eq` to regress (`u100 PASS → u250 FAIL`). Meanwhile, `is_eq_lut` in [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L1482-L1485), [bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L1257-L1261), and [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L384-L388) lacks a leading `[False]` for embedding pad `0` and must be fixed before any `Evo Earthquake` / neighbor-card expansion.

### 4.5 Root Cause #5 (P1): `24g` `DET_EVAL` Gate Variance & Stale `QUEUED` TPU `v3.1`
- **Exact Mechanism:** `s20k` `24g` noise caused `u200` (`0.46` EL, `20.8%` on `19k` Meta) to overwrite `best_det.pt`/`best_el.pt` instead of `u250` (`50.0% mir` / `29.2% det` Meta, `19-5` over `u200`), and TPU `v5e-8` stayed `QUEUED` on pre-`f7ecaae` code.

---

## 5. Detailed RL & Policy Improvement Plan

### Track A (Primary Strategic Compute): Patch `is_eq_lut`, Cancel Stale Queue & Launch `v3.1 Z_2 + Neural ExIt` on TPU `v5e-8`
1. **Patch `is_eq_lut` off-by-one:** Prepend `False` for pad index `0` in [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L384-L388) (and `ppo_learner.py` / `bc_warmstart.py`).
2. **Cancel stale Dec 25 `QUEUED` TPU kernel and re-push `izyghk/royaleengine-tpu-v3-1-exit`:** `z2_equivariant: true` ([phase3_tpu_v31_exit.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase3_tpu_v31_exit.yaml#L45)) structurally eliminates the `20.8 pp` spatial mirror asymmetry, while `6.21M` params + `seq_len=64` + `neural_lookahead` `ExIt` bypasses the T4 capacity wall.

### Track B (Next Kaggle `2× T4` `11.5h` Round — `v25`, Warm-Started from `v24/latest.pt` `u250_ema`)

| Parameter / Component | `v24` (Audited) | Proposed `v25` (`11.5h` / `690.0` min T4 Round) |
|---|---|---|
| **Warm-Start Init / Frozen BC** | `v23/latest.pt`, `lr: 1e-4 → 3e-5` | **`v24/latest.pt` (`u250_ema`, NOT `best_det.pt` `u200`)**; calmer **`lr: 8e-5 → 2.5e-5`** (`290` upd) |
| **Symmetry (`det → mir` gap)** | `mirror_kl_coef: 0.12`, `peak_weight: 0.15` | **`mirror_kl_coef: 0.20`**, **`peak_weight: 0.30`**, + paired (`orig + mir`) drill evaluation |
| **Drill Tile & Retention** | `bc_aux_tile_weight: 0.10`, `coef: .012→.005`, `eq_w: 4.5`, `ab_mult: 2.0` | **`bc_aux_drill_tile_weight: 0.50`** (`0.10` base), **`coef_end: 0.008`**, **`eq_w: 5.5`**, **`ab_mult: 3.0`**, + `is_eq_lut` fix |
| **Rollout-vs-Eval & Opponent Mix** | `EL=0.60, S=0.06, D0=0.05, D1=0.03, SF=0.25`, `1.5×` focus on `0%` decks, `ent_tile: 0.0005` | **`EL=0.52, SF=0.25, S=0.10, D0=0.07, D1=0.05, R=0.01`**, `pfsp_floor: 0.35` (ZPD: drop `1.5×` focus on `0%`-WR decks until `>10%`), `everlight_sample_prob: 0.65`, **`ent_tile_weight: 0.0002`**, **`entropy_coef_end: 0.0015`** |
| **`DET_EVAL` Gate Selection** | `24g` EL (`s20k` variance picked `u200`) | **`det_eval_everlight_episodes: 48`** (`24` Meta + `24` Mirror under `mirror_average: true`) |

---

## 6. Decision: Continue Training vs. Start Fresh & Ordered Next Steps

| Option | Verdict | Rationale |
|---|---|---|
| **A. Plain `--resume` from `v24/latest.pt` (`u250`)** | **Reject** | Resumes decayed LR (`3.33e-5`), `mir_tv_tl=0.1811` (`-20.8 pp` `det` lag), `bc_aux_tile_weight=0.10` (`0/182` anti-EQ Cannons), and `0.60` `EL` focus-PFSP sink. |
| **B. Fresh `2.49M` T4 run from scratch** | **Reject for T4** | Throws away `v24_u250_ema`'s `50.0%` EL Meta (`mir`), `50.0%` EL Mirror (`mir`), `24/29` drills, and `62.5%–70.8%` H2H dominance over `v20–v23`. |
| **C. Warm-start `v25` on T4 (`11.5h`) from `v24/latest.pt` (`u250_ema`)** | **Recommended for T4 (`v25`)** | Locks in `v24_u250_ema`'s `50.0%` Meta/Mirror (`mir`) ceiling while closing the `20.8 pp` mirror gap, boosting drill tile loss (`0.50`) for anti-EQ Cannons/`EQ`, restoring `S`/`D0` Gauntlet (`Elo >= 1800+`), and using `48g` `DET_EVAL` gating. |
| **D. Patch `is_eq_lut` & re-push fresh `v3.1` `6.21M` `Z_2 + Neural ExIt` on TPU `v5e-8`** | **Recommended PRIMARY** | `Z_2` equivariance natively eliminates the `20.8 pp` mirror asymmetry while `6.21M` + `seq_len=64` + `neural_lookahead` `ExIt` overcomes the `2.49M` T4 capacity wall. |

### Ordered Next Steps
1. **Patch `is_eq_lut` & Re-Push TPU `v3.1` (Immediate):** Prepend `False` to `is_eq_lut` in [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L384-L388), [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L1482-L1485), and [bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L1257-L1261) (plus write `is_eq_play` in `extract_bc_aux_chunks`); cancel the stale Dec 25 `QUEUED` TPU job and re-push `izyghk/royaleengine-tpu-v3-1-exit`.
2. **Implement `v25` T4 Fixes & `u250_ema` Warm-Start:** Add `bc_aux_drill_tile_weight`, paired drill symmetry, `48g` `DET_EVAL` (Meta + Mirror), and `v25` config tuning (`mirror_kl_coef: 0.20`, `EL=0.52`, `S=0.10`, ZPD PFSP, `lr: 8e-5 → 2.5e-5`) in [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py), [phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml), and [train_royaleengine.py](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_kernel/train_royaleengine.py) (`v24/latest.pt` `u250_ema`).
3. **Run Unit Tests & Launch Parallel Runs:** Run `pytest` on reward/PPO, eval/micro-tests, and TPU ExIt smoke tests, then launch TPU `v3.1` (`PRIMARY`) and T4 `v25` (`11.5h`) in parallel.
