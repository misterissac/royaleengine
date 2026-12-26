# Kaggle T4 Run Audit Report — `phase2b_hog26_2p4m_v23` (`u1 → u253`, 2.48M Steps) & TPU `v3.1` Error Audit

**Run ID / Kernel:** `izyghk/notebookf4964cd2cc` (`phase2b_hog26_2p4m_v23`, commit `8476745`) · `KernelWorkerStatus.COMPLETE`  
**Parallel TPU Kernel:** `izyghk/royaleengine-tpu-v3-1-exit` (`phase3_tpu_v31_exit_v2`) · `KernelWorkerStatus.ERROR` (`103.2s`)  
**Audit Date:** 2026-12-26  
**Artifacts Verified Locally:** [runs/phase2b_hog26_2p4m_v23/](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v23/) (`17` verified files including extracted `latest.pt`, `kaggle_phase2b_hog26_2p4m_v23.yaml`, and `kaggle_u1_u253.log`)

> **Verified Artifacts (`runs/phase2b_hog26_2p4m_v23/`):**
> - **Checkpoints (`raw` / `ema` / `anc` sha256 prefixes):**
>   - `best_det.pt` (`b321b8da6ea9d9df`, `116.48 MB`), `best_el.pt` (`13dbd56385163b37`, `116.47 MB`), and `top_det_u253.pt` (`dc23e4ea4415c5be`, `116.49 MB`): `u253`, `2,478,582` steps (`raw=ema=759c6ef4a67628a3`, `anc=663d510def513504`, `12` snapshots, `ada_mult=0.5`).
>   - `latest.pt` (`aa729cb9169aac6b`, `116.45 MB`, extracted from `checkpoint_step_002478582.tar.gz` `bb053f1bdd310dbd`): `u253`, `2,478,582` steps (`raw=1ba26e546cee8b65`, `ema=759c6ef4a67628a3` identical to `best_det`/`best_el`/`top_det_u253`, `anc=663d510def513504`, `12` snapshots `sid=4..13` with `489/1,021 = 47.89%` cumulative WR, `2,529,475` params, `encoder_version=v3.0`, `ada_mult=0.5`).
>   - `ckpt_u100.pt` (`2bb03b7b27cdd6c3`, `106.67 MB`): `u100`, `977,086` steps (`raw=ema=b5ac7086bccf610b`, `anc=f813f38a141f7782`, `10` snapshots, `ada_mult=2.0`); `top_det_u100.pt` (`b17b0d4fc8cfaace`, `106.67 MB`, `anc=ebac175cab58aa15` pre-refresh).
>   - `top_det_u175.pt` (`7f795e3db48f130e`, `116.45 MB`): `u175`, `1,711,034` steps (`raw=ema=0ea5215f5802b6d0`, `anc=c6eec834046dafc4`, `12` snapshots, `ada_mult=0.5`).
>   - `ckpt_u200.pt` (`f07bdeb1b3691b74`, `116.48 MB`): `u200`, `1,956,192` steps (`raw=ema=23d64b0cdcc04853`, `anc=89789490bd8c8424`, `12` snapshots, `ada_mult=0.5`).
> - **Buffers, Logs & Config:**
>   - `bc_aux_chunks_v23.pt` (`b3dcceac539fbae0`, `82.70 MB`): `80` chunks (`35` `micro_drill`, `24` `el_relabel`, `21` `static_non_drill`), `1,622` valid frames, `286` play frames, `24` `ab` frames, **`bad_mask=0`**.
>   - `sil_chunks.pt` (`0c4637abedaf259e`, `132.52 MB`): `80` `everlight` (`2,479` valid, `259` play, `36` `ab`) + `48` `mirror` (`1,468` valid, `154` play, `29` `ab`), **`bad_mask=0`**.
>   - `metrics.jsonl` (`6c2c179b3d4f86fe`, `0.39 MB`, `253` rows `u1..u253`, exact byte parity with Kaggle output).
>   - `kaggle_phase2b_hog26_2p4m_v23.yaml` (`44bc044eadaa654e`, `0.01 MB`) & `kaggle_u1_u253.log` (`2c9a89a7fb6cac4e`, `1.42 MB`).
> - **Parallel TPU Status (`izyghk/royaleengine-tpu-v3-1-exit`, `0` HF files):** Exited queue, initialized `PyTorch-XLA 2.8.0` on TPU `v5e-8` and pre-started the Everlight batch server cleanly, then crashed at `103.2s` in [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1301) (`vb.step()`) with `java.lang.IllegalStateException: environment 15 is done and autoreset is off`.

---

## Executive Summary

`phase2b_hog26_2p4m_v23` deployed the `v23` P0/P1 fix bundle (factorized `bc_aux` legality validation, `25%` drill quota floor, `w10_cln` `n >= 20` / `unc <= 0.005` gate, `anchor_refresh_pin_slot: false`, `frozen_bc = init_checkpoint`, symmetric adaptive KL `target=0.28 ± 0.04` capped at `2.0`, periodic `d1` Everlight-loss relabeling, and `hand_pending` `1 → 0` wakeup) warm-started from `v22/latest.pt` (`u216_ema`) under an `11.5h` (`690.0` min) wall-clock limit, completing **`2,478,582` steps (`u253`)** at **`59.66 sps`** overall (`74.92 sps` pure update).

**`v23` cleanly eliminated every single `v22` P0 instability (`0` `bc_aux` explosions, `0` `bad_mask` frames, clean `w10` gating, smooth anchor tracking) and set all-time lineage highs in deterministic Gauntlet Elo (`1746.7`), deterministic H2H (`58.3%–66.7%` vs all prior runs), and apples-to-apples `Everlight v15 Meta (det, hp_off)` (`41.7%`, `10-14-0, cd=-0.542`) — yet STILL missed the Exit Gates (`>= 1800+` Elo, `>= 50%` EL Meta, `>= 55%` EL Mirror, `>= 26/28` Micro-Tests) due to five compounding RL and execution bottlenecks:**

1. **`hand_pending` `1 → 0` Wakeup Backfired (`-16.7 pp` to `-20.8 pp` in EL Meta):** Waking the policy at `+1050ms` (`hand_pending 1 → 0`) tripled sub-step chaining (`chain_pct: 8.55% → 27.0%`, `39,838 / 147,560`) and caused impulsive `<4.5`-elixir cycle plays on **`53.6%–57.3%` of wakeups** (`+4.2` extra cards/game). Controlled A/B ablation proves disabling `hand_pending` wakeup (`hp_off`) immediately restores `v23_u253_ema (det)` EL Meta from **`25.0% → 41.7%`** (`+16.7 pp`, `cd: -0.875 → -0.542`) and restores `v22_u216_ema (det)` from **`16.7% → 37.5%`** Meta (`33.3% → 50.0%` Mirror).
2. **Complete Deterministic `Earthquake` Paralysis (`EQ = 0` in 24/24 EL Meta games & 8/8 Traced Losses):** `v23_u253_ema (det)` cast **`0` Earthquakes** across the entire 24-game `Everlight v15` Meta suite (`hp_on`; `1` in `hp_off`), `0` across all 8 traced Meta/Mirror losses (missing a `300`-HP princess finish for 18s in `egolem_battle_healer` and leaving King at `324` HP in `giant_skeleton_clone`), and `0–1` across 144 H2H games. Two forces locked this in:
   - `collect_onpolicy_el_loss_d1_aux_chunks` ([bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L1918-L1925)) drops all `WAIT` frames (`valid=False`) and uses a `1.5s` (`horizon_ticks=30`) `SearchTeacher(d=1)` lookahead that emitted only **`1` Earthquake out of `176` plays (`0.57%`)** in `bc_aux_el_relabel`, displacing `static_non_drill` (`32 → 21` chunks, where `Earthquake` was `14/76 = 18.4%`).
   - Online `SIL` (`35%` of `bc_aux`) reinforced the policy's own passive `EQ` aversion (`sil_everlight` `tile_nll: 2.296 → 1.082`, only `13/259 = 5.0%` `EQ`), keeping `EQ` slot logits around `-0.78` (`Live300`) and `-1.68` (`eq_spell_finish_low_tower`).
3. **Micro-Drill Gradient Starvation (`type_nll: 3.662 → 4.245`):** Because `bc_aux` ran on only `1 / (2 × 3 × 4) = 4.17%` of optimizer steps (`bc_aux_interval=2, all_epochs=false, mb_idx=0`) with `coef=0.005→0.002` and `type_w=0.08`, and `~2` drill play frames were diluted inside `~28` `el_relabel`/`SIL`/static play frames per batch, drill `type_nll` **worsened** (`3.662 → 4.245`) and `68.97%` of drill plays stayed `< 0.2` slot prob. `v23_u253_ema` gained `evo_cannon_barrage_defense` (`22/28`) but still failed the exact 6 spell/Cannon/ability drills (`barb_barrel` `P_W=1.000`, `mm_retarget` `P_W=1.000, AB0=0.000`, `anti_eq` `MightyMiner 0.841 > Cannon 0.029`).
4. **Late-Run Self-Opponent Overfitting & Policy Freezing (`u100 → u253`):** `Gauntlet` Elo surged (`1496.3` at `u100` → `1746.7` at `u253`), yet `wr100_everlight` remained flat (`0.1728` mean, below `v22`'s `0.1831`), `ada_mult` dropped to `0.50` (`u169–253`), `h_type` narrowed (`0.135 → 0.090`), `mir` (`1580.9`) and `sto` (`1496.3`) degraded well below `det` (`1746.7`), and `v23_u100_ema` beat `v23_u253_ema` `14-10` (`58.3%`) H2H and `45.8%` vs `25.0%` in EL Meta (`hp_on`).
5. **Parallel TPU `v3.1` `autoreset=False` Crash (`103.2s`):** `phase3_tpu_v31_exit_v2` never executed Round 1 because `tpu_exit_trainer.py` set `vb.set_autoreset(False)` on a 16-env wave while still calling `vb.step()` once env 15 finished.

### Exit-Gate Scorecard (`v16 → v23`)

| Metric | `v16` (`u267`) | `v18` (`u350`) | `v19` (`u280`) | `v20` (`u200`) | `v21` (`u225`) | `v22` (`u216_ema`, `hp_off` / `hp_on`) | `v23` (`u253_ema`, `hp_on` / `hp_off`) | Target |
|---|---:|---:|---:|---:|---:|---|---|---|
| Throughput (`sps`) | `28.51` | `~65` | `64.61` | `63.94` | `68.55` | `63.51` (`2.06M`) | `59.66` (`74.92` pure upd, `2.48M`) | `>= 65` |
| Random / Search (`24g det`) | `100% / 58.3%` | `95.8% / 75.0%` | `95.8% / 79.2%` | `100% / 83.3%` | `100% / 79.2%` | `100% / 79.2%` (`87.5% mir`) | **`100% / 91.7%`** (`det`) | `100% / >= 85%` |
| `D0` / `D1` (`det`) | `91.7% / 75.0%` | `91.7% / 91.7%` | `91.7% / 100%` | `91.7% / 100%` | `91.7% / 100%` | `91.7% / 100%` (`95.8%` orig) | **`95.8% / 100%`** (`det`) | `>= 95% / 100%` |
| Gauntlet `Elo` (`det` / `mir`) | — | — | `1804 mir` | `1872.4 mir` | `1606.6 / 1662.6` | `1606.6 / 1634.9` *(curr)* | **`1746.7`** `/ 1580.9` | **`>= 1800+`** |
| `Everlight v15` Meta (`24g det`) | `25.0%` | `20.8%` | `29.2%` | `33.3%` | `29.2%` | `37.5%` / `16.7%` | `25.0%` / **`41.7%`** (`45.8%` `u100`) | **`>= 50%`** |
| `Everlight v15` Hog Mirror (`24g det`) | `20.8%` | `—` | `37.5%` | `20.8%` | `41.7%` | **`50.0%`** / `33.3%` | `29.2%` / `33.3%` (`50.0%` `u200 hp_off`) | **`>= 55%`** |
| `28` Micro-Tests (`det/sto/mir`) | `25` *(orig)* | `24` *(orig)* | `24–25` *(orig)* | `24` *(orig)* | `22/22/23` *(orig)* | `21 / 20 / 21` *(upgraded)* | `22 / 21 / 21` *(upgraded)* | **`>= 26/28`** |
| Clean `@10` Wait (`DET_EVAL w10_cln`) | `—` | `0.000` | `0.000` | `0.000` | `0.600–0.944` | `3/4 = 0.750` | **`0/1 = 0.000`** (`unc=0.0000`) | **`<= 0.02`** |

*(Note: `v22` had `1703.3` mir Elo in the pre-`8476745` audit; re-run under `8476745` with `hp_on` gives `1606.6 det / 1634.9 mir` Gauntlet and `16.7%` EL Meta, while `hp_off` reproduces `v22`'s exact `37.5%` Meta and `50.0%` Mirror baselines.)*

---

## 1. Operational Timeline, Seed Hydration & TPU `v3.1` Crash Forensics

### 1.1 `phase2b_hog26_2p4m_v23` Timeline (`u1 → u253`)

- **Run Duration & Timing Breakdown:** `253` PPO updates · `2,478,582` env steps · `41,541.85 s` (`11.54 h`) metrics clock · `42,789.1 s` (`11.89 h`) total kernel wall clock (`59.66 sps` overall).
  - Pure non-milestone update speed averaged **`74.92 sps`** (`148.97 s` per `u` across non-milestone updates), vs `135.05 s` on `u25`-modulo eval updates and **`985.84 s` (`~16.4 min`)** across the post-milestone intervals (`u50/100/150/200/250`) that run `DET_EVAL` + `el_relabel` (`60–78 s`) + checkpoint tar/HF sync. `max_wall_minutes: 690.0` (`11.5h`) triggered cleanly after `u253` `DET_EVAL` (`42,770.7 s`), syncing `latest.pt` at `42,789.1 s`.
- **Warm-Start & Seed Hydration:** Initialized weights (`init_use_ema: true`), `anchor_model`, AND `frozen_bc_checkpoint` (`0.004 → 0.001`) all from `v22/latest.pt` (`u216_ema`), seeded `6` historical snapshots (`v19/latest`, `v20/ckpt_u200`, `v21/best_det`, `v22/best_det`, `v22/best_el`, `v22/latest`), and reset cosine LR (`1e-4 → 3e-5` over `290` updates).
- **Startup & Periodic Data Buffers (`bc_aux_chunks_v23.pt`, `sil_chunks.pt`):**
  - Startup built `67` initial chunks (`262.3s`: `128` plays, `35.2%` spells, `9` abilities), then `u0` `el_relabel` (`345.7s`) merged `24` relabeled chunks up to `bc_aux_max_chunks=80`.
  - Final `bc_aux_chunks_v23.pt` (`80` chunks, **`bad_mask=0`**):
    - `bc_aux_drills`: `35` chunks, `768` valid, `34` play (`Cannon=9, EQ=8, BarbLog=7, Sk=4, FC=2, ES=2, Hog=1, MM=1`), `10` `ab` (all `34` plays & `10` `ab` occur at `t >= 8` after `burn_in=8`).
    - `bc_aux_el_relabel`: `24` chunks (`u250` refresh), `182` valid, `176` play (`Hog=54, MM=37, Sk=36, ES=21, BarbLog=11, Cannon=11, FC=5, EQ=1`), `6` `ab`.
    - `bc_aux_static_non_drill` (`d0/d1`): `21` chunks (compressed down from `32` by `80 - 35 - 24 = 21`), `672` valid, `76` play (`BarbLog=15, ES=14, EQ=14, Sk=12, Cannon=8, Hog=6, MM=5, FC=2`), `8` `ab`.
  - `sil_chunks.pt` (`132.52 MB`, **`bad_mask=0`**):
    - `sil_everlight` (`80` chunks): `2,479` valid, `259` play (`ES=50, BarbLog=45, Sk=43, FC=32, Hog=29, Cannon=24, MM=23, EQ=13 [5.0%]`), `36` `ab`; AWR `p25=1.291, med=1.612, mean=1.608, p75=2.000`, `cap2%=29.73%`.
    - `sil_mirror` (`48` chunks): `1,468` valid, `154` play (`BarbLog=42, Sk=26, ES=24, MM=21, FC=15, Hog=10, EQ=8 [5.2%], Cannon=8`), `29` `ab`; AWR `p25=1.051, med=1.142, mean=1.227, p75=1.273`, `cap2%=4.55%`.

### 1.2 Parallel TPU `v5e-8` Kernel (`izyghk/royaleengine-tpu-v3-1-exit`) Error Forensics

- **What Worked:** TPU environment boot, Java 21 install, editable `crforge_python` + `--no-deps` install, `PyTorch-XLA 2.8.0` (`xr.device_type=TPU`), and pre-JVM `FirstLightBatchedPolicyOpponent` startup (`84.6s`, `v15-general-il100-kl5e-2-v80.pt`) all succeeded cleanly.
- **Exact Crash (`103.2s`):** Inside `_collect_and_relabel_episodes` ([tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1301)), `vb.step()` threw `java.lang.IllegalStateException: environment 15 is done and autoreset is off: reset it before stepping` because [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1667) calls `vb.set_autoreset(False)` on a `batch_envs=16` wave — once env 15 finishes early, calling `vb.step()` while waiting for remaining active envs throws.
- **Required Two-Part Fix:** (1) Switch `vb.set_autoreset(True)` at `:1667` (and `scratch_vb.set_autoreset(True)` at `:1697`, matching `ppo_learner.py` and `gauntlet.py`), AND (2) capture `ep_fault[ei]` and `ep_winner[ei]` inside `if bool(vb.dones[ei]):` (`:1350-1370`) before autoreset overwrites state on subsequent steps, instead of reading `vb.infos[i, fault_idx]` / `winner_idx` after the wave loop (`:1385-1388`).

---

## 2. Quantitative Benchmark Scorecard

### 2.1 Key Config & Mechanism Diff (`v22 → v23`)

| Lever | `v22` | `v23` ([kaggle_phase2b_hog26_2p4m_v23.yaml](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v23/kaggle_phase2b_hog26_2p4m_v23.yaml)) | Observed Impact in `v23` |
|---|---|---|---|
| `init_checkpoint` / `frozen_bc` | `v21/best_det` / `v20/ckpt_u200` | **Both `v22/latest.pt` (`u216_ema`)** | Eliminated `v20_u200` slot-head tug-of-war |
| `anchor_refresh_pin_slot` / `ema` | `true` / `0.90` | **`false` / `0.80`** | Smooth anchor tracking; `0` slot shocks |
| `adaptive_bc_kl` control | `target=0.20, 1.5× deadband, max=4.0` | **`target=0.28 ± 0.04, max=2.0`** | **No `4.0` lock-in**, but floored at `0.50` (`u169–253`) |
| `bc_aux` legality & drill floor | Unchecked `AB0` (`18` `1e7` spikes), no floor | **Legality-masked** + **`drill_min_frac: 0.25`** | **`0` explosions, `0` `bad_mask`**, but starved (`4.17%` steps) |
| `bc_aux_el_win` / `el_relabel` | `el_win=16` (`tile_nll=9.01`), `relabel=0` | **`el_win=0`**, **`el_relabel_interval=50` (`24` ch, `h=30`)** | Compressed static `d0/d1` (`32→21`), **only `1` EQ / `176` plays** |
| `det_eval_wait10` gate | `w10_cln <= 0.02` (no min `n`) | **`min_clean_samples=20` or `unc <= 0.005`** | **Fixed:** `u253` saved cleanly (`0/1`) |
| `hand_pending` `1 → 0` wakeup | Not present | **Active in train & eval (`max_fast_chain=3`)** | **Backfired:** `chain 8.55%→27.0%`, `-16.7 pp` EL Meta |
| `max_wall_minutes` / `total_updates` | `540.0 min` / `230` | **`690.0 min` / `290`** | Clean `11.54h` metrics / `11.89h` wall stop at `u253` |

### 2.2 Run-Wide & 11-Stage Telemetry (`metrics.jsonl`)

**Run-Wide Totals (`253` updates, `2,478,582` env steps, `41,541.85 s` metrics clock, `59.66 sps`):**
- **Episodes:** `6,396` (`2,777 W / 3,619 L / 0 D / 0 T / 0 F` = **`43.42%`** training WR under `48%` `Everlight` + `28%` `self_snapshot`).
- **`wr100_everlight`:** mean **`0.1728`** (`-1.03 pp` vs `v22`'s `0.1831`), max `0.2700` (`u216`).
- **`wr100_self_snapshot`:** mean `0.5524`, max `0.6667` (`u7`; `snapshot_pool` `489/1,021 = 47.89%`).
- **Chaining:** `39,838 / 147,560` (**`27.00%`**, up `3.16×` from `7.73%` in `v21` and `8.55%` in `v22`).
- **Losses (`u11–253`):** `policy_loss` mean `-0.01512`, median `-0.01481`, min `-0.02732`, max `-0.00695`, `0 / 243` positive (`pg_type` `18 / 243 > 0`); `value_loss` `0.00479–0.02004`; `v_obs_loss` `0.02978–0.08851`; `p_win_brier` `0.02834–0.21523`; `frozen_bc_kl` `0.01486–0.58809` (mean `0.3703`); `mir_kl` `0.02651–0.05133` (mean `0.0354`).
- **`bc_aux_loss` (`122` active updates):** **`0` spikes** (`min = 1.6984`, `median = 2.5163`, `mean = 2.5506`, `max = 3.9759`).

| Stage | `dSteps` | `dt (s)` | `sps` | `ep (WR)` | `WR100` | Train WR `R/S/T0/D1/EL/SF` | `pg (type/slot/tile)` | `pPl / ch%` | `H (t/sm/tl)` | `bcKL (coef, mult)` | `frz / mir` | `aux (sp/n)` | `EV` | `kl_app` | `lr` |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `u1–10` | `97.7k` | `1298.4` | `75.28` | `231 (49.8%)` | `0.504` | `0.80/0.78/0.82/0.89/0.17/0.57` | `0.00000 (warmup)` | `0.144 / 26.7%` | `0.120/0.870/2.29` | `0.000 (.0119, 1.00)` | `0.000 / 0.037` | `0.00 (0/0)` | `0.917` | `.00000` | `9.98e-5` |
| `u11–25` | `146.9k` | `1878.5` | `78.22` | `374 (46.5%)` | `0.475` | `1.00/0.70/0.90/0.92/0.19/0.59` | `-0.01892 (-.0005/-.0112/-.0179)` | `0.147 / 26.4%` | `0.134/0.892/2.23` | `0.125 (.0068, 0.56)` | `0.125 / 0.041` | `2.52 (0/8)` | `0.919` | `.00161` | `9.88e-5` |
| `u26–50` | `244.3k` | `3964.4` | `61.62` | `644 (42.7%)` | `0.422` | `0.94/0.72/0.88/0.95/0.19/0.48` | `-0.02106 (-.0005/-.0108/-.0163)` | `0.144 / 27.1%` | `0.135/0.918/2.44` | `0.235 (.0054, 0.50)` | `0.235 / 0.036` | `2.40 (0/12)` | `0.909` | `.00102` | `9.52e-5` |
| `u51–75` | `243.9k` | `4513.7` | `54.03` | `633 (42.6%)` | `0.426` | `0.96/0.66/0.87/0.97/0.18/0.54` | `-0.01770 (-.0006/-.0090/-.0135)` | `0.151 / 27.7%` | `0.121/0.903/2.31` | `0.209 (.0050, 0.50)` | `0.274 / 0.037` | `2.47 (0/13)` | `0.909` | `.00094` | `8.93e-5` |
| `u76–100` | `244.3k` | `4115.8` | `59.34` | `646 (45.2%)` | `0.454` | `0.96/0.72/0.88/0.97/0.18/0.56` | `-0.01787 (-.0005/-.0090/-.0139)` | `0.147 / 27.6%` | `0.120/0.909/2.30` | `0.315 (.0100, 1.14)` | `0.370 / 0.038` | `2.47 (0/12)` | `0.930` | `.00079` | `8.16e-5` |
| `u101–125` | `244.8k` | `4113.3` | `59.51` | `639 (46.8%)` | `0.470` | `0.97/0.72/0.88/0.96/0.16/0.61` | `-0.01643 (-.0006/-.0080/-.0130)` | `0.142 / 25.9%` | `0.119/0.901/2.42` | `0.263 (.0085, 0.95)` | `0.401 / 0.037` | `2.33 (0/13)` | `0.927` | `.00059` | `7.27e-5` |
| `u126–150` | `244.6k` | `3859.7` | `63.38` | `652 (40.6%)` | `0.407` | `0.98/0.68/0.83/0.96/0.17/0.57` | `-0.01486 (-.0004/-.0069/-.0128)` | `0.142 / 25.8%` | `0.109/0.912/2.71` | `0.298 (.0102, 1.36)` | `0.426 / 0.034` | `2.53 (0/12)` | `0.924` | `.00071` | `6.33e-5` |
| `u151–175` | `244.5k` | `3972.2` | `61.56` | `631 (37.6%)` | `0.376` | `0.98/0.63/0.83/0.97/0.13/0.54` | `-0.01212 (-.0004/-.0057/-.0100)` | `0.146 / 26.8%` | `0.108/0.895/2.69` | `0.229 (.0070, 0.93)` | `0.424 / 0.033` | `2.63 (0/13)` | `0.928` | `.00045` | `5.40e-5` |
| `u176–200` | `245.2k` | `3866.3` | `63.41` | `624 (43.9%)` | `0.427` | `0.98/0.62/0.87/0.97/0.15/0.52` | `-0.01231 (-.0004/-.0058/-.0102)` | `0.142 / 27.1%` | `0.093/0.920/2.59` | `0.255 (.0031, 0.50)` | `0.433 / 0.035` | `2.66 (0/12)` | `0.924` | `.00044` | `4.55e-5` |
| `u201–225` | `246.1k` | `4148.9` | `59.31` | `622 (42.4%)` | `0.424` | `0.99/0.69/0.91/0.98/0.20/0.54` | `-0.01120 (-.0003/-.0052/-.0095)` | `0.142 / 27.7%` | `0.090/0.932/2.56` | `0.204 (.0027, 0.50)` | `0.453 / 0.035` | `2.72 (0/13)` | `0.919` | `.00041` | `3.84e-5` |
| `u226–253` | `276.3k` | `5810.6` | `47.56` | `700 (44.6%)` | `0.451` | `0.99/0.72/0.89/0.98/0.19/0.58` | `-0.01079 (-.0003/-.0051/-.0090)` | `0.140 / 27.7%` | `0.092/0.939/2.56` | `0.213 (.0023, 0.50)` | `0.453 / 0.031` | `2.75 (0/14)` | `0.914` | `.00029` | `3.28e-5` |

### 2.3 Kaggle `DET_EVAL` Trajectory (`s20k`) & Local Parity Check

| Update | Wall (`s`) | `detS` | `T` | `D1` | `EL` | `rawEL` | `T0.5` | `mic` | `w10` (`cln` / `unc`) | `comp` | Milestone / Anchor Event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `u25` | `4,307.3` | `0.88` | `0.83` | `1.00` | `0.21` | **`0.42`** | **`0.38`** | `0.68` | `0.857 (24/28)` (`8/12=.667` / `.0003`) | `0.617` | `best_det_min_update=50`; `8/12 < min_clean_samples=20` |
| `u50` | `8,239.3` | `0.71` | `0.83` | `1.00` | `0.12` | `0.25` | `0.12` | `0.75` | `0.857 (12/14)` (`1/3=.333` / `.0000`) | `0.682` | `best_det`, `best_el`, `[ANCHOR_REFRESH] detMean=0.77` |
| `u75` | `12,885.8` | **`0.92`** | `0.92` | `0.92` | `0.08` | `0.29` | `0.29` | `0.75` | `0.941 (16/17)` (`0/1=.000` / `.0000`) | `0.700` | `bestComp=0.700`; post-`u50` `EL` dip (`detEL=0.08`) |
| `u100` | `16,893.4` | `0.79` | `0.92` | `1.00` | `0.29` | **`0.42`** | `0.25` | `0.79` | `0.875 (7/8)` (`0/1=.000` / `.0000`) | `0.762` | `best_det`/`best_el=0.29`, `[ANCHOR_REFRESH] detMean=0.85` |
| `u125` | `20,944.8` | `0.88` | `0.88` | `1.00` | `0.29` | `0.17` | `0.21` | `0.75` | `1.000 (7/7)` (`0/0` / `.0000`) | `0.762` | Tied `bestComp` |
| `u150` | `24,832.8` | `0.75` | `0.92` | `1.00` | `0.25` | `0.17` | `0.21` | `0.79` | `1.000 (2/2)` (`0/0` / `.0000`) | `0.744` | `[ANCHOR_REFRESH] detMean=0.83` (`ada=2.0`) |
| `u175` | `28,783.5` | `0.67` | `0.96` | `1.00` | `0.33` | `0.17` | `0.25` | **`0.82`** | `1.000 (3/3)` (`0/0` / `.0000`) | `0.768` | New `best_det`/`best_el=0.33`, saved `top_det_u175` |
| `u200` | `32,619.9` | `0.75` | `0.83` | `0.92` | `0.29` | `0.12` | `0.29` | **`0.82`** | `0.000 (0/0)` (`0/0` / `.0000`) | `0.733` | `[ANCHOR_REFRESH] detMean=0.79` |
| `u225` | `36,914.2` | `0.88` | **`1.00`** | `0.92` | `0.17` | `0.25` | `0.25` | `0.79` | `0.000 (0/0)` (`0/0` / `.0000`) | `0.737` | `detT=1.00` peak |
| `u250` | `41,353.8` | `0.88` | `0.83` | `0.83` | `0.33` | `0.25` | `0.12` | `0.75` | `0.000 (0/0)` (`0/0` / `.0000`) | `0.733` | `[ANCHOR_REFRESH] detMean=0.85` |
| **`u253`** | `42,770.7` | **`0.92`** | `0.88` | `0.92` | **`0.38`** | `0.25` | **`0.38`** | `0.75` | `0.800 (4/5)` (`0/1=.000` / `.0000`) | **`0.775`** | **`best_det`**, **`best_el=0.38`**, `top_det_u253` |

- **Local `s20k` Parity (`v23_u253_ema`, `eval_micro_tests=False`):** `detS=0.875, detT=0.875, detD1=0.917, detEL=0.375, detEL_T0.5=0.250, w10_cln=0/1, unc=0.0000, comp=0.760` — matching Kaggle `u253`.

### 2.4 Local Multi-Deck Gauntlet (`seed_base=10_000`, `24g` R/S/D0 + `12g` D1)

| Checkpoint (Mode) | `R` (cd) | `S` (cd) | `D0` (cd) | `D1` (cd) | Gauntlet Elo | `w10_cln` / `w10` | `e90` `(n, dur, cd)` | `pw` `(R/S/D0)` | `brier` `(R/S/D0)` |
|---|---|---|---|---|---:|---|---|---|---|
| `v22_u216_ema` (`det`) | `100.0% (+2.62)` | `79.2% (+1.17)` | `91.7% (+1.54)` | `100.0% (+2.00)` | `1606.6` | `0/0` / `0/0` | `(81, 169.5s, +1.765)` | `.677/.566/.579` | `.1856/.2297/.2139` |
| `v22_u216_ema` (`mir`) | `100.0% (+2.88)` | `75.0% (+1.21)` | **`100.0% (+1.79)`** | `100.0% (+2.50)` | `1634.9` | `0/0` / `0/0` | `(77, 167.2s, +1.961)` | `.686/.570/.628` | `.1778/.2044/.2126` |
| `v23_u100_ema` (`det`) | `100.0% (+2.83)` | `66.7% (+0.83)` | `87.5% (+1.46)` | `91.7% (+2.00)` | `1496.3` | `0/0` / `2/2` | `(77, 169.7s, +1.636)` | `.715/.543/.646` | `.1613/.2525/.1944` |
| `v23_u175_ema` (`det`) | `100.0% (+2.75)` | `79.2% (+1.17)` | `79.2% (+0.79)` | `100.0% (+2.00)` | `1535.7` | `0/0` / `0/0` | `(80, 172.9s, +1.562)` | `.705/.535/.559` | `.1604/.1925/.1692` |
| `v23_u175_ema` (`mir`) | `100.0% (+2.42)` | `70.8% (+0.83)` | `83.3% (+1.29)` | `100.0% (+1.92)` | `1515.4` | `0/0` / `0/0` | `(79, 174.4s, +1.481)` | `.696/.472/.573` | `.1636/.2278/.1913` |
| `v23_u200_ema` (`det`) | `100.0% (+2.58)` | `91.7% (+1.46)` | `87.5% (+1.08)` | `100.0% (+2.08)` | `1666.7` | `0/0` / `0/0` | `(81, 175.3s, +1.778)` | `.708/.576/.574` | `.1563/.2137/.2138` |
| `v23_u253_raw` (`det`) | `100.0% (+2.71)` | `79.2% (+1.29)` | `91.7% (+1.29)` | `100.0% (+1.92)` | `1606.6` | `0/0` / `1/1` | `(76, 178.6s, +1.684)` | `.722/.567/.594` | `.1431/.1905/.2032` |
| **`v23_u253_ema` (`det`)** | **`100.0% (+2.79)`** | **`91.7% (+1.50)`** | **`95.8% (+1.79)`** | **`100.0% (+1.75)`** | **`1746.7`** | `0/0` / `0/0` | `(77, 173.2s, +1.909)` | `.721/.613/.612` | `.1502/.2008/.2076` |
| `v23_u253_ema` (`sto`) | `100.0% (+2.96)` | `62.5% (+0.67)` | `87.5% (+1.21)` | `100.0% (+2.25)` | `1496.3` | `0/0` / `0/0` | `(75, 178.6s, +1.560)` | `.692/.499/.556` | `.1682/.2054/.2367` |
| `v23_u253_ema` (`mir`) | `100.0% (+2.54)` | `75.0% (+1.12)` | `91.7% (+1.38)` | `100.0% (+2.17)` | `1580.9` | `0/0` / `0/0` | `(80, 171.1s, +1.700)` | `.724/.551/.599` | `.1465/.1886/.1949` |

### 2.5 `Everlight v15` Meta & Hog Mirror Benchmarks (`24g`, `seed_base=19_000`) & `hand_pending` Wakeup Ablation

#### A. `Everlight v15` Meta (`24` Archetype Decks)

| Checkpoint (Mode / `hp_wake`) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` (`self/opp`) | `ab/g` (`self/opp`) | `EQ / Log` | `w10` (`cln`) | `wake` (`play/trig`) | Opening (`t / elix`) | `pw (brier)` |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| `v22_u216_ema` (`det / hp_on`) | `16.7% (4-20-0)` | `-1.042` | `183.3s` | `35.6/24.2` | `1.00/0.33` | `0 / 10` | `2/2 (0/0)` | `186 / 286` | `142.1t/8.53e` | `.329 (.1715)` |
| **`v22_u216_ema` (`det / hp_off`)** | **`37.5% (9-15-0)`** | `-0.500` | `176.5s` | `33.4/22.2` | `0.83/0.21` | `0 / 11` | `—` | `0 / 0` | `142.1t/8.53e` | `—` |
| **`v23_u100_ema` (`det / hp_on`)** | **`45.8% (11-13-0)`** | **`-0.250`** | `180.7s` | `34.4/22.2` | `1.33/0.25` | `0 / 35` | `0/0 (0/0)` | `140 / 278` | `145.0t/8.58e` | `.380 (.2096)` |
| `v23_u100_ema` (`det / hp_off`) | `25.0% (6-18-0)` | `-1.083` | `176.4s` | `33.2/23.5` | `1.83/0.21` | `6 / 34` | `—` | `0 / 0` | `—` | `—` |
| `v23_u100_ema` (`T0.5 / hp_on`) | `16.7% (4-20-0)` | `-1.208` | `176.7s` | `33.4/22.3` | `1.83/0.17` | `9 / 37` | `2/2 (0/0)` | `138 / 261` | `147.5t/8.63e` | `.329 (.2062)` |
| `v23_u175_ema` (`det / hp_on`) | `29.2% (7-17-0)` | `-0.583` | `182.6s` | `35.5/24.0` | `1.38/0.25` | `1 / 11` | `0/0 (0/0)` | `153 / 290` | `142.9t/8.54e` | `.401 (.1922)` |
| `v23_u175_ema` (`mir / hp_on`) | `12.5% (3-21-0)` | `-1.125` | `173.9s` | `32.7/22.1` | `1.46/0.12` | `2 / 15` | `2/2 (0/0)` | `129 / 263` | `142.9t/8.54e` | `.354 (.1480)` |
| **`v23_u200_ema` (`det / hp_on`)** | **`41.7% (10-14-0)`** | `-0.625` | `176.9s` | `33.3/21.2` | `1.00/0.12` | `1 / 13` | `0/0 (0/0)` | `148 / 286` | `138.8t/8.47e` | `.390 (.2173)` |
| `v23_u200_ema` (`det / hp_off`) | `20.8% (5-19-0)` | `-1.167` | `183.6s` | `34.8/24.7` | `1.25/0.21` | `0 / 10` | `—` | `0 / 0` | `—` | `—` |
| `v23_u253_raw` (`det / hp_on`) | `33.3% (8-16-0)` | `-0.750` | `173.6s` | `33.0/23.5` | `1.54/0.25` | `3 / 21` | `6/7 (0/1)` | `187 / 321` | `152.5t/8.71e` | `.394 (.1640)` |
| `v23_u253_ema` (`det / hp_on`) | `25.0% (6-18-0)` | `-0.875` | `186.0s` | `36.2/24.8` | `1.62/0.54` | **`0 / 20`** | `0/0 (0/0)` | `171 / 319` | `142.1t/8.53e` | `.366 (.1695)` |
| `v23_u253_ema` (`mir / hp_on`) | `25.0% (6-18-0)` | `-0.833` | `184.2s` | `35.2/24.6` | `2.00/0.50` | `1 / 23` | `0/0 (0/0)` | `175 / 311` | `142.1t/8.53e` | `.360 (.1376)` |
| `v23_u253_ema` (`T0.5 / hp_on`) | `20.8% (5-19-0)` | `-1.000` | `187.1s` | `36.3/25.0` | `2.12/0.17` | `1 / 23` | `1/1 (0/0)` | `177 / 329` | `137.1t/8.44e` | `.394 (.2062)` |
| `v23_u253_ema` (`sto / hp_on`) | `16.7% (4-20-0)` | `-1.208` | `174.7s` | `33.9/22.8` | `2.58/0.33` | `7 / 38` | `0/0 (0/0)` | `150 / 298` | `137.5t/8.45e` | `.348 (.2011)` |
| **`v23_u253_ema` (`det / hp_off`)** | **`41.7% (10-14-0)`** | **`-0.542`** | `169.2s` | `32.0/21.2` | `1.75/0.42` | `1 / 26` | `0/0 (0/0)` | `0 / 0` | `140.4t/8.50e` | `.394 (.1835)` |

- **Opening Card Hist (`v23_u253_ema det`):** `{MightyMiner: 15, HogRider: 3, Skeletons: 3, Firecracker: 2, ElectroSpirit: 1}` (unchanged `15/24` `MightyMiner` opening bias from `v22`).
- **Paired Meta Episode Flips (`v22_u216_ema det → v23_u253_ema det`, `hp_off`):**
  - `W→W (3)`: `log_bait_classic, lavaloon, egolem_battle_healer` | **`L→W (7)`**: `xbow_30, miner_poison, splashyard, royal_giant, egiant_control, giant_graveyard, recruits_fireball_bait` | `W→L (6)`: `royal_hogs_eq, golem_beatdown, mortar_bait, goblin_giant_sparky, giant_double_prince, miner_wb_magic_archer` | `L→L (8)`: `hog_26_musk, pekka_bridge_spam, drill_cycle, balloon_cycle, mk_ram_rider, giant_skeleton_clone, lumberloon_freeze, 3m_pump_bait`.
- **Training `meta_deck_ema_wr` at `u253`:** Weakest: `balloon_cycle (0.1112)`, `3m_pump_bait (0.1409)`, `goblin_giant_sparky (0.2377)`, `lavaloon (0.3042)`, `golem_beatdown (0.3333)`, `giant_double_prince (0.3416)`; Strongest: `log_bait_classic (0.7964)`, `miner_wb_magic_archer (0.7136)`, `royal_hogs_eq (0.6235)`, `egiant_control (0.6203)`.

#### B. `Everlight v15` Hog 2.6 Mirror (`24g`, `seed_base=19_000`)

| Checkpoint (Mode / `hp_wake`) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` | `ab/g` | `EQ / Log` | `w10` (`cln`) | `wake` | `pw (brier)` |
|---|---|---:|---:|---|---|---|---|---|---|
| `v22_u216_ema` (`det / hp_on`) | `33.3% (8-16-0)` | `-0.250` | `188.4s` | `35.8/32.2` | `0.96/0.96` | `0 / 3` | `3/3 (0/0)` | `159 / 301` | `.375 (.1629)` |
| **`v22_u216_ema` (`det / hp_off`)** | **`50.0% (12-12-0)`** | **`+0.375`** | `185.6s` | `35.0/30.1` | `1.29/1.00` | `0 / 5` | `—` | `0 / 0` | `—` |
| `v23_u100_ema` (`det / hp_on`) | `37.5% (9-15-0)` | `-0.167` | `186.8s` | `34.7/30.8` | `0.88/0.96` | `0 / 9` | `12/13 (0/1)` | `174 / 315` | `.399 (.2046)` |
| `v23_u100_ema` (`det / hp_off`) | `33.3% (8-16-0)` | `-0.125` | `182.4s` | `33.1/28.8` | `0.54/1.08` | `0 / 8` | `—` | `0 / 0` | `—` |
| `v23_u175_ema` (`det / hp_on`) | `29.2% (7-17-0)` | `-0.375` | `188.1s` | `35.0/31.7` | `0.25/1.50` | `1 / 6` | `0/0 (0/0)` | `158 / 295` | `.358 (.1243)` |
| `v23_u200_ema` (`det / hp_on`) | `25.0% (6-18-0)` | `-0.417` | `187.6s` | `35.7/32.5` | `0.50/1.25` | `0 / 2` | `0/0 (0/0)` | `179 / 328` | `.400 (.1784)` |
| **`v23_u200_ema` (`det / hp_off`)** | **`50.0% (12-12-0)`** | **`+0.167`** | `189.7s` | `35.7/30.7` | `0.62/1.12` | `0 / 2` | `—` | `0 / 0` | `—` |
| `v23_u253_ema` (`det / hp_on`) | `29.2% (7-17-0)` | `-0.292` | `194.8s` | `37.4/32.8` | `1.21/0.88` | `1 / 5` | `4/4 (0/0)` | `215 / 375` | `.365 (.2125)` |
| `v23_u253_ema` (`T0.5 / hp_on`) | `33.3% (8-16-0)` | `-0.375` | `187.9s` | `35.2/31.6` | `0.92/1.29` | `4 / 12` | `1/1 (0/0)` | `189 / 341` | `.315 (.2068)` |
| `v23_u253_ema` (`det / hp_off`) | `33.3% (8-16-0)` | `-0.208` | `188.6s` | `35.2/30.5` | `0.92/1.00` | `0 / 4` | `5/5 (0/0)` | `0 / 0` | `.377 (.1710)` |

### 2.6 `28` Micro-Tests (`det / sto / mir`) & `t=0` Logit Forensics

**Post-Upgrade 28-Drill Suite (`seed=2025`):**
- `v22_u216_ema`: `21 / 20 / 21` (`A:3/4, B:3/4, C:4/4, D:2/3, E:3/3, F:2/4, G:3/4, H:1/2`)
- `v23_u100_ema`: `22 / 22 / 22` (`D:3/3`, gained `evo_cannon_barrage_defense`)
- `v23_u175_ema`: `22 / 21 / 23` · `v23_u200_ema`: `22 / 22 / 23` · `v23_u253_raw`: `21 / 21 / 21`
- **`v23_u253_ema`**: **`22 / 21 / 21`** (`A:3/4, B:3/4, C:4/4, D:3/3, E:3/3, F:2/4, G:3/4, H:1/2`) — `0` regressions from `u175`/`u200` on `det`.

**`v23_u253_ema (det)` Failing-Drill `t=0` Logit Forensics (vs `v22_u216_ema`):**
- `anti_eq_high_cannon_vs_hog_eq`: `P(W)=0.114, P(P)=0.886`, `slot`: `MightyMiner 0.841 (+1.48) >> Skeletons 0.119 (-0.47) > Cannon 0.029 (-1.90)` — plays `MightyMiner` instead of anti-EQ high `Cannon` (`v22`: `MM 0.923 > Can 0.003`).
- `barb_barrel_vs_goblin_barrel`: **`P(W)=1.000, P(P)=0.000`**, `slot`: `BarbLog 0.522 (-0.01) > EQ 0.478 (-0.10)` — slot head picks `BarbLog`, but **type head freezes at 100% WAIT**.
- `eq_hit_cannon_and_tower`: `P(W)=0.568, P(P)=0.432`, `slot`: `MM 0.362 (-2.29) > Cannon 0.317 (-2.42) > Hog 0.260 (-2.62) >> EQ 0.061 (-4.07)` — **`EQ` still heavily suppressed**.
- `eq_spell_finish_low_tower`: `P(W)=0.862, P(P)=0.138`, `slot`: `Skeletons 0.431 (-0.06) > ES 0.360 (-0.24) > FC 0.124 (-1.30) >> EQ 0.085 (-1.68)` — waits/cycles instead of finishing low tower with `EQ`.
- `mighty_miner_latest_copy_ability_retarget`: **`P(W)=1.000, P(AB0)=0.000`** — total `AB0` suppression.
- `dual_ability_champion_plus_hero_control`: `P(W)=0.641, P(P)=0.023, P(AB0)=0.001, P(AB1)=0.335`, `slot`: `HogRider 0.784 (+1.33)` — triggers `AB1` / waits instead of `AB0`.

### 2.7 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24g`, `seed_base=15_000`)

| Matchup | Mode | `WR` | `sr` | `W-L-D-T` | `cd` | `len` | `ab/g` (`A/B`) | `EQ / Log` (`A`) |
|---|---|---:|---:|---|---:|---:|---|---|
| **`v23_u253_ema vs v22_u216_ema`** | **`det`** | **`58.3%`** | `58.3%` | `14-10-0-0` | **`+0.333`** | — | `2.17 / 1.46` | `1 / 7` |
| `v23_u253_ema vs v22_u216_ema` | `sto` | `41.7%` | `41.7%` | `10-14-0-0` | `-0.208` | — | `2.79 / 3.58` | `14 / 27` |
| **`v23_u253_ema vs v22_u216_ema`** | **`mir`** | **`62.5%`** | `62.5%` | `15-9-0-0` | **`+0.417`** | — | `2.04 / 2.04` | `0 / 7` |
| **`v23_u253_ema vs v22_u100_best_el`** | **`det`** | **`58.3%`** | `58.3%` | `14-10-0-0` | `+0.083` | — | `1.58 / 1.83` | `0 / 8` |
| **`v23_u253_ema vs v21_u225_best_det`** | **`det`** | **`58.3%`** | `58.3%` | `14-10-0-0` | `-0.083` | — | `1.38 / 5.17` | `0 / 8` |
| **`v23_u253_ema vs v20_u200_ema`** | **`det`** | **`66.7%`** | `66.7%` | `16-8-0-0` | `+0.208` | — | `2.12 / 8.29` | `0 / 5` |
| `v23_u100_ema vs v23_u253_ema` | `det` | `58.3%` | `58.3%` | `14-10-0-0` | `+0.167` | — | `2.08 / 0.79` | `0 / 9` |
| `v23_u175_ema vs v23_u253_ema` | `det` | `20.8%` | `20.8%` | `5-19-0-0` | `-0.708` | — | `0.83 / 1.25` | `0 / 8` |
| `v23_u200_ema vs v23_u253_ema` | `det` | `37.5%` | `37.5%` | `9-15-0-0` | `-0.250` | — | `1.00 / 1.46` | `0 / 5` |

---

## 3. Stage-by-Stage Learning Narrative, Deep Probes & Replay Forensics

### 3.1 What Happened Stage-by-Stage (`u1 → u253`)

1. **Stage 1 (`u1–u10`): Critic Warmup & `hand_pending` Wakeup Adoption.**
   - Policy remained frozen (`pg=0.000`) while critic heads adapted (`EV=0.917`) and `hand_pending` wakeup tripled chaining immediately (`ch%=26.7%`).
2. **Stage 2 (`u11–u50`): Initial Adaptation & `u50` Clean Anchor Refresh.**
   - Policy stepped (`pg=-0.0189 → -0.0211`, `bcKL=0.125 → 0.235`) with `ada_mult=0.50` (`u15–77`). At `u50`, `[ANCHOR_REFRESH] ema=0.80 pin_slot=False` updated cleanly (`w10_cln=1/3` below `min_clean_samples=20`), while `u0` + `u50` `el_relabel` (`67.6s`) injected `24` `SearchTeacher(d=1)` chunks with almost zero `EQ`.
3. **Stage 3 (`u51–u100`): Mid-Run `Everlight` Peak (`u100`) & Anchor KL Surge.**
   - `u76–100` hit `45.2%` train WR (`wr100_self_snapshot=0.56`) and `[DET_EVAL] u100` hit `detEL=0.29 (raw=0.42)`. Local `u100_ema` achieved **`45.8%` EL Meta (`hp_on`)** and **`37.5%` EL Hog Mirror (`hp_on`)**, and later beat `u253_ema` `14-10` H2H (`58.3%`), as `ada_mult` climbed to `2.00` (`u95–100`).
4. **Stage 4 (`u101–u150`): `SIL` Memorization & Drill `type_nll` Drift.**
   - While `SIL` `tile_nll` dropped steeply (`1.785 → 1.125`), `bc_aux_drills` `type_nll` climbed (`3.856 → 4.070`). At `u126–150`, `bcKL` surged again (`0.298`, `ada_mult=2.00` on `u146–150`), and `u150` fired `[ANCHOR_REFRESH]`.
5. **Stage 5 (`u151–u200`): `ada_mult` Floor Lock-In (`0.50`) & `Everlight` Train Dip.**
   - At `u169`, `ada_mult` dropped to **`0.50` and stayed floored for all remaining `85` updates (`u169–253`)** as `bc_kl_coef` decayed (`0.0070 → 0.0023`). Train WR vs `Everlight` dipped to its run low (`0.13` at `u151–175`), though `[DET_EVAL]` `u175` passed `micro=0.82` and `detEL=0.33`.
6. **Stage 6 (`u201–u253`): Self/Search Specialization vs. Real-Meta Stagnation.**
   - `frozen_bc_kl` reached `0.453` and `h_type` collapsed to `0.090–0.092`. The policy became lethal against `Search` & `self_snapshot` (`Gauntlet 1746.7 Elo`, `79.2%` H2H vs `u175`, `58.3%–66.7%` H2H vs `v20–v22`, `train SF=0.58`), yet grew increasingly rigid on `Earthquake=0` and reactive `<4.5`-elixir `hand_pending` spamming against `Everlight` (`25.0%` `hp_on`, jumping to **`41.7%`** as soon as `hp_wake` is disabled).

### 3.2 Shared `355`-Step Probe (`seed=7777`) & `Live300` Rollouts (`seed=3333`)

| Checkpoint | `P(PLAY)` (`<4 / [4,7) / [7,9)`) | `top1 / H_tl` | `raw_sl` (`μ ± σ`) | `mir_tv` (`t / s / tl`) | `Live300 Det` (`MM/Hog/ES/Sk/FC/Can/Log/EQ`, `L%`) | `Live300 Sto` (`EQ/Log`) | Key Slot `P` (`logit`) |
|---|---|---|---|---|---|---|---|
| `v22_u216_ema` | `.0452 / .1968 / .2679` | `.380 / 1.59` | `-0.06 ± 1.26` | `.0077/.0042/.1162` | `54/31/55/56/46/41/13/ 4`, `51.7%` | `11 / 30` | `MM .668 (+1.94)`, `Hog .420 (+0.65)`, `Can .285 (-0.26)`, `EQ .194 (-0.78)` |
| `v23_u100_ema` | `.0628 / .2130 / .1856` | `.384 / 1.62` | `-0.34 ± 1.34` | `.0126/.0076/.1143` | `49/39/54/52/42/36/20/ 8`, `56.3%` | `14 / 37` | `MM .526 (+1.63)`, `Hog .456 (+1.18)`, `Can .226 (-0.31)`, `EQ .185 (-0.71)` |
| `v23_u175_ema` | `.0871 / .2537 / .1710` | `.326 / 1.90` | `-0.36 ± 1.42` | `.0133/.0082/.0936` | `53/34/54/54/50/39/12/ 4`, `47.3%` | `8 / 28` | `MM .541 (+1.50)`, `Hog .369 (+0.86)`, `Can .253 (-0.20)`, `EQ .191 (-0.78)` |
| `v23_u200_ema` | `.0706 / .2180 / .2392` | `.335 / 1.88` | `-0.26 ± 1.30` | `.0116/.0075/.0930` | `54/32/56/54/49/43/10/ 2`, `48.0%` | `10 / 16` | `MM .570 (+1.60)`, `Hog .382 (+0.72)`, `Can .252 (-0.02)`, `EQ .202 (-0.66)` |
| `v23_u253_raw` | `.0437 / .1733 / .0947` | `.331 / 1.89` | `-0.33 ± 1.17` | `.0078/.0058/.0756` | `52/29/54/51/49/38/20/ 7`, `51.3%` | `4 / 14` | `MM .592 (+1.54)`, `Hog .348 (+0.25)`, `Can .235 (-0.55)`, `EQ .200 (-0.86)` |
| `v23_u253_ema` | `.0439 / .1624 / .1402` | `.324 / 1.91` | `-0.25 ± 1.11` | `.0088/.0062/.0727` | `54/37/54/54/46/40/13/ 2`, `53.7%` | `10 / 23` | `MM .591 (+1.59)`, `Hog .375 (+0.42)`, `Can .241 (-0.25)`, `EQ .193 (-0.78)` |

### 3.3 `Self-Cycle` Ablation (`steps=200, seeds=7777..7779`) & Module Parameter Drift

| Checkpoint | `self_cycle_proj` L2 | `d_slot_logit` | `tv_slot` | `action_flip%` |
|---|---:|---:|---:|---:|
| `v22_u216_ema` | `8.8155` | `0.02626` | `0.00515` | `1.01%` |
| `v23_u100_ema` | `8.7886` | `0.01175` | `0.00182` | `0.66%` |
| `v23_u175_ema` | `8.7790` | `0.01979` | `0.00329` | `0.65%` |
| `v23_u200_ema` | `8.7811` | `0.02093` | `0.00393` | `0.51%` |
| `v23_u253_ema` | `8.7804` | `0.01945` | `0.00395` | `0.58%` |

**Module Parameter Drift (`v22_u216_ema → v23_u253_ema` | `raw ↔ ema @ u253` | `u0 ↔ anc@u253`):**
- Trunk & Temporal: `blocks (1.22M)` `6.78% | 0.85% | 3.92%`; `spatial_stem` `6.49% | 0.84% | 3.82%`; `pool_proj` `7.32% | 0.97% | 4.32%`; `gru (690k)` `5.93% | 0.71% | 3.47%`.
- Encoders & Heads: `hand_slot_enc` `3.76% | 0.54% | 2.29%`; `self_cycle_proj` `4.65% | 0.76% | 2.67%`; `action_head.type` `2.61% | 0.30% | 1.55%`; **`action_head.slot` `5.43% | 0.75% | 3.19%`** *(clean smooth drift vs `v22`'s `4.34%` overwrite spike)*; `tile_conv` `5.55% | 0.70% | 3.26%`; `critic.v_full` `5.13%`; `v_obs` `5.07%`; `p_win` `3.75%`; `prior` `2.09%`.

### 3.4 `bc_aux` & `SIL` NLL Diagnostics (`slot / tile / p<0.2% / type`)

| Subset (`chunks / plays`) | `v22_u216_ema` | `v23_u100_ema` | `v23_u175_ema` | `v23_u200_ema` | `v23_u253_ema` |
|---|---|---|---|---|---|
| `bc_aux_all` (`80 / 234`) | `1.149 / 3.830 / 21.4% / 2.519` | `1.340 / 3.906 / 17.9% / 3.224` | `1.406 / 3.705 / 20.9% / 3.179` | `1.383 / 3.626 / 20.4% / 3.354` | `1.343 / 3.556 / 19.9% / 3.893` |
| **`bc_aux_drills` (`35 / 34`)** | `2.722 / 5.511 / 72.4% /` **`3.662`** | `2.572 / 5.823 / 69.0% / 3.856` | `2.637 / 5.719 / 69.0% / 4.024` | `2.551 / 5.636 / 69.0% / 4.070` | `2.505 / 5.640 / 69.0% /` **`4.245`** |
| `bc_aux_el_relabel` (`24 / 140`) | `0.728 / 3.845 / 9.0% / 2.363` | `1.016 / 3.759 / 3.0% / 3.654` | `1.082 / 3.469 / 8.3% / 3.455` | `1.101 / 3.349 / 9.0% / 3.631` | `1.041 / 3.225 / 6.8% / 4.333` |
| `bc_aux_static` (`21 / 60`) | `1.415 / 2.842 / 25.6% / 2.234` | `1.530 / 3.164 / 30.8% / 1.862` | `1.594 / 3.113 / 28.2% / 2.057` | `1.477 / 3.133 / 23.1% / 2.300` | `1.508 / 3.146 / 28.2% / 2.666` |
| **`sil_everlight` (`80 / 204`)** | `0.784 / 2.296 / 19.6% / 0.597` | `0.547 / 1.785 / 10.5% / 0.368` | `0.509 / 1.228 / 8.3% / 0.357` | `0.474 / 1.125 / 9.8% / 0.390` | **`0.463 / 1.082 / 6.0% / 0.574`** |
| `sil_mirror` (`48 / 119`) | `0.947 / 2.120 / 24.7% / 0.716` | `0.933 / 1.758 / 16.9% / 0.441` | `0.874 / 1.277 / 19.5% / 0.483` | `0.856 / 1.155 / 19.5% / 0.589` | `0.760 / 1.195 / 14.3% / 0.791` |

### 3.5 Loss Replay Forensics (`8` Traced `Everlight v15` Losses of `v23_u253_ema`)

- **`egolem_battle_healer` (`ep20`, `1-2`, `263.2s`):** `EQ=0, Log=0` for the entire game. Enemy right tower sat at **`300 HP` for `18` seconds (`112.5s → 130.0s`)** while the agent cycled `Skeletons → Cannon → Firecracker → ElectroSpirit` and never cast `EQ`. Fired `17` `hand_pending` wakeups (`14` at `<4.5` elixir, including `ES` at `1.10` elixir right as its left tower fell).
- **`giant_skeleton_clone` (`ep19`, `1-2`, `184.0s`):** Left enemy King tower at **`324 HP`** (`opp=[0, 1634, 324]`) with **`EQ=0`**. `5/5` `hand_pending` wakeups fired at `<4.5` elixir (`ES 2.57 → Sk 1.95 → Sk 1.25 → Sk 1.03`).
- **`drill_cycle` (`ep13`, `0-1`, `266.2s`):** Against `9` `GoblinDrill` + `10` `Skeletons`, cast **`EQ=0, Log=1`** (`MM=11, Sk=11, ES=11`) and fired `13` `hand_pending` wakeups (`9` at `<4.5` elixir, down to `1.25`).
- **`pekka_bridge_spam` (`ep7`, `0-3`, `159.0s`):** `EQ=0, Log=0, AB=0`; overwhelmed early (`first_own_drop=87.5s`) after `3/4` low-elixir `hp_wake` plays.
- **`splashyard` (`ep8`, `0-1`, `184.0s`) & `mortar_bait` (`ep10`, `0-3`, `171.9s`):** Only `1 BarbLog, 0 EQ` against `Graveyard` and `Mortar+Bats+Miner+GoblinGang`, with `6/6` `<4.5`-elixir `hp_wake` plays in `splashyard`.
- **`Hog Mirror` (`ep0`, `ep2`, both `0-1`, `184.0s`):** Everlight Mirror cast **`4 EQ + 4 BarbLog`** (`ep0`) and **`2 EQ + 2 BarbLog`** (`ep2`), while `v23_u253_ema` cast **`0 EQ + 0 BarbLog`** in both matches (playing a 6-card deck), spamming `9/17` (`6` at `<4.5` elixir) and `7/12` (`6` at `<4.5` elixir) `hp_wake` plays and planting Cannons primarily at low/center `(8, 10)`/`(9, 10)` instead of anti-EQ `(7, 13)`/`(10, 13)`.

---

## 4. Detailed RL & Policy Diagnosis: Why `v23` Missed the Exit Gates

### 4.1 Root Cause #1 (P0): `hand_pending` `1 → 0` Wakeup Induces Low-Elixir Impulse Spam
- **Exact Mechanism:** `has_hand_pending_wakeup` ([gauntlet.py](file:///Users/issaccheung/Code/royaleengine/eval/gauntlet.py#L243-L258)) wakes the policy inside the `50ms` sub-step loop ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L4713), [gauntlet.py](file:///Users/issaccheung/Code/royaleengine/eval/gauntlet.py#L1284), [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1043)) on the exact tick (`+1050ms`) a newly drawn card finishes its deploy cooldown — even when elixir is `1.0–4.4` and no urgent threat exists. Because the policy was trained with `lambda_high_elixir_wait` and `high_elixir_play_margin_coef` pushing `PLAY`, waking it on low-elixir sub-steps caused `53.6%–57.3%` immediate plays (`chain_pct: 8.55% → 27.0%`, `+4.2` cards/game in Meta, `-16.7 pp` WR on `v23_u253_ema`, `-20.8 pp` on `v22_u216_ema`) and added `3.16×` sub-step compute.
- **Exact Fix:** Disable `hand_pending` wakeup by default (or gate it strictly behind `elixir >= 5.0` or explicit `pending_wake` only when `last_non_wait` + high elixir, better yet keep clean `500ms` macro cadence + standard `fast_chain` after non-WAIT until Phase 3B `250ms` cadence).

### 4.2 Root Cause #2 (P0): `bc_aux_el_relabel` (`SearchTeacher d=1, h=30`) + `SIL` Reinforce `Earthquake` Paralysis
- **Exact Mechanism:** `collect_onpolicy_el_loss_d1_aux_chunks` ([bc_warmstart.py](file:///Users/issaccheung/Code/royaleengine/training/bc_warmstart.py#L1918-L1925)) drops all `WAIT` frames (`valid = (t_act >= ACTION_PLAY_CARD)`) and relabels with `SearchTeacher(d=1, horizon_ticks=30)` (`1.5s`), which rarely values `Earthquake` (`1 / 176` plays = `0.57%`) and leaves only `~7.6` valid frames per 32-frame chunk. Every 50 updates, `_refresh_el_relabel_bc_aux` ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L2888-L2906)) capped `bc_aux_max_chunks=80`, compressing static `d0/d1` (`32 → 21` chunks, where `EQ=14/76`) while injecting `24` `EQ`-starved `el_relabel` chunks. Meanwhile `SIL` (`35%` of `bc_aux`) memorized the policy's own `5%`-`EQ` trajectories (`sil_everlight tile_nll: 2.296 → 1.082`).
- **Exact Fix:** Do **not** use `horizon_ticks=30` `SearchTeacher(d=1)` to relabel `Everlight` losses; use `neural_lookahead` (`horizon >= 40–60` + critic terminal `V` + `opp_d0_reply`) or longer-horizon (`h >= 60`) spell-aware relabeling, preserve `WAIT` frames in `el_relabel` chunks so `type_nll` isn't biased to `PLAY`, and reduce `SIL` fraction (`0.35 → 0.15–0.20`) with a higher `EQ`/`spell` floor (`>= 0.35` `EQ`).

### 4.3 Root Cause #3 (P0): Micro-Drill Gradient Starvation
- **Exact Mechanism:** In `v23`, `_compute_bc_aux_loss` ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L5261-L5272)) executed only at `mb_idx == 0` on `epoch_idx == 0` every `2` updates (**`1 / 24 = 4.17%`** of optimizer steps), at `coef = 0.005 → 0.002` and `bc_aux_type_weight = 0.08`, with `2` drill chunks (`~2` play frames) averaged inside `8` chunks (`~28` total play frames). As a result, `bc_aux_drills` `type_nll` regressed (`3.662 → 4.245`), leaving `barb_barrel_vs_goblin_barrel` (`P_W=1.000`) and `mm_retarget` (`P_W=1.000, AB0=0.000`) unresolved.
- **Exact Fix:** Run a dedicated micro-drill BC gradient step (`bc_aux_all_epochs: true` or `bc_aux_interval: 1` with `bc_aux_type_weight: 0.35–0.50`, `bc_aux_coef: 0.015 → 0.008`, and `drill_min_frac: 0.40` separated from `SIL` normalization so `2` drill frames aren't drowned out by `26` `SIL`/`relabel` frames). Also verify `is_ab_act` uses un-collapsed `type_w` so `AB0` drills actually move `action_head.type` logits.

### 4.4 Root Cause #4 (P0): Late-Run Overfitting to `Search`/`Self` & Under-Trained Air/Beatdown Matchups
- **Exact Mechanism:** `opponent_mix` still spent `22%` on `Random`/`Scripted`/`D0`/`D1` + `28%` on `self_snapshot` (`50%` non-Meta!), while `Everlight` (`48%`) yielded only `17.3%` WR. Once `ada_mult` floored at `0.50` (`u169–253`) and `h_type` collapsed (`0.135 → 0.090`), PPO exploited `Search`/`self_snapshot` (`1746.7` Elo, `58.3%–79.2%` H2H) rather than fixing air/beatdown weaknesses (`balloon_cycle 11.1%`, `3m_pump_bait 14.1%`, `goblin_giant_sparky 23.8%`, `lavaloon 30.4%`) or `anti_eq` Cannon positioning.
- **Exact Fix:** Shift `opponent_mix` for `v24` further toward `Everlight` (`0.60`, `random: 0.01, scripted: 0.06, search_d0: 0.05, search_d1: 0.03, self_snapshot: 0.25`), increase `entropy_coef_end` (`0.001 → 0.002`) to prevent `h_type` collapse (`< 0.10`), and add `p_win`-gated / archetype-weighted PFSP (`balloon_cycle`, `lavaloon`, `3m_pump_bait`, `goblin_giant_sparky`).

### 4.5 Root Cause #5 (P0): TPU `v3.1` `autoreset=False` Crash
- **Exact Mechanism:** [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1667) sets `vb.set_autoreset(False)`, crashing `vb.step()` at `:1301` as soon as any env in the 16-env wave finishes before the others.

---

## 5. Detailed RL & Policy Improvement Plan

### Track A (Primary Strategic Compute): Fix & Launch `v3.1 Z_2` + Neural `ExIt` on TPU `v5e-8` ([phase3_tpu_v31_exit.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase3_tpu_v31_exit.yaml))
1. **Fix `tpu_exit_trainer.py` `autoreset` crash:** Set `vb.set_autoreset(True)` at `:1667` (`scratch_vb.set_autoreset(True)` at `:1697`), capture `ep_fault[ei]` and `ep_winner[ei]` inside `if bool(vb.dones[ei]):` (`:1350-1370`), and add a unit test in [test_tpu_exit_smoke.py](file:///Users/issaccheung/Code/royaleengine/tests/test_tpu_exit_smoke.py) with uneven-length episodes in `batch_envs >= 2`.
2. **Apply `v23` empirical fixes to TPU `v3.1` before re-push:**
   - Disable `hand_pending` wakeup (`has_hand_pending_wakeup`) in `tpu_exit_trainer.py` and `gauntlet.py` (or gate behind config flag `false` by default).
   - Keep `relabel_mode: "neural_lookahead"`, `relabel_horizon_ticks: 40` (`opp_d0_reply: true`), and ensure `eq_weight: 2.5` + `spell_buffer_quota: 0.35` are enforced on `bc` + `exit` batches so `Earthquake` is never starved.
   - Re-push `izyghk/royaleengine-tpu-v3-1-exit` cleanly.

### Track B (Next Kaggle T4 `11.5h` Round — `v24`)

| Parameter / Component | `v23` (Audited) | Proposed `v24` (`11.5h` / `690.0` min T4 Round) |
|---|---|---|
| **Warm-Start Init** | `v22/latest.pt` (`u216_ema`) | **Warm-start weights + fresh optimizer from `v23/latest.pt` (`u253_ema`)** (`1746.7` det Elo, `41.7%` EL Meta `hp_off`) *or* `70/30` soup `v23_u253_ema + v23_u100_ema` |
| **Sub-Step Wakeup** | `hand_pending` `1 → 0` wakeup ON (`chain 27%`) | **Disable `hand_pending` wakeup** (`+16.7 pp` verified EL Meta gain; keep standard `fast_chain` after non-WAIT) |
| **`bc_aux_el_relabel`** | `d1 h=30` (`1` EQ / `176` plays, drops WAIT) | **Disable `h=30` `d1` relabel (`interval: 0`)** or upgrade to `horizon=60` spell-aware relabel keeping WAIT frames; restore full `32` `d0/d1` static chunks |
| **Micro-Drill Coupling** | `interval=2, all_epochs=false` (`4.17%` steps), `coef=0.005→0.002`, `type_w=0.08` | **`interval=1, all_epochs=true` (`25%` steps)** or separate drill loss (`coef=0.012→0.005`, `type_w=0.35`, `drill_min_frac=0.40`, `sil_sample_frac=0.15`) |
| **Opponent & Entropy** | `EL=0.48, SF=0.28, S/D0/D1=0.22`, `ent_end=0.001` | **`EL=0.60, SF=0.25, R/S/D0/D1=0.15`**, **`entropy_coef_end: 0.002`**, `adaptive_bc_kl_min_mult: 0.75` |
| **Keep Unchanged** | `w10_cln` (`n>=20`), `pin_slot=false`, `ada target=0.28`, `30/40/30` Meta buckets | Keep all verified `v23` P0 fixes intact |

---

## 6. Decision: Continue Training vs. Start Fresh & Ordered Next Steps

| Option | Verdict | Rationale |
|---|---|---|
| **A. Plain `--resume` from `v23/latest.pt` (`u253`)** | **Reject** | Resumes decayed LR (`3.16e-5`), `ada_mult=0.50`, `hand_pending` impulse spam (`27%` chain), `EQ`-starved `bc_aux_el_relabel` (`1/176` EQ), and `4.17%`-step drill starvation. |
| **B. Fresh `2.49M` T4 run from scratch** | **Reject for T4** | Throws away `v23_u253_ema`'s `1746.7` det Elo (`+140` vs `v22`), `58.3%–66.7%` H2H dominance, and `41.7%` EL Meta (`hp_off`). |
| **C. Warm-start `v24` on T4 (`11.5h`) from `v23/latest.pt` (`u253_ema`)** | **Recommended for T4 (`v24`)** | Preserves `v23_u253_ema`'s `1746.7` Elo & `41.7%` EL Meta (`hp_off`) while removing `hand_pending` wakeup, fixing drill/spell `bc_aux` starvation, and shifting mix to `60%` `Everlight` with fresh `1e-4→3e-5` LR. |
| **D. Fix `autoreset` & launch fresh `v3.1` `6.21M` `Z_2 + Neural ExIt` on TPU `v5e-8`** | **Recommended PRIMARY** | `Z_2` symmetry + `6.21M` capacity + `seq_len=64` + `neural_lookahead` `ExIt` directly solves the `2.49M` T4 ceiling and `Earthquake` long-horizon credit assignment once `:1301/:1667` `autoreset` and `hand_pending` wakeup are fixed. |

### Ordered Next Steps
1. **Fix TPU `v3.1` Blocker First (Immediate):** Patch `vb.set_autoreset(True)` / `scratch_vb.set_autoreset(True)` and in-loop `winner`/`fault` capture in [tpu_exit_trainer.py](file:///Users/issaccheung/Code/royaleengine/training/tpu_exit_trainer.py#L1350-L1388), add an uneven-episode wave test to [test_tpu_exit_smoke.py](file:///Users/issaccheung/Code/royaleengine/tests/test_tpu_exit_smoke.py), and disable `hand_pending` wakeup before re-pushing `izyghk/royaleengine-tpu-v3-1-exit`.
2. **Patch T4 `v24` Fixes:** Gate/disable `hand_pending` wakeup in [eval/gauntlet.py](file:///Users/issaccheung/Code/royaleengine/eval/gauntlet.py#L243-L258) and [training/ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L4713), fix `bc_aux` drill cadence/weights + `el_relabel` `WAIT` preservation & horizon, raise `EL` mix to `0.60` + `entropy_coef_end: 0.002` in [phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml), and update [train_royaleengine.py](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_kernel/train_royaleengine.py) to warm-start `v24` from `v23/latest.pt` (`u253_ema`).
3. **Run Local Unit Tests & Smoke Verification:** Run `pytest` on reward/PPO, eval/micro-tests, and TPU ExIt smoke tests, then launch TPU `v3.1` (`PRIMARY`) and T4 `v24` (`11.5h`) in parallel.
