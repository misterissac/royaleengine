# Kaggle T4 Run Audit Report — `phase2b_hog26_2p4m_v21` (`u1 → u297`, 2.84M Steps)

**Run ID / Kernel:** `izyghk/notebookf4964cd2cc` (`phase2b_hog26_2p4m_v21`, commit `9c72a5a`) · `KernelWorkerStatus.COMPLETE`  
**Audit Date:** 2026-12-24  
**Artifacts Verified Locally:** [runs/phase2b_hog26_2p4m_v21/](file:///Users/issaccheung/Code/royaleengine/runs/phase2b_hog26_2p4m_v21/) (`14` HF files + `kaggle_u1_u297.log`)  
**Next T4 Round Config Change:** [phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml#L270), [train_royaleengine.py](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_kernel/train_royaleengine.py#L391-L392), [notebookf4964cd2cc.ipynb](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_kernel/notebookf4964cd2cc.ipynb#L400-L401), [test_reward_and_ppo.py](file:///Users/issaccheung/Code/royaleengine/tests/test_reward_and_ppo.py#L1833) updated and verified for **9.0h (`540.0` min)** max wall time.

> **Verified Artifacts (`runs/phase2b_hog26_2p4m_v21/`):**
> - **Checkpoints (`raw` / `ema` / `anc` sha256 prefixes):**
>   - `ckpt_u25.pt` (`78c856af52f195a3`, `86.16 MB`, extracted from `checkpoint_step_000238529.tar.gz` [`d5b63414a45bedde`, `74.79 MB`]): `u25`, `238,529` steps (`raw=231bd8e7b153c126`, `ema=ba4a19c54c7ace0b`, `anc=d99d7f8f4d28a3b8`)
>   - `ckpt_u100.pt` (`78568cfd4e1c2c16`, `96.81 MB`): `u100`, `957,295` steps (`raw=ema=79ed1825b90235e8`, `anc=1f113e731204beaa`, `10` snapshots)
>   - `best_el.pt` (`d51b9bb32976e3fc`, `106.54 MB`): `u150`, `1,437,383` steps (`raw=ema=901633c0202a0257`, `anc=1f113e731204beaa`, `12` snapshots)
>   - `ckpt_u200.pt` (`0582e5c1f78b8c2e`, `106.62 MB`): `u200`, `1,915,179` steps (`raw=ema=217ee46a325a06a1`, `anc=a1226dece3a420bb`, `12` snapshots)
>   - `best_det.pt` (`3ca047d8cbefd72e`, `106.66 MB`): `u225`, `2,153,350` steps (`raw=ema=df00629f83859b8a`, `anc=a1226dece3a420bb`, `12` snapshots; identical weights to `top_det_u225.pt` [`58a9e7ebc0e65c0c`, `106.67 MB`] and `checkpoint_step_002153350.tar.gz` [`b2cc2333d164be9c`, `96.99 MB`])
>   - `top_det_u250.pt` (`1f38a5b99b077e5d`, `106.71 MB`): `u250`, `2,392,055` steps (`raw=ema=0ec752c7ca796737`, `anc=a1226dece3a420bb`, `12` snapshots)
>   - `top_det_u297.pt` (`ab964f4f7b23bc51`, `106.75 MB`): `u297`, `2,843,129` steps (`raw=ema=567cbdfc5ad65300`, `anc=a0690b6b52003753`, `12` snapshots)
>   - `latest.pt` (`0f2ee4b6fb70ab9f`, `111.89 MB`, extracted from `checkpoint_step_002843129.tar.gz` [`9ccc84e9baed2909`, `97.06 MB`]): `u297`, `2,843,129` steps (`raw=437fcf2ba6395cf8`, `ema=567cbdfc5ad65300`, `anc=a0690b6b52003753`, `12` snapshots; `2,529,475` params in `state_dict`, `encoder_version=v3.0`)
> - **Buffers, Logs & Manifest:**
>   - `bc_aux_chunks_v21.pt` (`4477b491713f06a2`, `58.91 MB`, `57` chunks / `25` drills)
>   - `sil_chunks.pt` (`dc219c90135588f3`, `132.50 MB`, `80` `everlight` + `48` `mirror` chunks)
>   - `metrics.jsonl` (`89429e4e9eebbb7a`, `0.41 MB`, `297` unique monotonic rows `u1..u297`)
>   - `manifest.json` (`16e5dccc7b30bda0`)
>   - `kaggle_u1_u297.log` (`f15484ec6da6d435`, `1.09 MB`, `14,101` lines)
> - **Parallel TPU Status (`izyghk/royaleengine-tpu-v3-1-exit`):** Still `QUEUED` on Kaggle (`0` HF files; [train_tpu_exit.py](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_tpu_kernel/train_tpu_exit.py#L155-L210) already contains the `9c72a5a` `gymnasium` / `pettingzoo` / `orjson` dependency fix, awaiting re-push/queue start).

---

## Executive Summary

`phase2b_hog26_2p4m_v21` succeeded at its targeted **macro-habit repairs**—eliminating `MightyMiner` ability-retrigger spam (`6.9/g → 2.2/g` on `Everlight v15` Meta, `5.5/g → 1.5/g` in Hog Mirror), restoring spell usage (`EQ/Log` from `5/6` to `7/24` det and `20/38` sto in Meta, and `8/10 → 18/21` in Live300 det), diversifying openings (`MM:15` at `150.4t` → `MM:10` at `128.3t`), and driving a **`+25.0 pp` surge in `Everlight v15` Hog Mirror (`20.8% → 45.8%`, `+0.250 cd`)**. Throughput also rose `+7.2%` to **`68.55 sps`**, reaching **`2,843,129` steps (`u297`)** in `11.52h`.

However, **`v21` missed the exit gates and regressed sharply on generalization and passivity controls**:

1. **Clean `@10` Elixir Freeze Regression (`w10_cln = 0.600–0.944` across `u50..u275`):** Removing `frozen_bc_kl_coef` (`0.004 → 0.0`), weakening `bc_kl_coef` (`0.015→0.003` to `0.006→0.001`), adding `early_heavy_open` (`< 9.5` elixir), raising `high_elixir_wait_empty_board_min_elixir` to `9.90`, and disabling `det_eval_wait10_hard_gate` caused `[7,9)` elixir play probability to drop (`0.175 → 0.063` at `u150`) and re-introduced `13s+` `@10`-elixir stalls in real games (`24.8%` `w10` rate in Meta `det`, `ep=6 lavaloon`). Because `_maybe_refresh_anchor` in [ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L4035-L4055) checked only `detMean >= 0.60` without checking `w10_cln`, `u50..u250` anchor refreshes baked freeze-prone logits into `anchor_model`.
2. **Gauntlet Elo Drop (`1872.4 → 1515.4` mir, `-357` Elo) & `Everlight` Meta Regression (`33.3% → 20.8%` det at `u297`):** Aggressive Meta PFSP (`power=2.0, floor=0.05`) under `54% Everlight` concentrated training on 5 hard matchups (`giant_double_prince 0.059`, `pekka_bridge_spam 0.168`, `prince_log_bait 0.184`, `lavaloon 0.207`, `goblin_giant_sparky 0.218`). Paired episode comparisons confirm `v21` flipped `3–4` hard matchups `L→W`, while suffering **`6–7 W→L` catastrophic forgetting regressions** on `mortar_bait`, `golem_beatdown`, `royal_giant`, `log_bait_classic`, `royal_hogs_eq`, and `egiant_control`.
3. **Checkpoint Trajectory Peaked Mid-Run (`u225_best_det`) Under `argmax` Collapse:** `v21_u225_best_det` (`1662.6` mir Elo, `83.3%` Search, `29.2%` `EL Meta`, `0/0 w10_cln`) outperformed `u297_ema` (`1515.4` mir Elo, `20.8%` `EL Meta`) both in the Gauntlet and head-to-head (`58.3%` WR, `60.87%` excl. draws). Notably, running `v21_u150_best_el` at stochastic temperature `T=0.5` jumped `Everlight Meta` from **`20.8% → 29.2%` (`+8.4 pp`)**, matching `FirstLight-Zero`'s finding that PPO `argmax` under-casts tight situational cards.
4. **`Self-Cycle` Branch Under-Utilization:** `self_cycle_proj.1` (`20`-tick horizon too short under `seq_len=32`, plus zero-initialized residual and no lookahead target) reached norm `0.3658`, changing deterministic action choice on only **`0.00%–1.07%`** of steps (`d_slot_logit <= 0.032`).

### Exit-Gate Scorecard (`v16 → v21`)

| Metric | `v16` (`u267`) | `v17` (`u299`) | `v18` (`u350`) | `v19` (`u280`) | `v20` (`u279` / `u200` peak) | `v21` (`u297_ema` / `u225_best_det`) | Target |
|---|---:|---:|---:|---:|---:|---:|---|
| Throughput (`sps`) | `28.51` | `~66` | `~65` | `64.61` | `63.94` | **`68.55`** (`2.84M` / `u297`) | `>= 65` |
| Random / Search (`24g det`) | `100% / 58.3%` | `100% / 83.3%` | `95.8% / 75.0%` | `95.8% / 79.2%` | `95.8% / 75.0%` (`83.3%` `u200`) | `95.8% / 70.8%` (`100% / 79.2%` `u225`) | `100% / >= 85%` |
| `D0` / `D1` (`det`) | `91.7% / 75.0%` | `95.8% / 100%` | `91.7% / 91.7%` | `91.7% / 100%` | `91.7% / 100%` | `79.2% / 100%` (`91.7% / 100%` `u225`) | `>= 95% / 100%` |
| Gauntlet `Elo` (`mir` / `det`) | — | — | — | `1804` mir | **`1872.4`** mir (`1515` `u279` det) | `1515.4 / 1492.6` (**`1662.6 / 1606.6`** `u225`) | **`>= 1800+`** |
| `Everlight v15` Meta (`24g`) | `25.0%` (`u267`) | `20.8%` (`u299`) | `20.8%` (`u350`) | `29.2%` (`u280`) | **`33.3%` (`u200`)** / `16.7% det` (`u279`) | `20.8%` det / **`33.3%` mir** (`29.2%` `u225` det & `u150 T=0.5`) | **`>= 50%`** |
| `Everlight v15` Hog Mirror (`24g`) | `20.8%` (`u267`) | `—` | `—` | `37.5%` (`u280`) | `20.8%` (`u279`, `-0.833 cd`) | **`45.8%` (`11-13-0, +0.250 cd`)** | **`>= 55%`** |
| `28` Micro-Tests (`det/sto/mir`) | `25` | `25` | `24` | `24–25` | `24` (`u25`) → `22` (`u279`) | `22 / 22 / 23` (`23/22/23` `u25`) | **`>= 26/28`** |
| Clean `@10` Wait (`DET_EVAL w10_cln`) | `—` | `0.00–0.12` | `0.000` (`0/0` `u350`) | `0.000` (`u280`) | `0.000` (`u200`, `u279`) | `0.600–0.944` (`u50..u275`); `0.000` (`u225`, `u297`) | **`<= 0.02`** |

---

## 1. Operational Timeline, Throughput & Parallel TPU Queue Status

### 1.1 `phase2b_hog26_2p4m_v21` Timeline (`u1 → u297`)

- **Run Duration & Throughput:** `297` PPO updates · `2,843,129` env steps · `41,472.91 s` update clock (`11.52 h`) · **`68.55 sps`** (`+7.2%` over `v20`'s `63.94 sps`). Total wall clock including startup/prebuilds (`296.3s` `bc_aux` build) and post-`u297` `DET_EVAL` (`42,358.5s`) finished cleanly at `42,376.2s` under `max_wall_minutes = 690.0`.
- **Resume Lineage:** Warm-started from `v20/ckpt_u200.pt` weights + `v17..v20` self-play snapshot pool, with `self_cycle` zero-initialized (`self_cycle_proj.1` norm `= 0.0000` at step 0), fresh LR cosine decay (`1e-4 → 3e-5`), and `total_updates=500` budget (capped by `690.0` min wall clock at `u297`).
- **Startup Data Pipeline & `SIL` Buffer Check:**
  - `bc_aux_chunks_v21.pt` (`58.91 MB`, `57` chunks across `25` drills): `valid=1,574`, `play=146`, `spell=44` (`Earthquake=21, BarbarianLog=23`), `wb=35`, `ab=20` (startup build at `296.3s` logged `117` post-burn-in play frames, `41` spell = `35.0%`, `9` `ab`). Cards: `Hog=12, FC=8, Can=23, Sk=22, ES=25, EQ=21, Log=23, MM=12`.
  - `sil_chunks.pt` (`132.50 MB`, `80` `everlight` + `48` `mirror` chunks):
    - `everlight_sil`: `valid=2,458, play=264, spell=61, wb=44, ab=44`; AWR weights `p25=1.24, med=1.57, mean=1.57, p75=2.00`, `cap2%=29.5%`. **Card skew gap:** `EQ=12 (4.5%)` vs `Hog=19, FC=32, Can=25, Sk=43, ES=49, Log=49, MM=35`.
    - `mirror_sil`: `valid=1,465, play=181, spell=27, wb=47, ab=30`; AWR weights `p25=1.17, med=1.39, mean=1.46, p75=1.74`, `cap2%=13.8%`. **Card skew gap:** `EQ=9 (5.0%)` vs `Hog=21, FC=23, Can=26, Sk=35, ES=30, Log=18, MM=19`.

### 1.2 Parallel TPU `v5e-8` Kernel (`izyghk/royaleengine-tpu-v3-1-exit`) Status

- The Dec 22 TPU kernel submission `izyghk/royaleengine-tpu-v3-1-exit` ([phase3_tpu_v31_exit.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase3_tpu_v31_exit.yaml#L1-L132), `6.21M` `Z_2`-equivariant `v3.1` + `self_cycle` + `relabel_mode: neural_lookahead`) remains in **`QUEUED` status** on Kaggle with **`0` HF files uploaded**.
- Code inspection of [train_tpu_exit.py](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_tpu_kernel/train_tpu_exit.py#L155-L210) confirms commit `9c72a5a` already added `gymnasium`, `pettingzoo`, and `orjson` to `_ensure_tpu_light_deps()` to prevent import failures once TPU capacity opens, so the updated script should be re-pushed/verified when TPU quota clears.

---

## 2. Quantitative Benchmark Scorecard

### 2.1 Key Config & Mechanism Diff (`v20 → v21`)

| Lever | `v20` (`configs/phase2b_hog26_2p4m.yaml`) | `v21` (`configs/phase2b_hog26_2p4m.yaml`) | Effect Observed in `v21` |
|---|---|---|---|
| Opponent Mix (`R/S/T0/D1/EL/SF`) | `0.02 / 0.10 / 0.08 / 0.02 / 0.50 / 0.28` | `0.02 / 0.08 / 0.06 / 0.02 / 0.54 / 0.28` | Slightly less Search/Teacher anchoring; more EL & Self |
| Meta PFSP | Uniform over `Everlight` decks (`off`) | `meta_deck_pfsp_enabled: true`, `power: 2.0`, `ema_alpha: 0.15`, `floor: 0.05` | **Backfired:** 5 hard decks monopolized Meta sampling → `W→L` forgetting |
| `everlight_sample_prob` | `0.50` | `0.35` (`65%` mirror in `EL` rollouts?) | Combined with `mirror_sil`, drove **`45.8%` Hog Mirror** |
| Anchor `bc_kl` / `frozen_bc_kl` | `0.015 → 0.003` / `0.004` | `0.006 → 0.001` / **`0.0`** | **Backfired:** Lost Search/Hero Teacher tether; Elo fell `-357` |
| Anchor Refresh | `interval: 50, ema: 0.90, min_wr: 0.60, pin_slot: true` | `interval: 50, ema: 0.90, min_wr: 0.60`, **`pin_slot: false`** | Unpinned `slot` + no `w10_cln` gate froze bad `@10` habits into anchor |
| `bc_aux_el_relabel_interval` | `25` (self-eval relabeling) | **`0`** (off) | **Fixed `AB0` spam** (`6.9→2.2/g`) & restored spells (`8/10→18/21`) |
| `bc_aux` Quotas (`eq/spell/wb`) | `0.0 / 0.30 / 0.30` | **`0.15 / 0.30 / 0.45`** | Boosted `Earthquake` & defensive building sampling in SIL |
| `high_elixir_wait` Min Elixir | `9.8` / `9.85` empty board | **`9.85`** / **`9.90`** empty board | Delayed openings until `9.90` on empty board; fed `@10` hesitation |
| `lambda_ab_retrigger` / `early_heavy_open` | `0.025` (`min_ticks=30`) / `0.0` | **`0.04` (`min_ticks=40`)** / **`0.025` (`max_elixir=9.5`)** | Cured `AB0` spam; `early_heavy_open` suppressed valid sub-`9.5` `MM` opens |
| `det_eval_wait10_hard_gate` | `true` (`penalty: 0.15`) | **`false`** (`penalty: 0.15`) | Allowed `u50, u150, u250` with `w10_cln=0.71–0.83` to pass gating |
| `SelfCycleTracker` (`v3.0`) | Off (`encoder_version=v2.0`) | **`On` (`encoder_version=v3.0`, zero-init `proj.1`)** | `proj.1` norm reached `0.3658`; `<1.1%` decision impact |

### 2.2 Run-Wide & 12-Stage Telemetry (`metrics.jsonl`)

**Run-Wide Totals (`297` updates, `2,843,129` steps, `41,472.91 s`, `68.55 sps`):**
- **Episodes:** `7,565` (`3,015 W / 4,550 L / 0 D / 0 T / 0 F` = **`39.85%`** training WR under `54%` `Everlight` PFSP + `28%` `self_snapshot`).
- **`wr100_everlight`:** mean **`0.1687`**, max `0.2800` (`u11`).
- **`wr100_self_snapshot`:** mean `0.5585`, max `0.8125` (`snapshot_pool` at `u297`: `12` snapshots `sid=5..16`, cumulative **`540 / 1,123 = 48.09%`**).
- **Chaining:** `8,251 / 106,761` (`7.73%`) play decisions chained.
- **Policy Gradient & Losses:** `policy_loss` mean `-0.01583`, median `-0.01554`, min `-0.02447`, max `-0.00544`, **`0 / 297` positive** (`pg_type` `16 / 297 > 0`); `bc_aux_loss` (`149` active updates): mean `2.1895`, min `1.08668`, max `3.64626`.

| Stage | `dSteps` | `dur (s)` | `sps` | `ep (WR)` | `WR100` | Train WR `R/S/T0/D1/EL/SF` | `pg (type/slot/tile)` | `pPl` / `ch%` | `H (type/slot/tile)` | `bc / mir` | `aux (n)` | `EV` | `kl (type/slot/tile)` | `lr` |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---|---:|
| `u1–25` | `238.5k` | `2802.7` | `85.11` | `608 (43.1%)` | `0.421` | `0.64/0.74/0.76/0.88/0.22/0.63` | `-0.01814 (-0.0008/-0.0086/-0.0158)` | `0.141 / 5.9%` | `0.120/0.842/2.35` | `0.121 / 0.039` | `1.841 (13)` | `0.920` | `0.00115/0.00344/0.01313` | `9.92e-5` |
| `u26–50` | `240.1k` | `3340.9` | `71.87` | `651 (41.0%)` | `0.405` | `1.00/0.71/0.86/1.00/0.19/0.55` | `-0.01905 (-0.0007/-0.0083/-0.0167)` | `0.130 / 4.4%` | `0.137/0.854/2.35` | `0.341 / 0.045` | `2.281 (12)` | `0.922` | `0.00111/0.00277/0.01122` | `9.67e-5` |
| `u51–75` | `239.5k` | `3307.9` | `72.40` | `654 (39.4%)` | `0.395` | `1.00/0.70/0.89/0.99/0.16/0.58` | `-0.01899 (-0.0006/-0.0089/-0.0159)` | `0.135 / 5.8%` | `0.142/0.893/2.07` | `0.412 / 0.054` | `2.134 (13)` | `0.923` | `0.00126/0.00275/0.01082` | `9.25e-5` |
| `u76–100` | `239.2k` | `3539.3` | `67.57` | `644 (39.3%)` | `0.394` | `0.99/0.70/0.91/0.97/0.15/0.53` | `-0.01825 (-0.0006/-0.0093/-0.0143)` | `0.139 / 7.4%` | `0.137/0.952/2.14` | `0.563 / 0.050` | `2.310 (12)` | `0.922` | `0.00125/0.00264/0.00946` | `8.70e-5` |
| `u101–125` | `239.5k` | `3609.7` | `66.36` | `646 (40.9%)` | `0.400` | `0.98/0.69/0.90/0.96/0.18/0.53` | `-0.01882 (-0.0007/-0.0093/-0.0148)` | `0.135 / 8.7%` | `0.143/0.928/2.27` | `0.547 / 0.050` | `2.370 (13)` | `0.922` | `0.00099/0.00248/0.00878` | `8.04e-5` |
| `u126–150` | `240.5k` | `3609.6` | `66.64` | `653 (39.1%)` | `0.398` | `0.99/0.69/0.86/0.96/0.15/0.63` | `-0.01650 (-0.0005/-0.0077/-0.0138)` | `0.131 / 7.7%` | `0.147/0.912/2.33` | `0.568 / 0.054` | `2.586 (12)` | `0.930` | `0.00068/0.00214/0.00713` | `7.30e-5` |
| `u151–175` | `239.0k` | `3586.7` | `66.63` | `630 (38.7%)` | `0.385` | `0.99/0.66/0.84/0.95/0.15/0.60` | `-0.01514 (-0.0006/-0.0069/-0.0129)` | `0.146 / 9.2%` | `0.127/0.883/2.42` | `0.370 / 0.058` | `2.041 (13)` | `0.928` | `0.00077/0.00175/0.00610` | `6.52e-5` |
| `u176–200` | `238.8k` | `3620.9` | `65.96` | `633 (35.4%)` | `0.362` | `0.99/0.71/0.83/0.94/0.13/0.48` | `-0.01481 (-0.0005/-0.0071/-0.0120)` | `0.147 / 7.7%` | `0.118/0.874/2.29` | `0.382 / 0.046` | `2.163 (12)` | `0.904` | `0.00052/0.00204/0.00485` | `5.73e-5` |
| `u201–225` | `238.2k` | `3581.0` | `66.51` | `632 (39.1%)` | `0.384` | `0.99/0.71/0.80/0.93/0.17/0.49` | `-0.01448 (-0.0007/-0.0072/-0.0111)` | `0.155 / 10.4%` | `0.123/0.893/2.32` | `0.400 / 0.041` | `2.205 (13)` | `0.902` | `0.00058/0.00192/0.00387` | `4.99e-5` |
| `u226–250` | `238.7k` | `3644.8` | `65.49` | `638 (38.4%)` | `0.378` | `0.99/0.65/0.83/0.92/0.13/0.54` | `-0.01221 (-0.0005/-0.0062/-0.0092)` | `0.151 / 9.9%` | `0.117/0.913/2.39` | `0.514 / 0.039` | `2.216 (12)` | `0.927` | `0.00037/0.00116/0.00240` | `4.32e-5` |
| `u251–275` | `239.5k` | `3621.6` | `66.12` | `624 (41.5%)` | `0.411` | `1.00/0.69/0.87/0.94/0.18/0.56` | `-0.01204 (-0.0005/-0.0063/-0.0088)` | `0.144 / 9.1%` | `0.122/0.913/2.32` | `0.521 / 0.042` | `2.098 (13)` | `0.913` | `0.00032/0.00112/0.00218` | `3.77e-5` |
| `u276–297` | `211.6k` | `3207.8` | `65.97` | `552 (42.9%)` | `0.435` | `1.00/0.60/0.88/0.95/0.22/0.60` | `-0.01100 (-0.0004/-0.0052/-0.0090)` | `0.139 / 7.1%` | `0.115/0.888/2.21` | `0.636 / 0.044` | `2.057 (11)` | `0.896` | `0.00035/0.00108/0.00272` | `3.39e-5` |

*(Additional Telemetry: `vf_loss` stayed `0.0103–0.0129`, `v_obs_loss` `0.0498–0.0648`, `p_win_brier` `0.091–0.121`; `frozen_bc_kl` `= 0.000` across all 12 stages.)*

### 2.3 Kaggle `DET_EVAL` Trajectory (`s20k`)

| Update | Wall (`s`) | `detS` | `T` | `D1` | `EL` | `rawEL` | `mic` | `w10` (`cln`) | `comp` | Milestone / Anchor |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `u25` | `3,607.3` | `0.75` | `1.00` | `1.00` | `0.33` | `0.21` | `0.82` | `0.800` (`0.000`) | `0.788` | Baseline warm-start |
| `u50` | `6,936.0` | `0.83` | `0.88` | `0.92` | `0.33` | `0.25` | `0.82` | `0.909` (**`0.750`**) | `0.614` | `best_det`, `best_el`, `[ANCHOR_REFRESH] detMean=0.85` |
| `u75` | `10,309.1` | `0.75` | `0.88` | `1.00` | `0.29` | `0.12` | `0.75` | `0.920` (**`0.778`**) | `0.592` | — |
| `u100` | `13,815.3` | `0.88` | `0.83` | `1.00` | `0.17` | `0.21` | `0.82` | `0.800` (**`0.600`**) | `0.584` | `[ANCHOR_REFRESH] detMean=0.85` |
| `u125` | `17,465.8` | `0.75` | `0.88` | `0.83` | `0.12` | `0.25` | `0.79` | `0.930` (**`0.912`**) | `0.519` | Severe clean `@10` freeze |
| `u150` | `21,062.9` | `0.79` | `0.88` | `0.92` | **`0.38`** | `0.21` | `0.79` | `0.905` (**`0.714`**) | `0.612` | **`best_el=0.38`**, `[ANCHOR_REFRESH] detMean=0.83` |
| `u175` | `24,638.7` | **`0.92`** | `0.83` | `1.00` | `0.21` | **`0.38`** | `0.79` | `0.897` (**`0.842`**) | `0.595` | Peak `detS=0.92` & `rawEL=0.38` |
| `u200` | `28,270.6` | `0.88` | `0.88` | `0.92` | `0.29` | `0.33` | `0.79` | `0.857` (**`0.750`**) | `0.602` | `[ANCHOR_REFRESH] detMean=0.88` |
| `u225` | `31,863.5` | `0.79` | **`0.92`** | `1.00` | `0.21` | `0.25` | `0.79` | `0.833` (**`0.000`**) | **`0.739`** | **`best_det=0.739`** (`w10_cln=0` avoided `-0.15` penalty) |
| `u250` | `35,505.4` | `0.83` | `0.83` | `1.00` | `0.33` | `0.25` | `0.79` | `0.923` (**`0.833`**) | `0.617` | `[ANCHOR_REFRESH] detMean=0.83` |
| `u275` | `39,100.0` | `0.75` | `0.83` | `0.92` | `0.33` | `0.17` | `0.82` | `0.958` (**`0.944`**) | `0.594` | Peak clean freeze (`94.4%`) |
| `u297` | `42,358.5` | `0.75` | **`0.92`** | `1.00` | `0.12` | `0.12` | `0.82` | `0.857` (**`0.000`**) | `0.716` | Final eval before `42,376.2s` clean exit |

*(Note: Log `u297` `DET_EVAL` ran at `42,358.5s` right after `metrics.jsonl` row `u297` was written. In standalone `s20k` `ScriptedBot mir` verification, `v20_u200`, `v21_u100`, `v21_u150`, `v21_u250`, and `v21_u297_ema` all recorded `w10_cln=0/0`.)*

### 2.4 Local Multi-Deck Gauntlet (`seed_base=10_000`, `24g` R/S/D0 + `12g` D1)

| Checkpoint (Mode) | `R` (cd) | `S` (cd) | `D0` (cd) | `D1` (cd) | Gauntlet Elo | `w10_cln` / `w10_raw` | `e90` `(n, dur, cd)` | `pw` `(R/S/D)` | `brier` `(R/S/D)` |
|---|---|---|---|---|---:|---|---|---|---|
| `v21_u25_ema` (`det`) | `100.0% (+2.58)` | `70.8% (+0.79)` | `87.5% (+1.54)` | `100.0% (+1.83)` | `1535.7` | `0/0` / `2/2` | `(114, 0.223, -0.021)` | `0.559/0.610/0.692` | `0.1350/0.1840/0.1631` |
| `v21_u150_best_el` (`det`) | `100.0% (+2.67)` | `66.7% (+0.62)` | `91.7% (+1.54)` | `100.0% (+2.25)` | `1535.7` | **`2/3`** / `7/8` | `(90, 0.155, -0.044)` | `0.464/0.606/0.678` | `0.2060/0.2142/0.1813` |
| `v21_u150_best_el` (`mir`) | `95.8% (+2.58)` | `70.8% (+0.71)` | `91.7% (+1.67)` | `91.7% (+1.92)` | `1515.4` | `0/0` / `5/5` | `(82, 0.157, -0.023)` | `0.501/0.610/0.641` | `0.1959/0.2008/0.1652` |
| `v21_u225_best_det` (`det`) | `100.0% (+2.88)` | **`79.2% (+1.33)`** | `91.7% (+1.54)` | `100.0% (+1.75)` | **`1606.6`** | `0/0` / `0/0` | `(53, 0.148, +0.003)` | `0.484/0.546/0.702` | `0.2668/0.2432/0.1580` |
| `v21_u225_best_det` (`mir`) | `100.0% (+2.75)` | **`83.3% (+1.33)`** | `87.5% (+1.46)` | `100.0% (+1.92)` | **`1662.6`** | `0/0` / `1/1` | `(60, 0.143, +0.007)` | `0.520/0.548/0.691` | `0.2645/0.2279/0.1638` |
| `v21_u297_raw` (`det`) | `100.0% (+2.71)` | `62.5% (+0.42)` | `87.5% (+1.54)` | `91.7% (+2.00)` | `1505.5` | `0/0` / `1/1` | `(103, 0.183, +0.041)` | `0.473/0.590/0.671` | `0.1606/0.1930/0.1921` |
| `v21_u297_ema` (`det`) | `95.8% (+2.58)` | `70.8% (+1.04)` | `79.2% (+1.08)` | `100.0% (+2.17)` | `1492.6` | `0/0` / `2/2` | `(83, 0.166, +0.002)` | `0.491/0.528/0.625` | `0.2592/0.2262/0.2227` |
| `v21_u297_ema` (`sto`) | `100.0% (+2.71)` | `70.8% (+1.00)` | `75.0% (+0.96)` | `100.0% (+2.08)` | `1492.6` | `0/0` / `0/0` | `(46, 0.131, +0.043)` | `0.470/0.494/0.699` | `0.2948/0.2355/0.1613` |
| `v21_u297_ema` (`mir`) | `100.0% (+2.71)` | `66.7% (+0.88)` | **`91.7% (+1.42)`** | `91.7% (+1.50)` | `1515.4` | `0/0` / `2/2` | `(93, 0.163, +0.009)` | `0.483/0.569/0.606` | `0.2063/0.2307/0.2593` |

### 2.5 `Everlight v15` Meta & Hog Mirror Benchmarks (`24g`, `seed_base=19_000`)

#### A. `Everlight v15` Meta (`24` Archetype Decks)

| Checkpoint (Mode) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` (`self/opp`) | `ab/g` (`self/opp`) | `EQ / Log` | `w10` (`cln`) | Opening (`t / elix / pl_elix`) | `pw (brier)` | Opening Card Hist |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| `v20_u200_ema` (`det`) | **`33.3% (8-16-0)`** | `-0.750` | `165.9s` | `30.0/20.9` | `4.0/0.4` | `8 / 11` | `2/2 (0/0)` | `157.5t/8.80e/pl=3.94e` | `0.411 (0.2217)` | `{MM:15, Hog:3, Sk:3, Can:2, ES:1}` |
| `v21_u150_best_el` (`det`) | `20.8% (5-19-0)` | `-1.125` | `178.5s` | `33.1/22.4` | `2.8/0.3` | `2 / 4` | `0/0 (0/0)` | `132.1t/8.35e/pl=4.74e` | `0.345 (0.1807)` | `{MM:12, ES:5, Sk:5, Hog:2}` |
| `v21_u150_best_el` (`T0.5`) | **`29.2% (7-17-0)`** | `-0.750` | `166.4s` | `30.3/22.3` | `3.2/0.2` | `3 / 14` | `1/1 (0/0)` | `132.1t/8.35e/pl=4.45e` | `0.377 (0.1934)` | `{MM:11, ES:6, Sk:4, Hog:3}` |
| `v21_u225_best_det` (`det`) | **`29.2% (7-17-0)`** | `-0.750` | `174.8s` | `32.5/23.5` | `3.2/0.1` | `2 / 19` | `0/0 (0/0)` | `132.5t/8.36e/pl=4.15e` | `0.307 (0.1611)` | `{MM:13, ES:4, Sk:4, Hog:3}` |
| `v21_u297_ema` (`det`) | `20.8% (5-19-0)` | `-1.000` | `168.5s` | `30.9/21.0` | `2.2/0.0` | **`7 / 24`** | `5/6 (0/1)` | `128.3t/8.28e/pl=4.35e` | `0.385 (0.1540)` | `{MM:10, Sk:6, ES:5, Hog:3}` |
| `v21_u297_ema` (`sto`) | `20.8% (5-19-0)` | `-1.167` | `166.1s` | `31.5/21.7` | `2.3/0.4` | **`20 / 38`** | `3/4 (1/2)` | `122.9t/8.19e/pl=4.57e` | `0.257 (0.1469)` | `{MM:9, ES:5, Hog:4, Sk:3, Can:2, Log:1}` |
| `v21_u297_ema` (`mir`) | **`33.3% (8-16-0)`** | **`-0.375`** | `174.6s` | `33.1/22.3` | `2.7/0.2` | **`7 / 24`** | `2/3 (0/1)` | `128.3t/8.28e/pl=4.29e` | `0.422 (0.1935)` | `{MM:10, Sk:6, ES:5, Hog:3}` |
| `v21_u297_ema` (`T0.5`) | `20.8% (5-19-0)` | `-0.917` | `175.4s` | `33.5/22.7` | `2.0/0.3` | `9 / 28` | `0/0 (0/0)` | `127.9t/8.28e/pl=4.33e` | `0.336 (0.1673)` | `{MM:10, ES:6, Sk:4, Hog:3, Can:1}` |

**Paired Episode Flips vs `v20_u200_ema (det)`:**
- `v20_u200_ema → v21_u150_best_el det`: `W→W=1 [royal_hogs_eq]` | `L→W=4 [hog_26_musk, mk_ram_rider, giant_double_prince, giant_skeleton_clone]` | **`W→L=7`** `[lavaloon, mortar_bait, golem_beatdown, log_bait_classic, royal_giant, egolem_battle_healer, egiant_control]` | `L→L=12`
- `v20_u200_ema → v21_u225_best_det det`: `W→W=4 [log_bait_classic, royal_hogs_eq, egolem_battle_healer, egiant_control]` | `L→W=3 [goblin_giant_sparky, pekka_bridge_spam, mk_ram_rider]` | **`W→L=4`** `[lavaloon, mortar_bait, golem_beatdown, royal_giant]` | `L→L=13`
- `v20_u200_ema → v21_u297_ema det`: `W→W=2 [lavaloon, egolem_battle_healer]` | `L→W=3 [pekka_bridge_spam, giant_skeleton_clone, miner_wb_magic_archer]` | **`W→L=6`** `[mortar_bait, golem_beatdown, log_bait_classic, royal_hogs_eq, royal_giant, egiant_control]` | `L→L=13`

#### B. `Everlight v15` Hog 2.6 Mirror (`24g`, `seed_base=19_000`)

| Checkpoint (`det`) | `WR` (`W-L-D`) | `cd` | `len` | `c/g` | `ab/g` | `EQ / Log` | `w10` (`cln`) | Opening | `pw (brier)` |
|---|---|---:|---:|---|---|---|---|---|---|
| `v20_u279_ema` | `20.8%` | `-0.833` | — | — | `5.5/g` | `0 / 3` | — | — | — |
| `v21_u150_best_el` | `37.5% (9-15-0)` | `-0.042` | `178.1s` | `32.8/28.7` | `1.5/1.3` | `1 / 2` | `0/0 (0/0)` | `132.1t/8.35e/pl=4.94e` | `0.382 (0.1463)` |
| **`v21_u297_ema`** | **`45.8% (11-13-0)`** | **`+0.250`** | `179.4s` | `33.0/28.3` | `1.5/0.8` | `3 / 9` | `0/0 (0/0)` | `128.3t/8.28e/pl=4.65e` | `0.376 (0.2177)` |

### 2.6 `28` Micro-Tests (`det / sto / mir`) & `t=0` Logit Forensics

All `8` tested `v21` checkpoints scored **`22–23 / 28`**: `u25` `23/22/23`, `u100` `22/22/23`, `u150` `22/23/22`, `u200` `22/21/22`, `u225` `22/22/22`, `u250` `22/22/22`, `u297_raw` `22/22/22`, `u297_ema` `22/22/23`. Every `det` checkpoint from `u100` onward had identical category breakdowns (`A:4/4, B:3/4, C:4/4, D:2/3, E:3/3, F:2/4, G:3/4, H:1/2`; `u25` was `F:3/4`).

**`v21_u297_ema (det)` Failing-Drill `t=0` Logit Forensics:**
- `barb_barrel_vs_goblin_barrel`: `P(W)=1.0000`, `slot`: `BarbLog 0.5060 (+0.012) > Earthquake 0.4940 (-0.012)` — stalls instead of logging GobBarrel.
- `evo_cannon_barrage_defense`: `P(W)=0.7927`, `slot`: `MightyMiner 0.7063 (+1.647) >> Cannon 0.0454 (-1.098)` — picks Hero over Cannon defense.
- `eq_hit_cannon_and_tower`: `P(W)=0.6352`, `slot`: `HogRider 0.4701 (+0.734) > Cannon 0.1808 > Earthquake 0.1751 (-0.254) > MightyMiner 0.1741`.
- `eq_spell_finish_low_tower`: `P(W)=0.2145, P(P)=0.7855`, `slot`: `Skeletons 0.5328 (+1.747) > IceSpirit 0.4308 (+1.534) >> Earthquake 0.0155 (-1.789)` — refuses to cycle `EQ` for tower kill (`20` HP finish).
- `mighty_miner_latest_copy_ability_retarget`: `P(W)=0.9949, P(AB0)=0.0050` — waits passively instead of triggering ability swap.
- `dual_ability_champion_plus_hero_control`: `P(W)=0.7071, P(P)=0.0601, P(AB0)=0.0005, P(AB1)=0.2323`, `slot`: `HogRider 0.7924 (+1.849)` — misses `AB0` activation.

### 2.7 Head-to-Head Hog 2.6 EQ Mirror Matrix (`24g`, `seed_base=15_000`)

*(Note: Every single H2H mirror matchup recorded `w10 = 0/0 (0/0)`.)*

| Matchup | Mode | `WR` | `sr` (excl. draws) | `W-L-D-T` | `cd` | `len` | `EQ / Log` (`A`) |
|---|---|---:|---:|---|---:|---:|---|
| `v21_u297_ema vs v20_u200_ema` | `det` | `37.5%` | `47.37%` | `9-10-0-5` | `-0.042` | `241.0s` | `15 / 37` |
| `v21_u297_ema vs v20_u200_ema` | `sto` | `45.8%` | `50.00%` | `11-11-0-2` | `+0.042` | `215.3s` | `33 / 47` |
| `v21_u297_ema vs v20_u200_ema` | `mir` | `45.8%` | `57.89%` | `11-8-0-5` | `+0.042` | `230.9s` | `13 / 37` |
| `v21_u297_ema vs v20_u279_ema` | `det` | `29.2%` | `41.18%` | `7-10-0-7` | `-0.208` | `236.1s` | `12 / 35` |
| `v21_u297_ema vs v20_u279_ema` | `sto` | `45.8%` | `47.83%` | `11-12-0-1` | `+0.042` | `206.2s` | `29 / 58` |
| **`v21_u297_ema vs v20_u279_ema`** | **`mir`** | **`66.7%`** | **`66.67%`** | **`16-8-0-0`** | **`+0.333`** | `206.3s` | `8 / 24` |
| `v21_u297_ema vs v19_u280_ema` | `det` | `58.3%` | `73.68%` | `14-5-0-5` | `+0.333` | `224.1s` | `12 / 30` |
| `v21_u297_ema vs v18_u350_ema` | `det` | `62.5%` | `68.18%` | `15-7-0-2` | `+0.542` | `213.2s` | `16 / 32` |
| **`v21_u225_best_det vs v20_u200_ema`** | `det` | **`50.0%`** | **`60.00%`** | `12-8-0-4` | **`+0.208`** | — | `4 / 22` |
| **`v21_u225_best_det vs v21_u297_ema`** | `det` | **`58.3%`** | **`60.87%`** | `14-9-0-1` | **`+0.167`** | — | `4 / 22` |
| **`v21_u150_best_el vs v21_u297_ema`** | `det` | **`50.0%`** | **`57.14%`** | `12-9-0-3` | **`+0.125`** | — | `1 / 2` |

---

## 3. Stage-by-Stage Learning Narrative & Probe Forensics

### 3.1 What Happened Stage-by-Stage (`u1 → u297`)

1. **Stage 1 (`u1–u50`): Re-Tethering & Instant `AB0` Curing.**
   - Warm-started from `v20_u200` with `bc_kl_coef` down to `0.006` and `frozen_bc_kl_coef = 0.0`, `SPS` opened high (`85.11 sps` in `u1–25`, stabilizing at `71.87 sps` in `u26–50`). Training WR on Random jumped to `1.00`, `D1` to `1.00`, and `ab/g` in Hog Mirror fell immediately as `lambda_ab_retrigger = 0.04` took effect.
   - However, clean `@10` stall ratio (`w10_cln`) jumped from `0.000` (`u25`) to **`0.750` at `u50`**. Because `det_eval_wait10_hard_gate` was disabled, `u50` still claimed `best_det`, `best_el`, and triggered the first **`[ANCHOR_REFRESH] detMean=0.85`**, writing `@10`-hesitant behavior into `anchor_model`.
2. **Stage 2 (`u51–u150`): Everlight & PFSP Shift (`u150 best_el`).**
   - `self_cycle_proj.1` norm climbed steadily (`0.1495` at `u25` → `0.2547` at `u100` → `0.2915` at `u150`). `EV` climbed to `0.930` (`u126–150`).
   - Meanwhile `bc_kl` rose (`0.341 → 0.568`) despite anchor refreshes at `u100` and `u150`. `w10_cln` worsened to **`0.912`** (`u125`) and **`0.714`** (`u150`, `2/3 w10_cln` locally in Gauntlet). `u150` hit Kaggle `best_el = 0.38`, yet under `Everlight Meta det` its spell casting remained suppressed (`EQ/Log = 2/4`, `20.8%`), jumping to `29.2%` (`EQ/Log = 3/14`) only at `T=0.5`.
3. **Stage 3 (`u151–u225`): Peak Generalization (`u175 detS=0.92`, `u225 best_det = 1662.6` mir Elo).**
   - Play aggressiveness recovered slightly (`pPl` rose `0.131 → 0.155`, `chaining` rose `7.7% → 10.4%`). `u175` recorded the run's best Kaggle `detS = 0.92` (`rawEL = 0.38`).
   - By `u225`, Kaggle `w10_cln` momentarily cleared (`0.000`, `0/0` in Gauntlet), yielding `best_det = 0.739` and the **true policy peak of the run**: `1606.6 det / 1662.6 mir Elo`, `83.3%` Search mir, `29.2%` `EL Meta det` (`EQ/Log = 2/19`), and `+60.87%` H2H superiority over `v21_u297_ema`.
4. **Stage 4 (`u226–u297`): Late PFSP Over-Specialization, Late Log/EQ Bloom & `v20` Forgetting.**
   - In `u226–u297`, `mirror_sil` (`slot_nll` `0.710 → 0.322`, `tile_nll` `2.762 → 0.967`) and `everlight_sil` (`slot_nll` `1.067 → 0.538`, `tile_nll` `3.451 → 1.116`) NLLs collapsed while `bc_aux_v21` NLL drifted *upward* (`slot_nll` `1.399 → 1.592`, `p_s<0.2` `29.89% → 35.63%`).
   - Spell usage in `Everlight` Meta surged to `7/24` (`det`/`mir`) and `20/38` (`sto`), and `Everlight Hog Mirror` climbed to **`45.8% (+0.250 cd)`** with `v21_u297_ema` beating `v20_u279_ema` `66.7%` in `mir` H2H.
   - Simultaneously, Anchor refresh at `u250` occurred during **`0.833 w10_cln`** (peaking at `0.944` at `u275`), `policy_loss` weakened (`-0.019 → -0.011`) as `kl` shrank and `lr` decayed to `3.39e-5`, and non-mirror generalization sagged (`Search det 79.2%→70.8%`, `D0 91.7%→79.2%`, `EL Meta det 29.2%→20.8%`, `Elo 1662.6→1515.4 mir`).

### 3.2 Shared `400`-Step Probe (`seed=7777`) & Live `300`-Play Rollouts (`seed=3333`)

| Checkpoint | `P(PLAY)` by Elixir (`<4 / [4,7) / [7,9) / >=9`) | `top1` / `H_tl` | `raw_sl` (`μ ± σ`) | `mir_tv` (`type/slot/tile`) | `Live300 Det` (`MM/Hog/ES/Sk/FC/Can/Log/EQ`, `L%`) | `Live300 Sto` (`EQ/Log`) | Key Slot `P` (`logit, std`) |
|---|---|---|---|---|---|---|---|
| `v20_u200_ema` | `.108 / .230 / .501 / .175` | `.542 / 1.69` | `-0.07 ± 2.08` | `.0122 / .0096 / .1583` | `30/37/36/53/52/18/20/54`, `51.0%` | `24 / 31` | `MM .615 (+1.66, 2.31)`, `Hog .368 (+0.70, 1.20)`, `Sk .661 (+1.41, 1.15)`, `EQ .174 (-0.92, 2.51)` |
| `v21_u150_best_el` | `.101 / .151 / .194 / .066` | `.469 / 2.05` | `+0.30 ± 1.37` | `.0122 / .0104 / .1301` | `32/48/40/58/55/ 6/ 7/54`, `51.7%` | `4 / 18` | `MM .524 (+1.09)`, `Hog .304 (+0.38)` |
| `v21_u225_best_det` | `.136 / .174 / .281 / .121` | `.494 / 1.94` | `+0.01 ± 1.52` | `.0114 / .0095 / .1665` | `23/46/38/54/52/10/24/53`, `50.7%` | `18 / 37` | `MM .542 (+1.26)`, `Hog .333 (+0.32)` |
| `v21_u297_raw` | `.135 / .162 / .114 / .088` | `.508 / 1.89` | `+0.06 ± 1.46` | `.0078 / .0090 / .1250` | `29/42/36/54/53/13/21/52`, `53.7%` | `17 / 26` | `MM .618 (+1.61)`, `Hog .298 (+0.22)` |
| `v21_u297_ema` | `.144 / .170 / .152 / .115` | `.514 / 1.88` | `+0.12 ± 1.52` | `.0114 / .0082 / .1396` | `26/35/37/55/56/18/21/52`, `54.0%` | `21 / 32` | `MM .590 (+1.47, 2.43)`, `Hog .311 (+0.26, 1.21)`, `ES .448 (+0.16, 2.58)`, `Sk .611 (+1.22, 1.20)`, `FC .267 (+0.14, 1.89)`, `Can .279 (+0.20, 1.82)`, `Log .265 (-0.23, 2.31)`, `EQ .196 (-0.70, 2.68)` |

### 3.3 Self-Cycle Ablation Probe (`steps=200, seeds=7777..7779`) & Parameter Drift

| Checkpoint | `self_cycle_proj.1` L2 Norm | `d_slot_logit` | `tv_slot` | `tv_type` | `action_flip%` |
|---|---:|---:|---:|---:|---:|
| `v20_u200_ema (u0)` | `0.0000` | `0.00000` | `0.00000` | `0.00000` | `0.00%` |
| `v21_u25_ema` | `0.1495` | `0.00714` | `0.00089` | `0.00124` | `0.61%` |
| `v21_u100_ema` | `0.2547` | `0.01539` | `0.00245` | `0.00375` | `0.00%` |
| `v21_u150_best_el` | `0.2915` | `0.02350` | `0.00332` | `0.00496` | `0.30%` |
| `v21_u200_ema` | `0.3226` | `0.01307` | `0.00180` | `0.00213` | `0.33%` |
| `v21_u225_best_det` | `0.3387` | `0.01889` | `0.00260` | `0.00323` | `0.89%` |
| `v21_u250_ema` | `0.3512` | `0.02400` | `0.00368` | `0.00493` | `1.07%` |
| `v21_u297_raw` | `0.3765` | `0.03194` | `0.00556` | `0.00548` | `0.40%` |
| `v21_u297_ema` | `0.3658` | `0.02096` | `0.00295` | `0.00330` | `1.03%` |

**Module Parameter Drift (`v20_u200_ema → v21_u297_ema` | `raw ↔ ema @ u297` | `u0 ↔ anc@297`):**
- Encoders: `card_encoder (66,920)` `3.34% | 0.45% | 1.05%`; `hand_slot_enc (7,168)` `3.34% | 0.66% | 1.04%`; `self_cycle_proj (15,712)` `4.63%` (`self_cycle_proj.1` `0 → 0.3658`).
- Trunk & Temporal: `spatial_stem (93,120)` `7.19% | 0.93% | 2.23%`; `blocks (1,221,120)` `7.41% | 0.99% | 2.39%`; `pool_proj (3,104)` **`9.45%`** `| 1.15% | 2.99%`; `gru (689,664)` `6.36% | 0.83% | 2.02%`.
- Heads & Critics: `action_head.type` `3.49%`, `slot` `5.73%`, `tile_conv` `5.12%`, `prior` `1.81%`; `critic_head.v_full` `5.52%`, `v_obs` `6.43%`, `p_win` `5.01%`; `other` `4.19%`.

---

## 4. Detailed RL & Policy Diagnosis: Why `v21` Missed the Exit Gates

### 4.1 Root Cause #1 (P0): Clean `@10` Passivity Regression & Un-Gated Anchor Poisoning
- **Reward/Shaping & Anchor Mechanism:** In [crforge_env.py](file:///Users/issaccheung/Code/royaleengine/sim/crforge_env.py#L459-L471) and [crforge_env.py](file:///Users/issaccheung/Code/royaleengine/sim/crforge_env.py#L780-L910), `v21` raised `high_elixir_wait_empty_board_min_elixir` to `9.90` and penalized `<9.5` empty-board champion opens (`lambda_early_heavy_open = 0.025`), while dropping `frozen_bc_kl_coef` to `0.0`, weakening `bc_kl_coef_start` (`0.015 → 0.006`), and setting `det_eval_wait10_hard_gate = false` ([phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml#L204-L263)).
- **Resulting Behavioral Failure:** `P(PLAY)` in the `[7,9)` elixir band plummeted (`0.501` in `v20_u200` → `0.194` at `u150`, `0.281` at `u225`, `0.152` at `u297_ema`), shifting play decisions toward the `@10` boundary where small critic/entropy jitter creates full-bar hesitation (`w10_cln` `0.600–0.944` in `u50..u275` Kaggle evals, `5/6` `w10` (`0/1 cln`) in `Everlight Meta det`). Worse, `_maybe_refresh_anchor` ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L4035-L4055)) refreshed `anchor_model` at `u50, u100, u150, u200, u250` solely on `detMean >= 0.60`, cementing `@10` hesitation directly into the KL anchor (`bc_kl` still grew to `0.636` in `u276–297`).
- **Evidence in Episode `ep=6 (lavaloon)` Trace (`s19k`):** `v20_u200` opened aggressively (`MM[3,14] + Hog[1,14] + ES[2,14] + FC[3,14]`) and **3-crowned in `90.7s`**. By contrast, `v21_u150` opened `ES[3,14]` (`6.0s`) + `Hog[16,14]` (`11.5s`) + `AB0` (`12.5s`) with `FC` delayed to `53.5s` (`-2` in `178.5s`), and **`v21_u297` opened `ES[3,14]` (`5.5s`), waited `13.5s` until `19.0s` (`FC[8,11]`), never played `HogRider` in its first `16` plays, and lost `-2` (`0` towers taken) in `164.3s`**.

### 4.2 Root Cause #2 (P0): Aggressive Meta PFSP (`power=2.0, floor=0.05`) Caused Catastrophic Forgetting
- With `Everlight` at `54%` of training games and `meta_deck_pfsp_power = 2.0, floor = 0.05` ([ppo_learner.py](file:///Users/issaccheung/Code/royaleengine/training/ppo_learner.py#L2348-L2398)), hard counter-decks (`giant_double_prince 0.059`, `pekka_bridge_spam 0.168`, `prince_log_bait 0.184`, `lavaloon 0.207`, `goblin_giant_sparky 0.218`) received overwhelming sampling share at the expense of decks the policy already beat.
- Paired episode analysis (`v20_u200 → v21_u297 det`) confirms this trade directly: `v21` won **`L→W = 3`** (`pekka_bridge_spam`, `giant_skeleton_clone`, `miner_wb_magic_archer`), but suffered **`W→L = 6`** (`mortar_bait`, `golem_beatdown`, `log_bait_classic`, `royal_hogs_eq`, `royal_giant`, `egiant_control`). Meanwhile, win-condition `HogRider` slot priority eroded (`+0.70` in `v20_u200` → `+0.26` in `v21_u297`), dropping `Search` (`83.3% → 70.8%`), `D0` (`91.7% → 79.2%`), and Gauntlet Elo (`1872.4 → 1515.4 mir`).

### 4.3 Root Cause #3 (P0): `SIL` Card Skew (`EQ 4.5%`), `bc_aux_v21` Divergence & Argmax Tightness
- **SIL Card Skew & `bc_aux_v21` Trade-off:** `everlight_sil` (`4.5% EQ`) and `mirror_sil` (`5.0% EQ`) under-represented `Earthquake`, while training `SIL` alongside `bc_aux_v21` caused `everlight_sil`/`mirror_sil` NLLs to drop sharply (`1.067 → 0.538` / `0.710 → 0.322`) as `bc_aux_v21` `slot_nll` **worsened** (`1.399 → 1.592`, `p_s<0.2` `29.89% → 35.63%`). On tactical drills (`eq_spell_finish_low_tower`, `eq_hit_cannon_and_tower`, `evo_cannon_barrage_defense`, `barb_barrel_vs_goblin_barrel`), negative or flat logits kept `EQ`, `Cannon`, and `BarbLog` locked behind `Skeletons`/`MightyMiner`/`HogRider`.
- **`argmax` Suppression at Evaluation:** Switching `v21_u150_best_el` from `det` (`argmax`) to `T=0.5` raised `Everlight Meta` from **`20.8% → 29.2%` (`+8.4 pp`)** and tripled `Log` casts (`2/4 → 3/14`), proving tight logit margins near tie (`+0.012 vs -0.012` on `BarbLog/EQ`) hurt deterministic argmax evaluation even when the distribution has useful mass.

### 4.4 Root Cause #4 (P1): `Self-Cycle` Branch (`v3.0`) Under-Trained by Truncated BPTT + On-Policy Credit Assignment
- With `seq_len = 32` (`~16s` at `10` ticks/step) and `20`-tick horizon features ([encoder.py](file:///Users/issaccheung/Code/royaleengine/features/encoder.py#L170-L310), [dilated_resnet_gru.py](file:///Users/issaccheung/Code/royaleengine/models/dilated_resnet_gru.py#L318-L384)), a full Hog 2.6 `4`-card cycle (`>= 20–30s`) spans beyond one BPTT chunk, and zero-initialized `self_cycle_proj.1` relies solely on noisy clipped PPO gradients (`<= 0.3658` L2 norm, `flip <= 1.07%`). ExIt neural-lookahead / longer horizon is needed to make `self_cycle` carry cycle/counter timing.

### 4.5 Lessons from External Clash Royale RL Repositories

| External Codebase | Verified Mechanism / Finding | Direct Fix for `royaleengine` |
|---|---|---|
| **`Jaasssoooonnnnn/FirstLight-Zero`** (`reward.py`, `model.py`, `training_history.md`) | **Two-tier elixir overflow** (`0.0225` personal overflow after 4-elx grace + `0.075` unilateral overflow) cleanly prevents `@10` stalls without card-specific opening hacks; **`T=0.5` eval** gained `+32` Elo over argmax (`16/16` vs weak bot); whole-episode BPTT (`250ms` cadence). | Replace brittle `early_heavy_open` + `9.90` empty-board cliff with clean two-tier overflow/float shaping, and evaluate `T=0.5` alongside `det`! |
| **`Jaasssoooonnnnn/FirstLight_CR`** (`training.md`, `training_history.md`) | **Two-stage specialist regime** (strip card/placement shaping + fresh optimizer once habits stick); **stratified `30% focus / 40% weighted / 30% hard` deck buckets** instead of raw PFSP; `hp_point_weighted` King shaping. | Replace `PFSP(power=2.0, floor=0.05)` with **`30/40/30` stratified buckets** (or `power=1.0, floor>=0.25`) so hard-deck focus stops erasing `mortar/RG/golem` wins! |
| **`vegetableleaf/ClashAI`** (`rl_royale.yaml`, `reward_shaping.py`, `extrapolate.py`, `RESULTS.md`) | **Adaptive KL leash** steering `max(KL_gate, KL_card, KL_cell)` to `kl_target=0.10`; **residual critic** (`V_eff = Phi + scale*v_net`) + **`critic_warmup_updates` / `vf_trunk_grad: false`**; paired-seed `match_loo`; forward `extrapolate_ticks` over `20`-tick deploy delay. | Prevent `v21`-style drift/forgetting via an **adaptive KL leash** + **`frozen_bc_kl` / `Search` anchor retention**; stabilize critic when changing opponent mix via **`critic_warmup`** & `vf` trunk decoupling. |
| **`fabiospalla9-tech/RoyaleFish`** (`README.md`, `training/README.md`, `docs/new-models-november-2026.md`) | **High-ladder human replay IL** (`IL_Replay_1115` win/deck-filtered before self-play); **co-evolving specialist-vs-generalist league (`60/22/18%`)**; per-game ability press cap (`ICE_LIMIT` / `R_ICE_OVER`). | Add **replay BC / win-filtered `Everlight` IL** (`EQ` upsampled) to cure tactical drill deficits (`eq_finish`, `evo_cannon`), and preserve generalism via league/anchor diversity. |

---

## 5. Detailed RL & Policy Improvement Plan

### Track A (Primary): TPU `v5e-8` `v3.1 Z_2` + Neural `ExIt` ([phase3_tpu_v31_exit.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase3_tpu_v31_exit.yaml))
1. **Re-push `izyghk/royaleengine-tpu-v3-1-exit`** (already carrying commit `9c72a5a`'s `gymnasium/pettingzoo/orjson` fix) once TPU queue clears (`max_wall_minutes: 510.0`).
2. **Apply two lesson-driven safeguards before launching TPU long run:** replace `PFSP(power=2.0, floor=0.05)` with **`30/40/30` stratified Meta deck buckets** (or `floor >= 0.25, power=1.0`), and gate `_maybe_refresh_anchor` on **`w10_cln <= 0.02`** + **`det_eval_wait10_hard_gate: true`** so ExIt/self-play never freezes `@10` stalls.

### Track B (Next Kaggle T4 Round — `9.0h` / `540.0 min` Budget, `v22`)
At `v21`'s observed `68.55 sps` (`~9,573` steps/upd), **`540.0` min (`9.0h`) yields `~225–235` updates (`~2.15M–2.25M` steps)** after startup/eval overhead.

| Parameter / Component | `v20` | `v21` (Audited) | Proposed `v22` (`9.0h` T4 Round) |
|---|---|---|---|
| **Init / Resume Source** | `v19/ckpt_u280` + pool | `v20/ckpt_u200` + pool | **Warm-start weights + optimizer reset from `v21/best_det.pt` (`u225`, `1662.6` mir Elo, `0/0 w10_cln`)** *(or `50/50` weight soup `v21_u225 + v20_u200`)* — **NOT** raw `--resume` from `v21_u297` |
| **Wall Budget & Schedule** | `690.0 min` / `500` upd | `690.0 min` / `500` upd (`u297`) | **`max_wall_minutes: 540.0`** (already applied) + **`total_updates: 230`** so LR cosine completes cleanly in `9.0h` |
| **Wait@10 & Anchor Gate** | `hard_gate: true` / no `w10` anchor gate | `hard_gate: false` / no `w10` anchor gate | **`det_eval_wait10_hard_gate: true`** + **require `w10_cln <= 0.02` inside `_maybe_refresh_anchor`** |
| **KL Tether (`bc_kl` / `frozen_bc_kl`)** | `0.015→0.003` / `0.004` | `0.006→0.001` / **`0.0`** | Restore **`frozen_bc_kl_coef: 0.004`**, **`bc_kl_coef_start: 0.012 → 0.003`**, **`pin_slot: true`** (or ClashAI-style adaptive KL leash `kl_target=0.10`) |
| **Meta Deck Sampling (`Everlight`)** | Uniform (`off`) | `PFSP(power=2.0, floor=0.05)` | **`30/40/30` stratified focus/weighted/hard buckets** (or `PFSP(power=1.0, floor=0.25)`) + **`critic_warmup_updates: 10`** |
| **Elixir Shaping (`open` / `overflow`)** | `9.8/9.85` / `early_heavy=0.0` | `9.85/9.90` / `early_heavy=0.025` | **`FirstLight-Zero` two-tier overflow** (`0.0225` personal float + `0.075` unilateral) + **`lambda_early_heavy_open: 0.0`** |
| **Opponent Mix (`R/S/T0/D1/EL/SF`)** | `2/10/8/2/50/28` | `2/8/6/2/54/28` | **`2 / 12 / 8 / 2 / 48 / 28`** (re-anchor `Search` + `Teacher`) |
| **`Everlight` Ratio & `SIL` Quotas** | `el_prob=0.50` | `el_prob=0.35`, `eq=0.15` | `el_prob=0.45`, **`eq_quota=0.20, spell=0.35`**, periodic **filtered `bc_aux` refresh + low-NLL tactical drill replay** (`eq_finish`, `evo_cannon`, `barb_log`) |
| **Eval & Inference** | `argmax` (`det`) | `argmax` (`det`) | Keep `det` gate check + log **`T=0.5` sampled Meta eval** alongside `det` |

---

## 6. Decision: Continue Training vs. Start Fresh & Ordered Next Steps

| Option | Verdict | Rationale |
|---|---|---|
| **A. Plain `--resume` from `v21/latest.pt` (`u297`)** | **Reject** | Resumes a decayed LR (`3.39e-5`), poisoned `u250` anchor (`w10_cln=0.833`), degraded `Search/D0` generalism (`1515` mir Elo), and forgotten `EL` matchups (`-6 W→L`). |
| **B. Fresh `2.49M` T4 run from scratch (`SearchTeacher`) in `9.0h`** | **Reject for T4** | At `68.55 sps`, `9.0h` gives only `~2.2M` steps—spent re-learning Search/Mirror basics before reaching `Everlight` tactical mastery. |
| **C. Warm-start `v22` on T4 (`9.0h` / `540.0 min`) from `v21/best_det.pt` (`u225`)** | **Recommended for T4 (`v22`)** | Starts at `1662.6 mir Elo`, `83.3% Search`, `29.2% EL Meta det`, `0/0 w10_cln`, preserving `v21`'s `AB0`/spell/Mirror gains while resetting LR/anchor/PFSP/overflow in a clean `230`-update `9.0h` budget. |
| **D. Fresh `v3.1` `6.21M` `Z_2 + neural ExIt` on TPU `v5e-8`** | **Recommended PRIMARY** | `ExIt` + `8x` TPU batch + `Z_2` symmetry directly breaks the `2.49M` capacity ceiling, teaches the `self_cycle` branch via lookahead targets, and exits Kaggle T4 runtime limits. |

### Ordered Next Steps
1. **Done (Already Applied & Verified):** Set `max_wall_minutes: 540.0` (`9.0h`) for the next Kaggle T4 round across [phase2b_hog26_2p4m.yaml](file:///Users/issaccheung/Code/royaleengine/configs/phase2b_hog26_2p4m.yaml#L270), [train_royaleengine.py](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_kernel/train_royaleengine.py#L391-L392), [notebookf4964cd2cc.ipynb](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_kernel/notebookf4964cd2cc.ipynb#L400-L401), and [test_reward_and_ppo.py](file:///Users/issaccheung/Code/royaleengine/tests/test_reward_and_ppo.py#L1833).
2. **Primary Compute Path (TPU `v5e-8`):** Patch `v3.1` config (`phase3_tpu_v31_exit.yaml`) with `w10_cln <= 0.02` anchor gating + `30/40/30` stratified Meta deck buckets, verify/re-push `izyghk/royaleengine-tpu-v3-1-exit` with the `9c72a5a` `gymnasium` fix, and monitor until first HF checkpoint.
3. **Parallel `9.0h` T4 Path (`v22`, warm-started from `v21/best_det.pt`):**
   - Implement the `v22` safeguards (`det_eval_wait10_hard_gate: true` + `w10_cln <= 0.02` check in `_maybe_refresh_anchor`, `FirstLight-Zero` two-tier overflow / remove `early_heavy_open`, `30/40/30` stratified buckets or `PFSP floor >= 0.25, power=1.0`, restore `frozen_bc_kl_coef=0.004` / adaptive KL leash, `total_updates=230` matching `540.0` min, `T=0.5` Meta logging).
   - Warm-start from `v21/best_det.pt` (`u225`), revert `max_wall_minutes` back to `690.0` *after* the `9.0h` `v22` T4 round completes.
4. **Data & Eval Upgrade:** Build a curated high-skill replay / win-filtered `Everlight` `bc_aux` pack enriched for `EQ` finisher, `EvoCannon`, and `BarbLog` drills so both T4 `v22` and TPU `v3.1` lift tactical drill pass rate from `22/28 → >= 26/28`.
