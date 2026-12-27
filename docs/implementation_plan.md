# RoyaleEngine: Master Implementation Plan v2.1 (#1 Top Ladder & Super-Human Hog 2.6 EQ Without External Pro Replays — `EntitySpatialZ2Net`, Self-Generated Ghost Review, CRN Counterfactuals, Co-Evolving PSRO League, & Selective Real-Time Search across Tri-Pool `2× T4` + Offline `TPU v5e-8` + `Colab L4`)

**Last Updated:** 2026-12-27 *(v2.1 Audit-Verified Revision)*  
**Current Status:** **Phase 0, Phase 1 (`v1–v13`), & Phase 2A/2B (`v14–v25`) Completed & Audited** ([`v25`](kaggle_v25_audit_report.md), [`post_v24_project_audit_report.md`](post_v24_project_audit_report.md)); **Stale Dec 25 Kaggle TPU job cancelled; Phase A (`ObsEncoder` vectorization, batched `eval/rl_gate.py`, & hardened `search/rollout_search.py` v1.1) Verified & Committed on `phase-a`.** Ready for **Phase B (`EntitySpatialZ2Net` `v3.2`)**.
**Zero-Pro-Replay Operating Constraint:** External human pro replay datasets (`VanguardX101/IL_Replay`, `A1A2CV3/IL_Replay_1115`) are **not readily available** and are **never a prerequisite** for this roadmap (treated strictly as an optional future accelerator if ever acquired). Every stage below is **100% self-sufficient using `crforge`-native computation alone**.

---

## 1. Project Vision, Dual Goals & Feasibility Verdict

### 1.1 Dual End-Goals

1. **#1 Top Ladder & Super-Human Hog 2.6 EQ Bot** (`HogRider`, `Evo Firecracker`, `Evo Cannon`, `Skeletons`, `ElectroSpirit`, `Earthquake`, `BarbLog` [Barbarian Barrel], `MightyMiner`, `King_PrincessTowers`, avg 2.6 elixir) trained on a **\$0 marginal budget without requiring external pro replays**:
   * **Operational Strength Target:** Decisively surpass #1 Path of Legends / top-ladder human pros (including top Hog 2.6 EQ specialists) under **strictly fair Fog-of-War (`require_fair`) and Clash Royale's native 20-tick (1.0 s) deploy delay**, mastering 100+ meta matchups (including hard counters such as `Goblin Giant Sparky`, `MK Ram Rider`, `LavaLoon`, `Balloon Cycle`, `Splashyard`, `X-Bow 3.0`, `Log Bait`, `Royal Recruits`, and `3M Pump`) and all 4 tower troops (`Princess`, `Cannoneer`, `Dagger Duchess`, `Royal Chef`), while remaining architected for zero-rewrite generalization to Hero/dual-Champion decks and future balance patches / new cards.
2. **Chess.com-Style Clash Royale Evaluation Website & Playable Arena:** Powered by a **Stockfish-class super-human engine oracle**, players play live against the Hog 2.6 EQ bot or upload match replays (tick-exact `.replay.json` on Day 1; real ladder screen-recorded `.mp4` via Stage 2 Video-CV parser) and receive:
   * A calibrated **0–100% Win-Probability Eval Bar & Timeline** with an instant **"Fog-of-War (Fair) vs. God-View (`V_full`)" toggle**.
   * **CAPS-style 0–100 Accuracy Score** (overall + Single/Double/OT + Offense/Defense/Elixir Discipline/Cycle Control).
   * **CRN Reliability-Weighted Counterfactual Move Classification** (`!! / ★ / ?! / ? / ?? / Missed Win`) and blunder detection.
   * **Interactive 8–12s `crforge` Refutation & Best-Line Playback** on an 18×32 HTML5 Canvas 2D arena, plus one-click **"Practice From This Position"** live sparring from that exact tick.
   * **Zero-Hallucination LLM Coach** grounded strictly in deterministic JSON counterfactual diffs—and **every human win in the live Web Arena feeds directly back into `8×` Ghost Review & Exploiter training**.

### 1.2 Feasibility Verdict (Post-`v24` Empirical Status & v2.1 Zero-Pro-Replay Five-Pillar Upgrade)

Reaching **#1 top-ladder and super-human Hog 2.6 EQ strength** alongside a Chess.com-style evaluation platform on **\$0 marginal compute without external pro replays** is **verified viable**, built on five tightly integrated pillars:

1. **Tick-Exact Open-Source Simulator (`voonhous/crforge`, `17.456.261206/261210`):** Verified locally at **90.5k ticks/s (4 threads)** and **116.4k ticks/s (8 threads)** on M1 Air via zero-copy JPype/NumPy buffers, native `DeepCopy` state cloning at **101–136 µs/fork**, and **0 simulator faults across >120,000+ RL episodes (`v1–v24`, `31.9M+` Phase 2 steps)**.
2. **Vectorized `ObsEncoder v3.2` + `EntitySpatialZ2Net` (`~6.5M–10M`):** Exposes unused `Schema v4` combat/area fields (`E_STATE`, `E_ATTACK_MS`, `E_LOAD_MS`, `E_TARGET_X/Y`, `E_BUFF_0..2`, `F_CHARGED`, `F_BUILDING`, `E_TIME_LEFT_MS`, `E_RADIUS`, `H_ENEMY_PLAYS`), fair kinematic extrapolated threat rays for enemy launched spells where `crforge` masks `E_AIM_X/Y == -1`, a **2-layer Pre-Scatter Entity Self-Attention block (`N<=48` + 6 towers) → FP32 bilinear scatter**, **true 1×-FLOP Regular-Representation $\mathbb{Z}_2$ convs + lane-aware equivariant GRU `(h+, h-)`** (fixing `v3.1`'s GRU lane amnesia and even/odd nonlinearity bugs), FiLM dot-product spatial pointer (`1.0×` spatial grad), and a zero-init causal `MatchMemoryEncoder`.
3. **`crforge`-Native Zero-Pro-Replay Bootstrap & Ghost Review:** Uses local **`Everlight v15` (`yes-delay`, subprocess RPC)** + `SearchTeacher` inside `crforge` (`17.456`, zero desync) across 100+ meta decks & 4 tower troops to train **Clean-Room Generalist `B`** and **Specialist `A`** on offline `TPU v5e-8` BF16 shards—followed by **Self-Generated `8×` Ghost Review** on `A`'s *own lost `crforge` matches*, **Self-Mined Contrastive Lethal `EQ` Pairs**, and annealed geometric `DoctrinePrior` (`2 * spell_radius` anti-EQ spacing).
4. **Fast `2× T4` Co-Evolving Dual-League + PSRO Exploiters + Sparse CRN `cf_credit` + Zero-Tether `250 ms` Graduation:** Deleting `mirror_kl`, `track_mir`, and the 30-knob `bc_aux` patchwork while vectorizing `ObsEncoder` restores **`~150–200 sps`** on `2× T4`, powering `A` vs. `B` (60% hard-family ZPD PFSP + 5-axis style perturb) + fresh **Hard-Counter PSRO League Exploiters** + sparse `cf_credit` (`K=2..4`, Bayes shrinkage, zero spent-elixir penalty) → clean `250 ms` zero-tether graduation + offline `6–10s` TPU `ExIt` distillation.
5. **Selective Real-Time Search & Anti-Exploit Pro Mixing (`search/rollout_search.py`):** Event-triggered **3-forward 2-ply live search** (`<50 ms` GPU / `<200 ms` OCI ARM INT8 ONNX) + offline/tournament **Bayesian-Determinized PUCT with Regret-Matching / Quantal-Response mixing** over near-tied `Q`-values so #1 human pros cannot exploit deterministic habits.

### 1.3 Audit of Original 7 Implementation Ideas & Pinned Clean-Room Stack

| # | Original Idea | Current Status | Audited Verdict (`Phase 0` + `v1–v25` + v2.1 Audit) |
| :--- | :--- | :--- | :--- |
| **1** | **\$0 Stack:** M1 Air + Kaggle + Modal + OCI Free ARM + Colab Pro | **Role-Aligned Tri-Pool Compute** | **Kaggle `2× T4` (`30 h/wk`, `12h` cap):** Fast (`~150–200 sps`) online Co-Evolving RL League + sparse `cf_credit`. **Kaggle `TPU v5e-8` (`20 h/wk`, `128 GB` BF16, `9h` cap):** Dedicated **100% offline static-shape BF16 shard trainer** (zero JVM in XLA loop, single compile, `>80%` utilization) for `B`/`A` pretraining, Ghost-Review / `ExIt` distillation, & Video-CV. **Colab Pro (`100 CU/mo`, `L4` `24 GB BF16` ~1.8 CU/h):** Zero-queue `crforge` shard collection (`Everlight`, `8×` Ghost Review, `6–10s` `ExIt`), `v3.2` ablations, & Exploiter runs. **OCI ARM (`4 OCPUs`, `24 GB`):** 24/7 `rl_gate.py` + Live Web Arena. **Modal (`\$30/mo`):** Burst Game Review + Video-CV. |
| **2** | **Engine predicts best opponent response → replay largest 5–10s win-rate drop → LLM explains** | **Upgraded to `P_win` + CRN reliability** | Use detached calibrated **`P_win(s_obs)` BCE head** + `fork_fair_determinized` + **CRN reliability weighting** ($w = \Delta^2 / (\Delta^2 + \text{SE}^2)$, zero spent-elixir charge), separating `Observable` vs `Hidden-Info` blunders for deterministic JSON LLM coaching. |
| **3** | **Encode comprehensive card stats for new/unreleased cards** | **Hybrid `v3.2` Entity+Spatial** | 24 normalized `crforge` stats across **`154` deck-card rows** (`109` troops, `18` buildings, `27` spells + `109` evos, `113` heroes; [`card_stats.py`](../features/card_stats.py)) + 16-dim learned ID embedding + (`v3.2`) unused `Schema v4` combat/area fields + 2-layer Entity Attention → bilinear FP32 scatter + fair kinematic projectile rays. |
| **4** | **Use `voonhous/crforge` as the simulator** | **Verified (`0` faults)** | Sole authoritative physics engine (`17.456.261206` / `17.456.261210`). Native 20-tick play delay, 180° seat symmetry, `require_fair` FoW, post–Sept 29, 2025 Champions/Heroes, evolutions, and `DeepCopy` cloning. |
| **5** | **Small randomized delay before each bot play** | **Optional human-parity mode** | Native 20-tick (1.0 s) delay is always active; [`delay_wrapper.py`](../sim/delay_wrapper.py) (extra 3–7 tick / 150–350 ms human reaction jitter) stays **strictly optional** for human-reaction-matched benchmarking and web sparring, while **Uncapped Fair Super-Human Mode** runs with `delay_wrapper` OFF under strict `require_fair` FoW. |
| **6** | **MuMu Player + Root + memory reading on live ladder** | **Dropped & replaced** | Violates Supercell ToS and leaks hidden info. Replaced by offline `crforge` sparring vs `Everlight v15` (`yes-delay`), Clean-Room Generalist `B`, fresh PSRO Exploiters, expanded `micro_tests`, public `crforge` Web Arena vs **#1 / Top-200 human challengers**, and Stage 2 Video-CV replay upload. |
| **7** | **Modular, modifiable, evaluatable architecture** | **Verified & expanding** | Strictly separated packages behind YAML configs, pytest suites, atomic SHA-256 HF/R2 sync ([`checkpoint_sync.py`](../infra/checkpoint_sync.py)), paired cluster-bootstrap/McNemar `eval/rl_gate.py`, and 24/7 eval daemon ([`oci_eval_daemon.py`](../infra/oci_eval_daemon.py)). |

**Pinned Upstream Stack ([`SOURCES.md`](../third_party/SOURCES.md)):** Keep **`voonhous/crforge`** (`main` @ `983fe2225a092d24d41e5be51a4f12d998a67ea1`) as sole physics simulator. Reference **`FirstLight-Zero`** (`4fc9ebe`, Apache-2.0), **`FirstLight_CR`** (`4c82496` / `d29716d`, Apache-2.0, with `Everlight v15` `yes-delay` isolated behind subprocess RPC [`fl_royale_adapter.py`](../teachers/fl_royale_adapter.py)), **`ClashRoyaleAi`** (`ec28641`, MIT), and **`RoyaleFish`** (`706c5c9`, Apache-2.0, strictly offline) as architectural/training blueprints. Reference **`vegetableleaf/ClashAI`** (`96ad4be`, license `None`) **strictly as clean-room mathematical/statistical literature only (zero code or weight copying)**. External Parquet replay datasets (`VanguardX101/IL_Replay`, `A1A2CV3/IL_Replay_1115`) are **not readily available** and remain strictly optional future accelerators.

---

## 2. Empirical Audit (`v1–v25`), Cross-Bot Synthesis, & 17 Permanent Engineering Laws

### 2.1 Full `v1 → v13` Progression Summary (`642k` Smoke Validation Loop)

| Ver / Commit | Key Architecture & Training Changes | Hardware / Throughput / Span | Peak Gauntlet Elo (`det / sto / mir`) & `d=1` WR | Micro-Tests (`det / sto`) | Key Breakthrough & Remaining Failure Mode |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`v1–v2`** | Initial `546k` smoke; choice-only PG, decoupled entropy, hierarchical greedy, `gamma=0.999`, `beta_hp=0.20` | 1× T4 (`~497/s`, `1.02M` steps) | `61%` peak vs Random *(pre-Elo)* | — | Solved critic `EV` (`+0.97`) & greedy decoding, **but** `type_head` (`99×` > `slot_head`) starved spatial learning & `kl` spiked. |
| **`v3`** (`8ebf25b`) | Stage-balanced PPO (`pg_type=0.5, slot=1.0, tile=1.5`), CoordConv, rank-16 tile prior | 1× T4 (`2.05M` steps, `500` upd) | `55%` plateau vs Random | — | Fixed spatial gradient starvation (`H_tile: 5.45 → 1.12`), **but** pure RL stalled early. |
| **`v4`** (`c6a0eb4`) | Removed 6000-tick truncation, alternating openings, symmetrized spatial heads | 1× T4 (`2.06M` steps, `500` upd) | `0% / 0% / 0%` (`0/24` each) | `1 / 28` | Pure RL without BC collapsed to total greedy `WAIT` paralysis (`83–92%` ticks `@10` elixir). |
| **`v5`** (`b53b363`, [`v5`](kaggle_v5_audit_report.md)) | `SearchTeacher(d=0)` BC warm-start + BC-KL anchor, mirror augment, `decision_ticks=10` + `fast_chain=1`, mixed opps | 1× T4 (`249.5/s`, `2.09M`, `2.33h`) | `u50`: `50%` S / `75% sto` T0; `u500`: `33%` S / `46%` T0 | **`25/28` (`u50`)** → `21/28` (`u500`) | **BC+KL breakthrough** over `v4`, **but** `u50→u500` regressed (`26.4%` `@10` freeze, `EQ` extinct, `AB0` dup `38.7%`). |
| **`v6`** (`3ee44b5`, [`v6`](kaggle_v6_audit_report.md)) | **2× T4 DDP** (`257/s`), `opp_tier` one-hot + per-tier norm + `detach_v_obs`, `ab_cmd` dup mask, DeepSets slot head, `lambda_leak=0.10` | 2× T4 (`257.2/s`, `2.08M`, `2.18h`) | `1178.7 det / 1364.2 sto / 1129.2 mir` | `21/28 / 21/28` | Cured `@10` freeze (`0.0%`) & `AB0` dup (`0.0%`), **but** `HogRider` went extinct (`0/300` `det`) & `-37.5 pp` `det-vs-sto` gap. |
| **`v7`** (`8bb5ce6`, [`v7`](kaggle_v7_audit_report.md)) | **`encoder v3.0`** (`642k`, 15-class `ability_state`, DeepSets `enemy_seen`, 2-layer `v_obs`), `d1_prob=0.25`, one-sided `mirror_kl`, `slot_unif_kl=0.005` | 1× T4 (`138.6/s`, `3.16M`, `6.33h`) | `1400.8 det / 1420.9 sto` (`u420`); `1420.9 mir` (`u350`); `75–91.7% d1` | `22/28 / 23/28` | Halved `v_obs_loss`, restored `Hog`, made `det_mir` constructive, **but** Stage 6 (`bc_kl→0`) dropped `-115` Elo & `H_tile=3.31`. |
| **`v8`** (`189a79f`, [`v8`](kaggle_v8_audit_report.md)) | **2× T4 DDP** restored (`+32%`), AoE `Earthquake` `SearchTeacher` fix, `bc_kl_end=0.01`, `anchor_refresh=50` | 2× T4 (`183.0/s`, `3.14M`, `4.77h`) | `1442.3 det` (`u490`) / `1518.8 mir` (`u500`), `83.3% d1` | `23/28` (`u490`) → `20/28` (`u500`) | Cured Stage 6 collapse (`bc_init sto 26/28`), **but** forward `mirror_kl` blurred `tile_conv` (`H_tile=3.38`) & `EQ=0/300` `det`. |
| **`v9`** (`e7442e9`, [`v9`](kaggle_v9_audit_report.md)) | `mirror_kl` switched to `logit_mse`, `slot_logit_l2=0.002`, expanded BC (`300` raw eps, `12` ep → `bc_init 25/28`) | 2× T4 (`168.9/s`, `3.17M`, `5.21h`) | `1382.0 det / 1518.8 mir` (`u480`), `91.7% d1` | `20/28 / 20/28` | Cured spatial blur (`H_tile=1.79`), **but** `mb_stride=2` skipped `mb_idx=1` (`mir_tv=0.282`), `4` refreshes erased `93.8%` `bc_init`, `EQ=0`. |
| **`v10`** (`700e3f9`, [`v10`](kaggle_v10_audit_report.md)) | `mb_stride=1`, `frozen_bc_kl=0.015`, `anchor_refresh_ema=0.85 @ 100`, `300` upd (`beta_hp=0.40`) | 2× T4 (`164.4/s`, `1.89M`, `3.20h`) | **`1518.8 det / 1518.8 mir`** (`u290`), **`12–0 (100%)` `d1` `mir`** (`u300`) | `22/28 / 22/28` | Hit **`0.0` Elo `det-vs-mir` parity**, restored `Cannon`/`Hog`, **but** `EQ=0`/`Log=4` by `u300`, `det-vs-sto` `+101..155` Elo, `EV=0.77`. |
| **`v11`** (`574561a`, [`v11`](kaggle_v11_audit_report.md)) | `peak_weight=0.5` mirror MSE, unannealed `3× PLAY` `bc_aux` (`0.05`), `beta_hp=0.35`, `det_eval_eps=24` | 2× T4 (`158.5/s`, `1.89M`, `3.31h`) | `1465.4 det / 1315.2 sto / 1490.8 mir` (`u75`), `91.7% d1` | **`24/28 / 24/28`** (`u210`) | Restored `EV=0.92`, `EQ=34/300`, `Log=30/300`, **but** `peak_weight=0.5` blurred `H_tile=2.72–3.16` & biased `bc_aux` caused low-elixir spam (`2.58–2.74`). |
| **`v12`** (`442b4e1`, [`v12`](kaggle_v12_audit_report.md)) | Attenuated mirror MSE (`peak=0.10, tile_w=0.30`; Stage 0 `0.015/0.25`), de-biased annealed `bc_aux` (`type_w=0.0`, `burn_in=8`, `0.030→0.008`, `int=2`) | 2× T4 (`165.3/s`, `1.90M`, `3.20h`) | `1490.8 det / 1442.3 sto / 1518.8 mir`, `91.7% d1` | `20/28 / 23/28` | Restored crisp `H_tile=1.47–1.88`, `4.2 pp` gap, swept `v8–v11` H2H, **but** `12.5×` weaker `bc_aux` + unpinned `u200` refresh collapsed `EQ=0`/`Hog=6`. |
| **`v13`** (`960bcdb`, [`v13`](kaggle_v13_audit_report.md)) | Restored `bc_aux` (`0.045→0.025`, `int=1`, added `Hog` `2×` to shared bucket), `pin_slot=True`, `fbc_kl=0.025`, `mir_tl_w=0.40` | 2× T4 (`167.4/s`, `1.89M`, `3.14h`) | **`1631.0 mir`** (`u240`), **`1550.6 sto / 1490.8 det`** (`u290`), `91.7% d1` | `23/28` (`u125`), `21/28 det / 22/28 sto` (`u300`) | **All-time smoke WR (`71.62%`) & Elo (`1631.0`), `0.0 pp` Scripted gap, cured `Hog=40/300` & `AB0=26`, beat `v8–v12` H2H**, **but** `Hog` squeezed spells (`EQ=1/Log=0` `det`), `lr_end=1e-4` oscillated `±90` Elo. |

### 2.2 Full `v14 → v24` (+ `v25`) Phase 2A/2B Progression Summary (`2.51–2.53M` Backbone A on `2× T4`)

| Ver / Report | Key Changes | Steps / `sps` / Span | Gauntlet Elo (`det / mir`) | `EL v15` Meta (`det / mir`) | `EL v15` Mirror (`det / mir`) | Drills | Key Outcome & Lesson |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`v14`** ([`v14`](kaggle_v14_audit_report.md)) | `2.51M` Ph2A promotion, stratified `bc_aux`, `P_win`, `Everlight` Ph2 launch | `2.82M` / `113.3/s` / `6.92h` | `1490.8 det` | `33.3%` *(u275)* | — | `24/28` | First `Everlight` win; crashed at `u300` (`os.fork` + `model_subcell_offset`). |
| **`v14b`** ([`v14b`](kaggle_v14b_audit_report.md)) | Pre-JVM `Everlight` + `model_subcell_offset`, `35% EL`, resume `u276–599` | `2.83M` / `~83/s` / `~9.5h` | `1568.2 raw` / `1465.4 sto` | `20.8%` / `16.7%` | `29.2% det` | `22/28` | `Everlight` stable (`0` faults); `self_snapshot` OOD decks & negative slot drift. |
| **`v15`** ([`v15`](kaggle_v15_audit_report.md)) | `HOG_26_EQ` `self_snapshot` isolation, `slot_mean_l2`, global adv norm | `2.77M` / `80.9/s` / `9.51h` | `1650.3 det` / `1580.9` | `12.5%` / `8.3%` | `37.5% det` | `22/28` | `1650.3` Elo; global norm centered on `90%` WAIT spiked `pg_loss` `20×`. |
| **`v16`** ([`v16`](kaggle_v16_audit_report.md)) | Stage-centered adv norm, online `SIL`, `best_el` | `2.54M` / `74.2/s` / `9.51h` | `1535.7` / `1557.5` | `20.8%` (`29.2% u225`) | `12.5%` (`41.7% u100`) | `21/28` | Cured adv spikes; noisy unfiltered `SIL` + `0`-spell `d1` `bc_aux` hurt spells. |
| **`v17`** ([`v17`](kaggle_v17_audit_report.md)) | Gated AWR-`SIL`, spell-rich `bc_aux`, `v15/v16` soup | `2.58M` / `75.3/s` / `9.52h` | `1606.6` / `1580.9` | `37.5%` (`45.8% raw`) | `41.7% det` | `24/28` | First `45.8% raw` Meta; `win_ok=False` centering bug spiked `pg_type`. |
| **`v18`** ([`v18`](kaggle_v18_audit_report.md)) | Fixed `win_ok=False` centering (`0/350` pos `pg`), `EMA 0.985`, `350u` | `3.32M` / `70.3/s` / `13.11h` | `1606.6` / `1666.7` | `41.7% det` / `33.3% mir` | `33.3%` (`41.7% u300`) | `22/24/22` | Strong `u350_ema`; `85–97%` `@10` freeze blocked all `best_*` saves. |
| **`v19`** ([`v19`](kaggle_v19_audit_report.md)) | `@10` standoff fix (`hew=0.03, hi_margin=0.10`), unblocked `best_*`, `48% EL` | `2.65M` / `63.9/s` / `11.54h` | `1606.6` / `1634.9` | `25.0%` (`33.3% sto`) | **`62.5% u50` / `50.0%`** | `24/28` | Cured `@10` (`0/0` clean); `sto>det>mir` inversion; `EL SIL EQ=3.5%`. |
| **`v20`** ([`v20`](kaggle_v20_audit_report.md)) | Factored mirror avg, `el_relabel`, `sil_spell_quota=0.25` | `2.65M` / `63.9/s` / `11.50h` | `1580.9` / **`1872.4 mir`** | `16.7%` (`33.3% u200`) | `20.8%` (`33.3% u100`) | `22/28` | **`1872.4` Elo (`mir`)**; `d1` `el_relabel` poisoned `AB0` & `EQ`. |
| **`v21`** ([`v21`](kaggle_v21_audit_report.md)) | `SelfCycleTracker`, Meta PFSP, `eq_quota=0.15`, `el_relabel=0`, TPU `v3.1` | `2.84M` / `68.6/s` / `11.52h` | `1606.6` / `1662.6` | `20.8%` / `33.3%` | `45.8% det` | `22/22/23` | `SelfCycle` live; unpinned `w10` refresh froze `@10`; `gamma=2` PFSP overfit 5 decks. |
| **`v22`** ([`v22`](kaggle_v22_audit_report.md)) | Stratified `30/40/30` PFSP, `T=0.5` eval, `el_win` `bc_aux`, `ada_kl` | `2.06M` / `63.5/s` / `9.01h` | `1606.6` / `1634.9` | `37.5%` *(hp_off)* | **`50.0%`** *(hp_off)* | `21/20/21` | `18` `1e7` `AB0` `bc_aux` spikes & `ada_mult=4.0` lock-in. |
| **`v23`** ([`v23`](kaggle_v23_audit_report.md)) | Legality-masked `bc_aux`, `w10` `n>=20` gate, `hand_pending` wakeup | `2.48M` / `59.7/s` / `11.54h` | **`1746.7 det`** / `1580.9` | `41.7%` *(hp_off)* / `25%` *(on)* | `33.3%` (`50% u200`) | `22/29` | `0` spikes; `hand_pending` wakeup tripled chaining (`27%`) & `EQ=0`. |
| **`v24`** ([`v24`](kaggle_v24_audit_report.md)) | Disabled `hp_wake`, separated drill norm, `eq_w=4.5`, `60% EL` focus | `2.39M` / `58.6/s` / `11.30h` | `1557.5` / `1580.9` | `29.2% det` / **`50.0% mir`** | `37.5% det` / **`50.0% mir`** | **`24/29`** (`25 mir`) | **`50.0% mir` Meta & Mirror**; `-20.8 pp` mirror gap & `0/182` high Cannons. |
| **`v25`** (`c6d9084`) | `build_is_eq_lut` fix, `drill_tile_w=0.50`, paired drill mirror, ZPD PFSP, `48g` eval | *committed* | *pending* | *pending* | *pending* | *pending* | Final `v3.0` T4 bridge while Phase A–B upgrades land. |

### 2.3 Cross-Bot Synthesis Summary (Clean-Room Solutions to RoyaleEngine Blockers)

| Source Project | Key Empirical Breakthrough | Adopted Into RoyaleEngine v2.1 *(Adapted for Zero Pro Replays)* |
| :--- | :--- | :--- |
| **`FirstLight-Zero`** (`1.17M` → `97.5%` vs `16.8M Everlight`) | Bilinear FP32 scatter, FiLM + dot-product spatial pointer (`0.01×` init, `1.0×` grad), chunked CNN checkpointing + whole-episode BPTT, `1,024`-ep updates, **`T=1.0` ZPD self-play**, `250 ms` cadence, `T=0.5` BT eval sweep | `ObsEncoder v3.2` bilinear scatter (`features/encoder.py`), spatial pointer (`models/action_heads.py`), chunked CNN BPTT, `rollout_accum=3`, **`T=1.0` clean PPO**, `250 ms` Phase D, BT temperature sweep *(+ pre-scatter Entity Attention for 100+ decks)* |
| **`FirstLight_CR`** (`V4` `17.4M`, `Everlight v15`) | Two-stage specialist graduation (`shaped/IL` → `pure outcomes`, optimizer reset), opponent `c/g` activity audit, **trunk skips**, **fp32 LSTM + fp32 location head** | Mandatory Phase D tether severance (`bc_kl=frozen=aux=doctrine=alpha=0.0`), `c/g` audit in `eval/rl_gate.py`, trunk skips, fp32 core/pointer *(exclude 0-delay `hog26-spec2` from parity gates)* |
| **`vegetableleaf/ClashAI`** *(clean-room concepts only)* | Triggered CRN counterfactual branching (`cf_credit`) w/ Bayes shrinkage & zero spent-elixir charge, `V_eff = Φ + s·v_net`, **fair projectile ray kinematics**, 128-event 10s-outcome memory, annealed geometric doctrine priors, 5-axis style perturb, paired cluster-bootstrap/McNemar gate | `training/cf_credit.py`, residual critic (`models/critic.py`), fair projectile rays + `features/match_memory.py`, `sim/doctrine.py`, `eval/rl_gate.py`, 4-point tower-anchored CV homography |
| **`fabiospalla9-tech/RoyaleFish`** (`12.67M` Transformer) | **`8×` Ghost Review on lost matches**, contrastive OT spell finishes (`38%→78%`), co-evolving `A` vs `B` dual-league (`60%` hard family), whole-match play history, strict `requires_grad_` critic warmup | **Self-generated `8×` Ghost Review on `A`'s own lost `crforge` matches** (`training/ghost_review.py`), self-mined contrastive `EQ` pairs, `training/league.py`, strict `requires_grad_` critic warmup *(zero pro replays required)* |

### 2.4 Seventeen Permanent Engineering Laws (`v1–v25` + v2.1 Audit)

1. **Zero-Pro-Replay Self-Sufficient Bootstrap & Ghost Review (`Phase B`):** Pure RL from scratch collapses (`v4`), while `SearchTeacher(h<=60)` caps macro (`0/182` high Cannons). Because external pro replays (`IL_Replay_1115`/`IL_Replay`) are not readily available, bootstrap Clean-Room Generalist `B` and Specialist `A` via `crforge`-native `Everlight v15` (subprocess RPC) + `SearchTeacher` distillation across 100+ decks & 4 tower troops, followed by **Self-Generated `8×` Ghost Review** on `A`'s own lost matches + **Self-Mined Contrastive `EQ` Pairs** + `FirstLight-Zero` self-play. *(Treat external pro replays strictly as an optional future accelerator requiring an opening-hand deal solver + `Hand.rearrange()`.)*
2. **Choice-Only Stage-Balanced PPO + Per-Tier Normalization (`v3–v6`, `v18`):** Mask forced-`WAIT` ticks from `pg_loss`, advantage normalization, and KL checks; center/scale advantages strictly per `opp_tier` (including `win_ok=False` tiers).
3. **Clean `T=1.0` PPO Ratios & Train/Eval Alignment (`v24`, `FirstLight-Zero`):** Keep `id_dropout_p=0.0` during PPO, `inactivity_mode="none"`, `hand_pending_wakeup=False`, and **clean `T=1.0` in PPO** (never sample rollouts at `T_tile=0.45` against untempered `T=1.0` PPO ratios); lift training WR via ZPD league self-play (`~45–55%` WR) and `1.0×` spatial grad.
4. **Residual Potential Critic ($V_{\text{eff}}$) + Detached `V_obs` + Calibrated `P_win` (`v6–v14`, `ClashAI`):** Parameterize $V_{\text{eff}} = \alpha\beta\Phi + s_v V_{\text{net}}$ (preferring `hp_point_weighted` + stronger `min(L,R)` tiebreaker weighting over split-lane HP potential), freeze actor/trunk with `requires_grad_(False)` during critic warmup, and train detached `P_win(s_obs)` via BCE.
5. **Never Use Short-Horizon `SearchTeacher(h<=60)` Relabeling or Unfiltered `SIL` (`v16`, `v20`, `v23`):** Replace with **Self-Generated `8×` Ghost Review**, **sparse CRN `cf_credit`**, and **offline `6–10s` (`120–160`-tick) Neural `ExIt`**.
6. **Sever All Imitation & Card-Rule Tethers Before Final Mastery (`FirstLight_CR` `spec2` Law):** Anneal `bc_kl = frozen_bc_kl = bc_aux = doctrine_frac = alpha_stage = 0.0` after an optimizer reset in Phase D so nothing caps super-human play.
7. **1×-FLOP Regular-Representation $\mathbb{Z}_2$ Convs + Lane-Aware Equivariant GRU `(h+, h-)` (`B3` Fix):** Never use even/odd (`-x`) channels (broken by `SiLU`/`GroupNorm`/`amax`) or `v3.1`'s lane-amnesic `nhx_orig == nhx_mir` averaging; use paired regular-representation channels `(x+, x-)` swapped on reflection via block kernel $W_{\text{reg}}$ (`1×` FLOPs, `mir_tv == 0.0000`) + lane-aware equivariant GRU `(h+, h-)`.
8. **2-Layer Pre-Scatter Entity Self-Attention + Bilinear FP32 Scatter + Fair Projectile Kinematics (`B1` Fix):** Read `Schema v4`'s unused combat/area fields (`E_STATE`, `E_ATTACK_MS`, `E_LOAD_MS`, `E_TARGET_X/Y`, `E_BUFFS`, `F_CHARGED`, `F_BUILDING`, `E_TIME_LEFT_MS`, `E_RADIUS`, `H_ENEMY_PLAYS`); use `E_AIM_X/Y` where legal and **fairly extrapolate landing rays from `(x, y, dx, dy)` when `E_AIM_X == -1`** (`LadderEnv.java:2706-2713`); run 2-layer Entity Attention (`N<=48` + 6 towers) before FP32 bilinear scatter.
9. **Unthrottled `1.0×` Spatial Query-Key Pointer + FP32 Core/Pointer + Geometric `DoctrinePrior` (`B2` Fix):** Remove `spatial_grad_scale=0.40`, keep GRU & location pointer in FP32 under autocast (`FirstLight_CR` V4 rule), and mix an annealed `sim/doctrine.py` prior (`2 * spell_radius` anti-EQ zones, `0.20 → 0.0`).
10. **Whole-Episode / Long BPTT (`seq_len >= 128`) + Zero-Init `MatchMemoryEncoder` (`B5` Fix):** Row-chunked CNN activation checkpointing unlocks `seq_len=128+` in `15 GB` T4 VRAM; attach a zero-init 64–128 causal event + 10s-outcome memory module once base `v3.2` passes parity.
11. **Large Accumulated PPO Updates (`30k–60k` Choice Frames/Update) + Fast Vectorized `ObsEncoder` (`B4` Fix):** Vectorize `ObsEncoder`'s Python entity loop, eliminate the `4×` rollout forward passes, and use `rollout_accum=3` on `2× T4` (`~150–200 sps`).
12. **Zero-Cost-of-Elixir Branch Scoring (`ClashAI` Law):** Never subtract spent elixir from counterfactual leaf evaluations; score strictly by terminal outcome or horizon $P_{\text{win}}/V_{\text{eff}}$.
13. **ZPD PFSP, 5-Axis Opponent Perturbation, Fresh PSRO Exploiters, & Activity Audits (`v24`, `ClashAI`, `FirstLight_CR`):** Never focus on `0%`-WR brick walls (`pfsp_floor >= 0.35`, `focus_min_wr >= 0.10`); co-train `A` against Clean-Room `B` + 5-axis style perturbations + **fresh PSRO Hard-Counter Exploiters**; audit opponent `c/g` activity in `rl_gate.py`.
14. **Offline Static-Shape `TPU v5e-8` BF16 Routing (`B7` Fix):** Dedicate `TPU v5e-8` strictly to **100% offline BF16 shard training** (zero JVM/JPype in XLA loop, single compile, `>80%` utilization); generate all `crforge` shards on `Colab L4` / `2× T4` (fixing `tpu_exit_trainer.py`'s leaf `hx`, `reset_trackers()`, and `40`-tick horizon bugs).
15. **250 ms Time-Invariant Discounting + BT Sweep + Anti-Exploit Mixing (`FirstLight-Zero`):** At `decision_ticks=5` (250 ms), use time-invariant **`gamma=0.9990 → 0.9997–0.9998`** (not `0.998`, which collapses to `0.237` over 3 min!), sweep `(T_type, T_slot, T_tile)` via Bradley-Terry, and apply **Quantal-Response / Regret-Matching mixing** over near-tied `Q`-values against #1 human pros.
16. **Statistically Powered Promotion Gates (`eval/rl_gate.py`):** Replace `24g–48g` gates with `>= 150`-game paired cluster-bootstrap CIs, exact McNemar `p`, `plays_per_min` ratio (`0.8–1.2×`), and opponent `c/g` checks; exclude 0-delay `hog26-specialist2` from parity gates.
17. **Selective 3-Forward 2-Ply Live Search + Full PUCT Offline/Tournament Search (`search/rollout_search.py`):** Skip trivial `WAIT` ticks; use 3 batched NN calls + `5–6s` Java settle for real-time (`<50 ms` GPU / `<200 ms` OCI ARM INT8) and full Bayesian-determinized PUCT for offline `ExIt`, Game Review, and #1 pro matches.

---

## 3. Tri-Pool Compute & High-Throughput Architecture (`2× T4` + Offline `TPU v5e-8` + `Colab Pro L4`)

### 3.1 `2× NVIDIA T4` (`30 h/wk`, `12h` Cap / `max_wall_minutes: 690`) — Fast Online Dual-League RL

* **Compute Envelope:** `2 × 15.0 GB` VRAM (`30.0 GB` total), FP16 Tensor Cores (`GradScaler`, FP32 GRU + FP32 location head + FP32 `_masked_log_softmax`, `expandable_segments:True`), `4` host vCPUs.
* **v2.1 Throughput & VRAM Upgrades (`58.6 sps → ~150–200 sps`):**
  1. **Vectorized `ObsEncoder` + 1×-FLOP Regular-Rep $\mathbb{Z}_2$:** Deletes `mirror_kl`, `track_mir`, and Python entity loops (`~45–55%` trunk FLOPs & CPU time saved).
  2. **Drop Redundant Live Rollout Copies:** Stop running 4 forward passes per rollout step (`ppo_learner.py:4590-4655`); compute any early-stage KL on sequence batches or zero it cleanly in Phase D.
  3. **Row-Chunked CNN Checkpointing + `rollout_accum=3`:** Unlocks `seq_len=128` (`64s` at 500 ms / `32s` at 250 ms) and `~30k–50k` choice frames/update inside `~8–10 GB / 15.0 GB` VRAM.

### 3.2 `TPU v5e-8` (`20 h/wk`, `9h` Cap) — 100% Offline Static-Shape `BF16` Shard Trainer

* **Hardware Envelope:** `8 × 16 GB = 128 GB` native `BF16` HBM (`~1.57 PFLOPs BF16`), `400 GB/s` ICI.
* **v2.1 Architecture Fix:** Never run interactive JPype/`crforge` collectors or host-CPU `6M` inference inside the TPU training loop (`tpu_exit_trainer.py` idled all 8 chips `>80%` of wall time). Instead, stream pre-generated static-shape `.pt`/`.npz` shards from HF Hub/disk directly into one persistent `torch_xla` `BF16` process (zero JVM, single HLO compile per 8h session, `>80%` TPU utilization) for:
  - **Clean-Room Generalist `B` (`~9M–12M`) & Specialist `A` pretraining** (`Everlight` + `SearchTeacher` `crforge` shards).
  - **Offline `8×` Ghost-Review & `6–10s` Neural `ExIt` distillation shards** (generated on Colab `L4` / `2× T4`).
  - **Stage 2 Video-CV detector training**.

### 3.3 `Google Colab Pro` (`100 CU/mo` Active Zero-Queue Pool)

* **Role (`L4` `24 GB BF16`, `8–12` vCPUs, `~1.8 CU/h` = `~55 L4h/mo`):**
  1. **Zero-Pro-Replay Data Engine:** Run `8–12` vCPU `crforge` collectors with local GPU-batched `Everlight v15` (`yes-delay`, subprocess RPC) across 100+ decks & 4 tower troops, `8×` Ghost Review on `A`'s lost matches, and `6–10s` (`120–160`-tick) neural `ExIt` shard generation.
  2. **Rapid `EntitySpatialZ2Net` (`v3.2`) Ablations & Fresh PSRO Exploiter Runs:** Validate each Phase B/C module in `1–3h` loops before multi-session Kaggle scaling.

### 3.4 Tri-Pool Workload Routing & Compute Budget

| Phase / Workload | Primary Pool | Secondary / Fallback | Model & Batch | Compute Allocation | Primary Output & Gate (`rl_gate.py`, `>= 150g`) |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Phase A: `v25` Bridge + Vectorized `ObsEncoder` + `rl_gate.py` + `rollout_search.py` v1** | **`2× T4`** (`v25`) + **Local/OCI** | **`Colab L4`** | `2.53M v3.0` (`v25`) + selective 3-fwd 2-ply search | `1` T4 sess (`11.5h`) | `v24`/`v25` + search **`>= 62%+` vs `Everlight v15`**, `<50 ms` GPU / `<200 ms` OCI ARM |
| **Phase B1: `EntitySpatialZ2Net` (`v3.2`) + `crforge`-Native `Everlight` / `SearchTeacher` Shards** | **`Colab L4`** (collect) → **`TPU v5e-8`** (train) | **`Colab L4`** (train fallback) | `6.5–12M` `v3.2` (`EntityAttn` + `1× Regular-Z2` + `GRU(h+,h-)`) | `10 L4h` + `1–2` TPU sess | `mir_tv == 0.0000` (lane memory preserved); `B >= 55%` vs `EL`; `A >= 55–60%` vs `EL` |
| **Phase B2: Self-Generated `8×` Ghost Review + Contrastive `EQ` Shards (Zero Pro Replays)** | **`Colab L4`** (8× replay) → **`TPU v5e-8`** | **`Colab L4`** | `1k–3k` lost `crforge` matches × `8×` + `DoctrinePrior` | `8 L4h` + `1` TPU sess | `A >= 62–68%` vs `EL`, `>= 25%` high anti-EQ Cannons, `>= 75%` OT lethal `EQ` |
| **Phase C: Fast Co-Evolving Dual-League (`A` vs `B` + Exploiters) + Sparse CRN `cf_credit`** | **`2× T4`** (`A` League) + **`Colab L4`** (Exploiters) | **`Colab L4/A100`** | `~150–200 sps`, `seq=128`, `rollout_accum=3`, zero-init `MatchMemory` | `4–6` T4 sess + `15 L4h` | Raw `A >= 78%` vs `EL`, `30/32` drills, verified `cf_credit` ablation lift |
| **Phase D: `250 ms` Zero-Tether Graduation + Offline `6–10s` Neural `ExIt` + Pro Search** | **`2× T4`** (`250 ms` RL) + **`TPU v5e-8`** (`ExIt`) | **`Colab L4`** (collect) | `decision_ticks=5`, `gamma=.9997`, `tether=0.0`, BT + Quantal PUCT | `3–4` T4 sess + `2` TPU sess | Raw `A >= 88–92%` vs `EL`, `>= 50%` vs fresh Exploiters; Search `>= 95%` vs `EL` |
| **Phase E: Live Web Arena + Human-Win Flywheel + CRN Game Review + Video-CV** | **`OCI ARM`** (`24/7`) + **`Modal`** (`\$30/mo`) | **`TPU v5e-8`** *(CV train)* | `A` + selective/PUCT search + 4-pt Homography CV | `1` TPU sess + `\$0` OCI/Modal | **`>= 70%+` vs Top-200 / #1 human pros** (`crforge` fair FoW); live human losses → `8×` Ghost Review |

### 3.5 Full \$0/Pro Storage & Hosting Ecosystem

| Resource | Allocation | Exact Role | Hard Rules & Guardrails |
| :--- | :--- | :--- | :--- |
| **M1 MacBook Air** | Local (`8 cores, 8 GB`) | Dev, pytest, `micro_tests`, vectorized `ObsEncoder` & `rollout_search` latency profiling, `5`-upd smoke checks. | Use `.venv/bin/python` (3.12.3) + JDK 21 ([`jvm_utils.py`](../sim/jvm_utils.py)). |
| **Kaggle `2× T4` & `TPU v5e-8`** | `30 h/wk` + `20 h/wk` | Fast online Co-Evolving RL League (`T4`) & **100% offline static-shape `BF16` shard trainer (`TPU`)**. | Sync every `15–20 min` via [`checkpoint_sync.py`](../infra/checkpoint_sync.py); `max_wall_minutes: 690` (`T4`) / `480–510` (`TPU`); zero JVM on TPU. |
| **Google Colab Pro** | `100 CU/mo` | Active `L4` (`24 GB BF16`, `~1.8 CU/h`) `crforge` shard generation (`Everlight`, `8×` Ghost Review, `6–10s` `ExIt`), `v3.2` ablations, & Exploiters. | **Never burn CUs on T4.** Cap single jobs with HF sync every `15 min`. |
| **Oracle Always Free ARM** | `4 OCPUs, 24 GB RAM` (24/7) | 24/7 [`oci_eval_daemon.py`](../infra/oci_eval_daemon.py) (`rl_gate.py`) + FastAPI/WebSocket Live `crforge` Arena + SQLite. | Serve ONNX INT8 / PyTorch CPU (`~20–40 ms/step`) + selective 3-forward search (`<200 ms`). |
| **Modal + HF Hub + R2/Pages** | `\$30/mo` + Free tiers | Modal bursts 2-ply Game Review (`<20s/match`) & `.mp4` Video-CV; HF Hub stores `.pt`/shards; R2/Pages serves replays & Next.js UI. | Retention pruning (`latest`, `best_det`, top-`K`, milestones). |

---

## 4. Super-Human Technical Architecture Specification v2.1

### 4.1 Deck Mechanics, Expanded 100+ Meta-Deck Census & 4 Tower Troops (`sim/deck_pool.py`)

* **Target Deck ([`deck_pool.py`](../sim/deck_pool.py)):** `HogRider`, `Firecracker` (`SLOT_EVOLUTION=1`), `Cannon` (`SLOT_EVOLUTION=1`), `Skeletons`, `ElectroSpirit`, `Earthquake`, `BarbLog`, `MightyMiner` (`King_PrincessTowers`).
* **Verified `crforge` `17.456` Card Universe:** `crforge` `17.456` holds **`154` base deck-card rows** (`109` troops, `18` buildings, `27` spells) plus `109` evolution and `113` hero form rows (`card_stats.py` reads 24 normalized stats across the full active vocabulary).
* **Post–Sept 29, 2025 Rules (Verified in `crforge`):** Standard 4-card cycle for all cards (no 3-card Champion cycle), simultaneous multi-Champion copies with `ability_unit` retargeting strictly to the newest deployed copy, and `ABILITY_SLOTS = 2`.
* **Expanded Meta Census (`25 → 100–180+` Decks) & 4 Tower Troops:** Without external pro replays, expand `META_OPPONENT_DECKS` from `25` to **`100–180+` competitive archetype variants** built directly over `crforge`-verified `154`-card tables and `FirstLight_CR` competitive meta templates (covering `beatdown`, `bridge_spam`, `bait`, `siege`, `cycle`, `graveyard`, `air_lava_loon`, `recruits_split`, Champion/Hero variants, and Evo permutations), paired with all 4 tower troops (`King_PrincessTowers`, `King_CannonTowers`, `King_KnifeTowers`, `King_ChefTowers`).

### 4.2 Decision Cadence, Clean `T=1.0` PPO, Time-Invariant Discounting & Anti-Exploit Mixing

* **Phase A–C (`decision_ticks=10` [500 ms] + `fast_chain_ticks=1` [50 ms], `max_fast_chain=3`):** `hand_pending_wakeup=False` permanently.
* **Phase D (`decision_ticks=5` [250 ms], `fast_chain_ticks=1`):** Halves reaction lag against `GoblinBarrel`, `HogRider`, `Miner`, and prediction spells (`FirstLight-Zero`/`FirstLight_CR` cadence). **Time-Invariant Discounting:** Scale `gamma` cleanly with step duration (`gamma_per_sec = 0.996` → `0.998` at `500 ms`, **`0.9990 → 0.9997–0.9998` at `250 ms`**; leaving `gamma=0.998` at `250 ms` decays 3-minute outcomes to $0.998^{720} = 0.237$).
* **Tiebreaker-Aware Potential (`hp_point_weighted`):** Upgrade `tower_hp_potential` in [`reward.py`](../training/reward.py) to weight `min(own_L, own_R)` and `min(enemy_L, enemy_R)` strongly during late/OT states (`FirstLight_CR` V4 `hp_point_weighted` lesson—preventing split-lane damage padding that loses real OT tiebreakers), then anneal `alpha_stage → 0.0` in Phase D.
* **Clean `T=1.0` PPO + BT Sweep + Anti-Exploit Pro Mixing:** Train PPO at **`T=1.0`** inside ZPD leagues (`~45–55%` WR; never mismatch `T_tile=0.45` against `T=1.0` PPO ratios). Run post-training **Bradley-Terry temperature sweeps (`T ∈ {0.0, 0.35, 0.50}`)** and, against human pros, use **Quantal-Response / Regret-Matching mixing** over near-tied `Q`-values in `rollout_search.py` so top pros cannot read and pre-spell deterministic openings or Cannon tiles.

### 4.3 Vectorized `ObsEncoder v3.2` (Unused `Schema v4` Fields + Fair Projectile Rays + `MatchMemory`)

Upgrades [`features/encoder.py`](../features/encoder.py) (`v3.0`/`v3.1`) while preserving strict `require_fair` FoW isolation:

1. **Vectorized NumPy/Numba Packing:** Replace the `for b / for i` Python entity loop ([`encoder.py:622-756`](../features/encoder.py#L622-L756)) with vectorized NumPy masking/scatter (`1.5–2×` faster RL, eval, and search).
2. **Expose Unused `crforge` `Schema v4` Combat & Play Fields:**
   - Extract per-entity `E_STATE` (17 states: attacking/dashing/jumping/deploying/casting), `E_ATTACK_MS`, `E_LOAD_MS` (critical for **Sparky charge** & wind-up timing), `E_TARGET_X/Y`, `E_BUFF_0..2` + `E_BUFF_MS`, `E_ABILITY_TICKS`, `F_CHARGED` (`Prince`/`DarkPrince`/`RamRider`/`BattleRam`), `F_BUILDING` (separating buildings from ground troops), `E_TIME_LEFT_MS`, `E_RADIUS`, plus `H_ENEMY_PLAYS` (last 8 enemy plays with exact `x, y, ticks, kind, form`).
3. **Strict-FoW Projectile & Area Threat Encoding (`LadderEnv.java:2706-2713`):**
   - Read `E_AIM_X/Y` **only where legal** (`E_AIM_X >= 0`: own spells, troop projectiles, thrown spells), and `E_TIME_LEFT_MS` + `E_RADIUS` for active area effects (`Earthquake`, `Poison`, `Graveyard`, `Evo Firecracker` sparks).
   - For enemy `PLAY_LAUNCHED` spells where `crforge` intentionally sets **`E_AIM_X == -1, E_AIM_Y == -1`** (`GoblinBarrel`, `Fireball`, `Rocket`, `Arrows`, `Snowball`), **never read hidden fields (`aim_x.true`)**. Instead, project a **fair forward kinematic landing ray/cone** onto the `18×32` spatial grid from observable `(x, y)`, `(dx, dy)`, launch origin (enemy King `(9000, 29000)`), and flight age (`2` ticks cleanly separate center vs. deep/corner decoy `GoblinBarrel`).
4. **Tower-Troop Profiles (`v3.1`, [`tower_troop.py`](../features/tower_troop.py)):** Retained in full with gauge dropout.
5. **Zero-Init Causal Match-Event & 10s-Outcome Memory (`features/match_memory.py` + `MemoryEncoder`):**
   - Track the last `64–128` public events (`play`, `ability`, `tower_damage`, `tower_fall`) causally (`event_tick < t`), resolving 10s outcomes only after window close: tower HP delta, elixir removed, Hog connection & counter identity, spell value, 30s/60s HP trend, and Bayesian deck-family posterior over the 100+ meta census.
   - Attached as a **zero-init 2-layer pre-norm Transformer (`d=64, 4 heads`) + learned-query pool** *after* base `v3.2` passes parity.

### 4.4 `EntitySpatialZ2Net`: Pre-Scatter Entity Attention + Bilinear Scatter + 1×-FLOP Regular-Rep $\mathbb{Z}_2$ + Lane-Aware GRU (`~6.5M–10M`)

1. **2-Layer Pre-Scatter Entity Self-Attention (`N <= 48` non-tower entities + 6 towers, `d = 128`, `4` heads, relative-distance bias) → FP32 Bilinear Scatter:**
   - Every active entity encodes `(CardDualEncoder(id) + combat cues [hp, shield, load_ms, attack_ms, state, x, y, dx, dy, target_x/y, air/bldg/charged, side])` and attends to nearby allies, enemies, and towers *first*—resolving stacked beatdown pushes (`GoblinGiant + Sparky`, `LavaLoon`, `EGolem`) without linear cell-blur—then scatters its enriched FP32 representation bilinearly across its 4 surrounding cells on the `18×32` grid alongside explicit count/HP/threat planes.
2. **Exact 1×-FLOP Regular-Representation $\mathbb{Z}_2$ Group Convs + Lane-Aware Equivariant GRU `(h+, h-)`:**
   - Replaces both `v24`'s 2×-cost `mirror_kl` and `v3.1`'s lane-amnesic batch-doubling (`dilated_resnet_gru.py:533-573`). *(Do NOT use even/odd `-x` channels, which break `SiLU`, `GroupNorm` bias, `amax`, and `GRU`.)*
   - Store paired channels `(x+, x-)` where horizontal reflection swaps halves and flips spatially: $R(x^+, x^-) = (\text{flip}(x^-), \text{flip}(x^+))$. Assemble a single standard conv kernel $W_{\text{reg}} = [[W_a, W_b], [\text{flip}(W_b), \text{flip}(W_a)]]$ per forward pass (`1×` FLOPs, `50%` fewer conv params, exact commutation with `SiLU`/`GroupNorm` shared $\gamma,\beta$/`amax`).
   - Feed `(h+, h-)` into a **lane-aware $\mathbb{Z}_2$-equivariant GRU** (reflection swaps `h+ ↔ h-`), preserving **left-vs-right lane memory** in `hx` while enforcing **`mir_tv == 0.0000` identically**.
3. **FP32 Recurrent Core & Pointer Head, Trunk Skips, Chunked-CNN BPTT, & Annealed `DoctrinePrior`:**
   - Run the GRU core and spatial location pointer strictly in **FP32** even under BF16/FP16 autocast (`FirstLight_CR` V4 stability law).
   - Add trunk-to-head residual skip connections around recurrent norm, row-chunked CNN checkpointing (`seq_len=128+` in 15 GB T4 VRAM), FiLM + scaled dot-product spatial pointer (`tile_hidden=48–64`, `spatial_grad_scale=1.0`, `0.01×` near-uniform init), and an annealable geometric `sim/doctrine.py` prior (`double-princess-tower cover + 2 * spell_radius anti-EQ zones`, `doctrine_frac: 0.20 → 0.0`).

### 4.5 Residual Potential Critic (`V_eff`), Detached `V_obs`, & Calibrated `P_win`

* **Residual Potential Parameterization (`models/critic.py`):** $V_{\text{eff}}(s) = \alpha_{\text{stage}} \beta_{\text{hp}} \Phi_{\text{HP}}(s) + s_v \cdot V_{\text{full}}(s)$ ($s_v \approx 1.5$), training $V_{\text{full}}$ on $(G^{\lambda}_t - \alpha\beta\Phi_t)/s_v$ so annealing $\alpha_{\text{stage}} \to 0.0$ never shifts value targets.
* **Strict Critic-Only Warmup:** Freeze actor/trunk parameters (`requires_grad_(False)`) during critic warmup (`RoyaleFish` pattern).
* **Detached `V_obs` & `P_win(s_obs)` BCE Head:** Maintained for strict FoW Game Review and `rollout_search` leaf scoring.

### 4.6 Zero-Pro-Replay Clean-Room Bootstrap, Self-Generated `8×` Ghost Review & Self-Mined Contrastive `EQ`

Because external pro replays (`IL_Replay_1115`/`IL_Replay`) are **not readily available**, Phase B achieves strong human-macro & anti-EQ tactical bootstrapping **100% natively inside `crforge`**:

1. **`crforge`-Native Multi-Deck Distillation via `Everlight v15` RPC + `SearchTeacher` (`Colab L4` → `TPU v5e-8`):**
   - Generate `10,000–25,000` tick-exact `17.456` episodes across the `100–180+` deck census & 4 tower troops (`Everlight v15` `yes-delay` via `fl_royale_adapter.py` subprocess RPC vs. `Everlight` / `SearchTeacher` / `A`), keeping winning & high-margin trajectories (`0` desync, `0` illegal plays).
   - Distill **Clean-Room Generalist `B`** (`~9M–12M` `EntitySpatialZ2Net`) and **Hog 2.6 EQ Specialist `A`** 100% offline on `TPU v5e-8` BF16 shards. *(Optional future plugin `conversion/`: if external RoyaleAPI Parquet replays are ever acquired later, convert them via an opening-hand constraint solver + calibrated `crforge` deal permutation / `Hand.rearrange()`, truncating on first desync, since `crforge`'s `ReplayLabeller` only reads native Supercell replay JSON.)*
2. **Self-Generated `8×` Counterfactual Ghost Review (`training/ghost_review.py`):**
   - Export `1,000–3,000` matches **lost by `A`** inside `crforge` (`SnapshotManager.export_replay`), replay each match `8×` (`SnapshotManager.resync_from_replay`) against the opponent's frozen recorded action trace using `rollout_search` + geometric `DoctrinePrior` (biased toward high anti-EQ Cannon zones & lethal `EQ`), and distill only the counterfactual winning / lowest-tower-damage variation into `A` on `TPU v5e-8`.
3. **Self-Mined Contrastive Lethal `Earthquake` Finish Pairs:**
   - Mine positive OT/late-game `Earthquake` (+ `BarbLog`) lethal finishes vs. negative healthy-tower `EQ` overcommits directly from `A`'s own `crforge` rollouts + micro-drills (`target >= 75%` lethal `EQ` finish rate).

### 4.7 Online CRN Counterfactual Branching (`training/cf_credit.py`) & Co-Evolving PSRO Dual-League (`training/league.py`)

1. **Sparse High-Leverage CRN Counterfactual Credit (`training/cf_credit.py`):**
   - At `~0.15–0.25` triggers/match (`anti_eq_cannon`, `eq_finish_or_value`, `hog_send_vs_hold`, `barrel_catch`, `ability_press_vs_hold`, `idle_full`), call `SnapshotManager.fork_exact` across $C \le 3$ candidates × $K = 2\text{–}4$ CRN continuations over $H = 8\text{–}12\text{s}$.
   - Score strictly with terminal outcome or horizon $V_{\text{eff}}/P_{\text{win}}$ (**zero spent-elixir penalty**), weight by empirical-Bayes batch reliability $w = \Delta^2 / (\Delta^2 + \text{SE}^2)$, and inject exact advantages into PPO.
2. **Co-Evolving PSRO Dual-League (`training/league.py`) & Zero-Tether Graduation:**
   - **`50%` `A` vs. Co-Evolving Clean-Room Generalist `B` (`100+` Meta Decks + 4 Tower Troops):** `60%` Hard-Family ZPD PFSP (`pfsp_floor=0.35`, `focus_min_wr=0.10`) + **5-Axis Style Perturbation** (`aggression`, `lane_bias`, `temperature`, `spell_delay`, `elixir_bank`).
   - **`25%` Iterative Hard-Counter PSRO Exploiters:** Fresh RL runs initialized from `B` on `Colab L4` / `2× T4` trained solely to punish `A`'s weakest matchups and predictable habits (`pre-Earthquake` on Cannon, opposite-lane trades, `GG Sparky`, `MK Ram`, `LavaLoon`, `Balloon Cycle`, `3M`, `Splashyard`, `Recruits`, `X-Bow`).
   - **`15%` Past PFSP Snapshots `(1-p)^2` + `10%` Frozen Anchors (`Everlight v15` `yes-delay`, `B_0`, Ghost-Review seeds)** *(no 0-delay `hog26-specialist2`)*.
   - **Mandatory Zero-Tether Graduation (Phase D):** Switch to `250 ms` (`decision_ticks=5`), reset optimizer, set **`alpha_stage = bc_kl = frozen_bc_kl = bc_aux = doctrine_frac = 0.0`**, run offline `6–10s` (`120–160`-tick) neural `ExIt` distillation over Exploiter/arena losses on `TPU v5e-8` (fixing `tpu_exit_trainer.py`'s leaf `hx` & `reset_trackers()` bugs).

### 4.8 Selective Real-Time Search & Anti-Exploit PUCT (`search/rollout_search.py`)

Built on [`crforge_snapshot.py`](../sim/crforge_snapshot.py) (`101–136 µs/fork`) + vectorized `ObsEncoder`:

1. **Selective Event-Triggered Live Search (`<50 ms` GPU / `<200 ms` OCI ARM INT8 ONNX):**
   - Skip `~70–80%` of trivial `WAIT` ticks; trigger search only when `P(PLAY) > 0.15`, `elixir >= 5.0`, an immediate threat/airborne spell is active, or top-2 action entropy is high.
   - Sample $D = 2\text{–}3$ belief-weighted unseen hands via `fork_fair_determinized` (`MatchMemory` + `OpponentBeliefTracker`), expand $K = 6$ candidates (`WAIT`, legal `ABILITY_0/1`, NMS policy plays, anti-EQ Cannon / lethal `EQ` anchors), run **exactly 3 batched NN forwards** (`candidate → 1 batched opp reply B → 1 batched follow-up A → 5–6s pure Java crforge settle → 1 batched leaf P_win(s_obs) / V_obs` with unrolled `hx`).
2. **Offline / Tournament Bayesian-Determinized PUCT + Anti-Exploit Mixing:**
   - At `0.5s–2s` GPU/Modal budgets (Game Review, offline `ExIt`, #1 pro matches), run multi-ply PUCT and apply **Quantal-Response / Regret-Matching mixing** over near-tied `Q`-values so human pros cannot read or pre-spell fixed patterns.

---

## 5. Chess.com-Style Evaluation Website & Game Review Platform

### 5.1 Three-Column Game Review UI & Interactive Arena

1. **Left — Animated Win-Probability Eval Bar:** Driven by calibrated `P_win(s_obs)` (`0%–100%`), with an instant **"Fog-of-War (Fair) vs. God-View (`V_full`)" toggle** so players distinguish objective hidden-info risks from observable mistakes.
2. **Center — `18×32` Interactive HTML5 Canvas 2D Arena:**
   * Smooth 20 Hz replay playback (`0.5× / 1× / 2×`, scrubbable timeline, jump-to-next-blunder), rendering troops, buildings, projectiles + landing rings, Princess/King HP bars, Evo diamond counts, Champion cooldowns, and spell zones.
   * **Green Best-Move vs. Red/Amber Played-Move overlays**, one-click **"Show Refutation"** and **"Show Best Line"** 8–12s `crforge` branch animations, and **"Practice From This Position"** (live `crforge` WebSocket sparring vs Hog 2.6 EQ from that exact tick).
3. **Right — Game Review & Zero-Hallucination AI Coach:** Interactive Win-Probability Chart (`!! / ★ / ?! / ? / ?? / ✕`), **CAPS 0–100 Accuracy Score**, Timestamped Move List, and AI Coach Card generated strictly from deterministic `crforge` JSON diffs.

### 5.2 Dual Replay Ingestion, Live Human-Win Flywheel & Tower-Anchored Video-CV

* **Track A (Day-1 Zero-CV, Tick-Exact + Flywheel):** Built-in **"Play vs. Hog 2.6 EQ Bot"** live WebSocket arena on OCI ARM + `.replay.json` upload gallery. **Every match lost by the bot to a strong human challenger is automatically exported as a tick-exact `crforge` replay into `training/ghost_review.py` (`8×`) & Phase D Exploiter/`ExIt` seeds.**
* **Track B (Phase E Expansion — Real Ladder `.mp4` Video-to-`crforge` Parser):** Fixed-crop HUD OCR + lightweight detector trained on offline `TPU v5e-8` shards, served on Modal, using **Tower-Anchored 4-Point Perspective Homography** (`Princess + King + river` anchors) → `SnapshotManager.start_from_replay` with 10–15s periodic resyncs.

### 5.3 Counterfactual Blunder Detection, CRN Reliability & CAPS Accuracy (`critique/analyzer.py`)

* Run `search/rollout_search.py` (2-ply minimax/PUCT, $H=6\text{–}10\text{s}$, $D=3\text{–}4$ `fork_fair_determinized` hands with CRN seeds) to compute $\Delta P = P_{\text{win}}(s_t, a^*) - P_{\text{win}}(s_t, a_{\text{user}})$ and reliability weight $w = \Delta P^2 / (\Delta P^2 + \text{SE}^2)$.

| Classification | Badge | Exact Trigger Rule (with CRN reliability gate) |
| :--- | :---: | :--- |
| **Brilliant** | `!!` | $\Delta P \le 1\%$ AND non-obvious (not shallow top-1, or $\ge 10\%$ better than 2nd-best move) |
| **Best** | `★` | $\Delta P < 2\%$ |
| **Excellent / Good** | `✓` | $2\% \le \Delta P < 6\%$ |
| **Inaccuracy** | `?!` | $6\% \le \Delta P < 12\%$ |
| **Mistake** | `?` | $12\% \le \Delta P < 22\%$ |
| **Blunder** | `??` | $\Delta P \ge 22\%$ (or premature King Tower activation costing $\ge 10\%$) |
| **Missed Win** | `✕` | $P_{\text{win}}(a^*) \ge 0.90$ and $P_{\text{win}}(a_{\text{user}}) \le 0.65$ (e.g., missed `Earthquake` finish) |

---

## 6. Modular Repository Structure (Post-`v24` v2.1 Live Status)

```text
royaleengine/
├── pyproject.toml                   # [DONE] Package metadata, deps (dev, fl, r2), ruff/pytest config
├── configs/
│   ├── phase0.yaml                  # [DONE] Phase 0 paths, benchmark grid, checkpoint sync config
│   ├── phase1_default.yaml          # [DONE] 2.42M Backbone A config
│   ├── phase1_smoke.yaml            # [DONE] 642k smoke config (validated across v1-v13)
│   ├── phase2_hog26_2p4m.yaml       # [DONE] Phase 2A Backbone A config
│   ├── phase2b_hog26_2p4m.yaml      # [DONE -> v25] Phase 2B T4 DDP final v3.0 bridge config
│   └── phase3_tpu_v31_exit.yaml     # [DONE -> Phase D Offline TPU] Static-shape BF16 shard trainer config
├── sim/
│   ├── jvm_utils.py                 # [DONE] JDK 21 auto-discovery for JPype, crforge path resolution
│   ├── deck_pool.py                 # [DONE -> Phase B 100+ decks] HOG_26_EQ + 100-180+ meta decks + 4 tower troops
│   ├── crforge_snapshot.py          # [DONE] SnapshotManager (fork_exact, fork_fair, lookahead, start_from_replay)
│   ├── crforge_env.py               # [DONE] Vectorized RL env (500ms/250ms macro + 50ms fast-chain, leak/stall)
│   ├── fog_of_war.py                # [DONE] Strict Actor-observable 4-card cycle, enemy_seen, self_cycle
│   ├── action_space.py              # [DONE] Factorized WAIT | PLAY(slot,x,y) | CHAMP_ABILITY_0/1 + masks
│   ├── delay_wrapper.py             # [DONE] Optional extra 3-7 tick human-reaction delay wrapper
│   └── doctrine.py                  # [NEXT - Phase B] Annealable geometric double-cover & anti-EQ building prior
├── conversion/                      # [OPTIONAL - future only if external pro replays acquired] RoyaleAPI -> crforge hand solver
├── teachers/
│   ├── fl_royale_adapter.py         # [DONE] Clean-room Everlight GPU act_batch subprocess adapter (yes-delay)
│   └── search_teacher.py            # [DONE] Clean-room depth 0/1/2 lookahead + minimax teacher
├── features/
│   ├── card_stats.py                # [DONE] 24 normalized crforge stats across 154 deck cards (+109 evo, +113 hero)
│   ├── encoder.py                   # [DONE - Phase A vec / NEXT Phase B v3.2] Vectorized CTDE encoder + Schema v4 + fair rays
│   ├── tower_troop.py               # [DONE] Simulator-agnostic TowerTroopObs contract (v3.1) & resource tracker
│   ├── match_memory.py              # [NEXT - Phase C] Zero-init causal 64-128 event & 10s-outcome memory
│   └── mirror.py                    # [DONE] NumPy + Torch 18x32 horizontal flip & replay mirroring
├── models/
│   ├── dilated_resnet_gru.py        # [DONE] v3.0/v3.1 Backbone A (legacy bridge)
│   ├── entity_spatial_z2.py         # [NEXT - Phase B] EntityAttn(N<=48) -> Bilinear Scatter -> 1x Regular-Z2 + GRU(h+,h-)
│   ├── action_heads.py              # [DONE -> Phase B Ptr] FP32 FiLM + scaled dot-product spatial pointer (1.0x grad)
│   └── critic.py                    # [DONE -> Phase B Res] Dual CTDE V_full + V_obs + P_win -> Residual V_eff
├── training/
│   ├── reward.py                    # [DONE -> Phase B] hp_point_weighted tiebreaker potential + annealing -> 0.0
│   ├── bc_warmstart.py              # [DONE] Stratified BC warm-start + mirror MSE + aux chunks
│   ├── ppo_learner.py               # [DONE -> Phase C] Fast T4 league PPO + rollout_accum=3 + zero-tether Phase D
│   ├── ghost_review.py              # [NEXT - Phase B] Self-generated 8x Ghost Review on lost matches + contrastive EQ
│   ├── cf_credit.py                  # [NEXT - Phase C] Sparse online CRN fork_exact counterfactual branching credit
│   ├── league.py                    # [NEXT - Phase C] Co-evolving A vs Clean-Room B + fresh PSRO Exploiters + 5-axis perturb
│   ├── tpu_exit_trainer.py          # [DONE -> Phase D] Fix leaf hx/tracker/120-160t horizon for Colab/T4 shard collection
│   └── tpu_xla_worker.py            # [DONE -> Phase B] Persistent 100% offline BF16 TPU v5e-8 shard trainer (zero JVM)
├── search/
│   └── rollout_search.py            # [DONE - Phase A v1.1 / NEXT Phase D PUCT] Selective 3-fwd 2-ply live search + Bayesian PUCT w/ quantal mixing
├── critique/
│   ├── analyzer.py                  # [NEXT - Phase E] CRN reliability-weighted delta-P blunder detector & CAPS
│   └── coach.py                     # [NEXT - Phase E] Zero-hallucination LLM coach over deterministic JSON diffs
├── eval/
│   ├── micro_tests.py               # [DONE] 29 deterministic Hog 2.6 EQ drills -> expand to 32+ pro drills
│   ├── gauntlet.py                  # [DONE] PolicyWrapper, EloTracker & multi-deck gauntlet
│   ├── rl_gate.py                   # [DONE - Phase A] >=150g paired cluster-bootstrap CI + McNemar + c/g & ppm guard + batched PolicyWrapper
│   └── replay_export.py             # [DONE] LibGDX replay.json + analysis.json + p_win exporter
├── infra/
│   ├── checkpoint_sync.py           # [DONE] Atomic tar.gz + SHA-256 manifest + corruption fallback
│   └── oci_eval_daemon.py           # [DONE] 24/7 Oracle ARM ONNX INT8 / PyTorch CPU evaluator
├── web/                             # [NEXT - Phase E] Next.js 18x32 Canvas 2D UI (CF Pages) + FastAPI/WS (OCI ARM)
├── scripts/                         # [DONE] bench_phase0, kaggle/oci bootstrap, T4 & TPU kernel runners
├── tests/                           # [DONE] Automated pytest suites covering sim, features, models, PPO, eval, sync
└── docs/                            # [DONE] implementation_plan.md (v2.1), post_v24_project_audit_report.md, v5..v25 audits
```

---

## 7. De-Bundled Five-Phase Super-Human Roadmap (`Phase A → Phase E`, ~14 Weeks)

*Engineering Rule:* Never bundle 5+ unverified systems into one launch. Each phase lands behind an **isolated `>= 150`-game `eval/rl_gate.py` ablation gate** (`paired cluster-bootstrap CI`, `McNemar p`, `c/g`, `ppm`).

### Phase 0, Phase 1 (`v1–v13`), & Phase 2A/2B (`v14–v24`) — Completed & Audited ✅

* Verified `crforge` (`0` faults across `31.9M+` Phase 2 steps), FoW isolation, `P_win` calibration, `@10` elixir discipline (`0/0` clean stalls in `v24`), `24–25/29` micro-tests, `1872.4` Gauntlet Elo (`v20 mir`), and **`50.0%` vs `Everlight v15` Meta & Hog Mirror (`v24_u250_ema mir`)**.

### Phase A: `v25` Bridge, Vectorized `ObsEncoder`, Statistical Gate, & Selective 2-Ply Search v1.1 — Completed ✅

1. **`v25` (`c6d9084`) Final `v3.0` T4 Bridge & TPU Cancellation:** Completed `2.39M` steps (`u250`) on `2× T4` (`26–27/29` micro-tests, `1666.7 mir` Elo, `18.75%` `48g` `rl_gate` Meta WR; see [`kaggle_v25_audit_report.md`](kaggle_v25_audit_report.md)) and **cancelled the stale Dec 25 Kaggle TPU job** (`izyghk/royaleengine-tpu-v3-1-exit`). *Hard stop enforced: zero `v26+` tweaks on `v3.0`.*
2. **Vectorized `ObsEncoder` (`features/encoder.py`) & Batched `eval/rl_gate.py`:** Eliminated the Python entity loop (`>= 2×` speedup, bit-exact parity), added stream-safe `TowerResourceTracker` slot indexing + batched `PolicyWrapper.act_batch`, and shipped `>= 150g` paired cluster-bootstrap + McNemar + `c/g` + `ppm` (`0.8–1.2×`) promotion gates (bit-exact `2/16` vs `7/16` in `9m15s` on M1 MPS).
3. **Selective 3-Forward 2-Ply Search (`search/rollout_search.py` v1.1):** Shipped event-triggered search (`D=2` `fork_fair_determinized` × `K=6` candidates, 3 batched NN forwards + `5s` Java settle) with `@10` elixir anti-stall guard (`anti_stall_elixir=9.8`), `"auto"`/`"heuristic"` opponent-reply resolution, and `min_override_margin=0.03`—eliminating `v1`'s `72.2%` `@10` stall (`0/0 = 0.0%`) and lifting `v24_u250_ema + search` to `50.0%` (`8/16`) vs `43.75%` (`7/16`) (`delta = +0.0625`, `audit.passed=true`) before handing off to Phase B `v3.2`.

### Phase B: `EntitySpatialZ2Net` (`v3.2`) + Zero-Pro-Replay `crforge` Distillation & `8×` Ghost Review (Weeks 2–3)

1. **Build `ObsEncoder v3.2` + `EntitySpatialZ2Net` (`models/entity_spatial_z2.py`, `~6.5M–10M`):**
   * Expose unused `Schema v4` combat/area fields (`E_STATE`, `E_ATTACK_MS`, `E_LOAD_MS`, `E_TARGET_X/Y`, `E_BUFFS`, `F_CHARGED`, `F_BUILDING`, `E_TIME_LEFT_MS`, `E_RADIUS`, `H_ENEMY_PLAYS`) + **fair kinematic threat rays** for enemy launched spells where `E_AIM_X == -1`.
   * Implement **2-layer Pre-Scatter Entity Self-Attention (`N<=48` + 6 towers) → FP32 bilinear scatter → 1×-FLOP Regular-Rep $\mathbb{Z}_2$ convs + lane-aware equivariant GRU `(h+, h-)`** (with FP32 GRU & location pointer, trunk-to-head skips, FiLM scaled dot-product pointer at `spatial_grad_scale=1.0`, residual critic $V_{\text{eff}}$, and `hp_point_weighted` tiebreaker potential).
   * Expand `sim/deck_pool.py` from `25 → 100–180+` `crforge`-verified meta decks across all 4 tower troops.
2. **Zero-Pro-Replay `Everlight` Distillation (`Colab L4` → Offline `TPU v5e-8`):**
   * Collect `10k–25k` tick-exact `17.456` episodes via local `Everlight v15` (`yes-delay` RPC) + `SearchTeacher` across 100+ decks; pretrain **Clean-Room Generalist `B`** & **Specialist `A`** on **100% offline `TPU v5e-8` BF16 shards** (zero JVM in XLA loop, single compile).
3. **Self-Generated `8×` Ghost Review (`training/ghost_review.py`) + Self-Mined Contrastive `EQ`:**
   * Export `1k–3k` of `A`'s *own lost `crforge` matches*, replay each `8×` against the opponent's recorded trace with `rollout_search` + geometric `DoctrinePrior`, and distill winning / minimum-damage counters + contrastive OT `EQ` finishes on `TPU v5e-8`.
* **Phase B Exit Gate (`rl_gate.py`, `>= 150g`):** Unit tests verify **`mir_tv == 0.0000` WITH preserved left/right lane differentiation in `hx`**; Generalist `B >= 55%` vs `Everlight v15` across 100+ decks; pre-RL `A >= 62–68%` vs `Everlight v15` Meta, `>= 25%` high anti-EQ Cannons, `>= 75%` OT lethal `EQ` finishes.

### Phase C: Fast `2× T4` Co-Evolving Dual-League + PSRO Exploiters + Zero-Init `MatchMemory` + Sparse CRN `cf_credit` (Weeks 4–6)

1. **Co-Evolving League (`training/league.py`) on Fast `2× T4` (`~150–200 sps`):**
   * Run `A` vs `B` (`50%`, `60%` hard-family ZPD PFSP + 5-axis style perturb) + fresh **PSRO Hard-Counter Exploiters** (`25%`, trained on `Colab L4` / `2× T4` to crush `A`'s worst matchups) + Past PFSP (`15%`) + Frozen `EL`/`B_0` anchors (`10%`).
   * Enable row-chunked CNN checkpointing (`seq_len=128`), `rollout_accum=3` (`30k–50k` choice frames/upd), clean `T=1.0` PPO, and attach zero-init `MatchMemoryEncoder`.
2. **Isolated Ablation — Sparse Online CRN `cf_credit` (`training/cf_credit.py`):**
   * Trigger `~0.15–0.25×/match` on high-leverage choices (`K=2..4` `fork_exact` `8–12s` CRN continuations, zero spent-elixir charge, Bayes shrinkage $w = \Delta^2 / (\Delta^2 + \text{SE}^2)$).
* **Phase C Exit Gate (`rl_gate.py`, `>= 150g`):** Raw `A >= 78%` vs `Everlight v15`, `30/32` expanded micro-tests, `cf_credit` ablation beats non-`cf_credit` control with `p < 0.01`.

### Phase D: `250 ms` Zero-Tether Graduation + Offline `6–10s` TPU `ExIt` + Pro Search & Anti-Exploit Mixing (Weeks 7–9)

1. **Two-Stage Graduation (`250 ms`, Zero Tether):** Switch to `decision_ticks=5` (`250 ms`) with time-invariant `gamma=0.9990 → 0.9997–0.9998`, reset optimizer, set **`alpha_stage = bc_kl = frozen_bc_kl = bc_aux = doctrine_frac = 0.0`**.
2. **Offline `6–10s` Neural `ExIt` + BT Sweep + Anti-Exploit PUCT:** Fix `tpu_exit_trainer.py`'s leaf `hx`, `reset_trackers()`, and `40`-tick (`→ 120–160` ticks) horizon bugs; collect search-relabeled shards over Exploiter losses on `Colab L4` / `2× T4` and distill on offline `TPU v5e-8`. Run a 2,000+ game Bradley-Terry temperature sweep (`T ∈ {0.0, 0.35, 0.50}`) and integrate **Quantal-Response / Regret-Matching mixing** into `rollout_search.py` PUCT.
* **Phase D Exit Gate (`rl_gate.py`, `>= 150g` each):**
  * **Raw `A`:** **`>= 88–92%` WR vs `Everlight v15`** across 100+ decks; **`>= 50%` WR vs fresh PSRO Hard-Counter Exploiters** (`GG Sparky`, `MK Ram`, `Balloon Cycle`, `LavaLoon`, `3M`, `Splashyard`, `Recruits`, `X-Bow`, `Royal Hogs EQ`); `32/32` micro-tests; `mir_tv == 0.0000`; `P_win` Brier `< 0.11`, ECE `< 0.02`.
  * **Search-Augmented `A`:** **`>= 95%` WR vs `Everlight v15`**; **`>= 70%+` WR vs Top-200 / #1 human pros** in blind `crforge` matches under strict `require_fair` FoW + 20-tick delay (and **`>= 55–60%+`** with optional 150–350 ms `delay_wrapper` handicap enabled).

### Phase E: Chess.com Evaluation Platform, Live Human-Win Flywheel, & Stage 2 Video-CV (Weeks 10–14)

1. **Track A Launch (`OCI ARM` + `Modal` + `Cloudflare Pages`):** Ship live Web Arena + `.replay.json` Game Review (`critique/analyzer.py`, `critique/coach.py`), automatically routing every human win into `8×` Ghost Review & Phase D Exploiter/`ExIt` refreshes.
2. **Track B Launch (`.mp4` Video-CV):** Train HUD OCR + unit detector on offline `TPU v5e-8` shards and deploy with **Tower-Anchored 4-Point Perspective Homography** (`Princess + King + river`) + 10–15s `start_from_replay` resyncs.

---

## 8. Key Risks & Mitigations (Post-`v24` v2.1 Architecture)

| Risk | Concrete Impact | Mitigation |
| :--- | :--- | :--- |
| **1. Zero External Pro Replays Limits Opening Diversity / Macro Habits** | `Everlight` (`15.535`) habits could bias early `B`/`A` init if never outgrown. | Distill `Everlight` strictly as Phase B initialization, then cure weaknesses via **Self-Generated `8×` Ghost Review + geometric `DoctrinePrior` + fresh PSRO Exploiters + CRN `cf_credit` + zero-tether Phase D RL**. |
| **2. Fair FoW Leakage on Enemy Launched Spells (`E_AIM_X == -1`)** | Reading hidden `entity.aim_x.true` breaks fair FoW parity; ignoring projectiles blinds barrel defense. | Read `E_AIM_X/Y` only where legal (`>= 0`); extrapolate enemy `PLAY_LAUNCHED` landing rays strictly from observable `(x, y, dx, dy)` kinematics (`LadderEnv.java:2706-2713`). |
| **3. $\mathbb{Z}_2$ Equivariance Breaking Nonlinearities or Causing GRU Lane Amnesia** | Even/odd channels break `SiLU`/`GroupNorm`; `v3.1` `nhx_orig == nhx_mir` erases left/right lane memory. | Use **1×-FLOP Regular-Rep $\mathbb{Z}_2$ paired channels `(x+, x-)` + lane-aware equivariant GRU `(h+, h-)`**; assert both `mir_tv == 0.0000` and left-vs-right memory retention in pytest. |
| **4. Live Search Exceeding 250 ms Latency Budget** | Naive 24-world × 12-step neural rollouts take `2–4+ s` on CPU (`576` NN calls). | Vectorize `ObsEncoder`; use **Selective Event-Triggered 3-Forward 2-Ply Search** (`<50 ms` GPU / `<200 ms` OCI ARM INT8); reserve multi-step PUCT for offline `ExIt`, Game Review, and GPU tournaments. |
| **5. Kaggle `TPU v5e-8` Queue Delays & JVM/CPU Bottlenecks** | `tpu_exit_trainer.py` idled all 8 TPU chips `>80%` on host-CPU `crforge` rollouts. | Run **100% offline static-shape `BF16` shards** on `TPU v5e-8` (zero JVM, single compile); generate all `crforge` shards on `Colab Pro L4` (`100 CU/mo`, zero queue). |
| **6. 15 GB T4 VRAM OOM on `seq_len=128` + `EntitySpatialZ2Net`** | Longer BPTT + Entity Attention exceed 15 GB T4 VRAM. | **1×-FLOP Regular-Rep $\mathbb{Z}_2$** (`-45%` trunk VRAM) + **row-chunked CNN checkpointing** + `rollout_accum=3` with small microbatches (`<= 1,024` frames/mb). |
| **7. Static `Everlight` Overfitting or Predictable `argmax` Exploited by #1 Pros** | Deterministic openings (`15/24` `MM`) or Cannon tiles get pre-`Earthquake`d by top pros. | Co-evolve `A` vs `B` + 5-axis style perturb + **fresh PSRO Exploiters**; apply **BT temp sweep + Quantal-Response / Regret-Matching search mixing** over near-tied `Q`-values. |
| **8. Over-Bundling 11 New Subsystems at Once** | Coupled regressions become impossible to isolate. | Strictly follow **Phase A → Phase E**, gating every major upgrade individually with `>= 150g` `eval/rl_gate.py`. |
| **9. Clean-Room & Supercell ToS Compliance** | Any code leak from `ClashAI` or live-ladder play violates legal/ToS rules. | Enforce `SOURCES.md` boundary (zero code/weights from `ClashAI`; `Everlight` behind subprocess RPC; 100% offline `crforge` + Web Arena). |

---

## 9. Immediate Execution Checklist (Next 14 Days)

1. **Phase A Kickoff (Days 1–4):** Cancel the stale Dec 25 Kaggle TPU job (`is_eq_lut` is already fixed in `c6d9084`); run `v25` (`c6d9084`) ONCE on `2× T4` as the final `v3.0` baseline while locally implementing vectorized `ObsEncoder`, `eval/rl_gate.py` (`>= 150g` paired bootstrap + McNemar + `c/g`), and selective 3-forward `search/rollout_search.py` v1 (tested immediately on `v24_u250_ema`/`v25` vs `Everlight v15`).
2. **Phase B Architecture & Pytest Verification (Days 5–10):** Implement `EntitySpatialZ2Net` (`ObsEncoder v3.2` w/ unused `Schema v4` fields + fair projectile rays + 2-layer Entity Attention + bilinear FP32 scatter + 1×-FLOP Regular-Rep $\mathbb{Z}_2$ convs + lane-aware equivariant GRU `(h+, h-)` + FP32 core/pointer + residual critic $V_{\text{eff}}$) and verify `mir_tv == 0.0000` + preserved left/right lane memory in pytest.
3. **Zero-Pro-Replay Data & Offline TPU Pretrain (Days 10–14):** Generate `crforge`-native `Everlight v15` + `SearchTeacher` multi-deck shards (`100+` decks, 4 tower troops) on `Colab Pro L4`, pretrain Clean-Room `B` & `A` on offline `TPU v5e-8` BF16 shards, and run the first **`8×` Self-Generated Ghost Review** + contrastive OT `EQ` pass before launching Phase C's `2× T4` Co-Evolving PSRO League.
