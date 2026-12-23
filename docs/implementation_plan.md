# RoyaleEngine: Master Implementation Plan (#1 Top Ladder & Super-Human Hog 2.6 EQ, Dual-Pool 2× T4 + TPU v5e-8, Phase 2–4 & Game Review Platform)

**Last Updated:** 2026-12-22  
**Current Status:** **Phase 0 & Phase 1 (`v1–v13`) Verified; Phase 2A/2B `v14–v18` Audited (`2.51M` Backbone A on `2× T4`, peaking at `1666.7` Elo & `41.7% det / 37.5% sto / 33.3% mir` EMA `Everlight` Meta in `v18`, [kaggle_v18_audit_report.md](kaggle_v18_audit_report.md)), `v19` committed for `2× T4` continuation, and `ObsEncoder v3.1` + `Z_2`-equivariant `~6.3M` `TPU v5e-8` `ExIt` pipeline implemented ([phase3_tpu_v31_exit.yaml](../configs/phase3_tpu_v31_exit.yaml)) → Upgraded Primary End-Goal: `#1 Top Ladder & Super-Human` Hog 2.6 EQ Strength via Dual-Pool Free Compute (`50 h/wk`: `2× NVIDIA T4` `30 h/wk` for `Everlight`-heavy RL + Phase 3 PFSP League, and `TPU v5e-8` `20 h/wk` for `ObsEncoder v3.1` `Z_2`-equivariant `~6.3M–10M+` scaling, multi-round `ExIt` search + distillation, clean-room Multi-Deck/Exploiter runs, and Phase 4B Video-CV).**

---

## 1. Project Vision, Dual Goals & Feasibility Verdict

### 1.1 Dual End-Goals

1. **#1 Top Ladder & Super-Human Hog 2.6 EQ Bot** (`HogRider`, `Evo Firecracker`, `Evo Cannon`, `Skeletons`, `ElectroSpirit`, `Earthquake`, `BarbLog` [Barbarian Barrel], `MightyMiner`, `King_PrincessTowers`, avg 2.6 elixir) trained on a **\$0 marginal budget**:
   * **Operational Strength Target:** Decisively surpass #1 Path of Legends / top-ladder human pros (including top Hog 2.6 EQ specialists) under **strictly fair Fog-of-War (`require_fair`) and Clash Royale's native 20-tick (1.0s) deploy delay**, mastering all 25+ meta matchups (including hard counters such as `LavaLoon`, `Splashyard`, `X-Bow 3.0`, `Log Bait`, and `Royal Recruits`) and all 4 tower troops (`Princess`, `Cannoneer`, `Dagger Duchess`, `Royal Chef`), while remaining architected for zero-rewrite generalization to Hero/dual-Champion decks and future balance patches / new cards.
2. **Chess.com-Style Clash Royale Evaluation Website & Playable Arena:** Powered by a **Stockfish-class super-human engine oracle**, players play live against the Hog 2.6 EQ bot or upload match replays (tick-exact `.replay.json` on Day 1; real ladder screen-recorded `.mp4` via Stage 2 Video-CV parser) and receive:
   * A calibrated **0–100% Win-Probability Eval Bar & Timeline** with an instant **"Fog-of-War (Fair) vs. God-View (`V_full`)" toggle**.
   * **CAPS-style 0–100 Accuracy Score** (overall + Single/Double/OT + Offense/Defense/Elixir Discipline/Cycle Control).
   * **Counterfactual Move Classification** (`!! / ★ / ?! / ? / ?? / Missed Win`) and blunder detection.
   * **Interactive 8–12s `crforge` Refutation & Best-Line Playback** on an 18×32 HTML5 Canvas 2D arena, plus one-click **"Practice From This Position"** live sparring from that exact tick.
   * **Zero-Hallucination LLM Coach** grounded strictly in deterministic JSON counterfactual diffs.

### 1.2 Feasibility Verdict (Empirically Validated Across Phase 0 + Phase 1–2B)

Reaching **#1 top-ladder and super-human Hog 2.6 EQ strength** alongside a Chess.com-style evaluation platform on **\$0 compute** is **verified viable** across four pillars:

1. **Tick-Exact Open-Source Simulator (`voonhous/crforge`, `17.456.261206`):** Verified locally at **90.5k ticks/s (4 threads)** and **116.4k ticks/s (8 threads)** on M1 Air via zero-copy JPype/NumPy buffers, native `DeepCopy` state cloning at **101–136 µs/fork** (`k=8..16`), 8-candidate 5s lookahead in **11.16 ms**, **283/283** upstream Python tests, **10/10** Hog 2.6 EQ & post–Sept 29, 2025 parity tests, and **0 simulator faults across 50,000+ RL episodes (`v1–v18`)**.
2. **Scalable Spatial-Recurrent CTDE Policy (`DilatedResNetGRU`, `encoder v3.0` → `Z_2 v3.1`):** The `642k` smoke model hit `1631.0` Elo (`v13`) and the **`2.51M` Phase 2 T4 workhorse (`encoder v3.0`)** reached **`1666.7` Elo / `41.7%` EMA `Everlight` Meta** (`v18`) inside `7.0–9.5 GB` per T4 (`15.0 GB` available). To push past strong UC into **#1 / super-human play**, the architecture scales cleanly to **`~6.3M–10M+` exact `Z_2`-equivariant `ObsEncoder v3.1`** backbones (full 4 tower-troop profiles + Duchess/Chef resource gauges) in **`128 GB` native `BF16` HBM on `TPU v5e-8`** (plus optional `Backbone B`).
3. **External High-Skill Sparring & Clean-Room Self-Play Curriculum:** `FirstLight_CR` (`yes-delay` `Everlight` `v15-general-il100-kl5e-2-v80.pt`, 20-tick delay matching `crforge`) passed **92/92** deck card mappings with **0 rejected actions** behind a strict subprocess JSON-lines isolation boundary ([fl_royale_adapter.py](../teachers/fl_royale_adapter.py)). Crucially, `Everlight v15` serves only as an **intermediate sparring and benchmarking rung — never a ceiling**: surpassing #1 human pros requires graduating beyond external imitation into **adversarial PFSP leagues, dedicated hard-counter Exploiters, and pure-win self-play**.
4. **Native Lookahead Search / Multi-Round Expert Iteration (`ExIt`):** Built on [crforge_snapshot.py](../sim/crforge_snapshot.py) (`fork_exact`, `fork_fair`, `lookahead`, `start_from_replay`), providing an AlphaZero/Stockfish strength multiplier via both **multi-round offline `ExIt` search distillation** during training (`TPU v5e-8`) and **real-time decision-time lookahead / MCTS** at inference — without needing a massive neural network.

### 1.3 Audit of Original 7 Implementation Ideas & Pinned Clean-Room Stack

| # | Original Idea | Current Status | Audited Verdict (`Phase 0` + `v1–v18`) |
| :--- | :--- | :--- | :--- |
| **1** | **\$0 Stack:** M1 Air + Kaggle + Modal + OCI Free ARM + Colab Pro | **Verified with dual-pool reallocation** | **Kaggle Dual-Pool (`50 h/wk` total):** `2× T4` (`30 h/wk`, `15 GB VRAM` each, `4 vCPUs`, `12h` cap) runs `Everlight`-heavy RL (`v15–v19` + Phase 3A main agent) with opponents batched on T4 GPUs; separate **`TPU v5e-8` (`20 h/wk`, `8× 16 GB = 128 GB` native `BF16` HBM, `9h` cap, high host vCPU/RAM)** runs `ObsEncoder v3.1` `Z_2`-equivariant `~6.3M–10M+` scaling, multi-round `ExIt` search + distillation, Phase 2B Multi-Deck Stage-0 BC, `Backbone B` ablations, clean-room Exploiters (post-XLA PPO port), and Phase 4B Video-CV — preserving Colab Pro (`100 CU/mo`) and Modal (`\$30/mo`) for Game Review and emergency bursts. OCI ARM (`4 OCPUs`, `24 GB RAM`) hosts 24/7 Elo eval + live WebSocket arena. |
| **2** | **Engine predicts best opponent response → replay largest 5–10s win-rate drop → LLM explains** | **Upgraded to `P_win` + `fork_fair`** | `v7–v13` revealed shaped `V_obs` (`beta_hp=0.35`, `gamma=0.998`) compresses wins to `+0.45..+0.55` rather than `0..100%` probability. Add a detached calibrated **`P_win(s_obs)` BCE head** on undiscounted match outcomes, separate **Observable vs. Hidden-Info** blunders via `fork_fair`, and feed strictly deterministic JSON diffs to the LLM. |
| **3** | **Encode comprehensive card stats for new/unreleased cards** | **Hybrid Dual Encoding (`v3.0 → v3.1`)** | 24 normalized `crforge` stats ([card_stats.py](../features/card_stats.py)) + 16-dim learned ID embedding (`CardDualEncoder`) with inverted `1/(1-p)` ID dropout (`0.0` during on-policy PPO; `0.20–0.25` in BC/`ExIt`), plus canonical tower-troop profiles (`v3.1`). |
| **4** | **Use `voonhous/crforge` as the simulator** | **Verified (`0` faults)** | Sole authoritative physics engine (`17.456.261206` / `17.456.261210`). Native 20-tick play delay, 180° seat symmetry, `require_fair` FoW, post–Sept 29, 2025 Champions/Heroes, evolutions, and `DeepCopy` cloning. |
| **5** | **Small randomized delay before each bot play** | **Optional human-parity mode** | Native 20-tick (1.0s) delay is always active; [delay_wrapper.py](../sim/delay_wrapper.py) (extra 3–7 tick / 150–350 ms human reaction jitter with Markov pending obs) is kept **strictly optional** for human-reaction-matched benchmarking and web sparring, while **Uncapped Fair Super-Human Mode** runs with `delay_wrapper` OFF (zero artificial human nerf under strict `require_fair` FoW). |
| **6** | **MuMu Player + Root + memory reading on live ladder** | **Dropped & replaced** | Violates Supercell ToS and leaks hidden info. Replaced by `Everlight` + `hog26-specialist` + **dedicated hard-counter Exploiters** benchmarking, 28+ deterministic `micro_tests`, public `crforge` Web Arena sparring against **#1 / Top-200 human challengers**, and Stage 2 Video-CV replay upload. |
| **7** | **Modular, modifiable, evaluatable architecture** | **Verified & active** | Strictly separated packages behind YAML configs, pytest suites, atomic SHA-256 HF/R2 sync ([checkpoint_sync.py](../infra/checkpoint_sync.py)), and 24/7 eval daemon ([oci_eval_daemon.py](../infra/oci_eval_daemon.py)). |

**Pinned Upstream Stack ([SOURCES.md](../third_party/SOURCES.md)):** Keep **`voonhous/crforge`** (`main` @ `7e0a30f0f3aa59572a0169debaf66ef7b4e4d395`) as the sole physics simulator. Reference **`FirstLight-Zero`** (`main` @ `4fc9ebec1106ef8070c170dadd93b77f908b1184`) and **`ClashRoyaleAi`** (`main` @ `ec28641b59e08967dca6b9b8c86d10f2f391182e`) only as clean-room architectural/algorithmic blueprints. Keep **`FirstLight_CR`** (`yes-delay` @ `d29716d57ee32a9d39ff92bf513aea1b0f3f1d23`, `main` @ `4c82496ad5af49a3c7ea2392f26ff7bac33d9707`, `FL-Royale` @ `cf16ef1759f465d74f1797c5e92fe3d939bbb4fc`) strictly isolated behind the subprocess JSON-lines boundary in [fl_royale_adapter.py](../teachers/fl_royale_adapter.py) — never import its Python modules into RoyaleEngine core or ship its weights in Stage 2.

---

## 2. Empirical Audit of `v1–v13` & Permanent Engineering Laws

### 2.1 Full `v1 → v13` Progression Summary (`642k` Smoke Validation Loop)

| Ver / Commit | Key Architecture & Training Changes | Hardware / Throughput / Span | Peak Gauntlet Elo (`det / sto / mir`) & `d=1` WR | Micro-Tests (`det / sto`) | Key Breakthrough & Remaining Failure Mode |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`v1–v2`** | Initial `546k` smoke; choice-only PG, decoupled entropy, hierarchical greedy, `gamma=0.999`, `beta_hp=0.20` | 1× T4 (`~497/s`, `1.02M` steps) | `61%` peak vs Random *(pre-Elo)* | — | Solved critic `EV` (`+0.97`) & greedy decoding, **but** `type_head` (`99×` > `slot_head`) starved spatial learning & `kl` spiked. |
| **`v3`** (`8ebf25b`) | Stage-balanced PPO (`pg_type=0.5, slot=1.0, tile=1.5`), CoordConv, rank-16 tile prior | 1× T4 (`2.05M` steps, `500` upd) | `55%` plateau vs Random | — | Fixed spatial gradient starvation (`H_tile: 5.45 → 1.12`), **but** pure RL stalled early. |
| **`v4`** (`c6a0eb4`) | Removed 6000-tick truncation, alternating openings, symmetrized spatial heads | 1× T4 (`2.06M` steps, `500` upd) | `0% / 0% / 0%` (`0/24` each) | `1 / 28` | Pure RL without BC collapsed to total greedy `WAIT` paralysis (`83–92%` ticks `@10` elixir). |
| **`v5`** (`b53b363`, [v5](kaggle_v5_audit_report.md)) | `SearchTeacher(d=0)` BC warm-start + BC-KL anchor, mirror augment, `decision_ticks=10` + `fast_chain=1`, mixed opps | 1× T4 (`249.5/s`, `2.09M`, `2.33h`) | `u50`: `50%` S / `75% sto` T0; `u500`: `33%` S / `46%` T0 | **`25/28` (`u50`)** → `21/28` (`u500`) | **BC+KL breakthrough** over `v4`, **but** `u50→u500` regressed (`26.4%` `@10` freeze, `EQ` extinct, `AB0` dup `38.7%`). |
| **`v6`** (`3ee44b5`, [v6](kaggle_v6_audit_report.md)) | **2× T4 DDP** (`257/s`), `opp_tier` one-hot + per-tier norm + `detach_v_obs`, `ab_cmd` dup mask, DeepSets slot head, `lambda_leak=0.10` | 2× T4 (`257.2/s`, `2.08M`, `2.18h`) | `1178.7 det / 1364.2 sto / 1129.2 mir` | `21/28 / 21/28` | Cured `@10` freeze (`0.0%`) & `AB0` dup (`0.0%`), **but** `HogRider` went extinct (`0/300` `det`) & `-37.5 pp` `det-vs-sto` gap. |
| **`v7`** (`8bb5ce6`, [v7](kaggle_v7_audit_report.md)) | **`encoder v3.0`** (`642k`, 15-class `ability_state`, DeepSets `enemy_seen`, 2-layer `v_obs`), `d1_prob=0.25`, one-sided `mirror_kl`, `slot_unif_kl=0.005` | 1× T4 (`138.6/s`, `3.16M`, `6.33h`) | `1400.8 det / 1420.9 sto` (`u420`); `1420.9 mir` (`u350`); `75–91.7% d1` | `22/28 / 23/28` | Halved `v_obs_loss`, restored `Hog`, made `det_mir` constructive, **but** Stage 6 (`bc_kl→0`) dropped `-115` Elo & `H_tile=3.31`. |
| **`v8`** (`189a79f`, [v8](kaggle_v8_audit_report.md)) | **2× T4 DDP** restored (`+32%`), AoE `Earthquake` `SearchTeacher` fix, `bc_kl_end=0.01`, `anchor_refresh=50` | 2× T4 (`183.0/s`, `3.14M`, `4.77h`) | `1442.3 det` (`u490`) / `1518.8 mir` (`u500`), `83.3% d1` | `23/28` (`u490`) → `20/28` (`u500`) | Cured Stage 6 collapse (`bc_init sto 26/28`), **but** forward `mirror_kl` blurred `tile_conv` (`H_tile=3.38`) & `EQ=0/300` `det`. |
| **`v9`** (`e7442e9`, [v9](kaggle_v9_audit_report.md)) | `mirror_kl` switched to `logit_mse`, `slot_logit_l2=0.002`, expanded BC (`300` raw eps, `12` ep → `bc_init 25/28`) | 2× T4 (`168.9/s`, `3.17M`, `5.21h`) | `1382.0 det / 1518.8 mir` (`u480`), `91.7% d1` | `20/28 / 20/28` | Cured spatial blur (`H_tile=1.79`), **but** `mb_stride=2` skipped `mb_idx=1` (`mir_tv=0.282`), `4` refreshes erased `93.8%` `bc_init`, `EQ=0`. |
| **`v10`** (`700e3f9`, [v10](kaggle_v10_audit_report.md)) | `mb_stride=1`, `frozen_bc_kl=0.015`, `anchor_refresh_ema=0.85 @ 100`, `300` upd (`beta_hp=0.40`) | 2× T4 (`164.4/s`, `1.89M`, `3.20h`) | **`1518.8 det / 1518.8 mir`** (`u290`), **`12–0 (100%)` `d1` `mir`** (`u300`) | `22/28 / 22/28` | Hit **`0.0` Elo `det-vs-mir` parity**, restored `Cannon`/`Hog`, **but** `EQ=0`/`Log=4` by `u300`, `det-vs-sto` `+101..155` Elo, `EV=0.77`. |
| **`v11`** (`574561a`, [v11](kaggle_v11_audit_report.md)) | `peak_weight=0.5` mirror MSE, unannealed `3× PLAY` `bc_aux` (`0.05`), `beta_hp=0.35`, `det_eval_eps=24` | 2× T4 (`158.5/s`, `1.89M`, `3.31h`) | `1465.4 det / 1315.2 sto / 1490.8 mir` (`u75`), `91.7% d1` | **`24/28 / 24/28`** (`u210`) | Restored `EV=0.92`, `EQ=34/300`, `Log=30/300`, **but** `peak_weight=0.5` blurred `H_tile=2.72–3.16` & biased `bc_aux` caused low-elixir spam (`2.58–2.74`). |
| **`v12`** (`442b1e1`, [v12](kaggle_v12_audit_report.md)) | Attenuated mirror MSE (`peak=0.10, tile_w=0.30`; Stage 0 `0.015/0.25`), de-biased annealed `bc_aux` (`type_w=0.0`, `burn_in=8`, `0.030→0.008`, `int=2`) | 2× T4 (`165.3/s`, `1.90M`, `3.20h`) | `1490.8 det / 1442.3 sto / 1518.8 mir`, `91.7% d1` | `20/28 / 23/28` | Restored crisp `H_tile=1.47–1.88`, `4.2 pp` gap, swept `v8–v11` H2H, **but** `12.5×` weaker `bc_aux` + unpinned `u200` refresh collapsed `EQ=0`/`Hog=6`. |
| **`v13`** (`960bcdb`, [v13](kaggle_v13_audit_report.md)) | Restored `bc_aux` (`0.045→0.025`, `int=1`, added `Hog` `2×` to shared bucket), `pin_slot=True`, `fbc_kl=0.025`, `mir_tl_w=0.40` | 2× T4 (`167.4/s`, `1.89M`, `3.14h`) | **`1631.0 mir`** (`u240`), **`1550.6 sto / 1490.8 det`** (`u290`), `91.7% d1` | `23/28` (`u125`), `21/28 det / 22/28 sto` (`u300`) | **All-time WR (`71.62%`) & Elo (`1631.0`), `0.0 pp` Scripted gap, cured `Hog=40/300` & `AB0=26`, beat `v8–v12` H2H**, **but** `Hog` squeezed both spells (`EQ=1/Log=0` `det`), `mir_tl_w=0.40` softened `conv_std` (`2.59→1.82`), noisy `u125` `best_det`, `lr_end=1e-4` oscillated `±90` Elo. |

### 2.2 Ten Permanent Engineering Laws Learned From `v1–v13`

1. **BC Warm-Start Is Non-Negotiable — And Stage-0 Artifacts Should Be Cached:** Pure RL from scratch collapses to `WAIT` paralysis (`v4`). Stage 0 BC (`300–400` raw episodes, `teacher_d1_prob=0.25–0.40`, `12` epochs) yields `1300–1350` Elo and `25/28` drills immediately (`v9–v13`). Publish `bc_init` + `bc_aux_chunks` to HF Hub once per architecture so 12h RL sessions never burn 40 min regenerating Stage 0.
2. **Choice-Only Stage-Balanced PPO + Per-Tier Normalization (`v3–v6`):** Mask forced-`WAIT` ticks (~65% of steps) from `pg_loss`, advantage normalization, and KL checks; normalize advantages per `opp_tier` (`_masked_norm`) so easy `random` wins never distort gradients against `Scripted`/`Search`/`Everlight`/`Self`.
3. **Strict Train/Eval Consistency (`det-vs-sto` Alignment):** Keep `id_dropout_p=0.0` during on-policy PPO, keep `inactivity_mode="none"` / `"penalty"` (never silent `force_action`), use exact hierarchical `type -> slot -> tile` greedy decoding, and prevent `tile_conv` blurring (`H_tile <= 2.1`) so deterministic argmax matches stochastic play (`0.0–4.2 pp` gap in `v12–v13`).
4. **CTDE Critic Isolation & Value Calibration (`v6–v13`):** Keep `detach_v_obs=True` (`13.2×` lower `v_obs` grad noise), use 2-layer `128-d` MLP + LayerNorm for `V_obs` (`EV = 0.85–0.94`), and **add a separate detached BCE `P_win(s_obs)` head** on undiscounted `{0, 0.5, 1}` outcomes because shaped discounted `V_obs` compresses 100% wins to `+0.45..+0.55`.
5. **Stratified Multi-Epoch `bc_aux` Without Play Bias (`v11–v13`):** `bc_aux` must keep `bc_aux_type_weight=0.0` and `bc_aux_burn_in=8` (eliminates `v11`'s `2.58` elixir over-spam). Never merge `HogRider` into a shared bucket with spells on `1/6` minibatches (`v13` squeezed `EQ=1/Log=0`): enforce **stratified quotas** (`>=40%` spells `3.0×`, `>=20%` `Hog+Cannon` `1.5×`) and run on `mb_idx == 0` of **every PPO epoch** (`3×` cadence).
6. **Pinned Anchor in Phase 2A, Explicit Anchor Handoff in Phase 2B/3:** `anchor_refresh_pin_slot=True` + `frozen_bc_kl_coef=0.025` prevents `MightyMiner` from burying `Earthquake`/`HogRider` against Phase 1 bots. However, `SearchTeacher` (~1250–1300 Elo) and `Everlight v15` are strictly bootstrapping/benchmarking rungs — never upper bounds; once the bot competes vs `Everlight`, **re-anchor (`Anchor Handoff`) and anneal `bc_kl`, `frozen_bc_kl`, and `bc_aux` all the way to `0.0`** (replacing them with `ExIt` self-distillation + pure-win PFSP self-play) so imitation regularization never caps the **#1 top-ladder / super-human ceiling**.
7. **Soft Mirror MSE Hits a Pareto Wall — Use `mirror_average=True` Now & Exact `Z_2` Equivariance Next:** Raising soft `logit_mse` from `0.30` to `0.40` (`v13`) cut `conv_std` by 30% (`2.59 → 1.82`) while `mir_tv_tile` stayed `0.124`. Keep crisp `0.30` (`Stage 0: 0.015/0.25`) + `mirror_average=True` at inference (`1631.0` Elo, `11-1 d1`), and test exact `Z_2` reflection equivariance in Phase 2B/3 to get `mir_tv_tile=0.0000` at 1× cost.
8. **Smooth LR Decay (`3e-5`), EMA (`0.995`), & Composite `best_det` Selection:** `lr_end=1.0e-4` allowed `±90` Elo late oscillation (`u290` vs `u300`), and 24-game `det_eval_interval=25` locked noisy `u125` in `v13`. Decay `lr` cosine to `3.0e-5`, maintain `EMA(0.995)` weights for eval/export, align `save_every_updates=det_eval_interval=25` (`min_update=200`), and gate `best_det` on multi-opponent WR + micro-tests + card balance.
9. **Phase-1 Opponent Incentive Ceiling (`v13` Proof):** Against `Random`, `ScriptedBot`, and `SearchTeacher(d=0)`, `Hog + MM + FC + cycle` already wins `83–96%` without casting `Earthquake` or `BarbLog`. True RL advantage for situational spells only exists against **Phase 2+ opponents (`SearchTeacher d=1`, `Everlight`, Multi-Deck Policy, and Archetype Exploiters)**.
10. **Decoupled Objective for Bot Strength vs. Website Win Probability:** PPO optimizes shaped `V_full` returns for faster credit assignment, while the Chess.com-style website eval bar and blunder detector read calibrated `P_win(s_obs)` (and `V_full` only for the optional God-View toggle).

---

## 3. Dual Kaggle Compute Architecture: 2× NVIDIA T4 (30h/wk, 12h) + TPU v5e-8 (20h/wk, 9h)

### 3.1 `2× NVIDIA T4` Hardware Envelope & Bottleneck Analysis

* **Compute Envelope:** Kaggle `2× NVIDIA Tesla T4` (Turing `sm_75`): **`2 × 15.0 GB` VRAM (`30.0 GB` total)**, fast **FP16 Tensor Cores** (**no native BF16** → mandatory FP16 AMP + `GradScaler` + FP32 `_masked_log_softmax` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), paired with **4 vCPUs** (`~29–30 GB` host RAM) and a **12.0-hour hard session cutoff** (`30 h/wk` quota).
* **Empirical Bottleneck (`v6–v14b`):** Under `2× T4 DDP`, `65–75%` of wall time is **CPU-bound environment simulation & CPU opponent inference** (`4 vCPUs`), while **>50% of the 30 GB T4 VRAM sits idle**. In `v14b` (`2.51M` params, `max_frames_per_microbatch=512`), mixed `25% Everlight + 15% search_d1` sustained **`88–91` non-eval `sps`** cleanly within VRAM limits.
* **Core Optimization Principle:** Keep `crforge` simulation lean (`2` JVM threads per rank = `4` total, `OMP_NUM_THREADS=1`), **move neural opponent inference (`Everlight`, Clean-Room Multi-Deck Policy, PFSP snapshots) onto the T4 GPUs in batched FP16**, and size per-rank minibatches to stay well below `15.0 GB` VRAM on `2.42–2.51M` Backbone A.

### 3.2 Exact Per-T4 VRAM Budget (`2.42M` Production Backbone A)

| Allocation Component (Per T4 Rank, `2.42M` Params) | Peak VRAM | Sizing Rule & Implementation Notes |
| :--- | :---: | :--- |
| Learner `2.42M` FP32 weights + AdamW `(m, v)` + grads | `~40 MB` | Negligible (`~10 MB` weights + `~30 MB` optimizer/grads). |
| `anchor_model` + `frozen_bc_model` + `ema_model` + up to `50` FP16 PFSP snapshots | `~260 MB` | Store historical PFSP snapshots in FP16 (`~4.8 MB` each); cache active `_opp_models`. |
| Local GPU-batched `Everlight` FP16 subprocess (`Phase 2+`) | `~180 MB` | `~16M` param model in FP16 + batched observation buffers on local T4 rank. |
| GPU Rollout Buffer (`24 envs/rank × 192 steps = 4,608` frames) | `~350 MB` | Single-upload rollout tensor slice with compact `uint8/int16/float16` storage. |
| Peak FP16 Forward+Backward Activations (`C=96, 6 blocks, tile_hidden=32`) | **`~6.0–8.5 GB`** | Enforce **`<= 1,152` frames/minibatch/rank** (`seq_len=32`: `24 envs × 192 steps / 4 minibatches = 36 seqs = 1,152 frames/mb`; `v14b` verified `512` frames/mb VRAM-safe at `2.51M`). `bc_aux` runs in a **separate backward pass** inside `_distributed_amp_step(aux_loss_fn=...)` so activations never stack! |
| **Total Peak VRAM per T4** | **`~7.0–9.5 GB / 15.0 GB`** | **`>5.5 GB` safety headroom** (eliminates `v7`-era OOMs and NCCL memory spikes). |

> [!IMPORTANT]
> **Fix Minibatch Guardrail in [train_royaleengine.py](../scripts/kaggle_kernel/train_royaleengine.py#L179-L184):** The current DDP heuristic halves `num_minibatches` whenever `num_envs // n_gpus < 32`, which would halve `num_minibatches: 8 → 4` (good at `48` total envs = `1,152` frames/mb), **but** if `steps_per_rollout=256` or `num_envs=64` were passed without clamping, per-rank minibatch frames could spike and OOM a 15 GB T4. Replace that heuristic with an explicit `per_rank_max_frames_per_mb: 1152` auto-calculator.

### 3.3 Eliminating the Phase-2 `Everlight` & `SearchTeacher(d=1)` CPU Throughput Trap

1. **Audit Finding:** [fl_royale_adapter.py](../teachers/fl_royale_adapter.py) originally ran `serve_policy.py` over single-episode CPU JSON-lines RPC (`95.2 ms/decision`). Wiring batched CUDA FP16 `Everlight` (`op: "act_batch"`) plus `search_d1` in `v14b` kept `2.51M` Phase 2B DDP at **`88–91` non-eval `sps`** (`4 vCPUs`) rather than collapsing below `20 dec/s`, while confirming CPU `crforge` + `SearchTeacher(d=1)` remains the primary rate-limiter on `2× T4`.
2. **Fix 1 — GPU-Batched Multi-Session `Everlight` Subprocess Server (`v14+`):**
   * Preserve clean-room subprocess isolation (zero `FirstLight_CR` Python imports in RoyaleEngine).
   * Package `FirstLight_CR` (`yes-delay` + `v15-general-il100-kl5e-2-v80.pt`, 64 MB) as private Kaggle dataset `izyghk/firstlight-everlight-v15` (mounted under `/kaggle/input/` alongside `crforge-prebuilt-17456` and `royaleengine-secrets`).
   * Keep multi-episode session multiplexing (`episode_id` keyed tensors + `op: "act_batch"`) with **FP16 CUDA inference** (`1` persistent subprocess per DDP rank pinned to `cuda:{local_rank}`, `~180 MB` VRAM).
3. **Fix 2 — Budgeted `SearchTeacher(d=1)` & Fast Graduation to GPU-Native Opponents:**
   * Keep live PPO `search_d1` strictly budgeted (`top_k=4`, `horizon=10` ticks = 2.5s lookahead on `<= 10–15%` of envs) to avoid saturating the 4 vCPUs on `2× T4`.
   * In Phase 2B, train our own **`2.42–2.51M` Clean-Room Multi-Deck Opponent Policy**, which runs natively in **batched FP16 inside local T4 VRAM (`~1 ms/batch`)** (or `BF16` on TPU v5e-8 post-XLA PPO port) with zero CPU simulation overhead, enabling Phase 3A league play at higher throughput.
4. **Fix 3 — Fused Kernels & Optional `torch.compile`:** Retain the verified fused cuDNN `nn.GRU` clean-sequence fast-path (`dilated_resnet_gru.py`), pin `threads: 2` per rank (`4` total on T4), `OMP_NUM_THREADS=1`, and benchmark `torch.compile(model._encode_trunk, mode="reduce-overhead")` once `v15` stability is verified.

### 3.4 Kaggle TPU v5e-8 (`20 h/wk` Separate Quota, `9h` Max Session) Architecture & Workload Routing

* **Hardware Envelope & Quota:** Single-host `v5litepod-8` (`ct5lp-hightpu-8t`, Kaggle metadata `"enable_gpu": false, "enable_tpu": true, "machine_shape": "TpuV5E8"`): **8 TPU v5e chips × 16 GB = 128 GB HBM** (`~197 TFLOPs BF16/chip`, `~1.57 PFLOPs` aggregate, `819 GB/s` HBM BW/chip, `400 GB/s` ICI), **native `BF16`** (eliminating `GradScaler` and FP16 overflow), paired with a **separate `20 h/wk` quota** (raising total free Kaggle compute from **`30 h/wk → 50 h/wk` [+67%]**), a **`9.0-hour` hard session cutoff** → enforce **`max_wall_minutes: 480` (`8.0h`, 60-min safety buffer)**, and substantially higher host vCPUs/RAM than 4-vCPU `2× T4` (raw GCP `ct5lp-hightpu-8t` exposes `224 vCPUs / 384 GB RAM`; verify Kaggle's exact container exposure via the 5-min probe before sizing JVM threads).
* **Mandatory 5-Minute TPU VM Environment Probe (Prerequisite):** Before launching multi-hour TPU jobs, run a 5-min Kaggle `TpuV5E8` probe logging `os.cpu_count()`, `free -h`, preinstalled `torch` / `torch_xla` versions + 8-chip PJRT `xmp.spawn` sanity check, and JDK 21 + `crforge` `bench_phase0.py` scaling across `4 / 8 / 16 / 32` JVM threads.

#### Workload Routing Matrix (`2× T4` vs. `TPU v5e-8`)

| Workload / Phase | Primary Target | ROI Tier | Why This Accelerator Wins |
| :--- | :---: | :---: | :--- |
| **`v15` Hog 2.6 EQ PPO (`Everlight`-heavy)** | **`2× T4` (`30 h/wk`)** | **Keep on T4** | CUDA FP16 `Everlight` subprocess is already verified; TPU VMs have no CUDA GPU and `v15` needs immediate RL bug-fix iteration with zero XLA porting latency. |
| **Phase 2B Multi-Deck Opponent Stage-0 BC (`25` decks × `2k–4k` `d=1` eps + BC)** | **`TPU v5e-8` (`20 h/wk`)** | **Tier-1 ROI** | Runs **concurrently** with `v15` on separate quota; high host vCPU/RAM accelerates `SearchTeacher(d=1)` generation and `bc_warmstart.py` (`seq_len=32`) trains cleanly in `BF16` with zero `Everlight` dependency. |
| **Phase 2B/3A Architecture Ablations (`Backbone B`, `Z_2`, `5M–10M`, `P_win` cal)** | **`TPU v5e-8` (`20 h/wk`)** | **Tier-1 ROI** | `128 GB` native `BF16` HBM removes T4 `15 GB` VRAM & FP16 scaling walls and preserves Colab Pro (`100 CU/mo`) for true A100/L4 emergencies. |
| **Phase 3B `ExIt` Search (`fork_exact`) + Distillation (`exit_distill.py`)** | **`TPU v5e-8` (`20 h/wk`)** | **Tier-1 ROI** | Host vCPUs run massive parallel `crforge` `fork_exact` lookahead search while 8 TPU chips distill policy/value targets in `BF16` at **\$0**, saving Modal `\$30/mo` credits for live Game Review & Stage 2 CV. |
| **Phase 2B/3A Clean-Room Multi-Deck RL & Archetype Exploiters (zero-`Everlight`)** | **`TPU v5e-8` (`20 h/wk`)** | **Tier-2 ROI** | Unlocks `+20 h/wk` dedicated clean-room RL (`SearchTeacher`, Multi-Deck Policy, Exploiters, PFSP) once lightweight `torch_xla` static-shape PPO wrapper lands. |
| **Phase 4B Video-CV Replay Detector Training** | **`TPU v5e-8` (`20 h/wk`)** | **Tier-1 ROI** | Textbook static-shape `BF16` vision training over replay frames. |

#### Five Mandatory PyTorch/XLA Compatibility Rules (Audited Against Current Codebase)

1. **Branchless Fixed-`T` GRU on XLA (`models/dilated_resnet_gru.py`):** In `forward_sequence`, bypass the `if not bool(has_done.any()): ... else: torch.nonzero(...)` dynamic-indexing split when `device.type == "xla"` and always execute the branchless `for t in range(t_len)` masked reset loop (`seq_len=32`) so XLA compiles 1 static HLO graph with zero host-sync barriers.
2. **Branchless Static-Shape BC (`training/bc_warmstart.py`):** Replace `if bool(valid_t.any()):`, `policy_valid.any()`, `slot_multi.any()`, and `is_play.any()` host syncs with pure masked `torch.where` / `clamp_min(1.0)` arithmetic, and pad/drop tail chunks (`cur_t < seq_len`) so every forward/backward step sees fixed shape `(seq_len=32, bsz)`.
3. **PJRT + Native `BF16` Without `GradScaler`:** Use `torch_xla` PJRT (`xmp.spawn(..., nprocs=8)` or SPMD), `torch.autocast("xla", dtype=torch.bfloat16)`, `use_grad_scaler=False`, `xm.optimizer_step(optimizer)`, `xm.all_reduce`, and `xm.mark_step()` instead of NCCL/`GradScaler`.
4. **Static-Shape Padding for XLA PPO (`training/ppo_learner.py`):** Before running RL on TPU, eliminate dynamic batch shapes in `fast_chain` (`active_s`), `by_sid` `snap_envs`, and variable `n_seq` rollout chunk counts via fixed-bucket padding + output masking (or host-CPU actor inference + static-batch TPU learner).
5. **No CUDA `Everlight` Subprocess on TPU VMs:** TPU VMs lack CUDA GPUs; keep `Everlight`-heavy PPO on `2× T4` and route strictly clean-room opponents (`SearchTeacher`, Clean-Room Multi-Deck Policy, PFSP snapshots, Archetype Exploiters) to TPU v5e-8 RL runs.

### 3.5 Multi-Session Orchestration & Dual-Pool Training Budget (`50 h/wk` Combined)

1. **Zero-Waste Session Start (HF-Cached Stage-0 Artifacts):** Run Stage 0 BC once (`~40 min` on `2× T4` for Hog 2.6 EQ; on `TPU v5e-8` for 25-deck Multi-Deck BC) and upload `bc_init_*.pt` + `bc_aux_chunks_*.pt` to HF Hub. Every subsequent RL session skips BC completely and starts PPO at `upd 1` (or `--resume`) in `<2 min`.
2. **Graceful Wall-Clock Self-Termination (`630m` on `2× T4` / `480m` on `TPU v5e-8`):** Before each update, rank 0 checks elapsed wall time and broadcasts a stop flag across ranks (`torch_dist` or `xm`). When elapsed reaches **`max_wall_minutes: 630`** (`10.5h` on `12h` `2× T4`, 90-min buffer) or **`max_wall_minutes: 480`** (`8.0h` on `9h` `TPU v5e-8`, 60-min buffer), rank 0 writes a full atomic checkpoint (`model`, `ema_model`, `optimizer`, `grad_scaler`, `anchor_model`, `frozen_bc_model`, `pfsp_pool`, `update_step`, `env_steps`, `metrics.jsonl`), flushes Hugging Face sync, copies `metrics.jsonl` to `/kaggle/working/`, and exits `0` cleanly — completely eliminating `CANCEL_ACKNOWLEDGED` truncation.
3. **Dual-Pool Multi-Session Training Budget (`2× T4` `30 h/wk` + `TPU v5e-8` `20 h/wk` = `50 h/wk` Free Quota):**

| Stage | Primary Accelerator | Model & Envs | Effective `dec/s` | Compute Budget | Steps / Updates | Primary Output & Gate |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Stage 0 BC (`v14/v15` Hog)** | `2× T4` *(cached)* | `2.51M`, `400` raw (`800` mir) eps, `d1_prob=0.40`, `12` ep | — | **`~0.7h`** (done/cached) | `~180k` frames | Cached `bc_init_2p4m_v14.pt` + `bc_aux_chunks_v14.pt` on HF |
| **Phase 2A/2B (`v14b → v15` Hog EQ)** | **`2× T4` (`10.5h`/sess)** | `2.51M`, `48` envs (`24/rank`), `steps=192`, `Everlight + d1 + self_snapshot` | `88–110/s` | **2–3 sessions (`21–31h`)** | `600 → 1,200+` upd (`~11M+` dec) | Resume `v14b` `u599` w/ 5 fixes; handoff at stable `d=1/EL`; **`>45–50%` vs `Everlight`** |
| **Phase 2B (Multi-Deck Opp)** | **`TPU v5e-8` BC + RL** *(or `2× T4` RL)* | `2.51M` across 25 meta decks (`2k–4k` `d=1` eps BC on TPU, then clean-room RL) | `155–220+/s` | **1–2 TPU sess (`8–16h`) + 1–2 RL sess** | `1,100` upd (`~10.1M` dec) | Clean-room 25-deck opponent (**>=75% vs `d=1`**) run parallel to `v15` |
| **Phase 3A (PFSP + Exploiters + `v3.1` Scaling)** | **`2× T4` League + `TPU v5e-8` `v3.1` / Exploiters** | Scale to **`~6.3M–10M+` `Z_2`-equivariant `ObsEncoder v3.1`** (all 4 tower troops) + multi-cycle PFSP (`35%` Multi-Deck, `25%` Hard-Counter Exploiters, `20%` `FL_CR`, `20%` Mirror) on `2× T4` + `TPU v5e-8` | `170–205/s` (T4) | **5–6 T4 sess + 3–4 TPU sess** | `~4,000+` upd (`~38M+` dec) | Dominates counters (`LavaLoon`, `Splashyard`, `X-Bow`, `Bait`, `Recruits`, `Miner Poison`) + all 4 tower troops |
| **Phase 3B (250ms Micro + Pure-Win Self-Play + Multi-Round `ExIt`)** | **`2× T4` RL + `TPU v5e-8` `ExIt`** | `decision_ticks=5` (opt. `2–4`), `delay_wrapper` OFF for uncapped super-human mode (opt. `3–7t` human-parity eval), `alpha_stage→0`, `bc_kl/frozen_bc_kl→0`, `P_win` cal; multi-round `fork_exact` + distill on `TPU v5e-8` | `110–135/s` (T4) | **3–4 T4 sess + 3–4 TPU `ExIt` sess** | `~1,500+` upd (`~14M+` dec) | **`>= 80–85%` raw (`>= 90%` w/ search) vs `Everlight`**, **`>= 75%` vs `hog26-spec`**, **`28/28` core drills**, **`>= 45–50%` vs fresh Exploiters** |
| **Phase 4B (Video-CV Detector)** | **`TPU v5e-8`** *(train)* / **Modal** *(serve)* | Fixed-crop HUD OCR + troop/card detector (`BF16`) | — | **1–2 TPU sess (`8–16h`)** | Offline CV epochs | Track B `.mp4` → `crforge` resync parser at **\$0** training cost |

### 3.6 Full \$0 Compute & Storage Ecosystem

| Resource | Free Allocation | Exact Role | Hard Rules & Guardrails |
| :--- | :--- | :--- | :--- |
| **M1 MacBook Air** | Local (8 cores, 8 GB RAM) | Dev, unit & micro-tests, `5`-upd smoke checks, LibGDX/web replay inspection. | Always use `.venv/bin/python` (3.12.3) + JDK 21 ([jvm_utils.py](../sim/jvm_utils.py)). Never run multi-hour RL locally. |
| **Kaggle Notebooks (`2× T4`)** | ~30h/wk (~120h/mo), `2× 15 GB` VRAM, 4 vCPUs, 12h cap | **`Everlight`-Heavy RL Workhorse:** `v15` Hog 2.6 EQ continuation & Phase 3A/3B main league with CUDA FP16 opponents (`max_wall_minutes: 630`). | Sync every **15–20 min** via [checkpoint_sync.py](../infra/checkpoint_sync.py). Resume seamlessly via `--resume` + HF-cached Stage 0. |
| **Kaggle Notebooks (`TPU v5e-8`)** | **~20h/wk separate quota (~80h/mo)**, `8× 16 GB = 128 GB` BF16 HBM, high host vCPU/RAM, 9h cap | **Parallel CPU/Static-Shape Workhorse:** Phase 2B Multi-Deck BC, `ExIt` search + distillation, `Backbone B` / `Z_2` ablations, clean-room Exploiters (post-XLA PPO port), Phase 4B CV training (`max_wall_minutes: 480`). | Run mandatory 5-min `TpuV5E8` probe first; enforce branchless XLA/static shapes + native `BF16` (no `GradScaler`); never route CUDA `Everlight` subprocesses to TPU VMs. |
| **Google AI Pro (Colab)** | 100 CU/mo | **True A100/L4 Emergency Bursts Only:** Offload `Backbone B` / `Z_2` / `P_win` sweeps to `TPU v5e-8` first; reserve Colab CUs strictly for single-node CUDA bursts. | **Never burn CUs on T4.** Verify >=8 vCPUs before A100 runs. |
| **Oracle Always Free ARM** | 4 Ampere A1 OCPUs, 24 GB RAM (24/7) | **(1) 24/7 Eval Daemon:** [oci_eval_daemon.py](../infra/oci_eval_daemon.py).<br>**(2) Live Website Backend + Arena:** FastAPI + WebSockets + `crforge` matches + SQLite. | Provision early via [oci_bootstrap.sh](../scripts/oci_bootstrap.sh). Serve ONNX INT8 / PyTorch CPU (~20–40 ms/step). |
| **Modal (Starter)** | \$30/mo free credits | **Production Burst Inference:** Parallelized 2-ply Game Review (`<20s/match`) & Stage 2 Video-CV user `.mp4` parsing (with `ExIt` offloaded to `TPU v5e-8`). | Strict container timeouts (`<= 120s` per review job); scale to zero when idle. |
| **Storage & Web Hosting** | HF Hub (unlimited private) + Cloudflare R2 (10 GB free) + CF Pages/Vercel | HF Hub stores model tarballs & `metrics.jsonl`; R2 stores `.replay.json` / `.analysis.json`; CF Pages/Vercel hosts Next.js frontend. | Retention pruning (`latest` + `best_det` + top-K + milestones) in [checkpoint_sync.py](../infra/checkpoint_sync.py). |

---

## 4. Updated Technical Architecture Specification (Bot Engine — `encoder v3.0` + `v14` Upgrades)

### 4.1 Deck Mechanics & Post–September 29, 2025 Rules

* **Target Deck ([deck_pool.py](../sim/deck_pool.py)):** `HogRider`, `Firecracker` (`SLOT_EVOLUTION=1`), `Cannon` (`SLOT_EVOLUTION=1`), `Skeletons`, `ElectroSpirit`, `Earthquake`, `BarbLog`, `MightyMiner` (`King_PrincessTowers`).
* **Post–Sept 29, 2025 Rules (Verified in `crforge` `17.456.261206`):** Standard **4-card cycle** for all cards including live Champions (no 3-card cycle), simultaneous multi-Champion copies with `ability_unit` retargeting strictly to the **newest deployed copy**, and `ABILITY_SLOTS = 2` supporting up to 2 Champions/Heroes (`s.ability(0)`, `s.ability(1)`).
* **Full `18×32` Tile Precision:** Anti-EQ Cannon spacing, Evo Firecracker King-activation avoidance, Skeleton surrounds, and Barbarian Barrel timing require full `18×32` resolution.

### 4.2 Environment, Decision Cadence & Reactive Micro Progression

* **Phase 2A–2B (`decision_ticks=10` [500 ms] + `fast_chain_ticks=1` [50 ms], `max_fast_chain=3`):** Proven in `v5–v13` to give 2× longer horizon credit assignment per 192-step rollout while preserving exact 50 ms intra-decision card cycle ordering (`Skeletons -> Firecracker`, `Hog + Earthquake`). Semi-MDP GAE discounts by `dt_ticks`.
* **Phase 3B Super-Human Micro Reflexes (`decision_ticks=5` [250 ms], optional `2–4` ticks [100–200 ms] + `fast_chain_ticks=1`):** Before final ladder evaluation, fine-tune at **250 ms macro cadence** (or `100–200 ms` rapid response, cutting reaction lag vs fast `GoblinBarrel` / `HogRider` / prediction spells). Native `crforge` `PLAY_DELAY_TICKS=20` (1.0s) remains enforced; [delay_wrapper.py](../sim/delay_wrapper.py) (3–7 tick human reaction jitter) stays **OFF in Uncapped Fair Super-Human Mode** and is enabled strictly as an **optional human-parity evaluation / web-sparring mode**.

### 4.3 Asymmetric CTDE Observation Space (`encoder v3.0`, Verified)

1. **Spatial Tensor `(B, 24, 32, 18)` + Friendly/Enemy Vocab ID Maps:** Dynamic unit states, 24 normalized `crforge` card stats ([card_stats.py](../features/card_stats.py)), 16-dim learned ID embedding (`id_dropout_p=0.0` in PPO; `0.20–0.25` in BC/`ExIt`), tower HPs/King flags, river/bridges, and 4 per-slot legality masks.
2. **Actor Global `(B, 110)` + `enemy_seen` `(B, 8, 10)`:** Match clock/multiplier, elixir & `elixir_reserved`, 14-dim permutation-invariant hand summary, 16-dim native pending + 12-dim extra delay pending, 46-dim dual Champion/Hero ability context (`2 × [8 + 15-class one-hot ability_state]`), 3-dim FoW belief scalars, plus DeepSets `enemy_seen` with 5-way `cards_until_hand` cycle-distance one-hot ([fog_of_war.py](../sim/fog_of_war.py)).
3. **Critic Privileged `(B, 80+)` (Training-Only):** Exact opponent hand/queue/elixir/evo/abilities + **`opp_tier` one-hot** (expanded in `v14` from 4 → **5 tiers**: `0: random/wait`, `1: scripted`, `2: search_d0/d1`, `3: everlight`, `4: self_snapshot/multi_deck/exploiter`). Bit-for-bit Actor/`V_obs` FoW isolation verified.

### 4.4 Factorized Policy, `2.42M` Backbone A, Calibrated `P_win` Head, & Symmetry/Entity Upgrades

* **Backbone A (`DilatedResNetGRU`, `~2.42M` params in [phase1_default.yaml](../configs/phase1_default.yaml)):**
  * Spatial trunk: `C=96`, 6 Dilated FiLM ResBlocks (`dilations=[1, 2, 4, 1, 2, 4]`), `global_dim=192`, `gru_dim=256`.
  * Factorized 3-stage head ([action_heads.py](../models/action_heads.py)): `ActionType(4)` (`wait_bias=0.0`, `LayerNorm`, ability-ctx) → permutation-equivariant DeepSets `CardSlot(4)` → CoordConv + FiLM spatial decoder (`tile_hidden=32`, `tile_prior_rank=4`, `spatial_grad_scale=0.40`).
* **Three Value / Calibration Outputs ([critic.py](../models/critic.py)):**
  1. `V_full(s_full) ∈ [-1, 1]`: Privileged CTDE critic for low-variance PPO GAE advantages.
  2. `V_obs(s_obs) ∈ [-1, 1]`: Detached (`detach_v_obs=True`) 2-layer `128-d` MLP + LayerNorm predicting shaped Actor-observable return.
  3. **`[NEW v14]` `P_win(s_obs) ∈ (0, 1)`:** Detached (`detach_v_obs=True`) calibrated **Win-Probability Head** trained via **Binary Cross-Entropy directly on undiscounted match outcomes $y \in \{0.0, 0.5, 1.0\}$** (with post-hoc temperature scaling on held-out gauntlet matches). Solves `v13`'s shaping compression (`V_obs=+0.55` on 100% wins) and directly drives the Chess.com-style Eval Bar from Phase 2A onward.
* **EMA (`0.995`) Shadow Weights:** Track shadow EMA weights in `PPOLearner` for `det_eval`, `best_det.pt`, ONNX export, and website serving.
* **Symmetry, Tower-Troop Observability & Super-Human Capacity Scaling:**
  * Phase 2A/2B (`2× T4`, `encoder v3.0`, `2.42–2.51M`): Keep `mirror_augment=True` + crisp `logit_mse` + `mirror_average=True` at eval (`1666.7` Elo in `v18`).
  * Phase 3A/3B (`TPU v5e-8`, `128 GB` native `BF16` HBM): Scale to **`~6.3M–10M+` exact `Z_2` Reflection-Equivariant `ObsEncoder v3.1`** (`configs/phase3_tpu_v31_exit.yaml`, encoding all 4 tower troops + Dagger Duchess / Royal Chef resource gauges with `mir_tv_tile = 0.0000` in 1× forward pass), and benchmark optional **Backbone B (`HybridEntitySpatialNet`, ~3.5–10M)** — promoting whichever wins Elo per compute-hour.

### 4.5 Reward, Regularization & Anchor Handoff Schedule Across Phases

| Parameter | Phase 2A Early (`v14`, `upd 1–600`) | Phase 2A Late (`upd 601–1,200`) | Phase 3A (PFSP + Exploiters) | Phase 3B (Super-Human Polish) |
| :--- | :---: | :---: | :---: | :---: |
| **`beta_hp` / `alpha_stage`** | `0.35` / `1.0` | `0.35` / `1.0` | `0.20` / `0.50` | `0.0` / **`1.0 → 0.0`** |
| **`gamma` / `gae_lambda`** | `0.998` / `0.97` | `0.998` / `0.97` | `0.999` / `0.97` | `0.9995` / `0.98` |
| **`lambda_leak` / `lambda_king`** | `0.10` / `0.15` | `0.08` / `0.15` | `0.04` / `0.10` | `0.01` / `0.0` |
| **`bc_kl_coef` (EMA anchor)** | `0.035 → 0.010` (`400u`) | `0.010` | `0.005` *(re-anchored)* | **`0.0`** *(zero tether)* |
| **`frozen_bc_kl_coef`** | `0.025` (`bc_init`) | **`0.010`** *(handoff to Ph2A champ)* | `0.003` | **`0.0`** *(zero tether)* |
| **`bc_aux_coef` (stratified, all ep)** | `0.045 → 0.025` | `0.015 → 0.005` | **`0.0`** *(replaced by `ExIt`)* | **`0.0`** |
| **`lr` schedule (cosine)** | `3.0e-4 → 3.0e-5` | `1.5e-4 → 3.0e-5` | `1.0e-4 → 2.0e-5` | `5.0e-5 → 1.0e-5` |
| **`decision_ticks` / `delay_wrapper`** | `10` / `off` | `10` / `off` | `10` / `off` | **`5` (250ms, opt. `2–4`)** / **`off` (opt. `3–7t` human-parity eval)** |

### 4.6 Super-Human Strength Multiplier: Decision-Time Lookahead Search & Multi-Round `ExIt` (`search/rollout_search.py`, `training/exit_distill.py`)

Built on [crforge_snapshot.py](../sim/crforge_snapshot.py) (`101–136 µs/fork`, `11.16 ms` per 8-cand 5s lookahead), serving as our **AlphaZero/Stockfish strength multiplier** both offline (`ExIt` self-improvement loop on `TPU v5e-8`) and at inference (real-time decision-time lookahead / MCTS):

1. **Candidate Expansion:** At state $s_t$, collect `WAIT`, open abilities, and top-$K$ ($K=4\text{–}6$) card+tile actions from $\pi_\theta(s_t)$ filtered by spatial non-maximum suppression (`radius=2` tiles) so candidates represent distinct tactical plays.
2. **Batched Short-Horizon Rollout:** Fork via `fork_exact` (training `ExIt`) or `fork_fair` (`2–3×` determinized unseen enemy hands under Fog of War), apply candidate $a_i$, and roll forward $H \in [5\text{s}, 12\text{s}]$ using policy playouts (or 2-ply minimax over opponent's top 3 replies in Stage 2).
3. **Leaf Scoring:** Evaluate leaves using calibrated `P_win(s_obs)` (or `V_full` in `ExIt` / God-View), averaging across determinizations.

---

## 5. Chess.com-Style Evaluation Website & Game Review Platform

### 5.1 Product Experience & Three-Column Game Review UI

1. **Left — Animated Win-Probability Eval Bar:** Driven by calibrated `P_win(s_obs)` (`0%–100%`), with an instant **"Fog-of-War (Fair) vs. God-View (`V_full`)" toggle** so players distinguish objective hidden-info threats from true observable mistakes.
2. **Center — `18×32` Interactive HTML5 Canvas 2D Arena:**
   * Smooth 20 Hz replay playback (`0.5× / 1× / 2×`, scrubbable timeline, jump-to-next-blunder).
   * Renders troops, buildings, projectiles, Princess/King HP bars, Evo diamond counts, Champion ability cooldowns, and active spell zones (`Earthquake`, `Firecracker` sparks, `Cannon` barrage).
   * Visual move overlays: **Green Best-Move tile/arrow** vs. **Red/Amber Played-Move tile**, one-click **"Show Refutation"** and **"Show Best Line"** 8–12s `crforge` branch animations, and **"Practice From This Position"** (launches a live `crforge` WebSocket match against Hog 2.6 EQ from that exact tick).
3. **Right — Game Review & AI Coach Panel:**
   * Interactive **Win-Probability Timeline Chart** with clickable `!! / ★ / ?! / ? / ??` markers.
   * **CAPS-Style 0–100 Accuracy Score** (overall + Single / Double / Triple Elixir + Offense / Defense / Elixir Discipline / Cycle Control).
   * Timestamped Move List and **AI Coach Card** grounded in deterministic JSON diffs.

### 5.2 Dual Replay Ingestion Pipeline (Zero Supercell ToS Risk)

* **Track A (Day-1 Zero-CV, Tick-Exact):**
  1. Built-in **"Play vs. Hog 2.6 EQ Bot"** live WebSocket arena hosted on OCI ARM (`crforge`), automatically recording a tick-exact `.replay.json` and opening instant post-game Game Review.
  2. Direct `.replay.json` upload/sharing + curated showcase gallery (bot vs `Everlight`, bot vs meta decks, human vs bot).
* **Track B (Phase 4B Expansion — Real Ladder Video-to-`crforge` Replay Parser):**
  1. User uploads a 3–5 min Clash Royale screen recording (`.mp4` / `.mov`), processed asynchronously on **Modal**.
  2. Fixed-crop HUD OCR (match clock, elixir bar, tower HPs) + lightweight card/unit detector extracts `(card_id, col, row, tick, side)` deploy events.
  3. Reconstructs a tick-exact `crforge` match via `SnapshotManager.start_from_replay` with **periodic 10–15s state resyncs** so minor CV timing jitter never cascades into physics divergence, then feeds into `critique/analyzer.py`.

### 5.3 Counterfactual Blunder Detection, Classification & CAPS Accuracy (`critique/analyzer.py`)

* Scan every user play plus key passive windows (every ~1.5–2.0s when `elixir >= 5.0` or active enemy threat on own half).
* Run `rollout_search.py` (2-ply minimax, $H=6\text{–}10\text{s}$, 2–3× `fork_fair` unseen-hand determinizations) to compute $P_{\text{win}}(s_t, a^*)$, $P_{\text{win}}(s_t, a_{\text{user}})$, and counterfactual win-probability drop $\Delta P = P_{\text{win}}(s_t, a^*) - P_{\text{win}}(s_t, a_{\text{user}})$:

| Classification | Badge | Exact Trigger Rule |
| :--- | :---: | :--- |
| **Brilliant** | `!!` | $\Delta P \le 1\%$ AND non-obvious (not shallow policy top-1, or `>= 10%` better than 2nd-best move) |
| **Best** | `★` | $\Delta P < 2\%$ |
| **Excellent / Good** | `✓` | $2\% \le \Delta P < 6\%$ |
| **Inaccuracy** | `?!` | $6\% \le \Delta P < 12\%$ |
| **Mistake** | `?` | $12\% \le \Delta P < 22\%$ |
| **Blunder** | `??` | $\Delta P \ge 22\%$ (or premature King Tower activation costing `>= 10%`) |
| **Missed Win** | `✕` | $P_{\text{win}}(a^*) \ge 0.90$ and $P_{\text{win}}(a_{\text{user}}) \le 0.65$ (e.g., missed `Earthquake` finish) |

* **Fog-of-War Attribution:** Tag every Mistake/Blunder as **`Observable Blunder`** (refuted using revealed cards in `enemy_seen`) or **`Hidden-Info Risk`** (refuted only by an unrevealed card in `enemy_unseen_slots`).
* **CAPS-Style Accuracy Score:** $\text{Accuracy} = 100 \cdot \exp\!\big(-k \cdot \overline{\Delta P}_{\text{weighted}}\big)$ across evaluated decisions, calibrated so `Everlight` scores ~82–88, top-ladder human pros score ~90–94, and the **super-human Hog 2.6 EQ engine** defines the ~96–99+ reference ceiling.

### 5.4 Zero-Hallucination LLM Coach (`critique/coach.py`)

* Pass **only** a strict deterministic JSON fact sheet to the LLM (never ungrounded guesses): `{time_s, elixir_phase, own_elixir, est_enemy_elixir, user_move, best_move, tile_diff, win_prob_before, win_prob_user, win_prob_best, delta_p, classification, fow_tag, tower_hp_delta_10s, elixir_trade_delta, king_activated, evo_cycle_impact, refutation_events, best_line_events}`.
* Served via low-cost/free LLM API tier (Gemini Flash / Groq / OpenRouter) with content-hash caching in R2/SQLite so repeat replay views cost \$0.

### 5.5 Web Platform Deployment Stack (`web/`, \$0 Marginal Cost)

* `web/frontend/`: Next.js (App Router) + TypeScript + Tailwind + HTML5 Canvas 2D arena + interactive eval timeline → **Cloudflare Pages** or **Vercel Hobby (\$0)**.
* `web/backend/`: FastAPI + WebSockets + `crforge` worker pool + ONNX INT8 / PyTorch CPU `PolicyWrapper` (~20–40 ms/step on Ampere A1) + SQLite → **Oracle Always Free ARM (4 OCPUs, 24 GB RAM, \$0 24/7)**.
* Serverless heavy bursts (parallelized 2-ply Game Review `< 20s/match` + Stage 2 Video-CV) → **Modal (\$30/mo free tier)**.
* Replay/analysis artifact storage → **Cloudflare R2 (10 GB free)**.

---

## 6. Modular Repository Structure (Live Status)

```text
royaleengine/
├── pyproject.toml                   # [DONE] Package metadata, deps (dev, fl, r2), ruff/pytest config
├── configs/
│   ├── phase0.yaml                  # [DONE] Phase 0 paths, benchmark grid, checkpoint sync config
│   ├── phase1_default.yaml          # [DONE] 2.42M Backbone A config (update in v14)
│   ├── phase1_smoke.yaml            # [DONE] 642k smoke config (validated across v1-v13)
│   ├── phase2_hog26_2p4m.yaml       # [DONE] Production 2.42M + Phase 2 Everlight/d=1 + 10.5h T4 DDP config
│   ├── phase2b_hog26_2p4m.yaml      # [DONE] Phase 2B continuation config (v15-v19 on 2x T4 DDP)
│   └── phase3_tpu_v31_exit.yaml     # [DONE] Scaled ~6.3M Z_2-equivariant ObsEncoder v3.1 + TPU v5e-8 ExIt config
├── sim/
│   ├── jvm_utils.py                 # [DONE] JDK 21 auto-discovery for JPype, crforge path resolution
│   ├── deck_pool.py                 # [DONE] HOG_26_EQ + 25 meta decks + 4 tower troops + SLOT_EVO/HERO
│   ├── crforge_snapshot.py          # [DONE] SnapshotManager (fork_exact, fork_fair, lookahead, start_from_replay)
│   ├── crforge_env.py               # [DONE] Vectorized RL env (500ms/250ms macro + 50ms fast-chain, leak/stall)
│   ├── fog_of_war.py                # [DONE] Strict Actor-observable 4-card cycle, enemy_seen, est. elixir
│   ├── action_space.py              # [DONE] Factorized WAIT | PLAY(slot,x,y) | CHAMP_ABILITY_0/1 + masks
│   └── delay_wrapper.py             # [DONE] Extra 3-7 tick reaction delay + Markov pending obs (Phase 3B)
├── teachers/
│   ├── fl_royale_adapter.py         # [DONE -> v14 GPU act_batch] Clean-room Everlight subprocess adapter
│   └── search_teacher.py            # [DONE] Clean-room depth 0/1/2 lookahead + minimax teacher across 25 decks
├── features/
│   ├── card_stats.py                # [DONE] 24 normalized crforge stats across 92 cards + EV1/Hero/Champ
│   ├── encoder.py                   # [DONE] Vectorized CTDE encoder v3.0 / v3.1 (5-tier opp_tier + tower troops)
│   ├── tower_troop.py               # [DONE] Simulator-agnostic TowerTroopObs contract (v3.1) & resource tracker
│   └── mirror.py                    # [DONE] NumPy + Torch 18x32 horizontal flip & replay mirroring
├── models/
│   ├── dilated_resnet_gru.py        # [DONE] Backbone A (2.42M default / 642k smoke), fused cuDNN GRU, ONNX export
│   ├── action_heads.py              # [DONE] Autoregressive ActionType(4) -> DeepSets Slot(4) -> FiLM Spatial(576)
│   ├── critic.py                    # [DONE -> v14 P_win] Dual CTDE V_full + V_obs + calibrated BCE P_win head
│   └── hybrid_entity_net.py         # [Phase 3] Optional Backbone B (Entity Transformer + Spatial U-Net)
├── training/
│   ├── reward.py                    # [DONE] Potential tower HP + leak + premature King activation + annealing
│   ├── bc_warmstart.py              # [DONE] Stratified BC warm-start + mirror MSE + aux chunks
│   ├── ppo_learner.py               # [DONE] Recurrent CTDE DDP PPO + AMP + SIL + sync + resume
│   ├── tpu_exit_trainer.py          # [DONE] TPU v5e-8 host-CPU ExIt orchestrator (v3.1 multi-deck/tower)
│   ├── tpu_xla_worker.py            # [DONE] Pure PyTorch-XLA TPU v5e-8 BF16 worker for BC & ExIt
│   ├── league.py                    # [Phase 3] PFSP manager (50-100 FP16 VRAM checkpoints + exploiters)
│   └── exit_distill.py              # [Phase 3] Expert Iteration (lookahead search -> policy/value distillation)
├── search/
│   └── rollout_search.py            # [Phase 3] Policy-guided top-K NMS rollout / 2-ply minimax on SnapshotManager
├── critique/
│   ├── analyzer.py                  # [Phase 4 Web] Counterfactual delta-P blunder detector, CAPS, refutation clips
│   └── coach.py                     # [Phase 4 Web] Zero-hallucination LLM coach over deterministic JSON diffs
├── eval/
│   ├── micro_tests.py               # [DONE] 28 deterministic Hog 2.6 EQ drills (post-Sept 2025 4-card cycle)
│   ├── gauntlet.py                  # [DONE -> v14 mirror_average default] PolicyWrapper, EloTracker & multi-deck gauntlet
│   └── replay_export.py             # [DONE -> v14 P_win timeline] LibGDX replay.json + analysis.json exporter
├── infra/
│   ├── checkpoint_sync.py           # [DONE] Atomic tar.gz + SHA-256 manifest + corruption fallback (local/hf/r2)
│   └── oci_eval_daemon.py           # [DONE] 24/7 Oracle ARM ONNX INT8 / PyTorch CPU Elo & micro-test evaluator
├── web/                             # [Phase 2B MVP -> Phase 4 Full]
│   ├── frontend/                    # Next.js + Tailwind + 18x32 Canvas 2D Arena + Eval Graph (CF Pages/Vercel)
│   └── backend/                     # FastAPI + WebSockets + crforge Arena + R2 + Modal Critique Client (OCI ARM)
├── scripts/
│   ├── bench_phase0.py              # [DONE] Throughput, fork_from, and lookahead benchmark runner
│   ├── kaggle_bootstrap.sh          # [DONE] Kaggle T4 setup script
│   ├── oci_bootstrap.sh             # [DONE] OCI Ampere A1 ARM setup script
│   └── kaggle_kernel/               # [DONE -> v14+TpuV5E8] 2x T4 DDP runner + TpuV5E8 probe/BC/ExIt metadata & runner
├── tests/                           # [DONE] 9 automated pytest suites covering sim, features, models, PPO, eval, sync
├── docs/
│   ├── implementation_plan.md       # [DONE] Master plan (#1 Top Ladder & Super-Human goal, dual-pool T4/TPU)
│   ├── phase0_report.md             # [DONE] Phase 0 benchmarks & parity report
│   ├── phase0_bench_m1.json         # [DONE] Raw M1 Air benchmark telemetry
│   ├── phase1_report.md             # [DONE] Phase 1 completion report
│   ├── tower_troop_obs_design.md    # [DONE] Simulator-agnostic ObsEncoder v3.1 tower-troop design spec
│   └── kaggle_v5..v18_audit_report.md # [DONE] 14 full forensic audit reports (v5 through v18)
└── third_party/                     # [gitignored binaries + tracked SOURCES.md]
```

---

## 7. Revised Phased Implementation Roadmap & Exit Gates

### Phase 0 & Phase 1 (`v1–v13`) — Completed & Verified ✅

* **Phase 0 ([phase0_report.md](phase0_report.md)):** `crforge` (`17.456.261206`) verified (`283/283` upstream tests, `10/10` Hog 2.6 EQ parity tests, `90.5k–116.4k ticks/s`, `101–136 µs/fork`), `Everlight` subprocess adapter verified (`92/92` cards, `0` rejected), atomic `CheckpointSyncer` verified.
* **Phase 1 (`v1–v13`, [phase1_report.md](phase1_report.md), [v13 audit](kaggle_v13_audit_report.md)):** Validated 2× T4 DDP FP16 AMP, `encoder v3.0`, 28 deterministic micro-tests, `bc_warmstart` + `bc_aux` + `frozen_bc_kl`, reaching `1631.0 mir / 1550.6 sto / 1490.8 det` Elo, `91.7–100%` vs `SearchTeacher(d=1)`, `0.00%` `@10` freeze, and `0` faults across 50k+ episodes. **Decision: Stop `642k` Phase-1-only loop; execute `v14` upgrades and promote to `2.42M` + Phase 2.**

### Pre-Launch `v14` Engineering Sprint (Mandatory Gate Before Phase 2 Launch — ~1–2 Days Local)

1. **Cure Spell Collapse (`Earthquake` + `BarbLog`):**
   * Refactor `extract_bc_aux_chunks` ([bc_warmstart.py](../training/bc_warmstart.py#L801-L862)) from one shared `is_sb_play` bucket into **stratified quotas**: **`>=40%` spell-only chunks** (`Earthquake`, `BarbLog` at `3.0×` weight), **`>=20%` win-con + building chunks** (`HogRider`, `Cannon` at `1.5×`), `<=40%` general troop chunks.
   * Run `_compute_bc_aux_loss` at `mb_idx == 0` on **all `update_epochs`** ([ppo_learner.py](../training/ppo_learner.py#L2458)) (`3×` cadence), keeping `bc_aux_type_weight=0.0` and `bc_aux_burn_in=8`. Raise Stage 0 `teacher_d1_prob: 0.25 → 0.40`.
2. **Restore Spatial Sharpness (`H_tile <= 2.1`) & Inference Symmetry:**
   * Revert `mirror_kl_tile_weight: 0.40 → 0.30` (`peak_weight=0.10`; Stage 0 `0.015 / 0.25`) and enable `mirror_average=True` by default in evaluation & serving ([gauntlet.py](../eval/gauntlet.py)).
3. **Wire GPU-Batched `Everlight` & Budgeted `SearchTeacher(d=1)` Into PPO:**
   * Upgrade [fl_royale_adapter.py](../teachers/fl_royale_adapter.py) + `FirstLight_CR` service for multi-episode batched FP16 CUDA inference (`op: "act_batch"`), package `izyghk/firstlight-everlight-v15` on Kaggle, wire `"everlight"` and budgeted `"search_d1"` (`top_k=4, horizon=10`) into [ppo_learner.py](../training/ppo_learner.py#L898-L916), and expand `OPP_TIER_INDEX` ([encoder.py](../features/encoder.py#L58-L71)) to 5 tiers.
4. **Add Calibrated `P_win(s_obs)` BCE Head:**
   * Add detached `P_win` head to [critic.py](../models/critic.py), train via BCE on undiscounted match outcomes `{0.0, 0.5, 1.0}` in [ppo_learner.py](../training/ppo_learner.py), and export `p_win` in [replay_export.py](../eval/replay_export.py).
5. **Eliminate Late Oscillation & Noisy `best_det` Locks:**
   * Cosine decay `lr: 3.0e-4 → 3.0e-5`, track **EMA (`0.995`)** shadow weights for eval/export, align `save_every_updates=25` & `det_eval_interval=25`, set `best_det_min_update=200`, and include `SearchTeacher(d=1)` / `Everlight` + micro-tests + card balance in `best_det` gating.
6. **12-Hour 2× T4 DDP Hardening:**
   * Add `max_wall_minutes: 630` barrier-synced graceful exit + full-state `--resume` + HF-cached Stage-0 `bc_init` & `bc_aux_chunks` reuse; enforce `per_rank_max_frames_per_mb: 1152` auto-minibatch sizing in [train_royaleengine.py](../scripts/kaggle_kernel/train_royaleengine.py#L179-L184).
7. **Create `configs/phase2_hog26_2p4m.yaml`:** `2.42M` Backbone A, `48` envs (`24/rank`), `steps=192`, `num_minibatches=4/rank`, escalating curriculum (`upd >= 300`: `search_d1 0.15 + everlight 0.15`; `upd >= 600`: `everlight 0.35`).
8. **Local Verification (`~10 min`):** Run full `pytest`, `ruff check`, a 5-update smoke test verifying stratified spell quotas, `P_win` logging, batched `Everlight` RPC, and `max_wall_minutes` graceful exit.

### Phase 2A/2B `v14–v19` (`2× T4` DDP) + Parallel `TPU v5e-8` `ObsEncoder v3.1 / Z_2` Track

* **Phase 2A/2B `v14–v18` Progress ([v14b audit](kaggle_v14b_audit_report.md) → [v18 audit](kaggle_v18_audit_report.md)):** `v14–v18` validated `2.51M` Backbone A on `2× T4` DDP (`0/350` positive `policy_loss`, `1666.7` anchored Elo `mir`, `76–81%` H2H vs `v15`, `41.7% det / 37.5% sto / 33.3% mir` EMA `Everlight` Meta in `v18`). **`v19` (`21bb7f6`)** is committed on `2× T4` (`@10` clean-midgame standoff fix, unblocked `best_*` gating, stratified `SIL` quota, `EL=0.48` + stochastic `Everlight` diversity), gating on **`>= 45–50%` WR vs `Everlight`** across 25 meta decks, **`>= 90%`** vs `SearchTeacher(d=1)`, **`>= 25–26/28` micro-tests**, and `P_win` Brier `< 0.18`.
* **Parallel `TPU v5e-8` `ObsEncoder v3.1` + `Z_2` Track (`20 h/wk` separate quota):** `features/tower_troop.py`, `training/tpu_exit_trainer.py`, `training/tpu_xla_worker.py`, and `configs/phase3_tpu_v31_exit.yaml` (`~6.3M` `Z_2`-equivariant `ObsEncoder v3.1` across all 4 tower troops) are implemented to bypass the `2.51M` T4 capacity wall and drive multi-round `ExIt` scaling.

### Phase 2B (`TPU v5e-8` BC + Dual-Pool RL + OCI Setup): Clean-Room Multi-Deck Opponent + Website MVP v0.1

1. **Clean-Room Multi-Deck Opponent Stage-0 BC on `TPU v5e-8` (`25` decks + 4 tower troops):** Generate `2,000–4,000` `SearchTeacher(d=1)` multi-deck episodes on TPU VM host vCPUs and train Stage-0 BC in static-shape `BF16` (`max_wall_minutes: 480`), publishing `bc_init_multideck_2p5m.pt` (and `v3.1` weights) to HF Hub.
2. **Multi-Deck RL + OCI Website MVP v0.1:** Run Multi-Deck RL vs `SearchTeacher` + Phase 2A/2B Hog EQ (on `2× T4`, or on `TPU v5e-8` once the static-shape `torch_xla` PPO wrapper lands). Provision OCI Always Free ARM via [oci_bootstrap.sh](../scripts/oci_bootstrap.sh), start 24/7 [oci_eval_daemon.py](../infra/oci_eval_daemon.py), and launch MVP v0.1 (`web/backend/` + `web/frontend/`).
* **Phase 2B Exit Gate:** Multi-Deck Opponent beats `SearchTeacher(d=1)` **`>= 75%`** across 25 meta decks; Website MVP v0.1 live on OCI ARM + Cloudflare Pages.

### Phase 3A (`2× T4` Main League + `TPU v5e-8` `v3.1` Scaling & Exploiters): Multi-Cycle PFSP League & Hard-Counter Exploiters

1. **Scaled `ObsEncoder v3.1` + `Z_2`-Equivariant Backbone (`TPU v5e-8` `128 GB` `BF16`):** Graduate from the `2.51M` `v3.0` T4 workhorse to **`~6.3M–10M+` exact `Z_2` Reflection-Equivariant `ObsEncoder v3.1`** (`configs/phase3_tpu_v31_exit.yaml`, covering `Princess`, `Cannoneer`, `Dagger Duchess`, `Royal Chef`), benchmarking optional **Backbone B (`HybridEntitySpatialNet`)** in `BF16` HBM and promoting whichever wins Elo per compute-hour.
2. **Multi-Cycle PFSP League on `2× T4` (`30 h/wk`, `max_wall_minutes: 630`):** Hold 50–100 FP16 historical checkpoints in T4 VRAM (`~4.8–12 MB` each) and sample via Prioritized Fictitious Self-Play across multiple league cycles:
   * `35%` Adaptive **Clean-Room Multi-Deck Opponent Policy** (latest + PFSP history across 25+ meta decks & 4 tower troops).
   * `25%` **Iterative Hard-Counter Exploiters** (short 4–8h clean-room RL runs trained specifically to find leaks in the latest Hog 2.6 EQ policy across hard counters — `LavaLoon`, `Splashyard`, `X-Bow 3.0`, `Log Bait`, `Royal Recruits`, `Miner Poison`, `Bridge Spam`, `Golem`; run **on `TPU v5e-8`** (`20 h/wk`) once static-shape `torch_xla` PPO lands so they consume zero T4 league hours).
   * `20%` **`FirstLight_CR` Anchors** (`Everlight` + `hog26-specialist1/2.pt` via compatibility wrapper on `2× T4`, used strictly as benchmark/diversity sparring).
   * `20%` **Hog 2.6 EQ Mirror PFSP**.

### Phase 3B (`2× T4` Micro/Pure-Win Polish + `TPU v5e-8` Multi-Round `ExIt` & Distillation): Super-Human Polish

1. **Super-Human Micro Reflexes (`2× T4`):** Fine-tune at **`decision_ticks=5` (250 ms)** (and benchmark `2–4` ticks [100–200 ms]) + `fast_chain_ticks=1`. Keep `crforge` native `PLAY_DELAY_TICKS=20` enforced and keep [delay_wrapper.py](../sim/delay_wrapper.py) (`3–7` tick jitter) **OFF for Uncapped Fair Super-Human Mode** (exposing it strictly as an optional human-reaction-matched evaluation toggle).
2. **Zero-Tether Pure Win-Rate Self-Play & `P_win` Calibration:** Anneal `alpha_stage: 1.0 → 0.0`, **`bc_kl → 0.0`**, **`frozen_bc_kl → 0.0`**, `bc_aux = 0.0`, `gamma → 0.9995`, and fit scalar temperature calibration on held-out matches so zero imitation bias caps super-human play.
3. **Multi-Round Expert Iteration on `TPU v5e-8` (`search/rollout_search.py` + `training/exit_distill.py`):** Run 2–4+ AlphaZero-style rounds of parallel `fork_exact` lookahead search on TPU VM host vCPUs over hard PFSP/exploiter/losing states and distill improved policy/value targets in `BF16` at **\$0** (saving Modal credits strictly for live website bursts).
* **Phase 3 Super-Human Policy Exit Gate:**
  * **`>= 80–85%` WR vs `Everlight v15`** across 25 meta decks as a **raw neural policy** (**`>= 90%`** with decision-time search).
  * **`>= 75%` WR vs `hog26-specialist1/2.pt`** (under fair delay parity).
  * **`28/28` (100%)** core [micro_tests.py](../eval/micro_tests.py) + **`>= 95%`** on expanded pro/super-human counter-play & tower-troop drills.
  * **Exploiter & League Robustness:** **`>= 45–50%` WR** even against dedicated fresh hard-counter Exploiters (`LavaLoon`, `Splashyard`, `X-Bow 3.0`, `Log Bait`, `Royal Recruits`, `Miner Poison`) and **`>= 65%` aggregate WR** across the 25-deck clean-room league.
  * `P_win` Brier `< 0.12` & ECE `< 0.025`, and zero obvious macro, King-activation, or spell-cycle blunders on manual inspection.

### Phase 4 (Weeks 13–16): Search-Augmented Super-Human Bot, #1 Pro Benchmarking, Full Game Review Website & Human Feedback Loop

1. **Phase 4A — Search-Augmented Super-Human Bot, #1 Human Pro Benchmarking, & Full Game Review (`critique/analyzer.py`, `critique/coach.py`):**
   * Benchmark `Policy + rollout_search / MCTS` (`0.25s`, `0.5s`, `2s`, `5s` budgets) over raw policy vs `Everlight`, Exploiter ensembles, and **#1 / Top-200 Path of Legends human masters** in blind `crforge` matches.
   * **Phase 4 Super-Human Exit Gate:** Achieve **`>= 65–75%+` WR in Uncapped Fair Super-Human Mode** (and **`>= 55%+` WR even with optional human-reaction-matched `delay_wrapper` enabled**) against Ultimate Champion / Top-200 & #1-caliber human pros in blind `crforge` matches.
   * Ship full Chess.com-style Game Review UI (2-ply `rollout_search` refutation & best-line playback, CAPS accuracy, `Observable` vs `Hidden-Info` blunder tags, "Practice From This Position", zero-hallucination LLM Coach graded on 50 reviews with strong players).
   * Launch public **"Beat the Hog 2.6 EQ Bot"** arena on OCI ARM; convert every human win over the bot into a new [micro_tests.py](../eval/micro_tests.py) drill and Exploiter / `ExIt` seed!
2. **Phase 4B — Real Ladder Video-to-`crforge` Replay Parser (`TPU v5e-8` Training + Modal Inference):**
   * Train the HUD OCR & card/unit detector in `BF16` on **`TPU v5e-8`** (`\$0`), then serve async `.mp4` uploads on **Modal** → `SnapshotManager.start_from_replay` 10–15s periodic resync → full `critique/analyzer.py` + AI Coach review.

---

## 8. Key Risks & Mitigations (Post–`v18`, Dual-Pool `2× T4` + `TPU v5e-8` & Super-Human Scaling)

| Risk | Concrete Impact | Mitigation |
| :--- | :--- | :--- |
| **1. 4-vCPU / `Everlight` Serialization Bottleneck** | Single-env CPU RPC (`95 ms`) would drop Phase 2 DDP below `20 dec/s`. | Batch `Everlight` in FP16 CUDA inside 1 subprocess/rank (`v14b` held `88–91` non-eval `sps`) and graduate to GPU/TPU-native Clean-Room Multi-Deck Policy (`~1 ms/batch`). |
| **2. 15 GB T4 VRAM OOM on `2.42–2.51M` Backbone A** | Unclamped minibatch sizes during `forward_sequence` + `mirror_kl` OOM T4s. | Enforce `per_rank_max_frames_per_mb: 1152` (`v14b` verified `512`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, FP16 AMP, and separate `bc_aux` backward pass. |
| **3. `12h` (`2× T4`) & `9h` (`TPU v5e-8`) Kaggle Cutoffs (`CANCEL_ACKNOWLEDGED`)** | Hard kills lose unsynced progress or leave truncated runs. | `max_wall_minutes: 630` (`2× T4`) / `max_wall_minutes: 480` (`TPU v5e-8`) barrier-synced clean exit + 15–20 min HF atomic sync + full-state `--resume` + HF-cached Stage-0 BC. |
| **4. `SearchTeacher` Ceiling vs. Dead-Slot Collapse** | Weak `bc_aux` collapses `EQ`/`Log` (`v12–v13`); permanent `SearchTeacher` anchor caps Elo. | Stratified multi-epoch `bc_aux` (`40%` spells) in Phase 2A, then **Anchor Handoff** + `ExIt` distillation in Phase 2B/3 once `WR vs Everlight >= 35%`. |
| **5. `FirstLight_CR` Version Gap (`15.535` vs `17.456`)** | Minor balance diffs; `hog26-specialist1/2.pt` use 0-tick delay & 16 features. | Clean-room `SearchTeacher` + Multi-Deck Policy is primary backbone; use `Everlight` (20-tick delay) as primary external anchor and `hog26-spec` as secondary ruler. |
| **6. Shaped `V_obs` Distorting Website Eval Bar** | `V_obs` compresses 100% wins to `+0.55` (`v13`) and tracks shaping HP diffs. | Add detached **`P_win(s_obs)` BCE head** trained directly on `{0, 0.5, 1}` outcomes + held-out temperature scaling. |
| **7. LLM Coaching Hallucinations** | LLMs invent card interactions or misread elixir math if fed raw text. | Pass **only deterministic `crforge` JSON counterfactual diffs**; verify 50 reviews with strong players before public launch. |
| **8. Video-CV Replay Reconstruction Drift** | Early CV timing errors cascade over 3–5 min Clash Royale matches. | Ship **Track A (zero-CV Web Arena + `.replay.json`)** first; in Track B use `SnapshotManager.start_from_replay` 10–15s periodic state resyncs. |
| **9. `TPU v5e-8` XLA Recompilation & No-CUDA `Everlight` Constraint** | Dynamic batch/sequence shapes (`has_done` GRU split, `fast_chain`, `snap_envs`, tail chunks) trigger catastrophic XLA recompiles; TPU VMs have no CUDA GPU for `Everlight`. | Run mandatory 5-min `TpuV5E8` probe first; enforce branchless GRU + static-shape BC/PPO padding, native `BF16` (no `GradScaler`), and route strictly clean-room or host-CPU-stepped workloads (`ExIt`, Multi-Deck BC, ablations, clean-room Exploiters, CV) to TPU while keeping GPU-batched `Everlight` RL on `2× T4`. |
| **10. External Teacher & Model Capacity Ceiling Blocking Super-Human Play** | `2.51M` `v3.0` + `Everlight` imitation plateaus near strong Ultimate Champion (`~42%` EMA `EL` Meta in `v18`) without breaking #1 human pros or surviving hard counters. | Scale to **`~6.3M–10M+` `Z_2`-equivariant `ObsEncoder v3.1`** (`TPU v5e-8` `128 GB` `BF16`), enforce full zero-tether detachment (`bc_kl=0, frozen_bc_kl=0, alpha_stage=0`), run multi-cycle PFSP + iterative Hard-Counter Exploiters + multi-round `ExIt`, and pair with real-time `rollout_search` / MCTS at inference. |

---

## 9. Immediate Dual-Track Execution Checklist (Post–`v18` → Super-Human Scaling)

1. **Track A (`2× T4`, `30 h/wk`) — Run `v19` (`21bb7f6`) & Advance Phase 2B:** Execute `v19` on `2× T4` (`max_wall_minutes: 630`) validating `@10` standoff resolution, unblocked `best_*` saves, stratified `SIL`, and stochastic `Everlight` diversity toward the `>= 45–50%` `EL` Meta milestone.
2. **Track B (`TPU v5e-8`, `20 h/wk` Separate Quota) — Launch `ObsEncoder v3.1` `Z_2` `~6.3M` `ExIt` Pipeline:** Run `scripts/kaggle_tpu_kernel/train_tpu_exit.py` with `configs/phase3_tpu_v31_exit.yaml` to train the `Z_2`-equivariant tower-troop-aware backbone via multi-round `SearchTeacher(d=1)` `ExIt` distillation in `BF16` at **\$0**.
3. **Graduate Beyond Imitation Into Phase 3A PFSP League & Hard-Counter Exploiters:** Stand up `training/league.py` + `search/rollout_search.py` + `training/exit_distill.py` + clean-room Multi-Deck Opponent & iterative Hard-Counter Exploiters (`LavaLoon`, `Splashyard`, `X-Bow 3.0`, `Log Bait`, `Royal Recruits`, `Miner Poison`), severing all `bc_kl / frozen_bc_kl` tethers (`→ 0.0`) as pure-win self-play takes over.
4. **Provision OCI ARM MVP v0.1 & Launch Pro/Public Arena Feedback Loop:** Bring up [oci_eval_daemon.py](../infra/oci_eval_daemon.py) + Arena MVP v0.1 (`web/backend/` + `web/frontend/`), benchmark `Policy + rollout_search` vs #1/Top-200 human players, and convert every human win into new [micro_tests.py](../eval/micro_tests.py) drills and Exploiter/`ExIt` seeds.
