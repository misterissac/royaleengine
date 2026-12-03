# RoyaleEngine: Up-to-Date & Self-Contained Implementation Plan (Post–Phase 1)

**Last Updated:** 2026-12-03  
**Current Status:** **Phase 1 Verified + PPO Convergence & Fast-Chain Sequencing Upgrades Applied** (FP16 AMP fix, Kaggle 250-update smoke diagnosis resolved, 1-tick / 50 ms intra-decision fast-chain card sequencing added for deterministic cycle control, decoupled entropy + hierarchical greedy decoding + fused cuDNN GRU fast-path verified; Kaggle `<1h >95% vs random` re-run & Phase 2 Curriculum ready)

---

## 1. Project Scope & Feasibility Verdict

**Long-Term Vision:** A Chess.com-style web platform where Clash Royale players upload match replays, receive accurate win-probability graphs and blunder detection, and get clear LLM-generated tactical/macro explanations grounded in engine refutations.

**Stage 1 Goal (This Plan):** Build and train a **top-ladder-strength** bot for **Hog 2.6 EQ** (`HogRider`, `Evo Firecracker`, `Evo Cannon`, `Skeletons`, `ElectroSpirit`, `Earthquake`, `BarbLog` [Barbarian Barrel], `MightyMiner`) on a **\$0 marginal budget**, architected to generalize cleanly to other decks, Hero/dual-Champion decks, and future balance patches / new cards.

**Feasibility Verdict (Empirically Validated in Phase 0):** Reaching genuine top-ladder / Hall-of-Fame strength for a specialist deck on **\$0 compute** is **viable** by combining four validated pillars:
1. **Tick-exact open-source simulation (`voonhous/crforge`, `17.456.261206`):** Verified locally at **90.5k ticks/s (4 threads)** and **116.4k ticks/s (8 threads)** on M1 Air via zero-copy JPype/NumPy buffers, with native `DeepCopy`-backed state cloning at **101–136 µs/fork** (`k=8..16`) and 8-candidate 5-second lookahead in **11.16 ms**.
2. **Compact (~1.2M–2.5M param) spatial-recurrent policies:** Proven by `Jaasssoooonnnnn/FirstLight-Zero` (1.17M-param pure self-play dilated ResNet beating a 16.8M-param imitation model trained on ~200k human games) and `itzik123/ClashRoyaleAi` (1.85M-param CNN+LSTM with PFSP and lookahead search).
3. **External high-skill sparring & benchmarking via `FirstLight_CR` (`Everlight` + `FL-Royale` specialists) and clean-room `SearchTeacher`:** Phase 0 verified a clean-room subprocess adapter ([fl_royale_adapter.py](../teachers/fl_royale_adapter.py)) running `FirstLight_CR`'s 20-tick-delay `Everlight` model live inside `crforge` with **92/92** deck cards matched and **0** rejected actions, eliminating the cold-start problem of training 25 meta opponent decks from scratch without touching Supercell's live ladder.
4. **Decision-time lookahead search / Expert Iteration (`ExIt`)** on top of `crforge`'s native `fork_from` / `lookahead`, boosting both training sample efficiency and Stage 2 offline replay-critique accuracy without requiring a massive neural network.

---

## 2. Complete Audit of Design Ideas & Open-Source Stack

### 2.1 Audit of Original 7 Implementation Ideas (Updated Post–Phase 0)

| # | Original Idea | Status / Verdict | Audited Assessment & Phase 0 Verification |
| :--- | :--- | :--- | :--- |
| **1** | **\$0 Stack:** M1 Air + Kaggle + Modal + Oracle Always Free ARM + Google AI Pro (100 CU/mo on T4) | **Viable with reallocation** | Co-located CPU+GPU is essential because `crforge` runs on CPU. Kaggle (~120 hrs/mo free T4/P100 + 4 vCPUs) is the primary training workhorse. **Do not spend Colab CUs on T4s**; reserve Colab CUs for L4/A100 bursts. Use OCI ARM (4 OCPUs, 24 GB RAM) as the 24/7 Elo/eval daemon (and later playable arena), and Modal (\$30/mo free credits) for parallel sweeps, `ExIt` search bursts, and Stage 2 inference. *(Google AI Pro is only \$0 marginal cost if already subscribed.)* |
| **2** | **Engine predicts best opponent response → replay largest 5–10s win-rate drop → LLM explains** | **Strong core, 3 required fixes** | **(a) Causal attribution:** Measure counterfactual $\Delta V = V^*(s_t) - V(s_t, a_{\text{user}})$ comparing engine best move vs. user play under optimal opponent replies. **(b) Horizon:** Evaluate 5–12s rollout leaves with the **trained Value Network $V$**, not raw tower HP (captures elixir overcommits, broken Cannon/EQ cycles, and King activations). **(c) Fog of war:** Separate refutations using *revealed* vs. *unrevealed* opponent cards via `crforge`'s `enemy_seen` / `enemy_unseen_slots` and an observable-only value head $V_{\text{obs}}$. Pass only deterministic JSON diffs to the LLM. |
| **3** | **Encode comprehensive card stats (range, sight range, speed, weight, size, etc.) for new/unreleased cards** | **Hybrid Dual Encoding** | Tabular stats auto-extracted from `crforge` tables handle balance patches and standard troops, but cannot predict unique scripted mechanics (Mighty Miner lane-switch/bomb, Evo Firecracker lingering sparks, Evo Cannon barrage, Fisherman hook, Monk deflect, Tornado pull, Hero abilities). Use **Normalized Stat Vector + Learned Card/Mechanic ID Embedding + 20–30% ID Embedding Dropout** during training. |
| **4** | **Use `voonhous/crforge` as the simulator** | **Verified in Phase 0** | Apache-2.0, Java, 50 ms tick-deterministic, CDN table builder (`17.456.261206`), zero-copy NumPy buffers (`VectorBattle`), built-in `V4Adapter` + `require_fair` Fog-of-War, evolutions, Champions, Heroes, and native `DeepCopy`-backed `fork_from` / `lookahead` / `start_from_replay`. **Phase 0 verified 10/10 Hog 2.6 EQ & meta parity tests, 283/283 upstream Python tests, 90.5k ticks/s (4 threads), and 101–136 µs/fork.** |
| **5** | **Small randomized delay before each bot play** | **Domain randomization, not anti-cheat** | `crforge` natively enforces Clash Royale's **20-tick (1.0 s) play delay** (`PLAY_DELAY_TICKS = 20`) and exposes pending plays (`pending_count`, `pending_*`, `hand_pending`, `elixir_reserved`). In Phase 3+, layer an extra **3–7 tick (150–350 ms)** human-jitter wrapper (`delay_wrapper.py`) on top and expose its buffered command in the observation so the MDP stays strictly Markovian. |
| **6** | **MuMu Player + Root + memory reading to push live ladder** | **Dropped & replaced** | Blocked by Supercell Fair Play ToS/legal liability, fragile client offsets, and hidden-state leakage. Replaced with offline benchmarking against `FirstLight_CR` (`Everlight` + `hog26-specialist`), deterministic `micro_tests`, pro-replay alignment, and a Phase 4 public `crforge` human-vs-bot arena. |
| **7** | **Modular, modifiable, evaluatable training architecture** | **Scaffolded in Phase 0** | Isolated `sim`, `teachers`, `features`, `models`, `training`, `search`, `critique`, `eval`, and `infra` packages behind YAML configs, automated pytest suites, and atomic SHA-256 cloud checkpoint syncing ([checkpoint_sync.py](../infra/checkpoint_sync.py)). |

### 2.2 Pinned Upstream Stack & Clean-Room Boundaries (Verified in Phase 0)

**Golden Rule — Single Source of Physics Truth:** Keep **`voonhous/crforge`** as the sole authoritative simulator; never mix RL rollouts across multiple physics engines. Recorded in [SOURCES.md](../third_party/SOURCES.md):

| Companion Repo | Branch & Pinned SHA | License | Exact Role in RoyaleEngine | Guardrails / Phase 0 Findings |
| :--- | :--- | :--- | :--- | :--- |
| **`voonhous/crforge`** | `main` @ `7e0a30f0f3aa59572a0169debaf66ef7b4e4d395` | `Apache-2.0` | Sole tick-exact simulator (`17.456.261206`), `VectorBattle`, `V4Adapter`, `fork_from`, `lookahead`, `start_from_replay`. | Cite file paths + commit SHA when porting logic. Requires JDK 21 (auto-resolved by [jvm_utils.py](../sim/jvm_utils.py)) and Python `>=3.11,<3.14`. |
| **`Jaasssoooonnnnn/FirstLight-Zero`** | `main` @ `4fc9ebec1106ef8070c170dadd93b77f908b1184` | `Apache-2.0` | Blueprint for core RL loop & Backbone A (1.17M dilated ResNet, 250 ms cadence, potential-based tower shaping $\beta=0.2$, King-activation & leak penalties, CUDA graphs, VRAM checkpoint pools). | Do not use its proprietary `native_runner/` binary; implement the ML/RL loop directly on `crforge`. |
| **`Jaasssoooonnnnn/FirstLight_CR`** (`yes-delay` & `main`) + **`FL-Royale`** | `yes-delay` @ `d29716d57ee32a9d39ff92bf513aea1b0f3f1d23`; `main` @ `4c82496ad5af49a3c7ea2392f26ff7bac33d9707`; `FL-Royale` @ `cf16ef1759f465d74f1797c5e92fe3d939bbb4fc` | `Apache-2.0` (source; excl. third-party APK/resources) | **(1) Phase 2–3 Multi-Deck Sparring:** `Everlight` (`v15-general-il100-kl5e-2-v80.pt`, 21 runtime features, 20-tick delay matching `crforge`) runs live inside `crforge` via [fl_royale_adapter.py](../teachers/fl_royale_adapter.py).<br>**(2) Strength Ruler:** Benchmark vs. `Everlight` across 25 meta decks and vs. `main`'s `hog26-specialist1/2.pt`. | **Clean-Room Isolation:** All `FirstLight_CR` tables and `serve_policy.py` stay strictly behind a subprocess JSON-lines boundary; never import `FirstLight_CR` Python modules or ship its weights in RoyaleEngine/Stage 2. Note: `main`'s `hog26-specialist1/2.pt` use 16 runtime features & 0-tick delay (`15.535.13`) and need a 16-feature runner or `migrate_checkpoint_card_runtime.py`. |
| **`itzik123/ClashRoyaleAi`** | `main` @ `ec28641b59e08967dca6b9b8c86d10f2f391182e` | `MIT` | **(1) Clean-Room Curriculum Teacher:** Depth-scaled search heuristic ported onto `crforge` using `SnapshotManager.lookahead`.<br>**(2) Recurrent Memory & League:** GRU/LSTM memory + PFSP Elo sampling.<br>**(3) Lookahead Search & `ExIt`:** Policy-guided search + distillation. | Port algorithms only onto `crforge` (ignore its approximate C++ sim). Native `crforge` `DeepCopy` cloning removes any need for custom Java snapshot codegen. |

---

## 3. Detailed Technical Design (Self-Contained Specification)

### 3.1 Deck-Specific Mechanics (Hog 2.6 EQ) & Post–Sept 29, 2025 Rules

Target deck ([deck_pool.py](../sim/deck_pool.py)): `HogRider`, `Firecracker` (`SLOT_EVOLUTION=1`), `Cannon` (`SLOT_EVOLUTION=1`), `Skeletons`, `ElectroSpirit`, `Earthquake`, `BarbLog`, `MightyMiner` (`King_PrincessTowers`, avg 2.6 elixir).

* **Post–September 29, 2025 Champion & Hero Mechanics (Verified in `crforge` `17.456.261206`):**
  * **No 3-Card Cycle:** The old Champion 3-card cycle was removed on Sept 29, 2025. Champions follow the **standard 4-card cycle** (`MatchSide.java`), returning to hand after 4 other card plays even while an earlier copy is still alive.
  * **Multiple Simultaneous Champions & Latest-Copy Ability Control:** Multiple copies of the same Champion (e.g., two `MightyMiner`s) can coexist live on the arena. `ChampionController` tracks `deployIndex`: deploying a new copy retargets `ability_unit[k]` to the **most recently deployed** copy, clears its cooldown, and refills its charges, leaving older copies alive and independent.
  * **Up to 2 Champions/Heroes per Deck (`ABILITY_SLOTS = 2`):** Decks may include up to two Champions and/or Heroes (`SLOT_HERO = 2`), populating `crforge`'s two independent ability controllers (`ability_champion[0..1]`, `ability_unit[0..1]`, actions `s.ability(0)` and `s.ability(1)`). Hero slots report Hero unit rows (e.g., `KnightHero`, `GiantHero`, `BarbLogBarbarianHero`).
* **Evolutions:** Both `Firecracker_EV1` and `Cannon_EV1` require 2 cycles (`DarkElixirCost: 2`). Track exact per-slot `deck_evolution` counts, `hand_form` (`form_evolved`), enemy revealed evolution progress (`enemy_seen_evolution_*`), and active hazards (`FirecrackerFireworks*_EV1` lingering sparks, `Cannon_EV1_barrage_*` spawn barrage).
* **Full 18×32 Tile Precision:** Anti-EQ Cannon spacing, avoiding King Tower activation with Evo Firecracker, Skeleton surrounds, and Barbarian Barrel timing forbid coarse downsampling — full **18×32 tile resolution** is mandatory.

### 3.2 Environment Wrapper, Fast-Chain Card Sequencing & MDP Formulation

* **Authoritative Simulator Interface (`crforge` Schema v4):**
  * Physics step: **50 ms (20 Hz)**; macro agent decision cadence: **5 ticks (250 ms)** (~720–1,200 macro decisions per 3–5 min match).
  * **Adaptive Fast-Chain Intra-Decision Card Sequencing (`fast_chain_ticks = 1`, `max_fast_chain = 3`):** Clash Royale & `crforge` run on discrete **50 ms (20 Hz)** server ticks (so 1 server tick = 50 ms is the finest distinct-tick command ordering supported without modifying Java sources). Rather than locking the agent out for a full 250 ms after a card play, `CrforgeVecEnv` runs `VectorBattle` at `fast_chain_ticks = 1` tick (`50 ms`) and exposes variable-interval queries inside `RecurrentPPOLearner`, `run_gauntlet`, and `record_match_replay`:
    * Every seat queries `policy` at macro cadence (`k = 0`, every 250 ms), while opponents remain on strict 250 ms cadence (`WAIT` on `k = 1..4`).
    * Whenever the learner emits a non-`WAIT` action (`PLAY_CARD` or ability) and still has legal non-`WAIT` actions (`masks[1:].any()`), the learner is immediately re-queried on the **very next 50 ms server tick** (`k = 1`, up to `max_fast_chain = 3` plays per 250 ms window). Because `PlayerCommands` stamps each play sequentially and pushes cards immediately into `Hand` upon deployment, placing **Card 1 at tick $T$ and Card 2 at tick $T+1$** guarantees deterministic 4-card cycle ordering (e.g., `Firecracker -> Skeletons` vs. `Skeletons -> Firecracker`, or instant `Hog + Earthquake` combos) without opening the door to 1,000-step passive stalling overhead.
    * Rewards and ticks over unqueried `WAIT` ticks are accumulated into the active transition (`dt_ticks`), and `_RolloutStorage` computes exact semi-MDP GAE discounting ($\gamma^{\Delta t / 5}, \lambda^{\Delta t / 5}$).
  * Native command delay: **`PLAY_DELAY_TICKS = 20` (1.0 s)** built into `crforge`, with pending plays exposed in observations (`pending_count`, `pending_card`, `pending_x`, `pending_y`, `pending_ticks`, `hand_pending`, `elixir_reserved`).
  * Built-in 180° perspective normalization: `crforge` natively rotates Seat 1's coordinates (`x0 + x1 == 18000`, `y0 + y1 == 32000`, `side0 + side1 == 1`) so both players act bottom-to-top.
  * Native Fog-of-War contract: `V4Adapter` passes `require_fair` (opponent hand/elixir/unseen deck excluded; `enemy_seen` tracks revealed cards).
* **Stochastic Extra Execution Delay (`sim/delay_wrapper.py`, Phase 3+):** On top of Clash Royale's native 20-tick play delay, sample human reaction jitter $d \sim \text{Uniform}\{3, 4, 5, 6, 7\}$ ticks (150–350 ms). Buffer the queued action and expose `[has_extra_pending, pending_type, pending_slot, pending_x, pending_y, ticks_left]` alongside `crforge`'s native pending fields so the MDP stays strictly Markovian.
* **Deck Coverage & Inactivity Safeguard (`sim/crforge_env.py`):** `reset_from_pool` uses shuffled round-robin opponent assignment so `num_envs >= 25` guarantees balanced coverage across all 25 meta decks. Inactivity default `inactivity_mode = "penalty"` keeps PPO strictly on-policy while penalizing passive 15s full-elixir stalls (and `StepResult.forced_action` masks forced overrides if `"force_action"` is selected).

### 3.3 Asymmetric Observation Space (Fog-of-War Actor vs. Full-State Critic)

Use **Centralized Training with Decentralized Execution (CTDE)** by constructing Actor inputs strictly from each seat's `require_fair` observation while building Critic inputs from both seats' `VectorBattle.observations` during training:

1. **Spatial Grid Tensor — Shape `(C_grid, 32, 18)` (Actor & Critic):**
   * Rasterize every visible troop, building, projectile, and area/hazard (Earthquake zone, Evo Firecracker sparks, Evo Cannon barrage, Mighty Miner bomb) onto its tile `(y, x)` (bilinear splatting or additive/max aggregation for stacked units):
     * **Dynamic state channels (~14):** friendly/enemy presence, HP fraction, log-scaled max HP, shield fraction, stun/slow/freeze/rage/buff timers, velocity `(vx, vy)`, deploy-timer remaining, targeting-tower flag, evolved flag, champion/hero flag.
     * **Card Stat channels (~24, auto-extracted from `crforge` tables via `features/card_stats.py`):** normalized elixir cost, DPS, hit speed, first-hit delay, attack range, sight range, move speed, mass/weight, collision radius, splash radius, `targets_air`, `targets_ground`, `targets_buildings_only`, `is_air`, `is_building`, `is_spell`, `crown_tower_dmg_ratio`, `has_death_dmg`, `has_knockback`, `has_charge`, `has_evo_special`, `has_ability`, `spawn_count`, `deploy_time`.
     * **Learned Card-ID Embedding channels (16-dim projected onto grid):** supports **ID Embedding Dropout** with inverted $1/(1-p)$ scaling (kept at `0.0` during on-policy PPO so rollout vs. optimization ratios stay exact; enabled for supervised/ExIt stages) so the policy generalizes via the 24 stat channels while retaining top-ladder accuracy on scripted mechanics.
     * **Static / Legality channels (~8):** Princess/King tower HP & King-activated flags, river/bridges, and per-slot legal placement masks (4 channels from `vb.masks`).
2. **Global / Economy / Cycle Vector (Actor):**
   * Match clock (normalized), overtime flag, elixir multiplier (`1x`, `2x`, `3x` from `full_bar_ms`), own exact elixir, `elixir_reserved`, own & enemy tower HPs (L/R/King), King-activated flags.
   * **Own Hand & Cycle:** 4 hand slots + next card + 4-card queue (`24-dim stats + 16-dim ID emb` with ID dropout, `hand_cost`, `hand_form` / `is_evo_ready`, `deck_evolution` progress, `hand_pending`, `is_playable`), plus native pending plays and `DelayWrapper` pending state.
   * **Dual Champion/Hero Ability Slots (`k in {0, 1}`):** For each of `crforge`'s `ABILITY_SLOTS = 2`: assigned Champion/Hero card embedding (mapping Hero unit rows back to base card + hero flag), live `ability_unit` flag + tile coordinates of the **currently controlled (most recently deployed)** copy, `ability_state`, `ability_cooldown_ms`, `ability_charges`, `ability_pending_ticks`, and `is_ability_open`.
   * **Legal Opponent Belief Tracker (`sim/fog_of_war.py`, Strictly Observed Events):** Revealed opponent cards (`enemy_seen`, up to 8), time-since-last-played per revealed card (implicit 4-card cycle tracker), estimated opponent elixir (integrated from match clock minus observed plays, clipped to `[0, 10]`), and observed opponent evolution diamond counts (`enemy_seen_evolution_*`).
3. **Privileged Critic-Only Vector (Critic Only during Training):**
   * Exact opponent hand (4 cards + next card + queue), exact opponent elixir & reserved elixir, exact opponent evolution counts, exact unrevealed opponent deck cards, and exact opponent ability slot states (read directly from `vb.observations[:, 1 - seat]` during training).
   * Train an auxiliary **Observable Value Head $V_{\text{obs}}$** using *only* Actor-observable features so Stage 2 replay analysis never blames players for hidden opponent cards.

### 3.4 Factorized Action Space with Per-Card Legality Masking

`crforge` Schema v4 exposes **2,307** discrete actions: `0 = WAIT`, `1..2304 = 4 hand slots × 576 tiles (18 × 32)`, `2305 = ABILITY_0`, `2306 = ABILITY_1`. Replace flat logits with a **3-stage autoregressive factorized policy** (`sim/action_space.py` + `models/action_heads.py`):

1. **Action Type Head:** `a_type` $\in \{\text{WAIT}, \text{PLAY\_CARD}, \text{CHAMP\_ABILITY\_0}, \text{CHAMP\_ABILITY\_1}\}$.
   * Mask `CHAMP_ABILITY_0` and `CHAMP_ABILITY_1` strictly by `vb.masks[..., s.ability(0)]` and `vb.masks[..., s.ability(1)]` (supports 0, 1, or 2 Champions/Heroes per deck natively).
   * Mask `PLAY_CARD` unless at least one card slot has $\ge 1$ legal tile in `vb.masks`.
   * Initialize `WAIT` bias positively (`wait_bias = 1.0`).
2. **Card Slot Head (conditioned on `a_type == PLAY_CARD`):** `slot` $\in \{0, 1, 2, 3\}$, masked to slots with at least one legal placement tile (and not `hand_pending`).
3. **Spatial Placement Head (conditioned on chosen `slot`'s `stat + ID` embedding):** Logits over **$18 \times 32 = 576$ tiles**, masked strictly by `crforge`'s exact per-slot mask slice `vb.masks[..., 1 + slot*576 : 1 + (slot+1)*576]`.

### 3.5 Neural Network Architectures (Modular Swappable Backbones)

* **Backbone A (Default — `DilatedResNetGRU`, ~1.8M–2.5M params):**
  * **Spatial Encoder:** 2D Conv stem → 6–8 residual blocks with **dilated convolutions** (dilations `1, 2, 4`, full 18×32 receptive field, `FirstLight-Zero` pattern) + FiLM conditioning from the Global/Hand/Ability vector.
  * **Temporal Memory (`ClashRoyaleAi` pattern):** 256-dim **GRU** over globally pooled spatial + global features to track unrevealed opponent cycle, elixir, and spell-bait history.
  * **Spatial Decoder (U-Net skip head):** Combines 18×32 spatial feature map with FiLM conditioning from the selected slot's embedding (`stat + ID`) → $1\times 1$ conv → 576 placement logits.
  * **Dual Critic Heads:** Asymmetric full-state value head $V_\phi(s_{\text{full}}) \in [-1, 1]$ for low-variance PPO advantages, plus observable-only value head $V_{\text{obs}}(s_{\text{actor}}) \in [-1, 1]$ for calibrated Fog-of-War win probability.
* **Backbone B (Phase 3 A/B Experiment — `HybridEntitySpatialNet`, ~3M–4M params):**
  * Encodes active arena entities as explicit **Entity Tokens** through 2–3 Transformer self-attention layers (modeling Firecracker geometry, Electro Spirit chain hops, and kiting targets), then scatters enriched entity tokens onto the 18×32 grid for the U-Net decoder. Promote only if it outperforms Backbone A in Elo per GPU-hour.

### 3.6 Reward Formulation (Potential-Based, Zero-Sum, Calibrated)

Adopt `FirstLight-Zero`'s potential-based shaping (policy-invariant under optimal control, annealed to 0 in Phase 3 for calibrated win probabilities):

$$r_t = r_{\text{term}} + \alpha_{\text{stage}} \Big( \beta_{\text{hp}} \big[\Phi_{\text{HP}}(s_{t+1}) - \Phi_{\text{HP}}(s_t)\big] - \lambda_{\text{leak}} \cdot \text{elixir\_leaked}_t - \lambda_{\text{king}} \cdot \mathbb{1}[\text{enemy\_king\_activated\_prematurely}_t] \Big)$$

* $r_{\text{term}} \in \{+1, 0, -1\}$ at match end (with small tiebreaker HP-margin tiebreak on exact draws).
* $\Phi_{\text{HP}}(s)$: weighted normalized tower HP difference (Princess Towers weighted higher when lowest-HP tower drives tiebreaker; King Tower HP weighted once vulnerable), starting at $\beta_{\text{hp}} \approx 0.2$.
* $\lambda_{\text{leak}}$: small penalty per leaked elixir at 10.0 elixir (`crforge` tracks exact wasted elixir; annealed down late so strategic holding in 1× is allowed).
* $\lambda_{\text{king}}$: explicit penalty for prematurely waking the enemy King Tower while both enemy Princess Towers stand (critical for Evo Firecracker discipline in Hog 2.6 EQ).
* **Annealing Schedule:** $\alpha_{\text{stage}} = 1.0$ in Phases 1–2 → linearly anneal to $0.0$ in Phase 3 final polishing.

### 3.7 Search, Expert Iteration (`ExIt`), and Stage 2 Critique Algorithm

Built directly on [crforge_snapshot.py](../sim/crforge_snapshot.py) (`SnapshotManager` wrapping `VectorBattle.fork_from`, `lookahead`, `enemy_seen`, `enemy_unseen_slots`, `replay_json`, and `start_from_replay` — already benchmarked at **101–136 µs/fork** and **11.16 ms** per 8-candidate 5s lookahead on M1 Air):

1. **Candidate Expansion (`search/rollout_search.py`):** At state $s_t$, propose `WAIT`, open Champion/Hero abilities, and top-$K$ ($K=4\text{–}6$) card+tile actions from $\pi_\theta(s_t)$ filtered by spatial non-maximum suppression (NMS) so candidates represent distinct tactical plays.
2. **Batched Short-Horizon Rollout:** Fork via `SnapshotManager.fork_exact` (training/full-info) or `SnapshotManager.fork_fair` (determinized unseen enemy cards under Fog of War), apply each candidate $a_i$, and roll forward $H \in [5\text{s}, 12\text{s}]$ using policy playouts (or 2-ply minimax over opponent's top 3 replies in Stage 2).
3. **Leaf Evaluation:** Score leaves with $V_\phi(s_{t+H})$ (or $V_{\text{obs}}$ averaged across 2–3 determinized unseen hands under Fog of War).
4. **Two High-Value Uses:**
   * **Stage 1 `ExIt` Distillation (`training/exit_distill.py`):** Run search bursts on hard PFSP/exploiter positions (parallelized on Modal) and distill search-improved action & value targets back into $\pi_\theta, V_\phi$.
   * **Stage 2 Replay Critique (`critique/analyzer.py`):** Scan replays every ~1s and immediately before each user play; flag $\Delta V = V_{\text{search}}(s_t, a^*) - V_{\text{search}}(s_t, a_{\text{user}}) \ge \tau$ (Inaccuracy $\ge 8\%$, Mistake $\ge 15\%$, Blunder $\ge 25\%$). Export both Refutation and Best Alternative `crforge` clips plus a deterministic JSON fact sheet (win-rate swing, elixir delta, tower damage delta, King activation flag, cycle impact, exact tile diff, revealed-vs-hidden opponent card flag) for a zero-hallucination LLM explanation.

---

## 4. Modular Repository Structure (Live Status)

Repository root (`pyproject.toml`, Python `>=3.11,<3.14`, `.venv` on Python `3.12.3`, `ruff` + `pytest` configured):

```text
royaleengine/
├── pyproject.toml                   # [DONE] Package metadata, optional deps (dev, fl, r2), ruff/pytest config
├── configs/
│   ├── phase0.yaml                  # [DONE] Phase 0 paths, benchmark grid, checkpoint sync config
│   ├── phase1_default.yaml          # [DONE] Production Backbone A (2.38M params) + Kaggle T4 PPO config
│   └── phase1_smoke.yaml            # [DONE] Fast smoke config for M1 Air & Kaggle <1h random gate
├── sim/
│   ├── jvm_utils.py                 # [DONE] Auto-discovers JDK 21 for JPype, resolves crforge install/tables
│   ├── deck_pool.py                 # [DONE] HOG_26_EQ + 25 meta opponent decks + 4 tower troops + SLOT_EVO/HERO
│   ├── crforge_snapshot.py          # [DONE] SnapshotManager (fork_exact, fork_fair, lookahead, replay resync)
│   ├── crforge_env.py               # [DONE] Vectorized RL wrapper (250 ms macro + 50 ms fast-chain cadence, leak/stall, round-robin decks)
│   ├── fog_of_war.py                # [DONE] Strict Actor-observable tracker (universal 4-card cycle, enemy_seen, est. elixir)
│   ├── action_space.py              # [DONE] Factorized WAIT | PLAY(slot,x,y) | CHAMP_ABILITY_0/1 + strict masks
│   └── delay_wrapper.py             # [DONE] Extra 3-7 tick reaction delay + Markov pending observation (off in Phase 1-2)
├── teachers/
│   ├── fl_royale_adapter.py         # [DONE] Clean-room FirstLight_CR Everlight subprocess adapter (dual-ability)
│   └── search_teacher.py            # [DONE] Clean-room depth 0/1/2 rule + lookahead + minimax teacher across 25 decks
├── features/
│   ├── card_stats.py                # [DONE] Auto-extractor for 24 normalized crforge stats + Base/evo/hero resolution
│   └── encoder.py                   # [DONE] Builds (B, 24, 32, 18) spatial tensor + 126-d global + 56-d privileged CTDE vecs
├── models/
│   ├── dilated_resnet_gru.py        # [DONE] Default Backbone A (2,380,452 params) + smoke preset (546,036 params)
│   ├── action_heads.py              # [DONE] Autoregressive ActionType(4) -> Slot(4) -> FiLM Spatial(576)
│   ├── critic.py                    # [DONE] Asymmetric full-state Value Head V_full + Observable Value Head V_obs
│   └── hybrid_entity_net.py         # [Phase 3] Experimental Backbone B (Entity Transformer + Spatial U-Net)
├── training/
│   ├── reward.py                    # [DONE] Potential-based tower HP + leak + premature King-activation + annealing
│   ├── ppo_learner.py               # [DONE] Recurrent CTDE PPO (GAE, value clip, seq chunking, CheckpointSyncer)
│   ├── league.py                    # [Phase 3] PFSP manager (VRAM-resident checkpoints + meta exploiters)
│   └── exit_distill.py              # [Phase 3] Expert Iteration (lookahead search -> policy/value distillation)
├── search/
│   └── rollout_search.py            # [Phase 3] Policy-guided top-K rollout / 2-ply minimax on SnapshotManager
├── critique/
│   └── analyzer.py                  # [Phase 4] Counterfactual delta-V blunder detector + JSON diff + LLM prompt
├── eval/
│   ├── micro_tests.py               # [DONE] 28 deterministic Hog 2.6 EQ tactical drills (post-Sept 2025 4-card cycle rules)
│   ├── gauntlet.py                  # [DONE] Unified PolicyWrapper (Torch/ONNX/callable), EloTracker & balanced gauntlet
│   └── replay_export.py             # [DONE] Exports crforge LibGDX replay.json + step-by-step V_obs win-prob analysis.json
├── infra/
│   ├── checkpoint_sync.py           # [DONE] Atomic tar.gz + SHA-256 manifest + corruption fallback (local/hf/r2)
│   └── oci_eval_daemon.py           # [DONE] 24/7 Oracle ARM background ONNX INT8 / PyTorch CPU Elo & micro-test evaluator
├── scripts/
│   ├── bench_phase0.py              # [DONE] Throughput, fork_from, and lookahead benchmark runner
│   ├── kaggle_bootstrap.sh          # [DONE] 1-command Kaggle T4 setup (JDK 21, crforge tables, bench, sync test)
│   └── oci_bootstrap.sh             # [DONE] 1-command OCI Ampere A1 ARM setup (JDK 21, crforge, pytest, bench)
├── tests/
│   ├── test_phase0_crforge_parity.py # [DONE] 10/10 parity tests (25 decks, 4 towers, post-Sept 2025 Champs/Heroes)
│   ├── test_crforge_snapshot.py      # [DONE] 3/3 fork determinism, fair determinization, lookahead, replay resync
│   ├── test_fl_royale_adapter.py     # [DONE] 4/4 card coverage, round-trip, dual Champion+Hero, live Everlight match
│   ├── test_checkpoint_sync.py       # [DONE] 5/5 atomic sync, corruption fallback, retention, wall-clock gating
│   ├── test_action_space_and_fow.py  # [DONE] 3/3 factorized actions, 4-card MightyMiner FoW cycle, delay & leak/stall env
│   ├── test_features_and_models.py   # [DONE] 2/2 92-card stats, CTDE FoW bit-isolation, 2.38M params, GRU resets & masks
│   ├── test_reward_and_ppo.py        # [DONE] 2/2 tick-0 King artifact guard, premature King penalty, PPO sync & resume
│   ├── test_search_teacher.py        # [DONE] 2/2 depths 0/1/2 + dual-ability decks + SearchTeacher vs random win rate
│   └── test_micro_tests_and_eval.py  # [DONE] 2/2 28/28 micro-tests determinism, replay resync, gauntlet & OCI daemon
├── docs/
│   ├── implementation_plan.md       # [DONE] Living master implementation plan (updated after each phase)
│   ├── phase0_report.md             # [DONE] Complete Phase 0 audit, benchmarks, and cloud handoff notes
│   ├── phase0_bench_m1.json         # [DONE] Raw M1 Air benchmark data
│   └── phase1_report.md             # [DONE] Phase 1 architecture, 28 micro-tests, and smoke verification report
└── third_party/                     # [gitignored binaries/repos + tracked SOURCES.md]
    ├── SOURCES.md                   # [DONE] Pinned upstream commits & clean-room boundaries
    ├── crforge/                     # [DONE] Local build & tables (~/.crforge/tables/17.456.261206)
    └── FirstLight_CR/               # [DONE] yes-delay branch + Everlight checkpoint (64 MB)
```

---

## 5. Optimized \$0 Compute & Storage Architecture

| Resource | Free Allocation | Exact Role | Verified Toolchain & Hard Rules |
| :--- | :--- | :--- | :--- |
| **M1 MacBook Air** | Local (8 cores, 8 GB RAM, MPS) | Dev, unit & micro-tests, LibGDX replay inspection, short 5-min smoke runs. | Always use `.venv/bin/python` (Python 3.12.3; macOS default `python3` is 3.15.2) and JDK 21 (auto-resolved via [jvm_utils.py](../sim/jvm_utils.py); OpenJDK 22 fails JPype DLL lookup). Never run multi-hour RL locally. |
| **Kaggle Notebooks** | ~30 hrs/wk (~120 hrs/mo), T4/2×T4 or P100 + 4 vCPUs, 9–12h cap | **Primary RL workhorse** (co-located `crforge` on 4 vCPUs + PyTorch PPO with CUDA graphs on T4; 50–100 FP16 checkpoints fit in 16 GB VRAM at ~3–5 MB each). | Provision via [kaggle_bootstrap.sh](../scripts/kaggle_bootstrap.sh). Auto-checkpoint every **20 min** via [checkpoint_sync.py](../infra/checkpoint_sync.py) (`should_sync(20.0)`). Single-command auto-resume from latest valid checkpoint. |
| **Google AI Pro (Colab)** | 100 Compute Units / mo | **L4 / A100 bursts** (architecture ablations, `ExIt` distillation rounds, large-batch value calibration). | **Never burn CUs on T4.** Verify vCPU allocation before launching A100 so `crforge` does not starve the GPU. |
| **Oracle Always Free ARM** | 4 Ampere A1 OCPUs, 24 GB RAM (24/7 forever) | **(1) 24/7 Eval Daemon:** pulls checkpoints, runs ONNX INT8 inference in `crforge` vs. `micro_tests`, `SearchTeacher`, and `Everlight`, updates Elo.<br>**(2) Phase 4 Human Arena:** hosts playable `crforge` matches. | Provision early via [oci_bootstrap.sh](../scripts/oci_bootstrap.sh). Never stream live RL rollouts over the network. |
| **Modal (Starter)** | \$30/mo free credits | **Burst parallel jobs:** 10–20 parallel containers for 5–15 min hyperparameter sweeps, parallel `ExIt` search generation, and Stage 2 serverless critique API. | Enforce strict container timeouts; no long idle GPU loops. |
| **Storage & Tracking** | \$0 (private HF Hub or Cloudflare R2 10 GB free + W&B Free / self-hosted MLflow on OCI) | Shared checkpoint store (`manifest.json` + SHA-256 verification), Elo logs, replays. | Retention pruning (`latest` + top-$K$ + milestone steps) already implemented in [checkpoint_sync.py](../infra/checkpoint_sync.py). |

---

## 6. Phased Implementation Roadmap & Exit Gates

### Phase 0: Completed & Verified Foundation ✅

Full report: [phase0_report.md](phase0_report.md) | Raw M1 benchmarks: [phase0_bench_m1.json](phase0_bench_m1.json)

1. **`voonhous/crforge` Build & Hog 2.6 EQ Parity (Verified):**
   * Built `third_party/crforge` (`7e0a30f0...`) + CDN tables `17.456.261206` (`~/.crforge/tables/17.456.261206`); upstream `crforge` Python suite passed **283 passed, 1 skipped** (19.01s).
   * RoyaleEngine parity suite ([test_phase0_crforge_parity.py](../tests/test_phase0_crforge_parity.py)) passed **10/10**:
     * Mirror + all **25 meta opponent decks** ([deck_pool.py](../sim/deck_pool.py)) + all **4 tower troops** (`King_PrincessTowers`, `King_CannonTowers`, `King_KnifeTowers`, `King_ChefTowers`) ran with **0 faults** and **0 `NOT_MODELLED`** refusals.
     * **Post–Sept 29, 2025 Champion & Hero rules:** Verified standard **4-card cycle** for `MightyMiner`, simultaneous deployment of **2 live `MightyMiner`s**, `ability_unit` retargeting strictly to the most recently deployed copy (`id2`), `MightyMinerBomb` spawn, and lane-switch tunneling of only `id2` while `id1` remains on its original lane; verified **2-Champion** (`MightyMiner` + `ArcherQueen`) and **Champion+Hero** (`MightyMiner` + Hero `Knight` via `SLOT_HERO`) decks opening both `s.ability(0)` and `s.ability(1)` simultaneously with 0 faults.
     * Verified **Evo Firecracker** (2-cycle evo + lingering sparks), **Evo Cannon** (2-cycle evo + spawn barrage), **Earthquake** (building/tower damage + slow buff), **Barbarian Barrel** (roll + trailing Barbarian), **Electro Spirit** (chain + `ZapFreeze` stun), **Hog Rider** (river jump + tower damage) + **Skeletons** (3 spawns), and **Fog-of-War / 180° symmetry** (`V4Adapter` passes `require_fair`, exact `x0+x1=18000`, `y0+y1=32000`, `side0+side1=1`).
2. **Throughput, Native Cloning (`fork_from`), & Lookahead Benchmarks (Verified on M1 Air):**
   * **Throughput (5 ticks/decision):** **90,533.7 ticks/s** (`4,527× RT`, 128 envs / 4 threads), **116,384.2 ticks/s** (`5,819× RT`, 128 envs / 8 threads), and **79,374.1 ticks/s** (`3,969× RT`, 64 envs / 4 threads, `fields=True`) — clearing the `>= 50k ticks/s` exit gate.
   * **Native Cloning (`SnapshotManager` in [crforge_snapshot.py](../sim/crforge_snapshot.py), 3/3 tests passed):** Mid-game (17 active entities) batched `fork_from` averaged **101.5–103.4 µs/fork** (`fair_seat_0`, `k=8..16`, p50 `78–84 µs`) and **136.5 µs/fork** (`exact_seat_-1`, `k=8`) — clearing the `< 200 µs/fork` gate with zero custom Java codegen needed.
   * **Batched Lookahead (`k=8`, 4 threads):** **5.04 ms** (`630.5 µs/cand`) for 5 steps (1.25s) and **11.16 ms** (`1,395 µs/cand`) for 20 steps (5.0s).
3. **Clean-Room `FirstLight_CR` (`Everlight`) Adapter (Verified):**
   * Audited `FirstLight_CR` `main` (0-delay, 16 runtime features) vs. `yes-delay` (`Everlight`, 21 runtime features, 20-tick play delay matching `crforge`).
   * Built [fl_royale_adapter.py](../teachers/fl_royale_adapter.py) behind a strict subprocess JSON-lines isolation boundary ([test_fl_royale_adapter.py](../tests/test_fl_royale_adapter.py), **4/4 passed**): **92/92** cards matched across Hog 2.6 EQ + 25 meta decks; live 200-step CPU smoke match of `Everlight` vs. `ScriptedBot` inside `crforge` completed with `non_wait_actions=8`, `snapped=0`, `rejected=0`, `unmapped_entities=[]`, `mean_infer_ms=95.22 ms`; verified dual Champion+Hero (`MightyMiner` + `KnightHero`) ability translation across both `ability_slots`.
4. **Cloud Checkpoint Sync & Bootstrap Plumbing (Verified Locally):**
   * Built [checkpoint_sync.py](../infra/checkpoint_sync.py) (atomic tar.gz, SHA-256 `manifest.json`, automatic fallback on corrupted latest, retention pruning, 20-min wall-clock gating, `local`/`hf`/`r2` backends; **5/5 tests passed** + CLI `smoke-test --backend local` OK) plus [kaggle_bootstrap.sh](../scripts/kaggle_bootstrap.sh) and [oci_bootstrap.sh](../scripts/oci_bootstrap.sh).
   * **Full Phase 0 Verification:** `.venv/bin/pytest tests/ -v` (**22 passed in 27.46s**), `.venv/bin/ruff check sim teachers infra eval scripts tests` (**All checks passed!**).
5. **Remaining Manual Cloud Check (Run Once Repo Is Pushed to Private GitHub):**
   * Execute `bash scripts/kaggle_bootstrap.sh` on a Kaggle T4 notebook (`HF_TOKEN`/`HF_REPO_ID` or R2 credentials set) to confirm `>= 50k ticks/s` and remote `checkpoint_sync smoke-test`.
   * Provision the Oracle Always Free 4-OCPU / 24 GB RAM Ampere A1 VM and run `bash scripts/oci_bootstrap.sh`.

---

### Phase 1: Implemented & Verified Locally ✅

Full report: [phase1_report.md](phase1_report.md)

*(Built on Phase 0's `sim/jvm_utils.py`, `sim/deck_pool.py`, `sim/crforge_snapshot.py`, `teachers/fl_royale_adapter.py`, and `infra/checkpoint_sync.py`.)*

1. **Core RL Sim Layer (`sim/` — Verified):**
   * [crforge_env.py](../sim/crforge_env.py): Vectorized RL environment wrapping `VectorBattle` (`decision_ticks=5`, level 11, CTDE dual-seat observations, exact elixir-leak calculation, 15s stall inactivity safeguard, autoreset mask handling).
   * [fog_of_war.py](../sim/fog_of_war.py): Strict Actor-observable opponent tracker reading exclusively from `enemy_seen`, `enemy_play_*`, `enemy_seen_evolution*`, and `enemy_elixir`, enforcing the **post–Sept 29, 2025 universal 4-card cycle** across all cards including live Champions (no 3-card Champion cycle).
   * [action_space.py](../sim/action_space.py): Factorized `(a_type, slot, tile)` ↔ `crforge` `0..2306` interface exposing both Champion/Hero ability slots (`CHAMP_ABILITY_0`, `CHAMP_ABILITY_1`) and strict per-card legality masks.
   * [delay_wrapper.py](../sim/delay_wrapper.py): Configurable extra 3–7 tick reaction jitter + Markovian 6-dim pending-action observation (disabled in Phase 1–2, enabled in Phase 3+).
2. **Feature Extraction & Dual Card Encoding (`features/` — Verified):**
   * [card_stats.py](../features/card_stats.py): Pure-Python table reader extracting 24 normalized stats + mechanic tags from `~/.crforge/tables/17.456.261206` across all 92 deck cards, evolutions (`Firecracker_EV1`, `Cannon_EV1`), Champions, and Hero unit rows (`KnightHero`, `BarbLogBarbarianHero`), resolving `Base` inheritance and multi-stage projectiles/buffs.
   * [encoder.py](../features/encoder.py): Vectorized CTDE encoder producing `(B, 24, 32, 18)` spatial grids + vocab ID maps, 126-dim Actor global/hand/dual-ability/FoW-belief vectors, and 56-dim + card-ID privileged Critic vectors (bit-for-bit FoW isolation verified).
3. **Deterministic Tactical Unit Tests & Replay Export (`eval/` — Verified):**
   * [micro_tests.py](../eval/micro_tests.py): **28 deterministic Hog 2.6 EQ tactical drills** across 8 categories (anti-EQ Cannon, Barbarian Barrel, Skeletons micro, Evo/King discipline, Electro Spirit resets, Hog+EQ offense, **post–Sept 29, 2025 4-card Mighty Miner cycle, simultaneous multi-deploy & latest-copy ability retargeting**, and dual Champion+Hero control) — **28/28 (100%)** reference pass vs **0/28** passive wait pass.
   * [replay_export.py](../eval/replay_export.py): Exports LibGDX-compatible `crforge` `replay.json` + step-by-step `V_obs` win-probability `analysis.json`.
4. **Clean-Room `SearchTeacher` (`teachers/search_teacher.py` — Verified):**
   * [search_teacher.py](../teachers/search_teacher.py): Clean-room depth-0 heuristic, depth-1 `SnapshotManager.batched_lookahead`, and depth-2 `SnapshotManager.fork_fair_determinized` minimax teacher supporting all 25 meta decks and dual Champion/Hero abilities.
5. **Backbone A + Recurrent CTDE PPO + Eval Daemon (`models/`, `training/`, `eval/`, `infra/` — Verified Locally):**
   * [dilated_resnet_gru.py](../models/dilated_resnet_gru.py) (**2,380,452** default params; **546,036** smoke preset), [action_heads.py](../models/action_heads.py), [critic.py](../models/critic.py), [reward.py](../training/reward.py) (with tick-0 King `awake` guard, premature King penalty, leak penalty, and linear annealing), and [ppo_learner.py](../training/ppo_learner.py) (recurrent chunked PPO + `CheckpointSyncer` + `--resume`).
   * [gauntlet.py](../eval/gauntlet.py) + [oci_eval_daemon.py](../infra/oci_eval_daemon.py) verified end-to-end (PPO smoke train → local sync → `oci_eval_daemon --once` → `elo_history.jsonl`, `elo_leaderboard.json`, and `replay.json` resync).
   * **Fused Recurrent Path (`models/dilated_resnet_gru.py`):** `forward_sequence()` splits clean sequences (~98% of chunks) into one fused cuDNN `nn.GRU` call and runs step-wise episode-boundary resets only on chunks containing `dones`, alongside single-upload GPU rollout slicing in `ppo_learner.py` for ~3–4× faster T4 iteration speed.
* **Phase 1 Kaggle Smoke Audit & Convergence Fixes (Applied Post–250-Update Smoke Run):**
   * Initial Kaggle T4 smoke (`1.02M` steps, `34.3 min` at `497 dec/s`, `id_dropout_p=0.25`, `gamma=0.995`, `beta_hp=0.20`, `wait_bias=1.8`) climbed from `12.5%` to `43%` WR vs `random_opponent` and plateaued while entropy dropped to `0.187`.
   * **Root causes fixed:**
     1. *Choice-only policy gradients & advantage normalization:* Mask out ~65% forced-`WAIT` ticks (low elixir / opening lock where $\nabla \log \pi = 0, H = 0$) from `pg_loss`, advantage normalization, and `approx_kl`/`clip_frac`, preventing critic losses from drowning the trunk (`~3×` policy signal recovery).
     2. *Decoupled conditional entropy ([action_heads.py](../models/action_heads.py)):* Replaced `p(PLAY)`-weighted entropy (which starved `tile_logits` and biased `type_logits`) with unweighted conditional entropy $H_{\text{type}} + 0.5 H_{\text{slot}} + 0.15 H_{\text{tile}}$ (detached slot weights so `H_tile` never favors high-tile spells).
     3. *Hierarchical greedy decoding ([action_heads.py](../models/action_heads.py), [gauntlet.py](../eval/gauntlet.py)):* Replaced flat `2,307`-way argmax (which picked `WAIT` 100% of the time even at `P(PLAY) = 80%`) with exact `type -> slot -> tile` greedy decoding in both PyTorch and ONNX `PolicyWrapper`.
     4. *On-policy consistency (`id_dropout_p=0.0` in PPO + inverted `1/(1-p)` scaling in `CardDualEncoder`, `inactivity_mode="penalty"`):* Eliminated train/eval dropout shift in PPO ratios and unlogged `force_action` overrides.
     5. *Long-horizon credit assignment:* Tuned `gamma=0.999`, `gae_lambda=0.97`, `beta_hp=0.50`, `wait_bias=1.0`, `seq_len=32`, unclipped value regression (`value_clip_coef=0.0`), and `weight_decay=0.0` in [phase1_smoke.yaml](../configs/phase1_smoke.yaml) & [phase1_default.yaml](../configs/phase1_default.yaml).
* **Phase 1 Kaggle `v2` Diagnostic & Spatial Rebalancing (`v3` Fixes):**
   * `phase1_smoke_v2` (`998,888` steps, `243` updates) solved value estimation (`explained_variance` reached **`+0.97`**) and climbed to **`0.61` `win_rate_100`** (`upd 137`) before `kl` spiked (`0.075`) and `p_play` ran up to `0.86` while `h_tile` remained nearly flat (`~5.0–5.2` nats), regressing to `0.35` WR.
   * Gradient profiling revealed `type_head` (`||g|| = 0.920`) outweighed `slot_head` (`0.009`, `~99×` smaller), `tile_conv` (`0.027`, `~34×` smaller), and `slot_film` (`0.001`, `~920×` smaller), while joint log-prob ratios normalized by `PLAY+WAIT` variance clipped out tile updates.
   * **Fixes applied for `v3`:**
     1. *Stage-balanced factorized PPO ([ppo_learner.py](../training/ppo_learner.py)):* Split surrogate optimization into per-stage clipped PPO objectives (`pg_type_weight=0.5`, `pg_slot_weight=1.0`, `pg_tile_weight=1.5`) with per-minibatch within-stage advantage normalization (no `WAIT` dilution on `slot`/`tile`) and `target_kl=0.02` epoch early stopping.
     2. *Arena CoordConv + rank-16 spatial prior ([action_heads.py](../models/action_heads.py)):* Added normalized `(1, 4, 32, 18)` arena geometry (`y, x, |x|, river_prox`), a factorized rank-16 card-conditioned tile prior (`tile_prior_proj @ tile_prior_basis`), `LayerNorm` before `type_head`, `0.1` orthogonal head gain, and tuned `lr=3e-4 -> 1e-4`, `max_grad_norm=1.0`, and `ent_tile_weight=0.015`.
     3. *Fast `RewardShaper` entity scan & headless Kaggle runner ([reward.py](../training/reward.py), [scripts/kaggle_kernel/](../scripts/kaggle_kernel)):* Skipped King-awake entity scans on inactive states and added automated `kaggle kernels push -p scripts/kaggle_kernel` tooling.
   * **Remaining Phase 1 Cloud Exit Gate (Kaggle T4):** Run `v3` via `kaggle kernels push -p scripts/kaggle_kernel` (`configs/phase1_smoke.yaml`, `500` updates) to verify `>95%` win rate vs `random_opponent` alongside OCI eval daemon tracking.

---

### Phase 2: Curriculum Bootstrapping & Multi-Deck Competency (Weeks 5–7)

1. **Curriculum Stage 1 (`SearchTeacher` Ladder):** Train Hog 2.6 EQ against `SearchTeacher` across all 25 meta decks, scaling search depth `0 → 1 → 2` as win rate exceeds 70%. Verify `>= 70%` pass rate on `micro_tests`.
2. **Curriculum Stage 2 (`Everlight` Sparring Gauntlet):** Introduce `FirstLight_CR`'s 20-tick-delay **`Everlight`** model (piloting the 25 meta decks inside `crforge` via [fl_royale_adapter.py](../teachers/fl_royale_adapter.py)) as a **frozen high-skill sparring opponent** (~30–50% of training games, mixed with `SearchTeacher` and early self-play).
   * *Clean-Room Discipline:* Learn purely via RL win/loss interaction against `Everlight` (never copying weights or shipping `FirstLight_CR` code).
3. **Train Clean-Room Multi-Deck Opponent Policy (Parallel Track):** Using the same `card_stats.py` dual encoder, train a compact multi-deck opponent policy across the 25 meta decks (seeded vs. `SearchTeacher`, `Everlight`, and Hog EQ checkpoints) to provide an adaptive, 100% clean-room opponent pool for Phase 3 exploiters.
* **Phase 2 Exit Gate:** Hog 2.6 EQ beats depth-2 `SearchTeacher` **>85%** across 25 decks, achieves **$\ge 40\text{–}50\%$** win rate against `Everlight` across meta decks, and passes **$\ge 80\%$** of `micro_tests`.

---

### Phase 3: PFSP League RL, Archetype Exploiters & Reward Annealing (Weeks 8–12)

1. **PFSP League (`training/league.py`):** Keep 50–100 FP16 historical checkpoints in Kaggle T4 VRAM and sample opponents via Prioritized Fictitious Self-Play weighted toward lowest-win-rate matchups:
   * ~40% Adaptive **Multi-Deck Opponent Policy** (latest + PFSP history across 25+ meta decks, including Champion+Hero decks).
   * ~25% **Archetype Exploiters** (targeted short RL runs on hard Hog EQ counters — LavaLoon, Splashyard/Graveyard, Tornado decks, Royal Recruits, X-Bow, Miner Poison — trained specifically to expose weaknesses in the latest Hog EQ checkpoint).
   * ~20% **`FirstLight_CR` Anchors (`Everlight` + `hog26-specialist1/2.pt`)** — frozen external anchors preventing league drift (using a 16-feature/0-delay compatibility wrapper or `migrate_checkpoint_card_runtime.py` for the earlier `main` Hog 2.6 specialists).
   * ~15% **Hog 2.6 EQ Mirror Self-Play** (sharpens 1-tile micro, Evo Cannon/Firecracker cycling, and dual Mighty Miner timing).
2. **Enable Realistic Human Latency:** Activate `delay_wrapper.py` (extra 3–7 tick random jitter on top of native 20-tick play delay) + starting-hand randomization.
3. **Architecture & Value Calibration Sweeps (Modal + Colab L4/A100):**
   * A/B test **Backbone B (`HybridEntitySpatialNet`)** vs. **Backbone A (`DilatedResNetGRU`)** on Modal; keep whichever wins Elo-per-compute.
   * Linearly anneal shaping weight $\alpha_{\text{stage}} \to 0$ so final checkpoints optimize pure match win rate (including deliberate tower trades and tiebreaker play) and output well-calibrated win probabilities from both $V_\phi$ and $V_{\text{obs}}$.
4. **Expert Iteration (`ExIt`) Polish (`search/rollout_search.py` + `training/exit_distill.py`):** Run 2–3 rounds of lookahead search on hard PFSP/exploiter positions (burst-parallelized on Modal) and distill search-improved policy & value targets back into the main network.
* **Phase 3 Exit Gate:** Consistent **>55–65%** win rate vs. `Everlight` across meta matchups, competitive/winning record vs. `hog26-specialist1/2.pt` inside `crforge`, **>95%** `micro_tests` pass rate, low Brier score on held-out matches, and zero obvious macro/King-activation blunders on manual LibGDX inspection.

---

### Phase 4: Search-Augmented Strength, Human Arena & Stage 2 Handoff (Weeks 13–16)

1. **Benchmark Policy + Lookahead Search:** Measure Elo lift of `Policy + rollout_search` (0.5s, 2s, 5s budgets) over raw `Policy` against `Everlight`, `hog26-specialist`, and fresh exploiters.
2. **Launch Public "Beat the Hog EQ Bot" Arena (Zero ToS Risk):** Host a WebSocket-driven `crforge` playable arena on the **Oracle Always Free ARM** server and invite Ultimate Champion / top Hog EQ players to play 1v1 matches. Convert every human loss into a new `micro_tests` drill + Exploiter seed for targeted fine-tuning.
3. **Stage 2 Critique Prototype (`critique/analyzer.py`):**
   * Run counterfactual $\Delta V$ scanning + 2-ply `crforge` refutation/best-line rollouts on 20–50 human-vs-bot matches (using `V_obs` + `fork_fair` determinization for hidden cards).
   * Connect a low-cost/free-tier LLM to the deterministic JSON diff and grade 50 explanations with strong human players *before* building the web frontend and Stage 2 video-CV replay parser (which will reuse `SnapshotManager.start_from_replay` for drift-free periodic resync).

---

## 7. Key Risks & Mitigations (Updated Post–Phase 0)

1. **Sim-to-Sim Version Gap with `FirstLight_CR` (`15.535.13` vs. `17.456.261206`):** `Everlight` (`yes-delay`) already matches `crforge`'s 20-tick play delay and passes 92/92 card mapping with 0 rejected actions, but minor balance diffs and visual-only rows (e.g., `Cannon_EV1_barrage_visualizer_*`) differ across versions, and `main`'s `hog26-specialist1/2.pt` were trained with 0-tick delay and 16 runtime features. **Mitigation:** `CrforgeToFirstLightAdapter` safely logs/skips visual-only rows and maps Hero unit rows cleanly; keep clean-room `SearchTeacher` + our own multi-deck opponent policy as the primary self-contained training backbone, and treat `hog26-specialist1/2.pt` as a secondary benchmark anchor with explicit delay-mismatch accounting.
2. **`crforge` State-Cloning & Lookahead Overhead:** *Largely de-risked in Phase 0* — native `fork_from` hit **101–136 µs/fork** (`k=8..16`) and 8-candidate 5s `lookahead` hit **11.16 ms** on M1 Air. **Mitigation:** Still avoid starving PPO rollout CPUs during heavy `ExIt` search by offloading parallel search generation to Modal containers and reserving deeper 2-ply minimax for Stage 2 offline analysis.
3. **Card-Stat Generalization Limits:** Unseen cards with novel scripted mechanics cannot be solved purely by 24 tabular stats. **Mitigation:** Stat vectors + 20–30% ID dropout provide strong baseline play across patches/rebalances, while `card_stats.py` + the automated Kaggle/Colab fine-tuning pipeline lets new evolutions/Champions/Heroes be integrated rapidly.
4. **Kaggle 9–12 Hour Session Caps & OCI A1 Capacity:** **Mitigation:** Treat every GPU worker as ephemeral via [checkpoint_sync.py](../infra/checkpoint_sync.py) (20-min atomic sync + corruption fallback), and provision the OCI Always Free ARM VM early before Phase 1's eval daemon goes live.
5. **Local/Cloud Python & JDK Version Sensitivity:** Default macOS Python 3.15 and OpenJDK 22 fail wheel installs and JPype DLL resolution. **Mitigation:** Keep Python constrained to `>=3.11,<3.14` (`pyproject.toml`), rely on [jvm_utils.py](../sim/jvm_utils.py) for JDK 21 discovery, and pin JDK 21 in [kaggle_bootstrap.sh](../scripts/kaggle_bootstrap.sh) and [oci_bootstrap.sh](../scripts/oci_bootstrap.sh).

---

### Immediate Next Step (Kaggle Cloud Smoke Gate & Phase 2 Kickoff)

1. Push `royaleengine` to your private GitHub repository and run [kaggle_bootstrap.sh](../scripts/kaggle_bootstrap.sh) + [oci_bootstrap.sh](../scripts/oci_bootstrap.sh).
2. Run the Kaggle T4 `<1 hour >95% vs random` smoke gate (`python -m training.ppo_learner --config configs/phase1_smoke.yaml --updates 250`) while pointing [oci_eval_daemon.py](../infra/oci_eval_daemon.py) at the shared HF/R2 checkpoint store.
3. Begin **Phase 2 Curriculum Bootstrapping**: train `configs/phase1_default.yaml` (`2.38M`-param `DilatedResNetGRU`) against `SearchTeacher` (`depth 0 -> 1 -> 2` across all 25 meta decks) and mix in `Everlight` via [fl_royale_adapter.py](../teachers/fl_royale_adapter.py).
