# Simulator-Agnostic `ObsEncoder` Tower-Troop Input Design (`v3.1`)

**Date:** 2026-12-15  
**Scope:** Architectural & representation design for adding tower-troop identity, normalized stat profiles, Royal Chef cooking progress, and Dagger Duchess dagger inventory to RoyaleEngine's `ObsEncoder` (`v3.0 → v3.1`), `DilatedResNetGRU`, `DualCriticHead`, and `mirror.py` — engineered to transition cleanly from `crforge` to **Null's Royale** or any future Clash Royale simulator / visual replay bridge.  
**Design Status:** Specification only (no `features/encoder.py` or `models/` code modified yet).

---

## 1. Current State & Observability Gap Audit

### What `crforge` Simulates vs. Exposes vs. What `ObsEncoder` Reads Today

| Tower Signal | Simulated in `crforge` Core? | Exposed in `crforge` Schema v4? | Consumed by RoyaleEngine `ObsEncoder` (`v3.0`)? |
| :--- | :--- | :--- | :--- |
| **Tower troop identity** (`PrincessTower`, `Cannoneer`, `DaggerDuchess`, `ChefTower`) | **Yes** | **Yes** — `KIND_TOWER` entity `E_ROW` + `E_MAX_HP` ([`LadderEnv.java`](../third_party/crforge/env/src/main/java/org/crforge/env/LadderEnv.java#L2538-L2551)) | **No** — [`encoder.py`](../features/encoder.py#L426-L431) divides `hp / max_hp` and [`encoder.py`](../features/encoder.py#L611-L614) skips all `KIND_TOWER` entities (`if kind == self._kind_tower: continue`). |
| **Tower HP / Alive / King Awake / Targeting / Attack & Load timers** | **Yes** | **Yes** — `H_TOWERS`, `F_ALIVE`, `F_AWAKE`, `F_NO_ATTACK`, `E_ATTACK_MS`, `E_LOAD_MS`, `E_TARGET` | **Partial** — reads HP fraction (`g[11:17]`, `grid_base[:, 18:20]`) and King `awake` (`g[17:19]`), **discards `E_ATTACK_MS`, `E_LOAD_MS`, `F_NO_ATTACK`, and `E_MAX_HP`**. |
| **Dagger Duchess dagger inventory & recharge** | **Yes** — [`BurstAttack.java`](../third_party/crforge/core/src/main/java/org/crforge/core/battle/action/BurstAttack.java) (`MaxChargeCount=8`, `RechargeTime=900 ms`, `RechargeIncrement=1`, `DepletedIndex=3`) | **No** *(only indirect `F_NO_ATTACK` at 0 charges, attack/load timers, & `TowerKnifeThrowerProjectile` spawns)* | **No** |
| **Royal Chef cook bar & throw state** | **Yes** — [`ChefCooking.java`](../third_party/crforge/core/src/main/java/org/crforge/core/battle/action/ChefCooking.java) (`StartCookingDelay=13000 ms`, `ContributionNeeded=23000 * 20`, `Baseline=300`, `Idle=350`, `Attacking=0`) | **No** *(only `ChefTower_pancake_projectile` flight & `E_BUFFS` on buffed friendly/enemy troops)* | **No** |

Additionally, [`sim/deck_pool.py`](../sim/deck_pool.py#L35-L100) defines `SUPPORTED_TOWER_TROOPS` (`King_PrincessTowers`, `King_CannonTowers`, `King_KnifeTowers`, `King_ChefTowers`), but `HOG_26_EQ` and every entry in `META_OPPONENT_DECKS` currently set `tower_troop="King_PrincessTowers"`, so trained policies have near-zero exposure to Cannoneer, Dagger Duchess, or Royal Chef.

### Why This Blindness Hurts Policy Performance
1. **Dagger Duchess (`King_KnifeTowers`):** Optimal play depends heavily on whether the defending Duchess holds **8/8 daggers** (rapid burst melts unsupported Hog / Spirits / Bats) vs. **0–2 depleted daggers** (`0.90 s` per single knife recharge + `0.42–0.50 s` depleted cadence — wide open to Hog / Bait / Bridge Spam punishes).
2. **Cannoneer (`King_CannonTowers`):** Low HP (`2616` vs `3052` at lv11), slow `2.2 s` hit speed, high single-target damage (`79` base vs Princess `50`). Demands swarm/bait soaking (`Skeletons` in front of `HogRider`) rather than lone medium-HP pushes.
3. **Royal Chef (`King_ChefTowers`):** Lower tower HP (`2703` at lv11) and slower Princess attack (`1.0 s`), trading DPS for periodic **+1 level pancake buffs** (~`23 s` cycle when both towers are idle after the `13 s` opening delay, paused while towers attack in `17.456.261210`!). Knowing `cook_progress` tells the agent whether to apply split/chip pressure to reset/delay opponent cooking or wait for a friendly pancake buff before crossing the bridge.

---

## 2. Simulator-Agnostic Intermediate Contract (`TowerTroopObs`)

To ensure RoyaleEngine is **never tightly coupled to `crforge` Schema v4 integer IDs** and can transition cleanly to **Null's Royale** (private-server/client hook, custom balanced cards, or replay/vision adapter), `ObsEncoder` should consume a **canonical, backend-neutral intermediate representation** populated by thin simulator adapters.

```text
  [ CRForgeAdapter ] ─────────┐
  [ NullsRoyaleAdapter ] ─────┼──▶ TowerTroopObs (Canonical Struct) ──▶ ObsEncoder ──▶ DilatedResNetGRU (v3.1)
  [ Vision / ReplayAdapter ] ─┘
```

### 2.1 Why Canonical Archetypes + Stat Vectors (Never Raw Simulator Vocab IDs)
- **Vocabulary shifts across versions & simulators:** Upgrading game tables from `17.456.261206 → 17.456.261210` shifted **1,382** `crforge` vocabulary IDs (`Cannoneer`, `DaggerDuchess`, `ChefTower` indices can shift whenever supercell/Null's Royale adds cards). Null's Royale also uses client strings or modded/custom tower troops.
- **Zero-shot generalization via physics stats:** Instead of passing raw `crforge` `vocabulary` IDs into tower heads, map tower names through a small canonical **Tower Archetype ID** (`0..15`, small learned embedding) **paired with an 11-dim normalized tower stat vector** parsed dynamically from each simulator's data tables or `configs/tower_troop_registry.yaml`. If Null's Royale introduces a custom or rebalanced tower troop (say a buffed Cannoneer or a seasonal Goblin/Event tower), it maps to `archetype_id = 0` (`unknown/custom`) while its **exact HP, damage, DPS, hit speed, range, splash, burst/support flags** still enter the policy accurately!

### 2.2 Schema Definition (`TowerSideSpec` + `PrincessSlotDyn` + `KingSupportDyn`)

Each observation carries two symmetric `SideTowerObs` records (`own` = index `0`, `enemy` = index `1`, always in seat frame where `left` = `x < width/2` and `right` = `x >= width/2`):

1. **Per-Side Tower Troop Profile (Static/Slowly-Varying within Match, `SIDE_SPEC_DIM = 1 + 11`):**
   - `archetype_id: int64` — compact canonical ID:
     - `0 = UNKNOWN / CUSTOM` (Null's Royale custom or unseen tower troop)
     - `1 = PRINCESS` (`PrincessTower` / `King_PrincessTowers`)
     - `2 = CANNONEER` (`Cannoneer` / `King_CannonTowers`)
     - `3 = DAGGER_DUCHESS` (`DaggerDuchess` / `King_KnifeTowers`)
     - `4 = ROYAL_CHEF` (`ChefTower` / `King_ChefTowers`)
     - `5 = GOBLIN_QUEEN` (reserved for temporary/Null's Royale modes)
     - `6..15 = RESERVED`
   - `spec_stats: float32[11]` *(resolved at tournament/match level so level-11 vs Null's maxed/custom levels normalize cleanly)*:
     1. `max_hp_norm = log1p(base_princess_hp) / 10.0`
     2. `dmg_norm = clamp(hit_damage / 400.0, 0, 2)`
     3. `dps_norm = clamp(sustained_dps / 300.0, 0, 2)`
     4. `hit_speed_norm = clamp(hit_speed_ms / 3000.0, 0, 2)`
     5. `first_hit_norm = clamp(first_hit_ms / 2000.0, 0, 2)`
     6. `range_norm = clamp(range_units / 10000.0, 0, 1.5)`
     7. `is_splash` (`0.0 / 1.0`)
     8. `has_burst_ammo` (`1.0` if max charges > 0)
     9. `max_charges_norm = clamp(max_charges / 10.0, 0, 2)` (`0.8` for Dagger Duchess)
     10. `has_support_passive` (`1.0` if King runs cooking/spawning passive)
     11. `spec_known` (`1.0` if identity/stats known, `0.0` at frame 0 in blind pixel-only adapters if opponent tower troop is hidden until revealed)

2. **Per-Princess-Tower Dynamic State (`4` slots: `[own_L, own_R, enemy_L, enemy_R] × 12 floats = 48`):**
   - Core spatial/combat state (all sims):
     - `alive` (`0/1`)
     - `hp_frac` (`hp / max_hp`, `[0, 1]`)
     - `log_max_hp` (`log1p(max_hp) / 10.0`, encodes level differential e.g. Chef +1 or Null's level caps!)
     - `is_attacking` (`1.0` if `target != NO_TARGET` or `attack_ms > 0`)
     - `attack_cycle_prog` (`clamp(attack_ms / hit_speed_ms, 0, 1)`)
     - `load_prog` (`clamp(load_ms / max(load_ms_base, 1), 0, 1)`)
     - `no_attack_flag` (`1.0` if stunned / frozen / Dagger Duchess depleted at 0 ammo)
   - Masked burst/ammo resource gauge (Dagger Duchess & future ammo towers):
     - `res_known` (`1.0` if counter is observed or tracked, `0.0` if unobserved / disabled)
     - `res_is_exact` (`1.0` if read natively from simulator/memory/UI HUD, `0.0` if dead-reckoned estimate)
     - `res_frac` (`clamp(charges / max_charges, 0, 1)`, `0.0` when `res_known == 0`)
     - `res_depleted` (`1.0` if in depleted reload state, `0.0` otherwise)
     - `recharge_prog` (`clamp(recharge_timer_ms / recharge_time_ms, 0, 1)`)

3. **Per-Side King & Support-Passive Dynamic State (`2` slots: `[own_K, enemy_K] × 9 floats = 18`):**
   - Core King state:
     - `alive` (`0/1`), `hp_frac` (`[0, 1]`), `log_max_hp`, `awake` (`0/1`)
   - Masked side-wide support gauge (Royal Chef cook timer / Null's Royale or future King passives):
     - `sup_known` (`1.0` if observed/tracked, `0.0` otherwise)
     - `sup_is_exact` (`1.0` if native/memory/HUD-exact, `0.0` if dead-reckoned estimate)
     - `sup_prog` (`clamp(cook_bar / full_bar, 0, 1)`, e.g. `0.0 → 1.0`)
     - `sup_initial_delay_frac` (`clamp(start_delay_left_ms / start_delay_ms, 0, 1)`, counts `1.0 → 0.0` over the `13 s` Chef opener)
     - `sup_throwing` (`1.0` when bar is full & pancake throw countdown is active)

### 2.3 Why Explicit `(known, is_exact)` Masks Are Essential for Simulator Transitions
Without explicit observability flags, a neural net cannot tell the difference between **"Dagger Duchess has 0 daggers left (punish NOW!)"** and **"this simulator/adapter cannot see Duchess ammo (`0.0` placeholder)"**. Carrying `(res_known, res_is_exact)` and `(sup_known, sup_is_exact)`:
- Keeps missing channels unambiguous across **CRForge Tier-1 (tracked)**, **CRForge Tier-2 (exact)**, **Null's Royale memory/packet hook (exact)**, and **Null's Royale screen/OCR fallback (partial or noisy)**.
- Allows **observability dropout augmentation** during PPO training (Section 4.4), ensuring the same weights stay well-calibrated across all simulators.

---

## 3. Three-Tier Telemetry Acquisition Strategy

### Tier 1: Immediate (`crforge` Schema v4 Unchanged) — Dead-Reckoning `TowerResourceTracker`

Works **immediately** on pinned/rebuilt `crforge` `983fe22` with zero Java/JNI changes and zero `SEAT_INTS` breaks:
1. **Tower Troop Identity & Stats (Exact):** Extracted directly from `obs`'s `KIND_TOWER` entity rows (`E_ROW`, `E_SIDE`, `E_X`, `E_MAX_HP`, `E_FLAGS`, `E_ATTACK_MS`, `E_LOAD_MS`, `E_TARGET`). Left vs. right lane is uniquely determined in seat coordinates (`x < width_units / 2` vs `x >= width_units / 2`).
2. **Dagger Duchess Ammo Estimator (`res_known=1.0, res_is_exact=0.0`):** A vectorized stateful `TowerResourceTracker` inside `sim/fog_of_war.py` (following the exact lifecycle/reset pattern of `OpponentBeliefTracker`) tracks each Duchess lane (`[B, 4]`):
   - **Parameters from game tables (never hardcoded):** reads `MaxChargeCount`, `RechargeTime`, `RechargeIncrement`, `HitSpeed` directly from `DaggerDuchess` + `DaggerDuchess_OnStartingAction` in `actions.json` / `buildings.json`.
   - **Initial state:** `charges = max_charges` (`8`), `depleted = 0`, `recharge_ms = 0`.
   - **Shot detection (no hidden state used):** counts newly spawned `TowerKnifeThrowerProjectile` rows originating at that tower's `(x, y)` (deduplicated by `E_ID`) **plus** `E_ATTACK_MS` rising-edge wrap detections for melee/close-range zero-flight shots. Each shot decrements `charges = max(0, charges - 1)`; reaching `0` sets `depleted = 1`.
   - **Empty calibration & idle recharge:** When `F_NO_ATTACK` is set on an unstunned Duchess (`buffs` free of freeze/zap), snap `charges = 0, depleted = 1` (exact resync!). Whenever `!is_attacking` (`E_ATTACK_MS == 0` and `E_TARGET == NO_TARGET`) and `charges < max_charges`, accumulate `dt_ms * (hit_speed_percent / 100.0)` into `recharge_ms`; each `RechargeTime` (`900 ms`) increments `charges += RechargeIncrement` and clears `depleted` when `charges >= 2` (matching `BurstAttack.java:61`).
   - Because decision step = `500 ms` and shots/buffs are strictly seat-observable, dead-reckoned ammo error stays within `<= ±1` dagger and auto-resyncs at both `0` (`F_NO_ATTACK`) and `8` (full idle clamp).
3. **Royal Chef Cook-Timer Estimator (`sup_known=1.0, sup_is_exact=0.0`):**
   - **Parameters read from `ChefTower_CookingAction` in `actions.json`:** `StartCookingDelay` (`13,000 ms`), `ContributionNeeded` (`23,000`), `ContributionBaseline` (`300`), `ContributionIdle` (`350`), `ContributionAttacking` (`0`), `ContributionDestroyed` (`0`), `BAR_SCALE = 20`.
   - **Per-tick / per-step update (`50 ms` substeps over `decision_ticks`):**
     - Decrement `start_delay_left_ms` from `StartCookingDelay` (`13,000 ms`).
     - Once `0`, compute each side's Princess tower states from **observable** entity fields: for each alive Princess slot (`ChefTower`), add `ContributionAttacking` if `E_TARGET != NO_TARGET or E_ATTACK_MS > 0` else `ContributionIdle`, scaled by `E_HIT_SPEED_PERCENT / 100.0`; add `ContributionDestroyed` if destroyed; add `ContributionBaseline` (see `ChefCooking.java:31-37`).
     - Detect pancake release strictly from observable projectiles: when a new `ChefTower_pancake_projectile` appears on that side (deduplicated by `E_ID`), subtract `ContributionNeeded * 20` (keeping clamp `>= 0`).
   - **Why `Tier 1` works seamlessly across versions:** Updating tables from `17.456.261206 → 17.456.261210` or balance-patching `RechargeTime` / `StartCookingDelay` automatically updates the tracker without code edits!

### Tier 2: Optional Exact `crforge` Header Telemetry (`HEADER_INTS = 224` Reserved Slots)

Inspection of [`Schema.java`](../third_party/crforge/env/src/main/java/org/crforge/env/Schema.java#L384-L388) shows `H_ENEMY_SEEN_EVOLUTION_NEED` ends at index `216`, leaving **`8` reserved zeroed integers (`216..223`) inside `HEADER_INTS = 224`**!
- **Minimal Schema v4-compatible or v5 header addition (both seats symmetric):**
  - `H_OWN_TOWER_RES[2]` / `H_ENEMY_TOWER_RES[2]`: left/right Dagger Duchess charges remaining (`-1` if not charge-based), packed or separate `depleted` bit.
  - `H_OWN_KING_SUPPORT_PCT` / `H_ENEMY_KING_SUPPORT_PCT`: Royal Chef cook bar `0..1000` (per-mille, `-1` if no support cooking passive).
- **Fog-of-War & Fairness Note:** In the real Clash Royale client, **both** players see the dagger count indicator above Dagger Duchess towers and the pancake cooking progress bar/animation above the Royal Chef King tower (`IndicatorExportName: dagger_dutches_charge_counter / chef_pancake_charge_counter` in `actions.json`). Exposing exact values for both `own` and `enemy` is **strictly seat-fair**! However, if you ever train against a partial-info variant, `TowerResourceTracker` remains active whenever these header slots read `-1` (`UNKNOWN`), automatically falling back from `(known=1, is_exact=1)` to `(known=1, is_exact=0)`.

### Tier 3: Transitioning to Null's Royale & Future Simulators / Visual Bridges

To add a **Null's Royale** backend (e.g. `sim/nulls_env.py` + `NullsRoyaleAdapter`), implement a single adapter class conforming to `TowerObsSource`:
1. **Protocol / Packet / Memory Hook Mode:** Map incoming server state (tower card ID/string + tower HP + ammo counter / chef timer if exposed in BattleState / Fridas / custom private-server endpoint) directly into `TowerTroopObs` with `spec_known=1, res_is_exact=1` (or `0` if only troop ID + projectile events are intercepted, reusing `TowerResourceTracker` verbatim!).
2. **Screen-Capture / Pixel Bridge Mode:** When running on an unmodified client or Null's Royale APK via vision:
   - OCR/classifier reads tower troop icon/HP bar max -> populates `archetype_id` and `spec_stats`; sets `res_known=0` (or reads the on-screen `0..8` dagger pips -> `res_known=1, res_is_exact=0`) and `sup_known=0`.
3. **Custom / Modded Null's Royale Tower Troops:** Add a lightweight `configs/tower_troop_registry.yaml` keyed by canonical/Null's row names (`hitpoints, damage, hit_speed_ms, load_ms, range_units, is_splash, max_charges, recharge_ms, cook_full_ms, cook_start_delay_ms`). Any unseen or Null's-custom tower card gets `archetype_id = 0` (`UNKNOWN`) + its real `spec_stats` float vector, avoiding embedding collisions or crashes.

---

## 4. Neural Integration (`v3.1`), Checkpoint Warm-Start, & `mirror.py` Equivariance

### 4.1 Critical Constraint: Preserving `v15_u293_ema` Weights at Step 0

Inspecting [`models/dilated_resnet_gru.py:213-245, 310-352`](../models/dilated_resnet_gru.py#L213-L245) reveals **two traps to avoid** if we plan to warm-start `v16`/`v17` from `v15_u293_ema` (`1650.3` det Elo):
1. **Do NOT concatenate new dims directly into `global_in` before `self.global_encoder[0]` (`nn.LayerNorm(in_global)`):** `LayerNorm`'s elementwise mean/variance statistics and weight vector change shape and immediately perturb `g` (which modulates every `DilatedFiLMResBlock` via `gamma, beta`) on step 0.
2. **Do NOT inject tower vocab IDs into `grid_friendly_ids` / `grid_enemy_ids` on tower tiles for existing checkpoints:** `ObsEncoder` currently leaves tower tiles `0` in `grid_friendly_ids` / `grid_enemy_ids` ([`encoder.py:613-614`](../features/encoder.py#L613-L614)). Writing `PrincessTower` (`1182`) or `ChefTower` (`315`) into those ID grids immediately shifts `spatial_stem` outputs across every tower tile before any training update runs.

### 4.2 Recommended Zero-Init Residual Architecture (`TowerContextEncoder`)

Add a clean, self-contained **Tower Context Residual Branch** inside `DilatedResNetGRU`:

```text
  tower_own_spec_id (B,) ──┐
  tower_enemy_spec_id (B,) ┼─▶ nn.Embedding(16, 16)
  tower_spec_stats (B,2,11)┘
  tower_princess_dyn (B,4,12) ─▶ DeepSets / Lane-Pair Encoder (mean+max over L/R) ─┐
  tower_king_dyn (B,2,9) ───────────────────────────────────────────────────────────┼─▶ tower_ctx_enc
                                                                                          │
                                        g = global_encoder(global_in) + LinearZero(tower_ctx)
```

1. **New `EncoderBatch` Tensors (Simulator-Agnostic, fixed shape across ALL simulators):**
   - `tower_archetype_ids`: `(B, 2)` `int64` (`[own, enemy]`, `0..15`)
   - `tower_spec_stats`: `(B, 2, 11)` `float32`
   - `tower_princess_dyn`: `(B, 4, 12)` `float32` (`[own_L, own_R, enemy_L, enemy_R]`)
   - `tower_king_dyn`: `(B, 2, 9)` `float32` (`[own_K, enemy_K]`)
   *(Total compact payload: only `2` int64 + `22 + 48 + 18 = 88` floats per frame — negligible RAM/compute overhead!)*
2. **Zero-Init Residual Fusion into `g` (`+~25k` params, `<1%` of `2.51M`):**
   - `tower_ctx_enc` (`LayerNorm -> Linear(142, 64) -> SiLU -> Linear(64, c.global_dim)`) encodes both sides' tower troop identities, stats, pooled `L/R` princess gauges (`mean` + `max` for left/right symmetry!), and King/Chef support states.
   - Its final `Linear(..., c.global_dim)` **weight and bias are initialized to exact `0.0`** when creating `v3.1` (while loading `v15_u293_ema` with strict-subset weight transfer: all existing weights load verbatim, new `tower_*` modules start zero-impact).
   - **Result:** At step 0, `g` is **bit-for-bit identical** to `v15_u293_ema` (`KL == 0.0`, `Elo == 1650.3` preserved), yet gradients immediately flow from `V_obs` and PPO policy losses into `tower_ctx_enc` and FiLM conditioning whenever non-Princess towers appear!
3. **Spatial Resource Channels (for Fresh / From-Scratch or Extended `spatial_stem`):**
   - Alongside `g` conditioning, reserve `2` spatial channels (`grid_base[:, 24:26]` in `v3.1`, or via a separate zero-init `nn.Conv2d(4, c.channels, 1)` added post-`spatial_stem` so `spatial_stem` shapes don't even break!):
     - Channel `24`: `res_frac * res_known` painted on `_tower_tiles` for Duchess lanes (`0` elsewhere)
     - Channel `25`: `sup_prog * sup_known` painted on King tower tiles for Chef (`0` elsewhere)
   - Injecting `spatial_tower_proj(tower_spatial_4ch)` via a **zero-init 1×1 conv added right after `self.spatial_stem`** keeps `spatial_stem` (`104 → 96`) 100% shape-compatible with `v15_u293_ema`!
4. **CTDE Privileged Critic `V_full` (`models/critic.py`):**
   - Extend `priv_scalars` (`PRIV_SCALAR_DIM`: `81 → 87`) — or add a zero-init `priv_tower_proj` inside `DualCriticHead` — carrying **exact simulator ground truth** for opponent Duchess left/right charges (`[0..1]`), depleted flags, and Chef cook progress (`[0..1]`, `sup_is_exact=1`).
   - Even when the Actor runs under **Tier-1 dead-reckoning** or **observability dropout**, `V_full` gets zero-noise tower resource state for cleaner GAE credit assignment!
5. **ONNX Export Compatibility (`_OnnxExportWrapper`):**
   - Add the `4` fixed `tower_*` tensors cleanly to `_OnnxExportWrapper.forward(...)` — zero dynamic dicts or variable vocab lookups, keeping static ONNX export intact across CRForge, Null's Royale, and mobile inference.

### 4.3 Exact Horizontal Mirror Equivariance (`features/mirror.py`)

`RoyaleEngine` enforces exact `Z_2` left-right reflection in [`features/mirror.py`](../features/mirror.py). All new tower-troop inputs obey strict mirror rules:

| Tensor | Mirror Transformation (`mirror_encoder_batch_np` / `mirror_dict_torch`) | Rationale |
| :--- | :--- | :--- |
| `tower_archetype_ids` (`B, 2`) | **Unchanged** | Support card applies symmetrically to both lanes of a side |
| `tower_spec_stats` (`B, 2, 11`) | **Unchanged** | Per-side stats are lane-invariant |
| `tower_princess_dyn` (`B, 4, 12`) | **Swap `[0] ↔ [1]` (`own_L ↔ own_R`) and `[2] ↔ [3]` (`enemy_L ↔ enemy_R`)** | Left/right Princess HP, attack/load timers, & Duchess dagger counts swap lanes identically to `g[12:13]` and `g[15:16]`! |
| `tower_king_dyn` (`B, 2, 9`) | **Unchanged** | King HP, awake state, and Chef cook bar are centered/side-wide |
| Spatial tower channels (if used) | `flip(-1)` automatically flips `_tower_tiles` `L ↔ R` | Consistent with existing `grid_base[:, 18:20]` |
| Privileged `priv_tower` L/R Duchess | **Swap `enemy_L ↔ enemy_R`** | Matches mirrored critic observation |

Inside `DilatedResNetGRU`, pooling `(own_L, own_R)` and `(enemy_L, enemy_R)` symmetrically before feeding `g`, while painting lane-specific `res_frac` onto the left/right tower tiles (or encoding `(own_L + own_R)/2, max, |L - R|` + spatial channels for lane asymmetry), guarantees that:
- `|V_obs(x) - V_obs(mirror(x))| < 1e-5`, and
- Wait vs. left-lane vs. right-lane Hog placement responds to **which specific lane's Dagger Duchess is depleted (`L` vs `R`)**!

*(Crucial insight: because `g` itself is shared across the whole arena, pooling `(enemy_L, enemy_R)` into `g` would lose which lane (`L` vs `R`) has `0` daggers unless lane-specific `res_frac` is painted onto the `_tower_tiles` spatial overlay! Painting `res_frac` and `res_depleted` onto `_tower_tiles` `(row_slice, col_slice)` preserves exact spatial `Z_2` equivariance AND lets the spatial `tile_conv` head aim Hog Rider directly into the depleted Duchess lane!)*

### 4.4 Curriculum & Cross-Simulator Transfer Readiness

1. **Non-Princess Training Mix:** Once `v3.1` is wired in `v17`+, enable a `15–25%` opponent (and optionally self-play mirror) tower-troop sampling distribution across `SUPPORTED_TOWER_TROOPS` in `sim/crforge_env.py` / `META_OPPONENT_DECKS` (pairing `Cannoneer`, `DaggerDuchess`, and `ChefTower` with archetypes that actually run them in pro play, e.g., `pekka_bridge_spam`/`lavaloon`/`giant_double_prince` with `ChefTower` or `DaggerDuchess`).
2. **Observability Dropout for Null's Royale Transition:** During training (`exact_gauge_dropout_p = 0.25`, `gauge_mask_dropout_p = 0.10`), randomly degrade `res_is_exact / sup_is_exact` or mask `known = 0` so the policy relies on exact HUD counters when available without collapsing if a future Null's Royale or visual bridge hides a tower bar.
3. **`ENCODER_VERSION` Bump & Checkpoints:** Bump `ENCODER_VERSION` from `"v3.0" → "v3.1"`, reject mismatched BC chunk caches cleanly (`training/ppo_learner.py:1378`), and implement a `--allow-v30-warmstart` loader that transfers all `v3.0` tensors verbatim and zero-initializes the new `v3.1` residual projections.

---

## 5. Recommended Rollout Sequence

1. **Keep `v16` on `v3.0` (`17.456.261206` tables):** `v16` already isolates the P0 RL fixes (`adv_diag` stage centering, online Winning-`Everlight` `SIL`, anchor release) on `v15_u293_ema` without changing tensor schemas. Do **not** conflate observation-space expansion with fixing `v15`'s PG normalization bug.
2. **Implement `TowerTroopObs` + Tier-1 `TowerResourceTracker` + `v3.1` (`ENCODER_VERSION = "v3.1"`):**
   - Implement canonical `TowerTroopSpec` / registry loader + `TowerResourceTracker` in `sim/fog_of_war.py`, tested on `crforge` `983fe22` across all 4 tower troops (`King_PrincessTowers`, `King_CannonTowers`, `King_KnifeTowers`, `King_ChefTowers`).
   - Add `tower_*` tensors + zero-init residual `TowerContextEncoder` + spatial tower resource overlay + `mirror.py` swaps + unit tests (`mir_tv == 0` under zero-init, exact `L↔R` swap parity on asymmetric Duchess ammo, ONNX export).
3. **Optional Tier-2 `crforge` PR/Patch & Null's Royale Adapter:**
   - Optionally expose exact `ChefCooking` bar and `BurstAttack` ammo in `crforge`'s `HEADER_INTS = 224` reserved slots (`216..223`), validating Tier-1 dead-reckoning accuracy against Tier-2 exact ground truth.
   - Implement `NullsRoyaleAdapter` mapping Null's battle state directly into `TowerTroopObs`, validating zero-shot policy execution across both simulators.
