# RoyaleEngine Phase 0 Report: Environment Verification, Fork Benchmarking & External Adapters

**Date:** 2026-12-02  
**Target Data Version:** `17.456.261206` (built from game asset CDN via `crforge`)  
**Host Verified:** Apple Silicon M1 Air (`arm64`, 8 cores, 8 GB RAM, macOS, Python 3.12.3, Adoptium OpenJDK 21.0.13.1+2)

---

## 1. Upstream Sources, Pinned Commits & Licensing Boundary

| Repository | Branch | Commit SHA | License | Role in RoyaleEngine |
| :--- | :--- | :--- | :--- | :--- |
| `voonhous/crforge` | `main` | `7e0a30f0f3aa59572a0169debaf66ef7b4e4d395` | `Apache-2.0` | Single authoritative tick-exact Clash Royale battle simulator, table builder, `VectorBattle`, `fork_from`, `lookahead`, `start_from_replay` |
| `Jaasssoooonnnnn/FirstLight_CR` | `yes-delay` | `d29716d57ee32a9d39ff92bf513aea1b0f3f1d23` | `Apache-2.0` (excl. third-party APK/resources) | Supplies `Everlight` (`v15-general-il100-kl5e-2-v80.pt`, 21 runtime card features, 20-tick play delay) via clean-room subprocess adapter |
| `Jaasssoooonnnnn/FirstLight_CR` | `main` | `4c82496ad5af49a3c7ea2392f26ff7bac33d9707` | `Apache-2.0` (excl. third-party APK/resources) | Earlier 0-delay (16 runtime features) General, IL, Active IL, and Hog 2.6 specialist checkpoints (`15.535.13`) |
| `Jaasssoooonnnnn/FL-Royale` | `main` | `cf16ef1759f465d74f1797c5e92fe3d939bbb4fc` | `Apache-2.0` (excl. binaries/resources) | Android packaging wrapper around `FirstLight_CR` ONNX exports |
| `Jaasssoooonnnnn/FirstLight-Zero` | `main` | `4fc9ebec1106ef8070c170dadd93b77f908b1184` | `Apache-2.0` | Self-play PPO architecture & potential-based shaping reference |
| `itzik123/ClashRoyaleAi` | `main` | `ec28641b59e08967dca6b9b8c86d10f2f391182e` | `MIT` | Algorithmic reference for clean-room `SearchTeacher`, PFSP league, and Expert Iteration (`ExIt`) |

**Clean-Room Isolation:** All `FirstLight_CR` tables and `serve_policy.py` execution sit strictly behind `teachers/fl_royale_adapter.py` using stdlib JSON parsing and a subprocess stdin/stdout boundary. No `FirstLight_CR` Python modules or weights are imported by `sim/` or core training modules.

---

## 2. `crforge` Build, JDK Setup & Hog 2.6 EQ Parity Verification

- **Build & Tables:** `./gradlew :env:installDist :tables:dataVersionTables -Pcrforge.assetSource=cdn` succeeded cleanly on `17.456.261206` (`~/.crforge/tables/17.456.261206` and `third_party/crforge/env/build/install/env`).
- **Python 3.12 + JDK 21 Note:** Default macOS `python3` (3.15.2) and OpenJDK 22 (missing JPype DLL target path) fail out of the box. RoyaleEngine uses `.venv` on Python 3.12.3, and `sim/jvm_utils.py` automatically discovers Gradle's Adoptium JDK 21 (`~/.gradle/jdks/`) before starting JPype.
- **Upstream `crforge` Python Test Suite:** `283 passed, 1 skipped` in 19.01s.
- **RoyaleEngine Phase 0 Parity Suite (`tests/test_phase0_crforge_parity.py`):** **10/10 PASSED**:
  1. **25 Meta Opponent Decks + Mirror + All 4 Tower Troops:** Hog 2.6 EQ (`HogRider`, `Firecracker` [Evo], `Cannon` [Evo], `Skeletons`, `ElectroSpirit`, `Earthquake`, `BarbLog`, `MightyMiner`) ran fault-free with `0` `NOT_MODELLED` refusals across mirror + all 25 meta decks (`sim/deck_pool.py`) and all 4 `BUILT_TOWER_SELECTIONS` (`King_PrincessTowers`, `King_CannonTowers`, `King_KnifeTowers`, `King_ChefTowers`).
  2. **Mighty Miner (Post-Sept 29, 2025 Champion Rules):** Verified standard **4-card cycle** (the old 3-card Champion cycle was removed on Sept 29, 2025), simultaneous multi-Champion deployment (`len(MightyMiner) == 2` alive on the arena), `ability_unit` retargeting strictly to the **most recently deployed** copy (`id2`), `MightyMinerBomb` spawn, and lane-switch tunneling of only `id2` (`x < 9000` -> `x > 9000`) while the older `id1` remains unaffected on the left lane.
  3. **Dual Champion / Champion+Hero Decks (`ABILITY_SLOTS = 2`):** Verified `0`-fault support for up to 2 Champions/Heroes per deck (`MightyMiner` + `ArcherQueen` and `MightyMiner` + Hero `Knight` via `SLOT_HERO`), simultaneous availability of both `s.ability(0)` and `s.ability(1)`, and dual-slot translation in `CrforgeToFirstLightAdapter` (mapping Hero unit rows such as `KnightHero` back to base card IDs).
  4. **Evo Firecracker:** Verified 2-cycle evolution readiness (`hand_form == form_evolved`), `Firecracker_EV1` deploy, and `FirecrackerFireworksBig_EV1` / `FirecrackerFireworksSmall_EV1` + `FirecrackerFireworks_EV1` lingering spark area/buff generation.
  5. **Evo Cannon:** Verified 2-cycle evolution readiness (`hand_form == form_evolved`), `Cannon_EV1` deploy, and `Cannon_EV1_barrage_*` spawn barrage projectiles/areas.
  6. **Earthquake:** Verified `Earthquake` area entity, Princess Tower + building damage, and `Earthquake` slow buff application.
  7. **Barbarian Barrel (`BarbLog`):** Verified `BarbLogProjectile` / `BarbLogProjectileRolling` roll and trailing `Barbarian` unit spawn.
  8. **Electro Spirit:** Verified `ElectroSpiritProjectile` chain and `ZapFreeze` stun buff across grouped Skeletons.
  9. **Hog Rider & Skeletons:** Verified 3 `Skeleton` units spawned and `HogRider` river jump / enemy Princess Tower damage.
  10. **Fog-of-War & 180-deg Symmetry:** Verified `crforge`'s `V4Adapter` passes `require_fair`, matches raw `observations` bit-for-bit, and enforces exact `x0 + x1 == 18000`, `y0 + y1 == 32000`, `side0 + side1 == 1` across seat frames.

---

## 3. M1 Air Throughput, Cloning (`fork_from`), & Lookahead Benchmarks

Measured by `scripts/bench_phase0.py` (`docs/phase0_bench_m1.json`) using Hog 2.6 EQ vs. cycling meta decks (5 ticks/decision, 20 Hz game clock):

### 3.1 Vectorized Throughput

| Envs | Threads | Fields Export | Decisions / s | Ticks / s | Real-Time Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | `1` | `False` | `1,401.8` | `7,009.1` | `350.5×` |
| `16` | `1` | `False` | `2,802.7` | `14,013.5` | `700.7×` |
| `32` | `2` | `False` | `7,610.7` | `38,053.4` | `1,902.7×` |
| `64` | `4` | `False` | `12,838.7` | `64,193.3` | `3,209.7×` |
| `128` | `4` | `False` | `18,106.7` | `90,533.7` | `4,526.7×` |
| `128` | `8` | `False` | `23,276.8` | `116,384.2` | `5,819.2×` |
| `64` | `4` | `True` | `15,874.8` | `79,374.1` | `3,968.7×` |

> **Verdict:** Even at 4 threads (matching Kaggle's 4-vCPU allocation), `crforge` hits **90.5k ticks/s** (well above the **50k ticks/s** exit gate), and field export adds minimal overhead (`79.4k ticks/s` at 64 envs / 4 threads).

### 3.2 Native State Cloning (`VectorBattle.fork_from` via `SnapshotManager`)

`crforge` already provides `DeepCopy`-backed `fork_from`, `lookahead`, and `start_from_replay`, wrapped in `sim/crforge_snapshot.py` and verified in `tests/test_crforge_snapshot.py` (3/3 passed). Measured mid-game with 17 active entities:

| Mode | Batch Size (`k`) | Mean ($\mu$s/fork) | p50 ($\mu$s/fork) | p95 ($\mu$s/fork) | p99 ($\mu$s/fork) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `exact_seat_-1` | `1` | `337.85` | `322.46` | `444.62` | `555.83` |
| `exact_seat_-1` | `8` | `136.46` | `111.97` | `167.77` | `826.01` |
| `exact_seat_-1` | `16` | `170.16` | `157.76` | `245.86` | `615.20` |
| `exact_seat_-1` | `32` | `165.44` | `94.77` | `247.18` | `2,333.28` |
| `fair_seat_0` | `1` | `321.06` | `309.08` | `381.00` | `633.21` |
| `fair_seat_0` | `8` | `103.41` | `84.02` | `164.16` | `346.44` |
| `fair_seat_0` | `16` | `101.46` | `78.09` | `175.04` | `230.21` |
| `fair_seat_0` | `32` | `113.99` | `123.90` | `150.32` | `263.24` |

### 3.3 Batched Lookahead (`VectorBattle.lookahead`, `k=8` candidates, 4 threads)

| Horizon | Mean per candidate ($\mu$s) | Mean batch call (ms) | p95 batch call (ms) |
| :--- | :--- | :--- | :--- |
| `5 steps` (`25 ticks`, 1.25 s) | `630.52` | `5.04` | `6.14` |
| `20 steps` (`100 ticks`, 5.0 s) | `1,394.99` | `11.16` | `15.46` |

> **Verdict:** Batched `fork_from` clears the `<200 us/fork` target (**101–136 us/fork** for `k=8..16`), and 8-candidate 5-second `lookahead` executes in **11.16 ms** on M1 Air — fast enough for Phase 1/2 `SearchTeacher`, Phase 3 `ExIt`, and Stage 2 replay critique without custom Java `DeepCopy` code generation.

---

## 4. `FirstLight_CR` / `FL-Royale` Adapter Audit & Live Smoke Test

### Key Architectural Finding: `main` vs. `yes-delay`
- `FL-Royale` packages checkpoints from `FirstLight_CR`.
- The earlier `FirstLight_CR` `main` checkpoints (`General`, `IL`, `Active IL`, `hog26-specialist1/2.pt`) expect **16 card runtime features and 0-tick command delay** (`data 15.535.13`).
- The newer `FirstLight_CR` **`yes-delay`** branch checkpoint **`Everlight`** (`v15-general-il100-kl5e-2-v80.pt`) expects **21 card runtime features** (adding in-flight pending card/ability timing) and **20-tick (1-second) play delay**, matching `crforge`'s native `PLAY_DELAY_TICKS = 20`.

### Adapter & Live Match Smoke Test (`teachers/fl_royale_adapter.py`)
- **Card Coverage:** **92/92** cards used across Hog 2.6 EQ and all 25 meta opponent decks match `FirstLight_CR`'s `card_support.json` by exact string name.
- **Adapter Contract:** `CrforgeToFirstLightAdapter` translates `crforge` FAIR seat observations, legality masks, pending plays, evolutions, and Champion abilities into `EpisodeConfigV1` / `ObservationV1` JSON dicts (`private_state_visible=False` enforced for opponent) and decodes `ActionV1` responses back to legal `crforge` action integers.
- **Live CPU Match vs. `ScriptedBot` (`tests/test_fl_royale_adapter.py`):**
  - Ran `Everlight` (`v15-general-il100-kl5e-2-v80.pt`) live via `serve_policy.py` inside `crforge` for **200 decision steps** (50 s match time) against `ScriptedBot`:
    - `non_wait_actions = 8`
    - `snapped_actions = 0`
    - `rejected_actions = 0`
    - `unmapped_entities = []`
    - `mean_infer_ms = 95.22 ms/step` (single CPU thread on M1 Air)
- **Known Sim-to-Sim Caveats for Phase 2:**
  1. `FirstLight_CR` `15.535.13` lacks a few `17.456.261206` visual/variant rows (e.g., `Cannon_EV1_barrage_visualizer_*`), which `CrforgeToFirstLightAdapter` safely skips while logging `unmapped_entity_names`.
  2. When sparring against the earlier 0-delay `main` `hog26-specialist1/2.pt` checkpoints in Phase 2–3, use `FirstLight_CR`'s `migrate_checkpoint_card_runtime.py` wrapper or a dedicated 16-feature subprocess runner, noting those specialists were trained without the 20-tick delay.

---

## 5. Cloud Plumbing & Next Steps for Kaggle / OCI ARM

### Verified Locally
- `infra/checkpoint_sync.py` implements atomic tar.gz packaging, SHA-256 `manifest.json` verification, automatic fallback to the previous valid checkpoint upon corruption, retention pruning (`latest` + top-K + milestone steps), wall-clock `should_sync(20.0)` gating, and `local` / `hf` / `r2` backends (`tests/test_checkpoint_sync.py`: 5/5 passed; CLI `smoke-test --backend local` passed).
- Bootstrap scripts created: [kaggle_bootstrap.sh](file:///Users/issaccheung/Code/royaleengine/scripts/kaggle_bootstrap.sh) and [oci_bootstrap.sh](file:///Users/issaccheung/Code/royaleengine/scripts/oci_bootstrap.sh).

### Immediate Next Manual Steps (Cloud Verification & Phase 1 Readiness)
1. **Kaggle 4-vCPU / GPU Check:** Push this repo to a private GitHub repository, open a Kaggle Notebook with GPU T4 + Internet ON, and run:
   ```bash
   export REPO_URL="https://github.com/<you>/royaleengine.git"
   export HF_TOKEN="<your_hf_token>"        # optional, for HF Hub smoke test
   export HF_REPO_ID="<you>/royaleengine-ckpts"
   bash scripts/kaggle_bootstrap.sh
   ```
   Confirm `docs/phase0_bench_kaggle.json` achieves `>= 50k ticks/s` and `checkpoint_sync smoke-test` passes against your private HF Hub / R2 store.
2. **Oracle Always Free ARM VM:** Provision a 4-OCPU / 24 GB RAM Ubuntu Ampere A1 instance in your home region (reserve early if capacity is tight) and run:
   ```bash
   export REPO_URL="https://github.com/<you>/royaleengine.git"
   bash scripts/oci_bootstrap.sh
   ```
3. **Begin Phase 1:** Implement `sim/crforge_env.py`, `sim/fog_of_war.py`, `sim/action_space.py` (exposing both `CHAMP_ABILITY_0` and `CHAMP_ABILITY_1` to match `crforge`'s `ability_slots = 2`), `features/card_stats.py`, `features/encoder.py`, `eval/micro_tests.py` (covering post-Sept 29, 2025 multi-Champion deployment and ability-retargeting drills instead of the removed 3-card cycle), `teachers/search_teacher.py`, and Backbone A (`DilatedResNetGRU`) + `ppo_learner.py`.
