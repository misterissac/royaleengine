# RoyaleEngine Post-`v24` Macroscopic Project & Cross-Bot Audit Report (v2.1 Verified)

**Audit Date:** 2026-12-27 *(Verified v2.1 Audit Against `c6d9084`)*  
**Repository Baseline:** `main` @ `c6d9084` (`v25` + `TPU v3.1` P0/P1 fixes applied after audited `v24` commit `f7ecaae`)  
**Scope:** End-to-end audit of RoyaleEngine (`Phase 0` through `v24` + `v25` prep), schedule & architecture drift against [`implementation_plan.md`](implementation_plan.md) v2.1, and cross-bot technical synthesis against **`Jaasssoooonnnnn/FirstLight-Zero`** (`4fc9ebe`), **`Jaasssoooonnnnn/FirstLight_CR`** (`4c82496` / `d29716d`), **`vegetableleaf/ClashAI`** (`96ad4be`, clean-room algorithmic concepts only), and **`fabiospalla9-tech/RoyaleFish`** (`706c5c9`).

> [!IMPORTANT]
> **Executive Diagnosis:** RoyaleEngine's simulator engineering (`crforge`, `0` faults across `>120,000` RL episodes), Fog-of-War (`require_fair`) contract, and recent tactical patch discipline (`v24`: `50.0%` vs `Everlight v15` Meta & `50.0%` Hog Mirror under `mir`, `0/0` clean `@10` stalls, `24–25/29` micro-tests) are production-grade. However, **spending 11 consecutive `2× T4` iterations (`v14 → v24`, `~115+` GPU-hours, `~31.9M` Phase 2A/2B env steps) grinding `2.51M`-param `v3.0` on-policy PPO with winner-take-all tile overwrites, `0.40`-throttled spatial gradients, `4×` rollout forward overhead, no entity attention, no counterfactual branching credit, and 0-ply inference** has yielded diminishing returns (`41.7% → 50.0%` `Everlight` ceiling).
>
> **Zero-Pro-Replay Constraint:** Public human pro replay datasets (`VanguardX101/IL_Replay`, `A1A2CV3/IL_Replay_1115`) are **not readily available** and are treated strictly as an optional future accelerator—never a prerequisite. Reaching **super-human play that dominates #1 top-ladder human pros** without external pro replays requires executing the **100% `crforge`-native, self-sufficient 5-pillar v2.1 architecture** in [`implementation_plan.md`](implementation_plan.md): (1) `EntitySpatialZ2Net` (`ObsEncoder v3.2` + 2-layer pre-scatter Entity Self-Attention + bilinear FP32 scatter + fair kinematic projectile rays + 1×-FLOP Regular-Representation $\mathbb{Z}_2$ convs + lane-aware equivariant GRU), (2) `crforge`-native `Everlight v15` distillation + self-generated `8×` Ghost Review + self-mined contrastive `Earthquake` finishes + `FirstLight-Zero` self-play, (3) Co-Evolving Dual-League (`A` vs. Clean-Room `B` + fresh PSRO Exploiters) + sparse CRN `cf_credit`, (4) zero-tether `250 ms` graduation + offline `TPU v5e-8` `6–10s` neural `ExIt` + anti-exploit quantal/regret mixing, and (5) selective 3-forward 2-ply / PUCT decision-time search.

---

## 1. Executive Verdict & Macroscopic Scorecard (`Phase 0 → v24` + `v25`)

### 1.1 What RoyaleEngine Has Already Proven (Verified Strengths)

1. **Bulletproof, Delay-Parity Simulator Core (`voonhous/crforge` `17.456.261206/261210`):**
   - Zero simulator faults or episode truncations across all audited `v14–v24` runs (`~31.9M+` env steps; `61,992` episodes across `v16–v24` alone plus `>15,000` across `v14–v15`), verified locally at `90.5k–116.4k ticks/s` and `101–136 µs` `DeepCopy` forks ([`sim/crforge_snapshot.py`](../sim/crforge_snapshot.py)).
   - Enforces Clash Royale's native **20-tick (1.0 s) command deploy delay** from step 1 — completely avoiding the Nov 24 bug in `RoyaleFish` (`training/rl_env.py` resetting delay after `reset()`, which inflated `68.2%` 1-tick WR down to `36.2%` under real delay).
2. **Strict Asymmetric CTDE & Fair Fog-of-War (`features/encoder.py`, `sim/fog_of_war.py`):**
   - Clean separation of Actor-only `EncoderBatch` inputs (`V_obs`, `P_win`) from training-only privileged critic inputs (`V_full`), exact 4-card post–Sept 29, 2025 cycle tracking (`SelfCycleTracker`, `OpponentBeliefTracker`), and calibrated BCE `P_win` head.
3. **Diagnostic Rigor & Eliminated Pathologies (`v1–v25`):**
   - Solved greedy `@10` elixir paralysis (`0/0` clean `@10` stalls in `v24`, `unc=0.0000`), `AB0` duplicate triggers (`0.0%`), positive `policy_loss` advantage-centering bugs (`0/240` positive in `v24`), `self_snapshot` OOD deck leaks, `is_eq_lut` 1-based padding (`c6d9084` via `build_is_eq_lut`), and `v24_u250_ema (mir)` broke the `50%` barrier against `Everlight v15` (`12-12-0` Meta, `12-12-0 +0.292 cd` Mirror) while beating `v20–v23` `62.5%–70.8%` H2H.

### 1.2 Longitudinal `v14 → v24` (+ `v25`) Progression Audit

| Ver | Commit | Steps (`M`) / Wall | `sps` | Gauntlet Elo (`det` / `mir`) | `EL v15` Meta (`det` / `mir` / `train`) | `EL v15` Mirror (`det` / `mir`) | Drills | Dominant Breakthrough & Bottleneck |
|---|---|---|---|---|---|---|---|---|
| **`v14`** | `daf69ea` | `2.82M` / `6.92h` | `113.3` | `1490.8 det` | `33.3% det` *(u275)* | `—` | `24/28` | `2.51M` Ph2A promotion; crashed at `u300` (`os.fork` + `model_subcell_offset`). |
| **`v14b`** | `30e7a53` | `2.83M` / `~9.5h` | `~83` | `1568.2 raw` / `1465.4 sto` | `20.8% det` / `16.7% mir` | `29.2% det` | `22/28` | Pre-JVM `Everlight` fixed; `self_snapshot` OOD decks & negative slot logit drift (`-13.5`). |
| **`v15`** | `b931ab6` | `2.77M` / `9.51h` | `80.9` | `1650.3 det` / `1580.9 mir` | `12.5% det` / `8.3% mir` (`0.179`) | `37.5% det` | `22/28` | Isolated `self_snapshot`; global adv norm centered on `90%` WAIT spiked `pg_loss` `20×`. |
| **`v16`** | `4e02636` | `2.54M` / `9.51h` | `74.2` | `1535.7 det` / `1557.5 mir` | `20.8% det` (`29.2% u225`) | `12.5%` (`41.7% u100`) | `21/28` | Fixed adv centering; noisy unfiltered `SIL` + `0`-spell `d1` `bc_aux` starved spells. |
| **`v17`** | `ba499b0` | `2.58M` / `9.52h` | `75.3` | `1606.6 det` / `1580.9 mir` | `37.5% det` (`45.8% raw`) (`0.184`) | `41.7% det` | `24/28` | AWR-SIL + `bc_aux` soup lifted `raw` to `45.8%`, `win_ok=False` centering spiked `pg_type`. |
| **`v18`** | `4f23870` | `3.32M` / `13.11h` | `70.3` | `1606.6 det` / `1666.7 mir` | `41.7% det` / `33.3% mir` (`0.200`) | `33.3%` (`41.7% u300`) | `22/24/22` | `0/350` positive `pg_loss`; `85–97%` `@10` freeze blocked all `best_*` saves. |
| **`v19`** | `21bb7f6` | `2.65M` / `11.54h` | `63.9` | `1606.6 det` / `1634.9 mir` | `25.0% det` / `33.3% sto` (`0.176`) | **`62.5% u50` / `50.0%`** | `24/28` | Cured `@10` freeze (`0/0`); `sto>det>mir` inversion; `EL SIL` `EQ` only `3.5%`. |
| **`v20`** | `19861c0` | `2.65M` / `11.50h` | `63.9` | `1580.9 det` / **`1872.4 mir`** | `16.7%` (`33.3% u200`) (`0.221`) | `20.8%` (`33.3% u100`) | `22/28` | Factored mirror avg unlocked `1872.4` Elo; `d1` `el_relabel` doubled `AB0` & hurt `EQ`. |
| **`v21`** | `9c72a5a` | `2.84M` / `11.52h` | `68.6` | `1606.6 det` / `1662.6 mir` | `20.8% det` / `33.3% mir` (`0.181`) | `45.8% det` | `22/22/23` | Added `SelfCycleTracker` & `v3.1` TPU code; unpinned `w10` refresh froze `@10` back on. |
| **`v22`** | `dccd208` | `2.06M` / `9.01h` | `63.5` | `1606.6 det` / `1634.9 mir` | `37.5% det` (`hp_off`) (`0.183`) | **`50.0% det`** (`hp_off`) | `21/20/21` | `30/40/30` meta PFSP & `T0.5`; `18` `1e7` `AB0` `bc_aux` spikes & `4.0` `ada_mult` lock. |
| **`v23`** | `8476745` | `2.48M` / `11.54h` | `59.7` | `1746.7 det` / `1580.9 mir` | `41.7% det` (`hp_off` / `25% hp_on`) | `33.3% det` (`50% u200`) | `22/29` | `0` spikes (`bad_mask=0`); `hand_pending` wakeup tripled chaining (`27%`) & `EQ=0`. |
| **`v24`** | `f7ecaae` | `2.39M` / `11.30h` | `58.6` | `1557.5 det` / `1580.9 mir` | `29.2% det` / **`50.0% mir`** (`0.168`) | `37.5% det` / **`50.0% mir`** | **`24/29`** (`25 mir`) | Disabled `hp_wake`; `mir` hit **`50%` Meta & Mirror**; `-20.8 pp` mirror gap & `0/182` high Cannons. |
| **`v25`** *(head)* | `c6d9084` | *committed* | — | *pending* | *pending* | *pending* | *pending* | Fixed `is_eq_lut` 1-based pad (`build_is_eq_lut`), `drill_tile_w=0.50`, paired drill mirror, ZPD PFSP, `48g` eval. |

### 1.3 Schedule & Implementation Drift vs. Master Plan

Auditing the actual repository (`c6d9084`) against [`implementation_plan.md`](implementation_plan.md) highlights major divergence between the super-human roadmap and live code:

- **Completed Core (`~55%` of Bot Stack):** `sim/` (`crforge_env.py`, `crforge_snapshot.py`, `fog_of_war.py`, `deck_pool.py`), `features/` (`card_stats.py`, `encoder.py` v3.0/v3.1, `tower_troop.py`, `mirror.py`), `models/` (`dilated_resnet_gru.py`, `action_heads.py`, `critic.py`), `training/` (`ppo_learner.py`, `bc_warmstart.py`, `reward.py`, `tpu_exit_trainer.py`, `tpu_xla_worker.py`), `eval/` (`gauntlet.py`, `micro_tests.py`, `replay_export.py`), `infra/` (`checkpoint_sync.py`, `oci_eval_daemon.py`).
- **0% Implemented (All Super-Human Multipliers & Product Modules):**
  - `search/` contains only `__init__.py` (`rollout_search.py` does not exist — **0% search at inference**).
  - `training/league.py`, `training/cf_credit.py`, `training/ghost_review.py`, and `eval/rl_gate.py` do not exist (and TPU runs either crashed on missing deps [`v20`], crashed on `autoreset=False` [`v23`], or stalled in Kaggle `QUEUED` [`v24`]).
  - `models/entity_spatial_z2.py` (or pre-scatter entity attention) does not exist.
  - `critique/` contains only `__init__.py` (`analyzer.py`, `coach.py` unstarted); `web/` does not exist.
- **Compute Pool Misallocation:** `Colab Pro (100 CU/mo)` sat completely unused (`0%`), Kaggle `TPU v5e-8` stayed stuck trying to run interactive JVM rollouts + per-round XLA recompiles, and `100%` of `v14–v24` training burned `2× T4` hours on `2.51M` `v3.0` on-policy PPO.

---

## 2. Seven Verified Structural Root-Cause Blockers Preventing Super-Human Play

Every blocker below is verified directly against the current repository (`c6d9084`), `voonhous/crforge` Java/Python sources, and [`kaggle_v24_audit_report.md`](kaggle_v24_audit_report.md).

### Blocker B1 (P0): Winner-Take-All Tile Overwrite, Missing `Schema v4` Combat Fields, & Fair Projectile Kinematics
- **Code Evidence:** [`features/encoder.py:622-756`](../features/encoder.py#L622-L756), [`Schema.java:561-576`](../third_party/crforge/env/src/main/java/org/crforge/env/Schema.java#L561-L576), [`LadderEnv.java:2706-2713`](../third_party/crforge/env/src/main/java/org/crforge/env/LadderEnv.java#L2706-L2713).
- **Exact Defect:**
  1. **Winner-take-all overwrite & integer quantization:** `cols = xs // 1000`, `t_rows = ys // 1000` loses sub-tile kiting, and `if prio > enemy_prio[b, r_idx, c_idx]: grid_enemy_ids[...] = emb_id` erases all stacked units except the highest-priority one. In stacked beatdown pushes (`GoblinGiant + Sparky`, `LavaHound + Balloon + Pups`, `EGolem + BattleHealer + EDrag`, `3M`), critical units vanish from ID grids. **It is not accidental that `v24`'s weakest matchups were `goblin_giant_sparky (0.0000)`, `mk_ram_rider (0.0000)`, `balloon_cycle (0.0696)`, and `3m_pump_bait (0.1035)`.** Even with bilinear FP32 scatter alone, overlapping units linearly blend into the same 2×2 cells—a lightweight **2-layer Entity Self-Attention block (`N<=48` units + 6 towers)** *before* bilinear scatter is needed so stacked units interact cleanly before spatial projection.
  2. **Unused `crforge` `Schema v4` fields:** `crforge` already exposes `E_STATE` (17 states), `E_ATTACK_MS`, `E_LOAD_MS` (essential for **Sparky charge** & attack-swing timing), `E_TARGET_X/Y`, `E_BUFF_0..2` + `E_BUFF_MS`, `E_TIME_LEFT_MS`, `E_RADIUS`, `E_ABILITY_TICKS`, `F_CHARGED`, `F_BUILDING` (buildings are currently lumped with ground troops!), and `H_ENEMY_PLAYS`, yet `features/encoder.py` currently ignores almost all of them.
  3. **Projectile blindness + critical Fair FoW constraint:** Channel `14` currently puts `±1.0` only at `(x, y)`. Critically, `LadderEnv.java:2706-2713` and `Fields.java:771-776` **intentionally set `E_AIM_X = -1, E_AIM_Y = -1` for enemy `PLAY_LAUNCHED` spells** (`GoblinBarrel`, `Fireball`, `Rocket`, `Arrows`, `Snowball`) until impact! Reading `entity.aim_x.true` would violate Fair FoW. Therefore, `ObsEncoder v3.2` must read `E_AIM_X/Y` **only where legal** (own spells, troop projectiles, thrown spells), read `E_TIME_LEFT_MS`/`E_RADIUS` for active areas, and for enemy launched spells (`E_AIM_X == -1`), **fairly extrapolate landing rays/cones from observable `(x, y)`, `(dx, dy)`, enemy King launch origin `(9000, 29000)`, and flight age** (just 2 ticks of `(x, y, dx, dy)` distinguish center vs. deep/corner decoy `GoblinBarrel` cleanly under strict FoW).
  4. **Python entity loop bottleneck:** `for b in range(bsz): for i in range(len(rows)):` (`features/encoder.py:622-756`) runs pure Python per entity, slowing training, eval, and search.

### Blocker B2 (P0): Spatial Head Gradient Starvation, `SearchTeacher(h=1.5s)` Prior Trap, & `0/182` Anti-EQ High Cannons
- **Code Evidence:** [`models/action_heads.py:222-276`](../models/action_heads.py#L222-L276), [`models/dilated_resnet_gru.py:114`](../models/dilated_resnet_gru.py#L114), [`kaggle_v24_audit_report.md`](kaggle_v24_audit_report.md#L151).
- **Exact Defect:**
  1. `spatial_grad_scale=0.40` throttles 60% of spatial gradient into `spatial_map` and `slot_cond`, `tile_hidden=32` narrows spatial decoding, and `bc_aux_tile_weight=0.10` left `bc_aux_drills` `tile_nll` at `5.388` (`v23`: `5.968`) — **`0 / 182` (`0.0%`)** of traced Cannons in `v24` losses were planted at anti-EQ `y >= 12`.
  2. Unlike `FirstLight-Zero`'s scaled dot-product pointer (`einsum('nk,nkhw->nhw') / sqrt(K)`), `FactorizedActionHead` uses a 3-layer `tile_conv` + rank-4 prior without direct query-key matching against enemy spell threats (`enemy_seen` + `H_ENEMY_PLAYS`).
  3. `SearchTeacher(d=0/1)` with `horizon_ticks=25..60` (`1.25–3.0 s`) cannot see an opponent `Earthquake` hitting a low Cannon + tower 3s later, baking `(8,10)/(9,10)` into the policy prior.

### Blocker B3 (P0): 2×-Cost Soft `mirror_kl` Still Suffers `-20.8 pp` Asymmetry & Current `v3.1` `Z_2` Causes GRU Lane Amnesia
- **Code Evidence:** [`training/ppo_learner.py:5395`](../training/ppo_learner.py#L5395), [`models/dilated_resnet_gru.py:533-573`](../models/dilated_resnet_gru.py#L533-L573), [`tests/test_tower_troop_v31_and_z2.py:144`](../tests/test_tower_troop_v31_and_z2.py#L144).
- **Exact Defect:**
  1. `v24` pays for **two full trunk passes** per minibatch (`orig` + `mirror` for `logit_mse` KL), yet `mir_tv_tl` climbed `37%` (`0.1325 → 0.1811`), leaving `v24_u250_ema (det)` (`29.2%` Meta) **`-20.8 pp`** behind `mir` (`50.0%`) and degrading `raw` rollouts (`20.8%`).
  2. Current `DilatedResNetGRU.z2_equivariant=True` ([`dilated_resnet_gru.py:533-573`](../models/dilated_resnet_gru.py#L533-L573)) doubles the batch (`torch.cat([batch, mir], dim=0)` = 2× FLOPs/VRAM) **AND induces GRU lane amnesia**: averaging `g` and `sym_macro = [mean(L,R), |L-R|]` enforces `nhx_orig == nhx_mir` (`test_tower_troop_v31_and_z2.py:144`), making it **mathematically impossible for the GRU hidden state to remember whether an event occurred in the left vs. right lane!**
  3. **Why naive even/odd channels also fail:** Splitting channels into symmetric/antisymmetric (`-x`) breaks equivariance through `SiLU` ($\text{SiLU}(-u) \neq -\text{SiLU}(u)$), `GroupNorm` bias, `amax`, and `GRU`. **The exact 1×-FLOP solution is the Regular Representation of $\mathbb{Z}_2$**: pair channels $(x^+, x^-)$ that reflection **swaps and flips** ($R(x^+, x^-) = (\text{flip}(x^-), \text{flip}(x^+))$), computed via a single standard `F.conv2d` over block kernel $W_{\text{reg}} = [[W_a, W_b], [\text{flip}(W_b), \text{flip}(W_a)]]$ (`1×` FLOPs, `50%` fewer conv params, exact commutation with `SiLU`/`GroupNorm`/`amax`), paired with a **lane-aware $\mathbb{Z}_2$-equivariant GRU `(h+, h-)`** whose halves swap on reflection—preserving left/right lane memory while enforcing `mir_tv == 0.0000`!

### Blocker B4 (P0): `4×` Rollout Forward Overhead, Tiny PPO Batch Size, & Off-Policy Collapse (`50.0%` Eval vs `16.8%` Train)
- **Code Evidence:** [`training/ppo_learner.py:4590-4655, 4845, 5063`](../training/ppo_learner.py#L4652), [`configs/phase2b_hog26_2p4m.yaml:185-234`](../configs/phase2b_hog26_2p4m.yaml#L185-L234).
- **Exact Defect:**
  1. Why `v24` throughput plunged from `113.3` (`v14`) to `58.6 sps`: `ppo_learner.py` executes **4 full trunk passes per rollout step** (`model`, `anchor_model`, `frozen_bc_model`, and `model(mirrored)`), plus `Everlight` subprocess IPC, Python `ObsEncoder`, `mirror_kl`, and 3-epoch `bc_aux`. Switching to Regular-Rep $\mathbb{Z}_2$, vectorizing `ObsEncoder`, and eliminating redundant rollout copies restores **2.5–3× T4 throughput (`~150–200 sps`)**.
  2. Rollouts sample `sample_with_parts(dist)` at `T=1.0` across 576 flat tiles (`H_tile=2.61`), dropping `Everlight` Meta WR from `50.0%` (`ema_mir`) to `20.8%` (`ema_sto`) / `16.8%` (`train wr100_everlight`). *(Crucial PPO warning: never sample rollouts at `T_tile=0.45` while computing PPO ratios at `T=1.0`, which corrupts importance ratios and trips `target_kl`; `FirstLight-Zero` trained at **`T=1.0`** in a `~50%`-WR ZPD self-play pool and only swept `T=0.5` at eval.)*
  3. Each PPO update consumes only `48 × 192 = 9,216` raw steps (`~25` episodes, `~3,000` choice frames, `~2.5` `Everlight` wins/update). Compare `FirstLight-Zero` (`1,024` eps/upd, `epochs=2`) and `RoyaleFish` (`256` games × `3` accum = `~60k` moves/upd).

### Blocker B5 (P1): 16-Second Recurrent Amnesia (`seq_len=32`) & Zero Explicit Match-Event Memory
- **Code Evidence:** [`configs/phase2b_hog26_2p4m.yaml:187`](../configs/phase2b_hog26_2p4m.yaml#L187).
- **Exact Defect:** `seq_len=32` at `500 ms` is **16 seconds total** (`12s` active gradient after `burn_in=8`), with stale rollout hidden states. In 3–5 minute matches, the policy forgets multi-minute causal facts (counters used 40s ago, OT spell-cycle races, 60s HP trends). At `250 ms` cadence (`Stage S3B`/`Phase D`), time-invariant discounting (`gamma=0.9990–0.9998`, not `0.998`) is also mandatory.

### Blocker B6 (P0): Over-Reliance on `SearchTeacher(h<=60)` + 30-Knob `bc_aux` Patchwork Under Zero-Pro-Replay Availability
- **Code Evidence:** [`configs/phase2b_hog26_2p4m.yaml:57-146`](../configs/phase2b_hog26_2p4m.yaml#L57-L146).
- **Exact Defect:** `phase2b_hog26_2p4m.yaml` carries **30+ interacting `bc_aux`/`SIL`/`bc_kl` knobs** patching `SearchTeacher`'s macro holes without external pro replays (`VanguardX101/IL_Replay` and `A1A2CV3/IL_Replay_1115` are **not readily available**), while never severing `bc_kl`/`frozen_bc_kl`/`alpha_stage` tethers.
- **Zero-Pro-Replay Self-Sufficient Solution:**
  1. Distill multi-deck macro & 100+ deck competence directly inside `crforge` (`17.456`, zero desync) via **local `Everlight v15` (`yes-delay`, subprocess RPC)** + `SearchTeacher`/search.
  2. Use **Self-Generated `8×` Ghost Review** on `A`'s *own lost matches* (zero pro replays needed!) + **Self-Mined Contrastive Lethal `EQ` Finish Pairs** + **annealed geometric `DoctrinePrior`** (`2 * spell_radius` anti-EQ building zones).
  3. Scale **`FirstLight-Zero` self-play / Co-Evolving Dual-League + PSRO Exploiters + sparse CRN `cf_credit`** and **sever all tethers to `0.0`** — plus once Track A Web Arena launches, feed live human wins into the Ghost-Review flywheel.

### Blocker B7 (P1): Static `Everlight` Overfitting, 0-Ply Inference, Idle TPU Bugs, & Noisy `24g–48g` Gates
- **Code Evidence:** [`training/tpu_exit_trainer.py:385, 570, 768-780`](../training/tpu_exit_trainer.py#L768-L780), [`configs/phase3_tpu_v31_exit.yaml:36, 75`](../configs/phase3_tpu_v31_exit.yaml#L36), [`search/__init__.py`](../search/__init__.py), [`scripts/bench_phase0.py:249-300`](../scripts/bench_phase0.py#L249-L300).
- **Exact Defect:**
  1. **Search latency reality check:** `phase0_bench_m1.json`'s **`11.16 ms`** benchmark measured `VectorBattle.lookahead` with **`WAIT` for both players (0 NN calls)**! Naive `24`-world × `12`-step neural search = `~576` NN passes (`2–4+ s` on OCI ARM CPU). Real-time play requires **vectorized `ObsEncoder` + Selective Event-Triggered 3-Forward 2-Ply Search** (`<50 ms` GPU / `<200 ms` OCI ARM INT8 ONNX), reserving full PUCT for offline `ExIt` / Game Review / GPU tournaments.
  2. **Four verified `tpu_exit_trainer.py` / `phase3_tpu_v31_exit.yaml` bugs:** (a) `la_encoder.reset_trackers()` (`tpu_exit_trainer.py:768`) wipes `SelfCycleTracker`/`TowerResourceTracker` right before scoring leaves, and line `776-779` passes stale pre-rollout `hx` without unrolling the GRU; (b) `relabel_horizon_ticks=40` (`2.0s`) leaves only `1.0s` post-deploy (`120–160` ticks = `6–8s` needed); (c) host-CPU `6.21M × 2` rollout inference idles all 8 TPU chips `>80%` of wall time, and `spatial_grad_scale=0.40` is still hardcoded; (d) `is_eq_lut` is **already fixed in `c6d9084`** (`build_is_eq_lut` at `tpu_exit_trainer.py:385`), so only the stale Dec 25 Kaggle queue job needs cancellation. **Fix:** Dedicate `TPU v5e-8` strictly to **100% offline static-shape BF16 shard training** (zero JVM in XLA loop!).
  3. **0-delay `hog26-specialist2` non-parity & noisy `24g–48g` gates:** `FirstLight_CR` `hog26-specialist1/2` use 0-tick delay + 16 features (`FirstLight_CR/checkpoints/README.md:19-21`)—invalid as a 20-tick parity gate. Replace `24g–48g` gates with `>= 150g` `eval/rl_gate.py` (paired cluster-bootstrap CI + McNemar + opponent `c/g` activity audit).

---

## 3. Cross-Bot Comparative Audit (`FirstLight-Zero`, `FirstLight_CR`, `ClashAI`, `RoyaleFish`)

### 3.1 Side-by-Side Architecture & Methodology Matrix

| Dimension | `FirstLight-Zero` (`4fc9ebe`) | `FirstLight_CR` (`4c82496` / `d29716d`) | `vegetableleaf/ClashAI` *(clean-room concepts only)* (`96ad4be`) | `fabiospalla9-tech/RoyaleFish` (`706c5c9`) | **RoyaleEngine Current (`v24/v25`)** |
|---|---|---|---|---|---|
| **Simulator & Delay** | Native 15.535, 0–200ms (`250ms` cadence) | Native 15.535 (`yes-delay` 20t; `main` 0t) | `RoyaleSim` (public obs, `500ms`, optional delay) | `RoyaleSim` 16.635 (`20-30t`; Nov 24 bug `1t`) | **`crforge` 17.456 (`20t` exact, `0` faults)** |
| **Backbone & Params** | `1.17M` Dilated CNN (`C=64,4L`) + `LSTM(256)` *(1 matchup only)* | `16.8–17.4M` RelationTransformer + Spatial + `LSTM(768)` | `GenModel` Transformer + `CellRefine` 36×64 CNN + `MemoryEncoder` | `12.67M` Transformer (`D=384, 6L, 8H`) | `2.51M` `DilatedResNetGRU` (`v3.0`); `6.21M` `v3.1` (lane-amnesic `Z_2`) |
| **Unit / Board Encoding** | **FP32 bilinear scatter** onto `18×32` + 8 explicit planes | **Entity RelationTransformer** + bilinear scatter | Unit tokens + 22-d combat cues + 36×64 scatter | Entity tokens (`N<=64 × 20`) | Winner-take-all `18×32` ID map (**overwrites stacked units!**) |
| **Projectiles / Effects** | Velocity + projectile `in_flight` & `target_pos` | Active effects + projectile tokens | **Kinematic `(aim, tti_s)` + area timer mask** | Spells in flight `(aim_x, aim_y, delay)` | Binary `±1` plane at `(x, y)` (**ignores `Schema v4` combat/area fields!**) |
| **Match Memory** | Whole-episode `LSTM(256)` BPTT | Whole-episode `LSTM(768)` + EventSet | **Causal 128-event + 10s-outcome MemoryTransformer** | **`M=160` whole-match play history tokens** | `seq_len=32` (`16s`) GRU + `enemy_seen(8)` |
| **Bootstrap Data** | **0 human games** (pure self-play, 1 mirror) | `252k` (`17.8M` acts) `IL_Replay` | `IL_Replay` + pro replays + drills | `IL_Replay_1115` + `252k` + **Ghost Review** | `SearchTeacher(d=0/1)` only (**pro replays not available**) |
| **Spatial Head** | **FiLM + dot-product `loc_query·loc_key / sqrt(K)`** | Cross-attn + spatial pointer (**fp32**) | Patch + 36×64 local `CellRefine` dot-product | `pos_head` MLP (`2D→1024→576`) | 3-layer `tile_conv` + `rank=4` prior (`grad_scale=0.40`) |
| **Reward & Critic** | Zero-sum: `±1`, `β=0.20`, overflow, `0.10` King | `±1`, `hp_point_weighted`, overflow, King | **Residual `V_eff = Φ + s·v_net`**; CRN zero spent-elixir | `±1` + 50+ card constants *(avoid!)* | `±1` + `β=0.25` + overflow + `0.15` King + `hew=0.018` |
| **Rollout Temp & Batch** | **`T=1.0` train**, **`1,024` eps/upd**, `2` ep, **full-ep BPTT** | `1,528` concurrent games, 40s segments, 8 GPUs | Large actor pools | **`256` games × `3` accum (`~60k` moves/upd)** | `T=1.0` (`H_tl=2.61`), **`~25` eps/upd (`9.2k` steps)** |
| **Credit / Drills** | Pure PPO (43.3h, 1,450 rounds) | Demonstrations → detached pure PPO (`spec2`) | **CRN `cf_credit` / `branching` + Bayes shrinkage + Doctrine** | **Ghost Review (`8×` lost matches) + Contrastive spell finish** | `bc_aux` (`30+` knobs) + `SIL` + `bc_kl`/`frozen_bc_kl` |
| **League & Diversity** | 50% current + 50% PFSP `(1-p)^2` | 40% IL + 60% General (`30/40/30` decks) | **PFSP `γ=2` + Exploiters + 5-axis Style Perturb** | **Co-evolving `A` vs `B` (358 decks), `60%` hard-family** | `52%` static `EL` + `25%` self + `23%` bots |
| **Inference Search** | None (0-ply `T=0.5` won BT sweep!) | None (0-ply argmax) | Offline rollout/branching | None (0-ply) | **`search/` empty (0% implemented)** |
| **Promotion Gate** | 40g vs Boss + 2,450g BT temp sweep | 382–760g mirrored + activity audit | **Paired cluster-bootstrap CI + McNemar + `ppm` guard** | 400–1,200g fixed tests | `24g` (`v24`) / `48g` (`v25`) `DET_EVAL` (`±14–20%` CI) |

### 3.2 Concrete Clean-Room Solutions Extracted (Adopt vs. Avoid)

- **`FirstLight-Zero` (`4fc9ebe`):** Adopt bilinear FP32 scatter, FiLM + scaled dot-product spatial pointer (`1.0×` spatial grad, `0.01×` init), chunked CNN checkpointing for long/full-episode BPTT, large PPO batches (`~30k–60k` frames), **clean `T=1.0` PPO inside `~50%`-WR ZPD self-play**, **`250 ms` reflexes**, and **post-training BT temperature sweep (`T=0.5` > `T=0` by `+18` Elo)**. *Note:* Its pure-CNN `1.17M` trunk only solved one mirror matchup (`3.0 X-Bow`), so multi-deck mastery needs Entity Self-Attention before scatter.
- **`FirstLight_CR` (`4c82496` / `d29716d`):** Adopt **two-stage graduation** (shaped/IL init → optimizer reset + pure outcomes), **trunk-to-head skip connections**, **fp32 recurrent core + fp32 location head** under autocast, **opponent `c/g` activity auditing** ("Fixed-IL Detour"), and **RoyaleAPI opening-hand solver** (only if external replays are ever acquired). *Avoid:* Using 0-delay `hog26-specialist2` as a 20-tick parity gate.
- **`vegetableleaf/ClashAI` *(clean-room math/stats only)*:** Adopt **Residual Potential Critic ($V_{\text{eff}} = \Phi + s_v v_{\text{net}}$)**, **sparse CRN `cf_credit` (`K=2..4`, Bayes shrinkage $w=\Delta^2/(\Delta^2+\text{SE}^2)$, zero spent-elixir charge)**, **causal 64–128 event + 10s-outcome memory**, **annealed geometric `DoctrinePrior`**, **5-axis opponent style perturbation**, **4-point tower-anchored perspective homography**, and **paired cluster-bootstrap/McNemar `eval/rl_gate.py`**. *Avoid:* Excessive `cf_credit` trigger density (>0.3/game) or reading hidden `aim_x.true`.
- **`fabiospalla9-tech/RoyaleFish` (`706c5c9`):** Adopt **`8×` Ghost Review** and **contrastive lethal `EQ` finishes** adapted **100% to `A`'s own lost `crforge` matches** (requiring zero unavailable pro replays!), **co-evolving `A` vs. Clean-Room `B` (`60%` hard-family)**, and strict `requires_grad_` critic warmup. *Avoid:* 50–100+ hand-written card reward constants or losing 20-tick delay parity.
- **RoyaleEngine Unique Edge:** None of the 4 reference bots have **real-time Bayesian-determinized 2-ply / PUCT search** on a fast simulator (`crforge` `101 µs/fork`) + **1×-FLOP Regular-Rep $\mathbb{Z}_2$ Equivariance with Lane-Aware GRU**.

---

## 4. Twelve High-ROI Actionable Interventions (Ranked by `Elo / Compute-Hour`)

| Rank | Intervention | Target Modules | Compute Target | Expected Strength Impact & Target Metric |
|---|---|---|---|---|
| **P0-1** | **Vectorize `ObsEncoder` + Build `eval/rl_gate.py` (`>= 150g` Paired Bootstrap/McNemar + `c/g` Audit)** | `features/encoder.py`, `eval/rl_gate.py` | Local / OCI / `2× T4` | Unlocks `1.5–2×` training/search speed and removes `24g–48g` checkpoint mis-selection. |
| **P0-2** | **Selective 3-Forward 2-Ply Search (`search/rollout_search.py` v1):** Trigger only on non-trivial decisions (`P(PLAY)>0.15` or `elixir>=5`); `D=2–3` × `K=6` (`3` NN calls + `5–6s` Java settle → calibrated `P_win`) | `search/rollout_search.py`, `eval/gauntlet.py` | Local / OCI / `2× T4` | **`+100–200` Elo immediately** on `v24`/`v25` at `<50 ms` GPU / `<200 ms` OCI ARM INT8 (`target >= 62%+` Meta). |
| **P0-3** | **1×-FLOP Regular-Rep $\mathbb{Z}_2$ Convs + Lane-Aware Equivariant GRU `(h+, h-)`:** Pair-swap conv kernel $W_{\text{reg}}$ (`1×` FLOP, `SiLU`-exact); replace `v3.1` lane-amnesic `GRU` and delete `mirror_kl`/`track_mir` | `models/entity_spatial_z2.py`, `models/dilated_resnet_gru.py`, `models/action_heads.py` | `2× T4` & `TPU v5e-8` | **`mir_tv == 0.0000`**, preserves L/R lane memory in `hx`, erases `-20.8 pp` gap, **2.5× T4 `sps`**. |
| **P0-4** | **Upgrade `ObsEncoder v3.2` + 2-Layer Pre-Scatter Entity Attention + Fair Projectile Rays:** Expose unused `Schema v4` fields (`E_STATE`, `E_LOAD_MS`, `E_BUFFS`, `F_CHARGED`, `H_ENEMY_PLAYS`), fair kinematic rays for `E_AIM_X == -1`, `N<=48` Entity Attn → bilinear FP32 scatter | `features/encoder.py`, `models/entity_spatial_z2.py` | `Colab L4` / `TPU` / `2× T4` | Fixes stacked beatdown blindness (`GG Sparky 0%→50%+`), Sparky charge, & `GoblinBarrel` decoy reads. |
| **P0-5** | **Query-Key Spatial Pointer (`1.0×` grad, `0.01×` init, FP32 head) + Residual Critic $V_{\text{eff}}$ + Annealed `DoctrinePrior`:** Replace `tile_conv` (`0.40` scale) & `tile_loss_weight` starvation | `models/action_heads.py`, `models/critic.py`, `sim/doctrine.py` | All | Collapses `drill tile_nll` (`5.39 → <1.5`), passes `anti_eq_high_cannon` & `hog_then_optimal_eq`. |
| **P0-6** | **Zero-Pro-Replay Clean-Room Bootstrap + Offline `TPU v5e-8` BF16 Shards:** Collect `Everlight v15` + `SearchTeacher` shards across `100+` `crforge` decks & 4 tower troops on `Colab L4`; train Generalist `B` & Specialist `A` 100% offline on `TPU v5e-8` (zero JVM in XLA loop!) | `training/tpu_xla_worker.py`, `sim/deck_pool.py` | `Colab L4` + `TPU v5e-8` | **>80% TPU utilization** (single XLA compile); `B >= 55%` vs `Everlight`, `A >= 60%` pre-RL. |
| **P0-7** | **Self-Generated `8×` Ghost Review + Self-Mined Contrastive `EQ` Pairs:** Replay `1k–3k` of `A`'s *own lost `crforge` matches* `8×` with search + `DoctrinePrior`; mine OT lethal `EQ` vs non-lethal pairs | `training/ghost_review.py` | `Colab L4` + `TPU v5e-8` | Solves anti-EQ Cannon geometry (`>= 25%` high Cannons) & OT `EQ` finishes (`>= 75%`) with **0 pro replays**. |
| **P0-8** | **Fast `2× T4` Co-Evolving Dual-League (`A` vs. `B` + Fresh PSRO Exploiters + 5-Axis Style Perturb):** `50%` `B` (`60%` hard-family ZPD PFSP) + `25%` fresh Exploiters + `15%` past PFSP + `10%` frozen `EL`/`B_0`; chunked CNN (`seq_len=128`) + `rollout_accum=3` + clean `T=1.0` PPO | `training/league.py`, `training/ppo_learner.py` | `2× T4` + `Colab L4` | Eliminates static `Everlight` overfitting & drives `~150–200 sps` stable large-batch updates. |
| **P0-9** | **Sparse Online CRN `cf_credit` (`training/cf_credit.py`) + Zero-Init `MatchMemoryEncoder`:** `0.15–0.25` triggers/game (`fork_exact` `K=2..4`, zero spent-elixir charge, Bayes shrinkage) + 64–128 causal events w/ 10s outcomes | `training/cf_credit.py`, `features/match_memory.py` | `2× T4` / `Colab L4` | Direct outcome credit for Cannons, `EQ`, & Hog discipline + multi-minute opponent counter memory. |
| **P0-10** | **Two-Stage Graduation (`250 ms`, Time-Invariant `gamma=0.9995–0.9998`, Zero Tether) + Offline `6–10s` Neural `ExIt`:** Reset optimizer, sever `bc_kl=frozen=aux=doctrine=alpha=0.0`; fix `tpu_exit_trainer.py` leaf `hx`/tracker/horizon bugs & distill Exploiter losses on TPU | `training/ppo_learner.py`, `training/tpu_exit_trainer.py` | `2× T4` + `TPU v5e-8` | Raw `A >= 88–92%` vs `Everlight` (100+ decks), `>= 50%` vs fresh Hard-Counter Exploiters. |
| **P1-11** | **Anti-Exploit Search Mixing (PUCT + Regret-Matching/Quantal-Response) + BT Temp Sweep:** Calibrated mixing over near-tied `Q`-values + `T ∈ {0.0, 0.35, 0.50}` sweep | `search/rollout_search.py`, `eval/gauntlet.py` | GPU / OCI ARM | Prevents #1 human pros from pre-spelling deterministic patterns; **`>= 70%+` vs #1 pros**. |
| **P1-12** | **Track A Chess.com Web Arena + Live Human-Win Flywheel → Track B Video-CV Homography:** Launch `crforge` Web Arena + CRN Game Review first; feed human wins back into `8×` Ghost Review & Exploiters | `web/`, `critique/analyzer.py`, `critique/coach.py` | `OCI ARM` + `Modal` | Continuously converts real top human victories into `crforge` training seeds. |

```mermaid
flowchart LR
    E["Local Everlight v15 RPC + SearchTeacher + 100+ crforge Decks"] -->|"Colab L4 Shards (Zero Pro Replays Needed)"| B["TPU v5e-8 Offline BF16: Generalist B & Specialist A Init"]
    B -->|"A's Own Lost crforge Matches -> 8x Ghost Review + Contrastive EQ"| S2["Stage B: EntitySpatialZ2Net (v3.2 + EntityAttn + 1x Regular-Z2)"]
    S2 -->|"2x T4 Fast League: A vs B + Fresh PSRO Exploiters + CRN cf_credit"| S3["Stage C-D: 250ms Zero-Tether RL + Offline 6-10s Neural ExIt"]
    S3 -->|"Selective 3-Forward 2-Ply / PUCT + Quantal Anti-Exploit Search"| S4["Stage E: Super-Human Engine (>70% vs #1 Pros) + Web Arena"]
    S4 -->|"Live Human Arena Wins Become Tick-Exact Ghost-Review Seeds"| S2
```

---

## 5. Immediate Next Actions (Bridging `v25` to Phase A–E)

1. **Cancel Stale Dec 25 Kaggle TPU Job & Let `v25` (`c6d9084`) Run Once on `2× T4`:** `is_eq_lut` is already fixed in `c6d9084`; let `v25` complete as the final `v3.0` benchmark (`0` further `v26+` tweaks on `v3.0`).
2. **Execute Phase A Locally (Week 1):** Vectorize `ObsEncoder`, build `eval/rl_gate.py` (`>= 150g` paired bootstrap + McNemar + `c/g`), and benchmark selective 3-forward `search/rollout_search.py` v1 directly on `v24_u250_ema` / `v25` vs. `Everlight v15`.
3. **Execute Phase B–E Without Waiting for External Pro Replays:** Build `EntitySpatialZ2Net` (`ObsEncoder v3.2` + 2-layer Entity Attention + 1×-FLOP Regular-Rep $\mathbb{Z}_2$ + lane-aware equivariant GRU `(h+, h-)`), generate `crforge`-native `Everlight` + `8×` Ghost-Review shards on `Colab L4`, pretrain `B` & `A` 100% offline on `TPU v5e-8`, and drive co-evolving dual-league + PSRO Exploiters + sparse CRN `cf_credit` + search to surpass #1 human pros.
