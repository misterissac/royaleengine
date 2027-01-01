"""Selective 3-forward 2-ply live search with Bayesian deck determinization & CRN worlds."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from crforge_env import LadderConfig, VectorBattle

from eval.gauntlet import _factored_mirror_avg_probs, _greedy_from_factored_probs
from features.card_stats import CardStatsTable, hero_or_evo_base_name
from features.encoder import ObsEncoder
from features.mirror import mirror_encoder_batch_np
from models import build_model_from_config
from models.dilated_resnet_gru import DilatedResNetGRU
from models.entity_spatial_z2 import EntitySpatialZ2Net
from sim.action_space import (
    ACTION_ABILITY_0,
    ACTION_ABILITY_1,
    ACTION_PLAY_CARD,
    ACTION_WAIT,
    ARENA_COLS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
)
from sim.crforge_snapshot import SnapshotManager
from sim.deck_pool import (
    HOG_26_EQ,
    META_OPPONENT_DECKS,
    SLOT_EVOLUTION,
    SLOT_HERO,
    SLOT_NORMAL,
    DeckSpec,
)
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.search_teacher import SearchTeacher


class BayesianDeckDeterminizer:
    """Samples FoW-legal unseen enemy cards conditioned on seen cards and slot flags.

    Never reads the true hidden enemy deck; samples consistent decks from `deck_pool`
    or weights candidate decks exponentially by seen-card overlap.
    """

    def __init__(
        self,
        deck_pool: Sequence[DeckSpec] | None = None,
        *,
        vocab_names: Sequence[str] | None = None,
        champion_cards: Sequence[str] | set[str] | frozenset[str] | None = None,
    ) -> None:
        self.deck_pool: tuple[DeckSpec, ...] = tuple(
            deck_pool if deck_pool is not None else (*META_OPPONENT_DECKS, HOG_26_EQ)
        )
        self._champion_set: frozenset[str] = frozenset(str(c) for c in (champion_cards or ()))
        normal: set[str] = set()
        evo: set[str] = set()
        hero: set[str] = set()
        for deck in self.deck_pool:
            for card, sl in zip(deck.cards, deck.slots, strict=True):
                if card not in self._champion_set:
                    normal.add(card)
                if int(sl) == SLOT_EVOLUTION:
                    evo.add(card)
                elif int(sl) == SLOT_HERO:
                    hero.add(card)
        if vocab_names is not None:
            vset = set(vocab_names)
            for name in vocab_names:
                if name.endswith("_EV1"):
                    base = hero_or_evo_base_name(name)
                    if base in vset:
                        evo.add(base)
                elif name.endswith("_hero") or name.endswith("Hero"):
                    base = hero_or_evo_base_name(name)
                    if base in vset:
                        hero.add(base)
        self._normal_pool = tuple(sorted(normal))
        self._non_champion_normal_pool = (
            tuple(c for c in self._normal_pool if c not in self._champion_set)
            or self._normal_pool
        )
        self._evo_pool = tuple(sorted(evo))
        self._hero_pool = tuple(sorted(hero))
        self._deck_sets = [frozenset(d.cards) for d in self.deck_pool]
        self._deck_card_slots = [dict(zip(d.cards, d.slots, strict=True)) for d in self.deck_pool]

    def _deck_exact_match(
        self,
        deck_idx: int,
        seen_set: set[str],
        req_counter: Counter[int],
    ) -> list[tuple[str, int]] | None:
        deck = self.deck_pool[deck_idx]
        if not seen_set.issubset(self._deck_sets[deck_idx]):
            return None
        rem_pairs = [
            (c, int(sl))
            for c, sl in zip(deck.cards, deck.slots, strict=True)
            if c not in seen_set
        ]
        if Counter(sl for _, sl in rem_pairs) != req_counter:
            return None
        return rem_pairs

    def _sample_fallback(
        self,
        seen_set: set[str],
        unseen_slots: Sequence[int],
        rng: np.random.Generator,
        *,
        avoid_champions: bool = True,
    ) -> tuple[list[str], list[int]]:
        overlaps = np.array([len(seen_set & ds) for ds in self._deck_sets], dtype=np.float64)
        logits = 2.0 * overlaps
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        deck_idx = int(rng.choice(len(self.deck_pool), p=probs))
        chosen_deck = self.deck_pool[deck_idx]
        deck_slot_map = self._deck_card_slots[deck_idx]

        used: set[str] = set(seen_set)
        out_cards: list[str] = [""] * len(unseen_slots)
        out_slots: list[int] = [0] * len(unseen_slots)

        # Sort unseen slots so scarce evo/hero constraints pick first
        ordered_indices = sorted(
            range(len(unseen_slots)),
            key=lambda idx: (
                0
                if int(unseen_slots[idx]) == SLOT_HERO
                else (1 if int(unseen_slots[idx]) == SLOT_EVOLUTION else 2)
            ),
        )
        normal_pool = self._non_champion_normal_pool if avoid_champions else self._normal_pool
        for pos_idx in ordered_indices:
            req_flag = int(unseen_slots[pos_idx])
            if req_flag == SLOT_HERO:
                cands = [
                    c for c in chosen_deck.cards if c not in used and c in self._hero_pool
                ]
                if not cands:
                    cands = [c for c in self._hero_pool if c not in used]
            elif req_flag == SLOT_EVOLUTION:
                cands = [
                    c
                    for c in chosen_deck.cards
                    if c not in used
                    and (deck_slot_map.get(c) == SLOT_EVOLUTION or c in self._evo_pool)
                    and (not avoid_champions or c not in self._champion_set)
                ]
                if not cands:
                    cands = [
                        c
                        for c in self._evo_pool
                        if c not in used and (not avoid_champions or c not in self._champion_set)
                    ]
            else:
                cands = [
                    c
                    for c in chosen_deck.cards
                    if c not in used
                    and deck_slot_map.get(c) == SLOT_NORMAL
                    and (not avoid_champions or c not in self._champion_set)
                ]
                if not cands:
                    cands = [
                        c
                        for c in chosen_deck.cards
                        if c not in used and (not avoid_champions or c not in self._champion_set)
                    ]
                if not cands:
                    cands = [c for c in normal_pool if c not in used]

            if not cands:
                pool = (
                    self._hero_pool
                    if req_flag == SLOT_HERO
                    else (self._evo_pool if req_flag == SLOT_EVOLUTION else normal_pool)
                )
                cands = [c for c in pool if c not in used] or list(pool)
            if not cands:
                cands = [c for c in normal_pool if c not in used] or list(normal_pool)

            pick = cands[int(rng.integers(len(cands)))]
            used.add(pick)
            out_cards[pos_idx] = pick
            out_slots[pos_idx] = req_flag
        return out_cards, out_slots

    def sample_worlds(
        self,
        seen_cards: Sequence[str],
        unseen_slots: Sequence[int],
        num_worlds: int,
        rng: np.random.Generator,
        *,
        avoid_champions: bool = False,
    ) -> tuple[list[list[str]], list[list[int]]] | tuple[None, None]:
        """Sample `num_worlds` `(unseen_cards, unseen_slots)` pairs for `fork_fair_determinized`."""
        if len(unseen_slots) == 0:
            return None, None

        seen_set = {str(c) for c in seen_cards if c}
        req_counter = Counter(int(f) for f in unseen_slots)
        exact_matches: list[list[tuple[str, int]]] = []
        for idx in range(len(self.deck_pool)):
            rem = self._deck_exact_match(idx, seen_set, req_counter)
            if rem is not None:
                if avoid_champions and any(c in self._champion_set for c, _ in rem):
                    continue
                exact_matches.append(rem)

        worlds_cards: list[list[str]] = []
        worlds_slots: list[list[int]] = []

        if exact_matches:
            perm = rng.permutation(len(exact_matches))
            for w in range(int(num_worlds)):
                rem = exact_matches[int(perm[w % len(perm)])]
                worlds_cards.append([c for c, _ in rem])
                worlds_slots.append([s for _, s in rem])
            return worlds_cards, worlds_slots

        for _ in range(int(num_worlds)):
            c_w, s_w = self._sample_fallback(
                seen_set, unseen_slots, rng, avoid_champions=True
            )
            worlds_cards.append(c_w)
            worlds_slots.append(s_w)
        return worlds_cards, worlds_slots


def extract_diverse_candidates(
    p_type: np.ndarray,
    p_slot: np.ndarray,
    p_tile: np.ndarray,
    type_mask: np.ndarray,
    slot_mask: np.ndarray,
    tile_mask: np.ndarray,
    greedy_action: int,
    *,
    num_candidates: int = 6,
    nms_tile_radius: int = 2,
    min_distinct_slots: int = 2,
    ability_min_prob: float = 0.02,
    include_wait: bool = True,
) -> list[tuple[int, float]]:
    """Extract up to `num_candidates` diverse `(action_id, root_prob)` actions with spatial NMS."""
    max_k = max(1, int(num_candidates))
    rad = max(0, int(nms_tile_radius))
    cand_probs: dict[int, float] = {}
    chosen_tiles_by_slot: dict[int, list[tuple[int, int]]] = {sl: [] for sl in range(HAND_SLOTS)}

    def _tile_xy(tile_idx: int) -> tuple[int, int]:
        row, col = divmod(int(tile_idx), ARENA_COLS)
        return col, row

    def _action_prob(act: int) -> float:
        if act == ACTION_WAIT:
            return float(p_type[ACTION_WAIT])
        if act == FIRST_ABILITY_ACTION:
            return float(p_type[ACTION_ABILITY_0])
        if act == FIRST_ABILITY_ACTION + 1:
            return float(p_type[ACTION_ABILITY_1])
        sl, tl = divmod(act - 1, NUM_TILES)
        return float(p_type[ACTION_PLAY_CARD]) * float(p_slot[sl]) * float(p_tile[sl, tl])

    def _is_legal(act: int) -> bool:
        if act == ACTION_WAIT:
            return bool(type_mask[ACTION_WAIT])
        if act == FIRST_ABILITY_ACTION:
            return bool(type_mask[ACTION_ABILITY_0])
        if act == FIRST_ABILITY_ACTION + 1:
            return bool(type_mask[ACTION_ABILITY_1])
        if 1 <= act < FIRST_ABILITY_ACTION:
            sl, tl = divmod(act - 1, NUM_TILES)
            return bool(type_mask[ACTION_PLAY_CARD] and slot_mask[sl] and tile_mask[sl, tl])
        return False

    def _register(act: int) -> None:
        if len(cand_probs) >= max_k or act in cand_probs or not _is_legal(act):
            return
        cand_probs[act] = _action_prob(act)
        if 1 <= act < FIRST_ABILITY_ACTION:
            sl, tl = divmod(act - 1, NUM_TILES)
            chosen_tiles_by_slot[sl].append(_tile_xy(tl))

    # 1. Always keep root greedy & legal WAIT (unless suppressed at @10 elixir)
    if include_wait or int(greedy_action) != ACTION_WAIT:
        _register(int(greedy_action))
    if include_wait and bool(type_mask[ACTION_WAIT]):
        _register(ACTION_WAIT)

    # 2. Keep active Champion/Hero abilities when non-negligible
    if bool(type_mask[ACTION_ABILITY_0]) and float(p_type[ACTION_ABILITY_0]) >= ability_min_prob:
        _register(FIRST_ABILITY_ACTION)
    if bool(type_mask[ACTION_ABILITY_1]) and float(p_type[ACTION_ABILITY_1]) >= ability_min_prob:
        _register(FIRST_ABILITY_ACTION + 1)

    # 3. Ensure top-1 legal tile from top `min_distinct_slots` slots
    if bool(type_mask[ACTION_PLAY_CARD]):
        legal_slots = [sl for sl in range(HAND_SLOTS) if bool(slot_mask[sl])]
        legal_slots.sort(key=lambda sl: float(p_slot[sl]), reverse=True)
        for sl in legal_slots[: max(0, int(min_distinct_slots))]:
            if len(cand_probs) >= max_k:
                break
            m_sl = tile_mask[sl]
            if not bool(m_sl.any()):
                continue
            best_tl = int(np.argmax(np.where(m_sl, p_tile[sl], -1.0)))
            _register(1 + sl * NUM_TILES + best_tl)

        # 4. Fill remaining budget in descending joint probability respecting spatial NMS per slot
        if len(cand_probs) < max_k:
            joint_play = float(p_type[ACTION_PLAY_CARD]) * (p_slot[:, None] * p_tile)
            valid_mask = slot_mask[:, None] & tile_mask
            ranked_pairs: list[tuple[float, int, int]] = []
            for sl in legal_slots:
                t_indices = np.flatnonzero(valid_mask[sl])
                if t_indices.size == 0:
                    continue
                probs_sl = joint_play[sl, t_indices]
                top_order = np.argsort(probs_sl)[::-1]
                for ti in top_order[: max_k * 4]:
                    tl = int(t_indices[ti])
                    ranked_pairs.append((float(probs_sl[ti]), sl, tl))
            ranked_pairs.sort(key=lambda item: item[0], reverse=True)
            for _, sl, tl in ranked_pairs:
                if len(cand_probs) >= max_k:
                    break
                act = 1 + sl * NUM_TILES + tl
                if act in cand_probs:
                    continue
                cx, cy = _tile_xy(tl)
                if rad > 0 and any(
                    max(abs(cx - ox), abs(cy - oy)) < rad for ox, oy in chosen_tiles_by_slot[sl]
                ):
                    continue
                _register(act)

    if not cand_probs:
        return [(ACTION_WAIT, float(p_type[ACTION_WAIT]))]
    return sorted(cand_probs.items(), key=lambda kv: kv[1], reverse=True)


@dataclass(frozen=True)
class RolloutSearchConfig:
    """Configuration for selective 3-forward 2-ply search."""

    num_worlds: int = 2
    num_candidates: int = 6
    opp_reply_ticks: int = 20
    followup_ticks: int = 20
    settle_ticks: int = 100
    trigger_min_play_prob: float = 0.15
    trigger_min_elixir: float = 5.0
    trigger_on_threat: bool = True
    nms_tile_radius: int = 2
    min_distinct_slots: int = 2
    prior_weight: float = 0.03
    leaf_value_mode: Literal["p_win", "v_obs", "blend"] = "blend"
    opp_reply_mode: Literal["auto", "heuristic", "model"] = "auto"
    anti_stall_elixir: float = 9.8
    anti_stall_allow_threat_hold: bool = True
    min_override_margin: float = 0.03
    wait_penalty_elixir: float = 8.0
    wait_override_margin: float = 0.06
    use_value_only_leaf: bool = True
    mirror_average_root: bool = True
    fair_determinize: bool = True
    scratch_threads: int = 4
    reseed_base: int = 4242
    doctrine_frac: float = 0.0


@dataclass(frozen=True)
class SearchStepStats:
    """Telemetry recorded for the latest `RolloutSearchPolicy.act_with_vb` decision."""

    triggered: bool
    num_candidates: int
    num_worlds: int
    chosen_action: int
    root_greedy_action: int
    changed_action: bool
    decision_ms: float
    reason: str


def _has_threat_on_own_half(schema: Any, obs_row: np.ndarray) -> bool:
    """Return True if any live revealed enemy troop/area/projectile is on our side (`y < H/2`)."""
    e = schema.entity
    n_ent = int(obs_row[schema.header["entity_count"][0]])
    if n_ent <= 0:
        return False
    rows = schema.entities(obs_row)
    kinds = rows[:, e["kind"]]
    sides = rows[:, e["side"]]
    flags = rows[:, e["flags"]]
    ys = rows[:, e["y"]]
    half_y = schema.height_units // 2
    threat = (
        (sides == 1)
        & ((kinds == schema.kinds["character"]) | (kinds == schema.kinds["area"]))
        & ((flags & schema.flags["alive"]) != 0)
        & ((flags & (schema.flags["hidden"] | schema.flags["underground"])) == 0)
        & (ys < half_y)
    )
    return bool(np.any(threat))


class RolloutSearchPolicy:
    """Selective event-triggered 3-forward 2-ply live lookahead wrapping a trained model."""

    def __init__(
        self,
        model: DilatedResNetGRU | EntitySpatialZ2Net,
        *,
        opp_model: DilatedResNetGRU | EntitySpatialZ2Net | None = None,
        config: RolloutSearchConfig | None = None,
        device: str | torch.device = "cpu",
        deck_pool: Sequence[DeckSpec] | None = None,
        install: str | Path | None = None,
        tables_dir: str | Path | None = None,
    ) -> None:
        self.model = model
        self.opp_model = opp_model if opp_model is not None else model
        self.config = config or RolloutSearchConfig()
        self.device = torch.device(device)
        self.deck_pool = deck_pool
        self._install = install
        self._tables_dir = tables_dir
        self.supports_fast_chain = True

        self.model.to(self.device).eval()
        if self.opp_model is not self.model:
            self.opp_model.to(self.device).eval()

        self._use_v32_obs = bool(getattr(self.model.config, "use_v32_obs", False))
        self._use_tower_obs = bool(
            getattr(self.model.config, "use_tower_troop_obs", False) or self._use_v32_obs
        )
        self._exact_z2 = bool(getattr(self.model.config, "exact_z2_equivariant", False))
        self._opp_use_v32_obs = bool(getattr(self.opp_model.config, "use_v32_obs", False))
        self._opp_use_tower_obs = bool(
            getattr(self.opp_model.config, "use_tower_troop_obs", False)
            or self._opp_use_v32_obs
        )
        self._card_stats: CardStatsTable | None = None
        self._root_encoders: dict[int, ObsEncoder] = {}
        self._own_scratch_encoder: ObsEncoder | None = None
        self._opp_scratch_encoder: ObsEncoder | None = None
        self._determinizer: BayesianDeckDeterminizer | None = None
        self._opp_teacher: SearchTeacher | None = None
        self._scratch_vb: VectorBattle | None = None
        self._scratch_sig: tuple[int, int, int, int, int] | None = None
        self._bound_schema: Any | None = None
        self._bound_vocab: tuple[str, ...] = ()

        self._hx_slots: dict[int, torch.Tensor] = {}
        self._hx_mir_slots: dict[int, torch.Tensor] = {}
        self._step_counter = 0
        self.last_v_obs: float | None = None
        self.last_p_win: float | None = None
        self.last_step_stats: SearchStepStats | None = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        opp_ckpt_path: str | Path | None = None,
        config: RolloutSearchConfig | None = None,
        device: str | torch.device = "cpu",
        deck_pool: Sequence[DeckSpec] | None = None,
        install: str | Path | None = None,
        tables_dir: str | Path | None = None,
    ) -> RolloutSearchPolicy:
        inst, tbl = resolve_crforge_paths(install, tables_dir)
        stats = CardStatsTable(tbl)
        dev = torch.device(device)

        ckpt_p = Path(ckpt_path).expanduser().resolve()
        ckpt = torch.load(ckpt_p, map_location=dev, weights_only=False)
        state = (
            ckpt["ema_model_state"]
            if isinstance(ckpt.get("ema_model_state"), dict)
            else ckpt["model_state"]
        )
        with VectorBattle(1, 1, install=inst, tables=tbl, jvm_args=default_jvm_args()) as vb_tmp:
            mat = stats.build_vocab_matrix(vb_tmp.vocabulary)
        model = build_model_from_config(mat, ckpt["model_config"], state).to(dev)
        model.load_state_dict_compat(state, zero_init_new_branches=False)
        model.eval()

        opp_model = model
        if opp_ckpt_path is not None:
            ockpt = torch.load(
                Path(opp_ckpt_path).expanduser().resolve(), map_location=dev, weights_only=False
            )
            ostate = (
                ockpt["ema_model_state"]
                if isinstance(ockpt.get("ema_model_state"), dict)
                else ockpt["model_state"]
            )
            opp_model = build_model_from_config(mat, ockpt["model_config"], ostate).to(dev)
            opp_model.load_state_dict_compat(ostate, zero_init_new_branches=False)
            opp_model.eval()

        return cls(
            model,
            opp_model=opp_model,
            config=config,
            device=dev,
            deck_pool=deck_pool,
            install=inst,
            tables_dir=tbl,
        )

    @classmethod
    def from_model(
        cls,
        model: DilatedResNetGRU | EntitySpatialZ2Net,
        *,
        opp_model: DilatedResNetGRU | EntitySpatialZ2Net | None = None,
        config: RolloutSearchConfig | None = None,
        device: str | torch.device = "cpu",
        deck_pool: Sequence[DeckSpec] | None = None,
        install: str | Path | None = None,
        tables_dir: str | Path | None = None,
    ) -> RolloutSearchPolicy:
        return cls(
            model,
            opp_model=opp_model,
            config=config,
            device=device,
            deck_pool=deck_pool,
            install=install,
            tables_dir=tables_dir,
        )

    def _make_encoder(self, *, for_opp: bool = False) -> ObsEncoder:
        assert self._bound_schema is not None and self._card_stats is not None
        use_tower = self._opp_use_tower_obs if for_opp else self._use_tower_obs
        use_v32 = self._opp_use_v32_obs if for_opp else self._use_v32_obs
        return ObsEncoder(
            self._bound_schema,
            self._bound_vocab,
            self._card_stats,
            enable_tower_troop_obs=use_tower,
            enable_v32_obs=use_v32,
        )

    def _forward_own_step(
        self, batch_t: dict[str, torch.Tensor], hx: torch.Tensor
    ) -> tuple[Any, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if isinstance(self.model, EntitySpatialZ2Net):
            return self.model.forward_step(
                batch_t,
                hx,
                include_critic_full=False,
                doctrine_frac=self.config.doctrine_frac,
            )
        return self.model.forward_step(batch_t, hx, include_critic_full=False)

    def _get_root_encoder(self, env_idx: int) -> ObsEncoder:
        enc = self._root_encoders.get(int(env_idx))
        if enc is None:
            enc = self._make_encoder()
            self._root_encoders[int(env_idx)] = enc
        return enc

    def _resolved_opp_reply_mode(self) -> Literal["heuristic", "model"]:
        mode = self.config.opp_reply_mode
        if mode == "auto":
            return "model" if self.opp_model is not self.model else "heuristic"
        return mode

    def bind(self, vb: VectorBattle) -> RolloutSearchPolicy:
        """Bind encoders, determinizer, and metadata to a live `VectorBattle`."""
        ensure_java_home()
        inst, tbl = resolve_crforge_paths(self._install, self._tables_dir)
        self._install = inst
        self._tables_dir = tbl
        self._card_stats = CardStatsTable(tbl)
        self._bound_schema = vb.schema
        self._bound_vocab = tuple(vb.vocabulary)
        self._root_encoders = {0: self._make_encoder()}
        self._own_scratch_encoder = self._make_encoder()
        self._opp_scratch_encoder = self._make_encoder(for_opp=True)
        champion_cards = {
            name
            for name in self._bound_vocab
            if float(self._card_stats.stats_for_name(name)[21]) > 0.5
        }
        self._determinizer = BayesianDeckDeterminizer(
            self.deck_pool,
            vocab_names=self._bound_vocab,
            champion_cards=champion_cards,
        )
        if self._resolved_opp_reply_mode() == "heuristic":
            self._opp_teacher = SearchTeacher(
                depth=0, card_stats=self._card_stats, install=inst, tables=tbl
            ).bind(vb)
        self.reset_state()
        return self

    def reset_state(self) -> None:
        """Reset all root GRU hidden states and observation trackers between episodes."""
        self.last_v_obs = None
        self.last_p_win = None
        self.last_step_stats = None
        self._hx_slots.clear()
        self._hx_mir_slots.clear()
        for enc in self._root_encoders.values():
            enc.reset_trackers()
        if self._own_scratch_encoder is not None:
            self._own_scratch_encoder.reset_trackers()
        if self._opp_scratch_encoder is not None:
            self._opp_scratch_encoder.reset_trackers()

    def close(self) -> None:
        if self._opp_teacher is not None:
            self._opp_teacher.close()
            self._opp_teacher = None
        if self._scratch_vb is not None:
            self._scratch_vb.close()
            self._scratch_vb = None
        self._scratch_sig = None

    def __enter__(self) -> RolloutSearchPolicy:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _ensure_scratch_vb(self, source_vb: VectorBattle, capacity: int) -> VectorBattle:
        cfg = source_vb.metadata.get("config", {})
        dt = int(cfg.get("decision_ticks", 5))
        lvl = int(cfg.get("level", 11))
        tlvl = int(cfg.get("tower_level", 11))
        mt = int(cfg.get("max_ticks", 6000))
        req_cap = max(1, int(capacity))
        alloc_cap = max(
            req_cap,
            max(1, int(self.config.num_worlds)) * max(1, int(self.config.num_candidates)),
        )
        if (
            self._scratch_vb is not None
            and self._scratch_sig is not None
            and self._scratch_sig[1:] == (dt, lvl, tlvl, mt)
            and self._scratch_sig[0] >= req_cap
        ):
            return self._scratch_vb
        if self._scratch_vb is not None:
            self._scratch_vb.close()
            self._scratch_vb = None
        inst, tbl = resolve_crforge_paths(self._install, self._tables_dir)
        vb = VectorBattle(
            alloc_cap,
            min(max(1, int(self.config.scratch_threads)), alloc_cap),
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=dt, level=lvl, tower_level=tlvl, max_ticks=mt),
            jvm_args=default_jvm_args(),
        )
        vb.set_autoreset(True)
        vb.reset(
            list(range(1, alloc_cap + 1)),
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        self._scratch_vb = vb
        self._scratch_sig = (alloc_cap, dt, lvl, tlvl, mt)
        return vb

    def _root_forward(
        self,
        obs_row: np.ndarray,
        mask_row: np.ndarray,
        env_idx: int,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, Any, torch.Tensor, dict[str, object]]:
        root_enc = self._get_root_encoder(env_idx)
        batch = root_enc.encode_batch(
            obs_row[None, :], mask_row[None, :], stream_ids=[int(env_idx)]
        )
        root_snapshot = root_enc.snapshot_stream_state(int(env_idx), tower_slot=0)

        hx = self._hx_slots.get(env_idx)
        if hx is None:
            hx = self.model.init_hidden(1, self.device)
        hx_mir = self._hx_mir_slots.get(env_idx)
        if hx_mir is None:
            hx_mir = self.model.init_hidden(1, self.device)

        with torch.no_grad():
            dist, v_obs0, _, next_hx = self._forward_own_step(
                batch.to_torch(self.device), hx
            )
            p_win0 = float(self.model.last_p_win().item())

            if self.config.mirror_average_root and not self._exact_z2:
                mir_batch = mirror_encoder_batch_np(batch)
                dist_mir, v_obs1, _, next_hx_mir = self._forward_own_step(
                    mir_batch.to_torch(self.device), hx_mir
                )
                p_win1 = float(self.model.last_p_win().item())
                self._hx_slots[env_idx] = next_hx
                self._hx_mir_slots[env_idx] = next_hx_mir
                self.last_v_obs = 0.5 * (float(v_obs0.item()) + float(v_obs1.item()))
                self.last_p_win = 0.5 * (p_win0 + p_win1)
                p_type_t, p_slot_t, p_tile_t = _factored_mirror_avg_probs(
                    self.model.action_head, dist, dist_mir
                )
                greedy_act = int(
                    _greedy_from_factored_probs(
                        p_type_t, p_slot_t, p_tile_t, dist.type_mask, dist.slot_mask, dist.tile_mask
                    ).item()
                )
            else:
                lp_t, lp_s, lp_tl = self.model.action_head._log_probs(dist)
                p_type_t = torch.where(dist.type_mask, lp_t.exp(), torch.zeros_like(lp_t))
                p_slot_t = torch.where(dist.slot_mask, lp_s.exp(), torch.zeros_like(lp_s))
                p_tile_t = torch.where(dist.tile_mask, lp_tl.exp(), torch.zeros_like(lp_tl))
                greedy_act = int(self.model.action_head.greedy(dist).item())
                self._hx_slots[env_idx] = next_hx
                self.last_v_obs = float(v_obs0.item())
                self.last_p_win = p_win0

        return (
            greedy_act,
            p_type_t[0].cpu().numpy().astype(np.float64),
            p_slot_t[0].cpu().numpy().astype(np.float64),
            p_tile_t[0].cpu().numpy().astype(np.float64),
            batch,
            next_hx,
            root_snapshot,
        )

    def __call__(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> int:
        """Fallback root-policy interface without `VectorBattle` context (for micro-tests)."""
        if self._bound_schema is None:
            raise RuntimeError("RolloutSearchPolicy must be bound via `bind(vb)` before calling")
        greedy_act, *_ = self._root_forward(observation, mask, env_idx=0)
        return greedy_act

    def _score_leaves_from_tensors(
        self, v_arr: np.ndarray, p_arr: np.ndarray
    ) -> np.ndarray:
        v_scaled = 0.5 * (v_arr + 1.0)
        mode = self.config.leaf_value_mode
        if mode == "p_win":
            return p_arr
        if mode == "v_obs":
            return v_scaled
        return 0.5 * (p_arr + v_scaled)

    def act_with_vb(
        self,
        vb: VectorBattle,
        env_idx: int,
        seat: int,
        rng: np.random.Generator,
        *,
        allow_search: bool = True,
    ) -> int:
        """Select an action at `(vb, env_idx, seat)` using selective 3-forward 2-ply search."""
        if self._bound_schema is None or self._determinizer is None:
            self.bind(vb)
        assert self._own_scratch_encoder is not None
        assert self._opp_scratch_encoder is not None
        assert self._determinizer is not None

        t_start = time.perf_counter()
        if bool(vb.dones[env_idx]):
            return ACTION_WAIT

        s = vb.schema
        obs_root = vb.observations[env_idx, seat]
        mask_root = vb.masks[env_idx, seat]

        greedy_act, p_type, p_slot, p_tile, root_batch, next_hx, root_snapshot = (
            self._root_forward(obs_root, mask_root, env_idx=int(env_idx))
        )

        tmask = root_batch.type_mask[0]
        smask = root_batch.slot_mask[0]
        tlmask = root_batch.tile_mask[0]
        has_play = bool(tmask[ACTION_PLAY_CARD])
        has_ab = bool(tmask[ACTION_ABILITY_0] or tmask[ACTION_ABILITY_1])
        has_non_wait = has_play or has_ab
        play_open = int(obs_root[s.header["play_open_in_ticks"][0]])

        if not allow_search:
            ms = (time.perf_counter() - t_start) * 1000.0
            self.last_step_stats = SearchStepStats(
                False, 1, 0, greedy_act, greedy_act, False, ms, "search_disabled"
            )
            return greedy_act

        if not has_non_wait or (play_open > 0 and not has_ab):
            ms = (time.perf_counter() - t_start) * 1000.0
            self.last_step_stats = SearchStepStats(
                False, 1, 0, greedy_act, greedy_act, False, ms, "forced_wait"
            )
            return greedy_act

        play_prob = float(1.0 - p_type[ACTION_WAIT])
        elixir_scale = float(s.scales.get("elixir_scale", 10_000))
        raw_elixir = float(int(obs_root[s.header["elixir"][0]])) / elixir_scale
        pending_count = int(obs_root[s.header["pending_count"][0]])
        eff_elixir = float(
            int(obs_root[s.header["elixir"][0]]) - int(obs_root[s.header["elixir_reserved"][0]])
        ) / elixir_scale
        threat_hit = bool(self.config.trigger_on_threat and _has_threat_on_own_half(s, obs_root))
        at_max_elixir = (
            float(self.config.anti_stall_elixir) > 0.0
            and raw_elixir >= float(self.config.anti_stall_elixir)
            and pending_count == 0
            and has_play
        )
        suppress_wait = at_max_elixir and not (
            bool(self.config.anti_stall_allow_threat_hold)
            and threat_hit
            and greedy_act == ACTION_WAIT
            and raw_elixir < 9.95
        )
        trig = (
            (play_prob >= float(self.config.trigger_min_play_prob))
            or (eff_elixir >= float(self.config.trigger_min_elixir) and has_play)
            or threat_hit
            or suppress_wait
        )
        if not trig:
            ms = (time.perf_counter() - t_start) * 1000.0
            self.last_step_stats = SearchStepStats(
                False, 1, 0, greedy_act, greedy_act, False, ms, "below_trigger"
            )
            return greedy_act

        cands = extract_diverse_candidates(
            p_type,
            p_slot,
            p_tile,
            tmask,
            smask,
            tlmask,
            greedy_act,
            num_candidates=self.config.num_candidates,
            nms_tile_radius=self.config.nms_tile_radius,
            min_distinct_slots=self.config.min_distinct_slots,
            include_wait=(not suppress_wait),
        )
        n_cands = len(cands)
        if n_cands <= 1:
            chosen = cands[0][0]
            ms = (time.perf_counter() - t_start) * 1000.0
            self.last_step_stats = SearchStepStats(
                False,
                n_cands,
                0,
                chosen,
                greedy_act,
                (chosen != greedy_act),
                ms,
                "anti_stall_single_candidate" if suppress_wait else "single_candidate",
            )
            return chosen

        n_worlds = max(1, int(self.config.num_worlds))
        total_slots = n_worlds * n_cands
        scratch = self._ensure_scratch_vb(vb, total_slots)

        self._step_counter += 1
        seen_cards = SnapshotManager.enemy_seen(vb, env_idx, seat)
        unseen_slots = SnapshotManager.enemy_unseen_slots(vb, env_idx, seat)
        if self.config.fair_determinize and len(unseen_slots) > 0:
            w_cards, w_slots = self._determinizer.sample_worlds(
                seen_cards, unseen_slots, n_worlds, rng
            )
        else:
            w_cards, w_slots = None, None

        targets = list(range(total_slots))
        world_shuffles: list[int] = []
        world_seeds: list[int] = []
        flat_unseen_cards: list[list[str]] | None = [] if w_cards is not None else None
        flat_unseen_slots: list[list[int]] | None = [] if w_slots is not None else None

        base_s = int(self.config.reseed_base) + self._step_counter * 131
        for w in range(n_worlds):
            sh_w = base_s + w
            sd_w = base_s * 17 + w
            for _ in range(n_cands):
                world_shuffles.append(sh_w)
                world_seeds.append(sd_w)
                if flat_unseen_cards is not None and w_cards is not None:
                    flat_unseen_cards.append(w_cards[w])
                if flat_unseen_slots is not None and w_slots is not None:
                    flat_unseen_slots.append(w_slots[w])

        try:
            SnapshotManager.fork_fair_determinized(
                vb,
                int(env_idx),
                int(seat),
                scratch,
                targets,
                world_shuffles,
                world_seeds,
                unseen_cards=flat_unseen_cards,
                unseen_slots=flat_unseen_slots,
            )
        except Exception as exc:
            msg = str(exc)
            is_champion_err = "champion slots" in msg or "would change them" in msg
            is_inflight_err = "not dealt again" in msg or "has played" in msg
            if flat_unseen_cards is not None and (is_champion_err or is_inflight_err):
                retried = False
                if (
                    is_champion_err
                    and self._determinizer is not None
                    and any(
                        c in self._determinizer._champion_set
                        for wc in flat_unseen_cards
                        for c in wc
                    )
                ):
                    w_c2, w_s2 = self._determinizer.sample_worlds(
                        seen_cards, unseen_slots, n_worlds, rng, avoid_champions=True
                    )
                    if w_c2 is not None and w_s2 is not None:
                        flat_c2 = [w_c2[w] for w in range(n_worlds) for _ in range(n_cands)]
                        flat_s2 = [w_s2[w] for w in range(n_worlds) for _ in range(n_cands)]
                        try:
                            SnapshotManager.fork_fair_determinized(
                                vb,
                                int(env_idx),
                                int(seat),
                                scratch,
                                targets,
                                world_shuffles,
                                world_seeds,
                                unseen_cards=flat_c2,
                                unseen_slots=flat_s2,
                            )
                            retried = True
                        except Exception as exc2:
                            msg2 = str(exc2)
                            if not (
                                "champion slots" in msg2
                                or "would change them" in msg2
                                or "not dealt again" in msg2
                                or "has played" in msg2
                            ):
                                raise
                if not retried:
                    fallback_act = (
                        int(cands[0][0])
                        if (suppress_wait and int(greedy_act) == ACTION_WAIT)
                        else int(greedy_act)
                    )
                    ms = (time.perf_counter() - t_start) * 1000.0
                    self.last_step_stats = SearchStepStats(
                        False,
                        n_cands,
                        0,
                        fallback_act,
                        greedy_act,
                        (fallback_act != greedy_act),
                        ms,
                        (
                            "unseen_champion_fallback"
                            if is_champion_err
                            else "unseen_inflight_fallback"
                        ),
                    )
                    return fallback_act
            else:
                raise

        src_dt = max(1, int(vb.metadata.get("config", {}).get("decision_ticks", 5)))
        n_opp_steps = max(1, int(math.ceil(int(self.config.opp_reply_ticks) / src_dt)))
        n_fup_steps = max(1, int(math.ceil(int(self.config.followup_ticks) / src_dt)))
        n_settle_steps = max(1, int(math.ceil(int(self.config.settle_ticks) / src_dt)))
        opp_seat = 1 - int(seat)
        winner_col = scratch.schema.info["winner"]
        fault_col = scratch.schema.info["fault"]
        slot_terminal = np.zeros(total_slots, dtype=bool)
        slot_winner = np.zeros(total_slots, dtype=np.int32)
        slot_fault = np.zeros(total_slots, dtype=np.int32)

        def _latch_terminals() -> None:
            newly_done = (~slot_terminal) & scratch.dones[:total_slots].astype(bool)
            if np.any(newly_done):
                idxs = np.flatnonzero(newly_done)
                slot_terminal[idxs] = True
                slot_winner[idxs] = scratch.infos[idxs, winner_col]
                slot_fault[idxs] = scratch.infos[idxs, fault_col]

        # Stage 1: apply each candidate action on step 0, advance to opp reply horizon
        for step_i in range(n_opp_steps):
            scratch.actions[:] = ACTION_WAIT
            if step_i == 0:
                for w in range(n_worlds):
                    for k_i, (cand_a, _) in enumerate(cands):
                        scratch.actions[w * n_cands + k_i, seat] = int(cand_a)
            scratch.step()
            _latch_terminals()

        # Forward 1: batched opponent reply on surviving forks
        active_1 = np.flatnonzero(~slot_terminal)
        opp_acts = np.zeros(len(active_1), dtype=np.int32)
        if len(active_1) > 0:
            if (
                self._resolved_opp_reply_mode() == "heuristic"
                and self._opp_teacher is not None
            ):
                for idx_a, slot_i in enumerate(active_1):
                    opp_acts[idx_a] = int(
                        self._opp_teacher(
                            scratch.observations[slot_i, opp_seat],
                            scratch.masks[slot_i, opp_seat],
                            rng,
                        )
                    )
            else:
                self._opp_scratch_encoder.reset_trackers()
                enc_opp = self._opp_scratch_encoder.encode_batch(
                    scratch.observations[active_1, opp_seat],
                    scratch.masks[active_1, opp_seat],
                    stream_ids=active_1,
                )
                hx_opp = self.opp_model.init_hidden(len(active_1), self.device)
                with torch.no_grad():
                    dist_opp, _, _, _ = self.opp_model.forward_step(
                        enc_opp.to_torch(self.device), hx_opp, include_critic_full=False
                    )
                    opp_acts = (
                        self.opp_model.action_head.greedy(dist_opp)
                        .cpu()
                        .numpy()
                        .astype(np.int32)
                    )

        # Stage 2: apply opp reply at step 0, advance to followup horizon
        for step_i in range(n_fup_steps):
            scratch.actions[:] = ACTION_WAIT
            if step_i == 0 and len(active_1) > 0:
                scratch.actions[active_1, opp_seat] = opp_acts
            scratch.step()
            _latch_terminals()

        # Forward 2: batched own followup with seeded tracker snapshot & root next_hx
        active_2 = np.flatnonzero(~slot_terminal)
        hx_f2 = next_hx.detach().clone().expand(1, total_slots, -1).contiguous()
        fup_acts = np.zeros(len(active_2), dtype=np.int32)
        if len(active_2) > 0:
            self._own_scratch_encoder.seed_from_snapshot(active_2.tolist(), root_snapshot)
            enc_fup = self._own_scratch_encoder.encode_batch(
                scratch.observations[active_2, seat],
                scratch.masks[active_2, seat],
                stream_ids=active_2,
            )
            with torch.no_grad():
                dist_fup, _, _, next_hx_fup = self._forward_own_step(
                    enc_fup.to_torch(self.device), hx_f2[:, active_2]
                )
                fup_acts = (
                    self.model.action_head.greedy(dist_fup).cpu().numpy().astype(np.int32)
                )
            hx_f2[:, active_2] = next_hx_fup

        # Stage 3: apply own followup at step 0, advance pure Java settle horizon
        for step_i in range(n_settle_steps):
            scratch.actions[:] = ACTION_WAIT
            if step_i == 0 and len(active_2) > 0:
                scratch.actions[active_2, seat] = fup_acts
            scratch.step()
            _latch_terminals()

        # Forward 3: terminal outcomes + batched value-only leaf scoring
        leaf_scores = np.full(total_slots, np.nan, dtype=np.float64)
        for slot_i in range(total_slots):
            if slot_terminal[slot_i]:
                if int(slot_fault[slot_i]) != 0:
                    continue
                w_seat = int(slot_winner[slot_i])
                if w_seat == int(seat):
                    leaf_scores[slot_i] = 1.0
                elif w_seat == opp_seat:
                    leaf_scores[slot_i] = 0.0
                else:
                    leaf_scores[slot_i] = 0.5
            elif int(scratch.infos[slot_i, fault_col]) != 0:
                slot_terminal[slot_i] = True

        active_3 = np.flatnonzero(~slot_terminal)
        if len(active_3) > 0:
            enc_leaf = self._own_scratch_encoder.encode_batch(
                scratch.observations[active_3, seat],
                scratch.masks[active_3, seat],
                stream_ids=active_3,
            )
            with torch.no_grad():
                if self.config.use_value_only_leaf:
                    v_leaf, p_leaf, _ = self.model.forward_value_step(
                        enc_leaf.to_torch(self.device), hx_f2[:, active_3]
                    )
                else:
                    _, v_leaf, _, _ = self.model.forward_step(
                        enc_leaf.to_torch(self.device),
                        hx_f2[:, active_3],
                        include_critic_full=False,
                    )
                    p_leaf = self.model.last_p_win()
            v_np = v_leaf.detach().cpu().numpy().astype(np.float64)
            p_np = p_leaf.detach().cpu().numpy().astype(np.float64)
            leaf_scores[active_3] = self._score_leaves_from_tensors(v_np, p_np)

        # Aggregate across CRN determinized worlds + root prior tiebreaker
        score_mat = leaf_scores.reshape(n_worlds, n_cands)
        mean_vals = np.full(n_cands, np.nan, dtype=np.float64)
        tot_vals = np.full(n_cands, -1e18, dtype=np.float64)
        for k_i, (_, root_prob) in enumerate(cands):
            col_vals = score_mat[:, k_i]
            valid_vals = col_vals[~np.isnan(col_vals)]
            if valid_vals.size > 0:
                mv = float(valid_vals.mean())
                mean_vals[k_i] = mv
                tot_vals[k_i] = mv + float(self.config.prior_weight) * float(root_prob)

        greedy_k: int | None = None
        for k_i, (cand_a, _) in enumerate(cands):
            if int(cand_a) == int(greedy_act) and not np.isnan(mean_vals[k_i]):
                greedy_k = k_i
                break

        best_act = (
            int(cands[0][0])
            if (suppress_wait and int(greedy_act) == ACTION_WAIT)
            else int(greedy_act)
        )
        best_score = -1e18
        for k_i, (cand_a, _) in enumerate(cands):
            if np.isnan(mean_vals[k_i]):
                continue
            if greedy_k is not None and k_i != greedy_k:
                req_margin = float(self.config.min_override_margin)
                if (
                    int(cand_a) == ACTION_WAIT
                    and int(greedy_act) != ACTION_WAIT
                    and raw_elixir >= float(self.config.wait_penalty_elixir)
                ):
                    req_margin = max(req_margin, float(self.config.wait_override_margin))
                if float(mean_vals[k_i]) - float(mean_vals[greedy_k]) < req_margin:
                    continue
            if float(tot_vals[k_i]) > best_score:
                best_score = float(tot_vals[k_i])
                best_act = int(cand_a)

        ms = (time.perf_counter() - t_start) * 1000.0
        self.last_step_stats = SearchStepStats(
            triggered=True,
            num_candidates=n_cands,
            num_worlds=n_worlds,
            chosen_action=best_act,
            root_greedy_action=greedy_act,
            changed_action=(best_act != greedy_act),
            decision_ms=ms,
            reason="search_complete",
        )
        return best_act
