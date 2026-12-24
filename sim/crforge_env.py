"""Vectorized RL environment wrapper over crforge's VectorBattle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from crforge_env import LadderConfig, SideSetup, VectorBattle
from crforge_env.schema import Schema

from features.card_stats import CardStatsTable

from .action_space import (
    ACTION_WAIT,
    ARENA_COLS,
    FIRST_ABILITY_ACTION,
    HAND_SLOTS,
    NUM_TILES,
    FactorizedActionSpace,
)
from .crforge_snapshot import default_arena
from .deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, DeckSpec
from .delay_wrapper import DelayWrapperConfig, ExtraDelayBuffer
from .jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@dataclass(frozen=True)
class EnvConfig:
    """Configuration for vectorized crforge RL training and evaluation."""

    num_envs: int = 16
    threads: int = 4
    decision_ticks: int = 5
    fast_chain_ticks: int = 1
    max_fast_chain: int = 3
    level: int = 11
    tower_level: int = 11
    max_ticks: int | None = None
    arena: str | None = None
    fields: bool = False
    inactivity_limit_seconds: float = 15.0
    inactivity_mode: str = "penalty"  # "none" | "penalty" | "force_action" | "both"
    force_opening_play: bool = False
    opening_trigger_elixir: float = 9.5
    opening_cycle_max_cost: int = 3
    high_elixir_wait_min_elixir: float = 9.7
    high_elixir_wait_empty_board_min_elixir: float = 9.7
    ability_retrigger_min_ticks: int = 40
    early_heavy_open_max_elixir: float = 9.5
    delay: DelayWrapperConfig = field(default_factory=DelayWrapperConfig)
    jvm_heap: str = "2g"
    seed: int = 42
    install: str | Path | None = None
    tables: str | Path | None = None


@dataclass(frozen=True)
class StepResult:
    """Outputs produced by one vectorized environment step."""

    observations: np.ndarray  # (N, 2, seat_ints) int32
    masks: np.ndarray  # (N, 2, 2307) uint8
    rewards: np.ndarray  # (N, 2) float32 raw terminal rewards from crforge
    dones: np.ndarray  # (N,) bool
    valid_mask: np.ndarray  # (N,) bool (False when step skipped actions to process autoreset)
    truncated: np.ndarray  # (N,) bool
    faults: np.ndarray  # (N,) int32 fault code (0 = none)
    reset_flags: np.ndarray  # (N,) bool (True on fresh episode tick-0 emitted by autoreset)
    elixir_leaked: np.ndarray  # (N, 2) float32 whole elixir leaked during this step
    inactivity_stall: np.ndarray  # (N, 2) bool
    forced_action: np.ndarray  # (N, 2) bool
    dt_ticks: int
    delay_pending: np.ndarray  # (N, 2, 12) float32
    infos: np.ndarray  # (N, info_ints) int32
    high_elixir_wait: np.ndarray | None = None  # (N, 2) float32
    ab_retrigger: np.ndarray | None = None  # (N, 2) float32
    early_heavy_open: np.ndarray | None = None  # (N, 2) float32
    unilateral_elixir_leaked: np.ndarray | None = None  # (N, 2) float32


class CrforgeVecEnv:
    """CTDE-ready vectorized environment wrapping `VectorBattle` with leak/stall tracking."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config = config or EnvConfig()
        if self.config.inactivity_mode not in ("none", "penalty", "force_action", "both"):
            raise ValueError(f"Unsupported inactivity_mode: {self.config.inactivity_mode!r}")

        ensure_java_home()
        inst, tbl = resolve_crforge_paths(self.config.install, self.config.tables)
        self.install_dir = inst
        self.tables_dir = tbl
        arena = default_arena(tbl) if self.config.arena == "auto" else self.config.arena
        self.vb_decision_ticks = (
            int(self.config.fast_chain_ticks)
            if 0 < int(self.config.fast_chain_ticks) < int(self.config.decision_ticks)
            else int(self.config.decision_ticks)
        )
        self.fast_chain_enabled = self.vb_decision_ticks < int(self.config.decision_ticks)

        ladder_max_ticks = (
            0
            if (self.config.max_ticks is None or int(self.config.max_ticks) <= 0)
            else int(self.config.max_ticks)
        )
        self.vb = VectorBattle(
            self.config.num_envs,
            self.config.threads,
            install=inst,
            tables=tbl,
            config=LadderConfig(
                decision_ticks=self.vb_decision_ticks,
                level=self.config.level,
                tower_level=self.config.tower_level,
                max_ticks=ladder_max_ticks,
                arena=arena,
            ),
            fields=self.config.fields,
            jvm_args=default_jvm_args(self.config.jvm_heap),
        )
        self.schema: Schema = self.vb.schema
        self.num_envs = self.config.num_envs
        self.action_space = FactorizedActionSpace.from_schema(self.schema)
        self.rng = np.random.default_rng(self.config.seed)
        delay_cfg = DelayWrapperConfig(
            enabled=self.config.delay.enabled,
            min_ticks=self.config.delay.min_ticks,
            max_ticks=self.config.delay.max_ticks,
            decision_ticks=self.vb_decision_ticks,
        )
        self.delay_buffer = ExtraDelayBuffer(
            self.num_envs,
            delay_cfg,
            action_space=self.action_space,
            seed=self.config.seed + 10_000,
        )

        self._elixir_scale = float(self.schema.scales.get("elixir_scale", 10_000))
        self._tile_units = float(self.schema.scales.get("tile_units", 1000))
        self._tick_idx = self.schema.header["tick"][0]
        self._elixir_idx = self.schema.header["elixir"][0]
        self._pending_count_idx = self.schema.header["pending_count"][0]
        self._full_bar_ms_idx = self.schema.header["full_bar_ms"][0]
        self._play_open_idx = self.schema.header["play_open_in_ticks"][0]
        self._hand_card_idx = self.schema.header["hand_card"][0]
        self._hand_cost_idx = self.schema.header["hand_cost"][0]
        self._hand_pending_idx = self.schema.header["hand_pending"][0]
        self._ab_unit_idx = np.asarray(self.schema.header["ability_unit"], dtype=np.int64)
        self._ab_cmd_idx = np.asarray(self.schema.header["ability_command_ticks"], dtype=np.int64)
        self._ab_slots = min(self.schema.ability_slots, len(self._ab_unit_idx))
        self._last_ab_tick = np.full((self.num_envs, 2, 2), -10_000, dtype=np.int32)
        self._last_ab_unit = np.full((self.num_envs, 2, 2), -1, dtype=np.int32)
        self._ent_count_idx = self.schema.header["entity_count"][0]
        self._ent_start = self.schema.header_ints
        self._ent_ints = self.schema.entity_ints
        self._max_ent = self.schema.max_entities
        self._ent_kind_off = self.schema.entity["kind"]
        self._ent_flags_off = self.schema.entity["flags"]
        self._kind_tower = self.schema.kinds["tower"]
        self._flag_alive = self.schema.flags["alive"]
        self._tower_hp_pairs = tuple(
            (self.schema.header[hp_k][0], self.schema.header[max_k][0])
            for hp_k, max_k in (
                ("own_left_hp", "own_left_max_hp"),
                ("own_right_hp", "own_right_max_hp"),
                ("own_king_hp", "own_king_max_hp"),
                ("enemy_left_hp", "enemy_left_max_hp"),
                ("enemy_right_hp", "enemy_right_max_hp"),
                ("enemy_king_hp", "enemy_king_max_hp"),
            )
        )
        self._winner_idx = self.schema.info["winner"]
        self._fault_idx = self.schema.info["fault"]
        self._reset_idx = self.schema.info["reset"]
        self._truncated_idx = self.schema.info["truncated"]

        self._resetting = np.zeros(self.num_envs, dtype=bool)
        self._stall_decisions = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._prev_elixir = np.zeros((self.num_envs, 2), dtype=np.float32)
        self._prev_full_bar_ms = np.full((self.num_envs, 2), 28_000.0, dtype=np.float32)
        self._prev_play_open = np.zeros((self.num_envs, 2), dtype=np.int32)
        self._closed = False
        self.env_decks0: list[list[str]] = [[] for _ in range(self.num_envs)]
        self.env_decks1: list[list[str]] = [[] for _ in range(self.num_envs)]
        self.env_slots0: list[list[int]] = [[0] * 8 for _ in range(self.num_envs)]
        self.env_slots1: list[list[int]] = [[0] * 8 for _ in range(self.num_envs)]
        self.env_towers0: list[str] = ["King_PrincessTowers"] * self.num_envs
        self.env_towers1: list[str] = ["King_PrincessTowers"] * self.num_envs
        self._pending_env_resets: dict[
            int,
            tuple[
                list[str],
                list[str],
                list[int],
                list[int],
                SideSetup | None,
                SideSetup | None,
            ],
        ] = {}

        self._episode_counter = np.zeros(self.num_envs, dtype=np.int64)
        self._opening_starter = np.zeros(self.num_envs, dtype=np.int32)
        self._force_opening_play = bool(self.config.force_opening_play)
        self._opening_done = np.ones(self.num_envs, dtype=bool)
        self._using_effective_masks = False
        self._effective_masks = np.zeros(
            (self.num_envs, 2, self.action_space.total_actions), dtype=np.uint8
        )
        self._build_opening_metadata()

        decisions_per_sec = 20.0 / float(max(1, self.vb_decision_ticks))
        self._stall_threshold = max(
            1, int(round(self.config.inactivity_limit_seconds * decisions_per_sec))
        )

    @property
    def vocab_names(self) -> list[str]:
        return self.vb.vocabulary

    @property
    def vocabulary_size(self) -> int:
        return self.vb.vocabulary_size

    @property
    def observations(self) -> np.ndarray:
        return self.vb.observations

    @property
    def masks(self) -> np.ndarray:
        return self._effective_masks if self._using_effective_masks else self.vb.masks

    @property
    def resetting(self) -> np.ndarray:
        return self._resetting

    @property
    def opening_starter(self) -> np.ndarray:
        return self._opening_starter

    @property
    def opening_done(self) -> np.ndarray:
        return self._opening_done

    def _build_opening_metadata(self) -> None:
        """Precompute card classifications and tower-aimed spell masks for forced openings."""
        vocab = self.vb.vocabulary
        n_vocab = len(vocab)
        card_types = self.vb.card_types()
        unit_facts = self.vb.unit_facts()
        spell_facts = self.vb.spell_facts()
        card_stats = CardStatsTable(self.tables_dir)

        self._opening_threat_vocab = np.zeros(n_vocab, dtype=bool)
        self._opening_blocked_vocab = np.zeros(n_vocab, dtype=bool)
        self._is_spell_vocab = np.zeros(n_vocab, dtype=bool)
        self._has_ability_vocab = np.zeros(n_vocab, dtype=bool)
        self._is_cycle_vocab = np.zeros(n_vocab, dtype=bool)
        self._opening_spell_tile_masks: dict[int, tuple[np.ndarray, bool]] = {}

        grid_r, grid_c = np.divmod(np.arange(NUM_TILES, dtype=np.float32), ARENA_COLS)
        dist_l = np.hypot(grid_r - 25.5, grid_c - 3.5)
        dist_r = np.hypot(grid_r - 25.5, grid_c - 14.5)
        dist_k = np.hypot(grid_r - 29.0, grid_c - 9.0)
        roll_mask = ((grid_r >= 13.0) & (grid_r <= 15.0)) & (
            ((grid_c >= 1.0) & (grid_c <= 6.0)) | ((grid_c >= 11.0) & (grid_c <= 16.0))
        )
        enemy_spell_mask = ((dist_l <= 3.5) | (dist_r <= 3.5)) & (dist_k > 3.0)

        for cid, name in enumerate(vocab):
            ct = card_types.get(cid, "")
            u = unit_facts.get(cid)
            sp = spell_facts.get(cid)
            stats_row = card_stats.stats_for_name(name)
            elixir_cost_int = int(round(float(stats_row[0]) * 10.0))
            has_ab = float(stats_row[21]) > 0.5
            self._has_ability_vocab[cid] = has_ab
            if ct != "spell" and elixir_cost_int <= 2:
                self._is_cycle_vocab[cid] = True
            if ct == "spell":
                self._is_spell_vocab[cid] = True
                if name in ("Clone", "Mirror"):
                    self._opening_blocked_vocab[cid] = True
                    continue
                self._opening_threat_vocab[cid] = True
                if sp is not None and sp.roll > 0:
                    self._opening_spell_tile_masks[cid] = (roll_mask, True)
                elif sp is not None:
                    r_tiles = max(1.5, float(sp.radius) / self._tile_units)
                    hits_princess = (dist_l <= r_tiles) | (dist_r <= r_tiles)
                    safe_king = dist_k > (r_tiles + 1.5)
                    t_mask = hits_princess & safe_king
                    if not np.any(t_mask):
                        t_mask = hits_princess
                    if np.any(t_mask):
                        self._opening_spell_tile_masks[cid] = (t_mask, False)
                else:
                    self._opening_spell_tile_masks[cid] = (enemy_spell_mask, False)
            elif ct == "building":
                is_off = u is not None and (not u.building or u.range >= 10_500)
                self._opening_threat_vocab[cid] = is_off
                self._opening_blocked_vocab[cid] = not is_off
            elif ct == "troop":
                spawn_count = int(round(float(card_stats.stats_for_name(name)[22]) * 10.0))
                is_threat = (
                    u is None
                    or u.hitpoints >= 220
                    or u.range >= 4000
                    or (u.hitpoints >= 200 and spawn_count >= 2)
                )
                self._opening_threat_vocab[cid] = is_threat

    def set_force_opening_play(self, enabled: bool) -> None:
        """Dynamically enable or disable forced opening play masks."""
        self._force_opening_play = bool(enabled)
        if not self._force_opening_play:
            self._opening_done[:] = True
            self._using_effective_masks = False

    def _init_opening_envs(self, env_mask: np.ndarray | None = None) -> None:
        indices = range(self.num_envs) if env_mask is None else np.flatnonzero(env_mask)
        for i in indices:
            self._opening_starter[i] = int(((i // 2) + int(self._episode_counter[i])) % 2)
            self._episode_counter[i] += 1
            self._opening_done[i] = not self._force_opening_play

    def _refresh_effective_masks(self) -> None:
        if not self._force_opening_play or not bool(
            np.any((~self._opening_done) & (~self._resetting))
        ):
            self._using_effective_masks = False
            return

        self._effective_masks[:] = self.vb.masks
        self._using_effective_masks = True
        obs = self.vb.observations
        n_vocab = len(self._opening_threat_vocab)
        enemy_half_start = 17 * ARENA_COLS

        for i in range(self.num_envs):
            if self._opening_done[i] or self._resetting[i]:
                continue
            obs_i = obs[i]
            tick_i = int(obs_i[0, self._tick_idx])
            tower_damaged = any(
                int(obs_i[0, hp_idx]) < int(obs_i[0, max_idx])
                for hp_idx, max_idx in self._tower_hp_pairs
            )
            if tick_i >= 1200 or tower_damaged:
                self._opening_done[i] = True
                continue

            s = int(self._opening_starter[i])
            ns = 1 - s
            elix_ns = float(obs_i[ns, self._elixir_idx]) / self._elixir_scale
            if elix_ns < 9.8:
                self._effective_masks[i, ns, 1:] = 0
                self._effective_masks[i, ns, 0] = 1

            if int(obs_i[s, self._play_open_idx]) > 0:
                continue

            elix_s = float(obs_i[s, self._elixir_idx]) / self._elixir_scale
            can_force = (
                elix_s >= float(self.config.opening_trigger_elixir)
                and int(obs_i[s, self._pending_count_idx]) == 0
                and int(obs_i[s, self._play_open_idx]) == 0
            )

            cids = [int(obs_i[s, self._hand_card_idx + sl]) for sl in range(HAND_SLOTS)]
            costs = [int(obs_i[s, self._hand_cost_idx + sl]) for sl in range(HAND_SLOTS)]
            pends = [int(obs_i[s, self._hand_pending_idx + sl]) for sl in range(HAND_SLOTS)]

            is_threat = [
                (0 <= cids[sl] < n_vocab) and bool(self._opening_threat_vocab[cids[sl]])
                for sl in range(HAND_SLOTS)
            ]
            is_blocked = [
                (0 <= cids[sl] < n_vocab) and bool(self._opening_blocked_vocab[cids[sl]])
                for sl in range(HAND_SLOTS)
            ]

            slot_tiles: list[np.ndarray] = []
            for sl in range(HAND_SLOTS):
                raw_sl = self.vb.masks[i, s, 1 + sl * NUM_TILES : 1 + (sl + 1) * NUM_TILES].astype(
                    bool
                )
                if is_threat[sl] and np.any(raw_sl) and cids[sl] in self._opening_spell_tile_masks:
                    sp_mask, is_roll = self._opening_spell_tile_masks[cids[sl]]
                    if is_roll or bool(np.any(raw_sl[enemy_half_start:])):
                        restricted = raw_sl & sp_mask
                        if np.any(restricted):
                            raw_sl = restricted
                slot_tiles.append(raw_sl)

            legal_raw = [np.any(slot_tiles[sl]) and pends[sl] == 0 for sl in range(HAND_SLOTS)]
            legal_threats = [sl for sl in range(HAND_SLOTS) if is_threat[sl] and legal_raw[sl]]
            any_threat_hand = any(is_threat)

            eff_s = np.zeros(self.action_space.total_actions, dtype=np.uint8)
            if can_force:
                chosen: list[int] = legal_threats
                if not chosen:
                    non_blocked_legal = [
                        sl for sl in range(HAND_SLOTS) if legal_raw[sl] and not is_blocked[sl]
                    ]
                    pool = non_blocked_legal or [sl for sl in range(HAND_SLOTS) if legal_raw[sl]]
                    if pool:
                        min_cost = min(costs[sl] for sl in pool)
                        chosen = [sl for sl in pool if costs[sl] == min_cost]
                if chosen:
                    for sl in chosen:
                        eff_s[1 + sl * NUM_TILES : 1 + (sl + 1) * NUM_TILES] = slot_tiles[sl]
                    eff_s[0] = 0
                else:
                    eff_s[0] = 1
            else:
                eff_s[0] = 1
                cycle_cap = int(self.config.opening_cycle_max_cost)
                for sl in range(HAND_SLOTS):
                    if not legal_raw[sl] or is_blocked[sl]:
                        continue
                    if is_threat[sl] if any_threat_hand else (costs[sl] <= cycle_cap):
                        eff_s[1 + sl * NUM_TILES : 1 + (sl + 1) * NUM_TILES] = slot_tiles[sl]
                if not any_threat_hand and not np.any(eff_s[1:]):
                    non_blocked_legal = [
                        sl for sl in range(HAND_SLOTS) if legal_raw[sl] and not is_blocked[sl]
                    ]
                    if non_blocked_legal:
                        min_cost = min(costs[sl] for sl in non_blocked_legal)
                        for sl in non_blocked_legal:
                            if costs[sl] == min_cost:
                                eff_s[1 + sl * NUM_TILES : 1 + (sl + 1) * NUM_TILES] = slot_tiles[
                                    sl
                                ]

            self._effective_masks[i, s] = eff_s

        self._using_effective_masks = bool(np.any((~self._opening_done) & (~self._resetting)))

    def _sync_prev_state(self, env_mask: np.ndarray | None = None) -> None:
        obs = self.vb.observations
        if env_mask is None:
            self._prev_elixir[:] = (
                obs[:, :, self._elixir_idx].astype(np.float32) / self._elixir_scale
            )
            self._prev_full_bar_ms[:] = np.maximum(1.0, obs[:, :, self._full_bar_ms_idx])
            self._prev_play_open[:] = obs[:, :, self._play_open_idx]
        else:
            m = np.asarray(env_mask, dtype=bool)
            if np.any(m):
                self._prev_elixir[m] = (
                    obs[m, :, self._elixir_idx].astype(np.float32) / self._elixir_scale
                )
                self._prev_full_bar_ms[m] = np.maximum(1.0, obs[m, :, self._full_bar_ms_idx])
                self._prev_play_open[m] = obs[m, :, self._play_open_idx]
                self._stall_decisions[m] = 0

    def _is_board_empty(self, obs_row: np.ndarray) -> bool:
        """Return True if no alive non-tower entities are currently on the arena."""
        n_ent = int(obs_row[self._ent_count_idx])
        if n_ent <= 0:
            return True
        rows = obs_row[
            self._ent_start : self._ent_start + min(n_ent, self._max_ent) * self._ent_ints
        ].reshape(-1, self._ent_ints)
        return not bool(
            np.any(
                (rows[:, self._ent_kind_off] != self._kind_tower)
                & ((rows[:, self._ent_flags_off] & self._flag_alive) != 0)
            )
        )

    def set_pending_env_decks(
        self,
        env_idx: int,
        deck0: Sequence[str],
        deck1: Sequence[str],
        *,
        slots0: Sequence[int] | None = None,
        slots1: Sequence[int] | None = None,
        setup0: SideSetup | None = None,
        setup1: SideSetup | None = None,
    ) -> None:
        """Queue a per-environment deck/slot/tower override for the next autoreset."""
        idx = int(env_idx)
        if not (0 <= idx < self.num_envs):
            raise ValueError(f"env_idx out of range [0, {self.num_envs}): {idx}")
        s0 = [int(v) for v in slots0] if slots0 is not None else [0] * 8
        s1 = [int(v) for v in slots1] if slots1 is not None else [0] * 8
        self._pending_env_resets[idx] = (list(deck0), list(deck1), s0, s1, setup0, setup1)

    def set_pending_opponent_deck(
        self,
        env_idx: int,
        own_seat: int,
        own_deck: DeckSpec,
        opp_deck: DeckSpec,
    ) -> None:
        """Queue a per-environment opponent deck override mapped by `own_seat` (0 or 1)."""
        if int(own_seat) == 0:
            self.set_pending_env_decks(
                env_idx,
                own_deck.cards,
                opp_deck.cards,
                slots0=own_deck.slots,
                slots1=opp_deck.slots,
                setup0=SideSetup(towers=own_deck.tower_troop),
                setup1=SideSetup(towers=opp_deck.tower_troop),
            )
        else:
            self.set_pending_env_decks(
                env_idx,
                opp_deck.cards,
                own_deck.cards,
                slots0=opp_deck.slots,
                slots1=own_deck.slots,
                setup0=SideSetup(towers=opp_deck.tower_troop),
                setup1=SideSetup(towers=own_deck.tower_troop),
            )

    def _to_java_side_setup(self, setup: SideSetup | None):
        if setup is None:
            return None
        import jpype
        from crforge_env import _jvm

        config = (self.vb.metadata or {}).get("config")
        if config is None:
            return None
        side_setup = _jvm.java_class("org.crforge.env.SideSetup")
        princess = str(
            _jvm.java_class("org.crforge.core.battle.unit.Standard1v1Battle").PRINCESS_TOWERS
        )
        levels = (
            [int(config["level"])] * self.schema.deck_size
            if setup.card_levels is None
            else [int(level) for level in setup.card_levels]
        )
        tower_level = int(config["tower_level"])
        return side_setup(
            princess if setup.towers is None else str(setup.towers),
            tower_level if setup.king_level is None else int(setup.king_level),
            tower_level if setup.tower_level is None else int(setup.tower_level),
            jpype.JArray(jpype.JInt)(levels),
        )

    def _apply_env_deck_reset(
        self,
        env_idx: int,
        deck0: list[str],
        deck1: list[str],
        slots0: list[int],
        slots1: list[int],
        setup0: SideSetup | None,
        setup1: SideSetup | None,
    ) -> None:
        self.env_decks0[env_idx] = list(deck0)
        self.env_decks1[env_idx] = list(deck1)
        self.env_slots0[env_idx] = [int(v) for v in slots0]
        self.env_slots1[env_idx] = [int(v) for v in slots1]
        self.env_towers0[env_idx] = (
            str(getattr(setup0, "towers", "King_PrincessTowers") or "King_PrincessTowers")
            if setup0 is not None
            else "King_PrincessTowers"
        )
        self.env_towers1[env_idx] = (
            str(getattr(setup1, "towers", "King_PrincessTowers") or "King_PrincessTowers")
            if setup1 is not None
            else "King_PrincessTowers"
        )
        if (
            getattr(self.vb, "engine", "") == "ladder"
            and hasattr(self.vb, "_env")
            and hasattr(self.vb._env, "env")
        ):
            import jpype

            j_env = self.vb._env.env(int(env_idx))
            arrays_cls = jpype.JClass("java.util.Arrays")
            j_d0 = arrays_cls.asList(jpype.JArray(jpype.JString)(deck0))
            j_d1 = arrays_cls.asList(jpype.JArray(jpype.JString)(deck1))
            j_s0 = jpype.JArray(jpype.JInt)([int(x) for x in slots0])
            j_s1 = jpype.JArray(jpype.JInt)([int(x) for x in slots1])
            j_st0 = self._to_java_side_setup(setup0)
            j_st1 = self._to_java_side_setup(setup1)
            seed = int(self.rng.integers(1, 2**31 - 1))
            j_env.reset(seed, j_d0, j_d1, j_s0, j_s1, j_st0, j_st1)
            self.vb.dones[env_idx] = 1 if bool(j_env.done()) else 0
        self._last_ab_tick[env_idx].fill(-10_000)
        self._last_ab_unit[env_idx].fill(-1)

    def reset(
        self,
        seeds: Sequence[int],
        deck0: Sequence[str] | Sequence[Sequence[str]],
        deck1: Sequence[str] | Sequence[Sequence[str]],
        slots0: Sequence[int] | Sequence[Sequence[int]] | None = None,
        slots1: Sequence[int] | Sequence[Sequence[int]] | None = None,
        setup0: SideSetup | Sequence[SideSetup | None] | None = None,
        setup1: SideSetup | Sequence[SideSetup | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reset all environments with explicit decks, slot flags, and optional setups."""
        self._pending_env_resets.clear()
        self.vb.reset(
            seeds, deck0, deck1, slots0=slots0, slots1=slots1, setup0=setup0, setup1=setup1
        )
        self._record_env_lineups(deck0, deck1, slots0, slots1, setup0, setup1)
        self._resetting.fill(False)
        self._stall_decisions.fill(0)
        self._last_ab_tick.fill(-10_000)
        self._last_ab_unit.fill(-1)
        self.delay_buffer.reset_all()
        self._sync_prev_state()
        self._init_opening_envs(None)
        self._refresh_effective_masks()
        return self.vb.observations, self.masks

    def _record_env_lineups(
        self,
        deck0: Sequence[str] | Sequence[Sequence[str]],
        deck1: Sequence[str] | Sequence[Sequence[str]],
        slots0: Sequence[int] | Sequence[Sequence[int]] | None,
        slots1: Sequence[int] | Sequence[Sequence[int]] | None,
        setup0: SideSetup | Sequence[SideSetup | None] | None,
        setup1: SideSetup | Sequence[SideSetup | None] | None,
    ) -> None:
        def _expand_decks(d: Sequence[str] | Sequence[Sequence[str]]) -> list[list[str]]:
            if len(d) > 0 and isinstance(d[0], (list, tuple)):
                return [list(x) for x in d]  # type: ignore[arg-type]
            return [list(d) for _ in range(self.num_envs)]  # type: ignore[arg-type]

        def _expand_slots(sl: Sequence[int] | Sequence[Sequence[int]] | None) -> list[list[int]]:
            if sl is None:
                return [[0] * 8 for _ in range(self.num_envs)]
            if len(sl) > 0 and isinstance(sl[0], (list, tuple)):
                return [[int(v) for v in x] for x in sl]  # type: ignore[union-attr]
            return [[int(v) for v in sl] for _ in range(self.num_envs)]  # type: ignore[arg-type]

        def _expand_towers(st: SideSetup | Sequence[SideSetup | None] | None) -> list[str]:
            if st is None:
                return ["King_PrincessTowers"] * self.num_envs
            if isinstance(st, SideSetup):
                t_name = str(getattr(st, "towers", "King_PrincessTowers") or "King_PrincessTowers")
                return [t_name] * self.num_envs
            out: list[str] = []
            for item in st:
                t_name = (
                    str(getattr(item, "towers", "King_PrincessTowers") or "King_PrincessTowers")
                    if item is not None
                    else "King_PrincessTowers"
                )
                out.append(t_name)
            return out

        self.env_decks0 = _expand_decks(deck0)
        self.env_decks1 = _expand_decks(deck1)
        self.env_slots0 = _expand_slots(slots0)
        self.env_slots1 = _expand_slots(slots1)
        self.env_towers0 = _expand_towers(setup0)
        self.env_towers1 = _expand_towers(setup1)

    def reset_from_pool(
        self,
        seed: int | None = None,
        own_deck: DeckSpec = HOG_26_EQ,
        opp_decks: Sequence[DeckSpec] = META_OPPONENT_DECKS,
        *,
        mirror_prob: float = 0.0,
        swap_seats_odd: bool = True,
        opp_deck_overrides: Sequence[DeckSpec | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reset environments pairing `own_deck` against sampled opponents from `opp_decks`.

        Returns `(observations, masks, own_seat_per_env)` where `own_seat_per_env` is `(N,)` int32.
        """
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        seeds = [int(x) for x in rng.integers(1, 2**31 - 1, size=self.num_envs)]
        deck0: list[list[str]] = []
        deck1: list[list[str]] = []
        slots0: list[list[int]] = []
        slots1: list[list[int]] = []
        setup0: list[SideSetup] = []
        setup1: list[SideSetup] = []
        own_seats = np.zeros(self.num_envs, dtype=np.int32)

        opp_perm = rng.permutation(len(opp_decks)) if len(opp_decks) > 0 else None
        for i in range(self.num_envs):
            override = (
                opp_deck_overrides[i]
                if (opp_deck_overrides is not None and i < len(opp_deck_overrides))
                else None
            )
            if override is not None:
                opp = override
            elif opp_perm is None or rng.random() < mirror_prob:
                opp = own_deck
            else:
                opp = opp_decks[int(opp_perm[i % len(opp_decks)])]
            own_seat = (i % 2) if swap_seats_odd else 0
            own_seats[i] = own_seat
            if own_seat == 0:
                d0, s0, t0 = own_deck.cards, own_deck.slots, own_deck.tower_troop
                d1, s1, t1 = opp.cards, opp.slots, opp.tower_troop
            else:
                d0, s0, t0 = opp.cards, opp.slots, opp.tower_troop
                d1, s1, t1 = own_deck.cards, own_deck.slots, own_deck.tower_troop
            deck0.append(list(d0))
            deck1.append(list(d1))
            slots0.append(list(s0))
            slots1.append(list(s1))
            setup0.append(SideSetup(towers=t0))
            setup1.append(SideSetup(towers=t1))

        obs, masks = self.reset(
            seeds, deck0, deck1, slots0=slots0, slots1=slots1, setup0=setup0, setup1=setup1
        )
        return obs, masks, own_seats

    def step(self, actions: np.ndarray) -> StepResult:
        """Step all environments one decision, enforcing delay buffer & inactivity safeguard."""
        raw_actions = np.asarray(actions, dtype=np.int32).reshape(self.num_envs, 2).copy()
        valid_mask = ~self._resetting
        obs_before = self.vb.observations
        masks_before = self.vb.masks
        eff_masks_before = self.masks

        # 1. Forced opening enforcement & optional inactivity safeguard
        inactivity_stall = np.zeros((self.num_envs, 2), dtype=bool)
        forced_action = np.zeros((self.num_envs, 2), dtype=bool)

        if self._force_opening_play:
            force_elix_thr = min(9.90, float(self.config.opening_trigger_elixir) + 0.30)
            for i in np.flatnonzero(valid_mask & (~self._opening_done)):
                for seat in (0, 1):
                    eff = eff_masks_before[i, seat]
                    act_is = int(raw_actions[i, seat])
                    elix_s = float(obs_before[i, seat, self._elixir_idx]) / self._elixir_scale
                    if act_is == ACTION_WAIT:
                        if eff[ACTION_WAIT] == 0 and elix_s >= force_elix_thr:
                            legal = np.flatnonzero(eff)
                            if len(legal) > 0:
                                raw_actions[i, seat] = int(self.rng.choice(legal))
                                forced_action[i, seat] = True
                    elif not (0 <= act_is < len(eff) and eff[act_is] > 0):
                        if eff[ACTION_WAIT] > 0:
                            raw_actions[i, seat] = ACTION_WAIT
                        else:
                            legal = np.flatnonzero(eff)
                            raw_actions[i, seat] = (
                                int(self.rng.choice(legal)) if len(legal) > 0 else ACTION_WAIT
                            )
                        forced_action[i, seat] = True

        at_max_elixir = (
            (obs_before[:, :, self._elixir_idx] >= 99_500)
            & (obs_before[:, :, self._pending_count_idx] == 0)
            & (obs_before[:, :, self._play_open_idx] == 0)
        )
        waiting = raw_actions == ACTION_WAIT
        stalling_now = valid_mask[:, None] & at_max_elixir & waiting
        self._stall_decisions = np.where(stalling_now, self._stall_decisions + 1, 0)

        if self.config.inactivity_mode != "none":
            inactivity_stall = valid_mask[:, None] & (
                self._stall_decisions >= self._stall_threshold
            )
            if self.config.inactivity_mode in ("force_action", "both") and np.any(
                inactivity_stall
            ):
                for i, seat in zip(*np.nonzero(inactivity_stall), strict=True):
                    legal_non_wait = np.flatnonzero(eff_masks_before[i, seat, 1:]) + 1
                    if len(legal_non_wait) > 0:
                        raw_actions[i, seat] = int(self.rng.choice(legal_non_wait))
                        forced_action[i, seat] = True
                        self._stall_decisions[i, seat] = 0

        high_elixir_wait = np.zeros((self.num_envs, 2), dtype=np.float32)
        hew_weight = float(self.vb_decision_ticks) / 10.0
        hew_min_raw = int(
            round(float(self.config.high_elixir_wait_min_elixir) * self._elixir_scale)
        )
        hew_empty_raw = int(
            round(
                max(
                    float(self.config.high_elixir_wait_min_elixir),
                    float(self.config.high_elixir_wait_empty_board_min_elixir),
                )
                * self._elixir_scale
            )
        )
        for i in np.flatnonzero(valid_mask & self._opening_done):
            for seat in (0, 1):
                if raw_actions[i, seat] != ACTION_WAIT:
                    continue
                thr_raw = (
                    hew_empty_raw
                    if (hew_empty_raw > hew_min_raw and self._is_board_empty(obs_before[i, seat]))
                    else hew_min_raw
                )
                if (
                    int(obs_before[i, seat, self._elixir_idx]) >= thr_raw
                    and int(obs_before[i, seat, self._pending_count_idx]) == 0
                    and int(obs_before[i, seat, self._play_open_idx]) == 0
                ):
                    has_legal_non_pending = False
                    for sl in range(HAND_SLOTS):
                        if int(obs_before[i, seat, self._hand_pending_idx + sl]) != 0:
                            continue
                        slot_start = 1 + sl * NUM_TILES
                        if np.any(
                            eff_masks_before[i, seat, slot_start : slot_start + NUM_TILES]
                        ):
                            has_legal_non_pending = True
                            break
                    if has_legal_non_pending:
                        high_elixir_wait[i, seat] = hew_weight

        ab_retrigger = np.zeros((self.num_envs, 2), dtype=np.float32)
        early_heavy_open = np.zeros((self.num_envs, 2), dtype=np.float32)
        ab_min_ticks = int(self.config.ability_retrigger_min_ticks)
        eho_max_elix = float(self.config.early_heavy_open_max_elixir)
        n_vocab = len(self._has_ability_vocab)
        for i in np.flatnonzero(valid_mask):
            for seat in (0, 1):
                act_is = int(raw_actions[i, seat])
                if act_is >= FIRST_ABILITY_ACTION:
                    ab_k = int(act_is - FIRST_ABILITY_ACTION)
                    if 0 <= ab_k < self._ab_slots:
                        cur_tick = int(obs_before[i, seat, self._tick_idx])
                        cur_unit = int(obs_before[i, seat, self._ab_unit_idx[ab_k]])
                        cmd_ticks = int(obs_before[i, seat, self._ab_cmd_idx[ab_k]])
                        prev_tick = int(self._last_ab_tick[i, seat, ab_k])
                        prev_unit = int(self._last_ab_unit[i, seat, ab_k])
                        if cmd_ticks > 0 or (
                            (cur_tick - prev_tick) <= ab_min_ticks
                            and (cur_unit <= 0 or cur_unit == prev_unit)
                        ):
                            ab_retrigger[i, seat] = 1.0
                        self._last_ab_tick[i, seat, ab_k] = cur_tick
                        self._last_ab_unit[i, seat, ab_k] = cur_unit
                elif 1 <= act_is < FIRST_ABILITY_ACTION:
                    elix_s = float(obs_before[i, seat, self._elixir_idx]) / self._elixir_scale
                    if elix_s < eho_max_elix and self._is_board_empty(obs_before[i, seat]):
                        sl = (act_is - 1) // NUM_TILES
                        cid = int(obs_before[i, seat, self._hand_card_idx + sl])
                        if 0 <= cid < n_vocab and bool(self._has_ability_vocab[cid]):
                            has_cycle_alt = False
                            for osl in range(HAND_SLOTS):
                                if osl == sl:
                                    continue
                                if int(obs_before[i, seat, self._hand_pending_idx + osl]) != 0:
                                    continue
                                ocid = int(obs_before[i, seat, self._hand_card_idx + osl])
                                if not (0 <= ocid < n_vocab and bool(self._is_cycle_vocab[ocid])):
                                    continue
                                o_start = 1 + osl * NUM_TILES
                                if np.any(
                                    eff_masks_before[i, seat, o_start : o_start + NUM_TILES]
                                ):
                                    has_cycle_alt = True
                                    break
                            if has_cycle_alt:
                                early_heavy_open[i, seat] = 1.0

        # 2. Optional extra reaction jitter (disabled in Phase 1-2)
        env_actions = self.delay_buffer.step(raw_actions, masks_before, active_envs=valid_mask)
        if np.any(~valid_mask):
            env_actions[~valid_mask] = ACTION_WAIT

        # Mark opening completed once starter emits a qualifying threat card
        if self._force_opening_play:
            n_vocab = len(self._opening_threat_vocab)
            for i in np.flatnonzero(valid_mask & (~self._opening_done)):
                s = int(self._opening_starter[i])
                act_s = int(env_actions[i, s])
                if 1 <= act_s < FIRST_ABILITY_ACTION:
                    sl = (act_s - 1) // NUM_TILES
                    cid = int(obs_before[i, s, self._hand_card_idx + sl])
                    if 0 <= cid < n_vocab and bool(self._opening_threat_vocab[cid]):
                        self._opening_done[i] = True

        # 3. Step crforge VectorBattle
        self.vb.step(env_actions)

        obs_after = self.vb.observations
        dones = self.vb.dones.astype(bool).copy()
        infos = self.vb.infos
        reset_flags = infos[:, self._reset_idx].astype(bool).copy()
        faults = infos[:, self._fault_idx].astype(np.int32).copy()
        truncated = (
            dones & (infos[:, self._winner_idx] == self.schema.winner_none)
        ) | infos[:, self._truncated_idx].astype(bool)

        # 4. Compute exact elixir leaked during active decision steps
        cur_elixir = obs_after[:, :, self._elixir_idx].astype(np.float32) / self._elixir_scale
        dt_ms = float(self.vb_decision_ticks * self.schema.scales.get("ms_per_tick", 50))
        expected_regen = (10.0 * dt_ms) / np.maximum(1.0, self._prev_full_bar_ms)
        can_leak = (
            valid_mask[:, None]
            & (~reset_flags[:, None])
            & (~dones[:, None])
            & (self._prev_play_open == 0)
            & (self._prev_elixir >= 9.95)
            & (cur_elixir >= 9.99)
            & (cur_elixir >= self._prev_elixir)
        )
        elixir_leaked = np.where(
            can_leak,
            np.minimum(expected_regen, np.maximum(0.0, self._prev_elixir + expected_regen - 10.0)),
            0.0,
        ).astype(np.float32)
        unilateral_elixir_leaked = np.where(
            can_leak & (~can_leak[:, ::-1]),
            elixir_leaked,
            0.0,
        ).astype(np.float32)

        # 5. Reset buffers on fresh episodes and update prev telemetry & opening masks
        if np.any(reset_flags):
            if self._pending_env_resets:
                for env_i in np.flatnonzero(reset_flags):
                    pending = self._pending_env_resets.pop(int(env_i), None)
                    if pending is not None:
                        self._apply_env_deck_reset(int(env_i), *pending)
                        dones[env_i] = bool(self.vb.dones[env_i])
            self.delay_buffer.reset_envs(reset_flags)
            self._stall_decisions[reset_flags] = 0
            self._last_ab_tick[reset_flags] = -10_000
            self._last_ab_unit[reset_flags] = -1
            self._init_opening_envs(reset_flags)
        self._sync_prev_state()
        self._resetting = dones
        self._refresh_effective_masks()

        return StepResult(
            observations=obs_after,
            masks=self.masks,
            rewards=self.vb.rewards.copy(),
            dones=dones,
            valid_mask=valid_mask,
            truncated=truncated,
            faults=faults,
            reset_flags=reset_flags,
            elixir_leaked=elixir_leaked,
            inactivity_stall=inactivity_stall,
            forced_action=forced_action,
            dt_ticks=self.vb_decision_ticks,
            delay_pending=self.delay_buffer.pending_features(),
            infos=infos,
            high_elixir_wait=high_elixir_wait,
            ab_retrigger=ab_retrigger,
            early_heavy_open=early_heavy_open,
            unilateral_elixir_leaked=unilateral_elixir_leaked,
        )

    def close(self) -> None:
        if not self._closed:
            self.vb.close()
            self._closed = True

    def __enter__(self) -> CrforgeVecEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
