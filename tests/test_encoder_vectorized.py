"""Bit-exact parity & >= 2x throughput tests for vectorized ObsEncoder."""

from __future__ import annotations

import time

import numpy as np
import pytest
from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from features.card_stats import CardStatsTable
from features.encoder import (
    GRID_BASE_CHANNELS,
    ObsEncoder,
)
from sim.action_space import ARENA_COLS, ARENA_ROWS, HAND_SLOTS
from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def _reference_entity_and_queue_encode(
    enc: ObsEncoder,
    obs: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference copy of the original Python entity & queue loops for strict parity checks."""
    bsz = obs.shape[0]
    fact_masks = enc.action_space.factorize_masks(
        masks,
        hand_pending=obs[:, enc._h_hand_pending],
        ability_command_ticks=obs[:, enc._h_ab_cmd_ticks],
    )
    hand_ids = enc._to_emb_id(obs[:, enc._h_hand_card], enc.vocab_size)
    grid_base = np.zeros((bsz, GRID_BASE_CHANNELS, ARENA_ROWS, ARENA_COLS), dtype=np.float32)
    grid_friendly_ids = np.zeros((bsz, ARENA_ROWS, ARENA_COLS), dtype=np.int64)
    grid_enemy_ids = np.zeros((bsz, ARENA_ROWS, ARENA_COLS), dtype=np.int64)

    grid_base[:, 16] = enc._river_map[None, :, :]
    grid_base[:, 17] = enc._bridge_map[None, :, :]
    t_hp = np.maximum(0.0, obs[:, enc._tower_hp_idx].astype(np.float32))
    t_max = np.maximum(1.0, obs[:, enc._tower_max_idx].astype(np.float32))
    tower_fracs = np.clip(t_hp / t_max, 0.0, 1.0)
    for side, idx, r_sl, c_sl in enc._tower_tiles:
        ch = 18 if side == 0 else 19
        grid_base[:, ch, r_sl, c_sl] = tower_fracs[:, idx, None, None]
    tm_2d = fact_masks.tile_mask.reshape(bsz, HAND_SLOTS, ARENA_ROWS, ARENA_COLS)
    is_spell_slot = enc.card_stats_matrix[hand_ids, 15] > 0.5
    grid_base[:, 20] = tm_2d.any(axis=1).astype(np.float32)
    grid_base[:, 21] = tm_2d.mean(axis=1).astype(np.float32)
    grid_base[:, 22] = (tm_2d & is_spell_slot[:, :, None, None]).any(axis=1).astype(np.float32)
    grid_base[:, 23] = (tm_2d & (~is_spell_slot)[:, :, None, None]).any(axis=1).astype(np.float32)

    g_king = np.zeros((bsz, 2), dtype=np.float32)
    ticks = obs[:, enc._tick_idx]
    ab_unit = obs[:, enc._h_ab_unit]
    ent_start = enc.schema.header_ints
    ent_ints = enc.schema.entity_ints
    max_ent = enc.schema.max_entities
    e = enc._e
    ent_counts = obs[:, enc._h_ent_count]

    friendly_prio = np.full((bsz, ARENA_ROWS, ARENA_COLS), -1.0, dtype=np.float32)
    enemy_prio = np.full((bsz, ARENA_ROWS, ARENA_COLS), -1.0, dtype=np.float32)
    ab_unit_pos = np.zeros((bsz, 2, 3), dtype=np.float32)

    for b in range(bsz):
        n_ent = int(ent_counts[b])
        if n_ent <= 0:
            continue
        rows = obs[b, ent_start : ent_start + min(n_ent, max_ent) * ent_ints].reshape(
            -1, ent_ints
        )
        e_ids = rows[:, e["id"]]
        kinds = rows[:, e["kind"]]
        sides = rows[:, e["side"]]
        flags = rows[:, e["flags"]]
        row_vocab = rows[:, e["row"]]

        is_tower = kinds == enc._kind_tower
        tower_id_set = set(e_ids[is_tower].tolist())
        if ticks[b] >= 2:
            king_rows = is_tower & ((flags & enc._flag_king) != 0)
            own_king = king_rows & (sides == 0)
            enemy_king = king_rows & (sides == 1)
            if np.any(own_king):
                g_king[b, 0] = float((flags[own_king][0] & enc._flag_awake) != 0)
            if np.any(enemy_king):
                g_king[b, 1] = float((flags[enemy_king][0] & enc._flag_awake) != 0)

        for k in range(2):
            uid = int(ab_unit[b, k])
            if uid >= 0:
                matches = np.flatnonzero(e_ids == uid)
                if len(matches) > 0:
                    m_idx = int(matches[0])
                    ab_unit_pos[b, k, 0] = 1.0
                    ab_unit_pos[b, k, 1] = float(
                        np.clip(rows[m_idx, e["x"]] / enc._width_units, 0.0, 1.0)
                    )
                    ab_unit_pos[b, k, 2] = float(
                        np.clip(rows[m_idx, e["y"]] / enc._height_units, 0.0, 1.0)
                    )

        xs = rows[:, e["x"]]
        ys = rows[:, e["y"]]
        cols = np.clip((xs // int(enc._tile_units)).astype(np.int64), 0, ARENA_COLS - 1)
        t_rows = np.clip((ys // int(enc._tile_units)).astype(np.int64), 0, ARENA_ROWS - 1)
        hps = rows[:, e["hp"]].astype(np.float32)
        max_hps = np.maximum(1.0, rows[:, e["max_hp"]].astype(np.float32))
        shields = np.maximum(0.0, rows[:, e["shield"]].astype(np.float32))
        dxs = np.clip(rows[:, e["dx"]].astype(np.float32) / 1000.0, -1.5, 1.5)
        dys = np.clip(rows[:, e["dy"]].astype(np.float32) / 1000.0, -1.5, 1.5)
        deploy_ms = np.clip(rows[:, e["deploy_ms"]].astype(np.float32) / 3000.0, 0.0, 1.0)
        spd_pct = rows[:, e["speed_percent"]]
        hit_spd_pct = rows[:, e["hit_speed_percent"]]
        targets = rows[:, e["target"]]

        for i in range(len(rows)):
            kind = int(kinds[i])
            if kind == enc._kind_tower:
                continue
            fl = int(flags[i])
            if not (fl & enc._flag_alive):
                continue
            side = int(sides[i])
            if side not in (0, 1):
                continue
            r_idx = int(t_rows[i])
            c_idx = int(cols[i])
            vid = int(row_vocab[i])
            emb_id = vid + 1 if 0 <= vid < enc.vocab_size else 0

            hp_val = hps[i]
            mhp = max_hps[i]
            hp_frac = 1.0 if hp_val < 0.0 else float(np.clip(hp_val / mhp, 0.0, 1.0))
            log_mhp = float(np.log1p(max(0.0, rows[i, e["max_hp"]])) / 10.0)
            sh_frac = float(np.clip(shields[i] / mhp, 0.0, 1.0)) if hp_val >= 0.0 else 0.0

            if side == 0:
                grid_base[b, 0, r_idx, c_idx] = min(1.0, grid_base[b, 0, r_idx, c_idx] + 0.25)
                grid_base[b, 2, r_idx, c_idx] = max(grid_base[b, 2, r_idx, c_idx], hp_frac)
                grid_base[b, 4, r_idx, c_idx] = max(grid_base[b, 4, r_idx, c_idx], log_mhp)
            else:
                grid_base[b, 1, r_idx, c_idx] = min(1.0, grid_base[b, 1, r_idx, c_idx] + 0.25)
                grid_base[b, 3, r_idx, c_idx] = max(grid_base[b, 3, r_idx, c_idx], hp_frac)
                grid_base[b, 5, r_idx, c_idx] = max(grid_base[b, 5, r_idx, c_idx], log_mhp)

            grid_base[b, 6, r_idx, c_idx] = max(grid_base[b, 6, r_idx, c_idx], sh_frac)

            sp = int(spd_pct[i])
            hsp = int(hit_spd_pct[i])
            if kind == enc._kind_char:
                if sp == 0 or hsp == 0:
                    debuff = 1.0
                elif sp < 100 or hsp < 100:
                    debuff = 0.5
                else:
                    debuff = 0.0
                buff = 1.0 if (sp > 100 or hsp > 100) else 0.0
                grid_base[b, 7, r_idx, c_idx] = max(grid_base[b, 7, r_idx, c_idx], debuff)
                grid_base[b, 8, r_idx, c_idx] = max(grid_base[b, 8, r_idx, c_idx], buff)

            grid_base[b, 9, r_idx, c_idx] = float(dxs[i])
            grid_base[b, 10, r_idx, c_idx] = float(dys[i])
            grid_base[b, 11, r_idx, c_idx] = max(
                grid_base[b, 11, r_idx, c_idx], float(deploy_ms[i])
            )
            if int(targets[i]) in tower_id_set:
                grid_base[b, 12, r_idx, c_idx] = 1.0
            if enc._is_special_form[emb_id] > 0.5:
                grid_base[b, 13, r_idx, c_idx] = 1.0
            if kind in (enc._kind_proj, enc._kind_area):
                grid_base[b, 14, r_idx, c_idx] = 1.0 if side == 0 else -1.0
            if fl & enc._flag_air:
                grid_base[b, 15, r_idx, c_idx] = 1.0
            elif fl & (enc._flag_underground | enc._flag_hidden | enc._flag_invisible):
                grid_base[b, 15, r_idx, c_idx] = -1.0

            if kind == enc._kind_char:
                kind_prio = 20.0
            elif kind == enc._kind_area:
                kind_prio = 10.0
            else:
                kind_prio = 1.0
            prio = kind_prio + log_mhp
            if side == 0 and prio > friendly_prio[b, r_idx, c_idx]:
                friendly_prio[b, r_idx, c_idx] = prio
                grid_friendly_ids[b, r_idx, c_idx] = emb_id
            elif side == 1 and prio > enemy_prio[b, r_idx, c_idx]:
                enemy_prio[b, r_idx, c_idx] = prio
                grid_enemy_ids[b, r_idx, c_idx] = emb_id

    return grid_base, grid_friendly_ids, grid_enemy_ids, g_king, ab_unit_pos


def _reference_queue_ids(
    hand_ids: np.ndarray,
    next_id: np.ndarray,
    self_cycle_ids: np.ndarray,
) -> np.ndarray:
    bsz = hand_ids.shape[0]
    queue_ids = np.zeros((bsz, HAND_SLOTS), dtype=np.int64)
    for b in range(bsz):
        in_h = {int(x) for x in hand_ids[b] if int(x) > 0}
        nxt = int(next_id[b])
        q_list: list[int] = []
        if nxt > 0 and nxt not in in_h:
            q_list.append(nxt)
        rem = sorted(
            int(x)
            for x in self_cycle_ids[b]
            if int(x) > 0 and int(x) not in in_h and int(x) != nxt
        )
        q_list.extend(rem)
        for qi, qid in enumerate(q_list[:HAND_SLOTS]):
            queue_ids[b, qi] = qid
    return queue_ids


def test_vectorized_encoder_parity_live_and_privileged(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        24,
        4,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            list(range(100, 124)),
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[2].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[2].slots),
        )
        bot = ScriptedBot().bind(vb)
        rng = np.random.default_rng(17)
        for _ in range(45):
            for i in range(24):
                vb.actions[i, 0] = bot(vb.observations[i, 0], vb.masks[i, 0], rng)
                vb.actions[i, 1] = bot(vb.observations[i, 1], vb.masks[i, 1], rng)
            vb.step()

        for v31 in (False, True):
            enc = ObsEncoder(vb.schema, vb.vocabulary, stats, enable_tower_troop_obs=v31)
            obs0 = vb.observations[:, 0].copy()
            m0 = vb.masks[:, 0].copy()
            opp0 = vb.observations[:, 1].copy()

            for b in (1, 12, 24):
                tiers = np.arange(b, dtype=np.int64) % 5
                batch = enc.encode_batch(obs0[:b], m0[:b], opp_obs=opp0[:b], opp_tier=tiers)
                ref_gb, ref_gf, ref_ge, ref_gk, ref_abp = _reference_entity_and_queue_encode(
                    enc, obs0[:b], m0[:b]
                )
                assert np.array_equal(batch.grid_base, ref_gb)
                assert np.array_equal(batch.grid_friendly_ids, ref_gf)
                assert np.array_equal(batch.grid_enemy_ids, ref_ge)
                assert np.array_equal(batch.global_scalars[:, 17:19], ref_gk)

                # Verify ability unit coords inside global_scalars [61..107]
                ab_block = batch.global_scalars[:, 61:107].reshape(b, 2, 23)
                assert np.allclose(ab_block[:, :, 1:4], ref_abp, atol=1e-6)
                ref_q = _reference_queue_ids(batch.hand_ids, batch.next_id, batch.self_cycle_ids)
                assert np.array_equal(batch.queue_ids, ref_q)

                # Verify privileged opp_tier one-hot parity
                assert batch.priv_scalars is not None
                for i in range(b):
                    exp_oh = np.zeros(5, dtype=np.float32)
                    exp_oh[int(tiers[i])] = 1.0
                    assert np.array_equal(batch.priv_scalars[i, 76:81], exp_oh)


def test_vectorized_encoder_synthetic_collisions_and_edge_cases(crforge_paths) -> None:
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        2,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [1, 2],
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        enc = ObsEncoder(vb.schema, vb.vocabulary, stats)
        s = vb.schema
        e = s.entity
        obs = vb.observations[:, 0].copy()
        masks = vb.masks[:, 0].copy()

        # Case A: batch 0 has 0 entities; batch 1 has dense colliding entities & exact priority tie
        obs[0, enc._h_ent_count] = 0
        obs[1, enc._tick_idx] = 10

        ent_start = s.header_ints
        ent_ints = s.entity_ints
        max_ent = min(10, s.max_entities)
        obs[1, enc._h_ent_count] = max_ent

        def _write_ent(
            slot_i: int,
            *,
            eid: int,
            kind: int,
            side: int,
            flags: int,
            row: int,
            x: int,
            y: int,
            hp: int,
            max_hp: int,
            target: int = -1,
            dx: int = 100,
            dy: int = -200,
            spd: int = 100,
            hspd: int = 100,
        ) -> None:
            off = ent_start + slot_i * ent_ints
            obs[1, off : off + ent_ints] = 0
            obs[1, off + e["id"]] = eid
            obs[1, off + e["kind"]] = kind
            obs[1, off + e["side"]] = side
            obs[1, off + e["flags"]] = flags
            obs[1, off + e["row"]] = row
            obs[1, off + e["x"]] = x
            obs[1, off + e["y"]] = y
            obs[1, off + e["hp"]] = hp
            obs[1, off + e["max_hp"]] = max_hp
            obs[1, off + e["target"]] = target
            obs[1, off + e["dx"]] = dx
            obs[1, off + e["dy"]] = dy
            obs[1, off + e["speed_percent"]] = spd
            obs[1, off + e["hit_speed_percent"]] = hspd

        # Own & enemy awake King towers
        _write_ent(
            0, eid=900, kind=s.kinds["tower"], side=0,
            flags=s.flags["alive"] | s.flags["king"] | s.flags["awake"],
            row=0, x=9000, y=3000, hp=4000, max_hp=4000,
        )
        _write_ent(
            1, eid=901, kind=s.kinds["tower"], side=1,
            flags=s.flags["alive"] | s.flags["king"],
            row=0, x=9000, y=29000, hp=4000, max_hp=4000,
        )
        # 5 friendly entities on tile (8, 10) -> count clamps at 1.0, exact priority tie on 2 chars
        for idx_e in range(2, 7):
            _write_ent(
                idx_e,
                eid=10 + idx_e,
                kind=s.kinds["character"],
                side=0,
                flags=s.flags["alive"] | (s.flags["air"] if idx_e == 6 else 0),
                row=5 + idx_e,
                x=8500,
                y=10500,
                hp=500,
                max_hp=1000,
                target=901 if idx_e == 3 else -1,
                dx=50 * idx_e,
                dy=-80 * idx_e,
                spd=0 if idx_e == 4 else 120,
            )
        # Dead unit & negative HP projectile & underground enemy on same tile
        _write_ent(
            7, eid=80, kind=s.kinds["character"], side=1,
            flags=0,  # dead -> must be ignored
            row=2, x=4500, y=12500, hp=0, max_hp=500,
        )
        _write_ent(
            8, eid=81, kind=s.kinds["projectile"], side=1,
            flags=s.flags["alive"] | s.flags["underground"],
            row=3, x=4500, y=12500, hp=-1, max_hp=0,
        )
        _write_ent(
            9, eid=82, kind=s.kinds["area"], side=1,
            flags=s.flags["alive"],
            row=4, x=4500, y=12500, hp=-1, max_hp=100,
        )

        # Also test ability_unit match on eid=12
        obs[1, enc._h_ab_unit[0]] = 12

        batch = enc.encode_batch(obs, masks)
        ref_gb, ref_gf, ref_ge, ref_gk, ref_abp = _reference_entity_and_queue_encode(
            enc, obs, masks
        )
        assert np.array_equal(batch.grid_base, ref_gb)
        assert np.array_equal(batch.grid_friendly_ids, ref_gf)
        assert np.array_equal(batch.grid_enemy_ids, ref_ge)
        assert np.array_equal(batch.global_scalars[:, 17:19], ref_gk)
        # Exact tie on tile (c=8, r=10): entity slot 2 has row=7 -> emb_id=8 must win tie!
        assert int(batch.grid_friendly_ids[1, 10, 8]) == 8
        # Count clamp at 1.0 (5 friendly chars on tile)
        assert float(batch.grid_base[1, 0, 10, 8]) == 1.0
        # Empty obs[0] stays all-zero on unit channels
        assert float(batch.grid_base[0, 0:6].sum()) == 0.0
        # Tick < 2 suppresses King awake
        obs_t1 = obs.copy()
        obs_t1[:, enc._tick_idx] = 1
        b_t1 = enc.encode_batch(obs_t1, masks)
        assert float(b_t1.global_scalars[1, 17]) == 0.0


def test_vectorized_encoder_throughput_speedup(crforge_paths) -> None:
    """Verify vectorized entity loop runs >= 2x faster than the legacy reference loop at B=48."""
    inst, tbl = crforge_paths
    stats = CardStatsTable(tbl)
    with VectorBattle(
        48,
        4,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=10, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            list(range(1, 49)),
            list(HOG_26_EQ.cards),
            list(META_OPPONENT_DECKS[0].cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(META_OPPONENT_DECKS[0].slots),
        )
        bot = ScriptedBot().bind(vb)
        rng = np.random.default_rng(99)
        for _ in range(35):
            for i in range(48):
                vb.actions[i, 0] = bot(vb.observations[i, 0], vb.masks[i, 0], rng)
                vb.actions[i, 1] = bot(vb.observations[i, 1], vb.masks[i, 1], rng)
            vb.step()

        enc = ObsEncoder(vb.schema, vb.vocabulary, stats)
        obs48 = vb.observations[:, 0].copy()
        m48 = vb.masks[:, 0].copy()

        # Warm up both
        enc.encode_batch(obs48, m48)
        _reference_entity_and_queue_encode(enc, obs48, m48)

        n_iters = 30
        t0 = time.perf_counter()
        for _ in range(n_iters):
            enc.encode_batch(obs48, m48)
        vec_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        t1 = time.perf_counter()
        for _ in range(n_iters):
            _reference_entity_and_queue_encode(enc, obs48, m48)
        ref_ms = (time.perf_counter() - t1) * 1000.0 / n_iters

        speedup = ref_ms / max(1e-6, vec_ms)
        assert speedup >= 2.0, (
            f"Expected >=2.0x speedup, got {speedup:.2f}x "
            f"(vec={vec_ms:.2f}ms, ref={ref_ms:.2f}ms)"
        )
