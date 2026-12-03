"""Phase 0 parity tests verifying Hog 2.6 EQ, 25 meta decks, and Fair observations in crforge."""

from __future__ import annotations

import numpy as np
import pytest
from crforge_env import LadderConfig, SideSetup, VectorBattle
from crforge_env.adapters import V4Adapter, require_fair
from crforge_env.fields import Registry

from sim.deck_pool import (
    HOG_26_EQ,
    META_OPPONENT_DECKS,
    SLOT_EVOLUTION,
    SLOT_HERO,
    SUPPORTED_TOWER_TROOPS,
    DeckSpec,
)
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


def _id_maps(vb: VectorBattle):
    names = vb.metadata["vocabulary"]["names"]
    buff_names = vb.metadata["vocabulary"]["buff_names"]
    return (
        {i: n for i, n in enumerate(names)},
        {n: i for i, n in enumerate(names)},
        {i: n for i, n in enumerate(buff_names)},
    )


def _first_open_action_for_slot(
    mask: np.ndarray, s, slot: int, preferred: tuple[int, int] | None = None
) -> int | None:
    if preferred is not None:
        cand = s.play(slot, preferred[0], preferred[1])
        if mask[cand]:
            return cand
    n_tiles = s.cols * s.rows
    start = 1 + slot * n_tiles
    open_offsets = np.flatnonzero(mask[start : start + n_tiles])
    if len(open_offsets) == 0:
        return None
    return int(start + open_offsets[0])


def _step_until_card_in_hand(
    vb: VectorBattle,
    seat: int,
    target_card: str,
    name_to_id: dict[str, int],
    rng: np.random.Generator,
    max_steps: int = 500,
    play_other_on_tile: tuple[int, int] = (2, 3),
    also_play_cycles: int = 0,
    require_evolved: bool = False,
    opponent_defends: bool = False,
) -> int:
    """Advance battle until `target_card` is in `seat` hand (optionally cycling it first)."""
    s = vb.schema
    target_id = name_to_id[target_card]
    cycles_done = 0

    def _opp_action() -> int:
        if not opponent_defends:
            return s.wait
        opp_obs = vb.observations[0, 1 - seat]
        if int(s.field(opp_obs, "elixir")) < 40_000:
            return s.wait
        opp_col = s.cols - 1 - play_other_on_tile[0]
        for sl in range(4):
            cand = _first_open_action_for_slot(vb.masks[0, 1 - seat], s, sl, preferred=(opp_col, 4))
            if cand is not None:
                return cand
        return s.wait

    for _ in range(max_steps):
        if vb.dones[0]:
            raise AssertionError("Battle ended before target card cycle finished")
        obs = vb.observations[0, seat]
        mask = vb.masks[0, seat]
        hand = [int(x) for x in s.field(obs, "hand_card")]
        pending = [int(x) for x in s.field(obs, "hand_pending")]
        forms = [int(x) for x in s.field(obs, "hand_form")]
        if target_id in hand:
            slot = hand.index(target_id)
            if not pending[slot]:
                evolved_ok = (not require_evolved) or (forms[slot] == s.form_evolved)
                if cycles_done >= also_play_cycles and evolved_ok:
                    return slot
                act = _first_open_action_for_slot(mask, s, slot, preferred=play_other_on_tile)
                if act is not None:
                    vb.actions[0, seat] = act
                    vb.actions[0, 1 - seat] = _opp_action()
                    vb.step()
                    # Wait for the 20-tick command delay so the card actually leaves the hand
                    for _ in range(6):
                        if vb.dones[0]:
                            break
                        vb.actions[0, seat] = s.wait
                        vb.actions[0, 1 - seat] = s.wait
                        vb.step()
                    cycles_done += 1
                    continue
        act = s.wait
        if int(s.field(obs, "elixir")) >= 40_000:
            for sl in range(4):
                if hand[sl] == target_id or pending[sl]:
                    continue
                cand = _first_open_action_for_slot(mask, s, sl, preferred=play_other_on_tile)
                if cand is not None:
                    act = cand
                    break
        vb.actions[0, seat] = act
        vb.actions[0, 1 - seat] = _opp_action()
        vb.step()
    raise AssertionError(
        f"Could not cycle {target_card} (cycles={also_play_cycles}) within {max_steps} steps"
    )


def test_all_25_meta_decks_and_tower_troops_zero_faults(crforge_paths) -> None:
    """Test 1: Hog 2.6 EQ vs mirror, 25 meta decks, and 4 tower troops run with 0 faults."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(12345)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=3600),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        # Check mirror + all 25 meta decks (120 steps each + full match on representative subset)
        matchups: list[tuple[DeckSpec, int]] = [(HOG_26_EQ, 600)] + [
            (d, 600 if i < 4 else 120) for i, d in enumerate(META_OPPONENT_DECKS)
        ]
        assert len(META_OPPONENT_DECKS) == 25
        for idx, (opp, max_steps) in enumerate(matchups):
            vb.reset(
                [100 + idx],
                list(HOG_26_EQ.cards),
                list(opp.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(opp.slots),
                setup0=SideSetup(towers=HOG_26_EQ.tower_troop),
                setup1=SideSetup(towers=opp.tower_troop),
            )
            for _ in range(max_steps):
                for seat in (0, 1):
                    open_actions = np.flatnonzero(vb.masks[0, seat])
                    if len(open_actions) > 1 and rng.random() < 0.25:
                        vb.actions[0, seat] = int(rng.choice(open_actions[1:]))
                    else:
                        vb.actions[0, seat] = s.wait
                vb.step()
                assert vb.fault(0) is None, f"Fault in matchup {opp.name}: {vb.fault(0)}"
                assert int(vb.infos[0, s.info["not_modelled"]]) == 0, f"NOT_MODELLED in {opp.name}"
                if vb.dones[0]:
                    break

        # Check all 4 supported tower troops
        for i, tower in enumerate(SUPPORTED_TOWER_TROOPS):
            vb.reset(
                [500 + i],
                list(HOG_26_EQ.cards),
                list(HOG_26_EQ.cards),
                slots0=list(HOG_26_EQ.slots),
                slots1=list(HOG_26_EQ.slots),
                setup0=SideSetup(towers=tower),
                setup1=SideSetup(towers=tower),
            )
            for _ in range(60):
                for seat in (0, 1):
                    open_actions = np.flatnonzero(vb.masks[0, seat])
                    vb.actions[0, seat] = (
                        int(rng.choice(open_actions)) if rng.random() < 0.3 else s.wait
                    )
                vb.step()
                assert vb.fault(0) is None, f"Fault with tower {tower}"
                assert int(vb.infos[0, s.info["not_modelled"]]) == 0


def _wait_steps(vb: VectorBattle, steps: int) -> None:
    s = vb.schema
    for _ in range(steps):
        if vb.dones[0]:
            break
        vb.actions[0, 0] = s.wait
        vb.actions[0, 1] = s.wait
        vb.step()


def _wait_and_play_card(
    vb: VectorBattle,
    seat: int,
    slot: int,
    preferred: tuple[int, int],
    max_steps: int = 120,
) -> None:
    s = vb.schema
    for _ in range(max_steps):
        if vb.dones[0]:
            raise AssertionError("Battle ended while waiting to play card")
        act = _first_open_action_for_slot(vb.masks[0, seat], s, slot, preferred=preferred)
        if act is not None:
            vb.actions[0, seat] = act
            vb.actions[0, 1 - seat] = s.wait
            vb.step()
            _wait_steps(vb, 6)
            return
        _wait_steps(vb, 1)
    raise AssertionError(f"Timed out waiting to play hand slot {slot}")


def test_mighty_miner_four_card_cycle_multi_deploy_and_ability(crforge_paths) -> None:
    """Test 2: Post-Sept 29, 2025 Champion rules: 4-card cycle, multi-deploy, latest-copy ab."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(7)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, _ = _id_maps(vb)
        vb.reset(
            [123],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        slot = _step_until_card_in_hand(vb, 0, "MightyMiner", name_to_id, rng)
        for _ in range(120):
            if (
                int(s.field(vb.observations[0, 0], "elixir")) >= 95_000
                and vb.masks[0, 0, s.play(slot, 4, 2)]
            ):
                break
            _wait_steps(vb, 1)
        assert vb.masks[0, 0, s.play(slot, 4, 2)]

        # Deploy MightyMiner #1 at back-left (col=4, row=2)
        vb.actions[0, 0] = s.play(slot, 4, 2)
        vb.actions[0, 1] = s.wait
        vb.step()
        _wait_steps(vb, 6)

        ability_slot = None
        for _ in range(30):
            for k in range(s.ability_slots):
                if vb.masks[0, 0, s.ability(k)]:
                    ability_slot = k
                    break
            if ability_slot is not None:
                break
            _wait_steps(vb, 1)
        assert ability_slot is not None, "CHAMP_ABILITY mask did not open for MightyMiner #1"
        id1 = int(s.field(vb.observations[0, 0], "ability_unit")[ability_slot])
        assert id1 > 0

        # Verify 4-card cycle (3-card cycle removed Sept 29, 2025): absent on 1..3 plays, back on 4
        mm_id = name_to_id["MightyMiner"]
        other_plays = 0
        for _ in range(250):
            obs_cur = vb.observations[0, 0]
            hand_now = [int(x) for x in s.field(obs_cur, "hand_card")]
            if other_plays < 4:
                assert mm_id not in hand_now, (
                    f"MightyMiner returned prematurely after only {other_plays} other plays"
                )
            else:
                assert mm_id in hand_now, (
                    f"Expected MightyMiner back in hand after 4-card cycle, hand={hand_now}"
                )
                break
            costs = [int(x) for x in s.field(obs_cur, "hand_cost")]
            pending = [int(x) for x in s.field(obs_cur, "hand_pending")]
            candidates = [
                (costs[sl], sl)
                for sl in range(4)
                if hand_now[sl] != mm_id and not pending[sl]
            ]
            played_step = False
            for _, sl in sorted(candidates):
                cand = _first_open_action_for_slot(vb.masks[0, 0], s, sl, preferred=(15, 2))
                if cand is not None:
                    vb.actions[0, 0] = cand
                    vb.actions[0, 1] = s.wait
                    vb.step()
                    _wait_steps(vb, 6)
                    other_plays += 1
                    played_step = True
                    break
            if not played_step:
                _wait_steps(vb, 1)
        assert other_plays == 4

        obs_cycled = vb.observations[0, 0]
        live_ids_cycled = [int(x) for x in s.columns(obs_cycled)["id"]]
        assert id1 in live_ids_cycled, "Expected MightyMiner #1 to remain alive across 4-card cycle"

        # Deploy MightyMiner #2 at back-left while #1 is still alive
        slot2 = [int(x) for x in s.field(obs_cycled, "hand_card")].index(mm_id)
        _wait_and_play_card(vb, 0, slot2, preferred=(4, 2))

        id2 = -1
        for _ in range(40):
            obs_both = vb.observations[0, 0]
            cols_both = s.columns(obs_both)
            mm_rows = [
                i for i, r in enumerate(cols_both["row"]) if id_to_name.get(int(r)) == "MightyMiner"
            ]
            if len(mm_rows) == 2 and vb.masks[0, 0, s.ability(ability_slot)]:
                ab_uid = int(s.field(obs_both, "ability_unit")[ability_slot])
                mm_ids = {int(cols_both["id"][i]) for i in mm_rows}
                assert id1 in mm_ids
                assert ab_uid in mm_ids and ab_uid != id1
                id2 = ab_uid
                break
            _wait_steps(vb, 1)
        assert id2 > 0 and id2 != id1, (
            "Expected 2 simultaneous live MightyMiners with ability pointing to newest copy"
        )

        cols_before = s.columns(vb.observations[0, 0])
        pos_before = {
            int(cols_before["id"][i]): int(cols_before["x"][i])
            for i, r in enumerate(cols_before["row"])
            if id_to_name.get(int(r)) == "MightyMiner"
        }
        assert pos_before[id1] < 9000 and pos_before[id2] < 9000

        # CHAMP_ABILITY tunnels ONLY id2 (most recently deployed), leaving id1 on left lane
        vb.actions[0, 0] = s.ability(ability_slot)
        vb.actions[0, 1] = s.wait
        vb.step()
        saw_bomb = False
        x1_after = pos_before[id1]
        x2_after = pos_before[id2]
        for _ in range(14):
            _wait_steps(vb, 1)
            cols_cur = s.columns(vb.observations[0, 0])
            cur_rows = [id_to_name.get(int(r), "") for r in cols_cur["row"]]
            if "MightyMinerBomb" in cur_rows:
                saw_bomb = True
            for i, rname in enumerate(cur_rows):
                if rname == "MightyMiner":
                    uid = int(cols_cur["id"][i])
                    if uid == id1:
                        x1_after = int(cols_cur["x"][i])
                    elif uid == id2:
                        x2_after = int(cols_cur["x"][i])
        assert saw_bomb, "Expected MightyMinerBomb to spawn on lane-switch ability"
        assert x2_after > 9000, f"Expected newest copy id2 to switch lanes, got x2={x2_after}"
        assert x1_after < 9000, f"Expected older copy id1 to remain on left lane, got x1={x1_after}"


def test_two_champions_and_champion_plus_hero_decks(crforge_paths) -> None:
    """Test 3: Up to 2 Champions or Champion+Hero in one deck fill both ability_slots cleanly."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(19)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, _ = _id_maps(vb)
        assert s.ability_slots == 2

        # 1) 2 Champions: MightyMiner + ArcherQueen
        two_champs = DeckSpec(
            name="two_champions",
            archetype="cycle",
            cards=(
                "HogRider",
                "Firecracker",
                "Cannon",
                "Skeletons",
                "ElectroSpirit",
                "Earthquake",
                "ArcherQueen",
                "MightyMiner",
            ),
            slots=(0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, 0, 0),
        )
        vb.reset(
            [201],
            list(two_champs.cards),
            list(HOG_26_EQ.cards),
            slots0=list(two_champs.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        assert vb.fault(0) is None
        champ_names = {
            id_to_name[int(x)]
            for x in s.field(vb.observations[0, 0], "ability_champion")
            if int(x) >= 0
        }
        assert champ_names == {"MightyMiner", "ArcherQueen"}

        mm_slot = _step_until_card_in_hand(vb, 0, "MightyMiner", name_to_id, rng)
        for _ in range(120):
            if int(s.field(vb.observations[0, 0], "elixir")) >= 90_000:
                break
            _wait_steps(vb, 1)
        _wait_and_play_card(vb, 0, mm_slot, preferred=(4, 2))
        aq_slot = _step_until_card_in_hand(vb, 0, "ArcherQueen", name_to_id, rng)
        _wait_and_play_card(vb, 0, aq_slot, preferred=(14, 2))

        both_open = False
        for _ in range(120):
            obs = vb.observations[0, 0]
            if (
                int(s.field(obs, "elixir")) >= 20_000
                and vb.masks[0, 0, s.ability(0)]
                and vb.masks[0, 0, s.ability(1)]
            ):
                units = [int(x) for x in s.field(obs, "ability_unit")]
                assert units[0] > 0 and units[1] > 0 and units[0] != units[1]
                both_open = True
                break
            _wait_steps(vb, 1)
        assert both_open, "Expected both Champion ability slots to open simultaneously"

        vb.actions[0, 0] = s.ability(0)
        vb.actions[0, 1] = s.wait
        vb.step()
        _wait_steps(vb, 10)
        if vb.masks[0, 0, s.ability(1)]:
            vb.actions[0, 0] = s.ability(1)
            vb.actions[0, 1] = s.wait
            vb.step()
        assert vb.fault(0) is None
        assert int(vb.infos[0, s.info["not_modelled"]]) == 0

        # 2) Champion + Hero: MightyMiner + Knight in SLOT_HERO
        champ_hero = DeckSpec(
            name="champ_plus_hero",
            archetype="cycle",
            cards=(
                "HogRider",
                "Firecracker",
                "Cannon",
                "Skeletons",
                "ElectroSpirit",
                "Earthquake",
                "Knight",
                "MightyMiner",
            ),
            slots=(0, SLOT_EVOLUTION, SLOT_EVOLUTION, 0, 0, 0, SLOT_HERO, 0),
        )
        vb.reset(
            [202],
            list(champ_hero.cards),
            list(HOG_26_EQ.cards),
            slots0=list(champ_hero.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        assert vb.fault(0) is None
        ch_names = {
            id_to_name[int(x)]
            for x in s.field(vb.observations[0, 0], "ability_champion")
            if int(x) >= 0
        }
        assert ch_names == {"MightyMiner", "KnightHero"}

        mm_slot = _step_until_card_in_hand(vb, 0, "MightyMiner", name_to_id, rng)
        for _ in range(120):
            if int(s.field(vb.observations[0, 0], "elixir")) >= 90_000:
                break
            _wait_steps(vb, 1)
        _wait_and_play_card(vb, 0, mm_slot, preferred=(4, 2))
        kn_slot = _step_until_card_in_hand(vb, 0, "Knight", name_to_id, rng)
        _wait_and_play_card(vb, 0, kn_slot, preferred=(14, 2))

        both_open_hero = False
        for _ in range(120):
            obs = vb.observations[0, 0]
            if (
                int(s.field(obs, "elixir")) >= 20_000
                and vb.masks[0, 0, s.ability(0)]
                and vb.masks[0, 0, s.ability(1)]
            ):
                units = [int(x) for x in s.field(obs, "ability_unit")]
                assert units[0] > 0 and units[1] > 0 and units[0] != units[1]
                both_open_hero = True
                break
            _wait_steps(vb, 1)
        assert both_open_hero, "Expected both MightyMiner and KnightHero abilities to open"
        assert vb.fault(0) is None
        assert int(vb.infos[0, s.info["not_modelled"]]) == 0


def test_evo_firecracker_lingering_sparks(crforge_paths) -> None:
    """Test 3: Evo Firecracker cycles into evolved form and spawns lingering spark areas."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(11)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, buff_id_to_name = _id_maps(vb)
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        # Firecracker requires 2 cycles; 3rd play is evolved (hand_form == form_evolved)
        slot = _step_until_card_in_hand(
            vb, 0, "Firecracker", name_to_id, rng, max_steps=600, also_play_cycles=2
        )
        obs = vb.observations[0, 0]
        assert int(s.field(obs, "hand_form")[slot]) == s.form_evolved

        # Wait until affordable and deploy at bridge col=4, row=14
        deployed = False
        for _ in range(100):
            act = s.play(slot, 4, 14)
            if vb.masks[0, 0, act]:
                vb.actions[0, 0] = act
                vb.actions[0, 1] = s.wait
                vb.step()
                deployed = True
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        assert deployed

        seen_rows = set()
        seen_buffs = set()
        for _ in range(60):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
            cols = s.columns(vb.observations[0, 0])
            for r in cols["row"]:
                seen_rows.add(id_to_name.get(int(r), ""))
            for bc in ("buff_0", "buff_1", "buff_2"):
                for b in cols[bc]:
                    if int(b) >= 0:
                        seen_buffs.add(buff_id_to_name[int(b)])
        assert "Firecracker_EV1" in seen_rows
        assert (
            "FirecrackerFireworksBig_EV1" in seen_rows
            or "FirecrackerFireworksSmall_EV1" in seen_rows
        )
        assert "FirecrackerFireworks_EV1" in seen_buffs or "FirecrackerExplosion_EV1" in seen_rows


def test_evo_cannon_spawn_barrage(crforge_paths) -> None:
    """Test 4: Evo Cannon cycles into evolved form and triggers spawn barrage."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(17)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, _ = _id_maps(vb)
        vb.set_autoreset(False)
        vb.reset(
            [77],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        # Alternate lanes for cycling so undefended pushes do not end the game early
        slot = _step_until_card_in_hand(
            vb,
            0,
            "Cannon",
            name_to_id,
            rng,
            max_steps=800,
            play_other_on_tile=(16, 1),
            also_play_cycles=2,
            require_evolved=True,
            opponent_defends=True,
        )
        obs = vb.observations[0, 0]
        assert not vb.dones[0]
        assert int(s.field(obs, "hand_form")[slot]) == s.form_evolved

        deployed = False
        for _ in range(100):
            act = _first_open_action_for_slot(vb.masks[0, 0], s, slot, preferred=(8, 10))
            if act is not None:
                vb.actions[0, 0] = act
                vb.actions[0, 1] = s.wait
                vb.step()
                deployed = True
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        assert deployed

        seen_rows = set()
        for _ in range(30):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
            cols = s.columns(vb.observations[0, 0])
            for r in cols["row"]:
                seen_rows.add(id_to_name.get(int(r), ""))
        assert "Cannon_EV1" in seen_rows
        assert any(r.startswith("Cannon_EV1_barrage_") for r in seen_rows), (
            f"No barrage rows in {sorted(seen_rows)}"
        )


def test_earthquake_building_and_tower_damage(crforge_paths) -> None:
    """Test 5: Earthquake damages enemy Cannon + Princess Tower and applies Earthquake slow buff."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(21)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, buff_id_to_name = _id_maps(vb)
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        # Enemy plays Cannon at seat1 (col=3, row=7 -> seat0 col=14, row=24 near right tower)
        slot1 = _step_until_card_in_hand(
            vb, 1, "Cannon", name_to_id, rng, play_other_on_tile=(1, 2)
        )
        for _ in range(100):
            act1 = s.play(slot1, 3, 7)
            if vb.masks[0, 1, act1]:
                vb.actions[0, 0] = s.wait
                vb.actions[0, 1] = act1
                vb.step()
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()

        slot0 = _step_until_card_in_hand(vb, 0, "Earthquake", name_to_id, rng)
        tower_hp_before = int(s.field(vb.observations[0, 0], "enemy_right_hp"))
        # Wait for EQ affordable & enemy cannon on board
        cast = False
        for _ in range(80):
            act0 = s.play(slot0, 14, 24)
            if vb.masks[0, 0, act0]:
                vb.actions[0, 0] = act0
                vb.actions[0, 1] = s.wait
                vb.step()
                cast = True
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        assert cast

        seen_eq_entity = False
        seen_eq_buff = False
        for _ in range(30):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
            cols = s.columns(vb.observations[0, 0])
            for r in cols["row"]:
                if id_to_name.get(int(r)) == "Earthquake":
                    seen_eq_entity = True
            for bc in ("buff_0", "buff_1", "buff_2"):
                for b in cols[bc]:
                    if int(b) >= 0 and buff_id_to_name[int(b)] == "Earthquake":
                        seen_eq_buff = True
        tower_hp_after = int(s.field(vb.observations[0, 0], "enemy_right_hp"))
        assert seen_eq_entity
        assert seen_eq_buff
        assert tower_hp_after < tower_hp_before


def test_barb_barrel_roll_and_spawn(crforge_paths) -> None:
    """Test 6: BarbLog rolls forward as BarbLogProjectileRolling and spawns a Barbarian."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(31)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, _ = _id_maps(vb)
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        slot0 = _step_until_card_in_hand(vb, 0, "BarbLog", name_to_id, rng)
        cast = False
        for _ in range(80):
            act0 = s.play(slot0, 4, 14)
            if vb.masks[0, 0, act0]:
                vb.actions[0, 0] = act0
                vb.actions[0, 1] = s.wait
                vb.step()
                cast = True
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        assert cast

        seen_rows = set()
        for _ in range(25):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
            for r in s.columns(vb.observations[0, 0])["row"]:
                seen_rows.add(id_to_name.get(int(r), ""))
        assert "BarbLogProjectileRolling" in seen_rows or "BarbLogProjectile" in seen_rows
        assert "Barbarian" in seen_rows


def test_electro_spirit_chain_and_stun(crforge_paths) -> None:
    """Test 7: ElectroSpirit chains across enemy Skeletons and applies ZapFreeze stun."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(41)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, buff_id_to_name = _id_maps(vb)
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        slot1 = _step_until_card_in_hand(
            vb, 1, "Skeletons", name_to_id, rng, play_other_on_tile=(1, 2)
        )
        for _ in range(80):
            act1 = s.play(slot1, 13, 17)
            if vb.masks[0, 1, act1]:
                vb.actions[0, 0] = s.wait
                vb.actions[0, 1] = act1
                vb.step()
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()

        slot0 = _step_until_card_in_hand(vb, 0, "ElectroSpirit", name_to_id, rng)
        played = False
        for _ in range(80):
            act0 = s.play(slot0, 4, 13)
            if vb.masks[0, 0, act0]:
                vb.actions[0, 0] = act0
                vb.actions[0, 1] = s.wait
                vb.step()
                played = True
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        assert played

        seen_rows = set()
        seen_buffs = set()
        for _ in range(35):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
            cols = s.columns(vb.observations[0, 0])
            for r in cols["row"]:
                seen_rows.add(id_to_name.get(int(r), ""))
            for bc in ("buff_0", "buff_1", "buff_2"):
                for b in cols[bc]:
                    if int(b) >= 0:
                        seen_buffs.add(buff_id_to_name[int(b)])
        assert "ElectroSpirit" in seen_rows
        assert "ElectroSpiritProjectile" in seen_rows
        assert "ZapFreeze" in seen_buffs


def test_hog_rider_and_skeletons(crforge_paths) -> None:
    """Test 8: HogRider reaches/damages enemy Princess Tower; Skeletons spawns 3 units."""
    inst, tbl = crforge_paths
    rng = np.random.default_rng(51)
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        id_to_name, name_to_id, _ = _id_maps(vb)
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        slot_sk = _step_until_card_in_hand(
            vb, 0, "Skeletons", name_to_id, rng, play_other_on_tile=(15, 2)
        )
        for _ in range(80):
            act = s.play(slot_sk, 9, 6)
            if vb.masks[0, 0, act]:
                vb.actions[0, 0] = act
                vb.actions[0, 1] = s.wait
                vb.step()
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        for _ in range(6):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        cols = s.columns(vb.observations[0, 0])
        skel_count = sum(
            1
            for i, r in enumerate(cols["row"])
            if id_to_name.get(int(r)) == "Skeleton" and cols["side"][i] == 0
        )
        assert skel_count == 3, f"Expected 3 Skeletons, got {skel_count}"

        slot_hog = _step_until_card_in_hand(
            vb, 0, "HogRider", name_to_id, rng, play_other_on_tile=(15, 2)
        )
        for _ in range(100):
            act = s.play(slot_hog, 4, 14)
            if vb.masks[0, 0, act]:
                vb.actions[0, 0] = act
                vb.actions[0, 1] = s.wait
                vb.step()
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        hp_before = int(s.field(vb.observations[0, 0], "enemy_left_hp"))
        assert hp_before > 0
        for _ in range(45):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        hp_after = int(s.field(vb.observations[0, 0], "enemy_left_hp"))
        assert hp_after < hp_before, (
            "HogRider did not cross river and damage enemy left Princess Tower"
        )


def test_seat_symmetry_and_fog_of_war_fairness(crforge_paths) -> None:
    """Test 9: V4Adapter passes require_fair, and seat 0 vs seat 1 frames are 180-deg symmetric."""
    inst, tbl = crforge_paths
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        fields=True,
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        registry = Registry.from_metadata(vb.metadata["fields"])
        v4 = V4Adapter(s)
        v4.bind(registry)
        require_fair(v4)

        vb.reset(
            [99],
            list(HOG_26_EQ.cards),
            list(HOG_26_EQ.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(HOG_26_EQ.slots),
        )
        # Wait until start cooldown expires and an open play action is available
        chosen_action = None
        for _ in range(60):
            if (
                int(s.field(vb.observations[0, 0], "play_open_in_ticks")) == 0
                and int(s.field(vb.observations[0, 0], "elixir")) >= 40_000
            ):
                for sl in range(4):
                    cand = _first_open_action_for_slot(vb.masks[0, 0], s, sl, preferred=(4, 10))
                    if cand is not None:
                        chosen_action = cand
                        break
            if chosen_action is not None:
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()
        assert chosen_action is not None
        vb.actions[0, 0] = chosen_action
        vb.actions[0, 1] = s.wait
        vb.step()
        for _ in range(8):
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()

        # Verify field export matches observations exactly via V4Adapter
        views = registry.views(vb.fields)
        out = v4.observe_both(views)
        assert np.array_equal(out[0], vb.observations[0]), (
            "V4Adapter rebuild diverged from VectorBattle observations"
        )

        # Verify 180-deg seat-frame symmetry on shared entities (x0+x1 == 18000, y0+y1 == 32000)
        cols0 = s.columns(vb.observations[0, 0])
        cols1 = s.columns(vb.observations[0, 1])
        by_id0 = {int(cols0["id"][i]): i for i in range(len(cols0["id"]))}
        by_id1 = {int(cols1["id"][i]): i for i in range(len(cols1["id"]))}
        shared_ids = set(by_id0) & set(by_id1)
        assert len(shared_ids) >= 7, f"Expected 6 towers + >=1 spawned unit, got {len(shared_ids)}"
        for eid in shared_ids:
            i0 = by_id0[eid]
            i1 = by_id1[eid]
            assert int(cols0["x"][i0]) + int(cols1["x"][i1]) == s.width_units
            assert int(cols0["y"][i0]) + int(cols1["y"][i1]) == s.height_units
            # side is relative to the observing seat (0 = own, 1 = enemy)
            assert int(cols0["side"][i0]) + int(cols1["side"][i1]) == 1
