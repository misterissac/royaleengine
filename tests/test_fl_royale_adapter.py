"""Tests and live CPU smoke test for CrforgeToFirstLightAdapter + FirstLight_CR Everlight."""

from __future__ import annotations

import gzip
import shutil
import statistics
from pathlib import Path

import numpy as np
import pytest
from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from sim.deck_pool import HOG_26_EQ, META_OPPONENT_DECKS, SLOT_EVOLUTION, SLOT_HERO, DeckSpec
from sim.jvm_utils import default_jvm_args, ensure_java_home, resolve_crforge_paths
from teachers.fl_royale_adapter import (
    DEFAULT_EVERLIGHT_CHECKPOINT,
    DEFAULT_FIRSTLIGHT_DIR,
    CrforgeToFirstLightAdapter,
    FirstLightBatchedPolicyOpponent,
    FirstLightCatalogIndex,
    FirstLightPolicyOpponent,
    _build_clean_firstlight_env,
)


@pytest.fixture(scope="module")
def crforge_paths():
    ensure_java_home()
    return resolve_crforge_paths()


@pytest.fixture(scope="module")
def fl_catalog() -> FirstLightCatalogIndex:
    if not DEFAULT_FIRSTLIGHT_DIR.is_dir():
        pytest.skip("third_party/FirstLight_CR not present")
    return FirstLightCatalogIndex(DEFAULT_FIRSTLIGHT_DIR)


def test_card_id_coverage_hog26_and_25_meta_decks(fl_catalog: FirstLightCatalogIndex) -> None:
    """All 8 Hog 2.6 EQ cards and 25 meta opponent decks resolve to FirstLight card IDs."""
    for card in HOG_26_EQ.cards:
        cid = fl_catalog.card_id(card)
        assert cid > 0
    for deck in META_OPPONENT_DECKS:
        for card in deck.cards:
            assert fl_catalog.card_id(card) > 0
    avail = fl_catalog.form_availability_for_deck(HOG_26_EQ.cards, HOG_26_EQ.slots)
    assert avail[1] == 1  # Firecracker Evo
    assert avail[2] == 1  # Cannon Evo
    assert avail[7] == 2  # MightyMiner Champion


def test_episode_config_observation_and_action_roundtrip(
    crforge_paths, fl_catalog: FirstLightCatalogIndex
) -> None:
    """Verify EpisodeConfigV1, FAIR ObservationV1 translation (both seats), and decoding."""
    inst, tbl = crforge_paths
    opp = META_OPPONENT_DECKS[0]
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )
        for seat in (0, 1):
            adapter = CrforgeToFirstLightAdapter(
                fl_catalog,
                vb.schema,
                vb.metadata["vocabulary"]["names"],
                seat=seat,
                own_deck=HOG_26_EQ.cards if seat == 0 else opp.cards,
                own_slots=HOG_26_EQ.slots if seat == 0 else opp.slots,
                enemy_deck=opp.cards if seat == 0 else HOG_26_EQ.cards,
                enemy_slots=opp.slots if seat == 0 else HOG_26_EQ.slots,
            )
            ep = adapter.build_episode_config()
            assert ep["version"] == "episode-config.v1"
            assert ep["observation_tier"] == "fair"
            assert len(ep["deck0"]) == 8 and len(ep["deck1"]) == 8

            # Step 22 decisions (~110 ticks) so play opens and cards are affordable
            if seat == 0:
                for _ in range(22):
                    vb.actions[0, 0] = vb.schema.wait
                    vb.actions[0, 1] = vb.schema.wait
                    vb.step()

            obs_dict = adapter.build_observation(vb.observations[0, seat], vb.masks[0, seat])
            assert obs_dict["version"] == "observation.v1"
            assert obs_dict["tier"] == "fair"
            assert obs_dict["owner"] == seat
            assert len(obs_dict["towers"]) == 6

            # Strict Fog-of-War: opponent has private_state_visible == False and no hand/elixir
            own_p = next(p for p in obs_dict["players"] if p["owner"] == seat)
            enemy_p = next(p for p in obs_dict["players"] if p["owner"] == 1 - seat)
            assert own_p["private_state_visible"] is True
            assert len(own_p["hand"]) == 4
            assert enemy_p["private_state_visible"] is False
            assert "hand" not in enemy_p and "elixir_exact" not in enemy_p

            # ActionV1 -> crforge round-trip on an open slot/tile
            open_slot = next(
                sl for sl, ok in enumerate(obs_dict["action_mask"]["hand_slots"]) if ok
            )
            rows = obs_dict["action_mask"]["placement_masks"][str(open_slot)]["row_major"]
            gy, gx = next((y, x) for y in range(32) for x in range(18) if rows[y][x])
            cr_act = adapter.action_to_crforge(
                [{"kind": "play_card", "hand_slot": open_slot, "target_grid": [gx, gy]}],
                vb.observations[0, seat],
                vb.masks[0, seat],
            )
            assert cr_act != vb.schema.wait
            assert vb.masks[0, seat, cr_act], "Translated action must be legal in crforge mask"


def test_everlight_live_smoke_vs_scripted_bot(
    crforge_paths, fl_catalog: FirstLightCatalogIndex
) -> None:
    """Live CPU smoke test driving FirstLight_CR Everlight against ScriptedBot in crforge."""
    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        pytest.skip("Everlight checkpoint not present")
    inst, tbl = crforge_paths
    opp = META_OPPONENT_DECKS[0]  # hog_26_musk
    rng = np.random.default_rng(77)

    with (
        VectorBattle(
            1,
            1,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=5, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as vb,
        FirstLightPolicyOpponent(DEFAULT_EVERLIGHT_CHECKPOINT, device="cpu") as fl_opp,
    ):
        vb.reset(
            [42],
            list(HOG_26_EQ.cards),
            list(opp.cards),
            slots0=list(HOG_26_EQ.slots),
            slots1=list(opp.slots),
        )
        bot = ScriptedBot()
        bot.bind(vb)

        adapter = CrforgeToFirstLightAdapter(
            fl_catalog,
            vb.schema,
            vb.metadata["vocabulary"]["names"],
            seat=0,
            own_deck=HOG_26_EQ.cards,
            own_slots=HOG_26_EQ.slots,
            enemy_deck=opp.cards,
            enemy_slots=opp.slots,
            episode_id="phase0-everlight-smoke",
            seed=42,
        )
        start_resp = fl_opp.start_episode(adapter, vb.observations[0, 0], vb.masks[0, 0])
        assert start_resp["ok"] is True

        steps = 0
        for _ in range(200):
            obs0, mask0 = vb.observations[0, 0], vb.masks[0, 0]
            obs1, mask1 = vb.observations[0, 1], vb.masks[0, 1]
            vb.actions[0, 0] = fl_opp.step_action(adapter, obs0, mask0)
            vb.actions[0, 1] = bot(obs1, mask1, rng)
            vb.step()
            steps += 1
            assert vb.fault(0) is None
            if vb.dones[0]:
                break

        mean_ms = (
            statistics.mean(fl_opp.inference_ms_history) if fl_opp.inference_ms_history else 0.0
        )
        print(
            f"\n[Everlight Smoke] steps={steps} non_wait={adapter.stats.non_wait_actions} "
            f"snapped={adapter.stats.snapped_actions} rejected={adapter.stats.rejected_actions} "
            f"mean_infer_ms={mean_ms:.2f} unmapped={sorted(adapter.unmapped_entity_names)}"
        )
        assert steps >= 150 or bool(vb.dones[0])
        assert adapter.stats.non_wait_actions > 0, "Everlight played zero cards during live match"
        assert adapter.stats.rejected_actions == 0, (
            f"Unexpected illegal rejections: {adapter.stats.rejected_actions}"
        )


def _play_first_open_slot(vb: VectorBattle, seat: int, slot: int, col: int, row: int) -> bool:
    s = vb.schema
    n_tiles = s.cols * s.rows
    start = 1 + slot * n_tiles
    cand = s.play(slot, col, row)
    if not vb.masks[0, seat, cand]:
        open_offsets = np.flatnonzero(vb.masks[0, seat, start : start + n_tiles])
        if len(open_offsets) == 0:
            return False
        cand = int(start + open_offsets[0])
    vb.actions[0, seat] = cand
    vb.actions[0, 1 - seat] = s.wait
    vb.step()
    for _ in range(6):
        vb.actions[0, 0] = s.wait
        vb.actions[0, 1] = s.wait
        vb.step()
    return True


def test_dual_champion_and_hero_ability_translation(
    crforge_paths, fl_catalog: FirstLightCatalogIndex
) -> None:
    """Verify dual ability slot translation for Champion+Hero decks (ABILITY_SLOTS == 2)."""
    inst, tbl = crforge_paths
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
    with VectorBattle(
        1,
        1,
        install=inst,
        tables=tbl,
        config=LadderConfig(decision_ticks=5, max_ticks=6000),
        jvm_args=default_jvm_args(),
    ) as vb:
        s = vb.schema
        names = vb.metadata["vocabulary"]["names"]
        name_to_id = {n: i for i, n in enumerate(names)}
        mm_id = name_to_id["MightyMiner"]
        kn_id = name_to_id["Knight"]

        vb.reset(
            [202],
            list(champ_hero.cards),
            list(HOG_26_EQ.cards),
            slots0=list(champ_hero.slots),
            slots1=list(HOG_26_EQ.slots),
        )

        # Wait until elixir >= 9.0, deploy both MightyMiner and Hero Knight onto arena
        played_mm = False
        played_kn = False
        for _ in range(300):
            obs0 = vb.observations[0, 0]
            hand = [int(x) for x in s.field(obs0, "hand_card")]
            pending = [int(x) for x in s.field(obs0, "hand_pending")]
            elixir = int(s.field(obs0, "elixir"))
            if not played_mm:
                if mm_id in hand and not pending[hand.index(mm_id)]:
                    if elixir >= 90_000 and _play_first_open_slot(vb, 0, hand.index(mm_id), 4, 2):
                        played_mm = True
                        continue
                elif elixir >= 40_000:
                    played_other = False
                    for sl in range(4):
                        if not pending[sl] and _play_first_open_slot(vb, 0, sl, 15, 2):
                            played_other = True
                            break
                    if played_other:
                        continue
            elif not played_kn:
                if kn_id in hand and not pending[hand.index(kn_id)]:
                    if _play_first_open_slot(vb, 0, hand.index(kn_id), 14, 2):
                        played_kn = True
                        continue
                elif elixir >= 40_000:
                    played_other = False
                    for sl in range(4):
                        if not pending[sl] and _play_first_open_slot(vb, 0, sl, 15, 2):
                            played_other = True
                            break
                    if played_other:
                        continue
            elif vb.masks[0, 0, s.ability(0)] and vb.masks[0, 0, s.ability(1)]:
                break
            vb.actions[0, 0] = s.wait
            vb.actions[0, 1] = s.wait
            vb.step()

        assert played_mm and played_kn
        assert vb.masks[0, 0, s.ability(0)] and vb.masks[0, 0, s.ability(1)]

        adapter = CrforgeToFirstLightAdapter(
            fl_catalog,
            s,
            names,
            seat=0,
            own_deck=champ_hero.cards,
            own_slots=champ_hero.slots,
            enemy_deck=HOG_26_EQ.cards,
            enemy_slots=HOG_26_EQ.slots,
            episode_id="phase0-dual-ability",
            seed=202,
        )
        obs_dict = adapter.build_observation(vb.observations[0, 0], vb.masks[0, 0])
        own_p = next(p for p in obs_dict["players"] if p["owner"] == 0)
        ab_states = own_p["ability_runtime_states"]
        ab_sources = obs_dict["action_mask"]["ability_sources"]

        assert len(ab_states) == 2
        assert len(ab_sources) == 2
        assert obs_dict["action_mask"]["kinds"]["activate_ability"] is True
        assert {st["ability_id"] for st in ab_states} == {
            "MightyMinerLaneSwitch",
            "Knight_hero_Ability",
        }

        for st in ab_states:
            uid = st["source_entity"]
            slot_idx = int(st["attributes"]["controller_slot"])
            cr_act = adapter.action_to_crforge(
                [{"kind": "activate_ability", "source_entity": uid}],
                vb.observations[0, 0],
                vb.masks[0, 0],
            )
            assert cr_act == s.ability(slot_idx)
            assert vb.masks[0, 0, cr_act]

        knight_cid = fl_catalog.card_id("Knight")
        mm_cid = fl_catalog.card_id("MightyMiner")
        entity_cids = {e["card_id"] for e in obs_dict["entities"]}
        assert knight_cid in entity_cids and mm_cid in entity_cids


def test_everlight_batched_multisession_smoke(
    crforge_paths, fl_catalog: FirstLightCatalogIndex
) -> None:
    """Verify multi-session batched Everlight subprocess (`act_batch`) on 2 concurrent envs."""
    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        pytest.skip("Everlight checkpoint not present")
    inst, tbl = crforge_paths
    opp0 = META_OPPONENT_DECKS[0]
    opp1 = META_OPPONENT_DECKS[1]
    rng = np.random.default_rng(123)

    with (
        VectorBattle(
            2,
            1,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=10, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as vb,
        FirstLightBatchedPolicyOpponent(
            DEFAULT_EVERLIGHT_CHECKPOINT, device="cpu", sample=True
        ) as fl_batch,
    ):
        vb.reset(
            [42, 43],
            [list(HOG_26_EQ.cards), list(HOG_26_EQ.cards)],
            [list(opp0.cards), list(opp1.cards)],
            slots0=[list(HOG_26_EQ.slots), list(HOG_26_EQ.slots)],
            slots1=[list(opp0.slots), list(opp1.slots)],
        )
        bot = ScriptedBot()
        bot.bind(vb)

        adapters = [
            CrforgeToFirstLightAdapter(
                fl_catalog,
                vb.schema,
                vb.vocabulary,
                seat=0,
                own_deck=HOG_26_EQ.cards,
                own_slots=HOG_26_EQ.slots,
                enemy_deck=opp.cards,
                enemy_slots=opp.slots,
                episode_id=f"batch-ep-{i}",
                seed=42 + i,
            )
            for i, opp in enumerate((opp0, opp1))
        ]
        for i, ad in enumerate(adapters):
            resp = fl_batch.start_session(f"env_{i}", ad, vb.observations[i, 0], vb.masks[i, 0])
            assert resp["ok"] is True

        for _ in range(70):
            items = [
                (f"env_{i}", adapters[i], vb.observations[i, 0], vb.masks[i, 0]) for i in range(2)
            ]
            fl_acts = fl_batch.step_batch(items)
            for i in range(2):
                vb.actions[i, 0] = fl_acts[i]
                vb.actions[i, 1] = bot(vb.observations[i, 1], vb.masks[i, 1], rng)
            vb.step()
            assert vb.fault(0) is None and vb.fault(1) is None

        assert sum(ad.stats.non_wait_actions for ad in adapters) > 0
        assert sum(ad.stats.rejected_actions for ad in adapters) == 0


def test_catalog_index_loads_uncompressed_kaggle_json_layout(
    tmp_path: Path, fl_catalog: FirstLightCatalogIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kaggle auto-decompresses `.json.gz` dataset members to `.json` and honors FIRSTLIGHT_DIR."""
    src_comp = DEFAULT_FIRSTLIGHT_DIR / "native_runner" / "data" / "competitive"
    dst_comp = tmp_path / "native_runner" / "data" / "competitive"
    dst_comp.mkdir(parents=True)

    shutil.copy2(src_comp / "card_support.json", dst_comp / "card_support.json")
    for stem in ("card_specs", "projectiles", "model_catalogs"):
        (dst_comp / f"{stem}.json").write_bytes(
            gzip.decompress((src_comp / f"{stem}.json.gz").read_bytes())
        )

    assert list(dst_comp.glob("*.json.gz")) == []
    kaggle_catalog = FirstLightCatalogIndex(tmp_path)
    assert kaggle_catalog.cards_by_id.keys() == fl_catalog.cards_by_id.keys()
    assert kaggle_catalog.abilities_by_id.keys() == fl_catalog.abilities_by_id.keys()
    assert kaggle_catalog.proj_global_by_name == fl_catalog.proj_global_by_name

    monkeypatch.setenv("FIRSTLIGHT_DIR", str(tmp_path))
    env_catalog_default = FirstLightCatalogIndex()
    env_catalog_none = FirstLightCatalogIndex(None)
    assert env_catalog_default.root == tmp_path.resolve()
    assert env_catalog_none.root == tmp_path.resolve()
    assert env_catalog_default.cards_by_id.keys() == fl_catalog.cards_by_id.keys()

    with pytest.raises(FileNotFoundError):
        FirstLightCatalogIndex(tmp_path / "missing_firstlight_dir")


def test_clean_firstlight_env_and_posix_spawn_ping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DDP env stripping, file-backed stderr (no pipe), and wait_ready ping."""
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("NCCL_IB_DISABLE", "1")
    monkeypatch.setenv("TORCHELASTIC_MAX_RESTARTS", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("PJRT_DEVICE", "TPU")
    monkeypatch.setenv("XRT_TPU_CONFIG", "localservice;0;localhost:51011")
    monkeypatch.setenv("TPU_NAME", "local")
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_enable_async_collective_fusion=true")

    cpu_env = _build_clean_firstlight_env(DEFAULT_FIRSTLIGHT_DIR, device="cpu")
    for leaked in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "NCCL_IB_DISABLE",
        "TORCHELASTIC_MAX_RESTARTS",
        "PJRT_DEVICE",
        "XRT_TPU_CONFIG",
        "TPU_NAME",
        "XLA_FLAGS",
        "LIBTPU_INIT_ARGS",
    ):
        assert leaked not in cpu_env
    assert cpu_env["PYTHONPATH"] == str(DEFAULT_FIRSTLIGHT_DIR)
    assert cpu_env["OMP_NUM_THREADS"] == "1"
    assert cpu_env["MKL_NUM_THREADS"] == "1"
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""

    cuda_env = _build_clean_firstlight_env(DEFAULT_FIRSTLIGHT_DIR, device="cuda:1")
    assert cuda_env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert "RANK" not in cuda_env

    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        pytest.skip("Everlight checkpoint not present")
    fl_opp = FirstLightBatchedPolicyOpponent(DEFAULT_EVERLIGHT_CHECKPOINT, device="cpu")
    try:
        fl_opp.start_process(wait_ready=True)
        assert fl_opp._proc is not None and fl_opp._proc.poll() is None
        assert fl_opp._proc.stderr is None
        assert fl_opp._stderr_file is not None
        pong = fl_opp.ping()
        assert pong["ok"] is True
        assert pong["device"] == "cpu"
    finally:
        fl_opp.close()
    assert fl_opp._proc is None
    assert fl_opp._stderr_file is None


def test_everlight_building_subcell_offset_and_live_building_play(
    crforge_paths, fl_catalog: FirstLightCatalogIndex
) -> None:
    """Verify building model_subcell_offset contract and live Everlight building plays."""
    if not DEFAULT_EVERLIGHT_CHECKPOINT.is_file():
        pytest.skip("Everlight checkpoint not present")
    inst, tbl = crforge_paths
    xbow_deck = next(d for d in META_OPPONENT_DECKS if d.name == "xbow_30")
    own_decks = [HOG_26_EQ, HOG_26_EQ, xbow_deck, xbow_deck]
    enemy_deck = META_OPPONENT_DECKS[0]
    rng = np.random.default_rng(314)

    with (
        VectorBattle(
            4,
            2,
            install=inst,
            tables=tbl,
            config=LadderConfig(decision_ticks=10, max_ticks=6000),
            jvm_args=default_jvm_args(),
        ) as vb,
        FirstLightBatchedPolicyOpponent(
            DEFAULT_EVERLIGHT_CHECKPOINT, device="cpu", sample=True
        ) as fl_batch,
    ):
        fl_batch.start_process(wait_ready=True)
        vb.reset(
            [101, 102, 103, 104],
            [list(d.cards) for d in own_decks],
            [list(enemy_deck.cards)] * 4,
            slots0=[list(d.slots) for d in own_decks],
            slots1=[list(enemy_deck.slots)] * 4,
        )
        # Step until elixir allows Cannon (3) / Tesla (4) / Xbow (6)
        for _ in range(32):
            vb.actions[:] = vb.schema.wait
            vb.step()

        # Verify model_subcell_offset on 3x3 Cannon (env 0) and 2x2 Tesla (env 2)
        for env_idx, d in enumerate(own_decks):
            ad = CrforgeToFirstLightAdapter(
                fl_catalog,
                vb.schema,
                vb.vocabulary,
                seat=0,
                own_deck=d.cards,
                own_slots=d.slots,
                enemy_deck=enemy_deck.cards,
                enemy_slots=enemy_deck.slots,
                episode_id=f"offset-check-{env_idx}",
                seed=100 + env_idx,
            )
            obs_d = ad.build_observation(vb.observations[env_idx, 0], vb.masks[env_idx, 0])
            hand_ids = obs_d["players"][0]["hand"]
            for sl, cid in enumerate(hand_ids):
                pm = obs_d["action_mask"]["placement_masks"].get(str(sl))
                if pm is None:
                    continue
                meta = fl_catalog.cards_by_id[cid]
                if meta.building_footprint is not None:
                    fw, fh = meta.building_footprint
                    expected = [0.5 if fw % 2 == 0 else 0.0, 0.5 if fh % 2 == 0 else 0.0]
                    assert pm["footprint_width_tiles"] == fw
                    assert pm["footprint_height_tiles"] == fh
                    assert pm["model_subcell_offset"] == expected
                else:
                    assert "model_subcell_offset" not in pm

        # Live batched games: confirm Everlight actually plays >= 1 stationary building
        vb.reset(
            [201, 202, 203, 204],
            [list(d.cards) for d in own_decks],
            [list(enemy_deck.cards)] * 4,
            slots0=[list(d.slots) for d in own_decks],
            slots1=[list(enemy_deck.slots)] * 4,
        )
        bot = ScriptedBot()
        bot.bind(vb)
        adapters = [
            CrforgeToFirstLightAdapter(
                fl_catalog,
                vb.schema,
                vb.vocabulary,
                seat=0,
                own_deck=d.cards,
                own_slots=d.slots,
                enemy_deck=enemy_deck.cards,
                enemy_slots=enemy_deck.slots,
                episode_id=f"bldg-ep-{i}",
                seed=201 + i,
            )
            for i, d in enumerate(own_decks)
        ]
        for i, ad in enumerate(adapters):
            fl_batch.start_session(f"env_{i}", ad, vb.observations[i, 0], vb.masks[i, 0])

        s = vb.schema
        n_tiles = s.cols * s.rows
        building_plays = 0
        for step_idx in range(180):
            items = [
                (f"env_{i}", adapters[i], vb.observations[i, 0], vb.masks[i, 0]) for i in range(4)
            ]
            fl_acts = fl_batch.step_batch(items)
            for i, act_v in enumerate(fl_acts):
                if 1 <= act_v < 1 + 4 * n_tiles:
                    slot = (act_v - 1) // n_tiles
                    hand_vocab = int(s.field(vb.observations[i, 0], "hand_card")[slot])
                    cid = adapters[i]._card_id_from_vocab(hand_vocab)
                    if (
                        cid is not None
                        and fl_catalog.cards_by_id[cid].building_footprint is not None
                    ):
                        building_plays += 1
                vb.actions[i, 0] = act_v
                vb.actions[i, 1] = bot(vb.observations[i, 1], vb.masks[i, 1], rng)
            vb.step()
            for i in range(4):
                assert vb.fault(i) is None
                if vb.dones[i]:
                    d = own_decks[i]
                    vb.reset_one(
                        i,
                        300 + step_idx * 4 + i,
                        list(d.cards),
                        list(enemy_deck.cards),
                        slots0=list(d.slots),
                        slots1=list(enemy_deck.slots),
                    )
                    fl_batch.start_session(
                        f"env_{i}", adapters[i], vb.observations[i, 0], vb.masks[i, 0]
                    )
            if building_plays >= 2:
                break

        assert building_plays >= 1, "Expected Everlight to play at least one stationary building"
        assert sum(ad.stats.rejected_actions for ad in adapters) == 0
