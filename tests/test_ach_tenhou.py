"""Real Tenhou (seedless) ingestion: wall reconstruction, replay parity and shard writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ach.data import load_shard, save_shard
from ach.features import encode_full_phase0_step
from ach.real_data import (
    RoundJob,
    TenhouRef,
    build_ach_replayer,
    build_phase0_shards_from_tenhou_refs,
    is_eligible_tenhou_events,
    select_tenhou_refs,
    split_tenhou_refs,
)
from mahjax.common.action import Action
from mahjax.ui import mjai
from mahjax.ui.rules import Rules, rules_for
from mahjong_rl.data.mjai_parquet_converter import parse_mjai_events_to_rounds
from mahjong_rl.features.obs_2d import clean_auto_reset_state

ENV_ID = "red_4p"
SEED = 7
MAX_ROUND_STEPS = 240


def _make_seedless_round() -> Tuple[List[Dict[str, Any]], List[Dict[str, np.ndarray]], List[int], List[int]]:
    """Play one full kyoku and return (seedless events, reference features, actions, actors)."""
    rules: Rules = rules_for(ENV_ID)
    env = mjai._replay_env(ENV_ID, "single")[0]  # noqa: SLF001 - share the UI replay env
    step_fn = jax.jit(env.step)
    root = jax.random.PRNGKey(SEED)
    state = env.init(jax.random.fold_in(root, 0))

    events: List[Dict[str, Any]] = [
        {"type": "start_game", "kyoku_first": 0, "aka_flag": True},
    ]
    events += mjai.start_kyoku_events(rules, state)
    ref_features: List[Dict[str, np.ndarray]] = []
    actions: List[int] = []
    actors: List[int] = []

    for step in range(MAX_ROUND_STEPS):
        if bool(rules.is_round_over(state)):
            break
        mask = np.asarray(state.legal_action_mask, dtype=bool)
        legal = np.flatnonzero(mask)
        assert legal.size > 0
        # A cheap deterministic policy: prefer a win, then the rule-based player.
        if mask[rules.TSUMO]:
            action = int(rules.TSUMO)
        elif mask[rules.RON]:
            action = int(rules.RON)
        else:
            action = int(np.random.default_rng(SEED + step).choice(legal))
            if not mask[action]:
                action = int(legal[0])
        pre = state
        if mask.sum() > 1 and action != Action.DUMMY:
            ref_features.append(
                {
                    k: np.asarray(v)
                    for k, v in jax.device_get(encode_full_phase0_step(clean_auto_reset_state(pre))).items()
                }
            )
            actions.append(int(action))
            actors.append(int(pre.current_player))
        post = step_fn(pre, jnp.int32(action), jax.random.fold_in(root, step + 1))
        events += mjai.encode_step(rules, pre, action, post, win=None)
        state = post

    assert bool(rules.is_round_over(state)), "the generated kyoku did not finish"
    events.append(mjai.end_kyoku_event())
    events.append(mjai.end_game_event(rules.scores(state)))
    assert ref_features, "the generated kyoku produced no non-trivial decisions"
    return events, ref_features, actions, actors


@pytest.fixture(scope="module")
def seedless_game() -> Tuple[List[Dict[str, Any]], List[Dict[str, np.ndarray]], List[int], List[int]]:
    return _make_seedless_round()


def test_parser_reconstructs_seedless_wall(seedless_game: Tuple[Any, ...]) -> None:
    events, _, actions, _ = seedless_game
    rounds = parse_mjai_events_to_rounds(events, max_events_per_round=128)
    assert len(rounds) == 1
    pr = rounds[0]
    # The explicit action stream must be a subset of the actions we generated
    # (draws are deck placement, not actions; implicit PASS is added by replay).
    explicit = [int(a) for a in pr.ev_actions[: pr.n_events] if int(a) >= 0]
    assert explicit, "parser produced no explicit actions"
    # An exhaustive draw appends a table-wide `ryukyoku` marker, which the
    # parser normalises to KYUUSHU even though the round ended automatically.
    assert all(a in actions for a in explicit if a != Action.KYUUSHU)


def test_replayer_matches_reference_features(seedless_game: Tuple[Any, ...]) -> None:
    events, ref, actions, actors = seedless_game
    rounds = parse_mjai_events_to_rounds(events, max_events_per_round=128)
    assert len(rounds) == 1
    pr = rounds[0]
    ranks = np.argmax(pr.final_rank_matrix_4x4, axis=-1).astype(np.uint8)
    job = RoundJob(
        deck=np.asarray(pr.deck, dtype=np.int8),
        round_num=int(pr.round_num),
        honba=int(pr.honba),
        kyotaku=int(pr.kyotaku),
        dealer=int(pr.dealer),
        init_wind=np.asarray(pr.init_wind, dtype=np.int8),
        scores=np.asarray(pr.scores, dtype=np.int32),
        ev_actors=np.asarray(pr.ev_actors, dtype=np.int8),
        ev_actions=np.asarray(pr.ev_actions, dtype=np.int32),
        n_events=int(pr.n_events),
        game_id=123,
        ref_order=0,
        final_rank=ranks,
    )
    replayer = build_ach_replayer(max_steps_per_round=200, use_pmap=False)
    inputs = (
        job.deck[None],
        np.asarray([job.round_num], dtype=np.int8),
        np.asarray([job.honba], dtype=np.int32),
        np.asarray([job.kyotaku], dtype=np.int8),
        np.asarray([job.dealer], dtype=np.int8),
        job.init_wind[None],
        job.scores[None],
        job.ev_actors[None],
        job.ev_actions[None],
        np.asarray([job.n_events], dtype=np.int32),
    )
    valid_mask, clean, enc, acts, cps = jax.device_get(replayer(*inputs))
    assert bool(clean[0])
    n = int(valid_mask[0].sum())
    assert n == len(actions)
    assert np.array_equal(np.asarray(acts[0])[valid_mask[0]], np.asarray(actions, dtype=np.int32))
    assert np.array_equal(np.asarray(cps[0])[valid_mask[0]], np.asarray(actors, dtype=np.int32))
    for k in ("event_tokens", "event_mask", "legal_mask", "belief_counts", "opp_tenpai"):
        got = np.asarray(enc[k][0])[valid_mask[0]]
        want = np.stack([f[k] for f in ref])
        assert np.array_equal(got.astype(want.dtype), want), k
    for k in ("spatial_obs", "priv_opp_hands", "priv_opp_red", "priv_live_wall"):
        got = np.asarray(enc[k][0])[valid_mask[0]].astype(np.float32)
        want = np.stack([f[k] for f in ref]).astype(np.float32)
        assert np.allclose(got, want, atol=2e-3, rtol=0.0), k


def test_tenhou_shard_writer_roundtrip(seedless_game: Tuple[Any, ...], tmp_path: Path) -> None:
    events, ref, actions, _ = seedless_game
    game_dir = tmp_path / "tenhou-houou-2024"
    game_dir.mkdir()
    (game_dir / "2024010100gm-test.mjai.json").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in events), encoding="utf-8"
    )
    refs = [
        TenhouRef(
            archive=game_dir,
            member="2024010100gm-test.mjai.json",
            year=2024,
            order=0,
            game_id=42,
        )
    ]
    out = tmp_path / "shards"
    summary = build_phase0_shards_from_tenhou_refs(
        refs,
        out,
        split="train",
        round_batch_size=1,
        max_steps_per_round=200,
        shard_size=10_000,
        shard_format="npz",
        compress=True,
        use_pmap=False,
        resume=False,
        min_clean_rate=0.99,
        verbose=False,
    )
    assert summary["rounds_clean"] == 1
    assert summary["games_processed"] == 1
    assert summary["steps_written"] == len(actions)
    shards = sorted(out.glob("phase0_shard_*.npz"))
    assert len(shards) == 1
    data = load_shard(shards[0])
    assert data["action_id"].size == len(actions)
    assert np.array_equal(data["action_id"], np.asarray(actions, dtype=np.uint8))
    assert np.array_equal(data["game_id"], np.full(len(actions), 42, dtype=np.int64))
    assert np.all(data["legal_mask"][np.arange(len(actions)), data["action_id"]])
    assert np.allclose(
        data["spatial_obs"].astype(np.float32),
        np.stack([f["spatial_obs"] for f in ref]).astype(np.float32),
        atol=2e-3,
        rtol=0.0,
    )

    # A completed split is reused, but a changed selection/config is rejected
    # instead of silently appending mismatched shards.
    reused = build_phase0_shards_from_tenhou_refs(
        refs,
        out,
        split="train",
        round_batch_size=1,
        max_steps_per_round=200,
        shard_size=10_000,
        shard_format="npz",
        compress=True,
        use_pmap=False,
        resume=True,
        verbose=False,
    )
    assert reused["games_processed"] == summary["games_processed"]
    with pytest.raises(RuntimeError, match="different selection/config"):
        build_phase0_shards_from_tenhou_refs(
            refs,
            out,
            split="train",
            round_batch_size=1,
            max_steps_per_round=200,
            max_events_per_round=64,
            shard_size=10_000,
            shard_format="npz",
            compress=True,
            use_pmap=False,
            resume=True,
            verbose=False,
        )


def test_rule_purity_filter() -> None:
    base = [{"type": "start_game", "kyoku_first": 0, "aka_flag": True}]
    assert is_eligible_tenhou_events(base)
    assert not is_eligible_tenhou_events([{"type": "start_game", "kyoku_first": 4, "aka_flag": True}])
    assert not is_eligible_tenhou_events([{"type": "start_game", "kyoku_first": 0, "aka_flag": False}])
    assert not is_eligible_tenhou_events(base + [{"type": "timeout"}])
    assert not is_eligible_tenhou_events([{"type": "start_game", "kyoku_first": 0, "aka_flag": True, "sanma": True}])


def test_year_selection_newest_first_and_balanced(tmp_path: Path) -> None:
    members = {
        2024: [f"2024{i:04d}.zst" for i in range(100)],
        2025: [f"2025{i:04d}.zst" for i in range(100)],
        2026: [f"2026{i:04d}.zst" for i in range(100)],
    }
    for year, names in members.items():
        (tmp_path / f"tenhou-houou-{year}.tar").touch()

    # Default: the newest N games across all selected years.
    newest = select_tenhou_refs(members, max_games=30, data_dir=tmp_path)
    assert len(newest) == 30
    assert {r.year for r in newest} == {2026}
    assert [r.member for r in newest] == members[2026][-30:]
    assert len({r.game_id for r in newest}) == 30
    # Refs are emitted oldest-to-newest so val stays the newest 5%.
    assert [r.member for r in newest] == sorted(r.member for r in newest)
    train, val = split_tenhou_refs(newest, 0.95)
    assert len(train) + len(val) == 30
    assert len(train) == int(round(30 * 0.95))
    assert val == newest[-len(val) :]

    # Crossing a year boundary takes the tail of the next-oldest year.
    crossed = select_tenhou_refs(members, max_games=150, data_dir=tmp_path)
    assert len(crossed) == 150
    assert {r.year for r in crossed} == {2025, 2026}
    assert [r.member for r in crossed if r.year == 2026] == members[2026]
    assert [r.member for r in crossed if r.year == 2025] == members[2025][-50:]

    # Balanced mode still spans all years evenly.
    balanced = select_tenhou_refs(members, max_games=30, data_dir=tmp_path, selection="balanced")
    assert len(balanced) == 30
    assert {r.year for r in balanced} == {2024, 2025, 2026}
    assert len({r.game_id for r in balanced}) == 30
    assert [r.year for r in balanced] == sorted(r.year for r in balanced)
    for year in (2024, 2025, 2026):
        names = [r.member for r in balanced if r.year == year]
        assert names == sorted(names)


def test_compressed_shard_roundtrip(tmp_path: Path) -> None:
    arrays = {
        "action_id": np.array([1, 2, 3], dtype=np.uint8),
        "final_rank": np.array([0, 1, 2], dtype=np.uint8),
        "game_id": np.array([9, 9, 9], dtype=np.int64),
        "spatial_obs": np.zeros((3, 34, 104), dtype=np.float16),
    }
    path = save_shard(tmp_path, 0, arrays, compress=True, compresslevel=1)
    loaded = load_shard(path)
    assert np.array_equal(loaded["action_id"], arrays["action_id"])
    assert np.array_equal(loaded["game_id"], arrays["game_id"])


def test_compile_oom_retry_halves_batch() -> None:
    from ach.real_data import _build_split_with_oom_retry

    calls = []

    def build(batch: int) -> Dict[str, Any]:
        calls.append(batch)
        if batch > 8:
            raise RuntimeError(
                "RESOURCE_EXHAUSTED: E1000: CompileTimeHbmOom: Ran out of memory on HBM, the total "
                "memory required for HLO temporaries (60.80G) exceeds available HBM (15.75G)."
            )
        return {"batch": batch}

    result = _build_split_with_oom_retry("train", build, round_batch_size=64, verbose=False)
    assert result == {"batch": 8}
    assert calls == [64, 32, 16, 8]


def test_non_oom_errors_are_not_retried() -> None:
    from ach.real_data import _build_split_with_oom_retry

    calls = []

    def build(batch: int) -> Dict[str, Any]:
        calls.append(batch)
        raise ValueError("bad shard")

    with pytest.raises(ValueError, match="bad shard"):
        _build_split_with_oom_retry("train", build, round_batch_size=64, verbose=False)
    assert calls == [64]


def test_phase1_source_parity_checks_private_tensors_and_openings(seedless_game, tmp_path):
    from ach.phase1_data import build_macro_source_dataset, run_source_shard_parity

    events, _, _, _ = seedless_game
    raw = tmp_path / "raw"
    raw.mkdir()
    member = "2024010100gm-test.mjai.json"
    (raw / member).write_text("\n".join(json.dumps(e) for e in events))
    ref = TenhouRef(raw, member, 2024, 0, 42)
    summary = build_phase0_shards_from_tenhou_refs(
        [ref],
        tmp_path / "shards",
        split="val",
        round_batch_size=1,
        max_steps_per_round=200,
        shard_size=10000,
        resume=False,
        verbose=False,
    )
    shards = [Path(p) for p in summary["shards_written"]]
    report = run_source_shard_parity(shards, [ref], num_games=1)
    assert report["parity_real_replay"] == 1
    assert report["parity_private_exact"] == 1
    assert report["parity_max_abs_err"] == 0
    macro = build_macro_source_dataset([ref], 10000, 0)
    assert macro["features"].shape == (4, 12)
    np.testing.assert_array_equal(np.sort(macro["final_rank"]), np.arange(4))
    with pytest.raises(ValueError, match="100 complete"):
        run_source_shard_parity(shards, [ref], num_games=100)
    arrays = load_shard(shards[0])
    arrays["priv_live_wall"][0, 0, 0] ^= np.uint8(1)
    np.savez(shards[0], **arrays)
    with pytest.raises(ValueError, match="priv_live_wall"):
        run_source_shard_parity(shards, [ref], num_games=1)


def _early_tsumo_events() -> List[dict]:
    """An early win leaves unobserved tiles in both live and dead wall regions."""
    from mahjong_rl.data.mjai_parquet_converter import _FULL_TILE_COUNTS

    hand = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4]
    remaining = _FULL_TILE_COUNTS.copy()
    for tile in hand + [4, 31]:  # dealer's draw and dora marker
        remaining[tile] -= 1
    tiles = np.repeat(np.arange(37), remaining)
    np.random.default_rng(19).shuffle(tiles)
    hands = [hand] + [tiles[i * 13 : (i + 1) * 13].tolist() for i in range(3)]
    return [
        {"type": "start_game", "kyoku_first": 0, "aka_flag": True},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000] * 4,
            "dora_marker": "P",
            "tehais": [[mjai.tile_to_mjai(int(t)) for t in h] for h in hands],
        },
        {"type": "tsumo", "actor": 0, "pai": "5m"},
        {"type": "hora", "actor": 0, "target": 0, "pai": "5m", "deltas": [48000, -16000, -16000, -16000]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]


def _write_early_tsumo_shard(tmp_path: Path, events: List[dict], completion: str) -> Path:
    from ach.data import SHARD_DTYPES
    from mahjong_rl.data.mjai_parquet_converter import _init_round_state_from_deck

    pr = parse_mjai_events_to_rounds(events, wall_completion=completion)[0]
    st = jax.jit(_init_round_state_from_deck)(
        pr.deck,
        jnp.int8(pr.round_num),
        jnp.int32(pr.honba),
        jnp.int8(pr.kyotaku),
        jnp.int8(pr.dealer),
        pr.init_wind,
        pr.scores,
    )
    enc = jax.device_get(jax.jit(encode_full_phase0_step)(st))
    assert bool(st.legal_action_mask[Action.TSUMO])
    arrays = {k: np.asarray(enc[k], dtype=dtype)[None] for k, dtype in SHARD_DTYPES.items() if k in enc}
    arrays.update(
        action_id=np.array([Action.TSUMO], np.uint8),
        final_rank=np.array([0], np.uint8),
        game_id=np.array([42], np.int64),
    )
    return save_shard(tmp_path, 0, arrays)


@pytest.mark.parametrize("completion", ["shuffled_v1", "sorted_v0"])
def test_phase1_recognizes_exact_historical_wall_completion(completion, tmp_path, capsys):
    from ach.phase1_data import run_source_shard_parity

    events = _early_tsumo_events()
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "game.json").write_text("\n".join(json.dumps(e) for e in events))
    ref = TenhouRef(raw, "game.json", 2024, 0, 42)
    shard = _write_early_tsumo_shard(tmp_path / "shards", events, completion)
    original = shard.read_bytes()
    report = run_source_shard_parity([shard], [ref], num_games=1)
    assert report[f"parity_wall_{completion}_games"] == 1
    assert report["parity_private_exact"] == 1
    assert report["parity_steps_checked"] == 1
    assert shard.read_bytes() == original
    assert completion in capsys.readouterr().out

    # Arbitrary private corruption cannot be explained by either completion.
    arrays = load_shard(shard)
    arrays["priv_live_wall"][0, 33, 0] = 2  # thermometer fields can only be 0 or 1
    np.savez(shard, **arrays)
    with pytest.raises(ValueError, match="neither shuffled_v1 nor historical sorted_v0"):
        run_source_shard_parity([shard], [ref], num_games=1, verbose=False)

    # Public corruption must fail immediately, including on historical shards.
    _write_early_tsumo_shard(tmp_path / "shards", events, completion)
    arrays = load_shard(shard)
    arrays["spatial_obs"][0, 0, 0] += np.float16(1)
    np.savez(shard, **arrays)
    with pytest.raises(ValueError, match="tensor=spatial_obs"):
        run_source_shard_parity([shard], [ref], num_games=1, verbose=False)


def test_wall_completion_versions_preserve_recorded_tiles_and_actions():
    from mahjong_rl.data.mjai_parquet_converter import parse_mjai_game_to_rounds

    events = _early_tsumo_events()
    current = parse_mjai_events_to_rounds(events)[0]
    shuffled = parse_mjai_events_to_rounds(events, wall_completion="shuffled_v1")[0]
    legacy = parse_mjai_game_to_rounds("\n".join(json.dumps(e) for e in events), wall_completion="sorted_v0")[0]
    np.testing.assert_array_equal(current.deck, shuffled.deck)
    assert not np.array_equal(shuffled.deck, legacy.deck)
    # All four deals, the only observed live draw, and the dora marker are fixed.
    observed = [*range(84, 136), 83, 9]
    np.testing.assert_array_equal(shuffled.deck[observed], legacy.deck[observed])
    np.testing.assert_array_equal(shuffled.ev_actions, legacy.ev_actions)
    np.testing.assert_array_equal(shuffled.ev_actors, legacy.ev_actors)
    np.testing.assert_array_equal(shuffled.final_rank_matrix_4x4, legacy.final_rank_matrix_4x4)
    for pr in (shuffled, legacy):
        from mahjong_rl.data.mjai_parquet_converter import _FULL_TILE_COUNTS

        np.testing.assert_array_equal(np.bincount(pr.deck, minlength=37), _FULL_TILE_COUNTS)
    with pytest.raises(ValueError, match="Unknown wall completion"):
        parse_mjai_events_to_rounds(events, wall_completion="guess")


def test_phase1_requires_one_wall_completion_for_the_entire_game(tmp_path):
    from ach.phase1_data import run_source_shard_parity

    first = _early_tsumo_events()
    second = _early_tsumo_events()
    second[1]["honba"] = 1
    second[1]["scores"] = [73000, 9000, 9000, 9000]
    a = load_shard(_write_early_tsumo_shard(tmp_path / "first", first, "sorted_v0"))
    b = load_shard(_write_early_tsumo_shard(tmp_path / "second", second, "shuffled_v1"))
    shard = save_shard(tmp_path / "mixed", 0, {k: np.concatenate([a[k], b[k]]) for k in a})
    events = first[:-1] + second[1:]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "game.json").write_text("\n".join(json.dumps(e) for e in events))
    with pytest.raises(ValueError, match="neither shuffled_v1 nor historical sorted_v0"):
        run_source_shard_parity([shard], [TenhouRef(raw, "game.json", 2024, 0, 42)], num_games=1, verbose=False)


def _kyuushu_then_tsumo_events() -> List[dict]:
    from mahjong_rl.data.mjai_parquet_converter import _FULL_TILE_COUNTS

    hand = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
    rem = _FULL_TILE_COUNTS.copy()
    for tile in hand + [1, 2]:
        rem[tile] -= 1
    tiles = np.repeat(np.arange(37), rem)
    np.random.default_rng(71).shuffle(tiles)
    hands = [hand] + [tiles[i * 13 : (i + 1) * 13].tolist() for i in range(3)]
    first = [
        {"type": "start_game", "kyoku_first": 0, "aka_flag": True},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000] * 4,
            "dora_marker": "3m",
            "tehais": [[mjai.tile_to_mjai(int(t)) for t in h] for h in hands],
        },
        {"type": "tsumo", "actor": 0, "pai": "2m"},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
        {"type": "end_kyoku"},
    ]
    second = _early_tsumo_events()
    second[1]["honba"] = 1
    return first + second[1:]


@pytest.mark.parametrize("completion", ["shuffled_v1", "sorted_v0"])
def test_phase1_parity_stops_at_special_draw_and_checks_next_round(tmp_path, completion):
    from ach.phase1_data import run_source_shard_parity
    from ach.real_data import _batch_arrays, _host_arrays_from_batch, _step_arrays
    from mahjong_rl.data.mjai_parquet_converter import _init_round_state_from_deck

    events = _kyuushu_then_tsumo_events()
    parsed = parse_mjai_events_to_rounds(events, wall_completion=completion)
    assert len(parsed) == 2
    pr = parsed[0]
    st = jax.jit(_init_round_state_from_deck)(
        pr.deck, jnp.int8(0), jnp.int32(0), jnp.int8(0), jnp.int8(0), pr.init_wind, pr.scores
    )
    env = mjai._replay_env(ENV_ID, "half")[0]
    after = jax.jit(env.step)(st, jnp.int32(Action.KYUUSHU), jax.random.PRNGKey(0))
    assert int(after.round_state.honba) == 1
    assert not bool(after.round_state.terminated_round)
    jobs = [
        RoundJob(
            p.deck,
            p.round_num,
            p.honba,
            p.kyotaku,
            p.dealer,
            p.init_wind,
            p.scores,
            p.ev_actors,
            p.ev_actions,
            p.n_events,
            42,
            0,
            np.argmax(p.final_rank_matrix_4x4, axis=-1).astype(np.uint8),
        )
        for p in parsed
    ]
    out = jax.device_get(build_ach_replayer(max_steps_per_round=8)(*_batch_arrays(jobs)))
    valid, clean, enc, acts, cps, r_idx = _host_arrays_from_batch(out, jobs, len(jobs))
    assert clean.all()
    arrays = _step_arrays(enc, acts, cps, r_idx, jobs)
    np.testing.assert_array_equal(arrays["action_id"], [Action.KYUUSHU, Action.TSUMO])
    shard = save_shard(tmp_path / "shards", 0, arrays)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "game.json").write_text("\n".join(json.dumps(e) for e in events))
    ref = TenhouRef(raw, "game.json", 2024, 0, 42)
    report = run_source_shard_parity([shard], [ref], num_games=1, verbose=False)
    assert report["parity_steps_checked"] == 2
    assert report[f"parity_wall_{completion}_games"] == 1
    # The next kyoku must still be checked; ending the whole game on the first
    # special draw would silently miss this corrupt decision.
    arrays["priv_opp_hands"][1, 0, 0, 0] = 2
    np.savez(shard, **arrays)
    with pytest.raises(ValueError, match="row=1 tensor=priv_opp_hands"):
        run_source_shard_parity([shard], [ref], num_games=1, verbose=False)
