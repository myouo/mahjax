"""Regression tests for the 2026-11 audit fixes.

Covers: the shared next-round deal, top-14 shanten/riichi scans, the
converter's seat-order tie-break, and the stricter resume validation.
"""

from __future__ import annotations

import importlib.resources as resources
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mahjax
import mahjax.common.logic as logic
from mahjax.common.action import Action
from mahjax.common.hand import Hand
from mahjax.common.logic import (
    CURRENT_TILE,
    NEXT_DRAW,
    _prepare_next_round_assets,
    _replace_state,
    _riichi,
    _step_with_prepared,
    _yaku_lookahead,
)
from mahjax.common.shanten import Shanten
from mahjax.common.tile import Tile
from mahjong_rl.data.mjai_parquet_converter import parse_mjai_game_to_rounds
from mahjong_rl.trainers.train_rl import _validate_resume_tree


def test_step_with_prepared_deal_is_state_independent():
    """The auto round transition reuses a deal that depends only on the key.

    ``_apply_action`` builds the next-round assets from the pre-action state;
    ``MahjongEnv.step`` now feeds that same tuple into
    ``_start_next_round_or_end_game``. The deal is a pure function of
    ``(key, constants, game_config)``, so recomputing it from the post-action
    state must be bit-identical.
    """
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    state = env.init(jax.random.PRNGKey(0))
    action = jnp.argmax(state.legal_action_mask, axis=-1).astype(jnp.int32)
    key = jax.random.PRNGKey(1)

    stepped, prepared = _step_with_prepared(state, action, key, env.game_config, "auto")
    recomputed = _prepare_next_round_assets(stepped, key, env.game_config)
    for a, b in zip(jax.tree_util.tree_leaves(prepared), jax.tree_util.tree_leaves(recomputed)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def _old_discard(hand):
    eye = jnp.eye(34, dtype=hand.dtype)
    cand = jnp.maximum(hand[None, :] - eye, 0)
    res = jax.vmap(Shanten.number)(cand)
    return jnp.where(hand > 0, res, jnp.int32(6))


def _old_detailed_discard(hand):
    eye = jnp.eye(34, dtype=hand.dtype)
    cand = jnp.maximum(hand[None, :] - eye, 0)
    res = jax.vmap(Shanten.detailed_number)(cand)
    return jnp.where((hand > 0)[:, None], res, jnp.int32(6))


def _old_can_riichi(hand):
    return jax.vmap(lambda i: (hand[i] != 0) & Hand.is_tenpai(Hand.sub(hand, i)))(jnp.arange(hand.shape[0])).any()


def _old_detailed_discard_shanten(hand):
    eye = jnp.eye(34, dtype=hand.dtype)
    cand = jnp.maximum(hand[None, :] - eye, 0)
    res = jax.vmap(Shanten.detailed_number)(cand) - jnp.int32(1)
    return jnp.where((hand > 0)[:, None], res, jnp.int32(Shanten.NOT_IN_HAND))


def test_top14_shanten_and_riichi_match_full_scan():
    rng = np.random.default_rng(7)
    hands = np.zeros((120, 34), dtype=np.int8)
    for row in hands:
        for tile in rng.choice(34, size=14, replace=True):
            row[tile] = min(int(row[tile]) + 1, 4)
    hands = jnp.asarray(hands)

    assert np.array_equal(
        np.asarray(jax.jit(jax.vmap(Shanten.discard))(hands)),
        np.asarray(jax.jit(jax.vmap(_old_discard))(hands)),
    )
    assert np.array_equal(
        np.asarray(jax.jit(jax.vmap(Shanten.detailed_discard))(hands)),
        np.asarray(jax.jit(jax.vmap(_old_detailed_discard))(hands)),
    )
    assert np.array_equal(
        np.asarray(jax.jit(jax.vmap(Shanten.detailed_discard_shanten))(hands)),
        np.asarray(jax.jit(jax.vmap(_old_detailed_discard_shanten))(hands)),
    )
    assert np.array_equal(
        np.asarray(jax.jit(jax.vmap(Hand.can_riichi))(hands)),
        np.asarray(jax.jit(jax.vmap(_old_can_riichi))(hands)),
    )


def test_converter_init_wind_uses_game_start_dealer():
    """Tenhou tie-breaks by ``(seat - first_dealer) % 4``, not by 0,1,2,3."""
    labels = [f"{i}{s}" for s in ("m", "p", "s") for i in range(1, 10) if i != 5]
    pool = [tile for tile in labels for _ in range(4)]
    rng = np.random.default_rng(0)
    rng.shuffle(pool)
    hands = [pool[i * 13 : (i + 1) * 13] for i in range(4)]
    tsumo, dora = pool[52], pool[53]
    events = [
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 2,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": dora,
            "tehais": hands,
        },
        {"type": "tsumo", "actor": 2, "pai": tsumo},
        {"type": "dahai", "actor": 2, "pai": tsumo, "tsumogiri": True},
        {"type": "end_kyoku"},
    ]
    rounds = parse_mjai_game_to_rounds("\n".join(json.dumps(e) for e in events))
    assert len(rounds) == 1
    parsed = rounds[0]
    assert parsed.dealer == 2
    assert np.array_equal(parsed.init_wind, np.array([2, 3, 0, 1], dtype=np.int8))
    # Equal final scores: rank 0..3 must follow the starting-wind order.
    assert np.array_equal(
        np.argmax(parsed.final_rank_matrix_4x4, axis=-1),
        np.array([2, 3, 0, 1], dtype=np.int64),
    )


def test_resume_validation_rejects_dtype_and_structure_mismatch(tmp_path):
    expected = {"w": np.zeros((2, 3), dtype=np.float32)}
    with pytest.raises(ValueError, match="checkpoint dtypes"):
        _validate_resume_tree(
            "Policy",
            expected,
            {"w": np.zeros((2, 3), dtype=np.float16)},
            tmp_path / "bad_dtype.pkl",
        )
    with pytest.raises(ValueError, match="checkpoint shapes"):
        _validate_resume_tree(
            "Policy",
            expected,
            {"other": np.zeros((2, 3), dtype=np.float32)},
            tmp_path / "bad_tree.pkl",
        )


def test_auto_skip_forced_matches_manual_loop():
    """Auto-skip must equal applying the single legal action repeatedly.

    The forced action is deterministic, so the auto-played state, reward sum and
    step count must be bit-identical to a manual ``env.step`` loop that follows
    the same key schedule.
    """
    base = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    auto = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto", auto_skip_forced=True)
    step_base = jax.jit(base.step)
    step_auto = jax.jit(auto.step)
    state = base.init(jax.random.PRNGKey(0))
    rng = jax.random.PRNGKey(1)
    checked = 0
    for _ in range(160):
        if bool(state.terminated) or bool(state.truncated):
            break
        rng, k_act, k_step = jax.random.split(rng, 3)
        logits = jnp.where(state.legal_action_mask, 0.0, -1e9)
        action = jax.random.categorical(k_act, logits).astype(jnp.int32)

        auto_state = step_auto(state, action, k_step)
        manual = step_base(state, action, k_step)
        acc = manual.rewards
        i = 0
        while (
            int(jnp.sum(manual.legal_action_mask.astype(jnp.int32))) == 1
            and not bool(manual.terminated)
            and not bool(manual.truncated)
            and i < auto.max_auto_skip
        ):
            forced = jnp.argmax(manual.legal_action_mask.astype(jnp.int32)).astype(jnp.int32)
            nxt = step_base(manual, forced, jax.random.fold_in(k_step, i + 1))
            nxt = nxt.replace(rewards=nxt.rewards + acc)
            acc = nxt.rewards
            manual = nxt
            i += 1
        for a, b in zip(jax.tree_util.tree_leaves(auto_state), jax.tree_util.tree_leaves(manual)):
            assert np.array_equal(np.asarray(a), np.asarray(b))
        state = auto_state
        checked += 1
    assert checked > 20


def test_packed_shanten_cache_matches_shipped_table():
    """``load_shanten_cache`` must reproduce the shipped (N, 9) table exactly."""
    with resources.as_file(resources.files("mahjax._src.cache").joinpath("shanten_cache.npz")) as path:
        with np.load(path, allow_pickle=False) as data:
            raw = np.asarray(data["data"], dtype=np.uint32)
    packed = np.asarray(Shanten.CACHE)
    assert packed.shape == (raw.shape[0],)
    for col in range(9):
        np.testing.assert_array_equal((packed >> np.uint32(2 * col)) & np.uint32(3), raw[:, col])


def test_narrow_yaku_lookahead_matches_full_table():
    """The four live lanes must equal the full (players, 2) judge table.

    ``_discard`` reads every seat's RON column (except the discarder's) and the
    next seat's TSUMO column; ``_kan`` reads every other seat's RON column and
    the kanner's TSUMO column. Everything else the narrow path leaves zero must
    really be unused — the end-to-end test below checks that no engine path
    consumes it.
    """
    for env_id in ("red_4p", "red_3p"):
        env = mahjax.make(env_id, round_mode="east")
        state = jax.device_get(env.init(jax.random.PRNGKey(0)))
        n = int(state.constants.NUM_PLAYERS)
        red = env.game_config.use_red_fives
        for c_p in range(n):
            next_seat = (c_p + 1) % n
            for tile, next_tile in ((0, 1), (4, 35), (33, 34), (30, 31)):
                full = _yaku_lookahead(state, jnp.int32(tile), jnp.int32(next_tile), use_red_fives=red)
                # (tsumo_player, ron_exclude): the _discard and _kan arguments.
                for tsumo, exclude in ((next_seat, c_p), (c_p, c_p)):
                    narrow = _yaku_lookahead(
                        state,
                        jnp.int32(tile),
                        jnp.int32(next_tile),
                        use_red_fives=red,
                        tsumo_player=jnp.int32(tsumo),
                        ron_exclude=jnp.int32(exclude),
                    )
                    for f, got in zip(full, narrow):
                        f = np.asarray(f)
                        got = np.asarray(got)
                        ron = f[:, CURRENT_TILE].copy()
                        ron[exclude] = 0
                        np.testing.assert_array_equal(got[:, CURRENT_TILE], ron)
                        tsumo_col = np.zeros_like(f[:, NEXT_DRAW])
                        tsumo_col[tsumo] = f[tsumo, NEXT_DRAW]
                        np.testing.assert_array_equal(got[:, NEXT_DRAW], tsumo_col)


def _reference_riichi(state):
    """Upstream ``_riichi``: scan every id (34/37), not just the top 14 counts."""
    c_p = state.current_player
    discard_candidates = jax.vmap(Hand.is_tenpai)(
        jax.vmap(Hand.sub, in_axes=(None, 0))(state.players.hand_with_red[c_p], jnp.arange(Tile.NUM_TILE_TYPE_WITH_RED))
    )
    legal = discard_candidates & (state.players.hand_with_red[c_p] > 0)
    player_mask = state.constants.ZERO_MASK_1D.at[: Tile.NUM_TILE_TYPE_WITH_RED].set(legal)
    player_mask = player_mask.at[state.round_state.last_draw].set(
        (state.players.hand_with_red[c_p, state.round_state.last_draw] >= 2) & legal[state.round_state.last_draw]
    )
    player_mask = player_mask.at[Action.TSUMOGIRI].set(legal[state.round_state.last_draw])
    return _replace_state(
        state,
        legal_action_mask=state.players.legal_action_mask.at[c_p].set(player_mask),
        riichi_declared=state.players.riichi_declared.at[c_p].set(True),
        draw_next=False,
    )


def test_riichi_top14_discard_candidates_match_full_scan():
    for env_id in ("red_4p", "red_3p"):
        env = mahjax.make(env_id, round_mode="east")
        state = env.init(jax.random.PRNGKey(0))
        got = _riichi(state)
        expected = _reference_riichi(state)
        np.testing.assert_array_equal(np.asarray(got.legal_action_mask), np.asarray(expected.legal_action_mask))
        np.testing.assert_array_equal(
            np.asarray(got.players.riichi_declared),
            np.asarray(expected.players.riichi_declared),
        )


_DEAD_LOOKAHEAD = ("players.has_yaku", "players.fan", "players.fu")


def _assert_same_except_dead_lookahead(a, b, where: str) -> None:
    flat_a, _ = jax.tree_util.tree_flatten_with_path(a)
    flat_b, _ = jax.tree_util.tree_flatten_with_path(b)
    for i, ((path, x), (_, y)) in enumerate(zip(flat_a, flat_b)):
        name = jax.tree_util.keystr(path)
        if any(dead in name for dead in _DEAD_LOOKAHEAD):
            continue
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=f"{where} leaf {i} {name}")


def test_narrow_lookahead_end_to_end_matches_full_table():
    """Drive real games through kan/rinshan and compare against a full-table env.

    The only difference between the two traced step functions is whether
    ``_yaku_lookahead`` is narrowed. Any code that read a column the narrow path
    leaves zero (for example the rinshan promotion reading the wrong seat) would
    change a behavior-relevant state leaf.
    """
    original = logic._yaku_lookahead

    def full_lookahead(state, tile, next_tile, *args, **kwargs):
        kwargs.pop("tsumo_player", None)
        kwargs.pop("ron_exclude", None)
        return original(state, tile, next_tile, *args, **kwargs)

    env_opt = mahjax.make("red_4p", round_mode="east", round_end="auto")
    step_opt = jax.jit(lambda s, a, k: env_opt.step(s, a, k))
    # Trace the optimized step before the patch goes in.
    probe_root = jax.random.PRNGKey(99)
    probe = env_opt.init(jax.random.fold_in(probe_root, 0))
    jax.block_until_ready(step_opt(probe, jnp.int32(0), jax.random.fold_in(probe_root, 1)))

    try:
        logic._yaku_lookahead = full_lookahead
        env_ref = mahjax.make("red_4p", round_mode="east", round_end="auto")
        step_ref = jax.jit(lambda s, a, k: env_ref.step(s, a, k))
        probe = env_ref.init(jax.random.fold_in(probe_root, 0))
        jax.block_until_ready(step_ref(probe, jnp.int32(0), jax.random.fold_in(probe_root, 1)))
    finally:
        logic._yaku_lookahead = original

    rule = jax.jit(mahjax.rule_based_player)

    def pick(state, key):
        mask = state.legal_action_mask
        self_kan = mask[37:71]
        if bool(self_kan.any()):
            return (jnp.int32(37) + jnp.argmax(self_kan.astype(jnp.int32))).astype(jnp.int32)
        if bool(mask[Action.OPEN_KAN]):
            return jnp.int32(Action.OPEN_KAN)
        return rule(state, key)

    n_kan = 0
    for seed in (0, 1):
        root = jax.random.PRNGKey(seed)
        s_opt = env_opt.init(jax.random.fold_in(root, 0))
        s_ref = env_ref.init(jax.random.fold_in(root, 0))
        act_key = jax.random.PRNGKey(seed + 1000)
        for i in range(240):
            if bool(s_opt.terminated) or bool(s_opt.truncated):
                break
            act_key, k = jax.random.split(act_key)
            action = pick(s_opt, k)
            n_kan += int(37 <= int(action) < 71 or int(action) == int(Action.OPEN_KAN))
            step_key = jax.random.fold_in(root, i + 1)
            s_opt = step_opt(s_opt, action, step_key)
            s_ref = step_ref(s_ref, action, step_key)
            _assert_same_except_dead_lookahead(s_opt, s_ref, f"seed {seed} step {i}")
    assert n_kan > 0, "the games declared no kan; _kan's narrowed lanes were not exercised"
