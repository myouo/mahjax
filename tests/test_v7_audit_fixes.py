"""Regression tests for the 2026-11 audit fixes.

Covers: the shared next-round deal, top-14 shanten/riichi scans, the
converter's seat-order tie-break, and the stricter resume validation.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mahjax
from mahjax.common.hand import Hand
from mahjax.common.logic import _prepare_next_round_assets, _step_with_prepared
from mahjax.common.shanten import Shanten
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

    stepped, prepared = _step_with_prepared(
        state, action, key, env.game_config, "auto"
    )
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
    return jax.vmap(lambda i: (hand[i] != 0) & Hand.is_tenpai(Hand.sub(hand, i)))(
        jnp.arange(hand.shape[0])
    ).any()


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
    auto = mahjax.make(
        "red_4p", round_mode="half", observe_type="dict", round_end="auto", auto_skip_forced=True
    )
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

