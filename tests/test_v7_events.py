"""Stage 0 tests: hand-end event classification (ron/tsumo/pao/draw/special)."""

from __future__ import annotations

import jax.numpy as jnp

from mahjax.common.action import Action
from mahjong_rl.eval.events import classify_hand_end


def _classify(
    action,
    rewards,
    has_won,
    last_player,
    *,
    terminated=True,
    agent=None,
):
    n = len(action)
    return classify_hand_end(
        action=jnp.asarray(action, dtype=jnp.int32),
        rewards=jnp.asarray(rewards, dtype=jnp.float32),
        prev_terminated_round=jnp.zeros((n,), dtype=jnp.bool_),
        next_terminated_round=jnp.full((n,), bool(terminated), dtype=jnp.bool_),
        next_has_won=jnp.asarray(has_won, dtype=jnp.bool_),
        next_last_player=jnp.asarray(last_player, dtype=jnp.int32),
        prev_round=jnp.zeros((n,), dtype=jnp.int32),
        next_round=jnp.zeros((n,), dtype=jnp.int32),
        prev_honba=jnp.zeros((n,), dtype=jnp.int32),
        next_honba=jnp.zeros((n,), dtype=jnp.int32),
        done=jnp.zeros((n,), dtype=jnp.bool_),
        agent_seats=jnp.asarray(agent if agent is not None else list(range(4)), dtype=jnp.int32),
    )


def test_normal_ron_discarder_and_winner():
    e = _classify([Action.RON], [[-40, 40, 0, 0]], [[False, True, False, False]], [0])
    assert bool(e.ron[0]) and not bool(e.tsumo[0])
    assert e.cand_win.tolist() == [False, True, False, False]
    assert e.cand_ron_dealt_in.tolist() == [True, False, False, False]
    assert e.cand_pao_ron.tolist() == [False, False, False, False]


def test_double_ron_one_discarder_two_winners():
    e = _classify([Action.RON], [[-80, 40, 40, 0]], [[False, True, True, False]], [0])
    assert bool(e.ron[0])
    assert e.cand_win.tolist() == [False, True, True, False]
    assert e.cand_ron_dealt_in.tolist() == [True, False, False, False]


def test_pao_ron_has_two_payers_and_is_not_missed():
    # discarder seat 0 pays half, pao seat 3 pays half+honba; winner seat 1
    e = _classify([Action.RON], [[-20, 40, 0, -20]], [[False, True, False, False]], [0])
    assert bool(e.ron[0])
    assert e.payers[0].tolist() == [True, False, False, True]
    assert e.cand_ron_dealt_in.tolist() == [True, False, False, False]
    assert e.cand_pao_ron.tolist() == [False, False, False, True]


def test_pao_tsumo_is_not_a_deal_in():
    # winner seat 1; pao seat 3 pays the whole tsumo; only one negative payer
    e = _classify([Action.TSUMO], [[0, 40, 0, -40]], [[False, True, False, False]], [0])
    assert bool(e.tsumo[0])
    assert e.cand_tsumo_loss.tolist() == [False, False, False, False]
    assert e.cand_pao_tsumo.tolist() == [False, False, False, True]
    assert e.cand_ron_dealt_in.tolist() == [False, False, False, False]


def test_normal_tsumo_three_payers():
    e = _classify([Action.TSUMO], [[-13, 40, -13, -13]], [[False, True, False, False]], [0])
    assert bool(e.tsumo[0])
    assert e.cand_tsumo_loss.tolist() == [True, False, True, True]
    assert e.cand_pao_tsumo.tolist() == [False, False, False, False]


def test_exhaustive_draw_noten_and_tenpai():
    e = _classify([Action.DUMMY], [[10, -10, -10, -10]], [[False] * 4], [0])
    assert not bool(e.win[0])
    assert e.cand_tenpai.tolist() == [True, False, False, False]
    assert e.cand_draw_loss.tolist() == [False, True, True, True]
    assert not bool(e.special_draw[0])


def test_special_abortive_draw_kyuushu_is_counted():
    e = _classify(
        [Action.KYUUSHU], [[0, 0, 0, 0]], [[False] * 4], [0], terminated=False
    )
    assert bool(e.special_end[0])
    assert bool(e.round_ended[0])
    assert bool(e.special_draw[0])
    assert not bool(e.win[0])
