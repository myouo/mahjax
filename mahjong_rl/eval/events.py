"""Pure hand-end event classification for the Duplicate evaluator.

The old evaluator inferred "ron" from ``(rewards < 0).sum() == 1``. That heuristic is wrong
for pao and fragile for special abortive draws:

- pao ron: the discarder and the pao payer both have negative rewards -> 2 negatives, so the
  old heuristic *misses* the ron/deal-in;
- pao tsumo: only the pao payer has a negative reward -> 1 negative, so the old heuristic
  *counts it as a deal-in*;
- triple ron / kyuushu / four winds / four riichi / four kan: the environment advances the
  round through ``Action.KYUUSHU`` without setting ``terminated_round``, so the old
  rising-edge-only count misses those hands entirely.

This module classifies hands from the *action/event* instead. It is a pure function over
arrays so it can be unit-tested without running a full game.

Definitions used downstream:
- ``round_ended``: a normal round end (rising edge of ``terminated_round``) or a special
  abortive draw advanced by ``Action.KYUUSHU``.
- ``win``: a round end with at least one ``has_won`` seat.
- ``tsumo`` / ``ron``: ``win`` split by the acting action. The environment's normal tsumo
  action is ``Action.TSUMO``; every other win is a ron (including double ron and pao ron).
- ``payers``: seats with negative rewards at the hand-end step. For a win these are the
  actual payers; for an exhaustive draw they are the noten seats (tenpai receives +30/n).
- ``cand_ron_dealt_in``: the candidate is the discarder of the winning tile.
- ``cand_pao_ron`` / ``cand_pao_tsumo``: the candidate is a pao-liable payer but not the
  discarder. ``n_payers`` distinguishes pao tsumo (1 payer) from a normal tsumo (3 payers).
- ``cand_tsumo_loss``: the candidate pays a normal tsumo (3 payers).
- ``cand_draw_loss`` / ``cand_tenpai``: noten / tenpai exhaustive-draw payments.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from mahjax.common.action import Action


class HandEndEvents(NamedTuple):
    """Per-lane event masks for one evaluator step."""

    normal_end: jnp.ndarray      # (L,) bool
    special_end: jnp.ndarray     # (L,) bool
    round_ended: jnp.ndarray     # (L,) bool  normal_end | special_end
    win: jnp.ndarray             # (L,) bool
    tsumo: jnp.ndarray           # (L,) bool
    ron: jnp.ndarray             # (L,) bool
    payers: jnp.ndarray          # (L, 4) bool  rewards < 0
    discarder: jnp.ndarray       # (L,) int32
    cand_win: jnp.ndarray        # (L,) bool
    cand_ron_dealt_in: jnp.ndarray    # (L,) bool
    cand_pao_ron: jnp.ndarray         # (L,) bool
    cand_pao_tsumo: jnp.ndarray       # (L,) bool
    cand_tsumo_loss: jnp.ndarray      # (L,) bool
    cand_draw_loss: jnp.ndarray       # (L,) bool
    cand_tenpai: jnp.ndarray          # (L,) bool
    special_draw: jnp.ndarray         # (L,) bool


def classify_hand_end(
    action: jnp.ndarray,
    rewards: jnp.ndarray,
    prev_terminated_round: jnp.ndarray,
    next_terminated_round: jnp.ndarray,
    next_has_won: jnp.ndarray,
    next_last_player: jnp.ndarray,
    prev_round: jnp.ndarray,
    next_round: jnp.ndarray,
    prev_honba: jnp.ndarray,
    next_honba: jnp.ndarray,
    done: jnp.ndarray,
    agent_seats: jnp.ndarray,
) -> HandEndEvents:
    """Classify batched hand ends from the action and the post-step state.

    All arrays have a leading lane dimension ``L``; ``next_has_won`` and ``rewards`` are
    ``(L, 4)``. The function does not read hidden information.
    """
    action = jnp.asarray(action, dtype=jnp.int32)
    rewards = jnp.asarray(rewards, dtype=jnp.float32)
    done = jnp.asarray(done, dtype=jnp.bool_)
    agent = jnp.asarray(agent_seats, dtype=jnp.int32)
    lane = jnp.arange(action.shape[0], dtype=jnp.int32)

    prev_terminated_round = jnp.asarray(prev_terminated_round, dtype=jnp.bool_)
    next_terminated_round = jnp.asarray(next_terminated_round, dtype=jnp.bool_)
    next_has_won = jnp.asarray(next_has_won, dtype=jnp.bool_)
    next_last_player = jnp.asarray(next_last_player, dtype=jnp.int32)

    normal_end = (~done) & next_terminated_round & (~prev_terminated_round)
    # The three-ron / kyuushu / four-wind / four-riichi / four-kan aborts set every
    # legal mask to KYUUSHU and advance the round on that action, without setting
    # terminated_round. Detect the action, not the round number: a normal confirm-mode
    # round also changes `round` after its DUMMY sequence, which must not be an event.
    special_end = (~done) & (action == jnp.int32(Action.KYUUSHU))
    round_ended = normal_end | special_end

    win = round_ended & jnp.any(next_has_won, axis=-1)
    tsumo = win & (action == jnp.int32(Action.TSUMO))
    ron = win & (~tsumo)

    payers = rewards < 0.0
    n_payers = jnp.sum(payers.astype(jnp.int32), axis=-1)
    discarder = next_last_player
    cand_payer = payers[lane, agent]

    cand_win = win & next_has_won[lane, agent]
    cand_ron_dealt_in = ron & (discarder == agent) & cand_payer
    # Pao ron has exactly two negative payers (discarder + pao player); the candidate
    # is liable iff it is a payer but not the discarder.
    cand_pao_ron = ron & cand_payer & (discarder != agent) & (n_payers == 2)
    # Pao tsumo has exactly one negative payer (the pao player); a normal tsumo has 3.
    cand_pao_tsumo = tsumo & cand_payer & (n_payers == 1)
    cand_tsumo_loss = tsumo & cand_payer & (n_payers > 1)

    draw = round_ended & (~win)
    cand_draw_loss = draw & cand_payer
    cand_tenpai = draw & (rewards[lane, agent] > 0.0)
    special_draw = special_end & (~win)

    return HandEndEvents(
        normal_end=normal_end,
        special_end=special_end,
        round_ended=round_ended,
        win=win,
        tsumo=tsumo,
        ron=ron,
        payers=payers,
        discarder=discarder,
        cand_win=cand_win,
        cand_ron_dealt_in=cand_ron_dealt_in,
        cand_pao_ron=cand_pao_ron,
        cand_pao_tsumo=cand_pao_tsumo,
        cand_tsumo_loss=cand_tsumo_loss,
        cand_draw_loss=cand_draw_loss,
        cand_tenpai=cand_tenpai,
        special_draw=special_draw,
    )


__all__ = ["HandEndEvents", "classify_hand_end"]
