"""Exact 6x Suit Symmetry Permutation (S_3 on Man/Pin/Sou) for Sovereign-Next Phase 0.

In 4-player Riichi Mahjong, the three number suits man (0..8), pin (9..17), sou (18..26) are
100% mathematically symmetric while honors (27..33) remain fixed.

Provides prebuilt `PERM_TABLE_6 [6, 34]` and `ACTION_PERM_TABLE_6 [6, 87]` plus zero-overhead
vectorized batch permutation in both NumPy (dataloader) and JAX (JIT/testing) that synchronously
permutes:
- `spatial_obs [..., 34, C]`
- `event_tokens [..., L, 6]` (remapping `tile_id` column while preserving `-1` padding)
- `priv_opp_hands [..., 3, 34, 4]`, `priv_opp_red [..., 3, 34, 1]`, `priv_live_wall [..., 34, 4]`
- `belief_counts [..., 34, 4]`
- `legal_mask [..., 87]`
- `action_id [...]` (handling normal discards `0..33`, red 5s `34..36`, self-kans `37..70`)
"""

from __future__ import annotations

from typing import Dict, Tuple

import jax.numpy as jnp
import numpy as np

from mahjax.common.action import Action

SUIT_PERMS_6: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

EVENT_TILE_COL: int = 2


def _build_perm_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tile_maps = np.zeros((6, 34), dtype=np.int32)
    inv_tile_maps = np.zeros((6, 34), dtype=np.int32)
    act_maps = np.zeros((6, Action.NUM_ACTION), dtype=np.int32)
    inv_act_maps = np.zeros((6, Action.NUM_ACTION), dtype=np.int32)

    for idx, suit_perm in enumerate(SUIT_PERMS_6):
        tm = np.arange(34, dtype=np.int32)
        for old_s, new_s in enumerate(suit_perm):
            tm[old_s * 9 : (old_s + 1) * 9] = np.arange(new_s * 9, (new_s + 1) * 9, dtype=np.int32)
        # Honors 27..33 remain fixed

        am = np.arange(Action.NUM_ACTION, dtype=np.int32)
        # Normal discards 0..33
        am[:34] = tm
        # Red fives 34 (5mr), 35 (5pr), 36 (5sr)
        for old_s, new_s in enumerate(suit_perm):
            am[34 + old_s] = 34 + new_s
        # Self-kans 37..70 (closed/added kan per tile type 0..33)
        am[37:71] = 37 + tm
        # Actions 71..86 (TSUMOGIRI, RIICHI, TSUMO, RON, PON..CHI_R_RED, PASS, KYUUSHU, DUMMY)
        # are relative to last_draw / target tile, hence invariant under suit permutation.

        tile_maps[idx] = tm
        inv_tile_maps[idx] = np.argsort(tm)
        act_maps[idx] = am
        inv_act_maps[idx] = np.argsort(am)

    return tile_maps, inv_tile_maps, act_maps, inv_act_maps


PERM_TABLE_6_NP, INV_PERM_TABLE_6_NP, ACTION_PERM_TABLE_6_NP, INV_ACTION_PERM_TABLE_6_NP = _build_perm_tables()

PERM_TABLE_6: jnp.ndarray = jnp.asarray(PERM_TABLE_6_NP)
INV_PERM_TABLE_6: jnp.ndarray = jnp.asarray(INV_PERM_TABLE_6_NP)
ACTION_PERM_TABLE_6: jnp.ndarray = jnp.asarray(ACTION_PERM_TABLE_6_NP)
INV_ACTION_PERM_TABLE_6: jnp.ndarray = jnp.asarray(INV_ACTION_PERM_TABLE_6_NP)


def permute_phase0_batch_np(batch: Dict[str, np.ndarray], perm_idx: int) -> Dict[str, np.ndarray]:
    """Synchronously apply suit permutation `perm_idx in 0..5` to a NumPy Phase 0 batch."""
    idx = int(perm_idx)
    if idx == 0:
        return batch
    if not (0 <= idx < 6):
        raise ValueError(f"perm_idx must be in [0, 5], got {perm_idx}")

    tile_map = PERM_TABLE_6_NP[idx]
    inv_tile = INV_PERM_TABLE_6_NP[idx]
    act_map = ACTION_PERM_TABLE_6_NP[idx]
    inv_act = INV_ACTION_PERM_TABLE_6_NP[idx]

    out = dict(batch)

    if "spatial_obs" in out and out["spatial_obs"] is not None:
        out["spatial_obs"] = out["spatial_obs"][..., inv_tile, :]

    if "event_tokens" in out and out["event_tokens"] is not None:
        ev = out["event_tokens"].copy()
        tids = ev[..., EVENT_TILE_COL]
        ev[..., EVENT_TILE_COL] = np.where(tids >= 0, tile_map[np.clip(tids, 0, 33)], tids).astype(ev.dtype)
        out["event_tokens"] = ev

    for k in ("priv_opp_hands", "priv_opp_red", "priv_live_wall", "belief_counts"):
        if k in out and out[k] is not None:
            out[k] = out[k][..., inv_tile, :]

    if "legal_mask" in out and out["legal_mask"] is not None:
        out["legal_mask"] = out["legal_mask"][..., inv_act]

    if "action_id" in out and out["action_id"] is not None:
        aid = out["action_id"]
        out["action_id"] = act_map[aid].astype(aid.dtype)

    return out


def permute_phase0_batch_jax(batch: Dict[str, jnp.ndarray], perm_idx: int | jnp.ndarray) -> Dict[str, jnp.ndarray]:
    """Synchronously apply suit permutation `perm_idx in 0..5` to a JAX Phase 0 batch (JIT-safe)."""
    tile_map = PERM_TABLE_6[perm_idx]
    inv_tile = INV_PERM_TABLE_6[perm_idx]
    act_map = ACTION_PERM_TABLE_6[perm_idx]
    inv_act = INV_ACTION_PERM_TABLE_6[perm_idx]

    out = dict(batch)

    if "spatial_obs" in out and out["spatial_obs"] is not None:
        out["spatial_obs"] = jnp.take(out["spatial_obs"], inv_tile, axis=-2)

    if "event_tokens" in out and out["event_tokens"] is not None:
        ev = out["event_tokens"]
        tids = ev[..., EVENT_TILE_COL]
        mapped = jnp.where(tids >= 0, tile_map[jnp.clip(tids, 0, 33)], tids).astype(ev.dtype)
        out["event_tokens"] = ev.at[..., EVENT_TILE_COL].set(mapped)

    for k in ("priv_opp_hands", "priv_opp_red", "priv_live_wall", "belief_counts"):
        if k in out and out[k] is not None:
            out[k] = jnp.take(out[k], inv_tile, axis=-2)

    if "legal_mask" in out and out["legal_mask"] is not None:
        out["legal_mask"] = jnp.take(out["legal_mask"], inv_act, axis=-1)

    if "action_id" in out and out["action_id"] is not None:
        aid = out["action_id"]
        out["action_id"] = act_map[aid].astype(aid.dtype)

    return out
