"""Action-space specification & 3-way split masks for Sovereign-Next (ACH + Split-Action R-NaD).

Strictly aligned with `mahjax.common.action.Action` (`NUM_ACTION = 87`), which natively uses the
two-step Riichi protocol (`Action.RIICHI == 72`, followed by a Riichi-declaration discard step with
`state.players.riichi_declared[p] == True`).

Provides:
- Mutually exclusive step-category classification (`STEP_DISCARD`, `STEP_CALL`, `STEP_RIICHI`)
  for Phase 0 unbiased decision-category loss weighting (`w_disc=1.0`, `w_call=1.25`, `w_riichi=1.25`).
- Per-action group boolean masks (`DISCARD_ACTION_MASK`, `CALL_ACTION_MASK`, `RIICHI_ACTION_MASK`)
  for Phase 2 three-way split-action R-NaD KL regularization.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from mahjax.common.action import Action

NUM_ACTIONS: int = Action.NUM_ACTION  # 87

# Decision-step categories (mutually exclusive)
STEP_DISCARD: int = 0
STEP_CALL: int = 1
STEP_RIICHI: int = 2

# Action index groups (aligned with mahjax.common.action.Action)
DISCARD_ACTION_INDICES = tuple(range(0, 37)) + (Action.TSUMOGIRI,)
SELF_KAN_ACTION_INDICES = tuple(range(37, 71))
CALL_ACTION_INDICES = (
    Action.PON,
    Action.PON_RED,
    Action.OPEN_KAN,
    Action.CHI_L,
    Action.CHI_L_RED,
    Action.CHI_M,
    Action.CHI_M_RED,
    Action.CHI_R,
    Action.CHI_R_RED,
)
RIICHI_ACTION_INDICES = (Action.RIICHI,)
WIN_ACTION_INDICES = (Action.TSUMO, Action.RON)


def _make_mask_np(indices: tuple[int, ...]) -> np.ndarray:
    m = np.zeros((NUM_ACTIONS,), dtype=bool)
    m[list(indices)] = True
    return m


DISCARD_ACTION_MASK_NP: np.ndarray = _make_mask_np(DISCARD_ACTION_INDICES)
SELF_KAN_ACTION_MASK_NP: np.ndarray = _make_mask_np(SELF_KAN_ACTION_INDICES)
CALL_ACTION_MASK_NP: np.ndarray = _make_mask_np(CALL_ACTION_INDICES)
RIICHI_ACTION_MASK_NP: np.ndarray = _make_mask_np(RIICHI_ACTION_INDICES)
WIN_ACTION_MASK_NP: np.ndarray = _make_mask_np(WIN_ACTION_INDICES)

DISCARD_ACTION_MASK: jnp.ndarray = jnp.asarray(DISCARD_ACTION_MASK_NP)
SELF_KAN_ACTION_MASK: jnp.ndarray = jnp.asarray(SELF_KAN_ACTION_MASK_NP)
CALL_ACTION_MASK: jnp.ndarray = jnp.asarray(CALL_ACTION_MASK_NP)
RIICHI_ACTION_MASK: jnp.ndarray = jnp.asarray(RIICHI_ACTION_MASK_NP)
WIN_ACTION_MASK: jnp.ndarray = jnp.asarray(WIN_ACTION_MASK_NP)


def classify_decision_step(legal_mask: jnp.ndarray) -> jnp.ndarray:
    """Classify each decision step into `{STEP_DISCARD=0, STEP_CALL=1, STEP_RIICHI=2}`.

    Priority:
    1. `STEP_RIICHI` if `Action.RIICHI` is legal (player is deciding whether to declare Riichi).
    2. `STEP_CALL` if any open-call action (`PON..CHI_R_RED`) is legal (player is deciding Call vs Pass).
    3. `STEP_DISCARD` otherwise (normal discard, Riichi-declaration discard, or self-kan/other turn).

    Because classification depends ONLY on `legal_mask` (the state) and NOT on the taken action,
    weighting losses by step category preserves exact Bayesian prior calibration.
    """
    mask = legal_mask.astype(jnp.bool_)
    can_riichi = mask[..., Action.RIICHI]
    can_call = jnp.any(mask & CALL_ACTION_MASK, axis=-1)
    return jnp.where(
        can_riichi,
        jnp.int32(STEP_RIICHI),
        jnp.where(can_call, jnp.int32(STEP_CALL), jnp.int32(STEP_DISCARD)),
    )


def classify_decision_step_np(legal_mask: np.ndarray) -> np.ndarray:
    """NumPy equivalent of `classify_decision_step` for offline evaluation & diagnostics."""
    mask = np.asarray(legal_mask, dtype=bool)
    can_riichi = mask[..., Action.RIICHI]
    can_call = np.any(mask & CALL_ACTION_MASK_NP, axis=-1)
    return np.where(
        can_riichi,
        np.int32(STEP_RIICHI),
        np.where(can_call, np.int32(STEP_CALL), np.int32(STEP_DISCARD)),
    )


def step_loss_weights(
    legal_mask: jnp.ndarray,
    w_discard: float = 1.0,
    w_call: float = 1.25,
    w_riichi: float = 1.25,
) -> jnp.ndarray:
    """Return per-step Policy loss weights `(...,)` according to decision category."""
    cat = classify_decision_step(legal_mask)
    return jnp.where(
        cat == STEP_RIICHI,
        jnp.float32(w_riichi),
        jnp.where(cat == STEP_CALL, jnp.float32(w_call), jnp.float32(w_discard)),
    )


def is_nontrivial_step(legal_mask: jnp.ndarray) -> jnp.ndarray:
    """True iff at least 2 actions are legal (`num_legal >= 2`)."""
    return jnp.sum(legal_mask.astype(jnp.int32), axis=-1) >= 2


def is_call_action(action_id: jnp.ndarray | np.ndarray):
    """True iff `action_id` is an open call (`PON`, `PON_RED`, `OPEN_KAN`, `CHI_*`)."""
    return (action_id >= Action.PON) & (action_id <= Action.CHI_R_RED)


def is_discard_action(action_id: jnp.ndarray | np.ndarray):
    """True iff `action_id` is a discard (`0..36` or `TSUMOGIRI=71`)."""
    return ((action_id >= 0) & (action_id < 37)) | (action_id == Action.TSUMOGIRI)
