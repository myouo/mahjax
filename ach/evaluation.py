"""Four-Dimensional Hard Pass Gate Evaluator for Sovereign-Next Phase 0.

JAX Performance & Engineering Guarantees:
1. Static-batch padding in `evaluate_offline_val`: pads any ragged shard tail to fixed `batch_size`
   before calling JIT `_forward`, then slices `[:actual_bs]` -> ZERO XLA recompilations and ZERO
   dropped validation samples.
2. Reusable compiled `_forward` callable (`eval_fn`) can be passed in from `train_phase0` so
   periodic 0.25-epoch validation never re-traces or recompiles.
3. Exact single-fire round boundary & double-ron deal-in accounting in `evaluate_closed_loop_selfplay`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding

import mahjax
from ach.action_space import (
    CALL_ACTION_MASK,
    CALL_ACTION_MASK_NP,
    STEP_CALL,
    STEP_DISCARD,
    STEP_RIICHI,
    classify_decision_step,
    classify_decision_step_np,
    is_call_action,
    is_discard_action,
)
from ach.config import ModelConfig, PassGateConfig
from ach.data import Phase0ShardLoader
from ach.features import encode_public_obs
from ach.losses import NEG_INF, masked_log_softmax, masked_softmax
from ach.model import SovereignNextNet
from mahjax.common.action import Action
from mahjong_rl.algo.sovereign_v6 import compute_binary_roc_auc
from mahjong_rl.features.obs_2d import clean_auto_reset_state

_MODEL_INPUT_KEYS = (
    "spatial_obs",
    "event_tokens",
    "event_mask",
    "priv_opp_hands",
    "priv_opp_red",
    "priv_live_wall",
)

_VAL_STEP_KEYS = (
    "spatial_obs",
    "event_tokens",
    "event_mask",
    "priv_opp_hands",
    "priv_opp_red",
    "priv_live_wall",
    "action_id",
    "legal_mask",
    "belief_counts",
    "opp_hand_sizes",
    "final_rank",
    "round_num",
)

_VAL_LOADER_KEYS = (
    *_VAL_STEP_KEYS,
    "opp_tenpai",
    "opp_riichi",
    "opp_meld_counts",
    "rem_wall",
)


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x_max = np.max(x, axis=-1, keepdims=True)
    shifted = x - x_max
    lse = np.log(np.maximum(np.sum(np.exp(shifted), axis=-1, keepdims=True), 1e-30))
    return shifted - lse


def _masked_log_softmax_np(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    x = np.where(m, np.asarray(logits, dtype=np.float64), -1e9)
    x_max = np.max(x, axis=-1, keepdims=True)
    shifted = np.where(m, x - x_max, -1e9)
    lse = np.log(np.maximum(np.sum(np.where(m, np.exp(shifted), 0.0), axis=-1, keepdims=True), 1e-30))
    return np.where(m, shifted - lse, -1e9)


def _pad_batch_to_static(batch: Dict[str, np.ndarray], target_bs: int) -> Dict[str, np.ndarray]:
    """Zero-pad leading batch dimension to `target_bs` so XLA compiles only one static shape."""
    padded: Dict[str, np.ndarray] = {}
    for k, v in batch.items():
        cur_bs = v.shape[0]
        if cur_bs == target_bs:
            padded[k] = v
        else:
            pad_width = [(0, target_bs - cur_bs)] + [(0, 0)] * (v.ndim - 1)
            padded[k] = np.pad(v, pad_width, mode="constant", constant_values=0)
    return padded


def build_val_forward_fn(model_cfg: ModelConfig) -> Callable:
    """Create a reusable JIT-compiled validation forward pass (avoids recompilation across evals)."""
    model = SovereignNextNet(cfg=model_cfg)

    @jax.jit
    def _forward(p, batch):
        return model.apply(
            p,
            spatial_obs=batch["spatial_obs"],
            event_tokens=batch["event_tokens"],
            event_mask=batch["event_mask"],
            priv_opp_hands=batch["priv_opp_hands"],
            priv_opp_red=batch["priv_opp_red"],
            priv_live_wall=batch["priv_live_wall"],
        )

    return _forward


def build_val_step_fn(model_cfg: ModelConfig) -> Callable:
    """Create a JIT-compiled on-device validation metrics step (SPMD-compatible, zero host logit bloat)."""
    model = SovereignNextNet(cfg=model_cfg)

    @jax.jit
    def _val_step(p, batch, valid_row_mask):
        out = model.apply(
            p,
            spatial_obs=batch["spatial_obs"],
            event_tokens=batch["event_tokens"],
            event_mask=batch["event_mask"],
            priv_opp_hands=batch["priv_opp_hands"],
            priv_opp_red=batch["priv_opp_red"],
            priv_live_wall=batch["priv_live_wall"],
        )
        valid_row = valid_row_mask.astype(jnp.bool_)
        legal = batch["legal_mask"].astype(jnp.bool_)
        actions = batch["action_id"].astype(jnp.int32)
        active = valid_row & (jnp.sum(legal.astype(jnp.int32), axis=-1) >= 2)

        pol_logits = out["policy_logits"].astype(jnp.float32)
        log_p = masked_log_softmax(pol_logits, legal)
        probs = masked_softmax(pol_logits, legal)
        row_idx = jnp.arange(actions.shape[0], dtype=jnp.int32)
        nll_per_step = -log_p[row_idx, actions]
        preds = jnp.argmax(jnp.where(legal, pol_logits, NEG_INF), axis=-1)

        step_cat = classify_decision_step(legal)
        disc_sel = active & (step_cat == STEP_DISCARD) & is_discard_action(actions)
        call_sel = active & (step_cat == STEP_CALL)
        y_call_true = is_call_action(actions)
        y_call_pred = is_call_action(preds)
        p_call_prob = jnp.sum(jnp.where(CALL_ACTION_MASK[None, :], probs, 0.0), axis=-1)

        riichi_sel = active & (step_cat == STEP_RIICHI)
        y_r_true = actions == Action.RIICHI
        y_r_pred = preds == Action.RIICHI

        bel_probs = out["belief_probs"].astype(jnp.float32)
        bel_counts = batch["belief_counts"].astype(jnp.float32)
        opp_hand_sizes = batch["opp_hand_sizes"].astype(jnp.float32)
        n_t = jnp.sum(bel_counts, axis=-1)
        q_t = bel_counts / jnp.maximum(n_t[..., None], 1.0)
        ce_model_t = -jnp.sum(q_t * jnp.log(jnp.clip(bel_probs, 1e-7, 1.0)), axis=-1)
        total_n = jnp.maximum(jnp.sum(n_t, axis=-1), 1.0)
        bel_ce_row = jnp.sum(n_t * ce_model_t, axis=-1) / total_n

        wall_unseen = jnp.maximum(total_n - jnp.sum(opp_hand_sizes, axis=-1), 0.0)
        base_caps = jnp.concatenate([opp_hand_sizes, wall_unseen[:, None]], axis=-1)
        base_probs = base_caps / jnp.maximum(jnp.sum(base_caps, axis=-1, keepdims=True), 1.0)
        ce_base_t = -jnp.sum(q_t * jnp.log(jnp.clip(base_probs[:, None, :], 1e-7, 1.0)), axis=-1)
        bel_base_row = jnp.sum(n_t * ce_base_t, axis=-1) / total_n

        stu_lp = jax.nn.log_softmax(out["student_rank_logits"].astype(jnp.float32), axis=-1)
        tea_lp = jax.nn.log_softmax(out["teacher_rank_logits"].astype(jnp.float32), axis=-1)
        final_rank = batch["final_rank"].astype(jnp.int32)
        stu_ce_vec = -stu_lp[row_idx, final_rank]
        tea_ce_vec = -tea_lp[row_idx, final_rank]

        round_num = batch["round_num"].astype(jnp.int32)
        east1_sel = active & (round_num == 0)
        south4_sel = active & (round_num >= 7)

        sums = {
            "n_active": jnp.sum(active.astype(jnp.float32)),
            "sum_policy_nll": jnp.sum(jnp.where(active, nll_per_step, 0.0)),
            "sum_policy_top1": jnp.sum((active & (preds == actions)).astype(jnp.float32)),
            "n_disc": jnp.sum(disc_sel.astype(jnp.float32)),
            "sum_disc_top1": jnp.sum((disc_sel & (preds == actions)).astype(jnp.float32)),
            "n_call": jnp.sum(call_sel.astype(jnp.float32)),
            "sum_call_tp": jnp.sum((call_sel & y_call_true & y_call_pred).astype(jnp.float32)),
            "sum_call_fp": jnp.sum((call_sel & (~y_call_true) & y_call_pred).astype(jnp.float32)),
            "sum_call_fn": jnp.sum((call_sel & y_call_true & (~y_call_pred)).astype(jnp.float32)),
            "sum_call_true": jnp.sum((call_sel & y_call_true).astype(jnp.float32)),
            "sum_call_pred_prob": jnp.sum(jnp.where(call_sel, p_call_prob, 0.0)),
            "n_riichi": jnp.sum(riichi_sel.astype(jnp.float32)),
            "sum_riichi_acc": jnp.sum((riichi_sel & (y_r_true == y_r_pred)).astype(jnp.float32)),
            "sum_riichi_true": jnp.sum((riichi_sel & y_r_true).astype(jnp.float32)),
            "sum_riichi_pred_prob": jnp.sum(jnp.where(riichi_sel, probs[:, Action.RIICHI], 0.0)),
            "sum_belief_ce": jnp.sum(jnp.where(active, bel_ce_row, 0.0)),
            "sum_belief_baseline_ce": jnp.sum(jnp.where(active, bel_base_row, 0.0)),
            "sum_stu_ce": jnp.sum(jnp.where(active, stu_ce_vec, 0.0)),
            "sum_tea_ce": jnp.sum(jnp.where(active, tea_ce_vec, 0.0)),
            "n_east1": jnp.sum(east1_sel.astype(jnp.float32)),
            "sum_east1_ce": jnp.sum(jnp.where(east1_sel, stu_ce_vec, 0.0)),
            "n_south4": jnp.sum(south4_sel.astype(jnp.float32)),
            "sum_south4_ce": jnp.sum(jnp.where(south4_sel, stu_ce_vec, 0.0)),
        }
        return sums, pol_logits, out["tenpai_probs"].astype(jnp.float32)

    return _val_step


def find_optimal_temperature(
    logits: np.ndarray,
    actions: np.ndarray,
    legal_mask: np.ndarray,
    t_min: float = 0.5,
    t_max: float = 2.0,
    n_iters: int = 32,
    max_rows: int = 200_000,
) -> Tuple[float, float]:
    """Find post-hoc temperature `T*` minimizing non-trivial Val Policy NLL via golden-section search.

    `max_rows` deterministically subsamples large validation sets: the temperature is a
    single scalar, and a 200k-step estimate is already far tighter than the 0.93~1.07
    acceptance band.  This keeps the per-eval host cost bounded on Colab.
    """
    mask = np.asarray(legal_mask, dtype=bool)
    active = mask.sum(axis=-1) >= 2
    if not np.any(active):
        return 1.0, float("nan")
    idx = np.flatnonzero(active)
    if max_rows > 0 and idx.size > max_rows:
        idx = idx[np.linspace(0, idx.size - 1, max_rows).astype(np.int64)]
    lg = np.asarray(logits[idx], dtype=np.float64)
    act = np.asarray(actions[idx], dtype=np.int64)
    mk = mask[idx]
    row_idx = np.arange(act.shape[0])

    def _nll(t: float) -> float:
        lp = _masked_log_softmax_np(lg / t, mk)
        return float(-np.mean(lp[row_idx, act]))

    gr = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = float(t_min), float(t_max)
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = _nll(c), _nll(d)
    for _ in range(n_iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _nll(d)
    t_star = 0.5 * (a + b)
    return float(t_star), _nll(t_star)


def _place_val_batch(
    padded: Dict[str, np.ndarray],
    data_sharding: Optional[NamedSharding],
) -> Dict[str, jnp.ndarray]:
    if data_sharding is not None:
        return {k: jax.device_put(v, data_sharding) for k, v in padded.items()}
    return {k: jnp.asarray(v) for k, v in padded.items()}


def _evaluate_offline_val_on_device(
    val_step_fn: Callable,
    params: Any,
    val_shards: Sequence[Path | str],
    *,
    batch_size: int,
    prefetch: int,
    data_sharding: Optional[NamedSharding],
    n_val_samples: Optional[int],
) -> Dict[str, float]:
    loader = Phase0ShardLoader(
        val_shards,
        batch_size=batch_size,
        shuffle=False,
        suit_augment=False,
        drop_last=False,
        keys=_VAL_LOADER_KEYS,
        prefetch=prefetch,
        upcast_float32=False,
    )

    # Subsample policy logits for temperature calibration so host RAM stays <80 MB even on 2M+ val steps.
    temp_stride = max(1, int(n_val_samples) // 200_000) if (n_val_samples and n_val_samples > 200_000) else 1
    totals: Dict[str, float] = {}
    sub_pol_logits: List[np.ndarray] = []
    sub_actions: List[np.ndarray] = []
    sub_legal: List[np.ndarray] = []
    all_tenpai_probs: List[np.ndarray] = []
    all_opp_tenpai: List[np.ndarray] = []
    all_high_mask: List[np.ndarray] = []

    for b_np in loader:
        actual_bs = int(b_np["action_id"].shape[0])
        step_in_np = {k: b_np[k] for k in _VAL_STEP_KEYS}
        padded_in = _pad_batch_to_static(step_in_np, batch_size)
        valid_row_np = np.zeros((batch_size,), dtype=np.bool_)
        valid_row_np[:actual_bs] = True

        b_jax = _place_val_batch(padded_in, data_sharding)
        v_jax = jax.device_put(valid_row_np, data_sharding) if data_sharding is not None else jnp.asarray(valid_row_np)
        sums_d, pol_d, tenpai_d = val_step_fn(params, b_jax, v_jax)
        # Keep static slice shape across ragged shard tails so XLA never recompiles a slice op.
        pol_sub_d = pol_d[::temp_stride] if temp_stride > 1 else pol_d
        sums_np, pol_sub_np, tenpai_np = jax.device_get((sums_d, pol_sub_d, tenpai_d))

        for k, v in sums_np.items():
            totals[k] = totals.get(k, 0.0) + float(v)

        legal_a = np.asarray(b_np["legal_mask"], dtype=bool)
        active = legal_a.sum(axis=-1) >= 2
        if np.any(active):
            active_sub = active[::temp_stride]
            if np.any(active_sub):
                pol_valid_sub = pol_sub_np[: active_sub.shape[0]]
                sub_pol_logits.append(np.asarray(pol_valid_sub[active_sub], dtype=np.float32))
                sub_actions.append(np.asarray(b_np["action_id"][::temp_stride][active_sub], dtype=np.int32))
                sub_legal.append(legal_a[::temp_stride][active_sub])

            all_tenpai_probs.append(np.asarray(tenpai_np[:actual_bs][active], dtype=np.float32))
            all_opp_tenpai.append(np.asarray(b_np["opp_tenpai"][active], dtype=np.float32))
            high = (
                (np.asarray(b_np["rem_wall"][active], dtype=np.int32)[:, None] <= 26)
                | np.asarray(b_np["opp_riichi"][active], dtype=bool)
                | (np.asarray(b_np["opp_meld_counts"][active], dtype=np.int32) >= 2)
            )
            all_high_mask.append(high)

    n_active = totals.get("n_active", 0.0)
    val_policy_nll = (totals["sum_policy_nll"] / n_active) if n_active > 0 else float("nan")
    overall_top1 = (totals["sum_policy_top1"] / n_active) if n_active > 0 else float("nan")

    n_disc = totals.get("n_disc", 0.0)
    discard_top1 = (totals["sum_disc_top1"] / n_disc) if n_disc > 0 else float("nan")

    n_call = totals.get("n_call", 0.0)
    if n_call > 0:
        tp = totals["sum_call_tp"]
        fp = totals["sum_call_fp"]
        fn = totals["sum_call_fn"]
        call_f1 = (2.0 * tp / max(2.0 * tp + fp + fn, 1e-8)) if (2.0 * tp + fp + fn) > 0 else 1.0
        call_rate_true = totals["sum_call_true"] / n_call
        call_rate_pred = totals["sum_call_pred_prob"] / n_call
        call_rate_bias = abs(call_rate_pred - call_rate_true)
    else:
        call_f1 = call_rate_true = call_rate_pred = call_rate_bias = float("nan")

    n_riichi = totals.get("n_riichi", 0.0)
    if n_riichi > 0:
        riichi_acc = totals["sum_riichi_acc"] / n_riichi
        riichi_rate_true = totals["sum_riichi_true"] / n_riichi
        riichi_rate_pred = totals["sum_riichi_pred_prob"] / n_riichi
        riichi_rate_bias = abs(riichi_rate_pred - riichi_rate_true)
    else:
        riichi_acc = riichi_rate_true = riichi_rate_pred = riichi_rate_bias = float("nan")

    if sub_pol_logits:
        t_star, val_policy_nll_cal = find_optimal_temperature(
            np.concatenate(sub_pol_logits, axis=0),
            np.concatenate(sub_actions, axis=0),
            np.concatenate(sub_legal, axis=0),
        )
    else:
        t_star, val_policy_nll_cal = 1.0, float("nan")

    belief_ce = (totals["sum_belief_ce"] / n_active) if n_active > 0 else float("nan")
    belief_baseline_ce = (totals["sum_belief_baseline_ce"] / n_active) if n_active > 0 else float("nan")
    belief_ce_reduction = (
        (belief_baseline_ce - belief_ce) / max(belief_baseline_ce, 1e-8)
        if np.isfinite(belief_ce) and np.isfinite(belief_baseline_ce)
        else float("nan")
    )

    if all_tenpai_probs:
        tenpai_probs_a = np.concatenate(all_tenpai_probs, axis=0)
        opp_tenpai_a = np.concatenate(all_opp_tenpai, axis=0)
        high_mask = np.concatenate(all_high_mask, axis=0)
        tenpai_auc_all = compute_binary_roc_auc(opp_tenpai_a.reshape(-1), tenpai_probs_a.reshape(-1))
        tenpai_auc_high = (
            compute_binary_roc_auc(opp_tenpai_a[high_mask], tenpai_probs_a[high_mask])
            if np.any(high_mask)
            else float("nan")
        )
    else:
        tenpai_auc_all = tenpai_auc_high = float("nan")

    student_rank_ce = (totals["sum_stu_ce"] / n_active) if n_active > 0 else float("nan")
    teacher_rank_ce = (totals["sum_tea_ce"] / n_active) if n_active > 0 else float("nan")
    teacher_advantage = student_rank_ce - teacher_rank_ce

    n_east1 = totals.get("n_east1", 0.0)
    n_south4 = totals.get("n_south4", 0.0)
    student_east1_ce = (totals["sum_east1_ce"] / n_east1) if n_east1 > 0 else float("nan")
    student_south4_ce = (totals["sum_south4_ce"] / n_south4) if n_south4 > 0 else float("nan")

    return {
        "val_policy_nll": float(val_policy_nll),
        "val_policy_nll_cal": float(val_policy_nll_cal),
        "val_policy_top1": float(overall_top1),
        "val_discard_top1": float(discard_top1),
        "val_call_f1": float(call_f1),
        "val_call_rate_true": float(call_rate_true),
        "val_call_rate_pred": float(call_rate_pred),
        "val_call_rate_bias": float(call_rate_bias),
        "val_riichi_acc": float(riichi_acc),
        "val_riichi_rate_true": float(riichi_rate_true),
        "val_riichi_rate_pred": float(riichi_rate_pred),
        "val_riichi_rate_bias": float(riichi_rate_bias),
        "val_optimal_temp": float(t_star),
        "val_belief_ce": float(belief_ce),
        "val_belief_baseline_ce": float(belief_baseline_ce),
        "val_belief_ce_reduction": float(belief_ce_reduction),
        "val_tenpai_auc_all": float(tenpai_auc_all),
        "val_tenpai_auc_high": float(tenpai_auc_high),
        "val_student_rank_ce": float(student_rank_ce),
        "val_teacher_rank_ce": float(teacher_rank_ce),
        "val_teacher_advantage": float(teacher_advantage),
        "val_student_east1_ce": float(student_east1_ce),
        "val_student_south4_ce": float(student_south4_ce),
    }


def evaluate_offline_val(
    model_cfg: ModelConfig,
    params: Any,
    val_shards: Sequence[Path | str],
    batch_size: int = 512,
    prefetch: int = 0,
    forward_fn: Optional[Callable] = None,
    val_step_fn: Optional[Callable] = None,
    data_sharding: Optional[NamedSharding] = None,
    n_val_samples: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate Dimensions 1, 2, and 3 on held-out Validation shards using EMA weights.

    When `forward_fn` is None, runs the fast on-device `val_step_fn` (with SPMD `data_sharding`
    when provided) so all heavy softmax/belief/rank reductions execute on TPU rather than CPU.
    """
    if forward_fn is None:
        _step = build_val_step_fn(model_cfg) if val_step_fn is None else val_step_fn
        return _evaluate_offline_val_on_device(
            _step,
            params,
            val_shards,
            batch_size=batch_size,
            prefetch=prefetch,
            data_sharding=data_sharding,
            n_val_samples=n_val_samples,
        )

    _forward = forward_fn

    loader = Phase0ShardLoader(
        val_shards,
        batch_size=batch_size,
        shuffle=False,
        suit_augment=False,
        drop_last=False,
        keys=_VAL_LOADER_KEYS,
        prefetch=prefetch,
        upcast_float32=False,
    )

    all_pol_logits: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    all_legal: List[np.ndarray] = []
    all_bel_probs: List[np.ndarray] = []
    all_bel_counts: List[np.ndarray] = []
    all_opp_hand_sizes: List[np.ndarray] = []
    all_tenpai_probs: List[np.ndarray] = []
    all_opp_tenpai: List[np.ndarray] = []
    all_opp_riichi: List[np.ndarray] = []
    all_opp_melds: List[np.ndarray] = []
    all_rem_wall: List[np.ndarray] = []
    all_stu_logits: List[np.ndarray] = []
    all_tea_logits: List[np.ndarray] = []
    all_final_rank: List[np.ndarray] = []
    all_round_num: List[np.ndarray] = []

    for b_np in loader:
        actual_bs = int(b_np["action_id"].shape[0])
        model_in_np = {k: b_np[k] for k in _MODEL_INPUT_KEYS}
        padded_in = _pad_batch_to_static(model_in_np, batch_size)
        b_jax = _place_val_batch(padded_in, data_sharding)
        out = jax.device_get(_forward(params, b_jax))

        all_pol_logits.append(np.asarray(out["policy_logits"][:actual_bs], dtype=np.float32))
        all_actions.append(np.asarray(b_np["action_id"], dtype=np.int32))
        all_legal.append(np.asarray(b_np["legal_mask"], dtype=bool))
        all_bel_probs.append(np.asarray(out["belief_probs"][:actual_bs], dtype=np.float32))
        all_bel_counts.append(np.asarray(b_np["belief_counts"], dtype=np.float32))
        all_opp_hand_sizes.append(np.asarray(b_np["opp_hand_sizes"], dtype=np.float32))
        all_tenpai_probs.append(np.asarray(out["tenpai_probs"][:actual_bs], dtype=np.float32))
        all_opp_tenpai.append(np.asarray(b_np["opp_tenpai"], dtype=np.float32))
        all_opp_riichi.append(np.asarray(b_np["opp_riichi"], dtype=bool))
        all_opp_melds.append(np.asarray(b_np["opp_meld_counts"], dtype=np.int32))
        all_rem_wall.append(np.asarray(b_np["rem_wall"], dtype=np.int32))
        all_stu_logits.append(np.asarray(out["student_rank_logits"][:actual_bs], dtype=np.float32))
        all_tea_logits.append(np.asarray(out["teacher_rank_logits"][:actual_bs], dtype=np.float32))
        all_final_rank.append(np.asarray(b_np["final_rank"], dtype=np.int32))
        all_round_num.append(np.asarray(b_np["round_num"], dtype=np.int32))

    pol_logits = np.concatenate(all_pol_logits, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    legal = np.concatenate(all_legal, axis=0)
    bel_probs = np.concatenate(all_bel_probs, axis=0)
    bel_counts = np.concatenate(all_bel_counts, axis=0)
    opp_hand_sizes = np.concatenate(all_opp_hand_sizes, axis=0)
    tenpai_probs = np.concatenate(all_tenpai_probs, axis=0)
    opp_tenpai = np.concatenate(all_opp_tenpai, axis=0)
    opp_riichi = np.concatenate(all_opp_riichi, axis=0)
    opp_melds = np.concatenate(all_opp_melds, axis=0)
    rem_wall = np.concatenate(all_rem_wall, axis=0)
    stu_logits = np.concatenate(all_stu_logits, axis=0)
    tea_logits = np.concatenate(all_tea_logits, axis=0)
    final_rank = np.concatenate(all_final_rank, axis=0)
    round_num = np.concatenate(all_round_num, axis=0)

    # Dimension 1: Policy Accuracy & Calibration (strictly non-trivial steps)
    active = legal.sum(axis=-1) >= 2
    log_p = _masked_log_softmax_np(pol_logits, legal)
    probs = np.where(legal, np.exp(log_p), 0.0)
    row_idx = np.arange(actions.shape[0])
    nll_per_step = -log_p[row_idx, actions]
    val_policy_nll = float(np.mean(nll_per_step[active])) if np.any(active) else float("nan")
    preds = np.argmax(np.where(legal, pol_logits, NEG_INF), axis=-1)
    overall_top1 = float(np.mean(preds[active] == actions[active])) if np.any(active) else float("nan")

    step_cat = classify_decision_step_np(legal)
    disc_sel = active & (step_cat == STEP_DISCARD) & is_discard_action(actions)
    discard_top1 = float(np.mean(preds[disc_sel] == actions[disc_sel])) if np.any(disc_sel) else float("nan")

    call_sel = active & (step_cat == STEP_CALL)
    if np.any(call_sel):
        y_call_true = is_call_action(actions[call_sel])
        y_call_pred = is_call_action(preds[call_sel])
        tp = float(np.sum(y_call_true & y_call_pred))
        fp = float(np.sum((~y_call_true) & y_call_pred))
        fn = float(np.sum(y_call_true & (~y_call_pred)))
        call_f1 = (2.0 * tp / max(2.0 * tp + fp + fn, 1e-8)) if (2.0 * tp + fp + fn) > 0 else 1.0
        p_call_prob = np.sum(probs[call_sel][:, CALL_ACTION_MASK_NP], axis=-1)
        call_rate_true = float(np.mean(y_call_true))
        call_rate_pred = float(np.mean(p_call_prob))
        call_rate_bias = abs(call_rate_pred - call_rate_true)
    else:
        call_f1 = call_rate_true = call_rate_pred = call_rate_bias = float("nan")

    riichi_sel = active & (step_cat == STEP_RIICHI)
    if np.any(riichi_sel):
        y_r_true = actions[riichi_sel] == Action.RIICHI
        y_r_pred = preds[riichi_sel] == Action.RIICHI
        riichi_acc = float(np.mean(y_r_true == y_r_pred))
        riichi_rate_true = float(np.mean(y_r_true))
        riichi_rate_pred = float(np.mean(probs[riichi_sel, Action.RIICHI]))
        riichi_rate_bias = abs(riichi_rate_pred - riichi_rate_true)
    else:
        riichi_acc = riichi_rate_true = riichi_rate_pred = riichi_rate_bias = float("nan")

    t_star, val_policy_nll_cal = find_optimal_temperature(pol_logits, actions, legal)

    # Dimension 2: Belief Physical Reasoning (non-trivial steps only, per doc)
    bel_probs_a = bel_probs[active]
    bel_counts_a = bel_counts[active]
    opp_hand_sizes_a = opp_hand_sizes[active]
    n_t = np.sum(bel_counts_a, axis=-1)
    q_t = bel_counts_a / np.maximum(n_t[..., None], 1.0)
    ce_model_t = -np.sum(q_t * np.log(np.clip(bel_probs_a, 1e-7, 1.0)), axis=-1)
    total_n = np.maximum(np.sum(n_t, axis=-1), 1.0)
    belief_ce = float(np.mean(np.sum(n_t * ce_model_t, axis=-1) / total_n))

    wall_unseen = np.maximum(total_n - np.sum(opp_hand_sizes_a, axis=-1), 0.0)
    base_caps = np.concatenate([opp_hand_sizes_a, wall_unseen[:, None]], axis=-1)
    base_probs = base_caps / np.maximum(np.sum(base_caps, axis=-1, keepdims=True), 1.0)
    ce_base_t = -np.sum(q_t * np.log(np.clip(base_probs[:, None, :], 1e-7, 1.0)), axis=-1)
    belief_baseline_ce = float(np.mean(np.sum(n_t * ce_base_t, axis=-1) / total_n))
    belief_ce_reduction = (belief_baseline_ce - belief_ce) / max(belief_baseline_ce, 1e-8)

    opp_tenpai_a = opp_tenpai[active]
    tenpai_probs_a = tenpai_probs[active]
    tenpai_auc_all = compute_binary_roc_auc(opp_tenpai_a.reshape(-1), tenpai_probs_a.reshape(-1))
    high_mask = (
        (rem_wall[active, None] <= 26)
        | opp_riichi[active]
        | (opp_melds[active] >= 2)
    )
    tenpai_auc_high = (
        compute_binary_roc_auc(opp_tenpai_a[high_mask], tenpai_probs_a[high_mask])
        if np.any(high_mask)
        else float("nan")
    )

    # Dimension 3: Dual Critic Rank Valuation (non-trivial steps only, per doc)
    stu_lp = _log_softmax_np(stu_logits[active])
    tea_lp = _log_softmax_np(tea_logits[active])
    final_rank_a = final_rank[active]
    rank_row_idx = np.arange(final_rank_a.shape[0])
    stu_ce_vec = -stu_lp[rank_row_idx, final_rank_a]
    tea_ce_vec = -tea_lp[rank_row_idx, final_rank_a]

    student_rank_ce = float(np.mean(stu_ce_vec))
    teacher_rank_ce = float(np.mean(tea_ce_vec))
    teacher_advantage = student_rank_ce - teacher_rank_ce

    east1_mask = round_num[active] == 0
    south4_mask = round_num[active] >= 7
    student_east1_ce = float(np.mean(stu_ce_vec[east1_mask])) if np.any(east1_mask) else float("nan")
    student_south4_ce = float(np.mean(stu_ce_vec[south4_mask])) if np.any(south4_mask) else float("nan")

    return {
        "val_policy_nll": val_policy_nll,
        "val_policy_nll_cal": val_policy_nll_cal,
        "val_policy_top1": overall_top1,
        "val_discard_top1": discard_top1,
        "val_call_f1": call_f1,
        "val_call_rate_true": call_rate_true,
        "val_call_rate_pred": call_rate_pred,
        "val_call_rate_bias": call_rate_bias,
        "val_riichi_acc": riichi_acc,
        "val_riichi_rate_true": riichi_rate_true,
        "val_riichi_rate_pred": riichi_rate_pred,
        "val_riichi_rate_bias": riichi_rate_bias,
        "val_optimal_temp": t_star,
        "val_belief_ce": belief_ce,
        "val_belief_baseline_ce": belief_baseline_ce,
        "val_belief_ce_reduction": float(belief_ce_reduction),
        "val_tenpai_auc_all": float(tenpai_auc_all),
        "val_tenpai_auc_high": float(tenpai_auc_high),
        "val_student_rank_ce": student_rank_ce,
        "val_teacher_rank_ce": teacher_rank_ce,
        "val_teacher_advantage": float(teacher_advantage),
        "val_student_east1_ce": student_east1_ce,
        "val_student_south4_ce": student_south4_ce,
    }


def rotate_initial_state(state: Any, shift: jax.Array) -> Any:
    """Cyclically rotate player-indexed state by ``shift`` seats.

    Used by Dimension 4 to play the *same wall* from all four seat orientations
    (the doc's ``128 walls x 4 orientations``), rather than four independent
    draws of the same wall. Only the game-start state is rotated, where rivers,
    melds, and furiten are empty; the per-player arrays are still rolled
    generically so the helper stays correct if reused later.
    """
    shift = jnp.asarray(shift, dtype=jnp.int32)

    def _roll_scalar(x: jax.Array) -> jax.Array:
        return jnp.where(x >= 0, jnp.mod(x.astype(jnp.int32) + shift, 4), x).astype(x.dtype)

    players = state.players
    rotated_players = players.replace(
        **{
            name: jnp.roll(getattr(players, name), shift, axis=0)
            for name in players.__dataclass_fields__
        }
    )

    rs = state.round_state
    actor = rs.action_history[0]
    rotated_actor = jnp.where(
        actor >= 0,
        jnp.mod(actor.astype(jnp.int32) + shift, 4),
        actor,
    ).astype(rs.action_history.dtype)
    rotated_rs = rs.replace(
        init_wind=jnp.roll(rs.init_wind, shift, axis=0),
        seat_wind=jnp.roll(rs.seat_wind, shift, axis=0),
        order_points=jnp.roll(rs.order_points, shift, axis=0),
        score=jnp.roll(rs.score, shift, axis=0),
        dealer=_roll_scalar(rs.dealer),
        last_player=_roll_scalar(rs.last_player),
        target=_roll_scalar(rs.target),
        action_history=rs.action_history.at[0].set(rotated_actor),
    )
    return state.replace(
        current_player=_roll_scalar(state.current_player),
        players=rotated_players,
        round_state=rotated_rs,
        rewards=jnp.roll(state.rewards, shift, axis=0),
        pending_rewards=jnp.roll(state.pending_rewards, shift, axis=0),
        pending_winners=jnp.roll(state.pending_winners, shift, axis=0),
    )


def _is_compile_oom(exc: BaseException) -> bool:
    """True for XLA's compile-time HBM exhaustion (TPU E1000 / device OOM)."""
    message = str(exc)
    return (
        isinstance(exc, Exception)
        and "RESOURCE_EXHAUSTED" in message
        and ("memory" in message.lower() or "oom" in message.lower())
    )


def evaluate_closed_loop_selfplay(
    model_cfg: ModelConfig,
    params: Any,
    num_walls: int = 128,
    temperature: float = 1.0,
    greedy: bool = False,
    max_steps_per_game: int = 2400,
    chunk_games: int = 16,
    seed: int = 0,
) -> Dict[str, float]:
    """Dimension 4: Closed-loop JAX 4x BC self-play over `num_walls x 4` full-hanchan games.

    - Uses a single batched `while_loop` outside `vmap` (no `lax.cond` inside `vmap` and
      one batched `model.apply` per step), preventing TPU E1000 CompileTimeHbmOom and
      exiting each chunk as soon as all lanes terminate.
    - Automatically halves `chunk_games` on XLA compile-time HBM OOM.
    - Uses exact single-fire round-boundary detection under `round_end="auto"`.
    - Tracks `round_had_ron` so double-ron increments `wins` by 2 and `deal_ins` by 1.
    - Plays each wall from all four seat orientations (`rotate_initial_state`),
      matching the doc's `128 walls x 4 orientations = 512 games`.
    """
    model = SovereignNextNet(cfg=model_cfg)
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    temp = jnp.float32(max(float(temperature), 1e-4))
    max_steps = int(max_steps_per_game)

    @jax.jit
    def _run_chunk(init_keys: jax.Array, play_keys: jax.Array, shifts: jax.Array):
        lanes = init_keys.shape[0]
        init_states = jax.vmap(lambda k, s: rotate_initial_state(env.init(k), s))(init_keys, shifts)

        def cond_fn(carry):
            states, _, step_idx, *_ = carry
            done = states.terminated | states.truncated
            return jnp.any(~done) & (step_idx < max_steps)

        def body_fn(carry):
            (
                states,
                rngs,
                step_idx,
                rounds,
                wins,
                deal_ins,
                riichis,
                melds,
                triple_rons,
                round_had_ron,
                round_wins,
                round_dealt,
                round_aborted,
            ) = carry
            split_keys = jax.vmap(lambda k: jax.random.split(k, 3))(rngs)
            next_rngs, k_acts, k_steps = split_keys[:, 0], split_keys[:, 1], split_keys[:, 2]

            done = states.terminated | states.truncated
            clean_st = jax.vmap(clean_auto_reset_state)(states)
            pub = jax.vmap(encode_public_obs)(clean_st)
            logits = model.apply(
                params,
                spatial_obs=pub["spatial_obs"],
                event_tokens=pub["event_tokens"],
                event_mask=pub["event_mask"],
            )["policy_logits"]
            masked = jnp.where(pub["legal_mask"], logits / temp, NEG_INF)
            acts = (
                jnp.argmax(masked, axis=-1).astype(jnp.int32)
                if greedy
                else jax.vmap(jax.random.categorical)(k_acts, masked).astype(jnp.int32)
            )
            raw_next = jax.vmap(env.step)(states, acts, k_steps)
            next_states = jax.tree_util.tree_map(
                lambda old, new: jnp.where(
                    done.reshape((-1,) + (1,) * (old.ndim - 1)), old, new
                ),
                states,
                raw_next,
            )

            # Under round_end="auto", the terminating step immediately advances round/honba or sets terminated=True.
            round_ended = (~done) & (
                (next_states.round_state.round != states.round_state.round)
                | (next_states.round_state.honba != states.round_state.honba)
                | next_states.terminated
            )
            is_win_act = (~done) & ((acts == Action.TSUMO) | (acts == Action.RON))
            is_ron_act = (~done) & (acts == Action.RON)
            # 三家和: the 3rd RON on the same discard voids the round. It pays nothing,
            # so it must not count as a win/deal-in (the dealer just repeats the hand).
            is_triple_ron = (
                is_ron_act & (jnp.sum(states.pending_winners.astype(jnp.int32), axis=-1) >= 2)
            )
            is_ron_act = is_ron_act & ~is_triple_ron
            is_win_act = is_win_act & ~is_triple_ron
            had_ron_now = round_had_ron | is_ron_act

            r_cnt = jnp.where(round_ended, jnp.sum(states.players.riichi.astype(jnp.int32), axis=-1), 0)
            m_cnt = jnp.where(round_ended, jnp.sum((~states.players.is_hand_concealed).astype(jnp.int32), axis=-1), 0)

            rounds = rounds + round_ended.astype(jnp.int32)
            # Include the action that just ended the round before committing.
            round_wins_now = jnp.where(
                is_triple_ron, jnp.int32(0), round_wins + is_win_act.astype(jnp.int32)
            )
            round_dealt_now = jnp.where(
                is_triple_ron, jnp.bool_(False), round_dealt | is_ron_act
            )
            # Commit this round's wins/deal-ins only when it settles normally.
            commit = round_ended & ~round_aborted
            wins = wins + jnp.where(commit, round_wins_now, 0)
            deal_ins = deal_ins + (commit & round_dealt_now).astype(jnp.int32)
            triple_rons = triple_rons + is_triple_ron.astype(jnp.int32)
            riichis = riichis + r_cnt
            melds = melds + m_cnt
            next_round_wins = jnp.where(round_ended, jnp.int32(0), round_wins_now)
            next_round_dealt = jnp.where(round_ended, jnp.bool_(False), round_dealt_now)
            next_round_had_ron = jnp.where(round_ended, jnp.bool_(False), had_ron_now)
            next_round_aborted = jnp.where(round_ended, jnp.bool_(False), round_aborted | is_triple_ron)
            return (
                next_states,
                next_rngs,
                step_idx + jnp.int32(1),
                rounds,
                wins,
                deal_ins,
                riichis,
                melds,
                triple_rons,
                next_round_had_ron,
                next_round_wins,
                next_round_dealt,
                next_round_aborted,
            )

        z_i32 = jnp.zeros((lanes,), dtype=jnp.int32)
        z_bool = jnp.zeros((lanes,), dtype=jnp.bool_)
        init_carry = (
            init_states,
            play_keys,
            jnp.int32(0),
            z_i32,
            z_i32,
            z_i32,
            z_i32,
            z_i32,
            z_i32,
            z_bool,
            z_i32,
            z_bool,
            z_bool,
        )
        (
            final_states,
            _,
            _,
            rounds,
            wins,
            deal_ins,
            riichis,
            melds,
            triple_rons,
            _,
            _,
            _,
            _,
        ) = jax.lax.while_loop(cond_fn, body_fn, init_carry)
        return final_states.terminated, rounds, wins, deal_ins, riichis, melds, triple_rons

    num_games = int(num_walls) * 4
    master = jax.random.PRNGKey(int(seed))
    k_walls, k_plays = jax.random.split(master)
    # 128 distinct walls, each played from all four seat orientations.
    wall_keys = jnp.repeat(jax.random.split(k_walls, int(num_walls)), 4, axis=0)
    seat_shifts = jnp.tile(jnp.arange(4, dtype=jnp.int32), int(num_walls))
    play_keys = jax.random.split(k_plays, num_games)

    static_chunk = min(max(1, int(chunk_games)), num_games)
    while True:
        try:
            tot_finished = tot_rounds = tot_wins = tot_deal_ins = tot_riichis = tot_melds = tot_triple = 0
            for start in range(0, num_games, static_chunk):
                end = min(start + static_chunk, num_games)
                cnt = end - start
                wk = wall_keys[start:end]
                pk = play_keys[start:end]
                sk = seat_shifts[start:end]
                if cnt < static_chunk:
                    pad_n = static_chunk - cnt
                    wk = jnp.concatenate([wk, jnp.repeat(wk[-1:], pad_n, axis=0)], axis=0)
                    pk = jnp.concatenate([pk, jnp.repeat(pk[-1:], pad_n, axis=0)], axis=0)
                    sk = jnp.concatenate([sk, jnp.repeat(sk[-1:], pad_n, axis=0)], axis=0)
                fin, rds, ws, dis, rcs, mds, trs = jax.device_get(_run_chunk(wk, pk, sk))
                tot_finished += int(np.sum(fin[:cnt]))
                tot_rounds += int(np.sum(rds[:cnt]))
                tot_wins += int(np.sum(ws[:cnt]))
                tot_deal_ins += int(np.sum(dis[:cnt]))
                tot_riichis += int(np.sum(rcs[:cnt]))
                tot_melds += int(np.sum(mds[:cnt]))
                tot_triple += int(np.sum(trs[:cnt]))
            break
        except Exception as exc:
            if static_chunk <= 1 or not _is_compile_oom(exc):
                raise
            smaller = max(1, static_chunk // 2)
            print(
                f"[Phase0:D4] self-play compile OOM at chunk_games={static_chunk}; retrying with {smaller}",
                flush=True,
            )
            static_chunk = smaller

    player_rounds = max(tot_rounds * 4, 1)
    return {
        "sp_num_games": float(num_games),
        "sp_finished_games": float(tot_finished),
        "sp_total_rounds": float(tot_rounds),
        "sp_triple_ron_aborts": float(tot_triple),
        "sp_win_rate": float(tot_wins / player_rounds),
        "sp_deal_in_rate": float(tot_deal_ins / player_rounds),
        "sp_riichi_rate": float(tot_riichis / player_rounds),
        "sp_meld_rate": float(tot_melds / player_rounds),
    }


def evaluate_duplicate_vs_v6(
    model_cfg: ModelConfig,
    params: Any,
    v6_checkpoint_dir: Path | str,
    num_walls: int = 128,
    temperature: float = 1.0,
    seed: int = 0,
    chunk_walls: int = 8,
    greedy: bool = True,
) -> Dict[str, float]:
    """Doc-required D4: paired fixed-wall Duplicate 1v3 vs the frozen v6 BC checkpoint.

    The candidate (new ACH BC) occupies one seat per lane while three v6 BC actors occupy
    the other seats; every wall is replayed with all four seat rotations, so the returned
    Tenhou-point advantage is a paired, variance-reduced estimate of the policy gap.
    """
    import pickle

    from mahjong_rl.config import BeliefConfig, EvalConfig, GRPConfig
    from mahjong_rl.config import ModelConfig as V6ModelConfig
    from mahjong_rl.eval.duplicate_eval import evaluate_duplicate_1v3
    from mahjong_rl.eval.mjai_bridge import make_v6_policy_actor
    from mahjong_rl.models.belief import BeliefNet
    from mahjong_rl.models.equivariant import SovereignPolicyNet
    from mahjong_rl.models.grp import GRPNet

    ckpt_dir = Path(v6_checkpoint_dir)
    with open(ckpt_dir / "bc_phase0c.pkl", "rb") as f:
        d_bc = pickle.load(f)
    with open(ckpt_dir / "belief_phase0a.pkl", "rb") as f:
        d_bel = pickle.load(f)
    with open(ckpt_dir / "grp_phase0b.pkl", "rb") as f:
        d_grp = pickle.load(f)

    v6_pol_cfg = V6ModelConfig(**d_bc["model_config"])
    bel_cfg = BeliefConfig(**d_bel["config"])
    grp_cfg = GRPConfig(**d_grp["config"])
    v6_policy_model = SovereignPolicyNet(config=v6_pol_cfg)
    v6_belief_model = BeliefNet(config=bel_cfg)
    v6_grp_model = GRPNet(config=grp_cfg)
    belief_t_cal = float(d_bel.get("t_cal", d_bc.get("t_cal", 1.0)))

    multi_device = jax.local_device_count() > 1
    if multi_device:
        # pmap requires closed-over constants without a single-device sharding.
        v6_pol_params = jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), d_bc["params"])
        v6_bel_params = jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), d_bel["params"])
        v6_grp_params = jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), d_grp["params"])
        ach_params = jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), params)
    else:
        v6_pol_params = jax.device_put(d_bc["params"])
        v6_bel_params = jax.device_put(d_bel["params"])
        v6_grp_params = jax.device_put(d_grp["params"])
        ach_params = params

    base_actor = make_v6_policy_actor(
        v6_policy_model,
        v6_pol_params,
        v6_belief_model,
        v6_bel_params,
        v6_grp_model,
        v6_grp_params,
        belief_t_cal=belief_t_cal,
        greedy=bool(greedy),
    )

    ach_model = SovereignNextNet(cfg=model_cfg)
    temp = jnp.float32(max(float(temperature), 1e-4))

    def candidate_actor(state, key):
        clean_st = clean_auto_reset_state(state)
        pub = encode_public_obs(clean_st)
        logits = ach_model.apply(
            ach_params,
            spatial_obs=pub["spatial_obs"][None, ...],
            event_tokens=pub["event_tokens"][None, ...],
            event_mask=pub["event_mask"][None, ...],
        )["policy_logits"][0]
        masked = jnp.where(pub["legal_mask"], logits / temp, NEG_INF)
        return (
            jnp.argmax(masked).astype(jnp.int32)
            if greedy
            else jax.random.categorical(key, masked).astype(jnp.int32)
        )

    eval_cfg = EvalConfig(
        env_name="red_4p",
        round_mode="half",
        num_walls=int(num_walls),
        max_steps=2400,
        rule_name="7d",
        seed=int(seed),
        greedy=bool(greedy),
    )
    cur_chunk = min(max(1, int(chunk_walls)), int(num_walls))
    while True:
        try:
            dup = evaluate_duplicate_1v3(
                candidate_actor,
                base_actor,
                cfg=eval_cfg,
                chunk_walls=cur_chunk,
            )
            break
        except Exception as exc:
            if cur_chunk <= 1 or not _is_compile_oom(exc):
                raise
            smaller = max(1, cur_chunk // 2)
            print(
                f"[Phase0:D4] duplicate-vs-v6 compile OOM at chunk_walls={cur_chunk}; retrying with {smaller}",
                flush=True,
            )
            cur_chunk = smaller
    pt_mean = float(dup.get("tenhou_pt_mean", float("nan")))
    pt_ci = float(dup.get("tenhou_pt_ci95", float("nan")))
    return {
        "sp_v6_pt_advantage": float(dup.get("tenhou_pt_mean_minus_null", float("nan"))),
        "sp_v6_pt_advantage_ci95_low": pt_mean - pt_ci,
        "sp_v6_pt_ci95": pt_ci,
        "sp_v6_finished_wall_ratio": float(dup.get("finished_wall_ratio", float("nan"))),
        "sp_v6_tenhou_pt_mean": pt_mean,
        "sp_v6_avg_rank": float(dup.get("avg_rank", float("nan"))),
        "sp_v6_hora_rate": float(dup.get("hora_rate", float("nan"))),
        "sp_v6_deal_in_rate": float(dup.get("deal_in_rate", float("nan"))),
        "sp_v6_riichi_rate": float(dup.get("riichi_rate", float("nan"))),
        "sp_v6_meld_rate": float(dup.get("meld_rate", float("nan"))),
    }


def check_pass_gates(
    metrics: Dict[str, float],
    cfg: PassGateConfig = PassGateConfig(),
    include_selfplay: bool = True,
) -> Dict[str, Any]:
    """Evaluate all four hard Phase 0 Pass Gates and return structured pass/fail report."""

    def _in_range(val: float, lo: float, hi: float) -> bool:
        return bool(np.isfinite(val) and lo <= val <= hi)

    def _ge(val: float, thresh: float) -> bool:
        return bool(np.isfinite(val) and val >= thresh)

    def _le(val: float, thresh: float) -> bool:
        return bool(np.isfinite(val) and val <= thresh)

    dim1 = {
        "discard_top1": _ge(metrics.get("val_discard_top1", float("nan")), cfg.min_discard_top1),
        "call_f1": _ge(metrics.get("val_call_f1", float("nan")), cfg.min_call_f1),
        "riichi_acc": _ge(metrics.get("val_riichi_acc", float("nan")), cfg.min_riichi_acc),
        "call_rate_bias": _le(metrics.get("val_call_rate_bias", float("nan")), cfg.max_call_rate_bias),
        "riichi_rate_bias": _le(metrics.get("val_riichi_rate_bias", float("nan")), cfg.max_riichi_rate_bias),
        "optimal_temp": _in_range(metrics.get("val_optimal_temp", float("nan")), cfg.temp_cal_min, cfg.temp_cal_max),
    }
    dim2 = {
        "belief_ce_reduction": _ge(metrics.get("val_belief_ce_reduction", float("nan")), cfg.min_belief_ce_reduction),
        "tenpai_auc_all": _ge(metrics.get("val_tenpai_auc_all", float("nan")), cfg.min_tenpai_auc_all),
        "tenpai_auc_high": _ge(metrics.get("val_tenpai_auc_high", float("nan")), cfg.min_tenpai_auc_high),
    }
    stu_ce = metrics.get("val_student_rank_ce", float("nan"))
    tea_ce = metrics.get("val_teacher_rank_ce", float("nan"))
    tea_adv = metrics.get("val_teacher_advantage", float("nan"))
    east1_ce = metrics.get("val_student_east1_ce", float("nan"))
    east1_lo, east1_hi = cfg.student_east1_ce_range
    dim3 = {
        "teacher_lt_student": bool(np.isfinite(stu_ce) and np.isfinite(tea_ce) and tea_ce < stu_ce),
        "student_rank_ce": _le(stu_ce, cfg.max_student_rank_ce),
        "east1_rank_ce": _in_range(east1_ce, east1_lo, east1_hi),
        "south4_rank_ce": _le(metrics.get("val_student_south4_ce", float("nan")), cfg.max_south4_rank_ce),
        "rank_ce_ladder": bool(
            np.isfinite(east1_ce)
            and np.isfinite(metrics.get("val_student_south4_ce", float("nan")))
            and metrics["val_student_south4_ce"] <= east1_ce
        ),
        "teacher_advantage": _in_range(tea_adv, cfg.min_teacher_advantage, cfg.max_teacher_advantage),
    }
    sp_games = metrics.get("sp_num_games", float("nan"))
    sp_finished = metrics.get("sp_finished_games", float("nan"))
    v6_adv = metrics.get("sp_v6_pt_advantage", float("nan"))
    v6_ci_low = metrics.get("sp_v6_pt_advantage_ci95_low", float("nan"))
    v6_finished = metrics.get("sp_v6_finished_wall_ratio", float("nan"))
    dim4 = {
        "selfplay_evaluated": bool(include_selfplay),
        "finished_all_games": bool(
            np.isfinite(sp_games) and np.isfinite(sp_finished) and sp_finished == sp_games
        ),
        "win_rate": _in_range(metrics.get("sp_win_rate", float("nan")), *cfg.win_rate_range),
        "deal_in_rate": _in_range(metrics.get("sp_deal_in_rate", float("nan")), *cfg.deal_in_rate_range),
        "riichi_rate": _in_range(metrics.get("sp_riichi_rate", float("nan")), *cfg.riichi_rate_range),
        "meld_rate": _in_range(metrics.get("sp_meld_rate", float("nan")), *cfg.meld_rate_range),
    }
    if cfg.require_v6_baseline:
        dim4["v6_baseline_evaluated"] = bool(np.isfinite(v6_adv) and np.isfinite(v6_ci_low))
        dim4["v6_finished_walls"] = bool(np.isfinite(v6_finished) and v6_finished >= 1.0)
        dim4["beats_v6_baseline"] = bool(
            np.isfinite(v6_ci_low) and v6_ci_low > float(cfg.min_v6_paired_pt_advantage)
        )
    checks: Dict[str, Dict[str, bool]] = {
        "dim1_policy": dim1,
        "dim2_belief": dim2,
        "dim3_dual_critic": dim3,
        "dim4_selfplay": dim4,
    }

    all_passed = all(all(sub.values()) for sub in checks.values())
    return {
        "gate_passed": bool(all_passed),
        "checks": checks,
        "metrics": metrics,
    }
