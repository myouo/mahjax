"""Frozen-backbone Dual Critic online warmup trainer & 5-dimensional Pass Gate for Phase 1.

Architecture & guarantees (`docs/ach_arch_phase1.md` Sections 4 & 5):
1. Strict zero-bit backbone/policy/belief freeze:
   - Forward pass uses `SovereignNextNet(..., freeze_backbone=True)` (`stop_gradient` on
     `h_pub` and `tea_grad_scale=0.0` on `h_spatial`/`h_pub`).
   - Optimizer uses `optax.multi_transform` assigning ONLY `PHASE1_TRAINABLE_MODULES`
     (`priv_encoder`, `student_val_*`, `teacher_val_*`, `teacher_tenpai_out`, `LayerNorm_5..8`)
     to AdamW + grad-norm clip `0.5` and EVERY other leaf to `optax.set_to_zero()`.
   - Verifies `max_abs_diff == 0.0` across all frozen leaves and policy logits post-warmup.
2. TPU v5e-1 efficiency:
   - Single `@jax.jit` minibatch-scan update (`jax.lax.scan` over `update_epochs * num_minibatches`)
     eliminates Python-to-TPU dispatch overhead and keeps bf16 MXU saturated.
   - `freeze_backbone=True` eliminates backward activations for all 8 ResNet + 3 Transformer blocks.
3. Exact Colab-safe checkpoint/resume (`phase1_checkpoint.pkl`) and atomic `phase1_ready.pkl` export.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

import mahjax
from ach.config import TENHOU_PHOENIX_7D_POINTS, ModelConfig
from ach.features import encode_full_phase0_step, encode_public_obs
from ach.interfaces import Phase0Bundle
from ach.model import SovereignNextNet
from ach.phase1_config import Phase1Config, Phase1GateConfig, WarmupTrainConfig
from ach.phase1_duplicate_eval import (
    build_or_load_duplicate_wall_pool,
    evaluate_duplicate_128x4,
)
from ach.phase1_macro_phi import (
    encode_macro_features_from_shard_np,
    encode_macro_features_from_state,
    load_macro_phi,
    train_macro_phi_from_shards,
)
from ach.phase1_rollout import (
    benchmark_rollout_and_opponent_swap,
    build_phase1_selfplay_rollout_fn,
    compute_alpha_rb,
    compute_simplex_td_lambda_targets_4seat,
    evaluate_sparse_gae_probe,
    run_rollout_with_oom_fallback,
)
from mahjax.mahjong_4p.constants import NUM_PLAYERS
from mahjong_rl.features.obs_2d import clean_auto_reset_state
from mahjong_rl.models.precision import assert_fp32_params
from mahjong_rl.trainers.checkpoint import save_params

PHASE1_BUNDLE_FORMAT_VERSION = 1

# Exact top-level Flax submodule keys inside `params["params"]` allowed to update in Phase 1.
# LayerNorm_0..4 belong to fusion/policy/belief and stay strictly frozen;
# LayerNorm_5..8 belong exclusively to student_val_fc1/2 and teacher_val_fc1/2.
PHASE1_TRAINABLE_MODULES = frozenset(
    {
        "priv_encoder",
        "student_val_fc1",
        "student_val_fc2",
        "student_val_out",
        "teacher_val_fc1",
        "teacher_val_fc2",
        "teacher_val_out",
        "teacher_tenpai_out",
        "LayerNorm_5",
        "LayerNorm_6",
        "LayerNorm_7",
        "LayerNorm_8",
    }
)


def classify_phase1_param_labels(params: Any) -> Any:
    """Return a PyTree of `'critic'` / `'frozen'` labels matching `params`."""

    def _label(path, _leaf):
        keys = [getattr(k, "key", str(k)) for k in path]
        top_mod = keys[1] if len(keys) >= 2 and keys[0] == "params" else (keys[0] if keys else "")
        return "critic" if top_mod in PHASE1_TRAINABLE_MODULES else "frozen"

    return jax.tree_util.tree_map_with_path(_label, params)


def measure_frozen_param_drift(ref_params: Any, cur_params: Any) -> Dict[str, float]:
    """Verify strictly zero-bit drift on all frozen leaves and non-zero movement on critic leaves."""
    labels = classify_phase1_param_labels(ref_params)
    ref_leaves = jax.tree_util.tree_leaves(jax.device_get(ref_params))
    cur_leaves = jax.tree_util.tree_leaves(jax.device_get(cur_params))
    lbl_leaves = jax.tree_util.tree_leaves(labels)

    frozen_max = 0.0
    critic_max = 0.0
    frozen_count = 0
    critic_count = 0
    for r, c, lbl in zip(ref_leaves, cur_leaves, lbl_leaves):
        diff = float(np.max(np.abs(np.asarray(r, dtype=np.float32) - np.asarray(c, dtype=np.float32))))
        if lbl == "frozen":
            frozen_max = max(frozen_max, diff)
            frozen_count += int(np.asarray(r).size)
        else:
            critic_max = max(critic_max, diff)
            critic_count += int(np.asarray(r).size)
    return {
        "policy_max_drift": frozen_max,
        "critic_max_delta": critic_max,
        "frozen_param_count": float(frozen_count),
        "critic_param_count": float(critic_count),
    }


def build_phase1_optimizer(
    params: Any,
    cfg: WarmupTrainConfig,
) -> Tuple[optax.GradientTransformation, Callable[[jnp.ndarray], jnp.ndarray]]:
    """Build `optax.multi_transform` updating ONLY critic modules and freezing all others at 0."""
    steps_per_update = max(1, int(cfg.num_minibatches) * int(cfg.update_epochs))
    total_steps = max(2, int(cfg.num_updates) * steps_per_update)
    warmup_steps = min(max(1, int(cfg.warmup_updates) * steps_per_update), total_steps - 1)
    # In optax.warmup_cosine_decay_schedule, `decay_steps` is the TOTAL schedule length (must > warmup_steps).
    decay_steps = max(warmup_steps + 1, total_steps)

    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=float(cfg.learning_rate),
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=float(cfg.min_learning_rate),
    )

    def _wd_mask(p):
        def _keep(path, leaf):
            name = str(getattr(path[-1], "key", path[-1])).lower()
            if leaf.ndim < 2 or "bias" in name or "scale" in name:
                return False
            return True

        return jax.tree_util.tree_map_with_path(_keep, p)

    critic_tx = optax.chain(
        optax.clip_by_global_norm(float(cfg.grad_clip_norm)),
        optax.adamw(
            learning_rate=lr_sched,
            b1=float(cfg.adam_b1),
            b2=float(cfg.adam_b2),
            weight_decay=float(cfg.weight_decay),
            mask=_wd_mask,
        ),
    )
    tx = optax.multi_transform(
        {"critic": critic_tx, "frozen": optax.set_to_zero()},
        classify_phase1_param_labels(params),
    )
    return tx, lr_sched


def compute_phase1_critic_loss(
    out: Dict[str, jnp.ndarray],
    p_target: jnp.ndarray,            # [B, 4] Simplex TD(lambda) targets
    opp_tenpai: jnp.ndarray,          # [B, 3] binary auxiliary target for Teacher PrivObsEncoder
    cfg: WarmupTrainConfig,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Phase 1 Dual Critic loss in strictly fp32 (`docs/ach_arch_phase1.md` Section 4.3).

    L_P1 = CE(p_tea, p_targ) + 0.35 * CE(p_stu, p_targ) + 0.65 * CE(p_stu, sg(p_tea))
           + w_tenpai * BCE(teacher_tenpai, opp_tenpai)
    """
    targ = jax.lax.stop_gradient(p_target.astype(jnp.float32))
    tea_logits = out["teacher_rank_logits"].astype(jnp.float32)
    stu_logits = out["student_rank_logits"].astype(jnp.float32)

    tea_log_p = jax.nn.log_softmax(tea_logits, axis=-1)
    stu_log_p = jax.nn.log_softmax(stu_logits, axis=-1)
    tea_prob_sg = jax.lax.stop_gradient(jax.nn.softmax(tea_logits, axis=-1))

    teacher_ce = -jnp.mean(jnp.sum(targ * tea_log_p, axis=-1))
    student_target_ce = -jnp.mean(jnp.sum(targ * stu_log_p, axis=-1))
    student_distill_ce = -jnp.mean(jnp.sum(tea_prob_sg * stu_log_p, axis=-1))

    tenpai_loss = jnp.float32(0.0)
    if "teacher_tenpai_logits" in out and float(cfg.teacher_tenpai_aux_weight) > 0.0:
        tenpai_logits = out["teacher_tenpai_logits"].astype(jnp.float32)
        tenpai_loss = jnp.mean(
            optax.sigmoid_binary_cross_entropy(tenpai_logits, opp_tenpai.astype(jnp.float32))
        )

    total = (
        teacher_ce
        + jnp.float32(cfg.student_target_weight) * student_target_ce
        + jnp.float32(cfg.student_distill_weight) * student_distill_ce
        + jnp.float32(cfg.teacher_tenpai_aux_weight) * tenpai_loss
    )
    metrics = {
        "total_loss": total,
        "teacher_ce": teacher_ce,
        "student_target_ce": student_target_ce,
        "student_distill_ce": student_distill_ce,
        "teacher_tenpai_bce": tenpai_loss,
    }
    return total, metrics


def run_phase1_feature_parity_check(
    *,
    num_envs: int = 16,
    num_steps: int = 32,
    seed: int = 0,
    verbose: bool = True,
) -> Dict[str, float]:
    """Verify Gate 1 fp32 parity (`max_abs_err <= 1e-5`, 100% mask match) across online/offline encoders.

    Checks BOTH:
    1. `encode_full_phase0_step` vs `encode_public_obs` (spatial, event_tokens, event_mask, legal_mask).
    2. `encode_macro_features_from_state` (acting seat) vs `encode_macro_features_from_shard_np`
       (proving zero skew between offline Phase 0 shards and live MahJax `State` for MacroPhiNet).
    """
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")

    @jax.jit
    def _collect_parity_batch(rng_key):
        k_init, k_run = jax.random.split(rng_key)
        st0 = jax.vmap(env.init)(jax.random.split(k_init, int(num_envs)))

        def _body(carry, _):
            st, k = carry
            k, k_a, k_s = jax.random.split(k, 3)
            clean_st = jax.vmap(clean_auto_reset_state)(st)
            full_enc = jax.vmap(encode_full_phase0_step)(clean_st)
            pub_enc = jax.vmap(encode_public_obs)(clean_st)
            macro_all = jax.vmap(encode_macro_features_from_state)(clean_st)  # (E, 4, 12)
            cp = clean_st.current_player.astype(jnp.int32)
            macro_cp = macro_all[jnp.arange(int(num_envs), dtype=jnp.int32), cp, :]  # (E, 12)

            sp_diff = jnp.max(jnp.abs(full_enc["spatial_obs"] - pub_enc["spatial_obs"]))
            ev_eq = jnp.all(full_enc["event_tokens"] == pub_enc["event_tokens"])
            em_eq = jnp.all(full_enc["event_mask"] == pub_enc["event_mask"])
            lm_eq = jnp.all(full_enc["legal_mask"] == pub_enc["legal_mask"])

            act_ks = jax.random.split(k_a, int(num_envs))
            acts = jax.vmap(mahjax.rule_based_player)(clean_st, act_ks).astype(jnp.int32)
            nxt = jax.vmap(env.step)(st, acts, jax.random.split(k_s, int(num_envs)))
            return (nxt, k), (
                sp_diff,
                ev_eq,
                em_eq,
                lm_eq,
                full_enc["spatial_obs"][:, 0:1, :],  # tile 0 holds all global scalars
                full_enc["round_num"],
                macro_cp,
            )

        _, outs = jax.lax.scan(_body, (st0, k_run), None, length=int(num_steps))
        return outs

    sp_diffs, ev_eqs, em_eqs, lm_eqs, sp0_all, rn_all, macro_cp_all = jax.device_get(
        _collect_parity_batch(jax.random.PRNGKey(int(seed)))
    )
    sp_max_err = float(np.max(sp_diffs))
    ev_exact = bool(np.all(ev_eqs))
    em_exact = bool(np.all(em_eqs))
    lm_exact = bool(np.all(lm_eqs))

    # Compare offline-shard macro feature extraction vs online `State` extraction
    sp0_flat = np.asarray(sp0_all, dtype=np.float32).reshape(-1, 1, sp0_all.shape[-1])
    rn_flat = np.asarray(rn_all, dtype=np.int32).reshape(-1)
    macro_off = encode_macro_features_from_shard_np(sp0_flat, rn_flat)
    macro_on = np.asarray(macro_cp_all, dtype=np.float32).reshape(-1, macro_cp_all.shape[-1])
    macro_err = float(np.max(np.abs(macro_off - macro_on)))

    max_err = max(sp_max_err, macro_err)
    masks_exact = ev_exact and em_exact and lm_exact
    if verbose:
        print(
            f"[Phase1:Parity] steps={num_envs*num_steps} spatial_err={sp_max_err:.2e} "
            f"macro_err={macro_err:.2e} masks_exact={masks_exact}",
            flush=True,
        )
    return {
        "parity_steps_checked": float(num_envs * num_steps),
        "parity_spatial_err": sp_max_err,
        "parity_macro_err": macro_err,
        "parity_max_abs_err": max_err,
        "parity_masks_exact": float(1.0 if masks_exact else 0.0),
    }


def _propagate_online_final_ranks_4seat(
    current_player: np.ndarray,      # [T, E] int
    final_rank_all_oh: np.ndarray,   # [T, E, 4, 4] uint8
    done_hanchan: np.ndarray,        # [T, E] bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Propagate true terminal `final_rank` backwards to every decision in completed hanchans.

    Returns:
      - `actor_final_rank`: `[T, E]` int32 in `0..3` (valid where `completed_mask` is True).
      - `completed_mask`: `[T, E]` bool, True iff step `(t, e)` belongs to a hanchan that
        terminated within the validation rollout buffer.
    """
    t_len, e_len = current_player.shape
    final_rank_all = np.argmax(final_rank_all_oh, axis=-1).astype(np.int32)  # [T, E, 4]
    actor_rank = np.zeros((t_len, e_len), dtype=np.int32)
    completed = np.zeros((t_len, e_len), dtype=bool)
    cur_ranks = np.zeros((e_len, NUM_PLAYERS), dtype=np.int32)
    cur_valid = np.zeros((e_len,), dtype=bool)
    e_idx = np.arange(e_len)

    for t in range(t_len - 1, -1, -1):
        d_han = done_hanchan[t]
        if np.any(d_han):
            cur_ranks[d_han] = final_rank_all[t, d_han]
            cur_valid[d_han] = True
        cp = current_player[t]
        actor_rank[t] = cur_ranks[e_idx, cp]
        completed[t] = cur_valid
    return actor_rank, completed


def _r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.size < 2:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def evaluate_online_dual_critic_and_gae(
    model_cfg: ModelConfig,
    params: Any,
    ref_params: Any,
    val_rollout: Dict[str, Any],
    warmup_cfg: WarmupTrainConfig,
    rank_points: Sequence[float] = TENHOU_PHOENIX_7D_POINTS,
) -> Dict[str, float]:
    """Evaluate Dimension 4 (Dual Critic online accuracy & zero-bit drift) and Dimension 5 (GAE probe)."""
    tea_p_j = val_rollout["teacher_prob"]  # (T, E, 4)
    stu_p_j = val_rollout["student_prob"]  # (T, E, 4)
    tea_p = np.asarray(jax.device_get(tea_p_j), dtype=np.float64)
    stu_p = np.asarray(jax.device_get(stu_p_j), dtype=np.float64)
    cp = np.asarray(jax.device_get(val_rollout["current_player"]), dtype=np.int32)
    fr_all_oh = np.asarray(jax.device_get(val_rollout["final_rank_all_oh"]), dtype=np.uint8)
    done_han = np.asarray(jax.device_get(val_rollout["done_hanchan"]), dtype=bool)
    round_num = np.asarray(jax.device_get(val_rollout["round_num"]), dtype=np.int32)

    actor_rank, completed = _propagate_online_final_ranks_4seat(cp, fr_all_oh, done_han)
    n_completed = int(np.sum(completed))

    if n_completed > 0:
        r_true = actor_rank[completed]
        stu_c = np.clip(stu_p[completed], 1e-7, 1.0)
        tea_c = np.clip(tea_p[completed], 1e-7, 1.0)
        rn_c = round_num[completed]
        rows = np.arange(n_completed)

        stu_ce_vec = -np.log(stu_c[rows, r_true])
        tea_ce_vec = -np.log(tea_c[rows, r_true])
        val_stu_ce = float(np.mean(stu_ce_vec))
        val_tea_ce = float(np.mean(tea_ce_vec))
        s4_mask = rn_c >= 7
        val_stu_s4_ce = float(np.mean(stu_ce_vec[s4_mask])) if np.any(s4_mask) else val_stu_ce

        rank_vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        true_rank_f = r_true.astype(np.float64) + 1.0
        pred_rank_stu = stu_c @ rank_vals
        pred_rank_tea = tea_c @ rank_vals
        stu_r2 = _r2_score_np(true_rank_f, pred_rank_stu)
        tea_r2 = _r2_score_np(true_rank_f, pred_rank_tea)

        w_pt_7d = np.asarray(rank_points, dtype=np.float64)
        c_over_4 = float(np.mean(w_pt_7d))  # 0.0 for (90, 45, 0, -135)
        pred_v_pub = stu_c @ w_pt_7d
        true_v_pt = w_pt_7d[r_true]
        mean_bias = abs(float(np.mean(pred_v_pub)) - c_over_4)
        var_pred = float(np.var(pred_v_pub))
        if var_pred > 1e-8:
            cov_xy = float(np.mean((pred_v_pub - np.mean(pred_v_pub)) * (true_v_pt - np.mean(true_v_pt))))
            cal_slope = cov_xy / var_pred
        else:
            cal_slope = 0.0
    else:
        val_stu_ce = val_tea_ce = val_stu_s4_ce = float("nan")
        stu_r2 = tea_r2 = mean_bias = cal_slope = float("nan")

    # Zero-bit drift check on frozen parameters AND policy logits
    drift = measure_frozen_param_drift(ref_params, params)
    model = SovereignNextNet(cfg=model_cfg)
    sample_n = min(16, int(val_rollout["spatial_obs"].shape[1]))
    sp0 = val_rollout["spatial_obs"][0, :sample_n].astype(jnp.float32)
    ev0 = val_rollout["event_tokens"][0, :sample_n]
    em0 = val_rollout["event_mask"][0, :sample_n]
    logits_ref = jax.device_get(
        model.apply(ref_params, spatial_obs=sp0, event_tokens=ev0, event_mask=em0)["policy_logits"]
    )
    logits_cur = jax.device_get(
        model.apply(params, spatial_obs=sp0, event_tokens=ev0, event_mask=em0)["policy_logits"]
    )
    policy_logit_drift = float(
        np.max(np.abs(np.asarray(logits_ref, dtype=np.float32) - np.asarray(logits_cur, dtype=np.float32)))
    )

    # Dimension 5: Empty-run sparse-reward GAE probe (normalized w_pt = [1, 0.5, 0, -1.5], gamma=1.0)
    w_gae = jnp.asarray(warmup_cfg.gae_rank_points, dtype=jnp.float32)
    last_stu_v_all = jnp.sum(val_rollout["last_student_prob_all"].astype(jnp.float32) * w_gae[None, None, :], axis=-1)
    gae_metrics = evaluate_sparse_gae_probe(
        val_rollout,
        student_probs=stu_p_j,
        last_student_v_all=last_stu_v_all,
        warmup_cfg=warmup_cfg,
    )

    out = {
        "val_completed_steps": float(n_completed),
        "val_completed_hanchans": float(np.sum(done_han)),
        "val_teacher_rank_ce": val_tea_ce,
        "val_student_rank_ce": val_stu_ce,
        "val_student_south4_ce": val_stu_s4_ce,
        "val_teacher_advantage": float(val_stu_ce - val_tea_ce) if np.isfinite(val_stu_ce) else float("nan"),
        "val_teacher_rank_r2": tea_r2,
        "val_student_rank_r2": stu_r2,
        "val_student_mean_bias": mean_bias,
        "val_student_cal_slope": cal_slope,
        "policy_logit_max_drift": policy_logit_drift,
    }
    out.update(drift)
    out.update(gae_metrics)
    return out


def check_phase1_pass_gates(
    metrics: Dict[str, float],
    gate_cfg: Phase1GateConfig,
) -> Dict[str, Any]:
    """Evaluate all five quantitative Phase 1 pass gates (`docs/ach_arch_phase1.md` Section 5)."""
    checks: Dict[str, Dict[str, Any]] = {}

    def _add(name: str, passed: bool, value: float, target: str, dimension: str) -> None:
        checks[name] = {
            "dimension": dimension,
            "passed": bool(passed),
            "value": float(value) if value is not None else float("nan"),
            "target": target,
        }

    def _in_range(val: float, lo: float, hi: float) -> bool:
        return bool(np.isfinite(val) and (lo <= val <= hi))

    # D1: Infrastructure & Throughput
    p_err = metrics.get("parity_max_abs_err", float("nan"))
    p_mask = metrics.get("parity_masks_exact", 0.0)
    _add(
        "parity_max_abs_err",
        bool(np.isfinite(p_err) and p_err <= gate_cfg.max_parity_abs_err and p_mask == 1.0),
        p_err,
        f"<= {gate_cfg.max_parity_abs_err:.0e} & masks=100%",
        "D1",
    )
    sps = metrics.get("rollout_sps", float("nan"))
    if gate_cfg.enforce_tpu_speed_gates:
        _add("rollout_sps", bool(np.isfinite(sps) and sps >= gate_cfg.min_rollout_sps), sps, f">= {gate_cfg.min_rollout_sps:.0f}", "D1")
        swap_oh = metrics.get("swap_overhead_frac", float("nan"))
        _add(
            "swap_overhead_frac",
            bool(np.isfinite(swap_oh) and swap_oh <= gate_cfg.max_swap_overhead_frac),
            swap_oh,
            f"<= {gate_cfg.max_swap_overhead_frac:.2f}",
            "D1",
        )
    else:
        _add("rollout_sps", bool(np.isfinite(sps) and sps > 0.0), sps, "> 0 (non-TPU mode)", "D1")

    # D2: 128 x 4 Duplicate Eval Self-Check
    if "dup_pt_mean" in metrics:
        d_pt = metrics["dup_pt_mean"]
        d_rk = metrics["dup_avg_rank"]
        d_se = metrics["dup_se_dup"]
        d_el = metrics["dup_elapsed_sec"]
        _add(
            "dup_pt_bias",
            bool(np.isfinite(d_pt) and abs(d_pt) <= gate_cfg.max_dup_pt_abs_bias),
            d_pt,
            f"in [-{gate_cfg.max_dup_pt_abs_bias}, +{gate_cfg.max_dup_pt_abs_bias}]",
            "D2",
        )
        _add(
            "dup_avg_rank",
            _in_range(d_rk, *gate_cfg.dup_avg_rank_range),
            d_rk,
            f"in [{gate_cfg.dup_avg_rank_range[0]}, {gate_cfg.dup_avg_rank_range[1]}]",
            "D2",
        )
        _add(
            "dup_se_dup",
            _in_range(d_se, *gate_cfg.dup_se_range),
            d_se,
            f"in [{gate_cfg.dup_se_range[0]}, {gate_cfg.dup_se_range[1]}]",
            "D2",
        )
        if gate_cfg.enforce_tpu_speed_gates:
            _add(
                "dup_elapsed_sec",
                bool(np.isfinite(d_el) and d_el <= gate_cfg.max_dup_eval_sec),
                d_el,
                f"<= {gate_cfg.max_dup_eval_sec:.0f}s",
                "D2",
            )
    else:
        _add("dup_eval_executed", False, 0.0, "128x4 duplicate self-check required", "D2")

    # D3: Frozen Offline Macro Potential p_Phi(M)
    mp_ce = metrics.get("macro_phi_val_ce", float("nan"))
    mp_s4 = metrics.get("macro_phi_south4_ce", float("nan"))
    mp_ece = metrics.get("macro_phi_ece", float("nan"))
    mp_perm = metrics.get("macro_phi_perm_err", float("nan"))
    _add(
        "macro_phi_val_ce",
        _in_range(mp_ce, *gate_cfg.macro_phi_ce_range),
        mp_ce,
        f"in [{gate_cfg.macro_phi_ce_range[0]}, {gate_cfg.macro_phi_ce_range[1]}]",
        "D3",
    )
    _add(
        "macro_phi_south4_ce",
        bool(np.isfinite(mp_s4) and mp_s4 <= gate_cfg.max_macro_phi_south4_ce),
        mp_s4,
        f"<= {gate_cfg.max_macro_phi_south4_ce}",
        "D3",
    )
    _add(
        "macro_phi_ece",
        bool(np.isfinite(mp_ece) and mp_ece <= gate_cfg.max_macro_phi_ece),
        mp_ece,
        f"<= {gate_cfg.max_macro_phi_ece}",
        "D3",
    )
    _add(
        "macro_phi_perm_err",
        bool(np.isfinite(mp_perm) and mp_perm <= gate_cfg.max_macro_phi_perm_err),
        mp_perm,
        f"<= {gate_cfg.max_macro_phi_perm_err:.0e}",
        "D3",
    )

    # D4: Dual Critic Online Warmup Accuracy + Zero-Bit Policy Drift
    stu_ce = metrics.get("val_student_rank_ce", float("nan"))
    tea_adv = metrics.get("val_teacher_advantage", float("nan"))
    stu_bias = metrics.get("val_student_mean_bias", float("nan"))
    stu_slope = metrics.get("val_student_cal_slope", float("nan"))
    pol_drift = metrics.get("policy_max_drift", float("nan"))
    logit_drift = metrics.get("policy_logit_max_drift", float("nan"))
    _add(
        "val_student_rank_ce",
        bool(np.isfinite(stu_ce) and stu_ce <= gate_cfg.max_student_rank_ce),
        stu_ce,
        f"<= {gate_cfg.max_student_rank_ce}",
        "D4",
    )
    _add(
        "val_teacher_advantage",
        bool(np.isfinite(tea_adv) and tea_adv > 0.0),
        tea_adv,
        "> 0.0 (Teacher < Student CE)",
        "D4",
    )
    _add(
        "val_student_mean_bias",
        bool(np.isfinite(stu_bias) and stu_bias <= gate_cfg.max_student_mean_bias),
        stu_bias,
        f"<= {gate_cfg.max_student_mean_bias} pt",
        "D4",
    )
    _add(
        "val_student_cal_slope",
        _in_range(stu_slope, *gate_cfg.student_cal_slope_range),
        stu_slope,
        f"in [{gate_cfg.student_cal_slope_range[0]}, {gate_cfg.student_cal_slope_range[1]}]",
        "D4",
    )
    _add(
        "policy_max_drift",
        bool(np.isfinite(pol_drift) and pol_drift <= gate_cfg.max_policy_drift and logit_drift <= gate_cfg.max_policy_drift),
        max(pol_drift, logit_drift),
        "== 0.0 (zero-bit freeze)",
        "D4",
    )

    # D5: Empty-Run Sparse-Reward GAE Probe
    g_mean = metrics.get("gae_adv_mean", float("nan"))
    g_std = metrics.get("gae_adv_std", float("nan"))
    g_win = metrics.get("gae_win_corr", float("nan"))
    g_di = metrics.get("gae_deal_in_corr", float("nan"))
    _add(
        "gae_adv_mean",
        bool(np.isfinite(g_mean) and abs(g_mean) <= gate_cfg.max_gae_adv_abs_mean),
        g_mean,
        f"in [-{gate_cfg.max_gae_adv_abs_mean}, +{gate_cfg.max_gae_adv_abs_mean}]",
        "D5",
    )
    _add(
        "gae_adv_std",
        _in_range(g_std, *gate_cfg.gae_adv_std_range),
        g_std,
        f"in [{gate_cfg.gae_adv_std_range[0]}, {gate_cfg.gae_adv_std_range[1]}]",
        "D5",
    )
    _add("gae_win_corr", bool(np.isfinite(g_win) and g_win > 0.0), g_win, "> 0.0", "D5")
    _add("gae_deal_in_corr", bool(np.isfinite(g_di) and g_di < 0.0), g_di, "< 0.0", "D5")

    all_passed = all(c["passed"] for c in checks.values())
    return {
        "gate_passed": all_passed,
        "checks": checks,
        "failed_checks": [k for k, v in checks.items() if not v["passed"]],
    }


@dataclass
class Phase1TrainResult:
    """Outputs of a complete Phase 1 infrastructure & warmup run."""

    ready_bundle_path: Path
    manifest_path: Path
    params: Any
    macro_phi_params: Any
    metrics: Dict[str, float]
    gate_report: Dict[str, Any]
    history: List[Dict[str, float]]


def _save_pickle_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path


def _save_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_phase1_ready_bundle(path: Path | str) -> Dict[str, Any]:
    """Load `phase1_ready.pkl` for Phase 2 RL handoff or inspection."""
    with open(path, "rb") as f:
        return pickle.load(f)


def train_phase1(
    phase0_bundle: Phase0Bundle,
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    out_dir: Path | str,
    cfg: Phase1Config = Phase1Config(),
    *,
    run_dup_eval: bool = True,
    resume: bool = True,
    verbose: bool = True,
) -> Phase1TrainResult:
    """Execute the full Sovereign-Next Phase 1 pipeline end-to-end.

    Stages:
      1. Gate 1A: Offline-Online fp32 Feature & MacroPhi Parity check.
      2. Gate 3:  Train (or reload cached) frozen 12-dim `MacroPhiNet` on Phase 0 shards.
      3. Gate 1B: Compile pure-JAX rollout (with TPU OOM halving) & benchmark SPS + PyTree swap.
      4. Gate 2:  Build/load persisted 128 x 24 fixed-wall pool & run 128 x 4 `4x BC` self-check.
      5. Warmup:  Run frozen-backbone Dual Critic online distillation (`num_updates` with resume).
      6. Gate 4&5: Evaluate held-out online `4x BC` rollout for Dual Critic accuracy, zero-bit
                   policy drift, and empty-run sparse-reward GAE probe.
      7. Export:  Write `phase1_ready.pkl`, `ema_params.msgpack`, and `phase1_manifest.json`.
    """
    bundle_dir = Path(out_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    macro_phi_path = bundle_dir / "macro_phi.pkl"
    wall_pool_path = bundle_dir / f"duplicate_wall_pool_{cfg.dup_eval.num_walls}x{cfg.dup_eval.max_kyokus_per_wall}.npz"
    ckpt_path = bundle_dir / "phase1_checkpoint.pkl"
    history_path = bundle_dir / "phase1_history.json"
    ready_path = bundle_dir / "phase1_ready.pkl"
    manifest_path = bundle_dir / "phase1_manifest.json"

    model_cfg: ModelConfig = phase0_bundle.config.model
    ref_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), phase0_bundle.ema_params)
    assert_fp32_params(ref_params, label="phase0_ref_params")

    all_metrics: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Stage 1: Gate 1A — Offline-Online Feature & MacroPhi Parity
    # ------------------------------------------------------------------
    parity_metrics = run_phase1_feature_parity_check(
        num_envs=min(16, max(4, cfg.rollout.num_envs)),
        num_steps=min(32, max(8, cfg.rollout.rollout_steps)),
        seed=cfg.rollout.seed,
        verbose=verbose,
    )
    all_metrics.update(parity_metrics)

    # ------------------------------------------------------------------
    # Stage 2: Gate 3 — Frozen Offline Macro Potential p_Phi(M)
    # ------------------------------------------------------------------
    if resume and macro_phi_path.is_file():
        macro_phi_params, loaded_mp_cfg, macro_metrics = load_macro_phi(macro_phi_path)
        if verbose:
            print(
                f"[Phase1:MacroPhi] loaded cached {macro_phi_path} "
                f"(val_ce={macro_metrics.get('macro_phi_val_ce', float('nan')):.4f})",
                flush=True,
            )
    else:
        macro_phi_params_host, macro_metrics = train_macro_phi_from_shards(
            train_shards=train_shards,
            val_shards=val_shards,
            cfg=cfg.macro_phi,
            out_path=macro_phi_path,
            verbose=verbose,
        )
        macro_phi_params = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=jnp.float32), macro_phi_params_host
        )
        loaded_mp_cfg = cfg.macro_phi
    all_metrics.update(macro_metrics)

    # ------------------------------------------------------------------
    # Stage 3: Gate 1B — Pure-JAX Rollout Compile, SPS & PyTree Swap
    # ------------------------------------------------------------------
    actual_num_envs, env_state, rollout_rng, rollout_fn = run_rollout_with_oom_fallback(
        model_cfg=model_cfg,
        rollout_cfg=cfg.rollout,
        macro_phi_cfg=loaded_mp_cfg,
        model_params=ref_params,
        macro_phi_params=macro_phi_params,
        seed=cfg.rollout.seed,
        verbose=verbose,
    )
    bench_metrics = benchmark_rollout_and_opponent_swap(
        model_cfg=model_cfg,
        rollout_cfg=cfg.rollout,
        macro_phi_cfg=loaded_mp_cfg,
        model_params=ref_params,
        macro_phi_params=macro_phi_params,
        num_envs=actual_num_envs,
        env_state=env_state,
        rng_key=rollout_rng,
        selfplay_rollout_fn=rollout_fn,
        n_timed_iters=3 if cfg.gate.enforce_tpu_speed_gates else 1,
        verbose=verbose,
    )
    all_metrics.update(bench_metrics)

    # ------------------------------------------------------------------
    # Stage 4: Gate 2 — Persisted Wall Pool & 128 x 4 Duplicate Self-Check
    # ------------------------------------------------------------------
    wall_pool = build_or_load_duplicate_wall_pool(
        wall_pool_path,
        num_walls=cfg.dup_eval.num_walls,
        max_kyokus_per_wall=cfg.dup_eval.max_kyokus_per_wall,
        seed=cfg.dup_eval.wall_pool_seed,
    )
    if run_dup_eval:
        dup_metrics = evaluate_duplicate_128x4(
            model_cfg=model_cfg,
            cand_params=ref_params,
            base_params=ref_params,
            dup_cfg=cfg.dup_eval,
            wall_pool=wall_pool,
            single_policy=True,
            verbose=verbose,
        )
        all_metrics.update(dup_metrics)

    # ------------------------------------------------------------------
    # Stage 5: Frozen-Backbone Dual Critic Warmup
    # ------------------------------------------------------------------
    w_cfg = cfg.warmup
    model = SovereignNextNet(cfg=model_cfg)
    tx, lr_sched = build_phase1_optimizer(ref_params, w_cfg)

    params = ref_params
    opt_state = tx.init(params)
    start_update = 0
    history: List[Dict[str, float]] = []

    if resume and ckpt_path.is_file():
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), ck["params"])
        opt_state = jax.tree_util.tree_map(lambda x: jnp.asarray(x), ck["opt_state"])
        start_update = int(ck.get("update", 0))
        history = list(ck.get("history", []))
        if verbose:
            print(
                f"[Phase1:Warmup] resumed from {ckpt_path} at update={start_update}/{w_cfg.num_updates}",
                flush=True,
            )

    num_chunks = max(1, int(cfg.rollout.chunks_per_update))
    t_steps = int(cfg.rollout.rollout_steps)
    total_samples = num_chunks * t_steps * actual_num_envs
    num_mb = max(1, min(int(w_cfg.num_minibatches), total_samples))
    while total_samples % num_mb != 0 and num_mb > 1:
        num_mb -= 1
    mb_size = total_samples // num_mb
    upd_epochs = max(1, int(w_cfg.update_epochs))

    @jax.jit
    def _compute_targets(traj: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        alpha_rb = compute_alpha_rb(
            traj["round_num"],
            alpha_east=w_cfg.alpha_rb_east,
            alpha_south13=w_cfg.alpha_rb_south13,
            alpha_south4=w_cfg.alpha_rb_south4,
        )
        return compute_simplex_td_lambda_targets_4seat(
            teacher_prob=traj["teacher_prob"],
            current_player=traj["current_player"],
            final_rank_all_oh=traj["final_rank_all_oh"],
            macro_phi_all=traj["macro_phi_all"],
            done_hanchan=traj["done_hanchan"],
            done_kyoku=traj["done_kyoku"],
            alpha_rb=alpha_rb,
            last_prob_all=traj["last_teacher_prob_all"],
            lambda_v=w_cfg.lambda_v,
        )

    @jax.jit
    def _warmup_update_epochs(
        cur_params: Any,
        cur_opt: Any,
        dataset: Dict[str, jnp.ndarray],
        perm_key: jax.Array,
    ) -> Tuple[Any, Any, Dict[str, jnp.ndarray]]:
        def _one_epoch(carry, ep_key):
            p, o = carry
            perm = jax.random.permutation(ep_key, total_samples)
            mb_idx = perm.reshape((num_mb, mb_size))

            def _one_mb(mb_carry, idx):
                mp, mo = mb_carry
                sp = dataset["spatial_obs"][idx].astype(jnp.float32)
                ev = dataset["event_tokens"][idx]
                em = dataset["event_mask"][idx]
                oh = dataset["priv_opp_hands"][idx].astype(jnp.float32)
                or_ = dataset["priv_opp_red"][idx].astype(jnp.float32)
                lw = dataset["priv_live_wall"][idx].astype(jnp.float32)
                tp = dataset["opp_tenpai"][idx]
                pt = dataset["p_target"][idx]

                def _loss_fn(p_in):
                    out = model.apply(
                        p_in,
                        spatial_obs=sp,
                        event_tokens=ev,
                        event_mask=em,
                        priv_opp_hands=oh,
                        priv_opp_red=or_,
                        priv_live_wall=lw,
                        freeze_backbone=True,
                    )
                    return compute_phase1_critic_loss(out, pt, tp, w_cfg)

                (loss_val, m), grads = jax.value_and_grad(_loss_fn, has_aux=True)(mp)
                g_norm = optax.global_norm(grads)
                updates, new_o = tx.update(grads, mo, mp)
                new_p = optax.apply_updates(mp, updates)
                m = dict(m)
                m["grad_norm"] = g_norm
                return (new_p, new_o), m

            (p, o), mb_m = jax.lax.scan(_one_mb, (p, o), mb_idx)
            ep_m = jax.tree_util.tree_map(jnp.mean, mb_m)
            return (p, o), ep_m

        ep_keys = jax.random.split(perm_key, upd_epochs)
        (new_p, new_o), ep_ms = jax.lax.scan(_one_epoch, (cur_params, cur_opt), ep_keys)
        return new_p, new_o, jax.tree_util.tree_map(jnp.mean, ep_ms)

    train_rng = jax.random.PRNGKey(int(w_cfg.seed) + 10_000 + start_update)
    for upd in range(start_update + 1, int(w_cfg.num_updates) + 1):
        t_u0 = time.perf_counter()
        chunk_batches = []
        hanchans_done = 0
        for _ in range(num_chunks):
            env_state, rollout_rng, traj = rollout_fn(env_state, rollout_rng, params, macro_phi_params)
            p_targ = _compute_targets(traj)  # (T, E, 4)
            hanchans_done += int(jax.device_get(jnp.sum(traj["done_hanchan"])))
            chunk_batches.append(
                {
                    "spatial_obs": traj["spatial_obs"].reshape((-1,) + traj["spatial_obs"].shape[2:]),
                    "event_tokens": traj["event_tokens"].reshape((-1,) + traj["event_tokens"].shape[2:]),
                    "event_mask": traj["event_mask"].reshape((-1,) + traj["event_mask"].shape[2:]),
                    "priv_opp_hands": traj["priv_opp_hands"].reshape((-1,) + traj["priv_opp_hands"].shape[2:]),
                    "priv_opp_red": traj["priv_opp_red"].reshape((-1,) + traj["priv_opp_red"].shape[2:]),
                    "priv_live_wall": traj["priv_live_wall"].reshape((-1,) + traj["priv_live_wall"].shape[2:]),
                    "opp_tenpai": traj["opp_tenpai"].reshape((-1,) + traj["opp_tenpai"].shape[2:]),
                    "p_target": p_targ.reshape((-1, NUM_PLAYERS)),
                }
            )

        dataset = (
            chunk_batches[0]
            if len(chunk_batches) == 1
            else {k: jnp.concatenate([cb[k] for cb in chunk_batches], axis=0) for k in chunk_batches[0]}
        )
        train_rng, perm_k = jax.random.split(train_rng)
        params, opt_state, step_m = _warmup_update_epochs(params, opt_state, dataset, perm_k)
        step_m_host = {k: float(v) for k, v in jax.device_get(step_m).items()}
        dt = max(time.perf_counter() - t_u0, 1e-6)
        opt_step_idx = upd * num_mb * upd_epochs
        cur_lr = float(jax.device_get(lr_sched(jnp.asarray(opt_step_idx, dtype=jnp.int32))))

        rec = {
            "update": float(upd),
            "total_loss": step_m_host["total_loss"],
            "teacher_ce": step_m_host["teacher_ce"],
            "student_target_ce": step_m_host["student_target_ce"],
            "student_distill_ce": step_m_host["student_distill_ce"],
            "teacher_tenpai_bce": step_m_host["teacher_tenpai_bce"],
            "grad_norm": step_m_host["grad_norm"],
            "lr": cur_lr,
            "hanchans_completed": float(hanchans_done),
            "update_sec": float(dt),
            "effective_sps": float(total_samples / dt),
        }
        history.append(rec)

        if verbose and (upd == 1 or upd % max(1, int(w_cfg.log_every)) == 0 or upd == int(w_cfg.num_updates)):
            print(
                f"[Phase1:Warmup {upd:03d}/{w_cfg.num_updates}] "
                f"loss={rec['total_loss']:.4f} tea_ce={rec['teacher_ce']:.4f} "
                f"stu_targ={rec['student_target_ce']:.4f} stu_dist={rec['student_distill_ce']:.4f} "
                f"gnorm={rec['grad_norm']:.3f} lr={cur_lr:.2e} "
                f"hanchans={hanchans_done} sps={rec['effective_sps']:,.0f}",
                flush=True,
            )

        if upd % max(1, int(w_cfg.checkpoint_every)) == 0 or upd == int(w_cfg.num_updates):
            _save_pickle_atomic(
                ckpt_path,
                {
                    "update": upd,
                    "params": jax.device_get(params),
                    "opt_state": jax.device_get(opt_state),
                    "history": history,
                },
            )
            _save_json_atomic(history_path, history)

    assert_fp32_params(params, label="phase1_warmed_params")

    # ------------------------------------------------------------------
    # Stage 6: Gate 4 & 5 — Held-Out Online 4x BC Validation + GAE Probe
    # ------------------------------------------------------------------
    val_t = int(w_cfg.val_rollout_steps)
    val_rollout_fn = (
        rollout_fn
        if val_t == t_steps
        else build_phase1_selfplay_rollout_fn(
            model_cfg,
            cfg.rollout,
            loaded_mp_cfg,
            num_envs=actual_num_envs,
            rollout_steps=val_t,
            return_training_obs=True,
        )
    )
    _, _, val_traj = val_rollout_fn(env_state, rollout_rng, params, macro_phi_params)
    online_metrics = evaluate_online_dual_critic_and_gae(
        model_cfg=model_cfg,
        params=params,
        ref_params=ref_params,
        val_rollout=val_traj,
        warmup_cfg=w_cfg,
        rank_points=cfg.dup_eval.rank_points,
    )
    all_metrics.update(online_metrics)
    if verbose:
        print(
            f"[Phase1:OnlineVal] completed_hanchans={int(online_metrics['val_completed_hanchans'])} "
            f"tea_ce={online_metrics['val_teacher_rank_ce']:.4f} "
            f"stu_ce={online_metrics['val_student_rank_ce']:.4f} "
            f"stu_r2={online_metrics['val_student_rank_r2']:.4f} "
            f"bias={online_metrics['val_student_mean_bias']:.2f}pt "
            f"slope={online_metrics['val_student_cal_slope']:.3f} "
            f"pol_drift={online_metrics['policy_max_drift']:.1e}",
            flush=True,
        )
        print(
            f"[Phase1:GAEProbe] mean={online_metrics['gae_adv_mean']:+.4f} "
            f"std={online_metrics['gae_adv_std']:.4f} "
            f"win_corr={online_metrics['gae_win_corr']:+.4f} "
            f"deal_in_corr={online_metrics['gae_deal_in_corr']:+.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 7: 5D Pass-Gate Evaluation & `phase1_ready.pkl` Export
    # ------------------------------------------------------------------
    gate_report = check_phase1_pass_gates(all_metrics, cfg.gate)
    params_host = jax.device_get(params)
    macro_phi_host = jax.device_get(macro_phi_params)

    # Also write msgpack compatible with Phase 0 / Phase 2 loaders
    save_params(params_host, bundle_dir / "ema_params.msgpack")

    ready_payload = {
        "format_version": PHASE1_BUNDLE_FORMAT_VERSION,
        "params": params_host,
        "phase0_optimal_temperature": float(phase0_bundle.optimal_temperature),
        "phase0_best_step": int(phase0_bundle.best_step),
        "phase0_config": asdict(phase0_bundle.config),
        "phase1_config": asdict(cfg),
        "macro_phi_params": macro_phi_host,
        "macro_phi_config": asdict(loaded_mp_cfg),
        "wall_pool_path": str(wall_pool_path),
        "gate_passed": bool(gate_report["gate_passed"]),
        "gate_report": gate_report,
        "metrics": all_metrics,
    }
    _save_pickle_atomic(ready_path, ready_payload)

    manifest = {
        "format_version": PHASE1_BUNDLE_FORMAT_VERSION,
        "gate_passed": bool(gate_report["gate_passed"]),
        "phase0_optimal_temperature": float(phase0_bundle.optimal_temperature),
        "phase0_best_step": int(phase0_bundle.best_step),
        "num_updates_completed": int(len(history)),
        "actual_num_envs": int(actual_num_envs),
        "wall_pool_path": str(wall_pool_path),
        "phase1_config": asdict(cfg),
        "metrics": all_metrics,
        "gate_report": gate_report,
    }
    _save_json_atomic(manifest_path, manifest)

    return Phase1TrainResult(
        ready_bundle_path=ready_path,
        manifest_path=manifest_path,
        params=params_host,
        macro_phi_params=macro_phi_host,
        metrics=all_metrics,
        gate_report=gate_report,
        history=history,
    )
