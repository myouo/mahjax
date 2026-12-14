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

import hashlib
import json
import os
import pickle
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

import mahjax
from ach.config import TENHOU_PHOENIX_7D_POINTS, ModelConfig
from ach.evaluation import _is_compile_oom
from ach.features import encode_full_phase0_step, encode_public_obs
from ach.interfaces import Phase0Bundle
from ach.model import SovereignNextNet
from ach.phase1_config import Phase1Config, Phase1GateConfig, WarmupTrainConfig
from ach.phase1_data import prepare_phase1_source_inputs
from ach.phase1_duplicate_eval import (
    build_duplicate_eval_chunk_fn,
    build_or_load_duplicate_wall_pool,
    evaluate_duplicate_128x4,
)
from ach.phase1_macro_phi import (
    compute_multiclass_ece,
    encode_macro_features_from_shard_np,
    encode_macro_features_from_state,
    load_macro_phi,
    predict_macro_phi_probs,
    train_macro_phi_from_shards,
)
from ach.phase1_rollout import (
    build_phase1_selfplay_rollout_fn,
    compute_alpha_rb,
    compute_simplex_td_lambda_targets_4seat,
    evaluate_sparse_gae_probe,
    tune_phase1_rollout,
)
from ach.phase1_targets import (
    CRITIC_CACHE_KEYS,
    CriticReservoir,
    complete_rank_labels,
    complete_value_targets,
    cross_game_macro_probe,
)
from mahjax.mahjong_4p.constants import NUM_PLAYERS
from mahjong_rl.features.obs_2d import clean_auto_reset_state
from mahjong_rl.models.precision import assert_fp32_params
from mahjong_rl.trainers.checkpoint import save_params

PHASE1_BUNDLE_FORMAT_VERSION = 2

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


def update_critic_ema_params(ema_params: Any, params: Any, param_labels: Any, decay: float) -> Any:
    """Polyak EMA strictly over trainable critic leaves; frozen leaves stay bit-identical."""
    d = float(decay)
    if d <= 0.0:
        return params
    d_f32 = jnp.float32(d)
    one_minus_d = jnp.float32(1.0 - d)

    def _blend(ema_leaf, cur_leaf, lbl):
        if lbl != "critic":
            return ema_leaf
        return (d_f32 * ema_leaf + one_minus_d * cur_leaf).astype(jnp.float32)

    return jax.tree_util.tree_map(_blend, ema_params, params, param_labels)


def measure_frozen_param_drift(ref_params: Any, cur_params: Any) -> Dict[str, float]:
    """Verify strictly zero-bit drift on all frozen leaves and non-zero movement on critic leaves."""
    if jax.tree_util.tree_structure(ref_params) != jax.tree_util.tree_structure(cur_params):
        raise ValueError("Frozen parameter tree structure changed")
    labels = classify_phase1_param_labels(ref_params)
    ref_leaves = jax.tree_util.tree_leaves(jax.device_get(ref_params))
    cur_leaves = jax.tree_util.tree_leaves(jax.device_get(cur_params))
    lbl_leaves = jax.tree_util.tree_leaves(labels)

    frozen_max = 0.0
    critic_max = 0.0
    frozen_count = 0
    critic_count = 0
    for r, c, lbl in zip(ref_leaves, cur_leaves, lbl_leaves):
        r, c = np.asarray(r), np.asarray(c)
        if r.shape != c.shape or r.dtype != c.dtype:
            raise ValueError("Frozen parameter shape or dtype changed")
        finite = np.all(np.isfinite(r)) and np.all(np.isfinite(c))
        diff = float(np.max(np.abs(r - c))) if finite else float("inf")
        if lbl == "frozen":
            if r.tobytes() != c.tobytes():
                diff = max(diff, float(np.finfo(np.float32).tiny))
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
    p_target: jnp.ndarray,  # [B, 4] complete-hanchan rank targets
    opp_tenpai: jnp.ndarray,  # [B, 3] binary auxiliary target for Teacher PrivObsEncoder
    cfg: WarmupTrainConfig,
    sample_weight: jnp.ndarray | None = None,
    weight_denom: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Phase 1 Dual Critic loss in strictly fp32 (`docs/ach_arch_phase1.md` Section 4.3).

    L_P1 = CE(p_tea, p_targ) + 0.75 * CE(p_stu, p_targ) + 0.25 * CE(p_stu, sg(p_tea))
           + w_tenpai * BCE(teacher_tenpai, opp_tenpai)
    """
    targ = jax.lax.stop_gradient(p_target.astype(jnp.float32))
    tea_logits = out["teacher_rank_logits"].astype(jnp.float32)
    stu_logits = out["student_rank_logits"].astype(jnp.float32)

    tea_log_p = jax.nn.log_softmax(tea_logits, axis=-1)
    stu_log_p = jax.nn.log_softmax(stu_logits, axis=-1)
    tea_prob_sg = jax.lax.stop_gradient(jax.nn.softmax(tea_logits, axis=-1))

    weights = jnp.ones(targ.shape[0], jnp.float32) if sample_weight is None else sample_weight.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(weights), 1.0) if weight_denom is None else weight_denom.astype(jnp.float32)

    def mean(x):
        return jnp.sum(x * weights) / denom

    teacher_ce = -mean(jnp.sum(targ * tea_log_p, axis=-1))
    student_target_ce = -mean(jnp.sum(targ * stu_log_p, axis=-1))
    student_distill_ce = -mean(jnp.sum(tea_prob_sg * stu_log_p, axis=-1))

    tenpai_loss = jnp.float32(0.0)
    if "teacher_tenpai_logits" in out and float(cfg.teacher_tenpai_aux_weight) > 0.0:
        tenpai_logits = out["teacher_tenpai_logits"].astype(jnp.float32)
        tenpai_loss = mean(
            jnp.mean(optax.sigmoid_binary_cross_entropy(tenpai_logits, opp_tenpai.astype(jnp.float32)), axis=-1)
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
            f"[Phase1:Parity] steps={num_envs * num_steps} spatial_err={sp_max_err:.2e} "
            f"macro_err={macro_err:.2e} masks_exact={masks_exact}",
            flush=True,
        )
    return {
        "parity_real_replay": 0.0,
        "parity_games_checked": 0.0,
        "parity_private_exact": 0.0,
        "parity_steps_checked": float(num_envs * num_steps),
        "parity_spatial_err": sp_max_err,
        "parity_macro_err": macro_err,
        "parity_max_abs_err": max_err,
        "parity_masks_exact": float(1.0 if masks_exact else 0.0),
    }


def _propagate_online_final_ranks_4seat(
    current_player: np.ndarray,  # [T, E] int
    final_rank_all_oh: np.ndarray,  # [T, E, 4, 4] uint8
    done_hanchan: np.ndarray,  # [T, E] bool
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


@lru_cache(maxsize=4)
def _get_env_init_fn(auto_skip_forced: bool) -> Callable[[jax.Array], Any]:
    env = mahjax.make(
        "red_4p",
        round_mode="half",
        observe_type="dict",
        round_end="auto",
        auto_skip_forced=bool(auto_skip_forced),
    )
    return jax.jit(jax.vmap(env.init))


@jax.jit
def _encode_initial_public_obs(states: Any) -> Dict[str, jnp.ndarray]:
    pub = jax.vmap(encode_public_obs)(states)
    return {
        "spatial_obs": pub["spatial_obs"].astype(jnp.float16).astype(jnp.float32),
        "event_tokens": pub["event_tokens"],
        "event_mask": pub["event_mask"],
    }


@lru_cache(maxsize=4)
def _get_policy_logits_fn(model_cfg: ModelConfig) -> Callable[[Any, jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    model = SovereignNextNet(cfg=model_cfg)

    @jax.jit
    def _policy_logits(p, sp, ev, em):
        return model.apply(
            p,
            spatial_obs=sp,
            event_tokens=ev,
            event_mask=em,
            policy_and_backbone_only=True,
        )["policy_logits"]

    return _policy_logits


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
    valid = np.array(
        jax.device_get(val_rollout.get("valid_step", jnp.ones_like(val_rollout["done_hanchan"]))), bool, copy=True
    )
    valid &= np.asarray(jax.device_get(val_rollout.get("nontrivial", jnp.ones_like(val_rollout["done_hanchan"]))), bool)
    completed &= valid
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
        s4_mask = rn_c == 7
        val_stu_s4_ce = float(np.mean(stu_ce_vec[s4_mask])) if np.any(s4_mask) else float("nan")

        rank_vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        true_rank_f = r_true.astype(np.float64) + 1.0
        pred_rank_stu = stu_c @ rank_vals
        pred_rank_tea = tea_c @ rank_vals
        stu_r2 = _r2_score_np(true_rank_f, pred_rank_stu)
        tea_r2 = _r2_score_np(true_rank_f, pred_rank_tea)

        w_pt_7d = np.asarray(rank_points, dtype=np.float64)
        pred_v_pub = stu_c @ w_pt_7d
        true_v_pt = w_pt_7d[r_true]
        # Decision sampling weights seats differently; calibrate against the
        # empirical return on the SAME decisions, rather than assuming C/4.
        mean_bias = abs(float(np.mean(pred_v_pub - true_v_pt)))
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
    policy_logits_fn = _get_policy_logits_fn(model_cfg)
    sample_n = min(16, int(val_rollout["spatial_obs"].shape[1]))
    sp0 = jnp.asarray(val_rollout["spatial_obs"][0, :sample_n], dtype=jnp.float32)
    ev0 = jnp.asarray(val_rollout["event_tokens"][0, :sample_n])
    em0 = jnp.asarray(val_rollout["event_mask"][0, :sample_n])
    logits_ref = jax.device_get(policy_logits_fn(ref_params, sp0, ev0, em0))
    logits_cur = jax.device_get(policy_logits_fn(params, sp0, ev0, em0))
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
        "val_student_ece": compute_multiclass_ece(stu_p[completed], actor_rank[completed])
        if n_completed
        else float("nan"),
        "val_south4_steps": float(np.sum(completed & (round_num == 7))),
        "val_truncated_games": float(np.sum(np.asarray(val_rollout.get("truncated", 0)))),
        "val_timed_out_games": float(val_rollout.get("timed_out_games", 0)),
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

    def add(name, dimension, predicate, target):
        value = float(metrics.get(name, float("nan")))
        checks[name] = {
            "dimension": dimension,
            "passed": bool(np.isfinite(value) and predicate(value)),
            "value": value,
            "target": target,
        }

    def upper(name, dim, limit):
        add(name, dim, lambda x: x <= limit, f"<= {limit}")

    def lower(name, dim, limit):
        add(name, dim, lambda x: x >= limit, f">= {limit}")

    def interval(name, dim, bounds):
        add(name, dim, lambda x: bounds[0] <= x <= bounds[1], str(bounds))

    lower("production_run", "D1", 1)
    lower("phase0_gate_passed", "D1", 1)
    lower("parity_real_replay", "D1", 1)
    lower("parity_games_checked", "D1", gate_cfg.min_parity_games)
    lower("parity_steps_checked", "D1", 1)
    lower("parity_masks_exact", "D1", 1)
    lower("parity_private_exact", "D1", 1)
    upper("parity_max_abs_err", "D1", gate_cfg.max_parity_abs_err)
    upper("swap_recompiles", "D1", 0)
    lower("rollout_sps", "D1", gate_cfg.min_rollout_sps if gate_cfg.enforce_tpu_speed_gates else 0.001)
    if gate_cfg.enforce_tpu_speed_gates:
        upper("swap_overhead_frac", "D1", gate_cfg.max_swap_overhead_frac)
        lower("rollout_num_envs", "D1", 64)
    lower("dup_valid", "D2", 1)
    lower("dup_num_walls", "D2", gate_cfg.min_dup_walls)
    lower("dup_finished_games", "D2", gate_cfg.min_dup_walls * 4)
    for name in ("dup_timed_out_games", "dup_truncated_games", "dup_wall_mismatches"):
        upper(name, "D2", 0)
    # Coupled identical-policy paths must be literally identical: each wall's
    # four ranks are a permutation and its four placement rewards sum to C.
    upper("dup_coupled_pt_abs", "D2", 1e-5)
    upper("dup_coupled_rank_err", "D2", 1e-5)
    interval("dup_se_dup", "D2", gate_cfg.dup_se_range)
    upper("dup_null_z", "D2", 3.0)
    if gate_cfg.enforce_tpu_speed_gates:
        upper("dup_elapsed_sec", "D2", gate_cfg.max_dup_eval_sec)
    lower("macro_phi_source_backed", "D3", 1)
    upper("macro_phi_val_ce", "D3", gate_cfg.macro_phi_ce_range[1])
    upper("macro_phi_south4_ce", "D3", gate_cfg.max_macro_phi_south4_ce)
    lower("macro_phi_south4_samples", "D3", 100)
    upper("macro_phi_ece", "D3", gate_cfg.max_macro_phi_ece)
    upper("macro_phi_perm_err", "D3", gate_cfg.max_macro_phi_perm_err)
    upper("macro_online_residual", "D3", gate_cfg.max_macro_online_residual)
    # Mixture targets contain their realized label: their in-sample Brier is
    # diagnostic only. Score the macro prediction on independent hanchans.
    upper("macro_cross_game_brier_regression", "D3", gate_cfg.max_rb_brier_regression)
    lower("macro_cross_game_pairs", "D3", 32)
    lower("val_completed_hanchans", "D4", gate_cfg.min_val_hanchans)
    for name in ("val_timed_out_games", "val_truncated_games"):
        upper(name, "D4", 0)
    lower("val_south4_steps", "D4", gate_cfg.min_val_south4_steps)
    upper("val_teacher_rank_ce", "D4", gate_cfg.max_teacher_rank_ce)
    upper("val_student_rank_ce", "D4", gate_cfg.max_student_rank_ce)
    upper("val_student_south4_ce", "D4", gate_cfg.max_student_south4_ce)
    lower("val_teacher_rank_r2", "D4", gate_cfg.min_teacher_rank_r2)
    lower("val_student_rank_r2", "D4", gate_cfg.min_student_rank_r2)
    lower("val_teacher_advantage", "D4", 0)
    upper("val_student_mean_bias", "D4", gate_cfg.max_student_mean_bias)
    upper("val_student_ece", "D4", gate_cfg.max_student_ece)
    interval("val_student_cal_slope", "D4", gate_cfg.student_cal_slope_range)
    lower("student_ce_improvement", "D4", gate_cfg.min_student_ce_improvement)
    lower("student_ce_improvement_ci_low", "D4", 0)
    lower("teacher_ce_improvement", "D4", 0)
    upper("policy_max_drift", "D4", 0)
    upper("policy_logit_max_drift", "D4", 0)
    lower("critic_max_delta", "D4", 1e-12)
    add(
        "gae_adv_mean",
        "D5",
        lambda x: abs(x) <= gate_cfg.max_gae_adv_abs_mean,
        f"abs <= {gate_cfg.max_gae_adv_abs_mean}",
    )
    interval("gae_adv_std", "D5", gate_cfg.gae_adv_std_range)
    add("gae_win_corr", "D5", lambda x: x > 0, "> 0")
    add("gae_deal_in_corr", "D5", lambda x: x < 0, "< 0")
    lower("gae_num_win_steps", "D5", 32)
    lower("gae_num_deal_in_steps", "D5", 32)
    return {
        "gate_passed": gate_cfg.production and all(c["passed"] for c in checks.values()),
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


def _save_phase1_params_atomic(params: Any, path: Path) -> None:
    """Publish msgpack only once complete, so HF snapshots never pin partial bytes."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_params(params, tmp)
    os.replace(tmp, path)


def load_phase1_ready_bundle(path: Path | str) -> Dict[str, Any]:
    """Load `phase1_ready.pkl` for Phase 2 RL handoff or inspection."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if payload.get("format_version") != PHASE1_BUNDLE_FORMAT_VERSION or not payload.get("gate_passed"):
        raise ValueError("Phase 2 requires a validated, current-format Phase 1 ready bundle")
    # A payload cannot certify itself by carrying relaxed thresholds. Hardware
    # speed checks are optional on CPU/GPU; statistical and accuracy minima are
    # always the production defaults (or a stricter user configuration).
    stored_gate = Phase1GateConfig(**payload["phase1_config"]["gate"])
    strict_gate = Phase1GateConfig(enforce_tpu_speed_gates=stored_gate.enforce_tpu_speed_gates)
    report = check_phase1_pass_gates(payload.get("metrics", {}), strict_gate)
    if not report["gate_passed"] or _params_digest(payload["params"]) != payload.get("params_digest"):
        raise ValueError("Phase 1 ready bundle evidence/parameter digest does not match")
    return payload


def _params_digest(params: Any) -> str:
    h = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(jax.device_get(params))[0]:
        arr = np.asarray(leaf)
        h.update(str(path).encode())
        h.update(str((arr.shape, arr.dtype)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def collect_complete_validation(
    model_cfg,
    params,
    macro_params,
    macro_cfg,
    cfg,
    *,
    seed=None,
    retain_training_cache=False,
    num_games=None,
    num_envs=None,
    rollout_steps=None,
):
    """Fixed independent games, each played from East-1 to its true terminal state.

    Completed lanes are held (never reset), so no short-game selection bias is
    introduced. Only compact probabilities and metadata are retained on the host.
    Automatically steps down scan length or lane width on TPU compile-time OOM.
    """
    games = cfg.warmup.val_num_games if num_games is None else num_games
    e_size = min(cfg.rollout.num_envs if num_envs is None else int(num_envs), games)
    t_steps = int(cfg.warmup.val_rollout_steps if rollout_steps is None else rollout_steps)
    init_fn = _get_env_init_fn(cfg.rollout.auto_skip_forced)
    eff_seed = cfg.warmup.val_seed if seed is None else seed

    while True:
        fn = build_phase1_selfplay_rollout_fn(
            model_cfg,
            cfg.rollout,
            macro_cfg,
            num_envs=e_size,
            rollout_steps=t_steps,
            return_training_obs=False,
            auto_reset=False,
            retain_critic_cache=retain_training_cache,
        )
        root = jax.random.PRNGKey(eff_seed)
        reservoir = (
            CriticReservoir(cfg.warmup.train_decisions_per_update, eff_seed)
            if retain_training_cache
            else None
        )
        chunks = []
        timed_out = 0
        try:
            for start in range(0, games, e_size):
                root, ki, kr = jax.random.split(root, 3)
                st = init_fn(jax.random.split(ki, e_size))
                initial = None if retain_training_cache else jax.device_get(_encode_initial_public_obs(st))
                parts = []
                n_actual = min(e_size, games - start)
                for step_start in range(0, cfg.warmup.val_max_steps, t_steps):
                    st, kr, traj = fn(st, kr, params, macro_params)
                    host = jax.device_get(traj)
                    if reservoir is not None:
                        reservoir.add(host, step_start, start, n_actual)
                        host = {k: v for k, v in host.items() if k not in CRITIC_CACHE_KEYS}
                    parts.append(host)
                    if bool(jnp.all(st.terminated | st.truncated)):
                        break
                timed_out += int(np.sum(~np.asarray((st.terminated | st.truncated)[:n_actual])))
                merged = {
                    k: np.concatenate([a[k] for a in parts], axis=0)[:, :n_actual]
                    for k in parts[0]
                    if np.ndim(parts[0][k]) >= 2 and k not in ("last_teacher_prob_all", "last_student_prob_all")
                }
                merged["last_student_prob_all"] = np.asarray(parts[-1]["last_student_prob_all"])[:n_actual]
                if initial is not None:
                    # Only first observations are needed for exact policy-logit freeze checks.
                    for k in ("spatial_obs", "event_tokens", "event_mask"):
                        merged[k] = np.asarray(initial[k])[None, :n_actual]
                chunks.append(merged)
            break
        except Exception as exc:
            if not _is_compile_oom(exc):
                raise
            build_phase1_selfplay_rollout_fn.cache_clear()
            if t_steps > cfg.rollout.rollout_steps:
                t_steps = max(int(cfg.rollout.rollout_steps), t_steps // 2)
            elif e_size > 1:
                e_size = max(1, e_size // 2)
            else:
                raise
            print(
                f"[Phase1:Collect] CompileTimeHbmOom; retrying with num_envs={e_size} rollout_steps={t_steps}",
                flush=True,
            )

    max_t = max(x["teacher_prob"].shape[0] for x in chunks)
    result: Dict[str, Any] = {}
    for key in chunks[0]:
        if key in ("spatial_obs", "event_tokens", "event_mask", "last_student_prob_all"):
            axis = 0 if key == "last_student_prob_all" else 1
            result[key] = np.concatenate([x[key] for x in chunks], axis=axis)
            continue
        padded = []
        for chunk in chunks:
            x = chunk[key]
            pad = [(0, max_t - len(x))] + [(0, 0)] * (x.ndim - 1)
            padded.append(np.pad(x, pad))
        result[key] = np.concatenate(padded, axis=1)
    # Correct sentinel for padded deal-in events; 0 would falsely tag seat 0.
    result["deal_in_seat"] = np.where(result["valid_step"], result["deal_in_seat"], -1)
    result["timed_out_games"] = timed_out
    result["effective_num_envs"] = e_size
    result["effective_rollout_steps"] = t_steps
    if reservoir is not None:
        arrays, times, game_ids = reservoir.sample()
        result["training_cache"] = arrays
        result["training_times"] = times
        result["training_games"] = game_ids
    return result


def compare_critic_validation(current, baseline, macro_params, macro_cfg, warmup_cfg=WarmupTrainConfig()):
    """Paired per-hanchan improvements, never per-decision independent errors."""
    out = {}
    rank, complete = _propagate_online_final_ranks_4seat(
        current["current_player"], current["final_rank_all_oh"], current["done_hanchan"]
    )
    mask = complete & current["valid_step"] & current["nontrivial"]
    # Identical frozen policies and seeded streams must generate identical games.
    for key in ("action", "current_player", "done_hanchan", "valid_step"):
        if not np.array_equal(current[key], baseline[key]):
            raise ValueError("Validation trajectories differ despite the frozen policy")
    for head in ("student", "teacher"):
        p, b = current[head + "_prob"], baseline[head + "_prob"]
        ix = rank[..., None]
        delta = np.log(np.clip(np.take_along_axis(p, ix, -1)[..., 0], 1e-7, 1)) - np.log(
            np.clip(np.take_along_axis(b, ix, -1)[..., 0], 1e-7, 1)
        )
        per_game = np.sum(delta * mask, axis=0) / np.maximum(mask.sum(axis=0), 1)
        out[head + "_ce_improvement"] = float(np.mean(per_game)) if mask.any() else float("nan")
        rng = np.random.default_rng(404)
        boot = per_game[rng.integers(0, len(per_game), size=(10000, len(per_game)))].mean(axis=1)
        out[head + "_ce_improvement_ci_low"] = float(np.percentile(boot, 2.5)) if mask.any() else float("nan")
    # Diagnose off-policy macro approximation on actual BC opening boundaries.
    opening = complete & current["valid_step"] & current["opening_step"]
    if np.any(opening):
        tables = current["macro_table_before"][opening]
        pred = np.asarray(predict_macro_phi_probs(macro_params, jnp.asarray(tables), macro_cfg))
        # Every opening contributes all four seats, independent of dealer turn.
        all_ranks = np.zeros(current["current_player"].shape + (4,), np.int32)
        carry = np.zeros((all_ranks.shape[1], 4), np.int32)
        finals = np.argmax(current["final_rank_all_oh"], axis=-1)
        for t in range(len(all_ranks) - 1, -1, -1):
            carry = np.where(current["done_hanchan"][t, :, None], finals[t], carry)
            all_ranks[t] = carry
        labels = np.eye(4)[all_ranks[opening]]
        pred = pred.reshape(-1, 4)
        labels = labels.reshape(-1, 4)
        out["macro_online_residual"] = float(np.max(np.abs(np.mean(pred - labels, axis=0))))
        # Coarse round strata expose shifts hidden by globally uniform ranks.
        table_rounds = current["round_num"][opening]
        for lo, hi in ((0, 3), (4, 6), (7, 11)):
            select = np.repeat((table_rounds >= lo) & (table_rounds <= hi), 4)
            if select.sum() >= 128:
                out["macro_online_residual"] = max(
                    out["macro_online_residual"], float(np.max(np.abs(np.mean((pred - labels)[select], axis=0))))
                )
    else:
        out["macro_online_residual"] = float("nan")
    # On the same complete trajectories, compare actual predictive errors of
    # the scheduled macro mixture against alpha=0. No second stochastic run.
    final_all = np.argmax(current["final_rank_all_oh"], axis=-1)[-1]
    last = jax.nn.one_hot(final_all, 4)
    args = {
        "teacher_prob": jnp.asarray(current["teacher_prob"]),
        "current_player": jnp.asarray(current["current_player"]),
        "final_rank_all_oh": jnp.asarray(current["final_rank_all_oh"]),
        "macro_phi_all": jnp.asarray(current["macro_phi_all"]),
        "done_hanchan": jnp.asarray(current["done_hanchan"]),
        "done_kyoku": jnp.asarray(current["done_kyoku"]),
        "last_prob_all": last,
        "decision_mask": jnp.asarray(current["valid_step"] & current["nontrivial"]),
        "lambda_v": warmup_cfg.lambda_v,
    }
    alpha = compute_alpha_rb(
        jnp.asarray(current["round_num"]),
        alpha_east=warmup_cfg.alpha_rb_east,
        alpha_south13=warmup_cfg.alpha_rb_south13,
        alpha_south4=warmup_cfg.alpha_rb_south4,
    )
    with_rb = np.asarray(compute_simplex_td_lambda_targets_4seat(**args, alpha_rb=alpha))
    without_rb = np.asarray(compute_simplex_td_lambda_targets_4seat(**args, alpha_rb=jnp.zeros_like(alpha)))
    truth = np.eye(4)[rank]
    brier_delta = np.sum((with_rb - truth) ** 2 - (without_rb - truth) ** 2, axis=-1)
    out["rb_brier_regression"] = float(np.mean(brier_delta[mask])) if mask.any() else float("nan")
    out["rb_target_variance"] = float(np.var(with_rb[mask], axis=0).mean()) if mask.any() else float("nan")
    out["no_rb_target_variance"] = float(np.var(without_rb[mask], axis=0).mean()) if mask.any() else float("nan")
    probe_input = dict(current, macro_params=macro_params, macro_config=macro_cfg)
    if current.get("timed_out_games", 0) or np.any(current.get("truncated", False)):
        out.update(macro_cross_game_brier_regression=float("nan"), macro_cross_game_pairs=0.0)
    else:
        out.update(cross_game_macro_probe(probe_input))
    return out


def train_phase1(  # noqa: C901 - ordered training, resume, validation and export stages
    phase0_bundle: Phase0Bundle,
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    out_dir: Path | str,
    cfg: Phase1Config = Phase1Config(),
    *,
    run_dup_eval: bool = True,
    resume: bool = True,
    verbose: bool = True,
    raw_data_dir: Path | str | None = None,
    stop_after_updates: int | None = None,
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
    macro_provenance_path = bundle_dir / "macro_phi_provenance.json"
    wall_pool_path = bundle_dir / f"duplicate_wall_pool_{cfg.dup_eval.num_walls}x{cfg.dup_eval.max_kyokus_per_wall}.npz"
    ckpt_path = bundle_dir / "phase1_checkpoint.pkl"
    history_path = bundle_dir / "phase1_history.json"
    ready_path = bundle_dir / "phase1_ready.pkl"
    manifest_path = bundle_dir / "phase1_manifest.json"
    if resume and ckpt_path.is_file():
        with ckpt_path.open("rb") as f:
            resume_header = pickle.load(f)
        if resume_header.get("format_version") != 3:
            raise ValueError(
                "Existing checkpoint uses the previous target protocol; keep it and use a new output/HF run"
            )
    # Revalidation must finish before this run can advertise readiness again.
    ready_path.unlink(missing_ok=True)
    (bundle_dir / "ema_params.msgpack").unlink(missing_ok=True)
    if not resume:
        (bundle_dir / "best_critic.pkl").unlink(missing_ok=True)

    model_cfg: ModelConfig = phase0_bundle.config.model
    ref_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), phase0_bundle.ema_params)
    assert_fp32_params(ref_params, label="phase0_ref_params")

    if cfg.gate.production and not phase0_bundle.gate_passed:
        raise ValueError("Phase 0 must pass its gates before Phase 1 training")
    all_metrics: Dict[str, float] = {
        "production_run": float(cfg.gate.production),
        "phase0_gate_passed": float(phase0_bundle.gate_passed),
    }
    source_digest = "synthetic-smoke"
    macro_train, macro_val = train_shards, val_shards

    # ------------------------------------------------------------------
    # Stage 1: Gate 1A — Offline-Online Feature & MacroPhi Parity
    # ------------------------------------------------------------------
    if cfg.gate.production:
        if raw_data_dir is None:
            raise ValueError("Production Phase 1 requires raw_data_dir for 100-game replay and exact opening tables")
        tr_path, va_path, parity_metrics, source_digest = prepare_phase1_source_inputs(
            train_shards,
            val_shards,
            raw_data_dir,
            bundle_dir / "source_inputs",
            parity_games=cfg.gate.min_parity_games,
            seed=cfg.rollout.seed,
            max_train_samples=cfg.macro_phi.max_train_samples,
            max_val_samples=cfg.macro_phi.max_val_samples,
            verbose=verbose,
        )
        macro_train, macro_val = [tr_path], [va_path]
    else:
        parity_metrics = run_phase1_feature_parity_check(
            num_envs=min(4, cfg.rollout.num_envs), num_steps=8, seed=cfg.rollout.seed, verbose=verbose
        )
    all_metrics.update(parity_metrics)

    # ------------------------------------------------------------------
    # Stage 2: Gate 3 — Frozen Offline Macro Potential p_Phi(M)
    # ------------------------------------------------------------------
    macro_provenance = {"source_digest": source_digest, "config": asdict(cfg.macro_phi)}
    reuse_macro = False
    if resume and macro_phi_path.is_file():
        provenance_matches = (
            macro_provenance_path.is_file() and json.loads(macro_provenance_path.read_text()) == macro_provenance
        )
        try:
            macro_phi_params, loaded_mp_cfg, macro_metrics = load_macro_phi(macro_phi_path)
            reuse_macro = provenance_matches and loaded_mp_cfg == cfg.macro_phi
        except ValueError:
            reuse_macro = False
        if not reuse_macro:
            if ckpt_path.is_file():
                raise ValueError("MacroPhi input/config changed after critic updates; exact resume requires a new run")
            if verbose:
                print(
                    "[Phase1:MacroPhi] rebuilding incompatible pre-warmup cache; preserving source inputs and Phase 0",
                    flush=True,
                )
    if reuse_macro:
        if verbose:
            print(
                f"[Phase1:MacroPhi] loaded cached {macro_phi_path} "
                f"(val_ce={macro_metrics.get('macro_phi_val_ce', float('nan')):.4f})",
                flush=True,
            )
    else:
        macro_phi_params_host, macro_metrics = train_macro_phi_from_shards(
            train_shards=macro_train,
            val_shards=macro_val,
            cfg=cfg.macro_phi,
            out_path=macro_phi_path,
            verbose=verbose,
        )
        macro_phi_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), macro_phi_params_host)
        loaded_mp_cfg = cfg.macro_phi
        _save_json_atomic(macro_provenance_path, macro_provenance)
    if loaded_mp_cfg != cfg.macro_phi:
        raise ValueError("MacroPhi cache configuration differs; use a fresh output directory")
    all_metrics.update(macro_metrics)
    if cfg.gate.production:
        required_macro = ("macro_phi_val_ce", "macro_phi_south4_ce", "macro_phi_ece", "macro_phi_perm_err")
        limits = (
            cfg.gate.macro_phi_ce_range[1],
            cfg.gate.max_macro_phi_south4_ce,
            cfg.gate.max_macro_phi_ece,
            cfg.gate.max_macro_phi_perm_err,
        )
        failed = [
            name
            for name, limit in zip(required_macro, limits)
            if not np.isfinite(macro_metrics.get(name, np.nan)) or macro_metrics[name] > limit
        ]
        if failed:
            _save_json_atomic(
                manifest_path,
                {"gate_passed": False, "stage": "macro_phi", "failed_checks": failed, "metrics": all_metrics},
            )
            raise ValueError("MacroPhi is not qualified for value targets: " + ", ".join(failed))

    # Record the effective hardware mode BEFORE creating the resume signature.
    # Input-cache provenance does not depend on environment batching.
    hardware_path = bundle_dir / "rollout_hardware.json"
    rollout_cfg = cfg.rollout
    checkpoint_exists = resume and ckpt_path.is_file()
    if checkpoint_exists:
        if hardware_path.is_file():
            saved_hardware = json.loads(hardware_path.read_text())
            rollout_cfg = replace(
                rollout_cfg,
                num_envs=int(saved_hardware["num_envs"]),
                auto_skip_forced=bool(saved_hardware["auto_skip_forced"]),
            )
        else:
            rollout_cfg = replace(rollout_cfg, num_envs=int(resume_header["num_envs"]))
    selected_rollout, env_state, rollout_rng, rollout_fn, bench_metrics, tuning_report = tune_phase1_rollout(
        model_cfg=model_cfg,
        rollout_cfg=rollout_cfg,
        macro_phi_cfg=loaded_mp_cfg,
        model_params=ref_params,
        macro_phi_params=macro_phi_params,
        min_sps=cfg.gate.min_rollout_sps,
        enable_tuning=(cfg.gate.enforce_tpu_speed_gates and cfg.rollout.tune_throughput and not checkpoint_exists),
        n_timed_iters=3 if cfg.gate.enforce_tpu_speed_gates else 1,
        verbose=verbose,
    )
    if checkpoint_exists and selected_rollout != rollout_cfg:
        raise ValueError("Checkpoint hardware mode cannot change during exact resume")
    cfg = replace(cfg, rollout=selected_rollout)
    actual_num_envs = selected_rollout.num_envs
    _save_json_atomic(
        hardware_path,
        {
            "num_envs": actual_num_envs,
            "auto_skip_forced": selected_rollout.auto_skip_forced,
            "benchmarks": tuning_report,
        },
    )
    signature = hashlib.sha256(
        json.dumps(
            {
                "config": asdict(cfg),
                "source_digest": source_digest,
                "phase0": _params_digest(ref_params),
                "macro": _params_digest(macro_phi_params),
                "jax_version": jax.__version__,
                "backend": jax.default_backend(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    signature_path = bundle_dir / "run_signature.json"
    if (
        checkpoint_exists
        and signature_path.is_file()
        and json.loads(signature_path.read_text())["signature"] != signature
    ):
        raise ValueError("Resume source/config/Phase 0/MacroPhi mismatch; choose a new output directory")
    _save_json_atomic(signature_path, {"signature": signature, "source_digest": source_digest})
    all_metrics.update(bench_metrics)
    if (
        cfg.gate.production
        and cfg.gate.enforce_tpu_speed_gates
        and bench_metrics["rollout_sps"] < cfg.gate.min_rollout_sps
    ):
        _save_json_atomic(
            manifest_path,
            {
                "gate_passed": False,
                "stage": "rollout_benchmark",
                "failed_checks": ["rollout_sps"],
                "metrics": all_metrics,
                "benchmarks": tuning_report,
            },
        )
        raise ValueError(
            "All measured rollout modes are below the production SPS gate; inspect rollout_hardware.json. "
            "No critic update was applied; input caches can be reused on retry."
        )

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
        coupled = evaluate_duplicate_128x4(
            model_cfg,
            ref_params,
            ref_params,
            replace(cfg.dup_eval, common_play_keys=True),
            wall_pool=wall_pool,
            single_policy=True,
            verbose=verbose,
        )
        all_metrics["dup_coupled_pt_abs"] = coupled["dup_max_wall_null_err"]
        all_metrics["dup_coupled_rank_err"] = coupled["dup_max_wall_rank_err"]
        all_metrics["dup_null_z"] = abs(dup_metrics["dup_pt_mean"]) / max(dup_metrics["dup_se_dup"], 1e-8)
        if cfg.gate.production and (
            dup_metrics["dup_valid"] != 1
            or coupled["dup_valid"] != 1
            or all_metrics["dup_coupled_pt_abs"] > 1e-5
            or all_metrics["dup_coupled_rank_err"] > 1e-5
        ):
            _save_json_atomic(manifest_path, {"gate_passed": False, "stage": "duplicate_eval", "metrics": all_metrics})
            raise ValueError("Duplicate evaluation integrity failed; no warmup update applied")
        # Release duplicate-eval XLA executables from TPU HBM before warmup.
        build_duplicate_eval_chunk_fn.cache_clear()

    # ------------------------------------------------------------------
    # Stage 5: Frozen-Backbone Dual Critic Warmup
    # ------------------------------------------------------------------
    w_cfg = cfg.warmup
    model = SovereignNextNet(cfg=model_cfg)
    tx, lr_sched = build_phase1_optimizer(ref_params, w_cfg)
    param_labels = classify_phase1_param_labels(ref_params)

    params = ref_params
    ema_params = ref_params
    opt_state = tx.init(params)
    start_update = 0
    history: List[Dict[str, float]] = []

    if resume and ckpt_path.is_file():
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        if ck.get("format_version") != 3 or ck.get("signature") != signature:
            raise ValueError("Checkpoint uses an older value-target protocol; preserve it and start a new Phase 1 run")
        if ck["num_envs"] != actual_num_envs:
            raise ValueError("Exact resume requires the checkpoint's environment count")
        env_state = jax.tree_util.tree_map(jnp.asarray, ck["env_state"])
        rollout_rng = jnp.asarray(ck["rollout_rng"])
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), ck["params"])
        ema_params = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=jnp.float32), ck.get("ema_params", ck["params"])
        )
        opt_state = jax.tree_util.tree_map(lambda x: jnp.asarray(x), ck["opt_state"])
        start_update = int(ck.get("update", 0))
        history = list(ck.get("history", []))
        if verbose:
            print(
                f"[Phase1:Warmup] resumed from {ckpt_path} at update={start_update}/{w_cfg.num_updates}",
                flush=True,
            )

    t_steps = int(cfg.rollout.rollout_steps)
    num_mb = int(w_cfg.num_minibatches)
    upd_epochs = int(w_cfg.update_epochs)

    def _build_warmup_update_fn(micro_splits: int) -> Callable:
        splits = max(1, int(micro_splits))

        @jax.jit
        def _warmup_update_epochs(cur_params, cur_opt, dataset, perm_key):
            n = dataset["p_target"].shape[0]
            batch_size = n // num_mb

            def _one_epoch(carry, ep_key):
                p, o = carry
                indices = jax.random.permutation(ep_key, n).reshape(num_mb, batch_size)

                def _one_mb(carry, idx):
                    mp, mo = carry
                    if splits == 1:
                        def _loss_fn(p_in):
                            out = model.apply(
                                p_in,
                                student_input=dataset["critic_student_input"][idx],
                                h_pub=dataset["critic_h_pub"][idx],
                                h_spatial=dataset["critic_h_spatial"][idx],
                                public_spatial=dataset["critic_public_spatial"][idx],
                                priv_opp_hands=dataset["priv_opp_hands"][idx],
                                priv_opp_red=dataset["priv_opp_red"][idx],
                                priv_live_wall=dataset["priv_live_wall"][idx],
                                method=model.critic_from_cache,
                            )
                            return compute_phase1_critic_loss(
                                out,
                                dataset["p_target"][idx],
                                dataset["opp_tenpai"][idx],
                                w_cfg,
                                dataset["sample_weight"][idx],
                            )

                        (_, m), grads = jax.value_and_grad(_loss_fn, has_aux=True)(mp)
                    else:
                        # Exact microbatch gradient accumulation: identical weighted
                        # loss, gradients, and optimizer schedule with 1/splits peak
                        # activation HBM when full minibatch triggers compile OOM.
                        mb_denom = jnp.maximum(jnp.sum(dataset["sample_weight"][idx].astype(jnp.float32)), 1.0)
                        micro_idx = idx.reshape(splits, batch_size // splits)

                        def _accum(acc, m_idx):
                            acc_grads, acc_m = acc

                            def _micro_loss(p_in):
                                out = model.apply(
                                    p_in,
                                    student_input=dataset["critic_student_input"][m_idx],
                                    h_pub=dataset["critic_h_pub"][m_idx],
                                    h_spatial=dataset["critic_h_spatial"][m_idx],
                                    public_spatial=dataset["critic_public_spatial"][m_idx],
                                    priv_opp_hands=dataset["priv_opp_hands"][m_idx],
                                    priv_opp_red=dataset["priv_opp_red"][m_idx],
                                    priv_live_wall=dataset["priv_live_wall"][m_idx],
                                    method=model.critic_from_cache,
                                )
                                return compute_phase1_critic_loss(
                                    out,
                                    dataset["p_target"][m_idx],
                                    dataset["opp_tenpai"][m_idx],
                                    w_cfg,
                                    dataset["sample_weight"][m_idx],
                                    weight_denom=mb_denom,
                                )

                            (_, micro_m), micro_g = jax.value_and_grad(_micro_loss, has_aux=True)(mp)
                            new_grads = jax.tree_util.tree_map(jnp.add, acc_grads, micro_g)
                            new_m = jax.tree_util.tree_map(jnp.add, acc_m, micro_m)
                            return (new_grads, new_m), None

                        zero_g = jax.tree_util.tree_map(jnp.zeros_like, mp)
                        zero_m = {
                            k: jnp.float32(0.0)
                            for k in (
                                "total_loss",
                                "teacher_ce",
                                "student_target_ce",
                                "student_distill_ce",
                                "teacher_tenpai_bce",
                            )
                        }
                        (grads, m), _ = jax.lax.scan(_accum, (zero_g, zero_m), micro_idx)

                    updates, new_o = tx.update(grads, mo, mp)
                    tree_norm = optax.tree.norm if hasattr(optax, "tree") else optax.global_norm
                    m = dict(m, grad_norm=tree_norm(grads))
                    return (optax.apply_updates(mp, updates), new_o), m

                (p, o), m = jax.lax.scan(_one_mb, (p, o), indices)
                return (p, o), jax.tree_util.tree_map(jnp.mean, m)

            (p, o), m = jax.lax.scan(_one_epoch, (cur_params, cur_opt), jax.random.split(perm_key, upd_epochs))
            return p, o, jax.tree_util.tree_map(jnp.mean, m)

        return _warmup_update_epochs

    micro_splits = 1
    warmup_update_fn = _build_warmup_update_fn(micro_splits)

    def _dataset(traj):
        targets = complete_value_targets(
            traj,
            alpha_scale=1.0,
            terminal_weight=w_cfg.terminal_target_weight,
            alpha_east=w_cfg.alpha_rb_east,
            alpha_south13=w_cfg.alpha_rb_south13,
        )
        times, games = traj["training_times"], traj["training_games"]
        n = len(times)
        if not n:
            raise ValueError("No genuine decisions in complete-game training batch")
        # Keep the update signature constant even when shorter complete games
        # provide fewer decisions. Otherwise every update can recompile on TPU.
        capacity = w_cfg.train_decisions_per_update
        padded = ((capacity + num_mb - 1) // num_mb) * num_mb
        if n > padded:
            raise ValueError("Training reservoir exceeds the configured static capacity")
        indices = np.pad(np.arange(n), (0, padded - n), mode="edge")
        keys = (
            "critic_student_input",
            "critic_h_pub",
            "critic_h_spatial",
            "critic_public_spatial",
            "priv_opp_hands",
            "priv_opp_red",
            "priv_live_wall",
            "opp_tenpai",
        )
        ds = {
            k: jnp.asarray(traj["training_cache"][k] if padded == n else traj["training_cache"][k][indices])
            for k in keys
        }
        ds["p_target"] = jnp.asarray(targets[times, games][indices])
        ds["sample_weight"] = jnp.asarray(np.arange(padded) < n)
        return ds, n

    train_rng = jnp.asarray(ck["train_rng"]) if start_update else jax.random.PRNGKey(int(w_cfg.seed) + 10_000)
    best_path = bundle_dir / "best_critic.pkl"
    best_score = float(ck.get("best_score", float("inf"))) if start_update else float("inf")
    if best_path.is_file():
        with best_path.open("rb") as f:
            existing_best = pickle.load(f)
        if existing_best.get("signature") != signature:
            if checkpoint_exists:
                raise ValueError("Selected critic belongs to another training run")
            best_path.unlink(missing_ok=True)
        elif int(existing_best.get("update", 0)) > start_update:
            # Crashed after an early selection (e.g. upd=1) before writing a checkpoint.
            best_path.unlink(missing_ok=True)
        else:
            best_score = min(best_score, float(existing_best.get("score", float("inf"))))
    selection_baseline = None
    selection_cfg = replace(cfg, warmup=replace(w_cfg, val_num_games=w_cfg.selection_num_games))
    final_update = (
        int(w_cfg.num_updates) if stop_after_updates is None else min(int(w_cfg.num_updates), stop_after_updates)
    )
    for upd in range(start_update + 1, final_update + 1):
        t_u0 = time.perf_counter()
        train_rng, games_key, perm_k = jax.random.split(train_rng, 3)
        # Data RNG belongs to the checkpoint: changing critic weights never
        # changes the frozen policy's environment trajectory.
        game_seed = int(jax.random.randint(games_key, (), 0, 2**30))
        train_cfg = replace(
            cfg,
            rollout=replace(cfg.rollout, num_envs=actual_num_envs),
            warmup=replace(w_cfg, val_rollout_steps=t_steps, val_max_steps=w_cfg.complete_game_max_steps),
        )
        traj = collect_complete_validation(
            model_cfg,
            params,
            macro_phi_params,
            loaded_mp_cfg,
            train_cfg,
            seed=game_seed,
            retain_training_cache=True,
            num_games=w_cfg.train_hanchans_per_update,
        )
        complete_rank_labels(traj)  # Never fabricate terminal ranks, even for smoke tests.
        hanchans_done = int(np.sum(traj["done_hanchan"]))
        dataset, total_samples = _dataset(traj)
        # Release host trajectory arrays immediately before running TPU warmup.
        del traj
        mb_size = int(dataset["p_target"].shape[0]) // num_mb
        while True:
            try:
                params, opt_state, step_m = warmup_update_fn(params, opt_state, dataset, perm_k)
                break
            except Exception as exc:
                next_splits = micro_splits * 2
                if not _is_compile_oom(exc) or mb_size % next_splits != 0 or next_splits > mb_size:
                    raise
                micro_splits = next_splits
                if verbose:
                    print(
                        f"[Phase1:Warmup] CompileTimeHbmOom; retrying with microbatch_splits={micro_splits} "
                        f"(microbatch={mb_size // micro_splits})",
                        flush=True,
                    )
                warmup_update_fn = _build_warmup_update_fn(micro_splits)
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
            "valid_decisions": float(jax.device_get(jnp.sum(dataset["sample_weight"]))),
        }
        history.append(rec)
        # Release device dataset immediately before selection or the next rollout.
        del dataset
        ema_params = update_critic_ema_params(ema_params, params, param_labels, w_cfg.critic_ema_decay)
        drift = measure_frozen_param_drift(ref_params, params)
        ema_drift = measure_frozen_param_drift(ref_params, ema_params)
        if (
            drift["policy_max_drift"] != 0.0
            or ema_drift["policy_max_drift"] != 0.0
            or not np.isfinite(step_m_host["total_loss"])
        ):
            raise ValueError("Phase 1 frozen parameters drifted or loss became nonfinite")
        if (
            cfg.gate.production
            and w_cfg.validate_every > 0
            and (upd == 1 or upd % w_cfg.validate_every == 0 or upd == w_cfg.num_updates)
        ):
            selection = collect_complete_validation(
                model_cfg, ema_params, macro_phi_params, loaded_mp_cfg, selection_cfg, seed=w_cfg.val_seed + 1
            )
            sm = evaluate_online_dual_critic_and_gae(model_cfg, ema_params, ref_params, selection, w_cfg)
            if selection_baseline is None:
                selection_baseline = collect_complete_validation(
                    model_cfg,
                    ref_params,
                    macro_phi_params,
                    loaded_mp_cfg,
                    selection_cfg,
                    seed=w_cfg.val_seed + 1,
                    num_envs=selection["effective_num_envs"],
                    rollout_steps=selection["effective_rollout_steps"],
                )
            paired = compare_critic_validation(selection, selection_baseline, macro_phi_params, loaded_mp_cfg, w_cfg)
            del selection
            score = sm["val_student_rank_ce"]
            if (
                sm["val_timed_out_games"] == 0
                and np.isfinite(score)
                and score < best_score
                and paired["student_ce_improvement"] > 0
                and paired["teacher_ce_improvement"] >= 0
            ):
                best_score = score
                _save_pickle_atomic(
                    best_path,
                    {"params": jax.device_get(ema_params), "score": score, "update": upd, "signature": signature},
                )
            rec["selection_student_ce"] = float(score)
            rec["selection_student_improvement"] = paired["student_ce_improvement"]
            rec["selection_teacher_improvement"] = paired["teacher_ce_improvement"]
            if verbose:
                print(
                    f"[Phase1:Selection {upd}] student_ce={score:.6f} "
                    f"improvement={paired['student_ce_improvement']:+.6f} "
                    f"ci_low={paired['student_ce_improvement_ci_low']:+.6f} "
                    f"tea_imp={paired['teacher_ce_improvement']:+.6f}",
                    flush=True,
                )

        if verbose and (upd == 1 or upd % max(1, int(w_cfg.log_every)) == 0 or upd == int(w_cfg.num_updates)):
            print(
                f"[Phase1:Warmup {upd:03d}/{w_cfg.num_updates}] "
                f"loss={rec['total_loss']:.4f} tea_ce={rec['teacher_ce']:.4f} "
                f"stu_targ={rec['student_target_ce']:.4f} stu_dist={rec['student_distill_ce']:.4f} "
                f"gnorm={rec['grad_norm']:.3f} lr={cur_lr:.2e} "
                f"hanchans={hanchans_done} sps={rec['effective_sps']:,.0f}",
                flush=True,
            )

        if upd % max(1, int(w_cfg.checkpoint_every)) == 0 or upd == final_update:
            _save_pickle_atomic(
                ckpt_path,
                {
                    "format_version": 3,
                    "signature": signature,
                    "num_envs": actual_num_envs,
                    "env_state": jax.device_get(env_state),
                    "rollout_rng": jax.device_get(rollout_rng),
                    "train_rng": jax.device_get(train_rng),
                    "best_score": best_score,
                    "update": upd,
                    "params": jax.device_get(params),
                    "ema_params": jax.device_get(ema_params),
                    "opt_state": jax.device_get(opt_state),
                    "history": history,
                },
            )
            _save_json_atomic(history_path, history)

    eval_params = ema_params
    assert_fp32_params(eval_params, label="phase1_warmed_params")
    del selection_baseline

    # ------------------------------------------------------------------
    # Stage 6: Gate 4 & 5 — Held-Out Online 4x BC Validation + GAE Probe
    # ------------------------------------------------------------------
    if cfg.gate.production and best_path.is_file():
        with best_path.open("rb") as f:
            best = pickle.load(f)
        if best["signature"] != signature:
            raise ValueError("Selected critic belongs to another training run")
        eval_params = jax.tree_util.tree_map(jnp.asarray, best["params"])
        all_metrics["selected_update"] = float(best["update"])
    params = eval_params
    val_traj = collect_complete_validation(model_cfg, params, macro_phi_params, loaded_mp_cfg, cfg)
    online_metrics = evaluate_online_dual_critic_and_gae(
        model_cfg=model_cfg,
        params=params,
        ref_params=ref_params,
        val_rollout=val_traj,
        warmup_cfg=w_cfg,
        rank_points=cfg.dup_eval.rank_points,
    )
    all_metrics.update(online_metrics)
    baseline_val = collect_complete_validation(
        model_cfg,
        ref_params,
        macro_phi_params,
        loaded_mp_cfg,
        cfg,
        num_envs=val_traj["effective_num_envs"],
        rollout_steps=val_traj["effective_rollout_steps"],
    )
    all_metrics.update(compare_critic_validation(val_traj, baseline_val, macro_phi_params, loaded_mp_cfg, w_cfg))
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
    if final_update < cfg.warmup.num_updates:
        gate_report["gate_passed"] = False
        gate_report["failed_checks"].append("training_incomplete")
    params_host = jax.device_get(params)
    macro_phi_host = jax.device_get(macro_phi_params)

    # Also write msgpack compatible with Phase 0 / Phase 2 loaders
    _save_phase1_params_atomic(params_host, bundle_dir / "candidate_params.msgpack")

    ready_payload = {
        "format_version": PHASE1_BUNDLE_FORMAT_VERSION,
        "params": params_host,
        "params_digest": _params_digest(params_host),
        "source_digest": source_digest,
        "signature": signature,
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
    candidate_path = bundle_dir / "phase1_candidate.pkl"
    _save_pickle_atomic(candidate_path, ready_payload)
    if gate_report["gate_passed"]:
        _save_pickle_atomic(ready_path, ready_payload)
        _save_phase1_params_atomic(params_host, bundle_dir / "ema_params.msgpack")
    else:
        # A failed rerun must not leave an older file named ready in this run.
        ready_path.unlink(missing_ok=True)
        (bundle_dir / "ema_params.msgpack").unlink(missing_ok=True)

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
        ready_bundle_path=ready_path if gate_report["gate_passed"] else candidate_path,
        manifest_path=manifest_path,
        params=params_host,
        macro_phi_params=macro_phi_host,
        metrics=all_metrics,
        gate_report=gate_report,
        history=history,
    )
