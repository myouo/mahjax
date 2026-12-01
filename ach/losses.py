"""Four-way Multi-Task Loss Functions & Delayed Distillation Schedule for Sovereign-Next Phase 0.

All loss calculations, masked log-softmax, and cross-entropies are strictly locked to `float32`.
Illegal actions are masked with `-1e9` (NEVER `-jnp.inf`) to guarantee finite gradients.
"""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import optax

from ach.action_space import (
    STEP_CALL,
    STEP_DISCARD,
    STEP_RIICHI,
    classify_decision_step,
    is_nontrivial_step,
    step_loss_weights,
)
from ach.config import LossConfig

NEG_INF: float = -1e9


def masked_log_softmax(logits: jnp.ndarray, legal_mask: jnp.ndarray) -> jnp.ndarray:
    """Compute fp32 log-softmax strictly over `legal_mask`, masking illegal slots with `-1e9`."""
    mask = legal_mask.astype(jnp.bool_)
    masked = jnp.where(mask, logits.astype(jnp.float32), NEG_INF)
    log_p = jax.nn.log_softmax(masked, axis=-1)
    return jnp.where(mask, log_p, NEG_INF)


def masked_softmax(logits: jnp.ndarray, legal_mask: jnp.ndarray) -> jnp.ndarray:
    """Compute fp32 probabilities strictly over `legal_mask` (0.0 on illegal actions)."""
    mask = legal_mask.astype(jnp.bool_)
    masked = jnp.where(mask, logits.astype(jnp.float32), NEG_INF)
    probs = jax.nn.softmax(masked, axis=-1)
    probs = jnp.where(mask, probs, 0.0)
    return probs / jnp.maximum(jnp.sum(probs, axis=-1, keepdims=True), 1e-12)


def distill_lambda_schedule(
    progress: jnp.ndarray | float,
    start_frac: float = 0.20,
    end_frac: float = 0.35,
    max_lambda: float = 0.50,
) -> jnp.ndarray:
    """Delayed distillation schedule `lambda_d`:
    - `0.0` for `progress < start_frac` (first 20%: Teacher stabilizes alone)
    - linear ramp `0.0 -> max_lambda` over `[start_frac, end_frac]` (20%..35%)
    - `max_lambda` (`0.50`) for `progress > end_frac`
    """
    p = jnp.asarray(progress, dtype=jnp.float32)
    span = max(float(end_frac) - float(start_frac), 1e-6)
    ramp = jnp.clip((p - float(start_frac)) / span, 0.0, 1.0)
    return ramp * jnp.float32(max_lambda)


def policy_loss_fn(
    policy_logits: jnp.ndarray,
    action_id: jnp.ndarray,
    legal_mask: jnp.ndarray,
    cfg: LossConfig = LossConfig(),
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Legal-only Label-Smoothed Policy CE with decision-category weighting (no oversampling)."""
    mask = legal_mask.astype(jnp.bool_)
    actions = action_id.astype(jnp.int32)
    log_p = masked_log_softmax(policy_logits, mask)

    n_legal = jnp.sum(mask.astype(jnp.float32), axis=-1)
    active = is_nontrivial_step(mask)

    eps_ls = jnp.float32(cfg.label_smoothing)
    one_hot = jax.nn.one_hot(actions, policy_logits.shape[-1], dtype=jnp.float32)
    uniform_legal = jnp.where(mask, 1.0 / jnp.maximum(n_legal[:, None], 1.0), 0.0)
    target = jnp.where(mask, (1.0 - eps_ls) * one_hot + eps_ls * uniform_legal, 0.0)

    ce_smooth = -jnp.sum(jnp.where(mask, target * log_p, 0.0), axis=-1)
    idx = jnp.arange(actions.shape[0], dtype=jnp.int32)
    nll_raw = -log_p[idx, actions]

    weights = step_loss_weights(
        mask,
        w_discard=cfg.w_discard,
        w_call=cfg.w_call,
        w_riichi=cfg.w_riichi,
    )
    active_f = active.astype(jnp.float32)
    w_active = active_f * weights

    loss = jnp.sum(jnp.where(active, ce_smooth * weights, 0.0)) / jnp.maximum(jnp.sum(w_active), 1e-8)
    raw_nll_mean = jnp.sum(jnp.where(active, nll_raw, 0.0)) / jnp.maximum(jnp.sum(active_f), 1e-8)

    preds = jnp.argmax(jnp.where(mask, policy_logits.astype(jnp.float32), NEG_INF), axis=-1)
    top1 = jnp.sum(jnp.where(active, (preds == actions).astype(jnp.float32), 0.0)) / jnp.maximum(
        jnp.sum(active_f), 1e-8
    )

    metrics = {
        "loss_policy": loss,
        "policy_nll_raw": raw_nll_mean,
        "policy_top1": top1,
        "active_frac": jnp.mean(active_f),
    }
    return loss, metrics


def belief_loss_fn(
    belief_logits: jnp.ndarray,
    tenpai_logits: jnp.ndarray,
    belief_counts: jnp.ndarray,
    opp_tenpai: jnp.ndarray,
    cfg: LossConfig = LossConfig(),
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Invisible-count-weighted soft CE for tile ownership + 0.3 * tenpai BCE (fp32)."""
    counts = belief_counts.astype(jnp.float32)
    n_t = jnp.sum(counts, axis=-1)
    q_t = counts / jnp.maximum(n_t[..., None], 1.0)

    log_p = jax.nn.log_softmax(belief_logits.astype(jnp.float32), axis=-1)
    ce_t = -jnp.sum(q_t * log_p, axis=-1)

    num = jnp.sum(n_t * ce_t, axis=-1)
    den = jnp.maximum(jnp.sum(n_t, axis=-1), 1.0)
    ownership_ce = jnp.mean(num / den)

    tenpai_target = opp_tenpai.astype(jnp.float32)
    tenpai_bce = jnp.mean(
        optax.sigmoid_binary_cross_entropy(tenpai_logits.astype(jnp.float32), tenpai_target)
    )

    loss = ownership_ce + jnp.float32(cfg.tenpai_bce_weight) * tenpai_bce
    metrics = {
        "loss_belief": loss,
        "belief_ownership_ce": ownership_ce,
        "belief_tenpai_bce": tenpai_bce,
    }
    return loss, metrics


def dual_critic_loss_fn(
    student_rank_logits: jnp.ndarray,
    teacher_rank_logits: jnp.ndarray,
    final_rank: jnp.ndarray,
    lambda_d: jnp.ndarray | float,
) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Dual Critic loss with delayed Teacher -> Student distillation (fp32)."""
    y_rank = jax.nn.one_hot(final_rank.astype(jnp.int32), 4, dtype=jnp.float32)

    tea_log_p = jax.nn.log_softmax(teacher_rank_logits.astype(jnp.float32), axis=-1)
    stu_log_p = jax.nn.log_softmax(student_rank_logits.astype(jnp.float32), axis=-1)

    loss_teacher = -jnp.mean(jnp.sum(y_rank * tea_log_p, axis=-1))
    stu_ce_true = -jnp.mean(jnp.sum(y_rank * stu_log_p, axis=-1))

    p_teacher_sg = jax.lax.stop_gradient(jax.nn.softmax(teacher_rank_logits.astype(jnp.float32), axis=-1))
    stu_ce_distill = -jnp.mean(jnp.sum(p_teacher_sg * stu_log_p, axis=-1))

    lam = jnp.asarray(lambda_d, dtype=jnp.float32)
    loss_student = (1.0 - lam) * stu_ce_true + lam * stu_ce_distill

    metrics = {
        "loss_student": loss_student,
        "loss_teacher": loss_teacher,
        "student_rank_ce": stu_ce_true,
        "teacher_rank_ce": loss_teacher,
        "student_distill_ce": stu_ce_distill,
        "distill_lambda": lam,
    }
    return loss_student, loss_teacher, metrics


def compute_phase0_loss(
    outputs: Dict[str, jnp.ndarray],
    batch: Dict[str, jnp.ndarray],
    progress: jnp.ndarray | float,
    cfg: LossConfig = LossConfig(),
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Compute total Phase 0 multi-task loss:

        L_phase0 = 1.0 * L_policy + 0.8 * L_belief + 0.5 * L_student + 0.3 * L_teacher
    """
    l_pol, m_pol = policy_loss_fn(
        policy_logits=outputs["policy_logits"],
        action_id=batch["action_id"],
        legal_mask=batch["legal_mask"],
        cfg=cfg,
    )
    l_bel, m_bel = belief_loss_fn(
        belief_logits=outputs["belief_logits"],
        tenpai_logits=outputs["tenpai_logits"],
        belief_counts=batch["belief_counts"],
        opp_tenpai=batch["opp_tenpai"],
        cfg=cfg,
    )
    lam_d = distill_lambda_schedule(
        progress,
        start_frac=cfg.distill_start_frac,
        end_frac=cfg.distill_end_frac,
        max_lambda=cfg.distill_max_lambda,
    )
    l_stu, l_tea, m_val = dual_critic_loss_fn(
        student_rank_logits=outputs["student_rank_logits"],
        teacher_rank_logits=outputs["teacher_rank_logits"],
        final_rank=batch["final_rank"],
        lambda_d=lam_d,
    )

    l_tea_aux = jnp.float32(0.0)
    if "teacher_tenpai_logits" in outputs and float(cfg.teacher_tenpai_bce_weight) > 0.0:
        l_tea_aux = jnp.mean(
            optax.sigmoid_binary_cross_entropy(
                outputs["teacher_tenpai_logits"].astype(jnp.float32),
                batch["opp_tenpai"].astype(jnp.float32),
            )
        )

    total = (
        jnp.float32(cfg.policy_loss_weight) * l_pol
        + jnp.float32(cfg.belief_loss_weight) * l_bel
        + jnp.float32(cfg.student_value_loss_weight) * l_stu
        + jnp.float32(cfg.teacher_value_loss_weight)
        * (l_tea + jnp.float32(cfg.teacher_tenpai_bce_weight) * l_tea_aux)
    )

    metrics: Dict[str, jnp.ndarray] = {"loss_total": total, "teacher_tenpai_bce": l_tea_aux}
    metrics.update(m_pol)
    metrics.update(m_bel)
    metrics.update(m_val)
    return total, metrics


def compute_split_action_kl(
    online_logits: jnp.ndarray,
    anchor_logits: jnp.ndarray,
    legal_mask: jnp.ndarray,
    temperature: float = 1.0,
) -> Dict[str, jnp.ndarray]:
    """Phase 2 extension primitive: three-way split-action R-NaD KL divergence `KL(pi || pi_reg)`."""
    mask = legal_mask.astype(jnp.bool_)
    temp = jnp.float32(max(float(temperature), 1e-4))
    log_p = masked_log_softmax(online_logits, mask)
    p = masked_softmax(online_logits, mask)
    log_q = masked_log_softmax(anchor_logits / temp, mask)

    kl_per_step = jnp.maximum(jnp.sum(jnp.where(mask, p * (log_p - log_q), 0.0), axis=-1), 0.0)
    active = is_nontrivial_step(mask)
    cat = classify_decision_step(mask)

    def _masked_mean(sel: jnp.ndarray) -> jnp.ndarray:
        m = (active & sel).astype(jnp.float32)
        return jnp.sum(jnp.where(active & sel, kl_per_step, 0.0)) / jnp.maximum(jnp.sum(m), 1e-8)

    return {
        "kl_per_step": kl_per_step,
        "kl_discard": _masked_mean(cat == STEP_DISCARD),
        "kl_call": _masked_mean(cat == STEP_CALL),
        "kl_riichi": _masked_mean(cat == STEP_RIICHI),
    }
