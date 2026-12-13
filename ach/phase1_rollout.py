"""Pure-JAX zero-recompile on-policy rollout engine, Simplex TD(lambda), and GAE probe for Phase 1.

TPU v5e-1 (15.75 GB HBM, bf16 MXU) engineering principles:
1. Outer `jax.lax.scan` over `T` steps + inner `jax.vmap(env.step)` + single batched
   `SovereignNextNet.apply` (bf16 activations, fp32 params/softmax/sampling) + scalar-gated
   `_batch_auto_reset` (`lax.cond(jnp.any(done), ...)`). NEVER puts `lax.cond` inside `vmap`,
   preventing MahJax's 22 MiB Yaku/Shanten tables from replicating per lane (CompileTimeHbmOom).
2. Compact trajectory storage (`spatial_obs: float16`, `event_tokens: int8`, `priv_*: uint8`)
   keeps a `(T=256, E=64)` rollout buffer under ~145 MB on HBM.
3. Exact 4-seat temporal alignment in both Rao-Blackwell Simplex TD(lambda) targets and
   empty-run sparse-reward GAE (`gamma=1.0`, `w_pt=[1.0, 0.5, 0.0, -1.5]`), guaranteeing
   zero cross-seat leakage, zero self-target leakage, and zero potential-shaping double counting.
4. Opponent network weights are passed strictly as JAX PyTree arguments (never closed over),
   enabling zero-recompile PFSP opponent switching for Phase 2.
"""

from __future__ import annotations

import time
from dataclasses import replace
from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import mahjax
from ach.config import ModelConfig
from ach.evaluation import _is_compile_oom
from ach.features import encode_full_phase0_step, encode_public_obs
from ach.losses import NEG_INF, masked_log_softmax
from ach.model import SovereignNextNet
from ach.phase1_config import (
    NORMALIZED_7D_POINTS,
    MacroPhiConfig,
    RolloutConfig,
    WarmupTrainConfig,
)
from ach.phase1_macro_phi import encode_macro_features_from_state, predict_macro_phi_probs
from mahjax.common.action import Action
from mahjax.common.shanten import Shanten
from mahjax.mahjong_4p.constants import NUM_PLAYERS
from mahjong_rl.features.obs_2d import clean_auto_reset_state


def compute_all_seat_ranks(scores: jnp.ndarray, init_wind: jnp.ndarray) -> jnp.ndarray:
    """Compute final rank index `0=1st..3=4th` for all 4 absolute seats `(..., 4)` int32."""
    sc = jnp.asarray(scores, dtype=jnp.int32)
    iw = jnp.asarray(init_wind, dtype=jnp.int32)
    ahead = (sc[..., None, :] > sc[..., :, None]) | (
        (sc[..., None, :] == sc[..., :, None]) & (iw[..., None, :] < iw[..., :, None])
    )
    return jnp.sum(ahead, axis=-1, dtype=jnp.int32)


def compute_alpha_rb(
    round_num: jnp.ndarray,
    *,
    alpha_east: float = 0.30,
    alpha_south13: float = 0.15,
    alpha_south4: float = 0.0,
) -> jnp.ndarray:
    """Round-scheduled Rao-Blackwell blend weight `alpha_rb` (East 0.30, South1-3 0.15, South4 0.0)."""
    r = jnp.asarray(round_num, dtype=jnp.int32)
    return jnp.where(
        r >= 7,
        jnp.float32(alpha_south4),
        jnp.where(r >= 4, jnp.float32(alpha_south13), jnp.float32(alpha_east)),
    )


def compute_simplex_td_lambda_targets(
    teacher_prob: jnp.ndarray,  # [T, B, 4] stop-gradient Teacher rank probs
    final_rank_oh: jnp.ndarray,  # [T, B, 4] terminal hanchan rank one-hot
    macro_phi_prob: jnp.ndarray,  # [T, B, 4] frozen MacroPhi distribution at next kyoku start
    done_hanchan: jnp.ndarray,  # [T, B] bool
    done_kyoku: jnp.ndarray,  # [T, B] bool
    alpha_rb: jnp.ndarray,  # [T, B] float32
    last_teacher_prob: jnp.ndarray,  # [B, 4] bootstrap distribution at T
    lambda_v: float = 0.95,
) -> jnp.ndarray:
    """Single-stream Simplex TD(lambda) with kyoku-boundary Rao-Blackwell blending.

    Matches the specification in `docs/ach_arch_phase1.md` Section 3.3 verbatim:
    all outputs remain strictly inside the 4-simplex Delta^4.
    """
    teacher_sg = jax.lax.stop_gradient(teacher_prob.astype(jnp.float32))
    init_carry = jax.lax.stop_gradient(last_teacher_prob.astype(jnp.float32))
    lam = jnp.float32(lambda_v)

    def _step(next_target, inputs):
        tea_p, y_oh, phi_p, d_han, d_kyo, a_rb = inputs
        intra_target = (1.0 - lam) * tea_p + lam * next_target
        kyoku_blend = (1.0 - a_rb[:, None]) * next_target + a_rb[:, None] * phi_p
        target_t = jnp.where(
            d_han[:, None],
            y_oh,
            jnp.where(d_kyo[:, None], kyoku_blend, intra_target),
        )
        return target_t, target_t

    _, targets = jax.lax.scan(
        _step,
        init=init_carry,
        xs=(
            teacher_sg,
            final_rank_oh.astype(jnp.float32),
            macro_phi_prob.astype(jnp.float32),
            done_hanchan.astype(jnp.bool_),
            done_kyoku.astype(jnp.bool_),
            alpha_rb.astype(jnp.float32),
        ),
        reverse=True,
    )
    return jax.lax.stop_gradient(targets)


def compute_simplex_td_lambda_targets_4seat(
    teacher_prob: jnp.ndarray,  # [T, E, 4] Teacher rank probs for acting seat cp[t, e]
    current_player: jnp.ndarray,  # [T, E] int32 acting seat in 0..3
    final_rank_all_oh: jnp.ndarray,  # [T, E, 4, 4] all-4-seat final rank one-hot at done_hanchan
    macro_phi_all: jnp.ndarray,  # [T, E, 4, 4] all-4-seat MacroPhi at post-transition state
    done_hanchan: jnp.ndarray,  # [T, E] bool
    done_kyoku: jnp.ndarray,  # [T, E] bool
    alpha_rb: jnp.ndarray,  # [T, E] float32
    last_prob_all: jnp.ndarray,  # [E, 4, 4] bootstrap distribution for all 4 seats at T
    lambda_v: float = 0.95,
    decision_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """4-seat temporally-aligned Rao-Blackwell Simplex TD(lambda) targets `[T, E, 4]`.

    Separates each absolute seat `s in 0..3` in the reverse carry so seat `s` NEVER
    bootstraps from another seat's rank distribution and NEVER leaks `teacher_prob[t]`
    into its own target `target[t]`:
    - On `done_hanchan[t]`: all 4 seats reset to `final_rank_all_oh[t]`.
    - On `done_kyoku[t]` (mid-hanchan): all 4 seats Rao-Blackwell blend
      `(1 - alpha_rb) * carry + alpha_rb * macro_phi_all[t]`.
    - Target for acting seat `cp[t]` is `post_step_all[cp[t]]` (exact terminal / kyoku
      blend / TD(lambda) return from seat `cp`'s next turn).
    - Seat `cp[t]`'s carry passed to earlier turns in the same kyoku becomes
      `(1 - lambda_v) * sg(teacher_prob[t]) + lambda_v * target_t`.
    Every output vector is strictly a convex combination of simplex vectors (in Delta^4).
    """
    teacher_sg = jax.lax.stop_gradient(teacher_prob.astype(jnp.float32))
    init_carry = jax.lax.stop_gradient(last_prob_all.astype(jnp.float32))  # (E, 4, 4)
    lam = jnp.float32(lambda_v)
    num_envs = teacher_sg.shape[1]
    env_idx = jnp.arange(num_envs, dtype=jnp.int32)

    def _step(carry_all, inputs):
        tea_p, cp, y_all, phi_all, d_han, d_kyo, a_rb, valid = inputs
        # Transition boundary updates apply simultaneously to all 4 seats.
        kyoku_blend_all = (1.0 - a_rb[:, None, None]) * carry_all + a_rb[:, None, None] * phi_all
        post_all = jnp.where(
            d_han[:, None, None],
            y_all,
            jnp.where(d_kyo[:, None, None], kyoku_blend_all, carry_all),
        )
        # Acting seat reads its exact future target from `post_all` (zero self-leakage).
        target_t = post_all[env_idx, cp, :]  # (E, 4)
        # For earlier turns of seat `cp`, blend `tea_p` at step `t` with `target_t`.
        prev_carry_cp = (1.0 - lam) * tea_p + lam * target_t  # (E, 4)
        next_carry_all = post_all.at[env_idx, cp, :].set(
            jnp.where(valid[:, None], prev_carry_cp, post_all[env_idx, cp])
        )
        return next_carry_all, target_t

    _, targets = jax.lax.scan(
        _step,
        init=init_carry,
        xs=(
            teacher_sg,
            current_player.astype(jnp.int32),
            final_rank_all_oh.astype(jnp.float32),
            macro_phi_all.astype(jnp.float32),
            done_hanchan.astype(jnp.bool_),
            done_kyoku.astype(jnp.bool_),
            alpha_rb.astype(jnp.float32),
            jnp.ones_like(current_player, jnp.bool_) if decision_mask is None else decision_mask,
        ),
        reverse=True,
    )
    return jax.lax.stop_gradient(targets)


def compute_4seat_sparse_gae(
    v_student: jnp.ndarray,  # [T, E] expected normalized pt for acting seat cp[t, e]
    current_player: jnp.ndarray,  # [T, E] int32
    final_rank_all_oh: jnp.ndarray,  # [T, E, 4, 4] all-4-seat terminal rank one-hot
    done_hanchan: jnp.ndarray,  # [T, E] bool
    last_v_all: jnp.ndarray,  # [E, 4] bootstrap V at T for all 4 seats
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.96,
    rank_points: Sequence[float] = NORMALIZED_7D_POINTS,
    decision_mask: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute strictly sparse-reward 4-seat GAE `(advantages [T, E], returns [T, E])`.

    Guarantees:
    - Strictly sparse terminal reward: `r_t = 0` on all mid-hanchan steps,
      `r_T = w_pt[final_rank]` on `done_hanchan`. Zero potential-shaping double counting.
    - `gamma = 1.0` default: no artificial horizon discounting across a fixed-length hanchan.
    - Exact 4-seat alignment: each seat's `delta_t = r_t + gamma * V(s_{next,seat}) - V(s_t)`.
    """
    v_sg = jax.lax.stop_gradient(v_student.astype(jnp.float32))
    w_pt = jnp.asarray(rank_points, dtype=jnp.float32)  # (4,)
    term_r_all = jnp.einsum("tesr,r->tes", final_rank_all_oh.astype(jnp.float32), w_pt)  # (T, E, 4)

    g = jnp.float32(gamma)
    lam = jnp.float32(gae_lambda)
    num_envs = v_sg.shape[1]
    env_idx = jnp.arange(num_envs, dtype=jnp.int32)

    init_v = jax.lax.stop_gradient(last_v_all.astype(jnp.float32))  # (E, 4)
    init_gae = jnp.zeros((num_envs, NUM_PLAYERS), dtype=jnp.float32)
    init_r = jnp.zeros((num_envs, NUM_PLAYERS), dtype=jnp.float32)

    def _step(carry, inputs):
        carry_v, carry_gae, carry_r = carry
        v_t, cp, r_term_all, d_han, valid = inputs
        z = jnp.zeros_like(carry_v)
        post_v = jnp.where(d_han[:, None], z, carry_v)
        post_gae = jnp.where(d_han[:, None], z, carry_gae)
        post_r = jnp.where(d_han[:, None], r_term_all, carry_r)

        r_cp = post_r[env_idx, cp]
        v_next_cp = post_v[env_idx, cp]
        gae_next_cp = post_gae[env_idx, cp]

        delta_t = r_cp + g * v_next_cp - v_t
        adv_t = delta_t + g * lam * gae_next_cp

        next_v = post_v.at[env_idx, cp].set(jnp.where(valid, v_t, post_v[env_idx, cp]))
        next_gae = post_gae.at[env_idx, cp].set(jnp.where(valid, adv_t, post_gae[env_idx, cp]))
        next_r = post_r.at[env_idx, cp].set(jnp.where(valid, 0.0, post_r[env_idx, cp]))
        return (next_v, next_gae, next_r), adv_t

    _, adv = jax.lax.scan(
        _step,
        init=(init_v, init_gae, init_r),
        xs=(
            v_sg,
            current_player.astype(jnp.int32),
            term_r_all,
            done_hanchan.astype(jnp.bool_),
            jnp.ones_like(current_player, jnp.bool_) if decision_mask is None else decision_mask,
        ),
        reverse=True,
    )
    returns = adv + v_sg
    return jax.lax.stop_gradient(adv), jax.lax.stop_gradient(returns)


def tag_deal_in_steps_4seat(
    current_player: jnp.ndarray,  # [T, E] int32
    deal_in_seat: jnp.ndarray,  # [T, E] int32 (-1 if no RON on step t, else 0..3)
    done_hanchan: jnp.ndarray,  # [T, E] bool
) -> jnp.ndarray:
    """Attribute each RON deal-in event back to the dealing-in seat's exact discard step `[T, E]`."""
    num_envs = current_player.shape[1]
    env_idx = jnp.arange(num_envs, dtype=jnp.int32)
    seat_arange = jnp.arange(NUM_PLAYERS, dtype=jnp.int32)[None, :]
    init_pending = jnp.zeros((num_envs, NUM_PLAYERS), dtype=jnp.bool_)

    def _step(pending, inputs):
        cp, di_seat, d_han = inputs
        # Clear pending flags across hanchan boundaries before applying this step's RON.
        pending_now = jnp.where(d_han[:, None], jnp.zeros_like(pending), pending)
        has_di = di_seat >= 0
        new_di_mask = has_di[:, None] & (seat_arange == di_seat[:, None])
        # A seat's own discard step is strictly earlier than the opponent's RON step,
        # so check whether `cp` is already pending a deal-in from a later RON.
        is_di_step = pending_now[env_idx, cp]
        next_pending = pending_now.at[env_idx, cp].set(jnp.bool_(False)) | new_di_mask
        return next_pending, is_di_step

    _, is_deal_in = jax.lax.scan(
        _step,
        init=init_pending,
        xs=(
            current_player.astype(jnp.int32),
            deal_in_seat.astype(jnp.int32),
            done_hanchan.astype(jnp.bool_),
        ),
        reverse=True,
    )
    return is_deal_in


def _pearson_corr_np(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64).reshape(-1)
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    if xf.size < 2:
        return 0.0
    xs = xf - np.mean(xf)
    ys = yf - np.mean(yf)
    denom = float(np.sqrt(np.sum(xs * xs) * np.sum(ys * ys)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(xs * ys) / denom)


def evaluate_sparse_gae_probe(
    rollout: Dict[str, Any],
    student_probs: jnp.ndarray,  # [T, E, 4]
    last_student_v_all: jnp.ndarray,  # [E, 4]
    warmup_cfg: WarmupTrainConfig = WarmupTrainConfig(),
) -> Dict[str, float]:
    """Run Dimension 5 empty-run sparse-reward GAE probe (zero policy update)."""
    w_pt = jnp.asarray(warmup_cfg.gae_rank_points, dtype=jnp.float32)
    v_stu = jnp.sum(student_probs.astype(jnp.float32) * w_pt[None, None, :], axis=-1)  # (T, E)

    adv, returns = compute_4seat_sparse_gae(
        v_student=v_stu,
        current_player=rollout["current_player"],
        final_rank_all_oh=rollout["final_rank_all_oh"],
        done_hanchan=rollout["done_hanchan"],
        last_v_all=last_student_v_all,
        gamma=warmup_cfg.gae_gamma,
        gae_lambda=warmup_cfg.gae_lambda,
        rank_points=warmup_cfg.gae_rank_points,
        decision_mask=(
            rollout.get("valid_step", jnp.ones_like(rollout["done_hanchan"]))
            & rollout.get("nontrivial", jnp.ones_like(rollout["done_hanchan"]))
        ),
    )
    # A later third RON voids earlier RON declarations in the same kyoku.
    triple = rollout.get("triple_ron", jnp.zeros_like(rollout["done_hanchan"]))

    def _voided(carry, inputs):
        d_kyo, abort = inputs
        flag = jnp.where(d_kyo, False, carry) | abort
        return flag, flag

    _, voided = jax.lax.scan(
        _voided,
        jnp.zeros(triple.shape[1:], jnp.bool_),
        (rollout.get("done_kyoku", rollout["done_hanchan"]), triple),
        reverse=True,
    )
    is_di = tag_deal_in_steps_4seat(
        rollout["current_player"],
        jnp.where(voided, -1, rollout["deal_in_seat"]),
        rollout["done_hanchan"],
    )

    adv_np = np.asarray(jax.device_get(adv), dtype=np.float64)
    ret_np = np.asarray(jax.device_get(returns), dtype=np.float64)
    win_np = np.asarray(jax.device_get(rollout["is_win_actor"] & ~voided), dtype=bool)
    di_np = np.asarray(jax.device_get(is_di), dtype=bool)

    mask = np.array(jax.device_get(rollout.get("valid_step", jnp.ones_like(rollout["done_hanchan"]))), bool, copy=True)
    mask &= np.asarray(jax.device_get(rollout.get("nontrivial", jnp.ones_like(rollout["done_hanchan"]))), bool)

    adv_m = adv_np[mask]
    win_m = win_np[mask]
    di_m = di_np[mask]
    win_corr = _pearson_corr_np(adv_m, win_m.astype(np.float64))
    di_corr = _pearson_corr_np(adv_m, di_m.astype(np.float64))
    win_mean = float(np.mean(adv_m[win_m])) if np.any(win_m) else float("nan")
    di_mean = float(np.mean(adv_m[di_m])) if np.any(di_m) else float("nan")

    return {
        "gae_adv_mean": float(np.mean(adv_m)),
        "gae_adv_std": float(np.std(adv_m)),
        "gae_return_mean": float(np.mean(ret_np[mask])),
        "gae_win_corr": float(win_corr),
        "gae_deal_in_corr": float(di_corr),
        "gae_win_adv_mean": float(win_mean),
        "gae_deal_in_adv_mean": float(di_mean),
        "gae_num_completed_steps": float(np.sum(mask)),
        "gae_num_win_steps": float(np.sum(win_m)),
        "gae_num_deal_in_steps": float(np.sum(di_m)),
    }


def _batch_auto_reset(
    env: Any,
    states: Any,
    done: jnp.ndarray,
    reset_keys: jnp.ndarray,
    mode: str = "gated",
) -> Any:
    """Reset only completed lanes without putting `lax.cond` inside `vmap`."""

    def _do_reset(_):
        fresh = jax.vmap(env.init)(reset_keys)
        return jax.tree_util.tree_map(
            lambda new, old: jnp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), new, old),
            fresh,
            states,
        )

    if mode == "gated":
        return jax.lax.cond(jnp.any(done), _do_reset, lambda _: states, operand=None)
    return _do_reset(None)


def desync_hanchan_envs(
    env: Any,
    env_state: Any,
    rng_key: jax.Array,
    *,
    max_stagger_steps: int = 240,
    reset_mode: str = "gated",
) -> Tuple[Any, jax.Array]:
    """Stagger parallel hanchan environments across East-1..South-4 before training.

    Prevents all `E` lanes from being synchronized in East-1 during early updates.
    Uses lightweight `mahjax.rule_based_player` inside a compiled `lax.scan`.
    """
    num_envs = int(env_state.current_player.shape[0])
    if num_envs <= 1 or max_stagger_steps <= 0:
        return env_state, rng_key

    rng_key, k_targets, k_run = jax.random.split(rng_key, 3)
    target_steps = jnp.linspace(0, max_stagger_steps, num_envs, dtype=jnp.int32)
    target_steps = jax.random.permutation(k_targets, target_steps)

    @jax.jit
    def _run_stagger(init_st, targets, key):
        def _body(carry, step_i):
            st, k = carry
            k, k_a, k_s, k_r = jax.random.split(k, 4)
            active = step_i < targets
            act_ks = jax.random.split(k_a, num_envs)
            acts = jax.vmap(mahjax.rule_based_player)(st, act_ks).astype(jnp.int32)
            step_ks = jax.random.split(k_s, num_envs)
            raw_next = jax.vmap(env.step)(st, acts, step_ks)
            done = raw_next.terminated | raw_next.truncated
            reset_ks = jax.random.split(k_r, num_envs)
            reset_next = _batch_auto_reset(env, raw_next, done, reset_ks, mode=reset_mode)
            out_st = jax.tree_util.tree_map(
                lambda new, old: jnp.where(active.reshape((-1,) + (1,) * (old.ndim - 1)), new, old),
                reset_next,
                st,
            )
            return (out_st, k), None

        (final_st, final_k), _ = jax.lax.scan(
            _body, (init_st, key), jnp.arange(int(max_stagger_steps), dtype=jnp.int32)
        )
        return final_st, final_k

    return _run_stagger(env_state, target_steps, k_run)


@lru_cache(maxsize=8)
def build_phase1_selfplay_rollout_fn(  # noqa: C901 - static scan/cache/bootstrap modes
    model_cfg: ModelConfig,
    rollout_cfg: RolloutConfig,
    macro_phi_cfg: MacroPhiConfig,
    *,
    num_envs: Optional[int] = None,
    rollout_steps: Optional[int] = None,
    return_training_obs: bool = True,
    auto_reset: bool = True,
    with_opponents: bool = False,
    retain_critic_cache: bool = False,
) -> Callable[[Any, jax.Array, Any, Any], Tuple[Any, jax.Array, Dict[str, jnp.ndarray]]]:
    """Build a single-compile `@jax.jit` rollout function for `4x BC` Phase 1 collection.

    Arguments to the returned compiled function:
      `(env_state, rng_key, model_params, macro_phi_params)`
    All weights are passed as JAX PyTree arguments (zero closures -> zero recompilation).
    """
    model = SovereignNextNet(cfg=model_cfg)
    env = mahjax.make(
        "red_4p",
        round_mode="half",
        observe_type="dict",
        round_end="auto",
        auto_skip_forced=rollout_cfg.auto_skip_forced,
    )
    e_size = int(rollout_cfg.num_envs if num_envs is None else num_envs)
    t_steps = int(rollout_cfg.rollout_steps if rollout_steps is None else rollout_steps)
    temp = jnp.float32(max(float(rollout_cfg.temperature), 1e-4))
    reset_mode = str(rollout_cfg.reset_mode)

    @jax.jit
    def _rollout(  # noqa: C901 - static collection/cache/bootstrap modes
        env_state: Any,
        rng_key: jax.Array,
        model_params: Any,
        macro_phi_params: Any,
        opp_params: Any = None,
        learner_seats: Any = None,
    ) -> Tuple[Any, jax.Array, Dict[str, jnp.ndarray]]:
        def _scan_step(carry, _):
            st, k = carry
            k, k_act, k_step, k_reset = jax.random.split(k, 4)

            clean_st = jax.vmap(clean_auto_reset_state)(st)
            enc = jax.vmap(lambda s: encode_full_phase0_step(s, compute_tenpai=not rollout_cfg.defer_teacher))(clean_st)
            # Phase 0 learns from compact fp16 shards. Match that exact public
            # input representation in online collection and critic updates.
            enc["spatial_obs"] = enc["spatial_obs"].astype(jnp.float16).astype(jnp.float32)
            cp = clean_st.current_player.astype(jnp.int32)  # (E,)

            private_inputs = (
                {}
                if rollout_cfg.defer_teacher
                else {
                    "priv_opp_hands": enc["priv_opp_hands"],
                    "priv_opp_red": enc["priv_opp_red"],
                    "priv_live_wall": enc["priv_live_wall"],
                }
            )
            out = model.apply(
                model_params,
                spatial_obs=enc["spatial_obs"],
                event_tokens=enc["event_tokens"],
                event_mask=enc["event_mask"],
                return_critic_cache=retain_critic_cache and not rollout_cfg.defer_teacher,
                policy_and_backbone_only=rollout_cfg.defer_teacher,
                **private_inputs,
            )
            pol_logits = out["policy_logits"].astype(jnp.float32)
            if with_opponents:
                opp_logits = model.apply(
                    opp_params,
                    spatial_obs=enc["spatial_obs"],
                    event_tokens=enc["event_tokens"],
                    event_mask=enc["event_mask"],
                    policy_and_backbone_only=True,
                )["policy_logits"]
                pol_logits = jnp.where((cp == learner_seats)[:, None], pol_logits, opp_logits)
            pol_logits = pol_logits / temp
            legal = enc["legal_mask"]
            log_probs = masked_log_softmax(pol_logits, legal)
            masked_logits = jnp.where(legal, pol_logits, NEG_INF)

            act_keys = jax.random.split(k_act, e_size)
            acts = jax.vmap(jax.random.categorical)(act_keys, masked_logits).astype(jnp.int32)
            chosen_logp = log_probs[jnp.arange(e_size, dtype=jnp.int32), acts]

            tea_prob = (
                jnp.full((e_size, 4), 0.25, jnp.float32)
                if rollout_cfg.defer_teacher
                else jax.nn.softmax(out["teacher_rank_logits"].astype(jnp.float32), axis=-1)
            )
            stu_prob = (
                jnp.full((e_size, 4), 0.25, jnp.float32)
                if rollout_cfg.defer_teacher
                else jax.nn.softmax(out["student_rank_logits"].astype(jnp.float32), axis=-1)
            )

            step_keys = jax.random.split(k_step, e_size)
            raw_next = jax.vmap(env.step)(st, acts, step_keys)
            was_done = st.terminated | st.truncated
            valid_step = ~was_done if not auto_reset else jnp.ones((e_size,), dtype=jnp.bool_)
            done_han = (raw_next.terminated & valid_step).astype(jnp.bool_)
            truncated = raw_next.truncated & valid_step
            if not auto_reset:
                raw_next = jax.tree_util.tree_map(
                    lambda old, new: jnp.where(was_done.reshape((-1,) + (1,) * (old.ndim - 1)), old, new), st, raw_next
                )

            done_kyo = (
                (raw_next.round_state.round != st.round_state.round)
                | (raw_next.round_state.honba != st.round_state.honba)
                | (raw_next.round_state.round_step < st.round_state.round_step)
                | done_han
            ).astype(jnp.bool_)
            # Engine steps include deterministic actions internally skipped by
            # env.step; keep separate from sampled decisions for honest timing.
            engine_steps = jnp.where(valid_step, raw_next.step_count - st.step_count, 0)

            # Final ranks for ALL 4 seats from pre-reset `raw_next` (valid at `done_han`).
            ranks_all = compute_all_seat_ranks(raw_next.round_state.score, raw_next.round_state.init_wind)  # (E, 4)
            final_rank_all_oh = jax.nn.one_hot(ranks_all, NUM_PLAYERS, dtype=jnp.uint8)  # (E, 4, 4)

            # Macro-table potential p_Phi(M_{k+1}) for ALL 4 seats at post-transition state.
            def _boundary_macro(_):
                feats = jax.vmap(encode_macro_features_from_state)(raw_next)
                return predict_macro_phi_probs(macro_phi_params, feats, cfg=macro_phi_cfg)

            macro_phi_all = jax.lax.cond(
                jnp.any(done_kyo & ~done_han),
                _boundary_macro,
                lambda _: jnp.full((e_size, 4, 4), 0.25, jnp.float32),
                None,
            )

            # Win & deal-in indicators for GAE probe diagnostics (triple-ron and
            # held terminal lanes excluded so padded steps never void real rounds).
            is_ron = valid_step & (acts == Action.RON)
            is_triple_ron = is_ron & (jnp.sum(st.pending_winners.astype(jnp.int32), axis=-1) >= 2)
            is_valid_ron = is_ron & ~is_triple_ron
            is_win_actor = (valid_step & ((acts == Action.TSUMO) | is_valid_ron)).astype(jnp.bool_)
            deal_in_seat = jnp.where(is_valid_ron, st.round_state.last_player.astype(jnp.int32), jnp.int32(-1)).astype(
                jnp.int8
            )

            reset_keys = jax.random.split(k_reset, e_size)
            next_st = (
                _batch_auto_reset(env, raw_next, done_han | truncated, reset_keys, mode=reset_mode)
                if auto_reset
                else raw_next
            )

            macro_table_before = jax.vmap(encode_macro_features_from_state)(clean_st)
            item: Dict[str, jnp.ndarray] = {
                "valid_step": valid_step,
                "engine_steps": engine_steps.astype(jnp.int32),
                "truncated": truncated,
                "nontrivial": jnp.sum(legal, axis=-1) > 1,
                "current_player": cp.astype(jnp.int8),
                "action": acts.astype(jnp.int8),
                "logp": chosen_logp.astype(jnp.float32),
                "teacher_prob": tea_prob.astype(jnp.float32),
                "student_prob": stu_prob.astype(jnp.float32),
                "macro_phi_all": macro_phi_all.astype(jnp.float32),
                "final_rank_all_oh": final_rank_all_oh,
                "done_hanchan": done_han,
                "done_kyoku": done_kyo,
                "round_num": enc["round_num"].astype(jnp.int8),
                "macro_before": macro_table_before[jnp.arange(e_size), cp],
                "macro_table_before": macro_table_before,
                "opening_step": clean_st.round_state.round_step == 0,
                "is_win_actor": is_win_actor,
                "triple_ron": is_triple_ron,
                "deal_in_seat": deal_in_seat,
                "opp_meld_counts": enc["opp_meld_counts"],
            }
            if rollout_cfg.defer_teacher or retain_critic_cache:
                if not rollout_cfg.defer_teacher:
                    item["critic_student_input"] = out["critic_student_input"]
                item["critic_h_pub"] = out["h_pub"]
                item["critic_h_spatial"] = out["critic_h_spatial"]
                item["critic_public_spatial"] = out["critic_public_spatial"]
                for key in ("priv_opp_hands", "priv_opp_red", "priv_live_wall", "opp_tenpai"):
                    item[key] = enc[key].astype(jnp.uint8)
            if return_training_obs:
                item["spatial_obs"] = enc["spatial_obs"].astype(jnp.float16)
                item["event_tokens"] = enc["event_tokens"].astype(jnp.int8)
                item["event_mask"] = enc["event_mask"].astype(jnp.bool_)
                item["priv_opp_hands"] = enc["priv_opp_hands"].astype(jnp.uint8)
                item["priv_opp_red"] = enc["priv_opp_red"].astype(jnp.uint8)
                item["priv_live_wall"] = enc["priv_live_wall"].astype(jnp.uint8)
                item["opp_tenpai"] = enc["opp_tenpai"].astype(jnp.uint8)
            return (next_st, k), item

        (final_st, final_k), traj = jax.lax.scan(_scan_step, (env_state, rng_key), None, length=t_steps)

        if rollout_cfg.defer_teacher:
            # Restore exact cached activation shapes, evaluate only critic modules
            # in large batches, and discard caches for ordinary validation calls.
            batch = 512
            n = t_steps * e_size
            padded = ((n + batch - 1) // batch) * batch
            cache_keys = (
                "critic_h_pub",
                "critic_h_spatial",
                "critic_public_spatial",
                "priv_opp_hands",
                "priv_opp_red",
                "priv_live_wall",
                "opp_meld_counts",
            )
            flat = {}
            for key in cache_keys:
                x = traj[key].reshape((n,) + traj[key].shape[2:])
                if padded > n:
                    x = jnp.pad(x, [(0, padded - n)] + [(0, 0)] * (x.ndim - 1))
                flat[key] = x.reshape((padded // batch, batch) + x.shape[1:])

            def _single_hand_shanten(h):
                raw_normal = Shanten.normal(h)
                raw_closed = jnp.minimum(
                    raw_normal,
                    jnp.minimum(Shanten.seven_pairs(h), Shanten.thirteen_orphan(h)),
                )
                return raw_normal - 1, raw_closed - 1

            def _critic_batch(_, x):
                public = model.apply(
                    model_params,
                    h_pub=x["critic_h_pub"],
                    h_spatial=x["critic_h_spatial"],
                    method=model.public_critic_from_backbone,
                )
                out = model.apply(
                    model_params,
                    student_input=None,
                    h_pub=x["critic_h_pub"],
                    h_spatial=x["critic_h_spatial"],
                    public_spatial=x["critic_public_spatial"],
                    priv_opp_hands=x["priv_opp_hands"],
                    priv_opp_red=x["priv_opp_red"],
                    priv_live_wall=x["priv_live_wall"],
                    include_student=False,
                    method=model.critic_from_cache,
                )
                counts = jnp.sum(x["priv_opp_hands"], axis=-1).astype(jnp.int32)
                flattened = counts.reshape(-1, 34)
                normal, closed = jax.vmap(_single_hand_shanten)(flattened)
                normal = normal.reshape(-1, 3)
                closed = closed.reshape(-1, 3)
                tp = (jnp.where(x["opp_meld_counts"] > 0, normal, closed) == 0).astype(jnp.uint8)
                tea_p = jax.nn.softmax(out["teacher_rank_logits"].astype(jnp.float32), axis=-1)
                stu_p = jax.nn.softmax(public["student_rank_logits"].astype(jnp.float32), axis=-1)
                if retain_critic_cache:
                    return None, (tea_p, tp, public["critic_student_input"], stu_p)
                return None, (tea_p, tp, stu_p)

            _, batch_outs = jax.lax.scan(_critic_batch, None, flat)
            if retain_critic_cache:
                teacher_batches, tenpai_batches, student_inputs, student_batches = batch_outs
                traj["critic_student_input"] = student_inputs.reshape((padded,) + student_inputs.shape[2:])[:n].reshape(
                    (t_steps, e_size) + student_inputs.shape[2:]
                )
            else:
                teacher_batches, tenpai_batches, student_batches = batch_outs
            traj["teacher_prob"] = teacher_batches.reshape(-1, 4)[:n].reshape(t_steps, e_size, 4)
            traj["opp_tenpai"] = tenpai_batches.reshape(-1, 3)[:n].reshape(t_steps, e_size, 3)
            traj["student_prob"] = student_batches.reshape(-1, 4)[:n].reshape(t_steps, e_size, 4)
        if not retain_critic_cache:
            for key in list(traj):
                if key.startswith("critic_"):
                    del traj[key]
            if not return_training_obs:
                for key in ("priv_opp_hands", "priv_opp_red", "priv_live_wall", "opp_tenpai"):
                    traj.pop(key, None)

        # Tail continuation is used only by truncated-rollout callers (`auto_reset=True`).
        # Skip tracing/compiling `_tail_body` completely when `auto_reset=False`,
        # avoiding a duplicate compiled env.step + full-model graph on TPU.
        initial_done = final_st.terminated[:, None]
        initial_ranks = compute_all_seat_ranks(final_st.round_state.score, final_st.round_state.init_wind)
        initial_probs = jnp.where(initial_done[:, :, None], jax.nn.one_hot(initial_ranks, 4), 0.25)
        if auto_reset:
            def _tail_cond(carry):
                _, _, _, _, known, steps = carry
                return jnp.any(~known) & (steps < rollout_cfg.bootstrap_max_steps)

            def _tail_body(carry):
                st, key, tea_all, stu_all, known, steps = carry
                key, ka, ks = jax.random.split(key, 3)
                enc = jax.vmap(encode_full_phase0_step)(jax.vmap(clean_auto_reset_state)(st))
                enc["spatial_obs"] = enc["spatial_obs"].astype(jnp.float16).astype(jnp.float32)
                cp = st.current_player.astype(jnp.int32)
                idx = jnp.arange(e_size)
                out = model.apply(
                    model_params,
                    spatial_obs=enc["spatial_obs"],
                    event_tokens=enc["event_tokens"],
                    event_mask=enc["event_mask"],
                    priv_opp_hands=enc["priv_opp_hands"],
                    priv_opp_red=enc["priv_opp_red"],
                    priv_live_wall=enc["priv_live_wall"],
                )
                tea = jax.nn.softmax(out["teacher_rank_logits"].astype(jnp.float32), axis=-1)
                stu = jax.nn.softmax(out["student_rank_logits"].astype(jnp.float32), axis=-1)
                decision = jnp.sum(enc["legal_mask"], axis=-1) > 1
                take = ~known[idx, cp] & decision & ~st.terminated & ~st.truncated
                tea_all = tea_all.at[idx, cp].set(jnp.where(take[:, None], tea, tea_all[idx, cp]))
                stu_all = stu_all.at[idx, cp].set(jnp.where(take[:, None], stu, stu_all[idx, cp]))
                known = known.at[idx, cp].set(known[idx, cp] | take)
                logits = out["policy_logits"].astype(jnp.float32)
                if with_opponents:
                    opp_logits = model.apply(
                        opp_params,
                        spatial_obs=enc["spatial_obs"],
                        event_tokens=enc["event_tokens"],
                        event_mask=enc["event_mask"],
                        policy_and_backbone_only=True,
                    )["policy_logits"]
                    logits = jnp.where((cp == learner_seats)[:, None], logits, opp_logits)
                acts = jax.vmap(jax.random.categorical)(
                    jax.random.split(ka, e_size), jnp.where(enc["legal_mask"], logits / temp, NEG_INF)
                ).astype(jnp.int32)
                nxt = jax.vmap(env.step)(st, acts, jax.random.split(ks, e_size))
                ranks = compute_all_seat_ranks(nxt.round_state.score, nxt.round_state.init_wind)
                terminal = nxt.terminated[:, None] & ~known
                oh = jax.nn.one_hot(ranks, 4, dtype=jnp.float32)
                tea_all = jnp.where(terminal[:, :, None], oh, tea_all)
                stu_all = jnp.where(terminal[:, :, None], oh, stu_all)
                known |= terminal
                return nxt, key, tea_all, stu_all, known, steps + 1

            initial_known = jnp.broadcast_to(initial_done, (e_size, 4))
            _, _, tea_all, stu_all, known, _ = jax.lax.while_loop(
                _tail_cond,
                _tail_body,
                (final_st, jax.random.fold_in(final_k, 31337), initial_probs, initial_probs, initial_known, jnp.int32(0)),
            )
            traj["last_teacher_prob_all"] = tea_all
            traj["last_student_prob_all"] = stu_all
            traj["bootstrap_valid"] = jnp.all(known) & ~jnp.any(final_st.truncated)
        else:
            traj["last_teacher_prob_all"] = initial_probs
            traj["last_student_prob_all"] = initial_probs
            traj["bootstrap_valid"] = ~jnp.any(final_st.truncated)
        return final_st, final_k, traj

    return _rollout


def build_phase1_multi_seat_rollout_fn(
    model_cfg: ModelConfig,
    rollout_cfg: RolloutConfig,
    *,
    num_envs: Optional[int] = None,
    rollout_steps: Optional[int] = None,
) -> Callable[[Any, jax.Array, Any, Any, jnp.ndarray], Tuple[Any, jax.Array, jnp.ndarray]]:
    """Zero-recompile 1v3 / multi-seat rollout with `opp_params` passed as a PyTree argument.

    Used by Phase 1 Gate 1 (opponent-swap overhead check <= 5%, zero XLA recompile) and
    directly reusable by Phase 2 PFSP opponent-pool rollouts.
    """
    model = SovereignNextNet(cfg=model_cfg)
    env = mahjax.make(
        "red_4p",
        round_mode="half",
        observe_type="dict",
        round_end="auto",
        auto_skip_forced=rollout_cfg.auto_skip_forced,
    )
    e_size = int(rollout_cfg.num_envs if num_envs is None else num_envs)
    t_steps = int(rollout_cfg.rollout_steps if rollout_steps is None else rollout_steps)
    temp = jnp.float32(max(float(rollout_cfg.temperature), 1e-4))
    reset_mode = str(rollout_cfg.reset_mode)

    @jax.jit
    def _rollout_swap(
        env_state: Any,
        rng_key: jax.Array,
        learner_params: Any,
        opp_params: Any,
        learner_seats: jnp.ndarray,  # (E,) int32 in 0..3
    ) -> Tuple[Any, jax.Array, jnp.ndarray]:
        def _scan_step(carry, _):
            st, k = carry
            k, k_act, k_step, k_reset = jax.random.split(k, 4)

            clean_st = jax.vmap(clean_auto_reset_state)(st)
            pub = jax.vmap(encode_public_obs)(clean_st)
            pub["spatial_obs"] = pub["spatial_obs"].astype(jnp.float16).astype(jnp.float32)
            cp = clean_st.current_player.astype(jnp.int32)

            logits_learner = model.apply(
                learner_params,
                spatial_obs=pub["spatial_obs"],
                event_tokens=pub["event_tokens"],
                event_mask=pub["event_mask"],
                policy_and_backbone_only=True,
            )["policy_logits"].astype(jnp.float32)
            logits_opp = model.apply(
                opp_params,
                spatial_obs=pub["spatial_obs"],
                event_tokens=pub["event_tokens"],
                event_mask=pub["event_mask"],
                policy_and_backbone_only=True,
            )["policy_logits"].astype(jnp.float32)

            is_learner = cp == learner_seats
            logits = jnp.where(is_learner[:, None], logits_learner, logits_opp) / temp
            masked = jnp.where(pub["legal_mask"], logits, NEG_INF)
            act_keys = jax.random.split(k_act, e_size)
            acts = jax.vmap(jax.random.categorical)(act_keys, masked).astype(jnp.int32)

            step_keys = jax.random.split(k_step, e_size)
            raw_next = jax.vmap(env.step)(st, acts, step_keys)
            done_han = (raw_next.terminated | raw_next.truncated).astype(jnp.bool_)
            reset_keys = jax.random.split(k_reset, e_size)
            next_st = _batch_auto_reset(env, raw_next, done_han, reset_keys, mode=reset_mode)
            return (next_st, k), done_han

        (final_st, final_k), done_hist = jax.lax.scan(_scan_step, (env_state, rng_key), None, length=t_steps)
        return final_st, final_k, jnp.sum(done_hist, dtype=jnp.int32)

    return _rollout_swap


def run_rollout_with_oom_fallback(
    model_cfg: ModelConfig,
    rollout_cfg: RolloutConfig,
    macro_phi_cfg: MacroPhiConfig,
    model_params: Any,
    macro_phi_params: Any,
    *,
    rollout_steps: Optional[int] = None,
    seed: int = 0,
    verbose: bool = True,
    complete_games: bool = False,
) -> Tuple[int, Any, jax.Array, Callable]:
    """Initialize envs + compile selfplay rollout, halving `num_envs` on TPU compile OOM."""
    env = mahjax.make(
        "red_4p",
        round_mode="half",
        observe_type="dict",
        round_end="auto",
        auto_skip_forced=rollout_cfg.auto_skip_forced,
    )
    e_cur = max(1, int(rollout_cfg.num_envs))
    t_steps = int(rollout_cfg.rollout_steps if rollout_steps is None else rollout_steps)

    while True:
        rng = jax.random.PRNGKey(int(seed))
        rng, k_init = jax.random.split(rng)
        init_keys = jax.random.split(k_init, e_cur)
        env_state = jax.vmap(env.init)(init_keys)
        rollout_fn = build_phase1_selfplay_rollout_fn(
            model_cfg,
            rollout_cfg,
            macro_phi_cfg,
            num_envs=e_cur,
            rollout_steps=t_steps,
            return_training_obs=not complete_games,
            auto_reset=not complete_games,
            retain_critic_cache=complete_games,
        )
        try:
            # Trigger compilation once cleanly
            test_st, test_k, _ = rollout_fn(env_state, rng, model_params, macro_phi_params)
            jax.block_until_ready(test_k)
            return e_cur, env_state if complete_games else test_st, rng if complete_games else test_k, rollout_fn
        except Exception as exc:
            if not _is_compile_oom(exc) or e_cur <= 1:
                raise
            e_next = max(1, e_cur // 2)
            if verbose:
                print(
                    f"[Phase1:Rollout] CompileTimeHbmOom at num_envs={e_cur}; retrying with num_envs={e_next}",
                    flush=True,
                )
            e_cur = e_next


def benchmark_rollout_and_opponent_swap(
    model_cfg: ModelConfig,
    rollout_cfg: RolloutConfig,
    macro_phi_cfg: MacroPhiConfig,
    model_params: Any,
    macro_phi_params: Any,
    *,
    num_envs: int,
    env_state: Any,
    rng_key: jax.Array,
    selfplay_rollout_fn: Callable,
    n_timed_iters: int = 3,
    verbose: bool = True,
) -> Dict[str, float]:
    """Measure Gate 1 steady-state rollout SPS and PyTree opponent-swap overhead."""
    t_steps = int(rollout_cfg.rollout_steps)
    # 1. Steady-state selfplay throughput (already compiled by caller)
    # When the kernel holds completed lanes, count only the decisions that were
    # actually advanced. A terminal padded lane cannot inflate throughput.
    st, k = env_state, rng_key
    elapsed_sp, total_env_steps, total_engine_steps, total_decisions = 0.0, 0, 0, 0
    for _ in range(max(1, int(n_timed_iters))):
        start = time.perf_counter()
        # Same populated start state and random stream for each repetition;
        # held terminal lanes cannot progressively lower the measured workload.
        end_st, end_k, traj = selfplay_rollout_fn(st, k, model_params, macro_phi_params)
        jax.block_until_ready((end_st, end_k, traj))
        duration = time.perf_counter() - start
        steps = int(jax.device_get(jnp.sum(traj["valid_step"])))
        elapsed_sp += duration
        total_env_steps += steps
        total_engine_steps += int(jax.device_get(jnp.sum(traj.get("engine_steps", traj["valid_step"]))))
        total_decisions += int(jax.device_get(jnp.sum(traj["valid_step"] & traj["nontrivial"])))
    rollout_sps = float(total_env_steps / elapsed_sp)
    # The cached trajectory can exceed 1 GB at production width. Release it
    # before compiling/timing the independent opponent-switch kernel.
    del traj, end_st, end_k

    # 2. Zero-recompile PyTree opponent-swap check (short T for fast overhead check)
    swap_t = min(64, t_steps)
    swap_fn = build_phase1_multi_seat_rollout_fn(model_cfg, rollout_cfg, num_envs=num_envs, rollout_steps=swap_t)
    learner_seats = jnp.arange(num_envs, dtype=jnp.int32) % NUM_PLAYERS
    opp_a = jax.tree_util.tree_map(lambda x: x * jnp.float32(1.0), model_params)
    opp_b = jax.tree_util.tree_map(lambda x: x * jnp.float32(0.9999), model_params)

    # Warmup compile on opp_a
    st, k, done_a = swap_fn(st, k, model_params, opp_a, learner_seats)
    jax.block_until_ready(done_a)

    # Steady-state timing with opp_a (median of 3 runs)
    steady_times = []
    for _ in range(3):
        ts = time.perf_counter()
        _, _, done_a = swap_fn(st, k, model_params, opp_a, learner_seats)
        jax.block_until_ready(done_a)
        steady_times.append(time.perf_counter() - ts)
    t_steady = float(np.median(steady_times))

    cache_before = swap_fn._cache_size()
    swapped_times = []
    for _ in range(3):
        ts = time.perf_counter()
        _, _, done_b = swap_fn(st, k, model_params, opp_b, learner_seats)
        jax.block_until_ready(done_b)
        swapped_times.append(time.perf_counter() - ts)
    t_swap = float(np.median(swapped_times))
    recompiled = swap_fn._cache_size() - cache_before

    swap_overhead_frac = max(0.0, (t_swap - t_steady) / max(t_steady, 1e-6))
    if verbose:
        print(
            f"[Phase1:Bench] num_envs={num_envs} T={t_steps} "
            f"rollout_sps={rollout_sps:,.1f} swap_steady={t_steady * 1e3:.1f}ms "
            f"swap_new_pytree={t_swap * 1e3:.1f}ms overhead={swap_overhead_frac * 100:.2f}%",
            flush=True,
        )
    return {
        "rollout_num_envs": float(num_envs),
        "rollout_sps": rollout_sps,
        "rollout_engine_sps": float(total_engine_steps / elapsed_sp),
        "rollout_nontrivial_sps": float(total_decisions / elapsed_sp),
        "rollout_elapsed_sec": float(elapsed_sp),
        "rollout_sampled_steps": float(total_env_steps),
        "rollout_engine_steps": float(total_engine_steps),
        "rollout_nontrivial_steps": float(total_decisions),
        "rollout_auto_skip_forced": float(rollout_cfg.auto_skip_forced),
        "swap_steady_sec": t_steady,
        "swap_pytree_sec": t_swap,
        "swap_overhead_frac": float(swap_overhead_frac),
        "swap_recompiles": float(recompiled),
    }


def tune_phase1_rollout(
    model_cfg: ModelConfig,
    rollout_cfg: RolloutConfig,
    macro_phi_cfg: MacroPhiConfig,
    model_params: Any,
    macro_phi_params: Any,
    *,
    min_sps: float,
    enable_tuning: bool,
    n_timed_iters: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[RolloutConfig, Any, jax.Array, Callable, Dict[str, float], list[dict[str, Any]]]:
    """Measure TPU workload variants before training; never relax the SPS gate.

    First measure the requested configuration. If needed compare both skip
    modes at the requested width and at 128 (within the configured bound).
    Forced decisions stay masked regardless of the selected mode. All timings
    include feature/cache production and batched privileged critic inference.
    """
    modes = [(rollout_cfg.num_envs, rollout_cfg.auto_skip_forced)]
    if enable_tuning:
        modes.append((rollout_cfg.num_envs, not rollout_cfg.auto_skip_forced))
        if rollout_cfg.max_tuned_envs > rollout_cfg.num_envs:
            modes.extend([(rollout_cfg.max_tuned_envs, False), (rollout_cfg.max_tuned_envs, True)])
    timed_iters = int(n_timed_iters) if n_timed_iters is not None else (3 if enable_tuning else 1)
    reports: list[dict[str, Any]] = []
    best = None
    for width, skip in dict.fromkeys(modes):
        # Release previously compiled rollout candidates from the LRU cache so
        # multiple TPU executables do not accumulate in HBM during tuning.
        build_phase1_selfplay_rollout_fn.cache_clear()
        candidate = replace(rollout_cfg, num_envs=width, auto_skip_forced=skip)
        try:
            actual, state, rng, fn = run_rollout_with_oom_fallback(
                model_cfg,
                candidate,
                macro_phi_cfg,
                model_params,
                macro_phi_params,
                seed=candidate.seed,
                verbose=verbose,
                complete_games=True,
            )
            candidate = replace(candidate, num_envs=actual)
            metrics = benchmark_rollout_and_opponent_swap(
                model_cfg,
                candidate,
                macro_phi_cfg,
                model_params,
                macro_phi_params,
                num_envs=actual,
                env_state=state,
                rng_key=rng,
                selfplay_rollout_fn=fn,
                n_timed_iters=timed_iters,
                verbose=verbose,
            )
        except Exception as exc:
            if not _is_compile_oom(exc):
                raise
            reports.append({"requested_envs": width, "auto_skip_forced": skip, "error": str(exc)})
            continue
        reports.append({"requested_envs": width, "num_envs": actual, "auto_skip_forced": skip, **metrics})
        if best is None or metrics["rollout_sps"] > best[4]["rollout_sps"]:
            best = (candidate, state, rng, fn, metrics)
        # A passing mode must include the PyTree switch contract as well.
        if (
            metrics["rollout_sps"] >= min_sps
            and metrics["swap_recompiles"] == 0
            and metrics["swap_overhead_frac"] <= 0.05
            and actual >= 64
        ):
            best = (candidate, state, rng, fn, metrics)
            break
    if best is None:
        raise RuntimeError("No Phase 1 rollout configuration compiled; inspect the accelerator memory report")
    # Keep the winning executable cached if it was the last compiled candidate;
    # otherwise drop the non-winning tail executable before training starts.
    last_mode = (reports[-1].get("num_envs"), reports[-1].get("auto_skip_forced")) if reports else None
    if last_mode != (best[0].num_envs, best[0].auto_skip_forced):
        build_phase1_selfplay_rollout_fn.cache_clear()
    if verbose:
        print(
            f"[Phase1:Tune] selected num_envs={best[0].num_envs} auto_skip_forced={best[0].auto_skip_forced} "
            f"sampled_sps={best[4]['rollout_sps']:,.1f} "
            f"engine_sps={best[4]['rollout_engine_sps']:,.1f} "
            f"nontrivial_sps={best[4]['rollout_nontrivial_sps']:,.1f}",
            flush=True,
        )
    return *best, reports
