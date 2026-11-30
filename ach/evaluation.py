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

import mahjax
from ach.action_space import (
    CALL_ACTION_MASK_NP,
    STEP_CALL,
    STEP_DISCARD,
    STEP_RIICHI,
    classify_decision_step_np,
    is_call_action,
    is_discard_action,
)
from ach.config import ModelConfig, PassGateConfig
from ach.data import Phase0ShardLoader
from ach.features import encode_public_obs
from ach.losses import NEG_INF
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


def evaluate_offline_val(
    model_cfg: ModelConfig,
    params: Any,
    val_shards: Sequence[Path | str],
    batch_size: int = 512,
    prefetch: int = 0,
    forward_fn: Optional[Callable] = None,
) -> Dict[str, float]:
    """Evaluate Dimensions 1, 2, and 3 on held-out Validation shards using EMA weights."""
    _forward = build_val_forward_fn(model_cfg) if forward_fn is None else forward_fn

    loader = Phase0ShardLoader(
        val_shards,
        batch_size=batch_size,
        shuffle=False,
        suit_augment=False,
        drop_last=False,
        prefetch=prefetch,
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
        b_jax = {k: jnp.asarray(v) for k, v in padded_in.items()}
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

    - Uses exact single-fire round-boundary detection under `round_end="auto"`.
    - Tracks `round_had_ron` so double-ron increments `wins` by 2 and `deal_ins` by 1.
    - Plays each wall from all four seat orientations (`rotate_initial_state`),
      matching the doc's `128 walls x 4 orientations = 512 games`.
    - Uses fixed static `chunk_games` padding so XLA compiles only once.
    """
    model = SovereignNextNet(cfg=model_cfg)
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    temp = jnp.float32(max(float(temperature), 1e-4))

    def _run_one_game(init_key: jax.Array, play_key: jax.Array, shift: jax.Array):
        init_state = rotate_initial_state(env.init(init_key), shift)

        def step_fn(carry, _):
            (
                state,
                rng,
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
            rng, k_act, k_step = jax.random.split(rng, 3)
            done = state.terminated | state.truncated
            clean_st = clean_auto_reset_state(state)
            pub = encode_public_obs(clean_st)
            logits = model.apply(
                params,
                spatial_obs=pub["spatial_obs"][None, ...],
                event_tokens=pub["event_tokens"][None, ...],
                event_mask=pub["event_mask"][None, ...],
            )["policy_logits"][0]
            masked = jnp.where(pub["legal_mask"], logits / temp, NEG_INF)
            act = (
                jnp.argmax(masked).astype(jnp.int32)
                if greedy
                else jax.random.categorical(k_act, masked).astype(jnp.int32)
            )
            next_state = jax.lax.cond(
                done,
                lambda: state,
                lambda: env.step(state, act, k_step),
            )

            # Under round_end="auto", the terminating step immediately advances round/honba or sets terminated=True.
            round_ended = (~done) & (
                (next_state.round_state.round != state.round_state.round)
                | (next_state.round_state.honba != state.round_state.honba)
                | next_state.terminated
            )
            is_win_act = (~done) & ((act == Action.TSUMO) | (act == Action.RON))
            is_ron_act = (~done) & (act == Action.RON)
            # 三家和: the 3rd RON on the same discard voids the round. It pays nothing,
            # so it must not count as a win/deal-in (the dealer just repeats the hand).
            is_triple_ron = (
                is_ron_act & (jnp.sum(state.pending_winners.astype(jnp.int32)) >= 2)
            )
            is_ron_act = is_ron_act & ~is_triple_ron
            is_win_act = is_win_act & ~is_triple_ron
            had_ron_now = round_had_ron | is_ron_act

            r_cnt = jnp.where(round_ended, jnp.sum(state.players.riichi.astype(jnp.int32)), 0)
            m_cnt = jnp.where(round_ended, jnp.sum((~state.players.is_hand_concealed).astype(jnp.int32)), 0)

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
                next_state,
                rng,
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
            ), None

        init_carry = (
            init_state,
            play_key,
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.bool_(False),
            jnp.int32(0),
            jnp.bool_(False),
            jnp.bool_(False),
        )
        (
            final_state,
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
        ), _ = jax.lax.scan(step_fn, init_carry, None, length=max_steps_per_game)
        return final_state.terminated, rounds, wins, deal_ins, riichis, melds, triple_rons

    run_batch = jax.jit(jax.vmap(_run_one_game))
    num_games = int(num_walls) * 4
    master = jax.random.PRNGKey(int(seed))
    k_walls, k_plays = jax.random.split(master)
    # 128 distinct walls, each played from all four seat orientations.
    wall_keys = jnp.repeat(jax.random.split(k_walls, int(num_walls)), 4, axis=0)
    seat_shifts = jnp.tile(jnp.arange(4, dtype=jnp.int32), int(num_walls))
    play_keys = jax.random.split(k_plays, num_games)

    static_chunk = min(max(1, int(chunk_games)), num_games)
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
        fin, rds, ws, dis, rcs, mds, trs = jax.device_get(run_batch(wk, pk, sk))
        tot_finished += int(np.sum(fin[:cnt]))
        tot_rounds += int(np.sum(rds[:cnt]))
        tot_wins += int(np.sum(ws[:cnt]))
        tot_deal_ins += int(np.sum(dis[:cnt]))
        tot_riichis += int(np.sum(rcs[:cnt]))
        tot_melds += int(np.sum(mds[:cnt]))
        tot_triple += int(np.sum(trs[:cnt]))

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
    chunk_walls: int = 16,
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
    dup = evaluate_duplicate_1v3(
        candidate_actor,
        base_actor,
        cfg=eval_cfg,
        chunk_walls=int(chunk_walls),
    )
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
