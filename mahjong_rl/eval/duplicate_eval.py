"""Fixed-wall Duplicate 1v3 evaluation protocol with paired 95% confidence intervals.

Each wall seed is played 4 times with the candidate agent rotated across all 4 seats
(0, 1, 2, 3) against 3 copies of the baseline agent. Using `round_end="confirm"` (with
DUMMY actions auto-played outside the policy) ensures every single hand of a full
hanchan is captured accurately in hora / deal-in / riichi / meld telemetry.

Performance notes (why this is fast on a GPU):
- All `num_walls * 4` seat rotations of one chunk are flattened into a SINGLE batched
  lane axis, so the policy/belief/GRP forwards see a real GPU-sized batch instead of
  `4` lanes at a time.
- The whole chunk runs inside one `jax.lax.while_loop` on device; it exits as soon as
  every lane has terminated (instead of always stepping `max_steps`), and no per-step
  value ever crosses back to the host.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

import mahjax
from mahjax.common.action import Action
from mahjong_rl.algo.sovereign_v6 import shard_for_pmap
from mahjong_rl.algo.utility import resolve_rule
from mahjong_rl.config import EvalConfig
from mahjong_rl.eval.events import classify_hand_end


def _expand_wall_batch(x: jnp.ndarray, num_players: int) -> jnp.ndarray:
    """`(W, ...) -> (W * num_players, ...)`, repeating each wall once per seat rotation."""
    return jnp.repeat(x[:, None], num_players, axis=1).reshape(
        (x.shape[0] * num_players,) + x.shape[1:]
    )


def _play_duplicate_chunk_core(
    env,
    joint_step: Callable[[Any, jax.Array, jax.Array], Tuple[jnp.ndarray, jnp.ndarray]],
    rank_pts_arr: jnp.ndarray,
    init_keys: jax.Array,
    step_seeds: jax.Array,
    max_steps: int,
) -> Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Play one chunk of fixed-wall duplicate games with a single batched while-loop.

    Args:
        joint_step: `(states, k_cand, k_base) -> (cand_actions, base_actions)` on the
            flattened `(walls * 4)` lane batch. `play_duplicate_chunk` wraps two
            independent actors; `play_duplicate_chunk_joint` lets one actor share
            feature encoding between both policies.
        init_keys: `(W,)` per-wall deck keys.
        step_seeds: `(W,)` per-wall action/step keys (shared by all 4 seat rotations).
        max_steps: hard safety cap; the loop normally exits when all lanes terminate.

    Returns:
        totals:     `{key: (W, 4) int32/float32}`
        rank_idx:   `(W, 4)` int32, 0 = 1st .. 3 = 4th
        pt:         `(W, 4)` float32 Tenhou placement points
        finished:   `(W, 4)` int32, 1 iff the lane terminated before `max_steps`
    """
    num_walls = init_keys.shape[0]
    num_players = int(env.num_players)
    lanes = num_walls * num_players

    init_states = jax.vmap(env.init)(init_keys)  # (W, ...)
    states = jax.tree_util.tree_map(lambda x: _expand_wall_batch(x, num_players), init_states)
    agent_seats = jnp.tile(jnp.arange(num_players, dtype=jnp.int32), (num_walls,))
    wall_seeds = jnp.repeat(step_seeds, num_players, axis=0)
    rngs = wall_seeds

    totals = {
        "hands": jnp.zeros((lanes,), dtype=jnp.int32),
        "won": jnp.zeros((lanes,), dtype=jnp.int32),
        "tsumo_won": jnp.zeros((lanes,), dtype=jnp.int32),
        "ron_won": jnp.zeros((lanes,), dtype=jnp.int32),
        "dealt_in": jnp.zeros((lanes,), dtype=jnp.int32),
        "pao_ron": jnp.zeros((lanes,), dtype=jnp.int32),
        "pao_tsumo": jnp.zeros((lanes,), dtype=jnp.int32),
        "tsumo_loss": jnp.zeros((lanes,), dtype=jnp.int32),
        "draw_loss": jnp.zeros((lanes,), dtype=jnp.int32),
        "tenpai": jnp.zeros((lanes,), dtype=jnp.int32),
        "special_draw": jnp.zeros((lanes,), dtype=jnp.int32),
        "riichi": jnp.zeros((lanes,), dtype=jnp.int32),
        "melded": jnp.zeros((lanes,), dtype=jnp.int32),
        "won_pts": jnp.zeros((lanes,), dtype=jnp.float32),
        "dealt_in_pts": jnp.zeros((lanes,), dtype=jnp.float32),
        "pao_pts": jnp.zeros((lanes,), dtype=jnp.float32),
    }

    def cond(carry):
        states, _, step_idx, _ = carry
        done = states.terminated | states.truncated
        return jnp.any(~done) & (step_idx < int(max_steps))

    def body(carry):
        states, rngs, step_idx, totals = carry
        done = states.terminated | states.truncated
        step_keys = jax.vmap(lambda k: jax.random.split(k, 3))(rngs)  # (L, 3, 2)
        rngs, k1, k2 = step_keys[:, 0], step_keys[:, 1], step_keys[:, 2]
        # Kyoku-aligned env key: lanes at the same (round, honba) step with the same
        # key, so turn-count drift cannot change a deal. The deck a lane already holds
        # was dealt from the previous kyoku's key, so rotations whose honba histories
        # diverged can be at the same kyoku with different decks.
        kyoku_id = states.round_state.round.astype(jnp.int32) * 64 + jnp.minimum(
            states.round_state.honba.astype(jnp.int32), 63
        )
        k_step = jax.vmap(jax.random.fold_in)(wall_seeds, kyoku_id)

        is_dummy = states.legal_action_mask[:, Action.DUMMY]
        cp = states.current_player.astype(jnp.int32)
        a_cand, a_base = joint_step(states, k1, k2)
        a_cand = a_cand.astype(jnp.int32)
        a_base = a_base.astype(jnp.int32)
        policy_act = jnp.where(cp == agent_seats, a_cand, a_base)
        action = jnp.where(is_dummy, jnp.int32(Action.DUMMY), policy_act).astype(jnp.int32)

        raw_next = jax.vmap(env.step)(states, action, k_step)
        # Freeze terminated lanes exactly like the per-lane `lax.cond` did.
        next_states = jax.tree_util.tree_map(
            lambda old, new: jnp.where(
                done.reshape((-1,) + (1,) * (old.ndim - 1)), old, new
            ),
            states,
            raw_next,
        )

        # Action/event-type classification. The old `(rewards < 0).sum == 1`
        # heuristic misses pao ron, counts pao tsumo as a deal-in, and misses
        # special abortive draws (KYUUSHU) that never set `terminated_round`.
        events = classify_hand_end(
            action=action,
            rewards=next_states.rewards.astype(jnp.float32),
            prev_terminated_round=states.round_state.terminated_round,
            next_terminated_round=next_states.round_state.terminated_round,
            next_has_won=next_states.players.has_won,
            next_last_player=next_states.round_state.last_player,
            prev_round=states.round_state.round,
            next_round=next_states.round_state.round,
            prev_honba=states.round_state.honba,
            next_honba=next_states.round_state.honba,
            done=done,
            agent_seats=agent_seats,
        )
        p = next_states.players
        riichi = p.riichi
        melded = ~p.is_hand_concealed
        rewards = next_states.rewards.astype(jnp.float32)
        seat_idx = jnp.arange(lanes, dtype=jnp.int32)
        cand_rewards = rewards[seat_idx, agent_seats]
        cand_win = events.cand_win
        cand_tsumo_won = cand_win & events.tsumo
        cand_ron_won = cand_win & events.ron
        cand_riichi = events.round_ended & riichi[seat_idx, agent_seats]
        cand_melded = events.round_ended & melded[seat_idx, agent_seats]
        cand_pao = events.cand_pao_ron | events.cand_pao_tsumo

        totals = {
            "hands": totals["hands"] + events.round_ended.astype(jnp.int32),
            "won": totals["won"] + cand_win.astype(jnp.int32),
            "tsumo_won": totals["tsumo_won"] + cand_tsumo_won.astype(jnp.int32),
            "ron_won": totals["ron_won"] + cand_ron_won.astype(jnp.int32),
            "dealt_in": totals["dealt_in"] + events.cand_ron_dealt_in.astype(jnp.int32),
            "pao_ron": totals["pao_ron"] + events.cand_pao_ron.astype(jnp.int32),
            "pao_tsumo": totals["pao_tsumo"] + events.cand_pao_tsumo.astype(jnp.int32),
            "tsumo_loss": totals["tsumo_loss"] + events.cand_tsumo_loss.astype(jnp.int32),
            "draw_loss": totals["draw_loss"] + events.cand_draw_loss.astype(jnp.int32),
            "tenpai": totals["tenpai"] + events.cand_tenpai.astype(jnp.int32),
            "special_draw": totals["special_draw"] + events.special_draw.astype(jnp.int32),
            "riichi": totals["riichi"] + cand_riichi.astype(jnp.int32),
            "melded": totals["melded"] + cand_melded.astype(jnp.int32),
            "won_pts": totals["won_pts"] + jnp.where(cand_win, cand_rewards, 0.0),
            "dealt_in_pts": totals["dealt_in_pts"]
            + jnp.where(events.cand_ron_dealt_in, -cand_rewards, 0.0),
            "pao_pts": totals["pao_pts"] + jnp.where(cand_pao, -cand_rewards, 0.0),
        }
        return next_states, rngs, step_idx + jnp.int32(1), totals

    states, _, final_step, totals = lax.while_loop(
        cond, body, (states, rngs, jnp.int32(0), totals)
    )

    scores = states.round_state.score.astype(jnp.float32)  # (L, 4)
    init_wind = states.round_state.init_wind.astype(jnp.int32)  # (L, 4)
    seat_idx = jnp.arange(lanes, dtype=jnp.int32)
    my_score = scores[seat_idx, agent_seats]
    my_wind = init_wind[seat_idx, agent_seats]
    ahead = (scores > my_score[:, None]) | (
        (scores == my_score[:, None]) & (init_wind < my_wind[:, None])
    )
    rank_idx = ahead.sum(axis=1).astype(jnp.int32)  # 0=1st .. 3=4th
    pt = rank_pts_arr[rank_idx]
    finished = (states.terminated | states.truncated).astype(jnp.int32)
    # `truncated` is never set by the env; a lane stopped by the hard cap is a timeout.
    # Keep it separate so the caller can report ITT vs completed-wall estimands.
    timed_out = (
        (~(states.terminated | states.truncated)) & (final_step >= jnp.int32(int(max_steps)))
    ).astype(jnp.int32)
    totals["timed_out"] = timed_out

    shape = (num_walls, num_players)
    totals = {k: v.reshape(shape) for k, v in totals.items()}
    return totals, rank_idx.reshape(shape), pt.reshape(shape), finished.reshape(shape)


def play_duplicate_chunk(
    env,
    candidate_actor: Callable[[mahjax.State, jax.Array], jnp.ndarray],
    baseline_actor: Callable[[mahjax.State, jax.Array], jnp.ndarray],
    rank_pts_arr: jnp.ndarray,
    init_keys: jax.Array,
    step_seeds: jax.Array,
    max_steps: int,
) -> Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One chunk with two independent `(state, key) -> action` actors."""

    def joint_step(states, k1, k2):
        return (
            jax.vmap(candidate_actor)(states, k1),
            jax.vmap(baseline_actor)(states, k2),
        )

    return _play_duplicate_chunk_core(
        env, joint_step, rank_pts_arr, init_keys, step_seeds, max_steps
    )


def play_duplicate_chunk_joint(
    env,
    joint_actor: Callable[[mahjax.State, jax.Array, jax.Array], Tuple[jnp.ndarray, jnp.ndarray]],
    rank_pts_arr: jnp.ndarray,
    init_keys: jax.Array,
    step_seeds: jax.Array,
    max_steps: int,
) -> Tuple[Dict[str, jnp.ndarray], jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One chunk with `joint_actor(state, k_cand, k_base) -> (cand, base)`.

    Use this when the two policies can share an observation/feature encoding
    (e.g. candidate and baseline are the same V6 network with different weights).
    """

    def joint_step(states, k1, k2):
        return jax.vmap(joint_actor)(states, k1, k2)

    return _play_duplicate_chunk_core(
        env, joint_step, rank_pts_arr, init_keys, step_seeds, max_steps
    )


def evaluate_duplicate_1v3(
    candidate_actor: Callable[[mahjax.State, jax.Array], jnp.ndarray],
    baseline_actor: Callable[[mahjax.State, jax.Array], jnp.ndarray],
    cfg: EvalConfig = EvalConfig(),
    chunk_walls: int = 16,
) -> Dict[str, float]:
    """Run paired fixed-wall Duplicate 1v3 evaluation (4 * cfg.num_walls total games).

    Args:
        candidate_actor: `act(state, key) -> int32` scalar action for the candidate agent.
        baseline_actor: `act(state, key) -> int32` scalar action for the 3 baseline seats.
        cfg: EvalConfig specifying env_name, round_mode, num_walls, max_steps, rank_points.
        chunk_walls: walls played concurrently per launch (`4 * chunk_walls` batched lanes).

    Returns:
        Dictionary of metrics including paired Tenhou pt mean & 95% CI, 1st-4th rank rates,
        average rank, and per-hand hora / deal-in / riichi / meld rates.
    """
    # Use round_end="confirm" so every hand's round-end state is observable before resetting
    env = mahjax.make(
        cfg.env_name,
        round_mode=cfg.round_mode,
        observe_type="dict",
        round_end="confirm",
    )
    num_players = env.num_players
    rule_spec = resolve_rule(cfg.rule_name)
    raw_rank_points = rule_spec.raw if cfg.rank_points is None else cfg.rank_points
    # Use host NumPy constant so `jax.pmap` can replicate cleanly across all GPUs!
    rank_pts_arr = np.asarray(raw_rank_points, dtype=np.float32)
    pt_null = float(np.mean(rank_pts_arr))
    pt_spread = float(rank_pts_arr[0] - rank_pts_arr[3])

    def run_chunk(init_keys, step_seeds):
        return play_duplicate_chunk(
            env,
            candidate_actor,
            baseline_actor,
            jnp.asarray(rank_pts_arr),
            init_keys,
            step_seeds,
            int(cfg.max_steps),
        )

    run_single_dev = jax.jit(run_chunk)
    n_devices = jax.local_device_count()
    run_pmap = jax.pmap(run_chunk) if n_devices > 1 else None

    rng = jax.random.PRNGKey(cfg.seed)
    k_init, k_step = jax.random.split(rng)
    init_keys = jax.random.split(k_init, cfg.num_walls)
    step_seeds = jax.random.split(k_step, cfg.num_walls)

    # Chunk walls across ALL local GPUs (`chunk_walls * n_devices` walls simultaneously!)
    per_dev_w = max(1, min(int(chunk_walls), int(cfg.num_walls)))
    step_w = per_dev_w * n_devices if run_pmap is not None else per_dev_w
    totals_list, ranks_list, pts_list, fin_list = [], [], [], []
    ids_list = []
    for start in range(0, cfg.num_walls, step_w):
        end = min(start + step_w, cfg.num_walls)
        cnt = end - start
        ik = init_keys[start:end]
        ss = step_seeds[start:end]
        if cnt < step_w:
            # Pad to a fixed shape so every launch reuses ONE compiled executable.
            pad = step_w - cnt
            ik = jnp.concatenate([ik, jnp.repeat(ik[-1:], pad, axis=0)], axis=0)
            ss = jnp.concatenate([ss, jnp.repeat(ss[-1:], pad, axis=0)], axis=0)
        if run_pmap is not None:
            ik_sh = shard_for_pmap(
                ik.reshape((n_devices, step_w // n_devices) + ik.shape[1:]), n_devices
            )
            ss_sh = shard_for_pmap(
                ss.reshape((n_devices, step_w // n_devices) + ss.shape[1:]), n_devices
            )
            t_c, r_c, p_c, f_c = jax.device_get(run_pmap(ik_sh, ss_sh))
            t_c = {k: np.asarray(v).reshape((step_w,) + np.asarray(v).shape[2:])[:cnt] for k, v in t_c.items()}
            r_c = np.asarray(r_c, dtype=np.int32).reshape((step_w, num_players))[:cnt]
            p_c = np.asarray(p_c, dtype=np.float64).reshape((step_w, num_players))[:cnt]
            f_c = np.asarray(f_c, dtype=np.float64).reshape((step_w, num_players))[:cnt]
        else:
            t_c, r_c, p_c, f_c = jax.device_get(run_single_dev(ik, ss))
            t_c = {k: np.asarray(v)[:cnt] for k, v in t_c.items()}
            r_c = np.asarray(r_c, dtype=np.int32)[:cnt]
            p_c = np.asarray(p_c, dtype=np.float64)[:cnt]
            f_c = np.asarray(f_c, dtype=np.float64)[:cnt]
        totals_list.append(t_c)
        ranks_list.append(r_c)
        pts_list.append(p_c)
        fin_list.append(f_c)
        ids_list.append(np.arange(start, end, dtype=np.int64))

    totals = {k: np.concatenate([np.asarray(t[k]) for t in totals_list], axis=0) for k in totals_list[0]}
    rank_idxs_np = np.concatenate(ranks_list, axis=0)
    pts_np = np.concatenate(pts_list, axis=0)
    finished_np = np.concatenate(fin_list, axis=0)
    wall_ids = np.concatenate(ids_list, axis=0) if ids_list else np.zeros((0,), dtype=np.int64)

    # Paired duplicate statistics: average across the 4 seat rotations per wall first!
    # Never silently fall back to unfinished walls. Report both the completed-wall and
    # intention-to-treat (truncation-as-terminal) estimands; the caller chooses.
    wall_done = finished_np.all(axis=1)
    finished_wall_ratio = float(wall_done.mean())
    valid = bool(wall_done.any())
    itt_wall_mean_pts = pts_np.mean(axis=1)  # (W,)
    if valid:
        wall_mean_pts = pts_np[wall_done].mean(axis=1)
        completed_wall_ids = wall_ids[wall_done]
        n_eval_w = int(wall_mean_pts.shape[0])
        pt_mean = float(wall_mean_pts.mean())
        pt_se = (
            float(wall_mean_pts.std(ddof=1) / np.sqrt(n_eval_w)) if n_eval_w > 1 else 0.0
        )
        pt_ci95 = 1.96 * pt_se
        eval_ranks_np = rank_idxs_np[wall_done]
        avg_rank = float(eval_ranks_np.mean() + 1.0)
        rank_rates = [float((eval_ranks_np == r).mean()) for r in range(4)]
    else:
        wall_mean_pts = np.zeros((0,), dtype=np.float64)
        completed_wall_ids = np.zeros((0,), dtype=np.int64)
        n_eval_w = 0
        pt_mean = float("nan")
        pt_se = float("nan")
        pt_ci95 = float("nan")
        avg_rank = float("nan")
        rank_rates = [float("nan")] * 4

    itt_mean = float(itt_wall_mean_pts.mean()) if itt_wall_mean_pts.size else float("nan")
    itt_se = (
        float(itt_wall_mean_pts.std(ddof=1) / np.sqrt(itt_wall_mean_pts.size))
        if itt_wall_mean_pts.size > 1
        else float("nan")
    )

    total_games = int(rank_idxs_np.size)
    used_games = int(wall_done.sum() * num_players)
    total_hands = float(np.asarray(totals["hands"]).sum())
    denom_hands = max(total_hands, 1.0)
    total_won = float(np.asarray(totals["won"]).sum())
    total_dealt = float(np.asarray(totals["dealt_in"]).sum())
    total_pao = float(np.asarray(totals["pao_ron"]).sum() + np.asarray(totals["pao_tsumo"]).sum())

    return {
        "valid": valid,
        "rule_name": rule_spec.name,
        "rule_raw": tuple(float(x) for x in rank_pts_arr.tolist()),
        "pt_null": pt_null,
        "pt_spread": pt_spread,
        "total_games": float(total_games),
        "used_games": float(used_games),
        "total_hands": total_hands,
        "finished_game_ratio": float(finished_np.mean()),
        "finished_wall_ratio": finished_wall_ratio,
        "timed_out_lane_ratio": float(np.asarray(totals["timed_out"]).mean()),
        "tenhou_pt_mean": pt_mean,
        "tenhou_pt_ci95": pt_ci95,
        "tenhou_pt_se": pt_se,
        "tenhou_pt_mean_minus_null": pt_mean - pt_null,
        "normalized_utility_mean": (pt_mean - pt_null) / pt_spread if pt_spread != 0 else float("nan"),
        "tenhou_pt_mean_itt": itt_mean,
        "tenhou_pt_ci95_itt": 1.96 * itt_se if np.isfinite(itt_se) else float("nan"),
        "avg_rank": avg_rank,
        "rank_1_rate": rank_rates[0],
        "rank_2_rate": rank_rates[1],
        "rank_3_rate": rank_rates[2],
        "rank_4_rate": rank_rates[3],
        "hora_rate": total_won / denom_hands,
        "deal_in_rate": total_dealt / denom_hands,
        "pao_rate": total_pao / denom_hands,
        "pao_ron_rate": float(np.asarray(totals["pao_ron"]).sum()) / denom_hands,
        "pao_tsumo_rate": float(np.asarray(totals["pao_tsumo"]).sum()) / denom_hands,
        "tsumo_loss_rate": float(np.asarray(totals["tsumo_loss"]).sum()) / denom_hands,
        "draw_loss_rate": float(np.asarray(totals["draw_loss"]).sum()) / denom_hands,
        "tenpai_rate": float(np.asarray(totals["tenpai"]).sum()) / denom_hands,
        "special_draw_rate": float(np.asarray(totals["special_draw"]).sum()) / denom_hands,
        "riichi_rate": float(np.asarray(totals["riichi"]).sum()) / denom_hands,
        "meld_rate": float(np.asarray(totals["melded"]).sum()) / denom_hands,
        "avg_win_pts": float(np.asarray(totals["won_pts"]).sum()) / max(total_won, 1.0),
        "avg_deal_in_pts": float(np.asarray(totals["dealt_in_pts"]).sum()) / max(total_dealt, 1.0),
        "avg_pao_pts": float(np.asarray(totals["pao_pts"]).sum()) / max(total_pao, 1.0),
        "wall_ids_all": wall_ids.tolist(),
        "wall_mean_pts_itt": itt_wall_mean_pts.tolist(),
        "wall_ids_completed": completed_wall_ids.tolist(),
        "wall_mean_pts_completed": wall_mean_pts.tolist(),
    }
