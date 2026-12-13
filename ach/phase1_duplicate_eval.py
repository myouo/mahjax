"""Honest 128 x 4 fixed-wall duplicate evaluation engine for Sovereign-Next Phase 1 & Phase 2.

Key guarantees (Section 2 of `docs/ach_arch_phase1.md`):
1. Persisted 128 x 24 fixed-wall pool (`duplicate_wall_pool_128x24.npz`):
   - `wall_init_keys (M, 2)` uint32 for kyoku 0 (East-1).
   - `kyoku_keys (M, 24, 2)` uint32 shared across all 4 seat rotations of wall `w`,
     indexed deterministically by `kyoku_idx` so every rotation plays the same wall pool.
2. Zero-recompile PyTree parameter injection: `(cand_params, base_params)` are regular JAX
   arguments, so Phase 2 can evaluate dozens of checkpoints with a single XLA compile.
3. TPU v5e-1 safe execution: outer `jax.lax.while_loop` + inner `jax.vmap(env.step)` +
   batched `model.apply` + automatic `CompileTimeHbmOom` chunk_walls halving.
4. Rigorous wall-level statistical inference:
   - Aggregate each wall across its 4 seat rotations first: `Y_bar_w = mean_s Y_{w,s}`.
   - Compute exact wall-level `SE_dup = std(Y_bar, ddof=1) / sqrt(M)` (NOT naive 512-game SE).
   - Compute 10,000-sample Paired Bootstrap 95% CI over the `M` walls.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import mahjax
from ach.config import ModelConfig
from ach.evaluation import _is_compile_oom
from ach.features import encode_public_obs
from ach.losses import NEG_INF
from ach.model import SovereignNextNet
from ach.phase1_config import DuplicateEvalConfig
from ach.phase1_rollout import compute_all_seat_ranks
from mahjax.common.action import Action
from mahjax.common.tile import Tile
from mahjax.mahjong_4p import constants
from mahjax.mahjong_4p.constants import NUM_PLAYERS
from mahjong_rl.features.obs_2d import clean_auto_reset_state


def generate_duplicate_wall_pool(
    num_walls: int = 128,
    max_kyokus_per_wall: int = 24,
    seed: int = 20260401,
) -> Dict[str, np.ndarray]:
    """Generate deterministic `(wall_init_keys [M, 2], kyoku_keys [M, K, 2])` uint32 arrays."""
    m = int(num_walls)
    k_max = int(max_kyokus_per_wall)
    root = jax.random.PRNGKey(int(seed))
    k_init_root, k_kyoku_root = jax.random.split(root)
    wall_init_keys = jax.random.split(k_init_root, m)
    wall_kyoku_roots = jax.random.split(k_kyoku_root, m)
    kyoku_keys = jax.vmap(lambda rk: jax.random.split(rk, k_max))(wall_kyoku_roots)
    decks = jax.vmap(jax.vmap(lambda key: Tile.from_tile_id_to_tile(jax.random.permutation(key, constants.TILE_IDS))))(
        kyoku_keys
    )
    initial_wall_keys = jax.vmap(lambda key: jax.random.split(key)[1])(wall_init_keys)
    initial_decks = jax.vmap(lambda key: Tile.from_tile_id_to_tile(jax.random.permutation(key, constants.TILE_IDS)))(
        initial_wall_keys
    )
    return {
        "format_version": np.asarray(2, dtype=np.int32),
        "wall_decks": np.asarray(decks, dtype=np.int8),
        "initial_wall_decks": np.asarray(initial_decks, dtype=np.int8),
        "wall_init_keys": np.asarray(jax.device_get(wall_init_keys), dtype=np.uint32),
        "kyoku_keys": np.asarray(jax.device_get(kyoku_keys), dtype=np.uint32),
        "num_walls": np.asarray(m, dtype=np.int32),
        "max_kyokus_per_wall": np.asarray(k_max, dtype=np.int32),
        "seed": np.asarray(int(seed), dtype=np.int64),
    }


def build_or_load_duplicate_wall_pool(
    path: Path | str,
    *,
    num_walls: int = 128,
    max_kyokus_per_wall: int = 24,
    seed: int = 20260401,
) -> Dict[str, np.ndarray]:
    """Load persisted fixed-wall pool if shape matches; otherwise create and persist atomically."""
    dst = Path(path)
    if dst.exists():
        with np.load(dst) as data:
            w_init = np.asarray(data["wall_init_keys"], dtype=np.uint32)
            w_kyo = np.asarray(data["kyoku_keys"], dtype=np.uint32)
            if (
                int(data.get("format_version", 0)) == 2
                and "initial_wall_decks" in data
                and w_init.shape == (int(num_walls), 2)
                and w_kyo.shape == (int(num_walls), int(max_kyokus_per_wall), 2)
            ):
                return {
                    "format_version": np.asarray(2, dtype=np.int32),
                    "wall_decks": np.asarray(data["wall_decks"], dtype=np.int8),
                    "initial_wall_decks": np.asarray(data["initial_wall_decks"], dtype=np.int8),
                    "wall_init_keys": w_init,
                    "kyoku_keys": w_kyo,
                    "num_walls": np.asarray(int(num_walls), dtype=np.int32),
                    "max_kyokus_per_wall": np.asarray(int(max_kyokus_per_wall), dtype=np.int32),
                    "seed": np.asarray(int(data["seed"]) if "seed" in data else int(seed), dtype=np.int64),
                }

    pool = generate_duplicate_wall_pool(
        num_walls=num_walls,
        max_kyokus_per_wall=max_kyokus_per_wall,
        seed=seed,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **pool)
    os.replace(tmp, dst)
    return pool


def duplicate_round_keys(wall_roots: jnp.ndarray, keys: jnp.ndarray, index: jnp.ndarray) -> jnp.ndarray:
    """Infinite deterministic wall sequence; never repeat the last reserved wall."""
    size = keys.shape[1]
    reserved = keys[jnp.arange(index.shape[0]), jnp.minimum(index, size - 1)]
    extended = jax.vmap(jax.random.fold_in)(wall_roots, index.astype(jnp.uint32) + jnp.uint32(0x10000))
    return jnp.where((index < size)[:, None], reserved, extended)


def _expand_wall_batch(x: jnp.ndarray, num_players: int = NUM_PLAYERS) -> jnp.ndarray:
    """`(W, ...) -> (W * 4, ...)`, repeating each wall once per seat rotation."""
    return jnp.repeat(x[:, None], num_players, axis=1).reshape((x.shape[0] * num_players,) + x.shape[1:])


@lru_cache(maxsize=4)
def _build_duplicate_eval_chunk_fn_cached(
    model_cfg: ModelConfig,
    temperature: float,
    greedy: bool,
    max_steps: int,
    rank_points: Tuple[float, ...],
    single_policy: bool,
) -> Callable[
    [Any, Any, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]],
]:
    model = SovereignNextNet(cfg=model_cfg)
    env = mahjax.make(
        "red_4p",
        round_mode="half",
        observe_type="dict",
        round_end="auto",
        auto_skip_forced=False,  # Round-deal keys must never be folded by hidden forced actions.
    )
    temp = jnp.float32(max(float(temperature), 1e-4))
    rank_pts_arr = jnp.asarray(rank_points, dtype=jnp.float32)

    @jax.jit
    def _run_chunk(
        cand_params: Any,
        base_params: Any,
        wall_init_keys: jnp.ndarray,  # (W, 2) uint32
        kyoku_keys: jnp.ndarray,  # (W, K, 2) uint32
        play_keys: jnp.ndarray,  # (W * 4, 2) uint32
    ) -> Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]]:
        num_walls = wall_init_keys.shape[0]
        k_max = kyoku_keys.shape[1]
        lanes = num_walls * NUM_PLAYERS
        lane_idx = jnp.arange(lanes, dtype=jnp.int32)

        init_w = jax.vmap(env.init)(wall_init_keys)  # (W, ...)
        init_states = jax.tree_util.tree_map(lambda x: _expand_wall_batch(x, NUM_PLAYERS), init_w)
        lane_kyoku_keys = _expand_wall_batch(kyoku_keys, NUM_PLAYERS)  # (L, K, 2)
        cand_seats = jnp.tile(jnp.arange(NUM_PLAYERS, dtype=jnp.int32), (num_walls,))  # (L,)

        def cond_fn(carry):
            states, _, step_idx, *_ = carry
            done = states.terminated | states.truncated
            return jnp.any(~done) & (step_idx < max_steps)

        def body_fn(carry):
            (
                states,
                rngs,
                step_idx,
                kyoku_idx,
                rounds,
                cand_wins,
                cand_deal_ins,
                cand_riichis,
                cand_melds,
                round_cand_win,
                round_cand_dealt,
                round_aborted,
                wall_mismatches,
                overflow_count,
            ) = carry

            done = states.terminated | states.truncated
            split_keys = jax.vmap(lambda k: jax.random.split(k, 2))(rngs)
            next_rngs, k_acts = split_keys[:, 0], split_keys[:, 1]

            # Deterministic per-(wall, kyoku_idx) wall key shared across all 4 seat rotations!
            k_steps = duplicate_round_keys(_expand_wall_batch(wall_init_keys), lane_kyoku_keys, kyoku_idx)

            clean_st = jax.vmap(clean_auto_reset_state)(states)
            pub = jax.vmap(encode_public_obs)(clean_st)
            pub["spatial_obs"] = pub["spatial_obs"].astype(jnp.float16).astype(jnp.float32)
            cp = clean_st.current_player.astype(jnp.int32)

            if single_policy:
                logits = model.apply(
                    cand_params,
                    spatial_obs=pub["spatial_obs"],
                    event_tokens=pub["event_tokens"],
                    event_mask=pub["event_mask"],
                    policy_and_backbone_only=True,
                )["policy_logits"].astype(jnp.float32)
            else:
                logits_c = model.apply(
                    cand_params,
                    spatial_obs=pub["spatial_obs"],
                    event_tokens=pub["event_tokens"],
                    event_mask=pub["event_mask"],
                    policy_and_backbone_only=True,
                )["policy_logits"].astype(jnp.float32)
                logits_b = model.apply(
                    base_params,
                    spatial_obs=pub["spatial_obs"],
                    event_tokens=pub["event_tokens"],
                    event_mask=pub["event_mask"],
                    policy_and_backbone_only=True,
                )["policy_logits"].astype(jnp.float32)
                logits = jnp.where((cp == cand_seats)[:, None], logits_c, logits_b)

            masked = jnp.where(pub["legal_mask"], logits / temp, NEG_INF)
            acts = (
                jnp.argmax(masked, axis=-1).astype(jnp.int32)
                if greedy
                else jax.vmap(jax.random.categorical)(k_acts, masked).astype(jnp.int32)
            )

            raw_next = jax.vmap(env.step)(states, acts, k_steps)
            next_states = jax.tree_util.tree_map(
                lambda old, new: jnp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), old, new),
                states,
                raw_next,
            )

            round_ended = (~done) & (
                (next_states.round_state.round != states.round_state.round)
                | (next_states.round_state.honba != states.round_state.honba)
                | (next_states.round_state.round_step < states.round_state.round_step)
                | next_states.terminated
            )
            next_kyoku_idx = kyoku_idx + (round_ended & ~next_states.terminated).astype(jnp.int32)

            def _verify_decks(_):
                expected = jax.vmap(
                    lambda key: Tile.from_tile_id_to_tile(jax.random.permutation(key, constants.TILE_IDS))
                )(k_steps)
                return jnp.any(expected != next_states.round_state.deck, axis=-1)

            mismatch = jax.lax.cond(
                jnp.any(round_ended & ~next_states.terminated),
                _verify_decks,
                lambda _: jnp.zeros((lanes,), jnp.bool_),
                None,
            )
            wall_mismatches += (round_ended & ~next_states.terminated & mismatch).astype(jnp.int32)
            overflow_count += (round_ended & (kyoku_idx >= k_max)).astype(jnp.int32)

            # Candidate-seat hand-level telemetry (excluding triple-ron voided rounds)
            is_ron = (~done) & (acts == Action.RON)
            is_triple_ron = is_ron & (jnp.sum(states.pending_winners.astype(jnp.int32), axis=-1) >= 2)
            is_valid_ron = is_ron & ~is_triple_ron
            is_valid_win = (~done) & ((acts == Action.TSUMO) | is_valid_ron)

            cand_won_step = is_valid_win & (cp == cand_seats)
            cand_dealt_step = is_valid_ron & (states.round_state.last_player.astype(jnp.int32) == cand_seats)

            rcw_now = jnp.where(is_triple_ron, jnp.bool_(False), round_cand_win | cand_won_step)
            rcd_now = jnp.where(is_triple_ron, jnp.bool_(False), round_cand_dealt | cand_dealt_step)
            commit = round_ended & ~round_aborted & ~is_triple_ron

            cand_wins = cand_wins + (commit & rcw_now).astype(jnp.int32)
            cand_deal_ins = cand_deal_ins + (commit & rcd_now).astype(jnp.int32)
            cand_riichis = cand_riichis + (round_ended & states.players.riichi[lane_idx, cand_seats]).astype(jnp.int32)
            cand_melds = cand_melds + (round_ended & (~states.players.is_hand_concealed[lane_idx, cand_seats])).astype(
                jnp.int32
            )
            rounds = rounds + round_ended.astype(jnp.int32)

            next_rcw = jnp.where(round_ended, jnp.bool_(False), rcw_now)
            next_rcd = jnp.where(round_ended, jnp.bool_(False), rcd_now)
            next_aborted = jnp.where(round_ended, jnp.bool_(False), round_aborted | is_triple_ron)

            return (
                next_states,
                next_rngs,
                step_idx + jnp.int32(1),
                next_kyoku_idx,
                rounds,
                cand_wins,
                cand_deal_ins,
                cand_riichis,
                cand_melds,
                next_rcw,
                next_rcd,
                next_aborted,
                wall_mismatches,
                overflow_count,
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
            z_bool,
            z_bool,
            z_i32,
            z_i32,
        )
        (
            final_states,
            _,
            final_step,
            _,
            rounds,
            cand_wins,
            cand_deal_ins,
            cand_riichis,
            cand_melds,
            _,
            _,
            _,
            wall_mismatches,
            overflow_count,
        ) = jax.lax.while_loop(cond_fn, body_fn, init_carry)

        all_ranks = compute_all_seat_ranks(final_states.round_state.score, final_states.round_state.init_wind)  # (L, 4)
        cand_rank = all_ranks[lane_idx, cand_seats]  # (L,) 0..3
        cand_pt = rank_pts_arr[cand_rank]  # (L,)
        finished = (final_states.terminated & ~final_states.truncated).astype(jnp.int32)
        timed_out = ((~finished.astype(jnp.bool_)) & (final_step >= jnp.int32(max_steps))).astype(jnp.int32)

        shape = (num_walls, NUM_PLAYERS)
        totals = {
            "rounds": rounds.reshape(shape),
            "cand_wins": cand_wins.reshape(shape),
            "cand_deal_ins": cand_deal_ins.reshape(shape),
            "cand_riichis": cand_riichis.reshape(shape),
            "cand_melds": cand_melds.reshape(shape),
            "finished": finished.reshape(shape),
            "truncated": final_states.truncated.reshape(shape),
            "wall_mismatches": wall_mismatches.reshape(shape),
            "overflow_rounds": overflow_count.reshape(shape),
            "timed_out": timed_out.reshape(shape),
        }
        return cand_rank.reshape(shape), cand_pt.reshape(shape), totals

    return _run_chunk


def build_duplicate_eval_chunk_fn(
    model_cfg: ModelConfig,
    dup_cfg: DuplicateEvalConfig,
    *,
    single_policy: bool = False,
) -> Callable[
    [Any, Any, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    Tuple[jnp.ndarray, jnp.ndarray, Dict[str, jnp.ndarray]],
]:
    """Compile a zero-recompile `@jax.jit` 1v3 fixed-wall duplicate chunk evaluator.

    Caches strictly on compile-time kernel parameters so independent and coupled
    (`common_play_keys=True`) evaluations share one compiled XLA executable.
    """
    return _build_duplicate_eval_chunk_fn_cached(
        model_cfg=model_cfg,
        temperature=float(dup_cfg.temperature),
        greedy=bool(dup_cfg.greedy),
        max_steps=int(dup_cfg.max_steps_per_game),
        rank_points=tuple(float(x) for x in dup_cfg.rank_points),
        single_policy=bool(single_policy),
    )


build_duplicate_eval_chunk_fn.cache_clear = _build_duplicate_eval_chunk_fn_cached.cache_clear  # type: ignore[attr-defined]


def paired_wall_bootstrap(
    wall_means: np.ndarray,
    *,
    num_samples: int = 10_000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap over `M` walls for exact 95% confidence intervals."""
    y = np.asarray(wall_means, dtype=np.float64).reshape(-1)
    m = y.shape[0]
    if m == 0 or not np.all(np.isfinite(y)):
        return {
            "mean": float("nan"),
            "se": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "prob_pos": float("nan"),
        }
    mean = float(np.mean(y))
    se = float(np.std(y, ddof=1) / np.sqrt(m)) if m > 1 else 0.0
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, m, size=(int(num_samples), m))
    boot_means = np.mean(y[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    prob_pos = float(np.mean(boot_means > 0.0))
    return {
        "mean": mean,
        "se": se,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "prob_pos": prob_pos,
    }


def evaluate_duplicate_128x4(
    model_cfg: ModelConfig,
    cand_params: Any,
    base_params: Any,
    dup_cfg: DuplicateEvalConfig = DuplicateEvalConfig(),
    *,
    wall_pool: Optional[Dict[str, np.ndarray]] = None,
    wall_pool_path: Optional[Path | str] = None,
    single_policy: Optional[bool] = None,
    verbose: bool = True,
) -> Dict[str, float]:
    """Run honest `num_walls x 4` fixed-wall duplicate evaluation with OOM-safe chunk halving.

    Returns exact wall-level aggregated `pt_mean`, `se_dup`, 10k paired bootstrap 95% CI,
    `avg_rank`, rank distribution, hand-level rates, and wall-clock runtime.
    """
    if wall_pool is None:
        if wall_pool_path is not None:
            wall_pool = build_or_load_duplicate_wall_pool(
                wall_pool_path,
                num_walls=dup_cfg.num_walls,
                max_kyokus_per_wall=dup_cfg.max_kyokus_per_wall,
                seed=dup_cfg.wall_pool_seed,
            )
        else:
            wall_pool = generate_duplicate_wall_pool(
                num_walls=dup_cfg.num_walls,
                max_kyokus_per_wall=dup_cfg.max_kyokus_per_wall,
                seed=dup_cfg.wall_pool_seed,
            )

    w_init_all = np.asarray(wall_pool["wall_init_keys"], dtype=np.uint32)[: int(dup_cfg.num_walls)]
    w_kyoku_all = np.asarray(wall_pool["kyoku_keys"], dtype=np.uint32)[: int(dup_cfg.num_walls)]
    if "initial_wall_decks" in wall_pool:
        initial_keys = jax.vmap(lambda key: jax.random.split(key)[1])(jnp.asarray(w_init_all))
        expected_initial = jax.vmap(
            lambda key: Tile.from_tile_id_to_tile(jax.random.permutation(key, constants.TILE_IDS))
        )(initial_keys)
        if not np.array_equal(np.asarray(expected_initial), wall_pool["initial_wall_decks"][: int(dup_cfg.num_walls)]):
            raise ValueError("Persisted initial decks do not match their keys")
    if "wall_decks" in wall_pool:
        expected = jax.vmap(
            jax.vmap(lambda key: Tile.from_tile_id_to_tile(jax.random.permutation(key, constants.TILE_IDS)))
        )(jnp.asarray(w_kyoku_all))
        if not np.array_equal(np.asarray(expected), wall_pool["wall_decks"][: int(dup_cfg.num_walls)]):
            raise ValueError("Persisted wall decks do not match their keys")
    num_walls = int(w_init_all.shape[0])

    # Independent stochastic play keys per (wall, rotation) while sharing the exact wall pool.
    play_root = jax.random.PRNGKey(int(dup_cfg.play_seed))
    play_keys_all = np.asarray(
        jax.device_get(jax.random.split(play_root, num_walls * NUM_PLAYERS)),
        dtype=np.uint32,
    ).reshape(num_walls, NUM_PLAYERS, 2)

    if dup_cfg.common_play_keys:
        play_keys_all = np.repeat(np.asarray(jax.random.split(play_root, num_walls))[:, None], 4, axis=1)
    if num_walls != int(dup_cfg.num_walls):
        raise ValueError("Duplicate wall pool is smaller than requested")
    use_single = (cand_params is base_params) if single_policy is None else bool(single_policy)
    chunk_walls = max(1, min(int(dup_cfg.chunk_walls), num_walls))
    chunk_fn = build_duplicate_eval_chunk_fn(model_cfg, dup_cfg, single_policy=use_single)

    compile_sec = 0.0
    while True:
        rank_chunks = []
        pt_chunks = []
        totals_chunks = []
        try:
            tc = time.perf_counter()
            warm = chunk_fn(
                cand_params,
                base_params,
                jnp.asarray(w_init_all[:chunk_walls]),
                jnp.asarray(w_kyoku_all[:chunk_walls]),
                jnp.asarray(play_keys_all[:chunk_walls].reshape(-1, 2)),
            )
            jax.block_until_ready(warm)
            compile_sec += time.perf_counter() - tc
            t0 = time.perf_counter()
            for start in range(0, num_walls, chunk_walls):
                end = min(start + chunk_walls, num_walls)
                actual_w = end - start
                if actual_w < chunk_walls:
                    # Pad final chunk statically so XLA never recompiles a tail shape.
                    pad_n = chunk_walls - actual_w
                    wi = np.concatenate(
                        [w_init_all[start:end], np.repeat(w_init_all[end - 1 : end], pad_n, axis=0)], axis=0
                    )
                    wk = np.concatenate(
                        [w_kyoku_all[start:end], np.repeat(w_kyoku_all[end - 1 : end], pad_n, axis=0)], axis=0
                    )
                    pk = np.concatenate(
                        [play_keys_all[start:end], np.repeat(play_keys_all[end - 1 : end], pad_n, axis=0)], axis=0
                    )
                else:
                    wi = w_init_all[start:end]
                    wk = w_kyoku_all[start:end]
                    pk = play_keys_all[start:end]

                ranks_j, pts_j, tot_j = chunk_fn(
                    cand_params,
                    base_params,
                    jnp.asarray(wi, dtype=jnp.uint32),
                    jnp.asarray(wk, dtype=jnp.uint32),
                    jnp.asarray(pk.reshape(chunk_walls * NUM_PLAYERS, 2), dtype=jnp.uint32),
                )
                ranks_np = np.asarray(jax.device_get(ranks_j))[:actual_w]
                pts_np = np.asarray(jax.device_get(pts_j))[:actual_w]
                tot_np = {k: np.asarray(jax.device_get(v))[:actual_w] for k, v in tot_j.items()}
                rank_chunks.append(ranks_np)
                pt_chunks.append(pts_np)
                totals_chunks.append(tot_np)
            break
        except Exception as exc:
            if not _is_compile_oom(exc) or chunk_walls <= 1:
                raise
            next_cw = max(1, chunk_walls // 2)
            if verbose:
                print(
                    f"[Phase1:DupEval] CompileTimeHbmOom at chunk_walls={chunk_walls}; retrying with chunk_walls={next_cw}",
                    flush=True,
                )
            chunk_walls = next_cw

    elapsed_sec = float(time.perf_counter() - t0)
    ranks = np.concatenate(rank_chunks, axis=0)  # (M, 4), 0..3
    pts = np.concatenate(pt_chunks, axis=0).astype(np.float64)  # (M, 4)
    totals = {k: np.concatenate([c[k] for c in totals_chunks], axis=0) for k in totals_chunks[0]}

    # Exact wall-level aggregation (M walls, each averaged over 4 rotations)
    valid_eval = bool(
        np.all(totals["finished"]) and not np.any(totals["truncated"]) and not np.any(totals["wall_mismatches"])
    )
    if not valid_eval:
        pts[:] = np.nan
    wall_pt = np.mean(pts, axis=1)  # (M,)
    wall_rank = np.mean(ranks.astype(np.float64) + 1.0, axis=1) if valid_eval else np.full(num_walls, np.nan)
    pt_boot = paired_wall_bootstrap(wall_pt, num_samples=dup_cfg.bootstrap_samples, seed=dup_cfg.play_seed)
    rank_boot = paired_wall_bootstrap(wall_rank, num_samples=dup_cfg.bootstrap_samples, seed=dup_cfg.play_seed + 1)

    total_games = int(ranks.size)
    se_indep = float(np.std(pts.reshape(-1), ddof=1) / np.sqrt(total_games)) if total_games > 1 else 0.0
    total_rounds = float(np.sum(totals["rounds"]))
    denom_r = max(total_rounds, 1.0)

    metrics = {
        "dup_max_wall_null_err": float(np.max(np.abs(wall_pt - np.mean(dup_cfg.rank_points)))),
        "dup_max_wall_rank_err": float(np.max(np.abs(wall_rank - 2.5))),
        "dup_valid": float(valid_eval),
        "dup_finished_games": float(np.sum(totals["finished"])),
        "dup_truncated_games": float(np.sum(totals["truncated"])),
        "dup_wall_mismatches": float(np.sum(totals["wall_mismatches"])),
        "dup_overflow_rounds": float(np.sum(totals["overflow_rounds"])),
        "dup_compile_warmup_sec": compile_sec,
        "dup_common_play_keys": float(dup_cfg.common_play_keys),
        "dup_num_walls": float(num_walls),
        "dup_total_games": float(total_games),
        "dup_chunk_walls": float(chunk_walls),
        "dup_pt_mean": pt_boot["mean"],
        "dup_se_dup": pt_boot["se"],
        "dup_se_indep": se_indep,
        "dup_variance_reduction_ratio": float(se_indep / max(pt_boot["se"], 1e-8)),
        "dup_pt_ci_low": pt_boot["ci_low"],
        "dup_pt_ci_high": pt_boot["ci_high"],
        "dup_pt_prob_pos": pt_boot["prob_pos"],
        "dup_avg_rank": rank_boot["mean"] if valid_eval else float("nan"),
        "dup_avg_rank_se": rank_boot["se"],
        "dup_avg_rank_ci_low": rank_boot["ci_low"],
        "dup_avg_rank_ci_high": rank_boot["ci_high"],
        "dup_rank_1_rate": float(np.mean(ranks == 0)),
        "dup_rank_2_rate": float(np.mean(ranks == 1)),
        "dup_rank_3_rate": float(np.mean(ranks == 2)),
        "dup_rank_4_rate": float(np.mean(ranks == 3)),
        "dup_win_rate": float(np.sum(totals["cand_wins"]) / denom_r),
        "dup_deal_in_rate": float(np.sum(totals["cand_deal_ins"]) / denom_r),
        "dup_riichi_rate": float(np.sum(totals["cand_riichis"]) / denom_r),
        "dup_meld_rate": float(np.sum(totals["cand_melds"]) / denom_r),
        "dup_avg_rounds_per_hanchan": float(total_rounds / max(total_games, 1)),
        "dup_timed_out_games": float(np.sum(totals["timed_out"])),
        "dup_elapsed_sec": elapsed_sec,
        "dup_games_per_sec": float(total_games / max(elapsed_sec, 1e-6)),
    }
    if verbose:
        print(
            f"[Phase1:DupEval] {num_walls}x4={total_games} games in {elapsed_sec:.1f}s "
            f"({metrics['dup_games_per_sec']:.1f} games/s) | "
            f"pt={metrics['dup_pt_mean']:+.2f} ± {metrics['dup_se_dup']:.2f} "
            f"(95% CI [{metrics['dup_pt_ci_low']:+.2f}, {metrics['dup_pt_ci_high']:+.2f}], "
            f"SE_indep={se_indep:.2f}) | avg_rank={metrics['dup_avg_rank']:.4f}",
            flush=True,
        )
    return metrics
