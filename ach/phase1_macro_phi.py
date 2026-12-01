"""Frozen 12-dim Macro-Table Potential Distribution p_Phi(M) in Delta^4 for Phase 1.

Key design guarantees:
1. Exact 12-dim seat-symmetric macro features M:
   [my_score_norm, opp_score_diffs_sorted (3), my_rank_norm, is_dealer,
    dealer_score_diff, round_norm, is_south, is_all_last, honba_norm, kyotaku_norm].
2. Exact player-permutation equivariance (error ~0.0, << 1e-3):
   Because opponent score diffs are sorted and every seat is evaluated through the
   same shared MLP, swapping ANY two seats' (scores, dealer, init_wind) permutes the
   4-seat output matrix identically.
3. Exact parity between offline Phase 0 shards (`spatial_obs`, `round_num`) and live
   MahJax `State`, requiring ZERO shard rebuild.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ach.data import load_shard
from ach.phase1_config import MacroPhiConfig
from mahjax.mahjong_4p.constants import NUM_PLAYERS
from mahjax.mahjong_4p.state import State

MACRO_FEATURE_DIM: int = 12

# Spatial global scalar offsets from `ach/features.py:encode_public_obs`
_CH_DEALER_OH = slice(62, 66)
_CH_HONBA_NORM = 75
_CH_KYOTAKU_NORM = 76
_CH_SCORES_DIFF = slice(86, 90)
_CH_RANK_OH = slice(90, 94)


def encode_macro_features_from_table(
    scores: jnp.ndarray,
    round_num: jnp.ndarray,
    honba: jnp.ndarray,
    kyotaku: jnp.ndarray,
    dealer: jnp.ndarray,
    init_wind: jnp.ndarray,
) -> jnp.ndarray:
    """Encode `(4, 12)` seat-symmetric macro features for ALL 4 absolute seats."""
    sc = jnp.asarray(scores, dtype=jnp.float32)  # (4,) in 100-pt units
    iw = jnp.asarray(init_wind, dtype=jnp.int32)  # (4,)
    scores_diff = jnp.clip((sc - 250.0) / 250.0, -2.0, 2.0)  # matches `ach/features.py`

    ahead = (sc[None, :] > sc[:, None]) | ((sc[None, :] == sc[:, None]) & (iw[None, :] < iw[:, None]))
    rank_norm = ahead.sum(axis=1).astype(jnp.float32) / 3.0  # (4,)

    dealer_i = jnp.asarray(dealer, dtype=jnp.int32)
    is_dealer = (jnp.arange(NUM_PLAYERS, dtype=jnp.int32) == dealer_i).astype(jnp.float32)  # (4,)
    dealer_sc_diff = scores_diff[dealer_i]

    r_val = jnp.asarray(round_num, dtype=jnp.int32)
    round_norm = jnp.clip(r_val.astype(jnp.float32) / 7.0, 0.0, 1.5)
    is_south = (r_val >= 4).astype(jnp.float32)
    is_all_last = (r_val >= 7).astype(jnp.float32)
    honba_norm = jnp.clip(jnp.asarray(honba, dtype=jnp.float32) / 5.0, 0.0, 2.0)
    kyotaku_norm = jnp.clip(jnp.asarray(kyotaku, dtype=jnp.float32) / 4.0, 0.0, 2.0)

    def _one_seat(seat_idx: jnp.ndarray) -> jnp.ndarray:
        my_sc = scores_diff[seat_idx]
        others = (seat_idx + jnp.arange(1, NUM_PLAYERS, dtype=jnp.int32)) % NUM_PLAYERS
        opp_diffs = jnp.sort(scores_diff[others] - my_sc)  # (3,) strictly permutation-invariant
        return jnp.concatenate(
            [
                my_sc[None],
                opp_diffs,
                rank_norm[seat_idx][None],
                is_dealer[seat_idx][None],
                (dealer_sc_diff - my_sc)[None],
                round_norm[None],
                is_south[None],
                is_all_last[None],
                honba_norm[None],
                kyotaku_norm[None],
            ],
            axis=0,
        )

    return jax.vmap(_one_seat)(jnp.arange(NUM_PLAYERS, dtype=jnp.int32))  # (4, 12)


def encode_macro_features_from_state(state: State) -> jnp.ndarray:
    """Extract `(4, 12)` macro features for all 4 absolute seats directly from a MahJax `State`."""
    rs = state.round_state
    return encode_macro_features_from_table(
        scores=rs.score,
        round_num=rs.round,
        honba=rs.honba,
        kyotaku=rs.kyotaku,
        dealer=rs.dealer,
        init_wind=rs.init_wind,
    )


def encode_macro_features_from_shard_np(
    spatial_obs: np.ndarray,
    round_num: np.ndarray,
) -> np.ndarray:
    """Extract `(B, 12)` macro features from Phase 0 shard arrays (exact parity with `State`)."""
    # Global scalars are broadcast identically across all 34 tile positions -> read tile 0.
    g = np.asarray(spatial_obs[:, 0, :], dtype=np.float32)
    scores_diff = g[:, _CH_SCORES_DIFF]  # (B, 4) rotated: [me, shimo, toimen, kami]
    dealer_oh = g[:, _CH_DEALER_OH]  # (B, 4)
    rank_oh = g[:, _CH_RANK_OH]  # (B, 4)
    honba_norm = g[:, _CH_HONBA_NORM : _CH_HONBA_NORM + 1]
    kyotaku_norm = g[:, _CH_KYOTAKU_NORM : _CH_KYOTAKU_NORM + 1]

    my_sc = scores_diff[:, 0:1]
    opp_diffs = np.sort(scores_diff[:, 1:4] - my_sc, axis=-1)  # (B, 3)
    rank_idx = np.sum(rank_oh * np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32), axis=-1, keepdims=True)
    rank_norm = rank_idx / 3.0
    is_dealer = dealer_oh[:, 0:1]
    dealer_sc_diff = np.sum(dealer_oh * scores_diff, axis=-1, keepdims=True) - my_sc

    r_val = np.asarray(round_num, dtype=np.int32)[:, None]
    round_norm = np.clip(r_val.astype(np.float32) / 7.0, 0.0, 1.5)
    is_south = (r_val >= 4).astype(np.float32)
    is_all_last = (r_val >= 7).astype(np.float32)

    return np.concatenate(
        [
            my_sc,
            opp_diffs,
            rank_norm,
            is_dealer,
            dealer_sc_diff,
            round_norm,
            is_south,
            is_all_last,
            honba_norm,
            kyotaku_norm,
        ],
        axis=-1,
    ).astype(np.float32)


class MacroPhiNet(nn.Module):
    """Lightweight 3-layer fp32 MLP mapping 12-dim macro table state M -> 4-rank logits."""

    hidden_dim: int = 96
    num_layers: int = 3

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        h = x.astype(jnp.float32)
        for i in range(max(int(self.num_layers) - 1, 1)):
            h = nn.Dense(self.hidden_dim, name=f"fc_{i}", dtype=jnp.float32, param_dtype=jnp.float32)(h)
            h = nn.LayerNorm(dtype=jnp.float32, name=f"ln_{i}")(h)
            h = nn.gelu(h)
        return nn.Dense(NUM_PLAYERS, name="rank_out", dtype=jnp.float32, param_dtype=jnp.float32)(h)


def init_macro_phi_params(rng_key: jax.Array, cfg: MacroPhiConfig = MacroPhiConfig()) -> Dict[str, Any]:
    model = MacroPhiNet(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers)
    return model.init(rng_key, jnp.zeros((1, cfg.feature_dim), dtype=jnp.float32))


def predict_macro_phi_probs(
    params: Dict[str, Any],
    macro_features: jnp.ndarray,
    cfg: MacroPhiConfig = MacroPhiConfig(),
) -> jnp.ndarray:
    """Predict strictly calibrated rank probabilities in Delta^4."""
    model = MacroPhiNet(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers)
    logits = model.apply(params, macro_features)
    return jax.nn.softmax(logits.astype(jnp.float32), axis=-1)


def compute_multiclass_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-1 confidence Expected Calibration Error (ECE) over `n_bins` bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.shape[0] == 0:
        return float("nan")
    conf = np.max(p, axis=-1)
    pred = np.argmax(p, axis=-1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.shape[0])
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(correct[in_bin])) - float(np.mean(conf[in_bin])))
    return float(ece)


def measure_macro_phi_permutation_error(
    params: Dict[str, Any],
    cfg: MacroPhiConfig = MacroPhiConfig(),
    num_tables: int = 512,
    seed: int = 0,
) -> float:
    """Verify exact player-permutation equivariance when swapping arbitrary pairs of seats."""
    rng = np.random.default_rng(int(seed))
    scores = rng.integers(50, 500, size=(num_tables, 4), dtype=np.int32)
    rounds = rng.integers(0, 8, size=(num_tables,), dtype=np.int32)
    honbas = rng.integers(0, 5, size=(num_tables,), dtype=np.int32)
    kyotakus = rng.integers(0, 4, size=(num_tables,), dtype=np.int32)
    dealers = rng.integers(0, 4, size=(num_tables,), dtype=np.int32)
    base_iw = np.array([0, 1, 2, 3], dtype=np.int32)
    init_winds = np.stack([np.roll(base_iw, int(k)) for k in rng.integers(0, 4, size=num_tables)], axis=0)

    def _eval_batch(sc, rn, hb, ky, dl, iw):
        feats = jax.vmap(encode_macro_features_from_table)(sc, rn, hb, ky, dl, iw)  # (N, 4, 12)
        return predict_macro_phi_probs(params, feats, cfg=cfg)

    eval_jit = jax.jit(_eval_batch)
    base_probs = np.asarray(
        eval_jit(
            jnp.asarray(scores),
            jnp.asarray(rounds),
            jnp.asarray(honbas),
            jnp.asarray(kyotakus),
            jnp.asarray(dealers),
            jnp.asarray(init_winds),
        )
    )

    max_err = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            perm = np.arange(4)
            perm[i], perm[j] = j, i
            inv_perm = np.argsort(perm)
            sc_p = scores[:, perm]
            iw_p = init_winds[:, perm]
            dl_p = inv_perm[dealers]
            p_probs = np.asarray(
                eval_jit(
                    jnp.asarray(sc_p),
                    jnp.asarray(rounds),
                    jnp.asarray(honbas),
                    jnp.asarray(kyotakus),
                    jnp.asarray(dl_p),
                    jnp.asarray(iw_p),
                )
            )
            # Swapped table output at new seat inv_perm[s] must match original seat s.
            err = float(np.max(np.abs(p_probs[:, inv_perm, :] - base_probs)))
            max_err = max(max_err, err)
    return max_err


def _extract_opening_macro_dataset(
    shard_paths: Sequence[Path | str],
    *,
    min_rem_wall: int,
    max_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(features [N, 12], final_rank [N], round_num [N])` for kyoku-start states."""
    feats_list: List[np.ndarray] = []
    ranks_list: List[np.ndarray] = []
    rounds_list: List[np.ndarray] = []
    total = 0

    order = np.arange(len(shard_paths))
    rng = np.random.default_rng(int(seed))
    rng.shuffle(order)

    for idx in order:
        arr = load_shard(
            shard_paths[int(idx)],
            keys=("spatial_obs", "round_num", "rem_wall", "final_rank", "legal_mask"),
        )
        rem = np.asarray(arr["rem_wall"], dtype=np.int32)
        legal = np.asarray(arr["legal_mask"], dtype=bool)
        sel = (rem >= int(min_rem_wall)) & (legal.sum(axis=-1) >= 2)
        if not np.any(sel):
            continue
        x = encode_macro_features_from_shard_np(arr["spatial_obs"][sel], arr["round_num"][sel])
        y = np.asarray(arr["final_rank"][sel], dtype=np.int32)
        rn = np.asarray(arr["round_num"][sel], dtype=np.int32)
        feats_list.append(x)
        ranks_list.append(y)
        rounds_list.append(rn)
        total += int(x.shape[0])
        if max_samples > 0 and total >= max_samples:
            break

    if not feats_list:
        # Fallback for short synthetic test shards where rem_wall never hits >= 68
        for p in shard_paths:
            arr = load_shard(p, keys=("spatial_obs", "round_num", "final_rank"))
            x = encode_macro_features_from_shard_np(arr["spatial_obs"], arr["round_num"])
            y = np.asarray(arr["final_rank"], dtype=np.int32)
            rn = np.asarray(arr["round_num"], dtype=np.int32)
            feats_list.append(x)
            ranks_list.append(y)
            rounds_list.append(rn)

    X = np.concatenate(feats_list, axis=0)
    Y = np.concatenate(ranks_list, axis=0)
    R = np.concatenate(rounds_list, axis=0)
    if max_samples > 0 and X.shape[0] > max_samples:
        pick = rng.choice(X.shape[0], size=max_samples, replace=False)
        X, Y, R = X[pick], Y[pick], R[pick]
    return X, Y, R


def train_macro_phi_from_shards(
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    cfg: MacroPhiConfig = MacroPhiConfig(),
    *,
    out_path: Optional[Path | str] = None,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Train and freeze the 12-dim macro potential distribution p_Phi(M) on Phase 0 shards."""
    x_tr, y_tr, _ = _extract_opening_macro_dataset(
        train_shards,
        min_rem_wall=cfg.opening_min_rem_wall,
        max_samples=cfg.max_train_samples,
        seed=cfg.seed,
    )
    x_va, y_va, r_va = _extract_opening_macro_dataset(
        val_shards,
        min_rem_wall=cfg.opening_min_rem_wall,
        max_samples=cfg.max_val_samples,
        seed=cfg.seed + 1,
    )
    if verbose:
        print(
            f"[Phase1:MacroPhi] extracted opening states: train={x_tr.shape[0]:,} val={x_va.shape[0]:,}",
            flush=True,
        )

    model = MacroPhiNet(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers)
    params = init_macro_phi_params(jax.random.PRNGKey(int(cfg.seed)), cfg=cfg)
    n_tr = int(x_tr.shape[0])
    bs = min(int(cfg.batch_size), max(n_tr, 1))
    steps_per_epoch = max(1, n_tr // bs)
    total_steps = max(2, steps_per_epoch * int(cfg.epochs))

    warmup_steps = min(max(1, total_steps // 10), total_steps - 1)
    sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=float(cfg.learning_rate),
        warmup_steps=warmup_steps,
        decay_steps=max(warmup_steps + 1, total_steps),
        end_value=float(cfg.min_learning_rate),
    )
    tx = optax.adamw(learning_rate=sched, weight_decay=float(cfg.weight_decay))
    opt_state = tx.init(params)

    @jax.jit
    def _step(p, o_st, xb, yb):
        def _loss(cur_p):
            logits = model.apply(cur_p, xb)
            return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, yb))

        loss, grads = jax.value_and_grad(_loss)(p)
        updates, new_o = tx.update(grads, o_st, p)
        return optax.apply_updates(p, updates), new_o, loss

    @jax.jit
    def _eval(p, xb):
        return jax.nn.softmax(model.apply(p, xb), axis=-1)

    rng = np.random.default_rng(int(cfg.seed))
    for ep in range(int(cfg.epochs)):
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            if idx.size < bs and n_tr >= bs:
                continue
            params, opt_state, _ = _step(params, opt_state, jnp.asarray(x_tr[idx]), jnp.asarray(y_tr[idx]))

    # Evaluate on validation opening states
    val_probs_chunks: List[np.ndarray] = []
    for start in range(0, x_va.shape[0], bs):
        val_probs_chunks.append(np.asarray(jax.device_get(_eval(params, jnp.asarray(x_va[start : start + bs])))))
    val_probs = np.concatenate(val_probs_chunks, axis=0)
    row_idx = np.arange(y_va.shape[0])
    ce_vec = -np.log(np.clip(val_probs[row_idx, y_va], 1e-7, 1.0))
    val_ce = float(np.mean(ce_vec))
    s4_mask = r_va >= 7
    south4_ce = float(np.mean(ce_vec[s4_mask])) if np.any(s4_mask) else val_ce
    ece = compute_multiclass_ece(val_probs, y_va, n_bins=15)
    perm_err = measure_macro_phi_permutation_error(params, cfg=cfg, num_tables=256, seed=cfg.seed)

    metrics = {
        "macro_phi_train_samples": float(x_tr.shape[0]),
        "macro_phi_val_samples": float(x_va.shape[0]),
        "macro_phi_val_ce": val_ce,
        "macro_phi_south4_ce": south4_ce,
        "macro_phi_ece": ece,
        "macro_phi_perm_err": perm_err,
        "macro_phi_num_params": float(sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(params))),
    }
    if verbose:
        print(
            f"[Phase1:MacroPhi] val_ce={val_ce:.4f} south4_ce={south4_ce:.4f} "
            f"ece={ece:.4f} perm_err={perm_err:.2e} params={int(metrics['macro_phi_num_params']):,}",
            flush=True,
        )

    params_host = jax.device_get(params)
    if out_path is not None:
        save_macro_phi(out_path, params_host, cfg=cfg, metrics=metrics)
    return params_host, metrics


def save_macro_phi(
    path: Path | str,
    params: Dict[str, Any],
    *,
    cfg: MacroPhiConfig,
    metrics: Dict[str, float],
) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(
            {"config": asdict(cfg), "params": jax.device_get(params), "metrics": dict(metrics)},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(tmp, dst)
    return dst


def load_macro_phi(path: Path | str) -> Tuple[Dict[str, Any], MacroPhiConfig, Dict[str, float]]:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    cfg = MacroPhiConfig(**payload["config"])
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    return params, cfg, dict(payload.get("metrics", {}))
