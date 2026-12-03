"""Frozen 12-dim macro distribution with seat order and tie priority preserved.

The 12 inputs contain four ordered scores, initial self wind, relative dealer
wind, round, honba, kyotaku, current rank, south and all-last indicators. No
opponent score sorting: future dealer opportunities and tie priorities survive.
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
    sc = jnp.asarray(scores, dtype=jnp.float32)
    iw = jnp.asarray(init_wind, dtype=jnp.int32)
    rn = jnp.asarray(round_num, dtype=jnp.float32)

    # Canonicalize by physical starting wind, not array/player ID. This preserves
    # clockwise order and tie priority under arbitrary relabeling of player IDs.
    def _one_seat(seat):
        order = jnp.argsort((iw - iw[seat]) % 4)
        ahead = (sc > sc[seat]) | ((sc == sc[seat]) & (iw < iw[seat]))
        return jnp.concatenate(
            [
                (sc[order] - 250.0) / 250.0,
                jnp.array(
                    [
                        iw[seat] / 3.0,
                        ((iw[dealer] - iw[seat]) % 4) / 3.0,
                        rn / 7.0,
                        honba / 5.0,
                        kyotaku / 4.0,
                        jnp.sum(ahead) / 3.0,
                        (rn >= 4).astype(jnp.float32),
                        (rn >= 7).astype(jnp.float32),
                    ],
                    dtype=jnp.float32,
                ),
            ]
        )

    return jax.vmap(_one_seat)(jnp.arange(4))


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
    g = np.asarray(spatial_obs[:, 0, :], dtype=np.float32)
    # Recover integer score units before normalization, removing fp16 storage
    # roundoff. Source-backed production data does not use these clipped shards.
    sc = np.rint(g[:, _CH_SCORES_DIFF] * 250.0 + 250.0).astype(np.int32)
    dl = np.argmax(g[:, _CH_DEALER_OH], axis=-1)
    rn = np.asarray(round_num, dtype=np.int32)
    iw = (np.arange(4)[None, :] + (rn - dl)[:, None]) % 4
    hb = np.rint(g[:, _CH_HONBA_NORM] * 5).astype(np.int32)
    ky = np.rint(g[:, _CH_KYOTAKU_NORM] * 4).astype(np.int32)
    return np.asarray(jax.vmap(encode_macro_features_from_table)(sc, rn, hb, ky, dl, iw))[:, 0, :]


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
    logits = model.apply({"params": params["params"]}, macro_features)
    temperature = jnp.asarray(params.get("temperature", 1.0), dtype=jnp.float32)
    return jax.nn.softmax(logits.astype(jnp.float32) / temperature, axis=-1)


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
    allow_legacy: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(features [N, 12], final_rank [N], round_num [N])` for kyoku-start states."""
    if not shard_paths:
        raise ValueError("MacroPhi requires source opening datasets")
    first = load_shard(shard_paths[0], keys=("features", "final_rank", "round_num", "game_id"))
    if "features" in first:
        arrays = [load_shard(p, keys=("features", "final_rank", "round_num", "game_id")) for p in shard_paths]
        return tuple(np.concatenate([a[k] for a in arrays]) for k in ("features", "final_rank", "round_num"))
    if not allow_legacy:
        raise ValueError(
            "Production MacroPhi requires exact pre-deal source datasets; decision shards are insufficient"
        )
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
        allow_legacy=cfg.allow_legacy_shards,
    )
    x_va, y_va, r_va = _extract_opening_macro_dataset(
        val_shards,
        min_rem_wall=cfg.opening_min_rem_wall,
        max_samples=cfg.max_val_samples,
        seed=cfg.seed + 1,
        allow_legacy=cfg.allow_legacy_shards,
    )
    source_backed = "features" in load_shard(train_shards[0], keys=("features",))
    if source_backed:
        gids = np.concatenate([load_shard(p, keys=("game_id",))["game_id"] for p in train_shards])
        val_gids = np.concatenate([load_shard(p, keys=("game_id",))["game_id"] for p in val_shards])
        if np.intersect1d(gids, val_gids).size:
            raise ValueError("MacroPhi train/validation game overlap")
        unique = np.random.default_rng(cfg.seed).permutation(np.unique(gids))
        if len(unique) < 3:
            raise ValueError("MacroPhi requires at least three training games for independent calibration")
        cal_mask = np.isin(gids, unique[: max(1, len(unique) // 10)])
    else:
        cal_mask = np.arange(len(x_tr)) % 5 == 0
    x_cal, y_cal = x_tr[cal_mask], y_tr[cal_mask]
    x_tr, y_tr = x_tr[~cal_mask], y_tr[~cal_mask]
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
    best_ce, best_params = float("inf"), params
    for ep in range(int(cfg.epochs)):
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, bs):
            idx = perm[start : start + bs]
            if idx.size < bs and n_tr >= bs:
                continue
            params, opt_state, _ = _step(params, opt_state, jnp.asarray(x_tr[idx]), jnp.asarray(y_tr[idx]))

        cal_probs = np.concatenate(
            [np.asarray(_eval(params, jnp.asarray(x_cal[i : i + bs]))) for i in range(0, len(x_cal), bs)]
        )
        cal_ce = float(np.mean(-np.log(np.clip(cal_probs[np.arange(len(y_cal)), y_cal], 1e-7, 1.0))))
        if cal_ce < best_ce:
            best_ce, best_params = cal_ce, params
    params = best_params
    cal_logits = np.concatenate(
        [np.asarray(model.apply(params, jnp.asarray(x_cal[i : i + bs]))) for i in range(0, len(x_cal), bs)]
    )
    temperatures = np.linspace(0.7, 1.5, 81)

    def _cal_ce(temp):
        z = cal_logits.astype(np.float64) / temp
        z -= z.max(axis=-1, keepdims=True)
        return float(np.mean(np.log(np.exp(z).sum(axis=-1)) - z[np.arange(len(y_cal)), y_cal]))

    temperature = float(min(temperatures, key=_cal_ce))
    # Evaluate on validation opening states
    val_probs_chunks: List[np.ndarray] = []
    for start in range(0, x_va.shape[0], bs):
        val_probs_chunks.append(np.asarray(jax.device_get(_eval(params, jnp.asarray(x_va[start : start + bs])))))
    raw_probs = np.concatenate(val_probs_chunks, axis=0)
    val_logits = np.log(np.clip(raw_probs, 1e-30, 1.0)) / temperature
    val_probs = np.exp(val_logits - val_logits.max(axis=-1, keepdims=True))
    val_probs /= val_probs.sum(axis=-1, keepdims=True)
    params = dict(params, temperature=jnp.float32(temperature))
    row_idx = np.arange(y_va.shape[0])
    ce_vec = -np.log(np.clip(val_probs[row_idx, y_va], 1e-7, 1.0))
    val_ce = float(np.mean(ce_vec))
    s4_mask = r_va >= 7
    south4_ce = float(np.mean(ce_vec[s4_mask])) if np.any(s4_mask) else float("nan")
    ece = compute_multiclass_ece(val_probs, y_va, n_bins=15)
    perm_err = measure_macro_phi_permutation_error(params, cfg=cfg, num_tables=256, seed=cfg.seed)

    metrics = {
        "macro_phi_source_backed": float(source_backed),
        "macro_phi_temperature": temperature,
        "macro_phi_south4_samples": float(s4_mask.sum()),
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
            {"format_version": 2, "config": asdict(cfg), "params": jax.device_get(params), "metrics": dict(metrics)},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(tmp, dst)
    return dst


def load_macro_phi(path: Path | str) -> Tuple[Dict[str, Any], MacroPhiConfig, Dict[str, float]]:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if payload.get("format_version") != 2:
        raise ValueError("Stale MacroPhi cache; rebuild with the source-backed Phase 1 pipeline")
    cfg = MacroPhiConfig(**payload["config"])
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), payload["params"])
    return params, cfg, dict(payload.get("metrics", {}))
