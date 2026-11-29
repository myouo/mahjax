"""Phase 0-B: Train Birkhoff Doubly-Stochastic (4, 4) Global Reward Predictor (`GRP_base`).

Trains `GRPNet` with 4-seat placement cross-entropy on complete-hanchan shards.
Reports Brier score, ECE, and Birkhoff polytope row/col conservation error.
After Phase 0-B, `GRP_base` is FROZEN as the DAG Fire-Wall for all input-side analytical priors.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from mahjong_rl.algo.sovereign_v6 import (
    compute_birkhoff_error,
    compute_ece_4rank,
    make_weight_decay_mask,
    replicate_for_pmap,
    shard_for_pmap,
)
from mahjong_rl.config import GRPConfig
from mahjong_rl.data.shard_loader import ShardBatchLoader
from mahjong_rl.models.grp import GRP_FEATURE_DIM, GRPNet


def train_grp(
    shard_paths: Sequence[Path | str],
    cfg: GRPConfig = GRPConfig(),
    seed: int = 0,
    verbose: bool = True,
) -> Tuple[GRPNet, Any, List[Dict[str, float]]]:
    """Train `GRPNet` to predict Birkhoff `(4, 4)` final hanchan placement distributions."""
    model = GRPNet(config=cfg)
    rng = jax.random.PRNGKey(seed)
    dummy_x = jnp.zeros((2, GRP_FEATURE_DIM), dtype=jnp.float32)
    params = model.init(rng, dummy_x)

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=cfg.lr, weight_decay=1e-4, mask=make_weight_decay_mask),
    )
    opt_state = optimizer.init(params)

    n_devices = jax.local_device_count()
    if n_devices > 1 and cfg.batch_size % n_devices != 0:
        raise ValueError(
            f"GRP batch_size={cfg.batch_size} must be divisible by the {n_devices} local devices"
        )
    use_pmap = n_devices > 1
    per_dev = cfg.batch_size // n_devices if use_pmap else cfg.batch_size

    def _train_step_body(params, opt_state, grp_feat, target_4x4, *, sync: bool):
        def loss_fn(p):
            probs = model.apply(p, grp_feat)  # (B, 4, 4)
            log_p = jnp.log(jnp.clip(probs, 1e-7, 1.0))
            ce = -jnp.sum(target_4x4 * log_p, axis=-1)  # (B, 4)
            loss = jnp.mean(ce)
            return loss, probs

        (loss, probs), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        if sync:
            grads = jax.lax.pmean(grads, axis_name="devices")
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        birkhoff_err = compute_birkhoff_error(probs)
        brier = jnp.mean(jnp.sum((probs - target_4x4) ** 2, axis=-1))
        if sync:
            loss = jax.lax.pmean(loss, axis_name="devices")
            brier = jax.lax.pmean(brier, axis_name="devices")
            birkhoff_err = jax.lax.pmax(birkhoff_err, axis_name="devices")
        return params, opt_state, loss, brier, birkhoff_err, probs

    # Params/opt/batch are all consumed and returned fresh; donation avoids the
    # extra live copies of the small GRP model and the batch tiles.
    train_step = (
        jax.pmap(
            lambda p, o, f, t: _train_step_body(p, o, f, t, sync=True),
            axis_name="devices",
            donate_argnums=(0, 1),
        )
        if use_pmap
        else jax.jit(
            lambda p, o, f, t: _train_step_body(p, o, f, t, sync=False),
            donate_argnums=(0, 1),
        )
    )
    params_exec = replicate_for_pmap(params, n_devices) if use_pmap else params
    opt_state_exec = replicate_for_pmap(opt_state, n_devices) if use_pmap else opt_state

    if verbose:
        print(
            f"[Phase 0-B GRP] shards={len(shard_paths)} | bs={cfg.batch_size} | epochs={cfg.num_epochs}",
            flush=True,
        )
    t_all = time.perf_counter()
    history: List[Dict[str, float]] = []
    for epoch in range(cfg.num_epochs):
        t_ep = time.perf_counter()
        loader = ShardBatchLoader(
            shard_paths,
            batch_size=cfg.batch_size,
            shuffle=True,
            suit_augment=False,
            drop_last=True,
            keys=("grp_features", "final_rank_matrix_4x4"),
            seed=seed + epoch,
        )
        loss_acc = jnp.array(0.0, dtype=jnp.float32)
        brier_acc = jnp.array(0.0, dtype=jnp.float32)
        max_b_err = jnp.array(0.0, dtype=jnp.float32)
        n_batches = 0
        last_probs = None
        last_tgt = None
        for batch in loader:
            grp_f = jnp.asarray(batch["grp_features"], dtype=jnp.float32)
            tgt = jnp.asarray(batch["final_rank_matrix_4x4"], dtype=jnp.float32)
            if use_pmap:
                grp_f = shard_for_pmap(
                    grp_f.reshape((n_devices, per_dev) + grp_f.shape[1:]), n_devices
                )
                tgt = shard_for_pmap(
                    tgt.reshape((n_devices, per_dev) + tgt.shape[1:]), n_devices
                )
            params_exec, opt_state_exec, loss, brier, b_err, probs = train_step(
                params_exec, opt_state_exec, grp_f, tgt
            )
            if use_pmap:
                loss = loss[0]
                brier = brier[0]
                b_err = b_err[0]
            loss_acc = loss_acc + loss
            brier_acc = brier_acc + brier
            max_b_err = jnp.maximum(max_b_err, b_err)
            last_probs = probs
            last_tgt = batch["final_rank_matrix_4x4"]
            n_batches += 1

        if last_probs is not None:
            probs_host = np.asarray(jax.device_get(last_probs))
            if use_pmap:
                probs_host = probs_host.reshape((cfg.batch_size,) + probs_host.shape[2:])
            ece = compute_ece_4rank(probs_host, last_tgt)
        else:
            ece = 0.0
        denom = max(n_batches, 1)
        row = {
            "epoch": float(epoch),
            "grp_ce": float(loss_acc) / denom,
            "grp_brier": float(brier_acc) / denom,
            "grp_ece": float(ece),
            "grp_birkhoff_err": float(max_b_err),
        }
        history.append(row)
        if verbose:
            ep_s = time.perf_counter() - t_ep
            rem_s = ((time.perf_counter() - t_all) / (epoch + 1)) * (cfg.num_epochs - epoch - 1)
            print(
                f"[Phase 0-B GRP] ep {epoch + 1}/{cfg.num_epochs} ({n_batches} batches, {ep_s:.1f}s) | "
                f"ce={row['grp_ce']:.4f} brier={row['grp_brier']:.4f} ece={row['grp_ece']:.4f} "
                f"birkhoff={row['grp_birkhoff_err']:.2e} | ETA={rem_s/60:.1f}m",
                flush=True,
            )

    if use_pmap:
        params = jax.tree_util.tree_map(lambda x: x[0], params_exec)
    else:
        params = params_exec
    return model, params, history
