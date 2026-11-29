"""Phase 3: Offline Behavioral-Space Self-Distillation (`SD-TAP`).

Distills the behavioral ensemble of the last `K` outer-epoch R-NaD snapshots:
    p_ens(a | s) = (1 / K) * sum_{k=1}^K pi_k(a | s)
into a SINGLE deployable `SovereignPolicyNet` (`params_deploy`) by minimizing exact
forward KL `KL(p_ens || pi_deploy)`, achieving Nash-equilibrium time-averaging without
weight-space mode collapse and with ZERO extra deployment latency!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import optax

from mahjong_rl.algo.sovereign_v6 import (
    make_weight_decay_mask,
    masked_categorical_log_probs,
    masked_categorical_probs,
    masked_kl_divergence,
    masked_mean,
    replicate_for_pmap,
    shard_for_pmap,
)
from mahjong_rl.config import ModelConfig
from mahjong_rl.data.shard_loader import ShardBatchLoader
from mahjong_rl.models.belief import BeliefNet
from mahjong_rl.models.equivariant import SovereignPolicyNet
from mahjong_rl.models.grp import GRPNet
from mahjong_rl.trainers.train_bc import _compute_batch_trinity


def distill_sdtap(
    shard_paths: Sequence[Path | str],
    snapshot_params_list: Sequence[Any],
    belief_model: BeliefNet,
    belief_ema_params: Any,
    grp_model: GRPNet,
    grp_base_params: Any,
    model_cfg: ModelConfig = ModelConfig(),
    *,
    belief_t_cal: float = 1.0,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    num_epochs: int = 2,
    seed: int = 0,
    verbose: bool = True,
) -> Tuple[SovereignPolicyNet, Any, List[Dict[str, float]]]:
    """Distill the behavioral average of `snapshot_params_list` into a single `SovereignPolicyNet`."""
    if not snapshot_params_list:
        raise ValueError("distill_sdtap requires at least one policy snapshot")

    model = SovereignPolicyNet(config=model_cfg)
    # Warm-start student from the latest outer snapshot for instant convergence
    params_deploy = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), snapshot_params_list[-1])
    stacked_snaps = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *snapshot_params_list)

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=lr, weight_decay=weight_decay, mask=make_weight_decay_mask),
    )
    opt_state = optimizer.init(params_deploy)

    n_devices = jax.local_device_count()
    if n_devices > 1 and batch_size % n_devices != 0:
        raise ValueError(
            f"SD-TAP batch_size={batch_size} must be divisible by the {n_devices} local devices"
        )
    use_pmap = n_devices > 1
    per_dev = batch_size // n_devices if use_pmap else batch_size
    # Frozen inputs are explicit pmap arguments, not closed-over constants:
    # a constant left on device 0 is incompatible with the sharded pmap inputs
    # on v5e/T4 and fails at trace time.
    belief_ema_exec = replicate_for_pmap(belief_ema_params, n_devices) if use_pmap else belief_ema_params
    grp_base_exec = replicate_for_pmap(grp_base_params, n_devices) if use_pmap else grp_base_params
    stacked_snaps_exec = replicate_for_pmap(stacked_snaps, n_devices) if use_pmap else stacked_snaps

    def _distill_step_body(p_student, o_state, batch, belief_p, grp_p, snaps, *, sync: bool):
        w_me, (du_ron_3opp, du_ron_87, du_agari_3, du_ryu, call_threat) = _compute_batch_trinity(
            belief_model,
            jax.lax.stop_gradient(belief_p),
            belief_t_cal,
            grp_model,
            jax.lax.stop_gradient(grp_p),
            batch,
            rng_key=None,
            utility_dropout=0.0,
        )
        mask = batch["action_mask"].astype(jnp.bool_)
        active = jnp.sum(mask.astype(jnp.int32), axis=-1) >= 2

        pol_in = dict(
            planes=batch["planes"],
            delta_u_ron_3opp=jax.lax.stop_gradient(du_ron_3opp),
            call_threat_plane=jax.lax.stop_gradient(call_threat),
            scalars=batch["scalars"],
            river_tokens=batch["river_tokens"],
            river_tile_ids=batch["river_tile_ids"],
            river_valid_mask=batch["river_valid_mask"],
            last_draw_type=batch["last_draw_type"],
            is_last_draw_red=batch["is_last_draw_red"],
            target_type=batch["target_type"],
            target_is_red=batch["target_is_red"],
            w_ego=w_me,
            delta_u_agari_3=jax.lax.stop_gradient(du_agari_3),
            delta_u_ryuukyoku=jax.lax.stop_gradient(du_ryu),
            delta_u_ron_87=jax.lax.stop_gradient(du_ron_87),
            legal_action_mask=mask,
        )

        # Compute exact behavioral ensemble average p_ens = (1/K) sum_k softmax(logits_k)
        def eval_one_snap(p_snap):
            lg = model.apply(p_snap, **pol_in)
            return masked_categorical_probs(lg, mask)

        snap_probs = jax.vmap(eval_one_snap)(snaps)  # (K, B, 87)
        p_ens = jax.lax.stop_gradient(jnp.mean(snap_probs, axis=0))
        p_ens = jnp.where(mask, jnp.maximum(p_ens, 1e-12), 0.0)
        p_ens = p_ens / jnp.maximum(jnp.sum(p_ens, axis=-1, keepdims=True), 1e-12)
        log_p_ens = jnp.where(mask, jnp.log(jnp.maximum(p_ens, 1e-12)), -1e9)

        def loss_fn(p):
            s_logits = model.apply(p, **pol_in)
            log_s = masked_categorical_log_probs(s_logits, mask)
            kl = masked_kl_divergence(p_ens, log_p_ens, log_s, mask)
            loss = masked_mean(kl, active)
            return loss, {"sdtap_kl": loss}

        (_, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_student)
        if sync:
            grads = jax.lax.pmean(grads, axis_name="devices")
        updates, o_state = optimizer.update(grads, o_state, p_student)
        p_student = optax.apply_updates(p_student, updates)
        if sync:
            metrics = jax.lax.pmean(metrics, axis_name="devices")
        return p_student, o_state, metrics

    # Student params/opt and the batch are consumed; the frozen belief/GRP
    # parameters and the snapshot stack are reused for every minibatch and must
    # not be donated.
    distill_step = (
        jax.pmap(
            lambda p, o, b, bp, gp, sn: _distill_step_body(
                p, o, b, bp, gp, sn, sync=True
            ),
            axis_name="devices",
            donate_argnums=(0, 1),
        )
        if use_pmap
        else jax.jit(
            lambda p, o, b, bp, gp, sn: _distill_step_body(
                p, o, b, bp, gp, sn, sync=False
            ),
            donate_argnums=(0, 1),
        )
    )
    params_exec = replicate_for_pmap(params_deploy, n_devices) if use_pmap else params_deploy
    opt_state_exec = replicate_for_pmap(opt_state, n_devices) if use_pmap else opt_state

    req_keys = (
        "planes",
        "scalars",
        "river_tokens",
        "river_tile_ids",
        "river_valid_mask",
        "last_draw_type",
        "is_last_draw_red",
        "target_type",
        "target_is_red",
        "action_mask",
        "current_player",
        "w_table_abs",
        "table_scores",
        "table_round_num",
        "table_round_limit",
        "table_honba",
        "table_kyotaku",
        "table_dealer",
        "table_init_wind",
        "table_wall_rem",
    )
    if verbose:
        print(
            f"[Phase 3 SD-TAP] snapshots={len(snapshot_params_list)} | shards={len(shard_paths)} | "
            f"bs={batch_size} | epochs={num_epochs}",
            flush=True,
        )
    history: List[Dict[str, float]] = []
    for epoch in range(num_epochs):
        t_ep = time.perf_counter()
        loader = ShardBatchLoader(
            shard_paths,
            batch_size=batch_size,
            shuffle=True,
            suit_augment=False,
            drop_last=True,
            keys=req_keys,
            seed=seed + epoch,
        )
        kl_acc = jnp.array(0.0, dtype=jnp.float32)
        n_steps = 0
        for batch_np in loader:
            batch = {k: jnp.asarray(batch_np[k]) for k in req_keys}
            if use_pmap:
                batch = {
                    k: shard_for_pmap(
                        v.reshape((n_devices, per_dev) + v.shape[1:]), n_devices
                    )
                    for k, v in batch.items()
                }
            params_exec, opt_state_exec, metrics = distill_step(
                params_exec,
                opt_state_exec,
                batch,
                belief_ema_exec,
                grp_base_exec,
                stacked_snaps_exec,
            )
            kl_step = metrics["sdtap_kl"][0] if use_pmap else metrics["sdtap_kl"]
            kl_acc = kl_acc + kl_step
            n_steps += 1
        mean_kl = float(jax.device_get(kl_acc)) / max(n_steps, 1)
        history.append({"epoch": float(epoch), "sdtap_kl": mean_kl})
        if verbose:
            print(
                f"[Phase 3 SD-TAP] ep {epoch + 1}/{num_epochs} ({n_steps} batches, {time.perf_counter() - t_ep:.1f}s) | "
                f"sdtap_kl={mean_kl:.5f}",
                flush=True,
            )

    if use_pmap:
        params_deploy = jax.tree_util.tree_map(lambda x: x[0], params_exec)
    else:
        params_deploy = params_exec
    return model, params_deploy, history
