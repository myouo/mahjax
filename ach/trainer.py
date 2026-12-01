"""Sovereign-Next Phase 0 Trainer: AdamW + Cosine Schedule + EMA + SPMD + Buffer Donation + Early Stopping.

JAX / TPU Performance & Engineering Guarantees:
- Automatic SPMD multi-device data parallelism via `jax.sharding.Mesh` + `NamedSharding` when
  `jax.local_device_count() > 1` and `batch_size % n_devices == 0`.
- `donate_argnums=(0, 1, 2)` on `train_step` updates `params`, `ema_params`, and `opt_state`
  in-place in HBM (cuts peak accelerator memory significantly).
- Reusable compiled `val_forward_fn` (zero XLA recompilation across periodic 0.25-epoch evals).
- Master parameters, AdamW moments, EMA weights, Masked Softmax, and 4-way Loss strictly `float32`.
- Early Stopping strictly on Val non-trivial `Policy NLL` using EMA weights.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from ach.config import Phase0Config, TrainConfig
from ach.data import (
    Phase0ShardLoader,
    inspect_train_val_shards,
)
from ach.evaluation import (
    build_val_step_fn,
    check_pass_gates,
    evaluate_closed_loop_selfplay,
    evaluate_duplicate_vs_v6,
    evaluate_offline_val,
)
from ach.interfaces import Phase0Bundle
from ach.losses import compute_phase0_loss
from ach.model import SovereignNextNet, init_sovereign_next_params
from ach.symmetry import permute_phase0_batch_jax
from mahjong_rl.models.precision import assert_fp32_params


def _weight_decay_mask(params: Any) -> Any:
    """Exempt biases, LayerNorm scales, and positional embeddings from AdamW weight decay."""

    def _keep(path: Tuple[Any, ...], leaf: Any) -> bool:
        names = [str(getattr(k, "key", k)).lower() for k in path]
        if any(n in ("bias", "scale", "rank_emb", "honor_emb") for n in names):
            return False
        if any("layernorm" in n or "_ln" in n for n in names):
            return False
        return getattr(leaf, "ndim", 0) >= 2

    return jax.tree_util.tree_map_with_path(_keep, params)


def build_phase0_optimizer(cfg: TrainConfig, total_steps: int) -> optax.GradientTransformation:
    """Construct `clip_by_global_norm(1.0) -> AdamW(b1=0.9, b2=0.98, wd=1e-4)` with warmup + cosine decay."""
    steps = max(int(total_steps), 2)
    warmup_steps = max(1, int(round(steps * float(cfg.warmup_frac))))
    decay_steps = max(1, steps - warmup_steps)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=float(cfg.learning_rate),
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=float(cfg.min_learning_rate),
    )
    return optax.chain(
        optax.clip_by_global_norm(float(cfg.grad_clip_norm)),
        optax.adamw(
            learning_rate=schedule,
            b1=float(cfg.adam_b1),
            b2=float(cfg.adam_b2),
            weight_decay=float(cfg.weight_decay),
            mask=_weight_decay_mask,
        ),
    )


def update_ema_params(ema_params: Any, online_params: Any, decay: float) -> Any:
    """Update fp32 EMA parameters: `ema = decay * ema + (1 - decay) * online`."""
    d = jnp.float32(decay)
    one_minus_d = jnp.float32(1.0 - decay)
    return jax.tree_util.tree_map(lambda e, p: d * e + one_minus_d * p, ema_params, online_params)


def _setup_spmd_sharding(batch_size: int) -> Tuple[Optional[NamedSharding], Optional[NamedSharding]]:
    """Return `(replicated_sharding, data_sharding)` for multi-device SPMD, or `(None, None)`."""
    devices = jax.local_devices()
    if len(devices) > 1 and (batch_size % len(devices) == 0):
        mesh = Mesh(np.array(devices), axis_names=("data",))
        return NamedSharding(mesh, PartitionSpec()), NamedSharding(mesh, PartitionSpec("data"))
    return None, None


def _place_batch(
    batch_np: Dict[str, np.ndarray],
    keys: Sequence[str],
    data_sharding: Optional[NamedSharding],
) -> Dict[str, jnp.ndarray]:
    if data_sharding is not None:
        return {k: jax.device_put(batch_np[k], data_sharding) for k in keys}
    return {k: jnp.asarray(batch_np[k]) for k in keys}


_CHECKPOINT_VERSION = 2
_CHECKPOINT_NAME = "train_checkpoint.pkl"


def _checkpoint_path(out_dir: Path | str) -> Path:
    return Path(out_dir) / _CHECKPOINT_NAME


def _normalised_paths(paths: Sequence[Path | str]) -> List[str]:
    return sorted(str(Path(p).resolve()) for p in paths)


def _training_recipe(cfg: Phase0Config) -> Dict[str, Any]:
    """Fields that change optimization semantics; evaluation-only gate fields are excluded."""
    d = asdict(cfg)
    return {k: d[k] for k in ("env_name", "features", "model", "loss", "train")}


def _save_train_checkpoint(
    path: Path,
    *,
    cfg: Phase0Config,
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    n_train_samples: int,
    total_steps: int,
    step: int,
    epoch_idx: int,
    batches_consumed: int,
    epoch_complete: bool,
    params: Any,
    ema_params: Any,
    opt_state: Any,
    best_val_nll: float,
    best_step: int,
    best_ema_params: Any,
    best_val_metrics: Dict[str, float],
    no_improve_count: int,
    history: List[Dict[str, float]],
) -> None:
    """Atomically persist enough state to resume the exact next batch.

    The checkpoint is written at every validation point, not only at epoch
    boundaries, so a Colab TPU preemption loses at most one validation interval.
    ``batches_consumed`` is the loader position inside the current epoch; the
    deterministic shuffle/augmentation RNG is replayed by skipping that many
    batches on resume.
    """
    payload = {
        "version": _CHECKPOINT_VERSION,
        "config": _training_recipe(cfg),
        "train_shards": _normalised_paths(train_shards),
        "val_shards": _normalised_paths(val_shards),
        "n_train_samples": int(n_train_samples),
        "total_steps": int(total_steps),
        "step": int(step),
        "epoch_idx": int(epoch_idx),
        "batches_consumed": int(batches_consumed),
        "epoch_complete": bool(epoch_complete),
        "params": jax.device_get(params),
        "ema_params": jax.device_get(ema_params),
        "opt_state": jax.device_get(opt_state),
        "best_val_nll": float(best_val_nll),
        "best_step": int(best_step),
        "best_ema_params": jax.device_get(best_ema_params),
        "best_val_metrics": dict(best_val_metrics),
        "no_improve_count": int(no_improve_count),
        "history": list(history),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _load_train_checkpoint(
    path: Path,
    *,
    cfg: Phase0Config,
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    n_train_samples: int,
    total_steps: int,
) -> Dict[str, Any]:
    """Load and strictly validate a checkpoint against the current recipe/data."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if payload.get("version") != _CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported Phase0 checkpoint version at {path}")
    if payload.get("config") != _training_recipe(cfg):
        raise ValueError(
            "Resume checkpoint was created with a different Phase0Config. "
            "Refusing to mix recipes; delete the checkpoint or start a new out-dir."
        )
    if payload.get("train_shards") != _normalised_paths(train_shards):
        raise ValueError("Resume checkpoint train shard list does not match the current train-dir")
    if payload.get("val_shards") != _normalised_paths(val_shards):
        raise ValueError("Resume checkpoint val shard list does not match the current val-dir")
    if int(payload.get("n_train_samples", -1)) != int(n_train_samples):
        raise ValueError("Resume checkpoint sample count changed; rebuild shards or start fresh")
    if int(payload.get("total_steps", -1)) != int(total_steps):
        raise ValueError("Resume checkpoint total step budget changed; refusing to resume")
    if not (0 <= int(payload.get("step", -1)) <= int(total_steps)):
        raise ValueError("Resume checkpoint step is outside the configured budget")
    return payload


def _device_put_tree(tree: Any, sharding: Optional[NamedSharding]) -> Any:
    return jax.device_put(tree, sharding) if sharding is not None else jax.device_put(tree)


def _maybe_save_train_checkpoint(out_dir: Optional[Path | str], **kwargs: Any) -> None:
    if out_dir is None:
        return
    _save_train_checkpoint(_checkpoint_path(out_dir), **kwargs)


def _maybe_save_train_history(
    out_dir: Optional[Path | str],
    history: List[Dict[str, float]],
) -> None:
    """Write the small, notebook-readable validation history next to the bundle."""
    if out_dir is None:
        return
    path = Path(out_dir) / "train_history.json"
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    os.replace(tmp, path)


def _restore_train_progress(
    payload: Dict[str, Any],
) -> Tuple[int, int, Optional[int], int, float, int, Any, Dict[str, float], int, List[Dict[str, float]]]:
    """Restore step/epoch/best state from a validated checkpoint payload."""
    step = int(payload["step"])
    epoch_idx = int(payload["epoch_idx"])
    best_val_nll = float(payload["best_val_nll"])
    best_step = int(payload["best_step"])
    best_ema_params = payload["best_ema_params"]
    best_val_metrics = dict(payload["best_val_metrics"])
    no_improve_count = int(payload["no_improve_count"])
    history = list(payload["history"])
    if bool(payload.get("epoch_complete", False)):
        # Checkpoint was written after the epoch loop; start the next epoch.
        resume_epoch = None
        resume_skip = 0
    else:
        # Checkpoint was written at an in-epoch validation point. Recreate the
        # same loader (same seed) and skip the batches already consumed.
        resume_epoch = epoch_idx
        resume_skip = int(payload["batches_consumed"])
        epoch_idx -= 1
    return (
        step,
        epoch_idx,
        resume_epoch,
        resume_skip,
        best_val_nll,
        best_step,
        best_ema_params,
        best_val_metrics,
        no_improve_count,
        history,
    )


@jax.jit
def _accum_metrics(acc: Dict[str, jnp.ndarray], cur: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    return jax.tree_util.tree_map(jnp.add, acc, cur)


def _log_eval_progress(
    step: int,
    total_steps: int,
    rec: Dict[str, float],
    val_m: Dict[str, float],
    *,
    steps_per_sec: Optional[float] = None,
    eval_sec: Optional[float] = None,
) -> None:
    perf = ""
    if steps_per_sec is not None and np.isfinite(steps_per_sec):
        perf += f" steps/s={steps_per_sec:.1f}"
    if eval_sec is not None and np.isfinite(eval_sec):
        perf += f" eval_s={eval_sec:.1f}"
    print(
        f"[Phase0 step={step}/{total_steps}] "
        f"train_loss={rec['train_loss_total']:.4f} "
        f"val_pol_nll={val_m['val_policy_nll']:.4f} "
        f"val_disc_top1={val_m['val_discard_top1']:.3f} "
        f"val_bel_red={val_m['val_belief_ce_reduction']:.3f} "
        f"val_stu_ce={val_m['val_student_rank_ce']:.3f} "
        f"val_tea_ce={val_m['val_teacher_rank_ce']:.3f}"
        f"{perf}",
        flush=True,
    )


def _finalize_phase0_bundle(
    cfg: Phase0Config,
    best_ema_params: Any,
    best_val_metrics: Dict[str, float],
    best_val_nll: float,
    best_step: int,
    val_shards: Sequence[Path | str],
    val_step_fn: Any,
    replicated: Optional[NamedSharding],
    data_sharding: Optional[NamedSharding],
    n_val_samples: int,
    run_selfplay_gate: bool,
    out_dir: Optional[Path | str],
) -> Phase0Bundle:
    best_ema_jax = _device_put_tree(
        jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), best_ema_params),
        replicated,
    )
    if not best_val_metrics:
        best_val_metrics = evaluate_offline_val(
            cfg.model,
            best_ema_jax,
            val_shards,
            batch_size=int(cfg.train.batch_size),
            prefetch=cfg.train.prefetch,
            val_step_fn=val_step_fn,
            data_sharding=data_sharding,
            n_val_samples=n_val_samples,
        )
        best_val_nll = float(best_val_metrics["val_policy_nll"])

    full_metrics = dict(best_val_metrics)
    t_star = float(best_val_metrics.get("val_optimal_temp", 1.0))
    if not np.isfinite(t_star):
        t_star = 1.0

    if run_selfplay_gate:
        sp_metrics = evaluate_closed_loop_selfplay(
            cfg.model,
            best_ema_jax,
            num_walls=cfg.gate.eval_num_walls,
            temperature=t_star,
            max_steps_per_game=cfg.gate.selfplay_max_steps,
            seed=cfg.train.seed,
        )
        full_metrics.update(sp_metrics)
        if cfg.gate.v6_checkpoint_dir:
            try:
                v6_metrics = evaluate_duplicate_vs_v6(
                    cfg.model,
                    best_ema_jax,
                    cfg.gate.v6_checkpoint_dir,
                    num_walls=cfg.gate.eval_num_walls,
                    temperature=t_star,
                    seed=cfg.train.seed,
                )
                full_metrics.update(v6_metrics)
            except Exception as exc:  # missing/incompatible v6 checkpoint => D4 must fail
                print(f"[Phase0] v6 baseline evaluation unavailable: {exc}", flush=True)

    gate_report = check_pass_gates(full_metrics, cfg=cfg.gate, include_selfplay=run_selfplay_gate)
    bundle = Phase0Bundle(
        config=cfg,
        ema_params=best_ema_jax,
        optimal_temperature=t_star,
        best_val_policy_nll=best_val_nll,
        best_step=best_step,
        gate_passed=bool(gate_report["gate_passed"]),
        gate_report=gate_report,
    )
    if out_dir is not None:
        bundle.save(out_dir)
    return bundle


@dataclass
class Phase0TrainResult:
    bundle: Phase0Bundle
    history: List[Dict[str, float]]
    stopped_early: bool
    total_steps: int


def _run_training_loop(
    *,
    cfg: Phase0Config,
    train_step: Any,
    val_step_fn: Any,
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    train_keys: Sequence[str],
    bs: int,
    replicated: Optional[NamedSharding],
    data_sharding: Optional[NamedSharding],
    total_steps: int,
    run_until: int,
    eval_interval: int,
    n_train_samples: int,
    n_val_samples: int,
    out_dir: Optional[Path | str],
    verbose: bool,
    params: Any,
    ema_params: Any,
    opt_state: Any,
    best_val_nll: float,
    best_step: int,
    best_ema_params: Any,
    best_val_metrics: Dict[str, float],
    no_improve_count: int,
    step: int,
    epoch_idx: int,
    resume_epoch: Optional[int],
    resume_skip: int,
    history: List[Dict[str, float]],
) -> Tuple[Any, Any, Any, int, float, int, Any, Dict[str, float], int, bool, List[Dict[str, float]]]:
    stopped_early = no_improve_count >= int(cfg.train.early_stop_patience)
    if stopped_early and verbose:
        print(
            f"[Phase0] Resumed checkpoint already reached early stopping "
            f"(step={step}, best_step={best_step}, best_val_policy_nll={best_val_nll:.4f}); "
            "proceeding directly to final evaluation & bundle export.",
            flush=True,
        )
    train_m_sum: Optional[Dict[str, jnp.ndarray]] = None
    train_m_count = 0
    interval_t0 = time.perf_counter()

    while step < run_until and not stopped_early:
        epoch_idx += 1
        loader = Phase0ShardLoader(
            train_shards,
            batch_size=bs,
            shuffle=True,
            # Suit augmentation runs on TPU inside `train_step` (zero CPU copy overhead).
            suit_augment=False,
            drop_last=True,
            keys=train_keys,
            seed=int(cfg.train.seed) + epoch_idx,
            prefetch=cfg.train.prefetch,
            # Transfer compact float16/uint8 directly to TPU; cast inside JIT.
            upcast_float32=False,
        )
        skip_this_epoch = resume_skip if (resume_epoch is not None and epoch_idx == resume_epoch) else 0
        resume_epoch = None
        resume_skip = 0
        any_batch = False
        batches_consumed = 0
        broke_for_budget = False

        for b_np in loader:
            any_batch = True
            if step >= run_until:
                broke_for_budget = True
                break
            batches_consumed += 1
            if batches_consumed <= skip_this_epoch:
                continue
            b_jax = _place_batch(b_np, train_keys, data_sharding)

            prog_val = np.float32(step / max(total_steps - 1, 1))
            step_val = np.int32(step)
            if replicated is not None:
                progress = jax.device_put(prog_val, replicated)
                step_arr = jax.device_put(step_val, replicated)
            else:
                progress = jnp.asarray(prog_val)
                step_arr = jnp.asarray(step_val)
            params, ema_params, opt_state, train_m = train_step(
                params, ema_params, opt_state, b_jax, progress, step_arr
            )
            train_m_sum = train_m if train_m_sum is None else _accum_metrics(train_m_sum, train_m)
            train_m_count += 1
            step += 1

            should_eval = (step % eval_interval == 0) or (step == total_steps)
            if not should_eval:
                continue

            train_m_host = jax.device_get(train_m_sum)
            train_elapsed = max(time.perf_counter() - interval_t0, 1e-6)
            steps_per_sec = train_m_count / train_elapsed
            denom = float(max(train_m_count, 1))

            eval_t0 = time.perf_counter()
            val_m = evaluate_offline_val(
                cfg.model,
                ema_params,
                val_shards,
                batch_size=bs,
                prefetch=cfg.train.prefetch,
                val_step_fn=val_step_fn,
                data_sharding=data_sharding,
                n_val_samples=n_val_samples,
            )
            eval_sec = time.perf_counter() - eval_t0

            val_nll = float(val_m["val_policy_nll"])
            rec: Dict[str, float] = {"step": float(step), "steps_per_sec": float(steps_per_sec), "eval_sec": float(eval_sec)}
            for k, v in train_m_host.items():
                rec[f"train_{k}"] = float(v) / denom
            rec.update(val_m)
            history.append(rec)
            _maybe_save_train_history(out_dir, history)

            train_m_sum = None
            train_m_count = 0

            if verbose:
                _log_eval_progress(
                    step,
                    total_steps,
                    rec,
                    val_m,
                    steps_per_sec=steps_per_sec,
                    eval_sec=eval_sec,
                )

            if val_nll < best_val_nll - float(cfg.train.early_stop_min_delta):
                best_val_nll = val_nll
                best_step = step
                best_ema_params = jax.device_get(ema_params)
                best_val_metrics = dict(val_m)
                no_improve_count = 0
            else:
                no_improve_count += 1

            _maybe_save_train_checkpoint(
                out_dir,
                cfg=cfg,
                train_shards=train_shards,
                val_shards=val_shards,
                n_train_samples=n_train_samples,
                total_steps=total_steps,
                step=step,
                epoch_idx=epoch_idx,
                batches_consumed=batches_consumed,
                epoch_complete=False,
                params=params,
                ema_params=ema_params,
                opt_state=opt_state,
                best_val_nll=best_val_nll,
                best_step=best_step,
                best_ema_params=best_ema_params,
                best_val_metrics=best_val_metrics,
                no_improve_count=no_improve_count,
                history=history,
            )

            interval_t0 = time.perf_counter()

            if no_improve_count >= int(cfg.train.early_stop_patience):
                stopped_early = True
                if verbose:
                    print(
                        f"[Phase0] Early stopping at step={step} "
                        f"(best_step={best_step}, best_val_policy_nll={best_val_nll:.4f})",
                        flush=True,
                    )
                break

        if not any_batch:
            raise ValueError(
                f"Train loader yielded 0 batches (n_train_samples={n_train_samples}, batch_size={bs}). "
                "Lower batch_size or provide more training samples."
            )
        if step < total_steps and not stopped_early:
            _maybe_save_train_checkpoint(
                out_dir,
                cfg=cfg,
                train_shards=train_shards,
                val_shards=val_shards,
                n_train_samples=n_train_samples,
                total_steps=total_steps,
                step=step,
                epoch_idx=epoch_idx,
                batches_consumed=batches_consumed,
                epoch_complete=not broke_for_budget,
                params=params,
                ema_params=ema_params,
                opt_state=opt_state,
                best_val_nll=best_val_nll,
                best_step=best_step,
                best_ema_params=best_ema_params,
                best_val_metrics=best_val_metrics,
                no_improve_count=no_improve_count,
                history=history,
            )

    return (
        params,
        ema_params,
        opt_state,
        step,
        best_val_nll,
        best_step,
        best_ema_params,
        best_val_metrics,
        no_improve_count,
        stopped_early,
        history,
    )


def train_phase0(
    cfg: Phase0Config,
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    out_dir: Optional[Path | str] = None,
    run_selfplay_gate: bool = True,
    verify_disjoint_games: bool = True,
    verbose: bool = True,
    resume: bool = False,
    stop_after_steps: Optional[int] = None,
) -> Phase0TrainResult:
    """Run full Sovereign-Next Phase 0 training with SPMD, EMA, Early Stopping & Pass Gate evaluation.

    When ``resume=True`` and ``out_dir/train_checkpoint.pkl`` exists, the exact
    next batch is restored: online params, EMA, optimizer moments, step, epoch
    position, best EMA checkpoint, and early-stopping state. The recipe, shard
    list, sample count, and total step budget must match byte-for-byte; otherwise
    the resume is rejected rather than silently mixing runs.
    """
    if resume and out_dir is None:
        raise ValueError("resume=True requires an out_dir containing train_checkpoint.pkl")

    n_train_samples, n_val_samples = inspect_train_val_shards(
        train_shards,
        val_shards,
        verify_disjoint_games=verify_disjoint_games,
    )
    bs = int(cfg.train.batch_size)
    steps_per_epoch = max(1, n_train_samples // bs)
    total_steps = max(2, int(math.ceil(steps_per_epoch * float(cfg.train.max_epochs))))
    eval_interval = max(1, int(round(steps_per_epoch * float(cfg.train.eval_every_epochs))))
    run_until = (
        total_steps
        if stop_after_steps is None
        else min(total_steps, max(1, int(stop_after_steps)))
    )

    replicated, data_sharding = _setup_spmd_sharding(bs)

    model = SovereignNextNet(cfg=cfg.model)
    rng_key = jax.random.PRNGKey(int(cfg.train.seed))
    params = init_sovereign_next_params(
        rng_key,
        cfg=cfg.model,
        spatial_channels=cfg.features.spatial_channels,
        event_seq_len=cfg.features.event_seq_len,
    )
    assert_fp32_params(params, label="init_params")
    ema_params = jax.tree_util.tree_map(lambda x: jnp.array(x, dtype=jnp.float32), params)

    tx = build_phase0_optimizer(cfg.train, total_steps=total_steps)
    opt_state = tx.init(params)

    resume_payload: Optional[Dict[str, Any]] = None
    if resume:
        ckpt_path = _checkpoint_path(out_dir)  # type: ignore[arg-type]
        if ckpt_path.is_file():
            resume_payload = _load_train_checkpoint(
                ckpt_path,
                cfg=cfg,
                train_shards=train_shards,
                val_shards=val_shards,
                n_train_samples=n_train_samples,
                total_steps=total_steps,
            )
            params = resume_payload["params"]
            ema_params = resume_payload["ema_params"]
            opt_state = resume_payload["opt_state"]
            if verbose:
                print(
                    f"[Phase0] Resuming from {ckpt_path} at step={int(resume_payload['step'])} "
                    f"(epoch={int(resume_payload['epoch_idx'])}, "
                    f"batches_consumed={int(resume_payload['batches_consumed'])})",
                    flush=True,
                )
        elif verbose:
            print(f"[Phase0] No checkpoint at {ckpt_path}; starting a fresh run", flush=True)

    params, ema_params, opt_state = (
        _device_put_tree(params, replicated),
        _device_put_tree(ema_params, replicated),
        _device_put_tree(opt_state, replicated),
    )

    aug_base_key = jax.random.PRNGKey(int(cfg.train.seed) ^ 0x5A17A06)
    use_suit_aug = bool(cfg.train.suit_augment)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def train_step(p, ema_p, o_state, batch, progress, step_idx):
        if use_suit_aug:
            perm_idx = jax.random.randint(
                jax.random.fold_in(aug_base_key, step_idx), (), 0, 6, dtype=jnp.int32
            )
            batch = permute_phase0_batch_jax(batch, perm_idx)

        def loss_fn(cur_params):
            out = model.apply(
                cur_params,
                spatial_obs=batch["spatial_obs"],
                event_tokens=batch["event_tokens"],
                event_mask=batch["event_mask"],
                priv_opp_hands=batch["priv_opp_hands"],
                priv_opp_red=batch["priv_opp_red"],
                priv_live_wall=batch["priv_live_wall"],
            )
            return compute_phase0_loss(out, batch, progress=progress, cfg=cfg.loss)

        (loss_val, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
        updates, new_opt_state = tx.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        new_ema = update_ema_params(ema_p, new_p, decay=cfg.train.ema_decay)
        metrics["grad_norm"] = optax.tree.norm(grads)
        return new_p, new_ema, new_opt_state, metrics

    # Compile on-device validation step ONCE and reuse across all periodic evals
    val_step_fn = build_val_step_fn(cfg.model)

    train_keys = (
        "spatial_obs",
        "event_tokens",
        "event_mask",
        "legal_mask",
        "action_id",
        "priv_opp_hands",
        "priv_opp_red",
        "priv_live_wall",
        "belief_counts",
        "opp_tenpai",
        "final_rank",
    )

    best_val_nll = float("inf")
    best_step = 0
    best_ema_params = jax.device_get(ema_params)
    best_val_metrics: Dict[str, float] = {}
    no_improve_count = 0
    history: List[Dict[str, float]] = []
    step = 0
    epoch_idx = 0
    resume_epoch: Optional[int] = None
    resume_skip = 0
    if resume_payload is not None:
        (
            step,
            epoch_idx,
            resume_epoch,
            resume_skip,
            best_val_nll,
            best_step,
            best_ema_params,
            best_val_metrics,
            no_improve_count,
            history,
        ) = _restore_train_progress(resume_payload)

    (
        params,
        ema_params,
        opt_state,
        step,
        best_val_nll,
        best_step,
        best_ema_params,
        best_val_metrics,
        no_improve_count,
        stopped_early,
        history,
    ) = _run_training_loop(
        cfg=cfg,
        train_step=train_step,
        val_step_fn=val_step_fn,
        train_shards=train_shards,
        val_shards=val_shards,
        train_keys=train_keys,
        bs=bs,
        replicated=replicated,
        data_sharding=data_sharding,
        total_steps=total_steps,
        run_until=run_until,
        eval_interval=eval_interval,
        n_train_samples=n_train_samples,
        n_val_samples=n_val_samples,
        out_dir=out_dir,
        verbose=verbose,
        params=params,
        ema_params=ema_params,
        opt_state=opt_state,
        best_val_nll=best_val_nll,
        best_step=best_step,
        best_ema_params=best_ema_params,
        best_val_metrics=best_val_metrics,
        no_improve_count=no_improve_count,
        step=step,
        epoch_idx=epoch_idx,
        resume_epoch=resume_epoch,
        resume_skip=resume_skip,
        history=history,
    )

    bundle = _finalize_phase0_bundle(
        cfg=cfg,
        best_ema_params=best_ema_params,
        best_val_metrics=best_val_metrics,
        best_val_nll=best_val_nll,
        best_step=best_step,
        val_shards=val_shards,
        val_step_fn=val_step_fn,
        replicated=replicated,
        data_sharding=data_sharding,
        n_val_samples=n_val_samples,
        run_selfplay_gate=run_selfplay_gate,
        out_dir=out_dir,
    )

    return Phase0TrainResult(
        bundle=bundle,
        history=history,
        stopped_early=stopped_early,
        total_steps=step,
    )
