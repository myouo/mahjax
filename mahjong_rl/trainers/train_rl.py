"""Phase 1 (Frozen-Policy Warmup) & Phase 2 (Full Sovereign-Mahjong V6 PureJaxRL Trainer).

Implements all verified Sovereign-Mahjong V6 architectural & systems invariants:
- Per-Rollout Single-Snapshot PFSP League (ZERO 8x vmap blowup, ZERO XLA recompilation!)
- Tri-Regime Meta-Game Table Pool (50% Homogeneous / 35% PFSP / 15% Cross-Dan Heterogeneous)
- DAG Fire-Wall: frozen `GRP_base` for all input-side analytical priors + quasi-static `B_EMA`
- Birkhoff Doubly-Stochastic Dual-Rate Simplex TD(lambda) (`lambda_intra=0.975, lambda_inter=0.70`)
- Running-RMS Advantage Scaling (active-mask only, STRICTLY NO mean subtraction!)
- Dual-Anchor Entropy-Floored R-NaD Outer Reset (`m_t = 0`, `v_t` preserved + 30-step LR warmup)
- Triple-Armor Softened Support-Set Safety Shield (`pi_bc(T=1.8)`, `tau_safe=1e-3`, `c_max=5.0`)
- 3 Isolated Optax Optimizer Chains (`tx_policy`, `tx_oracle`, `tx_belief`)
- Self-Healing Circuit Breakers (6 probes + rollback + LR halving)
"""

from __future__ import annotations

import os
import pickle
import time
from collections import deque
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax

import mahjax
from mahjax.common.action import Action
from mahjong_rl.algo.gae import (
    calculate_dual_rate_simplex_td_lambda,
    calculate_turn_based_gae,
    compute_round_outcome_targets,
    compute_terminal_rank_matrix_4x4,
    compute_terminal_utility_vector,
)
from mahjong_rl.algo.legal_ron import (
    compute_analytical_trinity,
    compute_sparse_belief_labels,
    extract_ron_snapshot,
    extract_table_snapshot,
)
from mahjong_rl.algo.sovereign_v6 import (
    NEG_INF,
    RunningRMSState,
    SelfHealingManager,
    build_isolated_optimizers,
    compute_belief_loss_v6,
    compute_dual_anchor_rho_probs,
    compute_oracle_loss_v6,
    compute_policy_loss_v6,
    compute_shield_lambda,
    ema_update_params,
    init_running_rms,
    linear_schedule,
    masked_categorical_log_probs,
    masked_categorical_probs,
    masked_mean,
    replicate_for_pmap,
    reset_adam_first_moment_only,
    reset_kl_lr_scale_after_heal,
    set_injected_lr,
    shard_for_pmap,
    update_kl_lr_scale,
    update_running_rms,
)
from mahjong_rl.algo.utility import (
    build_opponent_utility_features,
    rotate_utility_matrix_ego,
    sample_meta_table_pool,
)
from mahjong_rl.config import RLConfig
from mahjong_rl.features.obs_2d import clean_auto_reset_state
from mahjong_rl.features.obs_v6 import (
    GLOBAL_SCALAR_DIM_V6,
    NUM_OBS_V6_PLANES,
    encode_obs_v6,
)
from mahjong_rl.features.oracle import NUM_ORACLE_PLANES, encode_oracle_planes
from mahjong_rl.models.belief import BeliefNet
from mahjong_rl.models.equivariant import (
    SovereignPolicyNet,
    apply_rank_head,
    extract_rank_head,
)
from mahjong_rl.models.grp import GRP_FEATURE_DIM, GRPNet, encode_grp_features
from mahjong_rl.models.oracle import OracleCriticNet
from mahjong_rl.models.precision import assert_fp32_params
from mahjong_rl.trainers.checkpoint import has_rank_head, upgrade_policy_params
from mahjong_rl.trainers.train_bc import init_policy_params
from mahjong_rl.trainers.train_belief import _init_belief_params


@dataclass
class V6RLResult:
    policy_model: SovereignPolicyNet
    policy_params: Any
    belief_model: BeliefNet
    belief_ema_params: Any
    belief_fast_params: Any
    belief_t_cal: float
    grp_model: GRPNet
    grp_base_params: Any
    oracle_model: OracleCriticNet
    oracle_params: Any
    outer_snapshots: List[Any]
    history: List[Dict[str, float]]
    aborted: bool = False
    completed_updates: int = 0


def _init_oracle_params(
    oracle_model: OracleCriticNet,
    belief_river_dim: int,
    rng: jax.Array,
) -> Any:
    return oracle_model.init(
        rng,
        planes=jnp.zeros((2, NUM_OBS_V6_PLANES, 34), dtype=jnp.float32),
        oracle_planes=jnp.zeros((2, NUM_ORACLE_PLANES, 34), dtype=jnp.float32),
        scalars=jnp.zeros((2, GLOBAL_SCALAR_DIM_V6), dtype=jnp.float32),
        w_table_ego=jnp.zeros((2, 4, 4), dtype=jnp.float32),
        grp_logits_abs=jnp.zeros((2, 4, 4), dtype=jnp.float32),
        current_player=jnp.zeros((2,), dtype=jnp.int32),
        river_spatial_feat=jnp.zeros((2, 34, 4 * belief_river_dim), dtype=jnp.float32),
    )


def _tree_is_finite(tree: Any) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.bool_(True)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))


def _clone_params(params: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params)


def _clone_host_params(params: Any) -> Any:
    """Copy a PyTree onto host NumPy arrays (zero GPU VRAM footprint)."""
    return jax.tree_util.tree_map(lambda x: np.array(jax.device_get(x), copy=True), params)


_PROFILE = os.environ.get("MAHJAX_PROFILE", "0") == "1"


def _acc_minibatch_metrics(
    sums: Dict[str, Any],
    counts: Dict[str, int],
    finite: Any,
    metrics: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, int], Any]:
    """Accumulate a minibatch's scalar metrics on device.

    Reading each scalar back with ``float()`` after every minibatch costs one
    host sync per leaf (27-28 leaves x 12-32 minibatches per update). Summing
    the (already device-resident) scalars keeps the whole update asynchronous
    and moves a single transfer to the end.
    """
    for key, value in metrics.items():
        sums[key] = value if key not in sums else sums[key] + value
        counts[key] = counts.get(key, 0) + 1
    if "finite_grads" in metrics:
        finite = finite & (metrics["finite_grads"] > 0.5)
    if "ora_finite_grads" in metrics:
        finite = finite & (metrics["ora_finite_grads"] > 0.5)
    return sums, counts, finite


def _prof_mark(marks: Optional[Dict[str, float]], name: str, t0: float) -> float:
    """Opt-in coarse update-phase timer; set `MAHJAX_PROFILE=1` to populate it."""
    if marks is None:
        return t0
    t1 = time.perf_counter()
    marks[name] = marks.get(name, 0.0) + (t1 - t0)
    return t1


def _validate_resume_shapes(
    name: str,
    expected: Any,
    loaded: Any,
    resume_path: Any,
    *,
    require_fp32: bool = False,
) -> None:
    _validate_resume_tree(name, expected, loaded, resume_path, require_fp32=require_fp32)


def _validate_resume_tree(
    name: str,
    expected: Any,
    loaded: Any,
    resume_path: Any,
    *,
    require_fp32: bool = False,
) -> None:
    """Validate a resume payload against the freshly initialized template.

    Shape-only checks let a checkpoint from a different compute dtype, a
    different optimizer chain, or a missing target head load silently; the
    mismatch then surfaces hundreds of XLA compile-seconds later. Compare the
    PyTree structure, every leaf shape and every leaf dtype up front, and
    require float32 weights for the parameter trees.
    """
    exp_struct = jax.tree_util.tree_structure(expected)
    got_struct = jax.tree_util.tree_structure(loaded)
    if exp_struct != got_struct:
        raise ValueError(
            f"Incompatible {name} checkpoint shapes in {resume_path}: the resume payload "
            "does not match the current model/optimizer tree. Remove stale rl_resume_state.pkl "
            "or set FORCE_RETRAIN_RL=True to start cleanly."
        )
    for i, (exp, got) in enumerate(zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(loaded))):
        exp_arr = jnp.asarray(exp)
        got_arr = jnp.asarray(got)
        if exp_arr.shape != got_arr.shape:
            raise ValueError(
                f"Incompatible {name} checkpoint shapes in {resume_path}: leaf {i} "
                f"expected {exp_arr.shape}, got {got_arr.shape}. Remove stale rl_resume_state.pkl "
                "or set FORCE_RETRAIN_RL=True to start cleanly."
            )
        if exp_arr.dtype != got_arr.dtype:
            raise ValueError(
                f"Incompatible {name} checkpoint dtypes in {resume_path}: leaf {i} "
                f"expected {exp_arr.dtype}, got {got_arr.dtype}. Old bf16/fp16 checkpoints are "
                "not loadable into the fp32 master-weight tree."
            )
    if require_fp32:
        assert_fp32_params(loaded, label=f"{name} checkpoint in {resume_path}")


def _atomic_save_pickle(path: Path | str, payload: Any) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(jax.device_get(payload), f)
    os.replace(tmp, dst)
    return dst


def _rotate_abs_to_ego(mat: jnp.ndarray, cp: jnp.ndarray) -> jnp.ndarray:
    """Rotate `(..., 4, 4)` absolute-seat rows to ego order `[me, right, across, left]`."""
    order = (jnp.arange(4, dtype=jnp.int32) + cp[..., None]) % 4
    return jnp.take_along_axis(mat, order[..., None], axis=-2)


def _rotate_ego_to_abs(mat: jnp.ndarray, cp: jnp.ndarray) -> jnp.ndarray:
    """Rotate `(..., 4, 4)` ego-order rows back to absolute seat order."""
    inv = (jnp.arange(4, dtype=jnp.int32) - cp[..., None]) % 4
    return jnp.take_along_axis(mat, inv[..., None], axis=-2)


def _desync_hanchan_envs(
    env: Any,
    env_state: Any,
    rng_key: jax.Array,
    num_envs: int,
    round_mode: str,
    reset_mode: str = "gated",
) -> Any:
    """Stagger parallel hanchan environments across East-1..South-4 so every rollout covers all rounds."""
    if round_mode not in ("east", "half") or int(num_envs) < 4:
        return env_state
    max_stagger = 480 if round_mode == "half" else 240
    targets = jnp.asarray([int((b * max_stagger) // int(num_envs)) for b in range(int(num_envs))], dtype=jnp.int32)

    def _advance_batch(st_b, step_idx, k_sub):
        keys = jax.random.split(k_sub, int(num_envs))
        active = step_idx < targets

        def _one(st, k):
            ka, ks, kr = jax.random.split(k, 3)
            clean = clean_auto_reset_state(st)
            act = mahjax.rule_based_player(clean, ka)
            raw_next = env.step(clean, act, ks)
            done = raw_next.terminated | raw_next.truncated
            return raw_next, done, kr

        raw_b, done_b, reset_keys_b = jax.vmap(_one)(st_b, keys)
        # Only active finished lanes are re-dealt; inactive lanes are frozen
        # exactly as the old per-lane where did.
        reset_b = _batch_auto_reset(env, raw_b, done_b & active, reset_keys_b, mode=reset_mode)
        return jax.tree_util.tree_map(lambda new, old: _select_lanes(active, new, old), reset_b, st_b)

    @jax.jit(donate_argnums=(0,))
    def _run(init_st_b, k0):
        def scan_fn(carry, step_idx):
            st_b, r = carry
            r, k_sub = jax.random.split(r)
            return (_advance_batch(st_b, step_idx, k_sub), r), None

        (final_st, _), _ = jax.lax.scan(scan_fn, (init_st_b, k0), jnp.arange(max_stagger, dtype=jnp.int32), unroll=1)
        return final_st

    return _run(env_state, rng_key)


def _select_lanes(mask, new, old):
    """Select ``new`` where ``mask`` is true, ``old`` elsewhere.

    Leaves without a leading env axis (static scalars) are left untouched.
    """
    if not hasattr(old, "ndim") or old.ndim == 0 or old.shape[0] != mask.shape[0]:
        return old
    return jnp.where(mask.reshape((mask.shape[0],) + (1,) * (old.ndim - 1)), new, old)


def _mask_batch_reset(done, fresh, raw):
    """Select ``fresh`` on the lanes where ``done`` is true, ``raw`` elsewhere."""
    return jax.tree_util.tree_map(lambda new, old: _select_lanes(done, new, old), fresh, raw)


def _batch_auto_reset(env, state, done, keys, mode: str = "gated"):
    """Reset only the finished lanes, once per batch.

    ``mode="gated"`` (default) wraps the batch deal in a scalar ``jnp.any(done)``
    cond: a scalar predicate keeps this a real branch, while a per-lane
    predicate is lowered to select under vmap and copies every cond operand
    (including the 22 MiB ``Yaku.CACHE``) once per lane; that was the 20cf8ff
    regression. ``mode="select"`` computes the deal unconditionally and selects:
    it is the A/B fallback for TPU, where a large cond branch may hurt
    pipelining. Both modes are bit-identical.
    """
    if mode == "select":
        return _mask_batch_reset(done, jax.vmap(env.init)(keys), state)
    if mode != "gated":
        raise ValueError(f"reset mode must be 'gated' or 'select', got {mode!r}")

    def _do_reset(_):
        return _mask_batch_reset(done, jax.vmap(env.init)(keys), state)

    return jax.lax.cond(jnp.any(done), _do_reset, lambda _: state, operand=None)


def train_rl_v6(  # noqa: C901
    cfg: RLConfig,
    *,
    policy_params_init: Optional[Any] = None,
    belief_params_init: Optional[Any] = None,
    belief_t_cal: float = 1.0,
    grp_params_init: Optional[Any] = None,
    enable_self_healing: bool = True,
    multi_gpu: bool = True,
    reset_mode: str = "gated",
    verbose: bool = True,
    log_every: int = 5,
    resume_path: Optional[Path | str] = None,
    checkpoint_path: Optional[Path | str] = None,
    checkpoint_every: int = 50,
    on_checkpoint: Optional[Callable[[int, Path], None]] = None,
    on_checkpoint_state: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    opponent_pool: Optional[List[Any]] = None,
    opponent_meta: Optional[np.ndarray] = None,
) -> V6RLResult:
    """Run Phase 1 (Frozen-Policy Warmup) + Phase 2 (Sovereign-Mahjong V6 RL).

    Supports seamless multi-session continuous online self-play resume via
    `resume_path` + periodic atomic `checkpoint_path` (preserving all 3 AdamW
    optimizer states, PFSP pool, outer R-NaD snapshots, Running-RMS, and BC anchor).
    """
    if reset_mode not in ("gated", "select"):
        raise ValueError(f"reset_mode must be 'gated' or 'select', got {reset_mode!r}")
    n_devices = jax.local_device_count() if multi_gpu else 1
    # Never fall back to single-device jit silently: that would leave 7 of the 8
    # TPU v5e chips idle while the run still reports success. The per-device
    # batch split is static, so a non-divisible size is a configuration error.
    if n_devices > 1:
        if cfg.num_envs % n_devices != 0:
            raise ValueError(
                f"num_envs={cfg.num_envs} must be divisible by the {n_devices} local devices "
                "(set --num-envs to a multiple of the device count, or --no-multi-gpu to run "
                "on one device deliberately)."
            )
        if cfg.minibatch_size % n_devices != 0:
            raise ValueError(
                f"minibatch_size={cfg.minibatch_size} must be divisible by the {n_devices} local devices "
                "(set --minibatch-size to a multiple of the device count, or --no-multi-gpu)."
            )
    use_pmap = n_devices > 1
    if use_pmap and (cfg.minibatch_size // n_devices) < 128 and verbose:
        print(
            f"[RL WARNING] per-device minibatch={cfg.minibatch_size // n_devices} < 128; "
            "the TPU MXU is underutilized. Raise --minibatch-size (or the notebook RL_MINIBATCH_SIZE).",
            flush=True,
        )
    envs_per_dev = cfg.num_envs // n_devices if use_pmap else cfg.num_envs
    use_public = bool(cfg.rnad.use_public_value)
    # Under bf16 compute the backbones cast their first input to bf16 anyway;
    # storing the 53x34 + 26x34 observation planes in bf16 is therefore exact
    # for the forward pass and saves ~5.4 KB of every trajectory transition.
    # Keep fp32 storage under the default fp32 path (GPU tests/checkpoints).
    bf16_store = str(cfg.model.compute_dtype).lower() in ("bfloat16", "bf16")
    plane_store_dtype = jnp.bfloat16 if bf16_store else jnp.float32

    def _rep(tree: Any) -> Any:
        return replicate_for_pmap(tree, n_devices) if use_pmap else tree

    def _unrep(tree: Any) -> Any:
        return jax.tree_util.tree_map(lambda x: x[0], tree) if use_pmap else tree

    env = mahjax.make(
        cfg.env_name,
        round_mode=cfg.round_mode,
        observe_type="dict",
        round_end="auto",
        auto_skip_forced=bool(cfg.auto_skip_forced),
    )

    policy_net = SovereignPolicyNet(config=cfg.model)
    belief_net = BeliefNet(config=cfg.belief)
    grp_net = GRPNet(config=cfg.grp)
    oracle_net = OracleCriticNet(
        config=cfg.oracle,
        tau_prior=cfg.oracle.tau_prior,
        river_dim=cfg.belief.river_dim,
    )

    resume_state: Optional[Dict[str, Any]] = None
    if resume_path is not None and Path(resume_path).exists():
        with open(resume_path, "rb") as f:
            resume_state = pickle.load(f)

    start_update = 0
    if resume_state is not None:
        if "completed_updates" in resume_state:
            start_update = int(resume_state["completed_updates"])
        elif "history" in resume_state and resume_state["history"]:
            start_update = int(resume_state["history"][-1].get("update", -1)) + 1

    rng = jax.random.PRNGKey(cfg.seed + start_update)
    rng, k_pi, k_bel, k_grp, k_ora, k_pool, k_env, k_desync = jax.random.split(rng, 8)

    params_pi = (
        init_policy_params(policy_net, k_pi) if policy_params_init is None else _clone_params(policy_params_init)
    )
    if use_public and not has_rank_head(params_pi):
        _template = init_policy_params(policy_net, jax.random.PRNGKey(cfg.seed + 99991))
        params_pi = upgrade_policy_params(params_pi, _template)
        if verbose:
            print(
                "[RL] Added public rank/value head from a fresh template; run the BC warm-start to calibrate it.",
                flush=True,
            )
    params_bc = _clone_params(params_pi)
    params_rho_base = _clone_params(params_pi)

    params_b_fast = (
        _init_belief_params(belief_net, k_bel) if belief_params_init is None else _clone_params(belief_params_init)
    )
    params_b_ema = _clone_params(params_b_fast)

    if grp_params_init is None:
        params_grp_base = grp_net.init(k_grp, jnp.zeros((2, GRP_FEATURE_DIM), dtype=jnp.float32))
    else:
        params_grp_base = _clone_params(grp_params_init)
    params_grp_ema = _clone_params(params_grp_base)

    params_oracle = _init_oracle_params(oracle_net, cfg.belief.river_dim, k_ora)

    tx_policy, tx_oracle, tx_belief = build_isolated_optimizers(cfg.rnad, cfg.oracle, cfg.belief)
    opt_pi = tx_policy.init(params_pi)
    opt_oracle = tx_oracle.init(params_oracle)
    opt_belief = tx_belief.init(params_b_fast)

    rms_state: RunningRMSState = init_running_rms(1.0)
    pfsp_pool: Deque[Any] = deque(maxlen=max(1, int(cfg.rnad.pfsp_pool_size)))
    outer_snapshots: Deque[Any] = deque(maxlen=max(1, int(cfg.rnad.max_outer_snapshots)))
    history: List[Dict[str, float]] = []
    steps_since_outer_reset = 0
    healer = SelfHealingManager(cfg=cfg.rnad)
    # Device-native rollback snapshots remove the per-update D2H bubble on TPU
    # (the real training target). On a 6 GB debug GPU, keeping three ~30 MB
    # copies resident can tip CUDA-graph instantiation into OOM, so keep the
    # historical host copies there.
    snapshot_to_host = jax.default_backend() != "tpu"

    if resume_state is not None:
        loaded_pi = resume_state.get("params_pi", resume_state.get("policy_params"))
        if loaded_pi is not None:
            _validate_resume_shapes("Policy", params_pi, loaded_pi, resume_path, require_fp32=True)
            params_pi = jax.device_put(loaded_pi)
        if "params_bc" in resume_state:
            _validate_resume_shapes("BC anchor", params_bc, resume_state["params_bc"], resume_path, require_fp32=True)
            params_bc = jax.device_put(resume_state["params_bc"])
        if "params_rho_base" in resume_state:
            _validate_resume_shapes("R-NaD rho_base", params_rho_base, resume_state["params_rho_base"], resume_path, require_fp32=True)
            params_rho_base = jax.device_put(resume_state["params_rho_base"])
        else:
            params_rho_base = _clone_params(params_pi)
        loaded_ora = resume_state.get("params_oracle", resume_state.get("oracle_params"))
        if loaded_ora is not None:
            _validate_resume_shapes("Oracle", params_oracle, loaded_ora, resume_path, require_fp32=True)
            params_oracle = jax.device_put(loaded_ora)
        loaded_b_fast = resume_state.get("params_b_fast", resume_state.get("belief_ema_params"))
        if loaded_b_fast is not None:
            _validate_resume_shapes("Belief fast", params_b_fast, loaded_b_fast, resume_path, require_fp32=True)
            params_b_fast = jax.device_put(loaded_b_fast)
        loaded_b_ema = resume_state.get("params_b_ema", resume_state.get("belief_ema_params"))
        if loaded_b_ema is not None:
            _validate_resume_shapes("Belief EMA", params_b_ema, loaded_b_ema, resume_path, require_fp32=True)
            params_b_ema = jax.device_put(loaded_b_ema)
        if "opt_pi" in resume_state:
            _validate_resume_tree("Policy optimizer", opt_pi, resume_state["opt_pi"], resume_path)
            opt_pi = jax.device_put(resume_state["opt_pi"])
        if "opt_oracle" in resume_state:
            _validate_resume_tree("Oracle optimizer", opt_oracle, resume_state["opt_oracle"], resume_path)
            opt_oracle = jax.device_put(resume_state["opt_oracle"])
        if "opt_belief" in resume_state:
            _validate_resume_tree("Belief optimizer", opt_belief, resume_state["opt_belief"], resume_path)
            opt_belief = jax.device_put(resume_state["opt_belief"])
        if "rms_state" in resume_state:
            _validate_resume_tree("Running RMS", rms_state, resume_state["rms_state"], resume_path)
            rms_state = jax.device_put(resume_state["rms_state"])
        if "pfsp_pool" in resume_state and resume_state["pfsp_pool"]:
            for snap in resume_state["pfsp_pool"]:
                pfsp_pool.append(_clone_host_params(snap))
        if "outer_snapshots" in resume_state and resume_state["outer_snapshots"]:
            for snap in resume_state["outer_snapshots"]:
                outer_snapshots.append(_clone_host_params(snap))
        if "history" in resume_state and resume_state["history"]:
            history = list(resume_state["history"])
        if start_update <= int(cfg.rnad.warmup_updates):
            steps_since_outer_reset = 0
        elif "steps_since_outer_reset" in resume_state:
            steps_since_outer_reset = int(resume_state["steps_since_outer_reset"])
        if "healer_lr_scale" in resume_state:
            healer.current_lr_scale = float(resume_state["healer_lr_scale"])
        if verbose:
            print(
                f"[Phase 1/2 RL] Resumed from {resume_path} at update {start_update}/{cfg.num_updates} "
                f"(lr_scale={healer.current_lr_scale:.3g}, pfsp={len(pfsp_pool)}, snaps={len(outer_snapshots)})",
                flush=True,
            )

    if not pfsp_pool:
        pfsp_pool.append(_clone_host_params(params_pi))

    w_tables, is_pfsp_env, learning_seat_mask = sample_meta_table_pool(
        cfg.num_envs,
        k_pool,
        phoenix_7d_only=cfg.rnad.phoenix_7d_only,
        pfsp_frac=cfg.rnad.pfsp_frac,
        column_br=bool(cfg.rnad.psro_column_br),
    )
    is_pfsp_np = np.asarray(jax.device_get(is_pfsp_env), dtype=bool)
    sp_idx_np = np.flatnonzero(~is_pfsp_np)
    pfsp_idx_np = np.flatnonzero(is_pfsp_np)

    if use_pmap and (cfg.rnad.psro_column_br or float(cfg.rnad.pfsp_frac) >= 1.0) and len(pfsp_idx_np) % n_devices != 0:
        raise ValueError(
            "psro_column_br / pfsp_frac>=1.0 requires num_envs divisible by n_devices "
            f"(got {len(pfsp_idx_np)} PFSP envs, {n_devices} devices)"
        )

    if use_pmap:
        # Ensure equal static (n_sp_per_dev, n_pfsp_per_dev) per GPU while striding evenly across seats/rules
        rem_pfsp = len(pfsp_idx_np) % n_devices
        if rem_pfsp != 0:
            move_to_sp = pfsp_idx_np[-rem_pfsp:]
            pfsp_idx_np = pfsp_idx_np[:-rem_pfsp]
            sp_idx_np = np.concatenate([sp_idx_np, move_to_sp])
            move_j = jnp.asarray(move_to_sp, dtype=jnp.int32)
            learning_seat_mask = learning_seat_mask.at[move_j].set(True)
            is_pfsp_env = is_pfsp_env.at[move_j].set(False)
        n_sp_per_dev = len(sp_idx_np) // n_devices
        n_pfsp_per_dev = len(pfsp_idx_np) // n_devices
        dev_orders = [np.concatenate([sp_idx_np[d::n_devices], pfsp_idx_np[d::n_devices]]) for d in range(n_devices)]
        reorder_idx = jnp.asarray(np.concatenate(dev_orders), dtype=jnp.int32)
    else:
        n_sp_per_dev = int(len(sp_idx_np))
        n_pfsp_per_dev = int(len(pfsp_idx_np))
        reorder_idx = jnp.asarray(np.concatenate([sp_idx_np, pfsp_idx_np]), dtype=jnp.int32)

    w_tables = w_tables[reorder_idx]
    is_pfsp_env = is_pfsp_env[reorder_idx]
    learning_seat_mask = learning_seat_mask[reorder_idx]

    # Initialize parallel environments and stagger East-1..South-4 phases before sharding
    env_keys = jax.random.split(k_env, cfg.num_envs)
    env_state = jax.jit(jax.vmap(env.init))(env_keys)
    env_state = _desync_hanchan_envs(
        env, env_state, k_desync, cfg.num_envs, cfg.round_mode, reset_mode=reset_mode
    )
    if use_pmap:
        env_state = shard_for_pmap(
            jax.tree_util.tree_map(lambda x: x.reshape((n_devices, envs_per_dev) + x.shape[1:]), env_state),
            n_devices,
        )
        w_tables_exec = shard_for_pmap(w_tables.reshape((n_devices, envs_per_dev) + w_tables.shape[1:]), n_devices)
        learn_mask_exec = shard_for_pmap(
            learning_seat_mask.reshape((n_devices, envs_per_dev) + learning_seat_mask.shape[1:]), n_devices
        )
    else:
        w_tables_exec = w_tables
        learn_mask_exec = learning_seat_mask

    np_rng = np.random.default_rng(cfg.seed + start_update)

    # =========================================================================
    # JIT/PMAP 1: Vectorized Rollout (Per-Rollout Single-Snapshot PFSP, Zero Recompile!)
    # =========================================================================
    use_oracle_phase2 = (not use_public) or bool(cfg.rnad.train_oracle_after_warmup)

    def _rollout_single_dev(
        use_oracle: bool,
        init_env_state,
        p_pi,
        p_opp,
        p_b_ema,
        p_grp_base,
        p_oracle,
        w_tab,
        learn_mask,
        t_cal,
        roll_rng,
    ):
        def grp_base_fn(gf):
            return grp_net.apply(p_grp_base, gf)

        opp_temp = float(cfg.rnad.opp_temperature)

        def eval_single_env_step(st, w_abs, l_mask_4, step_rng, is_self_play: bool):
            k_drop, k_act, k_step, _ = jax.random.split(step_rng, 4)
            clean_st = clean_auto_reset_state(st)
            cp = clean_st.current_player.astype(jnp.int32)
            legal_mask = clean_st.legal_action_mask.astype(jnp.bool_)

            obs = encode_obs_v6(clean_st)
            # The Oracle is auxiliary in the public-value path; after warmup it
            # can be frozen, in which case its full forward is pure latency.
            ora_planes = (
                encode_oracle_planes(clean_st)
                if use_oracle
                else jnp.zeros((NUM_ORACLE_PLANES, 34), dtype=jnp.float32)
            )
            grp_f = encode_grp_features(clean_st)
            tbl = extract_table_snapshot(clean_st)
            rsnap = None if cfg.rnad.freeze_belief else extract_ron_snapshot(clean_st)

            w_ego_4x4 = rotate_utility_matrix_ego(w_abs, cp)
            w_me = w_ego_4x4[0]
            w_opp_5d = build_opponent_utility_features(
                w_ego_4x4[1:],
                jnp.ones((3,), dtype=jnp.float32),
                rng_key=k_drop,
                dropout_prob=cfg.rnad.utility_dropout,
            )

            b_out = belief_net.apply(
                p_b_ema,
                planes=obs["planes"],
                scalars=obs["scalars"],
                river_tokens=obs["river_tokens"],
                river_tile_ids=obs["river_tile_ids"],
                river_valid_mask=obs["river_valid_mask"],
                w_opp_5d=w_opp_5d,
                temperature_cal=t_cal,
            )
            grp_curr_4x4, grp_logits_base = grp_net.apply(p_grp_base, grp_f, return_logits=True)

            du_ron_3opp, du_ron_87, du_agari_3, du_ryu, call_threat = compute_analytical_trinity(
                s_table=tbl,
                p_deal_3opp=b_out["p_deal"],
                p_score_bins=b_out["p_score_bin"],
                p_call_threat_3=b_out["p_call_threat"],
                p_tenpai_3=b_out["p_tenpai"],
                w_me=w_me,
                last_draw_type=obs["last_draw_type"],
                is_last_draw_red=obs["is_last_draw_red"],
                grp_fn=grp_base_fn,
                curr_mat=grp_curr_4x4,
            )

            if use_oracle:
                ora_out = oracle_net.apply(
                    p_oracle,
                    planes=obs["planes"],
                    oracle_planes=ora_planes,
                    scalars=obs["scalars"],
                    w_table_ego=w_ego_4x4,
                    grp_logits_abs=grp_logits_base,
                    current_player=cp,
                    river_spatial_feat=b_out["river_spatial_feat"],
                )
                v_oracle_4x4 = ora_out["probs_4x4"]
                v_delta_u_ego = ora_out["delta_u_ego"]
            else:
                v_oracle_4x4 = jnp.zeros((4, 4), dtype=jnp.float32)
                v_delta_u_ego = jnp.zeros((4,), dtype=jnp.float32)

            pol_kwargs = dict(
                planes=obs["planes"],
                delta_u_ron_3opp=du_ron_3opp,
                call_threat_plane=call_threat,
                scalars=obs["scalars"],
                river_tokens=obs["river_tokens"],
                river_tile_ids=obs["river_tile_ids"],
                river_valid_mask=obs["river_valid_mask"],
                last_draw_type=obs["last_draw_type"],
                is_last_draw_red=obs["is_last_draw_red"],
                target_type=obs["target_type"],
                target_is_red=obs["target_is_red"],
                w_ego=w_me,
                delta_u_agari_3=du_agari_3,
                delta_u_ryuukyoku=du_ryu,
                delta_u_ron_87=du_ron_87,
                legal_action_mask=legal_mask,
            )
            if use_public:
                logits_pi, aux_pi = policy_net.apply(p_pi, return_aux=True, **pol_kwargs)
                v_me = aux_pi["v_me"]
                rank_probs_ego = aux_pi["rank_probs_ego"]
                g_pi = aux_pi["g"]
            else:
                logits_pi = policy_net.apply(p_pi, **pol_kwargs)
                v_me = jnp.zeros((), dtype=jnp.float32)
                rank_probs_ego = jnp.zeros((4, 4), dtype=jnp.float32)
                g_pi = jnp.zeros((cfg.model.global_hidden_dim,), dtype=jnp.float32)
            p_riichi_pi = masked_categorical_probs(logits_pi, legal_mask)[Action.RIICHI]
            if is_self_play:
                is_learn = jnp.bool_(True)
                log_p_act = masked_categorical_log_probs(logits_pi, legal_mask)
                action = jax.random.categorical(k_act, log_p_act).astype(jnp.int32)
                old_log_p = log_p_act[action]
            else:
                logits_opp = policy_net.apply(p_opp, **pol_kwargs)
                is_learn = l_mask_4[cp]
                if opp_temp <= 0.0:
                    opp_act = jnp.argmax(jnp.where(legal_mask, logits_opp, NEG_INF)).astype(jnp.int32)
                    log_p_pi = masked_categorical_log_probs(logits_pi, legal_mask)
                    act_pi = jax.random.categorical(k_act, log_p_pi).astype(jnp.int32)
                    action = jnp.where(is_learn, act_pi, opp_act)
                    old_log_p = jnp.where(is_learn, log_p_pi[action], jnp.float32(0.0))
                else:
                    scaled_opp = logits_opp / jnp.float32(opp_temp)
                    active_logits = jnp.where(is_learn, logits_pi, scaled_opp)
                    log_p_act = masked_categorical_log_probs(active_logits, legal_mask)
                    action = jax.random.categorical(k_act, log_p_act).astype(jnp.int32)
                    old_log_p = log_p_act[action]

            raw_next = env.step(clean_st, action, k_step)
            terminated = raw_next.terminated
            truncated = raw_next.truncated
            done = terminated | truncated
            round_ended = (
                done
                | (raw_next.round_state.round != clean_st.round_state.round)
                | (raw_next.round_state.honba != clean_st.round_state.honba)
            )
            pending_has_winner = jnp.any(clean_st.pending_winners)
            pending_winner = jnp.argmax(clean_st.pending_winners.astype(jnp.int32)).astype(jnp.int32)
            step_winner_abs = jnp.where(
                (action == Action.TSUMO) | (action == Action.RON),
                cp,
                jnp.where((action == Action.PASS) & pending_has_winner, pending_winner, jnp.int32(4)),
            )
            scores_curr = clean_st.round_state.score.astype(jnp.int32)
            scores_post = raw_next.round_state.score.astype(jnp.int32)
            # Only a *terminated* hanchan has an exact final rank. A truncated rollout
            # state must not be labeled with its current score ordering; its target is
            # handled by calculate_dual_rate_simplex_td_lambda via the `truncated` mask.
            term_rank_4x4 = compute_terminal_rank_matrix_4x4(scores_post, raw_next.round_state.init_wind, terminated)
            term_u_abs = compute_terminal_utility_vector(term_rank_4x4, w_abs)
            rewards = jnp.where(terminated, term_u_abs, jnp.zeros_like(term_u_abs))
            # Store the 29-d next-state GRP features; the GRP_EMA forward for all
            # transitions runs in ``prepare`` as one big batched apply instead of
            # a small per-scan-step apply inside the rollout.
            grp_ema_feat = encode_grp_features(raw_next)

            # The auto-reset is applied once at the batch level in ``scan_step``.
            # A per-lane cond here would make ``env.init``'s Yaku.CACHE a cond
            # operand that vmap copies once per lane (the 20cf8ff regression).
            next_st = raw_next

            trans = {
                "planes": obs["planes"].astype(plane_store_dtype),
                "oracle_planes": ora_planes.astype(plane_store_dtype),
                "scalars": obs["scalars"],
                "river_tokens": obs["river_tokens"],
                "river_tile_ids": obs["river_tile_ids"].astype(jnp.int8),
                "river_valid_mask": obs["river_valid_mask"],
                "last_draw_type": obs["last_draw_type"].astype(jnp.int8),
                "is_last_draw_red": obs["is_last_draw_red"],
                "target_type": obs["target_type"].astype(jnp.int8),
                "target_is_red": obs["target_is_red"],
                "delta_u_ron_3opp": du_ron_3opp,
                "delta_u_ron_87": du_ron_87,
                "delta_u_agari_3": du_agari_3,
                "delta_u_ryuukyoku": du_ryu,
                "call_threat_plane": call_threat,
                "grp_logits_base": grp_logits_base,
                "grp_curr_4x4": grp_curr_4x4,
                "grp_ema_feat": grp_ema_feat,
                "v_oracle_4x4": v_oracle_4x4,
                "v_delta_u_ego": v_delta_u_ego,
                "belief_pred_mean": jnp.mean(b_out["p_deal"]),
                "term_rank_4x4": term_rank_4x4,
                "term_u_abs": term_u_abs,
                "rewards": rewards,
                "terminated": terminated,
                "truncated": truncated,
                "v_me": v_me,
                "rank_probs_ego": rank_probs_ego,
                "g": g_pi,
                "w_table_ego": w_ego_4x4,
                "w_opp_5d": w_opp_5d,
                "action": action,
                "old_log_prob": old_log_p,
                "p_riichi": p_riichi_pi,
                "legal_mask": legal_mask,
                "current_player": cp.astype(jnp.int8),
                "is_learn": is_learn,
                "done": done,
                "round_ended": round_ended,
                "scores_curr": scores_curr,
                "scores_post": scores_post,
                "step_winner_abs": step_winner_abs.astype(jnp.int8),
            }
            if cfg.rnad.freeze_belief:
                trans["river_spatial_feat"] = b_out["river_spatial_feat"].astype(jnp.float16)
            if rsnap is not None:
                trans["rsnap"] = rsnap
            return next_st, trans

        def scan_step(carry, _):
            st_b, r = carry
            r, k_sub = jax.random.split(r)
            step_keys = jax.random.split(k_sub, envs_per_dev)
            # The 4th split of each lane's key is ``k_reset`` in
            # ``eval_single_env_step``. Recomputing it here is free and keeps the
            # reset key out of the trajectory dict.
            reset_keys = jax.vmap(lambda k: jax.random.split(k, 4))(step_keys)[:, 3]
            parts_st, parts_tr = [], []
            if n_sp_per_dev > 0:
                st_sp, tr_sp = jax.vmap(lambda s, w, lm_, k: eval_single_env_step(s, w, lm_, k, is_self_play=True))(
                    jax.tree_util.tree_map(lambda x: x[:n_sp_per_dev], st_b),
                    w_tab[:n_sp_per_dev],
                    learn_mask[:n_sp_per_dev],
                    step_keys[:n_sp_per_dev],
                )
                parts_st.append(st_sp)
                parts_tr.append(tr_sp)
            if n_pfsp_per_dev > 0:
                st_pf, tr_pf = jax.vmap(lambda s, w, lm_, k: eval_single_env_step(s, w, lm_, k, is_self_play=False))(
                    jax.tree_util.tree_map(lambda x: x[n_sp_per_dev:], st_b),
                    w_tab[n_sp_per_dev:],
                    learn_mask[n_sp_per_dev:],
                    step_keys[n_sp_per_dev:],
                )
                parts_st.append(st_pf)
                parts_tr.append(tr_pf)
            if len(parts_st) == 1:
                next_st_b, trans_b = parts_st[0], parts_tr[0]
            else:
                next_st_b = jax.tree_util.tree_map(
                    lambda a, b: jnp.concatenate([a, b], axis=0), parts_st[0], parts_st[1]
                )
                trans_b = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b], axis=0), parts_tr[0], parts_tr[1])
            # One batch-level reset instead of a per-lane cond inside the vmap.
            # The terminal targets above were computed from ``raw_next`` before
            # this point, so they still see the terminal state.
            next_st_b = _batch_auto_reset(env, next_st_b, trans_b["done"], reset_keys, mode=reset_mode)
            return (next_st_b, r), trans_b

        (final_st_b, _), traj_tb = jax.lax.scan(scan_step, (init_env_state, roll_rng), None, length=cfg.num_steps, unroll=1)

        # Compute bootstrap V_oracle(s_T) at final_st_b for Dual-Rate Simplex TD(lambda)
        def eval_bootstrap(st, w_abs):
            clean_st = clean_auto_reset_state(st)
            cp = clean_st.current_player.astype(jnp.int32)
            obs = encode_obs_v6(clean_st)
            ora_planes = (
                encode_oracle_planes(clean_st)
                if use_oracle
                else jnp.zeros((NUM_ORACLE_PLANES, 34), dtype=jnp.float32)
            )
            grp_f = encode_grp_features(clean_st)
            tbl = extract_table_snapshot(clean_st)
            w_ego_4x4 = rotate_utility_matrix_ego(w_abs, cp)
            w_me = w_ego_4x4[0]
            w_opp_5d = build_opponent_utility_features(
                w_ego_4x4[1:], jnp.ones((3,), dtype=jnp.float32), rng_key=None, dropout_prob=0.0
            )
            b_out = belief_net.apply(
                p_b_ema,
                planes=obs["planes"],
                scalars=obs["scalars"],
                river_tokens=obs["river_tokens"],
                river_tile_ids=obs["river_tile_ids"],
                river_valid_mask=obs["river_valid_mask"],
                w_opp_5d=w_opp_5d,
                temperature_cal=t_cal,
            )
            grp_curr_4x4, grp_logits_base = grp_net.apply(p_grp_base, grp_f, return_logits=True)
            if use_oracle:
                ora_out = oracle_net.apply(
                    p_oracle,
                    planes=obs["planes"],
                    oracle_planes=ora_planes,
                    scalars=obs["scalars"],
                    w_table_ego=w_ego_4x4,
                    grp_logits_abs=grp_logits_base,
                    current_player=cp,
                    river_spatial_feat=b_out["river_spatial_feat"],
                )
                v_boot = ora_out["probs_4x4"]
            else:
                v_boot = jnp.zeros((4, 4), dtype=jnp.float32)
            if use_public:
                du_ron_3opp, du_ron_87, du_agari_3, du_ryu, call_threat = compute_analytical_trinity(
                    s_table=tbl,
                    p_deal_3opp=b_out["p_deal"],
                    p_score_bins=b_out["p_score_bin"],
                    p_call_threat_3=b_out["p_call_threat"],
                    p_tenpai_3=b_out["p_tenpai"],
                    w_me=w_me,
                    last_draw_type=obs["last_draw_type"],
                    is_last_draw_red=obs["is_last_draw_red"],
                    grp_fn=lambda gf: grp_net.apply(p_grp_base, gf),
                    curr_mat=grp_curr_4x4,
                )
                pol_kwargs = dict(
                    planes=obs["planes"],
                    delta_u_ron_3opp=du_ron_3opp,
                    call_threat_plane=call_threat,
                    scalars=obs["scalars"],
                    river_tokens=obs["river_tokens"],
                    river_tile_ids=obs["river_tile_ids"],
                    river_valid_mask=obs["river_valid_mask"],
                    last_draw_type=obs["last_draw_type"],
                    is_last_draw_red=obs["is_last_draw_red"],
                    target_type=obs["target_type"],
                    target_is_red=obs["target_is_red"],
                    w_ego=w_me,
                    delta_u_agari_3=du_agari_3,
                    delta_u_ryuukyoku=du_ryu,
                    delta_u_ron_87=du_ron_87,
                    legal_action_mask=clean_st.legal_action_mask.astype(jnp.bool_),
                )
                _, aux_boot = policy_net.apply(p_pi, return_aux=True, **pol_kwargs)
                g_boot = aux_boot["g"]
                rank_boot_ego = aux_boot["rank_probs_ego"]
            else:
                g_boot = jnp.zeros((cfg.model.global_hidden_dim,), dtype=jnp.float32)
                rank_boot_ego = jnp.zeros((4, 4), dtype=jnp.float32)
            return v_boot, g_boot, rank_boot_ego, cp

        v_boot_b, g_boot_b, rank_boot_ego_b, cp_boot_b = jax.vmap(eval_bootstrap)(final_st_b, w_tab)
        return final_st_b, traj_tb, v_boot_b, g_boot_b, rank_boot_ego_b, cp_boot_b

    # Donate the rollout input env_state: it is dead after the scan and the
    # output is a different buffer. Params/optimizer states are deliberately NOT
    # donated: the rank target head aliases params_pi, and the TPU self-heal
    # snapshots keep device views of the live buffers.
    def _compiled_rollout(use_oracle: bool):
        fn = partial(_rollout_single_dev, use_oracle)
        return (
            jax.pmap(fn, donate_argnums=(0,))
            if use_pmap
            else jax.jit(fn, donate_argnums=(0,))
        )

    rollout_oracle_fn = _compiled_rollout(True)
    rollout_no_oracle_fn = None if use_oracle_phase2 else _compiled_rollout(False)

    n_total = cfg.num_envs * cfg.num_steps
    n_per_dev = envs_per_dev * cfg.num_steps
    mb_per_dev = min(cfg.minibatch_size // n_devices if use_pmap else cfg.minibatch_size, n_per_dev)
    max_prep_c = max(mb_per_dev, min(n_per_dev, 256))
    prep_chunk = max(d for d in range(1, min(n_per_dev, max_prep_c) + 1) if n_per_dev % d == 0)

    # =========================================================================
    # JIT/PMAP 2: Dual-Rate Simplex TD + Tail Masking + Running-RMS + Cached Anchors
    # =========================================================================
    def _make_prepare_fn(precompute_bc_rho: bool):  # noqa: C901
        def _prepare_single_dev(
            traj_tb,
            v_boot_b,
            g_boot_b,
            rank_boot_ego_b,
            cp_boot_b,
            rms_st,
            p_bc,
            p_rho_base,
            p_target_head,
            p_grp_ema,
        ):
            # Transpose (T, B, ...) -> (B, T, ...) for the sequential TD /
            # per-env target math. The big observation tensors are never
            # flattened through this view: ``flat`` below takes them straight
            # from the contiguous (T, B) scan output, which avoids a second
            # full-trajectory materialization (hundreds of MB at large B).
            traj_bt = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), traj_tb)

            def _flat_bt(x: Any) -> Any:
                """Flatten a (B, T, ...) array into the same T-major row order
                as ``flat`` (which reshapes the (T, B, ...) scan output)."""
                return jnp.swapaxes(x, 0, 1).reshape((n_per_dev,) + x.shape[2:])
            # One batched GRP_EMA forward for every transition in the rollout.
            # The rollout used to apply it once per scan step (0.42 ms/step);
            # the values are the same function of the stored 29-d features.
            grp_ema_next_4x4 = grp_net.apply(
                p_grp_ema,
                traj_bt["grp_ema_feat"].reshape((-1, GRP_FEATURE_DIM)),
            ).reshape(traj_bt["grp_ema_feat"].shape[:-1] + (4, 4))

            targets_4x4 = calculate_dual_rate_simplex_td_lambda(
                v_oracle_4x4=traj_bt["v_oracle_4x4"],
                v_bootstrap_4x4=v_boot_b,
                grp_ema_next_4x4=grp_ema_next_4x4,
                terminal_rank_4x4=traj_bt["term_rank_4x4"],
                dones=traj_bt["done"],
                round_ended=traj_bt["round_ended"],
                lambda_intra=cfg.rnad.lambda_intra,
                lambda_inter=cfg.rnad.lambda_inter,
                terminated=traj_bt["terminated"],
                truncated=traj_bt["truncated"],
            )  # (envs_per_dev, T, 4, 4)

            b_idx = jnp.arange(envs_per_dev, dtype=jnp.int32)[:, None]
            t_idx = jnp.arange(cfg.num_steps, dtype=jnp.int32)[None, :]
            cp_bt = traj_bt["current_player"].astype(jnp.int32)

            if use_public:
                # Public target network: apply the Polyak rank head to the NEXT state's
                # global readout. The rollout stores g_t; g_{t+1} is the shifted sequence,
                # with g_boot at the final state. Rotate ego -> absolute using cp_{t+1}.
                g_bt = traj_bt["g"]
                cp_boot = cp_boot_b.astype(jnp.int32)
                g_next = jnp.concatenate([g_bt[:, 1:, :], g_boot_b[:, None, :]], axis=1)
                cp_next = jnp.concatenate([cp_bt[:, 1:], cp_boot[:, None]], axis=1)
                rank_probs_ego_next = apply_rank_head(p_target_head, g_next)
                rank_probs_abs_next = _rotate_ego_to_abs(rank_probs_ego_next, cp_next)
                rank_probs_ego_t = traj_bt["rank_probs_ego"]
                rank_probs_abs_t = _rotate_ego_to_abs(rank_probs_ego_t, cp_bt)
                # Tail bootstrap must use the Polyak target head at s_T, not the
                # pre-update online head; otherwise a trailing partial round is
                # regressed toward its own old prediction at the window edge.
                rank_boot_target_ego = apply_rank_head(p_target_head, g_boot_b)
                rank_boot_target_abs = _rotate_ego_to_abs(rank_boot_target_ego, cp_boot)
                if cfg.rnad.grp_bootstrap_target:
                    # Public fallback: the frozen GRP table prior is stronger than
                    # the local head on the held-out shards (CE 1.10 vs 1.17+).
                    next_target_4x4 = grp_ema_next_4x4
                    boot_target_4x4 = grp_ema_next_4x4[:, -1]
                else:
                    next_target_4x4 = rank_probs_abs_next
                    boot_target_4x4 = rank_boot_target_abs
                targets_policy_4x4 = calculate_dual_rate_simplex_td_lambda(
                    v_oracle_4x4=rank_probs_abs_t,
                    v_bootstrap_4x4=boot_target_4x4,
                    grp_ema_next_4x4=next_target_4x4,
                    terminal_rank_4x4=traj_bt["term_rank_4x4"],
                    dones=traj_bt["done"],
                    round_ended=traj_bt["round_ended"],
                    lambda_intra=cfg.rnad.lambda_intra,
                    lambda_inter=cfg.rnad.lambda_inter,
                    terminated=traj_bt["terminated"],
                    truncated=traj_bt["truncated"],
                )
                targets_policy_ego = _rotate_abs_to_ego(targets_policy_4x4, cp_bt)
                delta_u_policy = jnp.sum((targets_policy_ego - rank_probs_ego_t) * traj_bt["w_table_ego"], axis=-1)
                raw_adv_policy = delta_u_policy[..., 0]
                v_target_policy = raw_adv_policy + traj_bt["v_me"]
            else:
                rank_probs_ego_t = traj_bt["rank_probs_ego"]
                targets_policy_ego = jnp.zeros_like(rank_probs_ego_t)
                raw_adv_policy = jnp.zeros_like(traj_bt["v_me"])
                v_target_policy = jnp.zeros_like(traj_bt["v_me"])

            # Standard true-return advantage (optional): turn-based GAE on the
            # exact terminal utility, with the public v_me as the baseline.
            # The distribution target above is still used for the rank CE.
            gae_valid = jnp.ones_like(traj_bt["done"])
            if use_public and cfg.rnad.use_gae_advantage:
                adv_gae, ret_gae, valid_gae = calculate_turn_based_gae(
                    rewards=traj_bt["rewards"],
                    values=traj_bt["v_me"],
                    dones=traj_bt["done"],
                    current_players=cp_bt,
                    gamma=float(cfg.rnad.gamma),
                    gae_lambda=float(cfg.rnad.gae_lambda),
                )
                act_idx = cp_bt[..., None]
                raw_adv_policy = jnp.take_along_axis(adv_gae, act_idx, axis=-1)[..., 0]
                v_target_policy = jnp.take_along_axis(ret_gae, act_idx, axis=-1)[..., 0]
                gae_valid = jnp.take_along_axis(valid_gae, act_idx, axis=-1)[..., 0]

            win_ego, score_delta_ego, aux_valid = compute_round_outcome_targets(
                scores_curr=traj_bt["scores_curr"],
                scores_post=traj_bt["scores_post"],
                round_ended=traj_bt["round_ended"],
                dones=traj_bt["done"],
                step_winner_abs=traj_bt["step_winner_abs"],
                current_players=cp_bt,
            )

            num_legal = jnp.sum(traj_bt["legal_mask"].astype(jnp.int32), axis=-1)
            base_active = traj_bt["is_learn"] & (num_legal >= 2)
            if cfg.rnad.mask_unterminated_tail:
                comp_cnt = jnp.sum((base_active & aux_valid).astype(jnp.float32))
                if use_pmap:
                    comp_cnt = jax.lax.psum(comp_cnt, axis_name="devices")
                round_valid = jnp.where(comp_cnt > 0.5, aux_valid, jnp.ones_like(aux_valid))
            else:
                round_valid = jnp.ones_like(aux_valid)
            # The public path uses every non-forced learning step; the target network's
            # tail bootstrap is valid, so the old global round mask is not applied to
            # the policy/value update (it is still used by the Oracle auxiliary heads).
            if use_public:
                active_mask = base_active & gae_valid if cfg.rnad.use_gae_advantage else base_active
            else:
                active_mask = base_active & round_valid

            # Legacy privileged-Oracle auxiliary targets (not used by the public policy).
            ego_seats = (cp_bt[:, :, None] + jnp.arange(4, dtype=jnp.int32)[None, None, :]) % 4
            targets_ego = targets_4x4[b_idx[:, :, None], t_idx[:, :, None], ego_seats]
            grp_curr_ego = traj_bt["grp_curr_4x4"][b_idx[:, :, None], t_idx[:, :, None], ego_seats]
            delta_u_target_ego = jnp.sum((targets_ego - grp_curr_ego) * traj_bt["w_table_ego"], axis=-1)
            raw_adv = raw_adv_policy if use_public else delta_u_target_ego[..., 0] - traj_bt["v_delta_u_ego"][..., 0]

            # Honest pre-update value R^2 (overall & late-wall) and mean advantage.
            # In the public path y_true MUST be the value target (v_target_policy =
            # raw_adv + v_me); using delta_u_policy here would make y_true == raw_adv
            # and force R^2 <= 0 by construction (a logging bug, not value quality).
            cnt_act = jnp.sum(active_mask.astype(jnp.float32))
            y_true = v_target_policy if use_public else delta_u_target_ego[..., 0]
            sum_y = jnp.sum(jnp.where(active_mask, y_true, 0.0))
            sum_adv = jnp.sum(jnp.where(active_mask, raw_adv, 0.0))
            sum_sq_res = jnp.sum(jnp.where(active_mask, raw_adv**2, 0.0))
            sum_y_sq = jnp.sum(jnp.where(active_mask, y_true**2, 0.0))

            late_mask = active_mask & (traj_bt["scalars"][..., 15] < (25.0 / 70.0))
            cnt_late = jnp.sum(late_mask.astype(jnp.float32))
            sum_y_late = jnp.sum(jnp.where(late_mask, y_true, 0.0))
            sum_res_late = jnp.sum(jnp.where(late_mask, raw_adv**2, 0.0))
            sum_y2_late = jnp.sum(jnp.where(late_mask, y_true**2, 0.0))

            comp_frac = jnp.mean(aux_valid.astype(jnp.float32))
            bel_pred_mean = jnp.mean(traj_bt["belief_pred_mean"])
            if use_pmap:
                cnt_act = jax.lax.psum(cnt_act, axis_name="devices")
                sum_y = jax.lax.psum(sum_y, axis_name="devices")
                sum_adv = jax.lax.psum(sum_adv, axis_name="devices")
                sum_sq_res = jax.lax.psum(sum_sq_res, axis_name="devices")
                sum_y_sq = jax.lax.psum(sum_y_sq, axis_name="devices")
                cnt_late = jax.lax.psum(cnt_late, axis_name="devices")
                sum_y_late = jax.lax.psum(sum_y_late, axis_name="devices")
                sum_res_late = jax.lax.psum(sum_res_late, axis_name="devices")
                sum_y2_late = jax.lax.psum(sum_y2_late, axis_name="devices")
                comp_frac = jax.lax.pmean(comp_frac, axis_name="devices")
                bel_pred_mean = jax.lax.pmean(bel_pred_mean, axis_name="devices")
            denom_act = jnp.maximum(cnt_act, 1.0)
            y_mean = sum_y / denom_act
            adv_mean = sum_adv / denom_act
            ss_tot = jnp.maximum(sum_y_sq - cnt_act * (y_mean**2), 1e-8)
            oracle_r2 = jnp.where(cnt_act > 1.5, 1.0 - (sum_sq_res / ss_tot), jnp.array(0.0, dtype=jnp.float32))

            y_mean_late = sum_y_late / jnp.maximum(cnt_late, 1.0)
            ss_tot_late = jnp.maximum(sum_y2_late - cnt_late * (y_mean_late**2), 1e-8)
            oracle_r2_late = jnp.where(
                cnt_late > 1.5, 1.0 - (sum_res_late / ss_tot_late), jnp.array(0.0, dtype=jnp.float32)
            )

            new_rms, scaled_adv, rms_val = update_running_rms(
                rms_st,
                raw_adv,
                active_mask,
                beta=cfg.rnad.running_rms_beta,
                eps=cfg.rnad.running_rms_eps,
            )
            if use_pmap:
                synced_sq = jax.lax.pmean(new_rms.second_moment, axis_name="devices")
                synced_steps = jax.lax.pmax(new_rms.steps, axis_name="devices")
                rms_val = jnp.sqrt(jnp.maximum(synced_sq, 0.0) + float(cfg.rnad.running_rms_eps))
                scaled_adv = jnp.where(active_mask, raw_adv / rms_val, 0.0)
                new_rms = RunningRMSState(second_moment=synced_sq, steps=synced_steps)

            # Measure both confounded gap and unconfounded REINFORCE Riichi gradient E[(1_R - p_R) * A]
            can_r = active_mask & traj_bt["legal_mask"][..., Action.RIICHI]
            did_r = can_r & (traj_bt["action"] == Action.RIICHI)
            did_dama = can_r & (traj_bt["action"] != Action.RIICHI)
            sum_r = jnp.sum(jnp.where(did_r, raw_adv, 0.0))
            cnt_r = jnp.sum(did_r.astype(jnp.float32))
            sum_d = jnp.sum(jnp.where(did_dama, raw_adv, 0.0))
            cnt_d = jnp.sum(did_dama.astype(jnp.float32))
            ind_r = (traj_bt["action"] == Action.RIICHI).astype(jnp.float32)
            pg_r_sum = jnp.sum(jnp.where(can_r, (ind_r - traj_bt["p_riichi"]) * raw_adv, 0.0))
            pg_r_cnt = jnp.sum(can_r.astype(jnp.float32))
            if use_pmap:
                sum_r = jax.lax.psum(sum_r, axis_name="devices")
                cnt_r = jax.lax.psum(cnt_r, axis_name="devices")
                sum_d = jax.lax.psum(sum_d, axis_name="devices")
                cnt_d = jax.lax.psum(cnt_d, axis_name="devices")
                pg_r_sum = jax.lax.psum(pg_r_sum, axis_name="devices")
                pg_r_cnt = jax.lax.psum(pg_r_cnt, axis_name="devices")
            has_both_r = (cnt_r > 0.5) & (cnt_d > 0.5)
            riichi_adv_gap = jnp.where(
                has_both_r,
                (sum_r / jnp.maximum(cnt_r, 1.0)) - (sum_d / jnp.maximum(cnt_d, 1.0)),
                jnp.array(0.0, dtype=jnp.float32),
            )
            riichi_pg = jnp.where(
                pg_r_cnt > 0.5,
                pg_r_sum / jnp.maximum(pg_r_cnt, 1.0),
                jnp.array(0.0, dtype=jnp.float32),
            )

            # Pack strictly required arrays for minibatch updates
            keep_keys = [
                "planes",
                "oracle_planes",
                "scalars",
                "w_table_ego",
                "grp_logits_base",
                "current_player",
            ]
            if cfg.rnad.freeze_belief:
                keep_keys.append("river_spatial_feat")
            else:
                keep_keys.extend(["river_tokens", "river_tile_ids", "river_valid_mask", "w_opp_5d"])
            if precompute_bc_rho:
                keep_keys.extend(
                    [
                        "river_tokens",
                        "river_tile_ids",
                        "river_valid_mask",
                        "last_draw_type",
                        "is_last_draw_red",
                        "target_type",
                        "target_is_red",
                        "delta_u_ron_3opp",
                        "delta_u_ron_87",
                        "delta_u_agari_3",
                        "delta_u_ryuukyoku",
                        "call_threat_plane",
                        "action",
                        "old_log_prob",
                        "legal_mask",
                    ]
                )
            flat = {
                k: traj_tb[k].reshape((n_per_dev,) + traj_tb[k].shape[2:])
                for k in dict.fromkeys(keep_keys)
            }
            flat["targets_4x4"] = _flat_bt(targets_4x4)
            flat["delta_u_target_ego"] = _flat_bt(delta_u_target_ego)
            flat["round_valid"] = _flat_bt(round_valid)
            flat["win_ego"] = _flat_bt(win_ego)
            flat["score_delta_ego"] = _flat_bt(score_delta_ego)
            flat["aux_valid"] = _flat_bt(aux_valid)
            # Public value/rank targets (zero in the legacy path; the loss branches).
            flat["v_me"] = _flat_bt(traj_bt["v_me"])
            flat["v_target"] = _flat_bt(v_target_policy)
            flat["rank_probs_ego"] = _flat_bt(rank_probs_ego_t)
            flat["target_rank_probs_ego"] = _flat_bt(targets_policy_ego)

            if precompute_bc_rho:
                flat["adv_scaled"] = _flat_bt(scaled_adv)
                policy_learn_mask = traj_bt["is_learn"] if use_public else (traj_bt["is_learn"] & round_valid)
                flat["is_learn_eff"] = _flat_bt(policy_learn_mask)

                def _eval_bc_rho_chunk(_, chunk):
                    mask_c = chunk["legal_mask"]
                    pol_in = dict(
                        planes=chunk["planes"],
                        delta_u_ron_3opp=chunk["delta_u_ron_3opp"],
                        call_threat_plane=chunk["call_threat_plane"],
                        scalars=chunk["scalars"],
                        river_tokens=chunk["river_tokens"],
                        river_tile_ids=chunk["river_tile_ids"].astype(jnp.int32),
                        river_valid_mask=chunk["river_valid_mask"],
                        last_draw_type=chunk["last_draw_type"].astype(jnp.int32),
                        is_last_draw_red=chunk["is_last_draw_red"],
                        target_type=chunk["target_type"].astype(jnp.int32),
                        target_is_red=chunk["target_is_red"],
                        w_ego=chunk["w_table_ego"][:, 0, :],
                        delta_u_agari_3=chunk["delta_u_agari_3"],
                        delta_u_ryuukyoku=chunk["delta_u_ryuukyoku"],
                        delta_u_ron_87=chunk["delta_u_ron_87"],
                        legal_action_mask=mask_c,
                    )
                    bc_lg = jax.lax.stop_gradient(policy_net.apply(p_bc, **pol_in))
                    if int(cfg.rnad.outer_reset_steps) <= 0:
                        rho_lg = bc_lg
                    else:
                        rho_lg = jax.lax.stop_gradient(policy_net.apply(p_rho_base, **pol_in))
                    _, log_rho_c = compute_dual_anchor_rho_probs(
                        rho_lg,
                        bc_lg,
                        mask_c,
                        mix_bc=cfg.rnad.rho_mix_bc,
                        mix_uniform=cfg.rnad.rho_mix_uniform,
                    )
                    return None, (bc_lg.astype(jnp.float32), log_rho_c.astype(jnp.float32))

                n_chunks = n_per_dev // prep_chunk
                chunk_keys = (
                    "planes",
                    "delta_u_ron_3opp",
                    "call_threat_plane",
                    "scalars",
                    "river_tokens",
                    "river_tile_ids",
                    "river_valid_mask",
                    "last_draw_type",
                    "is_last_draw_red",
                    "target_type",
                    "target_is_red",
                    "w_table_ego",
                    "delta_u_agari_3",
                    "delta_u_ryuukyoku",
                    "delta_u_ron_87",
                    "legal_mask",
                )
                chunk_in = {k: flat[k].reshape((n_chunks, prep_chunk) + flat[k].shape[1:]) for k in chunk_keys}
                _, (bc_lg_c, log_rho_c) = jax.lax.scan(_eval_bc_rho_chunk, None, chunk_in, unroll=1)
                flat["bc_logits"] = bc_lg_c.reshape((n_per_dev, Action.NUM_ACTION))
                flat["log_rho"] = log_rho_c.reshape((n_per_dev, Action.NUM_ACTION))

            if cfg.rnad.freeze_belief:
                ron_overflow = jnp.bool_(False)
            else:
                eff_ron_k_max = max(int(cfg.rnad.ron_k_max), 2 * n_per_dev)
                rsnap_flat = jax.tree_util.tree_map(
                    lambda x: x.reshape((n_per_dev,) + x.shape[2:]), traj_tb["rsnap"]
                )
                y_ron, y_sb, y_ct, y_ten, ron_overflow = compute_sparse_belief_labels(rsnap_flat, k_max=eff_ron_k_max)
                if use_pmap:
                    ron_overflow = jax.lax.pmax(ron_overflow.astype(jnp.int32), axis_name="devices") > 0
                flat["y_ron"] = y_ron
                flat["y_score_bin"] = y_sb
                flat["y_call_threat"] = y_ct
                flat["y_tenpai"] = y_ten
            return (
                flat,
                new_rms,
                rms_val,
                riichi_adv_gap,
                riichi_pg,
                oracle_r2,
                oracle_r2_late,
                adv_mean,
                comp_frac,
                bel_pred_mean,
                ron_overflow,
            )

        return jax.pmap(_prepare_single_dev, axis_name="devices") if use_pmap else jax.jit(_prepare_single_dev)

    prepare_warmup_fn = _make_prepare_fn(precompute_bc_rho=False)
    prepare_full_fn = _make_prepare_fn(precompute_bc_rho=True)

    # =========================================================================
    # JIT/PMAP 3: Decoupled Isolated Optimizers (`update_ora_mb` + `update_bel_pi_mb`)
    # =========================================================================
    def _ora_step_fn(p_ora, o_ora, p_b_ema, mb_ora, t_cal):
        if cfg.rnad.freeze_belief:
            river_feat = jax.lax.stop_gradient(mb_ora["river_spatial_feat"].astype(jnp.float32))
        else:
            b_ema_out = belief_net.apply(
                p_b_ema,
                planes=mb_ora["planes"],
                scalars=mb_ora["scalars"],
                river_tokens=mb_ora["river_tokens"],
                river_tile_ids=mb_ora["river_tile_ids"].astype(jnp.int32),
                river_valid_mask=mb_ora["river_valid_mask"],
                w_opp_5d=mb_ora["w_opp_5d"],
                temperature_cal=t_cal,
            )
            river_feat = jax.lax.stop_gradient(b_ema_out["river_spatial_feat"])

        def ora_loss_fn(p):
            out = oracle_net.apply(
                p,
                planes=mb_ora["planes"].astype(jnp.float32),
                oracle_planes=mb_ora["oracle_planes"].astype(jnp.float32),
                scalars=mb_ora["scalars"],
                w_table_ego=mb_ora["w_table_ego"],
                grp_logits_abs=mb_ora["grp_logits_base"],
                current_player=mb_ora["current_player"].astype(jnp.int32),
                river_spatial_feat=river_feat,
            )
            return compute_oracle_loss_v6(
                out,
                targets_4x4=mb_ora["targets_4x4"],
                round_winner_ego=mb_ora["win_ego"],
                round_score_delta_ego=mb_ora["score_delta_ego"],
                aux_valid=mb_ora["aux_valid"],
                cfg=cfg.oracle,
                delta_u_target_ego=mb_ora["delta_u_target_ego"],
                valid_mask=mb_ora["round_valid"],
            )

        (_, ora_metrics), g_ora = jax.value_and_grad(ora_loss_fn, has_aux=True)(p_ora)
        if use_pmap:
            g_ora = jax.lax.pmean(g_ora, axis_name="devices")
        u_ora, o_ora = tx_oracle.update(g_ora, o_ora, p_ora)
        p_ora = optax.apply_updates(p_ora, u_ora)
        out_metrics = {**ora_metrics, "ora_finite_grads": _tree_is_finite(g_ora).astype(jnp.float32)}
        if use_pmap:
            out_metrics = jax.lax.pmean(out_metrics, axis_name="devices")
        return p_ora, o_ora, out_metrics

    update_ora_mb = jax.pmap(_ora_step_fn, axis_name="devices") if use_pmap else jax.jit(_ora_step_fn)

    def _make_bel_pi_step(update_policy: bool):
        def step_fn(
            p_pi,
            o_pi,
            p_b_fast,
            o_bel,
            p_b_ema,
            mb,
            shield_lam,
            ron_overflow,
            alpha_rnad,
            entropy_coef,
        ):
            # 1. Belief Update (frozen by default; if enabled, guarded against ron_k_max overflow)
            if not cfg.rnad.freeze_belief:

                def bel_loss_fn(p):
                    out = belief_net.apply(
                        p,
                        planes=mb["planes"],
                        scalars=mb["scalars"],
                        river_tokens=mb["river_tokens"],
                        river_tile_ids=mb["river_tile_ids"].astype(jnp.int32),
                        river_valid_mask=mb["river_valid_mask"],
                        w_opp_5d=mb["w_opp_5d"],
                        temperature_cal=1.0,
                    )
                    return compute_belief_loss_v6(
                        out,
                        y_ron=mb["y_ron"],
                        y_score_bin=mb["y_score_bin"],
                        y_call_threat=mb["y_call_threat"],
                        y_tenpai=mb["y_tenpai"],
                        cfg=cfg.belief,
                    )

                (_, bel_metrics), g_bel = jax.value_and_grad(bel_loss_fn, has_aux=True)(p_b_fast)
                if use_pmap:
                    g_bel = jax.lax.pmean(g_bel, axis_name="devices")

                def _apply_bel(_):
                    u_bel, new_o_bel = tx_belief.update(g_bel, o_bel, p_b_fast)
                    new_p_fast = optax.apply_updates(p_b_fast, u_bel)
                    new_p_ema = ema_update_params(p_b_ema, new_p_fast, cfg.belief.ema_tau)
                    return new_p_fast, new_o_bel, new_p_ema

                p_b_fast, o_bel, p_b_ema = jax.lax.cond(
                    ron_overflow,
                    lambda _: (p_b_fast, o_bel, p_b_ema),
                    _apply_bel,
                    None,
                )
                finite_all = ron_overflow | _tree_is_finite(g_bel)
            else:
                bel_metrics = {
                    "belief_loss": jnp.array(0.0, dtype=jnp.float32),
                    "belief_deal_bce": jnp.array(0.0, dtype=jnp.float32),
                    "belief_score_ce": jnp.array(0.0, dtype=jnp.float32),
                    "belief_call_bce": jnp.array(0.0, dtype=jnp.float32),
                    "belief_tenpai_bce": jnp.array(0.0, dtype=jnp.float32),
                    "belief_pos_rate": jnp.array(0.0, dtype=jnp.float32),
                    "belief_pred_mean": jnp.array(0.0, dtype=jnp.float32),
                }
                finite_all = jnp.bool_(True)

            # 2. Policy Update (Isolated chain tx_policy — skipped in Phase 1 warmup!)
            if update_policy:
                pol_in = dict(
                    planes=mb["planes"],
                    delta_u_ron_3opp=mb["delta_u_ron_3opp"],
                    call_threat_plane=mb["call_threat_plane"],
                    scalars=mb["scalars"],
                    river_tokens=mb["river_tokens"],
                    river_tile_ids=mb["river_tile_ids"].astype(jnp.int32),
                    river_valid_mask=mb["river_valid_mask"],
                    last_draw_type=mb["last_draw_type"].astype(jnp.int32),
                    is_last_draw_red=mb["is_last_draw_red"],
                    target_type=mb["target_type"].astype(jnp.int32),
                    target_is_red=mb["target_is_red"],
                    w_ego=mb["w_table_ego"][:, 0, :],
                    delta_u_agari_3=mb["delta_u_agari_3"],
                    delta_u_ryuukyoku=mb["delta_u_ryuukyoku"],
                    delta_u_ron_87=mb["delta_u_ron_87"],
                    legal_action_mask=mb["legal_mask"],
                )
                bc_logits = jax.lax.stop_gradient(mb["bc_logits"])
                log_rho = jax.lax.stop_gradient(mb["log_rho"])

                def pi_loss_fn(p):
                    logits, aux = policy_net.apply(p, return_aux=True, **pol_in)
                    loss, pm = compute_policy_loss_v6(
                        logits=logits,
                        actions=mb["action"],
                        old_log_probs=mb["old_log_prob"],
                        advantages_scaled=mb["adv_scaled"],
                        log_rho=log_rho,
                        bc_logits=bc_logits,
                        legal_mask=mb["legal_mask"],
                        learning_seat_mask=mb["is_learn_eff"],
                        cfg=cfg.rnad,
                        shield_lambda=shield_lam,
                        alpha_rnad=alpha_rnad,
                        entropy_coef=entropy_coef,
                    )
                    if use_public:
                        mask = mb["legal_mask"].astype(jnp.bool_)
                        num_legal = jnp.sum(mask.astype(jnp.int32), axis=-1)
                        value_active = num_legal >= 2
                        v = aux["v_me"]
                        value_loss = 0.5 * masked_mean((v - mb["v_target"]) ** 2, value_active)
                        rank_probs = aux["rank_probs_ego"]
                        rank_ce_per = -jnp.mean(
                            jnp.sum(
                                mb["target_rank_probs_ego"] * jnp.log(jnp.clip(rank_probs, 1e-7, 1.0)),
                                axis=-1,
                            ),
                            axis=-1,
                        )  # mean over the 4 ego seats -> (mb,)
                        rank_ce = masked_mean(rank_ce_per, value_active)
                        loss = loss + float(cfg.rnad.value_coef) * value_loss + float(cfg.rnad.rank_coef) * rank_ce
                        pm["value_loss"] = value_loss
                        pm["rank_ce"] = rank_ce
                    pm["beta_risk"] = aux["beta_risk"]
                    pm["beta_offense"] = aux["beta_offense"]
                    return loss, pm

                (_, pi_metrics), g_pi = jax.value_and_grad(pi_loss_fn, has_aux=True)(p_pi)
                if use_pmap:
                    g_pi = jax.lax.pmean(g_pi, axis_name="devices")
                u_pi, o_pi = tx_policy.update(g_pi, o_pi, p_pi)
                p_pi = optax.apply_updates(p_pi, u_pi)
                finite_all = finite_all & _tree_is_finite(g_pi)
            else:
                pi_metrics = {
                    "policy_loss": jnp.array(0.0, dtype=jnp.float32),
                    "ppo_loss": jnp.array(0.0, dtype=jnp.float32),
                    "rnad_kl": jnp.array(0.0, dtype=jnp.float32),
                    "bc_kl": jnp.array(0.0, dtype=jnp.float32),
                    "shield_loss": jnp.array(0.0, dtype=jnp.float32),
                    "approx_kl": jnp.array(0.0, dtype=jnp.float32),
                    "clip_frac": jnp.array(0.0, dtype=jnp.float32),
                    "policy_entropy": jnp.array(1.0, dtype=jnp.float32),
                    "active_frac": jnp.array(0.0, dtype=jnp.float32),
                    "p_riichi_legal": jnp.array(0.0, dtype=jnp.float32),
                    "p_riichi_sum": jnp.array(0.0, dtype=jnp.float32),
                    "n_riichi_legal": jnp.array(0.0, dtype=jnp.float32),
                    "p_call_legal": jnp.array(0.0, dtype=jnp.float32),
                    "p_call_sum": jnp.array(0.0, dtype=jnp.float32),
                    "n_call_legal": jnp.array(0.0, dtype=jnp.float32),
                    "beta_risk": jnp.array(0.0, dtype=jnp.float32),
                    "beta_offense": jnp.array(0.0, dtype=jnp.float32),
                }

            all_metrics = {**bel_metrics, **pi_metrics, "finite_grads": finite_all.astype(jnp.float32)}
            if use_pmap:
                all_metrics = jax.lax.pmean(all_metrics, axis_name="devices")
            return p_pi, o_pi, p_b_fast, o_bel, p_b_ema, all_metrics

        return jax.pmap(step_fn, axis_name="devices") if use_pmap else jax.jit(step_fn)

    update_bel_pi_warmup = None if cfg.rnad.freeze_belief else _make_bel_pi_step(update_policy=False)
    update_bel_pi_full = _make_bel_pi_step(update_policy=True)

    # =========================================================================
    # Main Training Loop (Phase 1 Warmup -> Phase 2 Sovereign V6 RL)
    # =========================================================================
    t_cal_arr = _rep(jnp.asarray(belief_t_cal, dtype=jnp.float32))

    # Replicate states across all GPUs if multi-GPU `pmap` is active
    params_pi = _rep(params_pi)
    opt_pi = _rep(opt_pi)
    params_oracle = _rep(params_oracle)
    opt_oracle = _rep(opt_oracle)
    params_b_fast = _rep(params_b_fast)
    opt_belief = _rep(opt_belief)
    params_b_ema = _rep(params_b_ema)
    params_grp_base_exec = _rep(params_grp_base)
    params_grp_ema_exec = _rep(params_grp_ema)
    params_bc_exec = _rep(params_bc)
    params_rho_base = _rep(params_rho_base)
    rms_state = _rep(rms_state)
    # Public Polyak target head (rank/value). Replicated if pmap. The legacy path gets a
    # one-element dummy PyTree so pmap still has a mapped (unused) argument.
    if use_public:
        params_target_head = extract_rank_head(params_pi)
    else:
        _dummy_head = {
            "rank_value_hidden": jnp.zeros((1,), dtype=jnp.float32),
            "rank_head": jnp.zeros((1,), dtype=jnp.float32),
        }
        params_target_head = _rep(_dummy_head) if use_pmap else _dummy_head
    if use_public and resume_state is not None and resume_state.get("params_target_head") is not None:
        _validate_resume_tree(
            "Policy target head",
            _unrep(params_target_head),
            resume_state["params_target_head"],
            resume_path,
            require_fp32=True,
        )
        params_target_head = _rep(jax.device_put(resume_state["params_target_head"]))

    def _save_resume_ckpt(completed_upd: int) -> None:
        if checkpoint_path is None:
            return
        payload = {
            "completed_updates": int(completed_upd),
            "params_pi": _unrep(params_pi),
            "params_bc": _unrep(params_bc_exec),
            "params_rho_base": _unrep(params_rho_base),
            "params_oracle": _unrep(params_oracle),
            "params_b_fast": _unrep(params_b_fast),
            "params_b_ema": _unrep(params_b_ema),
            "params_target_head": _unrep(params_target_head) if use_public else None,
            "opt_pi": _unrep(opt_pi),
            "opt_oracle": _unrep(opt_oracle),
            "opt_belief": _unrep(opt_belief),
            "rms_state": _unrep(rms_state),
            "pfsp_pool": list(pfsp_pool),
            "outer_snapshots": list(outer_snapshots),
            "history": list(history),
            "steps_since_outer_reset": int(steps_since_outer_reset),
            "healer_lr_scale": float(healer.current_lr_scale),
            "kl_lr_scale": float(kl_lr_scale),
            "kl_lr_cooldown": int(kl_lr_cooldown),
            "t_cal": float(belief_t_cal),
        }
        saved = _atomic_save_pickle(checkpoint_path, payload)
        if verbose:
            print(f"[Phase 1/2 RL] Saved resumable checkpoint at upd {completed_upd} -> {saved}", flush=True)
        if on_checkpoint is not None:
            on_checkpoint(completed_upd, saved)
        if on_checkpoint_state is not None:
            # Reuse the in-memory payload: the periodic evaluator used to reopen
            # the just-written 34-74 MB pickle, a second synchronous host read
            # of the same parameters.
            on_checkpoint_state(completed_upd, payload)

    # Initial healthy checkpoint before updates (stored un-replicated on host)
    healer.save_checkpoint(
        start_update,
        {
            "params_pi": _unrep(params_pi),
            "params_rho_base": _unrep(params_rho_base),
            "opt_pi": _unrep(opt_pi),
            "params_oracle": _unrep(params_oracle),
            "opt_oracle": _unrep(opt_oracle),
            "params_b_fast": _unrep(params_b_fast),
            "opt_belief": _unrep(opt_belief),
            "params_b_ema": _unrep(params_b_ema),
            "rms_state": _unrep(rms_state),
        },
        to_host=snapshot_to_host,
    )

    if start_update >= cfg.num_updates:
        if verbose:
            print(
                f"[Phase 1/2 RL] Already reached target updates ({start_update}/{cfg.num_updates}); skipping loop.",
                flush=True,
            )
    elif verbose:
        print(
            f"[Phase 1/2 RL] devices={n_devices} ({'pmap' if use_pmap else 'jit'}) | "
            f"envs={cfg.num_envs} x T={cfg.num_steps} ({n_total:,} steps/upd) | "
            f"updates={start_update}->{cfg.num_updates} (warmup={cfg.rnad.warmup_updates}) | "
            f"freeze_belief={cfg.rnad.freeze_belief} | lambda_intra={cfg.rnad.lambda_intra} | "
            f"Compiling rollout + update XLA graphs on first update...",
            flush=True,
        )
    t_rl_start = time.perf_counter()
    last_eff_lr: Optional[float] = None
    kl_lr_scale = float(resume_state.get("kl_lr_scale", 1.0)) if resume_state is not None else 1.0
    kl_lr_cooldown = int(resume_state.get("kl_lr_cooldown", 0)) if resume_state is not None else 0
    if float(cfg.rnad.target_kl) <= 0.0:
        kl_lr_scale = 1.0
        kl_lr_cooldown = 0
    else:
        kl_lr_scale = float(np.clip(kl_lr_scale, cfg.rnad.kl_lr_min, cfg.rnad.kl_lr_max))
        # Never resume a saturated controller on top of a reduced self-heal LR:
        # 0.25 * 8 = 2x base silently undoes the healing cut.
        if healer.current_lr_scale < 1.0:
            kl_lr_scale = min(kl_lr_scale, 1.0)
            kl_lr_cooldown = max(kl_lr_cooldown, int(cfg.rnad.kl_lr_cooldown))
    # Compare opponent pool members by identity, not by ``id()``: after a deque
    # eviction CPython may reuse the address for a brand-new dict, which would
    # silently install the wrong (evicted) opponent from the stale cache.
    cached_opp_obj: Any = None
    cached_opp_exec: Any = None
    warmup_unlocked = start_update >= int(cfg.rnad.warmup_updates)
    extra_warmup_used = 0
    max_extra_warmup = 25
    phase2_step = max(0, start_update - int(cfg.rnad.warmup_updates))
    aborted = False

    ORA_BUF_KEYS = (
        "planes",
        "oracle_planes",
        "scalars",
        "w_table_ego",
        "grp_logits_base",
        "current_player",
        "river_spatial_feat",
        "targets_4x4",
        "delta_u_target_ego",
        "win_ego",
        "score_delta_ego",
        "aux_valid",
        "round_valid",
    )
    ORA_FP16_KEYS = frozenset(("planes", "oracle_planes", "river_spatial_feat"))
    ora_src_keys = (
        "planes",
        "oracle_planes",
        "scalars",
        "w_table_ego",
        "grp_logits_base",
        "current_player",
        "targets_4x4",
        "delta_u_target_ego",
        "win_ego",
        "score_delta_ego",
        "aux_valid",
        "round_valid",
    ) + (
        ("river_spatial_feat",)
        if cfg.rnad.freeze_belief
        else ("river_tokens", "river_tile_ids", "river_valid_mask", "w_opp_5d")
    )
    use_ora_replay = bool(cfg.rnad.freeze_belief and int(cfg.oracle.replay_updates) > 1)
    ora_replay: Deque[Dict[str, np.ndarray]] = deque(maxlen=max(1, int(cfg.oracle.replay_updates)))
    n_mb_per_epoch = max(1, n_per_dev // mb_per_dev)
    ora_update_epochs = max(1, int(cfg.oracle.update_epochs))

    for upd in range(start_update, cfg.num_updates):
        t_upd_start = time.perf_counter()
        _marks: Optional[Dict[str, float]] = {} if _PROFILE else None
        _t = t_upd_start
        in_warmup = not warmup_unlocked

        # Outer R-NaD hard reset at every `outer_reset_steps` (when > 0) or healthy PFSP snapshotting (when <= 0)
        if (
            (not in_warmup)
            and int(cfg.rnad.outer_reset_steps) > 0
            and phase2_step > 0
            and (phase2_step % int(cfg.rnad.outer_reset_steps) == 0)
        ):
            snap = _clone_host_params(_unrep(params_pi))
            pfsp_pool.append(snap)
            outer_snapshots.append(snap)
            params_rho_base = _rep(jax.device_put(snap))
            # Surgical AdamW reset: zero ONLY m_t, preserve 100% of v_t!
            opt_pi = _rep(reset_adam_first_moment_only(_unrep(opt_pi)))
            steps_since_outer_reset = 0
            last_eff_lr = None
        elif (
            (not in_warmup)
            and int(cfg.rnad.outer_reset_steps) <= 0
            and int(cfg.rnad.pfsp_snapshot_interval) > 0
            and phase2_step > 0
            and (phase2_step % int(cfg.rnad.pfsp_snapshot_interval) == 0)
            and history
            and history[-1].get("healed", 0.0) < 0.5
            and healer.is_snapshot_safe(history[-1])
        ):
            snap = _clone_host_params(_unrep(params_pi))
            pfsp_pool.append(snap)
            outer_snapshots.append(snap)

        # Apply smooth post-reset & Phase-2-entry warmup + self-healing LR scaling (zero-copy!)
        if in_warmup:
            frac = 1.0
        elif steps_since_outer_reset < int(cfg.rnad.reset_warmup_steps):
            frac = 0.1 + 0.9 * (steps_since_outer_reset + 1) / max(int(cfg.rnad.reset_warmup_steps), 1)
            steps_since_outer_reset += 1
        else:
            frac = 1.0
        eff_lr = float(cfg.rnad.policy_lr) * healer.current_lr_scale * frac * kl_lr_scale
        if last_eff_lr is None or abs(eff_lr - last_eff_lr) > 1e-12:
            opt_pi = set_injected_lr(opt_pi, eff_lr, n_devices=n_devices if use_pmap else 1)
            last_eff_lr = eff_lr

        # Per-Rollout single-snapshot opponent. PSRO passes an explicit population +
        # meta-strategy; otherwise the legacy 50% BC / 50% FIFO pool is used.
        if opponent_pool is not None and opponent_meta is not None and len(opponent_pool) > 0:
            p = np.asarray(opponent_meta, dtype=np.float64).reshape(-1)
            if p.size != len(opponent_pool):
                raise ValueError(f"opponent_meta has {p.size} weights for {len(opponent_pool)} opponents")
            p = np.clip(p, 0.0, None)
            p = p / max(p.sum(), 1e-12)
            opp_idx = int(np_rng.choice(len(opponent_pool), p=p))
            chosen_opp = opponent_pool[opp_idx]
            if chosen_opp is not cached_opp_obj:
                cached_opp_obj = chosen_opp
                cached_opp_exec = _rep(jax.device_put(chosen_opp))
            params_opp = cached_opp_exec
        elif len(pfsp_pool) > 1 and np_rng.random() < 0.50:
            params_opp = params_bc_exec
        else:
            opp_idx = int(np_rng.integers(0, len(pfsp_pool)))
            chosen_opp = pfsp_pool[opp_idx]
            if chosen_opp is not cached_opp_obj:
                cached_opp_obj = chosen_opp
                cached_opp_exec = _rep(jax.device_put(chosen_opp))
            params_opp = cached_opp_exec

        rng, k_roll = jax.random.split(rng)
        k_roll_exec = shard_for_pmap(jax.random.split(k_roll, n_devices), n_devices) if use_pmap else k_roll
        (
            env_state,
            traj_tb,
            v_boot_b,
            g_boot_b,
            rank_boot_ego_b,
            cp_boot_b,
        ) = (
            rollout_oracle_fn if (in_warmup or use_oracle_phase2) else rollout_no_oracle_fn
        )(
            env_state,
            params_pi,
            params_opp,
            params_b_ema,
            params_grp_base_exec,
            params_oracle,
            w_tables_exec,
            learn_mask_exec,
            t_cal_arr,
            k_roll_exec,
        )
        if _marks is not None:
            # The rollout is dispatched asynchronously; block here so its device
            # time is booked to "rollout" instead of the next host read (the deck
            # probe), which would otherwise absorb it.
            jax.block_until_ready(env_state)
        _t = _prof_mark(_marks, "rollout", _t)

        # Structural deck uniqueness probe
        raw_decks = np.asarray(jax.device_get(env_state.round_state.deck))
        decks_sig = raw_decks.reshape((cfg.num_envs, -1))[:, :8]
        distinct_ratio = len({row.tobytes() for row in decks_sig}) / max(cfg.num_envs, 1)
        _t = _prof_mark(_marks, "deck_probe", _t)

        prepare_fn = prepare_warmup_fn if in_warmup else prepare_full_fn
        (
            flat_batch,
            rms_state,
            rms_val,
            riichi_adv_gap_arr,
            riichi_pg_arr,
            oracle_r2_arr,
            oracle_r2_late_arr,
            adv_mean_arr,
            comp_frac_arr,
            bel_pred_mean_arr,
            ron_overflow_flag,
        ) = prepare_fn(
            traj_tb,
            v_boot_b,
            g_boot_b,
            rank_boot_ego_b,
            cp_boot_b,
            rms_state,
            params_bc_exec,
            params_rho_base,
            params_target_head,
            params_grp_ema_exec,
        )
        ron_overflow_host = bool(np.asarray(jax.device_get(_unrep(ron_overflow_flag))))
        if ron_overflow_host and verbose:
            print(
                f"[RL WARNING] upd {upd + 1}: ron_k_max overflowed — skipped BeliefNet update to prevent poisoning!",
                flush=True,
            )
        _t = _prof_mark(_marks, "prepare", _t)

        phase2_total = max(int(cfg.num_updates) - int(cfg.rnad.warmup_updates) - 1, 1)
        progress = 0.0 if in_warmup else min(1.0, float(phase2_step) / float(phase2_total))
        shield_lam_val = compute_shield_lambda(progress, cfg.rnad)
        shield_lam = _rep(jnp.asarray(shield_lam_val, dtype=jnp.float32))
        alpha_val = (
            linear_schedule(cfg.rnad.alpha_rnad_start, cfg.rnad.alpha_rnad_end, progress)
            if use_public
            else float(cfg.rnad.alpha_rnad)
        )
        entropy_val = (
            linear_schedule(cfg.rnad.entropy_coef_start, cfg.rnad.entropy_coef_end, progress)
            if use_public
            else float(cfg.rnad.entropy_coef)
        )
        # Replicate once per update, not once per minibatch: each ``_rep`` is a
        # host->device broadcast and the old per-minibatch call added two more
        # synchronizing transfers to every step.
        alpha_exec = _rep(jnp.asarray(alpha_val, dtype=jnp.float32))
        entropy_exec = _rep(jnp.asarray(entropy_val, dtype=jnp.float32))

        # Device-side metric accumulators for this update: no per-minibatch
        # host readback (see ``_acc_minibatch_metrics``).
        metric_sums: Dict[str, Any] = {}
        metric_counts: Dict[str, int] = {}
        finite_acc = jnp.bool_(True)
        all_finite = True

        # 1. Decoupled Oracle Update (host-RAM sliding replay when freeze_belief & replay_updates > 1).
        # In the public-value path the Oracle is auxiliary only (the policy target
        # is the rank head), so after the warmup gate it can be frozen; the
        # legacy path still needs it every update.
        train_oracle_now = in_warmup or use_oracle_phase2
        if train_oracle_now and use_ora_replay:
            # Gather the round-valid rows on the device first and transfer only
            # those. The old path copied every full key (planes, oracle planes,
            # ...) to host and masked there: 0.6-4.9 GB per update at B=128-256,
            # enough to OOM a Kaggle host for a handful of replay chunks.
            flat_n = n_devices * n_per_dev if use_pmap else n_per_dev
            rv_flat = flat_batch["round_valid"].reshape((flat_n,))
            rv_np = np.asarray(jax.device_get(rv_flat), dtype=bool)
            if bool(np.any(rv_np)):
                sel = jnp.asarray(np.flatnonzero(rv_np), dtype=jnp.int32)
                chunk_host: Dict[str, np.ndarray] = {}
                for k in ORA_BUF_KEYS:
                    leaf = flat_batch[k]
                    leaf = (
                        leaf.reshape((flat_n,) + leaf.shape[2:])
                        if use_pmap
                        else leaf.reshape((n_per_dev,) + leaf.shape[1:])
                    )
                    a_val = np.asarray(jax.device_get(leaf[sel]))
                    if k in ORA_FP16_KEYS:
                        a_val = a_val.astype(np.float16, copy=False)
                    chunk_host[k] = a_val
                ora_replay.append(chunk_host)

            if ora_replay:
                chunks_list = list(ora_replay)
                lengths = np.array([len(c["round_valid"]) for c in chunks_list], dtype=np.int64)
                cum = np.cumsum(lengths)
                starts = np.empty_like(cum)
                starts[0] = 0
                starts[1:] = cum[:-1]
                total_rows = int(cum[-1])
                mb_total = mb_per_dev * (n_devices if use_pmap else 1)
                n_ora_mbs = ora_update_epochs * n_mb_per_epoch
                for _ in range(n_ora_mbs):
                    g_idx = np_rng.integers(0, total_rows, size=mb_total)
                    chunk_ids = np.searchsorted(cum, g_idx, side="right")
                    local_ids = g_idx - starts[chunk_ids]
                    order_masks = [
                        (cid, np.flatnonzero(chunk_ids == cid))
                        for cid in range(len(chunks_list))
                        if np.any(chunk_ids == cid)
                    ]
                    mb_ora_host: Dict[str, np.ndarray] = {}
                    for k in ORA_BUF_KEYS:
                        sample_leaf = chunks_list[0][k]
                        buf = np.empty((mb_total,) + sample_leaf.shape[1:], dtype=sample_leaf.dtype)
                        for cid, pos in order_masks:
                            buf[pos] = chunks_list[cid][k][local_ids[pos]]
                        if use_pmap:
                            buf = buf.reshape((n_devices, mb_per_dev) + buf.shape[1:])
                        mb_ora_host[k] = buf
                    mb_ora = (
                        shard_for_pmap(mb_ora_host, n_devices)
                        if use_pmap
                        else jax.tree_util.tree_map(jax.device_put, mb_ora_host)
                    )
                    params_oracle, opt_oracle, m_ora_dict = update_ora_mb(
                        params_oracle, opt_oracle, params_b_ema, mb_ora, t_cal_arr
                    )
                    metric_sums, metric_counts, finite_acc = _acc_minibatch_metrics(
                        metric_sums, metric_counts, finite_acc, _unrep(m_ora_dict)
                    )
        elif train_oracle_now:
            for _ in range(ora_update_epochs):
                perm_o = np_rng.permutation(n_per_dev)
                for start in range(0, n_per_dev, mb_per_dev):
                    idx_np = perm_o[start : start + mb_per_dev]
                    if idx_np.size < mb_per_dev:
                        continue
                    idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
                    if use_pmap:
                        mb_ora = {k: flat_batch[k][:, idx_j] for k in ora_src_keys}
                    else:
                        mb_ora = {k: flat_batch[k][idx_j] for k in ora_src_keys}
                    params_oracle, opt_oracle, m_ora_dict = update_ora_mb(
                        params_oracle, opt_oracle, params_b_ema, mb_ora, t_cal_arr
                    )
                    metric_sums, metric_counts, finite_acc = _acc_minibatch_metrics(
                        metric_sums, metric_counts, finite_acc, _unrep(m_ora_dict)
                    )
        _t = _prof_mark(_marks, "oracle_update", _t)

        # 2. Strictly On-Policy Belief / Policy Update (skipped during warmup when freeze_belief=True)
        bel_pi_step_fn = update_bel_pi_warmup if in_warmup else update_bel_pi_full
        if bel_pi_step_fn is not None:
            # Gather only the keys the belief/policy step reads. The full
            # ``flat_batch`` also carries oracle-only planes and targets
            # (~10 KB/row), which the policy minibatch used to copy for nothing.
            if in_warmup and not cfg.rnad.freeze_belief:
                pi_mb_keys = (
                    "planes",
                    "scalars",
                    "river_tokens",
                    "river_tile_ids",
                    "river_valid_mask",
                    "w_opp_5d",
                    "y_ron",
                    "y_score_bin",
                    "y_call_threat",
                    "y_tenpai",
                )
            else:
                pi_mb_keys = [
                    "planes",
                    "scalars",
                    "river_tokens",
                    "river_tile_ids",
                    "river_valid_mask",
                    "last_draw_type",
                    "is_last_draw_red",
                    "target_type",
                    "target_is_red",
                    "w_table_ego",
                    "delta_u_ron_3opp",
                    "call_threat_plane",
                    "delta_u_ron_87",
                    "delta_u_agari_3",
                    "delta_u_ryuukyoku",
                    "action",
                    "old_log_prob",
                    "legal_mask",
                    "adv_scaled",
                    "bc_logits",
                    "log_rho",
                    "is_learn_eff",
                    "v_target",
                    "target_rank_probs_ego",
                ]
                if not cfg.rnad.freeze_belief:
                    # Belief-only keys: absent from ``flat`` when the belief
                    # update is frozen, and never read by the policy.
                    pi_mb_keys += ["w_opp_5d", "y_ron", "y_score_bin", "y_call_threat", "y_tenpai"]
            for _ in range(cfg.update_epochs):
                perm = np_rng.permutation(n_per_dev)
                for start in range(0, n_per_dev, mb_per_dev):
                    idx_np = perm[start : start + mb_per_dev]
                    if idx_np.size < mb_per_dev:
                        continue
                    idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
                    if use_pmap:
                        mb = {k: flat_batch[k][:, idx_j] for k in pi_mb_keys}
                    else:
                        mb = {k: flat_batch[k][idx_j] for k in pi_mb_keys}
                    (
                        params_pi,
                        opt_pi,
                        params_b_fast,
                        opt_belief,
                        params_b_ema,
                        m_dict,
                    ) = bel_pi_step_fn(
                        params_pi,
                        opt_pi,
                        params_b_fast,
                        opt_belief,
                        params_b_ema,
                        mb,
                        shield_lam,
                        ron_overflow_flag,
                        alpha_exec,
                        entropy_exec,
                    )
                    metric_sums, metric_counts, finite_acc = _acc_minibatch_metrics(
                        metric_sums, metric_counts, finite_acc, _unrep(m_dict)
                    )
        else:
            for mk, mv in (
                ("belief_loss", 0.0),
                ("belief_deal_bce", 0.0),
                ("belief_score_ce", 0.0),
                ("belief_call_bce", 0.0),
                ("belief_tenpai_bce", 0.0),
                ("belief_pos_rate", 0.0),
                ("belief_pred_mean", 0.0),
                ("policy_loss", 0.0),
                ("ppo_loss", 0.0),
                ("rnad_kl", 0.0),
                ("bc_kl", 0.0),
                ("shield_loss", 0.0),
                ("approx_kl", 0.0),
                ("clip_frac", 0.0),
                ("policy_entropy", 1.0),
                ("active_frac", 0.0),
                ("p_riichi_legal", 0.0),
                ("p_riichi_sum", 0.0),
                ("n_riichi_legal", 0.0),
                ("p_call_legal", 0.0),
                ("p_call_sum", 0.0),
                ("n_call_legal", 0.0),
                ("beta_risk", 0.0),
                ("beta_offense", 0.0),
            ):
                metric_sums[mk] = jnp.asarray(mv, dtype=jnp.float32)
                metric_counts[mk] = 1
        if use_public:
            # Polyak target head: lag the public rank/value head by value_target_tau.
            online_head = extract_rank_head(params_pi)
            _tau = float(cfg.rnad.value_target_tau)
            params_target_head = jax.tree_util.tree_map(
                lambda t, o: (1.0 - _tau) * t + _tau * o,
                params_target_head,
                online_head,
            )
        _t = _prof_mark(_marks, "policy_update", _t)

        jax.block_until_ready((params_pi, params_oracle))
        upd_wall_s = max(time.perf_counter() - t_upd_start, 1e-6)
        # One host transfer for all prepare scalars instead of seven syncs.
        (
            _adv_rms,
            _adv_mean,
            _oracle_r2,
            _oracle_r2_late,
            _comp_frac,
            _riichi_adv_gap,
            _riichi_pg,
        ) = jax.device_get(
            _unrep(
                (
                    rms_val,
                    adv_mean_arr,
                    oracle_r2_arr,
                    oracle_r2_late_arr,
                    comp_frac_arr,
                    riichi_adv_gap_arr,
                    riichi_pg_arr,
                )
            )
        )
        summary = {
            "update": float(upd),
            "in_warmup": float(in_warmup),
            "adv_rms": float(np.asarray(_adv_rms)),
            "adv_mean": float(np.asarray(_adv_mean)),
            "oracle_r2": float(np.asarray(_oracle_r2)),
            "oracle_r2_late": float(np.asarray(_oracle_r2_late)),
            "completed_round_frac": float(np.asarray(_comp_frac)),
            "riichi_adv_gap": float(np.asarray(_riichi_adv_gap)),
            "riichi_pg": float(np.asarray(_riichi_pg)),
            "ron_overflow": float(ron_overflow_host),
            "eff_policy_lr": float(eff_lr),
            "kl_lr_scale": float(kl_lr_scale),
            "shield_lambda": float(shield_lam_val),
            "distinct_deck_ratio": float(distinct_ratio),
            "update_wall_s": float(upd_wall_s),
            "sps": float(n_total / upd_wall_s),
        }
        # One host transfer for every metric of the whole update.
        # ``metric_sums`` already holds unreplicated scalars (``_unrep`` was
        # applied to each minibatch result), so no second leading-axis slice.
        metric_host = jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), metric_sums)
        finite_host = np.asarray(jax.device_get(finite_acc)).reshape(-1)
        all_finite = bool(finite_host[0]) if finite_host.size else True
        for mk, total in metric_host.items():
            summary[mk] = float(total) / max(int(metric_counts.get(mk, 1)), 1)
        summary["finite_grads"] = 1.0 if all_finite else 0.0
        if cfg.rnad.freeze_belief:
            summary["belief_pred_mean"] = float(np.asarray(jax.device_get(_unrep(bel_pred_mean_arr))))
        # Exact weighted average across minibatches (avoids 0-dilution on sparse Riichi/Call states)
        sum_n_rii = float(metric_host.get("n_riichi_legal", 0.0))
        sum_p_rii = float(metric_host.get("p_riichi_sum", 0.0))
        # Each pmap'd minibatch reports a per-device mean; scale only when the
        # update really ran across n_devices. With single-device jit the old
        # unconditional ``n_devices`` multiplied the logged counts by 8.
        epoch_scale = float(n_devices if use_pmap else 1) / max(float(cfg.update_epochs), 1.0)
        summary["p_riichi_legal"] = (sum_p_rii / sum_n_rii) if sum_n_rii > 0.0 else 0.0
        summary["p_riichi_sum"] = sum_p_rii * epoch_scale
        summary["n_riichi_legal"] = sum_n_rii * epoch_scale
        sum_n_call = float(metric_host.get("n_call_legal", 0.0))
        sum_p_call = float(metric_host.get("p_call_sum", 0.0))
        summary["p_call_legal"] = (sum_p_call / sum_n_call) if sum_n_call > 0.0 else 0.0
        summary["p_call_sum"] = sum_p_call * epoch_scale
        summary["n_call_legal"] = sum_n_call * epoch_scale

        # PPO KL-targeted LR controller (opt-in). Applied to the NEXT update;
        # the current update already ran at ``eff_lr``. Bounded/rate-limited so
        # it cannot wind up, and frozen after a self-heal LR cut.
        if (
            float(cfg.rnad.target_kl) > 0.0
            and (not in_warmup)
            and np.isfinite(summary.get("approx_kl", float("nan")))
        ):
            if kl_lr_cooldown > 0:
                kl_lr_cooldown -= 1
            else:
                kl_lr_scale = update_kl_lr_scale(
                    kl_lr_scale,
                    float(summary.get("approx_kl", 0.0)),
                    float(cfg.rnad.target_kl),
                    min_scale=float(cfg.rnad.kl_lr_min),
                    max_scale=float(cfg.rnad.kl_lr_max),
                    max_step=float(cfg.rnad.kl_lr_rate),
                    deadband=float(cfg.rnad.kl_lr_deadband),
                )
        summary["kl_lr_scale"] = float(kl_lr_scale)
        summary["kl_lr_cooldown"] = float(kl_lr_cooldown)

        # Oracle readiness gate before unlocking Phase 2 + clear warmup noise from RunningRMS
        if in_warmup and ((upd + 1) >= int(cfg.rnad.warmup_updates)):
            ora_ready = (
                all_finite
                and np.isfinite(summary.get("oracle_rank_ce", float("nan")))
                and float(summary.get("oracle_birkhoff_err", 1.0)) <= float(cfg.rnad.max_birkhoff_err)
            )
            if ora_ready:
                warmup_unlocked = True
                rms_state = _rep(init_running_rms(1.0))
                if enable_self_healing:
                    healer.save_checkpoint(
                        upd + 1,
                        {
                            "params_pi": _unrep(params_pi),
                            "params_rho_base": _unrep(params_rho_base),
                            "opt_pi": _unrep(opt_pi),
                            "params_oracle": _unrep(params_oracle),
                            "opt_oracle": _unrep(opt_oracle),
                            "params_b_fast": _unrep(params_b_fast),
                            "opt_belief": _unrep(opt_belief),
                            "params_b_ema": _unrep(params_b_ema),
                            "rms_state": _unrep(rms_state),
                            "params_target_head": _unrep(params_target_head) if use_public else None,
                        },
                        to_host=snapshot_to_host,
                    )
            elif extra_warmup_used < max_extra_warmup:
                extra_warmup_used += 1
                if verbose:
                    print(
                        f"[RL WARMUP-GATE] Extending warmup ({extra_warmup_used}/{max_extra_warmup}) at upd {upd + 1}: "
                        f"finite={all_finite}, birkhoff_err={summary.get('oracle_birkhoff_err', 1.0):.5f}",
                        flush=True,
                    )
            else:
                raise RuntimeError(
                    f"Phase 1 warmup readiness gate failed after {max_extra_warmup} extra updates: "
                    f"finite={all_finite}, birkhoff_err={summary.get('oracle_birkhoff_err', 1.0):.5f}."
                )

        _t = _prof_mark(_marks, "metrics", _t)

        # Self-healing probe evaluation
        heal_reasons_str = ""
        health_action = "none"
        if enable_self_healing and (not in_warmup):
            report = healer.evaluate_probes(
                summary,
                finite_grads=all_finite,
                distinct_deck_ratio=distinct_ratio,
            )
            health_action = report.action_taken
            heal_reasons_str = ", ".join(report.reasons)
            summary["healed"] = 1.0 if report.action_taken in ("rollback_and_halve_lr", "abort") else 0.0
            if report.action_taken in ("rollback_and_halve_lr", "abort"):
                ora_replay.clear()
                restored = healer.restore_latest()
                if restored is not None:
                    params_pi = _rep(restored["params_pi"])
                    if "params_rho_base" in restored:
                        params_rho_base = _rep(restored["params_rho_base"])
                    opt_pi = _rep(reset_adam_first_moment_only(restored["opt_pi"]))
                    params_oracle = _rep(restored["params_oracle"])
                    opt_oracle = _rep(restored["opt_oracle"])
                    params_b_fast = _rep(restored["params_b_fast"])
                    opt_belief = _rep(restored["opt_belief"])
                    params_b_ema = _rep(restored["params_b_ema"])
                    rms_state = _rep(restored["rms_state"])
                    if use_public and restored.get("params_target_head") is not None:
                        params_target_head = _rep(jax.device_put(restored["params_target_head"]))
                # Make the heal visible immediately: the KL controller ran before
                # this probe and would otherwise re-raise the LR after seeing the
                # lower post-heal KL.
                if float(cfg.rnad.target_kl) > 0.0:
                    kl_lr_scale, kl_lr_cooldown = reset_kl_lr_scale_after_heal(
                        kl_lr_scale, kl_lr_cooldown, cfg.rnad
                    )
                else:
                    kl_lr_scale = 1.0
                    kl_lr_cooldown = 0
                summary["kl_lr_scale"] = float(kl_lr_scale)
                summary["kl_lr_cooldown"] = float(kl_lr_cooldown)
                last_eff_lr = None
                if report.action_taken == "abort":
                    aborted = True
            elif report.healthy and healer.is_snapshot_safe(summary):
                # Snapshot after every successful update, not only every
                # audit_interval updates: a BR as short as 8-80 updates must be
                # able to roll back to the latest healthy iterate, and the
                # Polyak target head must roll back with the online policy.
                healer.save_checkpoint(
                    upd + 1,
                    {
                        "params_pi": _unrep(params_pi),
                        "params_rho_base": _unrep(params_rho_base),
                        "opt_pi": _unrep(opt_pi),
                        "params_oracle": _unrep(params_oracle),
                        "opt_oracle": _unrep(opt_oracle),
                        "params_b_fast": _unrep(params_b_fast),
                        "opt_belief": _unrep(opt_belief),
                        "params_b_ema": _unrep(params_b_ema),
                        "rms_state": _unrep(rms_state),
                        "params_target_head": _unrep(params_target_head) if use_public else None,
                    },
                    to_host=snapshot_to_host,
                )
        _t = _prof_mark(_marks, "health", _t)
        if _PROFILE:
            print(
                f"[PROFILE upd {upd + 1}] "
                + " | ".join(f"{k}={v:.2f}s" for k, v in _marks.items())
                + f" | total={time.perf_counter() - t_upd_start:.2f}s",
                flush=True,
            )

        if not in_warmup and (not aborted):
            phase2_step += 1
        history.append(summary)
        if verbose and (
            upd == start_update
            or (not in_warmup and phase2_step == 1)
            or (upd + 1) % max(int(log_every), 1) == 0
            or (upd + 1) == cfg.num_updates
            or health_action != "none"
        ):
            phase_tag = "WARMUP" if in_warmup else "PHASE2"
            elapsed_rl = max(time.perf_counter() - t_rl_start, 1e-6)
            done_this_run = max(upd - start_update + 1, 1)
            eta_s = (elapsed_rl / done_this_run) * (cfg.num_updates - upd - 1)
            if health_action == "rollback_and_halve_lr":
                heal_str = f" [SELF-HEALED! lr_scale={healer.current_lr_scale:.3g} | {heal_reasons_str}]"
            elif health_action == "abort":
                heal_str = f" [ABORTED(max_heals)! restored healthy ckpt | {heal_reasons_str}]"
            else:
                heal_str = ""
            print(
                f"[RL {phase_tag}] upd {upd + 1}/{cfg.num_updates} ({upd_wall_s:.1f}s, {summary['sps']:,.0f} sps) | "
                f"ora_ce={summary.get('oracle_rank_ce', 0.0):.3f} r2={summary.get('oracle_r2', 0.0):.3f}({summary.get('oracle_r2_late', 0.0):.2f}) "
                f"adv_m={summary.get('adv_mean', 0.0):+.4f} ent={summary.get('policy_entropy', 0.0):.3f} "
                f"lr={summary.get('eff_policy_lr', 0.0):.2e}"
                f"(h={healer.current_lr_scale:.2g},kl={kl_lr_scale:.2g}) "
                f"act={summary.get('active_frac', 0.0):.2f} "
                f"kl={summary.get('approx_kl', 0.0):.4f} rnad={summary.get('rnad_kl', 0.0):.4f} "
                f"bc_kl={summary.get('bc_kl', 0.0):.4f} "
                f"p_rii={summary.get('p_riichi_legal', 0.0):.3f}(n={int(summary.get('n_riichi_legal', 0.0))}) "
                f"rii_pg={summary.get('riichi_pg', 0.0):+.4f} "
                f"p_call={summary.get('p_call_legal', 0.0):.3f}(n={int(summary.get('n_call_legal', 0.0))}) "
                f"b_r={summary.get('beta_risk', 0.0):.3f} b_o={summary.get('beta_offense', 0.0):.3f} | "
                f"ETA={eta_s / 60:.1f}m{heal_str}",
                flush=True,
            )

        if aborted:
            if checkpoint_path is not None:
                _save_resume_ckpt(upd + 1)
            break

        if checkpoint_path is not None and checkpoint_every > 0 and ((upd + 1) % int(checkpoint_every) == 0):
            _save_resume_ckpt(upd + 1)

    if (not aborted) and checkpoint_path is not None and start_update < cfg.num_updates:
        if checkpoint_every <= 0 or (cfg.num_updates % int(checkpoint_every) != 0):
            _save_resume_ckpt(cfg.num_updates)

    # Unreplicate final weights onto device 0 / host cleanly
    final_pi = jax.device_put(jax.device_get(_unrep(params_pi)), jax.local_devices()[0])
    final_b_ema = jax.device_put(jax.device_get(_unrep(params_b_ema)), jax.local_devices()[0])
    final_b_fast = jax.device_put(jax.device_get(_unrep(params_b_fast)), jax.local_devices()[0])
    final_ora = jax.device_put(jax.device_get(_unrep(params_oracle)), jax.local_devices()[0])
    if (not aborted) and start_update < cfg.num_updates and (phase2_step > 0 or not outer_snapshots):
        outer_snapshots.append(_clone_host_params(final_pi))

    return V6RLResult(
        policy_model=policy_net,
        policy_params=final_pi,
        belief_model=belief_net,
        belief_ema_params=final_b_ema,
        belief_fast_params=final_b_fast,
        belief_t_cal=belief_t_cal,
        grp_model=grp_net,
        grp_base_params=params_grp_base,
        oracle_model=oracle_net,
        oracle_params=final_ora,
        outer_snapshots=list(outer_snapshots),
        history=history,
        aborted=bool(aborted),
        completed_updates=int(start_update + len(history)),
    )
