"""CLI Entrypoint for Sovereign-Next Phase 1 (Infrastructure + MacroPhi + Frozen-Backbone Warmup).

Designed to be invoked either directly from the command line or in-process inside a Colab
TPU notebook kernel via `ach.phase1_notebook.train_phase1_pipeline` (never a subprocess,
since `libtpu` is exclusive to the kernel process).
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence

from ach.interfaces import Phase0Bundle
from ach.phase1_config import Phase1Config
from ach.phase1_trainer import train_phase1
from mahjong_rl.jax_runtime import enable_persistent_compilation_cache


def _collect_shards(shard_dir: Optional[Path]) -> List[Path]:
    if shard_dir is None or not shard_dir.is_dir():
        return []
    npz = sorted(shard_dir.glob("*.npz"))
    mm = sorted(p for p in shard_dir.glob("*.memmap") if p.is_dir())
    return npz + mm


def reuse_phase1_input_cache(source_dir: Path, bundle_out_dir: Path) -> None:
    """Copy only revalidated input caches, never critics or optimizer state."""
    source = source_dir
    if (source / "phase1_bundle").is_dir():
        source = source / "phase1_bundle"
    if source.resolve() == bundle_out_dir.resolve():
        raise SystemExit(
            "--reuse-inputs-from must point to a DIFFERENT run; previous critic state must remain separate"
        )
    if not source.is_dir():
        raise SystemExit(f"Input-cache source does not exist: {source}")
    bundle_out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("macro_phi.pkl", "macro_phi_provenance.json", "macro_phi_history.json"):
        src, dst = source / name, bundle_out_dir / name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
    if (source / "source_inputs").is_dir() and not (bundle_out_dir / "source_inputs").exists():
        shutil.copytree(source / "source_inputs", bundle_out_dir / "source_inputs")
    print(f"[Phase1] reused input caches from {source}; all provenance/parity checks remain enabled", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Sovereign-Next (ACH) Phase 1 Infrastructure, 128x4 Eval & Dual Critic Warmup"
    )
    parser.add_argument(
        "--phase0-bundle-dir",
        type=Path,
        required=True,
        help="Directory containing frozen Phase 0 ema_params.msgpack + manifest.json",
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=None,
        help="Phase 0 train shards (always required for production provenance checks)",
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=None,
        help="Phase 0 validation shards (always required for the real 100-game parity check)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output root directory (writes artifacts under <out-dir>/phase1_bundle/)",
    )
    parser.add_argument("--preset", choices=("default", "tiny"), default="default")
    parser.add_argument(
        "--reuse-inputs-from",
        type=Path,
        help="Old phase1_bundle whose MacroPhi/source caches can be revalidated; never copy critics/optimizer",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=None,
        help="Original tenhou-houou yearly tars/directories matching the Phase 0 shard game IDs",
    )
    parser.add_argument("--num-envs", type=int, default=None, help="Parallel rollout envs (auto-halves on TPU OOM)")
    parser.add_argument("--rollout-steps", type=int, default=None, help="Scan length T per rollout chunk")
    parser.add_argument(
        "--chunks-per-update", type=int, default=None, help="Rollout chunks collected per warmup update"
    )
    parser.add_argument("--num-updates", type=int, default=None, help="Number of frozen-backbone warmup updates")
    parser.add_argument("--dup-walls", type=int, default=None, help="Number of duplicate eval walls (default 128)")
    parser.add_argument("--dup-chunk-walls", type=int, default=None, help="Walls per duplicate eval chunk (default 16)")
    parser.add_argument(
        "--skip-dup-eval", action="store_true", help="Skip 128x4 self-check (gate_passed will be False)"
    )
    parser.add_argument(
        "--no-tpu-speed-gates",
        action="store_true",
        help="Disable TPU-only speed/overhead thresholds (for CPU/GPU smoke runs)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <out-dir>/phase1_bundle/phase1_checkpoint.pkl & cached macro_phi.pkl",
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Exit nonzero unless all 5 Phase 1 pass gates are green",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    enable_persistent_compilation_cache()

    cfg = Phase1Config.tiny() if args.preset == "tiny" else Phase1Config()
    if args.num_envs is not None:
        cfg = replace(cfg, rollout=replace(cfg.rollout, num_envs=int(args.num_envs)))
    if args.rollout_steps is not None:
        cfg = replace(cfg, rollout=replace(cfg.rollout, rollout_steps=int(args.rollout_steps)))
    if args.chunks_per_update is not None:
        cfg = replace(cfg, rollout=replace(cfg.rollout, chunks_per_update=int(args.chunks_per_update)))
    if args.num_updates is not None:
        cfg = replace(cfg, warmup=replace(cfg.warmup, num_updates=int(args.num_updates)))
    if args.dup_walls is not None:
        cfg = replace(cfg, dup_eval=replace(cfg.dup_eval, num_walls=int(args.dup_walls)))
    if args.dup_chunk_walls is not None:
        cfg = replace(cfg, dup_eval=replace(cfg.dup_eval, chunk_walls=int(args.dup_chunk_walls)))
    if args.no_tpu_speed_gates:
        cfg = replace(cfg, gate=replace(cfg.gate, enforce_tpu_speed_gates=False))

    cfg = replace(
        cfg,
        macro_phi=replace(cfg.macro_phi, seed=int(args.seed)),
        rollout=replace(cfg.rollout, seed=int(args.seed)),
        dup_eval=replace(cfg.dup_eval, play_seed=int(args.seed)),
        warmup=replace(cfg.warmup, seed=int(args.seed)),
    )

    bundle_out_dir = args.out_dir / "phase1_bundle"
    if args.reuse_inputs_from is not None:
        reuse_phase1_input_cache(args.reuse_inputs_from, bundle_out_dir)
    cached_macro_phi = bundle_out_dir / "macro_phi.pkl"

    train_shards = _collect_shards(args.train_dir)
    val_shards = _collect_shards(args.val_dir)
    if cfg.gate.production or not (args.resume and cached_macro_phi.is_file()):
        if not train_shards or not val_shards:
            raise SystemExit(
                "MacroPhiNet requires --train-dir and --val-dir with Phase 0 .npz shards "
                f"(or an existing cached {cached_macro_phi} with --resume)."
            )

    phase0_bundle = Phase0Bundle.load(args.phase0_bundle_dir)
    if cfg.gate.production and args.raw_data_dir is None:
        raise SystemExit("--raw-data-dir is required for real 100-hanchan parity and exact opening tables")
    print(
        f"[Phase1] loaded Phase 0 bundle from {args.phase0_bundle_dir} "
        f"(best_step={phase0_bundle.best_step}, T*={phase0_bundle.optimal_temperature:.4f}, "
        f"gate_passed={phase0_bundle.gate_passed})",
        flush=True,
    )

    result = train_phase1(
        phase0_bundle=phase0_bundle,
        train_shards=train_shards,
        val_shards=val_shards,
        out_dir=bundle_out_dir,
        cfg=cfg,
        run_dup_eval=not args.skip_dup_eval,
        resume=bool(args.resume),
        verbose=True,
        raw_data_dir=args.raw_data_dir,
    )
    print(
        json.dumps(
            {
                "ready_bundle": str(result.ready_bundle_path),
                "gate_passed": bool(result.gate_report["gate_passed"]),
                "failed_checks": list(result.gate_report["failed_checks"]),
                "rollout_sps": result.metrics.get("rollout_sps"),
                "dup_pt_mean": result.metrics.get("dup_pt_mean"),
                "dup_se_dup": result.metrics.get("dup_se_dup"),
                "macro_phi_val_ce": result.metrics.get("macro_phi_val_ce"),
                "val_student_rank_ce": result.metrics.get("val_student_rank_ce"),
                "policy_max_drift": result.metrics.get("policy_max_drift"),
                "gae_adv_mean": result.metrics.get("gae_adv_mean"),
                "gae_adv_std": result.metrics.get("gae_adv_std"),
            },
            indent=2,
        ),
        flush=True,
    )
    if args.fail_on_gate and not result.gate_report["gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
