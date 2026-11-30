"""CLI Entrypoint for Sovereign-Next Phase 0 (Shard Build -> Train -> 4D Pass Gate -> Parity -> Export)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ach.config import Phase0Config
from ach.data import (
    build_phase0_shards_from_mjai,
    build_phase0_shards_from_rollout,
    split_game_ids_chronological,
)
from ach.parity import run_mjai_shard_parity_check
from ach.trainer import train_phase0
from mahjong_rl.jax_runtime import enable_persistent_compilation_cache


def _collect_shards(shard_dir: Path) -> List[Path]:
    npz = sorted(shard_dir.glob("*.npz"))
    mm = sorted(p for p in shard_dir.glob("*.memmap") if p.is_dir())
    return npz + mm


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Sovereign-Next (ACH) Phase 0 Training & Pass-Gate Runner")
    parser.add_argument("--train-dir", type=Path, default=None, help="Directory with pre-built train shards")
    parser.add_argument("--val-dir", type=Path, default=None, help="Directory with pre-built val shards")
    parser.add_argument("--mjai-dir", type=Path, default=None, help="Optional directory of .jsonl MJAI replays")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for frozen Phase0Bundle")
    parser.add_argument("--shard-format", choices=("npz", "memmap"), default="npz")
    parser.add_argument("--preset", choices=("default", "tiny"), default="default")
    parser.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=float, default=None)
    parser.add_argument("--smoke-rollout-games", type=int, default=0, help="Generate synthetic rollout shards if >0")
    parser.add_argument(
        "--skip-selfplay-gate",
        action="store_true",
        help="Skip Dimension 4 self-play; the bundle will be marked gate_passed=False",
    )
    parser.add_argument(
        "--v6-checkpoint-dir",
        type=Path,
        default=None,
        help="Frozen v6 checkpoint dir for the doc-required Duplicate 1v3 D4 comparison",
    )
    parser.add_argument("--parity-games", type=int, default=100, help="Real replays for Offline-Online Parity check")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <out-dir>/train_checkpoint.pkl if present (exact next batch; Colab-safe)",
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Exit nonzero unless the four-dimensional Phase 0 pass gate is fully green",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    enable_persistent_compilation_cache()

    cfg = Phase0Config.tiny() if args.preset == "tiny" else Phase0Config()
    v6_dir = args.v6_checkpoint_dir
    if v6_dir is None:
        candidate = Path("checkpoints/sovereign_v6")
        if candidate.is_dir():
            v6_dir = candidate
    if v6_dir is not None:
        cfg = replace(cfg, gate=replace(cfg.gate, v6_checkpoint_dir=str(v6_dir)))
    if args.compute_dtype is not None:
        cfg = replace(cfg, model=replace(cfg.model, compute_dtype=args.compute_dtype))
    if args.batch_size is not None:
        cfg = replace(cfg, train=replace(cfg.train, batch_size=args.batch_size))
    if args.max_epochs is not None:
        cfg = replace(cfg, train=replace(cfg.train, max_epochs=args.max_epochs))
    cfg = replace(cfg, train=replace(cfg.train, seed=args.seed))

    if args.mjai_dir is not None and args.parity_games > 0:
        files = sorted(args.mjai_dir.glob("*.jsonl"))
        rng = np.random.default_rng(args.seed)
        if len(files) > args.parity_games:
            pick = rng.choice(len(files), size=args.parity_games, replace=False)
            sample = [files[int(i)] for i in pick]
        else:
            sample = files
        parity = run_mjai_shard_parity_check(
            sample,
            args.out_dir / "parity",
            num_games=args.parity_games,
        )
        print(f"[Parity] {parity}", flush=True)
        if not parity.passed:
            raise RuntimeError("Offline-Online Parity Check FAILED!")
    else:
        print("[Parity] skipped: real-replay parity requires --mjai-dir", flush=True)

    if args.train_dir is not None and args.val_dir is not None:
        train_shards = _collect_shards(args.train_dir)
        val_shards = _collect_shards(args.val_dir)
    elif args.mjai_dir is not None:
        all_files = sorted(args.mjai_dir.glob("*.jsonl"))
        train_files, val_files = split_game_ids_chronological(all_files, train_ratio=0.95)
        train_shards = build_phase0_shards_from_mjai(
            train_files,
            args.out_dir / "shards_train",
            shard_format=args.shard_format,
            game_id_start=0,
        )
        val_shards = build_phase0_shards_from_mjai(
            val_files,
            args.out_dir / "shards_val",
            shard_format=args.shard_format,
            game_id_start=len(train_files),
        )
    elif args.smoke_rollout_games > 0:
        n_train_g = max(1, int(round(args.smoke_rollout_games * 0.8)))
        n_val_g = max(1, args.smoke_rollout_games - n_train_g)
        train_shards = build_phase0_shards_from_rollout(
            args.out_dir / "shards_train",
            num_games=n_train_g,
            shard_format=args.shard_format,
            seed=args.seed,
            game_id_offset=0,
        )
        val_shards = build_phase0_shards_from_rollout(
            args.out_dir / "shards_val",
            num_games=n_val_g,
            shard_format=args.shard_format,
            seed=args.seed + 10_000,
            game_id_offset=100_000,
        )
    else:
        raise SystemExit("Provide --train-dir/--val-dir, --mjai-dir, or --smoke-rollout-games > 0")

    result = train_phase0(
        cfg=cfg,
        train_shards=train_shards,
        val_shards=val_shards,
        out_dir=args.out_dir / "phase0_bundle",
        run_selfplay_gate=not args.skip_selfplay_gate,
        verbose=True,
        resume=bool(args.resume),
    )
    print(
        json.dumps(
            {
                "best_step": result.bundle.best_step,
                "best_val_policy_nll": result.bundle.best_val_policy_nll,
                "optimal_temperature": result.bundle.optimal_temperature,
                "gate_passed": result.bundle.gate_passed,
                "stopped_early": result.stopped_early,
            },
            indent=2,
        ),
        flush=True,
    )
    if args.fail_on_gate and not result.bundle.gate_passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
