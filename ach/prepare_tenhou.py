"""CLI: 2024--2026 Tenhou Houou MJAI tars -> compressed ACH Phase 0 shards.

Example (Colab TPU, default 60k hanchan ~= 640k non-trivial rounds):

    python -m ach.prepare_tenhou \
        --years 2024 2025 2026 \
        --data-dir /content/data/tenhou_houou \
        --out-dir /content/data/ach_phase0_tenhou \
        --max-games 60000 \
        --download

Then:

    python -m ach.run_phase0 \
        --train-dir /content/data/ach_phase0_tenhou/train \
        --val-dir /content/data/ach_phase0_tenhou/val \
        --out-dir /content/checkpoints/ach_phase0 \
        --v6-checkpoint-dir /content/checkpoints/sovereign_v6
"""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from ach.real_data import (
    DEFAULT_MAX_EVENTS_PER_ROUND,
    DEFAULT_MAX_GAMES,
    DEFAULT_MAX_STEPS_PER_ROUND,
    DEFAULT_YEARS,
    build_phase0_shards_from_tenhou,
    download_tenhou_years,
)
from mahjong_rl.jax_runtime import enable_persistent_compilation_cache


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare ACH Phase 0 shards from real Tenhou Houou logs")
    parser.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS))
    parser.add_argument("--data-dir", type=str, default="data/tenhou_houou")
    parser.add_argument("--out-dir", type=str, default="data/ach_phase0_tenhou")
    parser.add_argument(
        "--max-games",
        type=int,
        default=DEFAULT_MAX_GAMES,
        help="Hanchan cap; newest games first by default, 0 = every game in the selected years",
    )
    parser.add_argument(
        "--selection",
        choices=("newest", "balanced"),
        default="newest",
        help="newest = most recent N games (default); balanced = evenly spread across years",
    )
    parser.add_argument("--train-ratio", type=float, default=0.95)
    parser.add_argument("--round-batch-size", type=int, default=256)
    parser.add_argument("--max-steps-per-round", type=int, default=DEFAULT_MAX_STEPS_PER_ROUND)
    parser.add_argument("--max-events-per-round", type=int, default=DEFAULT_MAX_EVENTS_PER_ROUND)
    parser.add_argument("--shard-size", type=int, default=50_000)
    parser.add_argument("--shard-format", choices=("npz", "memmap"), default="npz")
    parser.add_argument("--compress-level", type=int, default=1)
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--no-pmap", action="store_true")
    parser.add_argument("--min-clean-rate", type=float, default=0.995)
    parser.add_argument("--download", dest="download", action="store_true", default=True)
    parser.add_argument("--no-download", dest="download", action="store_false")
    parser.add_argument("--force", action="store_true", help="Discard existing shards and reconvert")
    args = parser.parse_args(argv)

    enable_persistent_compilation_cache()
    years = [int(y) for y in args.years]
    if args.download:
        download_tenhou_years(years, args.data_dir)
    result = build_phase0_shards_from_tenhou(
        years,
        args.data_dir,
        args.out_dir,
        max_games=int(args.max_games),
        train_ratio=float(args.train_ratio),
        selection=args.selection,
        round_batch_size=int(args.round_batch_size),
        max_steps_per_round=int(args.max_steps_per_round),
        max_events_per_round=int(args.max_events_per_round),
        shard_size=int(args.shard_size),
        shard_format=args.shard_format,
        compress=not args.no_compress,
        compresslevel=int(args.compress_level),
        use_pmap=False if args.no_pmap else None,
        resume=not args.force,
        min_clean_rate=float(args.min_clean_rate),
        verbose=True,
    )
    print(
        json.dumps(
            {
                "train": {k: v for k, v in result.train.items() if k != "shards_written"},
                "val": {k: v for k, v in result.val.items() if k != "shards_written"},
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
