"""Reproduce the source-backed MacroPhi v3 benchmark without training either Critic.

Run from the repository root:
    python -m benchmarks.phase1_macro_phi --raw-data-dir data/tenhou_houou --out-dir /tmp/macro-benchmark

This uses the raw 60k chronological selection directly. Production Phase 1 also
filters by the exact accepted game IDs in existing shards and verifies parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ach.phase1_config import MacroPhiConfig
from ach.phase1_data import build_macro_source_dataset, file_digest
from ach.phase1_macro_phi import train_macro_phi_from_shards
from ach.real_data import list_tenhou_members, select_tenhou_refs, split_tenhou_refs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--max-games", type=int, default=60_000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = MacroPhiConfig()
    refs = select_tenhou_refs(
        list_tenhou_members(args.years, args.raw_data_dir),
        max_games=args.max_games,
        data_dir=args.raw_data_dir,
    )
    train_refs, val_refs = split_tenhou_refs(refs)
    train, val = args.out_dir / "train.npz", args.out_dir / "val.npz"
    for dst, selected, cap in ((train, train_refs, cfg.max_train_samples), (val, val_refs, cfg.max_val_samples)):
        print(f"[MacroPhi benchmark] extracting {len(selected):,} source hanchans -> {dst}", flush=True)
        arrays = build_macro_source_dataset(selected, cap, cfg.seed)
        np.savez(dst, **arrays)
    model_path = args.out_dir / "macro_phi.pkl"
    _, metrics = train_macro_phi_from_shards([train], [val], cfg, out_path=model_path)
    result = {
        "selection": {
            "years": args.years,
            "max_games": args.max_games,
            "train_games": len(train_refs),
            "val_games": len(val_refs),
        },
        "metrics": metrics,
        "sha256": {p.name: file_digest(p) for p in (train, val, model_path)},
        "production_caveat": "Production uses accepted shard game IDs; this reference uses the raw selection.",
    }
    (args.out_dir / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
