"""Unit tests for the notebook-facing ACH orchestration (no training executed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ach.notebook import Phase0RunConfig


def _cfg(tmp_path: Path, **overrides) -> Phase0RunConfig:
    base = dict(
        repo_dir=tmp_path / "repo",
        data_dir=tmp_path / "raw",
        shard_dir=tmp_path / "shards",
        out_dir=tmp_path / "out",
        v6_checkpoint_dir=None,
    )
    base.update(overrides)
    return Phase0RunConfig(**base)


def _write_split(
    root: Path,
    split: str,
    num_shards: int,
    *,
    declared_shards: int | None = None,
    completed: bool = True,
) -> None:
    split_dir = root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(num_shards):
        (split_dir / f"phase0_shard_{idx:05d}.npz").write_bytes(b"x")
    declared = num_shards if declared_shards is None else declared_shards
    summary = {
        "num_shards": declared,
        "shards_written": [f"phase0_shard_{i:05d}.npz" for i in range(declared)],
        "games_processed": 10,
        "rounds_clean": 20,
        "steps_written": 1000,
        "clean_round_rate": 1.0,
        "total_mb": 0.5,
    }
    (split_dir / "manifest.json").write_text(
        json.dumps({"completed": completed, "summary": summary}),
        encoding="utf-8",
    )


def test_phase0_notebook_config_builds_cli_commands(tmp_path: Path) -> None:
    cfg = Phase0RunConfig(
        repo_dir=tmp_path / "repo",
        data_dir=tmp_path / "raw",
        shard_dir=tmp_path / "shards",
        out_dir=tmp_path / "out",
        v6_checkpoint_dir=tmp_path / "v6",
        years=(2024, 2026),
        max_games=123,
        selection="balanced",
        round_batch_size=64,
        download=False,
        force_rebuild=True,
        resume=True,
        fail_on_gate=True,
        max_epochs=2.0,
        batch_size=1024,
        seed=7,
    )
    prepare = " ".join(cfg.prepare_argv())
    assert "--years 2024 2026" in prepare
    assert "--max-games 123" in prepare
    assert "--selection balanced" in prepare
    assert "--round-batch-size 64" in prepare
    assert "--no-download" in prepare
    assert "--force" in prepare

    train = " ".join(cfg.train_argv())
    assert str(tmp_path / "shards" / "train") in train
    assert str(tmp_path / "shards" / "val") in train
    assert str(tmp_path / "v6") in train
    assert "--resume" in train
    assert "--fail-on-gate" in train
    assert "--max-epochs 2.0" in train
    assert "--batch-size 1024" in train
    assert cfg.bundle_manifest_path == tmp_path / "out" / "phase0_bundle" / "manifest.json"


def test_skip_selfplay_gate_cannot_claim_strict_gate() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        Phase0RunConfig(skip_selfplay_gate=True, fail_on_gate=True)


def test_training_exception_stops_hf_uploader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process training surfaces the trainer's exception; the uploader must still stop."""
    pytest.importorskip("huggingface_hub")
    import ach.hf_sync as hf
    import ach.notebook as notebook

    instances = []

    class FakeUploader:
        def __init__(self, cfg, **kwargs):
            self.stopped = False
            instances.append(self)

        def start(self) -> bool:
            return True

        def stop(self, *args, **kwargs) -> bool:
            self.stopped = True
            return True

    monkeypatch.setattr(hf, "Phase0HFUploader", FakeUploader)
    monkeypatch.setattr(hf, "restore_phase0_from_hf", lambda cfg: None)

    def boom(*args, **kwargs):
        raise RuntimeError("trainer failed")

    monkeypatch.setattr(notebook, "_run_module", boom)
    cfg = Phase0RunConfig(
        repo_dir=tmp_path / "repo",
        data_dir=tmp_path / "raw",
        shard_dir=tmp_path / "shards",
        out_dir=tmp_path / "out",
        v6_checkpoint_dir=None,
        hf_repo="someone/phase0",
        resume=False,
    )
    with pytest.raises(RuntimeError, match="trainer failed"):
        notebook.train_phase0_pipeline(cfg)
    assert instances and instances[0].stopped


def test_relative_config_paths_resolve_against_repo_dir(tmp_path: Path) -> None:
    cfg = Phase0RunConfig(
        repo_dir=tmp_path / "repo",
        data_dir="raw",
        shard_dir="shards",
        out_dir="out",
        v6_checkpoint_dir="v6",
    )
    assert cfg.data_dir == tmp_path / "repo" / "raw"
    assert cfg.shard_dir == tmp_path / "repo" / "shards"
    assert cfg.out_dir == tmp_path / "repo" / "out"
    assert cfg.v6_checkpoint_dir == tmp_path / "repo" / "v6"


def test_complete_prebuilt_shards_skip_tenhou_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ach.notebook as notebook

    cfg = _cfg(tmp_path, download=False)
    _write_split(cfg.shard_dir, "train", 3)
    _write_split(cfg.shard_dir, "val", 1)
    monkeypatch.setattr(
        notebook,
        "_run_module",
        lambda *args, **kwargs: pytest.fail("complete shards must not trigger conversion"),
    )

    manifest = notebook.prepare_phase0_data(cfg)

    assert manifest["train"]["num_shards"] == 3
    assert manifest["val"]["num_shards"] == 1
    assert notebook.shards_complete(cfg)


def test_shards_complete_requires_matching_shard_count(tmp_path: Path) -> None:
    import ach.notebook as notebook

    cfg = _cfg(tmp_path)
    _write_split(cfg.shard_dir, "train", 2)
    _write_split(cfg.shard_dir, "val", 1, declared_shards=2)

    assert not notebook.shards_complete(cfg)
    assert not notebook._split_complete(cfg.shard_dir / "val")


def test_restore_phase0_shards_downloads_and_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ach.hf_sync as hf
    import ach.notebook as notebook

    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-shards")

    def fake_restore(cfg, *, force=False, **kwargs):
        _write_split(cfg.shard_dir, "train", 2)
        _write_split(cfg.shard_dir, "val", 1)
        return [cfg.shard_dir / "train" / "manifest.json"]

    monkeypatch.setattr(hf, "restore_phase0_shards_from_hf", fake_restore)

    manifest = notebook.restore_phase0_shards(cfg)

    assert manifest["train"]["num_shards"] == 2
    assert notebook.shards_complete(cfg)


def test_hf_restore_only_fails_instead_of_converting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ach.hf_sync as hf
    import ach.notebook as notebook

    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-shards", hf_restore_only=True, download=False)
    monkeypatch.setattr(hf, "download_phase0_shards", lambda cfg, **kwargs: [])
    monkeypatch.setattr(
        notebook,
        "_run_module",
        lambda *args, **kwargs: pytest.fail("restore-only mode must not run conversion"),
    )

    with pytest.raises(RuntimeError, match="hf_restore_only"):
        notebook.prepare_phase0_data(cfg)


def test_hf_restore_only_requires_shard_repo(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hf_restore_only"):
        _cfg(tmp_path, hf_restore_only=True)


def test_complete_shards_with_different_selection_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ach.notebook as notebook

    cfg = _cfg(tmp_path, max_games=60_000, download=False)
    _write_split(cfg.shard_dir, "train", 2)
    _write_split(cfg.shard_dir, "val", 1)
    (cfg.shard_dir / "manifest.json").write_text(
        json.dumps(
            {
                "years": [2024, 2025, 2026],
                "selection": {
                    "policy": "newest",
                    "max_games": 120_000,
                    "selected_refs": 120_000,
                    "train_refs": 114_000,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        notebook,
        "_run_module",
        lambda *args, **kwargs: pytest.fail("a mismatched complete set must not silently train"),
    )

    with pytest.raises(RuntimeError, match="different selection"):
        notebook.prepare_phase0_data(cfg)


def test_force_rebuild_does_not_reuse_complete_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ach.notebook as notebook

    cfg = _cfg(tmp_path, force_rebuild=True, download=False)
    _write_split(cfg.shard_dir, "train", 2)
    _write_split(cfg.shard_dir, "val", 1)
    calls: list[list[str]] = []

    def fake_run(module, argv, *, dry_run=False):
        calls.append([str(a) for a in argv])
        (cfg.shard_dir / "manifest.json").write_text(
            json.dumps({"train": {"num_shards": 2}, "val": {"num_shards": 1}}),
            encoding="utf-8",
        )

    monkeypatch.setattr(notebook, "_run_module", fake_run)

    manifest = notebook.prepare_phase0_data(cfg)

    assert calls and "--force" in calls[0]
    assert manifest["train"]["num_shards"] == 2


def test_dry_run_restore_only_prints_plan_instead_of_raising(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ach.notebook as notebook

    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-shards", hf_restore_only=True)
    monkeypatch.setattr(
        notebook,
        "_run_module",
        lambda *args, **kwargs: pytest.fail("restore-only dry run must not plan a conversion"),
    )

    assert notebook.prepare_phase0_data(cfg, dry_run=True) == {}
