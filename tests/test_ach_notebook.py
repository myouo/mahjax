"""Unit tests for the notebook-facing ACH orchestration (no training executed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ach.notebook import Phase0RunConfig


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
