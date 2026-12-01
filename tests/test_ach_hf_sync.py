"""Unit tests for ACH Hugging Face persistence (all HF calls are faked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ach.hf_sync import (
    Phase0HFUploader,
    download_phase0_bundle,
    download_phase0_shards,
    upload_phase0_bundle,
    upload_phase0_shards,
)
from ach.notebook import Phase0RunConfig


def _cfg(tmp_path: Path, **overrides) -> Phase0RunConfig:
    base = dict(
        repo_dir=tmp_path / "repo",
        data_dir=tmp_path / "raw",
        shard_dir=tmp_path / "shards",
        out_dir=tmp_path / "out",
        v6_checkpoint_dir=None,
        hf_repo="owner/ach-phase0",
    )
    base.update(overrides)
    return Phase0RunConfig(**base)


def _fake_hf_api(monkeypatch, *, repo_info_error: Exception | None = None) -> list:
    import huggingface_hub

    calls: list = []

    class FakeApi:
        def __init__(self, token=None):
            self.token = token
            calls.append(("init", {"token": token}))

        def create_repo(self, **kwargs):
            calls.append(("create_repo", kwargs))

        def upload_folder(self, **kwargs):
            calls.append(("upload_folder", kwargs))

        def upload_file(self, **kwargs):
            calls.append(("upload_file", kwargs))

        def repo_info(self, **kwargs):
            calls.append(("repo_info", kwargs))
            if repo_info_error is not None:
                raise repo_info_error
            return {}

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    return calls


def _by_name(calls: list, name: str) -> list:
    return [kwargs for called, kwargs in calls if called == name]


def _write_bundle(cfg: Phase0RunConfig) -> None:
    cfg.bundle_dir.mkdir(parents=True, exist_ok=True)
    (cfg.bundle_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (cfg.bundle_dir / "train_history.json").write_text("[]", encoding="utf-8")
    (cfg.bundle_dir / "train_checkpoint.pkl").write_bytes(b"checkpoint")
    (cfg.bundle_dir / "ema_params.msgpack").write_bytes(b"ema")


def _write_local_shards(root: Path, *, train: int = 2, val: int = 1) -> None:
    for split, count in (("train", train), ("val", val)):
        split_dir = root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            (split_dir / f"phase0_shard_{idx:05d}.npz").write_bytes(b"x")
        (split_dir / "manifest.json").write_text(
            json.dumps({"completed": True, "summary": {"num_shards": count}}),
            encoding="utf-8",
        )


def test_upload_bundle_includes_msgpack_and_is_private(tmp_path, monkeypatch):
    calls = _fake_hf_api(monkeypatch)
    cfg = _cfg(tmp_path)
    _write_bundle(cfg)

    summary = upload_phase0_bundle(cfg, token="hf_test")

    assert summary["repo_id"] == "owner/ach-phase0"
    assert summary["num_files"] == 4
    (create,) = _by_name(calls, "create_repo")
    assert create["repo_type"] == "model"
    assert create["private"] is True
    (upload,) = _by_name(calls, "upload_folder")
    assert upload["repo_type"] == "model"
    assert upload["folder_path"] == str(cfg.bundle_dir)
    assert "*.msgpack" in upload["allow_patterns"]
    assert "*.pkl" in upload["allow_patterns"]


def test_download_bundle_restores_only_when_checkpoint_missing(tmp_path, monkeypatch):
    import huggingface_hub

    _fake_hf_api(monkeypatch)
    snapshot_calls: list = []

    def fake_snapshot_download(**kwargs):
        snapshot_calls.append(kwargs)
        dst = Path(kwargs["local_dir"])
        (dst / "manifest.json").write_text("{}", encoding="utf-8")
        (dst / "train_checkpoint.pkl").write_bytes(b"checkpoint")
        return str(dst)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    cfg = _cfg(tmp_path)

    files = download_phase0_bundle(cfg, token="hf_test")

    assert cfg.checkpoint_path in files
    (snapshot,) = snapshot_calls
    assert snapshot["repo_type"] == "model"
    assert snapshot["allow_patterns"] == ["*.pkl", "*.json", "*.png", "*.md", "*.msgpack"]


def test_download_bundle_skips_when_local_checkpoint_exists(tmp_path, monkeypatch):
    import huggingface_hub

    cfg = _cfg(tmp_path)
    _write_bundle(cfg)
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **kwargs: pytest.fail("must not download over a local checkpoint"),
    )

    assert download_phase0_bundle(cfg, token="hf_test") == []


def test_download_bundle_treats_missing_repo_as_fresh_start(tmp_path, monkeypatch):
    class RepositoryNotFoundError(Exception):
        pass

    _fake_hf_api(monkeypatch, repo_info_error=RepositoryNotFoundError("missing"))
    cfg = _cfg(tmp_path)

    assert download_phase0_bundle(cfg, token="hf_test") == []


def test_upload_shards_uses_dataset_repo_and_split_paths(tmp_path, monkeypatch):
    calls = _fake_hf_api(monkeypatch)
    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-data")
    root = cfg.shard_dir
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir(parents=True)
    (root / "manifest.json").write_text("{}", encoding="utf-8")
    (root / "train" / "manifest.json").write_text("{}", encoding="utf-8")
    (root / "train" / "phase0_shard_00000.npz").write_bytes(b"train")
    (root / "val" / "phase0_shard_00000.npz").write_bytes(b"val")

    summary = upload_phase0_shards(cfg, token="hf_test")

    assert summary["num_shards"] == 2
    (create,) = _by_name(calls, "create_repo")
    assert create["repo_type"] == "dataset"
    uploads = _by_name(calls, "upload_folder")
    assert {call["path_in_repo"] for call in uploads} == {"train", "val"}
    assert all(call["repo_type"] == "dataset" for call in uploads)
    assert all("phase0_shard_00000.npz" in call["allow_patterns"] for call in uploads)


def test_uploader_sync_now_uploads_and_counts(tmp_path, monkeypatch):
    _fake_hf_api(monkeypatch)
    cfg = _cfg(tmp_path)
    _write_bundle(cfg)

    uploader = Phase0HFUploader(cfg, token="hf_test")
    summary = uploader.sync_now()

    assert summary["repo_id"] == "owner/ach-phase0"
    assert uploader.uploads == 1


def test_hf_repo_blank_disables_sync_and_interval_is_validated(tmp_path):
    assert _cfg(tmp_path, hf_repo="  ").hf_repo is None
    with pytest.raises(ValueError, match="hf_sync_interval_sec"):
        _cfg(tmp_path, hf_sync_interval_sec=5)


def test_download_shards_resumes_when_root_manifest_exists_but_splits_do_not(
    tmp_path, monkeypatch
):
    """A root manifest alone is not a completed download (HF may fetch it first)."""
    import huggingface_hub

    _fake_hf_api(monkeypatch)
    snapshot_calls: list = []

    def fake_snapshot_download(**kwargs):
        snapshot_calls.append(kwargs)
        _write_local_shards(Path(kwargs["local_dir"]))
        return str(kwargs["local_dir"])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-data")
    cfg.shard_dir.mkdir(parents=True)
    (cfg.shard_dir / "manifest.json").write_text("{}", encoding="utf-8")

    files = download_phase0_shards(cfg, token="hf_test")

    assert snapshot_calls
    assert any(path.name == "phase0_shard_00000.npz" for path in files)


def test_download_shards_skips_only_when_both_splits_are_complete(tmp_path, monkeypatch):
    import huggingface_hub

    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-data")
    _write_local_shards(cfg.shard_dir)
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **kwargs: pytest.fail("complete local shards must not be re-downloaded"),
    )

    assert download_phase0_shards(cfg, token="hf_test") == []
