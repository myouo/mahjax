"""Unit tests for ACH Hugging Face persistence (all HF calls are faked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ach.hf_sync import (
    Phase0HFUploader,
    ShardRepoError,
    download_phase0_bundle,
    download_phase0_shards,
    split_is_complete,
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


def _fake_hf_api(
    monkeypatch,
    *,
    repo_info_error: Exception | None = None,
    files: list[str] | None = None,
    manifest_root: Path | None = None,
) -> list:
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

        def list_repo_files(self, **kwargs):
            calls.append(("list_repo_files", kwargs))
            return list(files or [])

        def hf_hub_download(self, *, filename, **kwargs):
            from huggingface_hub.utils import EntryNotFoundError

            calls.append(("hf_hub_download", {"filename": filename, **kwargs}))
            if manifest_root is None or not (manifest_root / filename).is_file():
                raise EntryNotFoundError(f"missing {filename}")
            return str(manifest_root / filename)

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
        names = [f"phase0_shard_{idx:05d}.npz" for idx in range(count)]
        for name in names:
            (split_dir / name).write_bytes(b"x")
        (split_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "completed": True,
                    "summary": {"num_shards": count, "shards_written": names},
                }
            ),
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


def test_download_shards_resumes_when_root_manifest_exists_but_splits_do_not(tmp_path, monkeypatch):
    """A root manifest alone is not a completed download (HF may fetch it first)."""
    import huggingface_hub

    remote = tmp_path / "remote"
    for split, count in (("train", 2), ("val", 1)):
        (remote / split).mkdir(parents=True, exist_ok=True)
        names = [f"phase0_shard_{idx:05d}.npz" for idx in range(count)]
        (remote / split / "manifest.json").write_text(
            json.dumps(
                {
                    "completed": True,
                    "summary": {"num_shards": count, "shards_written": names},
                }
            ),
            encoding="utf-8",
        )
    _fake_hf_api(
        monkeypatch,
        files=[
            "train/manifest.json",
            "val/manifest.json",
            "train/phase0_shard_00000.npz",
            "train/phase0_shard_00001.npz",
            "val/phase0_shard_00000.npz",
        ],
        manifest_root=remote,
    )
    snapshot_calls: list = []

    def fake_snapshot_download(**kwargs):
        snapshot_calls.append(kwargs)
        _write_local_shards(Path(kwargs["local_dir"]))
        return str(kwargs["local_dir"])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-data")
    cfg.shard_dir.mkdir(parents=True)
    (cfg.shard_dir / "manifest.json").write_text("{}", encoding="utf-8")
    stale = cfg.shard_dir / "train" / "phase0_shard_00099.npz"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"stale")

    files = download_phase0_shards(cfg, token="hf_test")

    assert snapshot_calls
    assert any(path.name == "phase0_shard_00000.npz" for path in files)
    assert not stale.exists()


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


def test_download_shards_fails_fast_when_split_manifest_is_missing(tmp_path, monkeypatch):
    """Do not download ~18 GB before discovering the Kaggle final sync never ran."""
    import huggingface_hub

    remote = tmp_path / "remote"
    (remote / "val").mkdir(parents=True)
    (remote / "val" / "manifest.json").write_text(
        json.dumps({"completed": True, "summary": {"num_shards": 1}}), encoding="utf-8"
    )
    _fake_hf_api(
        monkeypatch,
        files=[
            "train/phase0_shard_00000.npz",
            "val/manifest.json",
            "val/phase0_shard_00000.npz",
        ],
        manifest_root=remote,
    )
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **kwargs: pytest.fail("must not download without a completed train manifest"),
    )
    cfg = _cfg(tmp_path, hf_shard_repo="owner/ach-data")

    with pytest.raises(ShardRepoError, match="train/manifest.json"):
        download_phase0_shards(cfg, token="hf_test")


def test_download_shards_rejects_inaccessible_repo_in_restore_only_mode(tmp_path, monkeypatch):
    class RepositoryNotFoundError(Exception):
        pass

    _fake_hf_api(monkeypatch, repo_info_error=RepositoryNotFoundError("missing"))
    cfg = _cfg(tmp_path, hf_shard_repo="owner/private-ach-data")

    with pytest.raises(ShardRepoError, match="not accessible"):
        download_phase0_shards(cfg, token="hf_test", allow_missing_repo=False)


def test_split_is_complete_checks_declared_shard_names(tmp_path):
    split = tmp_path / "val"
    split.mkdir()
    for name in ("phase0_shard_00000.npz", "phase0_shard_00001.npz", "phase0_shard_00002.npz"):
        (split / name).write_bytes(b"x")
    manifest = {
        "completed": True,
        "summary": {
            "num_shards": 2,
            "shards_written": ["phase0_shard_00000.npz", "phase0_shard_00002.npz"],
        },
    }
    (split / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Equal counts are not enough: a stale extra shard hides a missing declared shard.
    assert not split_is_complete(split)

    (split / "phase0_shard_00001.npz").unlink()
    assert split_is_complete(split)


@pytest.mark.parametrize("scenario", ["missing", "empty_fallback", "partial_failure", "success"])
def test_phase1_restore_requires_real_remote_artifacts(tmp_path, monkeypatch, capsys, scenario):
    from types import SimpleNamespace

    import huggingface_hub
    from huggingface_hub.utils import RepositoryNotFoundError

    import ach.phase1_notebook as phase1

    cfg = phase1.Phase1RunConfig(out_dir=tmp_path / "out", hf_repo="owner/phase1", fail_on_gate=False)
    cfg.bundle_dir.mkdir(parents=True)
    local = cfg.bundle_dir / "local.json"
    local.write_text("keep-local")
    calls = []
    monkeypatch.setattr(phase1, "resolve_hf_token", lambda **kwargs: "hf_fake")

    class Api:
        def __init__(self, **kwargs):
            pass

        def repo_info(self, **kwargs):
            calls.append("repo_info")
            if scenario == "missing":
                raise RepositoryNotFoundError("404")
            return SimpleNamespace(sha="resolved-commit")

    def download(**kwargs):
        calls.append("snapshot")
        assert kwargs["revision"] == "resolved-commit"
        stage = Path(kwargs["local_dir"])
        assert stage != cfg.bundle_dir
        assert not stage.exists()
        if scenario in ("success", "partial_failure"):
            stage.mkdir(parents=True)
            (stage / "macro_phi.pkl").write_bytes(b"remote-macro")
        if scenario == "partial_failure":
            raise OSError("connection dropped")
        return str(stage)  # Simulate snapshot_download's silent local fallback.

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    restored = phase1.restore_phase1_from_hf(cfg)
    text = capsys.readouterr().out
    assert restored == (scenario == "success")
    assert ("restored Phase 1 artifacts" in text) == (scenario == "success")
    assert local.read_text() == "keep-local"
    assert cfg.macro_phi_path.is_file() == (scenario == "success")
    assert not list(cfg.bundle_dir.parent.glob(".phase1-restore-*"))
    if scenario == "missing":
        assert calls == ["repo_info"]
        assert "not found or inaccessible" in text


def test_phase1_upload_pins_published_files_and_never_scans_live_temporaries(tmp_path, monkeypatch):
    import huggingface_hub

    import ach.phase1_notebook as phase1

    cfg = phase1.Phase1RunConfig(out_dir=tmp_path / "run", hf_repo="owner/run")
    bundle = cfg.bundle_dir
    (bundle / "source_inputs").mkdir(parents=True)
    (bundle / "source_inputs" / "macro_openings_train.tmp.npz").write_bytes(b"partial")
    (bundle / "phase1_checkpoint.pkl.tmp").write_bytes(b"partial")
    (bundle / ".cache").mkdir()
    (bundle / ".cache" / "metadata.json").write_text("secret-cache")
    checkpoint = bundle / "phase1_checkpoint.pkl"
    checkpoint.write_bytes(b"checkpoint-before")
    (bundle / "source_inputs" / "macro_openings_val.npz").write_bytes(b"published-val")
    calls = []
    monkeypatch.setattr(phase1, "_require_token", lambda *args: "hf_fake")

    class Api:
        def __init__(self, **kwargs):
            pass

        def create_repo(self, **kwargs):
            calls.append("create")

        def upload_folder(self, **kwargs):
            stage = Path(kwargs["folder_path"])
            assert stage != bundle
            expected = {"phase1_checkpoint.pkl", "source_inputs/macro_openings_val.npz"}
            assert set(kwargs["allow_patterns"]) == expected
            assert {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()} == expected
            # Publish a new checkpoint AFTER snapshot staging. The immutable
            # snapshot still contains the previous version throughout upload.
            temporary = checkpoint.with_suffix(".pkl.tmp")
            temporary.write_bytes(b"checkpoint-after")
            temporary.replace(checkpoint)
            assert (stage / "phase1_checkpoint.pkl").read_bytes() == b"checkpoint-before"
            assert checkpoint.read_bytes() == b"checkpoint-after"
            (bundle / "new.tmp.npz").write_bytes(b"incomplete")
            calls.append("upload")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    summary = phase1.upload_phase1_bundle(cfg)
    assert summary["num_files"] == 2 and calls == ["create", "upload"]
    assert not list(bundle.parent.glob(".phase1-upload-*"))
    uploader = phase1._Phase1HFUploader(cfg)
    signature = uploader._signature()
    assert {row[0] for row in signature} == {"phase1_checkpoint.pkl", "source_inputs/macro_openings_val.npz"}


def test_phase1_upload_signature_tolerates_publication_during_enumeration(tmp_path, monkeypatch):
    import ach.phase1_notebook as phase1

    cfg = phase1.Phase1RunConfig(out_dir=tmp_path / "run", hf_repo="owner/run")
    cfg.bundle_dir.mkdir(parents=True)
    vanished = cfg.bundle_dir / "vanished.npz"
    good = cfg.bundle_dir / "macro_phi.pkl"
    good.write_bytes(b"published")
    staging = cfg.bundle_dir / "macro.tmp.npz"
    monkeypatch.setattr(phase1, "_matching_files", lambda *args: [vanished, good, staging])
    signature = phase1._Phase1HFUploader(cfg)._signature()
    assert len(signature) == 1 and signature[0][0] == "macro_phi.pkl"


def test_colab_hf_token_cached_across_idle_timeout(monkeypatch):
    import sys
    import types

    import ach.hf_sync as hf_sync
    import mahjong_rl.data.hf_sync as base_hf

    monkeypatch.setattr(base_hf, "resolve_hf_token", lambda **kwargs: None)
    hf_sync._COLAB_SECRET_CACHE.clear()
    calls = {"n": 0}

    def fake_get(name):
        calls["n"] += 1
        if calls["n"] == 1:
            return "hf_colab_cached_secret"
        raise TimeoutError("Requesting secret HF_TOKEN timed out")

    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.SimpleNamespace(get=fake_get)
    fake_colab.userdata = fake_userdata
    fake_google.colab = fake_colab
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    try:
        assert hf_sync.resolve_hf_token(secret_name="HF_TOKEN") == "hf_colab_cached_secret"
        # Second call (e.g. from background upload thread after Colab UI idles) uses cache.
        assert hf_sync.resolve_hf_token(secret_name="HF_TOKEN") == "hf_colab_cached_secret"
        assert calls["n"] == 1
    finally:
        hf_sync._COLAB_SECRET_CACHE.clear()
