"""Fresh Phase 1 rebuild configuration and destination checks; never run training."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ach.phase1_notebook import Phase1RunConfig, check_phase1_rebuild_run


def _config(tmp_path: Path, **overrides) -> Phase1RunConfig:
    values = dict(
        repo_dir=tmp_path / "repo",
        phase0_bundle_dir=tmp_path / "phase0",
        shard_dir=tmp_path / "shards",
        raw_data_dir=tmp_path / "raw",
        out_dir=tmp_path / "rebuild",
        resume=False,
        hf_repo=None,
    )
    values.update(overrides)
    return Phase1RunConfig(**values)


def test_fresh_rebuild_preserves_existing_artifacts_and_requires_explicit_resume(tmp_path):
    cfg = _config(tmp_path)
    report = check_phase1_rebuild_run(cfg, require_tpu=False)
    assert report["mode"] == "fresh_rebuild" and report["target_protocol"] == 3
    assert not cfg.out_dir.exists()
    cfg.bundle_dir.mkdir(parents=True)
    previous = cfg.bundle_dir / "phase1_checkpoint.pkl"
    previous.write_bytes(b"previous-checkpoint")
    with pytest.raises(FileExistsError, match="RESUME_THIS_RUN=True"):
        check_phase1_rebuild_run(cfg, require_tpu=False)
    assert previous.read_bytes() == b"previous-checkpoint"
    report = check_phase1_rebuild_run(replace(cfg, resume=True), require_tpu=False)
    assert report["mode"] == "resume_same_run" and report["local_artifacts"] == 1


@pytest.mark.parametrize(
    "override",
    [
        {"reuse_inputs_from": "old-run"},
        {"fail_on_gate": False},
        {"enforce_tpu_speed_gates": False},
        {"preset": "tiny"},
    ],
)
def test_fresh_rebuild_requires_no_old_caches_and_all_gates(tmp_path, override):
    with pytest.raises(ValueError):
        check_phase1_rebuild_run(_config(tmp_path, **override), require_tpu=False)


def test_rebuild_output_must_not_overlap_source_inputs(tmp_path):
    cfg = _config(tmp_path, out_dir=tmp_path / "phase0")
    with pytest.raises(ValueError, match="overlaps a source"):
        check_phase1_rebuild_run(cfg, require_tpu=False)


def test_rebuild_requires_tpu(tmp_path, monkeypatch):
    import jax

    monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="cpu")])
    with pytest.raises(RuntimeError, match="TPU runtime"):
        check_phase1_rebuild_run(_config(tmp_path))


@pytest.mark.parametrize("remote_files", [[], ["README.md"], ["phase1_checkpoint.pkl"]])
def test_rebuild_detects_existing_remote_training_without_writes(tmp_path, monkeypatch, remote_files):
    import huggingface_hub

    import ach.phase1_notebook as notebook

    calls = []

    class ReadOnlyApi:
        def __init__(self, **kwargs):
            pass

        def repo_info(self, **kwargs):
            calls.append("repo_info")

        def list_repo_files(self, **kwargs):
            calls.append("list_repo_files")
            return remote_files

    monkeypatch.setattr(huggingface_hub, "HfApi", ReadOnlyApi)
    monkeypatch.setattr(notebook, "_require_token", lambda *args: "hf_fake")
    cfg = _config(tmp_path, hf_repo="owner/new-phase1")
    if "phase1_checkpoint.pkl" in remote_files:
        with pytest.raises(FileExistsError, match="already has"):
            check_phase1_rebuild_run(cfg, require_tpu=False)
    else:
        assert check_phase1_rebuild_run(cfg, require_tpu=False)["remote_artifacts"] == 0
    assert calls == ["repo_info", "list_repo_files"]
    assert not cfg.out_dir.exists()


def test_rebuild_missing_remote_is_allowed_without_restore(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.utils import RepositoryNotFoundError

    import ach.phase1_notebook as notebook

    class MissingApi:
        def __init__(self, **kwargs):
            pass

        def repo_info(self, **kwargs):
            raise RepositoryNotFoundError("404")

    monkeypatch.setattr(huggingface_hub, "HfApi", MissingApi)
    monkeypatch.setattr(notebook, "_require_token", lambda *args: "hf_fake")
    cfg = _config(tmp_path, hf_repo="owner/new-phase1")
    assert check_phase1_rebuild_run(cfg, require_tpu=False)["remote_artifacts"] == 0


def test_rebuild_notebook_starts_fresh_with_full_production_configuration(tmp_path, monkeypatch):
    import ach.phase1_notebook as notebook

    path = Path(__file__).resolve().parents[1] / "notebooks" / "ach_phase1_rebuild_colab.ipynb"
    document = json.loads(path.read_text())
    assert document["nbformat"] == 4
    assert document["metadata"]["accelerator"] == "TPU"
    code_cells = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    for source in code_cells:
        compile(source, str(path), "exec")
    assert all(
        cell.get("execution_count") is None and not cell.get("outputs")
        for cell in document["cells"]
        if cell["cell_type"] == "code"
    )
    config_cell = next(source for source in code_cells if "RESUME_THIS_RUN = False" in source)
    monkeypatch.setattr(notebook, "print_environment", lambda: None)
    scope = {"Path": Path, "repo": tmp_path / "repo"}
    exec(config_cell, scope)
    cfg = scope["cfg"]
    assert cfg.resume is False and cfg.reuse_inputs_from is None
    assert cfg.fail_on_gate and cfg.enforce_tpu_speed_gates and not cfg.skip_dup_eval
    assert cfg.preset == "default" and cfg.num_envs == 64
    assert cfg.hf_repo.endswith("phase1-rebuild-v3")
    assert cfg.out_dir.name == "ach_phase1_rebuild_v3"
    argv = cfg.train_argv()
    assert "--resume" not in argv and "--reuse-inputs-from" not in argv
    assert "--fail-on-gate" in argv
    all_source = "\n".join(code_cells)
    assert "train_phase1_pipeline(cfg)" in all_source
    assert "check_phase1_rebuild_run(cfg)" in all_source
    assert "restore_phase1_inputs(cfg)" in all_source
    assert "load_phase1_ready_bundle(cfg.ready_bundle_path)" in all_source
    assert "shutil.rmtree" not in all_source and "subprocess.Popen" not in all_source
    assert '"-m", "ach.run_phase1"' not in all_source
