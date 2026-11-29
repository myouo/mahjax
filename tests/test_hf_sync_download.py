from pathlib import Path

from mahjong_rl.data.hf_sync import download_checkpoints_from_hf

PHASE0_PATTERNS = [
    "bc_phase0c.pkl",
    "belief_phase0a.pkl",
    "grp_phase0b.pkl",
    "phase0_report.json",
]
DEFAULT_PATTERNS = ["*.pkl", "*.json", "*.png", "*.md"]


def _patch_snapshot_download(monkeypatch, dst: Path) -> dict:
    import huggingface_hub

    calls: dict = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        # Simulate the files a downloaded repo leaves on disk.
        for name in ("bc_phase0c.pkl", "rl_resume_state.pkl"):
            (dst / name).write_bytes(b"x")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    return calls


def test_download_checkpoints_default_patterns(tmp_path, monkeypatch):
    calls = _patch_snapshot_download(monkeypatch, tmp_path)
    files = download_checkpoints_from_hf("owner/repo", tmp_path, token="hf_test")
    assert calls["allow_patterns"] == DEFAULT_PATTERNS
    assert sorted(p.name for p in files) == ["bc_phase0c.pkl", "rl_resume_state.pkl"]


def test_download_checkpoints_phase0_only_for_fresh_rl(tmp_path, monkeypatch):
    calls = _patch_snapshot_download(monkeypatch, tmp_path)
    download_checkpoints_from_hf(
        "owner/repo",
        tmp_path,
        token="hf_test",
        allow_patterns=PHASE0_PATTERNS,
    )
    # A fresh RL run must not pull the old run's rl_resume_state.pkl.
    assert calls["allow_patterns"] == PHASE0_PATTERNS
    assert "rl_resume_state.pkl" not in calls["allow_patterns"]
