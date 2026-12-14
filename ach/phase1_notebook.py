"""Notebook-facing orchestration & HF sync for Sovereign-Next ACH Phase 1.

The Colab notebook (`notebooks/ach_phase1_colab.ipynb`) stays a thin, reviewable flow
calling helpers in this module. All HF restoration, in-kernel CLI dispatch (never a
subprocess, because `libtpu` is exclusive to the notebook kernel), 5-dimensional
pass-gate rendering, and warmup curve plotting live here so they are unit-testable.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ach.hf_sync import (
    _is_missing_repo,
    _matching_files,
    _repo_url,
    _require_token,
    has_hf_token,
    local_shards_complete,
    resolve_hf_token,
    restore_phase0_shards_from_hf,
)
from ach.notebook import (
    _format_bytes,
    _load_json,
    _module_args,
    _run_module,
    print_environment,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONTENT_ROOT = Path("/content")
PHASE1_BUNDLE_PATTERNS: tuple[str, ...] = ("*.pkl", "*.json", "*.npz", "*.msgpack", "*.png", "*.md")
_PHASE0_REQUIRED_FILES: tuple[str, ...] = ("ema_params.msgpack", "manifest.json")


def _published_phase1_files(root: Path) -> list[tuple[Path, os.stat_result]]:
    """Exclude atomic writer staging paths and tolerate concurrent publication.

    A source writer may replace a file between directory enumeration and stat.
    Files named *.tmp.npz, *.pkl.tmp and hidden HF metadata are never artifacts.
    """
    result = []
    for path in _matching_files(root, PHASE1_BUNDLE_PATTERNS):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts) or ".tmp" in path.name:
            continue
        try:
            result.append((path, path.stat()))
        except FileNotFoundError:
            continue
    return result


def _runtime_root() -> Path:
    return _CONTENT_ROOT if _CONTENT_ROOT.is_dir() else _REPO_ROOT


@dataclass(frozen=True)
class Phase1RunConfig:
    """All knobs the Phase 1 Colab TPU v5e-1 notebook needs."""

    repo_dir: Path = _REPO_ROOT
    phase0_bundle_dir: Path = field(
        default_factory=lambda: _runtime_root() / "checkpoints" / "ach_phase0_run3" / "phase0_bundle"
    )
    shard_dir: Path = field(default_factory=lambda: _runtime_root() / "data" / "ach_phase0_tenhou")
    raw_data_dir: Path = field(default_factory=lambda: _runtime_root() / "data" / "tenhou_houou")
    out_dir: Path = field(default_factory=lambda: _runtime_root() / "checkpoints" / "ach_phase1_run1")
    # Phase 1 training / eval knobs (defaults tuned for Colab TPU v5e-1 15.75 GB HBM)
    preset: str = "default"
    num_envs: int = 64
    rollout_steps: int = 256
    chunks_per_update: int = 4
    num_updates: int = 80
    dup_walls: int = 128
    dup_chunk_walls: int = 16
    skip_dup_eval: bool = False
    enforce_tpu_speed_gates: bool = True
    resume: bool = True
    fail_on_gate: bool = True
    reuse_inputs_from: Optional[Path] = None  # Copy verified MacroPhi/source caches into a new target-protocol run.
    seed: int = 42
    # Hugging Face Hub repos
    phase0_hf_repo: Optional[str] = "myouo/sovereign-mahjong-ach-phase0-run3"
    hf_shard_repo: Optional[str] = "myouo/tenhou-ach-phase0-shards"
    hf_repo: Optional[str] = "myouo/sovereign-mahjong-ach-phase1"
    hf_private: bool = True
    hf_token_secret: str = "HF_TOKEN"
    hf_sync_interval_sec: int = 300
    extra_train_args: Tuple[str, ...] = ()

    @classmethod
    def for_runtime(cls, **overrides: Any) -> "Phase1RunConfig":
        """Auto-detect accelerator: TPU v5e-1 gets full speed gates; CPU/GPU disables TPU-only speed gates."""
        defaults: Dict[str, Any] = {}
        try:
            import jax

            devices = jax.local_devices()
            if not devices or devices[0].platform != "tpu":
                defaults["enforce_tpu_speed_gates"] = False
        except Exception:
            defaults["enforce_tpu_speed_gates"] = False
        defaults.update(overrides)
        return cls(**defaults)

    def __post_init__(self) -> None:
        repo = Path(self.repo_dir)
        if not repo.is_absolute():
            repo = Path.cwd() / repo
        object.__setattr__(self, "repo_dir", repo)
        for name in ("phase0_bundle_dir", "shard_dir", "raw_data_dir", "out_dir"):
            path = Path(getattr(self, name))
            if not path.is_absolute():
                path = repo / path
            object.__setattr__(self, name, path)
        if self.reuse_inputs_from is not None:
            path = Path(self.reuse_inputs_from)
            object.__setattr__(self, "reuse_inputs_from", path if path.is_absolute() else repo / path)
        for name in ("phase0_hf_repo", "hf_shard_repo", "hf_repo"):
            val = getattr(self, name)
            object.__setattr__(self, name, (str(val).strip() or None) if val else None)
        if self.preset not in ("default", "tiny"):
            raise ValueError("preset must be 'default' or 'tiny'")
        if self.skip_dup_eval and self.fail_on_gate:
            raise ValueError("skip_dup_eval and fail_on_gate are mutually exclusive")
        if int(self.hf_sync_interval_sec) < 10:
            raise ValueError("hf_sync_interval_sec must be >= 10")

    @property
    def bundle_dir(self) -> Path:
        return self.out_dir / "phase1_bundle"

    @property
    def ready_bundle_path(self) -> Path:
        return self.bundle_dir / "phase1_ready.pkl"

    @property
    def manifest_path(self) -> Path:
        return self.bundle_dir / "phase1_manifest.json"

    @property
    def macro_phi_path(self) -> Path:
        return self.bundle_dir / "macro_phi.pkl"

    @property
    def checkpoint_path(self) -> Path:
        return self.bundle_dir / "phase1_checkpoint.pkl"

    @property
    def history_path(self) -> Path:
        return self.bundle_dir / "phase1_history.json"

    def train_argv(self) -> List[str]:
        argv = [
            sys.executable,
            "-m",
            "ach.run_phase1",
            "--phase0-bundle-dir",
            str(self.phase0_bundle_dir),
            "--train-dir",
            str(self.shard_dir / "train"),
            "--val-dir",
            str(self.shard_dir / "val"),
            "--raw-data-dir",
            str(self.raw_data_dir),
            "--out-dir",
            str(self.out_dir),
            "--preset",
            str(self.preset),
            "--num-envs",
            str(int(self.num_envs)),
            "--rollout-steps",
            str(int(self.rollout_steps)),
            "--chunks-per-update",
            str(int(self.chunks_per_update)),
            "--num-updates",
            str(int(self.num_updates)),
            "--dup-walls",
            str(int(self.dup_walls)),
            "--dup-chunk-walls",
            str(int(self.dup_chunk_walls)),
            "--seed",
            str(int(self.seed)),
        ]
        if self.skip_dup_eval:
            argv.append("--skip-dup-eval")
        if not self.enforce_tpu_speed_gates:
            argv.append("--no-tpu-speed-gates")
        if self.resume:
            argv.append("--resume")
        if self.fail_on_gate:
            argv.append("--fail-on-gate")
        argv.extend(str(x) for x in self.extra_train_args)
        if self.reuse_inputs_from is not None:
            argv.extend(["--reuse-inputs-from", str(self.reuse_inputs_from)])
        return argv


def phase0_bundle_ready(cfg: Phase1RunConfig) -> bool:
    return all((cfg.phase0_bundle_dir / name).is_file() for name in _PHASE0_REQUIRED_FILES)


def check_phase1_rebuild_run(cfg: Phase1RunConfig, *, require_tpu: bool = True) -> Dict[str, Any]:
    """Check a rebuild destination before restoring inputs or starting training.

    Fresh mode never reads previous Phase 1 artifacts. Resume must be selected
    explicitly and is still subject to the trainer's exact-protocol checks.
    This check is read-only: it never creates a remote repo or removes files.
    """
    from ach.phase1_config import Phase1Config

    if cfg.reuse_inputs_from is not None:
        raise ValueError("A Phase 1 rebuild requires reuse_inputs_from=None")
    if cfg.preset != "default" or not cfg.fail_on_gate or cfg.skip_dup_eval or not cfg.enforce_tpu_speed_gates:
        raise ValueError("The rebuild notebook requires the production preset and all acceptance gates")
    protocol = Phase1Config().warmup.target_protocol_version
    if protocol != 3:
        raise ValueError("Update the repository: the rebuild notebook requires target protocol v3")
    output = cfg.out_dir.resolve()
    for source in (cfg.phase0_bundle_dir, cfg.shard_dir, cfg.raw_data_dir):
        path = source.resolve()
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError(f"Rebuild output overlaps a source directory: {source}")
    local = [
        p
        for p in _matching_files(cfg.bundle_dir, PHASE1_BUNDLE_PATTERNS)
        if ".cache" not in p.relative_to(cfg.bundle_dir).parts
    ]
    if local and not cfg.resume:
        raise FileExistsError(
            f"Fresh rebuild destination already has {len(local)} artifacts: {cfg.bundle_dir}. "
            "Choose a new RUN_NAME, or set RESUME_THIS_RUN=True to continue this same run."
        )
    if require_tpu:
        import jax

        devices = jax.local_devices()
        if not devices or any(d.platform != "tpu" for d in devices):
            raise RuntimeError("Select a Colab TPU runtime before starting the full Phase 1 rebuild")
    remote_artifacts = 0
    if cfg.hf_repo:
        from huggingface_hub import HfApi

        tok = _require_token(None, cfg.hf_token_secret)
        api = HfApi(token=tok)
        try:
            api.repo_info(repo_id=cfg.hf_repo, repo_type="model")
            names = api.list_repo_files(repo_id=cfg.hf_repo, repo_type="model")
        except Exception as exc:
            if not _is_missing_repo(exc):
                raise
            names = []
            print(f"[rebuild] HF repo {cfg.hf_repo} is absent or inaccessible; no remote artifacts restored")
        # README/.gitattributes alone do not constitute a previous training run.
        remote_artifacts = sum(
            Path(name).suffix in {".pkl", ".json", ".npz", ".msgpack", ".safetensors"} for name in names
        )
        if remote_artifacts and not cfg.resume:
            raise FileExistsError(
                f"HF destination {cfg.hf_repo} already has {remote_artifacts} training artifacts. "
                "Choose a new HF_OUTPUT_REPO, or set RESUME_THIS_RUN=True for this same run."
            )
    result = {
        "mode": "resume_same_run" if cfg.resume else "fresh_rebuild",
        "target_protocol": protocol,
        "out_dir": str(cfg.out_dir),
        "hf_repo": cfg.hf_repo,
        "local_artifacts": len(local),
        "remote_artifacts": remote_artifacts,
    }
    print(f"[rebuild] mode={result['mode']} protocol=v{protocol} out_dir={cfg.out_dir} HF={cfg.hf_repo}")
    return result


def restore_phase0_bundle_for_phase1(cfg: Phase1RunConfig, *, force: bool = False) -> Path:
    """Restore frozen Phase 0 EMA weights (`ema_params.msgpack` + `manifest.json`) from HF."""
    if phase0_bundle_ready(cfg) and not force:
        print(f"[phase0] local frozen bundle exists: {cfg.phase0_bundle_dir}")
        return cfg.phase0_bundle_dir
    if not cfg.phase0_hf_repo:
        raise FileNotFoundError(
            f"Frozen Phase 0 bundle missing at {cfg.phase0_bundle_dir} and phase0_hf_repo is not set."
        )
    from huggingface_hub import snapshot_download

    tok = _require_token(None, cfg.hf_token_secret)
    cfg.phase0_bundle_dir.mkdir(parents=True, exist_ok=True)
    url = _repo_url(cfg.phase0_hf_repo, "model")
    print(f"[phase0] downloading frozen bundle from {url} -> {cfg.phase0_bundle_dir} ...", flush=True)
    snapshot_download(
        repo_id=cfg.phase0_hf_repo,
        repo_type="model",
        local_dir=str(cfg.phase0_bundle_dir),
        allow_patterns=list(_PHASE0_REQUIRED_FILES),
        token=tok,
    )
    if not phase0_bundle_ready(cfg):
        raise RuntimeError(
            f"Phase 0 bundle still missing required files {_PHASE0_REQUIRED_FILES} under {cfg.phase0_bundle_dir}"
        )
    manifest = _load_json(cfg.phase0_bundle_dir / "manifest.json") or {}
    print(
        f"[phase0] ready: best_step={manifest.get('best_step')} "
        f"val_nll={manifest.get('best_val_policy_nll')} "
        f"T*={manifest.get('optimal_temperature')} gate_passed={manifest.get('gate_passed')}",
        flush=True,
    )
    return cfg.phase0_bundle_dir


def upload_phase1_bundle(
    cfg: Phase1RunConfig,
    *,
    token: Optional[str] = None,
    repo_id: Optional[str] = None,
    private: Optional[bool] = None,
    commit_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Upload the Phase 1 bundle (`phase1_ready.pkl`, `macro_phi.pkl`, wall pool, manifest, ckpt) to HF."""
    from huggingface_hub import HfApi

    repo = repo_id or cfg.hf_repo
    if not repo:
        raise ValueError("hf_repo is empty; set Phase1RunConfig.hf_repo")
    bundle = Path(cfg.bundle_dir)
    files = _published_phase1_files(bundle)
    if not files:
        raise FileNotFoundError(f"no Phase 1 artifacts under {bundle}")

    tok = _require_token(token, cfg.hf_token_secret)
    api = HfApi(token=tok)
    api.create_repo(
        repo_id=repo,
        repo_type="model",
        private=cfg.hf_private if private is None else bool(private),
        exist_ok=True,
    )
    url = _repo_url(repo, "model")
    # Pin the immutable inode published by atomic rename. upload_folder must not
    # rescan the LIVE directory (which may acquire new temporary files), or read
    # a newer checkpoint halfway through an upload. Staging is on the same
    # filesystem; hardlinks avoid copying each 100MB checkpoint every 300s.
    with tempfile.TemporaryDirectory(prefix=".phase1-upload-", dir=bundle.parent) as temp_dir:
        stage = Path(temp_dir)
        published = []
        for src, _ in files:
            dst = stage / src.relative_to(bundle)
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                try:
                    os.link(src, dst)
                except OSError as exc:
                    if isinstance(exc, FileNotFoundError):
                        continue
                    shutil.copy2(src, dst)
                published.append(dst)
            except FileNotFoundError:
                continue
        if not published:
            raise FileNotFoundError(f"no published Phase 1 artifacts under {bundle}")
        total_mb = sum(p.stat().st_size for p in published) / (1024**2)
        print(f"[hf] uploading {len(published)} published Phase 1 files ({total_mb:.1f} MB) -> {url} ...", flush=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo,
            repo_type="model",
            allow_patterns=[p.relative_to(stage).as_posix() for p in published],
            commit_message=commit_message or f"Sync ACH Phase 1 bundle ({total_mb:.1f} MB)",
        )
    print(f"[hf] upload complete: {url}", flush=True)
    return {"repo_id": repo, "url": url, "num_files": len(published), "total_mb": round(total_mb, 2)}


def restore_phase1_from_hf(cfg: Phase1RunConfig, *, force: bool = False) -> bool:
    """Best-effort restore of existing Phase 1 artifacts (`macro_phi.pkl`, ckpt, wall pool) from HF."""
    if not cfg.hf_repo:
        return False
    if cfg.checkpoint_path.is_file() and cfg.macro_phi_path.is_file() and not force:
        print(f"[hf] local Phase 1 artifacts exist; keeping: {cfg.bundle_dir}")
        return False
    tok = resolve_hf_token(secret_name=cfg.hf_token_secret)
    if not tok:
        print(f"[hf] {cfg.hf_token_secret} not found; skipping Phase 1 HF restore")
        return False
    try:
        from huggingface_hub import HfApi, snapshot_download

        # snapshot_download may return an existing local_dir after a 404/offline
        # failure. Probe the remote revision first, then download into a NEW
        # directory, so local files cannot masquerade as a successful restore.
        info = HfApi(token=tok).repo_info(repo_id=cfg.hf_repo, repo_type="model")
        revision = info.sha
        if not revision:
            raise RuntimeError("Remote Phase 1 repository has no resolved commit")
        cfg.bundle_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".phase1-restore-", dir=cfg.bundle_dir.parent) as temp_dir:
            stage = Path(temp_dir) / "snapshot"
            snapshot_download(
                repo_id=cfg.hf_repo,
                repo_type="model",
                revision=revision,
                local_dir=str(stage),
                allow_patterns=list(PHASE1_BUNDLE_PATTERNS),
                token=tok,
            )
            files = [p for p, _ in _published_phase1_files(stage)]
            if not files:
                print(f"[hf] remote Phase 1 repo has no artifacts at {revision}; keeping local state")
                return False
            for src in files:
                dst = cfg.bundle_dir / src.relative_to(stage)
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dst)
        print(f"[hf] restored Phase 1 artifacts from {_repo_url(cfg.hf_repo, 'model')}")
        return True
    except Exception as exc:
        if _is_missing_repo(exc):
            print(f"[hf] repo {cfg.hf_repo} not found or inaccessible; keeping local state (first run is allowed)")
        else:
            print(f"[hf] Phase 1 restore skipped ({type(exc).__name__}: {exc})")
        return False


def sync_phase1_to_hf(cfg: Phase1RunConfig, *, commit_message: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Best-effort manual upload wrapper for the notebook."""
    if not cfg.hf_repo:
        print("[hf] hf_repo is not set; skipping sync")
        return None
    try:
        return upload_phase1_bundle(cfg, commit_message=commit_message)
    except Exception as exc:
        print(f"[hf] sync skipped/failed ({type(exc).__name__}: {exc})")
        return None


def restore_phase1_inputs(cfg: Phase1RunConfig, *, force_shards: bool = False) -> Dict[str, Any]:
    """Restore the frozen bundle, exact-resume cache, shards and matching raw logs."""
    restore_phase0_bundle_for_phase1(cfg)
    if cfg.resume:
        restore_phase1_from_hf(cfg)

    shards_ready = local_shards_complete(cfg.shard_dir)
    if shards_ready and not force_shards:
        print(f"[shards] local train/val shards are complete at {cfg.shard_dir}; skipping HF restore")
    elif cfg.hf_shard_repo:
        restore_phase0_shards_from_hf(
            cfg,
            force=force_shards,
            allow_missing_repo=False,
            raise_on_error=True,
        )
        shards_ready = local_shards_complete(cfg.shard_dir)
        if not shards_ready:
            raise RuntimeError(
                f"train/val shards under {cfg.shard_dir} are incomplete after restoring {cfg.hf_shard_repo}"
            )
    else:
        raise RuntimeError(f"MacroPhiNet requires Phase 0 train/val shards at {cfg.shard_dir} or hf_shard_repo.")

    if cfg.preset != "tiny":
        from ach.real_data import download_tenhou_years

        manifest = _load_json(cfg.shard_dir / "manifest.json") or {}
        years = manifest.get("years")
        if not years:
            raise RuntimeError("Shard manifest must declare source years for exact Phase 1 replay")
        download_tenhou_years(years, cfg.raw_data_dir)

    return {
        "phase0_bundle_ready": phase0_bundle_ready(cfg),
        "macro_phi_cached": cfg.macro_phi_path.is_file(),
        "shards_ready": local_shards_complete(cfg.shard_dir),
    }


class _Phase1HFUploader:
    """Periodic background uploader for Phase 1 artifacts during Colab training."""

    def __init__(self, cfg: Phase1RunConfig) -> None:
        self.cfg = cfg
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._last_sig: Optional[tuple] = None
        self._token: Optional[str] = None

    def _signature(self) -> tuple:
        return tuple(
            (p.relative_to(self.cfg.bundle_dir).as_posix(), st.st_size, st.st_mtime_ns)
            for p, st in _published_phase1_files(self.cfg.bundle_dir)
        )

    def sync_now(self, *, commit_message: Optional[str] = None) -> None:
        with self._lock:
            sig = self._signature()
            if not sig or sig == self._last_sig:
                return
            upload_phase1_bundle(self.cfg, token=self._token, commit_message=commit_message)
            self._last_sig = sig

    def _loop(self) -> None:
        while not self._stop.wait(timeout=float(self.cfg.hf_sync_interval_sec)):
            try:
                self.sync_now(commit_message="Periodic ACH Phase 1 checkpoint sync")
            except Exception as exc:
                print(f"[hf] periodic upload skipped ({type(exc).__name__}: {exc})", flush=True)

    def start(self) -> bool:
        if not self.cfg.hf_repo:
            return False
        tok = resolve_hf_token(secret_name=self.cfg.hf_token_secret)
        if not tok:
            return False
        self._token = tok
        self._thread = threading.Thread(target=self._loop, daemon=True, name="phase1-hf-sync")
        self._thread.start()
        return True

    def stop(self, timeout: float = 120.0) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            return not self._thread.is_alive()
        return True


def load_phase1_manifest(cfg: Phase1RunConfig) -> Optional[Dict[str, Any]]:
    return _load_json(cfg.manifest_path)


def show_phase1_report(cfg: Phase1RunConfig) -> Dict[str, Any]:
    """Render `phase1_manifest.json` as a compact five-dimensional D1--D5 pass/fail table."""
    manifest = load_phase1_manifest(cfg)
    if manifest is None:
        raise FileNotFoundError(f"missing Phase 1 manifest: {cfg.manifest_path}")
    gate_report = manifest.get("gate_report") or {}
    checks = gate_report.get("checks") or {}
    metrics = manifest.get("metrics") or {}

    print("=" * 82)
    print(
        f"ACH Phase 1 | gate_passed={manifest.get('gate_passed')} "
        f"updates={manifest.get('num_updates_completed')} "
        f"num_envs={manifest.get('actual_num_envs')} "
        f"T*={float(manifest.get('phase0_optimal_temperature', 1.0)):.4f}"
    )
    print("=" * 82)

    dim_titles = [
        ("D1", "Infrastructure, Parity & Zero-Recompile Throughput"),
        ("D2", "128x4 Fixed-Wall Duplicate Self-Check (Phase0-BC vs 3x Phase0-BC)"),
        ("D3", "Frozen Offline 12-dim Macro Potential p_Phi(M)"),
        ("D4", "Dual Critic Online Warmup & Zero-Bit Policy Freeze"),
        ("D5", "Empty-Run Sparse-Reward GAE Probe (gamma=1.0)"),
    ]
    for dim, title in dim_titles:
        print(f"[{dim}] {title}")
        dim_items = [(k, v) for k, v in checks.items() if v.get("dimension") == dim]
        if not dim_items:
            print("  (no checks recorded)")
        for name, item in dim_items:
            tag = "PASS" if item.get("passed") else "FAIL"
            val = item.get("value")
            val_str = f"{float(val):>10.4f}" if val is not None else "   missing"
            print(f"  [{tag}] {name:<28} {val_str}   target: {item.get('target', '')}")

    # Extra informative diagnostics
    if "dup_variance_reduction_ratio" in metrics:
        print("-" * 82)
        print(
            f"  [Info] DupEval: pt={metrics.get('dup_pt_mean', float('nan')):+.2f} "
            f"95% CI [{metrics.get('dup_pt_ci_low', float('nan')):+.2f}, {metrics.get('dup_pt_ci_high', float('nan')):+.2f}] "
            f"| SE_dup={metrics.get('dup_se_dup', float('nan')):.2f} vs SE_indep={metrics.get('dup_se_indep', float('nan')):.2f} "
            f"({metrics.get('dup_variance_reduction_ratio', float('nan')):.2f}x reduction)"
        )
    if "val_teacher_rank_ce" in metrics:
        print(
            f"  [Info] Critics: tea_ce={metrics.get('val_teacher_rank_ce', float('nan')):.4f} "
            f"(R2={metrics.get('val_teacher_rank_r2', float('nan')):.4f}) | "
            f"stu_ce={metrics.get('val_student_rank_ce', float('nan')):.4f} "
            f"(R2={metrics.get('val_student_rank_r2', float('nan')):.4f}) | "
            f"critic_max_delta={metrics.get('critic_max_delta', float('nan')):.4f}"
        )

    failed = gate_report.get("failed_checks") or manifest.get("failed_checks") or []
    print("-" * 82)
    if failed:
        print(f"FAILED checks ({len(failed)}): " + ", ".join(str(x) for x in failed))
    elif manifest.get("gate_passed"):
        print("All D1--D5 checks passed. Ready to freeze `phase1_ready.pkl` for Phase 2.")
    else:
        print(f"Phase 1 is not ready (stage={manifest.get('stage', 'validation')}); no ready bundle was exported.")
    print("=" * 82)
    return manifest


def train_phase1_pipeline(
    cfg: Phase1RunConfig,
    *,
    dry_run: bool = False,
    hf_sync: bool = True,
) -> Dict[str, Any]:
    """Run (or resume) Phase 1 strictly IN-KERNEL, sync to HF, and display the D1--D5 report."""
    print(f"[phase1] phase0_bundle_dir={cfg.phase0_bundle_dir}")
    print(f"[phase1] shard_dir={cfg.shard_dir}")
    print(f"[phase1] out_dir={cfg.out_dir}")
    print(
        f"[phase1] num_envs={cfg.num_envs} T={cfg.rollout_steps} chunks={cfg.chunks_per_update} "
        f"updates={cfg.num_updates} dup_walls={cfg.dup_walls} resume={cfg.resume}"
    )

    uploader = None
    if not dry_run and hf_sync and cfg.hf_repo:
        if cfg.resume:
            restore_phase1_from_hf(cfg)
        uploader = _Phase1HFUploader(cfg)
        if uploader.start():
            print(f"[hf] Phase 1 sync every {cfg.hf_sync_interval_sec}s -> {_repo_url(cfg.hf_repo, 'model')}")
        else:
            uploader = None

    failed: Optional[Exception] = None
    try:
        _run_module("ach.run_phase1", _module_args(cfg.train_argv()), dry_run=dry_run)
    except Exception as exc:
        failed = exc
    except BaseException:
        if uploader is not None:
            uploader.stop()
        raise

    if uploader is not None:
        if uploader.stop():
            try:
                uploader.sync_now(
                    commit_message="Final ACH Phase 1 sync" if failed is None else "ACH Phase 1 interrupted sync"
                )
            except Exception as exc:
                print(f"[hf] final upload skipped/failed ({type(exc).__name__}: {exc})")

    if failed is not None:
        if cfg.manifest_path.is_file():
            try:
                show_phase1_report(cfg)
            except Exception as report_exc:
                print(f"[phase1] could not render manifest report ({type(report_exc).__name__}: {report_exc})")
        raise failed
    if dry_run:
        return {}
    manifest = show_phase1_report(cfg)
    if cfg.fail_on_gate and not manifest.get("gate_passed"):
        raise RuntimeError("Phase 1 gate did not pass; see the D1--D5 report above")
    return manifest


def load_phase1_history(cfg: Phase1RunConfig) -> List[Dict[str, float]]:
    if not cfg.history_path.is_file():
        return []
    return list(json.loads(cfg.history_path.read_text(encoding="utf-8")))


def plot_phase1_history(cfg: Phase1RunConfig) -> None:
    """Plot Dual Critic warmup loss, CE breakdown, grad norm, and effective throughput."""
    history = load_phase1_history(cfg)
    if not history:
        print(f"[history] no Phase 1 history at {cfg.history_path}")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for plot_phase1_history") from exc

    updates = [row["update"] for row in history]

    def series(key: str) -> List[float]:
        return [float(row.get(key, float("nan"))) for row in history]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    axes[0, 0].plot(updates, series("total_loss"), label="total L_P1")
    axes[0, 0].set_title("Phase 1 Total Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(updates, series("teacher_ce"), label="Teacher CE(p_tea, p_targ)")
    axes[0, 1].plot(updates, series("student_target_ce"), label="Student CE(p_stu, p_targ)")
    axes[0, 1].plot(updates, series("student_distill_ce"), label="Distill CE(p_stu, sg(p_tea))")
    axes[0, 1].set_title("Dual Critic Cross-Entropy & Distillation")
    axes[0, 1].legend()

    axes[1, 0].plot(updates, series("grad_norm"), label="global grad norm")
    axes[1, 0].set_title("Critic Gradient Norm (clip=0.5)")
    axes[1, 0].legend()

    axes[1, 1].plot(updates, series("effective_sps"), label="effective SPS")
    axes[1, 1].set_title("End-to-End Update Throughput (SPS)")
    axes[1, 1].legend()

    for ax in axes.ravel():
        ax.set_xlabel("Phase 1 update")
        ax.grid(alpha=0.25)
    plt.show()


def phase1_checkpoint_status(cfg: Phase1RunConfig) -> Dict[str, Any]:
    """Print read-only summary of all Phase 1 inputs, checkpoints, and deliverable artifacts."""
    manifest = load_phase1_manifest(cfg)
    history = load_phase1_history(cfg)
    status = {
        "phase0_bundle_ready": phase0_bundle_ready(cfg),
        "shards_ready": local_shards_complete(cfg.shard_dir),
        "macro_phi_ready": cfg.macro_phi_path.is_file(),
        "macro_phi_size": _format_bytes(cfg.macro_phi_path),
        "ready_bundle_exists": cfg.ready_bundle_path.is_file(),
        "ready_bundle_size": _format_bytes(cfg.ready_bundle_path),
        "checkpoint_size": _format_bytes(cfg.checkpoint_path),
        "history_updates": len(history),
        "gate_passed": None if manifest is None else manifest.get("gate_passed"),
        "hf_repo": cfg.hf_repo,
    }
    print(f"[phase0] ready={status['phase0_bundle_ready']} dir={cfg.phase0_bundle_dir}")
    print(f"[shards] ready={status['shards_ready']} dir={cfg.shard_dir}")
    print(f"[macro_phi] ready={status['macro_phi_ready']} size={status['macro_phi_size']}")
    print(
        f"[phase1_ready] exists={status['ready_bundle_exists']} size={status['ready_bundle_size']} "
        f"gate_passed={status['gate_passed']}"
    )
    print(f"[resume] checkpoint_size={status['checkpoint_size']} updates={status['history_updates']}")
    if cfg.hf_repo:
        tok_ok = has_hf_token(secret_name=cfg.hf_token_secret)
        status["hf_token_available"] = tok_ok
        print(f"[hf] repo={cfg.hf_repo} token={'found' if tok_ok else 'missing'}")
    return status


__all__ = [
    "Phase1RunConfig",
    "print_environment",
    "phase0_bundle_ready",
    "restore_phase0_bundle_for_phase1",
    "restore_phase1_inputs",
    "restore_phase1_from_hf",
    "upload_phase1_bundle",
    "sync_phase1_to_hf",
    "train_phase1_pipeline",
    "load_phase1_manifest",
    "show_phase1_report",
    "load_phase1_history",
    "plot_phase1_history",
    "phase1_checkpoint_status",
]
