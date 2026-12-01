"""Notebook-facing orchestration for ACH Phase 0.

The notebook should stay a thin, reviewable sequence of calls. Command
construction, in-process CLI dispatch, manifest parsing, gate rendering, and
history plotting all live here so they can be tested and changed without
editing notebook JSON.
"""

from __future__ import annotations

import importlib
import json
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ach.hf_sync import local_shards_complete, split_is_complete

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONTENT_ROOT = Path("/content")


def _runtime_root() -> Path:
    return _CONTENT_ROOT if _CONTENT_ROOT.is_dir() else _REPO_ROOT


def _default_v6_checkpoint() -> Optional[Path]:
    for parent in (_CONTENT_ROOT / "checkpoints", _REPO_ROOT / "checkpoints"):
        candidate = parent / "sovereign_v6"
        if candidate.is_dir():
            return candidate
    return None


class CommandFailed(RuntimeError):
    """Raised when an external Phase 0 command exits nonzero."""

    def __init__(self, command: Sequence[str], returncode: int) -> None:
        self.command = tuple(str(c) for c in command)
        self.returncode = int(returncode)
        super().__init__(f"command failed with exit code {self.returncode}: {shlex.join(self.command)}")


@dataclass(frozen=True)
class Phase0RunConfig:
    """All knobs a notebook needs; training fields map to CLI flags, HF fields drive sync."""

    repo_dir: Path = _REPO_ROOT
    data_dir: Path = field(default_factory=lambda: _runtime_root() / "data" / "tenhou_houou")
    shard_dir: Path = field(default_factory=lambda: _runtime_root() / "data" / "ach_phase0_tenhou")
    out_dir: Path = field(default_factory=lambda: _runtime_root() / "checkpoints" / "ach_phase0")
    v6_checkpoint_dir: Optional[Path] = field(default_factory=_default_v6_checkpoint)
    years: Tuple[int, ...] = (2024, 2025, 2026)
    max_games: int = 60_000
    selection: str = "newest"
    train_ratio: float = 0.95
    round_batch_size: int = 512
    shard_size: int = 50_000
    download: bool = True
    force_rebuild: bool = False
    resume: bool = True
    fail_on_gate: bool = True
    skip_selfplay_gate: bool = False
    compute_dtype: Optional[str] = None
    max_epochs: Optional[float] = None
    batch_size: Optional[int] = None
    seed: int = 42
    hf_repo: Optional[str] = None
    hf_private: bool = True
    hf_token_secret: str = "HF_TOKEN"
    hf_sync_interval_sec: int = 600
    hf_shard_repo: Optional[str] = None
    hf_restore_only: bool = False
    extra_prepare_args: Tuple[str, ...] = ()
    extra_train_args: Tuple[str, ...] = ()

    @classmethod
    def for_runtime(cls, **overrides: Any) -> "Phase0RunConfig":
        """Pick a safe shard-conversion batch for the attached accelerator."""
        defaults: Dict[str, Any] = {}
        try:
            import jax

            devices = jax.local_devices()
            if devices and devices[0].platform == "tpu":
                # docs/ach_tenhou_data.md: 64 rounds per TPU chip.
                defaults["round_batch_size"] = max(64, 64 * len(devices))
        except Exception:
            pass
        defaults.update(overrides)
        return cls(**defaults)

    def __post_init__(self) -> None:
        repo = Path(self.repo_dir)
        if not repo.is_absolute():
            repo = Path.cwd() / repo
        object.__setattr__(self, "repo_dir", repo)
        for name in ("data_dir", "shard_dir", "out_dir"):
            path = Path(getattr(self, name))
            if not path.is_absolute():
                # The pipeline used to run with cwd=repo_dir; keep relative paths
                # anchored there now that it runs inside the notebook kernel.
                path = repo / path
            object.__setattr__(self, name, path)
        if self.v6_checkpoint_dir is not None:
            path = Path(self.v6_checkpoint_dir)
            if not path.is_absolute():
                path = repo / path
            object.__setattr__(self, "v6_checkpoint_dir", path)
        for name in ("hf_repo", "hf_shard_repo"):
            value = getattr(self, name)
            object.__setattr__(self, name, (str(value).strip() or None) if value else None)
        object.__setattr__(self, "years", tuple(int(y) for y in self.years))
        if self.selection not in ("newest", "balanced"):
            raise ValueError("selection must be 'newest' or 'balanced'")
        if self.max_games < 0:
            raise ValueError("max_games must be >= 0 (0 means all selected years)")
        if not 0.0 < float(self.train_ratio) < 1.0:
            raise ValueError("train_ratio must be in (0, 1)")
        if self.skip_selfplay_gate and self.fail_on_gate:
            raise ValueError("skip_selfplay_gate and fail_on_gate are mutually exclusive")
        if self.hf_restore_only and not self.hf_shard_repo:
            raise ValueError("hf_restore_only=True requires hf_shard_repo")
        if self.hf_restore_only and self.force_rebuild:
            raise ValueError("force_rebuild and hf_restore_only are mutually exclusive")
        if int(self.hf_sync_interval_sec) < 10:
            raise ValueError("hf_sync_interval_sec must be >= 10")

    @property
    def bundle_dir(self) -> Path:
        return self.out_dir / "phase0_bundle"

    @property
    def bundle_manifest_path(self) -> Path:
        return self.bundle_dir / "manifest.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.bundle_dir / "train_checkpoint.pkl"

    @property
    def history_path(self) -> Path:
        return self.bundle_dir / "train_history.json"

    def prepare_argv(self) -> List[str]:
        argv = [
            sys.executable,
            "-m",
            "ach.prepare_tenhou",
            "--years",
            *[str(y) for y in self.years],
            "--data-dir",
            str(self.data_dir),
            "--out-dir",
            str(self.shard_dir),
            "--max-games",
            str(int(self.max_games)),
            "--selection",
            self.selection,
            "--train-ratio",
            str(float(self.train_ratio)),
            "--round-batch-size",
            str(int(self.round_batch_size)),
            "--shard-size",
            str(int(self.shard_size)),
        ]
        argv.append("--download" if self.download else "--no-download")
        if self.force_rebuild:
            argv.append("--force")
        argv.extend(str(x) for x in self.extra_prepare_args)
        return argv

    def train_argv(self) -> List[str]:
        argv = [
            sys.executable,
            "-m",
            "ach.run_phase0",
            "--train-dir",
            str(self.shard_dir / "train"),
            "--val-dir",
            str(self.shard_dir / "val"),
            "--out-dir",
            str(self.out_dir),
            "--seed",
            str(int(self.seed)),
        ]
        if self.v6_checkpoint_dir is not None:
            argv.extend(["--v6-checkpoint-dir", str(self.v6_checkpoint_dir)])
        if self.resume:
            argv.append("--resume")
        if self.fail_on_gate:
            argv.append("--fail-on-gate")
        if self.skip_selfplay_gate:
            argv.append("--skip-selfplay-gate")
        if self.compute_dtype is not None:
            argv.extend(["--compute-dtype", str(self.compute_dtype)])
        if self.max_epochs is not None:
            argv.extend(["--max-epochs", str(float(self.max_epochs))])
        if self.batch_size is not None:
            argv.extend(["--batch-size", str(int(self.batch_size))])
        argv.extend(str(x) for x in self.extra_train_args)
        return argv


def print_environment() -> Dict[str, Any]:
    """Print and return the accelerator/runtime snapshot used by the notebook."""
    import jax

    from mahjong_rl.jax_runtime import enable_persistent_compilation_cache

    cache_dir = enable_persistent_compilation_cache()
    devices = jax.devices()
    snapshot = {
        "jax": jax.__version__,
        "python": sys.version.split()[0],
        "platform": devices[0].platform if devices else "none",
        "device_count": len(devices),
        "device_kinds": [str(getattr(d, "device_kind", d.platform)) for d in devices],
        "xla_cache_dir": cache_dir,
        "cwd": str(Path.cwd()),
    }
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    if snapshot["platform"] != "tpu":
        print("[warn] JAX is not on TPU. Full 60k x bs=2048 training is intended for a TPU runtime.")
    return snapshot


def _module_args(argv: Sequence[str]) -> List[str]:
    """Strip the ``python -m <module>`` prefix from a config-built CLI argv."""
    return [str(x) for x in argv[3:]]


def _run_module(module: str, argv: Sequence[str], *, dry_run: bool = False) -> None:
    """Run an ACH CLI entrypoint in this process.

    The notebook kernel owns the accelerator (the V7 notebooks train in-kernel
    too), and libtpu is exclusive: a subprocess cannot initialize it while the
    kernel holds it. Running in-process keeps resume/checkpointing unchanged.
    """
    command = [sys.executable, "-m", module, *[str(a) for a in argv]]
    print(f"$ {shlex.join(command)}", flush=True)
    if dry_run:
        return
    entry = importlib.import_module(module)
    try:
        entry.main([str(a) for a in argv])
    except SystemExit as exc:
        # ``sys.exit()``/SystemExit(None) means success; a string code means 1.
        code = 0 if exc.code is None else (exc.code if isinstance(exc.code, int) else 1)
        if code:
            raise CommandFailed(command, code) from exc


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _format_bytes(path: Path) -> str:
    if not path.exists():
        return "missing"
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _print_shard_summary(manifest: Dict[str, Any]) -> None:
    selection = manifest.get("selection", {})
    print(
        "[data] selected={selected_refs} train={train_refs} val={val_refs} "
        "policy={policy}".format(
            selected_refs=selection.get("selected_refs", "?"),
            train_refs=selection.get("train_refs", "?"),
            val_refs=selection.get("val_refs", "?"),
            policy=selection.get("policy", manifest.get("selection", {}).get("game_id_split", "?")),
        )
    )
    for split in ("train", "val"):
        summary = manifest.get(split, {})
        print(
            f"[{split}] games={summary.get('games_processed', '?')} "
            f"rounds={summary.get('rounds_clean', '?')} "
            f"steps={summary.get('steps_written', '?')} "
            f"clean_rate={summary.get('clean_round_rate', float('nan')):.4f} "
            f"shards={summary.get('num_shards', '?')} "
            f"size={summary.get('total_mb', 0.0):.1f} MB"
        )


def _split_complete(split_dir: Path) -> bool:
    """True when a completed split manifest lists exactly the shards on disk."""
    return split_is_complete(split_dir)


def shards_complete(cfg: Phase0RunConfig) -> bool:
    """True when train/ and val/ both have a complete, manifest-consistent shard set."""
    return local_shards_complete(cfg.shard_dir)


def shard_summary(cfg: Phase0RunConfig) -> Dict[str, Any]:
    """Prefer the root conversion manifest; otherwise synthesize from split manifests."""
    root = _load_json(cfg.shard_dir / "manifest.json")
    if isinstance(root, dict) and isinstance(root.get("train"), dict) and isinstance(root.get("val"), dict):
        return root
    manifest: Dict[str, Any] = {"selection": {"policy": "restored"}, "train": {}, "val": {}}
    for split in ("train", "val"):
        split_manifest = _load_json(cfg.shard_dir / split / "manifest.json") or {}
        manifest[split] = split_manifest.get("summary", {})
    return manifest


def _selection_mismatch(cfg: Phase0RunConfig, root_manifest: Optional[Dict[str, Any]]) -> Optional[str]:
    """Describe why an existing complete shard set was built for another config."""
    if not isinstance(root_manifest, dict):
        return None
    selection = root_manifest.get("selection")
    if not isinstance(selection, dict):
        return None
    policy = selection.get("policy")
    if policy not in (None, "restored", cfg.selection):
        return f"selection policy {policy!r} != {cfg.selection!r}"
    if "max_games" in selection and int(selection["max_games"]) != int(cfg.max_games):
        return f"max_games {selection['max_games']} != {cfg.max_games}"
    if "selected_refs" in selection and "train_refs" in selection:
        selected = int(selection["selected_refs"])
        expected_train = max(1, min(selected - 1, int(round(selected * float(cfg.train_ratio)))))
        if int(selection["train_refs"]) != expected_train:
            return (
                f"train_refs {selection['train_refs']} != {expected_train} for "
                f"selected_refs={selected}, train_ratio={cfg.train_ratio}"
            )
    years = root_manifest.get("years")
    if isinstance(years, list) and tuple(int(y) for y in years) != cfg.years:
        return f"years {tuple(years)} != {cfg.years}"
    return None


def restore_phase0_shards(
    cfg: Phase0RunConfig,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    """Restore prebuilt train/val shards from HF and verify both splits are complete.

    This is the training-side entry point: it never downloads Tenhou tars or
    re-runs the converter. Use ``prepare_phase0_data`` only when the shards do
    not exist yet.
    """
    if not cfg.hf_shard_repo:
        raise ValueError("hf_shard_repo is required to restore prebuilt shards")
    if shards_complete(cfg) and not force:
        print("[prepare] local train/val shards are complete; skipping HF restore")
    else:
        from ach.hf_sync import restore_phase0_shards_from_hf

        restore_phase0_shards_from_hf(
            cfg,
            force=force,
            allow_missing_repo=False,
            raise_on_error=True,
        )
    if not shards_complete(cfg):
        raise RuntimeError(
            f"train/val shards under {cfg.shard_dir} are incomplete after restoring "
            f"{cfg.hf_shard_repo}; every phase0_shard_*.npz declared by the split "
            "manifests must be present."
        )
    mismatch = _selection_mismatch(cfg, _load_json(cfg.shard_dir / "manifest.json"))
    if mismatch:
        raise RuntimeError(
            f"restored shards under {cfg.shard_dir} were built for a different "
            f"selection ({mismatch}); point hf_shard_repo at the matching dataset "
            "or set force_rebuild=True and convert locally."
        )
    manifest = shard_summary(cfg)
    _print_shard_summary(manifest)
    return manifest


def prepare_phase0_data(
    cfg: Phase0RunConfig,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Download/convert Tenhou archives, then print the shard manifest summary.

    When ``hf_shard_repo`` is set, shards are restored from HF first. If both
    splits are already complete, conversion is skipped entirely (no tar
    download); ``hf_restore_only`` turns an incomplete restore into an error
    instead of falling back to a full conversion.
    """
    print(f"[prepare] data_dir={cfg.data_dir}")
    print(f"[prepare] shard_dir={cfg.shard_dir}")
    if dry_run:
        if cfg.hf_shard_repo:
            print(f"[prepare] dry_run: would restore {cfg.hf_shard_repo} into {cfg.shard_dir}")
        if not cfg.hf_restore_only:
            _run_module("ach.prepare_tenhou", _module_args(cfg.prepare_argv()), dry_run=True)
        return {}
    if cfg.hf_shard_repo:
        from ach.hf_sync import download_phase0_shards, restore_phase0_shards_from_hf

        if cfg.hf_restore_only:
            # Restore-only must surface missing manifests/permissions instead of
            # falling back to an ~8 GB tar download and ~19 GB reconversion.
            download_phase0_shards(cfg, allow_missing_repo=False)
        else:
            restore_phase0_shards_from_hf(cfg)
    if shards_complete(cfg):
        if cfg.force_rebuild:
            print("[prepare] force_rebuild=True; ignoring existing complete shards")
        else:
            mismatch = _selection_mismatch(cfg, _load_json(cfg.shard_dir / "manifest.json"))
            if mismatch:
                raise RuntimeError(
                    f"existing shards under {cfg.shard_dir} were built for a different "
                    f"selection ({mismatch}); rerun with force_rebuild=True to reconvert."
                )
            print("[prepare] train/val shards are complete; skipping Tenhou conversion")
            manifest = shard_summary(cfg)
            _print_shard_summary(manifest)
            return manifest
    if cfg.hf_restore_only:
        raise RuntimeError(
            f"hf_restore_only=True but train/val shards are incomplete under {cfg.shard_dir}; "
            f"restore from {cfg.hf_shard_repo} failed or the repo layout is wrong."
        )
    _run_module("ach.prepare_tenhou", _module_args(cfg.prepare_argv()), dry_run=False)
    manifest = _load_json(cfg.shard_dir / "manifest.json")
    if manifest is None:
        raise FileNotFoundError(f"missing shard manifest: {cfg.shard_dir / 'manifest.json'}")
    _print_shard_summary(manifest)
    if cfg.hf_shard_repo:
        from ach.hf_sync import sync_phase0_shards_to_hf

        sync_phase0_shards_to_hf(cfg)
    return manifest


def load_phase0_manifest(cfg: Phase0RunConfig) -> Optional[Dict[str, Any]]:
    return _load_json(cfg.bundle_manifest_path)


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _print_metric(name: str, value: Any, op: str, target: Any) -> None:
    if value is None or target is None:
        print(f"  [FAIL] {name:<28} missing          {op} {target}")
        return
    try:
        numeric = float(value)
        bound = float(target)
    except (TypeError, ValueError):
        print(f"  [FAIL] {name:<28} {value!s:<16} {op} {target}")
        return
    if op == ">=":
        ok = numeric >= bound
    elif op == "<=":
        ok = numeric <= bound
    else:
        raise ValueError(f"unsupported op {op}")
    print(f"  [{_status(ok)}] {name:<28} {numeric:>10.4f}  {op} {target}")


def _print_range(name: str, value: Any, bounds: Sequence[float] | None) -> None:
    if not bounds or len(bounds) < 2 or bounds[0] is None or bounds[1] is None:
        print(f"  [FAIL] {name:<28} missing          in unknown range")
        return
    lo, hi = float(bounds[0]), float(bounds[1])
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        print(f"  [FAIL] {name:<28} missing          in [{lo}, {hi}]")
        return
    ok = lo <= numeric <= hi
    print(f"  [{_status(ok)}] {name:<28} {numeric:>10.4f}  in [{lo}, {hi}]")


def _gate_dict(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return manifest.get("config", {}).get("gate", {})


def show_phase0_report(cfg: Phase0RunConfig) -> Dict[str, Any]:
    """Render the bundle manifest as a compact D1--D4 pass/fail report."""
    manifest = load_phase0_manifest(cfg)
    if manifest is None:
        raise FileNotFoundError(f"missing bundle manifest: {cfg.bundle_manifest_path}")
    report = manifest.get("gate_report") or {}
    metrics = report.get("metrics", {})
    gate = _gate_dict(manifest)

    nll = manifest.get("best_val_policy_nll")
    temperature = manifest.get("optimal_temperature")
    nll_text = f"{float(nll):.5f}" if nll is not None else "missing"
    temperature_text = f"{float(temperature):.4f}" if temperature is not None else "missing"
    print("=" * 78)
    print(
        f"ACH Phase 0 | gate_passed={manifest.get('gate_passed')} "
        f"best_step={manifest.get('best_step')} "
        f"val_nll={nll_text} T*={temperature_text}"
    )
    print("=" * 78)

    print("[D1] Policy accuracy & calibration")
    _print_metric("discard_top1", metrics.get("val_discard_top1"), ">=", gate.get("min_discard_top1"))
    _print_metric("call_f1", metrics.get("val_call_f1"), ">=", gate.get("min_call_f1"))
    _print_metric("riichi_acc", metrics.get("val_riichi_acc"), ">=", gate.get("min_riichi_acc"))
    _print_metric("call_rate_bias", metrics.get("val_call_rate_bias"), "<=", gate.get("max_call_rate_bias"))
    _print_metric("riichi_rate_bias", metrics.get("val_riichi_rate_bias"), "<=", gate.get("max_riichi_rate_bias"))
    _print_range(
        "optimal_temp",
        metrics.get("val_optimal_temp"),
        (gate.get("temp_cal_min"), gate.get("temp_cal_max")),
    )

    print("[D2] Belief physical reasoning")
    _print_metric(
        "belief_ce_reduction",
        metrics.get("val_belief_ce_reduction"),
        ">=",
        gate.get("min_belief_ce_reduction"),
    )
    _print_metric("tenpai_auc_all", metrics.get("val_tenpai_auc_all"), ">=", gate.get("min_tenpai_auc_all"))
    _print_metric("tenpai_auc_high", metrics.get("val_tenpai_auc_high"), ">=", gate.get("min_tenpai_auc_high"))

    print("[D3] Dual-critic rank valuation")
    _print_metric("student_rank_ce", metrics.get("val_student_rank_ce"), "<=", gate.get("max_student_rank_ce"))
    _print_metric("south4_rank_ce", metrics.get("val_student_south4_ce"), "<=", gate.get("max_south4_rank_ce"))
    _print_range(
        "east1_rank_ce",
        metrics.get("val_student_east1_ce"),
        gate.get("student_east1_ce_range", (float("-inf"), float("inf"))),
    )
    _print_range(
        "teacher_advantage",
        metrics.get("val_teacher_advantage"),
        (gate.get("min_teacher_advantage"), gate.get("max_teacher_advantage")),
    )

    print("[D4] Closed-loop self-play")
    _print_range("win_rate", metrics.get("sp_win_rate"), gate.get("win_rate_range", (0.0, 1.0)))
    _print_range("deal_in_rate", metrics.get("sp_deal_in_rate"), gate.get("deal_in_rate_range", (0.0, 1.0)))
    _print_range("riichi_rate", metrics.get("sp_riichi_rate"), gate.get("riichi_rate_range", (0.0, 1.0)))
    _print_range("meld_rate", metrics.get("sp_meld_rate"), gate.get("meld_rate_range", (0.0, 1.0)))
    _print_metric(
        "v6_pt_advantage_ci_low",
        metrics.get("sp_v6_pt_advantage_ci95_low"),
        ">=",
        gate.get("min_v6_paired_pt_advantage", 0.0),
    )

    checks = report.get("checks", {})
    failed = []
    for dimension, values in checks.items():
        for name, ok in values.items():
            if not ok:
                failed.append(f"{dimension}.{name}")
    print("-" * 78)
    if failed:
        print(f"FAILED checks ({len(failed)}): " + ", ".join(failed))
    else:
        print("All D1--D4 checks passed.")
    print("=" * 78)
    return manifest


def train_phase0_pipeline(
    cfg: Phase0RunConfig,
    *,
    dry_run: bool = False,
    hf_sync: bool = True,
) -> Dict[str, Any]:
    """Run (or resume) the Phase 0 CLI, then render the frozen bundle report.

    When ``hf_repo`` is set, a missing local bundle is restored first and the
    bundle is uploaded periodically while training runs plus once at the end.
    """
    if cfg.v6_checkpoint_dir is None:
        print("[warn] no v6 checkpoint found; D4 v6 comparison will fail unless you provide one.")
    print(f"[train] shard_dir={cfg.shard_dir}")
    print(f"[train] out_dir={cfg.out_dir}")
    print(f"[train] resume={cfg.resume} fail_on_gate={cfg.fail_on_gate}")

    uploader = None
    if not dry_run and hf_sync and cfg.hf_repo:
        from ach.hf_sync import Phase0HFUploader, restore_phase0_from_hf

        if cfg.resume:
            restore_phase0_from_hf(cfg)
        uploader = Phase0HFUploader(cfg)
        if uploader.start():
            print(f"[hf] checkpoint sync every {cfg.hf_sync_interval_sec}s -> " f"https://huggingface.co/{cfg.hf_repo}")
        else:
            uploader = None

    failed: Optional[CommandFailed] = None
    try:
        _run_module("ach.run_phase0", _module_args(cfg.train_argv()), dry_run=dry_run)
    except CommandFailed as exc:
        failed = exc
    except BaseException:
        # In-process execution surfaces the trainer's own exception instead of a
        # nonzero child exit. Stop the background uploader before propagating it,
        # exactly as the subprocess path did via CommandFailed.
        if uploader is not None:
            uploader.stop()
        raise

    if uploader is not None:
        stopped = uploader.stop()
        if stopped:
            try:
                uploader.sync_now(
                    commit_message="Final ACH Phase 0 sync" if failed is None else "ACH Phase 0 interrupted sync"
                )
            except Exception as exc:  # local artifacts remain the source of truth
                print(f"[hf] final upload skipped/failed ({type(exc).__name__}: {exc})")
        else:
            print("[hf] background upload still running; skipping duplicate final sync")

    if failed is not None:
        # The CLI writes the bundle before exiting on --fail-on-gate; still show it.
        if cfg.bundle_manifest_path.is_file():
            show_phase0_report(cfg)
        raise failed
    if dry_run:
        return {}
    manifest = show_phase0_report(cfg)
    if cfg.fail_on_gate and not manifest.get("gate_passed"):
        raise RuntimeError("Phase 0 gate did not pass; see the D1--D4 report above")
    return manifest


def load_phase0_history(cfg: Phase0RunConfig) -> List[Dict[str, float]]:
    path = cfg.history_path
    if not path.is_file():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")))


def plot_phase0_history(cfg: Phase0RunConfig) -> None:
    """Plot the validation history written by the trainer (matplotlib is optional)."""
    history = load_phase0_history(cfg)
    if not history:
        print(f"[history] no history at {cfg.history_path}")
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - Colab has matplotlib
        raise RuntimeError("matplotlib is required for plot_phase0_history") from exc

    steps = [row["step"] for row in history]

    def series(key: str) -> List[float]:
        return [float(row.get(key, float("nan"))) for row in history]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    axes[0, 0].plot(steps, series("train_loss_total"), label="train total")
    axes[0, 0].plot(steps, series("val_policy_nll"), label="val policy NLL")
    axes[0, 0].set_title("Loss / NLL")
    axes[0, 0].legend()
    axes[0, 1].plot(steps, series("val_discard_top1"), label="discard top1")
    axes[0, 1].plot(steps, series("val_call_f1"), label="call F1")
    axes[0, 1].plot(steps, series("val_riichi_acc"), label="riichi acc")
    axes[0, 1].set_title("D1 policy")
    axes[0, 1].legend()
    axes[1, 0].plot(steps, series("val_belief_ce_reduction"), label="belief CE reduction")
    axes[1, 0].plot(steps, series("val_tenpai_auc_all"), label="tenpai AUC all")
    axes[1, 0].plot(steps, series("val_tenpai_auc_high"), label="tenpai AUC high")
    axes[1, 0].set_title("D2 belief")
    axes[1, 0].legend()
    axes[1, 1].plot(steps, series("val_student_rank_ce"), label="student rank CE")
    axes[1, 1].plot(steps, series("val_teacher_rank_ce"), label="teacher rank CE")
    axes[1, 1].plot(steps, series("val_teacher_advantage"), label="teacher advantage")
    axes[1, 1].set_title("D3 dual critic")
    axes[1, 1].legend()
    for ax in axes.ravel():
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.25)
    plt.show()


def checkpoint_status(cfg: Phase0RunConfig) -> Dict[str, Any]:
    """Print resumability and artifact status without loading the 100+ MB checkpoint."""
    shard_manifest = _load_json(cfg.shard_dir / "manifest.json")
    bundle_manifest = load_phase0_manifest(cfg)
    history = load_phase0_history(cfg)
    status = {
        "shards_ready": shards_complete(cfg),
        "shards_root_manifest": shard_manifest is not None,
        "bundle_ready": bundle_manifest is not None,
        "checkpoint": str(cfg.checkpoint_path),
        "checkpoint_size": _format_bytes(cfg.checkpoint_path),
        "history_entries": len(history),
        "last_history_step": history[-1]["step"] if history else None,
        "gate_passed": None if bundle_manifest is None else bundle_manifest.get("gate_passed"),
        "hf_repo": cfg.hf_repo,
        "hf_shard_repo": cfg.hf_shard_repo,
    }
    print(
        f"[shards] ready={status['shards_ready']} dir={cfg.shard_dir} "
        f"root_manifest={status['shards_root_manifest']}"
    )
    print(
        f"[bundle] ready={status['bundle_ready']} gate_passed={status['gate_passed']} "
        f"manifest={cfg.bundle_manifest_path}"
    )
    print(f"[resume] checkpoint={status['checkpoint']} size={status['checkpoint_size']}")
    print(f"[history] entries={status['history_entries']} last_step={status['last_history_step']}")
    if cfg.hf_repo:
        from ach.hf_sync import has_hf_token

        status["hf_token_available"] = has_hf_token(secret_name=cfg.hf_token_secret)
        print(f"[hf] model_repo={cfg.hf_repo} " f"token={'found' if status['hf_token_available'] else 'missing'}")
    if cfg.hf_shard_repo:
        print(f"[hf] shard_repo={cfg.hf_shard_repo} (opt-in backup)")
    return status
