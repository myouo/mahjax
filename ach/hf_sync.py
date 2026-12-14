"""Hugging Face Hub persistence for ACH Phase 0.

The model repo keeps the frozen bundle (``ema_params.msgpack`` / ``manifest.json``)
and the exact-resume checkpoint (``train_checkpoint.pkl`` / ``train_history.json``)
at the repo root, so restoring into ``<out-dir>/phase0_bundle`` is a plain
snapshot download.

The optional dataset repo keeps ``train/`` and ``val/`` Phase 0 shards; a fresh
Colab session can pull them instead of rebuilding ~19 GB from Tenhou tars.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from ach.notebook import Phase0RunConfig

BUNDLE_PATTERNS: tuple[str, ...] = ("*.pkl", "*.json", "*.png", "*.md", "*.msgpack")
SHARD_PATTERNS: tuple[str, ...] = ("phase0_shard_*.npz", "manifest.json", "progress.json")
_TRAIN_FILES = ("train_checkpoint.pkl", "train_history.json", "manifest.json", "ema_params.msgpack")


class ShardRepoError(RuntimeError):
    """The HF shard repo cannot be restored safely (missing manifests/access)."""


_COLAB_SECRET_CACHE: Dict[str, str] = {}


def resolve_hf_token(token: Optional[str] = None, secret_name: str = "HF_TOKEN") -> Optional[str]:
    """Resolve a token from explicit arg, env, Kaggle Secrets, Colab Secrets, or HF cache."""
    from mahjong_rl.data.hf_sync import resolve_hf_token as _base_resolve

    resolved = _base_resolve(token=token, secret_name=secret_name)
    if resolved:
        return resolved
    # Colab's `userdata.get()` IPC times out from background threads or once the
    # browser tab goes idle. Cache a token fetched on the active UI thread for
    # the lifetime of this kernel so periodic and final HF syncs keep working.
    cached = _COLAB_SECRET_CACHE.get(secret_name)
    if cached:
        return cached
    try:
        from google.colab import userdata  # type: ignore

        value = userdata.get(secret_name)
        cleaned = str(value).strip() if value else None
        if cleaned:
            _COLAB_SECRET_CACHE[secret_name] = cleaned
        return cleaned
    except Exception:
        return None


def has_hf_token(token: Optional[str] = None, secret_name: str = "HF_TOKEN") -> bool:
    return resolve_hf_token(token=token, secret_name=secret_name) is not None


def _require_token(token: Optional[str], secret_name: str) -> str:
    resolved = resolve_hf_token(token=token, secret_name=secret_name)
    if not resolved:
        raise RuntimeError(
            f"HF token not found. Add '{secret_name}' under Colab Secrets (key icon) "
            f"or export {secret_name}=hf_..., then rerun the cell."
        )
    return resolved


def _matching_files(root: Path, patterns: tuple[str, ...]) -> List[Path]:
    files = {p for pattern in patterns for p in root.rglob(pattern) if p.is_file()}
    return sorted(files)


def _is_missing_repo(exc: BaseException) -> bool:
    if type(exc).__name__ in {"RepositoryNotFoundError", "EntryNotFoundError"}:
        return True
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 404


def _repo_url(repo_id: str, repo_type: str) -> str:
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo_id}"


def upload_phase0_bundle(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
    repo_id: Optional[str] = None,
    private: Optional[bool] = None,
    commit_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Upload the bundle directory (EMA weights, manifest, resume checkpoint) to a model repo."""
    from huggingface_hub import HfApi

    repo = repo_id or cfg.hf_repo
    if not repo:
        raise ValueError("hf_repo is empty; set Phase0RunConfig.hf_repo to a HF model repo id")
    bundle = Path(cfg.bundle_dir)
    files = _matching_files(bundle, BUNDLE_PATTERNS)
    if not files:
        raise FileNotFoundError(f"no bundle artifacts under {bundle}; run training first")

    tok = _require_token(token, cfg.hf_token_secret)
    api = HfApi(token=tok)
    api.create_repo(
        repo_id=repo,
        repo_type="model",
        private=cfg.hf_private if private is None else bool(private),
        exist_ok=True,
    )
    total_mb = sum(p.stat().st_size for p in files) / (1024**2)
    url = _repo_url(repo, "model")
    print(f"[hf] uploading {len(files)} bundle files ({total_mb:.1f} MB) -> {url} ...", flush=True)
    api.upload_folder(
        folder_path=str(bundle),
        repo_id=repo,
        repo_type="model",
        allow_patterns=list(BUNDLE_PATTERNS),
        commit_message=commit_message or f"Sync ACH Phase 0 bundle ({total_mb:.1f} MB)",
    )
    print(f"[hf] upload complete: {url}", flush=True)
    return {
        "repo_id": repo,
        "url": url,
        "num_files": len(files),
        "total_mb": round(total_mb, 2),
    }


def download_phase0_bundle(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
    repo_id: Optional[str] = None,
    force: bool = False,
) -> List[Path]:
    """Restore the bundle from HF when no local resume checkpoint exists."""
    from huggingface_hub import HfApi, snapshot_download

    repo = repo_id or cfg.hf_repo
    if not repo:
        raise ValueError("hf_repo is empty; set Phase0RunConfig.hf_repo to a HF model repo id")
    if Path(cfg.checkpoint_path).is_file() and not force:
        print(f"[hf] local checkpoint exists; keeping it: {cfg.checkpoint_path}")
        return []

    tok = _require_token(token, cfg.hf_token_secret)
    api = HfApi(token=tok)
    try:
        api.repo_info(repo_id=repo, repo_type="model")
    except Exception as exc:
        if _is_missing_repo(exc):
            print(f"[hf] model repo {repo} does not exist yet; starting fresh")
            return []
        raise

    dst = Path(cfg.bundle_dir)
    dst.mkdir(parents=True, exist_ok=True)
    print(f"[hf] restoring bundle {_repo_url(repo, 'model')} -> {dst} ...", flush=True)
    snapshot_download(
        repo_id=repo,
        repo_type="model",
        local_dir=str(dst),
        allow_patterns=list(BUNDLE_PATTERNS),
        token=tok,
    )
    files = sorted(p for p in dst.rglob("*") if p.is_file())
    print(f"[hf] restore complete: {len(files)} files", flush=True)
    return files


def upload_phase0_shards(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
    repo_id: Optional[str] = None,
    private: bool = True,
    commit_message: Optional[str] = None,
    chunk_size: int = 100,
) -> Dict[str, Any]:
    """Upload converted train/val shards to a dataset repo (large; opt-in)."""
    from huggingface_hub import HfApi

    repo = repo_id or cfg.hf_shard_repo
    if not repo:
        raise ValueError("hf_shard_repo is empty; set Phase0RunConfig.hf_shard_repo to a HF dataset repo id")
    root = Path(cfg.shard_dir)
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing shard manifest: {manifest}")

    tok = _require_token(token, cfg.hf_token_secret)
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo, repo_type="dataset", private=bool(private), exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(manifest),
        path_in_repo="manifest.json",
        repo_id=repo,
        repo_type="dataset",
        commit_message=commit_message or "Sync ACH Phase 0 shard manifest",
    )

    total = 0
    total_mb = 0.0
    for split in ("train", "val"):
        split_dir = root / split
        shards = sorted(split_dir.glob("phase0_shard_*.npz"))
        if not shards:
            continue
        for start in range(0, len(shards), chunk_size):
            chunk = shards[start : start + chunk_size]
            patterns = [p.name for p in chunk]
            for name in ("manifest.json", "progress.json"):
                if (split_dir / name).is_file():
                    patterns.append(name)
            print(f"[hf] uploading {split} shards {start}..{start + len(chunk) - 1} ...", flush=True)
            api.upload_folder(
                folder_path=str(split_dir),
                repo_id=repo,
                repo_type="dataset",
                path_in_repo=split,
                allow_patterns=patterns,
                commit_message=commit_message or f"Sync ACH Phase 0 {split} shards {start}..{start + len(chunk) - 1}",
            )
            total += len(chunk)
            total_mb += sum(p.stat().st_size for p in chunk) / (1024**2)

    url = _repo_url(repo, "dataset")
    print(f"[hf] shard upload complete: {url} ({total} shards, {total_mb:.1f} MB)", flush=True)
    return {
        "repo_id": repo,
        "url": url,
        "num_shards": total,
        "total_mb": round(total_mb, 1),
    }


def split_is_complete(split_dir: Path) -> bool:
    """True when a completed split manifest lists exactly the shards on disk.

    The manifest's ``shards_written`` entries are authoritative when present:
    HF uploads never delete old files, so a stale extra ``.npz`` from an older
    conversion must not make a valid restore look incomplete (or a missing
    declared shard hide behind a count-only check).
    """
    manifest = _load_json_file(split_dir / "manifest.json")
    if not isinstance(manifest, dict) or not manifest.get("completed"):
        return False
    summary = manifest.get("summary")
    if not isinstance(summary, dict):
        return False
    expected = int(summary.get("num_shards", -1))
    if expected <= 0:
        return False
    actual = {p.name for p in split_dir.glob("phase0_shard_*.npz")}
    declared = summary.get("shards_written")
    if isinstance(declared, list) and declared:
        expected_names = {Path(str(p)).name for p in declared}
        if len(expected_names) != expected:
            return False
        return actual == expected_names
    return len(actual) == expected


def local_shards_complete(root: Path) -> bool:
    return split_is_complete(root / "train") and split_is_complete(root / "val")


# Backwards-compatible private alias used by older tests/callers.
_split_complete = split_is_complete
_local_shards_complete = local_shards_complete


def _load_json_file(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _remote_manifest(api: Any, repo: str, split: str, token: str) -> Dict[str, Any]:
    """Fetch a split manifest before touching the (large) shard payloads."""
    from huggingface_hub.utils import EntryNotFoundError

    path = f"{split}/manifest.json"
    try:
        local = api.hf_hub_download(
            repo_id=repo,
            filename=path,
            repo_type="dataset",
            token=token,
        )
    except EntryNotFoundError as exc:
        raise ShardRepoError(
            f"HF dataset repo {repo} has no {path}. The conversion session uploaded "
            f"{split} shards but never uploaded the completed split manifest."
        ) from exc
    try:
        manifest = json.loads(Path(local).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShardRepoError(f"HF dataset repo {repo}: {path} is not valid JSON") from exc
    if not isinstance(manifest, dict) or not manifest.get("completed"):
        raise ShardRepoError(
            f"HF dataset repo {repo}: {path} is not marked completed; the {split} " "conversion did not finish."
        )
    summary = manifest.get("summary")
    if not isinstance(summary, dict) or int(summary.get("num_shards", 0)) <= 0:
        raise ShardRepoError(f"HF dataset repo {repo}: {path} has no usable shard summary")
    return manifest


def _remote_shard_patterns(api: Any, repo: str, token: str) -> List[str]:
    """Validate both split manifests remotely and return exact download patterns.

    This runs before ``snapshot_download`` so a repo missing its final manifests
    fails immediately instead of downloading ~18 GB first.  It also discovers
    stale remote shards and excludes them from the download.
    """
    files = set(api.list_repo_files(repo_id=repo, repo_type="dataset"))
    patterns: List[str] = []
    for split in ("train", "val"):
        manifest = _remote_manifest(api, repo, split, token)
        summary = manifest["summary"]
        expected_count = int(summary.get("num_shards", -1))
        declared = summary.get("shards_written")
        remote_split = {
            name.split("/", 1)[1] for name in files if name.startswith(f"{split}/") and name.endswith(".npz")
        }
        if isinstance(declared, list) and declared:
            expected = {Path(str(p)).name for p in declared}
            if len(expected) != expected_count:
                raise ShardRepoError(
                    f"HF dataset repo {repo}: {split}/manifest.json declares "
                    f"num_shards={expected_count} but lists {len(expected)} shard paths"
                )
            missing = sorted(expected - remote_split)
            if missing:
                raise ShardRepoError(
                    f"HF dataset repo {repo}: {split}/manifest.json lists "
                    f"{len(missing)} shard(s) that are not uploaded yet "
                    f"(first: {missing[0]}); rerun the shard upload before restoring."
                )
            patterns.extend(f"{split}/{name}" for name in sorted(expected))
        else:
            if len(remote_split) < expected_count:
                raise ShardRepoError(
                    f"HF dataset repo {repo}: {split}/ has {len(remote_split)} shard(s), "
                    f"but manifest declares {expected_count}; rerun the shard upload."
                )
            patterns.append(f"{split}/*")
        patterns.append(f"{split}/manifest.json")
    patterns.append("manifest.json")
    return patterns


def _prune_undeclared_shards(root: Path, patterns: Sequence[str]) -> None:
    """Delete local shard files that the downloaded manifest does not declare."""
    for split in ("train", "val"):
        expected = {Path(p).name for p in patterns if p.startswith(f"{split}/") and p.endswith(".npz") and "*" not in p}
        if not expected:
            continue
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for path in sorted(split_dir.glob("phase0_shard_*.npz")):
            if path.name not in expected:
                path.unlink()
                print(f"[hf] removed stale undeclared shard: {path}", flush=True)


def download_phase0_shards(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
    repo_id: Optional[str] = None,
    force: bool = False,
    allow_missing_repo: bool = True,
) -> List[Path]:
    """Restore train/val shards from a dataset repo, resuming partial downloads.

    ``allow_missing_repo=False`` is the training/restore-only mode: an
    inaccessible (404 can also mean "private and token lacks access") or
    incomplete repo raises instead of silently triggering a full local
    Tenhou download+conversion.
    """
    from huggingface_hub import HfApi, snapshot_download

    repo = repo_id or cfg.hf_shard_repo
    if not repo:
        raise ValueError("hf_shard_repo is empty; set Phase0RunConfig.hf_shard_repo to a HF dataset repo id")
    root = Path(cfg.shard_dir)
    if local_shards_complete(root) and not force:
        print(f"[hf] local train/val shards are complete; keeping them: {root}")
        return []

    tok = _require_token(token, cfg.hf_token_secret)
    api = HfApi(token=tok)
    try:
        api.repo_info(repo_id=repo, repo_type="dataset")
    except Exception as exc:
        if _is_missing_repo(exc):
            message = (
                f"HF dataset repo {_repo_url(repo, 'dataset')} is not accessible: it does not "
                "exist, or HF_TOKEN lacks read permission (HF returns 404 for private repos)."
            )
            if not allow_missing_repo:
                raise ShardRepoError(message) from exc
            print(f"[hf] WARNING: {message}")
            print("[hf] allow_missing_repo=True: falling back to local Tenhou conversion")
            return []
        raise

    patterns = _remote_shard_patterns(api, repo, tok)
    root.mkdir(parents=True, exist_ok=True)
    print(f"[hf] restoring shards {_repo_url(repo, 'dataset')} -> {root} ...", flush=True)
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=str(root),
        allow_patterns=patterns,
        token=tok,
    )
    _prune_undeclared_shards(root, patterns)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    print(f"[hf] shard restore complete: {len(files)} files", flush=True)
    return files


class Phase0HFUploader:
    """Periodically uploads changed bundle files while training runs in the same process."""

    def __init__(self, cfg: "Phase0RunConfig", *, token: Optional[str] = None, interval_sec: Optional[float] = None):
        self.cfg = cfg
        self.token = token
        self.interval_sec = float(interval_sec if interval_sec is not None else cfg.hf_sync_interval_sec)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._last_signature: Optional[tuple[Any, ...]] = None
        self.last_error: Optional[str] = None
        self.uploads = 0

    def _signature(self) -> tuple[Any, ...]:
        bundle = Path(self.cfg.bundle_dir)
        signature: List[Any] = []
        for name in _TRAIN_FILES:
            path = bundle / name
            try:
                stat = path.stat()
                signature.append((name, stat.st_mtime_ns, stat.st_size))
            except OSError:
                signature.append((name, 0, 0))
        return tuple(signature)

    def start(self) -> bool:
        if not self.cfg.hf_repo:
            return False
        if not has_hf_token(token=self.token, secret_name=self.cfg.hf_token_secret):
            print(
                f"[hf] no '{self.cfg.hf_token_secret}' token found; periodic upload disabled "
                "(local checkpoint is still written)"
            )
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._last_signature = self._signature()
        self._thread = threading.Thread(target=self._loop, name="ach-hf-sync", daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            if self._signature() == self._last_signature:
                continue
            try:
                with self._lock:
                    upload_phase0_bundle(
                        self.cfg,
                        token=self.token,
                        commit_message="Periodic ACH Phase 0 checkpoint sync",
                    )
                self._last_signature = self._signature()
                self.uploads += 1
            except Exception as exc:  # keep training alive; surface the reason in the notebook
                self.last_error = f"{type(exc).__name__}: {exc}"
                print(f"[hf] periodic upload skipped: {self.last_error}", flush=True)

    def sync_now(self, commit_message: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            summary = upload_phase0_bundle(
                self.cfg,
                token=self.token,
                commit_message=commit_message or "ACH Phase 0 sync",
            )
        self._last_signature = self._signature()
        self.uploads += 1
        return summary

    def stop(self, timeout: Optional[float] = 600.0) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                print("[hf] background upload still running; final sync will wait for it")
        return self._thread is None or not self._thread.is_alive()


def sync_phase0_to_hf(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
    commit_message: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Notebook-friendly one-shot upload; prints and returns None instead of raising."""
    if not cfg.hf_repo:
        print("[hf] hf_repo is empty; set Phase0RunConfig.hf_repo to enable checkpoint sync")
        return None
    try:
        return upload_phase0_bundle(cfg, token=token, commit_message=commit_message)
    except Exception as exc:
        print(f"[hf] upload skipped/failed ({type(exc).__name__}: {exc})")
        return None


def restore_phase0_from_hf(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
    force: bool = False,
) -> List[Path]:
    """Notebook-friendly bundle restore; prints and returns [] instead of raising."""
    if not cfg.hf_repo:
        print("[hf] hf_repo is empty; nothing to restore")
        return []
    try:
        return download_phase0_bundle(cfg, token=token, force=force)
    except Exception as exc:
        print(f"[hf] restore skipped/failed ({type(exc).__name__}: {exc})")
        return []


def sync_phase0_shards_to_hf(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if not cfg.hf_shard_repo:
        print("[hf] hf_shard_repo is empty; set it to back up converted shards")
        return None
    try:
        return upload_phase0_shards(cfg, token=token)
    except Exception as exc:
        print(f"[hf] shard upload skipped/failed ({type(exc).__name__}: {exc})")
        return None


def restore_phase0_shards_from_hf(
    cfg: "Phase0RunConfig",
    *,
    token: Optional[str] = None,
    force: bool = False,
    allow_missing_repo: bool = True,
    raise_on_error: bool = False,
) -> List[Path]:
    if not cfg.hf_shard_repo:
        print("[hf] hf_shard_repo is empty; nothing to restore")
        return []
    try:
        return download_phase0_shards(
            cfg,
            token=token,
            force=force,
            allow_missing_repo=allow_missing_repo,
        )
    except Exception as exc:
        print(f"[hf] shard restore skipped/failed ({type(exc).__name__}: {exc})")
        if raise_on_error:
            raise
        return []
