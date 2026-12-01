"""Colab bootstrap for the ACH Phase 0 notebook.

Kept out of notebook JSON so install/version logic is testable and reviewable.
Run from the repository root after cloning:

    python ach/colab_setup.py
"""

from __future__ import annotations

import importlib.metadata as metadata
import re
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MIN_VERSIONS = {"flax": "0.12.12", "optax": "0.2.4"}


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", text)
    return tuple(int(p) for p in parts[:3]) if parts else (0,)


def _installed_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _pip_install(*requirements: str, no_deps: bool = False) -> None:
    command = [sys.executable, "-m", "pip", "install", "-q"]
    if no_deps:
        command.append("--no-deps")
    command.extend(requirements)
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _ensure_python_packages() -> None:
    # Editable install without touching JAX: Colab's TPU wheel must stay intact.
    _pip_install("-e", str(_REPO_ROOT), no_deps=True)

    # The kernel imports ``ach`` from the working tree directly. The editable
    # install is not visible to an interpreter that predates it (.pth files are
    # read at startup only), and a git update can leave stale modules behind.
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    for name in [
        m
        for m in list(sys.modules)
        if m == "ach" or m.startswith("ach.") or m == "mahjong_rl" or m.startswith("mahjong_rl.")
    ]:
        del sys.modules[name]

    missing: list[str] = []
    for package, minimum in _MIN_VERSIONS.items():
        installed = _installed_version(package)
        if installed is None or _version_tuple(installed) < _version_tuple(minimum):
            missing.append(f"{package}>={minimum}")
    if missing:
        # --no-deps is intentional: upgrading flax/optax must not replace jax.
        _pip_install(*missing, no_deps=True)

    # huggingface_hub may need its own (non-JAX) dependencies; install normally.
    hub = _installed_version("huggingface_hub")
    if hub is None or _version_tuple(hub) < _version_tuple("0.23"):
        _pip_install("huggingface_hub>=0.23")

    for pkg, min_ver in (("pyarrow", "15"), ("zstandard", "0.23")):
        installed = _installed_version(pkg)
        if installed is None or _version_tuple(installed) < _version_tuple(min_ver):
            _pip_install(f"{pkg}>={min_ver}", no_deps=True)
    if _installed_version("matplotlib") is None:
        _pip_install("matplotlib")


def _check_runtime() -> None:
    try:
        import flax  # noqa: F401
        import jax
        import optax  # noqa: F401
    except Exception as exc:  # pragma: no cover - only hit on a broken runtime
        raise SystemExit(
            "JAX/Flax/Optax imports failed. On Colab select a TPU runtime and restart; "
            "do not install a CPU jax wheel over the TPU runtime."
        ) from exc

    print(f"python={sys.version.split()[0]}")
    print(f"jax={jax.__version__}")
    for package in ("flax", "optax", "huggingface_hub", "pyarrow", "zstandard", "matplotlib"):
        print(f"{package}={_installed_version(package)}")
    try:
        devices = jax.devices()
    except Exception as exc:  # libtpu is exclusive; the notebook kernel may already own the TPU
        print(f"[warn] jax.devices() unavailable in this setup process: {exc}")
        print("[warn] Expected when this script runs in its own process while the notebook kernel owns the TPU.")
        print("[warn] Setup still succeeded; run the notebook cell so JAX initializes inside the kernel.")
        return
    print(f"devices={devices}")
    if not devices or devices[0].platform != "tpu":
        print("[warn] JAX is not running on TPU; the notebook will still import, but full training is TPU-scale.")


def main() -> None:
    _ensure_python_packages()
    _check_runtime()


if __name__ == "__main__":
    main()
