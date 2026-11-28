"""Compact Flax parameter serialization (msgpack) + format upgrade helpers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flax import serialization

# Bump when the policy/Oracle parameter tree changes. 2 adds the public rank head.
FORMAT_VERSION = 2


def save_params(params: Any, path: Path | str) -> Path:
    """Serialize a Flax parameter pytree to disk as msgpack bytes."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(serialization.to_bytes(params))
    return out


def load_params(target_template: Any, path: Path | str) -> Any:
    """Restore a Flax parameter pytree matching `target_template` from disk."""
    data = Path(path).read_bytes()
    return serialization.from_bytes(target_template, data)


def has_rank_head(params: Any) -> bool:
    """True iff the policy parameter tree contains the public rank/value head."""
    try:
        leaves = params["params"] if "params" in params else params
        return "rank_head" in leaves and "rank_value_hidden" in leaves
    except Exception:
        return False


def _merge(old: Any, new: Any) -> Any:
    if isinstance(new, Mapping):
        old_map = old if isinstance(old, Mapping) else {}
        return {k: _merge(old_map.get(k), v) for k, v in new.items()}
    if isinstance(new, (list, tuple)):
        old_seq = old if isinstance(old, (list, tuple)) and len(old) == len(new) else None
        merged = [
            _merge(old_seq[i] if old_seq is not None else None, v) for i, v in enumerate(new)
        ]
        return tuple(merged) if isinstance(new, tuple) else merged
    if old is not None and hasattr(old, "shape") and hasattr(new, "shape"):
        if tuple(old.shape) == tuple(new.shape):
            return old
    return new


def upgrade_policy_params(old_params: Any, template_params: Any) -> Any:
    """Copy every matching old leaf into the new template; new leaves stay initialized.

    This is a one-way upgrade used for the Phase-0 BC checkpoint when the public rank
    head was added. The rank head is initialized from `template_params` and must be
    trained in the BC warm-start (Stage 0.5). Old RL/PFSP checkpoints are not supported.
    """
    return _merge(old_params, template_params)


__all__ = [
    "FORMAT_VERSION",
    "save_params",
    "load_params",
    "has_rank_head",
    "upgrade_policy_params",
]
