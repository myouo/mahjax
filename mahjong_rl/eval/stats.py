"""Paired wall-level statistics for fixed-wall Duplicate evaluation.

The wall is the independent sampling unit; the four seat rotations are a within-wall
cluster. Never treat the four rotations as four independent games when computing a CI.
This module provides:

- ``wall_means``: average seat rotations within each wall;
- ``paired_diff``: align candidate and control by wall id and return per-wall differences;
- ``cluster_bootstrap_ci`` / ``bca_ci``: resample walls (not games);
- ``mde``: minimum detectable effect at a target power;
- ``censoring_report``: completed-wall vs intention-to-treat (truncation-as-terminal) means;
- ``rule_report``: raw / null / raw-minus-null / normalized utility;
- ``holm``: Holm-Bonferroni adjustment for multiple candidates/rules.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def _as_wall_means(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr.mean(axis=1)
    raise ValueError(f"expected (W,) or (W, rotations), got shape {arr.shape}")


def wall_means(per_wall: np.ndarray) -> np.ndarray:
    """Average the four seat rotations inside each wall -> ``(W,)``."""
    return _as_wall_means(per_wall)


def paired_diff(
    candidate: np.ndarray,
    control: np.ndarray,
    candidate_ids: Optional[Sequence[Any]] = None,
    control_ids: Optional[Sequence[Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return aligned per-wall differences and the wall ids actually used.

    If ids are omitted, both arrays must have the same length and are paired by position.
    With ids, only the intersection is used (order follows ``candidate_ids``).
    """
    c = _as_wall_means(candidate)
    k = _as_wall_means(control)
    if candidate_ids is None and control_ids is None:
        if c.shape[0] != k.shape[0]:
            raise ValueError(
                f"unpaired arrays of different lengths: {c.shape[0]} vs {k.shape[0]}; "
                "pass wall ids or align the arrays"
            )
        return c - k, np.arange(c.shape[0], dtype=np.int64)
    if candidate_ids is None or control_ids is None:
        raise ValueError("pass both candidate_ids and control_ids, or neither")
    c_map = {cid: float(v) for cid, v in zip(candidate_ids, c)}
    k_map = {cid: float(v) for cid, v in zip(control_ids, k)}
    ids = [cid for cid in candidate_ids if cid in k_map and cid in c_map]
    if not ids:
        raise ValueError("no overlapping wall ids between candidate and control")
    d = np.asarray([c_map[cid] - k_map[cid] for cid in ids], dtype=np.float64)
    return d, np.asarray(ids)


def _percentile_ci(samples: np.ndarray, alpha: float) -> Tuple[float, float]:
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return lo, hi


def cluster_bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Percentile bootstrap CI of the mean, resampling the wall-level values."""
    v = _as_wall_means(values)
    if v.size == 0:
        return {"mean": float("nan"), "se": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, v.size, size=(int(n_boot), v.size))
    boot = v[idx].mean(axis=1)
    lo, hi = _percentile_ci(boot, float(alpha))
    return {
        "mean": float(v.mean()),
        "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan"),
        "lo": lo,
        "hi": hi,
        "n_walls": float(v.size),
    }


def bca_ci(
    values: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Bias-corrected and accelerated (BCa) bootstrap CI of the mean."""
    v = _as_wall_means(values)
    n = v.size
    if n < 2:
        return cluster_bootstrap_ci(v, n_boot=n_boot, alpha=alpha, seed=seed)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot = v[idx].mean(axis=1)
    theta = float(v.mean())
    # Bias correction z0
    prop = float(np.mean(boot < theta))
    prop = min(max(prop, 1.0 / (n_boot + 1)), 1.0 - 1.0 / (n_boot + 1))
    z0 = NormalDist().inv_cdf(prop)
    # Acceleration from the jackknife
    jack = (v.sum() - v) / max(n - 1, 1)
    jbar = jack.mean()
    num = float(np.sum((jbar - jack) ** 3))
    den = 6.0 * float(np.sum((jbar - jack) ** 2)) ** 1.5
    a = num / den if den > 0 else 0.0
    nd = NormalDist()

    def _adj(z: float) -> float:
        return float(nd.cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z))))

    z_lo = nd.inv_cdf(alpha / 2.0)
    z_hi = nd.inv_cdf(1.0 - alpha / 2.0)
    lo = float(np.quantile(boot, min(max(_adj(z_lo), 0.0), 1.0)))
    hi = float(np.quantile(boot, min(max(_adj(z_hi), 0.0), 1.0)))
    return {
        "mean": theta,
        "se": float(v.std(ddof=1) / np.sqrt(n)),
        "lo": lo,
        "hi": hi,
        "n_walls": float(n),
    }


def mde(se: float, power: float = 0.8, alpha: float = 0.05) -> float:
    """Minimum detectable absolute effect for a two-sided test at ``alpha`` and ``power``."""
    nd = NormalDist()
    return float((nd.inv_cdf(1.0 - alpha / 2.0) + nd.inv_cdf(power)) * float(se))


def required_walls(sd: float, effect: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Walls required to detect ``effect`` at the given power (paired wall SD)."""
    nd = NormalDist()
    z = nd.inv_cdf(1.0 - alpha / 2.0) + nd.inv_cdf(power)
    return int(np.ceil((z * float(sd) / max(float(effect), 1e-12)) ** 2))


def censoring_report(finished: np.ndarray, pts: np.ndarray) -> Dict[str, float]:
    """Report completed-wall and intention-to-treat placement means.

    ``finished`` is ``(W, 4)``; ``pts`` is ``(W, 4)``. A wall is complete iff all four
    rotations finished. Never silently drop unfinished walls without reporting both means.
    """
    f = np.asarray(finished, dtype=bool)
    p = np.asarray(pts, dtype=np.float64)
    complete = f.all(axis=1)
    itt = p.mean(axis=1)
    if complete.any():
        complete_mean = float(itt[complete].mean())
        complete_se = float(itt[complete].std(ddof=1) / np.sqrt(int(complete.sum()))) if complete.sum() > 1 else float("nan")
    else:
        complete_mean = float("nan")
        complete_se = float("nan")
    return {
        "finished_wall_ratio": float(complete.mean()),
        "censored_fraction": float(1.0 - complete.mean()),
        "complete_wall_mean_pt": complete_mean,
        "complete_wall_se_pt": complete_se,
        "itt_mean_pt": float(itt.mean()),
        "n_walls": float(f.shape[0]),
        "n_complete_walls": float(complete.sum()),
    }


def rule_report(raw_mean: float, spec: Any) -> Dict[str, float]:
    """Raw, null, raw-minus-null, and normalized utility for one rule."""
    raw = float(raw_mean)
    null = float(spec.null)
    spread = float(spec.spread)
    return {
        "raw_mean": raw,
        "null": null,
        "raw_minus_null": raw - null,
        "normalized_mean": (raw - null) / spread,
        "spread": spread,
    }


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj


__all__ = [
    "wall_means",
    "paired_diff",
    "cluster_bootstrap_ci",
    "bca_ci",
    "mde",
    "required_walls",
    "censoring_report",
    "rule_report",
    "holm",
]
