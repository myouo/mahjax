"""Stage 0 tests: paired wall-level statistics, censoring, rule readout, Holm."""

from __future__ import annotations

import numpy as np
import pytest

from mahjong_rl.algo.utility import HOUOU_7D, HOUOU_10D
from mahjong_rl.eval.stats import (
    bca_ci,
    censoring_report,
    cluster_bootstrap_ci,
    holm,
    mde,
    paired_diff,
    required_walls,
    rule_report,
    wall_means,
)


def test_wall_means_average_rotations():
    pts = np.array([[90, 45, 0, -135], [0, 45, 90, -135]], dtype=np.float64)
    np.testing.assert_allclose(wall_means(pts), [0.0, 0.0])


def test_paired_diff_aligns_by_wall_id():
    cand = np.array([10.0, 20.0, 30.0])
    ctrl = np.array([1.0, 2.0, 3.0])
    d, ids = paired_diff(cand, ctrl)
    np.testing.assert_allclose(d, [9.0, 18.0, 27.0])
    np.testing.assert_array_equal(ids, [0, 1, 2])
    d2, ids2 = paired_diff(cand, ctrl, ["a", "b", "c"], ["c", "b", "a"])
    # intersection follows candidate order; control map is c->1, b->2, a->3
    np.testing.assert_allclose(d2, [7.0, 18.0, 29.0])
    np.testing.assert_array_equal(ids2, ["a", "b", "c"])


def test_bootstrap_ci_covers_mean_and_is_reproducible():
    rng = np.random.default_rng(0)
    vals = rng.normal(5.0, 2.0, size=64)
    a = cluster_bootstrap_ci(vals, n_boot=2000, seed=7)
    b = cluster_bootstrap_ci(vals, n_boot=2000, seed=7)
    assert a == b
    assert a["lo"] <= a["mean"] <= a["hi"]
    c = bca_ci(vals, n_boot=2000, seed=7)
    assert np.isfinite(c["lo"]) and np.isfinite(c["hi"])
    assert c["lo"] <= c["mean"] <= c["hi"]


def test_mde_and_required_walls():
    assert mde(10.0) == pytest.approx(2.8016 * 10.0, rel=1e-3)
    assert required_walls(20.0, 10.0) == 32  # (2.8016*2)^2 ~= 31.4 -> 32
    assert required_walls(40.0, 10.0) == 126


def test_censoring_report_reports_itt_and_complete():
    finished = np.array(
        [[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 1]], dtype=bool
    )
    pts = np.array(
        [[10, 10, 10, 10], [20, 20, 20, 20], [100, -100, 100, 100]], dtype=np.float64
    )
    r = censoring_report(finished, pts)
    assert r["finished_wall_ratio"] == pytest.approx(2.0 / 3.0)
    assert r["complete_wall_mean_pt"] == pytest.approx(15.0)
    assert r["itt_mean_pt"] == pytest.approx((10 + 20 + 50) / 3.0)
    assert r["n_complete_walls"] == 2


def test_rule_report_10d_null():
    r7 = rule_report(0.0, HOUOU_7D)
    assert r7["null"] == 0.0 and r7["normalized_mean"] == 0.0
    r10 = rule_report(-11.25, HOUOU_10D)
    assert r10["null"] == pytest.approx(-11.25)
    assert r10["raw_minus_null"] == pytest.approx(0.0)
    assert r10["normalized_mean"] == pytest.approx(0.0)


def test_holm_monotone_and_bounded():
    p = np.array([0.001, 0.02, 0.04, 0.5])
    adj = holm(p)
    assert np.all(adj >= p - 1e-12)
    assert np.all(adj <= 1.0)
    assert np.all(np.diff(adj[np.argsort(p)]) >= -1e-12)
