"""Stage 0 tests: Tenhou rule specs, normalized utility, and terminal utility."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from mahjong_rl.algo.gae import compute_terminal_utility_vector
from mahjong_rl.algo.utility import (
    HOUOU_7D,
    HOUOU_8D,
    HOUOU_9D,
    HOUOU_10D,
    M_LEAGUE,
    resolve_rule,
    rule_raw_from_normalized,
)


@pytest.mark.parametrize(
    "spec,raw,null,spread",
    [
        (HOUOU_7D, (90, 45, 0, -135), 0.0, 225.0),
        (HOUOU_8D, (90, 45, 0, -150), -3.75, 240.0),
        (HOUOU_9D, (90, 45, 0, -165), -7.5, 255.0),
        (HOUOU_10D, (90, 45, 0, -180), -11.25, 270.0),
        (M_LEAGUE, (50, 10, -10, -30), 5.0, 80.0),
    ],
)
def test_rule_spec_official_points(spec, raw, null, spread):
    assert spec.raw == pytest.approx(raw)
    assert spec.null == pytest.approx(null)
    assert spec.spread == pytest.approx(spread)
    w = np.asarray(spec.w, dtype=np.float64)
    assert w.sum() == pytest.approx(0.0, abs=1e-6)
    assert w[0] - w[3] == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(spec.raw) < 0.0)  # strictly decreasing placement utility
    # Exact affine readout: raw = null + spread * w
    np.testing.assert_allclose(
        np.asarray(rule_raw_from_normalized(spec.w, spec), dtype=np.float64),
        np.asarray(raw, dtype=np.float64),
        atol=1e-5,
    )


def test_houou_7d_is_zero_sum_but_10d_is_not():
    assert sum(HOUOU_7D.raw) == 0.0
    assert sum(HOUOU_10D.raw) == -45.0
    assert HOUOU_10D.null == pytest.approx(-11.25)
    assert HOUOU_7D.null == 0.0


def test_cross_rule_not_affine():
    """10d is not a positive-affine transform of 7d; NE preservation is not guaranteed."""
    from mahjong_rl.algo.utility import TOKUJOU_4D

    # A positive-affine transform preserves raw gap ratios.  7d raw gaps are
    # 45:45:135 = 1:1:3; 10d raw gaps are 45:45:180 = 1:1:4.
    raw7 = np.asarray(HOUOU_7D.raw, dtype=np.float64)
    raw10 = np.asarray(HOUOU_10D.raw, dtype=np.float64)
    # Fit a,b from the first two entries; the fourth entry does not match.
    a, b = np.linalg.solve([[raw7[0], 1.0], [raw7[1], 1.0]], [raw10[0], raw10[1]])
    assert np.isclose(a, 1.0) and np.isclose(b, 0.0)
    assert not np.isclose(a * raw7[3] + b, raw10[3])

    w4 = np.asarray(TOKUJOU_4D.w, dtype=np.float64)
    w7 = np.asarray(HOUOU_7D.w, dtype=np.float64)
    gaps4 = np.diff(w4)
    gaps7 = np.diff(w7)
    ratio4 = gaps4 / gaps4[0]
    ratio7 = gaps7 / gaps7[0]
    assert not np.allclose(ratio4, ratio7)


def test_resolve_rule_and_unknown():
    assert resolve_rule("10d") is HOUOU_10D
    assert resolve_rule("mleague") is M_LEAGUE
    with pytest.raises(KeyError):
        resolve_rule("does-not-exist")


def test_terminal_utility_vector_absolute_seats():
    # Seat 0: 1st, seat 1: 3rd, seat 2: 2nd, seat 3: 4th
    term_rank = jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    w_table = jnp.broadcast_to(HOUOU_7D.w[None, :], (4, 4))
    u = np.asarray(compute_terminal_utility_vector(term_rank, w_table), dtype=np.float64)
    w = np.asarray(HOUOU_7D.w, dtype=np.float64)
    np.testing.assert_allclose(u, np.asarray([w[0], w[2], w[1], w[3]]), atol=1e-6)
