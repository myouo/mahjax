"""Stage 2 tests: table-type zero-sum meta-game and PSRO helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mahjong_rl.algo.league import (
    LeagueMember,
    Population,
    bootstrap_meta,
    build_payoff_matrix,
    fictitious_play,
    psro_step,
    solve_zero_sum,
)
from mahjong_rl.algo.utility import sample_meta_table_pool

RPS = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])


def test_rps_lp_value_zero_and_uniform():
    out = solve_zero_sum(RPS, use_lp=True)
    assert out["value"] == pytest.approx(0.0, abs=1e-6)
    assert out["exploit"] == pytest.approx(0.0, abs=1e-6)
    assert out["br_gain"] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(out["mu"], [1 / 3, 1 / 3, 1 / 3], atol=1e-5)
    np.testing.assert_allclose(out["nu"], [1 / 3, 1 / 3, 1 / 3], atol=1e-5)


def test_rps_fictitious_play_converges_near_zero():
    mu, nu, v = fictitious_play(RPS, iterations=50000)
    assert abs(v) < 0.02
    assert mu.sum() == pytest.approx(1.0)
    assert nu.sum() == pytest.approx(1.0)


def test_known_2x2_value():
    # Row player's maximin is 3/4: row1 [3,0], row2 [0,1], row mix [1/4, 3/4].
    M = np.array([[3.0, 0.0], [0.0, 1.0]])
    out = solve_zero_sum(M, use_lp=True)
    assert out["value"] == pytest.approx(0.75, abs=1e-6)
    np.testing.assert_allclose(out["mu"], [0.25, 0.75], atol=1e-5)


def test_dominated_row_gets_zero_weight():
    M = np.array([[1.0, 1.0], [0.0, 0.0]])
    out = solve_zero_sum(M, use_lp=True)
    assert out["value"] == pytest.approx(1.0, abs=1e-6)
    assert out["mu"][1] == pytest.approx(0.0, abs=1e-6)


def test_bootstrap_meta_ci_contains_rps_value():
    rng = np.random.default_rng(0)
    W, K = 200, 3
    Mw = RPS[None, :, :] + rng.normal(0.0, 0.05, size=(W, K, K))
    out = bootstrap_meta(Mw, n_boot=500, seed=1)
    lo, hi = out["value_ci"]
    assert lo <= out["point"]["value"] <= hi
    assert lo <= 0.0 <= hi
    assert out["exploit_samples"].shape == (500,)


def test_column_br_table_pool_has_three_learning_seats():
    w, is_pfsp, mask = sample_meta_table_pool(
        8,
        jax.random.PRNGKey(0),
        phoenix_7d_only=True,
        pfsp_frac=1.0,
        column_br=True,
    )
    assert w.shape == (8, 4, 4)
    assert np.asarray(is_pfsp).all()
    assert np.asarray(mask.sum(axis=-1)).tolist() == [3] * 8
    # Candidate seat rotates 0,1,2,3,0,1,2,3; exactly one frozen seat per env.
    candidate = np.arange(8) % 4
    for e in range(8):
        assert not bool(np.asarray(mask[e, candidate[e]]))
        assert int(np.asarray(mask[e]).sum()) == 3


def test_population_sampling_and_serialization():
    pop = Population(
        [
            LeagueMember(tag="a", params={"w": np.zeros(1)}),
            LeagueMember(tag="b", params={"w": np.ones(1)}),
            LeagueMember(tag="c", params={"w": np.full(1, 2.0)}),
        ],
        max_size=3,
    )
    rng = np.random.default_rng(0)
    counts = np.zeros(3, dtype=np.int64)
    for _ in range(2000):
        counts[pop.sample(np.array([0.0, 1.0, 0.0]), rng)] += 1
    assert counts[1] == 2000
    d = pop.to_dict()
    pop2 = Population.from_dict(d)
    assert len(pop2) == 3
    assert pop2.members[2].tag == "c"


def test_build_payoff_matrix_and_psro_step():
    pop = Population([LeagueMember(tag=f"p{i}", params={}) for i in range(3)])
    M = build_payoff_matrix(pop, lambda ci, cj: 0.0)
    assert M.shape == (3, 3)

    # A real RPS matrix indexed by the population order.
    popped = Population([LeagueMember(tag=f"r{i}", params={}) for i in range(3)])
    M = np.array([[RPS[i, j] for j in range(3)] for i in range(3)])
    seen = {}

    def br_fn(nu):
        seen["nu"] = np.asarray(nu).copy()
        return LeagueMember(tag="br", params={}, stats={"nu_sum": float(np.sum(nu))})

    out = psro_step(M, popped, br_fn, np.random.default_rng(0))
    assert out["new_member"].tag == "br"
    assert np.isclose(np.sum(out["nu_smooth"]), 1.0)
    assert np.all(seen["nu"] >= 0.0)


def test_payoff_matrix_cache_reuses_frozen_cells_and_evaluates_new_ones():
    """The PSRO cache must evaluate K^2 cells once, then only the new row/column.

    This is the correctness check for the compute optimization: the frozen
    LeagueMember params and the within-process evaluator seed make an unchanged
    (candidate, opponent) cell reusable; adding a member needs 2K-1 new cells.
    """
    from mahjong_rl.trainers.run_psro import payoff_matrix

    class _FakeEval:
        def __init__(self):
            self.calls = []

        def evaluate_pair(self, cand, cand_bel, opp, opp_bel, w_rule=None):
            ci = int(np.asarray(cand)[0])
            cj = int(np.asarray(opp)[0])
            self.calls.append((ci, cj))
            return {
                "wall_mean_pts_completed": np.array([ci * 10.0 + cj, ci - cj], dtype=np.float64),
                "wall_ids_completed": np.array([0, 1], dtype=np.int64),
                "pt_null": 0.0,
                "pt_spread": 1.0,
                "valid": True,
                "finished_wall_ratio": 1.0,
                "timed_out_lane_ratio": 0.0,
            }

    def _member(i):
        return LeagueMember(
            tag=f"p{i}",
            params=jnp.array([i], dtype=jnp.int32),
            belief_params=jnp.array([i], dtype=jnp.int32),
        )

    pop = Population([_member(0), _member(1), _member(2)])
    fake = _FakeEval()
    cache = {}
    Mw, common, cens = payoff_matrix(pop, fake, "7d", cache=cache)
    assert len(fake.calls) == 9
    assert Mw.shape == (2, 3, 3)
    np.testing.assert_array_equal(common, [0, 1])
    assert float(Mw[0, 0, 1]) == pytest.approx(0.0 * 10 + 1)
    assert "p0|p1" in cens

    # Same population + cache: zero new evaluations.
    fake.calls.clear()
    Mw2, _, _ = payoff_matrix(pop, fake, "7d", cache=cache)
    assert fake.calls == []
    np.testing.assert_allclose(Mw2, Mw)

    # Add p3: new row (4 cells) + new column (3 cells) = 7 new cells.
    pop.add(_member(3))
    fake.calls.clear()
    Mw3, _, _ = payoff_matrix(pop, fake, "7d", cache=cache)
    assert len(fake.calls) == 7
    assert set(fake.calls) == {(3, 0), (3, 1), (3, 2), (3, 3), (0, 3), (1, 3), (2, 3)}
    assert Mw3.shape == (2, 4, 4)
