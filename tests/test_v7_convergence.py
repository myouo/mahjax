"""Convergence and correctness checks for the Stage-1/Stage-2 algorithm.

These tests verify mathematical properties, not Kaggle-scale performance:

1. An action-independent baseline (including a privileged one) is unbiased for the
   policy gradient.  What is invalid is an **action-dependent** baseline.  The old V6
   bias was a frozen-GRP model residual, not privileged information.
2. The actual ``compute_policy_loss_v6`` fixed point matches the closed-form
   QRE/Gibbs solution, and annealing alpha/entropy sharpens it toward a best response.
3. The PSRO convergence criterion must use a **new** best response outside the
   population; the LP's internal ``br_gain`` is ~0 for any exact solve and would stop
   the loop prematurely.
4. An exact-BR double-oracle loop on finite zero-sum games reaches zero exploitability.
5. A truncated (non-terminated) hanchan is not mislabeled as a terminal rank.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mahjong_rl.algo.gae import calculate_dual_rate_simplex_td_lambda
from mahjong_rl.algo.league import (
    bootstrap_br_gains,
    br_gains,
    solve_zero_sum,
)
from mahjong_rl.algo.sovereign_v6 import (
    compute_birkhoff_error,
    compute_policy_loss_v6,
    linear_schedule,
)
from mahjong_rl.config import RNaDConfig
from mahjong_rl.models.grp import log_sinkhorn_4x4

RPS = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])


# ---------------------------------------------------------------------------
# 1. Baseline unbiasedness: privileged vs action-dependent
# ---------------------------------------------------------------------------


def test_action_independent_baseline_is_unbiased_even_if_privileged():
    """E[grad log pi(a|o) * (G - b(h))] == E[grad log pi * G] for any b(h).

    The observation ``o`` is constant here (the public observation carries no
    information), while the hidden state ``h`` does.  Both a public baseline
    ``b(o)`` and a privileged baseline ``b(h)`` leave the gradient unchanged.
    """
    pi = np.array([0.3, 0.7])  # policy over two actions
    # G[h, a]: return depends on the hidden state and the action.
    G = np.array([[1.0, -1.0], [2.0, 0.5]])
    p_h = np.array([0.5, 0.5])
    # Softmax logits theta=(0,0): grad_theta log pi(a) = e_a - pi.
    grad_log_pi = np.eye(2) - pi[None, :]  # (action, theta)
    true_grad = np.zeros(2)
    for h in range(2):
        for a in range(2):
            true_grad += p_h[h] * pi[a] * grad_log_pi[a] * G[h, a]
    assert np.linalg.norm(true_grad) > 1e-3

    # Any baseline that is a function of the hidden state only (includes public
    # baselines as the special case h -> o).  The baseline term is exactly zero:
    #   sum_h p(h) b(h) sum_a pi(a) (e_a - pi) = 0.
    priv_b = np.array([pi @ G[0], pi @ G[1]])
    pub_b = np.full(2, p_h @ priv_b)
    for b in (priv_b, pub_b):
        baseline_term = sum(p_h[h] * b[h] * (pi @ grad_log_pi) for h in range(2))
        assert np.linalg.norm(baseline_term) < 1e-12
        est = np.zeros(2)
        for h in range(2):
            for a in range(2):
                est += p_h[h] * pi[a] * grad_log_pi[a] * (G[h, a] - b[h])
        np.testing.assert_allclose(est, true_grad, atol=1e-12)

    # An ACTION-DEPENDENT baseline is the actual invalid case: b(h,a)=G(h,a)
    # makes the estimator identically zero although the true gradient is not.
    est_wrong = np.zeros(2)
    for h in range(2):
        for a in range(2):
            est_wrong += p_h[h] * pi[a] * grad_log_pi[a] * (G[h, a] - G[h, a])
    assert np.linalg.norm(est_wrong) < 1e-12
    assert np.linalg.norm(est_wrong - true_grad) > 1e-3


# ---------------------------------------------------------------------------
# 2. QRE fixed point and annealing
# ---------------------------------------------------------------------------


def _loss_fixed_point(alpha: float, beta: float, advantages: tuple[float, float], rho: float = 0.5):
    """Optimize the actual V6 policy loss for a one-state two-action bandit.

    The two-sample batch uses advantages ``2 * pi_a * A_a`` so the sample average
    equals the expected policy-gradient term ``sum_a pi_a A_a``.  ``old_log_probs``
    is stopped (as in a real rollout), so the PPO ratio is 1 at each on-policy step.
    """
    cfg = RNaDConfig(
        alpha_rnad=alpha,
        entropy_coef=beta,
        shield_lambda_start=0.0,
        shield_lambda_end=0.0,
    )
    A = jnp.asarray(advantages, dtype=jnp.float32)
    rho_v = jnp.array([rho, 1.0 - rho], dtype=jnp.float32)
    legal = jnp.zeros((2, 87), dtype=jnp.bool_).at[:, :2].set(True)
    actions = jnp.array([0, 1], dtype=jnp.int32)
    log_rho = jnp.zeros((2, 87), dtype=jnp.float32).at[:, :2].set(jnp.log(rho_v))
    bc_logits = log_rho

    def make_logits(z):
        row = jnp.zeros((87,), dtype=jnp.float32).at[:2].set(z)
        return jnp.stack([row, row], axis=0)

    def loss_fn(z):
        logits = make_logits(z)
        lp = jax.nn.log_softmax(z)
        pi = jnp.exp(lp)
        adv = 2.0 * pi * A
        loss, _ = compute_policy_loss_v6(
            logits=logits,
            actions=actions,
            old_log_probs=jax.lax.stop_gradient(lp),
            advantages_scaled=adv,
            log_rho=log_rho,
            bc_logits=bc_logits,
            legal_mask=legal,
            learning_seat_mask=jnp.ones((2,), dtype=jnp.bool_),
            cfg=cfg,
            shield_lambda=0.0,
            alpha_rnad=alpha,
            entropy_coef=beta,
        )
        return loss

    z = jnp.array([0.0, 0.0], dtype=jnp.float32)
    lr = 0.1
    grad_fn = jax.jit(jax.grad(loss_fn))
    for _ in range(1500):
        z = z - lr * grad_fn(z)
    return np.asarray(jax.nn.softmax(z)), np.asarray(z)


@pytest.mark.parametrize(
    "alpha,beta,adv",
    [(0.2, 0.2, (0.5, 0.0)), (0.1, 0.3, (0.8, -0.2))],
)
def test_policy_loss_fixed_point_matches_qre_formula(alpha, beta, adv):
    pi, _ = _loss_fixed_point(alpha, beta, adv)
    rho = np.array([0.5, 0.5])
    A = np.asarray(adv)
    w = rho ** (alpha / (alpha + beta)) * np.exp(A / (alpha + beta))
    w = w / w.sum()
    np.testing.assert_allclose(pi, w, atol=2e-4)
    # QRE = Nash when the temperature is zero: with the same advantages, the
    # closed-form limit is the pure best response.
    assert int(np.argmax(w)) == int(np.argmax(A))


def test_annealing_sharpens_toward_best_response():
    A = np.array([0.01, 0.0])
    rho = np.array([0.5, 0.5])
    pis = []
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        a = max(linear_schedule(0.12, 0.0, p), 1e-6)
        b = max(linear_schedule(0.002, 0.0, p), 1e-6)
        log_w = (a / (a + b)) * np.log(rho) + A / (a + b)
        log_w = log_w - log_w.max()
        w = np.exp(log_w)
        pis.append(float((w / w.sum())[0]))
    assert all(pis[i] <= pis[i + 1] + 1e-9 for i in range(len(pis) - 1))
    assert pis[0] < 0.7
    assert pis[-1] > 0.999


# ---------------------------------------------------------------------------
# 3. PSRO gain: new best response, not the LP duality gap
# ---------------------------------------------------------------------------


def test_lp_internal_br_gain_is_not_a_convergence_signal():
    """The exact LP over {rock} reports br_gain 0 even though paper gains 1."""
    M = np.zeros((1, 1), dtype=np.float64)
    meta = solve_zero_sum(M, use_lp=True)
    assert meta["br_gain"] == pytest.approx(0.0, abs=1e-12)
    # A new row (paper) evaluated against nu=[1,0,0] on the full RPS game:
    new_row = np.array([RPS[1, 0]], dtype=np.float64)  # only the {rock} column
    out = br_gains(M, meta, new_row=new_row)
    assert out["row_gain"] == pytest.approx(1.0)
    # In the full population {rock}(row) x {rock}(col), the new column paper
    # lowers the candidate's payoff from 0 to -1, i.e. a column gain of 1.
    out_col = br_gains(M, meta, new_col=np.array([RPS[0, 1]], dtype=np.float64))
    assert out_col["col_gain"] == pytest.approx(1.0)


def _exact_double_oracle(A: np.ndarray, rows, cols, max_iters: int = 10):
    rows = list(rows)
    cols = list(cols)
    history = []
    for _ in range(max_iters):
        M = A[np.ix_(rows, cols)]
        meta = solve_zero_sum(M)
        # Row BR over ALL pure rows; column BR over ALL pure columns.
        row_payoffs = A[:, cols] @ meta["nu"]
        br_row = int(np.argmax(row_payoffs))
        row_gain = max(float(row_payoffs[br_row] - meta["value"]), 0.0)
        col_payoffs = meta["mu"] @ A[rows, :]
        br_col = int(np.argmin(col_payoffs))
        col_gain = max(float(meta["value"] - col_payoffs[br_col]), 0.0)
        history.append(
            {
                "value": float(meta["value"]),
                "row_gain": float(row_gain),
                "col_gain": float(col_gain),
                "gain": float(max(row_gain, col_gain)),
                "rows": list(rows),
                "cols": list(cols),
            }
        )
        added = False
        if br_row not in rows:
            rows.append(br_row)
            added = True
        if br_col not in cols:
            cols.append(br_col)
            added = True
        if not added:
            break
    return history


@pytest.mark.parametrize(
    "A",
    [RPS, np.array([[0.0, -1.0], [1.0, 0.0]])],
)
def test_exact_double_oracle_reaches_zero_exploitability(A):
    hist = _exact_double_oracle(A, rows=[0], cols=[0])
    gains = [h["gain"] for h in hist]
    assert gains[0] > 0.0
    assert gains[-1] == pytest.approx(0.0, abs=1e-9)
    assert all(gains[i] >= gains[i + 1] - 1e-12 for i in range(len(gains) - 1))
    final = hist[-1]
    M = A[np.ix_(final["rows"], final["cols"])]
    meta = solve_zero_sum(M)
    assert meta["value"] == pytest.approx(0.0, abs=1e-9)
    assert meta["exploit"] == pytest.approx(0.0, abs=1e-9)


def test_bootstrap_new_row_gain_ci_and_paired_walls():
    rng = np.random.default_rng(0)
    W = 128
    Mw = np.zeros((W, 1, 1), dtype=np.float64)
    new_row_w = 0.5 + rng.normal(0.0, 0.1, size=(W, 1))
    out = bootstrap_br_gains(Mw, new_row_per_wall=new_row_w, n_boot=500, seed=1)
    assert out["point"]["row_gain"] == pytest.approx(float(new_row_w.mean()), abs=1e-12)
    assert out["row_gain_ci"][0] > 0.0
    assert out["gain_ci"][0] > 0.0

    new_col_w = -0.5 + rng.normal(0.0, 0.1, size=(W, 1))
    out2 = bootstrap_br_gains(Mw, new_col_per_wall=new_col_w, n_boot=500, seed=2)
    assert out2["point"]["col_gain"] == pytest.approx(0.5, abs=0.05)
    assert out2["col_gain_ci"][0] > 0.0


# ---------------------------------------------------------------------------
# 4. Truncation must not become a false terminal rank
# ---------------------------------------------------------------------------


def test_truncated_state_uses_current_value_not_terminal_rank():
    B, T = 1, 7
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    # Distinct doubly-stochastic values so a false terminal is detectable.
    v_seq = log_sinkhorn_4x4(jax.random.normal(k1, (B, T, 4, 4)), num_iters=20)
    v_boot = log_sinkhorn_4x4(jax.random.normal(k2, (B, 4, 4)), num_iters=20)
    grp_next = log_sinkhorn_4x4(jax.random.normal(k3, (B, T, 4, 4)), num_iters=20)
    term = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, None], (B, T, 4, 4))

    # t=4 is a truncated (non-terminated) episode end; t=6 is a true terminal.
    done = jnp.zeros((B, T), dtype=jnp.bool_).at[:, 4].set(True).at[:, 6].set(True)
    terminated = jnp.zeros((B, T), dtype=jnp.bool_).at[:, 6].set(True)
    truncated = jnp.zeros((B, T), dtype=jnp.bool_).at[:, 4].set(True)
    round_ended = jnp.zeros((B, T), dtype=jnp.bool_).at[:, 2].set(True).at[:, 4].set(True).at[:, 6].set(True)

    out = calculate_dual_rate_simplex_td_lambda(
        v_seq,
        v_boot,
        grp_next,
        term,
        done,
        round_ended,
        lambda_intra=1.0,
        lambda_inter=0.0,
        terminated=terminated,
        truncated=truncated,
    )
    # Truncation: current value, not the current-score terminal matrix.
    np.testing.assert_allclose(np.asarray(out[:, 4]), np.asarray(v_seq[:, 4]), atol=1e-6)
    assert float(jnp.max(jnp.abs(out[:, 4] - term[:, 4]))) > 1e-3
    # The preceding intra-round step inherits the truncation value.
    np.testing.assert_allclose(np.asarray(out[:, 3]), np.asarray(out[:, 4]), atol=1e-6)
    # True terminal is exact.
    np.testing.assert_allclose(np.asarray(out[:, 6]), np.asarray(term[:, 6]), atol=1e-6)
    # Round-end t=2 bootstraps from grp_next(s_{t+1}); t=0,1 inherit it.
    np.testing.assert_allclose(np.asarray(out[:, 2]), np.asarray(grp_next[:, 2]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(out[:, 0]), np.asarray(out[:, 2]), atol=1e-6)
    assert float(compute_birkhoff_error(out)) < 1e-5

    # Without the truncated mask, the legacy behavior labels t=4 as terminal;
    # this is exactly the bug the mask prevents.
    legacy = calculate_dual_rate_simplex_td_lambda(
        v_seq,
        v_boot,
        grp_next,
        term,
        done,
        round_ended,
        lambda_intra=1.0,
        lambda_inter=0.0,
    )
    np.testing.assert_allclose(np.asarray(legacy[:, 4]), np.asarray(term[:, 4]), atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Column-BR role algebra: the three learning seats are exactly -candidate
# ---------------------------------------------------------------------------


def test_7d_three_learning_seats_sum_to_negative_candidate():
    """For a homogeneous 7d table, sum over 4 seats of E[P_rank * w] = 0.

    A Birkhoff rank matrix has unit column sums; 7d w is zero-sum.  Therefore
    the column-BR objective (three opponent seats) is exactly the negative of
    the frozen candidate's utility, not an independent objective.  This is the
    mathematical check behind ``psro_column_br``'s role wiring.
    """
    from mahjong_rl.algo.utility import (
        HOUOU_7D,
        make_homogeneous_table,
        rotate_utility_matrix_ego,
    )

    k1, k2 = jax.random.split(jax.random.PRNGKey(7), 2)
    P_target = log_sinkhorn_4x4(jax.random.normal(k1, (4, 4)), num_iters=20)
    P_cur = log_sinkhorn_4x4(jax.random.normal(k2, (4, 4)), num_iters=20)
    w_abs = make_homogeneous_table(HOUOU_7D.w)
    w_ego = rotate_utility_matrix_ego(w_abs, jnp.array(0, dtype=jnp.int32))
    delta = jnp.sum((P_target - P_cur)[None, :, :] * w_ego[:, None, :], axis=-1)[0]
    # sum_seat E[P[seat] * w] == 0, so the three non-candidate rows are -candidate.
    assert abs(float(jnp.sum(delta))) < 1e-5
    assert abs(float(delta[0] + jnp.sum(delta[1:]))) < 1e-5
    assert abs(float(delta[0])) > 1e-4
    # A homogeneous 7d table has the same utility vector in every ego row.
    np.testing.assert_allclose(
        np.asarray(w_ego),
        np.broadcast_to(np.asarray(HOUOU_7D.w), (4, 4)),
        atol=1e-6,
    )


def test_policy_loss_three_learning_seats_exclude_candidate():
    """The shared policy gradient is the mean of the 3 active seats only.

    ``compute_policy_loss_v6`` receives a 4-row batch (one row per seat) with a
    column-BR mask ``[False, True, True, True]``.  Its gradient must equal the
    manual mean of the three active rows' PPO gradients; the candidate row's
    large advantage must contribute nothing.
    """
    cfg = RNaDConfig(
        alpha_rnad=0.0,
        entropy_coef=0.0,
        shield_lambda_start=0.0,
        shield_lambda_end=0.0,
    )
    legal = jnp.zeros((4, 87), dtype=jnp.bool_).at[:, :2].set(True)
    actions = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    adv = jnp.array([9.0, 1.0, 2.0, 3.0], dtype=jnp.float32)
    mask = jnp.array([False, True, True, True])
    log_rho = jnp.zeros((4, 87), dtype=jnp.float32)

    def make_logits(z):
        row = jnp.zeros((87,), dtype=jnp.float32).at[:2].set(z)
        return jnp.stack([row] * 4, axis=0)

    def loss(z):
        lp = jax.nn.log_softmax(z)
        return compute_policy_loss_v6(
            logits=make_logits(z),
            actions=actions,
            old_log_probs=jax.lax.stop_gradient(lp[actions]),
            advantages_scaled=adv,
            log_rho=log_rho,
            bc_logits=log_rho,
            legal_mask=legal,
            learning_seat_mask=mask,
            cfg=cfg,
            shield_lambda=0.0,
            alpha_rnad=0.0,
            entropy_coef=0.0,
        )[0]

    z = jnp.array([0.3, -0.2], dtype=jnp.float32)
    g = jax.grad(loss)(z)
    pi = jax.nn.softmax(z)
    p0, p1 = pi[0], pi[1]
    # Softmax logit gradients: d log pi0 = [p1, -p1]; d log pi1 = [-p0, p0].
    g0 = jnp.array([p1, -p1])
    g1 = jnp.array([-p0, p0])
    manual3 = -(adv[1] * g1 + adv[2] * g0 + adv[3] * g1) / 3.0
    manual4 = -(adv[0] * g0 + adv[1] * g1 + adv[2] * g0 + adv[3] * g1) / 4.0
    np.testing.assert_allclose(np.asarray(g), np.asarray(manual3), atol=1e-5)
    assert float(jnp.max(jnp.abs(g - manual4))) > 1e-3


def test_done_without_truncated_mask_does_not_leak_next_episode():
    """Mixed legacy convention: done with terminated only must stop at v_curr.

    Without an explicit truncated mask, a done (truncated) step would otherwise
    take the round-end GRP branch and leak the reset/next episode value.
    """
    B, T = 1, 6
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(11), 3)
    v_seq = log_sinkhorn_4x4(jax.random.normal(k1, (B, T, 4, 4)), num_iters=20)
    v_boot = log_sinkhorn_4x4(jax.random.normal(k2, (B, 4, 4)), num_iters=20)
    grp_next = log_sinkhorn_4x4(jax.random.normal(k3, (B, T, 4, 4)), num_iters=20)
    term = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None, None], (B, T, 4, 4))
    # t=4 is a done/truncated step but only t=5 is explicitly terminated.
    done = jnp.zeros((B, T), dtype=jnp.bool_).at[:, 4].set(True)
    terminated = jnp.zeros((B, T), dtype=jnp.bool_).at[:, 5].set(True)
    round_ended = jnp.zeros((B, T), dtype=jnp.bool_).at[:, 4].set(True)
    out = calculate_dual_rate_simplex_td_lambda(
        v_seq,
        v_boot,
        grp_next,
        term,
        done,
        round_ended,
        lambda_intra=1.0,
        lambda_inter=0.0,
        terminated=terminated,
    )
    # Must not take grp_next at the done (non-terminated) step.
    np.testing.assert_allclose(np.asarray(out[:, 4]), np.asarray(v_seq[:, 4]), atol=1e-6)
    assert float(jnp.max(jnp.abs(out[:, 4] - grp_next[:, 4]))) > 1e-3
    # The explicit terminal remains exact.
    np.testing.assert_allclose(np.asarray(out[:, 5]), np.asarray(term[:, 5]), atol=1e-6)
