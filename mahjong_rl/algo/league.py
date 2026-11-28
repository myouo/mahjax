"""Policy population, table-type zero-sum meta-game, and PSRO helpers.

Mathematical scope
------------------
For a *fixed common rule* (all four seats use the same ``w``), 4-player riichi is
constant-sum; centering the utility makes it zero-sum.  For a table-type profile where
the three opponents are three copies of one policy ``pi_j``, the candidate's payoff is
``M[i,j] = E[u(pi_i; pi_j, pi_j, pi_j)]`` and the opponent coalition's total is
``-M[i,j]``.  The table-type meta-game is therefore a **two-player zero-sum matrix game**:

    v = max_mu min_nu mu^T M nu

The PSRO loop trains a best response to the opponent meta-strategy ``nu`` and adds it to
the population.  This is an epsilon-Nash of the *restricted coalitional game*, not a
Nash equilibrium of the full four-player game.  ``BR_row - v`` and
``BR_row - BR_col`` are empirical lower bounds (the max is over the population), and
must be reported with a bootstrap CI.  A full independent-per-seat game is a 4-player
general-sum meta-game; its K^4 joint-profile CCE is out of scope here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # scipy is available in the training environment; the fallback keeps tests portable
    from scipy.optimize import linprog as _linprog
except Exception:  # pragma: no cover
    _linprog = None


@dataclass
class LeagueMember:
    """One frozen policy in the league.

    ``params`` / ``belief_params`` are host (NumPy) PyTrees so the league does not hold
    GPU memory. ``rule`` is the common rule name for the table-type meta-game.
    """

    tag: str
    params: Any
    belief_params: Any = None
    rule: str = "7d"
    update: int = 0
    stats: Dict[str, float] = field(default_factory=dict)


class Population:
    """A small ordered population of frozen league members."""

    def __init__(self, members: Optional[Sequence[LeagueMember]] = None, max_size: int = 16):
        self.members: List[LeagueMember] = list(members or [])
        self.max_size = max(1, int(max_size))

    def __len__(self) -> int:
        return len(self.members)

    def add(self, member: LeagueMember) -> int:
        self.members.append(member)
        while len(self.members) > self.max_size:
            self.members.pop(0)
        return len(self.members) - 1

    def sample(self, meta_strategy: np.ndarray, rng: np.random.Generator) -> int:
        p = np.asarray(meta_strategy, dtype=np.float64).reshape(-1)
        if p.size != len(self.members):
            raise ValueError(f"meta_strategy has {p.size} entries for {len(self.members)} members")
        p = np.clip(p, 0.0, None)
        total = p.sum()
        if total <= 0.0:
            p = np.full((p.size,), 1.0 / max(p.size, 1))
        else:
            p = p / total
        return int(rng.choice(p.size, p=p))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "members": [
                {
                    "tag": m.tag,
                    "params": m.params,
                    "belief_params": m.belief_params,
                    "rule": m.rule,
                    "update": m.update,
                    "stats": dict(m.stats),
                }
                for m in self.members
            ],
            "max_size": self.max_size,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Population":
        members = [
            LeagueMember(
                tag=x["tag"],
                params=x["params"],
                belief_params=x.get("belief_params"),
                rule=x.get("rule", "7d"),
                update=int(x.get("update", 0)),
                stats=dict(x.get("stats", {})),
            )
            for x in d.get("members", [])
        ]
        return cls(members, max_size=int(d.get("max_size", 16)))


def _solve_row_lp(M: np.ndarray) -> Tuple[np.ndarray, float]:
    """Solve max_mu v s.t. M^T mu >= v, sum(mu)=1, mu>=0."""
    K = M.shape[0]
    c = np.zeros(K + 1, dtype=np.float64)
    c[-1] = -1.0
    # -M^T mu + v <= 0
    A_ub = np.concatenate([-M.T, np.ones((K, 1))], axis=1)
    b_ub = np.zeros(K, dtype=np.float64)
    A_eq = np.zeros((1, K + 1), dtype=np.float64)
    A_eq[0, :K] = 1.0
    b_eq = np.array([1.0])
    bounds = [(0.0, None)] * K + [(None, None)]
    res = _linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"zero-sum row LP failed: {res.message}")
    mu = np.clip(np.asarray(res.x[:K], dtype=np.float64), 0.0, None)
    mu /= max(mu.sum(), 1e-12)
    return mu, float(res.x[K])


def _solve_col_lp(M: np.ndarray) -> Tuple[np.ndarray, float]:
    """Solve min_nu v s.t. M nu <= v, sum(nu)=1, nu>=0."""
    K = M.shape[1]
    c = np.zeros(K + 1, dtype=np.float64)
    c[-1] = 1.0
    A_ub = np.concatenate([M, -np.ones((M.shape[0], 1))], axis=1)
    b_ub = np.zeros(M.shape[0], dtype=np.float64)
    A_eq = np.zeros((1, K + 1), dtype=np.float64)
    A_eq[0, :K] = 1.0
    b_eq = np.array([1.0])
    bounds = [(0.0, None)] * K + [(None, None)]
    res = _linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"zero-sum column LP failed: {res.message}")
    nu = np.clip(np.asarray(res.x[:K], dtype=np.float64), 0.0, None)
    nu /= max(nu.sum(), 1e-12)
    return nu, float(res.x[K])


def fictitious_play(M: np.ndarray, iterations: int = 100000) -> Tuple[np.ndarray, np.ndarray, float]:
    """Average-strategy fictitious play for a zero-sum matrix game (NumPy fallback)."""
    M = np.asarray(M, dtype=np.float64)
    K, L = M.shape
    row_counts = np.ones(K, dtype=np.float64)
    col_counts = np.ones(L, dtype=np.float64)
    for _ in range(int(iterations)):
        mu = row_counts / row_counts.sum()
        nu = col_counts / col_counts.sum()
        row_br = int(np.argmax(M @ nu))
        col_br = int(np.argmin(mu @ M))
        row_counts[row_br] += 1.0
        col_counts[col_br] += 1.0
    mu = row_counts / row_counts.sum()
    nu = col_counts / col_counts.sum()
    return mu, nu, float(mu @ M @ nu)


def solve_zero_sum(M: np.ndarray, use_lp: bool = True) -> Dict[str, Any]:
    """Return ``{mu, nu, value, br_row, br_col, exploit, br_gain}`` for a zero-sum M.

    Important interpretation: when the LP is solved over the **full** population matrix,
    ``br_row``/``br_col`` are the population's best responses and ``exploit``/``br_gain``
    are (numerically) zero by LP optimality. They are solver sanity checks, **not** the
    PSRO convergence measure. A PSRO best response is a *new* policy outside the
    population; its gain must be evaluated separately with :func:`br_gains` /
    :func:`bootstrap_br_gains`.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError(f"M must be 2-D, got {M.shape}")
    if use_lp and _linprog is not None:
        mu, v_row = _solve_row_lp(M)
        nu, v_col = _solve_col_lp(M)
        value = 0.5 * (v_row + v_col)
    else:
        mu, nu, value = fictitious_play(M)
    br_row = float(np.max(M @ nu))
    br_col = float(np.min(mu @ M))
    return {
        "mu": mu,
        "nu": nu,
        "value": float(value),
        "br_row": br_row,
        "br_col": br_col,
        "exploit": float(max(br_row - br_col, 0.0)),
        "br_gain": float(max(br_row - value, 0.0)),
    }


def br_gains(
    M: np.ndarray,
    meta: Optional[Dict[str, Any]] = None,
    new_row: Optional[np.ndarray] = None,
    new_col: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Best-response gains of *new* strategies outside the current population.

    Parameters
    ----------
    M : ``(K, K)`` table-type payoff matrix for the current population.
    meta : optional output of :func:`solve_zero_sum`; recomputed if omitted.
    new_row : optional ``(K,)`` payoff of a new candidate/candidate-mixture row:
        ``new_row[j] = u(new_candidate; pi_j, pi_j, pi_j)``.
    new_col : optional ``(K,)`` *candidate* payoff when the new opponent column is
        used: ``new_col[i] = u(pi_i; new_opponent, new_opponent, new_opponent)``.
        The column player's own payoff is ``-new_col``.

    Returns
    -------
    dict with
      - ``value`` : meta-game value ``max_mu min_nu mu^T M nu``;
      - ``row_gain`` : ``max(0, new_row @ nu - value)`` (candidate's improvement);
      - ``col_gain`` : ``max(0, value - mu @ new_col)`` (opponent's improvement);
      - ``gain`` : ``max(row_gain, col_gain)`` (the meta-game exploitability of the
        current profile w.r.t. the two new pure strategies).
    """
    M = np.asarray(M, dtype=np.float64)
    out = solve_zero_sum(M) if meta is None else meta
    value = float(out["value"])
    mu = np.asarray(out["mu"], dtype=np.float64)
    nu = np.asarray(out["nu"], dtype=np.float64)
    row_gain = 0.0
    col_gain = 0.0
    if new_row is not None:
        row_gain = max(float(np.dot(np.asarray(new_row, dtype=np.float64), nu)) - value, 0.0)
    if new_col is not None:
        col_gain = max(value - float(np.dot(mu, np.asarray(new_col, dtype=np.float64))), 0.0)
    return {
        "value": value,
        "row_gain": float(row_gain),
        "col_gain": float(col_gain),
        "gain": float(max(row_gain, col_gain)),
    }


def bootstrap_br_gains(
    M_per_wall: np.ndarray,
    new_row_per_wall: Optional[np.ndarray] = None,
    new_col_per_wall: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    use_lp: bool = True,
) -> Dict[str, Any]:
    """Paired wall bootstrap for the **new** row/column best-response gains.

    ``M_per_wall`` is ``(W, K, K)``; ``new_row_per_wall`` is ``(W, K)``;
    ``new_col_per_wall`` is ``(W, K)``. The same wall resample is used for every array
    (common random numbers), so the gain CI reflects the evaluation noise on the same
    walls. The point/CI are conditional on the current population; a CI containing 0
    means "the new BR is not distinguishable from the meta-value on these walls".
    """
    Mw = np.asarray(M_per_wall, dtype=np.float64)
    if Mw.ndim != 3 or Mw.shape[1] != Mw.shape[2]:
        raise ValueError(f"M_per_wall must be (W,K,K), got {Mw.shape}")
    W, K, _ = Mw.shape
    row_w = None if new_row_per_wall is None else np.asarray(new_row_per_wall, dtype=np.float64)
    col_w = None if new_col_per_wall is None else np.asarray(new_col_per_wall, dtype=np.float64)
    if row_w is not None and row_w.shape != (W, K):
        raise ValueError(f"new_row_per_wall must be (W,K)={(W, K)}, got {row_w.shape}")
    if col_w is not None and col_w.shape != (W, K):
        raise ValueError(f"new_col_per_wall must be (W,K)={(W, K)}, got {col_w.shape}")

    point_meta = solve_zero_sum(Mw.mean(axis=0), use_lp=use_lp)
    point = br_gains(
        Mw.mean(axis=0),
        point_meta,
        None if row_w is None else row_w.mean(axis=0),
        None if col_w is None else col_w.mean(axis=0),
    )
    rng = np.random.default_rng(int(seed))
    gains, row_gains, col_gains, vals = [], [], [], []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, W, size=W)
        M_b = Mw[idx].mean(axis=0)
        meta_b = solve_zero_sum(M_b, use_lp=use_lp)
        out = br_gains(
            M_b,
            meta_b,
            None if row_w is None else row_w[idx].mean(axis=0),
            None if col_w is None else col_w[idx].mean(axis=0),
        )
        vals.append(out["value"])
        row_gains.append(out["row_gain"])
        col_gains.append(out["col_gain"])
        gains.append(out["gain"])

    def ci(x):
        x = np.asarray(x, dtype=np.float64)
        return float(np.quantile(x, alpha / 2.0)), float(np.quantile(x, 1.0 - alpha / 2.0))

    return {
        "point": point,
        "gain_ci": ci(gains),
        "row_gain_ci": ci(row_gains),
        "col_gain_ci": ci(col_gains),
        "value_ci": ci(vals),
        "gain_samples": np.asarray(gains),
        "row_gain_samples": np.asarray(row_gains),
        "col_gain_samples": np.asarray(col_gains),
    }


def build_payoff_matrix(
    pop: Population,
    cell_fn: Callable[[LeagueMember, LeagueMember], float],
) -> np.ndarray:
    """K x K table-type payoff matrix; ``cell_fn(candidate, opponent) -> centered utility``."""
    K = len(pop)
    M = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(K):
            M[i, j] = float(cell_fn(pop.members[i], pop.members[j]))
    return M


def bootstrap_meta(
    M_per_wall: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    use_lp: bool = True,
) -> Dict[str, Any]:
    """Cluster bootstrap over walls for the meta-game value / exploitability.

    ``M_per_wall`` is ``(W, K, K)``. The same wall resample is used for all cells
    (common random numbers); this gives a CI for the *estimate*, not a full-game bound.
    """
    Mw = np.asarray(M_per_wall, dtype=np.float64)
    if Mw.ndim != 3 or Mw.shape[1] != Mw.shape[2]:
        raise ValueError(f"M_per_wall must be (W,K,K), got {Mw.shape}")
    W, K, _ = Mw.shape
    rng = np.random.default_rng(int(seed))
    point = solve_zero_sum(Mw.mean(axis=0), use_lp=use_lp)
    vals, exploits, gains = [], [], []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, W, size=W)
        out = solve_zero_sum(Mw[idx].mean(axis=0), use_lp=use_lp)
        vals.append(out["value"])
        exploits.append(out["exploit"])
        gains.append(out["br_gain"])

    def ci(x):
        x = np.asarray(x)
        return float(np.quantile(x, alpha / 2.0)), float(np.quantile(x, 1.0 - alpha / 2.0))

    return {
        "point": point,
        "value_ci": ci(vals),
        "exploit_ci": ci(exploits),
        "br_gain_ci": ci(gains),
        "value_samples": np.asarray(vals),
        "exploit_samples": np.asarray(exploits),
        "br_gain_samples": np.asarray(gains),
    }


def psro_step(
    M: np.ndarray,
    pop: Population,
    br_fn: Callable[[np.ndarray], LeagueMember],
    rng: np.random.Generator,
    smoothing: float = 0.1,
) -> Dict[str, Any]:
    """One PSRO step: solve the meta-game, train/obtain a BR to a smoothed ``nu``.

    ``br_fn(nu_smoothed)`` returns a new ``LeagueMember`` trained against the opponent
    mixture. The caller is responsible for extending ``M`` with the new column/row
    (via ``cell_fn``) and for evaluating the BR on held-out meta-validation walls.
    """
    out = solve_zero_sum(M)
    nu = np.asarray(out["nu"], dtype=np.float64)
    K = len(pop)
    nu_smooth = (1.0 - float(smoothing)) * nu + float(smoothing) / max(K, 1)
    new_member = br_fn(nu_smooth)
    return {"meta": out, "nu_smooth": nu_smooth, "new_member": new_member}


__all__ = [
    "LeagueMember",
    "Population",
    "build_payoff_matrix",
    "solve_zero_sum",
    "fictitious_play",
    "bootstrap_meta",
    "br_gains",
    "bootstrap_br_gains",
    "psro_step",
]
