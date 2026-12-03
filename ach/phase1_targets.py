"""Complete-game rank targets and independently evaluated macro mixture diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

CRITIC_CACHE_KEYS = (
    "critic_student_input",
    "critic_h_pub",
    "critic_h_spatial",
    "critic_public_spatial",
    "priv_opp_hands",
    "priv_opp_red",
    "priv_live_wall",
    "opp_tenpai",
)


class CriticReservoir:
    """Uniform bounded decision sample; never round cached fp32 activations.

    Assign an independent continuous random priority to every valid decision and
    retain the largest K. Existing slots stay in place, avoiding gigabyte-sized
    copies when the next trajectory chunk arrives. Labels are attached only after
    every source game finishes, including games longer than the sample buffer.
    """

    def __init__(self, capacity: int, seed: int):
        if capacity <= 0:
            raise ValueError("Critic reservoir capacity must be positive")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.priority = np.full(capacity, -np.inf)
        self.times = np.zeros(capacity, np.int32)
        self.games = np.zeros(capacity, np.int32)
        self.arrays: dict[str, np.ndarray] = {}

    def add(self, chunk, time_offset, game_offset, actual_games):
        valid = np.asarray(chunk["valid_step"])[:, :actual_games] & np.asarray(chunk["nontrivial"])[:, :actual_games]
        times, games = np.nonzero(valid)
        priority = self.rng.random(len(times))
        combined = np.concatenate([self.priority, priority])
        keep = np.argpartition(combined, -self.capacity)[-self.capacity :]
        old_kept = keep[keep < self.capacity]
        new_kept = keep[keep >= self.capacity] - self.capacity
        free = np.setdiff1d(np.arange(self.capacity), old_kept, assume_unique=True)[: len(new_kept)]
        if not len(free):
            return
        for key in CRITIC_CACHE_KEYS:
            x = np.asarray(chunk[key])
            if key not in self.arrays:
                self.arrays[key] = np.empty((self.capacity,) + x.shape[2:], x.dtype)
            self.arrays[key][free] = x[times[new_kept], games[new_kept]]
        self.times[free] = times[new_kept] + time_offset
        self.games[free] = games[new_kept] + game_offset
        self.priority[free] = priority[new_kept]

    def sample(self):
        selected = np.flatnonzero(np.isfinite(self.priority))
        # When full, return the existing arrays without copying their payload.
        arrays = self.arrays if len(selected) == self.capacity else {k: v[selected] for k, v in self.arrays.items()}
        return arrays, self.times[selected], self.games[selected]


def complete_rank_labels(trajectory: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """All-seat one-hot labels for every actual decision in complete, single games.

    Completed lanes are held until all lanes finish. Padding is masked, never
    treated as an extra decision and never used to select shorter games.
    """
    cp = np.asarray(trajectory["current_player"], np.int32)
    done = np.asarray(trajectory["done_hanchan"], bool)
    valid = np.asarray(trajectory["valid_step"], bool)
    if np.any(np.asarray(trajectory.get("truncated", False))) or trajectory.get("timed_out_games", 0):
        raise ValueError("Complete rank targets require zero truncations/timeouts")
    if np.any(done.sum(axis=0) != 1):
        raise ValueError("Each training lane must contain exactly one completed hanchan")
    terminal_oh = np.asarray(trajectory["final_rank_all_oh"])[done]
    if (
        not np.all((terminal_oh == 0) | (terminal_oh == 1))
        or not np.all(terminal_oh.sum(axis=-1) == 1)
        or not np.all(terminal_oh.sum(axis=-2) == 1)
    ):
        raise ValueError("Terminal rank labels must be one-hot permutations of the four ranks")
    ranks = np.argmax(trajectory["final_rank_all_oh"], axis=-1)
    all_labels = np.zeros(cp.shape + (4, 4), np.float32)
    carry = np.zeros((cp.shape[1], 4, 4), np.float32)
    for t in range(len(cp) - 1, -1, -1):
        carry = np.where(done[t, :, None, None], np.eye(4, dtype=np.float32)[ranks[t]], carry)
        all_labels[t] = carry
    if not np.allclose(all_labels[valid].sum(axis=-1), 1):
        raise ValueError("Missing terminal labels in a complete training game")
    return all_labels, valid


def complete_value_targets(
    trajectory: dict[str, Any],
    *,
    alpha_scale: float,
    terminal_weight: float,
    alpha_east: float = 0.3,
    alpha_south13: float = 0.15,
) -> np.ndarray:
    """Terminal-supervised targets; optional macro shrinkage uses no teacher self-targets.

    Carry the first future post-kyoku macro distribution to preceding decisions,
    resetting at every true terminal. With terminal_weight=.75, scheduled .30
    shrinkage contributes at most .075 and never replaces the real label.
    """
    if not 0 <= alpha_scale <= 1 or not 0 <= terminal_weight <= 1:
        raise ValueError("Target convex weights must be in [0, 1]")
    labels, _ = complete_rank_labels(trajectory)
    cp = np.asarray(trajectory["current_player"], np.int32)
    done = np.asarray(trajectory["done_hanchan"], bool)
    boundary = np.asarray(trajectory["done_kyoku"], bool)
    rn = np.asarray(trajectory["round_num"], np.int32)
    phi = np.asarray(trajectory["macro_phi_all"], np.float32)
    carry = np.full(labels.shape[1:], 0.25, np.float32)
    result = np.zeros(cp.shape + (4,), np.float32)
    for t in range(len(cp) - 1, -1, -1):
        a = np.where(rn[t] < 4, alpha_east, np.where(rn[t] < 7, alpha_south13, 0))
        a = a.astype(np.float32) * np.float32(alpha_scale * (1 - terminal_weight))
        blended = (1 - a[:, None, None]) * labels[t] + a[:, None, None] * phi[t]
        carry = np.where(done[t, :, None, None], labels[t], np.where(boundary[t, :, None, None], blended, carry))
        result[t] = carry[np.arange(len(cp[t])), cp[t]]
    return result


def cross_game_macro_probe(trajectory: dict[str, Any], *, seed: int = 404) -> dict[str, float]:
    """Compare macro predictions with a reference fitted on OTHER hanchans.

    Both predictions are scored against the same held-out actual label. Neither
    prediction contains that label. Coarse bins are a diagnostic, not a claim of
    a sufficient statistic or an information-theoretic variance proof.
    """
    labels, valid = complete_rank_labels(trajectory)
    opening = valid & np.asarray(trajectory["opening_step"], bool)
    t, game = np.nonzero(opening)
    features = np.asarray(trajectory["macro_table_before"])[t, game].reshape(-1, 12)
    y = labels[t, game].reshape(-1, 4)
    game = np.repeat(game, 4)
    if len(y) == 0:
        return {"macro_cross_game_brier_regression": float("nan"), "macro_cross_game_pairs": 0.0}
    import jax.numpy as jnp

    from ach.phase1_macro_phi import predict_macro_phi_probs

    p = np.asarray(
        predict_macro_phi_probs(trajectory["macro_params"], jnp.asarray(features), trajectory["macro_config"])
    )
    rn = np.rint(features[:, 6] * 7).astype(int)
    rank = np.rint(features[:, 9] * 3).astype(int)
    gap = features[:, :1] - features[:, 1:4]
    # Match round, current rank and quantized nearest gaps; require other games.
    keys = np.column_stack([rn, rank, np.rint(np.min(gap, axis=1) / 0.4), np.rint(np.max(gap, axis=1) / 0.4)])
    _, groups = np.unique(keys, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    regressions: dict[int, list[float]] = {}
    for group in np.unique(groups):
        ix = np.flatnonzero(groups == group)
        games = np.unique(game[ix])
        if len(games) < 4:
            continue
        order = rng.permutation(games)
        for j, gid in enumerate(order):
            src = ix[game[ix] == gid]
            peer_games = order[(j + np.arange(1, len(order))) % len(order)]
            # A cross-fitted empirical predictor excludes the entire scored
            # hanchan. BOTH predictors are scored on held-out actual labels.
            peer = ix[np.isin(game[ix], peer_games)]
            reference = y[peer].mean(axis=0)
            empirical = np.mean(np.sum((reference - y[src]) ** 2, axis=-1))
            macro = np.mean(np.sum((p[src] - y[src]) ** 2, axis=-1))
            regressions.setdefault(int(gid), []).append(float(macro - empirical))
    # One independent unit per hanchan, not per stratum/seat/decision.
    per_game = [float(np.mean(values)) for values in regressions.values()]
    return {
        "macro_cross_game_brier_regression": float(np.mean(per_game)) if per_game else float("nan"),
        "macro_cross_game_pairs": float(len(per_game)),
    }
