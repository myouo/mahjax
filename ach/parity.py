"""Offline-Online Feature Parity Check for Sovereign-Next Phase 0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import jax
import numpy as np

import mahjax
from ach.data import SHARD_DTYPES, is_clean_phoenix_4p_game
from ach.features import encode_full_phase0_step, encode_public_obs
from mahjax.common.action import Action
from mahjong_rl.features.obs_2d import clean_auto_reset_state


@dataclass(frozen=True)
class ParityReport:
    num_games_checked: int
    num_steps_checked: int
    max_spatial_abs_err: float
    event_tokens_exact_match: bool
    event_mask_exact_match: bool
    legal_mask_exact_match: bool
    passed: bool


def run_mjai_shard_parity_check(  # noqa: C901 - explicit per-game replay loop
    mjai_paths: Sequence[Path | str],
    work_dir: Path | str,
    num_games: int = 100,
    atol_spatial: float = 2e-3,
) -> ParityReport:
    """Doc-required real-replay parity: shard round-trip vs an independent MJAI replay.

    The Phase 0 "offline" path replays real MJAI logs through `mahjax` and writes compact
    shards; the "online" path re-encodes the same state.  This check rebuilds the shards
    from real logs, reloads them from disk, and asserts every stored tensor equals a
    fresh step-by-step replay of the same game (spatial within fp16 tolerance, discrete
    tensors exact).  It catches dtype/ordering/feature drift that the previous
    same-function comparison could not.
    """
    import json
    import shutil

    from ach.data import build_phase0_shards_from_mjai, load_shard
    from ach.features import encode_full_phase0_step
    from mahjax.ui.mjai import MjaiError, decode_steps, mahjax_meta
    from mahjax.ui.rules import Rules

    paths = [Path(p) for p in mjai_paths][: int(num_games)]
    if not paths:
        return ParityReport(0, 0, float("inf"), False, False, False, False)

    out_dir = Path(work_dir) / "parity_shards"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shards = build_phase0_shards_from_mjai(
        paths,
        out_dir,
        shard_format="npz",
        skip_trivial_steps=True,
        skip_corrupt_games=True,
    )
    if not shards:
        return ParityReport(0, 0, float("inf"), False, False, False, False)

    stored: dict[str, np.ndarray] = {}
    for p in shards:
        arr = load_shard(p)
        for k, v in arr.items():
            stored[k] = np.concatenate([stored[k], np.asarray(v)], axis=0) if k in stored else np.asarray(v)
    n_stored = int(stored["action_id"].shape[0])

    rules = Rules("red_4p")
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    step_fn = jax.jit(env.step)
    encode_jit = jax.jit(encode_full_phase0_step)

    max_sp_err = 0.0
    cursor = 0
    games = 0
    steps = 0
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                events = [json.loads(line) for line in f if line.strip()]
        except (OSError, json.JSONDecodeError):
            continue
        meta = mahjax_meta(events)
        if not is_clean_phoenix_4p_game(events, metadata=meta) or "seed" not in meta:
            continue
        game_ok = True
        game_rows = 0
        game_start_cursor = cursor
        final_state = None

        def _capture_step(s, a, r):
            nonlocal final_state
            nxt = step_fn(s, a, r)
            final_state = nxt
            return nxt

        try:
            for state, act in decode_steps(rules, events, env=env, step_fn=_capture_step):
                mask = np.asarray(state.legal_action_mask, dtype=bool)
                if int(mask.sum()) <= 1 or int(act) == Action.DUMMY:
                    continue
                if cursor >= n_stored:
                    game_ok = False
                    break
                enc = jax.device_get(encode_jit(state))
                sp_err = float(
                    np.max(
                        np.abs(
                            np.asarray(stored["spatial_obs"][cursor], dtype=np.float32)
                            - np.asarray(enc["spatial_obs"], dtype=np.float32)
                        )
                    )
                )
                max_sp_err = max(max_sp_err, sp_err)
                if sp_err > atol_spatial:
                    raise AssertionError(
                        f"MJAI shard parity spatial mismatch: game={path.name} step={cursor} err={sp_err}"
                    )
                for key, st_key in (
                    ("event_tokens", "event_tokens"),
                    ("event_mask", "event_mask"),
                    ("legal_mask", "legal_mask"),
                    ("priv_opp_hands", "priv_opp_hands"),
                    ("priv_opp_red", "priv_opp_red"),
                    ("priv_live_wall", "priv_live_wall"),
                    ("belief_counts", "belief_counts"),
                    ("opp_tenpai", "opp_tenpai"),
                    ("opp_hand_sizes", "opp_hand_sizes"),
                ):
                    if not np.array_equal(
                        np.asarray(stored[st_key][cursor]).astype(np.float32),
                        np.asarray(enc[key]).astype(np.float32),
                    ):
                        raise AssertionError(
                            f"MJAI shard parity {st_key} mismatch: game={path.name} step={cursor}"
                        )
                if int(stored["action_id"][cursor]) != int(act):
                    raise AssertionError(
                        f"MJAI shard parity action mismatch: game={path.name} step={cursor}"
                    )
                cursor += 1
                game_rows += 1
        except (MjaiError, ValueError, IndexError, KeyError, AssertionError) as exc:
            if isinstance(exc, AssertionError):
                raise
            game_ok = False
        # The builder drops unfinished/corrupt games *after* encoding their steps;
        # roll the cursor back so the next accepted game stays aligned.
        terminated = final_state is not None and bool(jax.device_get(final_state.terminated))
        if not game_ok or not terminated or game_rows == 0:
            cursor = game_start_cursor
        else:
            games += 1
            steps += game_rows

    passed = (
        n_stored > 0
        and cursor == n_stored
        and games > 0
        and max_sp_err <= atol_spatial
    )
    return ParityReport(
        num_games_checked=int(games),
        num_steps_checked=int(steps),
        max_spatial_abs_err=float(max_sp_err),
        event_tokens_exact_match=passed,
        event_mask_exact_match=passed,
        legal_mask_exact_match=passed,
        passed=bool(passed),
    )


def run_offline_online_parity_check(
    num_games: int = 4,
    max_steps_per_game: int = 300,
    actor_fn: Optional[Callable] = None,
    atol_spatial: float = 2e-3,
    seed: int = 0,
) -> ParityReport:
    """Legacy encoder self-consistency smoke check (NOT the doc-required real-replay parity).

    `encode_full_phase0_step` delegates to `encode_public_obs`, so this can only catch
    wiring/shape mistakes.  Use `run_mjai_shard_parity_check` for the Phase 0 gate,
    which rebuilds shards from real logs and compares them against a fresh replay.
    """
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    policy = mahjax.rule_based_player if actor_fn is None else actor_fn

    encode_off_jit = jax.jit(encode_full_phase0_step)
    encode_on_jit = jax.jit(encode_public_obs)
    step_jit = jax.jit(env.step)
    init_jit = jax.jit(env.init)

    master = jax.random.PRNGKey(int(seed))
    max_sp_err = 0.0
    ev_tok_ok = True
    ev_mask_ok = True
    legal_ok = True
    total_steps = 0

    for _ in range(int(num_games)):
        master, k_init, k_play = jax.random.split(master, 3)
        state = init_jit(k_init)
        rng = k_play

        for _step in range(int(max_steps_per_game)):
            if bool(state.terminated) or bool(state.truncated):
                break
            rng, k_act, k_step = jax.random.split(rng, 3)
            clean_st = clean_auto_reset_state(state)

            off = jax.device_get(encode_off_jit(clean_st))
            off_sp = np.asarray(off["spatial_obs"], dtype=SHARD_DTYPES["spatial_obs"]).astype(np.float32)
            off_ev = np.asarray(off["event_tokens"], dtype=SHARD_DTYPES["event_tokens"])
            off_em = np.asarray(off["event_mask"], dtype=SHARD_DTYPES["event_mask"])
            off_lm = np.asarray(off["legal_mask"], dtype=SHARD_DTYPES["legal_mask"])

            on = jax.device_get(encode_on_jit(clean_st))
            on_sp = np.asarray(on["spatial_obs"], dtype=np.float32)
            on_ev = np.asarray(on["event_tokens"], dtype=np.int8)
            on_em = np.asarray(on["event_mask"], dtype=bool)
            on_lm = np.asarray(on["legal_mask"], dtype=bool)

            sp_err = float(np.max(np.abs(off_sp - on_sp)))
            max_sp_err = max(max_sp_err, sp_err)
            if not np.allclose(off_sp, on_sp, atol=atol_spatial, rtol=0.0):
                raise AssertionError(f"Offline-Online spatial_obs parity mismatch: max_err={sp_err}")
            if not np.array_equal(off_ev, on_ev):
                ev_tok_ok = False
                raise AssertionError("Offline-Online event_tokens parity mismatch!")
            if not np.array_equal(off_em, on_em):
                ev_mask_ok = False
                raise AssertionError("Offline-Online event_mask parity mismatch!")
            if not np.array_equal(off_lm, on_lm):
                legal_ok = False
                raise AssertionError("Offline-Online legal_mask parity mismatch!")

            total_steps += 1
            act = policy(clean_st, k_act)
            state = step_jit(state, act, k_step)

    passed = (max_sp_err <= atol_spatial) and ev_tok_ok and ev_mask_ok and legal_ok and total_steps > 0
    return ParityReport(
        num_games_checked=int(num_games),
        num_steps_checked=total_steps,
        max_spatial_abs_err=max_sp_err,
        event_tokens_exact_match=ev_tok_ok,
        event_mask_exact_match=ev_mask_ok,
        legal_mask_exact_match=legal_ok,
        passed=passed,
    )
