"""Sovereign-Next Phase 0 Data Pipeline: Cleaning, Game-ID Split, Compact Shards & 6x Prefetch Loader.

Implements all Phase 0 data engineering invariants:
1. Rule purity: accepts only 4-player Hanchan Aka-Ari Kuitan-Ari games; filters dirty games
   (disconnect/timeout/autoplay markers).
2. Strict Game-ID split (`95% Train / 5% Val`, chronological when ordered): NEVER splits by step,
   preventing same-hanchan hand/wall leakage into validation.
3. Trivial-step (`num_legal == 1`) handling: the simulator replays every step so the public event
   stream & rivers remain 100% intact, while policy training samples skip trivial steps.
4. Compact offline binary shards (`.npz` or zero-copy `np.memmap` directory) with `uint8`/`int8`/
   `int16` discrete arrays and `float16` bounded spatial features (upcast to `float32` on yield).
5. Async host `prefetch` loader with zero-overhead 6x suit-symmetry permutation.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.lib.format import write_array

import mahjax
from ach.features import encode_full_phase0_step
from ach.symmetry import permute_phase0_batch_np
from mahjax.common.action import Action
from mahjax.ui.mjai import MjaiError, decode_steps, mahjax_meta
from mahjax.ui.rules import Rules
from mahjong_rl.features.obs_2d import clean_auto_reset_state

SHARD_DTYPES: Dict[str, np.dtype] = {
    "spatial_obs": np.dtype(np.float16),
    "event_tokens": np.dtype(np.int8),
    "event_mask": np.dtype(np.bool_),
    "legal_mask": np.dtype(np.bool_),
    "action_id": np.dtype(np.uint8),
    "priv_opp_hands": np.dtype(np.uint8),
    "priv_opp_red": np.dtype(np.uint8),
    "priv_live_wall": np.dtype(np.uint8),
    "belief_counts": np.dtype(np.uint8),
    "opp_tenpai": np.dtype(np.uint8),
    "opp_hand_sizes": np.dtype(np.uint8),
    "final_rank": np.dtype(np.uint8),
    "round_num": np.dtype(np.int8),
    "rem_wall": np.dtype(np.int16),
    "opp_riichi": np.dtype(np.bool_),
    "opp_meld_counts": np.dtype(np.int8),
    "game_id": np.dtype(np.int64),
}

_UPCAST_FLOAT32_KEYS = ("spatial_obs", "priv_opp_hands", "priv_opp_red", "priv_live_wall")
_DIRTY_EVENT_TYPES = frozenset({"disconnect", "reconnect", "timeout", "autoplay", "tsumogiri_bot"})


def is_clean_phoenix_4p_game(
    events: Sequence[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Return True iff the game is a clean 4-player Hanchan Aka-Ari Kuitan-Ari game without disconnects."""
    if not events:
        return False
    if metadata is not None:
        if metadata.get("is_dirty", False) or metadata.get("has_disconnect", False):
            return False
        if metadata.get("has_autoplay", False) or metadata.get("has_timeout", False):
            return False
        if int(metadata.get("num_players", 4)) != 4:
            return False
        if "env_id" in metadata and str(metadata["env_id"]) != "red_4p":
            return False
        if "aka" in metadata and not bool(metadata["aka"]):
            return False
        if "kuitan" in metadata and not bool(metadata["kuitan"]):
            return False
        if "round_mode" in metadata and str(metadata["round_mode"]).lower() not in ("half", "hanchan", "south"):
            return False
        # MahJax sets `complete=True` only after the hanchan reaches its end.
        # A cut-short recording must not be used for terminal-rank labels.
        if "complete" in metadata and not bool(metadata["complete"]):
            return False

    has_start = False
    for ev in events:
        etype = str(ev.get("type", "")).lower()
        if etype in _DIRTY_EVENT_TYPES:
            return False
        if ev.get("disconnected") or ev.get("autoplay") or ev.get("is_bot"):
            return False
        if etype == "start_game":
            has_start = True
            if "names" in ev and len(ev["names"]) != 4:
                return False
            if ev.get("sanma") or ev.get("tonpu"):
                return False
    return has_start or any(str(ev.get("type", "")).lower() == "start_kyoku" for ev in events)


def split_game_ids_chronological(
    game_ids: Sequence[Any],
    train_ratio: float = 0.95,
) -> Tuple[List[Any], List[Any]]:
    """Strictly split unique Game IDs into `(train_ids, val_ids)` preserving chronological order."""
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    seen = set()
    unique_ids: List[Any] = []
    for gid in game_ids:
        if gid not in seen:
            seen.add(gid)
            unique_ids.append(gid)
    if len(unique_ids) < 2:
        raise ValueError(f"Need at least 2 unique game_ids to split train/val, got {len(unique_ids)}")
    n_train = max(1, min(len(unique_ids) - 1, int(round(len(unique_ids) * train_ratio))))
    train_ids = unique_ids[:n_train]
    val_ids = unique_ids[n_train:]
    assert set(train_ids).isdisjoint(set(val_ids)), "Game-ID split overlap detected!"
    return train_ids, val_ids


def _shard_scan_workers(n_shards: int) -> int:
    return max(1, min(8, os.cpu_count() or 4, int(n_shards)))


def _read_shard_game_ids(path: Path | str) -> set[int]:
    arr = load_shard(path, keys=("game_id",))
    if "game_id" not in arr:
        return set()
    return {int(x) for x in np.unique(arr["game_id"])}


def _read_shard_count_and_gids(path: Path | str, need_gids: bool) -> Tuple[int, set[int]]:
    keys = ("action_id", "game_id") if need_gids else ("action_id",)
    arr = load_shard(path, keys=keys)
    n = int(arr["action_id"].shape[0])
    gids = {int(x) for x in np.unique(arr["game_id"])} if (need_gids and "game_id" in arr) else set()
    return n, gids


def assert_disjoint_game_ids(train_shards: Sequence[Path | str], val_shards: Sequence[Path | str]) -> None:
    """Audit that train and validation shards share ZERO `game_id`s (parallel across shards)."""
    train_gids: set[int] = set()
    val_gids: set[int] = set()
    all_paths = list(train_shards) + list(val_shards)
    if len(all_paths) <= 2:
        for p in train_shards:
            train_gids.update(_read_shard_game_ids(p))
        for p in val_shards:
            val_gids.update(_read_shard_game_ids(p))
    else:
        with ThreadPoolExecutor(max_workers=_shard_scan_workers(len(all_paths))) as ex:
            tr_futs = [ex.submit(_read_shard_game_ids, p) for p in train_shards]
            va_futs = [ex.submit(_read_shard_game_ids, p) for p in val_shards]
            for f in tr_futs:
                train_gids.update(f.result())
            for f in va_futs:
                val_gids.update(f.result())
    overlap = train_gids.intersection(val_gids)
    if overlap:
        raise AssertionError(
            f"Data leakage detected: {len(overlap)} game_id(s) appear in both Train and Val shards!"
        )


def inspect_train_val_shards(
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    *,
    verify_disjoint_games: bool = True,
) -> Tuple[int, int]:
    """Single parallel pass returning `(n_train_samples, n_val_samples)` and auditing game_id disjointness."""
    total_shards = len(train_shards) + len(val_shards)
    train_gids: set[int] = set()
    val_gids: set[int] = set()
    n_train = 0
    n_val = 0
    if total_shards <= 2:
        for p in train_shards:
            n, gids = _read_shard_count_and_gids(p, verify_disjoint_games)
            n_train += n
            train_gids.update(gids)
        for p in val_shards:
            n, gids = _read_shard_count_and_gids(p, verify_disjoint_games)
            n_val += n
            val_gids.update(gids)
    else:
        with ThreadPoolExecutor(max_workers=_shard_scan_workers(total_shards)) as ex:
            tr_futs = [ex.submit(_read_shard_count_and_gids, p, verify_disjoint_games) for p in train_shards]
            va_futs = [ex.submit(_read_shard_count_and_gids, p, verify_disjoint_games) for p in val_shards]
            for f in tr_futs:
                n, gids = f.result()
                n_train += n
                train_gids.update(gids)
            for f in va_futs:
                n, gids = f.result()
                n_val += n
                val_gids.update(gids)
    if verify_disjoint_games:
        overlap = train_gids.intersection(val_gids)
        if overlap:
            raise AssertionError(
                f"Data leakage detected: {len(overlap)} game_id(s) appear in both Train and Val shards!"
            )
    return n_train, n_val


def compute_final_ranks_np(scores: np.ndarray, init_wind: np.ndarray) -> np.ndarray:
    """Compute exact Tenhou terminal hanchan ranks `(4,)` in `{0, 1, 2, 3}` (0=1st, 3=4th)."""
    s = np.asarray(scores, dtype=np.int64)
    w = np.asarray(init_wind, dtype=np.int64)
    order = sorted(range(4), key=lambda p: (-int(s[p]), int(w[p])))
    ranks = np.zeros((4,), dtype=np.uint8)
    for r, p in enumerate(order):
        ranks[p] = r
    return ranks


def _empty_buffer() -> Dict[str, List[np.ndarray]]:
    return {k: [] for k in SHARD_DTYPES}


def save_shard(
    out_dir: Path | str,
    shard_idx: int,
    arrays: Dict[str, np.ndarray],
    shard_format: Literal["npz", "memmap"] = "npz",
    compress: bool = False,
    compresslevel: int = 1,
) -> Path:
    """Write a compact Phase 0 shard to disk as `.npz` or a zero-copy `memmap` directory.

    `compress=True` uses zlib level 1 through `zipfile`: spatial planes are
    mostly zero, so a real Tenhou shard shrinks from ~8.8 KB/step to ~0.5 KB/step
    while keeping the standard `.npz` format (`np.load` is unchanged).  The
    default stays uncompressed for the small synthetic test shards.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    casted = {k: np.asarray(v, dtype=SHARD_DTYPES[k]) for k, v in arrays.items() if k in SHARD_DTYPES}

    if shard_format == "npz":
        fp = out_path / f"phase0_shard_{shard_idx:05d}.npz"
        if not compress:
            np.savez(fp, **casted)
            return fp
        tmp_fp = out_path / f".phase0_shard_{shard_idx:05d}.tmp.npz"
        with zipfile.ZipFile(
            tmp_fp, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=int(compresslevel)
        ) as zf:
            for k, arr in casted.items():
                with zf.open(f"{k}.npy", mode="w", force_zip64=True) as fh:
                    write_array(fh, np.asanyarray(arr), allow_pickle=False)
        tmp_fp.replace(fp)
        return fp

    if shard_format == "memmap":
        sdir = out_path / f"phase0_shard_{shard_idx:05d}.memmap"
        sdir.mkdir(parents=True, exist_ok=True)
        meta: Dict[str, Dict[str, Any]] = {}
        for k, arr in casted.items():
            mm_path = sdir / f"{k}.bin"
            mm = np.memmap(mm_path, dtype=arr.dtype, mode="w+", shape=arr.shape)
            mm[:] = arr
            mm.flush()
            meta[k] = {"dtype": str(arr.dtype), "shape": list(arr.shape)}
        (sdir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return sdir

    raise ValueError(f"Unsupported shard_format: {shard_format!r}")


def load_shard(
    shard_path: Path | str,
    keys: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Load a `.npz` or `.memmap` Phase 0 shard into a dict of arrays (memmap stays zero-copy)."""
    p = Path(shard_path)
    if p.is_dir():
        meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        load_keys = [k for k in keys if k in meta] if keys is not None else list(meta.keys())
        out: Dict[str, np.ndarray] = {}
        for k in load_keys:
            info = meta[k]
            out[k] = np.memmap(
                p / f"{k}.bin",
                dtype=np.dtype(info["dtype"]),
                mode="r",
                shape=tuple(info["shape"]),
            )
        return out

    with np.load(p) as data:
        load_keys = [k for k in keys if k in data.files] if keys is not None else list(data.files)
        return {k: data[k] for k in load_keys}


def _flush_buffer(
    out_path: Path,
    shard_idx: int,
    buf: Dict[str, List[np.ndarray]],
    shard_format: Literal["npz", "memmap"],
    compress: bool = False,
    compresslevel: int = 1,
) -> Path:
    merged = {k: np.concatenate(v, axis=0) for k, v in buf.items() if v}
    fp = save_shard(
        out_path,
        shard_idx,
        merged,
        shard_format=shard_format,
        compress=compress,
        compresslevel=compresslevel,
    )
    for k in buf:
        buf[k].clear()
    return fp


def build_phase0_shards_from_mjai(  # noqa: C901 - linear pipeline, split only hurts clarity
    mjai_paths: Sequence[Path | str],
    out_dir: Path | str,
    shard_size: int = 50_000,
    shard_format: Literal["npz", "memmap"] = "npz",
    skip_trivial_steps: bool = True,
    max_games: Optional[int] = None,
    skip_corrupt_games: bool = True,
    game_id_start: int = 0,
) -> List[Path]:
    """Replay clean 4-player Hanchan Aka-Ari MJAI `.jsonl` logs through `mahjax` and write Phase 0 shards.

    `game_id_start` must be a globally unique offset per builder call.  `run_phase0`
    passes `0` for train and `len(train_files)` for val; otherwise both calls would
    start at 0 and `assert_disjoint_game_ids` would reject the shards.
    """
    out_path = Path(out_dir)
    rules = Rules("red_4p")
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    step_fn = jax.jit(env.step)
    encode_jit = jax.jit(encode_full_phase0_step)

    buf = _empty_buffer()
    buffered = 0
    shard_idx = 0
    written: List[Path] = []

    game_counter = 0
    skipped_no_seed = 0
    for file_idx, path in enumerate(mjai_paths):
        if max_games is not None and game_counter >= max_games:
            break
        try:
            events: List[Dict[str, Any]] = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        events.append(json.loads(line))
        except (OSError, json.JSONDecodeError):
            if skip_corrupt_games:
                continue
            raise

        meta = mahjax_meta(events)
        if not is_clean_phoenix_4p_game(events, metadata=meta):
            continue
        # A MahJax replay needs the recorded RNG seed.  Real Tenhou logs do not
        # contain it, so they cannot be replayed by `decode_steps`; fail loudly
        # instead of silently producing an empty dataset.
        if "seed" not in meta:
            skipped_no_seed += 1
            if skip_corrupt_games:
                continue
            raise MjaiError(f"MJAI log {path} has no mahjax.seed; cannot replay its wall")

        game_steps: List[Tuple[Dict[str, np.ndarray], int, int]] = []
        last_state = None
        final_state = None

        def _capture_step(s: Any, a: Any, r: Any) -> Any:
            nonlocal final_state
            nxt = step_fn(s, a, r)
            final_state = nxt
            return nxt

        try:
            for state, act in decode_steps(rules, events, env=env, step_fn=_capture_step):
                last_state = state
                mask = np.asarray(state.legal_action_mask, dtype=bool)
                if skip_trivial_steps and int(mask.sum()) <= 1:
                    continue
                if int(act) == Action.DUMMY:
                    continue
                enc = jax.device_get(encode_jit(state))
                enc_np = {k: np.asarray(v) for k, v in enc.items()}
                cp = int(state.current_player)
                game_steps.append((enc_np, int(act), cp))
        except (MjaiError, ValueError, IndexError, KeyError, AssertionError):
            if skip_corrupt_games:
                continue
            raise

        if not game_steps or last_state is None:
            continue

        # `decode_steps` yields the pre-action state; the terminal win/draw
        # payments happen in the final `step_fn`.  Use the captured post-action
        # state so final ranks include the last score change.
        rank_state = final_state if final_state is not None else last_state
        rank_state = jax.device_get(rank_state)
        if not bool(rank_state.terminated):
            if skip_corrupt_games:
                continue
            raise MjaiError(f"MJAI log {path} did not reach a terminal hanchan state")
        final_ranks = compute_final_ranks_np(
            np.asarray(rank_state.round_state.score),
            np.asarray(rank_state.round_state.init_wind),
        )
        gid = int(game_id_start + file_idx)
        n_g = len(game_steps)
        for k in (
            "spatial_obs",
            "event_tokens",
            "event_mask",
            "legal_mask",
            "priv_opp_hands",
            "priv_opp_red",
            "priv_live_wall",
            "belief_counts",
            "opp_tenpai",
            "opp_hand_sizes",
            "round_num",
            "rem_wall",
            "opp_riichi",
            "opp_meld_counts",
        ):
            buf[k].append(np.stack([s[0][k] for s in game_steps], axis=0).astype(SHARD_DTYPES[k]))
        buf["action_id"].append(np.array([s[1] for s in game_steps], dtype=np.uint8))
        buf["final_rank"].append(np.array([final_ranks[s[2]] for s in game_steps], dtype=np.uint8))
        buf["game_id"].append(np.full((n_g,), gid, dtype=np.int64))

        buffered += n_g
        game_counter += 1
        if buffered >= shard_size:
            written.append(_flush_buffer(out_path, shard_idx, buf, shard_format))
            shard_idx += 1
            buffered = 0

    if buffered > 0:
        written.append(_flush_buffer(out_path, shard_idx, buf, shard_format))
    if not written:
        hint = (
            f" ({skipped_no_seed} log(s) had no `start_game.mahjax.seed`; "
            "real Tenhou logs cannot reproduce the wall)"
            if skipped_no_seed
            else ""
        )
        raise MjaiError(
            "No replayable clean 4-player hanchan logs were found in "
            f"{len(mjai_paths)} file(s){hint}"
        )
    return written


def build_phase0_shards_from_rollout(
    out_dir: Path | str,
    num_games: int = 8,
    round_mode: Literal["single", "east", "half"] = "half",
    max_steps_per_game: int = 900,
    actor_fn: Optional[Callable] = None,
    shard_size: int = 50_000,
    shard_format: Literal["npz", "memmap"] = "npz",
    skip_trivial_steps: bool = True,
    seed: int = 0,
    game_id_offset: int = 0,
    skip_unfinished: bool = True,
) -> List[Path]:
    """Generate complete-episode Phase 0 shards directly from vectorized `mahjax` rollouts.

    `final_rank` is a terminal-hanchan label.  If the fixed-length scan does not
    reach `terminated`, the game is skipped by default; otherwise its mid-game
    score would be used as the terminal rank.
    """
    out_path = Path(out_dir)
    env = mahjax.make("red_4p", round_mode=round_mode, observe_type="dict", round_end="auto")
    policy = mahjax.rule_based_player if actor_fn is None else actor_fn

    def play_one(init_key: jax.Array, play_key: jax.Array):
        init_state = env.init(init_key)

        def step_body(carry, _):
            state, rng = carry
            rng, k_act, k_step = jax.random.split(rng, 3)
            done_before = state.terminated | state.truncated
            clean_st = clean_auto_reset_state(state)
            enc = encode_full_phase0_step(clean_st)
            act = policy(clean_st, k_act).astype(jnp.int32)
            cp = clean_st.current_player.astype(jnp.int32)

            next_state = jax.lax.cond(
                done_before,
                lambda: state,
                lambda: env.step(state, act, k_step),
            )
            return (next_state, rng), (~done_before, enc, act, cp)

        (final_state, _), seq = jax.lax.scan(step_body, (init_state, play_key), None, length=max_steps_per_game)
        return (
            seq,
            final_state.round_state.score,
            final_state.round_state.init_wind,
            final_state.terminated,
        )

    play_batch = jax.jit(jax.vmap(play_one))
    master_key = jax.random.PRNGKey(seed)
    buf = _empty_buffer()
    buffered = 0
    shard_idx = 0
    written: List[Path] = []

    chunk = min(max(1, num_games), 8)
    for g_start in range(0, num_games, chunk):
        g_cnt = min(chunk, num_games - g_start)
        master_key, k1, k2 = jax.random.split(master_key, 3)
        seq, scores, init_winds, terminated = jax.device_get(
            play_batch(jax.random.split(k1, g_cnt), jax.random.split(k2, g_cnt))
        )
        valid_arr, enc_arr, act_arr, cp_arr = seq

        for i in range(g_cnt):
            if skip_unfinished and not bool(terminated[i]):
                continue
            v_mask = np.asarray(valid_arr[i], dtype=bool)
            l_mask = np.asarray(enc_arr["legal_mask"][i], dtype=bool)
            acts = np.asarray(act_arr[i], dtype=np.int32)
            keep = v_mask & (acts != Action.DUMMY)
            if skip_trivial_steps:
                keep = keep & (l_mask.sum(axis=-1) >= 2)
            idxs = np.nonzero(keep)[0]
            if idxs.size == 0:
                continue

            ranks = compute_final_ranks_np(scores[i], init_winds[i])
            cps = np.asarray(cp_arr[i][idxs], dtype=np.int32)
            gid = int(game_id_offset + g_start + i)

            for k in (
                "spatial_obs",
                "event_tokens",
                "event_mask",
                "legal_mask",
                "priv_opp_hands",
                "priv_opp_red",
                "priv_live_wall",
                "belief_counts",
                "opp_tenpai",
                "opp_hand_sizes",
                "round_num",
                "rem_wall",
                "opp_riichi",
                "opp_meld_counts",
            ):
                buf[k].append(np.asarray(enc_arr[k][i][idxs], dtype=SHARD_DTYPES[k]))
            buf["action_id"].append(acts[idxs].astype(np.uint8))
            buf["final_rank"].append(ranks[cps].astype(np.uint8))
            buf["game_id"].append(np.full((idxs.size,), gid, dtype=np.int64))

            buffered += int(idxs.size)
            if buffered >= shard_size:
                written.append(_flush_buffer(out_path, shard_idx, buf, shard_format))
                shard_idx += 1
                buffered = 0

    if buffered > 0:
        written.append(_flush_buffer(out_path, shard_idx, buf, shard_format))
    return written


def count_shard_samples(shard_paths: Sequence[Path | str]) -> int:
    """Count total samples across a sequence of `.npz` or `.memmap` shards (parallel across shards)."""
    if len(shard_paths) <= 2:
        return sum(_read_shard_count_and_gids(p, False)[0] for p in shard_paths)
    with ThreadPoolExecutor(max_workers=_shard_scan_workers(len(shard_paths))) as ex:
        futs = [ex.submit(_read_shard_count_and_gids, p, False) for p in shard_paths]
        return sum(f.result()[0] for f in futs)


class Phase0ShardLoader:
    """Streaming Phase 0 shard loader with async shard decompression, host prefetch & optional 6x augmentation."""

    def __init__(
        self,
        shard_paths: Sequence[Path | str],
        batch_size: int = 2048,
        shuffle: bool = True,
        suit_augment: bool = True,
        drop_last: bool = True,
        keys: Optional[Sequence[str]] = None,
        seed: int = 0,
        prefetch: int = 8,
        upcast_float32: bool = True,
        shard_prefetch: int = 2,
    ) -> None:
        self.shard_paths: List[Path] = [Path(p) for p in shard_paths]
        if not self.shard_paths:
            raise ValueError("Phase0ShardLoader requires at least one shard path")
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.suit_augment = bool(suit_augment)
        self.drop_last = bool(drop_last)
        self.keys: Optional[Tuple[str, ...]] = tuple(keys) if keys is not None else None
        self.prefetch = max(0, int(prefetch))
        self.upcast_float32 = bool(upcast_float32)
        self.shard_prefetch = max(0, int(shard_prefetch))
        self._rng = np.random.default_rng(int(seed))

    def _yield_shard_batches(self, arrays: Dict[str, np.ndarray]) -> Iterator[Dict[str, np.ndarray]]:
        first_key = "action_id" if "action_id" in arrays else next(iter(arrays))
        n = int(arrays[first_key].shape[0])
        idxs = np.arange(n)
        if self.shuffle:
            self._rng.shuffle(idxs)

        for start in range(0, n, self.batch_size):
            batch_idx = idxs[start : start + self.batch_size]
            if batch_idx.size == 0:
                continue
            if self.drop_last and batch_idx.size < self.batch_size:
                continue
            # Fancy indexing already allocates a fresh contiguous ndarray; avoid redundant double-copy.
            batch = {k: v[batch_idx] for k, v in arrays.items()}
            if self.upcast_float32:
                for fk in _UPCAST_FLOAT32_KEYS:
                    if fk in batch and batch[fk].dtype != np.float32:
                        batch[fk] = batch[fk].astype(np.float32)
            if self.suit_augment:
                perm_idx = int(self._rng.integers(0, 6))
                batch = permute_phase0_batch_np(batch, perm_idx=perm_idx)
            yield batch

    def _iter_sync(self) -> Iterator[Dict[str, np.ndarray]]:
        order = np.arange(len(self.shard_paths))
        if self.shuffle:
            self._rng.shuffle(order)

        n_prefetch = min(self.shard_prefetch, len(order) - 1) if self.prefetch > 0 else 0
        if n_prefetch <= 0:
            for shard_i in order:
                arrays = load_shard(self.shard_paths[int(shard_i)], keys=self.keys)
                yield from self._yield_shard_batches(arrays)
            return

        # Overlap compressed `.npz` decompression of upcoming shards with slicing/TPU compute.
        ex = ThreadPoolExecutor(max_workers=n_prefetch)
        inflight: "queue.SimpleQueue[Future[Dict[str, np.ndarray]]]" = queue.SimpleQueue()
        next_submit = 0
        try:
            while next_submit < min(len(order), n_prefetch + 1):
                path = self.shard_paths[int(order[next_submit])]
                inflight.put(ex.submit(load_shard, path, self.keys))
                next_submit += 1

            for _ in range(len(order)):
                arrays = inflight.get().result()
                if next_submit < len(order):
                    path = self.shard_paths[int(order[next_submit])]
                    inflight.put(ex.submit(load_shard, path, self.keys))
                    next_submit += 1
                yield from self._yield_shard_batches(arrays)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        if self.prefetch <= 0:
            yield from self._iter_sync()
            return

        q: "queue.Queue[Optional[Dict[str, np.ndarray]]]" = queue.Queue(maxsize=self.prefetch)
        stop_evt = threading.Event()
        err: List[BaseException] = []

        def _worker() -> None:
            try:
                for batch in self._iter_sync():
                    while not stop_evt.is_set():
                        try:
                            q.put(batch, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    if stop_evt.is_set():
                        break
            except BaseException as exc:
                err.append(exc)
            finally:
                while True:
                    try:
                        q.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        if stop_evt.is_set():
                            break

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
            if err:
                raise err[0]
        finally:
            stop_evt.set()
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            th.join(timeout=2.0)
