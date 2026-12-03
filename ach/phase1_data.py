"""Source-backed Phase 1 inputs: exact pre-deal tables and real validation replay.

Existing Phase 0 shards remain unchanged. Raw logs supply one table per kyoku and
an independently stepped replay; stored floating tensors are compared after the
same storage quantization, with the raw quantization error reported separately.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Sequence

import jax
import jax.numpy as jnp
import numpy as np

import mahjax
from ach.data import SHARD_DTYPES, load_shard
from ach.features import encode_full_phase0_step
from ach.real_data import TenhouReader, TenhouRef, _stable_game_id, _tar_members, is_eligible_tenhou_events
from mahjax.common.action import Action
from mahjong_rl.data.mjai_parquet_converter import (
    _compute_final_scores_from_kyokus,
    _init_round_state_from_deck,
    parse_mjai_events_to_rounds,
)


def file_digest(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_game_ids(paths: Sequence[Path | str]) -> set[int]:
    return {int(g) for p in paths for g in np.unique(load_shard(p, keys=("game_id",))["game_id"])}


def discover_source_refs(raw_dir: Path | str, wanted: set[int]) -> list[TenhouRef]:
    """Match source filenames to the exact game IDs in the existing shards."""
    root = Path(raw_dir)
    refs: Dict[int, TenhouRef] = {}
    archives = sorted(root.glob("tenhou-houou-*.tar"))
    for archive in archives:
        for member in _tar_members(archive):
            gid = _stable_game_id(member)
            if gid in wanted:
                refs[gid] = TenhouRef(archive, member, 0, 0, gid)
    # Standalone directories use the same relative names as archive members.
    for directory in [root, *sorted(p for p in root.glob("tenhou-houou-*") if p.is_dir())]:
        for path in directory.glob("*.json*"):
            # Archives often prefix members with tenhou-houou-YEAR/, whereas
            # directory conversions hash the bare filename. Match both exact
            # conventions while reading from the physical standalone file.
            for identity in (path.name, f"{directory.name}/{path.name}"):
                gid = _stable_game_id(identity)
                if gid in wanted and gid not in refs:
                    refs[gid] = TenhouRef(directory, path.name, 0, 0, gid)
    missing = wanted - refs.keys()
    if missing:
        raise ValueError(f"Missing raw Tenhou logs for {len(missing)} shard game IDs under {root}")
    return [refs[g] for g in sorted(refs)]


def source_table_rows(events: Sequence[dict]) -> tuple[np.ndarray, ...]:
    """Exactly four equally weighted seats per pre-deal start_kyoku; no hand inputs."""
    starts = [e for e in events if e.get("type") == "start_kyoku"]
    if not starts or not any(e.get("type") == "end_game" for e in events):
        raise ValueError("Source game must contain a complete hanchan")
    slices: list[list[dict]] = []
    for event in events:
        if event.get("type") == "start_kyoku":
            slices.append([])
        if slices:
            slices[-1].append(event)
    iw = ((np.arange(4) - int(starts[0]["oya"])) % 4).astype(np.int32)
    final_scores = _compute_final_scores_from_kyokus(slices, iw)
    order = np.lexsort((iw, -final_scores))
    ranks = np.argsort(order).astype(np.int32)
    wind = {"E": 0, "S": 1, "W": 2, "N": 3}
    return (
        np.asarray([np.asarray(e["scores"]) // 100 for e in starts], np.int32),
        np.asarray([4 * wind[e["bakaze"]] + int(e["kyoku"]) - 1 for e in starts], np.int32),
        np.asarray([e["honba"] for e in starts], np.int32),
        np.asarray([e["kyotaku"] for e in starts], np.int32),
        np.asarray([e["oya"] for e in starts], np.int32),
        np.broadcast_to(iw, (len(starts), 4)).copy(),
        np.broadcast_to(ranks, (len(starts), 4)).copy(),
    )


def build_macro_source_dataset(refs: Sequence[TenhouRef], max_samples: int, seed: int) -> Dict[str, np.ndarray]:
    from ach.phase1_macro_phi import encode_macro_features_from_table

    encode = jax.jit(jax.vmap(encode_macro_features_from_table))
    tables, labels, rounds, gids = [], [], [], []
    # Sample complete tables, never preferentially select an acting seat.
    with TenhouReader() as reader:
        for ref in refs:
            events = reader.read_events(ref)
            if not is_eligible_tenhou_events(events):
                raise ValueError(f"Ineligible source game in Phase 0 split: {ref.member}")
            sc, rn, hb, ky, dl, iw, ranks = source_table_rows(events)
            tables.append((sc, rn, hb, ky, dl, iw))
            labels.append(ranks)
            rounds.append(np.repeat(rn[:, None], 4, axis=1))
            gids.append(np.full((len(rn), 4), ref.game_id, np.int64))
    if not tables:
        raise ValueError("No raw opening tables")
    columns = [np.concatenate([t[i] for t in tables]) for i in range(6)]
    y, r, g = [np.concatenate(a, axis=0) for a in (labels, rounds, gids)]
    if max_samples > 0 and len(y) * 4 > max_samples:
        pick = np.random.default_rng(seed).choice(len(y), max(1, max_samples // 4), replace=False)
        columns = [c[pick] for c in columns]
        y, r, g = y[pick], r[pick], g[pick]
    # One fixed-shape batch rather than one TPU dispatch per source hanchan.
    features = []
    batch = min(4096, len(y))
    for start in range(0, len(y), batch):
        n = min(batch, len(y) - start)
        inputs = [
            np.pad(c[start : start + n], [(0, batch - n)] + [(0, 0)] * (c.ndim - 1), mode="edge") for c in columns
        ]
        features.append(np.asarray(encode(*inputs))[:n])
    x = np.concatenate(features)
    return {
        "features": x.reshape(-1, 12),
        "final_rank": y.reshape(-1),
        "round_num": r.reshape(-1),
        "game_id": g.reshape(-1),
    }


def run_source_shard_parity(  # noqa: C901 - independent replay and tensor audit
    val_shards: Sequence[Path | str],
    refs: Sequence[TenhouRef],
    *,
    num_games: int = 100,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare every stored tensor, label, action and step order against a fresh replay.

    No game is silently skipped. An incomplete replay, missing row or differing
    private tensor invalidates this check immediately.
    """
    if len(refs) < num_games:
        raise ValueError(f"Parity needs {num_games} complete validation games, found {len(refs)}")
    picks = np.random.default_rng(seed).choice(len(refs), num_games, replace=False)
    chosen = [refs[int(i)] for i in picks]
    selected = {r.game_id for r in chosen}
    pieces: Dict[int, Dict[str, list[np.ndarray]]] = {g: {} for g in selected}
    for p in val_shards:
        arr = load_shard(p)
        for gid in selected.intersection(int(g) for g in np.unique(arr["game_id"])):
            mask = arr["game_id"] == gid
            for k, v in arr.items():
                pieces[gid].setdefault(k, []).append(v[mask])
    stored = {g: {k: np.concatenate(v) for k, v in d.items()} for g, d in pieces.items()}
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="confirm")
    step_fn, encode_fn = jax.jit(env.step), jax.jit(encode_full_phase0_step)
    init_fn = jax.jit(_init_round_state_from_deck)
    count = 0
    quant_error = 0.0
    with TenhouReader() as reader:
        for ref in chosen:
            events = reader.read_events(ref)
            parsed = parse_mjai_events_to_rounds(events, max_events_per_round=512)
            if len(parsed) != sum(e.get("type") == "start_kyoku" for e in events):
                raise ValueError(f"Incomplete round reconstruction: {ref.member}")
            source_table_rows(events)  # requires a complete source game
            rows = stored[ref.game_id]
            cursor = 0
            for pr in parsed:
                st = init_fn(
                    pr.deck,
                    jnp.int8(pr.round_num),
                    jnp.int32(pr.honba),
                    jnp.int8(pr.kyotaku),
                    jnp.int8(pr.dealer),
                    pr.init_wind,
                    pr.scores,
                )
                ev_cursor = 0
                for _ in range(2000):
                    if bool(st.round_state.terminated_round | st.terminated | st.truncated):
                        break
                    mask = np.asarray(st.legal_action_mask)
                    cp = int(st.current_player)
                    action = None
                    if ev_cursor < pr.n_events:
                        ta, ac = int(pr.ev_actors[ev_cursor]), int(pr.ev_actions[ev_cursor])
                        if ta == cp and mask[ac]:
                            action = ac
                        elif (
                            ta == cp and 0 <= ac < 37 and int(st.round_state.last_draw) == ac and mask[Action.TSUMOGIRI]
                        ):
                            action = Action.TSUMOGIRI
                        elif ta < 0 and ac == Action.KYUUSHU and mask[ac]:
                            action = ac
                        if action is not None:
                            ev_cursor += 1
                    if action is None:
                        if not mask[Action.PASS]:
                            raise ValueError(f"Replay desync: {ref.member}, round={pr.round_num}, event={ev_cursor}")
                        action = Action.PASS
                    if mask.sum() > 1:
                        enc = jax.device_get(encode_fn(st))
                        if cursor >= len(rows["action_id"]):
                            raise ValueError(f"Shard missing rows for {ref.member}")
                        for key, dtype in SHARD_DTYPES.items():
                            if key == "game_id":
                                continue
                            if key == "action_id":
                                expected = np.asarray(action, dtype=dtype)
                            elif key == "final_rank":
                                expected = np.asarray(np.argmax(pr.final_rank_matrix_4x4[cp]), dtype=dtype)
                            else:
                                raw = np.asarray(enc[key])
                                expected = raw.astype(dtype)
                                if np.issubdtype(dtype, np.floating):
                                    quant_error = max(
                                        quant_error, float(np.max(np.abs(raw - expected.astype(np.float32))))
                                    )
                            if not np.array_equal(rows[key][cursor], expected):
                                raise ValueError(f"Parity mismatch: {ref.member} row={cursor} tensor={key}")
                        cursor += 1
                        count += 1
                    st = step_fn(st, jnp.int32(action), jax.random.PRNGKey(0))
                else:
                    raise ValueError(f"Replay exceeded safety limit: {ref.member}")
                trailing_draw = ev_cursor == pr.n_events - 1 and pr.ev_actions[ev_cursor] == Action.KYUUSHU
                if ev_cursor < pr.n_events and not trailing_draw:
                    raise ValueError(f"Unconsumed source actions: {ref.member}")
                if bool(st.truncated):
                    raise ValueError(f"Truncated source replay: {ref.member}")
            if cursor != len(rows["action_id"]):
                raise ValueError(f"Shard has unmatched rows for {ref.member}: {cursor}/{len(rows['action_id'])}")
    return {
        "parity_games_checked": float(len(chosen)),
        "parity_steps_checked": float(count),
        "parity_max_abs_err": 0.0,
        "parity_masks_exact": 1.0,
        "parity_private_exact": 1.0,
        "parity_quantization_max_err": quant_error,
        "parity_real_replay": 1.0,
    }


def prepare_phase1_source_inputs(
    train_shards: Sequence[Path | str],
    val_shards: Sequence[Path | str],
    raw_dir: Path | str,
    out_dir: Path | str,
    *,
    parity_games: int = 100,
    seed: int = 42,
    max_train_samples: int = 1_500_000,
    max_val_samples: int = 200_000,
) -> tuple[Path, Path, Dict[str, float], str]:
    """Build compact source-backed caches, bound to content hashes of all input shards."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    tr_ids, va_ids = shard_game_ids(train_shards), shard_game_ids(val_shards)
    if tr_ids & va_ids:
        raise ValueError("Phase 1 train/val game IDs overlap")
    refs = discover_source_refs(raw_dir, tr_ids | va_ids)
    tr_refs = [r for r in refs if r.game_id in tr_ids]
    va_refs = [r for r in refs if r.game_id in va_ids]
    parity = run_source_shard_parity(val_shards, va_refs, num_games=parity_games, seed=seed)
    signature = hashlib.sha256()
    for paths in (train_shards, val_shards):
        for p in paths:
            path = Path(p)
            files = sorted(path.iterdir()) if path.is_dir() else [path]
            for f in files:
                signature.update(file_digest(f).encode())
    # Include the raw source contents, not file mtimes or a user supplied metric report.
    with TenhouReader() as reader:
        for ref in refs:
            signature.update(json.dumps(reader.read_events(ref), sort_keys=True).encode())
    signature.update(json.dumps([seed, max_train_samples, max_val_samples, 2]).encode())
    digest = signature.hexdigest()
    paths = root / "macro_openings_train.npz", root / "macro_openings_val.npz"
    meta = root / "source_manifest.json"
    cached = json.loads(meta.read_text()) if meta.is_file() else {}
    valid_cache = (
        cached.get("input_digest") == digest
        and all(p.is_file() for p in paths)
        and cached.get("cache_hashes") == [file_digest(p) for p in paths]
    )
    if not valid_cache:
        for dst, subset, maximum in zip(paths, (tr_refs, va_refs), (max_train_samples, max_val_samples)):
            arr = build_macro_source_dataset(subset, maximum, seed)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arr)
            tmp.replace(dst)
    meta.write_text(
        json.dumps(
            {"input_digest": digest, "parity": parity, "cache_hashes": [file_digest(p) for p in paths]}, indent=2
        )
    )
    return *paths, parity, digest
