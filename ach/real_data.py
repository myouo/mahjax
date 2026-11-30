"""Real Tenhou Houou (鳳凰卓) -> ACH Phase 0 shard conversion.

The notebook path uses `hhim8826/tenhou-houou-mjai` parquet rows and the V6
converter.  Those parquet shards carry `source`/`kyoku_first`/`aka_flag`, but no
date column, so they cannot be filtered to an exact year range.  The upstream
`nikketryhard/tenhou-houou-mjai` repository publishes one uncompressed tar per
year whose member names start with ``YYYYMMDDHH``; that is the only lossless way
to take the requested 2024--2026 鳳凰卓 games.

This module keeps the notebook's core trick: real Tenhou logs have no
``start_game.mahjax.seed``, but each kyoku's 136-tile wall can be reconstructed
exactly from the deal, every draw, the dora markers and the ura markers.  We feed
that reconstructed wall into the same ``mahjax`` env as online training, so the
public event stream, rivers, legal masks and hidden-hand labels stay bit-exact.

Only 4-player, hanchan (``kyoku_first == 0``), aka-ari, kuitan-ari 鳳凰卓 games
are accepted.  Player names are removed as soon as a log is decoded and are never
written to a shard.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import queue
import shutil
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import mahjax
from ach.data import SHARD_DTYPES, assert_disjoint_game_ids, save_shard
from ach.features import encode_full_phase0_step
from mahjax.common.action import Action
from mahjong_rl.data.mjai_parquet_converter import (
    _init_round_state_from_deck,
    parse_mjai_events_to_rounds,
)
from mahjong_rl.features.obs_2d import clean_auto_reset_state

TENHOU_REPO = "nikketryhard/tenhou-houou-mjai"
TENHOU_URL = f"https://huggingface.co/datasets/{TENHOU_REPO}/resolve/main"
DEFAULT_YEARS: Tuple[int, ...] = (2024, 2025, 2026)
DEFAULT_MAX_GAMES = 60_000  # ~640k rounds (60万小局), the doc's 6万半庄 floor.
DEFAULT_MAX_EVENTS_PER_ROUND = 128
DEFAULT_MAX_STEPS_PER_ROUND = 160

_ENC_KEYS: Tuple[str, ...] = tuple(
    k
    for k in SHARD_DTYPES
    if k not in ("action_id", "final_rank", "game_id")
)
_DIRTY_EVENT_TYPES = frozenset({"disconnect", "reconnect", "timeout", "autoplay", "tsumogiri_bot"})


# ---------------------------------------------------------------------------
# Dataset discovery and download
# ---------------------------------------------------------------------------


def tar_name_for_year(year: int) -> str:
    return f"tenhou-houou-{int(year)}.tar"


def _is_readable_tar(path: Path) -> bool:
    try:
        with tarfile.open(path, mode="r:") as tf:
            return len(tf.getmembers()) > 0
    except (OSError, tarfile.TarError):
        return False


def download_tenhou_years(
    years: Sequence[int] = DEFAULT_YEARS,
    data_dir: Path | str = "data/tenhou_houou",
    *,
    verbose: bool = True,
) -> List[Path]:
    """Fetch the annual uncompressed tars from the upstream Houou archive.

    ``curl -C -`` makes this resumable.  A file that already opens as a tar is
    left untouched, so repeated Colab sessions do not pay the 2.7 GB download
    again; a truncated partial download is resumed.
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for year in years:
        name = tar_name_for_year(year)
        dst = out_dir / name
        paths.append(dst)
        if dst.exists() and dst.stat().st_size > 32 * 1024 * 1024 and _is_readable_tar(dst):
            if verbose:
                print(f"[Tenhou] {name} already present ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        if verbose:
            print(f"[Tenhou] downloading {name} ...", flush=True)
        url = f"{TENHOU_URL}/{name}"
        rc = os.system(f'curl -fL --retry 3 -C - "{url}" -o "{dst}"')
        if rc != 0:
            raise RuntimeError(f"curl failed for {url} (exit {rc})")
        if not dst.exists() or dst.stat().st_size < 32 * 1024 * 1024 or not _is_readable_tar(dst):
            raise RuntimeError(f"downloaded {dst} is not a readable tar")
    return paths


@dataclass(frozen=True)
class TenhouRef:
    """One MJAI log inside a yearly tar (or a plain directory)."""

    archive: Path
    member: str
    year: int
    order: int
    game_id: int


def _stable_game_id(member: str) -> int:
    digest = hashlib.blake2b(member.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def _tar_members(archive: Path) -> List[str]:
    with tarfile.open(archive, mode="r:") as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]
    return sorted(n for n in names if n.endswith((".json", ".jsonl", ".zst")))


def list_tenhou_members(years: Sequence[int], data_dir: Path | str) -> Dict[int, List[str]]:
    base = Path(data_dir)
    out: Dict[int, List[str]] = {}
    for year in years:
        archive = base / tar_name_for_year(year)
        if archive.exists():
            out[int(year)] = _tar_members(archive)
            continue
        directory = base / f"tenhou-houou-{int(year)}"
        if directory.is_dir():
            out[int(year)] = sorted(
                str(p.relative_to(directory))
                for p in directory.rglob("*")
                if p.is_file() and p.name.endswith((".json", ".jsonl", ".zst"))
            )
            continue
        raise FileNotFoundError(
            f"No {archive.name} or {directory}/ found under {base}; run with --download first."
        )
    return out


def _even_indices(n: int, k: int) -> np.ndarray:
    if k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    # Midpoints of k equal buckets: deterministic, chronological and spread
    # across the whole year rather than taking only January.
    return np.floor((np.arange(k, dtype=np.float64) + 0.5) * n / k).astype(np.int64)


def _allocate_quotas(counts: Dict[int, int], max_games: int) -> Dict[int, int]:
    """Balance the cap across years, redistributing from years that are too small."""
    years = sorted(counts)
    if max_games <= 0 or max_games >= sum(counts.values()):
        return {y: counts[y] for y in years}
    quotas = {y: 0 for y in years}
    remaining = int(max_games)
    active = [y for y in years if counts[y] > 0]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        progressed = False
        for y in list(active):
            if remaining <= 0:
                break
            take = min(share, counts[y] - quotas[y], remaining)
            if take <= 0:
                active.remove(y)
                continue
            quotas[y] += take
            remaining -= take
            progressed = True
            if quotas[y] >= counts[y]:
                active.remove(y)
        if not progressed:
            break
    return quotas


def _select_newest_members(
    members_by_year: Dict[int, List[str]],
    max_games: int,
) -> List[Tuple[int, str]]:
    """Take the newest games globally, returned oldest-to-newest."""
    remaining: Optional[int] = int(max_games) if int(max_games) > 0 else None
    seen: set[int] = set()
    chosen: List[Tuple[int, str]] = []
    for year in sorted(members_by_year, reverse=True):
        for member in reversed(members_by_year[year]):
            if remaining == 0:
                break
            gid = _stable_game_id(member)
            if gid in seen:
                continue
            seen.add(gid)
            chosen.append((int(year), member))
            if remaining is not None:
                remaining -= 1
        if remaining == 0:
            break
    chosen.sort()
    return chosen


def select_tenhou_refs(
    members_by_year: Dict[int, List[str]],
    *,
    max_games: int = DEFAULT_MAX_GAMES,
    data_dir: Path | str = "data/tenhou_houou",
    selection: Literal["newest", "balanced"] = "newest",
) -> List[TenhouRef]:
    """Choose a deterministic subset; ``newest`` takes the most recent games.

    Houou's average strength rises over time, so the newest N games are the most
    competitive training signal.  ``balanced`` keeps the older year-spread
    sampling (useful for ablations).  Refs are always emitted oldest-to-newest so
    the chronological 95/5 split keeps the newest 5% as validation.
    """
    if selection not in ("newest", "balanced"):
        raise ValueError(f"selection must be 'newest' or 'balanced', got {selection!r}")
    if selection == "newest":
        chosen = _select_newest_members(members_by_year, int(max_games))
    else:
        counts = {y: len(names) for y, names in members_by_year.items()}
        quotas = _allocate_quotas(counts, int(max_games))
        chosen = []
        for year in sorted(members_by_year):
            names = members_by_year[year]
            chosen.extend((year, names[int(idx)]) for idx in _even_indices(len(names), quotas[year]))

    base = Path(data_dir)
    refs: List[TenhouRef] = []
    seen: set[int] = set()
    for year, member in chosen:
        gid = _stable_game_id(member)
        if gid in seen:
            continue
        seen.add(gid)
        archive = base / tar_name_for_year(year)
        if not archive.exists():
            archive = base / f"tenhou-houou-{year}"
        refs.append(TenhouRef(archive=archive, member=member, year=int(year), order=len(refs), game_id=gid))
    return refs


def _year_counts(refs: Sequence[TenhouRef]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for ref in refs:
        key = str(int(ref.year))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def split_tenhou_refs(
    refs: Sequence[TenhouRef],
    train_ratio: float = 0.95,
) -> Tuple[List[TenhouRef], List[TenhouRef]]:
    """Chronological 95/5 split by game/hanchan ID, never by decision step."""
    if len(refs) < 2:
        raise ValueError(f"Need at least 2 Tenhou refs for a train/val split, got {len(refs)}")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    n_train = max(1, min(len(refs) - 1, int(round(len(refs) * train_ratio))))
    return list(refs[:n_train]), list(refs[n_train:])


# ---------------------------------------------------------------------------
# Log reading
# ---------------------------------------------------------------------------


def _decompress_zst(raw: bytes) -> bytes:
    try:
        import zstandard as zstd
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "Reading .mjai.json.zst Tenhou logs requires `zstandard`; "
            "install the project's `tenhou` extra or `pip install zstandard`."
        ) from exc
    return zstd.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()


def _strip_private_fields(events: List[dict]) -> List[dict]:
    if events and events[0].get("type") == "start_game":
        events[0].pop("names", None)
        # A synthetic MahJax log still carries the RNG seed; drop it so the test
        # and the real-data path exercise the same seedless reconstruction.
        events[0].pop("mahjax", None)
    return events


def is_eligible_tenhou_events(events: Sequence[dict]) -> bool:
    """Rule-purity filter: 4-player hanchan, aka-ari, kuitan-ari, no dirty markers."""
    if not events:
        return False
    start = events[0]
    if start.get("type") != "start_game":
        return False
    if int(start.get("kyoku_first", -1)) != 0:
        return False
    if not bool(start.get("aka_flag", False)):
        return False
    if start.get("sanma") or start.get("tonpu"):
        return False
    for ev in events:
        etype = str(ev.get("type", "")).lower()
        if etype in _DIRTY_EVENT_TYPES:
            return False
        if ev.get("disconnected") or ev.get("autoplay") or ev.get("is_bot"):
            return False
    return True


class TenhouReader:
    """Reads selected members from tar archives, keeping one handle open per archive."""

    def __init__(self, verbose: bool = False) -> None:
        self._verbose = bool(verbose)
        self._tars: Dict[Path, tarfile.TarFile] = {}
        self._members: Dict[Path, Dict[str, tarfile.TarInfo]] = {}

    def close(self) -> None:
        for tf in self._tars.values():
            tf.close()
        self._tars.clear()
        self._members.clear()

    def __enter__(self) -> "TenhouReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _tar(self, path: Path) -> Tuple[tarfile.TarFile, Dict[str, tarfile.TarInfo]]:
        tf = self._tars.get(path)
        if tf is None:
            tf = tarfile.open(path, mode="r:")
            self._tars[path] = tf
            self._members[path] = {m.name: m for m in tf.getmembers() if m.isfile()}
        return tf, self._members[path]

    def read_events(self, ref: TenhouRef) -> List[dict]:
        archive = Path(ref.archive)
        if archive.is_dir():
            path = archive / ref.member
            raw = path.read_bytes()
        else:
            tf, members = self._tar(archive)
            info = members.get(ref.member)
            if info is None:
                raise KeyError(f"{ref.member} not found in {archive}")
            fh = tf.extractfile(info)
            if fh is None:
                raise OSError(f"could not extract {ref.member} from {archive}")
            raw = fh.read()
        if ref.member.endswith(".zst"):
            raw = _decompress_zst(raw)
        text = raw.decode("utf-8")
        events = [json.loads(line) for line in text.splitlines() if line.strip()]
        return _strip_private_fields(events)


# ---------------------------------------------------------------------------
# Batched JAX replay
# ---------------------------------------------------------------------------


@dataclass
class RoundJob:
    deck: np.ndarray
    round_num: int
    honba: int
    kyotaku: int
    dealer: int
    init_wind: np.ndarray
    scores: np.ndarray
    ev_actors: np.ndarray
    ev_actions: np.ndarray
    n_events: int
    game_id: int
    ref_order: int
    final_rank: np.ndarray  # (4,) uint8, index by acting seat


@dataclass
class GameBatch:
    """Rounds from one or more whole games, emitted by the background producer."""

    jobs: List[RoundJob]
    games_processed: int = 0
    rounds_parsed: int = 0
    rounds_lost_in_parse: int = 0
    last_ref_order: int = -1
    # Per-ref parse counters, released only once that game's steps are appended.
    ref_stats: Dict[int, Tuple[int, int]] = field(default_factory=dict)


def build_ach_replayer(
    *,
    max_steps_per_round: int = DEFAULT_MAX_STEPS_PER_ROUND,
    use_pmap: bool = False,
):
    """JIT/PMAP replay of reconstructed Tenhou walls into ACH Phase 0 features."""
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="confirm")
    dummy_key = jax.random.PRNGKey(0)

    def replay_one_round(
        deck: jnp.ndarray,
        round_num: jnp.ndarray,
        honba: jnp.ndarray,
        kyotaku: jnp.ndarray,
        dealer: jnp.ndarray,
        init_wind: jnp.ndarray,
        scores: jnp.ndarray,
        ev_actors: jnp.ndarray,
        ev_actions: jnp.ndarray,
        n_events: jnp.ndarray,
    ):
        st0 = _init_round_state_from_deck(
            deck,
            round_num,
            honba,
            kyotaku,
            dealer,
            init_wind,
            scores,
        )
        max_ev = ev_actions.shape[0]

        def step_body(carry, _):
            st, cursor, done, desynced = carry
            cp = st.current_player.astype(jnp.int32)
            mask = st.legal_action_mask.astype(jnp.bool_)
            round_over = st.round_state.terminated_round | st.terminated | st.truncated
            active = (~done) & (~desynced) & (~round_over)

            has_ev = cursor < n_events
            safe_c = jnp.clip(cursor, 0, max_ev - 1)
            tgt_actor = ev_actors[safe_c].astype(jnp.int32)
            tgt_action = ev_actions[safe_c].astype(jnp.int32)
            safe_act = jnp.clip(tgt_action, 0, Action.NUM_ACTION - 1)

            direct_match = has_ev & (tgt_actor == cp) & mask[safe_act]
            is_discard_act = (tgt_action >= 0) & (tgt_action < 37)
            alt_tsumo = (
                has_ev
                & (tgt_actor == cp)
                & is_discard_act
                & (~mask[safe_act])
                & (st.round_state.last_draw.astype(jnp.int32) == tgt_action)
                & mask[Action.TSUMOGIRI]
            )
            kyuushu_match = (
                has_ev
                & (tgt_actor < 0)
                & (tgt_action == Action.KYUUSHU)
                & mask[Action.KYUUSHU]
            )
            can_pass = mask[Action.PASS]

            matched_ev = direct_match | alt_tsumo | kyuushu_match
            chosen_action = jnp.where(
                direct_match,
                safe_act,
                jnp.where(
                    alt_tsumo,
                    jnp.int32(Action.TSUMOGIRI),
                    jnp.where(
                        kyuushu_match,
                        jnp.int32(Action.KYUUSHU),
                        jnp.where(can_pass, jnp.int32(Action.PASS), jnp.int32(Action.DUMMY)),
                    ),
                ),
            )

            step_ok = active & (matched_ev | can_pass)
            step_desync = active & (~matched_ev) & (~can_pass)
            new_cursor = jnp.where(active & matched_ev, cursor + 1, cursor)

            enc = encode_full_phase0_step(clean_auto_reset_state(st))
            enc_out = {
                "spatial_obs": enc["spatial_obs"].astype(jnp.float16),
                "event_tokens": enc["event_tokens"].astype(jnp.int8),
                "event_mask": enc["event_mask"].astype(jnp.bool_),
                "legal_mask": enc["legal_mask"].astype(jnp.bool_),
                "priv_opp_hands": enc["priv_opp_hands"].astype(jnp.uint8),
                "priv_opp_red": enc["priv_opp_red"].astype(jnp.uint8),
                "priv_live_wall": enc["priv_live_wall"].astype(jnp.uint8),
                "belief_counts": enc["belief_counts"].astype(jnp.uint8),
                "opp_tenpai": enc["opp_tenpai"].astype(jnp.uint8),
                "opp_hand_sizes": enc["opp_hand_sizes"].astype(jnp.uint8),
                "round_num": enc["round_num"].astype(jnp.int8),
                "rem_wall": enc["rem_wall"].astype(jnp.int16),
                "opp_riichi": enc["opp_riichi"].astype(jnp.bool_),
                "opp_meld_counts": enc["opp_meld_counts"].astype(jnp.int8),
            }

            next_st = jax.lax.cond(
                step_ok,
                lambda: env.step(st, chosen_action, dummy_key),
                lambda: st,
            )
            next_done = done | round_over | (
                step_ok
                & (
                    next_st.round_state.terminated_round
                    | next_st.terminated
                    | (chosen_action == Action.KYUUSHU)
                )
            )
            next_desync = desynced | step_desync
            # The doc skips forced steps (`num_legal == 1`) from the policy loss
            # while keeping them in the replay so the event stream and river stay
            # complete.  They are replayed here but never written.
            nontrivial = jnp.sum(mask, dtype=jnp.int32) > 1
            out = (step_ok & nontrivial, enc_out, chosen_action.astype(jnp.int32), cp)
            return (next_st, new_cursor, next_done, next_desync), out

        init_carry = (st0, jnp.int32(0), jnp.bool_(False), jnp.bool_(False))
        (_, final_cursor, final_done, final_desync), seq = jax.lax.scan(
            step_body, init_carry, None, length=max_steps_per_round
        )
        safe_fc = jnp.clip(final_cursor, 0, max_ev - 1)
        # A normal exhaustive draw auto-terminates on the last discard, before
        # the log's trailing `ryukyoku` marker; a kyuushu action consumes it.
        trailing_ryu = (final_cursor == n_events - 1) & (ev_actions[safe_fc] == Action.KYUUSHU)
        consumed_ok = (final_cursor >= n_events) | trailing_ryu
        round_clean = (~final_desync) & final_done & consumed_ok & (n_events > 0)
        return seq, round_clean

    def replay_batch(
        decks,
        round_nums,
        honbas,
        kyotakus,
        dealers,
        init_winds,
        scores,
        ev_actors,
        ev_actions,
        n_events,
    ):
        seq, round_clean = jax.vmap(replay_one_round)(
            decks,
            round_nums,
            honbas,
            kyotakus,
            dealers,
            init_winds,
            scores,
            ev_actors,
            ev_actions,
            n_events,
        )
        step_ok, enc, actions, cps = seq
        valid_mask = step_ok & round_clean[:, None]
        return valid_mask, round_clean, enc, actions, cps

    if use_pmap:
        return jax.pmap(replay_batch)
    return jax.jit(replay_batch)


# ---------------------------------------------------------------------------
# Shard writing with whole-game boundaries and resume
# ---------------------------------------------------------------------------


class _SplitWriter:
    def __init__(
        self,
        out_dir: Path,
        *,
        split: str,
        shard_size: int,
        shard_format: Literal["npz", "memmap"],
        compress: bool,
        compresslevel: int,
        resume: bool,
        verbose: bool,
        fingerprint: str = "",
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.shard_size = max(1, int(shard_size))
        self.shard_format = shard_format
        self.compress = bool(compress)
        self.compresslevel = int(compresslevel)
        self.verbose = bool(verbose)
        self.fingerprint = str(fingerprint)
        self.buf: Dict[str, List[np.ndarray]] = {k: [] for k in SHARD_DTYPES}
        self.buffered = 0
        self.shard_idx = 0
        self.shards: List[Path] = []
        self.last_ref_order = -1
        self.stats: Dict[str, int] = {
            "games_processed": 0,
            "rounds_parsed": 0,
            "rounds_clean": 0,
            "rounds_desync": 0,
            "rounds_lost_in_parse": 0,
            "steps_written": 0,
        }
        self.start_ref_index = 0
        self.completed_summary: Optional[Dict[str, Any]] = None
        self._read_resume(resume)

    def _existing_shards(self) -> List[Path]:
        if self.shard_format == "npz":
            paths = sorted(self.out_dir.glob("phase0_shard_*.npz"))
        else:
            paths = sorted(p for p in self.out_dir.glob("phase0_shard_*.memmap") if p.is_dir())
        # Keep only the contiguous prefix; a crash can leave a tail partial.
        out: List[Path] = []
        for i, p in enumerate(paths):
            if p.name.startswith(f"phase0_shard_{i:05d}"):
                out.append(p)
            else:
                break
        return out

    def _check_fingerprint(self, payload: Dict[str, Any]) -> None:
        if self.fingerprint and payload.get("fingerprint") not in (None, self.fingerprint):
            raise RuntimeError(
                f"{self.out_dir}: existing shards were built from a different selection/config; "
                "rerun with --force or restore the original --years/--max-games."
            )

    def _read_resume(self, resume: bool) -> None:
        existing = self._existing_shards()
        if not existing:
            return
        progress_path = self.out_dir / "progress.json"
        manifest_path = self.out_dir / "manifest.json"
        if not resume:
            for p in existing:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink(missing_ok=True)
            progress_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            return
        if not progress_path.exists() and manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            if manifest.get("completed") and isinstance(manifest.get("summary"), dict):
                self._check_fingerprint(manifest)
                summary = manifest["summary"]
                expected = int(summary.get("num_shards", -1))
                if expected != len(existing):
                    raise RuntimeError(
                        f"{self.out_dir}: completed manifest declares {expected} shard(s), "
                        f"found {len(existing)}; rerun with --force to reconvert."
                    )
                self.completed_summary = summary
                if self.verbose:
                    print(f"[Tenhou:{self.split}] already complete; reusing shards", flush=True)
                return
        if not progress_path.exists():
            raise RuntimeError(
                f"{self.out_dir} already has {len(existing)} shard(s) but no progress.json. "
                "Refusing to append duplicates; rerun with --force to reconvert."
            )
        prog = json.loads(progress_path.read_text(encoding="utf-8"))
        self._check_fingerprint(prog)
        next_idx = int(prog.get("next_shard_idx", 0))
        if not (0 < next_idx <= len(existing)):
            raise RuntimeError(f"invalid next_shard_idx={next_idx} for {len(existing)} existing shards")
        for extra in existing[next_idx:]:
            if extra.is_dir():
                shutil.rmtree(extra)
            else:
                extra.unlink(missing_ok=True)
        self.shard_idx = next_idx
        self.shards = list(existing[:next_idx])
        self.start_ref_index = int(prog.get("next_ref_index", 0))
        self.last_ref_order = self.start_ref_index - 1
        for k in self.stats:
            if k in prog.get("stats", {}):
                self.stats[k] = int(prog["stats"][k])
        if self.verbose:
            print(
                f"[Tenhou:{self.split}] resume from ref #{self.start_ref_index}, "
                f"shard {self.shard_idx:05d}, {len(self.shards)} shard(s)",
                flush=True,
            )

    def _write_progress(self) -> None:
        payload = {
            "split": self.split,
            "fingerprint": self.fingerprint,
            "completed": False,
            "next_ref_index": int(self.last_ref_order + 1),
            "next_shard_idx": int(self.shard_idx),
            "shards_written": [str(p) for p in self.shards],
            "stats": self.stats,
        }
        path = self.out_dir / "progress.json"
        tmp = self.out_dir / ".progress.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _flush(self) -> None:
        if self.buffered <= 0:
            return
        arrays = {k: np.concatenate(v, axis=0) for k, v in self.buf.items() if v}
        for v in self.buf.values():
            v.clear()
        path = save_shard(
            self.out_dir,
            self.shard_idx,
            arrays,
            shard_format=self.shard_format,
            compress=self.compress,
            compresslevel=self.compresslevel,
        )
        self.shards.append(path)
        self.shard_idx += 1
        self.buffered = 0
        self._write_progress()
        if self.verbose:
            print(
                f"[Tenhou:{self.split}] shard {self.shard_idx - 1:05d} | "
                f"games={self.stats['games_processed']} "
                f"clean={self.stats['rounds_clean']}/"
                f"{self.stats['rounds_clean'] + self.stats['rounds_desync']} "
                f"steps={self.stats['steps_written']:,}",
                flush=True,
            )

    def append_game(
        self,
        arrays: Dict[str, np.ndarray],
        ref_order: int,
        *,
        rounds_parsed: int = 0,
        rounds_lost_in_parse: int = 0,
        rounds_clean: int = 0,
        rounds_desync: int = 0,
    ) -> None:
        n = int(arrays["action_id"].shape[0])
        if n <= 0:
            return
        # Flush before counting the new game: progress.json must never record
        # stats for steps that are still only in this process's buffer.
        if self.buffered > 0 and self.buffered + n > self.shard_size:
            self._flush()
        for k in SHARD_DTYPES:
            self.buf[k].append(np.asarray(arrays[k], dtype=SHARD_DTYPES[k]))
        self.buffered += n
        self.stats["games_processed"] += 1
        self.stats["rounds_parsed"] += int(rounds_parsed)
        self.stats["rounds_lost_in_parse"] += int(rounds_lost_in_parse)
        self.stats["rounds_clean"] += int(rounds_clean)
        self.stats["rounds_desync"] += int(rounds_desync)
        self.stats["steps_written"] += n
        self.last_ref_order = max(self.last_ref_order, int(ref_order))
        if self.buffered >= self.shard_size:
            self._flush()

    def finish(self) -> Dict[str, Any]:
        self._flush()
        total = self.stats["rounds_clean"] + self.stats["rounds_desync"]
        summary = {
            **self.stats,
            "split": self.split,
            "num_shards": len(self.shards),
            "shards_written": [str(p) for p in self.shards],
            "clean_round_rate": (self.stats["rounds_clean"] / total) if total else 1.0,
            "total_mb": sum(p.stat().st_size if p.is_file() else 0 for p in self.shards) / (1024**2),
        }
        path = self.out_dir / "manifest.json"
        tmp = self.out_dir / ".manifest.json.tmp"
        tmp.write_text(
            json.dumps({"completed": True, "fingerprint": self.fingerprint, "summary": summary}, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)
        (self.out_dir / "progress.json").unlink(missing_ok=True)
        return summary


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass
class TenhouBuildResult:
    train: Dict[str, Any]
    val: Dict[str, Any]
    manifest: Dict[str, Any]


def _job_batches(
    refs: Sequence[TenhouRef],
    reader: TenhouReader,
    *,
    start_ref_index: int,
    global_batch: int,
    max_events_per_round: int,
    verbose: bool,
) -> Iterator[GameBatch]:
    """Parse logs in order and pack whole games into <= global_batch round batches."""
    cur_jobs: List[RoundJob] = []
    cur_games = 0
    cur_rounds = 0
    cur_lost = 0
    cur_last_ref = -1
    cur_ref_stats: Dict[int, Tuple[int, int]] = {}
    total_games = 0
    t0 = time.perf_counter()

    for local_idx, ref in enumerate(refs[start_ref_index:], start=int(start_ref_index)):
        events = reader.read_events(ref)
        if not is_eligible_tenhou_events(events):
            continue
        n_kyoku = sum(1 for e in events if e.get("type") == "start_kyoku")
        rounds = parse_mjai_events_to_rounds(events, max_events_per_round=max_events_per_round)
        if not rounds:
            continue
        ranks = np.argmax(rounds[0].final_rank_matrix_4x4, axis=-1).astype(np.uint8)
        jobs: List[RoundJob] = []
        for pr in rounds:
            if pr.n_events <= 0:
                continue
            jobs.append(
                RoundJob(
                    deck=np.asarray(pr.deck, dtype=np.int8),
                    round_num=int(pr.round_num),
                    honba=int(pr.honba),
                    kyotaku=int(pr.kyotaku),
                    dealer=int(pr.dealer),
                    init_wind=np.asarray(pr.init_wind, dtype=np.int8),
                    scores=np.asarray(pr.scores, dtype=np.int32),
                    ev_actors=np.asarray(pr.ev_actors, dtype=np.int8),
                    ev_actions=np.asarray(pr.ev_actions, dtype=np.int32),
                    n_events=int(pr.n_events),
                    game_id=int(ref.game_id),
                    ref_order=int(local_idx),
                    final_rank=ranks,
                )
            )
        if not jobs:
            continue
        total_games += 1
        ref_parsed = len(jobs)
        ref_lost = max(0, n_kyoku - len(rounds))
        if cur_jobs and len(cur_jobs) + len(jobs) > global_batch:
            yield GameBatch(
                cur_jobs,
                games_processed=cur_games,
                rounds_parsed=cur_rounds,
                rounds_lost_in_parse=cur_lost,
                last_ref_order=cur_last_ref,
                ref_stats=cur_ref_stats,
            )
            cur_jobs, cur_games, cur_rounds, cur_lost = [], 0, 0, 0
            cur_ref_stats = {}
        if len(jobs) > global_batch:
            # A pathological marathon game: split it across batches.  The host
            # keeps one pending game, so its steps are still written contiguously.
            for off in range(0, len(jobs), global_batch):
                chunk = jobs[off : off + global_batch]
                is_last = off + len(chunk) == len(jobs)
                yield GameBatch(
                    chunk,
                    games_processed=1 if is_last else 0,
                    rounds_parsed=ref_parsed if is_last else 0,
                    rounds_lost_in_parse=ref_lost if is_last else 0,
                    last_ref_order=local_idx if is_last else cur_last_ref,
                    ref_stats={local_idx: (ref_parsed, ref_lost)} if is_last else {},
                )
            cur_last_ref = local_idx
            continue
        cur_jobs.extend(jobs)
        cur_games += 1
        cur_rounds += ref_parsed
        cur_lost += ref_lost
        cur_ref_stats[local_idx] = (ref_parsed, ref_lost)
        cur_last_ref = local_idx
        if verbose and total_games % 500 == 0:
            elapsed = max(time.perf_counter() - t0, 1e-6)
            print(
                f"[Tenhou] parsed {total_games:,} games | {cur_rounds} rounds in batch | "
                f"{total_games / elapsed:.1f} games/s",
                flush=True,
            )
        if len(cur_jobs) >= global_batch:
            yield GameBatch(
                cur_jobs,
                games_processed=cur_games,
                rounds_parsed=cur_rounds,
                rounds_lost_in_parse=cur_lost,
                last_ref_order=cur_last_ref,
                ref_stats=cur_ref_stats,
            )
            cur_jobs, cur_games, cur_rounds, cur_lost = [], 0, 0, 0
            cur_ref_stats = {}
    if cur_jobs:
        yield GameBatch(
            cur_jobs,
            games_processed=cur_games,
            rounds_parsed=cur_rounds,
            rounds_lost_in_parse=cur_lost,
            last_ref_order=cur_last_ref,
            ref_stats=cur_ref_stats,
        )


def _pad_jobs(jobs: List[RoundJob], n: int) -> List[RoundJob]:
    if not jobs:
        return jobs
    return jobs + [jobs[-1]] * max(0, n - len(jobs))


def _batch_arrays(jobs: List[RoundJob]) -> Tuple[Any, ...]:
    max_events = jobs[0].ev_actions.shape[0]
    return (
        np.stack([j.deck for j in jobs], axis=0),
        np.asarray([j.round_num for j in jobs], dtype=np.int8),
        np.asarray([j.honba for j in jobs], dtype=np.int32),
        np.asarray([j.kyotaku for j in jobs], dtype=np.int8),
        np.asarray([j.dealer for j in jobs], dtype=np.int8),
        np.stack([j.init_wind for j in jobs], axis=0),
        np.stack([j.scores for j in jobs], axis=0),
        np.stack([j.ev_actors for j in jobs], axis=0)[:, :max_events],
        np.stack([j.ev_actions for j in jobs], axis=0)[:, :max_events],
        np.asarray([j.n_events for j in jobs], dtype=np.int32),
    )


def _select_pmap_leading(x: Any, n_devices: int) -> Any:
    return np.asarray(x).reshape((n_devices, x.shape[0] // n_devices) + tuple(x.shape[1:]))


def _merge_pmap_leading(x: Any, global_batch: int) -> Any:
    a = np.asarray(x)
    return a.reshape((global_batch,) + a.shape[2:])


def _host_arrays_from_batch(
    out: Any,
    jobs: List[RoundJob],
    n_actual: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    valid_mask, round_clean, enc, actions, cps = out
    valid_mask = np.asarray(valid_mask[:n_actual], dtype=np.bool_)
    round_clean = np.asarray(round_clean[:n_actual], dtype=np.bool_)
    r_idx, t_idx = np.nonzero(valid_mask)
    flat_enc = {k: np.asarray(v[:n_actual])[r_idx, t_idx] for k, v in enc.items()}
    flat_actions = np.asarray(actions[:n_actual], dtype=np.int32)[r_idx, t_idx]
    flat_cps = np.asarray(cps[:n_actual], dtype=np.int32)[r_idx, t_idx]
    return valid_mask, round_clean, flat_enc, flat_actions, flat_cps, r_idx


def _step_arrays(
    flat_enc: Dict[str, np.ndarray],
    flat_actions: np.ndarray,
    flat_cps: np.ndarray,
    r_idx: np.ndarray,
    jobs: List[RoundJob],
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {k: np.asarray(flat_enc[k]) for k in _ENC_KEYS}
    out["action_id"] = np.asarray(flat_actions, dtype=np.uint8)
    gids = np.asarray([jobs[int(i)].game_id for i in r_idx], dtype=np.int64)
    out["game_id"] = gids
    ranks = np.asarray([jobs[int(i)].final_rank for i in r_idx], dtype=np.uint8)
    # ranks has shape (n_steps, 4); gather each acting seat's terminal hanchan rank.
    out["final_rank"] = ranks[np.arange(ranks.shape[0]), flat_cps]
    return out


class _PendingGame:
    def __init__(self) -> None:
        self.game_id: Optional[int] = None
        self.ref_order: int = -1
        self.buf: Dict[str, List[np.ndarray]] = {k: [] for k in SHARD_DTYPES}

    def append(self, gid: int, ref_order: int, arrays: Dict[str, np.ndarray]) -> None:
        if self.game_id is not None and gid != self.game_id:
            raise RuntimeError(f"internal error: game {gid} after unfinished {self.game_id}")
        self.game_id = gid
        self.ref_order = int(ref_order)
        for k in SHARD_DTYPES:
            self.buf[k].append(np.asarray(arrays[k], dtype=SHARD_DTYPES[k]))

    def merged(self) -> Dict[str, np.ndarray]:
        return {k: np.concatenate(v, axis=0) for k, v in self.buf.items() if v}

    def clear(self) -> None:
        for v in self.buf.values():
            v.clear()
        self.game_id = None
        self.ref_order = -1


def _finalize_game(
    writer: _SplitWriter,
    pending: _PendingGame,
    parse_stats_by_ref: Dict[int, Tuple[int, int]],
    round_stats_by_gid: Dict[int, List[int]],
) -> None:
    """Append one finished game together with its own stats deltas."""
    gid = int(pending.game_id)
    ref_order = int(pending.ref_order)
    rounds_parsed, rounds_lost = parse_stats_by_ref.pop(ref_order, (0, 0))
    clean, desync = round_stats_by_gid.pop(gid, (0, 0))
    writer.append_game(
        pending.merged(),
        ref_order,
        rounds_parsed=rounds_parsed,
        rounds_lost_in_parse=rounds_lost,
        rounds_clean=clean,
        rounds_desync=desync,
    )
    pending.clear()


def _consume_flat_steps(
    arrays: Dict[str, np.ndarray],
    *,
    writer: _SplitWriter,
    pending: _PendingGame,
    ref_of_game: Dict[int, int],
    parse_stats_by_ref: Dict[int, Tuple[int, int]],
    round_stats_by_gid: Dict[int, List[int]],
) -> None:
    """Split a flat step batch into contiguous per-game runs and finalize whole games."""
    gids = np.asarray(arrays["game_id"], dtype=np.int64)
    if gids.size == 0:
        return
    boundaries = np.r_[0, np.flatnonzero(gids[1:] != gids[:-1]) + 1, gids.size]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        gid = int(gids[a])
        ref_order = ref_of_game.get(gid, -1)
        run = {k: v[a:b] for k, v in arrays.items()}
        if pending.game_id is not None and gid != pending.game_id:
            _finalize_game(writer, pending, parse_stats_by_ref, round_stats_by_gid)
        pending.append(gid, ref_order, run)


def _selection_fingerprint(
    refs: Sequence[TenhouRef],
    *,
    split: str,
    max_events_per_round: int,
    max_steps_per_round: int,
    shard_format: str,
) -> str:
    """Identify exactly which games/knobs produced a split's shards.

    Resume appends to the last complete shard, so it must refuse when the
    deterministic selection changed (``--years`` / ``--max-games`` / ratio) or
    when replay limits changed; otherwise the split would silently mix two
    different datasets.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(
        f"tenhou-v1|split={split}|events={int(max_events_per_round)}|"
        f"steps={int(max_steps_per_round)}|format={shard_format}\n".encode("utf-8")
    )
    for ref in refs:
        h.update(f"{ref.year}\t{ref.order}\t{ref.member}\n".encode("utf-8"))
    return h.hexdigest()


def _tenhou_producer(
    q: "queue.Queue[Optional[GameBatch]]",
    refs: Sequence[TenhouRef],
    *,
    start: int,
    global_batch: int,
    max_events_per_round: int,
    cancel: threading.Event,
    errors: List[BaseException],
    verbose: bool,
) -> None:
    """Parse games in a background thread and feed replay batches to the consumer."""
    try:
        with TenhouReader(verbose=verbose) as reader:
            for batch in _job_batches(
                refs,
                reader,
                start_ref_index=start,
                global_batch=global_batch,
                max_events_per_round=max_events_per_round,
                verbose=verbose,
            ):
                if cancel.is_set():
                    return
                q.put(batch)
    except BaseException as exc:  # propagate to the consumer
        errors.append(exc)
    finally:
        # The sentinel must reach the consumer on the success path; if the run is
        # being cancelled the consumer is already gone, so do not block forever.
        while True:
            try:
                q.put(None, timeout=0.5)
                break
            except queue.Full:
                if cancel.is_set():
                    break


def _stop_producer(
    q: "queue.Queue[Optional[GameBatch]]",
    thread: threading.Thread,
    cancel: threading.Event,
) -> None:
    """Unblock a producer waiting on a full queue, then join it."""
    cancel.set()
    deadline = time.monotonic() + 30.0
    while thread.is_alive() and time.monotonic() < deadline:
        try:
            q.get_nowait()
        except queue.Empty:
            time.sleep(0.01)
    thread.join(timeout=1.0)


def build_phase0_shards_from_tenhou_refs(
    refs: Sequence[TenhouRef],
    out_dir: Path | str,
    *,
    split: str,
    start_ref_index: int = 0,
    round_batch_size: int = 256,
    max_steps_per_round: int = DEFAULT_MAX_STEPS_PER_ROUND,
    max_events_per_round: int = DEFAULT_MAX_EVENTS_PER_ROUND,
    shard_size: int = 50_000,
    shard_format: Literal["npz", "memmap"] = "npz",
    compress: bool = True,
    compresslevel: int = 1,
    use_pmap: Optional[bool] = None,
    resume: bool = True,
    min_clean_rate: float = 0.995,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Convert a chronological list of Tenhou refs into compressed ACH shards."""
    n_devices = jax.local_device_count()
    if use_pmap is None:
        use_pmap = n_devices > 1
    per_dev = max(1, math.ceil(int(round_batch_size) / n_devices))
    global_batch = per_dev * n_devices
    replayer = build_ach_replayer(
        max_steps_per_round=max_steps_per_round,
        use_pmap=bool(use_pmap),
    )

    writer = _SplitWriter(
        Path(out_dir),
        split=split,
        shard_size=shard_size,
        shard_format=shard_format,
        compress=compress,
        compresslevel=compresslevel,
        resume=resume,
        verbose=verbose,
        fingerprint=_selection_fingerprint(
            refs,
            split=split,
            max_events_per_round=max_events_per_round,
            max_steps_per_round=max_steps_per_round,
            shard_format=shard_format,
        ),
    )
    if writer.completed_summary is not None:
        return writer.completed_summary
    start = max(int(start_ref_index), int(writer.start_ref_index))
    ref_of_game = {int(r.game_id): int(i) for i, r in enumerate(refs[start:], start=start)}
    q: "queue.Queue[Optional[GameBatch]]" = queue.Queue(maxsize=3)
    producer_error: List[BaseException] = []
    pending = _PendingGame()
    parse_stats_by_ref: Dict[int, Tuple[int, int]] = {}
    round_stats_by_gid: Dict[int, List[int]] = {}

    cancel = threading.Event()
    thread = threading.Thread(
        target=_tenhou_producer,
        args=(q, refs),
        kwargs={
            "start": start,
            "global_batch": global_batch,
            "max_events_per_round": max_events_per_round,
            "cancel": cancel,
            "errors": producer_error,
            "verbose": verbose,
        },
        daemon=True,
    )
    thread.start()
    if verbose:
        print(
            f"[Tenhou:{split}] refs={len(refs) - start:,} batch={per_dev}/dev "
            f"({global_batch}) devices={n_devices} pmap={bool(use_pmap)}",
            flush=True,
        )

    t0 = time.perf_counter()
    try:
        while True:
            batch = q.get()
            if batch is None:
                break
            if producer_error:
                raise producer_error[0]
            parse_stats_by_ref.update(batch.ref_stats)
            if not batch.jobs:
                continue
            padded = _pad_jobs(list(batch.jobs), global_batch)
            inputs = _batch_arrays(padded)
            if use_pmap:
                inputs = tuple(_select_pmap_leading(x, n_devices) for x in inputs)
            out = replayer(*inputs)
            out = jax.device_get(out)
            if use_pmap:
                valid, clean, enc, actions, cps = out
                valid = _merge_pmap_leading(valid, global_batch)
                clean = _merge_pmap_leading(clean, global_batch)
                enc = {k: _merge_pmap_leading(v, global_batch) for k, v in enc.items()}
                actions = _merge_pmap_leading(actions, global_batch)
                cps = _merge_pmap_leading(cps, global_batch)
                out = (valid, clean, enc, actions, cps)
            n_actual = len(batch.jobs)
            valid_mask, round_clean, flat_enc, flat_actions, flat_cps, r_idx = _host_arrays_from_batch(
                out, batch.jobs, n_actual
            )
            for job, ok in zip(batch.jobs[:n_actual], round_clean):
                counts = round_stats_by_gid.setdefault(int(job.game_id), [0, 0])
                counts[0 if bool(ok) else 1] += 1
            if r_idx.size == 0:
                continue
            arrays = _step_arrays(flat_enc, flat_actions, flat_cps, r_idx, batch.jobs)
            _consume_flat_steps(
                arrays,
                writer=writer,
                pending=pending,
                ref_of_game=ref_of_game,
                parse_stats_by_ref=parse_stats_by_ref,
                round_stats_by_gid=round_stats_by_gid,
            )
    finally:
        # A failed conversion (e.g. compile OOM) must not leak the producer; it is
        # a daemon thread and in-process runs outlive it.
        _stop_producer(q, thread, cancel)
    if producer_error:
        raise producer_error[0]
    if pending.game_id is not None:
        _finalize_game(writer, pending, parse_stats_by_ref, round_stats_by_gid)
    result = writer.finish()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    total_rounds = result["rounds_clean"] + result["rounds_desync"]
    result["rounds_parsed"] = int(result["rounds_parsed"])
    result["rounds_lost_in_parse"] = int(result["rounds_lost_in_parse"])
    result["steps_per_sec"] = float(result["steps_written"] / elapsed)
    result["elapsed_s"] = float(elapsed)
    if total_rounds and result["clean_round_rate"] < float(min_clean_rate):
        raise RuntimeError(
            f"[Tenhou:{split}] clean round rate {result['clean_round_rate']:.4f} "
            f"< {min_clean_rate:.4f}; inspect desync rounds before training."
        )
    return result


def _is_compile_oom(exc: BaseException) -> bool:
    """True for XLA's compile-time HBM exhaustion (TPU E1000 / device OOM)."""
    message = str(exc)
    return (
        isinstance(exc, Exception)
        and "RESOURCE_EXHAUSTED" in message
        and ("memory" in message.lower() or "oom" in message.lower())
    )


def _build_split_with_oom_retry(
    split: str,
    build: Callable[[int], Dict[str, Any]],
    *,
    round_batch_size: int,
    verbose: bool,
) -> Dict[str, Any]:
    """Halve the replay batch until XLA can compile it on this device."""
    batch = max(1, int(round_batch_size))
    while True:
        try:
            return build(batch)
        except Exception as exc:
            if batch <= 1 or not _is_compile_oom(exc):
                raise
            smaller = max(1, batch // 2)
            if verbose:
                print(
                    f"[Tenhou:{split}] compile OOM at round_batch_size={batch}; retrying with {smaller}",
                    flush=True,
                )
            batch = smaller


def build_phase0_shards_from_tenhou(
    years: Sequence[int] = DEFAULT_YEARS,
    data_dir: Path | str = "data/tenhou_houou",
    out_dir: Path | str = "data/ach_phase0_tenhou",
    *,
    max_games: int = DEFAULT_MAX_GAMES,
    train_ratio: float = 0.95,
    selection: Literal["newest", "balanced"] = "newest",
    round_batch_size: int = 256,
    max_steps_per_round: int = DEFAULT_MAX_STEPS_PER_ROUND,
    max_events_per_round: int = DEFAULT_MAX_EVENTS_PER_ROUND,
    shard_size: int = 50_000,
    shard_format: Literal["npz", "memmap"] = "npz",
    compress: bool = True,
    compresslevel: int = 1,
    use_pmap: Optional[bool] = None,
    resume: bool = True,
    min_clean_rate: float = 0.995,
    verbose: bool = True,
) -> TenhouBuildResult:
    """Discover, split and convert the requested Tenhou years into ACH shards."""
    members = list_tenhou_members(years, data_dir)
    refs = select_tenhou_refs(members, max_games=max_games, data_dir=data_dir, selection=selection)
    train_refs, val_refs = split_tenhou_refs(refs, train_ratio=train_ratio)
    if verbose:
        print(
            f"[Tenhou] years={list(years)} members={{{', '.join(f'{y}:{len(v):,}' for y, v in members.items())}}} "
            f"selected={len(refs):,} train={len(train_refs):,} val={len(val_refs):,}",
            flush=True,
        )
    root = Path(out_dir)

    def _build(refs: Sequence[TenhouRef], split_dir: Path, split: str, batch: int) -> Dict[str, Any]:
        return build_phase0_shards_from_tenhou_refs(
            refs,
            split_dir,
            split=split,
            round_batch_size=batch,
            max_steps_per_round=max_steps_per_round,
            max_events_per_round=max_events_per_round,
            shard_size=shard_size,
            shard_format=shard_format,
            compress=compress,
            compresslevel=compresslevel,
            use_pmap=use_pmap,
            resume=resume,
            min_clean_rate=min_clean_rate,
            verbose=verbose,
        )

    train = _build_split_with_oom_retry(
        "train",
        lambda batch: _build(train_refs, root / "train", "train", batch),
        round_batch_size=round_batch_size,
        verbose=verbose,
    )
    val = _build_split_with_oom_retry(
        "val",
        lambda batch: _build(val_refs, root / "val", "val", batch),
        round_batch_size=round_batch_size,
        verbose=verbose,
    )
    assert_disjoint_game_ids(train["shards_written"], val["shards_written"])
    if int(train.get("steps_written", 0)) <= 0 or int(val.get("steps_written", 0)) <= 0:
        raise RuntimeError(
            f"Tenhou conversion produced an empty split (train={train.get('steps_written')}, "
            f"val={val.get('steps_written')}); increase --max-games or check the year archives."
        )
    manifest = {
        "source": TENHOU_REPO,
        "years": [int(y) for y in years],
        "filters": {
            "players": 4,
            "hanchan_only": True,
            "aka_ari": True,
            "kuitan_ari": True,
            "dirty_events_rejected": True,
        },
        "selection": {
            "max_games": int(max_games),
            "policy": selection,
            "selected_refs": len(refs),
            "train_refs": len(train_refs),
            "val_refs": len(val_refs),
            "train_year_counts": _year_counts(train_refs),
            "val_year_counts": _year_counts(val_refs),
            "game_id_split": "chronological 95/5 by hanchan",
        },
        "train": train,
        "val": val,
    }
    manifest_path = root / "manifest.json"
    tmp = root / ".manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)
    if verbose:
        print(json.dumps(manifest, indent=2), flush=True)
    return TenhouBuildResult(train=train, val=val, manifest=manifest)


__all__ = [
    "DEFAULT_MAX_EVENTS_PER_ROUND",
    "DEFAULT_MAX_GAMES",
    "DEFAULT_MAX_STEPS_PER_ROUND",
    "DEFAULT_YEARS",
    "TENHOU_REPO",
    "TenhouBuildResult",
    "TenhouReader",
    "TenhouRef",
    "build_ach_replayer",
    "build_phase0_shards_from_tenhou",
    "build_phase0_shards_from_tenhou_refs",
    "download_tenhou_years",
    "is_eligible_tenhou_events",
    "list_tenhou_members",
    "select_tenhou_refs",
    "split_tenhou_refs",
]
