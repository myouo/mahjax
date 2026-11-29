# Copyright 2025 The Mahjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import importlib.resources as resources

import jax
import jax.numpy as jnp
import numpy as np

from mahjax._src.types import Array

from .hand import THIRTEEN_ORPHAN_IDX


def load_shanten_cache():
    """Load the 9-column meld-cost table, packed to 2 bits per column.

    The shipped table is ``(2_031_250, 9)`` uint32 with every entry in ``0..3``
    (69.7 MB). Packing the nine 2-bit fields of each row into one uint32 cuts
    the resident table 9x (7.75 MB) and turns ``Shanten.normal``'s 36 uint32
    gathers into 4 gathers plus shifts/masks.
    """
    with resources.as_file(resources.files("mahjax._src.cache").joinpath("shanten_cache.npz")) as path:
        with np.load(path, allow_pickle=False) as data:
            raw = np.asarray(data["data"], dtype=np.uint32)
    if raw.ndim != 2 or raw.shape[1] != 9:
        raise ValueError(f"shanten cache must be (N, 9), got {raw.shape}")
    if int(raw.max()) > 3:
        raise ValueError(f"shanten cache values must fit in 2 bits, got max {int(raw.max())}")
    packed = np.zeros((raw.shape[0],), dtype=np.uint32)
    for col in range(9):
        packed |= raw[:, col] << np.uint32(2 * col)
    return jnp.asarray(packed)


class Shanten:
    # See the link below for the algorithm details.
    # https://github.com/sotetsuk/pgx/pull/123
    CACHE = load_shanten_cache()  # (n_codes,) packed 9x2-bit fields
    # Flatten once at load time to avoid per-instance materialization in XLA.
    CACHE_FLAT = CACHE.reshape(-1)

    @staticmethod
    def _held_candidates(hand: Array) -> tuple[Array, Array]:
        """Top-14 held tile ids (all nonzero counts; a 14-tile hand has at most
        14 distinct ids) and the (14, 34) hands after discarding each."""
        idx = jnp.argsort(-hand, stable=True)[:14]
        eye = jnp.eye(34, dtype=hand.dtype)
        cand = jnp.maximum(hand[None, :] - eye[idx], 0)  # (14, 34)
        return idx, cand

    @staticmethod
    def discard(hand: Array) -> Array:
        # Cond-free formulation: wrapping Shanten.number in lax.cond under the
        # 34-way vmap makes XLA materialize a copy of the CACHE per lane; plain
        # gathers with where compile to ~0 temp memory. Only held tiles can be
        # discarded and there are at most 14 of them, so the other 20 lanes are
        # filled with the same sentinel they always got.
        idx, cand = Shanten._held_candidates(hand)
        res = jax.vmap(Shanten.number)(cand)  # (14,)
        res = jnp.where(hand[idx] > 0, res, jnp.int32(6))
        return jnp.full((34,), jnp.int32(6), dtype=jnp.int32).at[idx].set(res)

    @staticmethod
    def detailed_discard(hand: Array) -> Array:
        # See discard() for why this avoids lax.cond and scans only held tiles.
        idx, cand = Shanten._held_candidates(hand)
        res = jax.vmap(Shanten.detailed_number)(cand)  # (14, 3)
        res = jnp.where((hand[idx] > 0)[:, None], res, jnp.int32(6))
        return jnp.full((34, 3), jnp.int32(6), dtype=jnp.int32).at[idx].set(res)

    # Sentinel meaning "the hand does not hold this tile" in
    # detailed_discard_shanten. It must sit above every reachable normalized
    # value; the widest column is thirteen orphans, which tops out at 13.
    NOT_IN_HAND: int = 14

    @staticmethod
    def detailed_discard_shanten(hand: Array, fill: int = 14) -> Array:
        """Standard-notation shanten after discarding each tile type, split by hand shape.

        Returns ``(34, 3)`` with columns ``[normal, seven pairs, thirteen orphans]``,
        each already in standard shanten notation (the ``- 1`` that :meth:`number`
        applies), so ``out.min(axis=1) == Shanten.discard(hand)`` on held tiles.

        Reachable ranges are ``[0, 8]`` / ``[0, 13]`` / ``[0, 13]``. Note the normal
        column is *not* bounded by 6: the combined shanten is, but only because the
        seven-pairs and thirteen-orphans decompositions undercut the normal one on
        exactly the hands where it is worst. ``min(axis=1)`` is in ``[0, 6]``.

        13 is therefore attainable and :attr:`NOT_IN_HAND` == 14 clears it by exactly
        one. Do not lower the sentinel.

        This is the observation-facing variant of :meth:`detailed_discard`, which
        returns *raw* costs and fills absent tiles with ``6`` -- a value that collides
        with real entries in all three columns. ``fill`` defaults to :attr:`NOT_IN_HAND`
        (14), outside every column's range, so "not in hand" stays distinguishable from
        a genuinely awful discard. :meth:`detailed_discard` keeps its old behaviour
        because ``players.py`` depends on it.

        Cost is the same as :meth:`discard`: ``number`` and ``detailed_number`` issue
        the identical normal / seven-pairs / thirteen-orphans trio, so the two extra
        columns are the same cache lookups with a wider output. See :meth:`discard` for
        why this must stay free of ``lax.cond``.
        """
        idx, cand = Shanten._held_candidates(hand)
        res = jax.vmap(Shanten.detailed_number)(cand) - jnp.int32(1)  # (14, 3)
        res = jnp.where((hand[idx] > 0)[:, None], res, jnp.int32(fill))
        return jnp.full((34, 3), jnp.int32(fill), dtype=jnp.int32).at[idx].set(res)

    @staticmethod
    def number(hand: Array) -> Array:
        return (
            jnp.min(
                jnp.array(
                    [
                        Shanten.normal(hand),
                        Shanten.seven_pairs(hand),
                        Shanten.thirteen_orphan(hand),
                    ]
                )
            )
            - 1
        )  # Standard shanten number notation

    @staticmethod
    def detailed_number(hand: Array) -> Array:
        return jnp.array(
            [
                Shanten.normal(hand),
                Shanten.seven_pairs(hand),
                Shanten.thirteen_orphan(hand),
            ]
        )

    @staticmethod
    def seven_pairs(hand: Array) -> Array:
        n_pair = jnp.sum(hand >= 2)
        n_kind = jnp.sum(hand > 0)
        return 7 - n_pair + jax.lax.max(7 - n_kind, 0)

    @staticmethod
    def thirteen_orphan(hand: Array) -> Array:
        n_pair = jnp.sum(hand[THIRTEEN_ORPHAN_IDX] >= 2)
        n_kind = jnp.sum(hand[THIRTEEN_ORPHAN_IDX] > 0)
        return 14 - n_kind - (n_pair > 0)

    @staticmethod
    def normal(hand: Array) -> Array:
        # Marginal meld costs can decrease, so greedy allocation is not exact.
        # Enumerate all allocations of up to four melds and choose the pair suit.
        powers = jnp.asarray([5**i for i in range(8, -1, -1)], dtype=jnp.int32)
        suited = hand[:27].astype(jnp.int32).reshape(3, 9) @ powers
        honors = hand[27:34].astype(jnp.int32) @ powers[2:] + 5**9
        codes = jnp.concatenate([suited, honors[None]])
        packed = jnp.take(Shanten.CACHE_FLAT, codes)  # (4,) one gather per suit/honors code
        shifts = jnp.arange(9, dtype=jnp.uint32) * jnp.uint32(2)
        rows = ((packed[:, None] >> shifts[None, :]) & jnp.uint32(3)).astype(jnp.int32)

        # Cache columns: four meld increments, pair cost, four increments with a pair.
        zero = jnp.zeros((4, 1), dtype=jnp.int32)
        without_pair = jnp.concatenate([zero, jnp.cumsum(rows[:, :4], axis=1)], axis=1)
        with_pair = rows[:, 4:5] + jnp.concatenate([zero, jnp.cumsum(rows[:, 5:], axis=1)], axis=1)
        allocations = jnp.asarray(
            [
                (a, b, c, d)
                for a in range(5)
                for b in range(5 - a)
                for c in range(5 - a - b)
                for d in range(5 - a - b - c)
            ],
            dtype=jnp.int32,
        )
        suits = jnp.arange(4)[None, :]
        costs = without_pair[suits, allocations]
        pair_extra = with_pair[suits, allocations] - costs
        totals = costs.sum(axis=1) + pair_extra.min(axis=1)
        n_set = jnp.minimum(jnp.sum(hand, dtype=jnp.int32) // 3, 4)
        return jnp.min(jnp.where(allocations.sum(axis=1) == n_set, totals, jnp.iinfo(jnp.int32).max)).astype(jnp.int32)
