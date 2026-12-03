"""Static-shape JAX feature & ground-truth encoders for Sovereign-Next Phase 0.

Guarantees:
1. All shapes are strictly static (`spatial_obs: [34, 104]`, `event_tokens: [120, 6]`,
   `event_mask: [120]`, `priv_opp_hands: [3, 34, 4]`, `priv_opp_red: [3, 34, 1]`,
   `priv_live_wall: [34, 4]`) — zero XLA recompilation.
2. Zero hidden information leakage in public features (`spatial_obs`, `event_tokens`, `event_mask`).
3. Teacher `priv_obs` STRICTLY FORBIDS ura-dora indicators and wall draw order — only unordered
   multiset tile counts of opponents' concealed hands (+ red 5s) and live wall outside dead wall.
4. Belief labels (`belief_counts: [34, 4]`) satisfy exact physical conservation:
   `visible_counts[t] + sum(belief_counts[t]) == 4` for every tile type `t in 0..33`.
5. Single-source-of-truth encoder shared by offline shard generation AND online JAX env rollout,
   making Offline-Online Parity (`ach.parity`) exact by construction.
"""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp

from mahjax.common.action import Action
from mahjax.common.constants import NUM_TILE_TYPES_WITH_RED, RED_FIVE_TILE_TYPES
from mahjax.common.meld import EMPTY_MELD, Meld
from mahjax.common.shanten import Shanten
from mahjax.common.tile import River, Tile
from mahjax.mahjong_4p.constants import NUM_PLAYERS
from mahjax.mahjong_4p.observation import _observe_dict
from mahjax.mahjong_4p.state import State
from mahjong_rl.features.obs_2d import (
    NUM_TILES,
    _compute_real_time_rank_onehot,
    _dora_count_plane,
    _scatter_add_34,
    _thermometer_4,
    clean_auto_reset_state,
)
from mahjong_rl.features.obs_v6 import _compute_exact_genbutsu_with_same_turn

SPATIAL_CHANNELS: int = 104
EVENT_SPATIAL_CHANNELS: int = 29
EVENT_SEQ_LEN: int = 120
EVENT_TOKEN_FIELDS: int = 6
NUM_EVENT_TYPES: int = 10
# Suit-symmetric dense event features.  The compact token keeps `tile_id` in
# 0..33 (so the raw shard is complete), but the model input must NOT use a raw
# 34-way tile one-hot: that lookup table is not equivariant under the 6 suit
# permutations and would make `h_seq`/`h_pub` change under augmentation.  We
# therefore split the tile into `rank` (9) and `honor` (7), both invariant
# under suit permutation, and rely on the spatial stream for per-suit state.
EVENT_FEATURE_DIM: int = 4 + NUM_EVENT_TYPES + 9 + 7 + 3  # 33
# Channel offsets in `[34, SPATIAL_CHANNELS]`; keep in sync with `encode_public_obs`.
HAND_THERMO_CHANNEL: int = 0
HAND_RED_CHANNEL: int = 4
LAST_DRAW_CHANNEL: int = 5
MELD_CHANNEL_START: int = 6
RIVER_CHANNEL_START: int = 26
DORA_AUX_CHANNEL_START: int = 46
GLOBAL_CHANNEL_START: int = 62

# Event type IDs in `event_tokens[..., 1]`
EVT_PAD: int = 0
EVT_DISCARD: int = 1
EVT_RIICHI_DISCARD: int = 2
EVT_CHI: int = 3
EVT_PON: int = 4
EVT_OPEN_KAN: int = 5
EVT_ADDED_KAN: int = 6
EVT_CLOSED_KAN: int = 7
EVT_RIICHI_DECLARE: int = 8
EVT_OTHER_PUBLIC: int = 9


def _meld_counts_and_red_per_seat(melds_rotated: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Decode each seat's melds `(4, 4)` uint16 -> `(counts [4, 34] int32, red_plane [4, 34] float32)`."""

    def one_seat(seat_melds: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        valid = seat_melds != EMPTY_MELD
        action = Meld.action(seat_melds)
        target = Meld.target(seat_melds)  # [0..33]
        is_chi = Meld.is_chi(seat_melds)
        is_kan = Meld.is_kan(seat_melds)

        counts = _scatter_add_34(
            target,
            jnp.where(is_kan, 4.0, 3.0),
            valid & ~is_chi,
        )
        chi_low = target - Meld._chi_index(action)
        for offset in range(3):
            counts = counts + _scatter_add_34(
                chi_low + offset,
                jnp.ones_like(target, dtype=jnp.float32),
                valid & is_chi,
            )

        target_is_red = Meld.is_target_red(seat_melds).astype(jnp.bool_)
        is_red_action = (
            (action == Action.PON_RED)
            | (action == Action.CHI_L_RED)
            | (action == Action.CHI_M_RED)
            | (action == Action.CHI_R_RED)
        )
        is_kan_five = is_kan & Tile.is_tile_type_five(target)
        suit_idx = jnp.clip(target // 9, 0, 2)
        five_tile = jnp.asarray(RED_FIVE_TILE_TYPES, dtype=jnp.int32)[suit_idx]
        has_red = valid & (target_is_red | is_red_action | is_kan_five) & (target < 27)
        red_plane = (_scatter_add_34(five_tile, jnp.ones_like(five_tile, dtype=jnp.float32), has_red) > 0).astype(
            jnp.float32
        )
        return jnp.clip(jnp.round(counts).astype(jnp.int32), 0, 4), red_plane

    return jax.vmap(one_seat)(melds_rotated)  # (4, 34), (4, 34)


def _river_counts_and_red_per_seat(river_tiles: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Decode each seat's river tiles `(4, 24)` int32 (-1 empty, 0..36) -> `(counts [4, 34], red [4, 34])`."""

    def one_seat(r: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        valid = r >= 0
        types = Tile.to_tile_type(jnp.where(valid, r, 0))
        counts = _scatter_add_34(types, jnp.ones_like(types, dtype=jnp.float32), valid)
        is_red = valid & (r >= NUM_TILES)
        red_plane = (_scatter_add_34(types, jnp.ones_like(types, dtype=jnp.float32), is_red) > 0).astype(jnp.float32)
        return jnp.clip(jnp.round(counts).astype(jnp.int32), 0, 4), red_plane

    return jax.vmap(one_seat)(river_tiles)


def _dora_indicator_counts(dora_indicators: jnp.ndarray) -> jnp.ndarray:
    """Count revealed dora indicators per tile type `(34,)` int32 (strictly public, NO ura)."""
    valid = dora_indicators >= 0
    ind_types = Tile.to_tile_type(jnp.where(valid, dora_indicators, 0))
    counts = _scatter_add_34(ind_types, jnp.ones_like(ind_types, dtype=jnp.float32), valid)
    return jnp.clip(jnp.round(counts).astype(jnp.int32), 0, 4)


def encode_event_sequence(state: State, obs_dict: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Extract fixed-length `L=120` public event stream from `action_history`.

    Returns:
      - `event_tokens`: `(120, 6)` int8 with columns:
        `[rel_seat (0..3), event_type (0..9), tile_id (-1..33), is_aka (0..1), is_tsumogiri (0..1), turn_idx (0..30)]`
      - `event_mask`: `(120,)` bool, True for valid public events, False for padding.

    When a round exceeds 120 events, keeps the most recent 120 events (static shape, branchless).
    """
    hist = obs_dict["action_history"].astype(jnp.int32)  # (3, 200)
    raw_actor = hist[0]
    raw_act = hist[1]
    raw_tsumo = hist[2]

    n_valid = jnp.sum(raw_actor >= 0, dtype=jnp.int32)
    start = jnp.maximum(n_valid - EVENT_SEQ_LEN, 0)
    idx = start + jnp.arange(EVENT_SEQ_LEN, dtype=jnp.int32)
    in_bounds = idx < hist.shape[1]
    safe_idx = jnp.clip(idx, 0, hist.shape[1] - 1)

    actor = jnp.where(in_bounds, raw_actor[safe_idx], -1)
    act = jnp.where(in_bounds, raw_act[safe_idx], -1)
    tsumo = jnp.where(in_bounds, raw_tsumo[safe_idx], -1)

    valid = (actor >= 0) & (act >= 0)

    prev_idx = jnp.clip(idx - 1, 0, hist.shape[1] - 1)
    has_prev = idx > 0
    prev_actor = jnp.where(has_prev, raw_actor[prev_idx], -1)
    prev_act = jnp.where(has_prev, raw_act[prev_idx], -1)
    prev_tsumo = jnp.where(has_prev, raw_tsumo[prev_idx], -1)

    is_discard = valid & (tsumo >= 0)
    prev_was_riichi = has_prev & (prev_actor == actor) & (prev_act == Action.RIICHI) & (prev_tsumo < 0)
    is_riichi_discard = is_discard & prev_was_riichi

    is_call_evt = valid & (tsumo < 0)
    is_chi = is_call_evt & (act >= Action.CHI_L) & (act <= Action.CHI_R_RED)
    is_pon = is_call_evt & ((act == Action.PON) | (act == Action.PON_RED))
    is_open_kan = is_call_evt & (act == Action.OPEN_KAN)
    is_selfkan = is_call_evt & Action.is_selfkan(act)
    is_riichi_decl = is_call_evt & (act == Action.RIICHI)

    c_p = state.current_player.astype(jnp.int32)
    order = (jnp.arange(NUM_PLAYERS, dtype=jnp.int32) + c_p) % NUM_PLAYERS
    selfkan_tile = jnp.clip(act - 37, 0, NUM_TILES - 1)
    safe_actor = jnp.clip(actor, 0, NUM_PLAYERS - 1)

    # `_added_kan` zeroes players.pon for the promoted pon, so the pon matrix
    # cannot distinguish added from closed kans after the transition.  The meld
    # list retains the distinction (`Meld.is_added_kan` = self-kan with src != 0).
    melds_rot = state.players.melds[order]  # [4, max_melds] uint16
    meld_valid = ~Meld.is_empty(melds_rot)
    meld_targets = jnp.clip(Meld.target(melds_rot), 0, NUM_TILES - 1)
    meld_added = Meld.is_added_kan(melds_rot) & meld_valid
    rel_player = jnp.repeat(
        jnp.arange(NUM_PLAYERS, dtype=jnp.int32), melds_rot.shape[1]
    )
    added_kan_tiles = (
        jnp.zeros((NUM_PLAYERS, NUM_TILES), dtype=jnp.int32)
        .at[rel_player, meld_targets.reshape(-1)]
        .max(meld_added.reshape(-1).astype(jnp.int32))
        > 0
    )
    had_added_kan = added_kan_tiles[safe_actor, selfkan_tile]
    is_added_kan = is_selfkan & had_added_kan
    is_closed_kan = is_selfkan & ~had_added_kan

    event_type = jnp.where(
        ~valid,
        EVT_PAD,
        jnp.where(
            is_riichi_discard,
            EVT_RIICHI_DISCARD,
            jnp.where(
                is_discard,
                EVT_DISCARD,
                jnp.where(
                    is_chi,
                    EVT_CHI,
                    jnp.where(
                        is_pon,
                        EVT_PON,
                        jnp.where(
                            is_open_kan,
                            EVT_OPEN_KAN,
                            jnp.where(
                                is_added_kan,
                                EVT_ADDED_KAN,
                                jnp.where(
                                    is_closed_kan,
                                    EVT_CLOSED_KAN,
                                    jnp.where(is_riichi_decl, EVT_RIICHI_DECLARE, EVT_OTHER_PUBLIC),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    prev_is_discard = has_prev & (prev_tsumo >= 0) & (prev_act >= 0)
    called_tile_raw = jnp.where(prev_is_discard, prev_act, -1)

    raw_tile = jnp.where(
        is_discard,
        act,
        jnp.where(
            is_selfkan,
            act - 37,
            jnp.where(is_chi | is_pon | is_open_kan, called_tile_raw, -1),
        ),
    )
    tile_id = jnp.where(raw_tile >= 0, Tile.to_tile_type(jnp.clip(raw_tile, 0, 36)), -1)
    is_aka = jnp.where(
        is_discard,
        (act >= NUM_TILES).astype(jnp.int32),
        jnp.where(
            is_chi | is_pon | is_open_kan,
            (
                (called_tile_raw >= NUM_TILES)
                | (act == Action.PON_RED)
                | (act == Action.CHI_L_RED)
                | (act == Action.CHI_M_RED)
                | (act == Action.CHI_R_RED)
            ).astype(jnp.int32),
            jnp.where(is_selfkan, Tile.is_tile_type_five(jnp.clip(act - 37, 0, 33)).astype(jnp.int32), 0),
        ),
    )
    is_tsumogiri = jnp.where(is_discard, jnp.clip(tsumo, 0, 1), 0)

    full_is_disc = (raw_actor >= 0) & (raw_tsumo >= 0)
    full_cum_disc = jnp.cumsum(full_is_disc.astype(jnp.int32))
    turn_idx = jnp.where(valid, jnp.clip(full_cum_disc[safe_idx] // 4, 0, 30), 0)
    # `_observe_dict` already rotates `action_history[0]` into seat-relative
    # order (0=self, 1=shimo, 2=toimen, 3=kami), matching the spatial stream.
    rel_seat = jnp.where(valid, safe_actor, 0)

    tokens = jnp.stack(
        [rel_seat, event_type, tile_id, is_aka, is_tsumogiri, turn_idx],
        axis=-1,
    ).astype(jnp.int8)  # (120, 6)

    # `mahjax` action_history is a 200-slot ring whose final slot is overwritten
    # after overflow, so the buffer no longer contains the true last-120 event
    # sequence.  Emitting the stale prefix would be worse than emitting no
    # history: mask the whole stream and let the spatial stream carry the state.
    overflow = state.round_state.history_overflow.astype(jnp.bool_)
    tokens = jnp.where(overflow, jnp.zeros_like(tokens), tokens)
    valid = valid & ~overflow
    return tokens, valid.astype(jnp.bool_)


def encode_event_features(event_tokens: jnp.ndarray, max_turn_norm: float = 18.0) -> jnp.ndarray:
    """Convert compact `event_tokens [..., L, 6]` into dense `[..., L, 33]` float32.

    The tile is represented as `(rank, honor)` rather than a raw 34-way one-hot.
    This representation is exactly invariant under the six man/pin/sou suit
    permutations: augmentation remaps the compact `tile_id`, but the dense
    feature seen by the model is unchanged.  Per-suit identity remains available
    in the spatial stream (rivers/melds/visible planes), where the tile-aligned
    policy and belief heads consume it.
    """
    rel_seat = event_tokens[..., 0].astype(jnp.int32)
    evt_type = event_tokens[..., 1].astype(jnp.int32)
    tile_id = event_tokens[..., 2].astype(jnp.int32)
    is_aka = event_tokens[..., 3:4].astype(jnp.float32)
    is_tsumo = event_tokens[..., 4:5].astype(jnp.float32)
    turn_norm = event_tokens[..., 5:6].astype(jnp.float32) / float(max_turn_norm)

    seat_oh = jax.nn.one_hot(rel_seat, 4, dtype=jnp.float32)
    type_oh = jax.nn.one_hot(evt_type, NUM_EVENT_TYPES, dtype=jnp.float32)
    tile_valid = (tile_id >= 0).astype(jnp.float32)[..., None]
    is_suit = ((tile_id >= 0) & (tile_id < 27)).astype(jnp.float32)[..., None]
    is_honor = ((tile_id >= 27) & (tile_id < NUM_TILES)).astype(jnp.float32)[..., None]
    rank_oh = jax.nn.one_hot(jnp.mod(tile_id, 9), 9, dtype=jnp.float32) * (tile_valid * is_suit)
    honor_oh = jax.nn.one_hot(jnp.clip(tile_id - 27, 0, 6), 7, dtype=jnp.float32) * (tile_valid * is_honor)

    return jnp.concatenate(
        [seat_oh, type_oh, rank_oh, honor_oh, is_aka, is_tsumo, turn_norm], axis=-1
    )


def encode_event_spatial_features(
    event_tokens: jnp.ndarray,
    event_mask: jnp.ndarray,
    max_turn_norm: float = 18.0,
) -> jnp.ndarray:
    """Aggregate suit-equivariant per-tile temporal & tedashi features `[..., 34, 29]` from `event_tokens`.

    `encode_event_features` strips suit identity so the Event Transformer stays suit-invariant,
    which means `h_seq` / `h_pub` cannot route per-tile tedashi/tsumogiri, discard earliness,
    riichi-declaration tiles, or the call-target tile back to the 34-tile spatial grid.
    Computing these 29 channels directly from the stored `event_tokens` restores full
    tile-reading signals to both the Belief and Policy heads with ZERO shard rebuild and
    exact 6x suit equivariance:
      - 0..3   (4): per-seat tedashi (hand-cut) count / 4
      - 4..7   (4): per-seat tsumogiri (draw-cut) count / 4
      - 8..11  (4): per-seat riichi-declaration discard indicator
      - 12..15 (4): per-seat mean early-discard score in (0, 1] (0 if never discarded)
      - 16..19 (4): per-seat mean tedashi turn_norm (0 if never tedashi'd)
      - 20..23 (4): per-seat called-tile count (chi/pon/open_kan) / 4
      - 24..27 (4): most recent valid event's (rel_seat, tile_id) one-hot (call target + actor)
      - 28     (1): most recent valid event was a tedashi discard
    """
    rel_seat = event_tokens[..., 0].astype(jnp.int32)
    evt_type = event_tokens[..., 1].astype(jnp.int32)
    tile_id = event_tokens[..., 2].astype(jnp.int32)
    is_tsumo = event_tokens[..., 4].astype(jnp.int32)
    turn_idx = event_tokens[..., 5].astype(jnp.float32)

    mask_bool = event_mask.astype(jnp.bool_)
    valid = mask_bool & (tile_id >= 0) & (tile_id < NUM_TILES)
    valid_f = valid.astype(jnp.float32)

    is_disc = valid & ((evt_type == EVT_DISCARD) | (evt_type == EVT_RIICHI_DISCARD))
    is_tedashi = is_disc & (is_tsumo == 0)
    is_tsumogiri = is_disc & (is_tsumo == 1)
    is_riichi_disc = valid & (evt_type == EVT_RIICHI_DISCARD)
    is_call = valid & ((evt_type == EVT_CHI) | (evt_type == EVT_PON) | (evt_type == EVT_OPEN_KAN))

    early_score = jnp.clip(1.0 - turn_idx / float(max_turn_norm), 0.05, 1.0)
    late_score = jnp.clip((turn_idx + 1.0) / float(max_turn_norm), 0.0, 1.5)

    seq_len = event_tokens.shape[-2]
    pos = jnp.arange(seq_len, dtype=jnp.int32)
    last_pos = jnp.max(jnp.where(mask_bool, pos, -1), axis=-1, keepdims=True)
    is_last_evt = valid & (pos == last_pos)

    seat_oh = jax.nn.one_hot(jnp.clip(rel_seat, 0, NUM_PLAYERS - 1), NUM_PLAYERS, dtype=jnp.float32)
    flags = jnp.concatenate(
        [
            seat_oh * is_tedashi.astype(jnp.float32)[..., None],
            seat_oh * is_tsumogiri.astype(jnp.float32)[..., None],
            seat_oh * is_riichi_disc.astype(jnp.float32)[..., None],
            seat_oh * (is_disc.astype(jnp.float32) * early_score)[..., None],
            seat_oh * (is_tedashi.astype(jnp.float32) * late_score)[..., None],
            seat_oh * is_call.astype(jnp.float32)[..., None],
            seat_oh * is_last_evt.astype(jnp.float32)[..., None],
            (is_last_evt & is_tedashi).astype(jnp.float32)[..., None],
        ],
        axis=-1,
    )  # [..., L, 29]

    tile_oh = (
        jax.nn.one_hot(jnp.clip(tile_id, 0, NUM_TILES - 1), NUM_TILES, dtype=jnp.float32)
        * valid_f[..., None]
    )  # [..., L, 34]
    agg = jnp.einsum("...lt,...lf->...tf", tile_oh, flags, preferred_element_type=jnp.float32)

    tedashi_cnt = agg[..., 0:4]
    tsumo_cnt = agg[..., 4:8]
    disc_cnt = tedashi_cnt + tsumo_cnt
    return jnp.concatenate(
        [
            jnp.clip(tedashi_cnt / 4.0, 0.0, 1.0),
            jnp.clip(tsumo_cnt / 4.0, 0.0, 1.0),
            jnp.clip(agg[..., 8:12], 0.0, 1.0),
            agg[..., 12:16] / jnp.maximum(disc_cnt, 1.0),
            agg[..., 16:20] / jnp.maximum(tedashi_cnt, 1.0),
            jnp.clip(agg[..., 20:24] / 4.0, 0.0, 1.0),
            jnp.clip(agg[..., 24:29], 0.0, 1.0),
        ],
        axis=-1,
    )


def encode_public_obs(state: State) -> Dict[str, jnp.ndarray]:
    """Encode public Sovereign-Next inputs from `mahjax` `EnvState`."""
    clean_state = clean_auto_reset_state(state)
    obs = _observe_dict(clean_state)

    c_p = clean_state.current_player.astype(jnp.int32)
    order = (jnp.arange(NUM_PLAYERS, dtype=jnp.int32) + c_p) % NUM_PLAYERS

    # 1. Self concealed hand (5 ch): 4 thermometer + 1 red-5
    hand_counts = obs["hand"].astype(jnp.int32)
    hand_thermo = _thermometer_4(hand_counts)
    hand_red = obs["is_red"].astype(jnp.float32)[None, :]

    # 2. Last draw tile (1 ch): one-hot (all 0 on call-interrupt steps)
    last_draw_raw = obs["last_draw"].astype(jnp.int32)
    is_discard_node = obs["is_discard_node"].astype(jnp.bool_)
    has_draw = (last_draw_raw >= 0) & is_discard_node
    last_draw_type = Tile.to_tile_type(jnp.where(has_draw, last_draw_raw, 0))
    last_draw_oh = (
        jax.nn.one_hot(last_draw_type, NUM_TILES, dtype=jnp.float32) * has_draw.astype(jnp.float32)
    )[None, :]

    # 3. Four players' melds (20 ch): per seat (4 thermo + 1 red)
    melds_rot = clean_state.players.melds[order]
    meld_counts, meld_red = _meld_counts_and_red_per_seat(melds_rot)
    meld_thermo = _thermometer_4(meld_counts)
    meld_planes = jnp.concatenate([meld_thermo, meld_red[:, None, :]], axis=1).reshape(20, NUM_TILES)

    # 4. Four players' rivers + genbutsu (20 ch): per seat (4 discard count thermo + 1 safe/genbutsu)
    river_rot = clean_state.players.river[order]
    river_decoded = River.decode_river(river_rot)
    river_tiles = river_decoded[0].astype(jnp.int32)
    river_meld_type = river_decoded[5].astype(jnp.int32)
    river_counts, river_red = _river_counts_and_red_per_seat(river_tiles)
    river_thermo = _thermometer_4(river_counts)
    riichi_rot = clean_state.players.riichi[order].astype(jnp.bool_)
    opp_genbutsu = _compute_exact_genbutsu_with_same_turn(river_tiles, obs["action_history"], riichi_rot)
    self_genbutsu = (river_counts[0] > 0).astype(jnp.float32)[None, :]
    all_genbutsu = jnp.concatenate([self_genbutsu, opp_genbutsu], axis=0)
    river_planes = jnp.concatenate([river_thermo, all_genbutsu[:, None, :]], axis=1).reshape(20, NUM_TILES)

    # 5. Dora, visible consumed counts & self tenpai/discard auxiliary (14 ch)
    dora_ind_counts = _dora_indicator_counts(obs["dora_indicators"])
    dora_ind_thermo = _thermometer_4(dora_ind_counts)
    dora_actual = _dora_count_plane(obs["dora_indicators"])[None, :]

    called_in_river = (river_tiles >= 0) & (river_meld_type > 0)
    called_types = Tile.to_tile_type(jnp.where(called_in_river, river_tiles, 0))
    called_flat = called_types.reshape(-1)
    called_valid_flat = called_in_river.reshape(-1)
    called_dedup = jnp.round(
        _scatter_add_34(called_flat, jnp.ones_like(called_flat, dtype=jnp.float32), called_valid_flat)
    ).astype(jnp.int32)

    visible_counts = jnp.clip(
        hand_counts + jnp.sum(river_counts, axis=0) + jnp.sum(meld_counts, axis=0) - called_dedup + dora_ind_counts,
        0,
        4,
    )
    visible_thermo = _thermometer_4(visible_counts)

    # `state.players.can_win` is a cached 13-tile wait table.  MahJax refreshes
    # it at draw/discard boundaries, but NOT after PON/CHI, which rewrite the
    # hand; the observation docs mark it STALE after calls.  A stale wait table
    # is worse than no feature, so zero it at the post-call discard node (a
    # discard node with no fresh draw).  `disc_keeps_tenpai` below supplies the
    # action-conditioned tenpai information at that node.
    stale_can_win = is_discard_node & (last_draw_raw < 0)
    self_can_win_bool = jnp.where(stale_can_win, jnp.zeros_like(obs["can_win"]), obs["can_win"])
    self_can_win = self_can_win_bool.astype(jnp.float32)[None, :]
    disc_shanten_min = jnp.min(obs["discard_shanten"].astype(jnp.int32), axis=-1)
    held_mask = hand_counts > 0
    best_disc_shanten = jnp.min(jnp.where(held_mask, disc_shanten_min, 14))
    disc_is_best = (held_mask & (disc_shanten_min == best_disc_shanten) & is_discard_node).astype(jnp.float32)[None, :]
    disc_keeps_tenpai = (held_mask & (disc_shanten_min <= 0) & is_discard_node).astype(jnp.float32)[None, :]
    disc_shanten_norm = jnp.where(
        held_mask, jnp.clip(disc_shanten_min.astype(jnp.float32), 0.0, 6.0) / 6.0, 1.0
    )[None, :]
    visible_red_any = ((jnp.sum(river_red, axis=0) + jnp.sum(meld_red, axis=0)) > 0).astype(jnp.float32)[None, :]

    dora_aux_planes = jnp.concatenate(
        [
            dora_ind_thermo,
            dora_actual,
            visible_thermo,
            self_can_win,
            disc_is_best,
            disc_keeps_tenpai,
            disc_shanten_norm,
            visible_red_any,
        ],
        axis=0,
    )  # (14, 34)

    # 6. Global table context broadcast (44 ch)
    prev_wind = jnp.clip(obs["prevalent_wind"].astype(jnp.int32), 0, 3)
    seat_wind = jnp.clip(obs["seat_wind"].astype(jnp.int32), 0, 3)
    prev_wind_plane = jax.nn.one_hot(27 + prev_wind, NUM_TILES, dtype=jnp.float32)[None, :]
    seat_wind_plane = jax.nn.one_hot(27 + seat_wind, NUM_TILES, dtype=jnp.float32)[None, :]

    rel_dealer = (clean_state.round_state.dealer.astype(jnp.int32) - c_p) % NUM_PLAYERS
    dealer_oh = jax.nn.one_hot(rel_dealer, NUM_PLAYERS, dtype=jnp.float32)

    round_val = obs["round"].astype(jnp.int32)
    round_norm = jnp.clip(round_val.astype(jnp.float32) / 7.0, 0.0, 1.5)[None]
    round_oh = jax.nn.one_hot(jnp.clip(round_val, 0, 7), 8, dtype=jnp.float32)

    honba_norm = jnp.clip(obs["honba"].astype(jnp.float32) / 5.0, 0.0, 2.0)[None]
    kyotaku_norm = jnp.clip(obs["kyotaku"].astype(jnp.float32) / 4.0, 0.0, 2.0)[None]
    rem_wall = jnp.maximum(
        clean_state.round_state.next_deck_ix.astype(jnp.int32)
        - clean_state.round_state.last_deck_ix.astype(jnp.int32)
        + 1,
        0,
    )
    rem_wall_norm = jnp.clip(rem_wall.astype(jnp.float32) / 70.0, 0.0, 1.0)[None]

    riichi_f = riichi_rot.astype(jnp.float32)
    ippatsu_f = obs["ippatsu"].astype(jnp.float32)
    scores_diff = jnp.clip((obs["scores"].astype(jnp.float32) - 250.0) / 250.0, -2.0, 2.0)
    rank_oh = _compute_real_time_rank_onehot(clean_state, c_p)
    meld_cnt_f = clean_state.players.meld_counts[order].astype(jnp.float32) / 4.0
    concealed_f = clean_state.players.is_hand_concealed[order].astype(jnp.float32)
    is_disc_f = is_discard_node.astype(jnp.float32)[None]
    is_riichi_turn_f = clean_state.players.riichi_declared[c_p].astype(jnp.float32)[None]

    global_scalars = jnp.concatenate(
        [
            dealer_oh,
            round_norm,
            round_oh,
            honba_norm,
            kyotaku_norm,
            rem_wall_norm,
            riichi_f,
            ippatsu_f,
            scores_diff,
            rank_oh,
            meld_cnt_f,
            concealed_f,
            is_disc_f,
            is_riichi_turn_f,
        ],
        axis=0,
    )  # (42,)
    global_broadcast = jnp.broadcast_to(global_scalars[:, None], (global_scalars.shape[0], NUM_TILES))

    spatial_c_first = jnp.concatenate(
        [
            hand_thermo,
            hand_red,
            last_draw_oh,
            meld_planes,
            river_planes,
            dora_aux_planes,
            prev_wind_plane,
            seat_wind_plane,
            global_broadcast,
        ],
        axis=0,
    )  # (104, 34)
    spatial_obs = jnp.transpose(spatial_c_first, (1, 0)).astype(jnp.float32)  # (34, 104)

    event_tokens, event_mask = encode_event_sequence(clean_state, obs)
    legal_mask = clean_state.legal_action_mask.astype(jnp.bool_)

    return {
        "spatial_obs": spatial_obs,
        "event_tokens": event_tokens,
        "event_mask": event_mask,
        "legal_mask": legal_mask,
        "visible_counts": visible_counts,
        "round_num": round_val.astype(jnp.int8),
        "rem_wall": rem_wall.astype(jnp.int16),
        "opp_riichi": riichi_rot[1:].astype(jnp.bool_),
        "opp_meld_counts": clean_state.players.meld_counts[order[1:]].astype(jnp.int8),
    }


def encode_priv_and_belief_targets(
    state: State,
    visible_counts: jnp.ndarray | None = None,
    compute_tenpai: bool = True,
) -> Dict[str, jnp.ndarray]:
    """Encode Teacher-only `priv_obs` and exact physically conserved Belief targets.

    CRITICAL SAFETY INVARIANTS:
    - NEVER reads `ura_dora_indicators`.
    - NEVER exposes wall draw order (only unordered tile-type multiset counts of live wall).
    - `belief_counts [34, 4]` stores `[n_shimo, n_toimen, n_kami, n_unseen_wall]` with exact
      physical conservation `visible_counts[t] + sum(belief_counts[t]) == 4`.
    """
    clean_state = clean_auto_reset_state(state)
    c_p = clean_state.current_player.astype(jnp.int32)
    others = (jnp.arange(1, NUM_PLAYERS, dtype=jnp.int32) + c_p) % NUM_PLAYERS

    opp_hand_counts = clean_state.players.hand[others].astype(jnp.int32)
    opp_hand_thermo = jnp.transpose(_thermometer_4(opp_hand_counts), (0, 2, 1))  # (3, 34, 4)

    opp_red_flags = (clean_state.players.hand_with_red[others][:, NUM_TILES:NUM_TILE_TYPES_WITH_RED] > 0).astype(
        jnp.float32
    )
    opp_red = (
        jnp.zeros((3, NUM_TILES), dtype=jnp.float32)
        .at[:, jnp.asarray(RED_FIVE_TILE_TYPES, dtype=jnp.int32)]
        .set(opp_red_flags)
    )[..., None]  # (3, 34, 1)

    deck = clean_state.round_state.deck.astype(jnp.int32)
    idxs = jnp.arange(deck.shape[0], dtype=jnp.int32)
    live_mask = (idxs >= clean_state.round_state.last_deck_ix.astype(jnp.int32)) & (
        idxs <= clean_state.round_state.next_deck_ix.astype(jnp.int32)
    )
    deck_types = Tile.to_tile_type(jnp.where(live_mask, deck, 0))
    live_wall_counts = jnp.round(
        _scatter_add_34(deck_types, jnp.ones_like(deck_types, dtype=jnp.float32), live_mask)
    ).astype(jnp.int32)
    live_wall_thermo = jnp.transpose(_thermometer_4(live_wall_counts), (1, 0))  # (34, 4)

    if visible_counts is None:
        visible_counts = encode_public_obs(clean_state)["visible_counts"]
    opp_sum = jnp.sum(opp_hand_counts, axis=0)
    unseen_wall_counts = jnp.clip(4 - visible_counts - opp_sum, 0, 4)
    belief_counts = jnp.stack(
        [opp_hand_counts[0], opp_hand_counts[1], opp_hand_counts[2], unseen_wall_counts],
        axis=-1,
    ).astype(jnp.uint8)  # (34, 4)

    # Open hands cannot be seven-pairs / thirteen-orphans, so evaluating the
    # standard form alone avoids false tenpai positives from those yaku.
    if compute_tenpai:
        opp_has_meld = jnp.any(~Meld.is_empty(clean_state.players.melds[others]), axis=1)
        opp_shanten_std = jax.vmap(lambda h: Shanten.normal(h) - 1)(opp_hand_counts)
        opp_shanten_closed = jax.vmap(Shanten.number)(opp_hand_counts)
        opp_shanten = jnp.where(opp_has_meld, opp_shanten_std, opp_shanten_closed)
        opp_tenpai = (opp_shanten == 0).astype(jnp.uint8)
    else:
        opp_tenpai = jnp.zeros((3,), jnp.uint8)  # rollout computes exact labels in batched post-processing
    opp_hand_sizes = jnp.sum(opp_hand_counts, axis=-1).astype(jnp.uint8)

    return {
        "priv_opp_hands": opp_hand_thermo.astype(jnp.float32),
        "priv_opp_red": opp_red.astype(jnp.float32),
        "priv_live_wall": live_wall_thermo.astype(jnp.float32),
        "belief_counts": belief_counts,
        "opp_tenpai": opp_tenpai,
        "opp_hand_sizes": opp_hand_sizes,
    }


def encode_full_phase0_step(state: State, compute_tenpai: bool = True) -> Dict[str, jnp.ndarray]:
    """Encode all public + privileged + belief-label tensors for a single `EnvState`."""
    pub = encode_public_obs(state)
    priv = encode_priv_and_belief_targets(state, visible_counts=pub["visible_counts"], compute_tenpai=compute_tenpai)
    out = dict(pub)
    out.update(priv)
    return out
