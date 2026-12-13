"""Sovereign-Next Dual-Stream Four-Head Architecture (Flax Linen, TPU/JAX optimized).

Key structural & JAX-performance invariants:
1. Suit-Equivariant Spatial ResBlocks (`SuitEquivariantResBlock`):
   - NEVER runs naive `Conv1d(k=3)` across all 34 tiles.
   - Reshapes tiles `0..26` into `[B*3, 9, C]` and shares ONE `Conv1d(k=3, padding="SAME")`
     across all three suits; processes honors `27..33` (`[B, 7, C]`) through a `1x1` Dense.
   - SE channel attention + periodic 34-tile Self-Attention (`force_fp32_for_softmax=True`).
2. Event Stream (`EventTransformerEncoder`):
   - Pre-LN Causal Transformer with RoPE computed once per forward pass and shared across layers.
   - Attention QK^T and AV matmuls execute on TPU MXU in `compute_dtype` (`bfloat16`) with
     `preferred_element_type=jnp.float32` accumulation, keeping softmax strictly `float32`.
   - Masked Attention Pooling -> `h_seq [B, d_evt]`.
3. Dual-Stream Fusion -> `h_pub [B, 512]`.
4. Four Heads with Two Explicit Gradient Isolation Walls:
   - Policy Head: tile-aligned for discard/red/kan/tsumogiri logits, plus an
     invariant global head for riichi/call/win/pass.  A pure `h_pub -> Linear(A)`
     cannot see which tile is in hand because `h_pub` pools over all 34 tiles.
   - Belief Head: per-tile ownership `[B, 34, 4]` + opponent tenpai `[B, 3]` (fp32).
   - Student Value Head (Wall #1): `concat(h_pub, stop_gradient(belief_probs), stop_gradient(tenpai_probs)) -> [B, 4]`.
   - Teacher Value Head (Wall #2): `concat(stop_gradient(h_pub), priv_encoder(priv_obs)) -> [B, 4]`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from ach.config import ModelConfig
from ach.features import (
    EVENT_SEQ_LEN,
    LAST_DRAW_CHANNEL,
    encode_event_features,
    encode_event_spatial_features,
)
from ach.symmetry import INV_PERM_TABLE_6
from mahjax.common.constants import RED_FIVE_TILE_TYPES
from mahjong_rl.models.precision import compute_layer_kwargs, resolve_compute_dtype

NUM_TILES = 34
NUM_INVARIANT_POLICY_ACTIONS = (
    15  # actions 72..86: riichi, tsumo, ron, pon, pon_red, open_kan, 6 chi, pass, kyuushu, dummy
)


def _scale_gradient(x: jnp.ndarray, scale: float) -> jnp.ndarray:
    """Identity in forward pass; scales backward gradient by `scale` (0.0 == strict stop_gradient)."""
    if scale <= 0.0:
        return jax.lax.stop_gradient(x)
    if scale >= 1.0:
        return x
    return scale * x + (1.0 - scale) * jax.lax.stop_gradient(x)


def _apply_rope(x: jnp.ndarray, cos: jnp.ndarray, sin: jnp.ndarray) -> jnp.ndarray:
    """Apply Rotary Positional Embedding to `x` of shape `(B, L, H, D)` (even `D`)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = jnp.concatenate([-x2, x1], axis=-1)
    return x * cos + rot * sin


def _rope_cos_sin(seq_len: int, head_dim: int, base: float = 10000.0) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Precompute RoPE cos/sin tables of shape `(1, L, 1, D)` in float32."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half, dtype=jnp.float32) / float(half)))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.einsum("l,d->ld", pos, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    return jnp.cos(emb)[None, :, None, :], jnp.sin(emb)[None, :, None, :]


class SuitEquivariantConvLayer(nn.Module):
    """Shared `Conv1d(k=3)` over `[B, 3, 9, C]` suits + independent `1x1` Dense over `[B, 7, C]` honors."""

    channels: int
    compute_dtype: str = "bfloat16"

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        bsz = x.shape[0]
        kw = compute_layer_kwargs(self.compute_dtype)

        suits = x[:, :27, :].reshape((bsz * 3, 9, x.shape[-1]))
        honors = x[:, 27:, :]

        suits_out = nn.Conv(
            features=self.channels,
            kernel_size=(3,),
            padding="SAME",
            name="suit_conv_k3",
            **kw,
        )(suits)
        suits_out = suits_out.reshape((bsz, 27, self.channels))
        honors_out = nn.Dense(self.channels, name="honor_proj_1x1", **kw)(honors)
        return jnp.concatenate([suits_out, honors_out], axis=1)


class EquivariantTileSelfAttention(nn.Module):
    """34-tile Multi-Head Self-Attention with suit-equivariant positional embeddings."""

    channels: int
    num_heads: int = 4
    compute_dtype: str = "bfloat16"

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        kw = compute_layer_kwargs(self.compute_dtype)
        rank_emb = self.param(
            "rank_emb",
            nn.initializers.normal(stddev=0.02),
            (9, self.channels),
            jnp.float32,
        )
        honor_emb = self.param(
            "honor_emb",
            nn.initializers.normal(stddev=0.02),
            (7, self.channels),
            jnp.float32,
        )
        pos_emb = jnp.concatenate([rank_emb, rank_emb, rank_emb, honor_emb], axis=0)

        h = nn.LayerNorm(dtype=jnp.float32)(x)
        h = h + pos_emb[None, :, :].astype(h.dtype)
        attn_out = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.channels,
            out_features=self.channels,
            force_fp32_for_softmax=True,
            **kw,
        )(h, h)
        return x + attn_out.astype(x.dtype)


class SuitEquivariantResBlock(nn.Module):
    """Suit-equivariant ResBlock: SuitConv + Honor 1x1 -> SE -> optional 34-tile Self-Attention."""

    channels: int
    se_reduction: int = 4
    use_attn: bool = False
    attn_heads: int = 4
    compute_dtype: str = "bfloat16"

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        kw = compute_layer_kwargs(self.compute_dtype)
        cdtype = resolve_compute_dtype(self.compute_dtype)

        h = nn.LayerNorm(dtype=jnp.float32)(x).astype(cdtype)
        h = SuitEquivariantConvLayer(self.channels, self.compute_dtype, name="conv1")(h)
        h = nn.gelu(h)
        h = SuitEquivariantConvLayer(self.channels, self.compute_dtype, name="conv2")(h)

        se_hidden = max(self.channels // self.se_reduction, 16)
        s = jnp.mean(h.astype(jnp.float32), axis=1, keepdims=True)
        s = nn.gelu(nn.Dense(se_hidden, name="se_fc1", **kw)(s))
        s = nn.sigmoid(nn.Dense(self.channels, name="se_fc2", dtype=jnp.float32, param_dtype=jnp.float32)(s))
        h = h * s.astype(h.dtype)

        out = x + h.astype(x.dtype)

        if self.use_attn:
            out = EquivariantTileSelfAttention(
                channels=self.channels,
                num_heads=self.attn_heads,
                compute_dtype=self.compute_dtype,
                name="tile_attn",
            )(out)
        else:
            mix = nn.LayerNorm(dtype=jnp.float32)(out).astype(cdtype)
            mix = nn.Dense(self.channels, name="mix_1x1", **kw)(mix)
            out = out + nn.gelu(mix).astype(out.dtype)
        return out


class CausalRoPETransformerBlock(nn.Module):
    """Pre-LN Causal Transformer block with RoPE & TPU MXU bf16-GEMM / fp32-softmax."""

    dim: int
    num_heads: int = 4
    compute_dtype: str = "bfloat16"

    @nn.compact
    def __call__(
        self,
        x: jnp.ndarray,
        event_mask: jnp.ndarray,
        cos: jnp.ndarray,
        sin: jnp.ndarray,
        causal_mask: jnp.ndarray,
        diag_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        bsz, seq_len, dim = x.shape
        head_dim = dim // self.num_heads
        kw = compute_layer_kwargs(self.compute_dtype)
        cdtype = resolve_compute_dtype(self.compute_dtype)

        # 1. Pre-LN Multi-Head Causal Self-Attention with RoPE
        h = nn.LayerNorm(dtype=jnp.float32)(x).astype(cdtype)
        q = nn.Dense(dim, name="q_proj", **kw)(h).reshape((bsz, seq_len, self.num_heads, head_dim))
        k = nn.Dense(dim, name="k_proj", **kw)(h).reshape((bsz, seq_len, self.num_heads, head_dim))
        v = nn.Dense(dim, name="v_proj", **kw)(h).reshape((bsz, seq_len, self.num_heads, head_dim))

        # Apply RoPE in fp32, then cast to compute_dtype for MXU matmul with fp32 accumulation
        q = _apply_rope(q.astype(jnp.float32), cos, sin).astype(cdtype)
        k = _apply_rope(k.astype(jnp.float32), cos, sin).astype(cdtype)

        scale = jnp.float32(1.0 / (head_dim**0.5))
        attn_logits = jnp.einsum("blhd,bmhd->bhlm", q, k, preferred_element_type=jnp.float32) * scale

        key_valid = event_mask[:, None, None, :].astype(jnp.bool_)
        full_mask = causal_mask & key_valid
        safe_mask = full_mask | diag_mask

        attn_logits = jnp.where(safe_mask, attn_logits, -1e9)
        attn_weights = jax.nn.softmax(attn_logits, axis=-1)  # strictly fp32
        attn_weights = jnp.where(full_mask, attn_weights, 0.0)

        attn_out = jnp.einsum(
            "bhlm,bmhd->blhd",
            attn_weights.astype(cdtype),
            v.astype(cdtype),
            preferred_element_type=jnp.float32,
        ).astype(cdtype)
        attn_out = attn_out.reshape((bsz, seq_len, dim))
        attn_out = nn.Dense(dim, name="o_proj", **kw)(attn_out)
        x = x + attn_out.astype(x.dtype)

        # 2. Pre-LN Feed-Forward Network
        ff = nn.LayerNorm(dtype=jnp.float32)(x).astype(cdtype)
        ff = nn.gelu(nn.Dense(dim * 2, name="ff_up", **kw)(ff))
        ff = nn.Dense(dim, name="ff_down", **kw)(ff)
        x = x + ff.astype(x.dtype)

        return jnp.where(event_mask[:, :, None], x, 0.0)


class EventTransformerEncoder(nn.Module):
    """Pre-LN Causal Transformer with RoPE + Masked Attention Pooling -> `h_seq [B, dim]`."""

    dim: int = 192
    num_layers: int = 3
    num_heads: int = 4
    compute_dtype: str = "bfloat16"

    @nn.compact
    def __call__(self, event_tokens: jnp.ndarray, event_mask: jnp.ndarray) -> jnp.ndarray:
        head_dim = self.dim // self.num_heads
        if self.dim % self.num_heads != 0 or head_dim % 2 != 0:
            raise ValueError(f"event_dim ({self.dim}) must be divisible by 2 * num_heads ({2 * self.num_heads})")

        kw = compute_layer_kwargs(self.compute_dtype)
        cdtype = resolve_compute_dtype(self.compute_dtype)

        ev_feat = encode_event_features(event_tokens).astype(cdtype)
        mask = event_mask.astype(jnp.bool_)
        seq_len = ev_feat.shape[1]

        # Compute RoPE tables & static causal/diag masks ONCE and reuse across all layers
        cos, sin = _rope_cos_sin(seq_len, head_dim)
        causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[None, None, :, :]
        diag_mask = jnp.eye(seq_len, dtype=jnp.bool_)[None, None, :, :]

        h = nn.Dense(self.dim, name="event_stem", **kw)(ev_feat)
        h = jnp.where(mask[:, :, None], h, 0.0)

        for i in range(self.num_layers):
            h = CausalRoPETransformerBlock(
                dim=self.dim,
                num_heads=self.num_heads,
                compute_dtype=self.compute_dtype,
                name=f"event_block_{i}",
            )(h, mask, cos, sin, causal_mask, diag_mask)

        # Masked Attention Pooling (fp32 logits/weights)
        h_ln = nn.LayerNorm(dtype=jnp.float32)(h)
        pool_scores = nn.Dense(1, name="pool_score", dtype=jnp.float32, param_dtype=jnp.float32)(h_ln)[..., 0]
        has_any = jnp.any(mask, axis=-1, keepdims=True)
        safe_scores = jnp.where(mask, pool_scores, -1e9)
        pool_weights = jax.nn.softmax(safe_scores, axis=-1)
        pool_weights = jnp.where(mask, pool_weights, 0.0)
        h_seq = jnp.sum(h_ln * pool_weights[:, :, None], axis=1)
        return jnp.where(has_any, h_seq, 0.0)


class PrivObsEncoder(nn.Module):
    """Suit-equivariant spatial-aligned encoder for Teacher-only omniscient `priv_obs`.

    Fuses opponents' concealed hands, red 5s, and live wall WITH public per-tile
    context (`spatial_obs` + event-spatial features + stop-gradient `h_spatial`)
    at the 34-tile spatial level *before* pooling, so the Teacher can evaluate
    opponents' dora/melds/tenpai and whether our own waits are live in the wall.
    Strictly preserves Gradient Isolation Wall #2 and exact 6x suit invariance.
    """

    channels: int = 128
    num_blocks: int = 3
    out_dim: int = 256
    attn_heads: int = 4
    compute_dtype: str = "bfloat16"

    @nn.compact
    def __call__(
        self,
        priv_opp_hands: jnp.ndarray,
        priv_opp_red: jnp.ndarray,
        priv_live_wall: jnp.ndarray,
        public_spatial: Optional[jnp.ndarray] = None,
        h_spatial_for_teacher: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        bsz = priv_live_wall.shape[0]
        kw = compute_layer_kwargs(self.compute_dtype)
        cdtype = resolve_compute_dtype(self.compute_dtype)

        opp_hands_flat = jnp.transpose(priv_opp_hands, (0, 2, 1, 3)).reshape((bsz, NUM_TILES, 12))
        opp_red_flat = jnp.transpose(priv_opp_red, (0, 2, 1, 3)).reshape((bsz, NUM_TILES, 3))
        parts = [
            opp_hands_flat.astype(cdtype),
            opp_red_flat.astype(cdtype),
            priv_live_wall.astype(cdtype),
        ]
        if public_spatial is not None:
            parts.append(public_spatial.astype(cdtype))
        if h_spatial_for_teacher is not None:
            parts.append(h_spatial_for_teacher.astype(cdtype))
        x = jnp.concatenate(parts, axis=-1)

        h = nn.Dense(self.channels, name="priv_stem", **kw)(x)
        n_blocks = max(int(self.num_blocks), 1)
        for i in range(n_blocks):
            use_attn = (i >= max(n_blocks - 2, 0)) if n_blocks >= 2 else True
            h = SuitEquivariantResBlock(
                channels=self.channels,
                se_reduction=4,
                use_attn=use_attn,
                attn_heads=self.attn_heads,
                compute_dtype=self.compute_dtype,
                name=f"priv_block_{i}",
            )(h)

        h_fp32 = nn.LayerNorm(dtype=jnp.float32)(h)
        pooled = jnp.concatenate([jnp.mean(h_fp32, axis=1), jnp.max(h_fp32, axis=1)], axis=-1)
        return nn.gelu(nn.Dense(self.out_dim, name="priv_fc", dtype=jnp.float32, param_dtype=jnp.float32)(pooled))


class SovereignNextNet(nn.Module):
    """Structured Dual-Stream Four-Head Network for Sovereign-Next Phase 0 (+ Phase 1/2/3 reuse)."""

    cfg: ModelConfig = ModelConfig()

    @nn.compact
    def __call__(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
        priv_opp_hands: Optional[jnp.ndarray] = None,
        priv_opp_red: Optional[jnp.ndarray] = None,
        priv_live_wall: Optional[jnp.ndarray] = None,
        freeze_backbone: bool = False,
        return_critic_cache: bool = False,
        policy_and_backbone_only: bool = False,
    ) -> Dict[str, jnp.ndarray]:
        cfg = self.cfg
        kw = compute_layer_kwargs(cfg.compute_dtype)
        cdtype = resolve_compute_dtype(cfg.compute_dtype)

        # 1. Spatial Stream (public 104ch + 29ch suit-equivariant per-tile event aggregation)
        sp_obs_f32 = spatial_obs.astype(jnp.float32)
        ev_spatial = encode_event_spatial_features(event_tokens, event_mask)
        sp_in_f32 = jnp.concatenate([sp_obs_f32, ev_spatial], axis=-1)
        h_sp = nn.Dense(cfg.channels, name="spatial_stem", **kw)(sp_in_f32.astype(cdtype))
        for i in range(cfg.num_blocks):
            use_attn = (cfg.spatial_attn_every > 0) and (((i + 1) % cfg.spatial_attn_every) == 0)
            h_sp = SuitEquivariantResBlock(
                channels=cfg.channels,
                se_reduction=cfg.se_reduction,
                use_attn=use_attn,
                attn_heads=cfg.spatial_attn_heads,
                compute_dtype=cfg.compute_dtype,
                name=f"spatial_block_{i}",
            )(h_sp)
        h_spatial = nn.LayerNorm(dtype=jnp.float32, name="spatial_out_ln")(h_sp)
        h_sp_mean = jnp.mean(h_spatial, axis=1)
        h_sp_max = jnp.max(h_spatial, axis=1)

        # 2. Event Stream
        h_seq = EventTransformerEncoder(
            dim=cfg.event_dim,
            num_layers=cfg.event_layers,
            num_heads=cfg.event_heads,
            compute_dtype=cfg.compute_dtype,
            name="event_encoder",
        )(event_tokens, event_mask)

        # 3. Dual-Stream Fusion -> Shared Public Context h_pub [B, 512]
        fused = jnp.concatenate([h_sp_mean, h_sp_max, h_seq], axis=-1)
        h_pub = nn.gelu(nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.pub_dim, name="fusion_fc1", **kw)(fused)))
        h_pub = nn.gelu(nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.pub_dim, name="fusion_fc2", **kw)(h_pub)))
        h_pub = h_pub.astype(jnp.float32)

        # 4A. Policy Head (fp32): tile-aligned per-tile actions + invariant globals.
        #
        # `h_pub` is intentionally permutation-invariant (mean/max over tiles), so
        # a single `Dense(A)(h_pub)` cannot tell 1m from 1p and also violates the
        # 6x suit-symmetry contract.  Discards/red fives/self-kans/tsumogiri are
        # therefore emitted from `h_spatial` per tile with shared weights; only
        # the suit-invariant actions 72..86 (riichi/win/call/pass/...) use h_pub.
        h_pub_tiled = jnp.broadcast_to(h_pub[:, None, :], (h_pub.shape[0], NUM_TILES, cfg.pub_dim))
        pol_in = jnp.concatenate([h_spatial, h_pub_tiled], axis=-1)
        pol_h = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.policy_tile_hidden_dim, name="policy_tile_fc1", **kw)(pol_in))
        )
        discard_logits = nn.Dense(1, name="policy_discard", dtype=jnp.float32, param_dtype=jnp.float32)(pol_h)[..., 0]
        red_tile_logits = nn.Dense(1, name="policy_red", dtype=jnp.float32, param_dtype=jnp.float32)(pol_h)[..., 0]
        kan_logits = nn.Dense(1, name="policy_kan", dtype=jnp.float32, param_dtype=jnp.float32)(pol_h)[..., 0]

        red_five_tiles = jnp.asarray(RED_FIVE_TILE_TYPES, dtype=jnp.int32)
        red_action_logits = jnp.take(red_tile_logits, red_five_tiles, axis=-1)  # [B, 3]

        # Tsumogiri is the invariant action id 71; its tile identity is the
        # `last_draw` one-hot plane (channel 5).  Gather that tile's discard
        # logit and add a global bias so the choice remains suit-equivariant.
        last_draw_oh = spatial_obs[..., LAST_DRAW_CHANNEL].astype(jnp.float32)
        tsumogiri_base = jnp.sum(discard_logits * last_draw_oh, axis=-1)
        tsumogiri_bias = nn.Dense(1, name="policy_tsumogiri_bias", dtype=jnp.float32, param_dtype=jnp.float32)(h_pub)[
            ..., 0
        ]
        tsumogiri_logit = tsumogiri_base + tsumogiri_bias

        global_logits = nn.Dense(
            NUM_INVARIANT_POLICY_ACTIONS,
            name="policy_global",
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )(h_pub)

        policy_logits = jnp.concatenate(
            [
                discard_logits,  # 0..33
                red_action_logits,  # 34..36
                kan_logits,  # 37..70
                tsumogiri_logit[:, None],  # 71
                global_logits,  # 72..86
            ],
            axis=-1,
        )

        if policy_and_backbone_only:
            if priv_opp_hands is not None or priv_opp_red is not None or priv_live_wall is not None:
                raise ValueError("Policy-only collection cannot accept privileged inputs")
            return {
                "policy_logits": policy_logits,
                "h_pub": h_pub,
                # Both spatial tensors are immediately cast to `cdtype` by
                # `belief_tile_fc1` and `PrivObsEncoder`, so storing them in
                # `cdtype` is bit-identical and halves rollout/reservoir HBM.
                "critic_h_spatial": jax.lax.stop_gradient(h_spatial.astype(cdtype)),
                "critic_public_spatial": jax.lax.stop_gradient(sp_in_f32.astype(cdtype)),
            }

        # 4B. Belief Head: Per-Tile Ownership [B, 34, 4] + Tenpai [B, 3] (fp32)
        belief_in = jnp.concatenate([h_spatial, h_pub_tiled], axis=-1)
        b_h = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.belief_hidden_dim, name="belief_tile_fc1", **kw)(belief_in))
        )
        belief_logits = nn.Dense(4, name="belief_tile_out", dtype=jnp.float32, param_dtype=jnp.float32)(b_h)

        t_h = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.belief_hidden_dim, name="belief_tenpai_fc1", **kw)(h_pub))
        )
        tenpai_logits = nn.Dense(3, name="belief_tenpai_out", dtype=jnp.float32, param_dtype=jnp.float32)(t_h)

        belief_probs = jax.nn.softmax(belief_logits, axis=-1)
        tenpai_probs = jax.nn.sigmoid(tenpai_logits)

        # 4C. Student Value Head (Gradient Isolation Wall #1: sg on Belief!)
        # Rank is suit-invariant, so symmetrize the flat belief over the six
        # man/pin/sou permutations before the global Dense.  This keeps the
        # student head exactly invariant under the 6x augmentation.
        h_pub_for_student = jax.lax.stop_gradient(h_pub) if freeze_backbone else h_pub
        belief_probs_sg = jax.lax.stop_gradient(belief_probs)
        belief_probs_sym = jnp.mean(jnp.take(belief_probs_sg, INV_PERM_TABLE_6, axis=1), axis=1)  # [B, 34, 4]
        belief_probs_flat = belief_probs_sym.reshape((h_pub.shape[0], NUM_TILES * 4))
        tenpai_probs_sg = jax.lax.stop_gradient(tenpai_probs)
        stu_in = jnp.concatenate([h_pub_for_student, belief_probs_flat, tenpai_probs_sg], axis=-1)
        stu_h = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.value_hidden_dim, name="student_val_fc1", **kw)(stu_in))
        )
        stu_h = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.value_hidden_dim // 2, name="student_val_fc2", **kw)(stu_h))
        )
        student_rank_logits = nn.Dense(4, name="student_val_out", dtype=jnp.float32, param_dtype=jnp.float32)(stu_h)

        out: Dict[str, jnp.ndarray] = {
            "policy_logits": policy_logits,
            "belief_logits": belief_logits,
            "tenpai_logits": tenpai_logits,
            "belief_probs": belief_probs,
            "tenpai_probs": tenpai_probs,
            "student_rank_logits": student_rank_logits,
            "h_pub": h_pub,
        }
        if return_critic_cache:
            # Frozen public tensors can be computed once during collection and
            # reused for all critic epochs. `h_pub` and `critic_student_input`
            # remain fp32; spatial tensors match `cdtype` (bit-identical in
            # `PrivObsEncoder` and `belief_tile_fc1`, half HBM on TPU bf16).
            out["critic_student_input"] = jax.lax.stop_gradient(stu_in)
            out["critic_h_spatial"] = jax.lax.stop_gradient(h_spatial.astype(cdtype))
            out["critic_public_spatial"] = jax.lax.stop_gradient(sp_in_f32.astype(cdtype))

        # 4D. Teacher Value Head (Gradient Isolation Wall #2: sg on h_pub & h_spatial!)
        if priv_opp_hands is not None and priv_opp_red is not None and priv_live_wall is not None:
            tea_grad_scale = 0.0 if freeze_backbone else cfg.teacher_backbone_grad_scale
            h_sp_for_teacher = _scale_gradient(h_spatial, tea_grad_scale)
            h_priv = PrivObsEncoder(
                channels=cfg.priv_channels,
                num_blocks=cfg.priv_blocks,
                out_dim=cfg.priv_dim,
                attn_heads=cfg.spatial_attn_heads,
                compute_dtype=cfg.compute_dtype,
                name="priv_encoder",
            )(
                priv_opp_hands,
                priv_opp_red,
                priv_live_wall,
                public_spatial=sp_in_f32,
                h_spatial_for_teacher=h_sp_for_teacher,
            )
            h_pub_for_teacher = _scale_gradient(h_pub, tea_grad_scale)
            tea_in = jnp.concatenate([h_pub_for_teacher, h_priv], axis=-1)
            tea_h = nn.gelu(
                nn.LayerNorm(dtype=jnp.float32)(nn.Dense(cfg.value_hidden_dim, name="teacher_val_fc1", **kw)(tea_in))
            )
            tea_h = nn.gelu(
                nn.LayerNorm(dtype=jnp.float32)(
                    nn.Dense(cfg.value_hidden_dim // 2, name="teacher_val_fc2", **kw)(tea_h)
                )
            )
            teacher_rank_logits = nn.Dense(4, name="teacher_val_out", dtype=jnp.float32, param_dtype=jnp.float32)(tea_h)
            teacher_tenpai_logits = nn.Dense(3, name="teacher_tenpai_out", dtype=jnp.float32, param_dtype=jnp.float32)(
                h_priv
            )
            out["teacher_rank_logits"] = teacher_rank_logits
            out["teacher_tenpai_logits"] = teacher_tenpai_logits

        return out

    @nn.compact
    def public_critic_from_backbone(self, h_pub, h_spatial) -> Dict[str, jnp.ndarray]:
        """Exact frozen Belief and Student computations, batchable after sampling.

        Preserve compact __call__'s parameter names and input precision. Moving
        these policy-independent heads outside scan changes no sampled policy.
        """
        cfg = self.cfg
        kw = compute_layer_kwargs(cfg.compute_dtype)
        h_pub, h_spatial = jax.tree_util.tree_map(jax.lax.stop_gradient, (h_pub, h_spatial))
        pub_tiled = jnp.broadcast_to(h_pub[:, None], (h_pub.shape[0], NUM_TILES, cfg.pub_dim))
        b = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_3")(
                nn.Dense(cfg.belief_hidden_dim, name="belief_tile_fc1", **kw)(
                    jnp.concatenate([h_spatial, pub_tiled], -1)
                )
            )
        )
        belief_logits = nn.Dense(4, name="belief_tile_out", dtype=jnp.float32, param_dtype=jnp.float32)(b)
        t = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_4")(
                nn.Dense(cfg.belief_hidden_dim, name="belief_tenpai_fc1", **kw)(h_pub)
            )
        )
        tenpai_logits = nn.Dense(3, name="belief_tenpai_out", dtype=jnp.float32, param_dtype=jnp.float32)(t)
        belief_probs = jax.nn.softmax(belief_logits, axis=-1)
        sym = jnp.mean(jnp.take(belief_probs, INV_PERM_TABLE_6, axis=1), axis=1)
        student_input = jnp.concatenate(
            [h_pub, sym.reshape((h_pub.shape[0], NUM_TILES * 4)), jax.nn.sigmoid(tenpai_logits)], -1
        )
        stu = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_5")(
                nn.Dense(cfg.value_hidden_dim, name="student_val_fc1", **kw)(student_input)
            )
        )
        stu = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_6")(
                nn.Dense(cfg.value_hidden_dim // 2, name="student_val_fc2", **kw)(stu)
            )
        )
        return {
            "critic_student_input": jax.lax.stop_gradient(student_input),
            "student_rank_logits": nn.Dense(4, name="student_val_out", dtype=jnp.float32, param_dtype=jnp.float32)(stu),
            "belief_logits": belief_logits,
            "tenpai_logits": tenpai_logits,
        }

    @nn.compact
    def critic_from_cache(
        self,
        student_input,
        h_pub,
        h_spatial,
        public_spatial,
        priv_opp_hands,
        priv_opp_red,
        priv_live_wall,
        *,
        include_student: bool = True,
    ) -> Dict[str, jnp.ndarray]:
        """Exact Phase 0 critic modules evaluated from frozen public features.

        Explicit names reproduce the original compact method's auto-generated
        LayerNorm keys. No public backbone or policy module executes here.
        """
        cfg = self.cfg
        kw = compute_layer_kwargs(cfg.compute_dtype)
        h_pub, h_spatial, public_spatial = jax.tree_util.tree_map(
            jax.lax.stop_gradient, (h_pub, h_spatial, public_spatial)
        )
        out: Dict[str, jnp.ndarray] = {}
        if include_student:
            student_input = jax.lax.stop_gradient(student_input)
            stu = nn.gelu(
                nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_5")(
                    nn.Dense(cfg.value_hidden_dim, name="student_val_fc1", **kw)(student_input)
                )
            )
            stu = nn.gelu(
                nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_6")(
                    nn.Dense(cfg.value_hidden_dim // 2, name="student_val_fc2", **kw)(stu)
                )
            )
            out["student_rank_logits"] = nn.Dense(
                4, name="student_val_out", dtype=jnp.float32, param_dtype=jnp.float32
            )(stu)
        priv = PrivObsEncoder(
            channels=cfg.priv_channels,
            num_blocks=cfg.priv_blocks,
            out_dim=cfg.priv_dim,
            attn_heads=cfg.spatial_attn_heads,
            compute_dtype=cfg.compute_dtype,
            name="priv_encoder",
        )(priv_opp_hands, priv_opp_red, priv_live_wall, public_spatial=public_spatial, h_spatial_for_teacher=h_spatial)
        tea = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_7")(
                nn.Dense(cfg.value_hidden_dim, name="teacher_val_fc1", **kw)(jnp.concatenate([h_pub, priv], -1))
            )
        )
        tea = nn.gelu(
            nn.LayerNorm(dtype=jnp.float32, name="LayerNorm_8")(
                nn.Dense(cfg.value_hidden_dim // 2, name="teacher_val_fc2", **kw)(tea)
            )
        )
        out["teacher_rank_logits"] = nn.Dense(
            4, name="teacher_val_out", dtype=jnp.float32, param_dtype=jnp.float32
        )(tea)
        out["teacher_tenpai_logits"] = nn.Dense(
            3, name="teacher_tenpai_out", dtype=jnp.float32, param_dtype=jnp.float32
        )(priv)
        return out


def init_sovereign_next_params(
    rng_key: jax.Array,
    cfg: ModelConfig = ModelConfig(),
    spatial_channels: int = 104,
    event_seq_len: int = EVENT_SEQ_LEN,
) -> Dict:
    """Initialize all Sovereign-Next parameters (including Teacher head) strictly in float32."""
    model = SovereignNextNet(cfg=cfg)
    dummy_spatial = jnp.zeros((1, NUM_TILES, spatial_channels), dtype=jnp.float32)
    dummy_events = jnp.zeros((1, event_seq_len, 6), dtype=jnp.int8)
    dummy_mask = jnp.ones((1, event_seq_len), dtype=jnp.bool_)
    dummy_opp_hands = jnp.zeros((1, 3, NUM_TILES, 4), dtype=jnp.float32)
    dummy_opp_red = jnp.zeros((1, 3, NUM_TILES, 1), dtype=jnp.float32)
    dummy_live_wall = jnp.zeros((1, NUM_TILES, 4), dtype=jnp.float32)
    return model.init(
        rng_key,
        spatial_obs=dummy_spatial,
        event_tokens=dummy_events,
        event_mask=dummy_mask,
        priv_opp_hands=dummy_opp_hands,
        priv_opp_red=dummy_opp_red,
        priv_live_wall=dummy_live_wall,
    )


def count_parameters(params: Dict) -> int:
    """Return total scalar parameter count in a Flax parameter pytree."""
    return int(sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(params)))
