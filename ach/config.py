"""Configuration dataclasses for Sovereign-Next (ACH + Split-Action R-NaD) Phase 0 and downstream hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple

from mahjax.common.action import Action

# Standard Tenhou Phoenix 4-player hanchan placement points
TENHOU_PHOENIX_7D_POINTS: Tuple[int, int, int, int] = (90, 45, 0, -135)


@dataclass(frozen=True)
class FeatureConfig:
    """Static tensor specifications for Sovereign-Next inputs (zero XLA recompilation)."""

    num_tiles: int = 34
    spatial_channels: int = 104  # Within [96, 112] spec
    event_seq_len: int = 120  # Fixed L=120 covering 99.5% of rounds
    event_token_fields: int = 6  # [rel_seat, event_type, tile_id, is_aka, is_tsumogiri, turn_idx]
    event_feature_dim: int = 33  # 4 (seat) + 10 (type) + 9 (rank) + 7 (honor) + 1 (aka) + 1 (tsumogiri) + 1 (turn_norm)
    num_actions: int = Action.NUM_ACTION  # 87 (exact mahjax alignment, native 2-step riichi)
    max_turn_norm: float = 18.0


@dataclass(frozen=True)
class ModelConfig:
    """Structured Dual-Stream Four-Head Sovereign-Next architecture config (~9.5M params default)."""

    num_blocks: int = 8  # 8~10 Suit-Equivariant ResBlocks
    channels: int = 256  # 192 or 256 (~9.5M params at 8x256)
    se_reduction: int = 4
    spatial_attn_heads: int = 4
    spatial_attn_every: int = 2  # Apply 34-tile Self-Attention every N blocks for cross-suit coupling
    event_dim: int = 192  # Pre-LN Causal Transformer width
    event_layers: int = 3  # 2~3 Causal Transformer layers with RoPE
    event_heads: int = 4
    pub_dim: int = 512  # Shared public context h_pub [B, 512]
    policy_tile_hidden_dim: int = 192  # per-tile discard/red/kan head width
    belief_hidden_dim: int = 192
    value_hidden_dim: int = 256
    priv_channels: int = 128  # Teacher private encoder width (spatial-aligned with public obs)
    priv_blocks: int = 3  # Suit-equivariant ResBlocks inside Teacher PrivObsEncoder
    priv_dim: int = 256
    num_actions: int = Action.NUM_ACTION
    # Gradient isolation wall #2: 0.0 = strict stop_gradient(h_pub / h_spatial) for Teacher Value Head
    teacher_backbone_grad_scale: float = 0.0
    # Compute precision: "bfloat16" on TPU, "float32" on CPU/debug. Params & heads always fp32.
    compute_dtype: Literal["float32", "bfloat16"] = "bfloat16"


@dataclass(frozen=True)
class LossConfig:
    """Phase 0 four-way multi-task loss weights & delayed distillation schedule."""

    # Policy loss: legal-only label smoothing + mild decision-category compensation (NO oversampling)
    label_smoothing: float = 0.01
    w_discard: float = 1.0
    w_call: float = 1.25
    w_riichi: float = 1.25
    # Belief loss
    tenpai_bce_weight: float = 0.3
    # Auxiliary dense tenpai supervision for Teacher PrivObsEncoder (does not touch backbone)
    teacher_tenpai_bce_weight: float = 0.2
    # Dual Critic delayed distillation: lambda_d = 0 -> max_distill over [start_frac, end_frac]
    distill_start_frac: float = 0.20
    distill_end_frac: float = 0.35
    distill_max_lambda: float = 0.50
    # Total loss combination weights
    policy_loss_weight: float = 1.0
    belief_loss_weight: float = 0.8
    student_value_loss_weight: float = 0.5
    teacher_value_loss_weight: float = 0.3


@dataclass(frozen=True)
class TrainConfig:
    """Phase 0 TPU/JAX optimization, EMA, and Early Stopping config."""

    batch_size: int = 2048  # 1024 or 2048 on TPU (must be divisible by local_device_count for SPMD)
    learning_rate: float = 1e-3
    min_learning_rate: float = 3e-5
    adam_b1: float = 0.9
    adam_b2: float = 0.98
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.999
    max_epochs: float = 6.0  # 3~6 effective epochs typical with 6x suit aug
    eval_every_epochs: float = 0.25
    early_stop_patience: int = 3  # Stop after 2~3 non-improving val Policy NLL evals
    early_stop_min_delta: float = 1e-4
    suit_augment: bool = True  # 6x exact suit permutation (executed on TPU inside train_step)
    prefetch: int = 8
    seed: int = 42


@dataclass(frozen=True)
class PassGateConfig:
    """Four-dimensional hard acceptance gates before freezing Phase 0 -> Phase 1."""

    # 1. Policy accuracy & calibration
    min_discard_top1: float = 0.730
    min_call_f1: float = 0.720
    min_riichi_acc: float = 0.870
    max_call_rate_bias: float = 0.015
    max_riichi_rate_bias: float = 0.015
    temp_cal_min: float = 0.93
    temp_cal_max: float = 1.07
    # 2. Belief physical reasoning
    # Empirical all-turn Tenhou Houou (incl. early turns 1-5) converges around ~0.066 with ~0 train-val gap
    # while still strictly rejecting blind/unaligned belief heads (<0.06); tenpai AUCs gate high-pressure reading.
    min_belief_ce_reduction: float = 0.06  # >= 6% reduction vs uniform-by-hand-size baseline (all turns)
    min_tenpai_auc_all: float = 0.76
    min_tenpai_auc_high: float = 0.84
    # 3. Dual Critic rank valuation
    max_student_rank_ce: float = 1.25
    max_south4_rank_ce: float = 0.85
    # Doc: East-1 should sit near the uniform ln(4)=1.386 baseline (~1.34), never collapse.
    student_east1_ce_range: Tuple[float, float] = (1.19, 1.49)
    # Full-hanchan (8-12 rounds) final_rank CE advantage of 1-round priv_obs (without ura/draw-order leakage)
    # is naturally O(1e-3) over a strong Student (tenpai AUC ~0.96+); >0.12 warns priv_obs leakage.
    min_teacher_advantage: float = 0.0005
    max_teacher_advantage: float = 0.12
    # 4. Closed-loop JAX self-play (128 walls x 4 seat orientations = 512 games)
    eval_num_walls: int = 128
    selfplay_max_steps: int = 2400  # same ceiling as duplicate 1v3; prevents silent truncation
    win_rate_range: Tuple[float, float] = (0.205, 0.240)
    deal_in_rate_range: Tuple[float, float] = (0.105, 0.135)
    riichi_rate_range: Tuple[float, float] = (0.175, 0.230)
    meld_rate_range: Tuple[float, float] = (0.270, 0.370)
    # Doc-required duplicate 1v3 comparison against the frozen v6 BC checkpoint.
    require_v6_baseline: bool = True
    v6_checkpoint_dir: str = ""  # e.g. "checkpoints/sovereign_v6"; empty => gate fails
    min_v6_paired_pt_advantage: float = 0.0  # 95% CI lower bound must exceed this


@dataclass(frozen=True)
class Phase2HookConfig:
    """Reserved configuration hooks for Phase 2 ACH + Split-Action R-NaD + PFSP."""

    kl_weight_discard: float = 0.08
    kl_weight_call: float = 0.12
    kl_weight_riichi: float = 0.15
    pfsp_gatekeeper_weight: float = 0.15
    rank_points: Tuple[int, int, int, int] = TENHOU_PHOENIX_7D_POINTS


@dataclass(frozen=True)
class Phase3HookConfig:
    """Reserved configuration hooks for Phase 3 Online Belief-Sampling Search."""

    num_particles: int = 64
    belief_temperature: float = 1.0
    enforce_physical_conservation: bool = True


@dataclass(frozen=True)
class Phase0Config:
    """Top-level Sovereign-Next Phase 0 configuration bundle."""

    env_name: Literal["red_4p"] = "red_4p"
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    gate: PassGateConfig = field(default_factory=PassGateConfig)
    phase2_hooks: Phase2HookConfig = field(default_factory=Phase2HookConfig)
    phase3_hooks: Phase3HookConfig = field(default_factory=Phase3HookConfig)

    @classmethod
    def tiny(cls) -> "Phase0Config":
        """Lightweight preset for unit tests, CPU smoke runs, and parity checks."""
        return cls(
            model=ModelConfig(
                num_blocks=2,
                channels=48,
                se_reduction=4,
                spatial_attn_heads=4,
                spatial_attn_every=2,
                event_dim=48,
                event_layers=1,
                event_heads=4,
                pub_dim=64,
                belief_hidden_dim=48,
                value_hidden_dim=48,
                priv_channels=24,
                priv_blocks=1,
                priv_dim=48,
                compute_dtype="float32",
            ),
            train=TrainConfig(
                batch_size=16,
                max_epochs=2.0,
                eval_every_epochs=0.5,
                early_stop_patience=2,
                prefetch=0,
            ),
            gate=PassGateConfig(eval_num_walls=2),
        )
