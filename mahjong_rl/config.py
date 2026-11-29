"""Unified configuration and hardware presets for Sovereign-Mahjong V6."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

# Tenhou 4-player Phoenix 7-dan placement points (default eval/core benchmark)
TENHOU_RANK_POINTS: Tuple[int, int, int, int] = (90, 45, 0, -135)
DEFAULT_UMA_10_30: Tuple[int, int, int, int] = (300, 100, -100, -300)


@dataclass(frozen=True)
class ModelConfig:
    """36x Algebraically Equivariant Sovereign-Mahjong V6 Backbone & Head config."""

    num_blocks: int = 4  # SuitBlocked + Cross-Suit Sanshoku residual blocks
    channels: int = 128  # Backbone spatial width (~5.2M at 6x160 or lean 4x128)
    river_dim: int = 32  # Per-player CausalRiverScatterEncoder width (4 * 32 = 128ch)
    attn_heads: int = 4  # Top 34-token equivariant Multi-Head Self-Attention
    se_reduction: int = 4
    global_hidden_dim: int = 128
    value_hidden_dim: int = 128  # public rank/value head hidden width
    num_actions: int = 87
    # Bounded strictly-positive physics residual gates: beta = beta_max * sigmoid(raw)
    beta_risk_max: float = 3.0
    beta_offense_max: float = 3.0
    # Logit centering & bidirectional bound: max odds ratio = exp(16) ~ 8.88e6
    logit_clip_bound: float = 8.0
    # Backbone GEMM dtype. Params/Adam stay fp32; "bfloat16" is the TPU fast path.
    compute_dtype: str = "float32"


@dataclass(frozen=True)
class BeliefConfig:
    """P0 Quasi-Static Belief Network (B_fast -> B_EMA) config."""

    num_blocks: int = 3
    channels: int = 96
    river_dim: int = 24
    attn_heads: int = 4
    global_hidden_dim: int = 96
    # Unweighted standard BCE with prior log-odds bias init log(0.015 / 0.985)
    ron_prior_bias_init: float = -4.184137
    score_bin_loss_coef: float = 0.30
    call_threat_loss_coef: float = 0.15
    tenpai_loss_coef: float = 0.05
    ema_tau: float = 1e-4  # Quasi-static EMA smoothing for B_EMA
    utility_dropout: float = 0.20  # Bayesian fallback to w_table + is_known=0
    lr: float = 2e-4
    weight_decay: float = 5e-4
    grad_clip_norm: float = 0.3
    batch_size: int = 512
    num_epochs: int = 5
    seed: int = 0
    compute_dtype: str = "float32"


@dataclass(frozen=True)
class GRPConfig:
    """Birkhoff Doubly-Stochastic (4, 4) Global Reward Predictor (GRP_base + GRP_EMA)."""

    hidden_dim: int = 128
    num_layers: int = 3
    sinkhorn_iters: int = 50
    tau_prior: float = 1.5  # Temperature scaling when injected as Oracle residual
    ema_tau: float = 1e-4  # Slow GRP_EMA for TD anchoring only (input stays frozen!)
    lr: float = 3e-4
    batch_size: int = 1024
    num_epochs: int = 10
    # Accepted for uniform plumbing; GRPNet stays fp32 (tiny + Sinkhorn).
    compute_dtype: str = "float32"


@dataclass(frozen=True)
class OracleConfig:
    """P1 Birkhoff Doubly-Stochastic History-State Hybrid Tabular+Spatial Oracle Critic."""

    num_blocks: int = 1
    channels: int = 48
    attn_heads: int = 4
    global_hidden_dim: int = 48
    tabular_hidden_dim: int = 192
    head_hidden_dim: int = 128
    sinkhorn_iters: int = 50
    tau_prior: float = 1.0
    # Direct ego-weighted intra-round utility shift head + balanced Dual-Horizon auxiliary heads
    delta_u_loss_coef: float = 25.0
    ego_seat_loss_weight: float = 2.0
    round_win_loss_coef: float = 0.05
    round_score_loss_coef: float = 0.25
    lr: float = 2e-4
    weight_decay: float = 2e-2
    grad_clip_norm: float = 1.0
    replay_updates: int = 6
    update_epochs: int = 1
    compute_dtype: str = "float32"


@dataclass(frozen=True)
class RNaDConfig:
    """P3 Clean Unbiased Asymmetric PPO + R-NaD + Triple-Armor Safety Shield + PFSP."""

    # Dual-rate Simplex TD(lambda): exact round-end GRP evaluation (no intra-round or cross-round noise)
    lambda_intra: float = 1.0  # 1.0 = exact round-horizon return (no intra-round Oracle bootstrapping)
    lambda_inter: float = 0.0  # 0.0 = exact round-end GRP_EMA(s_{rend+1}) / terminal rank
    mask_unterminated_tail: bool = True  # Exclude truncated rollout-tail rounds from policy/critic updates

    # Running-RMS advantage scaling (NO mean subtraction, active_mask only)
    running_rms_beta: float = 0.99
    running_rms_eps: float = 1e-5

    # PPO-Clip + R-NaD KL Magnet (outer_reset_steps=0 keeps permanent BC anchor)
    clip_eps: float = 0.20
    # Optional per-decision-type loss weights. 1.0 = plain masked mean.
    # Riichi/call decisions are ~2.4%/18% of active decisions but high impact.
    riichi_loss_weight: float = 1.0
    call_loss_weight: float = 1.0
    # Optional PPO KL-targeted LR controller: 0 disables. When > 0, the next
    # update's policy LR is scaled by sqrt(target_kl / approx_kl). The controller
    # is bounded and rate-limited so it cannot wind up and silently cancel a
    # self-healing LR cut:
    #   - scale clipped to [kl_lr_min, kl_lr_max]
    #   - at most +/-kl_lr_rate multiplicative change per update
    #   - deadband around target_kl (ignore noise)
    #   - frozen for kl_lr_cooldown updates after a self-heal rollback
    target_kl: float = 0.0
    kl_lr_min: float = 0.25
    kl_lr_max: float = 2.0
    kl_lr_rate: float = 0.25
    kl_lr_deadband: float = 0.20
    kl_lr_cooldown: int = 15
    alpha_rnad: float = 0.12
    outer_reset_steps: int = 0  # 0 = permanent BC anchor; >0 resets rho_base periodically
    pfsp_snapshot_interval: int = 200  # Snapshot interval into PFSP/outer pool when outer_reset_steps=0
    reset_warmup_steps: int = 30  # Short LR warmup at Phase-2 entry / after outer reset
    # Dual-anchor entropy floor on rho_{k+1} = (1 - mix_bc - mix_u)*rho_base + mix_bc*pi_bc + mix_u*U_legal
    rho_mix_bc: float = 0.10
    rho_mix_uniform: float = 0.005
    entropy_coef: float = 0.002

    # Public true-return value path (Stage 1). Opt-in so the legacy tests/path stay
    # available; the new runner (run_local_rl --public-value) sets this True.
    use_public_value: bool = False
    # Fallback if the public rank head cannot beat the GRP gate: use the frozen
    # public GRP table prior as the non-terminal bootstrap target.  The online
    # rank head remains the value baseline and is still trained to the terminal /
    # GRP targets.  Default False (target-head bootstrap).
    grp_bootstrap_target: bool = False
    # Standard true-return advantage: turn-based GAE(gamma=1, lambda=0.95) on the
    # exact terminal utility, using the public v_me as the baseline.  Replaces the
    # round-horizon TD residual as the policy advantage; the distribution target
    # is still used for the rank CE.
    use_gae_advantage: bool = False
    gamma: float = 1.0
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    rank_coef: float = 0.1
    value_target_tau: float = 0.005
    alpha_rnad_start: float = 0.12
    alpha_rnad_end: float = 0.0
    entropy_coef_start: float = 0.002
    entropy_coef_end: float = 0.0

    # Triple-Armor Softened Support-Set Safety Shield
    bc_soft_temp: float = 1.8
    shield_tau_safe: float = 1e-3
    shield_c_max: float = 5.0
    shield_lambda_start: float = 0.05
    shield_lambda_end: float = 0.005
    shield_decay_scale: float = 0.30

    # Policy optimizer (isolated from Oracle & Belief)
    policy_lr: float = 3e-5
    policy_weight_decay: float = 1e-4
    policy_grad_clip: float = 0.5

    # Freeze Phase 0 calibrated BeliefNet during RL by default to prevent Ron-truncation poisoning
    freeze_belief: bool = True
    # In the public-value path the Oracle is a pure auxiliary branch: the policy
    # targets come from the public rank head, and no policy/value gradient flows
    # into the Oracle. Once the warmup readiness gate has used it, continuing to
    # train it costs ~20% of the update for a converged auxiliary CE. Set False
    # to train it only through warmup. Legacy use_public_value=False must keep
    # this True (the Oracle drives the policy advantage there).
    train_oracle_after_warmup: bool = True
    # Sparse static-capacity legal-ron compaction when freeze_belief=False (auto-floored to 2 * n_per_dev)
    ron_k_max: int = 8192
    # Meta-table pool & PFSP opponent sampling
    phoenix_7d_only: bool = True
    pfsp_frac: float = 0.625
    opp_temperature: float = 0.35
    pfsp_pool_size: int = 8
    utility_dropout: float = 0.20
    # PSRO column best response: the three opponent seats learn (one frozen candidate
    # seat) instead of the default one learning candidate seat. Used by run_psro.
    psro_column_br: bool = False

    # Phase 1 frozen-policy warmup & Oracle readiness gates before unlocking policy updates
    # (`warmup_ece_gate` & `warmup_auc_gate` are Phase 0 GRP/Belief validation gates kept for config compatibility)
    warmup_updates: int = 100
    warmup_ece_gate: float = 0.04
    warmup_auc_gate: float = 0.85

    # Self-Healing Circuit Breaker thresholds
    audit_interval: int = 50
    max_approx_kl: float = 0.045
    min_policy_entropy: float = 0.35
    min_distinct_deck_ratio: float = 0.95
    max_birkhoff_err: float = 1e-3
    max_p_riichi_legal: float = 0.78
    safe_snapshot_max_p_riichi: float = 0.65
    # Cumulative behavioral-drift probes. 0 disables. ``bc_kl`` is the only
    # cheap every-update signal that catches drift from the BC anchor;
    # ``approx_kl`` only measures the size of one update and can look healthy
    # while bc_kl grows monotonically. ``p_call_legal`` catches call/meld drift.
    max_bc_kl: float = 0.0
    max_p_call_legal: float = 0.0
    riichi_probe_window: int = 5
    riichi_probe_min_samples: int = 160
    max_outer_snapshots: int = 5
    max_consecutive_heals: int = 5


@dataclass(frozen=True)
class BCConfig:
    """Phase 0-C Isomorphic Behavior Cloning config (includes frozen Delta_U + beta_risk/offense)."""

    env_name: Literal["red_4p", "no_red_4p"] = "red_4p"
    model: ModelConfig = field(default_factory=ModelConfig)
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 512
    num_epochs: int = 5
    grad_clip_norm: float = 1.0
    suit_augment: bool = True
    utility_dropout: float = 0.30
    rank_coef: float = 0.10  # public rank/value head supervised warm-start
    # Distill the frozen public GRP rank distribution into the public rank head.
    # The local head (CE ~1.34) is worse than the GRP (CE ~1.10-1.14); this term
    # makes the head at least reproduce the GRP's public table prior.
    grp_distill_coef: float = 0.50
    seed: int = 0


@dataclass(frozen=True)
class RLConfig:
    """Full-hanchan PureJaxRL Sovereign-Mahjong V6 training configuration."""

    env_name: Literal["red_4p", "no_red_4p"] = "red_4p"
    round_mode: Literal["single", "east", "half"] = "half"
    # Auto-play decisions with exactly one legal action (mostly a riichi
    # player's forced tsumogiri) inside env.step, so the network is only called
    # at real decisions. Off by default for API/test compatibility.
    auto_skip_forced: bool = False

    model: ModelConfig = field(default_factory=ModelConfig)
    belief: BeliefConfig = field(default_factory=BeliefConfig)
    grp: GRPConfig = field(default_factory=GRPConfig)
    oracle: OracleConfig = field(default_factory=OracleConfig)
    rnad: RNaDConfig = field(default_factory=RNaDConfig)

    # Single-GPU scaled rollout & optimization (B=32, T=256 -> 8192 transitions/update)
    num_envs: int = 32
    num_steps: int = 256
    num_updates: int = 12000  # 32 * 256 * 12000 = 98.3M env steps (10 outer epochs of 9.8M)
    update_epochs: int = 2
    minibatch_size: int = 1024  # Micro-batch sized for <0.5GB dynamic activations
    seed: int = 0


@dataclass(frozen=True)
class EvalConfig:
    """Fixed-wall Duplicate 1v3 evaluation configuration.

    `rule_name` is the Tenhou/M-League rule used for both the policy input and scoring.
    If `rank_points` is None, the rule's official raw points are used (7d=(90,45,0,-135),
    10d=(90,45,0,-180)); pass explicit `rank_points` only for a clearly named custom scale.
    The raw null (10d = -11.25) and the normalized (raw-null)/spread are reported separately.
    """

    env_name: Literal["red_4p", "no_red_4p"] = "red_4p"
    round_mode: Literal["single", "east", "half"] = "half"
    num_walls: int = 250  # Total games = 4 * num_walls
    max_steps: int = 2400  # Hard cap; the on-device while-loop exits as soon as all lanes finish
    rule_name: str = "7d"
    rank_points: Optional[Tuple[float, float, float, float]] = None
    seed: int = 42
    greedy: bool = True  # evaluation actor mode; sample mode uses the policy


def make_dev_6gb_config() -> RLConfig:
    """Fast memory-friendly preset for local RTX 3060 6GB dev & smoke runs."""
    return RLConfig(
        round_mode="half",
        model=ModelConfig(num_blocks=2, channels=64, river_dim=16, attn_heads=4, global_hidden_dim=64),
        belief=BeliefConfig(num_blocks=2, channels=48, river_dim=16, attn_heads=4, global_hidden_dim=48),
        grp=GRPConfig(hidden_dim=64, num_layers=2),
        oracle=OracleConfig(
            num_blocks=1,
            channels=48,
            attn_heads=4,
            global_hidden_dim=48,
            tabular_hidden_dim=96,
            head_hidden_dim=64,
            replay_updates=2,
        ),
        rnad=RNaDConfig(
            outer_reset_steps=20,
            reset_warmup_steps=5,
            ron_k_max=256,
            warmup_updates=2,
            audit_interval=5,
        ),
        num_envs=16,
        num_steps=64,
        num_updates=10,
        update_epochs=2,
        minibatch_size=256,
        seed=0,
    )
