"""Configuration dataclasses and five-dimensional pass gates for Sovereign-Next Phase 1.

Phase 1 locks down:
1. Offline-online feature parity + pure-JAX zero-recompile on-policy rollout throughput.
2. Honest 128 x 4 fixed-wall duplicate evaluation engine (with persisted 24-kyoku wall pool).
3. Frozen offline 12-dim macro-table potential distribution p_Phi(M) in Delta^4.
4. Frozen-backbone dual-critic warmup via Rao-Blackwell Simplex TD(lambda) & Teacher -> Student distillation.
5. Empty-run sparse-reward GAE probe (gamma=1.0, zero double-counting).

Defaults are tuned specifically for Google Colab TPU v5e-1 (single chip, 15.75 GB HBM, bf16 MXU).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple

from ach.config import TENHOU_PHOENIX_7D_POINTS

# Normalized Tenhou Phoenix 7d points: (90, 45, 0, -135) / 90 = (1.0, 0.5, 0.0, -1.5)
NORMALIZED_7D_POINTS: Tuple[float, float, float, float] = (1.0, 0.5, 0.0, -1.5)


@dataclass(frozen=True)
class MacroPhiConfig:
    """Frozen 12-dim macro input with score-aware MLP and independent calibration."""

    feature_dim: int = 12
    hidden_dim: int = 96
    num_layers: int = 3
    batch_size: int = 4096
    learning_rate: float = 3e-3
    min_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 32
    min_epochs: int = 12
    early_stop_patience: int = 6
    early_stop_min_delta: float = 1e-5
    architecture_version: int = 3
    opening_min_rem_wall: int = 68  # Kyoku-start filter (rem_wall in [68, 70])
    max_train_samples: int = 1_500_000
    max_val_samples: int = 200_000
    seed: int = 42
    feature_version: int = 2
    allow_legacy_shards: bool = False  # Synthetic smoke tests only; never production.


@dataclass(frozen=True)
class RolloutConfig:
    """Pure-JAX zero-recompile on-policy rollout config (tuned for Colab TPU v5e-1)."""

    num_envs: int = 64  # Fits comfortably in 15.75 GB HBM; auto-halves on compile OOM
    rollout_steps: int = 256  # T = 256 steps per lax.scan; all 4 seats collected on-policy
    chunks_per_update: int = 4  # 4 * 64 * 256 = 65,536 transitions; NEVER multiply by four again.
    temperature: float = 1.0  # Strictly stochastic sampling (T=1.0), NEVER greedy argmax
    auto_skip_forced: bool = True  # Skip trivial 1-legal-action steps inside env.step
    reset_mode: Literal["gated", "select"] = "gated"
    stagger_envs: bool = False  # Training starts from BC-only states; no rule-based stagger.
    seed: int = 42
    bootstrap_max_steps: int = 512
    defer_teacher: bool = True  # Batch privileged critic inference outside the environment scan.
    tune_throughput: bool = True
    max_tuned_envs: int = 128  # Benchmark MXU-friendly widths; never scale training-buffer capacity with this.


@dataclass(frozen=True)
class DuplicateEvalConfig:
    """128 walls x 4 seat rotations = 512 games honest fixed-wall duplicate evaluation."""

    num_walls: int = 128
    max_kyokus_per_wall: int = 24  # Covers renchan/exhaustive-draw marathons
    max_steps_per_game: int = 6000  # auto_skip_forced=False counts forced draws; match complete-game safety limit
    chunk_walls: int = 16  # 16 * 4 = 64 lanes per launch; auto-halves on TPU compile OOM
    temperature: float = 1.0
    greedy: bool = False  # Independent stochastic rotations have an empirically measured SE.
    rank_points: Tuple[float, float, float, float] = TENHOU_PHOENIX_7D_POINTS
    bootstrap_samples: int = 10_000
    wall_pool_seed: int = 20260401
    play_seed: int = 42
    common_play_keys: bool = False  # Exact coupled self-check uses True; comparison uses independent rotations.


@dataclass(frozen=True)
class WarmupTrainConfig:
    """Frozen-backbone Dual Critic warmup hyperparameters (Section 4 of ach_arch_phase1.md)."""

    num_updates: int = 80  # Initial budget; runtime and convergence must be measured.
    num_minibatches: int = 16
    update_epochs: int = 1  # Single pass per complete-hanchan batch avoids memorizing 128-256 game noise.
    learning_rate: float = 8e-5  # Gentle fine-tuning preserves Phase 0 EMA calibration on frozen h_pub.
    min_learning_rate: float = 5e-6
    warmup_updates: int = 10
    adam_b1: float = 0.9
    adam_b2: float = 0.98
    weight_decay: float = 1e-4
    grad_clip_norm: float = 0.5
    critic_ema_decay: float = 0.90  # Polyak EMA strictly on critic leaves (frozen leaves stay 0-bit drift).
    # Simplex TD(lambda) & Rao-Blackwell blending weights
    lambda_v: float = 0.95
    alpha_rb_east: float = 0.0  # v3 uses terminal supervision until independent ablation supports macro shrinkage.
    alpha_rb_south13: float = 0.0
    alpha_rb_south4: float = 0.0
    # Complete-game supervision must dominate teacher distillation.
    student_target_weight: float = 0.75
    student_distill_weight: float = 0.25
    teacher_tenpai_aux_weight: float = 0.05
    target_protocol_version: int = 3
    train_hanchans_per_update: int = 256  # 2x independent hanchan outcomes per update at fixed 65,536 reservoir cap.
    train_decisions_per_update: int = 65_536
    complete_game_max_steps: int = 6000
    terminal_target_weight: float = 0.75
    selection_num_games: int = 256
    # Empty-run GAE probe settings (strictly sparse terminal reward, gamma=1.0)
    gae_gamma: float = 1.0
    gae_lambda: float = 0.96
    gae_rank_points: Tuple[float, float, float, float] = NORMALIZED_7D_POINTS
    # Validation rollout & logging
    val_rollout_steps: int = 512
    val_num_games: int = 256  # >= min_val_hanchans (128); lowers paired bootstrap SE without relaxing gates.
    val_max_steps: int = 6000  # Safety limit: reaching it invalidates the entire validation.
    val_seed: int = 20261203
    validate_every: int = 10
    log_every: int = 10
    checkpoint_every: int = 20
    seed: int = 42


@dataclass(frozen=True)
class Phase1GateConfig:
    """Five-dimensional quantitative Phase 1 pass gate (Section 5 of ach_arch_phase1.md)."""

    # 1. Infrastructure & throughput
    max_parity_abs_err: float = 1e-5
    min_parity_games: int = 100
    min_dup_walls: int = 128
    min_rollout_sps: float = 3500.0
    max_swap_overhead_frac: float = 0.05
    # 2. 128 x 4 duplicate eval self-check (Phase0-BC vs 3x Phase0-BC)
    max_dup_pt_abs_bias: float = 1.5
    dup_avg_rank_range: Tuple[float, float] = (2.47, 2.53)
    dup_se_range: Tuple[float, float] = (0.0, 4.5)  # Smaller SE is better; never reject improved precision.
    max_dup_eval_sec: float = 90.0
    # 3. Frozen offline macro potential p_Phi(M)
    # 60k Houou pre-deal tables: independent models converge near 1.115 CE,
    # exact South-4 near .664. Prior 1.08/.65 targets lacked empirical support.
    macro_phi_ce_range: Tuple[float, float] = (0.0, 1.13)
    max_macro_phi_south4_ce: float = 0.70  # round==7 only; West extension reported separately.
    max_macro_phi_ece: float = 0.015
    max_macro_phi_perm_err: float = 1e-3
    # 4. Dual Critic online warmup accuracy
    max_student_rank_ce: float = 1.20
    max_teacher_rank_ce: float = 1.20
    max_student_south4_ce: float = 0.85
    min_teacher_rank_r2: float = 0.10
    min_student_rank_r2: float = 0.10
    min_val_hanchans: int = 128
    min_val_south4_steps: int = 512
    min_student_ce_improvement: float = 0.001
    max_student_ece: float = 0.025
    max_macro_online_residual: float = 0.04
    max_rb_brier_regression: float = 0.005  # Cross-game predictive Brier delta; same-label targets diagnostic only.
    max_student_mean_bias: float = 2.0  # |E[V_pub - actual_return]| on the same decisions, in pt.
    student_cal_slope_range: Tuple[float, float] = (0.85, 1.15)
    max_policy_drift: float = 0.0  # Strictly zero-bit policy drift
    # 5. Empty-run sparse-reward GAE probe (gamma=1.0, normalized w_pt=[1, 0.5, 0, -1.5])
    max_gae_adv_abs_mean: float = 0.015
    gae_adv_std_range: Tuple[float, float] = (0.15, 0.35)
    # Optional switches for CPU smoke / CI runs
    enforce_tpu_speed_gates: bool = True
    production: bool = True


@dataclass(frozen=True)
class Phase1Config:
    """Top-level Sovereign-Next Phase 1 configuration bundle."""

    env_name: Literal["red_4p"] = "red_4p"
    macro_phi: MacroPhiConfig = field(default_factory=MacroPhiConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    dup_eval: DuplicateEvalConfig = field(default_factory=DuplicateEvalConfig)
    warmup: WarmupTrainConfig = field(default_factory=WarmupTrainConfig)
    gate: Phase1GateConfig = field(default_factory=Phase1GateConfig)

    def __post_init__(self) -> None:
        if self.warmup.target_protocol_version != 3:
            raise ValueError("Phase 1 requires complete-game value target protocol v3")
        if self.rollout.temperature != 1.0 or self.warmup.gae_gamma != 1.0:
            raise ValueError("Phase 1 requires stochastic temperature=1 and sparse-reward gamma=1")
        if not 0.0 <= self.warmup.lambda_v <= 1.0 or not 0.0 <= self.warmup.gae_lambda <= 1.0:
            raise ValueError("lambda must lie in [0, 1]")
        if any(
            not 0.0 <= a <= 1.0
            for a in (self.warmup.alpha_rb_east, self.warmup.alpha_rb_south13, self.warmup.alpha_rb_south4)
        ):
            raise ValueError("Rao-Blackwell weights must lie in [0, 1]")
        if (
            min(
                self.rollout.num_envs,
                self.rollout.rollout_steps,
                self.rollout.chunks_per_update,
                self.rollout.bootstrap_max_steps,
                self.rollout.max_tuned_envs,
                self.warmup.num_updates,
                self.warmup.val_num_games,
                self.warmup.val_max_steps,
                self.warmup.val_rollout_steps,
                self.warmup.num_minibatches,
                self.warmup.update_epochs,
                self.warmup.train_hanchans_per_update,
                self.warmup.train_decisions_per_update,
                self.warmup.complete_game_max_steps,
                self.warmup.selection_num_games,
                self.dup_eval.num_walls,
                self.dup_eval.max_kyokus_per_wall,
            )
            <= 0
        ):
            raise ValueError("Phase 1 dimensions and training budget must be positive")
        if self.gate.production and self.macro_phi.allow_legacy_shards:
            raise ValueError("Production Phase 1 cannot use legacy decision-shard macro data")
        if self.rollout.stagger_envs:
            raise ValueError("Phase 1 cannot initialize training with rule-based stagger trajectories")
        if self.gate.production and (
            self.dup_eval.greedy or self.dup_eval.temperature != 1.0 or self.dup_eval.common_play_keys
        ):
            raise ValueError(
                "Production evaluation requires independent stochastic rotations; coupling is a separate self-check"
            )
        if self.macro_phi.feature_dim != 12 or self.macro_phi.feature_version != 2:
            raise ValueError("Phase 1 requires MacroPhi feature version 2 with 12 inputs")
        if self.macro_phi.architecture_version != 3:
            raise ValueError("Phase 1 requires score-aware MacroPhi architecture version 3")
        if min(self.macro_phi.epochs, self.macro_phi.min_epochs, self.macro_phi.early_stop_patience) <= 0:
            raise ValueError("MacroPhi epoch budget and patience must be positive")
        if not 0 <= self.warmup.terminal_target_weight <= 1:
            raise ValueError("Terminal target weight must be in [0, 1]")
        if not 0.0 <= self.warmup.critic_ema_decay < 1.0:
            raise ValueError("critic_ema_decay must lie in [0, 1)")

    @classmethod
    def tiny(cls) -> "Phase1Config":
        """Lightweight preset for CPU unit tests and fast end-to-end smoke checks."""
        return cls(
            macro_phi=MacroPhiConfig(
                hidden_dim=32,
                num_layers=2,
                batch_size=32,
                epochs=2,
                min_epochs=1,
                opening_min_rem_wall=0,
                max_train_samples=500,
                max_val_samples=200,
                allow_legacy_shards=True,
            ),
            rollout=RolloutConfig(
                num_envs=4,
                rollout_steps=16,
                chunks_per_update=1,
                stagger_envs=False,
                tune_throughput=False,
            ),
            dup_eval=DuplicateEvalConfig(
                num_walls=2,
                max_kyokus_per_wall=8,
                max_steps_per_game=60,
                chunk_walls=2,
                bootstrap_samples=200,
            ),
            warmup=WarmupTrainConfig(
                num_updates=2,
                num_minibatches=2,
                update_epochs=1,
                warmup_updates=1,
                val_rollout_steps=16,
                val_num_games=4,
                val_max_steps=16,
                train_hanchans_per_update=4,
                train_decisions_per_update=64,
                complete_game_max_steps=4096,
                selection_num_games=4,
                validate_every=0,
                log_every=1,
                checkpoint_every=1,
            ),
            gate=Phase1GateConfig(
                enforce_tpu_speed_gates=False,
                production=False,
            ),
        )
