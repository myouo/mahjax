"""Downstream Phase 1 / Phase 2 / Phase 3 Interfaces & Frozen Phase 0 Bundle for Sovereign-Next.

In Sovereign-Next, the frozen Phase 0 EMA artifact simultaneously fulfills four roles:
1. `PolicyAnchorInterface`: Initial policy anchor pi_reg^(0) + 3-way split-action R-NaD KL for Phase 2.
2. `ConservedBeliefSamplerInterface`: Physically conserved Belief sampler for Phase 3 online search.
3. `DualCriticBaseInterface`: Initial Student & Teacher rank valuation base for Phase 1 Value Warmup & Phase 2.
4. `PFSPGatekeeperInterface`: Permanent frozen anti-forgetting gatekeeper in the Phase 2 PFSP opponent pool.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ach.config import (
    TENHOU_PHOENIX_7D_POINTS,
    FeatureConfig,
    LossConfig,
    ModelConfig,
    PassGateConfig,
    Phase0Config,
    Phase2HookConfig,
    Phase3HookConfig,
    TrainConfig,
)
from ach.features import encode_public_obs
from ach.losses import NEG_INF, compute_split_action_kl, masked_log_softmax
from ach.model import SovereignNextNet, init_sovereign_next_params
from mahjax.mahjong_4p.state import State
from mahjong_rl.models.precision import assert_fp32_params
from mahjong_rl.trainers.checkpoint import load_params, save_params

BUNDLE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class Phase0Bundle:
    """Immutable frozen Phase 0 deliverable handed off to Phase 1, Phase 2, and Phase 3."""

    config: Phase0Config
    ema_params: Any
    optimal_temperature: float = 1.0
    best_val_policy_nll: float = float("inf")
    best_step: int = 0
    gate_passed: bool = False
    gate_report: Optional[Dict[str, Any]] = None

    def save(self, bundle_dir: Path | str) -> Path:
        """Persist EMA weights (fp32 msgpack) + manifest JSON to `bundle_dir`."""
        assert_fp32_params(self.ema_params, label="phase0_ema_params")
        out = Path(bundle_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_params(jax.device_get(self.ema_params), out / "ema_params.msgpack")
        manifest = {
            "format_version": BUNDLE_FORMAT_VERSION,
            "optimal_temperature": float(self.optimal_temperature),
            "best_val_policy_nll": float(self.best_val_policy_nll),
            "best_step": int(self.best_step),
            "gate_passed": bool(self.gate_passed),
            "config": asdict(self.config),
            "gate_report": self.gate_report,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, bundle_dir: Path | str) -> "Phase0Bundle":
        """Restore a frozen `Phase0Bundle` from disk."""
        src = Path(bundle_dir)
        manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
        cfg_d = manifest["config"]

        gate_d = dict(cfg_d["gate"])
        for rk in (
            "win_rate_range",
            "deal_in_rate_range",
            "riichi_rate_range",
            "meld_rate_range",
            "student_east1_ce_range",
        ):
            if rk in gate_d:
                gate_d[rk] = tuple(gate_d[rk])
        p2_d = dict(cfg_d.get("phase2_hooks", {}))
        if "rank_points" in p2_d:
            p2_d["rank_points"] = tuple(p2_d["rank_points"])

        cfg = Phase0Config(
            env_name=cfg_d.get("env_name", "red_4p"),
            features=FeatureConfig(**cfg_d["features"]),
            model=ModelConfig(**cfg_d["model"]),
            loss=LossConfig(**cfg_d["loss"]),
            train=TrainConfig(**cfg_d["train"]),
            gate=PassGateConfig(**gate_d),
            phase2_hooks=Phase2HookConfig(**p2_d),
            phase3_hooks=Phase3HookConfig(**cfg_d.get("phase3_hooks", {})),
        )
        template = init_sovereign_next_params(
            jax.random.PRNGKey(0),
            cfg=cfg.model,
            spatial_channels=cfg.features.spatial_channels,
            event_seq_len=cfg.features.event_seq_len,
        )
        params = load_params(template, src / "ema_params.msgpack")
        assert_fp32_params(params, label="loaded_phase0_ema_params")
        return cls(
            config=cfg,
            ema_params=params,
            optimal_temperature=float(manifest["optimal_temperature"]),
            best_val_policy_nll=float(manifest["best_val_policy_nll"]),
            best_step=int(manifest["best_step"]),
            gate_passed=bool(manifest["gate_passed"]),
            gate_report=manifest.get("gate_report"),
        )


class PolicyAnchorInterface:
    """Role 1: Frozen Phase 0 policy anchor for Phase 2 ACH + three-way split-action R-NaD."""

    def __init__(self, bundle: Phase0Bundle) -> None:
        self.bundle = bundle
        self.model = SovereignNextNet(cfg=bundle.config.model)
        self.params = bundle.ema_params
        self.temperature = float(bundle.optimal_temperature)
        self._apply_pub = jax.jit(
            lambda p, sp, ev, mk: self.model.apply(p, spatial_obs=sp, event_tokens=ev, event_mask=mk)["policy_logits"]
        )

    def anchor_logits(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        return jax.lax.stop_gradient(self._apply_pub(self.params, spatial_obs, event_tokens, event_mask))

    def policy_log_probs(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
        legal_mask: jnp.ndarray,
        temperature: Optional[float] = None,
    ) -> jnp.ndarray:
        t = self.temperature if temperature is None else float(temperature)
        logits = self.anchor_logits(spatial_obs, event_tokens, event_mask) / jnp.float32(max(t, 1e-4))
        return masked_log_softmax(logits, legal_mask)

    def split_action_kl(
        self,
        online_logits: jnp.ndarray,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
        legal_mask: jnp.ndarray,
        temperature: Optional[float] = None,
    ) -> Dict[str, jnp.ndarray]:
        t = self.temperature if temperature is None else float(temperature)
        ref_logits = self.anchor_logits(spatial_obs, event_tokens, event_mask)
        return compute_split_action_kl(online_logits, ref_logits, legal_mask, temperature=t)


class ConservedBeliefSamplerInterface:
    """Role 2: Physically conserved Belief predictor & particle sampler for Phase 3 online search."""

    def __init__(self, bundle: Phase0Bundle) -> None:
        self.bundle = bundle
        self.model = SovereignNextNet(cfg=bundle.config.model)
        self.params = bundle.ema_params
        self._apply_belief = jax.jit(self._forward_belief)

    def _forward_belief(
        self,
        params: Any,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        out = self.model.apply(params, spatial_obs=spatial_obs, event_tokens=event_tokens, event_mask=event_mask)
        return out["belief_probs"], out["tenpai_probs"]

    def predict_belief(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        return self._apply_belief(self.params, spatial_obs, event_tokens, event_mask)

    @staticmethod
    def sample_determinizations(
        belief_probs: np.ndarray,
        visible_counts: np.ndarray,
        opp_hand_sizes: np.ndarray,
        num_particles: int = 16,
        seed: int = 0,
    ) -> np.ndarray:
        """Sample `num_particles` physically conserved hidden-state determinizations `(P, 34, 4)`."""
        probs = np.clip(np.asarray(belief_probs, dtype=np.float64), 1e-6, 1.0)
        vis = np.asarray(visible_counts, dtype=np.int32)
        hand_sizes = np.asarray(opp_hand_sizes, dtype=np.int32)
        if probs.shape != (34, 4):
            raise ValueError(f"belief_probs must have shape (34, 4), got {probs.shape}")
        if vis.shape != (34,):
            raise ValueError(f"visible_counts must have shape (34,), got {vis.shape}")
        if hand_sizes.shape != (3,):
            raise ValueError(f"opp_hand_sizes must have shape (3,), got {hand_sizes.shape}")
        if np.any((vis < 0) | (vis > 4)):
            raise ValueError("visible_counts entries must be in [0, 4]")

        unseen_per_tile = 4 - vis
        total_unseen = int(unseen_per_tile.sum())
        wall_size = total_unseen - int(hand_sizes.sum())
        if wall_size < 0:
            raise ValueError(
                f"Inconsistent physical counts: total_unseen={total_unseen} < sum(opp_hand_sizes)={int(hand_sizes.sum())}"
            )
        target_caps = np.array([hand_sizes[0], hand_sizes[1], hand_sizes[2], wall_size], dtype=np.int32)

        unseen_copies = np.repeat(np.arange(34, dtype=np.int32), unseen_per_tile)
        rng = np.random.default_rng(int(seed))
        samples = np.zeros((int(num_particles), 34, 4), dtype=np.uint8)

        for p_idx in range(int(num_particles)):
            rem_caps = target_caps.copy()
            order = rng.permutation(unseen_copies)
            for t in order:
                w = probs[t] * rem_caps.astype(np.float64)
                w_sum = float(w.sum())
                if w_sum <= 0.0:
                    w = rem_caps.astype(np.float64)
                    w_sum = float(w.sum())
                w /= w_sum
                bucket = int(rng.choice(4, p=w))
                samples[p_idx, t, bucket] += 1
                rem_caps[bucket] -= 1

        return samples


class DualCriticBaseInterface:
    """Role 3: Initial Student & Teacher rank valuation base for Phase 1 Value Warmup & Phase 2."""

    def __init__(self, bundle: Phase0Bundle) -> None:
        self.bundle = bundle
        self.model = SovereignNextNet(cfg=bundle.config.model)
        self.params = bundle.ema_params
        self._apply_student = jax.jit(
            lambda p, sp, ev, mk: jax.nn.softmax(
                self.model.apply(p, spatial_obs=sp, event_tokens=ev, event_mask=mk)["student_rank_logits"],
                axis=-1,
            )
        )
        self._apply_teacher = jax.jit(
            lambda p, sp, ev, mk, oh, or_, lw: jax.nn.softmax(
                self.model.apply(
                    p,
                    spatial_obs=sp,
                    event_tokens=ev,
                    event_mask=mk,
                    priv_opp_hands=oh,
                    priv_opp_red=or_,
                    priv_live_wall=lw,
                )["teacher_rank_logits"],
                axis=-1,
            )
        )

    def student_rank_probs(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
    ) -> jnp.ndarray:
        return self._apply_student(self.params, spatial_obs, event_tokens, event_mask)

    def student_expected_utility(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
        rank_points: Sequence[float] = TENHOU_PHOENIX_7D_POINTS,
    ) -> jnp.ndarray:
        probs = self.student_rank_probs(spatial_obs, event_tokens, event_mask)
        w = jnp.asarray(rank_points, dtype=jnp.float32)
        return jnp.sum(probs * w[None, :], axis=-1)

    def teacher_rank_probs(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
        priv_opp_hands: jnp.ndarray,
        priv_opp_red: jnp.ndarray,
        priv_live_wall: jnp.ndarray,
    ) -> jnp.ndarray:
        return self._apply_teacher(
            self.params, spatial_obs, event_tokens, event_mask, priv_opp_hands, priv_opp_red, priv_live_wall
        )

    def teacher_expected_utility(
        self,
        spatial_obs: jnp.ndarray,
        event_tokens: jnp.ndarray,
        event_mask: jnp.ndarray,
        priv_opp_hands: jnp.ndarray,
        priv_opp_red: jnp.ndarray,
        priv_live_wall: jnp.ndarray,
        rank_points: Sequence[float] = TENHOU_PHOENIX_7D_POINTS,
    ) -> jnp.ndarray:
        probs = self.teacher_rank_probs(
            spatial_obs, event_tokens, event_mask, priv_opp_hands, priv_opp_red, priv_live_wall
        )
        w = jnp.asarray(rank_points, dtype=jnp.float32)
        return jnp.sum(probs * w[None, :], axis=-1)

    def export_critic_init_params(self) -> Any:
        """Return a fresh copy of fp32 EMA parameters for Phase 1 Value Warmup initialization."""
        return jax.tree_util.tree_map(lambda x: jnp.array(x, dtype=jnp.float32), self.params)


class PFSPGatekeeperInterface:
    """Role 4: Permanent frozen Phase 0 opponent actor for the Phase 2 PFSP league pool."""

    def __init__(self, bundle: Phase0Bundle, greedy: bool = False) -> None:
        self.bundle = bundle
        self.model = SovereignNextNet(cfg=bundle.config.model)
        self.params = bundle.ema_params
        self.temperature = float(bundle.optimal_temperature)
        self.greedy = bool(greedy)

    def act(
        self,
        state: State,
        rng_key: jax.Array,
        temperature: Optional[float] = None,
        greedy: Optional[bool] = None,
    ) -> jnp.ndarray:
        use_greedy = self.greedy if greedy is None else bool(greedy)
        t = self.temperature if temperature is None else float(temperature)
        pub = encode_public_obs(state)
        out = self.model.apply(
            self.params,
            spatial_obs=pub["spatial_obs"][None, ...],
            event_tokens=pub["event_tokens"][None, ...],
            event_mask=pub["event_mask"][None, ...],
        )
        logits = out["policy_logits"][0] / jnp.float32(max(t, 1e-4))
        mask = pub["legal_mask"]
        masked = jnp.where(mask, logits, NEG_INF)
        if use_greedy:
            return jnp.argmax(masked).astype(jnp.int32)
        return jax.random.categorical(rng_key, masked).astype(jnp.int32)
