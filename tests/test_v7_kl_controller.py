"""Regression tests for the KL-controller / self-healing interaction.

The 2026-11-30 collapse (updates 750-1000) had two causes that must stay
fixed:

1. The KL-targeted LR controller could ratchet to 8x base and then cancel a
   self-healing 0.25x cut (0.25 * 8 = 2x base). It is now rate-limited,
   bounded, and frozen after a heal.
2. Cumulative drift from the BC anchor (bc_kl) and the call/meld rate were
   invisible to the health probes. Both are now monitored.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from mahjong_rl.algo.sovereign_v6 import (
    SelfHealingManager,
    reset_kl_lr_scale_after_heal,
    update_kl_lr_scale,
)
from mahjong_rl.config import RNaDConfig


def test_kl_controller_rate_limit_and_cap():
    scale = update_kl_lr_scale(
        1.0, 1e-6, 0.01, min_scale=0.25, max_scale=2.0, max_step=0.25, deadband=0.2
    )
    assert scale == 1.25
    for _ in range(20):
        scale = update_kl_lr_scale(
            scale, 1e-6, 0.01, min_scale=0.25, max_scale=2.0, max_step=0.25, deadband=0.2
        )
    assert scale == 2.0


def test_kl_controller_deadband_and_downward_rate_limit():
    # Exactly at target: unchanged.
    assert update_kl_lr_scale(1.5, 0.01, 0.01, max_scale=2.0) == 1.5
    # Within the 20% deadband: unchanged.
    assert update_kl_lr_scale(1.5, 0.011, 0.01, max_scale=2.0) == 1.5
    # Far above target: at most a 20% cut per update (max_step=0.25).
    scale = update_kl_lr_scale(1.5, 0.04, 0.01, max_scale=2.0, max_step=0.25)
    assert scale == pytest.approx(1.2)


def test_heal_resets_controller_and_starts_cooldown():
    cfg = RNaDConfig(kl_lr_cooldown=15)
    scale, cooldown = reset_kl_lr_scale_after_heal(4.0, 0, cfg)
    assert scale == 1.0
    assert cooldown == 15
    # A lower existing scale is preserved; a longer cooldown is not shortened.
    scale, cooldown = reset_kl_lr_scale_after_heal(0.5, 20, cfg)
    assert scale == 0.5
    assert cooldown == 20


def _healer(**overrides) -> SelfHealingManager:
    kwargs = dict(
        max_bc_kl=0.25,
        max_p_call_legal=0.28,
        min_policy_entropy=0.35,
        max_p_riichi_legal=1.0,
        safe_snapshot_max_p_riichi=1.0,
    )
    kwargs.update(overrides)
    cfg = RNaDConfig(**kwargs)
    healer = SelfHealingManager(cfg=cfg)
    healer.save_checkpoint(0, {"dummy": jnp.zeros((1,), dtype=jnp.float32)})
    return healer


def _metrics(**overrides):
    metrics = {
        "approx_kl": 0.005,
        "policy_entropy": 0.60,
        "oracle_birkhoff_err": 0.0,
        "p_riichi_legal": 0.50,
        "n_riichi_legal": 0.0,
        "bc_kl": 0.10,
        "p_call_legal": 0.10,
        "n_call_legal": 1000.0,
    }
    metrics.update(overrides)
    return metrics


def test_healer_triggers_on_bc_kl_drift():
    healer = _healer()
    report = healer.evaluate_probes(_metrics(bc_kl=0.30), distinct_deck_ratio=1.0)
    assert report.action_taken == "rollback_and_halve_lr"
    assert any("bc_kl" in reason for reason in report.reasons)
    assert healer.current_lr_scale == 0.5


def test_healer_triggers_on_call_rate_drift():
    healer = _healer(max_bc_kl=0.0)
    report = healer.evaluate_probes(
        _metrics(p_call_legal=0.35), distinct_deck_ratio=1.0
    )
    assert report.action_taken == "rollback_and_halve_lr"
    assert any("p_call_legal" in reason for reason in report.reasons)


def test_snapshot_safety_rejects_drifted_metrics():
    healer = _healer()
    assert healer.is_snapshot_safe(_metrics())
    # The 750 snapshot (bc_kl ~0.17) must remain a valid rollback target.
    assert healer.is_snapshot_safe(_metrics(bc_kl=0.17))
    assert not healer.is_snapshot_safe(_metrics(bc_kl=0.20))
    assert not healer.is_snapshot_safe(_metrics(p_call_legal=0.26))


def test_probe_windows_clear_after_checkpoint():
    healer = _healer()
    healer.evaluate_probes(_metrics(bc_kl=0.20, p_call_legal=0.20), distinct_deck_ratio=1.0)
    assert len(healer.bc_kl_window) == 1
    assert len(healer.p_call_window) == 1
    healer.save_checkpoint(1, {"dummy": jnp.zeros((1,), dtype=jnp.float32)})
    assert not healer.bc_kl_window
    assert not healer.p_call_window
