"""Opt-in bf16 compute: params stay fp32, outputs stay fp32 where it matters.

These run on the CPU backend so they do not depend on the host GPU's bf16
support and cannot OOM a concurrent training job. The real TPU path uses the
same code; the dtype of every parameter leaf and of the output heads is what
this test pins.
"""

from __future__ import annotations

from dataclasses import asdict

import jax
import jax.numpy as jnp
import pytest

from mahjong_rl.config import BeliefConfig, ModelConfig, OracleConfig
from mahjong_rl.models.belief import BeliefNet
from mahjong_rl.models.equivariant import SovereignPolicyNet
from mahjong_rl.models.oracle import OracleCriticNet
from mahjong_rl.models.precision import assert_fp32_params, resolve_compute_dtype


def test_resolve_compute_dtype() -> None:
    assert resolve_compute_dtype("float32") == jnp.float32
    assert resolve_compute_dtype("fp32") == jnp.float32
    assert resolve_compute_dtype("bfloat16") == jnp.bfloat16
    assert resolve_compute_dtype("bf16") == jnp.bfloat16
    with pytest.raises(ValueError):
        resolve_compute_dtype("bf64")


def test_config_roundtrips_through_asdict() -> None:
    cfg = ModelConfig(compute_dtype="bfloat16")
    again = ModelConfig(**asdict(cfg))
    assert again.compute_dtype == "bfloat16"
    # Old pickles without the field still load with the fp32 default.
    d = asdict(ModelConfig())
    d.pop("compute_dtype")
    assert ModelConfig(**d).compute_dtype == "float32"


def _cpu(tree):
    dev = jax.devices("cpu")[0]
    return jax.tree_util.tree_map(lambda x: jax.device_put(x, dev), tree)


def _policy_inputs(b: int):
    return dict(
        planes=jnp.zeros((b, 53, 34)),
        delta_u_ron_3opp=jnp.zeros((b, 3, 34)),
        call_threat_plane=jnp.zeros((b, 34)),
        scalars=jnp.zeros((b, 56)),
        river_tokens=jnp.zeros((b, 4, 24, 23)),
        river_tile_ids=jnp.zeros((b, 4, 24), jnp.int32),
        river_valid_mask=jnp.zeros((b, 4, 24), jnp.bool_),
        last_draw_type=jnp.zeros((b,), jnp.int32),
        is_last_draw_red=jnp.zeros((b,), jnp.bool_),
        target_type=jnp.zeros((b,), jnp.int32),
        target_is_red=jnp.zeros((b,), jnp.bool_),
        w_ego=jnp.ones((b, 4)),
        delta_u_agari_3=jnp.zeros((b, 3)),
        delta_u_ryuukyoku=jnp.zeros((b,)),
        delta_u_ron_87=jnp.zeros((b, 87)),
        legal_action_mask=jnp.ones((b, 87), jnp.bool_),
    )


def test_bf16_policy_params_fp32_logits_fp32() -> None:
    cfg = ModelConfig(
        num_blocks=1, channels=32, river_dim=8, attn_heads=2, global_hidden_dim=32, compute_dtype="bfloat16"
    )
    net = SovereignPolicyNet(config=cfg)
    params = net.init(jax.random.PRNGKey(0), **_policy_inputs(2), return_aux=True)
    assert_fp32_params(params)
    params, inputs = _cpu(params), _cpu(_policy_inputs(2))
    logits, aux = jax.jit(net.apply, static_argnames=("return_aux",))(
        params, **inputs, return_aux=True
    )
    assert logits.dtype == jnp.float32
    assert aux["v_me"].dtype == jnp.float32
    assert aux["rank_probs_ego"].dtype == jnp.float32
    assert bool(jnp.isfinite(logits).all())


def test_bf16_belief_heads_fp32() -> None:
    cfg = BeliefConfig(
        num_blocks=1, channels=32, river_dim=8, attn_heads=2, global_hidden_dim=32, compute_dtype="bfloat16"
    )
    net = BeliefNet(config=cfg)
    inputs = dict(
        planes=jnp.zeros((2, 53, 34)),
        scalars=jnp.zeros((2, 56)),
        river_tokens=jnp.zeros((2, 4, 24, 23)),
        river_tile_ids=jnp.zeros((2, 4, 24), jnp.int32),
        river_valid_mask=jnp.zeros((2, 4, 24), jnp.bool_),
        w_opp_5d=jnp.zeros((2, 3, 5)),
        temperature_cal=jnp.float32(1.0),
    )
    params = net.init(jax.random.PRNGKey(1), **inputs)
    assert_fp32_params(params)
    out = jax.jit(net.apply)(_cpu(params), **_cpu(inputs))
    assert out["p_deal"].dtype == jnp.float32
    assert out["deal_logits"].dtype == jnp.float32
    assert out["p_score_bin"].dtype == jnp.float32
    assert bool(jnp.isfinite(out["p_deal"]).all())


def test_bf16_oracle_probs_fp32() -> None:
    cfg = OracleConfig(
        num_blocks=1,
        channels=32,
        attn_heads=2,
        global_hidden_dim=32,
        tabular_hidden_dim=64,
        head_hidden_dim=32,
        compute_dtype="bfloat16",
    )
    net = OracleCriticNet(config=cfg, tau_prior=cfg.tau_prior, river_dim=8)
    inputs = dict(
        planes=jnp.zeros((2, 53, 34)),
        oracle_planes=jnp.zeros((2, 26, 34)),
        scalars=jnp.zeros((2, 56)),
        w_table_ego=jnp.full((2, 4, 4), 0.25),
        grp_logits_abs=jnp.zeros((2, 4, 4)),
        current_player=jnp.zeros((2,), jnp.int32),
        river_spatial_feat=jnp.zeros((2, 34, 4 * 8)),
    )
    params = net.init(jax.random.PRNGKey(2), **inputs)
    assert_fp32_params(params)
    out = jax.jit(net.apply)(_cpu(params), **_cpu(inputs))
    assert out["probs_4x4"].dtype == jnp.float32
    assert bool(jnp.isfinite(out["probs_4x4"]).all())
