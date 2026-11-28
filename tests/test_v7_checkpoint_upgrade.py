"""Stage 0.5 tests: public rank head and BC checkpoint upgrade."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mahjong_rl.config import ModelConfig
from mahjong_rl.models.equivariant import SovereignPolicyNet
from mahjong_rl.trainers.checkpoint import has_rank_head, upgrade_policy_params


def _init_kwargs(batch: int = 2):
    return dict(
        planes=jnp.zeros((batch, 53, 34)),
        delta_u_ron_3opp=jnp.zeros((batch, 3, 34)),
        call_threat_plane=jnp.zeros((batch, 34)),
        scalars=jnp.zeros((batch, 56)),
        river_tokens=jnp.zeros((batch, 4, 24, 23)),
        river_tile_ids=jnp.zeros((batch, 4, 24), dtype=jnp.int32),
        river_valid_mask=jnp.zeros((batch, 4, 24), dtype=jnp.bool_),
        last_draw_type=jnp.zeros((batch,), dtype=jnp.int32),
        is_last_draw_red=jnp.zeros((batch,)),
        target_type=jnp.zeros((batch,), dtype=jnp.int32),
        target_is_red=jnp.zeros((batch,)),
        w_ego=jnp.zeros((batch, 4)),
        delta_u_agari_3=jnp.zeros((batch, 3)),
        delta_u_ryuukyoku=jnp.zeros((batch,)),
        delta_u_ron_87=jnp.zeros((batch, 87)),
        legal_action_mask=jnp.ones((batch, 87), dtype=jnp.bool_),
    )


def _tiny_model() -> SovereignPolicyNet:
    return SovereignPolicyNet(
        config=ModelConfig(
            num_blocks=1,
            channels=16,
            river_dim=8,
            attn_heads=2,
            global_hidden_dim=16,
            value_hidden_dim=16,
        )
    )


def test_rank_head_forward_and_optional_aux():
    model = _tiny_model()
    params = model.init(jax.random.PRNGKey(0), **_init_kwargs(), return_aux=True)
    logits, aux = model.apply(params, **_init_kwargs(), return_aux=True)
    assert logits.shape == (2, 87)
    probs = aux["rank_probs_ego"]
    assert probs.shape == (2, 4, 4)
    np.testing.assert_allclose(np.asarray(probs.sum(axis=-1)), np.ones((2, 4)), atol=1e-5)
    np.testing.assert_allclose(np.asarray(probs.sum(axis=-2)), np.ones((2, 4)), atol=1e-5)
    assert aux["v_me"].shape == (2,)
    # v_me must be exactly the expected utility of the public rank distribution:
    # v_me = sum_r P(ego gets rank r) * w_ego[r].
    w_ego = _init_kwargs()["w_ego"]
    np.testing.assert_allclose(
        np.asarray(aux["v_me"]),
        np.asarray(jnp.sum(probs[:, 0, :] * w_ego, axis=-1)),
        atol=1e-6,
    )
    # Applying without the aux head must work with the same (extra) params.
    logits_only = model.apply(params, **_init_kwargs(), return_aux=False)
    assert logits_only.shape == (2, 87)


def test_upgrade_adds_rank_head_and_copies_matching_leaves():
    model = _tiny_model()
    old = model.init(jax.random.PRNGKey(1), **_init_kwargs(), return_aux=False)
    template = model.init(jax.random.PRNGKey(2), **_init_kwargs(), return_aux=True)
    assert not has_rank_head(old)
    assert has_rank_head(template)
    upgraded = upgrade_policy_params(old, template)
    assert has_rank_head(upgraded)
    # A matching backbone leaf is copied bit-for-bit from the old checkpoint.
    np.testing.assert_array_equal(
        np.asarray(upgraded["params"]["EquivariantMahjongBackbone_0"]["SuitBlockedResBlock_0"]["suit_conv1"]["kernel"]),
        np.asarray(old["params"]["EquivariantMahjongBackbone_0"]["SuitBlockedResBlock_0"]["suit_conv1"]["kernel"]),
    )
    # The new head is taken from the template.
    np.testing.assert_array_equal(
        np.asarray(upgraded["params"]["rank_head"]["kernel"]),
        np.asarray(template["params"]["rank_head"]["kernel"]),
    )
