"""The trainer auto-reset must be a batch-level select, not a per-lane cond.

A per-lane ``lax.cond(done, env.init, raw)`` under ``vmap`` evaluates both
branches and copies each cond operand (including the 22 MiB Yaku.CACHE) once per
lane. The batch-level helper resets with one scalar-gated deal (or an
unconditional select) and must be bit-identical to the old per-lane cond.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import mahjax
from mahjax.common.shanten import Shanten
from mahjax.common.yaku import Yaku
from mahjong_rl.trainers.train_rl import _batch_auto_reset, _select_lanes

TABLES = {
    "yaku": Yaku.CACHE.shape,
    "shanten": Shanten.CACHE.shape,
    "flat shanten": Shanten.CACHE_FLAT.shape,
}


def _make_case(batch: int = 8):
    env = mahjax.make("red_4p", round_mode="half", round_end="auto", observe_type="dict")
    keys = jax.random.split(jax.random.PRNGKey(0), batch)
    states = jax.jit(jax.vmap(env.init))(keys)
    actions = jnp.argmax(jnp.where(states.legal_action_mask, 0, -1), axis=-1).astype(jnp.int32)
    raw = jax.jit(jax.vmap(env.step))(states, actions, jax.random.split(jax.random.PRNGKey(1), batch))
    return env, raw, jax.random.split(jax.random.PRNGKey(2), batch)


def _reference(env, states, done, keys):
    """The old per-lane cond, kept only as the equivalence oracle."""

    def one(st, d, k):
        return jax.lax.cond(d, lambda: env.init(k), lambda: st)

    return jax.vmap(one)(states, done, keys)


def _assert_same_tree(a, b):
    for i, (x, y) in enumerate(zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))):
        assert jnp.array_equal(x, y), f"reset leaf {i} differs"


def _cond_operand_shapes(jaxpr):
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "cond":
            yield eqn.invars[0].aval.shape, [v.aval.shape for v in eqn.invars[1:]]
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else (param,):
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    yield from _cond_operand_shapes(sub)


@pytest.mark.parametrize("mode", ["gated", "select"])
def test_batch_reset_matches_per_lane_cond(mode: str) -> None:
    batch = 8
    env, raw, keys = _make_case(batch)
    done = jnp.array([True, False, True, False, False, False, True, False])

    got = jax.jit(lambda s, d, k: _batch_auto_reset(env, s, d, k, mode=mode))(raw, done, keys)
    ref = jax.jit(lambda s, d, k: _reference(env, s, d, k))(raw, done, keys)
    _assert_same_tree(got, ref)

    # Non-done lanes must be bit-identical to the raw step.
    kept = jax.tree_util.tree_map(
        lambda g, r: _select_lanes(~done, g, r), got, raw
    )
    _assert_same_tree(kept, raw)

    # Done lanes must be a fresh deal from their own key.
    fresh = jax.jit(jax.vmap(env.init))(keys)
    done_lanes = jax.tree_util.tree_map(lambda g, f: _select_lanes(done, g, f), got, fresh)
    _assert_same_tree(done_lanes, fresh)


def test_all_alive_is_identity() -> None:
    batch = 4
    env, raw, keys = _make_case(batch)
    done = jnp.zeros((batch,), dtype=jnp.bool_)
    for mode in ("gated", "select"):
        got = jax.jit(lambda s, d, k: _batch_auto_reset(env, s, d, k, mode=mode))(raw, done, keys)
        _assert_same_tree(got, raw)


def test_no_cond_copies_a_lookup_table_per_lane() -> None:
    batch = 8
    env, raw, keys = _make_case(batch)
    done = jnp.array([True, False, True, False, False, False, True, False])
    jaxpr = jax.make_jaxpr(
        lambda s, d, k: _batch_auto_reset(env, s, d, k, mode="gated")
    )(raw, done, keys).jaxpr

    per_lane = []
    for pred_shape, operand_shapes in _cond_operand_shapes(jaxpr):
        assert pred_shape == (), f"reset cond predicate should be scalar, got {pred_shape}"
        for shape in operand_shapes:
            if len(shape) >= 2 and shape[1:] in TABLES.values():
                per_lane.append(shape)
    assert not per_lane, f"a reset cond operand has a per-lane lookup table: {per_lane}"
