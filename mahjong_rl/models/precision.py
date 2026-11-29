"""Compute-dtype helpers for the V6 backbones.

Parameters and optimizer state always stay float32. ``compute_dtype`` only
changes the dtype Flax casts the *compute copies* of the inputs/params to for a
Dense/Conv/Attention GEMM. On TPU v5e/v6e the MXU is bf16-native, so
``"bfloat16"`` is the fast path and needs no loss scaling (bf16 has the same
exponent range as fp32). On GPU the default stays fp32; fp16 would need loss
scaling and is not wired here.

Keep every numerically sensitive op in fp32: LayerNorm statistics, softmax,
log-softmax, KL/BC-KL, Sinkhorn, and the output heads. This module only resolves
the flag; the model files decide which layers get it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

_DTYPES = {
    "float32": jnp.float32,
    "fp32": jnp.float32,
    "bfloat16": jnp.bfloat16,
    "bf16": jnp.bfloat16,
    "float16": jnp.float16,
    "fp16": jnp.float16,
}


def resolve_compute_dtype(name: str):
    """Map a config string to a JAX dtype, rejecting typos loudly."""
    key = str(name).lower()
    try:
        return _DTYPES[key]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported compute_dtype {name!r}; choose from {sorted(_DTYPES)}"
        ) from exc


def compute_layer_kwargs(name: str) -> dict:
    """Kwargs for a Flax Dense/Conv: compute in ``name``, keep params fp32."""
    return {"dtype": resolve_compute_dtype(name), "param_dtype": jnp.float32}


def assert_fp32_params(params, *, label: str = "params") -> None:
    """Fail loudly if a checkpoint/model accidentally stores non-fp32 weights."""
    for i, leaf in enumerate(jax.tree_util.tree_leaves(params)):
        dtype = getattr(leaf, "dtype", None)
        if dtype is not None and jnp.issubdtype(dtype, jnp.floating) and dtype != jnp.float32:
            raise TypeError(f"{label} leaf {i} has dtype {dtype}, expected float32")
