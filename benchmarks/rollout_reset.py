"""Time the trainer auto-reset: per-lane cond vs the batch-level reset.

The old trainer pattern was a per-lane ``lax.cond(done, env.init, raw)`` inside
``jax.vmap``. Under vmap that evaluates both branches and copies every cond
operand (including the 22 MiB ``Yaku.CACHE``) once per lane. The batch reset
does one scalar-gated deal (or an unconditional select) for the whole batch.

    python -I benchmarks/rollout_reset.py --batch 128 --steps 64 --repeat 3

Run it on a GPU; the per-lane variant is intentionally slow and can allocate
several GiB at large batches.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=REPO, help="source tree to import mahjax from")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    sys.path.insert(0, os.path.abspath(args.src))

    import jax
    import jax.numpy as jnp

    import mahjax
    from mahjong_rl.trainers.train_rl import _batch_auto_reset

    batch, steps = args.batch, args.steps
    env = mahjax.make("red_4p", round_mode="half", round_end="auto", observe_type="dict")
    init_keys = jax.random.split(jax.random.PRNGKey(0), batch)
    states = jax.jit(jax.vmap(env.init))(init_keys)
    rng0 = jax.random.PRNGKey(1)

    def make_run(variant):
        def body(carry, _):
            st, rng = carry
            rng, ka, ks, kr = jax.random.split(rng, 4)
            actions = jax.vmap(
                lambda k, lm: jax.random.categorical(k, jnp.where(lm, 0.0, -1e9))
            )(jax.random.split(ka, batch), st.legal_action_mask).astype(jnp.int32)
            step_keys = jax.random.split(ks, batch)
            reset_keys = jax.random.split(kr, batch)
            raw = jax.vmap(env.step)(st, actions, step_keys)
            done = raw.terminated | raw.truncated
            if variant == "per_lane_cond":
                next_st = jax.vmap(lambda d, k, r: jax.lax.cond(d, lambda: env.init(k), lambda: r))(
                    done, reset_keys, raw
                )
            else:
                next_st = _batch_auto_reset(env, raw, done, reset_keys, mode=variant)
            return (next_st, rng), jnp.sum(raw.rewards)

        def one(st, rng):
            (st, rng), out = jax.lax.scan(body, (st, rng), None, length=steps)
            return st, jnp.sum(out)

        return jax.jit(one)

    def bench(fn):
        jax.block_until_ready(fn(states, rng0))
        best = float("inf")
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(states, rng0))
            best = min(best, time.perf_counter() - t0)
        return 1000.0 * best / steps

    print(f"{batch} envs x {steps} steps, jax {jax.__version__}, {jax.devices()[0].device_kind}")
    for variant in ("per_lane_cond", "gated", "select"):
        print(f"{variant:16s}: {bench(make_run(variant)):8.3f} ms/step", flush=True)


if __name__ == "__main__":
    main()
