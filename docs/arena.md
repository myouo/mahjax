# Arena

`mahjax.arena` is the standalone match runner. It assigns actors to seats,
drives one or many full games, and returns the outcome. It owns no presentation
(frames, mjai, views) and no RL trajectory or metric code, so the UI, the
evaluators and future trainers can share one implementation.

An actor is `act(state, key) -> int32`, the same shape as
`mahjax.rule_based_player` and the actors registered with the web UI.

## Single match

```py
import jax
import mahjax
from mahjax.arena import Arena

env = mahjax.make("no_red_4p", round_mode="east")
arena = Arena(env)

result = arena.play_match(jax.jit(mahjax.rule_based_player), seed=0)
result.scores  # final scores, in hundreds of points
result.places()  # 1-based final ranks
result.steps
```

One actor per seat is also accepted:

```py
result = arena.play_match([candidate, baseline, baseline, baseline], seed=0)
```

`Arena.from_env_id(...)` builds the env for you:

```py
arena = Arena.from_env_id("red_4p", round_mode="half", round_end="auto")
```

## Batched matches

```py
from mahjax.arena import make_seat_actor

actors = [candidate, baseline, baseline, baseline]
roots = jax.random.split(jax.random.PRNGKey(0), 8)
run = jax.jit(lambda keys: arena.play_batch(make_seat_actor(actors), keys))
result = run(roots)

result.scores  # (8, 4)
result.ranks()  # (8, 4), 0 = first place
result.terminated  # (8,)
result.timed_out  # (8,)
```

`roots` accepts legacy `(B, 2)` keys or typed `jax.random.key` keys (`()`, `(B,)`).

`play_batch` is a single `lax.while_loop`. It exits as soon as every lane is
finished, freezes finished lanes at their terminal state, and never resets
them. For continuous self-play, reset the finished lanes outside the arena.
Finished lanes are still vmapped through the actor and env each step before
being frozen, so actors must accept terminal states.

`make_seat_actor(actors)` dispatches on `state.current_player` with
`jax.lax.switch`. The list must have one actor per seat (`lax.switch` clamps an
out-of-range id, so a short list raises instead of silently reusing the last
actor). Under `vmap` XLA may evaluate every branch, so callers that share an
expensive encoder should pass a hand-written per-sample actor instead.

## Key schedule and determinism

For a single match the keys are the same as the UI and mjai replay:

- `init` uses `fold_in(root, 0)`
- step `i` uses `fold_in(root, i + 1)`
- by default the actor receives the same key as the step

Pass `key=` or `seed=` to choose the root. The result is a function of the seed
and the actors, so the same run reproduces exactly.

`step_key_fn` overrides only the environment/wall key. Actors always receive
the per-step key `fold_in(root, i + 1)`, so a kyoku-aligned wall schedule does
not freeze a stochastic policy's randomness for the whole round.

### Fixed wall / seat rotation

For a fixed-wall Duplicate evaluation, use the kyoku-aligned schedules. The
wall key depends on `(root, round, honba)`, not on the global step count, so
turn-count drift never changes a deal: rotations that share a root start from
the same deal, and lanes at the same kyoku deal the same next wall:

```py
import jax
import jax.numpy as jnp
from mahjax.arena import batched_kyoku_aligned_step_key

# Four walls, four rotations each; the agent sits at seat k in lane k.
wall_roots = jax.random.split(jax.random.PRNGKey(0), 4)  # (W, 2)
roots = jnp.repeat(wall_roots, 4, axis=0)                # (W * 4, 2)
agent_seats = jnp.tile(jnp.arange(4, dtype=jnp.int32), 4)

run = jax.jit(
    lambda keys: arena.play_batch(
        candidate,
        keys,
        opponent_actor=baseline,
        agent_seats=agent_seats,
        step_key_fn=batched_kyoku_aligned_step_key,
    )
)
result = run(roots)
```

The wall a lane is already drawing from was dealt when the kyoku started, from
the previous kyoku's key. Rotations whose honba histories diverge can therefore
be at the same `(round, honba)` with different decks; the schedule removes
turn-count drift, not the effect of different game paths.

`agent_seats` is per lane; the lane's agent seat is played by `actor`, every
other seat by `opponent_actor`. Concrete out-of-range values raise `ValueError`
instead of silently playing the opponent in every seat. For the single driver,
use `step_key_fn=kyoku_aligned_step_key` together with `rotate_actors` /
`seat_rotations`. Both helpers add the same `+1` offset so kyoku 0 does not
collide with `init`'s `fold_in(root, 0)`.

If the candidate and baseline share an encoder, pass a `joint_actor` instead of
`actor` + `opponent_actor`; it is evaluated once per lane and must return both
actions:

```py
def joint(state, key):
    h = encode(state)  # one shared encoder pass
    k_cand, k_base = jax.random.split(key)
    return candidate_head(h, k_cand), baseline_head(h, k_base)

run = jax.jit(lambda keys: arena.play_batch(
    roots=keys,
    joint_actor=joint,
    agent_seats=agent_seats,
    step_key_fn=batched_kyoku_aligned_step_key,
))
```

## Round ends

- `round_end="auto"` advances to the next round inside `env.step`; the game
  terminates on its own.
- `round_end="confirm"` stops at the round end and offers only `Action.DUMMY`.
  `auto_dummy=True` (the default) plays those DUMMY steps, which is what
  settles the round and reaches the next round or the game end.

`auto_dummy` fires only when DUMMY is the *sole* legal action, matching
`round_is_over`. A pending double-ron offers RON/PASS rather than DUMMY, so it
is never settled automatically.

`auto_forced=True` additionally auto-plays a step whose only legal action is
not DUMMY (for example a riichi player's forced tsumogiri), without calling the
actor. It is off by default so evaluators still call the policy on every
decision.

Illegal actions are not masked. The action is recorded in
`result.illegal_action` (`BatchResult.illegal_action` per lane) and the env
ends the game with its illegal-action penalty. `play_match` raises on an
out-of-range action; `play_batch` replaces it with an illegal action, flags the
lane, and lets the env terminate it. An already-finished lane never gains an
illegal flag from the extra steps taken while the rest of the batch runs.

## Seat rotation

```py
from mahjax.arena import rotate_actors, seat_rotations

# Put the candidate in seat k, baselines in the others:
actors = rotate_actors([candidate, baseline, baseline, baseline], k)

# All four seatings:
for seating in seat_rotations([candidate, baseline, baseline, baseline]):
    ...
```

## Rank helpers

`ranks_from_scores(scores, init_wind)` works on `(num_players,)` and
`(batch, num_players)`. Higher score wins; ties go to the smaller
`init_wind`, the same rule as the Duplicate evaluator.

## Training loop primitives

The arena is the match/eval layer, not a trainer. A new training framework can
build its rollout from the env with the same contracts the arena uses:

```py
B = 64
env = mahjax.make("red_4p", round_mode="half")
roots = jax.random.split(jax.random.PRNGKey(0), B)
init_keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(roots)
states = jax.vmap(env.init)(init_keys)

# Inside a lax.scan body (`i` is the scan index); keys are per-lane and
# env.step needs one on every step.
step_keys = jax.vmap(lambda k: jax.random.fold_in(k, i + 1))(roots)
states = jax.vmap(env.step)(states, actions, step_keys)
rewards = states.rewards  # (B, num_players), hundreds of points
done = states.terminated  # truncated stays False; apply your own step cap
obs = jax.vmap(env.observe)(states)  # dict of arrays, shape (B, ...)
```

- `actions` must be legal. An illegal action is recorded by the env and ends
  that lane's game with its illegal-action penalty; mask before stepping.
- There is no auto-reset in the env or the arena: reset finished lanes with
  fresh `env.init` keys, exactly as above.
- `env.observe_privileged(states)` returns every other player's concealed hand
  for a centralised critic. Never feed it to the policy.
- For a fixed-wall evaluation use `play_batch` with
  `batched_kyoku_aligned_step_key`; for a training rollout a plain
  `fold_in(root, i + 1)` schedule is the simplest reproducible choice.
- `play_batch`'s `steps` counts external actions. With `auto_skip_forced=True`
  the env also plays forced decisions internally, so
  `final_states.step_count >= steps`. Keys stay indexed by the external step
  (`fold_in(root, i + 1)`), not by `step_count`; to reproduce a per-action key
  schedule, leave auto-skip off and step every action yourself.

## What stays outside

The arena does not produce frames, mjai events, views, metric dictionaries or
trajectory tensors. Existing callers still own those layers:

| Current site | Arena primitive |
| --- | --- |
| `mahjax/ui/match.py` (`_step`, `_settle_round`) | `Arena.step`, `round_is_over`, `auto_dummy` |
| `mahjax/ui/record.py` (`Replay._replay`) | `Arena.init/step` |
| `mahjax/ui/mjai.py` (`decode_steps`) | `Arena.init/step`, `round_is_over` |
| `mahjong_rl/eval/duplicate_eval.py` (`_play_duplicate_chunk_core`) | `Arena.play_batch`, `agent_seats`, `joint_actor`, `batched_kyoku_aligned_step_key`, `make_seat_actor`, `rotate_actors` |
| `mahjong_rl/trainers/train_rl.py`, `mahjong_rl/data/mjai_dataset.py` | build the rollout from `env.init` / `env.step` as in the training-loop section; the arena stays a match runner |

`play_batch` accepts either separate `actor`/`opponent_actor` callables or one
`joint_actor` that returns both actions, so the shared-encoder path in
`duplicate_eval` has an arena equivalent.
