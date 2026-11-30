# Copyright 2025 The Mahjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A standalone match runner for MahJax environments.

An :class:`Arena` owns one environment and its traced ``step`` and plays full
matches between per-seat actors::

    actors = [candidate, baseline, baseline, baseline]
    result = Arena(env).play_match(actors, seed=0)
    result.scores, result.ranks()

It deliberately contains no presentation (frames, mjai, views) and no RL
trajectory/metric logic.  The batched driver is a single ``lax.while_loop``
with an early exit and frozen finished lanes, mirroring
``mahjong_rl.eval.duplicate_eval._play_duplicate_chunk_core``.

Key schedule: ``init`` uses ``fold_in(root, 0)`` and step ``i`` uses
``fold_in(root, i + 1)``, the same contract as the UI and the mjai replay
(``mahjax/ui/match.py``, ``mahjax/ui/mjai.py``).  Actors always use the
per-step key; ``step_key_fn`` only overrides the environment/wall key.
:func:`kyoku_aligned_step_key` keys the wall by ``(round, honba)`` so
turn-count drift cannot change a deal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
from jax import lax

from mahjax._src.types import Array, PRNGKey
from mahjax.common.action import Action
from mahjax.core import Env, EnvId, make

#: ``(state, key) -> int32 action``.  One actor plays one seat.
Actor = Callable[[Any, PRNGKey], Any]
#: ``(state, key) -> (candidate_action, opponent_action)``; shares one encoder.
#: Split ``key`` inside if the two policies need independent randomness.
JointActor = Callable[[Any, PRNGKey], Tuple[Any, Any]]
#: ``(state, root_key, step_index) -> PRNGKey`` for the single driver.
StepKeyFn = Callable[[Any, PRNGKey, int], PRNGKey]
#: ``(states, roots, step_index) -> keys`` for the batched driver.
BatchStepKeyFn = Callable[[Any, Array, Array], Array]
#: ``(state, action, key) -> state``; usually ``jax.jit(env.step)``.
StepFn = Callable[[Any, Any, PRNGKey], Any]

DEFAULT_MAX_STEPS = 2400
_PRNG_KEY_DTYPE = getattr(jax.dtypes, "prng_key", None)


@dataclass(frozen=True)
class MatchResult:
    """Outcome of one match played by :meth:`Arena.play_match`.

    ``steps`` is the number of external actions applied, not
    ``state.step_count``: ``auto_skip_forced`` increments the latter once per
    internally skipped forced action (``mahjax/common/env.py``).
    """

    final_state: Any
    actions: Tuple[int, ...]
    steps: int
    terminated: bool
    truncated: bool
    illegal_action: bool
    seed: Optional[int] = None

    @property
    def timed_out(self) -> bool:
        return not (self.terminated or self.truncated)

    @property
    def scores(self) -> Array:
        """Final scores in env units (hundreds of points)."""
        return self.final_state.round_state.score

    def ranks(self) -> Array:
        """0-based final rank per seat (0 = first place)."""
        return ranks_from_scores(
            self.final_state.round_state.score,
            self.final_state.round_state.init_wind,
        )

    def places(self) -> Array:
        """1-based final rank per seat."""
        return self.ranks() + jnp.int32(1)

    def rank_points(self, rank_points: Sequence[float]) -> Array:
        """Per-seat placement points selected by :meth:`ranks`."""
        return jnp.asarray(rank_points, dtype=jnp.float32)[self.ranks()]


class BatchResult(NamedTuple):
    """Outcome of :meth:`Arena.play_batch`.

    A ``NamedTuple`` is a JAX pytree, so a jitted ``play_batch`` can return it.
    Finished lanes are frozen at their terminal state.
    """

    final_states: Any
    steps: Array  # (B,) external steps applied per lane
    terminated: Array  # (B,)
    truncated: Array  # (B,)
    illegal_action: Array  # (B,)
    timed_out: Array  # (B,)

    @property
    def scores(self) -> Array:
        """Final scores, shape ``(B, num_players)``, in env units."""
        return self.final_states.round_state.score

    def ranks(self) -> Array:
        """0-based final ranks, shape ``(B, num_players)``."""
        return ranks_from_scores(
            self.final_states.round_state.score,
            self.final_states.round_state.init_wind,
        )

    def places(self) -> Array:
        """1-based final ranks, shape ``(B, num_players)``."""
        return self.ranks() + jnp.int32(1)

    def rank_points(self, rank_points: Sequence[float]) -> Array:
        """Placement points per seat, shape ``(B, num_players)``."""
        return jnp.asarray(rank_points, dtype=jnp.float32)[self.ranks()]


def ranks_from_scores(scores: Any, init_wind: Any) -> Array:
    """0-based rank per seat: higher score first, ties by smaller ``init_wind``.

    Supports ``(num_players,)`` and ``(batch, num_players)`` inputs.  The
    tie-break matches the Duplicate evaluator (``duplicate_eval.py``).
    """
    scores = jnp.asarray(scores)
    init_wind = jnp.asarray(init_wind)
    score_i = scores[..., :, None]
    score_j = scores[..., None, :]
    wind_i = init_wind[..., :, None]
    wind_j = init_wind[..., None, :]
    ahead = (score_j > score_i) | ((score_j == score_i) & (wind_j < wind_i))
    return jnp.sum(ahead.astype(jnp.int32), axis=-1)


def round_is_over(state: Any) -> bool:
    """Whether a round is settled and only DUMMY sharing remains.

    Mirrors ``mahjax.ui.rules.Rules.is_round_over`` without importing the UI.
    ``terminated_round`` is set early during a double-ron window, and some
    abortive draws never set it, so the legal mask is the reliable signal.
    """
    if bool(state.terminated):
        return True
    mask = jnp.asarray(state.legal_action_mask, dtype=jnp.bool_)
    return bool(mask[Action.DUMMY]) and int(mask.sum()) == 1


def kyoku_aligned_step_key(state: Any, key: PRNGKey, step_index: Any = 0) -> PRNGKey:
    """Env key shared by every seat rotation of the same kyoku.

    Mirrors the Duplicate evaluator: the key depends only on
    ``(root, round, honba)``, not on the global step count, so turn-count drift
    cannot change a deal.  Lanes at the same kyoku use the same env key, which
    makes their *next* deal identical.  The deal they are currently drawing
    from was made from the previous kyoku's key, so rotations whose honba
    histories diverged can still hold different decks at the same kyoku.  This
    is the schedule to use with :func:`rotate_actors` / ``agent_seats``.

    ``step_index`` is accepted for the ``step_key_fn`` contract but ignored.
    The ``+1`` keeps kyoku 0 from colliding with init's ``fold_in(root, 0)``.
    Actor keys stay per-step (see :meth:`Arena.play_match`), so stochastic
    policies are not frozen to one key for the whole kyoku.
    """
    round_state = state.round_state
    kyoku = round_state.round.astype(jnp.int32) * jnp.int32(64) + jnp.minimum(
        round_state.honba.astype(jnp.int32), jnp.int32(63)
    )
    return jax.random.fold_in(key, kyoku + jnp.int32(1))


def batched_kyoku_aligned_step_key(states: Any, roots: Array, step_index: Any = 0) -> Array:
    """Batched :func:`kyoku_aligned_step_key` for ``play_batch(step_key_fn=...)``."""

    def one(state: Any, key: PRNGKey) -> PRNGKey:
        return kyoku_aligned_step_key(state, key, step_index)

    return jax.vmap(one)(states, roots)


def rotate_actors(actors: Sequence[Actor], offset: int) -> Tuple[Actor, ...]:
    """Rotate seat assignments; ``offset=k`` puts ``actors[0]`` in seat ``k``."""
    actors = tuple(actors)
    n = len(actors)
    if n == 0:
        return ()
    offset = int(offset) % n
    return tuple(actors[(seat - offset) % n] for seat in range(n))


def seat_rotations(actors: Sequence[Actor]) -> Tuple[Tuple[Actor, ...], ...]:
    """All seat rotations of ``actors`` (one per seat)."""
    actors = tuple(actors)
    return tuple(rotate_actors(actors, offset) for offset in range(len(actors)))


def make_seat_actor(actors: Sequence[Actor]) -> Actor:
    """Turn per-seat actors into one per-sample actor selecting by current seat.

    The returned actor is safe under ``jax.vmap``; ``play_batch`` vmaps it.
    Under ``vmap`` XLA may evaluate every branch for the batch, so callers that
    share an expensive encoder should pass a hand-written joint actor instead.

    The list must have one actor per seat. ``lax.switch`` clamps an out-of-range
    index, so a short list would otherwise play every higher seat with the last
    actor; the returned actor raises at trace time instead.
    """
    actors = tuple(actors)
    if not actors:
        raise ValueError("make_seat_actor requires at least one actor")
    n_actors = len(actors)
    branches = tuple(
        (lambda state, key, actor=actor: jnp.asarray(actor(state, key), dtype=jnp.int32).reshape(()))
        for actor in actors
    )

    def act(state: Any, key: PRNGKey) -> Array:
        # MahJax states carry ``constants``; a duck-typed test state may not, and
        # then there is nothing to check against.
        n_players = getattr(getattr(state, "constants", None), "NUM_PLAYERS", None)
        if n_players is not None and n_actors != int(n_players):
            raise ValueError(f"make_seat_actor got {n_actors} actors for a {n_players}-player table")
        seat = jnp.asarray(state.current_player, dtype=jnp.int32)
        return lax.switch(seat, branches, state, key)

    return act


def _freeze_lane(old: Any, new: Any, done: Array) -> Any:
    """Keep ``old`` on finished lanes, take ``new`` elsewhere."""
    if getattr(old, "ndim", 0) == 0 or old.shape[0] != done.shape[0]:
        return new
    mask = done.reshape((done.shape[0],) + (1,) * (old.ndim - 1))
    return jnp.where(mask, old, new)


def _batch_roots(roots: Any) -> Tuple[Array, int]:
    """Normalize legacy ``(B, 2)`` keys or typed ``(B,)`` keys to one batch."""
    roots = jnp.asarray(roots)
    if _PRNG_KEY_DTYPE is not None and jax.dtypes.issubdtype(roots.dtype, _PRNG_KEY_DTYPE):
        if roots.ndim == 0:
            roots = roots[None]
        elif roots.ndim != 1:
            raise ValueError(f"expected typed PRNG keys with shape (B,), got {roots.shape}")
        return roots, int(roots.shape[0])
    if roots.ndim == 1:
        if roots.shape[0] != 2:
            raise ValueError(f"expected a (2,) PRNG key, got shape {roots.shape}")
        roots = roots[None, :]
    elif roots.ndim != 2 or roots.shape[1] != 2:
        raise ValueError(f"expected PRNG keys with shape (B, 2), got {roots.shape}")
    return roots, int(roots.shape[0])


def _validate_batch_args(
    actor: Optional[Actor],
    joint_actor: Optional[JointActor],
    opponent_actor: Optional[Actor],
    agent_seats: Optional[Any],
) -> None:
    if joint_actor is not None:
        if actor is not None or opponent_actor is not None:
            raise ValueError("pass either actor/opponent_actor or joint_actor, not both")
        if agent_seats is None:
            raise ValueError("joint_actor requires agent_seats")
    else:
        if actor is None:
            raise ValueError("actor is required unless joint_actor is given")
        if (opponent_actor is None) != (agent_seats is None):
            raise ValueError("opponent_actor and agent_seats must be provided together")


def _batch_action_fn(
    actor: Optional[Actor],
    joint_actor: Optional[JointActor],
    opponent_actor: Optional[Actor],
    agent_seats: Optional[Array],
) -> Callable[[Any, Array], Array]:
    """Build the per-lane action function for :meth:`Arena.play_batch`."""
    if joint_actor is not None:
        assert agent_seats is not None
        joint_seats = agent_seats
        joint_impl = joint_actor

        def joint_act(state: Any, key: PRNGKey) -> Tuple[Array, Array]:
            cand, opp = joint_impl(state, key)
            return (
                jnp.asarray(cand, dtype=jnp.int32).reshape(()),
                jnp.asarray(opp, dtype=jnp.int32).reshape(()),
            )

        def joint_action_fn(states: Any, keys: Array) -> Array:
            cand, opp = jax.vmap(joint_act)(states, keys)
            return jnp.where(
                states.current_player.astype(jnp.int32) == joint_seats,
                cand,
                opp,
            )

        return joint_action_fn

    assert actor is not None
    actor_impl = actor

    def act(state: Any, key: PRNGKey) -> Array:
        return jnp.asarray(actor_impl(state, key), dtype=jnp.int32).reshape(())

    def action_fn(states: Any, keys: Array) -> Array:
        actions = jax.vmap(act)(states, keys)
        if opponent_actor is not None:
            assert agent_seats is not None
            opp_impl = opponent_actor

            def opp_act(state: Any, key: PRNGKey) -> Array:
                return jnp.asarray(opp_impl(state, key), dtype=jnp.int32).reshape(())

            opp_actions = jax.vmap(opp_act)(states, keys)
            actions = jnp.where(
                states.current_player.astype(jnp.int32) == agent_seats,
                actions,
                opp_actions,
            )
        return actions

    return action_fn


class Arena:
    """Drive full mahjong matches between per-seat actors.

    ``env`` supplies the rules and state layout.  ``step_fn`` defaults to
    ``jax.jit(env.step)`` for the single driver and the raw ``env.step`` under
    the batched while-loop, so the whole batch body is compiled once instead of
    nesting a jit in the loop.  Pass ``shared_step_fn`` from the UI when
    migrating to avoid a second copy.
    """

    def __init__(
        self,
        env: Env,
        *,
        step_fn: Optional[StepFn] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        auto_dummy: bool = True,
        auto_forced: bool = False,
    ) -> None:
        self.env = env
        self.num_players = int(env.num_players)
        self.max_steps = int(max_steps)
        self.auto_dummy = bool(auto_dummy)
        self.auto_forced = bool(auto_forced)
        self._step_fn: StepFn = jax.jit(env.step) if step_fn is None else step_fn
        self._batch_step_fn: StepFn = env.step if step_fn is None else step_fn

    @classmethod
    def from_env_id(
        cls,
        env_id: EnvId,
        *,
        round_mode: str = "half",
        round_end: str = "auto",
        **env_kwargs: Any,
    ) -> "Arena":
        """Build an arena around ``mahjax.make(env_id, ...)``."""
        return cls(make(env_id, round_mode=round_mode, round_end=round_end, **env_kwargs))

    def init(self, key: PRNGKey) -> Any:
        """Deal the initial state (one call per match)."""
        return self.env.init(key)

    def step(self, state: Any, action: Any, key: PRNGKey) -> Any:
        """Apply one scalar action with the cached, traced step."""
        return self._step_fn(state, jnp.asarray(action, dtype=jnp.int32).reshape(()), key)

    def _options(
        self,
        max_steps: Optional[int],
        auto_dummy: Optional[bool],
        auto_forced: Optional[bool],
    ) -> Tuple[int, bool, bool]:
        return (
            self.max_steps if max_steps is None else int(max_steps),
            self.auto_dummy if auto_dummy is None else bool(auto_dummy),
            self.auto_forced if auto_forced is None else bool(auto_forced),
        )

    def play_match(
        self,
        actors: Union[Actor, Sequence[Actor]],
        *,
        seed: int = 0,
        key: Optional[PRNGKey] = None,
        max_steps: Optional[int] = None,
        auto_dummy: Optional[bool] = None,
        auto_forced: Optional[bool] = None,
        step_key_fn: Optional[StepKeyFn] = None,
        on_step: Optional[Callable[[Any, Any, int, int], None]] = None,
    ) -> MatchResult:
        """Play one full match with the Python driver.

        ``actors`` is one actor per seat, or a single actor repeated for every
        seat.  The loop stops at ``terminated | truncated`` or ``max_steps``.
        ``auto_dummy`` plays ``Action.DUMMY`` only when it is the sole legal
        action, which is how ``round_end="confirm"`` settles a finished round;
        a pending double-ron offers RON/PASS, so it is never skipped.
        ``auto_forced`` (off by default) plays the sole legal *non-DUMMY* action
        without calling the actor; DUMMY-only states still go to the actor
        unless ``auto_dummy`` plays them.

        The actor always receives the per-step key ``fold_in(root, i + 1)``,
        even when ``step_key_fn`` is used to give the environment a
        kyoku-aligned wall key (see :func:`kyoku_aligned_step_key`).  This keeps
        stochastic policies from seeing one frozen key for a whole kyoku.

        ``on_step(pre_state, post_state, action, step_index)`` is called after
        every action this driver applies, including auto-DUMMY/forced; steps
        the env skips internally via ``auto_skip_forced`` are not visible.
        """
        max_steps, auto_dummy, auto_forced = self._options(max_steps, auto_dummy, auto_forced)
        if callable(actors):
            seats: Tuple[Actor, ...] = (actors,) * self.num_players
        else:
            seats = tuple(actors)
            if len(seats) != self.num_players:
                raise ValueError(f"expected {self.num_players} actors, got {len(seats)}")

        root = jax.random.PRNGKey(seed) if key is None else key
        state = self.env.init(jax.random.fold_in(root, 0))
        actions = []
        illegal = False

        for step_index in range(max_steps):
            if bool(state.terminated) or bool(state.truncated):
                break
            actor_key = jax.random.fold_in(root, step_index + 1)
            step_key = step_key_fn(state, root, step_index) if step_key_fn is not None else actor_key
            legal = state.legal_action_mask
            n_legal = int(jnp.sum(legal)) if (auto_dummy or auto_forced) else -1
            # DUMMY-only states are the round-settlement phase: ``auto_dummy``
            # owns them. ``auto_forced`` must leave them to the actor too when
            # auto_dummy is off, or the caller could never observe them.
            dummy_only = bool(legal[Action.DUMMY]) and n_legal == 1
            if auto_dummy and dummy_only:
                action = int(Action.DUMMY)
            elif auto_forced and n_legal == 1 and not dummy_only:
                action = int(jnp.argmax(legal))
            else:
                seat = int(state.current_player)
                raw_action = seats[seat](state, actor_key)
                action = int(jnp.asarray(raw_action, dtype=jnp.int32).reshape(()))
                if action < 0 or action >= int(legal.shape[0]):
                    raise ValueError(
                        f"actor returned action {action} outside the action space [0, {int(legal.shape[0])})"
                    )
            if not bool(legal[action]):
                illegal = True

            pre = state
            state = self._step_fn(state, jnp.int32(action), step_key)
            actions.append(action)
            if on_step is not None:
                on_step(pre, state, action, step_index)

        return MatchResult(
            final_state=state,
            actions=tuple(actions),
            steps=len(actions),
            terminated=bool(state.terminated),
            truncated=bool(state.truncated),
            illegal_action=illegal,
            seed=None if key is not None else int(seed),
        )

    def play_batch(
        self,
        actor: Optional[Actor] = None,
        roots: Any = None,
        *,
        joint_actor: Optional[JointActor] = None,
        opponent_actor: Optional[Actor] = None,
        agent_seats: Optional[Any] = None,
        max_steps: Optional[int] = None,
        auto_dummy: Optional[bool] = None,
        auto_forced: Optional[bool] = None,
        step_key_fn: Optional[BatchStepKeyFn] = None,
    ) -> BatchResult:
        """Play one match per lane with a single ``lax.while_loop``.

        Pass either a per-sample ``actor`` or a ``joint_actor``.  Use
        :func:`make_seat_actor` for per-seat policies.  ``roots`` is one legacy
        PRNG key ``(2,)`` or a batch ``(B, 2)``; typed ``jax.random.key`` keys
        (``()`` or ``(B,)``) are accepted too.  Finished lanes freeze; this
        driver does not auto-reset.  Finished lanes are still vmapped through
        the actor and env each step (then frozen), so actors must accept
        terminal states.

        For a fixed-wall 1-vs-3 evaluation, pass ``opponent_actor`` and
        ``agent_seats`` (shape ``(B,)``, values in ``[0, num_players)``; a
        concrete out-of-range value raises): the lane's agent seat is played by
        ``actor`` and every other seat by
        ``opponent_actor``.  Pair this with
        :func:`batched_kyoku_aligned_step_key` and repeat one root per wall:
        those lanes then start from the same deal and share the env key of
        every kyoku, so the next deal is identical for all lanes at the same
        kyoku regardless of their step counts.  The deck a lane is already
        drawing from was dealt when the kyoku started, so rotations that took
        different honba paths can be at the same kyoku with different decks.

        ``joint_actor(state, key) -> (candidate_action, opponent_action)`` is
        the shared-encoder alternative to ``actor`` + ``opponent_actor``: it is
        vmapped once per lane, and ``agent_seats`` selects the action.  It
        replaces both ``actor`` and ``opponent_actor``.  It receives one key;
        split it inside if the two policies need independent randomness.

        The actors always receive per-step keys; ``step_key_fn`` only overrides
        the environment/wall key.  Every actor at a step shares that key, the
        same contract as ``play_match`` and :func:`make_seat_actor`.  This
        matters for kyoku-aligned schedules: sharing one key with a stochastic
        actor would freeze its randomness for the whole round.

        Out-of-range actor outputs are replaced with an illegal action (so the
        env applies its illegal-action penalty) and flagged in
        ``illegal_action``; ``play_match`` raises instead.

        To reuse one compilation, wrap it at the call site::

            fn = jax.jit(lambda keys: arena.play_batch(actor, keys, max_steps=...))
        """
        max_steps, auto_dummy, auto_forced = self._options(max_steps, auto_dummy, auto_forced)
        if roots is None:
            raise ValueError("roots is required")
        roots, batch = _batch_roots(roots)
        _validate_batch_args(actor, joint_actor, opponent_actor, agent_seats)
        if agent_seats is not None:
            agent_seats = jnp.asarray(agent_seats, dtype=jnp.int32)
            if agent_seats.ndim == 0 and batch == 1:
                agent_seats = agent_seats[None]
            if agent_seats.shape != (batch,):
                raise ValueError(f"expected agent_seats shape ({batch},), got {agent_seats.shape}")
            # An out-of-range seat never equals ``current_player``, so every seat
            # would silently play ``opponent_actor`` (a whole lane of eval lost).
            # Tracers cannot be inspected here; the caller's own range is their
            # responsibility under ``jit``.
            if not isinstance(agent_seats, jax.core.Tracer) and agent_seats.size:
                # ``tolist`` stays a host read; ``jnp.min`` would emit a traced op.
                values = agent_seats.tolist()
                lo, hi = min(values), max(values)
                if lo < 0 or hi >= self.num_players:
                    raise ValueError(f"agent_seats must be in [0, {self.num_players}), got values in [{lo}, {hi}]")
        lane_ids = jnp.arange(batch, dtype=jnp.int32)

        init_keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(roots)
        states = jax.vmap(self.env.init)(init_keys)
        lane_steps = jnp.zeros((batch,), dtype=jnp.int32)
        done = states.terminated.astype(jnp.bool_) | states.truncated.astype(jnp.bool_)
        illegal = jnp.zeros((batch,), dtype=jnp.bool_)

        action_fn = _batch_action_fn(actor, joint_actor, opponent_actor, agent_seats)

        def cond(carry: Any) -> Array:
            _states, step_index, _lane_steps, lane_done, _illegal = carry
            return jnp.any(~lane_done) & (step_index < jnp.int32(max_steps))

        def body(carry: Any) -> Any:
            states, step_index, lane_steps, lane_done, illegal = carry
            actor_keys = jax.vmap(lambda k: jax.random.fold_in(k, step_index + jnp.int32(1)))(roots)
            if step_key_fn is not None:
                step_keys = step_key_fn(states, roots, step_index)
            else:
                step_keys = actor_keys
            actions = action_fn(states, actor_keys)
            legal = states.legal_action_mask.astype(jnp.bool_)
            n_legal = legal.sum(axis=-1)
            # ``auto_dummy`` owns DUMMY-only round-settlement states; when it is
            # off they go to the actor even if ``auto_forced`` is on.
            dummy_only = legal[:, Action.DUMMY] & (n_legal == 1)
            if auto_dummy:
                actions = jnp.where(dummy_only, jnp.int32(Action.DUMMY), actions)
            if auto_forced:
                forced = jnp.argmax(legal.astype(jnp.int32), axis=-1).astype(jnp.int32)
                actions = jnp.where((n_legal == 1) & ~dummy_only, forced, actions)
            num_actions = int(states.legal_action_mask.shape[-1])
            out_of_range = (actions < 0) | (actions >= jnp.int32(num_actions))
            # Do not clip an out-of-range action into a legal one: route it to an
            # illegal action so the env applies its own illegal-action penalty.
            fallback = jnp.argmax((~legal).astype(jnp.int32), axis=-1).astype(jnp.int32)
            actions = jnp.where(out_of_range, fallback, actions)
            # An already-finished lane is stepped only to keep the batch shape;
            # its action must not retroactively set the illegal flag.
            illegal = illegal | ((out_of_range | ~legal[lane_ids, actions]) & ~lane_done)

            raw_next = jax.vmap(self._batch_step_fn)(states, actions, step_keys)
            next_states = jax.tree_util.tree_map(lambda old, new: _freeze_lane(old, new, lane_done), states, raw_next)
            next_done = lane_done | next_states.terminated | next_states.truncated
            next_steps = lane_steps + (~lane_done).astype(jnp.int32)
            return next_states, step_index + jnp.int32(1), next_steps, next_done, illegal

        states, _step_index, lane_steps, _done, illegal = lax.while_loop(
            cond, body, (states, jnp.int32(0), lane_steps, done, illegal)
        )
        terminated = states.terminated.astype(jnp.bool_)
        truncated = states.truncated.astype(jnp.bool_)
        timed_out = (~(terminated | truncated)) & (lane_steps >= jnp.int32(max_steps))
        return BatchResult(
            final_states=states,
            steps=lane_steps,
            terminated=terminated,
            truncated=truncated,
            illegal_action=illegal,
            timed_out=timed_out,
        )


__all__ = [
    "Actor",
    "Arena",
    "BatchResult",
    "BatchStepKeyFn",
    "DEFAULT_MAX_STEPS",
    "JointActor",
    "MatchResult",
    "StepFn",
    "StepKeyFn",
    "batched_kyoku_aligned_step_key",
    "kyoku_aligned_step_key",
    "make_seat_actor",
    "ranks_from_scores",
    "rotate_actors",
    "round_is_over",
    "seat_rotations",
]
