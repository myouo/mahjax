"""Tests for the standalone match runner (`mahjax.arena`)."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mahjax
from mahjax.arena import (
    Arena,
    BatchResult,
    MatchResult,
    batched_kyoku_aligned_step_key,
    kyoku_aligned_step_key,
    make_seat_actor,
    ranks_from_scores,
    rotate_actors,
    round_is_over,
    seat_rotations,
)
from mahjax.common.action import Action


def _arena(
    env_id: str = "no_red_4p",
    round_mode: str = "single",
    round_end: str = "auto",
) -> Arena:
    return Arena(mahjax.make(env_id, round_mode=round_mode, round_end=round_end))


@pytest.fixture(scope="module")
def single_arena() -> Arena:
    """One single-round 4p arena shared by the tests that use the same shape."""
    return _arena()


@functools.lru_cache(maxsize=None)
def _rule_based() -> object:
    return jax.jit(mahjax.rule_based_player)


def _first_legal(state: object, key: object) -> jnp.ndarray:
    return jnp.argmax(state.legal_action_mask)


def _last_legal(state: object, key: object) -> jnp.ndarray:
    mask = state.legal_action_mask
    return mask.shape[0] - 1 - jnp.argmax(mask[::-1])


def _random_legal(state: object, key: object) -> jnp.ndarray:
    """Sample a legal action from ``key`` without a dynamic-shape gather."""
    mask = state.legal_action_mask
    scores = jax.random.uniform(key, mask.shape)
    return jnp.argmax(jnp.where(mask, scores, -1.0))


class _FakeState(NamedTuple):
    legal_action_mask: jnp.ndarray
    current_player: jnp.ndarray
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    last_action: jnp.ndarray
    step_key: jnp.ndarray


class _FakeEnv:
    """Minimal env that terminates after one step and records action/key."""

    num_players = 4

    def __init__(self, mask: jnp.ndarray) -> None:
        self.mask = jnp.asarray(mask, dtype=jnp.bool_)

    def init(self, key: object) -> _FakeState:
        return _FakeState(
            legal_action_mask=self.mask,
            current_player=jnp.int8(0),
            terminated=jnp.bool_(False),
            truncated=jnp.bool_(False),
            last_action=jnp.int32(-1),
            step_key=jnp.zeros((2,), dtype=jnp.uint32),
        )

    def step(self, state: _FakeState, action: object, key: object) -> _FakeState:
        return state._replace(
            terminated=jnp.bool_(True),
            last_action=jnp.asarray(action, dtype=jnp.int32),
            step_key=jnp.asarray(key),
        )


class _KeyedMaskEnv(_FakeEnv):
    """DUMMY-only on even keys, DUMMY+RON on odd keys."""

    def __init__(self) -> None:
        super().__init__(jnp.zeros(Action.NUM_ACTION, dtype=jnp.bool_))

    def init(self, key: object) -> _FakeState:
        only = (jnp.asarray(key)[1] & jnp.uint32(1)) == 0
        dummy = jnp.zeros(Action.NUM_ACTION, dtype=jnp.bool_).at[Action.DUMMY].set(True)
        mask = jnp.where(only, dummy, dummy.at[Action.RON].set(True))
        return _FakeState(
            legal_action_mask=mask,
            current_player=jnp.int8(0),
            terminated=jnp.bool_(False),
            truncated=jnp.bool_(False),
            last_action=jnp.int32(-1),
            step_key=jnp.zeros((2,), dtype=jnp.uint32),
        )


def _mask(*actions: int) -> jnp.ndarray:
    mask = jnp.zeros(Action.NUM_ACTION, dtype=jnp.bool_)
    for action in actions:
        mask = mask.at[action].set(True)
    return mask


def test_match_terminates_and_is_deterministic(single_arena: Arena) -> None:
    arena = single_arena
    actor = _rule_based()
    first = arena.play_match(actor, seed=0)
    second = arena.play_match((actor,) * 4, seed=0)

    assert isinstance(first, MatchResult)
    assert first.terminated
    assert not first.timed_out
    assert first.seed == 0
    assert first.steps == len(first.actions)
    assert first.actions == second.actions
    np.testing.assert_array_equal(np.asarray(first.scores), np.asarray(second.scores))
    assert sorted(int(r) for r in np.asarray(first.ranks())) == [0, 1, 2, 3]
    assert sorted(int(p) for p in np.asarray(first.places())) == [1, 2, 3, 4]
    points = np.asarray(first.rank_points((90, 45, 0, -135)))
    assert sorted(int(p) for p in points) == [-135, 0, 45, 90]


def test_confirm_mode_settles_dummy() -> None:
    # `single` mode terminates on the round-end step itself; an east game needs
    # the DUMMY sharing phase to reach the next round and the game end.
    arena = _arena(round_mode="east", round_end="confirm")
    result = arena.play_match(_rule_based(), seed=1)

    assert result.terminated
    assert Action.DUMMY in result.actions


def test_single_vs_batch_equivalence(single_arena: Arena) -> None:
    arena = single_arena
    actors = (_first_legal, _last_legal, _first_legal, _last_legal)
    roots = jax.random.split(jax.random.PRNGKey(7), 3)

    singles = [arena.play_match(actors, key=roots[i]) for i in range(3)]
    batch_fn = jax.jit(lambda r: arena.play_batch(make_seat_actor(actors), r))
    batch = batch_fn(roots)

    assert isinstance(batch, BatchResult)
    assert batch.steps.shape == (3,)
    assert batch.scores.shape == (3, 4)
    for i in range(3):
        np.testing.assert_array_equal(np.asarray(singles[i].scores), np.asarray(batch.scores[i]))
        assert singles[i].steps == int(batch.steps[i])
        np.testing.assert_array_equal(np.asarray(singles[i].ranks()), np.asarray(batch.ranks()[i]))
        # Finished lanes are frozen with `where`, not re-stepped: every leaf of
        # the lane's final state must be bit-identical to the single driver's.
        for leaf_single, leaf_batch in zip(
            jax.tree_util.tree_leaves(singles[i].final_state),
            jax.tree_util.tree_leaves(batch.final_states),
        ):
            np.testing.assert_array_equal(np.asarray(leaf_single), np.asarray(leaf_batch[i]))


def test_timeout(single_arena: Arena) -> None:
    arena = single_arena
    result = arena.play_match(_rule_based(), seed=0, max_steps=1)

    assert result.steps == 1
    assert not result.terminated
    assert result.timed_out


def test_ranks_tiebreak() -> None:
    tied = ranks_from_scores(jnp.array([250, 250, 250, 250]), jnp.array([0, 1, 2, 3]))
    np.testing.assert_array_equal(np.asarray(tied), [0, 1, 2, 3])

    scores = jnp.array([[100, 300, 200, 250], [250, 250, 250, 250]])
    winds = jnp.array([[0, 1, 2, 3], [3, 2, 1, 0]])
    out = ranks_from_scores(scores, winds)
    np.testing.assert_array_equal(np.asarray(out[0]), [3, 0, 2, 1])
    np.testing.assert_array_equal(np.asarray(out[1]), [3, 2, 1, 0])


def test_seat_rotations() -> None:
    actors = ("a", "b", "c", "d")
    assert rotate_actors(actors, 0) == actors
    assert rotate_actors(actors, 1) == ("d", "a", "b", "c")
    assert rotate_actors(actors, 5) == ("d", "a", "b", "c")
    assert seat_rotations(actors) == (
        ("a", "b", "c", "d"),
        ("d", "a", "b", "c"),
        ("c", "d", "a", "b"),
        ("b", "c", "d", "a"),
    )


def test_make_seat_actor_requires_one_actor_per_seat(single_arena: Arena) -> None:
    """``lax.switch`` clamps out-of-range seat ids; a short actor list must raise."""
    with pytest.raises(ValueError, match="for a 4-player table"):
        single_arena.play_match(make_seat_actor((_first_legal,) * 3))


def test_3p_smoke() -> None:
    arena = _arena(env_id="red_3p")
    result = arena.play_match(_rule_based(), seed=0)

    assert result.terminated
    assert len(result.scores) == 3
    assert sorted(int(r) for r in np.asarray(result.ranks())) == [0, 1, 2]


def test_round_is_over_reports_terminal_states(single_arena: Arena) -> None:
    arena = single_arena
    assert not round_is_over(arena.init(jax.random.PRNGKey(0)))

    result = arena.play_match(_rule_based(), seed=0)
    assert round_is_over(result.final_state)


def test_round_is_over_requires_dummy_only(single_arena: Arena) -> None:
    # A double-ron pending window offers RON/PASS, not just DUMMY; auto_dummy
    # must not settle it through the DUMMY-only predicate.
    state = single_arena.init(jax.random.PRNGKey(0))
    dummy = jnp.zeros_like(state.legal_action_mask).at[Action.DUMMY].set(True)
    assert round_is_over(state.replace(legal_action_mask=dummy))

    double_ron = dummy.at[Action.RON].set(True)
    assert not round_is_over(state.replace(legal_action_mask=double_ron))


def test_auto_dummy_only_fires_for_dummy_only() -> None:
    def never(state: object, key: object) -> jnp.ndarray:
        raise AssertionError("actor must not be called for a DUMMY-only state")

    result = Arena(_FakeEnv(_mask(Action.DUMMY))).play_match(never)
    assert result.actions == (int(Action.DUMMY),)
    assert int(result.final_state.last_action) == int(Action.DUMMY)

    # DUMMY + RON is a real decision (double-ron window), not a DUMMY step.
    result = Arena(_FakeEnv(_mask(Action.DUMMY, Action.RON))).play_match(lambda state, key: jnp.int32(Action.RON))
    assert result.actions == (int(Action.RON),)


def test_auto_forced_skips_actor_for_single_legal_action() -> None:
    def never(state: object, key: object) -> jnp.ndarray:
        raise AssertionError("actor must not be called when one action is legal")

    result = Arena(_FakeEnv(_mask(Action.TSUMOGIRI)), auto_forced=True).play_match(never)
    assert result.actions == (int(Action.TSUMOGIRI),)

    # Two legal actions are a real decision; auto_forced must not override.
    result = Arena(_FakeEnv(_mask(Action.TSUMOGIRI, Action.PASS)), auto_forced=True).play_match(
        lambda state, key: jnp.int32(Action.PASS)
    )
    assert result.actions == (int(Action.PASS),)

    # DUMMY-only is the round-settlement phase owned by auto_dummy. With
    # auto_dummy off, auto_forced must leave it to the actor.
    seen: list[int] = []

    def settle(state: object, key: object) -> jnp.ndarray:
        seen.append(int(jnp.sum(state.legal_action_mask)))
        return jnp.int32(Action.DUMMY)

    result = Arena(_FakeEnv(_mask(Action.DUMMY)), auto_dummy=False, auto_forced=True).play_match(settle)
    assert result.actions == (int(Action.DUMMY),)
    assert seen == [1]


def test_boxed_single_element_actor_output_is_accepted() -> None:
    def boxed(state: object, key: object) -> jnp.ndarray:
        return jnp.array([Action.TSUMOGIRI], dtype=jnp.int32)

    arena = Arena(_FakeEnv(_mask(Action.TSUMOGIRI)))
    result = arena.play_match(boxed)
    assert result.actions == (int(Action.TSUMOGIRI),)
    seated = arena.play_match(make_seat_actor((boxed,) * 4))
    assert seated.actions == (int(Action.TSUMOGIRI),)

    roots = jnp.stack([jax.random.PRNGKey(0), jax.random.PRNGKey(1)])
    batch = jax.jit(lambda r: arena.play_batch(boxed, r, max_steps=1))(roots)
    np.testing.assert_array_equal(
        np.asarray(batch.final_states.last_action),
        np.full((2,), int(Action.TSUMOGIRI), dtype=np.int32),
    )


def test_auto_dummy_can_be_disabled() -> None:
    calls: list[object] = []

    def actor(state: object, key: object) -> jnp.ndarray:
        calls.append(key)
        return jnp.int32(Action.DUMMY)

    result = Arena(_FakeEnv(_mask(Action.DUMMY)), auto_dummy=False).play_match(actor)
    assert len(calls) == 1
    assert result.actions == (int(Action.DUMMY),)


def test_on_step_receives_pre_post_action_index() -> None:
    calls: list[tuple[object, object, int, int]] = []

    def actor(state: object, key: object) -> jnp.ndarray:
        return jnp.int32(Action.TSUMOGIRI)

    def on_step(pre: object, post: object, action: int, step_index: int) -> None:
        calls.append((pre, post, action, step_index))

    result = Arena(_FakeEnv(_mask(Action.TSUMOGIRI))).play_match(actor, on_step=on_step)
    assert result.actions == (int(Action.TSUMOGIRI),)
    assert len(calls) == 1
    pre, post, action, step_index = calls[0]
    assert action == int(Action.TSUMOGIRI)
    assert step_index == 0
    assert not bool(pre.terminated)
    assert bool(post.terminated)


def test_actor_key_matches_step_key_by_default() -> None:
    root = jax.random.PRNGKey(5)
    seen: list[np.ndarray] = []

    def actor(state: object, key: object) -> jnp.ndarray:
        seen.append(np.asarray(key))
        return jnp.int32(Action.TSUMOGIRI)

    result = Arena(_FakeEnv(_mask(Action.TSUMOGIRI))).play_match(actor, key=root)
    np.testing.assert_array_equal(seen[0], np.asarray(jax.random.fold_in(root, 1)))
    np.testing.assert_array_equal(np.asarray(result.final_state.step_key), np.asarray(seen[0]))


def test_actor_key_stays_per_step_with_custom_wall_key() -> None:
    root = jax.random.PRNGKey(6)
    wall_key = jnp.zeros_like(root)
    seen: list[np.ndarray] = []

    def actor(state: object, key: object) -> jnp.ndarray:
        seen.append(np.asarray(key))
        return jnp.int32(Action.TSUMOGIRI)

    result = Arena(_FakeEnv(_mask(Action.TSUMOGIRI))).play_match(
        actor, key=root, step_key_fn=lambda state, root, step: wall_key
    )
    np.testing.assert_array_equal(seen[0], np.asarray(jax.random.fold_in(root, 1)))
    np.testing.assert_array_equal(np.asarray(result.final_state.step_key), np.asarray(wall_key))
    assert not np.array_equal(seen[0], np.asarray(wall_key))


def test_batch_auto_forced_overrides_only_single_legal() -> None:
    roots = jnp.stack([jax.random.PRNGKey(0), jax.random.PRNGKey(1)])

    def ron(state: object, key: object) -> jnp.ndarray:
        return jnp.int32(Action.RON)

    single = Arena(_FakeEnv(_mask(Action.TSUMOGIRI)), auto_forced=True)
    batch = jax.jit(lambda r: single.play_batch(ron, r, max_steps=1))(roots)
    np.testing.assert_array_equal(
        np.asarray(batch.final_states.last_action),
        np.full((2,), int(Action.TSUMOGIRI), dtype=np.int32),
    )
    assert not bool(batch.illegal_action.any())

    choice = Arena(_FakeEnv(_mask(Action.TSUMOGIRI, Action.RON)), auto_forced=True)
    batch = jax.jit(lambda r: choice.play_batch(ron, r, max_steps=1))(roots)
    np.testing.assert_array_equal(
        np.asarray(batch.final_states.last_action),
        np.full((2,), int(Action.RON), dtype=np.int32),
    )
    assert not bool(batch.illegal_action.any())


def test_batch_auto_forced_leaves_dummy_to_the_actor() -> None:
    root = jax.random.PRNGKey(0)[None, :]

    def pass_everywhere(state: object, key: object) -> jnp.ndarray:
        return jnp.int32(Action.PASS)

    # auto_dummy off: the actor's (illegal) PASS must be applied, not replaced
    # by the forced DUMMY, so the lane is flagged.
    arena = Arena(_FakeEnv(_mask(Action.DUMMY)), auto_dummy=False, auto_forced=True)
    batch = jax.jit(lambda r: arena.play_batch(pass_everywhere, r, max_steps=1))(root)
    assert bool(batch.illegal_action[0])
    assert int(batch.steps[0]) == 1

    # auto_dummy on: the driver settles the DUMMY-only state itself.
    settled = Arena(_FakeEnv(_mask(Action.DUMMY)), auto_dummy=True, auto_forced=True)
    batch = jax.jit(lambda r: settled.play_batch(pass_everywhere, r, max_steps=1))(root)
    assert not bool(batch.illegal_action[0])
    assert int(batch.final_states.last_action[0]) == int(Action.DUMMY)


def test_batch_done_lane_does_not_gain_illegal_flag() -> None:
    class State(NamedTuple):
        legal_action_mask: jnp.ndarray
        current_player: jnp.ndarray
        terminated: jnp.ndarray
        truncated: jnp.ndarray
        last_action: jnp.ndarray
        count: jnp.ndarray
        lane: jnp.ndarray

    class StaggeredEnv:
        num_players = 4

        def init(self, key: object) -> State:
            lane = jnp.asarray(key)[1] & jnp.uint32(1)
            return State(
                legal_action_mask=_mask(Action.TSUMOGIRI),
                current_player=jnp.int8(0),
                terminated=jnp.bool_(False),
                truncated=jnp.bool_(False),
                last_action=jnp.int32(-1),
                count=jnp.int32(0),
                lane=lane,
            )

        def step(self, state: State, action: object, key: object) -> State:
            count = state.count + jnp.int32(1)
            done = count >= (jnp.int32(1) + state.lane.astype(jnp.int32))
            return state._replace(
                terminated=done,
                last_action=jnp.asarray(action, dtype=jnp.int32),
                count=count,
            )

    def bad_on_terminal(state: State, key: object) -> jnp.ndarray:
        return jnp.where(
            state.terminated,
            jnp.int32(Action.NUM_ACTION + 1),
            jnp.int32(Action.TSUMOGIRI),
        )

    arena = Arena(StaggeredEnv())
    roots = jnp.stack([jax.random.PRNGKey(i) for i in range(4)])
    batch = jax.jit(lambda r: arena.play_batch(bad_on_terminal, r, max_steps=3))(roots)
    init_keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(roots)
    lane = jnp.asarray(init_keys)[:, 1] & jnp.uint32(1)

    np.testing.assert_array_equal(np.asarray(batch.steps), 1 + np.asarray(lane))
    np.testing.assert_array_equal(
        np.asarray(batch.final_states.last_action),
        np.full((4,), int(Action.TSUMOGIRI), dtype=np.int32),
    )
    assert bool(batch.terminated.all())
    assert not bool(batch.illegal_action.any())


def test_batch_honors_terminal_init_and_zero_budget() -> None:
    class TerminalInitEnv(_FakeEnv):
        def init(self, key: object) -> _FakeState:
            return super().init(key)._replace(terminated=jnp.bool_(True))

        def step(self, state: _FakeState, action: object, key: object) -> _FakeState:
            return state._replace(last_action=jnp.int32(123))

    def first(state: object, key: object) -> jnp.ndarray:
        return jnp.argmax(state.legal_action_mask)

    roots = jnp.stack([jax.random.PRNGKey(0), jax.random.PRNGKey(1)])
    terminal = Arena(TerminalInitEnv(_mask(Action.DUMMY)))
    batch = jax.jit(lambda r: terminal.play_batch(first, r, max_steps=10))(roots)
    assert int(batch.steps.sum()) == 0
    assert bool(batch.terminated.all())
    assert not bool(batch.timed_out.any())
    assert not bool(batch.illegal_action.any())
    np.testing.assert_array_equal(np.asarray(batch.final_states.last_action), np.full((2,), -1, dtype=np.int32))

    single = terminal.play_match(first)
    assert single.steps == 0
    assert single.terminated
    assert not single.timed_out
    assert not single.illegal_action

    empty = Arena(_FakeEnv(_mask(Action.DUMMY)))
    batch = jax.jit(lambda r: empty.play_batch(first, r, max_steps=0))(roots)
    assert int(batch.steps.sum()) == 0
    assert not bool(batch.terminated.any())
    assert bool(batch.timed_out.all())


def test_joint_actor_selects_by_agent_seat() -> None:
    def joint(state: object, key: object) -> tuple[jnp.ndarray, jnp.ndarray]:
        return jnp.int32(Action.TSUMOGIRI), jnp.int32(Action.RON)

    arena = Arena(_FakeEnv(_mask(Action.TSUMOGIRI, Action.RON)))
    roots = jnp.stack([jax.random.PRNGKey(0), jax.random.PRNGKey(1)])
    batch = jax.jit(
        lambda r: arena.play_batch(
            roots=r,
            joint_actor=joint,
            agent_seats=jnp.array([0, 1], dtype=jnp.int32),
            max_steps=1,
        )
    )(roots)

    np.testing.assert_array_equal(
        np.asarray(batch.final_states.last_action),
        np.asarray([Action.TSUMOGIRI, Action.RON], dtype=np.int32),
    )
    assert not bool(batch.illegal_action.any())

    with pytest.raises(ValueError):
        arena.play_batch(roots=roots)
    with pytest.raises(ValueError):
        arena.play_batch(roots=roots, joint_actor=joint)
    with pytest.raises(ValueError):
        arena.play_batch(
            roots=roots,
            joint_actor=joint,
            opponent_actor=lambda state, key: jnp.int32(Action.PASS),
            agent_seats=jnp.array([0, 1], dtype=jnp.int32),
        )


def test_batch_auto_dummy_requires_dummy_only() -> None:
    arena = Arena(_KeyedMaskEnv())
    roots = jnp.stack([jax.random.PRNGKey(i) for i in range(4)])

    batch = jax.jit(lambda r: arena.play_batch(lambda state, key: jnp.int32(Action.RON), r, max_steps=1))(roots)
    init_keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(roots)
    dummy_only = (jnp.asarray(init_keys)[:, 1] & jnp.uint32(1)) == 0
    expected = jnp.where(dummy_only, jnp.int32(Action.DUMMY), jnp.int32(Action.RON))

    np.testing.assert_array_equal(np.asarray(batch.final_states.last_action), np.asarray(expected))
    assert bool(batch.terminated.all())
    assert int(batch.steps.sum()) == 4
    assert not bool(batch.illegal_action.any())


def test_kyoku_aligned_step_key_is_wall_stable(single_arena: Arena) -> None:
    arena = single_arena
    root = jax.random.PRNGKey(11)
    state = arena.init(jax.random.PRNGKey(0))

    first = kyoku_aligned_step_key(state, root, 0)
    later = kyoku_aligned_step_key(state, root, 97)
    np.testing.assert_array_equal(np.asarray(first), np.asarray(later))
    # Kyoku 0 must not alias init's fold_in(root, 0).
    assert not np.array_equal(np.asarray(first), np.asarray(jax.random.fold_in(root, 0)))

    next_kyoku = state.replace(round_state=state.round_state.replace(round=jnp.int8(1)))
    assert not np.array_equal(np.asarray(first), np.asarray(kyoku_aligned_step_key(next_kyoku, root, 0)))

    typed_first = kyoku_aligned_step_key(state, jax.random.key(11), 0)
    np.testing.assert_array_equal(np.asarray(jax.random.key_data(typed_first)), np.asarray(first))

    roots = jnp.stack([root, root])
    states = jax.vmap(arena.env.init)(jax.random.split(jax.random.PRNGKey(1), 2))
    keys = batched_kyoku_aligned_step_key(states, roots, jnp.int32(3))
    assert keys.shape == (2, 2)
    np.testing.assert_array_equal(np.asarray(keys[0]), np.asarray(keys[1]))

    typed_roots = jnp.stack([jax.random.key(11), jax.random.key(11)])
    typed_keys = batched_kyoku_aligned_step_key(states, typed_roots, jnp.int32(3))
    np.testing.assert_array_equal(np.asarray(jax.random.key_data(typed_keys)), np.asarray(keys))


def test_kyoku_schedule_matches_between_drivers(single_arena: Arena) -> None:
    arena = single_arena
    actors = (_first_legal, _last_legal, _first_legal, _last_legal)
    root = jax.random.PRNGKey(17)

    single = arena.play_match(actors, key=root, step_key_fn=kyoku_aligned_step_key)
    batch = jax.jit(lambda r: arena.play_batch(make_seat_actor(actors), r, step_key_fn=batched_kyoku_aligned_step_key))(
        root[None, :]
    )

    np.testing.assert_array_equal(np.asarray(single.scores), np.asarray(batch.scores[0]))
    assert single.steps == int(batch.steps[0])


def test_agent_seats_match_rotated_match(single_arena: Arena) -> None:
    arena = single_arena
    root = jax.random.PRNGKey(13)
    batch = jax.jit(
        lambda r: arena.play_batch(
            _first_legal,
            r,
            opponent_actor=_last_legal,
            agent_seats=jnp.array([0], dtype=jnp.int32),
        )
    )(root[None, :])
    single = arena.play_match((_first_legal, _last_legal, _last_legal, _last_legal), key=root)

    np.testing.assert_array_equal(np.asarray(batch.scores[0]), np.asarray(single.scores))
    assert int(batch.steps[0]) == single.steps


def test_joint_actor_matches_separate_actors(single_arena: Arena) -> None:
    arena = single_arena
    roots = jax.random.split(jax.random.PRNGKey(23), 2)
    seats = jnp.array([0, 1], dtype=jnp.int32)

    separate = jax.jit(
        lambda r: arena.play_batch(
            _first_legal,
            r,
            opponent_actor=_last_legal,
            agent_seats=seats,
        )
    )(roots)

    def joint(state: object, key: object) -> tuple[jnp.ndarray, jnp.ndarray]:
        return _first_legal(state, key), _last_legal(state, key)

    joint_batch = jax.jit(lambda r: arena.play_batch(roots=r, joint_actor=joint, agent_seats=seats))(roots)

    np.testing.assert_array_equal(np.asarray(separate.scores), np.asarray(joint_batch.scores))
    np.testing.assert_array_equal(np.asarray(separate.steps), np.asarray(joint_batch.steps))


def test_agent_seats_share_step_key_with_rotated_match(single_arena: Arena) -> None:
    # A key-dependent actor must see the same per-step key in both drivers.
    arena = single_arena
    root = jax.random.PRNGKey(19)
    batch = jax.jit(
        lambda r: arena.play_batch(
            _random_legal,
            r,
            opponent_actor=_random_legal,
            agent_seats=jnp.array([0], dtype=jnp.int32),
        )
    )(root[None, :])
    single = arena.play_match((_random_legal,) * 4, key=root)

    np.testing.assert_array_equal(np.asarray(batch.scores[0]), np.asarray(single.scores))
    assert int(batch.steps[0]) == single.steps


def test_batch_out_of_range_action_is_flagged(single_arena: Arena) -> None:
    def bad(state: object, key: object) -> jnp.ndarray:
        return jnp.int32(state.legal_action_mask.shape[0] + 3)

    batch = jax.jit(lambda r: single_arena.play_batch(bad, r, max_steps=1))(jax.random.PRNGKey(0)[None, :])

    assert bool(batch.illegal_action[0])
    assert bool(batch.terminated[0])
    assert int(batch.steps[0]) == 1


def test_batch_in_range_illegal_action_is_flagged() -> None:
    arena = Arena(_FakeEnv(_mask(Action.TSUMOGIRI)))
    roots = jnp.stack([jax.random.PRNGKey(0), jax.random.PRNGKey(1)])

    def ron(state: object, key: object) -> jnp.ndarray:
        return jnp.int32(Action.RON)

    batch = jax.jit(lambda r: arena.play_batch(ron, r, max_steps=1))(roots)
    np.testing.assert_array_equal(
        np.asarray(batch.final_states.last_action),
        np.full((2,), int(Action.RON), dtype=np.int32),
    )
    assert bool(batch.illegal_action.all())
    assert bool(batch.terminated.all())


def test_batch_validates_roots_and_agent_seats(single_arena: Arena) -> None:
    arena = single_arena
    root = jax.random.PRNGKey(0)
    with pytest.raises(ValueError):
        arena.play_batch(_first_legal, jnp.zeros((1, 3), dtype=jnp.uint32))
    with pytest.raises(ValueError):
        arena.play_batch(_first_legal, root[None, :], opponent_actor=_last_legal)
    with pytest.raises(ValueError):
        arena.play_batch(
            _first_legal,
            root[None, :],
            opponent_actor=_last_legal,
            agent_seats=jnp.array([0, 1], dtype=jnp.int32),
        )
    for bad in ([4], [-1], [0, 7]):
        roots = jnp.repeat(root[None, :], len(bad), axis=0)
        with pytest.raises(ValueError, match="agent_seats must be in"):
            arena.play_batch(
                _first_legal,
                roots,
                opponent_actor=_last_legal,
                agent_seats=jnp.asarray(bad, dtype=jnp.int32),
            )


def test_typed_keys_match_legacy_keys(single_arena: Arena) -> None:
    arena = single_arena
    typed = arena.play_match((_first_legal,) * 4, key=jax.random.key(29))
    legacy = arena.play_match((_first_legal,) * 4, key=jax.random.PRNGKey(29))
    assert typed.actions == legacy.actions
    np.testing.assert_array_equal(np.asarray(typed.scores), np.asarray(legacy.scores))

    one_typed = jax.jit(lambda r: arena.play_batch(_first_legal, r, max_steps=1))(jax.random.key(31))
    one_legacy = jax.jit(lambda r: arena.play_batch(_first_legal, r, max_steps=1))(jax.random.PRNGKey(31))
    np.testing.assert_array_equal(np.asarray(one_typed.scores), np.asarray(one_legacy.scores))
    assert int(one_typed.steps[0]) == int(one_legacy.steps[0])

    typed_batch = jax.random.split(jax.random.key(31), 2)
    legacy_batch = jax.random.split(jax.random.PRNGKey(31), 2)
    two_typed = jax.jit(lambda r: arena.play_batch(_first_legal, r, max_steps=1))(typed_batch)
    two_legacy = jax.jit(lambda r: arena.play_batch(_first_legal, r, max_steps=1))(legacy_batch)
    np.testing.assert_array_equal(np.asarray(two_typed.scores), np.asarray(two_legacy.scores))

    scheduled = jax.jit(
        lambda r: arena.play_batch(
            _first_legal,
            r,
            step_key_fn=batched_kyoku_aligned_step_key,
            max_steps=1,
        )
    )(jax.random.key(31))
    assert scheduled.scores.shape == (1, 4)
    assert int(scheduled.steps[0]) == 1


def test_batch_matches_single_with_env_auto_skip() -> None:
    """The batched driver must match the single driver when ``env.step`` runs its
    internal ``auto_skip_forced`` while-loop under ``vmap``.

    ``lax.while_loop`` batched by ``vmap`` keeps per-lane predicates; a lane that
    no longer needs skips must not keep stepping. The whole final state is
    compared, not just the score, so a skipped or extra forced action shows up.
    """
    env = mahjax.make("red_4p", round_mode="single", round_end="auto", auto_skip_forced=True)
    arena = Arena(env)
    actor = _rule_based()
    roots = jax.random.split(jax.random.PRNGKey(0), 3)
    batch = jax.jit(lambda r: arena.play_batch(actor, r))(roots)

    skipped = 0
    for lane in range(3):
        single = arena.play_match(actor, key=roots[lane])
        final = jax.tree_util.tree_map(lambda z: z[lane], batch.final_states)
        for a, b in zip(jax.tree_util.tree_leaves(single.final_state), jax.tree_util.tree_leaves(final)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert single.steps == int(batch.steps[lane])
        assert single.terminated == bool(batch.terminated[lane])
        skipped += int(single.final_state.step_count) - single.steps
    assert skipped > 0, "the comparison did not exercise an internally skipped forced action"


def test_illegal_action_is_flagged(single_arena: Arena) -> None:
    arena = single_arena

    def illegal(state: object, key: object) -> jnp.ndarray:
        return jnp.argmin(state.legal_action_mask)

    result = arena.play_match(illegal, seed=0)
    assert result.illegal_action
    assert result.steps == 1
    assert result.terminated
