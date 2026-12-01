"""Comprehensive unit & integration tests for Sovereign-Next (`ach`) Phase 0."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mahjax
from ach import (
    EVENT_SEQ_LEN,
    EVENT_SPATIAL_CHANNELS,
    SPATIAL_CHANNELS,
    ConservedBeliefSamplerInterface,
    DualCriticBaseInterface,
    ModelConfig,
    PassGateConfig,
    PFSPGatekeeperInterface,
    Phase0Bundle,
    Phase0Config,
    Phase0ShardLoader,
    PolicyAnchorInterface,
    SovereignNextNet,
    assert_disjoint_game_ids,
    build_phase0_shards_from_rollout,
    build_val_forward_fn,
    build_val_step_fn,
    check_pass_gates,
    compute_split_action_kl,
    count_parameters,
    distill_lambda_schedule,
    encode_event_features,
    encode_event_spatial_features,
    encode_full_phase0_step,
    encode_priv_and_belief_targets,
    encode_public_obs,
    evaluate_closed_loop_selfplay,
    evaluate_offline_val,
    find_optimal_temperature,
    init_sovereign_next_params,
    is_clean_phoenix_4p_game,
    permute_phase0_batch_jax,
    permute_phase0_batch_np,
    policy_loss_fn,
    rotate_initial_state,
    run_offline_online_parity_check,
    split_game_ids_chronological,
    train_phase0,
)
from ach.model import SuitEquivariantConvLayer
from ach.symmetry import ACTION_PERM_TABLE_6, PERM_TABLE_6
from mahjax.common.action import Action
from mahjong_rl.models.precision import assert_fp32_params


def test_features_static_shapes_conservation_and_zero_leakage():
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    rng = jax.random.PRNGKey(7)
    rng, k_init = jax.random.split(rng)
    state = env.init(k_init)

    for _ in range(12):
        rng, k_act, k_step = jax.random.split(rng, 3)
        act = mahjax.rule_based_player(state, k_act)
        state = env.step(state, act, k_step)

    enc = encode_full_phase0_step(state)
    assert enc["spatial_obs"].shape == (34, SPATIAL_CHANNELS)
    assert enc["event_tokens"].shape == (EVENT_SEQ_LEN, 6)
    assert enc["event_mask"].shape == (EVENT_SEQ_LEN,)
    assert enc["legal_mask"].shape == (Action.NUM_ACTION,)
    assert enc["priv_opp_hands"].shape == (3, 34, 4)
    assert enc["priv_opp_red"].shape == (3, 34, 1)
    assert enc["priv_live_wall"].shape == (34, 4)
    assert enc["belief_counts"].shape == (34, 4)
    assert enc["opp_tenpai"].shape == (3,)

    vis = np.asarray(enc["visible_counts"], dtype=np.int32)
    bel = np.asarray(enc["belief_counts"], dtype=np.int32)
    np.testing.assert_array_equal(vis + bel.sum(axis=-1), np.full((34,), 4, dtype=np.int32))

    # Zero hidden leakage: mutating ura_dora AND reversing live wall order MUST NOT change
    # EITHER public obs OR Teacher priv_obs.
    rs = state.round_state
    lo = int(rs.last_deck_ix)
    hi = int(rs.next_deck_ix)
    deck_np = np.asarray(rs.deck).copy()
    deck_np[lo : hi + 1] = deck_np[lo : hi + 1][::-1]
    fake_ura = jnp.array([0, 1, 2, 3, 4], dtype=rs.ura_dora_indicators.dtype)
    mutated = state.replace(
        round_state=rs.replace(deck=jnp.asarray(deck_np), ura_dora_indicators=fake_ura)
    )

    pub_orig = encode_public_obs(state)
    pub_mut = encode_public_obs(mutated)
    np.testing.assert_array_equal(np.asarray(pub_orig["spatial_obs"]), np.asarray(pub_mut["spatial_obs"]))
    np.testing.assert_array_equal(np.asarray(pub_orig["event_tokens"]), np.asarray(pub_mut["event_tokens"]))

    priv_orig = encode_priv_and_belief_targets(state)
    priv_mut = encode_priv_and_belief_targets(mutated)
    for k in ("priv_opp_hands", "priv_opp_red", "priv_live_wall", "belief_counts", "opp_tenpai"):
        np.testing.assert_array_equal(np.asarray(priv_orig[k]), np.asarray(priv_mut[k]))


def test_suit_equivariant_conv_zero_cross_suit_bleed():
    layer = SuitEquivariantConvLayer(channels=16, compute_dtype="float32")
    x = jnp.zeros((1, 34, 16), dtype=jnp.float32)
    params = layer.init(jax.random.PRNGKey(0), x)

    x_pert = x.at[:, 8, :].set(5.0)
    y0 = np.asarray(layer.apply(params, x))
    y1 = np.asarray(layer.apply(params, x_pert))

    assert np.max(np.abs(y1[:, 8, :] - y0[:, 8, :])) > 1e-4
    np.testing.assert_allclose(y1[:, 9:, :], y0[:, 9:, :], atol=1e-6)


def test_gradient_isolation_walls():
    cfg = Phase0Config.tiny().model
    model = SovereignNextNet(cfg=cfg)
    params = init_sovereign_next_params(jax.random.PRNGKey(1), cfg=cfg)

    rng = jax.random.PRNGKey(2)
    sp = jax.random.normal(rng, (4, 34, SPATIAL_CHANNELS))
    ev = jnp.zeros((4, EVENT_SEQ_LEN, 6), dtype=jnp.int8)
    em = jnp.ones((4, EVENT_SEQ_LEN), dtype=jnp.bool_)
    oh = jax.random.uniform(rng, (4, 3, 34, 4))
    ored = jax.random.uniform(rng, (4, 3, 34, 1))
    lw = jax.random.uniform(rng, (4, 34, 4))

    def stu_only_loss(p):
        out = model.apply(p, spatial_obs=sp, event_tokens=ev, event_mask=em)
        return jnp.mean(out["student_rank_logits"] ** 2)

    g_stu = jax.grad(stu_only_loss)(params)["params"]
    for b_key in ("belief_tile_fc1", "belief_tile_out", "belief_tenpai_fc1", "belief_tenpai_out"):
        norm = float(sum(float(jnp.sum(jnp.abs(v))) for v in jax.tree_util.tree_leaves(g_stu[b_key])))
        assert norm == 0.0, f"Gradient Wall #1 breached on {b_key}: norm={norm}"

    def tea_only_loss(p):
        out = model.apply(
            p,
            spatial_obs=sp,
            event_tokens=ev,
            event_mask=em,
            priv_opp_hands=oh,
            priv_opp_red=ored,
            priv_live_wall=lw,
        )
        return jnp.mean(out["teacher_rank_logits"] ** 2)

    g_tea = jax.grad(tea_only_loss)(params)["params"]
    for pub_key in ("spatial_stem", "event_encoder", "fusion_fc1", "fusion_fc2"):
        norm = float(sum(float(jnp.sum(jnp.abs(v))) for v in jax.tree_util.tree_leaves(g_tea[pub_key])))
        assert norm == 0.0, f"Gradient Wall #2 breached on {pub_key}: norm={norm}"

    priv_norm = float(sum(float(jnp.sum(jnp.abs(v))) for v in jax.tree_util.tree_leaves(g_tea["priv_encoder"])))
    tea_out_norm = float(sum(float(jnp.sum(jnp.abs(v))) for v in jax.tree_util.tree_leaves(g_tea["teacher_val_out"])))
    assert priv_norm > 0.0
    assert tea_out_norm > 0.0


def test_bf16_compute_fp32_params_and_default_param_scale():
    prod_cfg = ModelConfig(compute_dtype="bfloat16")
    params = init_sovereign_next_params(jax.random.PRNGKey(0), cfg=prod_cfg)
    assert_fp32_params(params, label="prod_bf16_params")
    n_params = count_parameters(params)
    assert 8_000_000 <= n_params <= 12_000_000, f"Unexpected parameter count: {n_params}"

    tiny_bf16 = replace(Phase0Config.tiny().model, compute_dtype="bfloat16")
    p_tiny = init_sovereign_next_params(jax.random.PRNGKey(3), cfg=tiny_bf16)
    assert_fp32_params(p_tiny, label="tiny_bf16_params")
    model = SovereignNextNet(cfg=tiny_bf16)
    out = model.apply(
        p_tiny,
        spatial_obs=jnp.zeros((2, 34, SPATIAL_CHANNELS), dtype=jnp.float32),
        event_tokens=jnp.zeros((2, EVENT_SEQ_LEN, 6), dtype=jnp.int8),
        event_mask=jnp.zeros((2, EVENT_SEQ_LEN), dtype=jnp.bool_),
        priv_opp_hands=jnp.zeros((2, 3, 34, 4), dtype=jnp.float32),
        priv_opp_red=jnp.zeros((2, 3, 34, 1), dtype=jnp.float32),
        priv_live_wall=jnp.zeros((2, 34, 4), dtype=jnp.float32),
    )
    for k in ("policy_logits", "belief_logits", "tenpai_logits", "student_rank_logits", "teacher_rank_logits"):
        assert out[k].dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(out[k])))


def test_full_model_suit_equivariance_and_event_feature_invariance():
    cfg = replace(Phase0Config.tiny().model, compute_dtype="float32")
    model = SovereignNextNet(cfg=cfg)
    params = init_sovereign_next_params(jax.random.PRNGKey(21), cfg=cfg)
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    state = env.init(jax.random.PRNGKey(22))
    rng = jax.random.PRNGKey(23)
    for _ in range(17):
        rng, k_act, k_step = jax.random.split(rng, 3)
        state = env.step(state, mahjax.rule_based_player(state, k_act), k_step)
    enc = encode_full_phase0_step(state)
    batch_np = {k: np.asarray(v)[None, ...] for k, v in enc.items()}

    def _inputs(b):
        return dict(
            spatial_obs=jnp.asarray(b["spatial_obs"]),
            event_tokens=jnp.asarray(b["event_tokens"]),
            event_mask=jnp.asarray(b["event_mask"]),
            priv_opp_hands=jnp.asarray(b["priv_opp_hands"]),
            priv_opp_red=jnp.asarray(b["priv_opp_red"]),
            priv_live_wall=jnp.asarray(b["priv_live_wall"]),
        )

    base = model.apply(params, **_inputs(batch_np))
    ev_base = np.asarray(encode_event_features(jnp.asarray(batch_np["event_tokens"])))
    for perm_idx in range(1, 6):
        pb = permute_phase0_batch_np(batch_np, perm_idx)
        out = model.apply(params, **_inputs(pb))
        act_map = np.asarray(ACTION_PERM_TABLE_6[perm_idx])
        np.testing.assert_allclose(
            np.asarray(out["policy_logits"])[0, act_map],
            np.asarray(base["policy_logits"])[0],
            atol=2e-5,
            rtol=0,
        )
        tile_map = np.asarray(PERM_TABLE_6[perm_idx])
        np.testing.assert_allclose(
            np.asarray(out["belief_logits"])[0][tile_map],
            np.asarray(base["belief_logits"])[0],
            atol=2e-5,
            rtol=0,
        )
        for head in ("tenpai_logits", "student_rank_logits", "teacher_rank_logits"):
            np.testing.assert_allclose(
                np.asarray(out[head])[0], np.asarray(base[head])[0], atol=2e-5, rtol=0
            )
        ev_perm = np.asarray(encode_event_features(jnp.asarray(pb["event_tokens"])))
        np.testing.assert_array_equal(ev_perm, ev_base)


def test_pass_gates_require_selfplay_v6_and_finished_games():
    good_offline = {
        "val_discard_top1": 0.80,
        "val_call_f1": 0.80,
        "val_riichi_acc": 0.90,
        "val_call_rate_bias": 0.0,
        "val_riichi_rate_bias": 0.0,
        "val_optimal_temp": 1.0,
        "val_belief_ce_reduction": 0.10,
        "val_tenpai_auc_all": 0.80,
        "val_tenpai_auc_high": 0.90,
        "val_student_rank_ce": 1.10,
        "val_teacher_rank_ce": 1.00,
        "val_teacher_advantage": 0.10,
        "val_student_east1_ce": 1.34,
        "val_student_south4_ce": 0.70,
    }
    good_sp = {
        "sp_num_games": 512.0,
        "sp_finished_games": 512.0,
        "sp_win_rate": 0.22,
        "sp_deal_in_rate": 0.12,
        "sp_riichi_rate": 0.20,
        "sp_meld_rate": 0.32,
        "sp_v6_pt_advantage": 5.0,
        "sp_v6_pt_advantage_ci95_low": 2.0,
        "sp_v6_finished_wall_ratio": 1.0,
    }
    gate_cfg = replace(PassGateConfig(), require_v6_baseline=True)

    skipped = check_pass_gates(good_offline, cfg=gate_cfg, include_selfplay=False)
    assert not skipped["gate_passed"]
    assert not skipped["checks"]["dim4_selfplay"]["selfplay_evaluated"]

    missing_v6 = check_pass_gates({**good_offline, **good_sp}, cfg=gate_cfg, include_selfplay=True)
    assert missing_v6["gate_passed"]

    no_v6 = {k: v for k, v in good_sp.items() if not k.startswith("sp_v6_")}
    failed_v6 = check_pass_gates({**good_offline, **no_v6}, cfg=gate_cfg, include_selfplay=True)
    assert not failed_v6["gate_passed"]
    assert not failed_v6["checks"]["dim4_selfplay"]["v6_baseline_evaluated"]

    unfinished = {**good_offline, **good_sp, "sp_finished_games": 500.0}
    failed_fin = check_pass_gates(unfinished, cfg=gate_cfg, include_selfplay=True)
    assert not failed_fin["gate_passed"]
    assert not failed_fin["checks"]["dim4_selfplay"]["finished_all_games"]

    losing_to_v6 = {**good_offline, **good_sp, "sp_v6_pt_advantage_ci95_low": -1.0}
    failed_cmp = check_pass_gates(losing_to_v6, cfg=gate_cfg, include_selfplay=True)
    assert not failed_cmp["gate_passed"]
    assert not failed_cmp["checks"]["dim4_selfplay"]["beats_v6_baseline"]


def test_symmetry_permutation_roundtrip_and_equivariance():
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    state = env.init(jax.random.PRNGKey(11))
    enc = encode_full_phase0_step(state)
    batch_np = {k: np.asarray(v)[None, ...] for k, v in enc.items()}
    legal_idxs = np.nonzero(batch_np["legal_mask"][0])[0]
    batch_np["action_id"] = np.array([int(legal_idxs[0])], dtype=np.uint8)

    for perm_idx in range(6):
        p_np = permute_phase0_batch_np(batch_np, perm_idx)
        mapped_act = int(p_np["action_id"][0])
        assert bool(p_np["legal_mask"][0, mapped_act])
        batch_jax = {k: jnp.asarray(v) for k, v in batch_np.items()}
        p_jax = permute_phase0_batch_jax(batch_jax, perm_idx)
        np.testing.assert_array_equal(p_np["spatial_obs"], np.asarray(p_jax["spatial_obs"]))
        np.testing.assert_array_equal(p_np["event_tokens"], np.asarray(p_jax["event_tokens"]))
        np.testing.assert_array_equal(p_np["legal_mask"], np.asarray(p_jax["legal_mask"]))
        np.testing.assert_array_equal(p_np["action_id"], np.asarray(p_jax["action_id"]))


def test_losses_distill_schedule_and_split_kl():
    assert float(distill_lambda_schedule(0.0)) == pytest.approx(0.0)
    assert float(distill_lambda_schedule(0.20)) == pytest.approx(0.0)
    assert float(distill_lambda_schedule(0.275)) == pytest.approx(0.25, abs=1e-5)
    assert float(distill_lambda_schedule(0.35)) == pytest.approx(0.50, abs=1e-5)
    assert float(distill_lambda_schedule(1.0)) == pytest.approx(0.50, abs=1e-5)

    logits = jnp.zeros((3, Action.NUM_ACTION), dtype=jnp.float32)
    legal = jnp.zeros((3, Action.NUM_ACTION), dtype=jnp.bool_)
    legal = legal.at[0, 0].set(True)
    legal = legal.at[1, 0].set(True).at[1, 1].set(True)
    legal = legal.at[2, Action.PON].set(True).at[2, Action.PASS].set(True)
    actions = jnp.array([0, 0, Action.PASS], dtype=jnp.int32)
    loss, m = policy_loss_fn(logits, actions, legal)
    assert bool(jnp.isfinite(loss))
    assert float(m["active_frac"]) == pytest.approx(2.0 / 3.0)
    assert float(m["policy_nll_raw"]) == pytest.approx(float(np.log(2.0)), abs=1e-5)

    kl = compute_split_action_kl(logits, logits, legal)
    assert float(kl["kl_discard"]) == pytest.approx(0.0, abs=1e-6)
    assert float(kl["kl_call"]) == pytest.approx(0.0, abs=1e-6)
    assert float(kl["kl_riichi"]) == pytest.approx(0.0, abs=1e-6)

    rng = np.random.default_rng(0)
    raw_lg = rng.normal(size=(200, Action.NUM_ACTION)).astype(np.float32)
    mk = np.zeros((200, Action.NUM_ACTION), dtype=bool)
    mk[:, :5] = True
    probs = np.exp((raw_lg[:, :5] / 1.4) - np.max(raw_lg[:, :5] / 1.4, axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    acts = np.array([rng.choice(5, p=p) for p in probs], dtype=np.int32)
    t_star, _ = find_optimal_temperature(raw_lg, acts, mk)
    assert 1.15 <= t_star <= 1.75


def test_data_cleaning_game_id_split_and_memmap_roundtrip(tmp_path: Path):
    gids = [f"game_{i:04d}" for i in range(100)]
    tr, va = split_game_ids_chronological(gids, train_ratio=0.95)
    assert len(tr) == 95 and len(va) == 5
    assert tr[-1] == "game_0094" and va[0] == "game_0095"
    assert set(tr).isdisjoint(set(va))

    assert is_clean_phoenix_4p_game([{"type": "start_game", "names": ["a", "b", "c", "d"]}])
    assert not is_clean_phoenix_4p_game(
        [{"type": "start_game", "names": ["a", "b", "c", "d"]}, {"type": "disconnect", "actor": 1}]
    )
    assert not is_clean_phoenix_4p_game([{"type": "start_game", "names": ["a", "b", "c"]}])
    assert not is_clean_phoenix_4p_game(
        [{"type": "start_game", "names": ["a", "b", "c", "d"]}], metadata={"round_mode": "east"}
    )

    tr_shards = build_phase0_shards_from_rollout(
        tmp_path / "mm_train",
        num_games=2,
        round_mode="single",
        max_steps_per_game=80,
        shard_format="memmap",
        seed=1,
        game_id_offset=0,
        skip_unfinished=False,
    )
    va_shards = build_phase0_shards_from_rollout(
        tmp_path / "mm_val",
        num_games=1,
        round_mode="single",
        max_steps_per_game=80,
        shard_format="memmap",
        seed=2,
        game_id_offset=100,
        skip_unfinished=False,
    )
    assert tr_shards[0].is_dir()
    assert_disjoint_game_ids(tr_shards, va_shards)
    with pytest.raises(AssertionError):
        assert_disjoint_game_ids(tr_shards, tr_shards)

    loader = Phase0ShardLoader(tr_shards, batch_size=8, shuffle=True, suit_augment=True, drop_last=True, prefetch=2)
    batches = list(loader)
    assert len(batches) >= 1
    assert batches[0]["spatial_obs"].dtype == np.float32
    assert batches[0]["spatial_obs"].shape == (8, 34, SPATIAL_CHANNELS)

    # Verify static-shape padding in evaluate_offline_val handles ragged shard tails with 1 compile
    cfg = Phase0Config.tiny().model
    params = init_sovereign_next_params(jax.random.PRNGKey(0), cfg=cfg)
    fwd = build_val_forward_fn(cfg)
    val_m = evaluate_offline_val(cfg, params, va_shards, batch_size=13, prefetch=0, forward_fn=fwd)
    assert np.isfinite(val_m["val_policy_nll"])


def test_end_to_end_phase0_smoke_training_bundle_and_downstream_interfaces(tmp_path: Path):
    tr_shards = build_phase0_shards_from_rollout(
        tmp_path / "train",
        num_games=2,
        round_mode="single",
        max_steps_per_game=100,
        seed=10,
        game_id_offset=0,
        skip_unfinished=False,
    )
    va_shards = build_phase0_shards_from_rollout(
        tmp_path / "val",
        num_games=1,
        round_mode="single",
        max_steps_per_game=100,
        seed=20,
        game_id_offset=1000,
        skip_unfinished=False,
    )

    cfg = Phase0Config.tiny()
    cfg = replace(
        cfg,
        train=replace(cfg.train, batch_size=8, max_epochs=1.0, eval_every_epochs=0.5, prefetch=0),
    )

    res = train_phase0(
        cfg=cfg,
        train_shards=tr_shards,
        val_shards=va_shards,
        out_dir=tmp_path / "bundle",
        run_selfplay_gate=False,
        verbose=False,
    )
    assert res.total_steps >= 2
    assert len(res.history) >= 1
    assert np.isfinite(res.bundle.best_val_policy_nll)

    loaded = Phase0Bundle.load(tmp_path / "bundle")
    assert loaded.best_step == res.bundle.best_step
    assert loaded.optimal_temperature == pytest.approx(res.bundle.optimal_temperature)

    env = mahjax.make("red_4p", round_mode="single", observe_type="dict", round_end="auto")
    state = env.init(jax.random.PRNGKey(99))
    enc = encode_full_phase0_step(state)
    sp = enc["spatial_obs"][None, ...]
    ev = enc["event_tokens"][None, ...]
    em = enc["event_mask"][None, ...]
    lm = enc["legal_mask"][None, ...]

    # Role 1: Policy Anchor (Phase 2)
    anchor = PolicyAnchorInterface(loaded)
    lp = anchor.policy_log_probs(sp, ev, em, lm)
    assert lp.shape == (1, Action.NUM_ACTION)
    kl = anchor.split_action_kl(anchor.anchor_logits(sp, ev, em), sp, ev, em, lm, temperature=1.0)
    assert float(kl["kl_discard"]) == pytest.approx(0.0, abs=1e-5)

    # Role 2: Physically Conserved Belief Sampler (Phase 3)
    sampler = ConservedBeliefSamplerInterface(loaded)
    b_probs, t_probs = sampler.predict_belief(sp, ev, em)
    assert b_probs.shape == (1, 34, 4) and t_probs.shape == (1, 3)
    particles = sampler.sample_determinizations(
        belief_probs=np.asarray(b_probs[0]),
        visible_counts=np.asarray(enc["visible_counts"]),
        opp_hand_sizes=np.asarray(enc["opp_hand_sizes"]),
        num_particles=8,
        seed=0,
    )
    assert particles.shape == (8, 34, 4)
    vis_np = np.asarray(enc["visible_counts"], dtype=np.int32)
    hs_np = np.asarray(enc["opp_hand_sizes"], dtype=np.int32)
    for p_i in range(8):
        np.testing.assert_array_equal(vis_np + particles[p_i].sum(axis=-1), np.full((34,), 4))
        np.testing.assert_array_equal(particles[p_i, :, :3].sum(axis=0), hs_np)

    # Role 3: Dual Critic Base (Phase 1 & Phase 2)
    critic = DualCriticBaseInterface(loaded)
    u_stu = critic.student_expected_utility(sp, ev, em)
    u_tea = critic.teacher_expected_utility(
        sp, ev, em, enc["priv_opp_hands"][None, ...], enc["priv_opp_red"][None, ...], enc["priv_live_wall"][None, ...]
    )
    assert u_stu.shape == (1,) and u_tea.shape == (1,)
    assert bool(jnp.isfinite(u_stu[0])) and bool(jnp.isfinite(u_tea[0]))

    # Role 4: PFSP Gatekeeper (Phase 2)
    gk = PFSPGatekeeperInterface(loaded, greedy=True)
    act = int(gk.act(state, jax.random.PRNGKey(0)))
    assert bool(enc["legal_mask"][act])

    # Dimension 4 closed-loop self-play smoke test
    sp_m = evaluate_closed_loop_selfplay(
        loaded.config.model,
        loaded.ema_params,
        num_walls=1,
        max_steps_per_game=40,
        seed=0,
    )
    assert sp_m["sp_num_games"] == 4.0
    gate = check_pass_gates(sp_m, cfg=cfg.gate, include_selfplay=True)
    assert "dim4_selfplay" in gate["checks"]


def test_offline_online_parity_check():
    report = run_offline_online_parity_check(num_games=2, max_steps_per_game=60, seed=5)
    assert report.passed
    assert report.num_steps_checked > 20
    assert report.event_tokens_exact_match
    assert report.event_mask_exact_match
    assert report.legal_mask_exact_match


def test_selfplay_seat_rotation_preserves_relative_observation():
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    state = env.init(jax.random.PRNGKey(123))
    base = encode_public_obs(state)
    for shift in range(4):
        rotated = rotate_initial_state(state, jnp.int32(shift))
        assert bool(jnp.array_equal(state.legal_action_mask, rotated.legal_action_mask))
        enc = encode_public_obs(rotated)
        for key, value in base.items():
            got = enc[key]
            if value.dtype == jnp.bool_:
                assert bool(jnp.array_equal(value, got)), key
            else:
                assert np.allclose(
                    np.asarray(value, dtype=np.float32),
                    np.asarray(got, dtype=np.float32),
                    atol=2e-3,
                    rtol=0.0,
                ), key


def test_training_resume_matches_uninterrupted_run(tmp_path: Path):
    tr_shards = build_phase0_shards_from_rollout(
        tmp_path / "train",
        num_games=2,
        round_mode="single",
        max_steps_per_game=80,
        seed=10,
        game_id_offset=0,
        skip_unfinished=False,
    )
    va_shards = build_phase0_shards_from_rollout(
        tmp_path / "val",
        num_games=1,
        round_mode="single",
        max_steps_per_game=80,
        seed=20,
        game_id_offset=1000,
        skip_unfinished=False,
    )
    cfg = Phase0Config.tiny()
    cfg = replace(
        cfg,
        train=replace(
            cfg.train,
            batch_size=8,
            max_epochs=1.0,
            eval_every_epochs=1.0,
            prefetch=0,
        ),
    )

    full = train_phase0(
        cfg=cfg,
        train_shards=tr_shards,
        val_shards=va_shards,
        out_dir=tmp_path / "full",
        run_selfplay_gate=False,
        verbose=False,
    )
    partial = train_phase0(
        cfg=cfg,
        train_shards=tr_shards,
        val_shards=va_shards,
        out_dir=tmp_path / "resumed",
        run_selfplay_gate=False,
        verbose=False,
        stop_after_steps=1,
    )
    assert partial.total_steps == 1
    assert (tmp_path / "resumed" / "train_checkpoint.pkl").is_file()
    resumed = train_phase0(
        cfg=cfg,
        train_shards=tr_shards,
        val_shards=va_shards,
        out_dir=tmp_path / "resumed",
        run_selfplay_gate=False,
        verbose=False,
        resume=True,
    )

    assert resumed.total_steps == full.total_steps
    assert resumed.stopped_early == full.stopped_early
    assert resumed.bundle.best_step == full.bundle.best_step
    assert resumed.bundle.best_val_policy_nll == pytest.approx(
        full.bundle.best_val_policy_nll, rel=1e-6, abs=1e-6
    )
    assert len(resumed.history) == len(full.history)
    same_params = jax.tree_util.tree_all(
        jax.tree_util.tree_map(
            lambda a, b: np.allclose(np.asarray(a), np.asarray(b), atol=1e-6, rtol=1e-6),
            full.bundle.ema_params,
            resumed.bundle.ema_params,
        )
    )
    assert bool(same_params)

    changed_cfg = replace(cfg, train=replace(cfg.train, max_epochs=2.0))
    with pytest.raises(ValueError, match="different Phase0Config"):
        train_phase0(
            cfg=changed_cfg,
            train_shards=tr_shards,
            val_shards=va_shards,
            out_dir=tmp_path / "resumed",
            run_selfplay_gate=False,
            verbose=False,
            resume=True,
        )


def test_event_spatial_features_equivariance_and_on_device_val_parity(tmp_path: Path):
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    state = env.init(jax.random.PRNGKey(31))
    rng = jax.random.PRNGKey(32)
    for _ in range(25):
        rng, k_act, k_step = jax.random.split(rng, 3)
        state = env.step(state, mahjax.rule_based_player(state, k_act), k_step)
    enc = encode_full_phase0_step(state)
    batch_np = {k: np.asarray(v)[None, ...] for k, v in enc.items()}

    ev_sp_base = np.asarray(
        encode_event_spatial_features(
            jnp.asarray(batch_np["event_tokens"]),
            jnp.asarray(batch_np["event_mask"]),
        )
    )
    assert ev_sp_base.shape == (1, 34, EVENT_SPATIAL_CHANNELS)
    # At least one discard has happened, so tedashi/tsumogiri and last-event planes must be active.
    assert float(np.sum(ev_sp_base[..., :8])) > 0.0
    assert float(np.sum(ev_sp_base[..., 24:28])) == pytest.approx(1.0)

    for perm_idx in range(1, 6):
        pb = permute_phase0_batch_np(batch_np, perm_idx)
        ev_sp_perm = np.asarray(
            encode_event_spatial_features(
                jnp.asarray(pb["event_tokens"]),
                jnp.asarray(pb["event_mask"]),
            )
        )
        tile_map = np.asarray(PERM_TABLE_6[perm_idx])
        np.testing.assert_allclose(ev_sp_perm[0][tile_map], ev_sp_base[0], atol=1e-6, rtol=0.0)

    # On-device val_step_fn must match legacy host-NumPy forward_fn path.
    va_shards = build_phase0_shards_from_rollout(
        tmp_path / "val_parity",
        num_games=2,
        round_mode="single",
        max_steps_per_game=80,
        seed=40,
        game_id_offset=2000,
        skip_unfinished=False,
    )
    cfg = Phase0Config.tiny().model
    params = init_sovereign_next_params(jax.random.PRNGKey(41), cfg=cfg)
    m_legacy = evaluate_offline_val(
        cfg,
        params,
        va_shards,
        batch_size=13,
        prefetch=0,
        forward_fn=build_val_forward_fn(cfg),
    )
    m_device = evaluate_offline_val(
        cfg,
        params,
        va_shards,
        batch_size=13,
        prefetch=2,
        val_step_fn=build_val_step_fn(cfg),
    )
    for k, v_ref in m_legacy.items():
        v_got = m_device[k]
        if np.isnan(v_ref):
            assert np.isnan(v_got), f"metric {k}: expected nan, got {v_got}"
        else:
            assert v_got == pytest.approx(v_ref, rel=1e-4, abs=1e-4), f"metric {k}: {v_got} != {v_ref}"
