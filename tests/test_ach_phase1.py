"""Comprehensive CPU unit & integration tests for Sovereign-Next ACH Phase 1."""

from __future__ import annotations

import json
import pickle
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import mahjax
from ach.config import Phase0Config
from ach.data import build_phase0_shards_from_rollout
from ach.features import encode_full_phase0_step
from ach.interfaces import Phase0Bundle
from ach.model import SovereignNextNet, init_sovereign_next_params
from ach.phase1_config import NORMALIZED_7D_POINTS, MacroPhiConfig, Phase1Config
from ach.phase1_duplicate_eval import (
    build_or_load_duplicate_wall_pool,
    evaluate_duplicate_128x4,
    paired_wall_bootstrap,
)
from ach.phase1_macro_phi import (
    compute_multiclass_ece,
    encode_macro_features_from_shard_np,
    encode_macro_features_from_state,
    init_macro_phi_params,
    load_macro_phi,
    measure_macro_phi_permutation_error,
    train_macro_phi_from_shards,
)
from ach.phase1_notebook import Phase1RunConfig, show_phase1_report
from ach.phase1_rollout import (
    compute_4seat_sparse_gae,
    compute_simplex_td_lambda_targets,
    compute_simplex_td_lambda_targets_4seat,
    tag_deal_in_steps_4seat,
)
from ach.phase1_trainer import (
    PHASE1_TRAINABLE_MODULES,
    build_phase1_optimizer,
    check_phase1_pass_gates,
    classify_phase1_param_labels,
    load_phase1_ready_bundle,
    measure_frozen_param_drift,
    run_phase1_feature_parity_check,
    train_phase1,
)
from mahjong_rl.features.obs_2d import clean_auto_reset_state


# ---------------------------------------------------------------------------
# 1. MacroPhiNet: Shard-vs-State parity & exact player-permutation equivariance
# ---------------------------------------------------------------------------
def test_macro_phi_shard_state_parity_and_permutation_equivariance():
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto")
    rng = jax.random.PRNGKey(7)
    st = env.init(rng)

    # Step 10 times and verify exact parity between live State and shard feature extraction
    for i in range(10):
        clean_st = clean_auto_reset_state(st)
        enc = encode_full_phase0_step(clean_st)
        cp = int(clean_st.current_player)
        f_state = np.asarray(encode_macro_features_from_state(clean_st))[cp]  # (12,)
        f_shard = encode_macro_features_from_shard_np(
            np.asarray(enc["spatial_obs"])[None, ...],
            np.asarray([int(enc["round_num"])], dtype=np.int32),
        )[0]
        np.testing.assert_allclose(f_state, f_shard, atol=1e-6, rtol=0.0)
        rng, k_act, k_step = jax.random.split(rng, 3)
        act = mahjax.rule_based_player(clean_st, k_act)
        st = env.step(st, act, k_step)

    # Verify exact player-permutation equivariance (< 1e-5, far below 1e-3 gate)
    mp_cfg = MacroPhiConfig(hidden_dim=32, num_layers=2)
    params = init_macro_phi_params(jax.random.PRNGKey(123), cfg=mp_cfg)
    perm_err = measure_macro_phi_permutation_error(params, cfg=mp_cfg, num_tables=64, seed=9)
    assert perm_err < 1e-5, f"expected near-zero permutation equivariance error, got {perm_err}"

    # Verify ECE range
    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.8, 0.05, 0.05]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int32)
    ece = compute_multiclass_ece(probs, labels, n_bins=10)
    assert 0.0 <= ece <= 1.0


def test_macro_phi_train_and_save_roundtrip(tmp_path: Path):
    tr = build_phase0_shards_from_rollout(
        tmp_path / "tr", num_games=2, round_mode="single", max_steps_per_game=60, seed=1, skip_unfinished=False
    )
    va = build_phase0_shards_from_rollout(
        tmp_path / "va", num_games=1, round_mode="single", max_steps_per_game=60, seed=2, skip_unfinished=False
    )
    mp_cfg = MacroPhiConfig(
        hidden_dim=32,
        num_layers=2,
        batch_size=16,
        epochs=2,
        opening_min_rem_wall=0,
        max_train_samples=200,
        max_val_samples=100,
        allow_legacy_shards=True,
    )
    out_p = tmp_path / "macro_phi.pkl"
    params, metrics = train_macro_phi_from_shards(tr, va, cfg=mp_cfg, out_path=out_p, verbose=False)
    assert out_p.is_file()
    assert metrics["macro_phi_perm_err"] < 1e-5
    assert np.isfinite(metrics["macro_phi_val_ce"]) and metrics["macro_phi_val_ce"] > 0.0

    loaded_p, loaded_cfg, loaded_m = load_macro_phi(out_p)
    assert loaded_cfg == mp_cfg
    assert abs(loaded_m["macro_phi_val_ce"] - metrics["macro_phi_val_ce"]) < 1e-12
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(loaded_p)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=0.0)


# ---------------------------------------------------------------------------
# 2. Simplex TD(lambda) (1-seat spec & 4-seat aligned) + Sparse-Reward GAE
# ---------------------------------------------------------------------------
def test_simplex_td_lambda_invariants_and_boundaries():
    rng = np.random.default_rng(0)
    t_len, b_len = 8, 3
    tea = rng.dirichlet([1, 1, 1, 1], size=(t_len, b_len)).astype(np.float32)
    phi = rng.dirichlet([1, 1, 1, 1], size=(t_len, b_len)).astype(np.float32)
    last = rng.dirichlet([1, 1, 1, 1], size=(b_len,)).astype(np.float32)
    y_oh = np.eye(4, dtype=np.float32)[rng.integers(0, 4, size=(t_len, b_len))]
    done_han = np.zeros((t_len, b_len), dtype=bool)
    done_kyo = np.zeros((t_len, b_len), dtype=bool)
    done_han[5, 0] = True
    done_kyo[5, 0] = True
    done_kyo[2, 1] = True
    alpha = np.full((t_len, b_len), 0.30, dtype=np.float32)

    targets = np.asarray(
        compute_simplex_td_lambda_targets(
            jnp.asarray(tea),
            jnp.asarray(y_oh),
            jnp.asarray(phi),
            jnp.asarray(done_han),
            jnp.asarray(done_kyo),
            jnp.asarray(alpha),
            jnp.asarray(last),
            lambda_v=0.95,
        )
    )
    assert targets.shape == (t_len, b_len, 4)
    assert np.all(targets >= -1e-6)
    np.testing.assert_allclose(targets.sum(axis=-1), 1.0, atol=1e-5)
    # Exact terminal one-hot at done_hanchan
    np.testing.assert_allclose(targets[5, 0], y_oh[5, 0], atol=1e-6)
    # Exact Rao-Blackwell blend at done_kyoku
    expected_kyo = 0.70 * targets[3, 1] + 0.30 * phi[2, 1]
    np.testing.assert_allclose(targets[2, 1], expected_kyo, atol=1e-6)


def test_simplex_td_lambda_4seat_no_cross_seat_or_self_leakage():
    # Single env: seat 0 acts at t=0, t=2; seat 1 acts at t=1; hanchan ends at t=2!
    t_len, e_len = 3, 1
    cp = jnp.array([[0], [1], [0]], dtype=jnp.int32)
    tea = jnp.array(
        [
            [[0.1, 0.2, 0.3, 0.4]],  # t=0 seat 0
            [[0.4, 0.3, 0.2, 0.1]],  # t=1 seat 1
            [[0.25, 0.25, 0.25, 0.25]],  # t=2 seat 0
        ],
        dtype=jnp.float32,
    )
    # At t=2 done_hanchan: seat 0 -> rank 0, seat 1 -> rank 3, seat 2 -> rank 1, seat 3 -> rank 2
    fr = np.zeros((t_len, e_len, 4, 4), dtype=np.float32)
    fr[2, 0, 0, 0] = 1.0
    fr[2, 0, 1, 3] = 1.0
    fr[2, 0, 2, 1] = 1.0
    fr[2, 0, 3, 2] = 1.0

    phi = np.full((t_len, e_len, 4, 4), 0.25, dtype=np.float32)
    done_han = jnp.array([[False], [False], [True]])
    done_kyo = jnp.array([[False], [False], [True]])
    alpha = jnp.full((t_len, e_len), 0.30, dtype=jnp.float32)
    last_all = jnp.full((e_len, 4, 4), 0.25, dtype=jnp.float32)

    lam = 0.90
    targets = np.asarray(
        compute_simplex_td_lambda_targets_4seat(
            tea, cp, jnp.asarray(fr), jnp.asarray(phi), done_han, done_kyo, alpha, last_all, lambda_v=lam
        )
    )
    # Strictly inside Delta^4
    np.testing.assert_allclose(targets.sum(axis=-1), 1.0, atol=1e-6)
    # t=2 (seat 0, done_hanchan): exact terminal rank 0 one-hot
    np.testing.assert_allclose(targets[2, 0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    # t=1 (seat 1, last turn before hanchan end): exact seat 1 terminal rank 3 one-hot (NOT seat 0's!)
    np.testing.assert_allclose(targets[1, 0], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    # t=0 (seat 0): (1 - lam) * tea[2] + lam * target[2], zero self-leakage from tea[0] & zero seat 1 leakage!
    expected_t0 = (1.0 - lam) * np.array([0.25, 0.25, 0.25, 0.25]) + lam * np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(targets[0, 0], expected_t0, atol=1e-6)


def test_4seat_sparse_gae_exact_telescoping_and_deal_in_tagging():
    # Single env: seat 0 acts at t=0 (V=0.2), t=2 (V=0.5); seat 1 acts at t=1 (V=-0.1) and ends hanchan at t=3 (V=0.3).
    cp = jnp.array([[0], [1], [0], [1]], dtype=jnp.int32)
    v_stu = jnp.array([[0.2], [-0.1], [0.5], [0.3]], dtype=jnp.float32)
    fr = np.zeros((4, 1, 4, 4), dtype=np.float32)
    # At t=3: seat 0 finishes 1st (+1.0), seat 1 finishes 4th (-1.5)
    fr[3, 0, 0, 0] = 1.0
    fr[3, 0, 1, 3] = 1.0
    fr[3, 0, 2, 1] = 1.0
    fr[3, 0, 3, 2] = 1.0
    done_han = jnp.array([[False], [False], [False], [True]])
    last_v = jnp.zeros((1, 4), dtype=jnp.float32)

    # With gamma=1.0, gae_lambda=1.0: adv_t MUST telescope to exact (R_seat - V_t) with ZERO double counting!
    adv, ret = compute_4seat_sparse_gae(
        v_stu, cp, jnp.asarray(fr), done_han, last_v, gamma=1.0, gae_lambda=1.0, rank_points=NORMALIZED_7D_POINTS
    )
    adv_np = np.asarray(adv)[:, 0]
    ret_np = np.asarray(ret)[:, 0]
    np.testing.assert_allclose(ret_np, [1.0, -1.5, 1.0, -1.5], atol=1e-6)
    np.testing.assert_allclose(adv_np, [1.0 - 0.2, -1.5 - (-0.1), 1.0 - 0.5, -1.5 - 0.3], atol=1e-6)

    # Test deal-in backward attribution: seat 1 RONs seat 0 at t=3 -> seat 0's last discard (t=2) is tagged!
    di_seat = jnp.array([[-1], [-1], [-1], [0]], dtype=jnp.int32)
    is_di = np.asarray(tag_deal_in_steps_4seat(cp, di_seat, done_han))[:, 0]
    assert list(is_di) == [False, False, True, False]


# ---------------------------------------------------------------------------
# 3. Frozen-backbone zero-bit drift & multi_transform optimizer isolation
# ---------------------------------------------------------------------------
def test_freeze_backbone_zero_bit_drift():
    p0_cfg = Phase0Config.tiny()
    p1_cfg = Phase1Config.tiny()
    params = init_sovereign_next_params(jax.random.PRNGKey(0), cfg=p0_cfg.model)
    labels = classify_phase1_param_labels(params)
    # Confirm critic vs frozen partition covers all expected modules
    for mod in PHASE1_TRAINABLE_MODULES:
        assert mod in params["params"], f"missing expected trainable module {mod}"
    assert labels["params"]["policy_discard"]["kernel"] == "frozen"
    assert labels["params"]["fusion_fc1"]["kernel"] == "frozen"
    assert labels["params"]["LayerNorm_0"]["scale"] == "frozen"
    assert labels["params"]["LayerNorm_5"]["scale"] == "critic"
    assert all(v == "critic" for v in jax.tree_util.tree_leaves(labels["params"]["priv_encoder"]))

    tx, _ = build_phase1_optimizer(params, p1_cfg.warmup)
    opt_state = tx.init(params)
    model = SovereignNextNet(cfg=p0_cfg.model)

    sp = jnp.ones((4, 34, 104), dtype=jnp.float32) * 0.1
    ev = jnp.zeros((4, 120, 6), dtype=jnp.int8)
    em = jnp.ones((4, 120), dtype=jnp.bool_)
    oh = jnp.zeros((4, 3, 34, 4), dtype=jnp.float32)
    or_ = jnp.zeros((4, 3, 34, 1), dtype=jnp.float32)
    lw = jnp.zeros((4, 34, 4), dtype=jnp.float32)
    targ = jnp.full((4, 4), 0.25, dtype=jnp.float32)
    tenpai = jnp.zeros((4, 3), dtype=jnp.uint8)

    from ach.phase1_trainer import compute_phase1_critic_loss

    def _loss(p):
        out = model.apply(
            p,
            spatial_obs=sp,
            event_tokens=ev,
            event_mask=em,
            priv_opp_hands=oh,
            priv_opp_red=or_,
            priv_live_wall=lw,
            freeze_backbone=True,
        )
        loss, _ = compute_phase1_critic_loss(out, targ, tenpai, p1_cfg.warmup)
        return loss

    grads = jax.grad(_loss)(params)
    # Check mathematically zero gradient on frozen backbone/policy/belief
    for leaf_g, lbl in zip(jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(labels)):
        if lbl == "frozen":
            assert float(jnp.max(jnp.abs(leaf_g))) == 0.0

    # Take 2 optimizer steps and confirm zero-bit drift on frozen leaves + non-zero update on critic leaves
    cur_p = params
    for _ in range(2):
        g = jax.grad(_loss)(cur_p)
        u, opt_state = tx.update(g, opt_state, cur_p)
        cur_p = optax.apply_updates(cur_p, u)

    drift = measure_frozen_param_drift(params, cur_p)
    assert drift["policy_max_drift"] == 0.0
    assert drift["critic_max_delta"] > 0.0


# ---------------------------------------------------------------------------
# 4. Persisted wall pool, 128x4 Duplicate Eval & wall-level bootstrap
# ---------------------------------------------------------------------------
def test_duplicate_wall_pool_and_tiny_eval(tmp_path: Path):
    pool_path = tmp_path / "wall_pool_2x8.npz"
    p1 = build_or_load_duplicate_wall_pool(pool_path, num_walls=2, max_kyokus_per_wall=8, seed=20260401)
    p2 = build_or_load_duplicate_wall_pool(pool_path, num_walls=2, max_kyokus_per_wall=8, seed=999999)
    # Reloaded pool must match persisted keys bit-identically (ignoring new seed when file matches)
    np.testing.assert_array_equal(p1["wall_init_keys"], p2["wall_init_keys"])
    np.testing.assert_array_equal(p1["kyoku_keys"], p2["kyoku_keys"])

    boot = paired_wall_bootstrap(np.array([10.0, 20.0, 30.0, 40.0]), num_samples=500, seed=0)
    assert abs(boot["mean"] - 25.0) < 1e-9
    assert boot["ci_low"] < boot["mean"] < boot["ci_high"]
    assert boot["prob_pos"] == 1.0

    p0_cfg = Phase0Config.tiny()
    p1_cfg = Phase1Config.tiny()
    params = init_sovereign_next_params(jax.random.PRNGKey(0), cfg=p0_cfg.model)
    metrics = evaluate_duplicate_128x4(
        model_cfg=p0_cfg.model,
        cand_params=params,
        base_params=params,
        dup_cfg=p1_cfg.dup_eval,
        wall_pool=p1,
        single_policy=True,
        verbose=False,
    )
    assert metrics["dup_num_walls"] == 2.0
    assert metrics["dup_total_games"] == 8.0
    assert metrics["dup_timed_out_games"] == 8
    assert metrics["dup_valid"] == 0
    assert np.isnan(metrics["dup_pt_mean"])
    assert np.isnan(metrics["dup_se_dup"])


# ---------------------------------------------------------------------------
# 5. End-to-end tiny Phase 1 run, resume, gate report & Colab notebook JSON
# ---------------------------------------------------------------------------
def test_phase1_end_to_end_tiny_and_resume(tmp_path: Path):
    # 1. Parity check passes with <= 1e-5
    parity = run_phase1_feature_parity_check(num_envs=2, num_steps=4, seed=0, verbose=False)
    assert parity["parity_max_abs_err"] <= 1e-5
    assert parity["parity_masks_exact"] == 1.0

    # 2. Create tiny frozen Phase 0 bundle + synthetic shards
    p0_cfg = Phase0Config.tiny()
    p0_params = init_sovereign_next_params(jax.random.PRNGKey(0), cfg=p0_cfg.model)
    p0_bundle_dir = tmp_path / "phase0_bundle"
    p0_bundle = Phase0Bundle(
        config=p0_cfg,
        ema_params=p0_params,
        optimal_temperature=0.96,
        best_val_policy_nll=0.5,
        best_step=10,
        gate_passed=True,
    )
    p0_bundle.save(p0_bundle_dir)
    loaded_p0 = Phase0Bundle.load(p0_bundle_dir)

    tr_shards = build_phase0_shards_from_rollout(
        tmp_path / "shards" / "train",
        num_games=2,
        round_mode="single",
        max_steps_per_game=60,
        seed=11,
        skip_unfinished=False,
    )
    va_shards = build_phase0_shards_from_rollout(
        tmp_path / "shards" / "val",
        num_games=1,
        round_mode="single",
        max_steps_per_game=60,
        seed=12,
        skip_unfinished=False,
    )

    p1_cfg = Phase1Config.tiny()
    out_dir = tmp_path / "phase1_out" / "phase1_bundle"
    res = train_phase1(
        phase0_bundle=loaded_p0,
        train_shards=tr_shards,
        val_shards=va_shards,
        out_dir=out_dir,
        cfg=p1_cfg,
        run_dup_eval=True,
        resume=True,
        verbose=False,
    )
    assert res.ready_bundle_path.is_file()
    assert res.manifest_path.is_file()
    assert (out_dir / "candidate_params.msgpack").is_file()
    assert not (out_dir / "ema_params.msgpack").exists()
    assert not (out_dir / "phase1_ready.pkl").exists()
    assert res.gate_report["gate_passed"] is False
    assert (out_dir / "macro_phi.pkl").is_file()
    assert (out_dir / "phase1_checkpoint.pkl").is_file()
    assert res.metrics["policy_max_drift"] == 0.0
    assert res.metrics["policy_logit_max_drift"] == 0.0
    assert res.metrics["critic_max_delta"] > 0.0
    assert len(res.history) == p1_cfg.warmup.num_updates

    # Reload phase1_ready.pkl
    with pytest.raises(ValueError, match="validated"):
        load_phase1_ready_bundle(res.ready_bundle_path)
    with res.ready_bundle_path.open("rb") as f:
        ready = pickle.load(f)
    assert ready["format_version"] == 2
    assert abs(ready["phase0_optimal_temperature"] - 0.96) < 1e-6

    with (out_dir / "phase1_checkpoint.pkl").open("rb") as f:
        checkpoint = pickle.load(f)
    assert checkpoint["format_version"] == 3
    assert {"env_state", "rollout_rng", "train_rng", "signature"} <= checkpoint.keys()

    # Resume when already at num_updates should reuse macro_phi & checkpoint without error
    res2 = train_phase1(
        phase0_bundle=loaded_p0,
        train_shards=[],  # not needed because macro_phi.pkl is cached!
        val_shards=[],
        out_dir=out_dir,
        cfg=p1_cfg,
        run_dup_eval=False,
        resume=True,
        verbose=False,
    )
    assert len(res2.history) == p1_cfg.warmup.num_updates
    assert res2.metrics["policy_max_drift"] == 0.0

    # Interrupt after the first update without changing the optimizer schedule;
    # resumed parameters and stochastic environment must match uninterrupted.
    split_dir = tmp_path / "split_run"
    train_phase1(
        loaded_p0,
        tr_shards,
        va_shards,
        split_dir,
        cfg=p1_cfg,
        run_dup_eval=False,
        resume=False,
        verbose=False,
        stop_after_updates=1,
    )
    resumed = train_phase1(loaded_p0, [], [], split_dir, cfg=p1_cfg, run_dup_eval=False, resume=True, verbose=False)
    for expected, actual in zip(jax.tree_util.tree_leaves(res.params), jax.tree_util.tree_leaves(resumed.params)):
        np.testing.assert_array_equal(expected, actual)
    with (split_dir / "phase1_checkpoint.pkl").open("rb") as f:
        split_checkpoint = pickle.load(f)
    for name in ("env_state", "rollout_rng", "train_rng", "opt_state"):
        for expected, actual in zip(
            jax.tree_util.tree_leaves(checkpoint[name]), jax.tree_util.tree_leaves(split_checkpoint[name])
        ):
            np.testing.assert_array_equal(expected, actual)

    # Notebook report renderer works cleanly
    nb_cfg = Phase1RunConfig(
        phase0_bundle_dir=p0_bundle_dir,
        shard_dir=tmp_path / "shards",
        out_dir=tmp_path / "phase1_out",
        fail_on_gate=False,
    )
    manifest = show_phase1_report(nb_cfg)
    assert "gate_report" in manifest


def test_phase1_pass_gate_logic_and_notebook_structure():
    gate_cfg = Phase1Config().gate
    perfect = {
        "parity_max_abs_err": 0.0,
        "parity_masks_exact": 1.0,
        "rollout_sps": 5200.0,
        "swap_overhead_frac": 0.01,
        "dup_pt_mean": 0.4,
        "dup_avg_rank": 2.495,
        "dup_se_dup": 3.5,
        "dup_elapsed_sec": 42.0,
        "macro_phi_val_ce": 1.02,
        "macro_phi_south4_ce": 0.58,
        "macro_phi_ece": 0.008,
        "macro_phi_perm_err": 1e-6,
        "val_student_rank_ce": 1.12,
        "val_teacher_advantage": 0.025,
        "val_student_mean_bias": 0.6,
        "val_student_cal_slope": 0.98,
        "policy_max_drift": 0.0,
        "policy_logit_max_drift": 0.0,
        "gae_adv_mean": 0.003,
        "gae_adv_std": 0.24,
        "gae_win_corr": 0.18,
        "gae_deal_in_corr": -0.22,
    }
    perfect.update(
        {
            "production_run": 1,
            "phase0_gate_passed": 1,
            "parity_real_replay": 1,
            "parity_games_checked": 100,
            "parity_steps_checked": 50000,
            "parity_private_exact": 1,
            "swap_recompiles": 0,
            "rollout_num_envs": 64,
            "dup_valid": 1,
            "dup_num_walls": 128,
            "dup_finished_games": 512,
            "dup_timed_out_games": 0,
            "dup_truncated_games": 0,
            "dup_wall_mismatches": 0,
            "dup_coupled_pt_abs": 0,
            "dup_coupled_rank_err": 0,
            "dup_null_z": 0.2,
            "macro_phi_source_backed": 1,
            "macro_phi_south4_samples": 1000,
            "macro_online_residual": 0.01,
            "macro_cross_game_brier_regression": -0.01,
            "macro_cross_game_pairs": 256,
            "val_completed_hanchans": 128,
            "val_timed_out_games": 0,
            "val_truncated_games": 0,
            "val_south4_steps": 10000,
            "val_student_south4_ce": 0.65,
            "val_teacher_rank_ce": 1.10,
            "val_teacher_rank_r2": 0.3,
            "val_student_rank_r2": 0.25,
            "val_student_ece": 0.01,
            "student_ce_improvement": 0.02,
            "student_ce_improvement_ci_low": 0.005,
            "teacher_ce_improvement": 0.02,
            "critic_max_delta": 0.001,
            "gae_num_win_steps": 1000,
            "gae_num_deal_in_steps": 600,
        }
    )
    rep = check_phase1_pass_gates(perfect, gate_cfg)
    assert rep["gate_passed"] is True
    assert rep["failed_checks"] == []

    # Violating zero-bit policy drift must fail gate immediately
    broken = dict(perfect, policy_max_drift=1e-7)
    rep_bad = check_phase1_pass_gates(broken, gate_cfg)
    assert rep_bad["gate_passed"] is False
    assert "policy_max_drift" in rep_bad["failed_checks"]

    for changes in (
        {"dup_num_walls": 1, "dup_finished_games": 4},
        {"dup_timed_out_games": 512},
        {"dup_wall_mismatches": 1},
        {"parity_real_replay": 0},
        {"parity_private_exact": 0},
        {"val_completed_hanchans": 1},
        {"val_teacher_rank_r2": -100},
        {"student_ce_improvement": -0.01},
        {"student_ce_improvement_ci_low": -0.01},
        {"macro_phi_val_ce": 1.14},
        {"macro_phi_south4_ce": 0.71},
        {"macro_phi_ece": 0.02},
    ):
        assert not check_phase1_pass_gates(dict(perfect, **changes), gate_cfg)["gate_passed"]
    assert check_phase1_pass_gates(dict(perfect, dup_se_dup=0.01), gate_cfg)["gate_passed"]
    assert not check_phase1_pass_gates(perfect, Phase1Config.tiny().gate)["gate_passed"]
    assert not check_phase1_pass_gates({}, gate_cfg)["gate_passed"]

    # Validate Colab notebook JSON & thin in-kernel flow
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "ach_phase1_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "train_phase1_pipeline" in code_src
    assert "restore_phase1_inputs" in code_src
    assert "show_phase1_report" in code_src
    assert "plot_phase1_history" in code_src
    # Confirm notebook does NOT invoke training via subprocess!
    assert "run_phase1" not in code_src


def test_macro_phi_preserves_dealer_opportunities_and_tie_order():
    from ach.phase1_macro_phi import encode_macro_features_from_table

    iw = jnp.arange(4)
    x = encode_macro_features_from_table(jnp.array([300, 250, 200, 250]), 5, 0, 0, 1, iw)
    y = encode_macro_features_from_table(jnp.array([300, 250, 250, 200]), 5, 0, 0, 1, iw)
    assert not np.array_equal(x[0], y[0])
    tied = encode_macro_features_from_table(jnp.full(4, 250), 0, 0, 0, 0, iw)
    assert len(np.unique(np.asarray(tied), axis=0)) == 4


def test_duplicate_long_hanchan_keys_do_not_repeat():
    from ach.phase1_duplicate_eval import duplicate_round_keys, generate_duplicate_wall_pool

    pool = generate_duplicate_wall_pool(1, 2)
    roots = jnp.repeat(pool["wall_init_keys"], 4, axis=0)
    keys = jnp.repeat(pool["kyoku_keys"], 4, axis=0)
    for idx in (0, 1, 2, 24, 100):
        result = duplicate_round_keys(roots, keys, jnp.full(4, idx))
        np.testing.assert_array_equal(result, np.repeat(np.asarray(result[:1]), 4, axis=0))
    a = duplicate_round_keys(roots, keys, jnp.full(4, 2))
    b = duplicate_round_keys(roots, keys, jnp.full(4, 3))
    assert not np.array_equal(a, b)
    assert pool["wall_decks"].shape == (1, 2, 136)


def test_phase1_invalid_configuration_rejected():
    with pytest.raises(ValueError, match="temperature"):
        replace(Phase1Config(), rollout=replace(Phase1Config().rollout, temperature=0.0))
    with pytest.raises(ValueError, match="weights"):
        replace(Phase1Config(), warmup=replace(Phase1Config().warmup, alpha_rb_east=1.1))


def test_ready_loader_rejects_failed_or_modified_evidence(tmp_path):
    from dataclasses import asdict

    from ach.phase1_trainer import _params_digest

    payload = {"format_version": 2, "gate_passed": False}
    path = tmp_path / "ready.pkl"
    path.write_bytes(pickle.dumps(payload))
    with pytest.raises(ValueError, match="validated"):
        load_phase1_ready_bundle(path)
    payload.update(
        gate_passed=True,
        params={"x": np.ones(1)},
        metrics={},
        phase1_config=asdict(Phase1Config()),
        params_digest=_params_digest({"x": np.zeros(1)}),
    )
    path.write_bytes(pickle.dumps(payload))
    with pytest.raises(ValueError, match="evidence"):
        load_phase1_ready_bundle(path)


def test_duplicate_complete_coupled_games_and_overflow(tmp_path):
    cfg = replace(
        Phase1Config.tiny().dup_eval,
        num_walls=1,
        chunk_walls=1,
        max_kyokus_per_wall=2,
        max_steps_per_game=6000,
        common_play_keys=True,
    )
    model_cfg = Phase0Config.tiny().model
    params = init_sovereign_next_params(jax.random.PRNGKey(0), model_cfg)
    metrics = evaluate_duplicate_128x4(
        model_cfg, params, params, cfg, wall_pool_path=tmp_path / "walls.npz", verbose=False
    )
    assert metrics["dup_valid"] == 1
    assert metrics["dup_finished_games"] == 4
    assert metrics["dup_wall_mismatches"] == 0
    assert metrics["dup_timed_out_games"] == 0
    assert metrics["dup_overflow_rounds"] > 0
    assert metrics["dup_pt_mean"] == 0
    assert metrics["dup_avg_rank"] == 2.5


def test_rollout_bootstraps_all_seats_without_macro_tail():
    from ach.phase1_rollout import build_phase1_selfplay_rollout_fn

    cfg = Phase1Config.tiny()
    model_cfg = Phase0Config.tiny().model
    params = init_sovereign_next_params(jax.random.PRNGKey(5), model_cfg)
    macro_a = init_macro_phi_params(jax.random.PRNGKey(6), cfg.macro_phi)
    macro_b = init_macro_phi_params(jax.random.PRNGKey(7), cfg.macro_phi)
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto", auto_skip_forced=True)
    states = jax.jit(jax.vmap(env.init))(jax.random.split(jax.random.PRNGKey(8), 4))
    rollout = build_phase1_selfplay_rollout_fn(model_cfg, cfg.rollout, cfg.macro_phi)
    _, _, a = rollout(states, jax.random.PRNGKey(9), params, macro_a)
    _, _, b = rollout(states, jax.random.PRNGKey(9), params, macro_b)
    direct = build_phase1_selfplay_rollout_fn(model_cfg, replace(cfg.rollout, defer_teacher=False), cfg.macro_phi)
    _, _, original = direct(states, jax.random.PRNGKey(9), params, macro_a)
    np.testing.assert_array_equal(a["action"], original["action"])
    np.testing.assert_array_equal(a["opp_tenpai"], original["opp_tenpai"])
    np.testing.assert_allclose(a["teacher_prob"], original["teacher_prob"], atol=2e-6, rtol=1e-5)
    assert bool(a["bootstrap_valid"])
    for head in ("teacher", "student"):
        np.testing.assert_array_equal(a[f"last_{head}_prob_all"], b[f"last_{head}_prob_all"])
        np.testing.assert_allclose(np.asarray(a[f"last_{head}_prob_all"]).sum(axis=-1), 1, atol=1e-6)
    assert a["last_teacher_prob_all"].shape == (4, 4, 4)
    # The trajectory-capable opponent API uses dynamic PyTrees and retains logp.
    mixed = build_phase1_selfplay_rollout_fn(model_cfg, cfg.rollout, cfg.macro_phi, with_opponents=True)
    _, _, c = mixed(states, jax.random.PRNGKey(9), params, macro_a, params, jnp.arange(4))
    np.testing.assert_array_equal(a["action"], c["action"])
    cache_size = mixed._cache_size()
    altered = jax.tree_util.tree_map(lambda x: x * jnp.float32(0.999), params)
    _, _, changed = mixed(states, jax.random.PRNGKey(9), params, macro_a, altered, jnp.arange(4))
    jax.block_until_ready(changed["logp"])
    assert mixed._cache_size() == cache_size


def test_full_validation_holds_completed_lanes():
    from ach import phase1_trainer as trainer

    cfg = Phase1Config.tiny()
    cfg = replace(cfg, warmup=replace(cfg.warmup, val_num_games=4, val_max_steps=4096, val_rollout_steps=256))
    model_cfg = Phase0Config.tiny().model
    params = init_sovereign_next_params(jax.random.PRNGKey(10), model_cfg)
    macro = init_macro_phi_params(jax.random.PRNGKey(11), cfg.macro_phi)
    rollout = trainer.collect_complete_validation(model_cfg, params, macro, cfg.macro_phi, cfg)
    assert rollout["timed_out_games"] == 0
    assert np.all(np.asarray(rollout["done_hanchan"]).sum(axis=0) == 1)
    assert not np.any(rollout["truncated"])
    rank, completed = trainer._propagate_online_final_ranks_4seat(
        rollout["current_player"], rollout["final_rank_all_oh"], rollout["done_hanchan"]
    )
    assert np.all(completed[rollout["valid_step"]])
    assert np.all((rank[rollout["valid_step"]] >= 0) & (rank[rollout["valid_step"]] < 4))
    before_valid = rollout["valid_step"].copy()
    trainer.evaluate_online_dual_critic_and_gae(model_cfg, params, params, rollout, cfg.warmup)
    np.testing.assert_array_equal(rollout["valid_step"], before_valid)
    metrics = trainer.compare_critic_validation(rollout, rollout, macro, cfg.macro_phi)
    assert metrics["student_ce_improvement"] == 0
    assert metrics["teacher_ce_improvement"] == 0


def test_sparse_gae_skips_forced_values_but_keeps_terminal_reward():
    # Seat 0 chooses at t=0, then takes a forced move at t=1 when the
    # hanchan ends. The forced-state estimate must not affect t=0's GAE.
    cp = jnp.array([[0], [0]], jnp.int32)
    final = jnp.zeros((2, 1, 4, 4)).at[1, 0].set(jnp.eye(4))
    done = jnp.array([[False], [True]])
    values = jnp.array([[0.2], [99.0]])
    mask = jnp.array([[True], [False]])
    adv, _ = compute_4seat_sparse_gae(values, cp, final, done, jnp.zeros((1, 4)), gae_lambda=0.96, decision_mask=mask)
    np.testing.assert_allclose(adv[0, 0], 0.8, atol=1e-6)


def test_frozen_drift_rejects_nonfinite_and_bit_changes():
    params = {"params": {"policy": {"x": np.array([0.0], np.float32)}}}
    negative_zero = {"params": {"policy": {"x": np.array([-0.0], np.float32)}}}
    assert measure_frozen_param_drift(params, negative_zero)["policy_max_drift"] > 0
    bad = {"params": {"policy": {"x": np.array([np.nan], np.float32)}}}
    assert measure_frozen_param_drift(params, bad)["policy_max_drift"] == float("inf")


def test_macro_phi_selection_calibration_and_exact_south4(tmp_path):
    from ach.phase1_macro_phi import encode_macro_features_from_table

    def source(path, game_ids, rounds):
        xs, ys, rs, gs = [], [], [], []
        for gid in game_ids:
            for rn in rounds:
                feats = encode_macro_features_from_table(
                    jnp.array([400, 300, 200, 100]), rn, 0, 0, rn % 4, jnp.arange(4)
                )
                xs.append(np.asarray(feats))
                ys.append(np.arange(4))
                rs.append(np.full(4, rn))
                gs.append(np.full(4, gid))
        np.savez(
            path,
            features=np.concatenate(xs),
            final_rank=np.concatenate(ys),
            round_num=np.concatenate(rs),
            game_id=np.concatenate(gs),
        )

    tr, va = tmp_path / "tr.npz", tmp_path / "va.npz"
    source(tr, range(20), [0, 7, 8])
    source(va, range(100, 104), [7, 8])
    cfg = MacroPhiConfig(hidden_dim=16, num_layers=2, batch_size=16, epochs=3, min_epochs=1)
    dst = tmp_path / "macro_phi.pkl"
    params, metrics = train_macro_phi_from_shards([tr], [va], cfg, out_path=dst, verbose=False)
    assert metrics["macro_phi_south4_samples"] == 16
    assert metrics["macro_phi_extension_samples"] == 16
    assert metrics["macro_phi_selection_samples"] == 12
    assert metrics["macro_phi_calibration_samples"] == 12
    assert metrics["macro_phi_train_samples"] == 216
    assert metrics["macro_phi_epochs_completed"] == 3
    assert 1 <= metrics["macro_phi_best_epoch"] <= 3
    history = json.loads(dst.with_name("macro_phi_history.json").read_text())
    assert len(history) == 3 and "selection_ce" in history[-1]
    # Altering the final validation labels cannot change fitting, selected
    # weights, best epoch or temperature (all use training-game subsets only).
    arrays = dict(np.load(va))
    arrays["final_rank"] = 3 - arrays["final_rank"]
    np.savez(va, **arrays)
    other, other_metrics = train_macro_phi_from_shards([tr], [va], cfg, verbose=False)
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(other)):
        np.testing.assert_array_equal(a, b)
    assert metrics["macro_phi_best_epoch"] == other_metrics["macro_phi_best_epoch"]
    # A version 2 cache must not silently restore into a different network.
    payload = pickle.loads(dst.read_bytes())
    payload["format_version"] = 2
    dst.write_bytes(pickle.dumps(payload))
    with pytest.raises(ValueError, match="Stale MacroPhi"):
        load_macro_phi(dst)


def test_macro_cache_upgrade_only_before_critic_updates(tmp_path, monkeypatch):
    from dataclasses import asdict

    import ach.phase1_trainer as trainer

    cfg = Phase1Config.tiny()
    p0 = Phase0Bundle(config=Phase0Config.tiny(), ema_params={"params": {"policy": jnp.zeros(1)}}, gate_passed=True)
    macro = init_macro_phi_params(jax.random.PRNGKey(15), cfg.macro_phi)
    out = tmp_path / "out"
    out.mkdir()
    (out / "macro_phi.pkl").write_bytes(pickle.dumps({"format_version": 2}))
    (out / "macro_phi_provenance.json").write_text(json.dumps({"config": {"architecture_version": 2}}))
    calls = []
    monkeypatch.setattr(trainer, "run_phase1_feature_parity_check", lambda **kwargs: {})

    def rebuild(**kwargs):
        calls.append("rebuild")
        return macro, {}

    def end_after_macro(**kwargs):
        raise RuntimeError("reached rollout")

    monkeypatch.setattr(trainer, "train_macro_phi_from_shards", rebuild)
    monkeypatch.setattr(trainer, "tune_phase1_rollout", end_after_macro)
    with pytest.raises(RuntimeError, match="reached rollout"):
        trainer.train_phase1(p0, [], [], out, cfg, run_dup_eval=False, verbose=False)
    assert calls == ["rebuild"]
    assert json.loads((out / "macro_phi_provenance.json").read_text())["config"] == asdict(cfg.macro_phi)
    (out / "phase1_checkpoint.pkl").write_bytes(pickle.dumps({"format_version": 3}))
    with pytest.raises(ValueError, match="changed after critic updates"):
        trainer.train_phase1(p0, [], [], out, cfg, run_dup_eval=False, verbose=False)
    assert calls == ["rebuild"]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_cached_critics_match_full_forward_and_gradients(dtype):
    cfg = replace(Phase0Config.tiny().model, compute_dtype=dtype)
    model = SovereignNextNet(cfg)
    params = init_sovereign_next_params(jax.random.PRNGKey(72), cfg)
    inputs = dict(
        spatial_obs=jax.random.normal(jax.random.PRNGKey(73), (2, 34, 104)),
        event_tokens=jnp.zeros((2, 120, 6), jnp.int8),
        event_mask=jnp.ones((2, 120), bool),
        priv_opp_hands=jnp.ones((2, 3, 34, 4)),
        priv_opp_red=jnp.zeros((2, 3, 34, 1)),
        priv_live_wall=jnp.ones((2, 34, 4)),
    )
    out = model.apply(params, **inputs, return_critic_cache=True, freeze_backbone=True)
    policy = model.apply(
        params, **{k: inputs[k] for k in ("spatial_obs", "event_tokens", "event_mask")}, policy_and_backbone_only=True
    )
    np.testing.assert_array_equal(policy["policy_logits"], out["policy_logits"])
    public = model.apply(
        params, h_pub=policy["h_pub"], h_spatial=policy["critic_h_spatial"], method=model.public_critic_from_backbone
    )
    for key in ("belief_logits", "tenpai_logits", "student_rank_logits", "critic_student_input"):
        np.testing.assert_allclose(public[key], out[key], atol=2e-6, rtol=1e-6)
    cache = dict(
        student_input=out["critic_student_input"],
        h_pub=out["h_pub"],
        h_spatial=out["critic_h_spatial"],
        public_spatial=out["critic_public_spatial"],
        **{k: inputs[k] for k in ("priv_opp_hands", "priv_opp_red", "priv_live_wall")},
    )
    cached = model.apply(params, **cache, method=model.critic_from_cache)
    for key in cached:
        np.testing.assert_allclose(cached[key], out[key], atol=2e-6, rtol=1e-6)

    def loss(p, use_cache):
        z = (
            model.apply(p, **cache, method=model.critic_from_cache)
            if use_cache
            else model.apply(p, **inputs, freeze_backbone=True)
        )
        return jnp.sum(jax.nn.log_softmax(z["student_rank_logits"])[..., 0]) + jnp.sum(
            jax.nn.log_softmax(z["teacher_rank_logits"])[..., 0]
        )

    a, b = jax.grad(loss)(params, True), jax.grad(loss)(params, False)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_allclose(x, y, atol=3e-5, rtol=3e-4)


def test_complete_targets_have_true_terminal_signal_and_mask_padding():
    from ach.phase1_targets import CRITIC_CACHE_KEYS, CriticReservoir, complete_rank_labels, complete_value_targets

    cp = np.array([[0], [1], [0], [0]], np.int8)
    oh = np.tile(np.eye(4, dtype=np.uint8)[None, None], (4, 1, 1, 1))
    traj = dict(
        current_player=cp,
        done_hanchan=np.array([[0], [0], [1], [0]], bool),
        valid_step=np.array([[1], [1], [1], [0]], bool),
        nontrivial=np.ones((4, 1), bool),
        done_kyoku=np.array([[0], [1], [1], [0]], bool),
        round_num=np.zeros((4, 1), np.int8),
        macro_phi_all=np.full((4, 1, 4, 4), 0.25, np.float32),
        final_rank_all_oh=oh,
        timed_out_games=0,
        truncated=np.zeros((4, 1), bool),
    )
    labels, valid = complete_rank_labels(traj)
    targets = complete_value_targets(traj, alpha_scale=0, terminal_weight=0.75)
    np.testing.assert_array_equal(targets[:3], np.eye(4)[[0, 1, 0]][:, None])
    blend = complete_value_targets(traj, alpha_scale=1, terminal_weight=0.75)
    np.testing.assert_allclose(blend[0, 0], 0.925 * np.eye(4)[0] + 0.075 * 0.25, atol=1e-7)
    traj["timed_out_games"] = 1
    with pytest.raises(ValueError, match="zero truncations"):
        complete_rank_labels(traj)
    traj["timed_out_games"] = 0
    for key in CRITIC_CACHE_KEYS:
        traj[key] = np.arange(4, dtype=np.float32)[:, None, None]
    reservoir = CriticReservoir(2, 42)
    reservoir.add(traj, 0, 0, 1)
    arrays, times, games = reservoir.sample()
    assert len(times) == 2 and np.all(times < 3)
    for key in CRITIC_CACHE_KEYS:
        np.testing.assert_array_equal(arrays[key][:, 0], times)


def test_rb_in_sample_brier_is_not_a_generalization_gate():
    # Exact calibrated macro on a random outcome still raises target-vs-own-label
    # Brier. It must remain diagnostic, never a compulsory generalization test.
    from ach.phase1_rollout import compute_simplex_td_lambda_targets_4seat

    tea = jnp.full((2, 1, 4), 0.25)
    args = dict(
        teacher_prob=tea,
        current_player=jnp.zeros((2, 1), int),
        final_rank_all_oh=jnp.tile(jnp.eye(4)[None, None], (2, 1, 1, 1)),
        macro_phi_all=jnp.full((2, 1, 4, 4), 0.25),
        done_hanchan=jnp.array([[0], [1]], bool),
        done_kyoku=jnp.ones((2, 1), bool),
        last_prob_all=jnp.full((1, 4, 4), 0.25),
        lambda_v=1.0,
    )
    a = compute_simplex_td_lambda_targets_4seat(**args, alpha_rb=jnp.array([[0.3], [0.0]]))
    b = compute_simplex_td_lambda_targets_4seat(**args, alpha_rb=jnp.zeros((2, 1)))
    truth = jnp.array([1.0, 0, 0, 0])
    assert float(jnp.sum((a[0, 0] - truth) ** 2)) > float(jnp.sum((b[0, 0] - truth) ** 2))


def test_macro_cross_game_probe_rejects_miscalibration_without_using_target_labels(monkeypatch):
    import ach.phase1_macro_phi as macro
    from ach.phase1_targets import cross_game_macro_probe

    e = 128
    rank = (np.arange(e)[:, None] + np.arange(4)[None, :]) % 4
    trajectory = dict(
        current_player=np.zeros((1, e), np.int8),
        done_hanchan=np.ones((1, e), bool),
        valid_step=np.ones((1, e), bool),
        opening_step=np.ones((1, e), bool),
        final_rank_all_oh=np.eye(4)[rank][None],
        macro_table_before=np.zeros((1, e, 4, 12)),
        macro_params={},
        macro_config=MacroPhiConfig(),
        timed_out_games=0,
    )
    monkeypatch.setattr(macro, "predict_macro_phi_probs", lambda params, x, cfg: jnp.full(x.shape[:-1] + (4,), 0.25))
    good = cross_game_macro_probe(trajectory)
    assert good["macro_cross_game_pairs"] == e
    assert abs(good["macro_cross_game_brier_regression"]) < 1e-8
    monkeypatch.setattr(
        macro,
        "predict_macro_phi_probs",
        lambda params, x, cfg: jnp.broadcast_to(jnp.array([1.0, 0, 0, 0]), x.shape[:-1] + (4,)),
    )
    bad = cross_game_macro_probe(trajectory)
    assert bad["macro_cross_game_brier_regression"] > 0.5


def test_critic_reservoir_is_bounded_repeatable_and_keeps_cache_alignment():
    from ach.phase1_targets import CRITIC_CACHE_KEYS, CriticReservoir

    a, b = CriticReservoir(7, 32), CriticReservoir(7, 32)
    for start in range(0, 100, 10):
        values = np.arange(start, start + 10, dtype=np.float32)[:, None, None]
        chunk = {k: values for k in CRITIC_CACHE_KEYS}
        chunk.update(valid_step=np.ones((10, 1), bool), nontrivial=np.ones((10, 1), bool))
        a.add(chunk, start, 0, 1)
        b.add(chunk, start, 0, 1)
    ca, ta, ga = a.sample()
    cb, tb, gb = b.sample()
    np.testing.assert_array_equal(ta, tb)
    assert len(ta) == 7 and len(np.unique(ta)) == 7
    for k in CRITIC_CACHE_KEYS:
        np.testing.assert_array_equal(ca[k][:, 0], ta)
        np.testing.assert_array_equal(ca[k], cb[k])
    assert np.all(ga == 0)


def test_reuse_inputs_does_not_import_old_critics_or_overwrite_new_cache(tmp_path):
    from ach.run_phase1 import reuse_phase1_input_cache

    old, new = tmp_path / "old" / "phase1_bundle", tmp_path / "new" / "phase1_bundle"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    for name in (
        "macro_phi.pkl",
        "macro_phi_provenance.json",
        "macro_phi_history.json",
        "phase1_checkpoint.pkl",
        "phase1_candidate.pkl",
        "best_critic.pkl",
        "ema_params.msgpack",
        "run_signature.json",
    ):
        (old / name).write_bytes(name.encode())
    (old / "source_inputs").mkdir()
    (old / "source_inputs" / "manifest.json").write_text("source-metadata")
    (new / "macro_phi_history.json").write_text("newer-history")
    reuse_phase1_input_cache(old.parent, new)
    assert (new / "macro_phi.pkl").read_bytes() == b"macro_phi.pkl"
    assert (new / "source_inputs" / "manifest.json").read_text() == "source-metadata"
    assert (new / "macro_phi_history.json").read_text() == "newer-history"
    assert not (new / "phase1_checkpoint.pkl").exists()
    assert not (new / "best_critic.pkl").exists()
    assert not (new / "run_signature.json").exists()
    with pytest.raises(SystemExit, match="DIFFERENT"):
        reuse_phase1_input_cache(new, new)


def test_old_target_checkpoint_rejected_before_parity_or_training(tmp_path, monkeypatch):
    import ach.phase1_trainer as trainer

    p0 = Phase0Bundle(config=Phase0Config.tiny(), ema_params={}, gate_passed=True)
    out = tmp_path / "bundle"
    out.mkdir()
    old = pickle.dumps({"format_version": 2, "update": 80})
    (out / "phase1_checkpoint.pkl").write_bytes(old)
    monkeypatch.setattr(
        trainer,
        "run_phase1_feature_parity_check",
        lambda **kwargs: pytest.fail("old checkpoint must fail before costly parity"),
    )
    with pytest.raises(ValueError, match="previous target protocol"):
        trainer.train_phase1(p0, [], [], out, Phase1Config.tiny(), resume=True, verbose=False)
    assert (out / "phase1_checkpoint.pkl").read_bytes() == old


def test_terminal_supervision_breaks_teacher_bootstrap_fixed_point():
    from ach.phase1_trainer import compute_phase1_critic_loss

    cfg = replace(Phase1Config.tiny().warmup, teacher_tenpai_aux_weight=0.0)
    logits = jnp.zeros((2, 4), jnp.float32)

    def loss(z, target):
        out = {"teacher_rank_logits": z, "student_rank_logits": z}
        return compute_phase1_critic_loss(out, target, jnp.zeros((2, 3)), cfg)[0]

    # With no new terminal evidence, a constant Teacher bootstraps itself and
    # the Student distills that same distribution; rank gradients vanish.
    soft = jnp.full((2, 4), 0.25)
    fixed_point_gradient = jax.grad(loss)(logits, soft)
    np.testing.assert_allclose(fixed_point_gradient, 0, atol=1e-7)
    terminal = jnp.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
    supervised_gradient = jax.grad(loss)(logits, terminal)
    assert float(jnp.linalg.norm(supervised_gradient)) > 0.5


def test_rollout_tuning_measures_skip_and_width_without_relaxing_gate(monkeypatch):
    import ach.phase1_rollout as rollout

    measured = []
    root = Phase1Config().rollout
    speeds = {(64, True): 2592.0, (64, False): 3200.0, (128, False): 4100.0, (128, True): 3300.0}

    def compile_mode(*args, **kwargs):
        cfg = args[1]
        return cfg.num_envs, "state", "rng", (cfg.num_envs, cfg.auto_skip_forced)

    def benchmark(*args, **kwargs):
        mode = kwargs["selfplay_rollout_fn"]
        measured.append(mode)
        sps = speeds[mode]
        return {
            "rollout_sps": sps,
            "swap_recompiles": 0,
            "swap_overhead_frac": 0.01,
            "rollout_engine_sps": sps * 1.1,
            "rollout_nontrivial_sps": sps * 0.9,
        }

    monkeypatch.setattr(rollout, "run_rollout_with_oom_fallback", compile_mode)
    monkeypatch.setattr(rollout, "benchmark_rollout_and_opponent_swap", benchmark)
    selected, state, rng, fn, metrics, reports = rollout.tune_phase1_rollout(
        Phase0Config.tiny().model, root, MacroPhiConfig(), {}, {}, min_sps=3500, enable_tuning=True
    )
    assert measured == [(64, True), (64, False), (128, False)]
    assert selected.num_envs == 128 and selected.auto_skip_forced is False
    assert metrics["rollout_sps"] == 4100 and len(reports) == 3
    assert selected.temperature == 1.0
    # If every physical mode is slow, return honest measurements; the trainer
    # remains responsible for rejecting the unchanged production threshold.
    measured.clear()
    speeds.update({k: 2500 for k in speeds})
    *_, metrics, reports = rollout.tune_phase1_rollout(
        Phase0Config.tiny().model, root, MacroPhiConfig(), {}, {}, min_sps=3500, enable_tuning=True
    )
    assert len(measured) == 4 and metrics["rollout_sps"] == 2500


def test_training_decision_capacity_independent_of_tuned_rollout_width():
    cfg = Phase1Config()
    wide = replace(cfg, rollout=replace(cfg.rollout, num_envs=128, auto_skip_forced=False))
    assert wide.warmup.train_decisions_per_update == cfg.warmup.train_decisions_per_update == 65536
    assert wide.warmup.target_protocol_version == cfg.warmup.target_protocol_version == 3


def test_auto_reset_false_skips_tracing_dead_tail_while_loop():
    from ach.phase1_rollout import build_phase1_selfplay_rollout_fn

    tcfg = Phase1Config.tiny()
    tmcfg = Phase0Config.tiny().model
    env = mahjax.make("red_4p", round_mode="half", observe_type="dict", round_end="auto", auto_skip_forced=True)
    st = jax.vmap(env.init)(jax.random.split(jax.random.PRNGKey(0), 2))
    p = init_sovereign_next_params(jax.random.PRNGKey(1), tmcfg)
    mp = init_macro_phi_params(jax.random.PRNGKey(2), tcfg.macro_phi)
    fn = build_phase1_selfplay_rollout_fn(
        tmcfg,
        tcfg.rollout,
        tcfg.macro_phi,
        num_envs=2,
        rollout_steps=2,
        return_training_obs=False,
        auto_reset=False,
        retain_critic_cache=True,
    )
    jaxpr = jax.make_jaxpr(fn._fun)(st, jax.random.PRNGKey(3), p, mp)
    while_eqns = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "while"]
    assert while_eqns == [], f"dead tail while_loop must not be traced when auto_reset=False, got {len(while_eqns)}"


def test_bf16_spatial_cache_and_teacher_only_cache_path():
    cfg = replace(Phase0Config.tiny().model, compute_dtype="bfloat16")
    model = SovereignNextNet(cfg)
    params = init_sovereign_next_params(jax.random.PRNGKey(88), cfg)
    inputs = dict(
        spatial_obs=jax.random.normal(jax.random.PRNGKey(89), (2, 34, 104)),
        event_tokens=jnp.zeros((2, 120, 6), jnp.int8),
        event_mask=jnp.ones((2, 120), bool),
        priv_opp_hands=jnp.ones((2, 3, 34, 4)),
        priv_opp_red=jnp.zeros((2, 3, 34, 1)),
        priv_live_wall=jnp.ones((2, 34, 4)),
    )
    policy = model.apply(
        params,
        spatial_obs=inputs["spatial_obs"],
        event_tokens=inputs["event_tokens"],
        event_mask=inputs["event_mask"],
        policy_and_backbone_only=True,
    )
    assert policy["critic_h_spatial"].dtype == jnp.bfloat16
    assert policy["critic_public_spatial"].dtype == jnp.bfloat16
    assert policy["h_pub"].dtype == jnp.float32
    full = model.apply(params, **inputs, return_critic_cache=True, freeze_backbone=True)
    teacher_only = model.apply(
        params,
        student_input=None,
        h_pub=policy["h_pub"],
        h_spatial=policy["critic_h_spatial"],
        public_spatial=policy["critic_public_spatial"],
        priv_opp_hands=inputs["priv_opp_hands"],
        priv_opp_red=inputs["priv_opp_red"],
        priv_live_wall=inputs["priv_live_wall"],
        include_student=False,
        method=model.critic_from_cache,
    )
    assert "student_rank_logits" not in teacher_only
    np.testing.assert_allclose(teacher_only["teacher_rank_logits"], full["teacher_rank_logits"], atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(
        teacher_only["teacher_tenpai_logits"], full["teacher_tenpai_logits"], atol=2e-6, rtol=1e-6
    )


def test_duplicate_eval_reuses_compiled_kernel_and_safety_limit():
    from ach.phase1_duplicate_eval import build_duplicate_eval_chunk_fn

    prod_cfg = Phase1Config()
    assert prod_cfg.dup_eval.max_steps_per_game >= 6000
    mcfg = Phase0Config.tiny().model
    fn_indep = build_duplicate_eval_chunk_fn(mcfg, prod_cfg.dup_eval, single_policy=True)
    fn_coupled = build_duplicate_eval_chunk_fn(
        mcfg, replace(prod_cfg.dup_eval, common_play_keys=True), single_policy=True
    )
    assert fn_indep is fn_coupled


def test_microbatch_critic_loss_matches_full_minibatch():
    from ach.phase1_trainer import compute_phase1_critic_loss

    w_cfg = Phase1Config.tiny().warmup
    rng = jax.random.PRNGKey(99)
    k1, k2, k3 = jax.random.split(rng, 3)
    out = {
        "teacher_rank_logits": jax.random.normal(k1, (8, 4)),
        "student_rank_logits": jax.random.normal(k2, (8, 4)),
        "teacher_tenpai_logits": jax.random.normal(k3, (8, 3)),
    }
    p_target = jnp.eye(4, dtype=jnp.float32)[jnp.arange(8) % 4]
    opp_tenpai = (jnp.arange(24).reshape(8, 3) % 2).astype(jnp.uint8)
    # Include padded zero-weight tail entries to test exact denominator sharing.
    sample_weight = jnp.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=jnp.bool_)

    full_loss, full_m = compute_phase1_critic_loss(out, p_target, opp_tenpai, w_cfg, sample_weight)
    mb_denom = jnp.maximum(jnp.sum(sample_weight.astype(jnp.float32)), 1.0)
    acc_loss = jnp.float32(0.0)
    acc_m = {k: jnp.float32(0.0) for k in full_m}
    for sl in (slice(0, 4), slice(4, 8)):
        sub_out = {k: v[sl] for k, v in out.items()}
        l_sub, m_sub = compute_phase1_critic_loss(
            sub_out, p_target[sl], opp_tenpai[sl], w_cfg, sample_weight[sl], weight_denom=mb_denom
        )
        acc_loss = acc_loss + l_sub
        acc_m = {k: acc_m[k] + m_sub[k] for k in acc_m}
    np.testing.assert_allclose(acc_loss, full_loss, atol=1e-6, rtol=1e-6)
    for k in full_m:
        np.testing.assert_allclose(acc_m[k], full_m[k], atol=1e-6, rtol=1e-6)


def test_collect_complete_validation_oom_fallback(monkeypatch):
    import ach.phase1_trainer as trainer

    cfg = Phase1Config.tiny()
    cfg = replace(
        cfg,
        rollout=replace(cfg.rollout, num_envs=4, rollout_steps=8),
        warmup=replace(cfg.warmup, val_num_games=4, val_rollout_steps=16, val_max_steps=16),
    )
    attempts = []

    class FakeState:
        def __init__(self, n):
            self.terminated = jnp.ones((n,), dtype=jnp.bool_)
            self.truncated = jnp.zeros((n,), dtype=jnp.bool_)

    monkeypatch.setattr(trainer, "_get_env_init_fn", lambda _skip: (lambda keys: FakeState(keys.shape[0])))
    monkeypatch.setattr(
        trainer,
        "_encode_initial_public_obs",
        lambda st: {
            "spatial_obs": jnp.zeros((st.terminated.shape[0], 34, 104), jnp.float32),
            "event_tokens": jnp.zeros((st.terminated.shape[0], 120, 6), jnp.int8),
            "event_mask": jnp.zeros((st.terminated.shape[0], 120), jnp.bool_),
        },
    )

    def fake_build(_mcfg, _rcfg, _mpcfg, *, num_envs, rollout_steps, **_kw):
        def _fn(st, kr, _p, _mp):
            attempts.append((num_envs, rollout_steps))
            if rollout_steps > 8 or num_envs > 2:
                raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory in HBM")
            return (
                st,
                kr,
                {
                    "valid_step": jnp.ones((rollout_steps, num_envs), jnp.bool_),
                    "nontrivial": jnp.ones((rollout_steps, num_envs), jnp.bool_),
                    "current_player": jnp.zeros((rollout_steps, num_envs), jnp.int8),
                    "teacher_prob": jnp.full((rollout_steps, num_envs, 4), 0.25, jnp.float32),
                    "student_prob": jnp.full((rollout_steps, num_envs, 4), 0.25, jnp.float32),
                    "done_hanchan": jnp.zeros((rollout_steps, num_envs), jnp.bool_).at[-1].set(True),
                    "final_rank_all_oh": jnp.broadcast_to(jnp.eye(4, dtype=jnp.uint8), (rollout_steps, num_envs, 4, 4)),
                    "deal_in_seat": jnp.full((rollout_steps, num_envs), -1, jnp.int8),
                    "last_student_prob_all": jnp.full((num_envs, 4, 4), 0.25, jnp.float32),
                },
            )

        return _fn

    fake_build.cache_clear = lambda: None
    monkeypatch.setattr(trainer, "build_phase1_selfplay_rollout_fn", fake_build)
    res = trainer.collect_complete_validation(Phase0Config.tiny().model, {}, {}, cfg.macro_phi, cfg)
    assert attempts[:3] == [(4, 16), (4, 8), (2, 8)]
    assert res["effective_num_envs"] == 2
    assert res["effective_rollout_steps"] == 8
    assert res["timed_out_games"] == 0


def test_train_phase1_pipeline_syncs_and_reports_on_value_error(tmp_path, monkeypatch):
    import ach.phase1_notebook as nb

    cfg = Phase1RunConfig(
        out_dir=tmp_path / "run",
        phase0_bundle_dir=tmp_path / "p0",
        shard_dir=tmp_path / "shards",
        raw_data_dir=tmp_path / "raw",
        hf_repo="owner/phase1-test",
        resume=False,
    )
    cfg.bundle_dir.mkdir(parents=True)
    cfg.manifest_path.write_text(json.dumps({"gate_passed": False, "stage": "rollout_benchmark", "metrics": {}}))
    events = []

    class FakeUploader:
        def __init__(self, _cfg):
            pass

        def start(self):
            events.append("start")
            return True

        def stop(self):
            events.append("stop")
            return True

        def sync_now(self, *, commit_message=None):
            events.append(("sync", commit_message))

    monkeypatch.setattr(nb, "_Phase1HFUploader", FakeUploader)
    monkeypatch.setattr(nb, "_run_module", lambda *a, **k: (_ for _ in ()).throw(ValueError("below SPS gate")))
    monkeypatch.setattr(nb, "show_phase1_report", lambda _cfg: events.append("report"))
    with pytest.raises(ValueError, match="below SPS gate"):
        nb.train_phase1_pipeline(cfg, hf_sync=True)
    assert events == ["start", "stop", ("sync", "ACH Phase 1 interrupted sync"), "report"]


def test_critic_ema_preserves_frozen_leaves_bit_for_bit():
    from ach.phase1_trainer import update_critic_ema_params

    mcfg = Phase0Config.tiny().model
    ref = init_sovereign_next_params(jax.random.PRNGKey(51), mcfg)
    labels = classify_phase1_param_labels(ref)
    moved = jax.tree_util.tree_map(
        lambda x, lbl: (x + jnp.float32(1.0)) if lbl == "critic" else (x + jnp.float32(10.0)),
        ref,
        labels,
    )
    ema = update_critic_ema_params(ref, moved, labels, decay=0.9)
    drift = measure_frozen_param_drift(ref, ema)
    assert drift["policy_max_drift"] == 0.0
    np.testing.assert_allclose(drift["critic_max_delta"], 0.1, atol=1e-5)
    with pytest.raises(ValueError, match="critic_ema_decay"):
        replace(Phase1Config(), warmup=replace(Phase1Config().warmup, critic_ema_decay=1.0))
