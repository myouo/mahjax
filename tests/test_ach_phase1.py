"""Comprehensive CPU unit & integration tests for Sovereign-Next ACH Phase 1."""

from __future__ import annotations

import json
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
    save_macro_phi,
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
    assert 1.0 <= metrics["dup_avg_rank"] <= 4.0
    assert np.isfinite(metrics["dup_se_dup"])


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
    assert (out_dir / "ema_params.msgpack").is_file()
    assert (out_dir / "macro_phi.pkl").is_file()
    assert (out_dir / "phase1_checkpoint.pkl").is_file()
    assert res.metrics["policy_max_drift"] == 0.0
    assert res.metrics["policy_logit_max_drift"] == 0.0
    assert res.metrics["critic_max_delta"] > 0.0
    assert len(res.history) == p1_cfg.warmup.num_updates

    # Reload phase1_ready.pkl
    ready = load_phase1_ready_bundle(res.ready_bundle_path)
    assert ready["format_version"] == 1
    assert abs(ready["phase0_optimal_temperature"] - 0.96) < 1e-6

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
    rep = check_phase1_pass_gates(perfect, gate_cfg)
    assert rep["gate_passed"] is True
    assert rep["failed_checks"] == []

    # Violating zero-bit policy drift must fail gate immediately
    broken = dict(perfect, policy_max_drift=1e-7)
    rep_bad = check_phase1_pass_gates(broken, gate_cfg)
    assert rep_bad["gate_passed"] is False
    assert "policy_max_drift" in rep_bad["failed_checks"]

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
