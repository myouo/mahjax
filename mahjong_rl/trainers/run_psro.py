"""PSRO outer loop over the table-type zero-sum meta-game.

Usage sketch (Kaggle 2xT4):
    python -m mahjong_rl.trainers.run_psro \
        --ckpt-dir /kaggle/input/sovereign-v6 \
        --out-dir /kaggle/working/psro \
        --rule 7d --meta-walls 32 --br-updates 80 --psro-iters 2 --br-mode both

What it does:
1. Loads the Phase-0 BC/Belief/GRP checkpoints (plus any Stage-1 `rl_phase2.pkl`).
2. Builds a population of frozen V6 policies.
3. Estimates the table-type payoff matrix `M[i,j] = E[u(pi_i; pi_j,pi_j,pi_j)]` with
   fixed-wall Duplicate 1v3 + 4 seat rotations, in centered/normalized utility.
4. Solves the 2-player zero-sum meta-game `max_mu min_nu mu^T M nu` (LP).
5. Trains a **row** best response to `nu` (one learning candidate seat vs three
   copies of the opponent mixture) and/or a **column** best response to `mu`
   (three learning opponent seats vs one frozen candidate sampled from `mu`),
   then evaluates the new row/column on the same meta walls.
6. Adds the new members, re-estimates `M`, and repeats.

Convergence/stopping
--------------------
The LP's internal `br_gain`/`exploit` are ~0 by optimality; they are solver sanity
checks, **not** PSRO convergence. The reported `row_gain`/`col_gain` come from the
**new** strategies outside the population, with a paired wall bootstrap. They are a
diagnostic, not an early-stop proof: the new members are also usable in the other
seat role, and that cross-role deviation is only evaluated in the next augmented M.
The runner therefore uses the `--psro-iters` budget as the stopping rule and prints a
note (without breaking) when the current new-BR gain CI contains 0.

Scope: this is an epsilon-Nash of the restricted table-type coalitional game, not a
Nash equilibrium of the full 4-player game. Report `M[i,i] ~ 0`, the meta-game value,
the new-BR gains, and the bootstrap CIs. Never select the final policy on the test
walls. The full 10d/M-League meta-game (a separate `RuleSpec` and a separate
population) is not implemented here; this runner is the homogeneous 7d table.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import jax
import numpy as np

from mahjong_rl.algo.league import (
    LeagueMember,
    Population,
    bootstrap_br_gains,
    bootstrap_meta,
    solve_zero_sum,
)
from mahjong_rl.algo.utility import resolve_rule
from mahjong_rl.config import (
    BeliefConfig,
    EvalConfig,
    GRPConfig,
    ModelConfig,
    OracleConfig,
    RLConfig,
    RNaDConfig,
)
from mahjong_rl.eval.compiled_eval import CompiledDuplicateEvaluator
from mahjong_rl.models.belief import BeliefNet
from mahjong_rl.models.equivariant import SovereignPolicyNet
from mahjong_rl.models.grp import GRPNet
from mahjong_rl.trainers.checkpoint import has_rank_head, upgrade_policy_params
from mahjong_rl.trainers.train_bc import init_policy_params
from mahjong_rl.trainers.train_rl import train_rl_v6


def _load_pickle(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _normalized_per_wall(ev: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Completed-wall centered payoffs + wall ids.

    Intention-to-treat per-wall means include timed-out lanes whose rank is
    computed from the current scores (a pseudo-terminal rank).  The PSRO matrix
    must use completed walls only; the caller intersects the completed wall ids
    across every cell before filling the matrix.
    """
    if "wall_mean_pts_completed" in ev and "wall_ids_completed" in ev:
        raw = np.asarray(ev["wall_mean_pts_completed"], dtype=np.float64)
        ids = np.asarray(ev["wall_ids_completed"], dtype=np.int64)
    else:  # backward-compatible fallback for an older evaluator
        raw = np.asarray(ev["wall_mean_pts_itt"], dtype=np.float64)
        ids = np.asarray(ev.get("wall_ids_all", np.arange(raw.size)), dtype=np.int64)
    return (raw - float(ev["pt_null"])) / float(ev["pt_spread"]), ids


def _align_to_common(norm: np.ndarray, ids: np.ndarray, common: np.ndarray) -> np.ndarray:
    """Select the values at ``common`` wall ids; raise if any id is missing."""
    pos = {int(w): k for k, w in enumerate(ids)}
    missing = [int(w) for w in common if int(w) not in pos]
    if missing:
        raise RuntimeError(f"completed wall ids missing from a PSRO cell: {missing[:8]}")
    return np.asarray([norm[pos[int(w)]] for w in common], dtype=np.float64)


def _make_member(tag: str, params: Any, belief: Any, rule: str, update: int = 0) -> LeagueMember:
    return LeagueMember(
        tag=tag,
        params=jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), params),
        belief_params=jax.tree_util.tree_map(lambda x: np.asarray(jax.device_get(x)), belief),
        rule=rule,
        update=int(update),
    )


def payoff_matrix(
    pop: Population,
    evaluator: CompiledDuplicateEvaluator,
    rule_name: str,
    cache: Optional[Dict[tuple[str, str], Dict[str, Any]]] = None,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, float]]]:
    """Return completed-wall `(W, K, K)` payoffs, common wall ids, and censoring.

    Every cell contributes only completed walls; the matrix is filled on the
    intersection of completed wall ids across all K^2 cells.  A cell with no
    completed wall, or an empty intersection, is a hard error.

    ``cache`` is keyed by ``(candidate_tag, opponent_tag)``.  LeagueMember params
    are frozen host arrays and the evaluator is deterministic within a process
    for a fixed seed, so an unchanged cell can be reused across PSRO iterations;
    only the K new row/column cells are evaluated after adding a member.
    """
    K = len(pop)
    cells: Dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    censoring: Dict[str, Dict[str, float]] = {}
    common: np.ndarray | None = None
    for i in range(K):
        ci = pop.members[i]
        for j in range(K):
            cj = pop.members[j]
            key_pairs = (ci.tag, cj.tag)
            if cache is not None and key_pairs in cache:
                entry = cache[key_pairs]
                norm = entry["norm"]
                ids = entry["ids"]
                cens = entry["censoring"]
            else:
                ev = evaluator.evaluate_pair(
                    jax.device_put(ci.params),
                    jax.device_put(ci.belief_params),
                    jax.device_put(cj.params),
                    jax.device_put(cj.belief_params),
                    w_rule=resolve_rule(rule_name).w,
                )
                if not bool(ev.get("valid", True)):
                    raise RuntimeError(
                        f"payoff cell ({ci.tag},{cj.tag}) has no completed wall; increase max_steps/walls"
                    )
                norm, ids = _normalized_per_wall(ev)
                if ids.size == 0:
                    raise RuntimeError(f"payoff cell ({ci.tag},{cj.tag}) has zero completed walls")
                cens = {
                    "finished_wall_ratio": float(ev.get("finished_wall_ratio", float("nan"))),
                    "timed_out_lane_ratio": float(ev.get("timed_out_lane_ratio", float("nan"))),
                    "n_walls_completed": int(ids.size),
                }
                if cache is not None:
                    cache[key_pairs] = {"norm": norm, "ids": ids, "censoring": cens}
            cells[(i, j)] = (norm, ids)
            censoring[f"{ci.tag}|{cj.tag}"] = cens
            common = ids if common is None else np.intersect1d(common, ids, assume_unique=False)
    if common is None or common.size == 0:
        raise RuntimeError("PSRO cells have an empty common completed-wall intersection")
    Mw = np.zeros((common.size, K, K), dtype=np.float64)
    for (i, j), (norm, ids) in cells.items():
        Mw[:, i, j] = _align_to_common(norm, ids, common)
    return Mw, common, censoring


def _build_rl_cfg(
    args: argparse.Namespace,
    model_cfg: ModelConfig,
    bel_cfg: BeliefConfig,
    grp_cfg: GRPConfig,
    *,
    column_br: bool,
    pop_size: int,
) -> RLConfig:
    n_per_dev = max(1, int(args.num_envs)) * int(args.num_steps)
    return RLConfig(
        env_name="red_4p",
        round_mode="half",
        model=model_cfg,
        belief=bel_cfg,
        grp=grp_cfg,
        oracle=OracleConfig(replay_updates=6, compute_dtype=str(args.compute_dtype)),
        rnad=RNaDConfig(
            freeze_belief=True,
            use_public_value=True,
            use_gae_advantage=True,
            gamma=1.0,
            gae_lambda=0.95,
            grp_bootstrap_target=bool(getattr(args, "grp_bootstrap_target", False)),
            value_coef=0.5,
            rank_coef=0.1,
            value_target_tau=0.005,
            alpha_rnad_start=float(args.alpha_start),
            alpha_rnad_end=0.0,
            entropy_coef_start=0.002,
            entropy_coef_end=0.0,
            shield_lambda_end=0.0,
            min_policy_entropy=0.05,
            max_p_riichi_legal=0.95,
            safe_snapshot_max_p_riichi=0.90,
            warmup_updates=int(args.warmup_updates),
            # A 30-update LR ramp consumes a large fraction of an 80-update BR
            # (and the whole 8-update smoke).  Scale it to the BR budget.
            reset_warmup_steps=max(1, min(30, int(args.br_updates) // 10)),
            outer_reset_steps=0,
            pfsp_snapshot_interval=10**9,
            pfsp_frac=1.0,
            phoenix_7d_only=True,
            opp_temperature=float(args.opp_temperature),
            pfsp_pool_size=max(2, int(pop_size)),
            psro_column_br=bool(column_br),
            ron_k_max=max(8192, 2 * n_per_dev),
            audit_interval=25,
        ),
        num_envs=int(args.num_envs),
        num_steps=int(args.num_steps),
        num_updates=int(args.br_updates),
        update_epochs=2,
        minibatch_size=int(args.minibatch_size),
        seed=int(args.seed),
    )


def _train_br(
    args: argparse.Namespace,
    pop: Population,
    M: np.ndarray,
    meta: Dict[str, Any],
    model_cfg: ModelConfig,
    bel_cfg: BeliefConfig,
    grp_cfg: GRPConfig,
    grp_params: Any,
    bel_params: Any,
    *,
    column: bool,
    it: int,
    rule_name: str,
    belief_t_cal: float,
) -> Optional[LeagueMember]:
    """Train one row or column best response and return the new frozen member."""
    K = len(pop)
    eps = 0.1
    if column:
        weights = (1.0 - eps) * np.asarray(meta["mu"], dtype=np.float64) + eps / max(K, 1)
        # The column BR starts from the population member that is the best opponent
        # against the candidate mixture (minimum candidate payoff).
        init_i = int(np.argmin(np.asarray(meta["mu"], dtype=np.float64) @ M))
        tag = f"br_col_it{it}"
    else:
        weights = (1.0 - eps) * np.asarray(meta["nu"], dtype=np.float64) + eps / max(K, 1)
        # The row BR starts from the population member with the best payoff vs nu.
        init_i = int(np.argmax(M @ weights))
        tag = f"br_row_it{it}"

    n_dev = len(jax.local_devices())
    if int(args.num_envs) % max(n_dev, 1) != 0:
        raise ValueError(
            f"PSRO BR training requires num_envs divisible by n_devices "
            f"({args.num_envs} vs {n_dev}); otherwise the pmap remainder moves "
            "some tables to homogeneous self-play and contaminates the BR objective"
        )

    init_member = pop.members[init_i]
    opponent_pool = [jax.device_put(m.params) for m in pop.members]
    rl_cfg = _build_rl_cfg(args, model_cfg, bel_cfg, grp_cfg, column_br=column, pop_size=len(pop))
    ckpt = args.out_dir / f"{tag}.pkl"
    res = train_rl_v6(
        rl_cfg,
        policy_params_init=jax.device_put(init_member.params),
        belief_params_init=jax.device_put(init_member.belief_params or bel_params),
        belief_t_cal=float(belief_t_cal),
        grp_params_init=grp_params,
        enable_self_healing=True,
        multi_gpu=True,
        reset_mode=str(args.reset_mode),
        verbose=True,
        log_every=5,
        checkpoint_path=ckpt,
        checkpoint_every=max(1, int(args.br_updates) // 2),
        opponent_pool=opponent_pool,
        opponent_meta=weights,
    )
    if bool(getattr(res, "aborted", False)) or int(getattr(res, "completed_updates", 0)) < 1:
        raise RuntimeError(
            f"best response {tag} did not complete a policy update "
            f"(aborted={getattr(res, 'aborted', None)}, "
            f"completed_updates={getattr(res, 'completed_updates', None)}); "
            "refusing to add it to the league (its gain would be a false zero)."
        )
    return _make_member(
        tag,
        res.policy_params,
        res.belief_ema_params,
        rule_name,
        update=int(it),
    )


def _new_row_per_wall(
    pop: Population,
    new_member: LeagueMember,
    evaluator: CompiledDuplicateEvaluator,
    rule_name: str,
    common_ids: np.ndarray,
) -> np.ndarray:
    """`(W, K)` completed-wall candidate payoff of the new row vs every member."""
    rows = []
    for m in pop.members:
        ev = evaluator.evaluate_pair(
            jax.device_put(new_member.params),
            jax.device_put(new_member.belief_params),
            jax.device_put(m.params),
            jax.device_put(m.belief_params),
            w_rule=resolve_rule(rule_name).w,
        )
        if not bool(ev.get("valid", True)):
            raise RuntimeError(f"new row vs {m.tag} has no completed wall")
        norm, ids = _normalized_per_wall(ev)
        rows.append(_align_to_common(norm, ids, common_ids))
    return np.stack(rows, axis=1)


def _new_col_per_wall(
    pop: Population,
    new_member: LeagueMember,
    evaluator: CompiledDuplicateEvaluator,
    rule_name: str,
    common_ids: np.ndarray,
) -> np.ndarray:
    """`(W, K)` completed-wall candidate payoff when the new opponent column is used."""
    cols = []
    for m in pop.members:
        ev = evaluator.evaluate_pair(
            jax.device_put(m.params),
            jax.device_put(m.belief_params),
            jax.device_put(new_member.params),
            jax.device_put(new_member.belief_params),
            w_rule=resolve_rule(rule_name).w,
        )
        if not bool(ev.get("valid", True)):
            raise RuntimeError(f"new column vs {m.tag} has no completed wall")
        norm, ids = _normalized_per_wall(ev)
        cols.append(_align_to_common(norm, ids, common_ids))
    return np.stack(cols, axis=1)


def main(argv: Optional[List[str]] = None) -> None:  # noqa: C901
    from mahjong_rl.jax_runtime import enable_persistent_compilation_cache

    enable_persistent_compilation_cache()
    p = argparse.ArgumentParser(description="PSRO over the table-type zero-sum meta-game.")
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/sovereign_v6"))
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints/psro"))
    p.add_argument("--rule", type=str, default="7d")
    p.add_argument("--meta-walls", type=int, default=32)
    p.add_argument("--eval-chunk-walls", type=int, default=8)
    p.add_argument("--psro-iters", type=int, default=2)
    p.add_argument("--br-updates", type=int, default=80)
    p.add_argument("--br-mode", type=str, choices=("row", "col", "both"), default="both")
    p.add_argument("--warmup-updates", type=int, default=0)
    _n_dev_default = max(int(jax.local_device_count()), 1)
    p.add_argument("--num-envs", type=int, default=32 * _n_dev_default)
    p.add_argument("--minibatch-size", type=int, default=512 * _n_dev_default)
    p.add_argument("--num-steps", type=int, default=256)
    p.add_argument("--reset-mode", type=str, choices=("gated", "select"), default="gated")
    p.add_argument("--compute-dtype", type=str, choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--opp-temperature", type=float, default=1.0)
    p.add_argument("--alpha-start", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=2400)
    p.add_argument(
        "--greedy",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Greedy matrix evaluation. Must match --opp-temperature exactly: "
        "--greedy requires 0.0; --no-greedy requires 1.0 (the evaluator samples at T=1).",
    )
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument(
        "--grp-bootstrap-target",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the frozen public GRP table prior as the non-terminal bootstrap target "
        "instead of the Polyak target head (fallback if the head gate fails).",
    )
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _opp_t = float(args.opp_temperature)
    if args.greedy and abs(_opp_t) > 1e-9:
        raise ValueError(
            "--greedy evaluates the population greedily; it requires --opp-temperature 0.0 "
            f"(got {_opp_t}). The evaluator does not apply a temperature to sampled actors."
        )
    if (not args.greedy) and abs(_opp_t - 1.0) > 1e-9:
        raise ValueError(
            "--no-greedy samples the population at T=1.0; --opp-temperature must be exactly 1.0 "
            f"(got {_opp_t}), otherwise the BR is trained against a different opponent "
            "distribution than the one used to measure M and the new-BR gains."
        )
    if int(args.warmup_updates) >= int(args.br_updates):
        raise ValueError(
            f"--warmup-updates ({args.warmup_updates}) must be < --br-updates "
            f"({args.br_updates}); otherwise the BR never performs a policy update."
        )

    if args.rule != "7d":
        raise ValueError(
            "This PSRO runner trains only the homogeneous 7d table. Run a separate "
            "10d/M-League meta-game with a matching RuleSpec and population; zero-shot "
            "10d evaluation is supported by the evaluator but not by this runner."
        )
    rule_spec = resolve_rule(args.rule)
    d_bc = _load_pickle(args.ckpt_dir / "bc_phase0c.pkl")
    d_bel = _load_pickle(args.ckpt_dir / "belief_phase0a.pkl")
    d_grp = _load_pickle(args.ckpt_dir / "grp_phase0b.pkl")
    if d_bc is None or d_bel is None or d_grp is None:
        raise FileNotFoundError("Need bc_phase0c.pkl, belief_phase0a.pkl, grp_phase0b.pkl")
    model_cfg = ModelConfig(**d_bc["model_config"])
    bel_cfg = BeliefConfig(**d_bel["config"])
    grp_cfg = GRPConfig(**d_grp["config"])
    model_cfg = replace(model_cfg, compute_dtype=str(args.compute_dtype))
    bel_cfg = replace(bel_cfg, compute_dtype=str(args.compute_dtype))
    grp_cfg = replace(grp_cfg, compute_dtype=str(args.compute_dtype))
    policy_model = SovereignPolicyNet(config=model_cfg)
    belief_model = BeliefNet(config=bel_cfg)
    grp_model = GRPNet(config=grp_cfg)
    bc_params = jax.device_put(d_bc["params"])
    bel_params = jax.device_put(d_bel["params"])
    grp_params = jax.device_put(d_grp["params"])
    belief_t_cal = float(d_bel.get("t_cal", 1.0))
    if not has_rank_head(bc_params):
        template = init_policy_params(policy_model, jax.random.PRNGKey(args.seed + 11))
        bc_params = upgrade_policy_params(bc_params, template)
        print("[PSRO] BC checkpoint upgraded with a fresh public rank head.", flush=True)

    pop = Population(max_size=16)
    pop.add(_make_member("bc", bc_params, bel_params, args.rule))
    # Optional Stage-1 / previous-run members.
    for name in ("rl_phase2.pkl", "rl_best.pkl", "rl_phase2_stage1.pkl"):
        d = _load_pickle(args.ckpt_dir / name) or _load_pickle(args.out_dir / name)
        if d is not None and d.get("policy_params") is not None:
            pol = d["policy_params"]
            bel = d.get("belief_ema_params", bel_params)
            pop.add(_make_member(name.replace(".pkl", ""), pol, bel, args.rule))

    # The evaluator uses each member's belief; train_rl_v6's opponent_pool only
    # carries policy params, so require the frozen Phase-0 belief to be shared.
    ref_belief = pop.members[0].belief_params
    for m in pop.members[1:]:
        if m.belief_params is not None and ref_belief is not None:
            if any(
                not np.array_equal(np.asarray(a), np.asarray(b))
                for a, b in zip(
                    jax.tree_util.tree_leaves(ref_belief),
                    jax.tree_util.tree_leaves(m.belief_params),
                )
            ):
                raise ValueError(
                    f"population member {m.tag} has different belief params; "
                    "run_psro's opponent_pool only carries policy params, so this "
                    "would train the BR under a different belief than the evaluator."
                )

    eval_cfg = EvalConfig(
        env_name="red_4p",
        round_mode="half",
        num_walls=int(args.meta_walls),
        max_steps=int(args.max_steps),
        rule_name=args.rule,
        rank_points=None,
        seed=2026 + int(args.seed),
        greedy=bool(args.greedy),
    )
    evaluator = CompiledDuplicateEvaluator(
        policy_model=policy_model,
        belief_model=belief_model,
        grp_model=grp_model,
        grp_base_params=grp_params,
        eval_cfg=eval_cfg,
        w_rule=rule_spec.w,
        belief_t_cal=belief_t_cal,
        greedy=bool(args.greedy),
        chunk_walls=int(args.eval_chunk_walls),
    )

    history: List[Dict[str, Any]] = []
    cell_cache: Dict[tuple[str, str], Dict[str, Any]] = {}
    for it in range(int(args.psro_iters) + 1):
        t0 = time.perf_counter()
        Mw, common_ids, censoring = payoff_matrix(pop, evaluator, args.rule, cache=cell_cache)
        M = Mw.mean(axis=0)
        meta = solve_zero_sum(M)
        boot = bootstrap_meta(Mw, n_boot=int(args.bootstrap), seed=int(args.seed) + it)
        diag = np.diag(M)
        print(
            f"[PSRO it {it}] K={len(pop)} value={meta['value']:+.4f} "
            f"value_ci=[{boot['value_ci'][0]:+.4f},{boot['value_ci'][1]:+.4f}] "
            f"lp_gap={meta['exploit']:+.2e} max|M_diag|={np.max(np.abs(diag)):.4f} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        entry: Dict[str, Any] = {
            "iter": it,
            "tags": [m.tag for m in pop.members],
            "M": M.tolist(),
            "M_diag": diag.tolist(),
            "mu": meta["mu"].tolist(),
            "nu": meta["nu"].tolist(),
            "value": float(meta["value"]),
            "value_ci": list(boot["value_ci"]),
            # LP solver sanity, NOT the PSRO convergence measure:
            "lp_gap": float(meta["exploit"]),
            "lp_br_gain": float(meta["br_gain"]),
            "lp_br_gain_ci": list(boot["br_gain_ci"]),
            "completed_walls": common_ids.tolist(),
            "n_completed_walls": int(common_ids.size),
            "censoring": censoring,
        }
        if it == int(args.psro_iters):
            # Uniform schema: the final post-training entry has no newly trained
            # BR, so emit explicit nulls instead of dropping the gain keys.
            entry.update(
                {
                    "new_row": None,
                    "new_col": None,
                    "br_row_gain": None,
                    "br_col_gain": None,
                    "br_gain": None,
                    "br_row_gain_ci": None,
                    "br_col_gain_ci": None,
                    "br_gain_ci": None,
                    "br_mode": args.br_mode,
                }
            )
            history.append(entry)
            (args.out_dir / "psro_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            break

        new_row = None
        new_col = None
        if args.br_mode in ("row", "both"):
            new_row = _train_br(
                args,
                pop,
                M,
                meta,
                model_cfg,
                bel_cfg,
                grp_cfg,
                grp_params,
                bel_params,
                column=False,
                it=it,
                rule_name=args.rule,
                belief_t_cal=belief_t_cal,
            )
        if args.br_mode in ("col", "both"):
            new_col = _train_br(
                args,
                pop,
                M,
                meta,
                model_cfg,
                bel_cfg,
                grp_cfg,
                grp_params,
                bel_params,
                column=True,
                it=it,
                rule_name=args.rule,
                belief_t_cal=belief_t_cal,
            )

        new_row_w = _new_row_per_wall(pop, new_row, evaluator, args.rule, common_ids) if new_row is not None else None
        new_col_w = _new_col_per_wall(pop, new_col, evaluator, args.rule, common_ids) if new_col is not None else None
        gains = bootstrap_br_gains(
            Mw,
            new_row_per_wall=new_row_w,
            new_col_per_wall=new_col_w,
            n_boot=int(args.bootstrap),
            seed=int(args.seed) + 1000 + it,
        )
        entry.update(
            {
                "new_row": None if new_row is None else new_row.tag,
                "new_col": None if new_col is None else new_col.tag,
                "br_row_gain": float(gains["point"]["row_gain"]),
                "br_col_gain": float(gains["point"]["col_gain"]),
                "br_gain": float(gains["point"]["gain"]),
                "br_row_gain_ci": list(gains["row_gain_ci"]),
                "br_col_gain_ci": list(gains["col_gain_ci"]),
                "br_gain_ci": list(gains["gain_ci"]),
                "br_mode": args.br_mode,
            }
        )
        print(
            f"[PSRO it {it}] new row_gain={gains['point']['row_gain']:+.4f} "
            f"ci=[{gains['row_gain_ci'][0]:+.4f},{gains['row_gain_ci'][1]:+.4f}] | "
            f"col_gain={gains['point']['col_gain']:+.4f} "
            f"ci=[{gains['col_gain_ci'][0]:+.4f},{gains['col_gain_ci'][1]:+.4f}] | "
            f"meta_gain={gains['point']['gain']:+.4f} "
            f"ci=[{gains['gain_ci'][0]:+.4f},{gains['gain_ci'][1]:+.4f}]",
            flush=True,
        )
        for member in (new_row, new_col):
            if member is not None:
                pop.add(member)
                print(f"[PSRO] added {member.tag}; K={len(pop)}", flush=True)
        history.append(entry)
        (args.out_dir / "psro_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if gains["gain_ci"][0] <= 0.0:
            # This is a diagnostic, not a proof of closure: the new members are
            # also usable in the *other* seat role, and that cross-role deviation
            # is only evaluated in the next augmented M.  Do not stop early; the
            # --psro-iters budget is the stopping rule.
            print(
                "[PSRO] note: new-BR gain is non-positive with CI lower <= 0; "
                "continuing to the iteration budget (cross-role effects are in the next M).",
                flush=True,
            )

    (args.out_dir / "psro_population.pkl").write_bytes(
        pickle.dumps(
            {
                "members": [
                    {
                        "tag": m.tag,
                        "params": m.params,
                        "belief_params": m.belief_params,
                        "rule": m.rule,
                        "update": m.update,
                    }
                    for m in pop.members
                ],
                "history": history,
            }
        )
    )
    print(f"[PSRO] done -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
