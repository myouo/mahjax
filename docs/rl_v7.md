# Sovereign-Mahjong V7：公开真实回报 RL + 表类型零和 PSRO

这份文档记录本轮修复/重构的算法、数学边界、评估协议与 Kaggle 运行方式。

## 1. 修复的核心逻辑错误

1. **旧 advantage 是冻结 GRP 的模型残差，不是 return-based advantage**：先澄清一个
   容易写错的点——任何**不依赖动作**的 baseline（包括含对手暗手/里宝/牌山的特权
   baseline）对策略梯度都是无偏的：对固定状态/观测 o，`Σ_a ∇π(a|o) b(s) = b(s)∇1 = 0`。
   “`E[A | o_public] != 0`”本身不构成偏置。旧实现真正的错误是 advantage 既不是
   `G_t - V(s_t)`，也不是合法的 TD 误差，而是
   `delta_u_oracle_target - v_delta_u` 的残差；其 target 由**冻结的 GRP**支配
   （`GRP_EMA` 是 `GRP_base` 的克隆、从未更新），`v_delta_u` 只是对这个冻结 target
   的回归。因此它是模型残差，不是当前策略的 return。现在策略使用
   `SovereignPolicyNet` 上的 **public rank/value head** 和 **terminal/return target**；
   public head 的动机是**可部署性**和**与公开观测一致的 value target**，不是
   “特权 baseline 有偏”。特权 Oracle 只保留为诊断；若要用它作 baseline，必须保证它
   action-independent，且其 return 估计对当前策略无偏。
2. **冻结 GRP 当 target**：旧非终局 target 是冻结的 29 维台面 GRP（`GRP_EMA` 是克隆、从未更新）。
   现在非终局 target 是 **Polyak target rank head** 在 `s_{t+1}` 的预测；终局 target 是精确 rank matrix。
3. **假 R-NaD**：旧 `outer_reset_steps=0` 时 ρ=0.995·BC+0.005·U，没有 magnet/outer loop。
   V7 默认使用 `use_public_value=True`，并把 `α_rnad`/entropy/shield 线性退火到 0；
   BC 只作 warm-start。真正的 R-NaD/MMD 仍是 2p0s/monotone 范围，不在本仓库声称。
4. **评估事件分类**：旧 `is_ron=(rewards<0).sum==1` 漏 pao ron、把 pao tsumo 计成 deal-in、
   漏特殊流局。现在 `eval/events.py` 用 action/event type 分类，并单独报告
   `pao_ron/pao_tsumo/tsumo_loss/draw_loss/special_draw`。
5. **评估统计**：旧 `eval_mask` 静默 fallback、无 per-wall 数组、无配对 CI、零样本 10d/M-League
   仍用 7d 点数。现在 `EvalConfig(rule_name=...)` 用对应规则 raw 点计分；返回 per-wall
   ITT/completed 数组、`pt_null`、`pt_mean_minus_null`、`normalized_utility_mean`；
   `eval/stats.py` 提供 paired bootstrap/BCa、MDE、censoring、Holm。
6. **效用规则**：`RuleSpec` 单一来源：
   - 7d `(90,45,0,-135)`，null 0；
   - 8d `(90,45,0,-150)`，null −3.75；
   - 9d `(90,45,0,-165)`，null −7.5；
   - 10d `(90,45,0,-180)`，null **−11.25**。
   训练用 `w=(raw-null)/spread`（零和）；评估用 raw，并报告 raw−null 与 normalized。
   跨规则不保证正仿射等价（10d 的 raw 间隔是 1:1:4，7d 是 1:1:3），因此 NE 集不保证
   相同；per-rule meta-game 必须分开。异构 per-seat 规则不是常和，不能进同一个零和 meta-game。

## 2. 算法

### 2.1 公开 value head + true-return target

`SovereignPolicyNet(..., return_aux=True)` 输出：
- `rank_probs_ego (B,4,4)`：public Birkhoff 最终顺位分布（Sinkhorn 投影）；
- `v_me (B,) = rank_probs_ego[:,0,:] · w_ego`；
- `g (B,G)`：global readout，用于 target head。

训练：
- terminal（`terminated`）：`target = exact rank matrix`；`v_target = w[rank]`；
- round-end（未终止）：`target = stopgrad(P_target(s_{t+1}))`；
- **truncation（`truncated`，未终止）**：`target = V_online(s_t)`（当前值作为 stop-gradient
  不动点），**绝不**用当前比分构造的伪 terminal rank；`v_target = v_me`、advantage=0；
- `P_target` 是 rank head 的 Polyak 副本（`value_target_tau=0.005`），作用在 `g` 上；
- policy advantage：默认 `V_target(s_t) - V_online(s_t)`（round-horizon TD；`lambda_intra=1`），
  `v_target = V_online + adv`；value loss `0.5*(v_me - v_target)^2`；rank CE 对 `target_rank_probs_ego`。
- **标准 true-return 选项** `RNaDConfig.use_gae_advantage=True`（notebook `RL_USE_GAE`）：
  用 `calculate_turn_based_gae` 在**精确 terminal utility** 上计算 turn-based GAE（`gamma=1.0`,
  `gae_lambda=0.95`），以公开 `v_me` 为 baseline；policy advantage 与 value target 改用 GAE；
  **rank CE 仍用 round-end/terminal 的分布 target**（GAE 只提供标量 return，不替代分布目标）。
  这样 policy gradient 的 advantage 是标准 TD(λ) return-based，而不是纯模型残差；默认 false 保留旧路径做回归。
- `mask_unterminated_tail` 在 public path 不生效；tail 用 target bootstrap。
- 可选 PBRS：默认关闭；如启用，必须 public potential、Φ(terminal)=0、shaping 加到 reward、系数退火。
  特权 Oracle 不能作 public potential（它把暗手信息泄漏进 reward，会改变 POMDP 的最优策略）；
  但这与“特权 baseline 有偏”是两件事。

### 2.2 退火

`α_rnad_start→α_rnad_end=0`、`entropy_coef_start→0`、`shield_lambda_end=0`；
`linear_schedule(progress)` 在 `train_rl.py` 主循环；`compute_policy_loss_v6` 接受 runtime
`alpha_rnad`/`entropy_coef`。BC 只作 warm-start，最终是 unregularized 的 field/BR 目标。

### 2.3 表类型零和 meta-game + PSRO

固定同一规则（所有座位同一 `w`），常和 → 中心化后零和。种群 `Π={π_i}`，
`M[i,j]=E[u(π_i; π_j,π_j,π_j)]`（4 座位旋转平均）。三个对手是同一 `π_j` 的 coalition，
其总收益 `-M[i,j]`，所以 table-type meta-game 是 **2 人零和矩阵博弈**：
`v=max_mu min_nu mu^T M nu`。

PSRO 的收敛判据必须用**种群外的新 BR**，不能用 LP 内部的 `br_gain`/`exploit`
（对完整 population 的精确 LP，它们按最优性恒为 0，只是求解器自检）。`run_psro`
每代：
- **row BR**：对平滑 `nu`，训练一个学习候选座位 vs 三个相同的对手副本；
- **column BR**：对平滑 `mu`，训练三个学习对手座位 vs 一个冻结候选座位
  （`RNaDConfig.psro_column_br=True`）；这才是对手 coalition 的 BR；
- 在**同一组 meta walls** 上评估新 row/column 的 per-wall payoff；
- `row_gain = max(0, u(new_row,nu)-v)`，`col_gain = max(0, v-mu·new_col)`，
  `gain=max(row_gain,col_gain)`，用 paired wall bootstrap 给 CI；
- `gain`/CI 是**诊断**，不是提前停止的证明：新成员在下一轮还会以“另一个角色”
  （row BR 当对手、column BR 当候选）进入 M，跨角色偏离只能在增广后的 M 里评估。
  因此 runner 以 `--psro-iters` 为停止预算；`gain<=0` 且 CI 含 0 只打印 note，不 break。

**边界（必须写进报告）**：
- `row_gain`/`col_gain` 是 restricted-game 的**经验下界**；新 BR 的 CI 包含 0
  只能说“这些 walls 上无法区分”，不是 full-game exploitability；
- table-type 是对手联合分布的子集：`ε_table ≤ Expl_full`，`v_table ≥ full maximin`；
- 大 ε 可以证伪 full-game 最优；小 ε **不证明** full 4p Nash；
- 独立 per-seat 的 4 人 CCE 需要 K^4 joint profiles，不可行；只作可选诊断；
- 当前 PSRO runner 只训练 homogeneous 7d table；10d/M-League 需要**各自**的
  `RuleSpec`、population 和 meta-game，不能混在一个零和矩阵里。

## 3. 评估协议

- 固定墙 Duplicate 1v3，4 座位旋转；wall 是独立单位，先按 wall 平均。
- `EvalConfig(rule_name="7d"/"10d", rank_points=None, greedy=True/False)`；
  `rank_points=None` 使用规则官方 raw；10d null −11.25。
- 返回 `wall_ids_all/itt/completed`、`wall_mean_pts_itt/completed`、`pt_null`、`pt_spread`、
  `pt_mean_minus_null`、`normalized_utility_mean`、`valid`、`finished_wall_ratio`、
  `timed_out_lane_ratio`、事件率。
- 无完成墙 → `valid=False`/NaN，不静默 fallback。
- 建议：selection 64–128 墙，final 128–256 墙；paired wall-level Δ + cluster bootstrap/BCa；
  报告 MDE；selection/test 分离；test 只跑一次。

## 4. 运行

### 4.1 Phase 0 BC warm-start（必须）

BC 训练现在包含 `final_rank_matrix_4x4` 的 rank CE（`BCConfig.rank_coef=0.1`），
checkpoint 含 `rank_head`。用完整 1,105 局 / 5 epochs（或更多数据）跑 Phase 0；
比较 held-out `val_rank_ce/brier/ece` 与 GRP（1.141/0.628/0.0071）。
**如果 public rank head 不优于 GRP，先不要进 RL；改专用 public critic 或更多数据/epochs。**

### 4.2 RL

```bash
python -m mahjong_rl.trainers.run_local_rl \
  --ckpt-dir checkpoints/sovereign_v6 \
  --out-dir /kaggle/working/sovereign_v7 \
  --public-value --num-envs 128 --num-steps 256 --num-updates 300 \
  --minibatch-size 1024 --warmup-updates 20 \
  --eval-every 50 --eval-walls 64 --eval-chunk-walls 16 \
  --checkpoint-every 50
```

`--public-value` 是默认；`use_public_value=True` 走新路径；`False` 保留旧路径做回归。

### 4.3 PSRO

```bash
python -m mahjong_rl.trainers.run_psro \
  --ckpt-dir checkpoints/sovereign_v6 \
  --out-dir /kaggle/working/psro \
  --rule 7d --meta-walls 32 --eval-chunk-walls 8 \
  --br-mode both --br-updates 80 --psro-iters 2 --num-envs 32 --num-steps 256 \
  --no-greedy   # sample-mode matrix matches the default opp-temperature 1.0
```

输出 `psro_history.json`（M、mu、nu、value、新 row/column BR gain、paired bootstrap CI、
`M_diag`）和 `psro_population.pkl`。**先看 `M_diag≈0`；`br_gain` 是诊断，runner 以
`--psro-iters` 为预算。** 矩阵评估的 greedy/sample 模式必须和 `--opp-temperature` 一致
（pure→greedy/0；stochastic→sample/>0），否则 CLI 会警告。

### 4.4 10d 评估

```python
ev = CompiledDuplicateEvaluator(..., eval_cfg=EvalConfig(rule_name="10d", rank_points=None, ...))
res = ev.evaluate(cand_pol, cand_bel, base_pol, base_bel, rule_name="10d")
# res["pt_null"] == -11.25; res["rule_raw"] == (90,45,0,-180)
```

## 5. 真实 mini-PSRO 与 V7.1 修复（2026-11-28）

### 5.1 真实跑出的结果（不是推演）

8-update、full 4×128、真实 MahJax env、`train_rl_v6`、2 envs × 8 steps：

- column 3 学习座位 / row 1 学习座位：`active_frac` 均值 **0.7344 / 0.2266**；col/row 参数 distinct；
- 但 held-out action KL vs BC 只有 **4.14e-5 / 4.69e-5**（TV 0.22–0.25%，top-1 一致 99.8–99.9%）；
- effective LR 3.9e-6 → 1.02e-5（30-step ramp，base 的 13–34%）；8 gradient steps vs 80-update 默认 1280；
- 4-wall 9-cell eval：`col_gain=M[bc,bc]-M[bc,col]=-0.1625`、`row_gain=-0.05`；
  12-wall 新 seed 复现 **0.00 ± 0.11 且符号翻转**；同 seed 跨进程在部分 wall 差 **0.15**；
- `M_diag` 在 4-wall 的 1 SE 内；LP `exploit=0` 是 3×3 solver 恒等式，不是收敛。

**结论**：column/row 接线在真实 env 中是正确的（3/4 vs 1/4、参数分化、矩阵非退化）；
8-update 是 wiring smoke，不是 BR；零/负增益首先来自 **BR 预算/调度 + 4-wall 评测功效**，
其次才是 **value head**。

### 5.2 Value head 真实结果

| 模型 | val rank CE | Brier | ECE |
|---|---:|---:|---:|
| frozen GRP | **1.1017** | 0.607 | 0.0064 |
| 旧 BC policy + 新 head（head-only，1 shard/1 epoch，+GRP distill） | 1.3351 | 0.724 | 0.024 |
| full BC 1 shard/1 epoch + rank CE + GRP distill | **1.1666** | 0.637 | 0.075 |
| uniform | 1.3863 | 0.750 | — |

full BC 1 epoch 仍差于 GRP（1.1666 > 1.1017）；trunk 训练比 head-only 好，但需要
**5 epochs × 4 shards** 或 GRP distillation 的完整 warm-start。若完整 BC 仍不过 gate，
可启用 `RNaDConfig.grp_bootstrap_target=True` / notebook `RL_GRP_BOOTSTRAP=True`：
用冻结 **public** GRP 作为非终局 bootstrap target（在线 head 仍是 baseline/价值头）。

### 5.3 本轮修复

- **BC GRP distillation**：`BCConfig.grp_distill_coef=0.5`；`train_bc` 增加 `grp_features` 与
  `-log π_head(GRP target)`；`evaluate_bc_val` 增加 `val_grp_ce`/`val_head_vs_grp_ce`；
- **value target**：tail bootstrap 改用 Polyak target head at `s_T`；新增 `grp_bootstrap_target` fallback；
- **诊断**：public `oracle_r2` 的 `y_true` 改为 `v_target_policy`（旧值等于 residual，R²≤0 是 bug）；
- **self-healing**：snapshot 每次成功 update 都保存，并包含/恢复 `params_target_head`；
- **aborted BR**：`V6RLResult.aborted/completed_updates`；`run_psro` 拒绝未完成 policy update 的 BR；
- **PSRO 数据**：payoff matrix 改用 **completed wall** 的公共交集（不再把 timed-out lane 当 pseudo-terminal）；
- **PSRO BR**：`reset_warmup_steps=min(30, br_updates//10)`；传入 `belief_t_cal`；断言 population 共享 belief；
- **PSRO 报告**：最终 history entry 补 null 键；note 用 `gain_ci[0]<=0`；strict `--opp-temperature`
  （greedy→0，sampled→1.0）；
- **GAE**：mixed/legacy 调用时，done 但未显式 terminated/truncated 的 step 停在 current value，不泄漏下一 episode；
- **算法层 true-return GAE**：`use_gae_advantage=True` 在 terminal utility 上做 turn-based
  GAE（γ=1, λ=0.95），policy advantage/value target 改用 return-based GAE；rank CE 仍用分布 target；
  BR trainer 和 pipeline smoke 默认启用；notebook `RL_USE_GAE=True`；
- **notebook**：`BC_GRP_DISTILL_COEF`、`[Value gate]` PASS/FAIL、`PSRO_META_WALLS=64`、
  `RL_GRP_BOOTSTRAP`、`--br-mode both`。

### 5.4 验证集

- `tests/test_v7_*.py` + `test_v6_compiled_eval` + `test_gae`：**52 passed**；
- 完整 pipeline smoke（含 full BC + GRP distill、legacy RL、public+column RL、GRP bootstrap、SD-TAP/eval）：
  **2 passed**（~5.8 min）；
- **run_psro 端到端**（full BC 1-epoch + distill；2 walls；2 updates；row+col；completed-wall common；
  completed=2 → 不被 aborted guard 拒绝）：
  - `it 0` K=1 value −0.05；row_gain **+0.025** CI [0,0.05]；col_gain 0；
  - `it 1` K=3 value **+0.0318** CI [−0.05,0.13]；`M_diag=0.175`（2 walls 的 sample 噪声，不足以下结论）；
  - 最终 history entry 有 null 键；note 正确打印且不 break；censoring/completed_walls 写入 history；
- **run_psro + true-return GAE + GRP bootstrap**（同一 full BC；2 walls；2 updates）：
  - row_gain **+0.075** CI [0,0.25]；col_gain 0；final K=3 value **+0.0021** CI [−0.05,0.1375]；
  - `M_diag=0.05`（2 walls 的 sample 噪声）；r2 现在反映真实 value head（−2.9 到 −422，head 仍差），
    不再是旧的 `y_true==residual` 构造性负值；
- 1-update / 1-wall / 8-update / 4-wall / 12-wall 真实实验如上；
- 改动文件 ruff clean。

### 5.5 仍未验证 / 边界

- 完整 BC 5 epochs/4 shards 是否能过 GRP gate（本地 1 epoch 1.1666 > 1.1017）；
- 真实 BR 32 envs × 256 steps × 80–200 updates、64–128 walls 的 gain（8-update/4-wall 不足）；
- neural column-BR 的收敛；full 4p Nash / full exploitability 不认证；
- 10d/M-League PSRO 仍需独立 `RuleSpec`/population；当前只做 per-call 零样本评估。

### 5.6 算力风险核验与规避（2026-11-29）

- **风险属实**：`run_psro` 初始 K=3（BC + rl_phase2 + rl_best），`PSRO_ITERS=2` 后 K=7；
  payoff matrix 每轮重算全部 cell：9+25+49=83 cell × 64 walls ×4 = 21,248 局；
  BR 2 modes ×2 iters ×80 = 320 updates；BC 5 epochs × 10 train shards；RL 1,000 updates；
  RL 周期评测 4×128 walls；`MAX_GAMES=10000` 仅在 conversion 时生效（实际数据 1,105 局）。
- **一处此前判断错误**：`CompiledDuplicateEvaluator` **已经 pmap 到所有 local devices**
  （`compiled_eval.py:70-71,196-197,226+`），T4×2 的 PSRO 评测是 2 GPU，不是单 device；
  之前的 PSRO 时间是保守估计。
- **规避 1：cell cache**（已实现并测试）。`payoff_matrix(..., cache=cell_cache)` 按
  `(candidate_tag, opponent_tag)` 复用未变化的 cell；frozen params + 同进程固定 seed 下
  与原重算等价。单测 `test_payoff_matrix_cache_reuses_frozen_cells_and_evaluates_new_ones`
  验证：首次 9 cell，同 population 0 新评测，新增成员 7 个新 cell。
  83 cell → 49 次评测（-41%）。
- **规避 2：首轮 PSRO 减配**：notebook 默认 `PSRO_ITERS=1`、`PSRO_META_WALLS=32`；
  1 代 gain 为正再升到 2/64。正确性不变（仍是合法 PSRO），只降低统计功效。
- **规避 3：RL 周期评测 64 walls**（最终仍 256）；选择噪声用 paired LCB 控制。
- **规避 4：MAX_GAMES=1000**（只有 `RUN_CONVERT=True` 才生效）；现有 1,105 局 shards 不受影响。
- **规避 5：先 BC value gate，再 RL，最后 PSRO**；gate 不过不要烧 5h RL。

更新后的 T4×2 预算（1,000 局数据）：主路径 ~8–10 h；首轮 PSRO 1/32/both ~1.5–2.5 h；
合计 ~10–12 h；2/64/both + cache ~13–16 h，需拆 session。
