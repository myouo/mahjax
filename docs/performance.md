# 性能优化与 Kaggle T4×2 训练指南

本文记录 Sovereign-Mahjong V6 在 `mahjong_rl` 中的性能体检、已落地的优化，以及
在 Kaggle（2× Tesla T4）上训练/评测时需要注意的事项。

> 结论先行：MahJax 论文里的 **1M~2M steps/s** 是 8×A100 上**纯 mahjax 环境**的数字。
> 本项目训练/评测跑的是完整的 V6 栈（BeliefNet + Analytical Trinity + Oracle + Policy
> + PPO/R-NaD 更新），在单张 6GB 笔记本 GPU 上稳态约 **500 sps** 是正常的，不要直接对标论文数字。

---

## 1. 体检环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA RTX 3060 Laptop, 6 GB |
| JAX | 0.12.1 (GPU) |
| 设备数 | 1 |
| 模型 | `ModelConfig()` 默认（4×128） |
| 评测协议 | 固定墙 Duplicate 1v3，`round_mode="half"`, `round_end="confirm"` |

---

## 2. 三个常见 JAX 性能陷阱的体检结果

### 陷阱 A：Batch 不足

| 路径 | 是否命中 | 说明 |
|---|---|---|
| 1v3 `evaluate_duplicate_1v3` | **命中** | 原 `chunk_walls=4` 只有 `4 walls × 4 seats = 16` 条并行 lane |
| 自对战 `train_rl_v6` | 不命中（本机） | `num_envs=32` 时已 compute-bound：32→64 吞吐不变 |
| `run_local_rl` 周期评测 | **命中** | 原 `chunk_walls=4`；已改为 16 |

训练侧实测（单张 3060 6GB，稳态 update 2）：

| `num_envs` | 每 update transitions | 稳态耗时 | 吞吐 |
|---|---|---|---|
| 32 | 8,192 | 16.5 s | 497 sps |
| 64 | 16,384 | 32.8 s | 499 sps |

> 结论：在单张 3060 上加大 batch 不会提速；它只是把每个 update 变长。
> **换到 2×T4（每卡 batch 减半）时结论可能不同**，需要按第 5 节重新扫 batch。

### 陷阱 B：Python 层逐步循环

主路径**没有**这个问题：

- 训练 rollout 在 `lax.scan` 内；
- 1v3 评测现在整体在一个 `lax.while_loop` 内；
- host 同步只发生在每个 update / 每个 chunk 的边界。

唯一例外是交互式路径：`mahjax/ui/match.py::play_out()` 与
`mahjong_rl/eval/review_server.py` 逐 action 执行 `jax.device_get`。
它们适合浏览器交互/复盘，**不要用来批量跑几百个半庄**。

### 陷阱 C：JIT 重编译

| 场景 | 原状态 | 现在 |
|---|---|---|
| `_CompiledDuplicateVsBCEvaluator` | params 作为 jit 参数，checkpoint 间不重编译 | 保持 |
| `evaluate_duplicate_1v3` | actor 权重闭包成常量，每次调用/每条规则重编译 | 仍存在（见第 6 节） |
| 跨进程 | 无持久化编译缓存，每次约 5~13 分钟 | 已启用 `~/.cache/jax_mahjong_rl` |

同一 B=32 训练配置的首个 update 实测：**806.8 s → 148.1 s（5.4×）**。

---

## 3. 第 4 个坑：Trinity 每步 ~32 次 GRP 前向

`mahjong_rl/algo/legal_ron.py::compute_analytical_trinity` 原先每个 env step 调用
`grp_fn` 约 32 次：

- 3 对手 × 3 分数档 single-ron：9 次
- 3 组 double-ron：3 次
- 3 档 self-win：3 次
- 8 种立听配置 × {自听, 未听}：16 次
- 当前局面：1 次

每次 GRP 内部还有 50 轮 Sinkhorn。现在把全部 hypothetical table 的特征堆叠起来，
做**一次 `jax.vmap(grp_fn)`**；当前局面的矩阵由调用方通过 `curr_mat=` 复用。

隔离微基准（32 张 table，真实 GRP 权重）：

| 版本 | 单次耗时 | 吞吐 | 子图编译 |
|---|---|---|---|
| 旧 | 9.65 ms | 3,315 trinity/s | 22.5 s |
| 新 | **2.48 ms** | **12,878 trinity/s** | **9.0 s** |

---

## 4. 1v3 评测的改造

原实现：外层 vmap(walls) → 内层 vmap(seats) → 每条 lane 独立 `lax.scan`，
固定跑满 `max_steps`（即使对局早已结束），且同时计算 candidate 与 baseline 两个 actor。

现实现（`mahjong_rl/eval/duplicate_eval.py::play_duplicate_chunk`）：

1. 把 `(walls × 4 seat rotations)` **展平成一条 lane 轴**，整批送进模型；
2. 整个 chunk 放在一个 `jax.lax.while_loop` 里，所有 lane 终止后立即退出；
3. 末尾不足一批的墙 **padding 到固定形状**，保证一次调用只编译一次；
4. 事件统计（和了/放铳/立直/副露）在 device 上累加，只把最终标量拷回 host。

实测（V6 vs BC，cap 1200）：

| 配置 | 编译+首跑 | 稳态 | 吞吐 |
|---|---|---|---|
| 旧：8 lanes（32 局） | 298.6 s | 58.2 s | 0.50 games/s |
| 新：32 lanes（32 局） | 233.5 s | 19.1 s | 1.67 games/s |
| 新：64 lanes（64 局） | 239.9 s | 22.8 s | **2.81 games/s** |

6GB 卡上 64 lanes 已实测可跑；更小的卡把 `--eval-chunk-walls` 降到 8。

#### 参数化编译评测器：`CompiledDuplicateEvaluator`

`mahjong_rl/eval/compiled_eval.py` 提供 params-as-args 的评测器：

- candidate policy/belief params 和 `w_rule` 都是 **runtime 参数** → 同一 baseline
  模式只编译一次；
- 两种 baseline 模式：`evaluate(...)` vs 3× V6 baseline（params），
  `evaluate_vs_rule(...)` vs `mahjax.rule_based_player`；
- joint actor 让 candidate 与 baseline **共享一次 obs/trinity 编码**；
- 内部用 `play_duplicate_chunk_joint`（早停 while-loop），并 `pmap` 到所有设备；
- `chunk_walls` 语义是**每卡**墙数。

实测（1×3060，8 墙 = 32 局，`max_steps=1200`，稳态）:

| 模式 | 稳态 | 吞吐 |
|---|---|---|
| params（vs 3× BC） | 10.8 s | **2.97 games/s** |
| rule（vs rule_based） | 9.9 s | **3.22 games/s** |

与旧 notebook 评测器（同配置 24.5 s）相比 **2.3×**；14 项指标与
`evaluate_duplicate_1v3` 及旧实现 **逐位一致（diff = 0）**。

> Notebook 的周期评测、final head-to-head 与 vs-rule 的多个 candidate 现在都走
> 这个类：params/rule 各编译一次，candidate 之间不再重编译。

---

## 5. Kaggle T4×2 训练指南

### 5.1 硬件差异

| 项目 | RTX 3060 Laptop | Kaggle 2× Tesla T4 |
|---|---|---|
| 显存 | 6 GB | 16 GB / 卡 |
| 设备数 | 1 | **2** |
| 精度 | FP32 / 无 TF32 | FP32、**FP16 Tensor Core**（无 bf16、无 TF32） |
| CPU/RAM | 本机 | GPU 会话 CPU/RAM 很有限（host 侧操作要省） |
| 会话 | 无限 | 有时限（GPU 配额约 30 h/周） |

### 5.2 多卡

- `run_local_rl --multi-gpu` 默认开启；`jax.local_device_count() == 2` 时会走 `jax.pmap`。
- 约束：`--num-envs % 2 == 0`，`--minibatch-size % 2 == 0`（默认 32 / 512 都满足）。
- `num_envs` 是**全局** batch，每卡只有 `num_envs / 2` 个环境。Kaggle 每卡显存 16GB，
  建议从 **`--num-envs 64`** 起步，再试 **128**，用日志里的 `sps` 判断拐点。
- 1v3 评测 `evaluate_duplicate_1v3` 和 `run_local_rl` 的周期评测
  (`_CompiledDuplicateVsBCEvaluator`) 都会 `pmap` 到所有设备；
  `--eval-chunk-walls` 的语义是**每卡**并发墙数（每卡 `4*N` 条 lane）。

### 5.3 编译缓存（Kaggle 上尤其重要）

```bash
# Kaggle 的 ~ 不跨会话保留；把缓存放到 /kaggle/working，并在会话结束时保存为 Output/Dataset
export JAX_COMPILATION_CACHE_DIR=/kaggle/working/.jax_cache
```

`mahjong_rl/jax_runtime.py` 会优先读取 `JAX_COMPILATION_CACHE_DIR`，否则用
`~/.cache/jax_mahjong_rl`。第二次同 shape 运行可省掉几分钟到十几分钟的编译。

### 5.4 一份推荐的 Kaggle 启动命令

```bash
python -m mahjong_rl.trainers.run_local_rl \
  --ckpt-dir /kaggle/input/sovereign-v6 \
  --out-dir /kaggle/working/sovereign_v6 \
  --num-envs 64 \
  --num-steps 256 \
  --eval-walls 32 \
  --eval-chunk-walls 32 \
  --checkpoint-every 25 \
  --num-updates 500
```

- `--eval-chunk-walls 32` = 每卡 32 墙 × 4 座位 = 128 lanes；16GB 卡可承受。
- **建议 `--eval-walls` 是 `--eval-chunk-walls × GPU 数` 的整数倍**（例如 2 卡、
  chunk=16 时用 `--eval-walls 32`），否则最后一批需要 padding，会重复跑一部分墙。
- 周期 checkpoint 写到 `/kaggle/working`，避免会话超时丢进度；`rl_resume_state.pkl`
  支持断点续训。
- 第一次运行仍会编译；之后同 shape 命中缓存。

### 5.5 评测方差

16 墙 = 64 局，95% CI 通常仍有 ±10 pt 量级。用于选 best checkpoint 建议至少
`--eval-walls 32`（128 局）；最终报告用 100+ 墙。

### 5.6 双卡上已修的一个崩溃点

`make_v6_policy_actor` 原本在 `jax.local_device_count() > 1` 时会对传入的
policy/belief/GRP 参数做 `np.asarray(jax.device_get(x))`，以便 pmap 干净复制。
但 `run_local_rl` 的周期评测是在 `jax.jit` **内部**构建 actor 的，此时参数是 tracer，
`np.asarray(tracer)` 会抛 `TracerArrayConversionError` —— 也就是 Kaggle 双卡一开
`--eval-every` 就会在第一次评测时崩。

现在改为：检测到 tracer 时跳过 host 转换，直接使用调用方已经复制/分片好的参数。
回归测试：`tests/test_v6_multigpu_trace.py`（在单卡机器上把
`jax.local_device_count` 伪装成 2 来验证）。

### 5.7 建议的 batch 扫描

Kaggle 每卡只有 `num_envs / 2` 个环境；T4 单卡比 3060 慢，但 16 envs/卡 仍可能偏小。
用 4 个 update 扫一遍；**第 1、2 个 update 各含一次编译，只有第 3/4 个 update 是稳态**：

```bash
for B in 128 256; do
  echo "=== num_envs=$B ==="
  python -m mahjong_rl.trainers.run_local_rl \
    --out-dir /kaggle/tmp/bench_b$B \
    --num-envs $B --num-steps 256 --num-updates 4 --warmup-updates 0 \
    --eval-every 0 --checkpoint-every 0 --log-every 1 --no-resume \
    2>&1 | grep -E "\[RL |envs="
done
```

#### Kaggle 2×T4 实测（2026-11，`minibatch_size=2048`）

| `num_envs` | 每卡 envs | upd 3 稳态 | upd 3 耗时 | 备注 |
|---|---|---|---|---|
| 32 | 16 | **1,174 sps** | 7.0 s | upd 1 ≈ 252 s，upd 2 ≈ 182 s |
| 64 | 32 | **1,486 sps** | 11.0 s | upd 1 ≈ 208 s，upd 2 ≈ 186 s |
| 128 | 64 | **1,767 sps** | 18.6 s | 热缓存 upd 1/2 ≈ 72/61 s |
| 256 | 128 | **1,902 sps** | 34.5 s | 冷缓存 upd 1/2 ≈ 229/206 s |

结论：
- 128→256 只提升 **+7.6%**，边际递减已经很明显；**256 是当前 T4×2 的吞吐上限，不建议再上 512**。
- 不要用均值 `(upd2+upd3)/2` 当稳态：upd 2 含一次性编译，会把结果压低约 2×。
- 第 2 个 update 的编译来源尚未定位；可用 `JAX_LOG_COMPILES=1` 观察是哪个 pmap 图。
- `--minibatch-size` 必须能被 `2` 整除（默认 512/1024 都可以）。

#### 总步数预算与墙钟（重要）

`num_envs` 改变的是**每个 update 的数据量**。要比较“跑完同样多数据谁更快”，用
`sps`；要比较“同样 update 数谁更快”，必须把数据量一起算。

| 方案 | 总环境步数 | updates | 稳态墙钟（不含编译/评测） |
|---|---|---|---|
| B=64 / 1000 upd | 16.4M | 1000 | ~3.1 h |
| B=128 / 500 upd | 16.4M | 500 | ~2.6 h |
| **B=256 / 250 upd** | 16.4M | 250 | **~2.4 h** |
| B=256 / 1000 upd | 65.5M | 1000 | ~9.6 h（接近/超过单次 Kaggle 会话舒适上限） |

如果选择 B=256 但想保持原来的训练预算（约 16.4M 步），把所有**以 update 计**的
调度按 `64/256 = 1/4` 缩放：

```text
RL_NUM_UPDATES            1000 -> 250
RL_WARMUP_UPDATES           80 -> 20
RL_PFSP_SNAPSHOT_INTERVAL  200 -> 50
RL_EVAL_EVERY              250 -> 62
RL_VERSION_EVERY           250 -> 62
```

B=128 则按 `1/2` 缩放（500 / 40 / 100 / 125 / 125）。

#### batch 和“更新预算”要一起看

`sps` 只是吞吐；每个 update 的数据量是：

```text
transitions_per_update = num_envs × num_steps
wall_time ≈ total_transitions / sps
```

- **固定总环境步数**（推荐）：B=128 的 `sps` 比 B=64 高约 1.19×，所以同样的
  总步数会快约 1.19×。
- **固定 `num_updates`**：B 加倍 = 每个 update 的数据量和梯度 minibatch 数都加倍，
  墙钟也近似加倍。以 1000 updates 为例：
  - B=64（32/GPU）：16.4M steps，约 11.0s/update → **~3.1 h**
  - B=128（64/GPU）：32.8M steps，约 18.6s/update → **~5.2 h**
- 如果你只想把原来 B=64/1000 updates 的预算跑快，改成 B=128 时把
  `RL_NUM_UPDATES` 减半到 500，并把所有**以 update 计**的调度一起减半：
  `RL_WARMUP_UPDATES` 80→40、`RL_PFSP_SNAPSHOT_INTERVAL` 200→100、
  `RL_EVAL_EVERY` 250→125。这样总步数和训练节奏基本不变，墙钟约快 1.19×。
- 如果你愿意用更大的 batch 换更多数据/梯度步，保持 1000 updates 也可以，
  但要接受 ~5.2 h 的训练时间。

### 5.8 Kaggle 会话与磁盘

- `rl_resume_state.pkl` 包含 policy/BC/ρ-base/Oracle/Belief 权重、Adam 状态、
  PFSP pool 和 outer snapshots，会随训练变长而变大。`--checkpoint-every 25`
  在 Kaggle 上可能每次写几十~上百 MB；长跑建议 `50~100`。
- 把 `--out-dir` 指向 `/kaggle/working/...`；会话超时后用同一目录 `--resume`
  续训（默认开启）。
- `--ckpt-dir` 指向只读的 `/kaggle/input/<dataset>` 即可。

### 5.9 Kaggle 上线检查清单（按顺序执行）

- [ ] **回归**：`python -m pytest tests/test_v6_multigpu_trace.py -q`
      （确认双卡 tracer 修复生效）
- [ ] **缓存**：`export JAX_COMPILATION_CACHE_DIR=/kaggle/working/.jax_cache`
      （会话结束可把它作为 Output/Dataset 保存，下次继续复用）
- [ ] **TPU batch 预设**：Notebook 按芯片固定 `_PER_DEV_*`（v5e-8: 32 env/chip、
      256 minibatch/chip；v5e-1/v6e-1 见第 2 节），并在启动时打印 per-device 告警、
      rollout env/chip 告警和 0/1 号芯片牌山一致性检查。**没有单独的 batch sweep 单元**；
      要 A/B 时直接改 `_PER_DEV_RL_ENVS` 等常量并观察 HBM/`sps`。
- [ ] **评测参数**：`--eval-chunk-walls` 是**每卡**墙数；
      `--eval-walls` 取 `chunk_walls × 设备数` 的整数倍，避免 padding 浪费
- [ ] **checkpoint**：`--checkpoint-every 50~100`，输出到 `/kaggle/working`
- [ ] **正式训练**：先跑 20 个 update（同时把 `RL_WARMUP_UPDATES` 设为 0/5），
      确认 `approx_kl`、entropy、eval pt 与参考同量级，再恢复完整 `RL_NUM_UPDATES`。

当前 Notebook（`notebooks/sovereign_mahjong_v6_kaggle.ipynb`）已经：
- 默认拉取 `v7-correctness` 分支（合并回 main 后改回 `main`）；
- 第 2 节使用 per-chip 保守预设 + preflight，不再包含 GPU batch sweep；
- 所有阶段（Phase 0 / RL / SD-TAP / 评测 / HF）都可在 Notebook 内按序运行。

### 5.10 训练稳态的时间构成（实测）

用 `MAHJAX_PROFILE=1` 跑 3 个 update 可以打印每个阶段的耗时：

```bash
MAHJAX_PROFILE=1 python -m mahjong_rl.trainers.run_local_rl \
  --num-updates 3 --warmup-updates 0 --eval-every 0 --checkpoint-every 0 --no-resume
```

**阶段级（B=32，单卡 3060，稳态 update 2/3）：**

| 阶段 | 占比 |
|---|---|
| rollout | ~43% |
| policy update (PPO + R-NaD) | ~42% |
| oracle update | ~10–14% |
| prepare（含 BC/rho 全量前向） | ~1.5% |
| host probe / metrics / health | <1% |

**rollout 内部单步组件（B=128，单卡 3060；各组件单独 jit，非严格可加）：**

| 组件 | 耗时 |
|---|---|
| `env.step`（合法动作） | 9.6 ms |
| trinity（4 次 batched GRP） | 3.8 ms |
| policy forward（self-play；PFSP 再 ×1） | 3.5 ms |
| belief forward | 2.4 ms |
| oracle forward | 2.1 ms |
| `encode_oracle_planes` | 1.9 ms |
| `grp.apply`（EMA next） | 1.7 ms |
| `encode_obs_v6` | 1.1 ms |

注意：`env.step` 在 128 envs 时受占用率限制；官方
`benchmarks/step_speed.py --batch 256` 的 `half` 是 **6.25 ms/step（256 envs，
约 41k env-SPS）**，到 256 envs/卡时 env 的占比会下降。

结论：
- **训练的大头是模型 forward + policy update**：rollout 中 belief/policy/oracle/
  trinity/grp_ema 合计约 55–60%，env + obs 约 40%；policy update 又占 update 的 42%。
- `prepare` 虽然包含一次全量 BC 前向，但只占 ~1.5%，不是优化重点。
- `lax.scan(unroll=2)` 实测无收益（rollout 5.31s vs 5.07s，编译时间翻倍），不采用。

### 5.11 训练稳态 profile 与 host 气泡（2026-11 复核）

在 1×RTX 3060 6GB 上，用 `MAHJAX_PROFILE=1` 重跑 3 个 update（bf16、B=32×T=64、
`reset-mode=gated`、已包含 batch-level auto-reset 修复）：

| 阶段 | upd 2 | upd 3 |
|---|---:|---:|
| rollout | 0.83 s (53%) | 0.81 s (39%) |
| policy update (PPO + R-NaD) | 0.57 s (37%) | 1.13 s (54%) |
| oracle update | 0.07 s (4%) | 0.08 s (4%) |
| prepare（BC/rho 等） | 0.03 s (2%) | 0.03 s (1.4%) |
| health probe | 0.04 s | 0.05 s |
| deck probe / metrics | 0.00 s | 0.00 s |
| **total** | **1.56 s** | **2.10 s** |

稳态 rollout + policy update 约占 **90–95%**；host 侧（prepare/deck probe/metrics/
health）约 **3–5%**。所以同步 PPO 的“GPU 等 CPU / CPU 等 GPU”不是主要问题，主要
时间是两个 GPU 阶段本身。

**本地 batch sweep 参考（1×3060，bf16，T=256，minibatch 512，4 updates）：**

| `num_envs` | upd 1（含编译） | upd 2/3/4 | 稳态 sps |
|---|---|---|---|
| 32 | 91.7 s | 6.1 / 6.2 / 6.0 s | **~1,344** |
| 64 | 127.5 s | 11.0 / 10.9 / 11.1 s | **~1,488** |

- B=64 比 B=32 高约 11%；这是 3060 的参考，不代替 TPU 的 sweep。
- 与 5.10 的旧 fp32/旧 reset 的 497 sps（B=32）相比，bf16 + batch-level reset
  合计约 **2.7x**；upd 1 含编译，只认 upd>=3。

**已修的大头：trainer auto-reset。** 旧的 `lax.cond(done, env.init, raw_next)` 在
`vmap` 下每 lane 复制 22 MiB yaku 表；`benchmarks/rollout_reset.py` 在 B=128：
per-lane **25.46 ms/step** → 批量 gated **3.06 ms/step**（`select` 3.47 ms/step，
两者逐位一致）。`train_rl.py` 的 `--reset-mode {gated,select}` 用于 TPU A/B。

> 注意：5.10 的组件表是旧测量。本次复核 `benchmarks/step_speed.py --batch 128
> --steps 64` 的 `half` 是 **2.94 ms/step**；5.10 的 9.6 ms 很可能把逐次 `jax.jit`
> dispatch 开销也算进去了，以新测量为准。
>
> Profile 标签 caveat：`rollout_fn` 是异步 dispatch，旧版 `_prof_mark("rollout")`
> 在 dispatch 后立即收尾，而随后 deck probe 的 `device_get` 才真正等待 rollout；
> 于是 rollout 的设备时间会记到 `deck_probe` 名下。代码现在在 profiling 时先
> `jax.block_until_ready(env_state)` 再记 `rollout`（`MAHJAX_PROFILE=0` 时无此同步）；
> 上表的 rollout 是 rollout 设备时间，deck probe 只是 host 拷贝。

**剩余 host 气泡（不是 CPU 特征拼装问题，状态/特征已经在设备上）：**
- **Oracle replay**：每个 update 把 13 个 key `device_get` 到 host，再逐 minibatch
  `device_put` 回来（`train_rl.py:1674/1690/1702/1707`）。在弱 Kaggle/Colab CPU 上
  预计 5–10%。优化：replay 常驻设备（用 HBM 换 host 带宽），或双缓冲预取下一次
  update 的 replay。
- `distinct_deck_ratio` 的 deck probe（`1645`）每个 update 同步一次；profile 里约 0，
  但可改为设备端哈希 / 每 N 个 update 检查。
- metrics 的 ~8 个标量 `device_get`（`1862-1879`）可合并成一次。
- self-healing probe（`health`）约 0.04–0.05 s/update，可按 `audit_interval` 降低频率。

这些在 3060 上合计约 3–5%；在 TPU/Colab 的弱 host 上以实际 `MAHJAX_PROFILE=1` 为准。

**不建议的架构（已评估，勿踩）：**
- **GPU0 rollout / GPU1 learner 双缓冲**：当前 rollout 和 update 都 `pmap` 到全部
  设备（`train_rl.py:824/1187/1243/1403`，更新里有 `psum/pmean`）。拆成 r/l 后每阶段
  速度 ×N/r、×N/l；由 `max ≥ 加权平均` 得 `max(NR/r, NU/l) ≥ R+U`（同步总时间）。
  2 卡 1/1 在本次 profile 的阶段比例下是净亏；8 TPU 的任意整数拆分也不会低于同步
  总时间，最多持平。只有当某一阶段不占加速器（CPU env/数据加载）时才可能赢。
- **C++/Rust VecEnv + 释放 GIL**：`mahjax` 是 JAX 环境，`lax.scan` 编译执行，训练
  路径没有 Python 逐步循环/GIL；host VecEnv 会引入每步 CPU↔GPU state/action 传输，
  并丢掉 `vmap`/`scan` 融合，预计更慢。它只适合“CPU 环境 + GPU learner”的另一种
  架构，不是当前 PureJaxRL 栈。

### 5.12 2026-11-29 审计修复（已落地）

按 5.11 的审计结论逐项修复；每项都保持默认 fp32/默认路径的数值语义不变。

**trainer（`mahjong_rl/trainers/train_rl.py`）**
- **pmap 不再静默降级**：`num_envs`/`minibatch_size` 不能被设备数整除时直接抛
  `ValueError`（单卡调试用 `--no-multi-gpu` 显式降级）；`epoch_scale` 只在 pmap
  时乘设备数，单卡不再把计数放大 8x。
- **resume 校验升级**：从“只比 shape”改为同时比 PyTree 结构、每个 leaf 的
  shape/dtype，并对 policy/BC/rho/belief/oracle/target head 强制 fp32；旧的
  bf16/fp16 或不同 optimizer 树的 checkpoint 在编译前报错。
- **对手缓存**：`id()` 改为对象 `is` 比较，杜绝 deque 逐出后地址复用导致静默
  选错对手。
- **metrics 设备端累加**：每个 minibatch 的 27–28 个标量不再逐个 `float()`
  同步；整个 update 只做一次 `device_get`。
- **alpha/entropy**：`_rep` 从每个 minibatch 提到每个 update 一次。
- **Oracle replay**：先在设备上 `flatnonzero(round_valid)` 再 `device_get(sel)`，
  只搬有效行；不再把 13 个 key 的整批（0.6–4.9 GB）搬到 host 再 mask。
- **self-heal 快照**：TPU 上 `save_checkpoint(to_host=False)` 直接保存设备端
  数组，去掉每个健康 update 的 ~30 MB 同步 D2H 拷贝（JAX 数组不可变，旧迭代
  安全）；6 GB 调试 GPU 上仍保留 host 副本，避免三份 ~30 MB 常驻把 CUDA graph
  实例化推到 OOM。
- **checkpoint → 评测**：新增 `on_checkpoint_state`，评测直接复用刚写入的
  payload，不再重新 pickle.load 同一个 34–74 MB 文件。
- **GRP_EMA 延迟**：rollout 只存 29 维 `grp_ema_feat`；prepare 里对所有 transition
  做一次大 batch 的 GRP 前向（不再每个 scan step 一次小前向），数值不变。

**env（`mahjax/`）**
- **下一局只 deal 一次**：`_apply_action_with_prepared` 把已经算出的
  `prepared_next_round` 返回给 `env.step`，`_start_next_round_or_end_game`
  复用同一份（deal 只依赖 key/constants/config，逐位相同）；auto 模式不再每步
  洗两次 136 张牌。
- **立直/向听 top-14**：`Hand.can_riichi` 和 `_riichi` 只对手里 ≤14 种牌做
  `is_tenpai`（34→14 次 34-way `can_ron` 扫描，逐位等价）；`Shanten.discard`/
  `detailed_discard`/`detailed_discard_shanten` 同样只扫持有的牌（非持有格仍填
  原 sentinel），34→14。
- **yaku lookahead 4 lane**：discard 只判 3 家 RON + 下家 TSUMO；kan 只判 3 家
  抢杠 + 杠者岭上；其余 4 个从未被读的 (player, column) 不再计算。
- **Shanten 表 2-bit 打包**：`(2_031_250, 9)` uint32（69.7 MB）→ 每行 9×2 bit
  的 uint32（7.75 MB）；`Shanten.normal` 的 36 次 gather 变 4 次 + 移位。

**models / 数据 / Phase 0**
- **trinity 一次 GRP**：31 张 hypothetical table（9 RON + 3 双响 + 3 自摸 +
  16 流局）拼成一次 `_batched_grp_utility`，不再 4 次 vmapped GRP/Sinkhorn。
- **`_exact_shanten_4`**：`Shanten.normal` 只算一次（旧代码 `number()` 与
  `normal()` 各算一次）。
- **bf16 trajectory 存储**：`compute_dtype=bfloat16` 时 `planes`/`oracle_planes`
  直接存 bf16（模型第一层本来就会 cast），fp32 默认路径不变。
- **prepare 的整份转置拷贝**：大张量从 scan 的 `(T,B,...)` 直接 flatten，派生
  小张量用 `_flat_bt` 转回同一 T-major 行序；省掉一次数百 MB 的 trajectory 复制。
- **converter 座位序**：`init_wind = (seat - 首局 oya) % 4`（不再是 0,1,2,3），
  同时用于最终 rank tie-break 和流局供托归属；`honba` 保持 int32。
- **Phase 0-B/3 多卡**：`train_grp` / `distill_sdtap` 增加 pmap 数据并行
  （grad pmean、batch 分片、结束 unreplicate）；v5e-8 不再只用 1 个 chip。
- **Phase 0 校验评测**：`run_phase0` 改用 `CompiledDuplicateEvaluator`，3 条
  规则共享一次编译（params/w_rule 都是 runtime 参数）。
- **ShardBatchLoader**：`drop_last=True` 时短尾 batch 不再以 ragged shape 进入
  pmap（避免一次重编译/非整除）。

**本地复测（1×RTX 3060）**
- `benchmarks/step_speed.py --batch 128 --steps 64`：`half` **1.73 ms/step**
  （本次；5.11 的旧测量是 2.94 ms/step，包含旧的 env 路径），
  `single` 1.55、`confirm` 1.80；env 之外的部分未变。
- `benchmarks/rollout_reset.py` 的 gated/select 仍是 3.06/3.47 ms/step。
- **端到端 4-update profile**（B=32×T=64，bf16，`XLA_FLAGS=
  --xla_gpu_enable_command_buffer=`，3060 6GB）：

  | 阶段 | upd 2 | upd 3 | upd 4 |
  |---|---:|---:|---:|
  | rollout | 1.46 s | 1.43 s | 1.49 s |
  | prepare | 0.03 s | 0.03 s | 0.03 s |
  | oracle update | 0.66 s | 0.57 s | 0.58 s |
  | policy update | 0.76 s | 0.76 s | 0.80 s |
  | health | 0.05 s | 0.05 s | 0.05 s |
  | **total** | **2.97 s** | **2.85 s** | **2.96 s** |
  | **sps** | **~703** | **~733** | **~706** |

  prepare 已从 5.11 的 0.03 s 保持/略降，host 阶段合计仍约 3%；rollout 里
  policy+belief+oracle 三个前向占大头。注意本表关闭了 CUDA command buffer：
  6 GB 卡在 upd 2 会因 CUDA graph 实例化 OOM（103 个存活 graph）；关掉 graph
  后可稳定跑完 4 个 update。GPU 上 self-heal 快照因此保留 host 副本。
- `pytest tests`（排除 `tests/ui` 与已单独跑的 pipeline smoke）：**299 passed,
  1 skipped**；`tests/mahjong_4p` 152 passed；trinity/legal_ron、oracle/优化、
  converter roundtrip、2×CPU-device pipeline smoke（Phase 0-A/B/C → RL →
  SD-TAP → 评测）全绿；`freeze_belief=False` 的 warmup/full 路径也做了 1 设备
  smoke；在真实 resume checkpoint 上验证了新的结构/dtype/fp32 校验并能继续训练。

**仍未做（有明确原因）**
- **下一局 init / 稀有条目的 lane compaction**：`_advance_to_next_decision` 的
  rinshan/riichi/kan 分支和 `_init_for_next_round_from_prepared` 仍对所有 lane
  计算；batch 级 `any(round_ended)` 在 B≥128 时几乎恒真（每步 ~1-(0.9)^128），
  scalar gate 无效。真正收益需要“external round 模式 + 固定容量 ended-lane
  compaction”，属于 env 状态 API 改造（预计 env 的 20–27%，端到端 ~5–7%）。
- **`donate_argnums`**：会与 self-heal 的设备端快照共享旧 buffer，除非把快照改回
  host 拷贝；收益约 20–25 MB/次，暂不换。
- **Oracle 的 prior Sinkhorn 复用**：需要把 GRP 的 temperature/iters 与
  `tau_prior` 的相等关系显式化，收益 1–2%，风险大于收益。
- **observation 的 `_dcw` 34×34**：等待牌与手牌无关，无法用 top-14 剪枝。
- **数据 builder / review server 的 per-file jit**、**Phase-0 `evaluate_*` 的
  逐 batch 同步**：一次性/交互路径，不在 RL 稳态。


### 5.13 2026-11-29 二次核查：donate / scatter / checkpoint / trivial / 学习信号

逐条核查用户提出的 5 个问题；结论按“真实 / 部分真实 / 不成立”标注。

**1) `donate_argnums`：没有用是事实，“大量无意义拷贝”不成立（部分真实）**
- 全仓库 grep 0 处 `donate_argnums`。JAX 是纯函数式，参数/优化器状态/env_state 更新确实会产生新缓冲区。
- 但本环境的 **env_state 只有 0.35 MB @ B=128**（实测），不是“庞大”；轨迹（planes 等）才是大对象。
- 已加安全 donation：rollout 的 `env_state`（arg0）、`_desync` 的输入 batch、`train_grp`/`distill_sdtap` 的 params/opt。profile 中 rollout 仍 1.52–2.06 s、policy update 0.74–0.81 s，与未 donation 的 1.43–1.49 / 0.76–0.80 s 无显著差异；**update 是 compute-bound，不是 copy-bound**。
- RL 的 params/opt 不能安全 donate：`params_target_head = extract_rank_head(params_pi)` 与 params_pi 共享叶子；TPU self-heal 快照保存 `_unrep(params_*)` 的设备视图。对 minibatch/轨迹尝试 donation 时 JAX 直接警告
  “Some donated buffers were not usable”（XLA 无法复用）。要 donate params 必须复制 target head 和 3 份 rollback 快照（约 90 MB HBM + 每次健康 update 一份设备拷贝），收益不明；未做。

**2) 高频 `at[...].set`：数量真实，但不是实测瓶颈（部分真实）**
- `mahjax/` 共 224 处 `.at[`（`logic.py` 142，`hand.py`/`env.py` 等其余）。
- GPU 上把 `jax.vmap(env.step)` 编译成 HLO：**982 个 `dynamic-update-slice`、0 个 `stablehlo.scatter`、0 个 `stablehlo.copy`**，另有 2,688 个 fusion；CPU HLO 是 0 DUS / 7,042 fusion。也就是说 `.at` 被 lowering 成 DUS，而不是“零散 copy 内核”；XLA 已大量融合。
- 状态总量 0.35 MB @ B=128，env.step 1.73 ms（~13.5 µs/env-step）；非连续访存不是主要带宽问题。剩余 DUS 基本是“每个 state 字段一次写”；把它们合并成一次向量化操作需要 packed state / bitmask 布局（跨 hand/river/meld/mask 的大改），局部 `where` 不会减少 DUS，风险高。更大的 env 成本仍是 all-branch action 与 rare-event 分支（见 5.12）。

**3) 每 50 轮 checkpoint + HF 上传：完全真实，已修**
- notebook 的 `VersionedEvalTracker.handle_checkpoint` 原来在**每个** `RL_CHECKPOINT_EVERY=50` 都同步调用 `upload_checkpoints_to_hf`（即使 version/eval 没到），并且 `need_ver/need_eval` 时重新 `pickle.load` 刚写的 40–75 MB resume 文件。本地 `pickle.load` 40 MB 约 **3.4 s**，`pickle.dump` 约 **0.04 s**（写盘不是大头，网络 commit 才是）。
- 已改为：`on_checkpoint_state(completed_upd, payload)` 直接复用内存 payload（不再重读）；HF 上传放到**单个后台线程 + 合并 pending**，训练循环不阻塞；最后一个 checkpoint `final=True` 时 join；cell 26 最终同步上传前 `flush_hf_uploads()`。`upload_checkpoints_to_hf` 仍每 50 轮触发，但不再卡 ETA。
- eval（每 `RL_EVAL_EVERY=250`）仍是同步的，因为它在 GPU 上跑 Duplicate 1v3，后台跑会与训练抢 GPU/OOM；若要把这部分也移出关键路径，需要单独的设备/时间片。

**4) 单合法动作（Trivial Steps）：真实，但“20–40% 算力”与“算梯度”不成立（部分真实）**
- rule-based 64×256 实测：**17.0% 的决策 n_legal==1**；其中 **79% 是立直后的强制摸切（TSUMOGIRI，945/1190）**，947/1190 发生在立直玩家身上。n==2 占 37.2%，n≥3 占 46%。
- `compute_policy_loss_v6` 已经 `active_mask = learning_seat & (num_legal >= 2)`，**这些步不进入 policy/value 梯度**；“存进 PPO buffer 算梯度”对 policy 是假的。它们仍会进入 rollout 的 policy/belief/oracle 前向、oracle/belief 的 minibatch 预处理和轨迹存储。
- 已实现 opt-in `auto_skip_forced`（env/RLConfig/`--auto-skip-forced`），逐位等价测试和 2×CPU-device pmap smoke 通过。**但在固定 T=64 时它让 rollout 从 1.53 s 升到 1.84 s（+20%），总时间 2.36→2.72 s（即使 oracle 已冻结）**：vmap 下的 batch-level while 会对所有 lane 执行额外 env step，而模型调用数仍是每个 scan step 一次；它只是把“强制步”替换成更晚的真实决策，不减少 forward 次数。规则样本中相同 engine steps 下 policy 调用可少 ~6.8%，但固定 `num_steps` 下是净亏。
- 因此 notebook 默认 `RL_AUTO_SKIP_FORCED=False`；若要用它，需把 `RL_NUM_STEPS` 按跳过比例调小（换取决策密度/engine 覆盖），或改成 segmented/compacted rollout（复杂）。**不要期望它单独提速。**

**5) 学习信号：部分判断成立，但 bc_kl 不是惩罚，b_r/b_o 不是进度指标**
- `bc_kl` 在 `compute_policy_loss_v6` 里只是**诊断**；真正的 anchor 是 `alpha_rnad * KL(pi || rho)`，`rho` 由 10% BC + 0.5% uniform + rho_base 混合，`alpha_rnad` 从 0.12 退火到 0。把 `bc_kl≈0.10` 当成“惩罚权重太死”是误读。
- `b_r/b_o` 是 policy head 的两个 **scalar physics gate**（`beta_risk/offense = 3*sigmoid(raw)`，BC 初始化 raw=-1.5）；本地 BC 学到的 beta_r=1.849、beta_o=0.514，RL 4 个 update 在 lr=3e-5 下几乎不变；把 lr 提到 1e-4 后 `approx_kl` 从 ~0.0001 升到 ~0.0003–0.0004、`bc_kl` 升到 ~0.002，但 **b_r 仍是 1.849**。它们对 logits 的梯度本身很弱/近正交，不适合当“学习进度”。要看 `approx_kl`、entropy、eval pt。
- `approx_kl` 本地 lr=3e-5 时 ~0.0001，用户日志 0.002；都远低于 PPO 常用 0.01–0.03。`policy_lr=3e-5`（notebook 默认）比常见 PPO 低约一个数量级，且没有全局 LR 衰减（只有 outer-reset warmup 与 self-heal）。这是“步子小”的直接原因；建议做 1e-4 / 3e-4 的 A/B，观察 `approx_kl`、entropy、eval pt，而不是调 b_r/b_o。
- `ora_ce`：GRP 目标分布的 4-seat 总熵约 4.18 nats（per-seat ~1.045），oracle CE 1.07 已接近每 seat 的熵 floor；在 `use_public_value=True` 时 Oracle 只是 auxiliary（policy target 用 rank head，`raw_adv` 也走 public 路径），继续训练它约 20% update。已加 `--freeze-oracle-after-warmup`（notebook 默认 True）：profile oracle_update 0.57–0.66 s → 0，总 2.85–2.97 → 2.36–2.43 s（~18–20%），warmup 仍训练它并通过 readiness gate。
- `p_rii` 稀疏是真的：rule-based 的立直机会约 2.36% of active decisions（用户 n=346/32768 ~1%）；`p_call` 机会约 **18.1%**，并不算极稀疏，`p_call` 0.22→0.12 的波动更可能是 policy/advantage 噪声而非样本量。`riichi_pg` 在 n~346 时 ±0.005 的波动符合噪声。若要提高关键决策权重，应做 **stratified minibatch / row weight（riichi/call）**，而不是过滤强制步（强制步本来就被 policy loss mask 掉，不会提高 active batch 的立直比例）。

**验证**：env `_step_once` 重构后 `test_vmap_step` + audit/riichi/furiten/kan/abortive 共 **43 passed**；2×CPU-device 全流水线 smoke **2 passed**；auto-skip 的逐位等价测试与 1/2-device trainer smoke 通过。notebook 默认改为
`RL_FREEZE_ORACLE_AFTER_WARMUP=True`、`RL_AUTO_SKIP_FORCED=False`（后者在固定 T 下净亏，见上）。



### 5.14 2026-11-29 第三轮：把可自动化的瓶颈落地

这一轮把上一节里“确定值得做、但需要代码”的项目都落地了；TPU batch 选择当时做成了自动 sweep，随后的 Notebook 重写已移除该单元，改为按芯片固定保守预设 + preflight（见 5.15/5.16）。

**1) TPU per-chip batch：历史实现（已由固定预设取代）**
- 当时在 cell 6 用 `PERF_BENCH_BATCHES` 扫描 `[128, 256, 512, 1024]`，并把 steady sps 最优的 `num_envs` 写回 `CFG`；`AUTO_APPLY_SWEEP_BEST=True` 时按 `new_envs/old_envs` 反比缩放 update 级 schedule。
- 该 sweep 已在 Notebook 重写中删除：它会把一次 Kaggle 会话的很大一部分时间花在探测上，且 TPU 的 HBM 边界比 GPU 更敏感。现在第 2 节固定 per-chip 预设并打印 preflight 告警；需要 A/B 时手动改 `_PER_DEV_RL_ENVS`。
- 保留下来的相关优化：`--freeze-oracle-after-warmup`、`--target-kl`、riichi/call 权重和 auto-skip 开关都与训练配置一致。

**2) Oracle 的 rollout forward 也跳过（public-value, warmup 后）**
- 之前只冻结 Oracle update（0.57–0.66 s→0）；这次把 `_rollout_single_dev` 加了一个 **static `use_oracle`** 分支：public-value 且 `train_oracle_after_warmup=False` 时，`oracle_net.apply`、`encode_oracle_planes` 和 bootstrap Oracle 前向全部跳过，trans 里写零；warmup 仍然训练并通过 readiness gate。
- 3060（B=32×T=64，bf16，command buffer 关闭）：
  - 只冻结 update：rollout 1.52–1.53 s，总 2.36–2.43 s；
  - 再跳过 forward：rollout **1.20–1.32 s**，总 **2.04–2.16 s**（upd2–5），相比原始 2.85–2.97 s 约 **-27%**。
- 1-device jit 与 2×CPU-device pmap 的 public/no-oracle smoke 均通过；legacy `use_public_value=False` 始终走 Oracle。

**3) PPO KL-targeted LR controller（默认关闭，notebook 开启）**
- `RNaDConfig.target_kl`（0=off）；当 >0 时，用当前 update 的 `approx_kl` 缩放下一 update 的 policy LR：
  `scale *= sqrt(target_kl / max(approx_kl,1e-8))`，clip 到 `[0.25x, 8x]`，与 healer LR scale、outer-reset warmup 相乘。
- notebook `RL_TARGET_KL=0.01`；本地 5-update profile 的 `lr` 从 3.9e-6（warmup frac）升到 3.84e-5→4.56e-5→5.28e-5→6.0e-5，`approx_kl` 从 ~0.0001 升到 0.0013–0.0019，`rnad_kl`/`bc_kl` 也随之上行；`b_r` 仍 1.849（再次说明它不是进度指标）。
- 控制器只在 policy update 后调整、下一 update 生效；保存/恢复 `kl_lr_scale`。

**4) 稀有决策加权（默认关闭，notebook 开启）**
- `RNaDConfig.riichi_loss_weight/call_loss_weight`（默认 1.0 = 原 masked mean）；`compute_policy_loss_v6` 对 PPO/R-NaD/shield/entropy 使用按行权重的 masked mean：
  riichi 行 × `riichi_loss_weight`，有 call 合法动作的行 × `call_loss_weight`。
- notebook 设 `1.5` / `1.2`（温和 A/B；设 1.0 关闭）。value/rank 头不参与这个权重，仍用全部 `num_legal>=2` 行。
- `active_frac`、`eff_policy_lr`、`kl_lr_scale`、`rnad_kl`、`p_call(n=...)` 都进了日志，方便判断是 PFSP 稀疏、anchor 还是 LR。

**仍未做（结构性/需 A/B）**
- **PFSP 的 `p_opp` 在 learning seat 上的多余 forward**：PFSP lane 仍是“p_pi 全跑 + p_opp 全跑”；冻结座位上的 p_pi 还被 value/rank 用着，不能简单删；learning seat 上的 p_opp 约占 15.6% env 的 policy 前向。真正的修法是按 `is_learn` 做 seat-split/compacted policy forward；在 TPU 小 batch 下拆小 batch 可能反而降低 MXU 利用率，需要 A/B。
- **`pfsp_frac=0.625` 的有效 policy 梯度只有 ~0.53**（profile 的 `act≈0.49`）；这是样本效率的取舍。A/B `pfsp_frac=0.5/0.35` 或 main RL 的 `psro_column_br=True`，用 eval pt 判断，而不是 sps。
- **env 的 all-branch / rare-event compaction**：仍是对所有 lane 计算；预计 e2e 5–7%，需要 external round 模式/ended-lane compaction。
- **metrics 的 per-minibatch pmean**：grad pmean 必须，metric pmean 可改成 update 末尾一次；TPU collective 的收益需要实测，暂未改。
- **eval 每 250 轮 64 walls（256 局）仍同步**；HF 已异步，eval 没动。

**验证**
- 1/2-device public/no-oracle smoke、auto-skip pmap smoke、no-oracle + target-KL smoke 通过；
- 3060 5-update profile：no-oracle+freeze+KL+weights steady **2.04–2.16 s（~970–1,028 sps）**，rollout **1.20–1.32 s**；相比原始 2.85–2.97 s 约 **-27%**；
- `tests/test_v7_convergence.py` + `test_v6_legal_ron_and_trinity.py` **16 passed**；env/audit 回归 **43 passed**；2×CPU-device pipeline smoke **2 passed**（oracle legacy 路径 + public col 路径）；notebook 全 cell 语法通过；`ruff` 通过。



### 5.15 对照“双 T4 → 8 核 TPU 隐形坑”清单的核查

**一、最危险的隐形 Bug**

1. **8 核共用同一个 PRNG Key：未踩坑。**
   - `train_rl`：`k_roll_exec = shard_for_pmap(jax.random.split(k_roll, n_devices), n_devices)`；
     `env_keys = split(k_env, num_envs)`，每 env 一个；`scan_step` 每步 `split(k_sub, envs_per_dev)`；
     `_desync` 每 lane split；`train_bc` / `train_belief` 每 minibatch
     `shard_for_pmap(split(k_step, n_devices))`；评测器每 wall split。
   - 还加了 notebook preflight：在 `N_DEVICES>1` 时用 pmap 初始化两个设备，比较
     `round_state.deck[:8]`，相同则打印 **`[TPU BUG]`**，不同则打印 `device decks differ`。
   - 建议首次 TPU 会话看这一行，再开训。
2. **bf16 小 KL / log_softmax 精度塌陷：未踩坑。**
   - backbone 的 Conv/Dense/Attention 是 bf16，但 policy `logits`、`v_me`、`rank_probs_ego`、
     belief 的 `p_deal/deal_logits/p_score_bin`、Oracle 的 `probs_4x4` 全部 fp32
     （`tests/test_v7_compute_dtype.py` 的 4 个测试直接断言 dtype）。
   - `masked_categorical_log_probs` 在内部 `logits.astype(jnp.float32)`；`old_log_prob`、
     `log_rho`、`bc_logits`、ratio、GAE、advantage、Running-RMS、所有 loss 都是 fp32。
   - LayerNorm 的 mean/var 由 Flax `force_float32_reductions=True` 在 fp32 统计，只有输出 cast 回 bf16。

**二、8 核并行与 Minibatch**

1. **单核 minibatch <128：已修默认值并加告警。**
   - notebook v5e-8: `RL_MINIBATCH_SIZE=256*8=2048`（256/chip）、BC 2048（256/chip）、
     Belief 4096（512/chip）、GRP 2048（256/chip）；原先 **SD-TAP=256 global（32/chip）**，
     已改为 `256*N_DEVICES`（256/chip）。
   - `run_phase0` 的 Belief/BC batch 现在按 `local_device_count()` 放大（512/设备）；
     `run_local_rl` / `run_psro` 的 `--num-envs` / `--minibatch-size` 默认值也按设备数放大
     （32/设备、512/设备）。
   - `train_rl` 在 `minibatch_size // n_devices < 128` 时打印
     `[RL WARNING] per-device minibatch=... < 128`；notebook cell 4 也检查 RL/BC/Belief/GRP/SD-TAP
     并给 `[TPU WARN]`。
2. **pmap → jit + NamedSharding/shard_map：未迁移，但不是当前 bug。**
   - 现有 pmap 的 leading device axis 只存在于 `replicate_for_pmap`/`shard_for_pmap`/`_rep`/`_unrep`，
     checkpoint `_unrep`、nested vmap、pmean、torch 2-device trace/pipeline 都验证过。
     全量迁 shard_map 是一次大规模重写，收益主要是写法，不是吞吐；不在本轮冒险。

**三、TPU 性能/显存**

1. **每 5 轮同步日志：不是 2.8 s ETA 的来源。**
   - `MAHJAX_PROFILE` 中 metrics=0.01 s、health=0.05 s、deck_probe=0.00 s；
     本轮又把 prepare 的 7 个标量合并成 **一次 `device_get`**。
   - 外层 5-update `lax.scan` 会阻断 self-heal / outer-reset / eval / PFSP 选择这些每 update 的 host 控制；
     收益 <3%，不做。之前 ETA 的 2.8 s/update 主要是同步 HF 上传，已改为后台线程。
2. **vmap 里的 auto-skip `while_loop`：未踩坑（默认关闭，且已限 4 步）。**
   - 实测固定 T 下 rollout 1.53→1.84 s、总 2.36→2.72 s（即使 Oracle 冻结），所以 notebook
     `RL_AUTO_SKIP_FORCED=False`；env `max_auto_skip=4`，只在显式 A/B 时开。
3. **HBM / scan unroll：已显式 `unroll=1`。**
   - 给 rollout、desync、BC/rho chunk、GAE 三个 scan、Sinkhorn 都加了 `unroll=1`。
   - 当前 TPU 16 GB + 固定 per-chip 预设下不需要 `jax.checkpoint`；若手动提高
     `_PER_DEV_RL_ENVS` 后 OOM，再在 backbone block 上套 `jax.checkpoint`，或回退到预设值。

**四、迁移实操**

1. **跨后端 resume：未踩坑。**
   - `_atomic_save_pickle` 用 `jax.device_get(payload)`，实测保存的 `params/opt/pool/rms/target_head`
     全部是 `numpy.ndarray`（没有 `jax.Array`/Sharding 元数据）；加载时 `jax.device_put` 到当前后端。
   - `checkpoint.py` 的 msgpack 参数序列化同样与设备无关。
2. **不要在 Kaggle TPU 升级 jax：已加保护。**
   - cell 2 在 jax 已导入时绝不安装/升级 jax；TPU 但只看到 CPU 时抛错，并明确写
     “先 attach TPU 并 restart，**不要 pip install -U jax/jaxlib**（镜像自带匹配 libtpu）”。
   - flax/optax 升级用 `--no-deps`；项目本体 `pip install -e . --no-deps`。
3. **Kaggle 9h 会话：HF 已异步 + 每 50 轮 checkpoint。**
   - 首次 TPU 会话建议按清单先验：编译时间、单轮 sps、0/1 核 deck 不同、`kl` 与 T4 同量级；
     可临时 `RL_NUM_UPDATES=20, RL_WARMUP_UPDATES=0/5, HF_UPLOAD_REPO=""`，验完再恢复完整训练。


---

### 5.16 2026-11-29 Notebook 全量重写（TPU 单入口）

按“所有训练都从 Notebook 驱动”的目标重写了
`notebooks/sovereign_mahjong_v6_kaggle.ipynb`（42 cells）：

- **删除旧 GPU `num_envs` batch sweep 单元**；第 2 节改为按芯片固定 `_PER_DEV_*`
  并保留 per-device batch / rollout env 告警与 0/1 号芯片牌山一致性检查。
- **第 1 节**：本地工作树检测、浅克隆 `FETCH_HEAD` checkout、TPU/GPU/CPU 分支、
  jax 不升级保护、`flax/optax --no-deps`、V7 API guard。Colab 预装的
  flax 0.11.x 会就地升级到 0.12.12（未 import 时不需要重启），避免首次运行
  被版本检查直接打断。
- **第 2 节**：新增 fail-fast 校验（设备整除、minibatch 上限、warmup < updates、
  checkpoint 边界整除）、TPU preflight、HF checkpoint 自动拉取。
- **Phase 0**：GRP/Belief/BC 的复用路径统一；BC 增加 `REQUIRE_VALUE_GATE`
  （默认 False，advisory；True 时才 hard-stop），避免旧 checkpoint 静默阻断 RL。
- **RL**：`VersionedEvalTracker`、RL 训练、SD-TAP 拆成独立单元格；续训只从
  `rl_resume_state.pkl` 恢复，`rl_phase2.pkl` 只用于跳过/部署，避免从无 optimizer
  状态的 phase2 文件“假续训”。eval tracker 与 RL 曲线读取 `eff_policy_lr`
  （兼容旧记录的 `lr`），与 `train_rl.py` 的 history key 对齐。
- **工具附录**：12.1–12.7 重新编号；12.7 离线回测改为真正独立（不再依赖前文
  `_atomic_dump_pkl`），并修复了旧的“第 7.5 节”引用。
- 移除了所有旧的 2.5 / batch sweep / `RUN_BATCH_SWEEP` 文案。

本地 CPU smoke（`JAX_PLATFORMS=cpu MAHJAX_ALLOW_CPU=1`）已验证：bootstrap/config、
Phase 0 checkpoint 复用、value gate advisory、RL skip 路径、SD-TAP 跳过、tiny
Duplicate 1v3 报告序列化、12.7 回测；GPU 上验证了 bootstrap/config 预设。
**注意**：Notebook 依赖本次工作树中的库改动；在 Kaggle 运行前需要把这些改动
推到 `v7-correctness`（或把 `MAHJAX_REPO_BRANCH` 指向包含改动的分支）。

### 5.17 2026-11-30 RL 750→1000 崩坏复盘与修复

现象：resume 700 后继续训练，p_call 0.16→0.30、p_riichi_legal→0.95+、
bc_kl 0.12→0.45、entropy 0.58→0.47，eval meld 18.5%→35.3%、hora 19.1%→16.4%、
deal 10.7%→12.5%。根因不是评估方差，而是三个问题叠加：

1. **KL controller windup + self-heal 冲突**。`eff_lr = policy_lr *
   healer_lr_scale * frac * kl_lr_scale`，旧 controller 的 `kl_lr_scale`
   只 clip 到 `[0.25, 8]` 且无冷却。按用户日志反推：855 时 `healer=0.5`、
   `eff_lr=2.64e-5` → `kl_scale=1.76`；860 时 `eff_lr=5.75e-5` →
   `kl_scale=3.83`；970/975 时 `healer=0.25`、`eff_lr=6.0e-5` →
   `kl_scale=8.0`。即 `0.25 × 8 = 2× base`，self-heal 的降 LR 被完全抵消。
   最终 1000 checkpoint 实测 `healer_lr_scale=0.25`、`kl_lr_scale=7.34`，
   乘积 1.84× base；实际 heals 在 history 853/969（日志 854/970）。
   另外 700 checkpoint 没有 `kl_lr_scale`（旧格式），resume 后 controller
   从 1.0 冷启动；700 的 `approx_kl` 只有 0.0025，而 target 是 0.01，
   几轮内就把 LR 从 3e-5 推到约 6e-5，相当于中途改了学习率。
2. **三个正则项在后期同时归零**。`alpha_rnad_end=0.0`、
   `entropy_coef_end=0.0`、`shield_lambda_end=0.0`（notebook 硬编码）。
   progress 0.67→1.0 时 alpha 0.039→0、entropy coef 6.5e-4→0。且 700
   的 `shield_loss` 精确为 0：shield 只惩罚 BC 概率 <1e-3 的
   out-of-support 动作，副露/立直都在 support 内，机制上拦不住。
3. **健康探针监控错指标/阈值过松**。`evaluate_probes` 只看 `approx_kl`、
   entropy、birkhoff、deck、p_riichi，没有 `bc_kl` 和 `p_call_legal`。
   `approx_kl` 稳定在 0.01，但它是单步更新幅度，不是相对 BC 的累计漂移；
   bc_kl 正是在 0.01 的“健康” KL 下从 0.12 涨到 0.45。notebook 又把
   `max_p_riichi_legal` 硬编码成 0.95（BC 基线已是 0.831）、
   `safe_snapshot_max_p_riichi=0.90`、`min_policy_entropy=0.05`。

**注意**：`rnad_kl ≈ bc_kl` 不是参考策略坏了。`outer_reset_steps=0` 时
`params_rho_base` 与 `bc_phase0c.pkl` 逐位相同（实测 max diff 0.0），
`rho = 0.995*BC + 0.005*U`，所以两个 KL 必然接近；问题是 `alpha_rnad→0`。
PFSP 也不是真 PFSP：`pfsp_pool` 是 FIFO + 50% BC/50% 均匀采样，没有按
胜率加权；700 时 pool=4（BC + 280/480/680 快照），老快照各约 12.5%。

修复：

- `update_kl_lr_scale`：deadband ±20%、每轮最多 ±25%、clip 到
  `[0.25, 2.0]`；`reset_kl_lr_scale_after_heal`：自愈时 `kl_scale=min(1.0)`
  并冻结 `kl_lr_cooldown=15` 轮；resume 时若 `healer_scale<1` 则 clamp
  `kl_scale<=1`；`target_kl<=0` 时强制 `kl_scale=1`。
- Notebook 默认 `RL_TARGET_KL=0.0`（recovery run 保持 0–700 的 3e-5），
  `alpha_rnad_end=0.03`、`entropy_coef_end=5e-4`、`shield_lambda_end=0.005`。
- 新增 `max_bc_kl=0.25`、`max_p_call_legal=0.28` 探针（5 轮窗口），
  `max_p_riichi_legal=0.90`、`safe_snapshot_max_p_riichi=0.86`；
  snapshot 安全线同时拒绝 `bc_kl > 0.75*max_bc_kl` 与
  `p_call > 0.9*max_p_call_legal`。
- 日志 `lr=... (h=...,kl=...)` 直接显示 healer/KL 两个 scale。
- 回归测试：`tests/test_v7_kl_controller.py`。
- 用实际 1000 checkpoint 的 history 回放：旧探针在日志 854/970 才触发；
  新探针在日志 **820** 就由 `bc_kl_win=0.266` / `p_call_win=0.318` 触发。

恢复方案（2026-11-30 决定）：不再从 700/1000 续训，而是**从 BC 的
update 0 重跑一个独立的 run2**，旧 run 完整保留。理由：0–700 的
`bc_kl` 一直在 0.12 附近，说明 BC 起点和前半程 RL 是健康的；从 700
续训仍带着已经 windup 的 controller 历史和 0.257 的 bc_kl，而从零开始
能用新的 `RL_TARGET_KL=0` + 正则 floor + 探针配置验证是否收敛得更好。
Notebook 默认已切到 run2（`RUN_NAME=sovereign_v6_run2`、
`RL_FRESH_START=True`、`HF_UPLOAD_REPO=...-run2`、
`HF_CKPT_SOURCE_REPO=...` 只拉 Phase-0）。`RL_FRESH_START` 只忽略旧
run 的 RL state；run2 自己写出的 checkpoint 仍会续训，kernel 重启不丢
进度。run2 产生 checkpoint 后，把 `RL_FRESH_START=False`、
`HF_CKPT_SOURCE_REPO=""` 即可正常续训 run2。旧 run 的健康参考点：
本机 `checkpoints/sovereign_v6/rl_resume_state.pkl` 是 700（healer=1.0、
无 kl_scale；bc_kl 0.12、p_rii 0.831、p_call 0.164、eff_lr 3e-5），
250 的 `rl_best.pkl` eval +5.62。HF 上旧的 `rl_resume_state.pkl` 已被
1000 覆盖。Notebook cell 18 仍会在继续训练前检查最后一轮
`bc_kl`/`p_call_legal`，不健康时直接报错；只有显式
`RL_ALLOW_UNHEALTHY_RESUME=True` 才会硬续。

---

## 6. 已知剩余优化点（按收益排序）

0. **已修（2026-11-29）**：trainer auto-reset、pmap 静默降级、metrics 同步、
   Oracle replay host 拷贝、GRP_EMA/trinity、shanten 表、env 重复 deal、
   立直/lookahead top-14、converter `init_wind` 等；逐项见 5.12。
1. **env 下一局 init / 稀有分支 compaction**：仍对所有 lane 计算（见 5.12 末），
   预计 env 20–27%、端到端 5–7%，需要 external round 模式。
2. **TPU 上的 bf16 + per-chip batch**：bf16 已 opt-in；v5e-8 使用 notebook 第 2 节的
   固定预设（32 env/chip、256 minibatch/chip）。如果以后要 A/B，手动改 `_PER_DEV_RL_ENVS`，
   参考 5.11 的 3060 数据；不建议再把 batch sweep 放回主训练 notebook。
3. **`donate_argnums`**：与设备端 rollback 快照冲突，暂缓（见 5.12）。
4. **数据 builder / review server / Phase-0 eval 的一次性 jit**：不影响 RL 稳态。
5. **`distinct_deck_ratio` 的 deck probe**：每 update 一次同步；可改为设备端
   哈希或每 N 个 update，收益 <1%。

## 7. 复现

```bash
# 0) 2026-11 审计修复的回归（共享 deal、top-14、converter 座位序、resume dtype）
python -m pytest tests/test_v7_audit_fixes.py -q

# 1) Trinity 正确性
python -m pytest tests/test_v6_legal_ron_and_trinity.py -q

# 2) 端到端流水线（Belief → GRP → BC → RL → Distill → Duplicate 1v3）
python -m pytest tests/test_v6_pipeline_smoke.py -q

# 3) 双卡 trace 回归（单卡机器上伪装 2 个设备）
python -m pytest tests/test_v6_multigpu_trace.py -q

# 3b) 参数化评测器两种 baseline 模式
python -m pytest tests/test_v6_compiled_eval.py -q

# 4) 纯环境吞吐（不含 V6 栈）
python benchmarks/step_speed.py --batch 256 --steps 256

# 5) 训练吞吐：看日志里的 `xxx sps`
python -m mahjong_rl.trainers.run_local_rl --num-updates 2 --warmup-updates 0 \
  --eval-every 0 --checkpoint-every 0 --log-every 1 --no-resume

# 6) 在单卡机器上验证 pmap 控制流（2 个 CPU 设备）：
#    结果应与单设备完全一致
XLA_FLAGS=--xla_force_host_platform_device_count=2 JAX_PLATFORMS=cpu \
  python -m pytest tests/test_v6_multigpu_trace.py -q
```

> 双卡 pmap 的 `evaluate_duplicate_1v3` 与 `_CompiledDuplicateVsBCEvaluator`
> 已用上述 CPU-2-device 方式在单卡机器上验证过：统计结果与单设备逐位一致。
