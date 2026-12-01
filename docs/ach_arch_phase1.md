Phase 0 顺利过关，说明特征表达、双流主干和基础概率校准已经站稳了。

**Phase 1 的核心目标只有一个：在不改动 Phase 0 策略权重一比特的前提下，把训练期吞吐基建、无偏低方差的价值引擎，以及绝对诚实的评估标尺全部锁死。** 如果 Phase 1 留有特征对齐误差、奖励双计漏洞或未校准的 Critic，进入 Phase 2 后第一批 ACH 梯度就会直接毁掉你辛苦训好的 BC 底座。

下面将 Phase 1 拆解为 **5 个严格递进的模块**，逐一给出具体方法、数学证明、关键 JAX 实现细节以及量化验收范围。

---

## 一、 基建锁死：Offline-Online 零偏差校验与全链路 JAX Rollout

在跑任何一步训练前，必须先锁死环境与训练管线的物理一致性与算力吞吐。

### 1. 离线-在线特征一致性断言（Parity Check）

* **位置与方法：** 从 Phase 0 验证集随机抽 **100 局完整半庄牌谱**，在 JAX 模拟器中按牌谱记录的真实发牌与玩家动作逐巡重放。在每一个非平凡决策步，将 JAX 环境实时生成的 `(spatial_obs, event_seq, event_mask, priv_obs, legal_mask)` 与 Phase 0 离线 Shard 对应样本做逐元素比对：

$$\max \big\vert{} X_{\text{online}} - X_{\text{offline}} \big\vert{} \le 10^{-5}, \quad \text{legal\_mask}_{\text{online}} \equiv \text{legal\_mask}_{\text{offline}}$$


* **理由：** 离线解析器与在线 JAX 模拟器哪怕只差一个赤宝索引位、一处相对座位顺逆时针方向、或一条摸切标记更新时机，离线验证集 Acc 依然能很高，但进 RL 环境后策略和 Belief 会直接错位。

### 2. 纯 JAX 零重编译 Rollout 管线

* **位置与方法：**
* **时间步定义与 `lax.scan` 融合：** 将 `envs = 64`（若 TPU HBM 充裕直接推至 `128`）、步长 `T = 256` 的采样循环完全包进单个 `jax.lax.scan`。由于 Phase 1 是 `4x Phase0-BC` 完全对称自博弈，**四个座位均为严格 On-policy**，每次迭代直接同步收集全部 4 家视角的有效决策转移，单位时间内白嫖 **4 倍有效样本量**。
* **PyTree 参数注入（零重编译）：** 4 家座位的网络参数作为 `opp_params` PyTree 实参传入同一个 `jax.jit` 编译好的 Rollout 函数，为 Phase 2 的 PFSP 切换对手提前做好零重编译隔离。
* **混合精度边界：** 网络 Conv/Dense/Transformer 激活运行在 TPU 原生 `bfloat16`；环境状态转移、随机采样 `logp`、后续价值目标累积与所有 Loss 严格锁定 `float32`。
* **采样温度：** Phase 1 自博弈必须使用 **随机采样（Temperature = 1.0）**，严禁使用 Argmax 贪心采样。理由：Phase 2 是基于随机策略探索的 On-policy/近 On-policy 采样，若 Critic 只在 Argmax 轨迹上预热，进入 Phase 2 第一步时遇到探索分支会产生剧烈估值外推误差。



---

## 二、 诚实标尺：128 × 4 同牌山复式评估引擎（Duplicate Eval）

这是整个项目从 Phase 1 到 Phase 3 唯一可信的裁判，彻底解决之前 `256g | pt=+5.27±9.45` 噪声淹没信号的问题。

### 1. 具体实现方法

1. **固化牌山池：** 离线生成并持久化 **$M = 128$ 副独立随机种子的半庄牌山集合**。每副牌山需预先生成足量小局的完整洗牌数组（建议每副预留 **24 局** 牌山，覆盖绝大多数连庄/流局极端情况），确保同一牌山 ID 下无论战局如何演化，第 $k$ 局摸到的牌山种子严格一致。
2. **四方位轮坐并行：** 对每副牌山 $w \in \{1, \dots, 128\}$，用 `jax.vmap` 同时运行 4 场半庄，令待测模型依次坐东、南、西、北位，其余三家固定为基准模型（如 `3x Phase0-BC`），总计 512 局，编译进单个 `jax.jit` 评估函数。
3. **统计标准误的正确计算（极易踩坑）：**
**严禁把 512 局当成独立样本计算标准误**，必须先按牌山聚合得到 $M=128$ 个牌山级均分 $\bar{Y}_w$，再对这 128 个独立样本计算均值与标准误（或做 10,000 次 Paired Bootstrap）：

$$\bar{Y}_w = \frac{1}{4}\sum_{s=0}^{3} Y_{w,s}, \qquad \hat{\mu} = \frac{1}{M}\sum_{w=1}^{M} \bar{Y}_w, \qquad \text{SE}_{\text{dup}} = \sqrt{\frac{1}{M(M-1)}\sum_{w=1}^{M}(\bar{Y}_w - \hat{\mu})^2}$$



### 2. 数学证明：为何四方位复式能精确抵消发牌运气？

将待测模型在牌山 $w$、座位 $s \in \{0,1,2,3\}$ 上的得分分解为：


$$Y_{w,s} = \mu_{\text{skill}} + L_{w,s} + \epsilon_{w,s}$$


其中 $\mu_{\text{skill}}$ 为真实实力差带来的期望顺位分，$L_{w,s}$ 为 4 家同为基准策略 $\pi_0$ 时、牌山 $w$ 赋予座位 $s$ 的固有发牌运气偏移，$\epsilon_{w,s}$ 为策略差异与牌山交互产生的残差项。

* **运气守恒抵消：** 在单场半庄中，4 名玩家的终局顺位分总和必等于规则常数 $C = \sum_{k=1}^{4} \text{Pt}_k$（例如标准 Uma 下 $C=0$，天凤七段下 $C=-90$）。当四家均为对称策略 $\pi_0$ 时，每个座位的先验期望为 $C/4$，故牌山 $w$ 分配给四个座位的运气偏移满足**精确恒等式**：

$$\sum_{s=0}^{3} L_{w,s} \equiv 0$$



于是牌山级均值 $\bar{Y}_w$ 中，占日麻单局总方差 60% 以上的一阶牌运项被**精确消零**：

$$\bar{Y}_w = \mu_{\text{skill}} + \underbrace{\frac{1}{4}\sum_{s=0}^{3} L_{w,s}}_{=\,0} + \frac{1}{4}\sum_{s=0}^{3} \epsilon_{w,s}$$


* **为何不能按 512 局独立算 SE：** 因为 $\sum_{s=0}^3 L_{w,s} = 0$，同一牌山内四个座位的得分 $Y_{w,s}$ 存在强负相关 $\text{Cov}(L_{w,s}, L_{w,s'}) \lt 0$。若误将 512 局当作独立样本算方差，公式不会扣除负协方差项，反而会把本已抵消的 $\text{Var}(L)$ 重新算进分母噪声，导致标准误被严重高估、白白丢失统计检验力。

---

## 三、 价值目标核心修正：避开“奖励双计陷阱”与 Rao-Blackwell 单纯形 $\text{TD}(\lambda)$

在进入双 Critic 预热前，必须用严格的数学推导修正一个在“终局顺位头 + 局内势能塑形”组合中极易踩中的暗坑。

### 1. 证明：为何绝不能在 GAE 奖励里叠加势能差 $\Phi(s_{t+1}) - \Phi(s_t)$？

在我们的架构中，Student/Teacher Value 头输出的是**半庄终局四顺位概率分布** $p_{\text{rank}}(s_t) \in \Delta^4$，其期望 $V_{\text{abs}}(s_t) = \sum_{k=1}^{4} p_{\text{rank},k}(s_t) w_k = \mathbb{E}[R_{\text{final}} \mid s_t]$ 预测的是**原始无折扣半庄 MDP 的绝对终局回报**（其中局内步奖励 $r_t = 0$，仅半庄结束步给出 $r_T = R_{\text{final}}$）。

如果我们依据 Ng et al. (1999) 的势能塑形定理，在局内强行构造塑形奖励 $r'_t = \Phi(s_{t+1}) - \Phi(s_t)$（设定终局 $\Phi(s_{\text{term}}) = 0$，且半庄为有限视野 $\gamma = 1.0$），那么塑形后 MDP 的剩余回报为：


$$G'_t = \sum_{\tau=t}^{T} r'_\tau = \big(\Phi(s_{t+1}) - \Phi(s_t)\big) + \dots + \big(R_{\text{final}} - \Phi(s_T)\big) = R_{\text{final}} - \Phi(s_t)$$


因此，塑形 MDP 对应的理论价值函数是 $V'(s_t) = V_{\text{abs}}(s_t) - \Phi(s_t)$，而非 $V_{\text{abs}}(s_t)$！

* 若直接把 $r'_t$ 和 $V_{\text{abs}}(s_t)$ 送进 GAE，TD 误差变成 $\big(\Phi(s_{t+1}) - \Phi(s_t)\big) + \big(V_{\text{abs}}(s_{t+1}) - V_{\text{abs}}(s_t)\big)$，小局胜负会被**精确双计两次**！
* 若正确代入 $V'(s_t) = V_{\text{abs}}(s_t) - \Phi(s_t)$，则 $\Phi$ 项在 TD 误差中恒等消去：

$$\delta'_t = \big(\Phi(s_{t+1}) - \Phi(s_t)\big) + \big(V_{\text{abs}}(s_{t+1}) - \Phi(s_{t+1})\big) - \big(V_{\text{abs}}(s_t) - \Phi(s_t)\big) \equiv V_{\text{abs}}(s_{t+1}) - V_{\text{abs}}(s_t)$$



**结论（极其干净的 GAE 规范）：**
在 Phase 1 探针与 Phase 2 的 GAE 计算中，**环境奖励严格保持原始稀疏形式**（半庄内每步 $r_t = 0$，仅半庄终局步 $r_T = \mathbf{w}_{\text{pt}}[k_{\text{final}}]$），折扣因子设 **$\gamma = 1.0$**（有限视野半庄无需几何衰减），GAE 的 $\lambda \in [0.95, 0.98]$。因为 $V_{\text{pub}}(s_t)$ 在每一步都直接预测最终顺位期望，差分 $V_{\text{pub}}(s_{t+1}) - V_{\text{pub}}(s_t)$ 已经无偏、零双计地完成了跨巡与跨局信用分配。

### 2. 宏局势能分布 $\mathbf{p}_\Phi$ 的正确用法：Rao-Blackwell 降方差价值目标

那么离线拟合的宏观局势表应该用在哪里？答案是：**用来给 Value 头的训练目标降方差，而非塞进 Actor 奖励里。**

* **方法：** 用 Phase 0 的凤凰桌数据，仅提取每个小局开局（发牌前）的 **12 维纯宏观场况** $M$（局数东1~南4、本场数、供托数、四家归一化点数差、自风庄家标记），离线训练一个极小的 **3 层 MLP（约 10k 参数）** 输出终局四顺位概率分布 $\mathbf{p}_\Phi(M) \in \Delta^4$，训练完成后**永久冻结**。
* **数学证明（迭代期望定理 + 全方差公式）：**
对于当前处于东一局的状态 $s_t$，距离半庄结束还有 7~10 个未知小局，直接拿单次采样终局 One-Hot $\mathbf{y}_{\text{final}}$ 当标签，方差极大。记当前小局结算后进入下一小局发牌前的宏观状态为 $M_{\text{next}}$。由全期望公式（Tower Property）：

$$\mathbb{E}[\mathbf{y}_{\text{final}} \mid s_t] = \mathbb{E}\Big[\mathbb{E}[\mathbf{y}_{\text{final}} \mid M_{\text{next}}] \,\Big\vert{}\, s_t\Big] = \mathbb{E}\big[\mathbf{p}^*_\Phi(M_{\text{next}}) \mid s_t\big]$$



再由全方差公式（Law of Total Variance）：

$$\text{Var}(\mathbf{y}_{\text{final}} \mid s_t) = \text{Var}\big(\mathbf{p}^*_\Phi(M_{\text{next}}) \mid s_t\big) + \underbrace{\mathbb{E}\big[\text{Var}(\mathbf{y}_{\text{final}} \mid M_{\text{next}}) \mid s_t\big]}_{\text{后续小局的纯发牌运气方差} \ge 0}$$



这证明：在小局结算边界，以 $\mathbf{p}_\Phi(M_{\text{next}})$ 替代部分 $\mathbf{y}_{\text{final}}$ 权重，能够**剔除未来尚未发生的全部小局的发牌运气方差**。为兼顾后期策略进化带来的微弱宏观分布偏移，仅在东场给 $\alpha_{\text{rb}} = 0.30$、南一~南三给 $0.15$、南四末局为 $0.0$，实现最优偏差-方差折中。

### 3. 跨 `T=256` 边界的截断半庄解法：概率单纯形 $\text{TD}(\lambda)$

在定长 `T=256` Rollout 窗口末尾，必然存在尚未打完的半庄（拿不到真实 $\mathbf{y}_{\text{final}}$）。直接丢弃未完半庄会引入长度选择偏差（慢速连庄半庄被系统性低估）。

* **方法：** 由于四个顺位概率向量的任何凸组合依然严格位于概率单纯形 $\Delta^4$ 内（分量非负且和为 1），直接在 4 维分布空间上逆向执行 **Simplex $\text{TD}(\lambda)$**（$\lambda_v = 0.95$）：
* 半庄结束步：目标重置为真实终局 One-Hot $\mathbf{y}_{\text{final}}$；
* 小局结束步（非半庄终局）：按 $\alpha_{\text{rb}}$ 混合当前累积的未来目标与冻结宏观分布 $\mathbf{p}_\Phi(M_{\text{next}})$；
* 窗口末尾未结束步：用 `sg(teacher_probs_last)` 做尾步 Bootstrap；
* 小局内部步：沿单步 Teacher 软分布做 $\lambda_v$-return 递推。



```python
import jax
import jax.numpy as jnp


def compute_simplex_td_lambda_targets(
    teacher_probs: jnp.ndarray,   # [T, B, 4] float32, sg 后的当前 Teacher 顺位概率
    last_teacher_prob: jnp.ndarray,# [B, 4] float32, 轨迹尾步 bootstrap 概率
    final_rank_oh: jnp.ndarray,   # [T, B, 4] float32, 仅在 done_hanchan=True 时有效
    macro_phi_prob: jnp.ndarray,  # [T, B, 4] float32, 仅在 done_kyoku=True 时有效的冻结 p_Phi(M_next)
    done_hanchan: jnp.ndarray,    # [T, B] bool, 半庄结束标志
    done_kyoku: jnp.ndarray,      # [T, B] bool, 小局结束标志（含半庄结束）
    alpha_rb: jnp.ndarray,        # [T, B] float32, 东场 0.30 / 南1-3 0.15 / 南4 0.0
    lambda_v: float = 0.95,
) -> jnp.ndarray:
    """
    在 4 维概率单纯形 Delta^4 上逆向构造低方差、无截断偏差的 Teacher 软概率目标。
    输出张量 [T, B, 4] 严格非负且每行和为 1，可直接送入 optax.softmax_cross_entropy。
    """
    teacher_sg = jax.lax.stop_gradient(teacher_probs.astype(jnp.float32))
    init_carry = jax.lax.stop_gradient(last_teacher_prob.astype(jnp.float32))

    def _step(next_target, inputs):
        t_prob, y_oh, phi_p, d_han, d_kyo, a_rb = inputs
        # 1) 半庄结束：严格重置为真实终局 One-Hot
        # 2) 小局结束（未终局）：用 Rao-Blackwell 冻结宏观分布 p_Phi 与未来目标做凸组合
        # 3) 局内常规步：单纯形 TD(lambda) 平滑递推
        intra_target = (1.0 - lambda_v) * t_prob + lambda_v * next_target
        kyoku_blend = (1.0 - a_rb[:, None]) * next_target + a_rb[:, None] * phi_p
        target_t = jnp.where(
            d_han[:, None],
            y_oh,
            jnp.where(d_kyo[:, None], kyoku_blend, intra_target),
        )
        return target_t, target_t

    _, targets = jax.lax.scan(
        _step,
        init=init_carry,
        xs=(teacher_sg, final_rank_oh, macro_phi_prob, done_hanchan, done_kyoku, alpha_rb),
        reverse=True,
    )
    return jax.lax.stop_gradient(targets)

```

---

## 四、 Phase 1 核心训练：冻结主干的双 Critic 在线蒸馏预热

### 1. 为什么要做 Value Warmup，且必须冻结主干？

* **分布对齐：** Phase 0 的 Critic 是在“4 名凤凰人类”牌谱上训的，Phase 2 的起点是“4 个随机采样 Phase 0 BC”在 JAX 环境里的在线自博弈。两者在立直巡目、防守兜牌、放铳率上存在细微分布偏移。不先对齐分布就开 Policy 更新，前 30~50 步有偏的 Advantage 会直接污染 BC 权重。
* **绝对冻结范围：**
* **严格冻结（`stop_gradient` + Optimizer 掩码设为 0）：** 牌面空间流 ResNet、牌河事件流 Transformer、融合主干 `h_pub`、Policy Head、Belief Head。
* **唯一可训练参数：** `priv_encoder`、`Teacher Value Head`、`Student Value Head`。
* *核心理由*：一旦在 Phase 1 放开 `h_pub` 更新，哪怕 Policy Head 权重冻结，输入特征漂移也会破坏 Phase 0 精确校准过的策略分布。



### 2. 数学证明：全知 Teacher → 公开 Student 实时蒸馏既降方差又零信息差偏差

设公开状态为 $X = s_{\text{pub}}$，对手暗手与无序残牌山为 $Z = s_{\text{priv}}$，半庄终局顺位 One-Hot 为 $Y \in \{e_1, e_2, e_3, e_4\}$。
假设 Teacher 在在线分布上收敛至全知条件分布 $p_{\text{teacher}}^*(k \mid X, Z) = P(Y=e_k \mid X, Z)$。Student 仅输入公开信息 $X$，最小化对停梯度 Teacher 的期望交叉熵：


$$\mathcal{J}(q) = \mathbb{E}_{Z \mid X}\left[-\sum_{k=1}^{4} p_{\text{teacher}}^*(k \mid X, Z) \log q(k \mid X)\right]$$


利用期望的线性性与全期望公式：


$$\mathcal{J}(q) = -\sum_{k=1}^{4} \underbrace{\mathbb{E}_{Z \mid X}\big[P(Y=e_k \mid X, Z)\big]}_{=\, P(Y=e_k \mid X)} \log q(k \mid X) = H\big(P(\cdot \mid X)\big) + D_{\text{KL}}\big(P(\cdot \mid X) \,\Vert{}\, q(\cdot \mid X)\big)$$


由 Gibbs 不等式（$D_{\text{KL}} \ge 0$ 且当且仅当两分布相等时取 0）：

1. **零信息差偏差：** Student 的唯一全局最优解 $q^*(k \mid X) = P(Y=e_k \mid X)$ 与直接拿真实标签 $Y$ 训练的贝叶斯最优解**完全等价**。它学到的是“对所有可能暗手牌做贝叶斯边缘化平均后的真实公开胜率”，不会因为对手藏着默听而乱罚 Actor。
2. **显著降方差：** 给定 $(X, Z)$ 后，后续摸牌顺序、里宝牌与对手随机探索的噪声已被 Teacher 提前积分平均，由全方差公式有 $\text{Var}(p_{\text{teacher}}^* \mid X) \ll \text{Var}(Y \mid X)$，Student 用极少步数即可稳定收敛。

### 3. Phase 1 训练配方与超参

* **损失函数：**

$$\mathcal{L}_{\text{P1}} = \text{CE}\big(p_{\text{teacher}}, \, \mathbf{p}_t^{\text{targ}}\big) + 0.35\,\text{CE}\big(p_{\text{student}}, \, \mathbf{p}_t^{\text{targ}}\big) + 0.65\,\text{CE}\Big(p_{\text{student}}, \, \text{sg}\big(p_{\text{teacher}}\big)\Big)$$



*注：保留 `0.35` 的真实/单纯形目标权重，防止 Teacher 尚未完全适应新分布的最初 10 步把 Student 拉偏。*
* **训练量与调度：** `envs = 64`（或 `128`），`T = 256`（4 家全收集，单 Update 有效样本 $65,536 \sim 131,072$ 步），每轮 Minibatch 切分 16 份、跑 `2 Epochs`。总计跑 **`60 ~ 100` 个 Update**（单 TPU 耗时仅 **5 ~ 10 分钟**）。
* **优化器：** `optax.multi_transform` 仅对 `teacher / student / priv_encoder` 应用 `AdamW(lr=3e-4, weight_decay=1e-4)`，前 10 步线性 Warmup 后余弦退火至 `3e-5`，全局梯度范数裁剪 `0.5`；其余所有模块绑定 `optax.set_to_zero()`。

---

## 五、 Phase 1 放行验收标准（量化范围）

以下五个维度的探针全部落在目标区间内，即可将当前检查点存为 `phase1_ready.pkl` 正式进入 Phase 2（ACH + 三路 R-NaD）；任何一项越界必须先修定位再进 RL。

| 验收维度 | 核心检查项 | 合格放行范围 | 异常信号与排查方向 |
| --- | --- | --- | --- |
| **1. 基建与吞吐** | • 100 局牌谱特征 Parity 校验<br>

<br>• 单 TPU Rollout 吞吐（`envs=64~128`）<br>

<br>• 切换不同 PyTree 对手耗时对比 | • `max_abs_diff ≤ 1e-5`，Mask 100% 一致<br>

<br>• **`3,500 ~ 8,000+ SPS`**<br>

<br>• 切换后与稳态耗时差 ≤ 5%（零重编译） | • 吞吐低于 2,000 SPS：查是否有 Python 侧循环未进 `lax.scan` 或 `bf16` 未生效<br>

<br>• 切换变慢：查是否把对手权重写进了闭包导致 XLA 重编 |
| **2. 128×4 复式评估自检** | 跑 `Phase0-BC vs 3x Phase0-BC`（512 局）：<br>

<br>• 平均净胜分与平均顺位<br>

<br>• 牌山级标准误 $\text{SE}_{\text{dup}}$（天凤七段计分尺度）<br>

<br>• 单次 512 局完整评估耗时 | • 净胜 pt 在 **`0.0 ± 1.5`**，均顺 **`2.47 ~ 2.53`**<br>

<br>• $\text{SE}_{\text{dup}} \in$ **`[2.8, 4.5] pt`**（较独立评估砍半）<br>

<br>• **`≤ 45 ~ 90 秒`** | • 均顺明显偏离 2.50（如 2.40 或 2.60）：查 4 方位轮坐座位映射、庄家先手或观察视角 Bug<br>

<br>• $\text{SE}_{\text{dup}} \gt 6.0$：检查是否四场误用了不同牌山种子 |
| **3. 离线宏局表 $\mathbf{p}_\Phi$** | 凤凰桌验证集开局状态评估：<br>

<br>• 全半庄开局顺位 CE / 南四局 CE<br>

<br>• 概率校准误差 ECE<br>

<br>• 玩家置换等变性误差 | • 全半庄 **`0.95 ~ 1.08`**，南四 **`≤ 0.65`**<br>

<br>• **`ECE ≤ 0.015`**<br>

<br>• 交换任意两家点数后输出同步置换误差 `≤ 1e-3` | • 全半庄 CE 大于 1.15：查分数差归一化或局数编码丢失<br>

<br>• 不满足置换等变性：改用相对座位输入保证对称 |
| **4. 双 Critic 预热精度** | 在线 `4x BC` 验证批次统计：<br>

<br>• Teacher 顺位 CE / 期望顺位 $R^2$<br>

<br>• Student 顺位 CE / 与 Teacher 差距<br>

<br>• 预测均分偏移 ` | E[V_pub] - C/4 | ` 与校准斜率<br>

<br>• Policy 权重漂移检测 |
| **5. 空跑 GAE 探针** | 用预热后的 Student Value 跑 1 步空 GAE（原始稀疏奖励 + $\gamma=1.0$，不更新 Policy）：<br>

<br>• `mean(adv)`<br>

<br>• `std(adv)`（归一化 `w_pt=[1, 0.5, 0, -1.5]`） | • `mean(adv)` 在 **`±0.015`** 内<br>

<br>• `std(adv)` 落在 **`0.15 ~ 0.35`**<br>

<br>• 局内 `adv` 与和牌/放铳事件相关性符号完全正确 | • `std(adv) > 0.55`：检查是否误叠加了小局势能奖励（双计）或 `done_hanchan` 掩码反转<br>

<br>• `std(adv) < 0.05`：Student 输出坍缩为均值常数，查学习率或梯度流 |

