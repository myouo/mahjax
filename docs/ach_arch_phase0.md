Phase 0 不是随便训一个“能打牌的模仿学习模型”就完事。在 **Sovereign-Next** 架构里，Phase 0 的输出同时承担 **四个关键角色**：Phase 2 R-NaD 的初始策略锚点 $\pi_{\text{reg}}^{(0)}$、Phase 3 在线搜索的物理守恒 Belief 采样器、双 Critic 的初始顺位估值基座，以及 PFSP 对手池里永久常驻的防遗忘守门员。

如果 Phase 0 过拟合、概率校准歪了、或者梯度反传把主干训懒，Phase 2 跑再多 TPU 步数都会崩。下面把 Phase 0 拆成 **数据管线、特征与架构细节、多任务损失与梯度隔离、训练超参、以及精确停训与验收门控** 五个可直接落地的工程模块。

---

## 一、 数据管线、清洗与零开销增强

### 1. 数据源与切分铁律

* **规则纯度优先：** 只用单一高水平规则源——首选 **天凤凤凰桌（四麻东南赤、食断有）**。不要把东风战、三麻、或不同顺位配分的雀魂牌谱混洗进同一批数据（顺位配分不同会导致南场避四策略和 Value 顺位头冲突）。
* **本实现的数据集：** 2024–2026 年天凤凤凰桌年度归档（`nikketryhard/tenhou-houou-mjai` 的 `tenhou-houou-2024/2025/2026.tar`）。只保留 `kyoku_first == 0`（东南战半庄）、`aka_flag == true`（赤五有）且无断线/托管标记的对局；默认按时间倒序优先取最新对局（`--selection balanced` 可改为年份均衡抽样），验证集取所选数据最新的 5%。真实牌谱没有 `mahjax.seed`，由转换器从配牌、每次摸牌、宝牌指示牌与里宝牌重建整副牌山后送入 `mahjax` 重放。命令与规模说明见 `docs/ach_tenhou_data.md`。
* **体量参考：** 50 万~150 万小局（约 6 万~18 万个半庄）足够把 8M~12M 参数的模型喂饱；若只有 20 万小局，配合下面的 6 倍花色增强同样可训出强底座。
* **按半庄 ID 严格切分：** 必须按 **半庄 ID（Game ID）**（最好按时间先后，例如最新 1~2 个月作验证集）划分 `95% Train / 5% Val`。**绝对禁止按决策步随机切分**，否则同一半庄相邻巡目的手牌与牌山信息会泄漏进验证集，导致 Val Loss 和顺位预测虚高。
* **剔除脏局与平凡步：**
* 过滤含断线/托管标记的半庄；
* 对合法动作数为 1 的平凡步（`num_legal == 1`，如只能 Pass 或只能摸切），**事件流必须保留该步记录以维持牌河完整，但 Policy 训练样本直接跳过不采样**（否则浪费约 30% 的无效算力并稀释有效梯度）。


* **离线定长 Shard：** 不要在 TPU 训练时现场解析 XML/mjlog。提前离线转成定长紧凑二进制 Shard（如 `ArrayRecord`、`TFRecord` 或 `np.memmap`），离散索引和计数全用 `uint8`/`int16` 存储，训练时 Host 异步 `prefetch` 喂给 TPU。

### 2. 物理 100% 等价的数据增强：6 倍花色对称置换

日麻中万（`0..8`）、筒（`9..17`）、索（`18..26`）在数学上完全对称（字牌 `27..33` 固定不变）。

* **做法：** 在 dataloader 取 Batch 时，随机从 $3! = 6$ 种花色排列中抽一种，用预建的 `perm_table [6, 34]` 对整个 Batch 做一次向量化索引重排。
* **必须同步置换的对象：** 空间流 34 维顺序、牌河事件流的 `tile_id`、三家暗手牌与残牌山（Teacher/Belief 标签）、合法动作掩码 `legal_mask`、目标动作 `action_id`（注意同步映射赤 `5m/5p/5s` 与吃牌的基准索引）。
* **收益：** 几乎零计算开销，直接白嫖 **6 倍有效高段牌谱**，大幅推迟过拟合拐点。

---

## 二、 精确张量规格与结构化双流四头架构

### 1. 三类输入张量规格（全静态 Shape，杜绝 XLA 重编译）

| 输入名 | 张量 Shape & Dtype | 精确内容拆解 |
| --- | --- | --- |
| **`spatial_obs`**<br>

<br>（牌面空间流） | `[B, 34, C]`<br>

<br>(`C ≈ 96~112`, `bf16`) | • **自手牌（5 层）**：持有枚数 $\ge 1, \ge 2, \ge 3, =4$ 阶梯编码 + 赤宝持有标记<br>

<br>• **摸牌位（1 层）**：刚摸进牌张 one-hot（鸣牌中断步全 0）<br>

<br>• **四家副露（20 层）**：相对座位 0..3，每家 4 层枚数阶梯 + 1 层赤宝标记<br>

<br>• **四家牌河现物（20 层）**：每家 4 层打过枚数 + 1 层“立直后打出/同巡现物”标记<br>

<br>• **宝牌与残枚（10 层）**：宝牌指示牌 4 层 + 实际宝牌计数映射 + 全局可见已消耗枚数 4 层（天然表达绝张/壁）+ 当前听牌/切牌候补辅助位<br>

<br>• **全局场况广播（约 40 层）**：场风/自风（仅标对应风牌位）、局数（东1~南4 归一化）、本场数（`/5`）、供托（`/4`）、剩余牌山枚数（`/70`）、四家立直与一发标志、四家点数差 `(pt - 25000)/25000` 及当前顺位 one-hot |
| **`event_seq`**<br>

<br>（牌河事件流） | `[B, 120, D_evt]` +<br>

<br>`event_mask [B, 120]` | 定长 `L=120`（覆盖 99.5% 对局全过程，超长局保留最近 120 步）。每个公开事件 Token 拼接：`rel_seat` (0..3) + `event_type` (切牌/立直切/吃/碰/明杠/加杠/暗杠/翻新宝牌) + `tile_id` (0..33) + `is_aka` + **`is_tsumogiri`（手切/摸切，读牌核心灵魂）** + `turn_norm` (`/18.0`) |
| **`priv_obs`**<br>

<br>（全知私有特征，仅 Teacher） | 三家暗手 `[B, 3, 34, 4]` +<br>

<br>残牌山 `[B, 34, 4]` | 三家隐藏手牌阶梯编码 + 赤宝持有 + **王牌外剩余牌山各牌张数（无序集合）**。<br>

<br>**致命避坑：严禁喂入“里宝牌指示牌”和“牌山精确摸牌顺序”**——这两项属于不可预测的纯运气噪声，喂给 Teacher 会诱发严重过拟合，蒸馏给 Student 反而成为毒药。 |

### 2. 动作空间设计（推荐统一两步法）

统一平铺为固定维度 $A = 46$（或按你现有 JAX 模拟器枚举严格对齐）：`34` 种普通切牌 + `3` 种赤 5 切牌 + `立直宣言` + `吃(左/中/右)` + `碰` + `杠(暗/加/明)` + `和牌(荣/自摸)` + `九种九牌流局` + `Pass`。
采用“两步立直法”（先决策 `RIICHI` 还是直接切牌，选 `RIICHI` 后紧接一步选立直宣言切牌），能让 `is_riichi_turn` 清晰隔离，大幅降低 Phase 2 三路分动作 KL 的实现复杂度。

### 3. 网络拓扑里的两个硬核工程细节

* **细节 A：绝不能对 `34` 维直接暴力扫 `Conv1d(k=3)**`
牌序 `0..8`(万)、`9..17`(筒)、`18..26`(索)、`27..33`(字) 之间存在物理断层。直接用 `k=3` 扫全长 34，会把 `9万 + 1筒 + 2筒` 误卷成顺子特征。
**正确解法（花色等变结构卷积）：** 每个 ResBlock 内，把前 27 维重排为 `[B, 3, 9, C]`，三色共享同一组 `Conv1d(k=3, padding="SAME")`（只在同一花色内提取搭子/顺子，且自带花色等变先验）；字牌 `[B, 7, C]` 单独过 `1x1` 线性变换（字牌无顺子概念）；拼回 `[B, 34, C]` 后，再过一层 **SE 通道注意力 + 轻量全 34 维 `1x1` / Self-Attention 混合层**（专门捕捉跨花色的三色同顺、七对子、混一色与安全牌联动）。8~10 个此类 Block 宽度取 `C=192` 或 `256` 即可。
* **细节 B：双流融合与四头之间的「梯度隔离墙」（`stop_gradient`）**
* 事件流过 2~3 层 Pre-LN Causal Transformer（`d=192, heads=4`，带 RoPE 与 `event_mask`），经 Attention Pooling 得到 `h_seq [B, 192]`；与空间流池化特征、全局向量拼接过 2 层 MLP 得到共享上下文 `h_pub [B, 512]`。
* **Policy Head：** `h_pub → Linear(A)`。
* **Belief Head：**
* *逐牌归属头*：将每个牌位的空间特征 `h_spatial [B, 34, C]` 拼接广播后的 `h_pub`，过轻量 MLP 输出 `[B, 34, 4]`（每张牌归属 `{下家, 对家, 上家, 牌山}` 的 logits）；
* *听牌辅助头*：`h_pub → MLP → [B, 3]`（三家当前是否听牌）。


* **Student Value Head（梯度隔离墙 #1）：** 输入 `concat(h_pub, stop_gradient(belief_probs_flat), stop_gradient(tenpai_probs))` → `[B, 4]` 顺位 logits。**必须截断 Belief 传来的梯度**，否则顺位预测损失会扭曲 Belief 的物理概率校准度。
* **Teacher Value Head（梯度隔离墙 #2）：** 输入 `concat(stop_gradient(h_pub), priv_encoder(priv_obs))` → `[B, 4]` 顺位 logits。**必须对 `h_pub` 截断梯度**（或仅给 `0.1x` 缩放），防止 Teacher 因为“看得到暗牌、预测太轻松”而反向把共享主干 `h_pub` 训懒，削弱公开牌面的特征提取能力。



---

## 三、 多任务损失函数与训练方法

### 1. 四路损失的物理正确写法

1. **Policy Loss（合法位轻度平滑 + 严禁暴力重采样）**
* 只在 `legal_mask` 内执行 `masked_log_softmax`（非法位填 `-1e9`，严禁填 `-jnp.inf` 防梯度 `NaN`）。
* **合法位 Label Smoothing（$\epsilon_{\text{ls}} = 0.01$）：** 仅把 `0.01` 的概率均匀分摊到**合法动作集合** $\mathcal{A}(s)$ 内（绝不分配给非法动作）。这能防止 BC 阶段把 Logit 推到极端值，给 Phase 2 的 ACH 和 R-NaD 留出平滑的锚点分布。
* **严禁对鸣牌/立直样本做暴力过采样（Oversampling）：** 强行把鸣牌和 Pass 采样成 1:1 会直接毁掉先验概率校准（导致模型误以为鸣牌基准概率奇高），这种歪掉的锚点送进 Phase 2 会引发剧烈策略漂移。只需在 Loss 权重上做温和补偿：`w_disc = 1.0`，`w_call = 1.25`，`w_riichi = 1.25`。


2. **Belief Loss（不可见残枚加权软交叉熵）**
同一种牌（例如三筒）可能同时有 1 张在下家手牌、2 张在牌山，因此单张归属本质上是**软概率分布**，绝不能硬写 One-Hot！
* 记牌种 $t \in \{0..33\}$ 当前不可见总枚数 $n_t = n_{t,\text{shimo}} + n_{t,\text{toimen}} + n_{t,\text{kami}} + n_{t,\text{wall}}$；
* 当 $n_t = 0$（场上已明见 4 张）时掩码置 0 不算损失；当 $n_t \gt 0$ 时，真实软目标分布为 $q_t = [n_{t,\text{shimo}}, n_{t,\text{toimen}}, n_{t,\text{kami}}, n_{t,\text{wall}}] / n_t$；
* 按不可见枚数加权计算软交叉熵，再叠加三家听牌二分类 BCE：

$$\mathcal{L}_{\text{belief}} = \frac{\sum_{t=0}^{33} n_t \cdot \text{CE}(\hat{p}_t, q_t)}{\max(\sum_{t=0}^{33} n_t, 1)} + 0.3 \cdot \mathcal{L}_{\text{tenpai\_bce}}$$




3. **Dual Critic Loss（延迟开启蒸馏）**
* Teacher 直接对半庄真实终局顺位 One-Hot 标签 $\mathbf{y}_{\text{rank}}$ 算交叉熵 $\mathcal{L}_{\text{teacher}}$；
* Student 融合真实标签与 Teacher 软分布：

$$\mathcal{L}_{\text{student}} = (1 - \lambda_d)\,\text{CE}(p_{\text{student}}, \mathbf{y}_{\text{rank}}) + \lambda_d\,\text{CE}\big(p_{\text{student}}, \text{sg}(p_{\text{teacher}})\big)$$


* **延迟开启技巧：** 前 20% 训练步数设 $\lambda_d = 0$（让 Teacher 先独立拟合稳健）；第 20%~35% 步数将 $\lambda_d$ 线性爬升至 `0.5` 并保持到训练结束，避免早期充满噪声的 Teacher 带偏 Student。


4. **总损失组合权重**

$$\mathcal{L}_{\text{phase0}} = 1.0 \cdot \mathcal{L}_{\text{policy}} + 0.8 \cdot \mathcal{L}_{\text{belief}} + 0.5 \cdot \mathcal{L}_{\text{student}} + 0.3 \cdot \mathcal{L}_{\text{teacher}}$$



### 2. TPU 优化器与训练超参配方

* **精度策略：** 网络卷积、线性层与 Attention 激活使用 TPU 原生 `bfloat16`；所有参数主副本、`optax` 动量、Masked Softmax、以及四路 Loss 计算锁定 `float32`。
* **Batch 与优化器：** `Batch Size = 1024` 或 `2048`；`AdamW(lr=1e-3, b1=0.9, b2=0.98, weight_decay=1e-4)`；前 5% 步数线性 Warmup，后续 Cosine Decay 至 `3e-5`；全局梯度范数裁剪 `optax.clip_by_global_norm(1.0)`。
* **EMA 权重（强烈推荐）：** 同步维护一份指数滑动平均权重（`decay = 0.999`）。所有验证指标与最终交付给 Phase 1/2 的检查点一律使用 EMA 权重，实测其验证集 NLL 与概率校准度显著优于末尾瞬时权重。

---

## 四、 训练到什么程度：量化停训准则与四维过关门控

Phase 0 最容易犯的错，是盯着训练集 Accuracy 不断往上爬就舍不得停——**过拟合的 BC 模型（熵过低、Logit 过于尖锐、Val NLL 反弹）拿去当 R-NaD 锚点是一场灾难**，它会在 Phase 2 里把策略死死锁在错误的高置信分支上。

### 1. 精确停训准则（Early Stopping）

* **唯一停训标尺：验证集非平凡步 `Policy NLL`（交叉熵）**，而不是 Top-1 Accuracy。
* 每 `0.25` 个有效 Epoch 在验证集上评估一次 EMA 权重；当验证集 `Policy NLL` 连续 2~3 次评估不再下降（或开始微弱反弹）时，**立刻停训**，回取 `Val Policy NLL` 最低点的 EMA 检查点。
* **经验耗时：** 若有 50 万小局（约 3,000 万非平凡步）+ 6x 花色增强，通常在 **3~6 个有效 Epoch**（约 `100k ~ 180k` 步，单 TPU `bs=2048` 仅需数小时）就会精准触达最低 Val NLL 拐点。

### 2. 放行进入 Phase 1 的四维硬性验收门控（Pass Gate）

下面四个维度的指标必须**全部达标**，才允许冻结 Phase 0 进入 Phase 1 Value Warmup；任何一项不达标，必须先定位对应模块 Bug，严禁带病进 RL：

| 验收维度 | 核心监控指标（全部剔除唯一合法动作步） | 及格线（准入） | 优秀线（强底座） | 不达标时的优先排查点 |
| --- | --- | --- | --- | --- |
| **1. Policy 精度与校准** | • 切牌 Top-1 准确率<br>

<br>• 鸣牌（Call vs Pass）F1<br>

<br>• 立直（可立直步）准确率<br>

<br>• 鸣牌/立直率预测偏差 ` | Pred - True | `<br>

<br>• 验证集最优后处理温度 $T^*$ | • $\ge 73.0\%$<br>

<br>• $\ge 0.72$<br>

<br>• $\ge 87.0\%$<br>

<br>• $\le \pm 1.5\%$<br>

<br>• $T^* \in [0.93, 1.07]$ |
| **2. Belief 物理推理力** | • 不可见牌归属软 CE（相对“按手牌数均匀分配”先验基线的降幅）<br>

<br>• 全巡目三家听牌 ROC-AUC<br>

<br>• 高巡/立直/二副露听牌 ROC-AUC | • 降幅 $\ge 8\%$<br>

<br>• $\ge 0.76$<br>

<br>• $\ge 0.84$ | • 降幅 $12\% \sim 18\%$<br>

<br>• $\ge 0.80$<br>

<br>• $\ge 0.88+$ | • 降幅极小：查事件流 `is_tsumogiri`（手切/摸切）与现物特征是否正确对齐，以及 Belief 损失是否被错误加了 `stop_gradient` |
| **3. 双 Critic 顺位估值** | • 全半庄验证集平均顺位 CE（均匀基线 $\ln 4 \approx 1.386$）<br>

<br>• 分局数阶梯校验（东一 vs 南三/南四）<br>

<br>• Teacher 相对 Student 的 CE 优势 | • `Teacher < Student < 1.25`<br>

<br>• 东一 $\approx 1.34$，南四 $\le 0.85$<br>

<br>• 领先 `0.04 ~ 0.12` | • `Student ≤ 1.18`<br>

<br>• 南四 $\le 0.72$<br>

<br>• 领先稳定且无过拟合反弹 | • Teacher 领先过大（超过 `0.25`）且 Val 反弹：检查是否误把里宝或未来摸牌序喂进了 `priv_obs`<br>

<br>• Student 反弹：查半庄 ID 是否泄漏 |
| **4. 闭环体检（最终金标准）** | 在 JAX 模拟器里跑 **128 副牌山 × 4 方位（512 局）纯 BC 自对局与对比赛**：<br>

<br>• 4x 新版 BC 宏观四维统计<br>

<br>• 新版 BC vs 旧版 `v6` BC（复式评估） | • 和率 `20.5%~24%`<br>

<br>• 铳率 `10.5%~13.5%`<br>

<br>• 立直 `17.5%~23%`<br>

<br>• 副露 `27%~37%`<br>

<br>• 显著胜过旧版 BC | • 和率 `21.5%~23%`<br>

<br>• 铳率 `11.0%~12.5%`<br>

<br>• 立直 `18.5%~21.5%`<br>

<br>• 副露 `29%~35%`<br>

<br>• 接近甚至打平旧版 `upd 250` | • 离线指标高但自对局放铳奇高或乱立直：99% 是训练时离线特征解析器与在线 JAX 环境的特征编码存在微小不一致（**Parity Bug**，必须先做单步特征逐元素 `assert np.allclose` 校验！） |

> **最容易踩的隐藏深坑（Offline-Online Parity Check）：**
> 离线解析牌谱生成特征的代码，与在线 JAX 环境 `get_obs(state)` 生成特征的代码，哪怕只差了一个归一化常数、赤宝位顺序、或者相对座位的顺逆时针方向，离线验证集 Acc 依然可以漂亮到 76%，但一进 JAX 环境跑自对局就会瞬间智障。
>
> 本实现从结构上消除了第二套解析器：真实天凤转换器 `ach/real_data.py` 在 JAX 里重放每一局，并直接调用 `encode_full_phase0_step`；该函数内部就是 `encode_public_obs`，与在线自对局使用同一个编码器。因此不存在“离线解析器 vs 在线编码器”的第二套实现可偏差。正确性由 `tests/test_ach_tenhou.py` 的 **seedless 真实日志式半庄重放** 保证：重建牌山后逐步 `env.step`，对 `spatial_obs` 做 fp16 容差 `allclose`，对 `event_tokens/event_mask/legal_mask/belief_counts/opp_tenpai` 做逐位相等断言。任何编码器改动都必须重跑该测试。
>
> 若仍要做 100 局真实牌谱抽检，应比较 “shard 中已存特征” 与 “同一 seedless 日志重新 JAX 重放” 的逐 step 张量；这验证的是重放/续跑一致性，而不是双解析器一致性。

