# 真实天凤凤凰桌数据（2024–2026）→ ACH Phase 0 Shards

本文说明如何把 **2024–2026 年天凤凤凰桌（四麻东南赤、食断有）** 真实对局转换成
`ach` Phase 0 可直接训练的压缩 `.npz` shard。

## 1. 为什么不用 notebook 里的 `hhim8826` parquet 直接筛年份

Notebook 下载的是 `hhim8826/tenhou-houou-mjai` 的 `tenhou-new-*.parquet`，用
`convert_mjai_parquets_to_v6_shards` 转 V6 分片。这个数据集有
`source / kyoku_first / aka_flag` 列，但 **没有日期列**（`game_id` 是内容哈希），
`source` 只对应大致时间段，无法严格取出 2024–2026。

`nikketryhard/tenhou-houou-mjai` 是它的上游，按年发布未压缩 tar：
`tenhou-houou-2024.tar`、`tenhou-houou-2025.tar`、`tenhou-houou-2026.tar`。
tar 内每个成员的文件名以 `YYYYMMDDHH...` 开头，因此可以 **精确** 取指定年份。
这是本实现采用的数据源。

2024 归档 184,424 局、2025 归档 178,897 局；2026 年度 tar 目前覆盖
2026-01-01–2026-01-23，共 12,188 局（上游年度归档尚未更新到 2026 年 9 月）。
默认按 **时间倒序** 取最新的 **60,000 个半庄**（约 64 万小局、约 3,700 万非平凡步，
对应 Phase 0 文档的 6 万半庄下限）：先取完 2026 的 12,188 局，再从 2025 年末取
47,812 局；默认 60k 规模下 2024 不会被选中。原因是 AI 出现后凤桌平均实力持续上升，
新牌谱的训练价值更高。需要覆盖全部三年时可用 `--selection balanced`（在年份间
均衡抽样）。无论哪种选择，输出都按时间升序排列，验证集始终是所选数据中 **最新
的 5%**。若需要 2026 年 1 月之后的牌谱，
可使用 `hhim8826/tenhou-houou-mjai` 的 `tenhou-new-*` parquet，但该数据集没有日期
列、且混有 2023-01–2023-03 的同规则牌谱，无法精确切出 2024–2026，故不作为默认
的严格年度数据源。

## 2. 规则纯度过滤

转换器只接受：

- 4 人麻将（数据源本身是四麻凤凰桌）；
- `start_game.kyoku_first == 0`：东南战半庄，剔除东风战；
- `start_game.aka_flag == true`：赤五有；
- 无 `disconnect / reconnect / timeout / autoplay / tsumogiri_bot` 等脏局标记。

`start_game.names` 在解码后立即删除，不写入 shard，也不落盘到任何中间文件。

## 3. 真实牌谱如何在没有 `mahjax.seed` 的情况下重放

真实天凤牌谱只有事件，没有模拟器 RNG 种子。转换器沿用 notebook/V6 转换器的
核心做法：

1. 从 `start_kyoku.tehais` 还原四家配牌；
2. 从每次 `tsumo` 还原自摸牌、从 `dora` / `ura_markers` 还原宝牌与里宝牌；
3. 按 MahJax 的牌山布局（配牌 `deck[84:136]`、Live Wall `deck[14:83]`、
   岭上 `deck[10:13]`、宝牌指示牌 `deck[9,7,5,3,1]`、里宝牌 `deck[8,6,4,2,0]`）
   构造精确的 136 张 `deck`；
4. 用 `_init_for_next_round_from_prepared` 初始化局面，再按日志显式动作 +
   隐式 `PASS` 逐步 `env.step`；
5. 每一步用与在线环境相同的 `encode_full_phase0_step` 生成特征。

因此离线 shard 与在线 JAX 环境是 **同一个编码器、同一副牌山**，不存在第二套
特征解析器。

未记录的余牌不能从牌谱唯一恢复，其补全规则有两个版本：run3 前为
`sorted_v0`（排序），run3 起的新转换为 `shuffled_v1`（确定性打乱，避免活牌山
与王牌的牌种偏置）。run3 模型允许复用旧 Shard，因此不能仅凭模型版本判断数据
使用哪种补全。Phase 1 Parity 会严格重放识别这两种历史规则：只有一个规则能让
整个半庄的所有张量、动作、标签与步数完全一致才接受，结果会打印并写入报告。
兼容识别不会改写 Shard，新转换仍默认使用 `shuffled_v1`。

平凡步（`num_legal == 1`）仍会在重放中执行以维持牌河/事件流完整，但不会写入
训练 shard；这与文档要求一致。

## 4. 命令

安装可选依赖（共享的 MJAI 牌山重建模块需要 `pyarrow`；`hf` 用于可选的
Hugging Face 备份）：

```bash
pip install -e '.[tenhou,hf]'
# 或者：pip install pyarrow zstandard huggingface_hub
```

下载并转换（默认 2024–2026、60,000 半庄）：

```bash
python -m ach.prepare_tenhou \
    --years 2024 2025 2026 \
    --data-dir /content/data/tenhou_houou \
    --out-dir /content/data/ach_phase0_tenhou \
    --max-games 60000 \
    --round-batch-size 256 \
    --shard-size 50000 \
    --download
```

- `--selection newest`（默认）：按时间倒序取最新的 N 局；`balanced`：在年份间均衡抽样。
- `--max-games 0`：使用所选年份的 **全部** 对局（约 40 万半庄，压缩后 100 GB 以上，
  转换时间也显著变长）。
- 实测压缩后约 **0.31 MB/半庄**：默认 6 万半庄约 18–19 GB；加上 2.7 GB 原始 tar，
  请预留至少 25 GB 磁盘。
- TPU 上可把 `--round-batch-size` 设为每颗芯片 64（如 8 芯片用 `512`），
  转换吞吐会明显高于默认的 256；CPU 冒烟用 `256` 即可。显存/芯片内存不够时
  XLA 会在编译期报 `RESOURCE_EXHAUSTED`（E1000 / CompileTimeHbmOom），转换会自动
  把 batch 减半重试（日志打印实际使用的值），不需要手动调参。单芯片 v5e（16 GB）
  实测 64 需要的 HLO 临时内存约 61 GB，会自动降到能编译的大小。
- `--max-games N`：取最新的 N 局（默认）；验证集是这 N 局中最新 5%。
  当前归档规模（2024: 184,424；2025: 178,897；2026: 12,188）下，默认 60k 覆盖
  2025-09-28 至 2026-01-23，**不含 2024**。`--max-games 191,086` 只会在 newest
  中带入 **1 局** 2024（2025+2026 共 191,085 局之后再取 1 局）；要完整覆盖 2024
  需 `--max-games 375,509`，或直接用 `--selection balanced`。
- `--no-download`：只使用本地已有 tar/解压目录。
- `--no-pmap`：单设备/CPU 调试。
- `--force`：忽略已有 shard 重新转换。

输出：

```
<out-dir>/
  train/phase0_shard_00000.npz ...
  val/phase0_shard_00000.npz ...
  manifest.json
```

Shard 使用 zlib level 1 压缩；真实数据的空间平面非常稀疏，实测约
**0.5 KB/step**（未压缩约 8.8 KB/step）。`Phase0ShardLoader` 用
`np.load` 透明读取，训练时主机异步 `prefetch`。

转换是 **可续跑** 的：每写完一个以整局为边界的 shard 就原子更新 `progress.json`；
中断后同一命令会从最后一个完整 shard 继续，不会重复写入。`progress.json` /
`manifest.json` 记录本次选择与重放参数的指纹，若续跑时 `--years`、`--max-games`、
`--train-ratio` 或步数上限发生变化，会直接报错并要求 `--force`，避免把两份不同的
数据静默拼接。train/val 按半庄 ID 严格分开，`assert_disjoint_game_ids` 会在训练前
再次检查。

## 5. 训练

端到端 Colab TPU notebook：`notebooks/ach_phase0_colab.ipynb`（只做顺序调用；逻辑在
`ach/notebook.py` 与 `ach/colab_setup.py`）。

```bash
python -m ach.run_phase0 \
    --train-dir /content/data/ach_phase0_tenhou/train \
    --val-dir /content/data/ach_phase0_tenhou/val \
    --out-dir /content/checkpoints/ach_phase0 \
    --v6-checkpoint-dir /content/checkpoints/sovereign_v6 \
    --resume \
    --fail-on-gate
```

训练每到一个验证点（默认每 0.25 epoch）会原子写
`<out-dir>/phase0_bundle/train_checkpoint.pkl`，保存在线参数、EMA、AdamW 动量、
全局 step、当前 epoch 的 loader 位置、最优 EMA 和 early-stopping 状态。
Colab 断线后用同一条命令加 `--resume` 即可从下一个未训练 batch 继续，不会重复
训练已完成的 batch。续训会严格校验 `Phase0Config` 的 model/loss/train、shard 列表、
样本数和总 step 预算；任何一项变化都会报错，避免把两次不同实验拼接。
`--fail-on-gate` 让进程在 D1–D4 任一未过线时以非零码退出：正式验收必须带这个
flag，只有全绿 exit 0 才允许声称达到文档效果。

### 5.1 Hugging Face 持久化（Colab 断线保护）

Notebook 的 `Phase0RunConfig` 提供两组可选的 HF Hub 同步，逻辑在 `ach/hf_sync.py`：

- `hf_repo`（model repo）：保存 `phase0_bundle/` 下的
  `ema_params.msgpack`、`manifest.json`、`train_checkpoint.pkl`、`train_history.json`。
  `train_phase0_pipeline` 在 `resume=True` 且本地没有 checkpoint 时会先
  `snapshot_download` 恢复；训练期间后台按 `hf_sync_interval_sec`（默认 600 秒）
  检查文件变化后上传，训练结束（或 `--fail-on-gate` 退出）时再同步一次。
  上传失败只打印原因，不改变本地训练结果与门控判定。
- `hf_shard_repo`（dataset repo）：保存 `train/`、`val/` 的
  `phase0_shard_*.npz` 与 `manifest.json`。`prepare_phase0_data` 在本地没有
  shard manifest 时先尝试恢复，转换完成后再上传。默认关闭；6 万半庄约 19 GB，
  首次上传/下载耗时较长。
- Token 解析顺序：显式参数 → 环境变量 `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`
  → Kaggle Secrets → Colab Secrets → 本地 `hf` 登录缓存。Colab 上把
  `HF_TOKEN` 加到左侧钥匙图标对应的 Secrets 即可；缺少 token 时 HF 同步自动禁用，
  本地训练继续。
- 首次上传会按 `hf_private=True` 创建私有 repo；notebook 默认使用
  `myouo/sovereign-mahjong-ach-phase0`，改成自己的 repo id 或设为 `None` 可关闭。
- 要从零开始一次新 run：同时换新的 `out_dir` 和**全新的** `hf_repo`，
  `resume=True` 只会在新 run 内续训；复用旧 repo 会恢复旧 checkpoint。
  也可以 `resume=False` 配合新 `out_dir`。

```bash
# 可选：完全在 CLI/脚本里使用同一套同步
python -c "from ach.notebook import Phase0RunConfig; from ach.hf_sync import sync_phase0_to_hf; \
cfg=Phase0RunConfig(hf_repo='myouo/sovereign-mahjong-ach-phase0'); sync_phase0_to_hf(cfg)"
```

### 5.2 直接使用 Kaggle 已切好的 shards（Colab 不回切）

Kaggle 转换 notebook 完成后，训练端只需要 restore + train，不需要 Tenhou tar：

```python
from ach.notebook import Phase0RunConfig, restore_phase0_shards, train_phase0_pipeline

cfg = Phase0RunConfig.for_runtime(
    hf_shard_repo="myouo/tenhou-ach-phase0-shards",
    hf_restore_only=True,
    download=False,
)
restore_phase0_shards(cfg)   # 校验 train/val manifest + shard 数，不下载 tar
train_phase0_pipeline(cfg)
```

- `restore_phase0_shards` 在下载大文件**之前**先读取远端 `train/manifest.json` 与
  `val/manifest.json`，要求两个 split 都 `completed=true`；然后只下载
  `summary.shards_written` 列出的 shard。下载后逐个 split 检查磁盘文件名与
  `shards_written` 完全一致（不是只比数量），不完整会直接报错，不会 fallback
  到重新转换。旧版本上传留下的多余 shard 会被精确下载模式排除。
- 如果 repo 缺少 split manifest（例如 Kaggle 最后一次 `sync_phase0_shards_to_hf`
  没有跑完），恢复会在任何大文件下载前报错。回到仍保留 shard 的 Kaggle 会话补跑：
  `from ach.hf_sync import sync_phase0_shards_to_hf; sync_phase0_shards_to_hf(CFG)`；
  或者重新转换/修复后再上传。
- 下载可续传：`download_phase0_shards` 只有在 train/val 两个 split 都完整时才跳过；
  中途断掉的下载会由 `snapshot_download` 继续补齐。
- Colab 上需要 `HF_TOKEN` 对该私有 dataset repo 有读权限，磁盘预留 ≥25 GB。
  同一个 token 还需要读 `myouo/sovereign-mahjong-v6`（D4）并写本次 model repo
  （断点备份）；细粒度 token 要把这三个 repo 都包含进去。
- `prepare_phase0_data` 在 shards 已完整且与本次 `years` / `max_games` /
  `train_ratio` 一致时也会跳过转换；不一致会要求 `force_rebuild=True`，不会
  静默复用另一套选择切出的 shards。训练端建议直接用 `restore_phase0_shards`，
  语义更明确。

本仓库 2026-12-01 的最终 Kaggle sync 曾只上传了 npz/progress、漏掉最终 manifest。
恢复时已按上传的 shard 逐 split 统计唯一 `game_id`，确认 train=57,000、val=3,000
与 60k newest/95-5 选择完全一致，并用 `progress.json` + `round_num` 连续性重建
manifest；root manifest 带 `"reconstructed": true`。重建结果：train 602,536/602,550
clean（99.9977%），val 24,178/24,179 clean（99.9959%），均高于 99.5% 门槛。

`--v6-checkpoint-dir` 用于文档要求的 Dimension 4：与冻结的 V6 BC 检查点做
Duplicate 1v3 对比。若暂时没有该目录，可以用 `--skip-selfplay-gate` 做训练冒烟，
但最终 pass gate 会保持 `gate_passed=False`。D4 的纯 BC 自对局现在对每副牌山做
真正的 4 个座位方位旋转（同一牌山、同一手牌，只旋转玩家/庄家/自风），共 512 局；
`max_steps_per_game` 与复式评估一致为 2400，避免 512 局中因截断而误判。

## 6. 正确性检查

- `tests/test_ach_tenhou.py` 用一个 **去掉 seed 的合成半庄** 验证：
  牌山重建、逐 step 特征与真实模拟器状态一致（spatial 在 fp16 容差内，
  离散张量完全相等），并验证 shard 写入/压缩/读取。
- 真实日志冒烟：`--max-games 100` 时 clean round rate 应为 100%；
  转换器默认在 clean round rate < 99.5% 时直接报错。
- 建议在正式训练前用 `--max-games 1000` 跑一次，检查 `manifest.json` 中
  `rounds_lost_in_parse == 0`、`rounds_desync == 0`、`steps_written > 0`。

## 7. 许可与隐私

数据来自天凤（Tenhou）。天凤对其牌谱的使用有单独条款；请在使用前阅读
[天凤牌谱公开页面](https://tenhou.net/sc/raw/?old) 的条款。原始年度 tar 含玩家
昵称，转换器在解码后立刻丢弃 `names`，shard 中只有牌局状态与动作。若长期保存
原始 tar，请自行评估并遵守数据源条款。
