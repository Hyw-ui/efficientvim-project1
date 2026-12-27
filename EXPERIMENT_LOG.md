# EfficientViM 课程项目实验日志

- 项目：项目 1 — EfficientViM 轻量视觉模型复现与效率分析
- 工作区：代码包中的 `project1/`
- 日志整理日期：2026-12-27
- 数据版本：CIFAR-100；固定划分文件 `data/splits/cifar100_val10_seed42.json`
- 代码版本：Git 仓库提交（见本目录 `.git`）
- 结果目录：`results/cifar100/`、`results/efficiency/`、`results/analysis/`、`results/figures/`
- 最终报告：单独提交的 PDF

> 本日志按实际工作顺序整理。时间取自结果文件的最后修改时间；早期临时输出已清理，正式结果均保留。

## 1. 固定环境与训练协议

| 项目 | 内容 |
|---|---|
| 硬件 | NVIDIA GeForce RTX 4060 Laptop（8GB），Windows 笔记本 |
| 软件 | Python 3.12.4；PyTorch 2.14.1+cu130；torchvision 0.29.1；timm 0.9.16；fvcore 0.1.5；CUDA 13.0；matplotlib 3.11.2 |
| 数据 | CIFAR-100，100 类；官方测试集 10,000 张 |
| 划分 | 官方训练集 50,000 张 → 45,000 训练 / 5,000 验证；分层划分，seed=42，固定文件 |
| 增强 | RandomCrop(32, padding=4) + RandomHorizontalFlip；验证/测试不增强 |
| 训练 | 100 epoch；batch size 128；AdamW；lr=1e-3；weight decay=0.05；warmup=5；cosine 到 0 |
| 其他 | label smoothing=0.1；grad clip=1.0；fp32（amp=false）；不启用 early stopping |
| 随机种子 | 0、1、2 |
| 模型选择 | 按验证集 Top-1 保存 best checkpoint；测试集只在训练结束后评估一次 |
| 指标 | Test Top-1/Top-5、Best Val Top-1、参数量、FLOPs、延迟、吞吐、显存、训练时间 |

训练和评估命令模板（在 `project1` 目录执行）：

```powershell
$PY = ".\.venv\Scripts\python.exe"
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --seed 0
# 其余模型把配置文件名和 --seed 换成对应值
```

## 2. 准备与预检查（2026-12-23 ～ 12-25）

按时间顺序：

1. **12-23 16:59，最小冒烟测试**：用 `configs/smoke.yaml` 和随机数据跑通训练器，三个模型的前向/反向均可运行；同时运行 `tests`。临时输出在后续清理中删除，命令见 README 第 2 节。
2. **12-23 22:01，CIFAR-100 数据准备**：下载 CIFAR-100 并解压到 `data/cifar-100-python/`；之后该目录保留，压缩包已删除。
3. **12-24 16:39，固定划分生成**：生成 `data/splits/cifar100_val10_seed42.json`，得到 45,000 训练 / 5,000 验证；后续所有模型和种子复用该文件。
4. **12-24 16:39–16:47，速度预测量**：运行 `results/timing`、`results/timing2` 两个临时计时目录，仅用于估算每 epoch 时间；两者已在清理时删除，正式效率数据见第 5 节。
5. **12-25 23:15，真实数据检查**：用 1 个 epoch、少量 batch 读取真实 CIFAR-100，确认数据量（45,000 / 5,000 / 10,000）、100 类输出和模型前向均正常；临时目录 `results/check_real` 已删除。

已知异常：EfficientViM-mini 早期尝试 fp16 AMP 时出现过梯度 NaN，因此主实验统一采用 fp32；ResNet-18 和 MobileNetV3-Small 未出现该问题。

早期检查命令（临时输出已清理）：

```powershell
# 冒烟测试（随机数据）
& $PY -m efficientvim_course.train --config configs/smoke.yaml --fake-data --max-train-batches 3 --max-val-batches 2

# 真实数据单批检查
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --epochs 1 --max-val-batches 10 --name check_real
```

## 3. 主实验（2026-12-25 23:30 ～ 12-26 13:29）

三个模型使用相同的数据划分、增强、优化器、epoch 数和种子规则；唯一差异是模型结构和配置。对应命令：

```powershell
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --seed 2

& $PY -m efficientvim_course.train --config configs/cifar100_mobilenetv3_small.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_mobilenetv3_small.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_mobilenetv3_small.yaml --seed 2

& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini.yaml --seed 2
```

执行顺序为：ResNet-18 → MobileNetV3-Small → EfficientViM-mini；完成时间按 `summary.json` 的修改时间记录如下。

| 顺序 | 模型 | seed | 完成时间 | Test Top-1 (%) | Best Val Top-1 (%) | 最佳 epoch | 训练 (s/epoch) |
|---|---|---:|---|---:|---:|---:|---:|
| 1 | ResNet-18 | 0 | 2026-12-25 23:30:51 | 56.80 | 56.64 | 99 | 5.93 |
| 2 | ResNet-18 | 1 | 2026-12-25 23:42:35 | 56.84 | 57.60 | 91 | 6.06 |
| 3 | ResNet-18 | 2 | 2026-12-25 23:55:32 | 56.58 | 56.46 | 90 | 6.04 |
| 4 | MobileNetV3-Small | 0 | 2026-12-26 00:09:49 | 44.24 | 45.28 | 75 | 6.67 |
| 5 | MobileNetV3-Small | 1 | 2026-12-26 11:44:33 | 43.70 | 44.66 | 74 | 6.69 |
| 6 | MobileNetV3-Small | 2 | 2026-12-26 11:59:48 | 43.82 | 44.90 | 89 | 7.15 |
| 7 | EfficientViM-mini | 0 | 2026-12-26 12:29:07 | 48.73 | 48.62 | 91 | 14.16 |
| 8 | EfficientViM-mini | 1 | 2026-12-26 13:02:33 | 48.69 | 49.42 | 81 | 14.21 |
| 9 | EfficientViM-mini | 2 | 2026-12-26 13:29:47 | 46.87 | 47.08 | 91 | 14.86 |

汇总（3 seeds，均值 ± 标准差）：

| 模型 | Test Top-1 (%) | Test Top-5 (%) | Best Val Top-1 (%) | 参数量 | FLOPs (M) |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 56.74 ± 0.14 | 78.31 ± 0.32 | 56.90 ± 0.61 | 11,227,812 | 37.16 |
| MobileNetV3-Small | 43.92 ± 0.28 | 73.11 ± 0.54 | 44.95 ± 0.31 | 1,620,356 | 2.33 |
| EfficientViM-mini | 48.10 ± 1.06 | 71.02 ± 1.84 | 48.37 ± 1.19 | 1,494,682 | 16.74 |

判断：

- ResNet-18 精度最高，但参数量和 FLOPs 也最大。
- EfficientViM-mini 参数量与 MobileNetV3-Small 接近，测试精度高约 4.18 个百分点；但其 FLOPs 约为 MobileNetV3-Small 的 7.2 倍，因此不能据此直接声称“同等计算量下更优”。
- 训练集准确率显示，ResNet-18 和 EfficientViM-mini 均接近 100%，明显过拟合；MobileNetV3-Small 只有约 70%，明显欠拟合。统一训练配方对四个模型并非同等最优预算。

## 4. HSM 消融（2026-12-26 14:57 ～ 15:52）

- 研究问题：去掉 HSM 后，准确率与资源使用如何变化？
- 唯一改动：把每个 `EfficientViMBlock` 中的 `HSMSSD` 替换为参数等容量的 `ConvLocalMixer`（depthwise 3×3 卷积 + 门控 1×1 投影）。其余结构、增强、优化器、epoch、种子完全一致。
- 配置：`configs/cifar100_efficientvim_mini_conv.yaml`。
- 参数量：主模型 1,494,682 → 消融模型 1,494,402（少 280，约 0.02%）。
- FLOPs：主模型 16.74M → 消融模型 17.98M（约 +7.4%）；本消融按参数量对齐，不是 FLOPs 完全匹配。
- 隐状态接口差异：`ConvLocalMixer` 返回的 h 长度为 H×W，官方 HSM 为 state_dim；分类头通过自适应池化兼容，但这是报告和解释中必须说明的边界。

命令：

```powershell
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini_conv.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini_conv.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini_conv.yaml --seed 2
```

| 顺序 | seed | 完成时间 | Test Top-1 (%) | Best Val Top-1 (%) | 最佳 epoch | 训练 (s/epoch) |
|---|---:|---|---:|---:|---:|---:|
| 10 | 0 | 2026-12-26 14:57:57 | 49.43 | 48.84 | 97 | 14.07 |
| 11 | 1 | 2026-12-26 15:24:02 | 49.31 | 49.28 | 96 | 14.55 |
| 12 | 2 | 2026-12-26 15:52:19 | 48.07 | 49.00 | 85 | 15.82 |

汇总：HSM 主模型 48.10 ± 1.06；`ConvLocalMixer` 消融 48.94 ± 0.75；差值 +0.84 个百分点，三个种子方向一致。

判断：在课程规模、100 epoch 设置下，**没有观察到 HSM-SSD 相对于参数等容量局部卷积的精度增益**，H2 未得到支持。由于消融的 FLOPs 更高且隐状态长度不同，这不能直接推广为“HSM 无效”；后续应做 FLOPs 匹配和隐状态长度一致的消融。

## 5. 正式后处理（2026-12-26 23:55 ～ 23:56）

先完成 `results/cifar100/` 中全部 12 个实验，再运行统一后处理：

```powershell
& $PY scripts/measure_efficiency.py
& $PY scripts/summarize_results.py
& $PY scripts/analyze_errors.py
& $PY scripts/make_figures.py
```

### 5.1 资源效率结果

| 模型 | 参数量 | FLOPs (M) | batch-1 延迟 (ms) | b128 吞吐 (img/s) | 推理显存 b1/b128 (MB) | 训练显存 (MB) | 训练总时间 (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 11,227,812 | 37.16 | 1.30 | 32,187 | 61.03 / 70.54 | 254.16 | 9.9 |
| MobileNetV3-Small | 1,620,356 | 2.33 | 4.18 | 26,467 | 23.27 / 29.79 | 84.05 | 11.3 |
| EfficientViM-mini | 1,494,682 | 16.74 | 10.11 | 8,544 | 22.36 / 54.12 | 276.57 | 23.8 |
| EfficientViM-mini (conv) | 1,494,402 | 17.98 | 11.93 | 8,136 | 22.39 / 55.62 | 290.65 | 24.4 |

说明：延迟为 CUDA event 中位数；吞吐为 b128 连续调用加一次同步的结果；每 batch 重复 3 次取中位数；训练显存为 batch 128 一个完整 AdamW 步骤的峰值。测量存在 host 调度和 GPU 时钟噪声，数值会有轮次波动。

判断：实测延迟/吞吐排序与理论 FLOPs 排序不一致（ResNet-18 的 FLOPs 最高，却最快；MobileNetV3-Small 的 FLOPs 最低，却慢于 ResNet-18）。这支持“理论效率不等于实测延迟”的提醒，但测量环境是 32×32、fp32、PyTorch eager，不能直接与论文的部署结果比较。

### 5.2 误差分析结果

- 测试集 10,000 张，每类 100 张；三个种子汇总后得到逐类准确率和混淆矩阵。
- EfficientViM-mini 最差的类别：seal（17.0%）、otter（19.3%）、bowl（19.7%）、possum（21.3%）、woman（22.3%）。
- 最频繁的混淆类对：maple_tree→oak_tree（23.0%）、plate→clock（19.3%）、pine_tree→oak_tree（15.0%）、girl→boy（14.3%）、woman→girl（13.7%）。
- 相对 ResNet-18，EfficientViM-mini 仅有 shark、sea、turtle 等少数类别更高；下降最大的类别包括 bed、train、raccoon、pine_tree、crab。
- 逐类差异同时受参数量、训练动态和类别特性影响，不能单独归因于 HSM-SSD。

### 5.3 输出文件

- `results/efficiency/efficiency.{json,csv,md}`：资源效率。
- `results/main_results.{csv,md}`、`results/training_curves.csv`：主结果和训练曲线。
- `results/analysis/`：逐类准确率、粗类准确率、混淆矩阵、主要混淆类对和 `summary.json`；逐样本预测可由 `scripts/analyze_errors.py` 重新生成。
- `results/figures/`：准确率—参数量、准确率—FLOPs、准确率—延迟、训练曲线、batch scaling、混淆矩阵和逐类差异图。

## 6. 最终报告与验证（2026-12-27）

- 12-27：完成最终实验报告，报告包含官方 ImageNet 设置与课程 CIFAR-100 设置的对照、主结果、HSM 消融、效率、误差分析、局限和复现命令。
- 当前验证：`pytest tests -q` 通过 10 个测试；CIFAR-100 数据可正常加载（训练集 50,000、测试集 10,000）。
- 最终报告已填写作者信息、学号、组内分工和生成式 AI 使用说明。
- 12-27：按新增课程规范完成代码工程化整理：代码迁入 `src/efficientvim_course/`，官方分类代码登记在 `third_party/EfficientViM-main/`，新增 `pyproject.toml`、`LICENSE`、`docs/`、`data/README.md`、CI/PR 模板与 `CONTRIBUTING.md`；本地 `ruff check`、`ruff format --check` 和 `pytest -q` 均通过。

## 7. 当前结论

### 结论

- 主实验已完成：3 个模型 × 3 个种子，共 9 次训练。
- HSM 消融已完成：3 个种子，共 3 次训练。
- 最低完成线所需的三模型、三种子、HSM 消融、精度与资源指标、逐类/混淆分析均已具备。
- H1 仅部分支持：参数相近时 EfficientViM-mini 优于 MobileNetV3-Small，但 FLOPs 差距较大，缺少同 FLOPs 的卷积基线。
- H2 未得到支持：课程规模下 HSM 消融没有观察到精度增益。
- H3 的“理论效率不等于实测延迟”得到支持；batch-1 延迟与吞吐在本组三个主要模型上排序相同，未出现不同排序。
- 官方 EfficientViM 的 ImageNet-1K 主结果与本文 CIFAR-100 结果不可直接比较，本文没有声称复现官方 ImageNet 数字。


## 8. 文件索引

| 内容 | 路径 |
|---|---|
| 主实验结果 | `results/cifar100/<model>/seed<k>/summary.json`、`config.yaml`、`log.txt`、`metrics.jsonl` |
| 主结果汇总 | `results/main_results.csv`、`results/main_results.md`、`results/training_curves.csv` |
| HSM 消融 | `results/cifar100/efficientvim_mini_conv/seed{0,1,2}/`；配置 `configs/cifar100_efficientvim_mini_conv.yaml` |
| 效率测量 | `results/efficiency/`；脚本 `scripts/measure_efficiency.py` |
| 误差与混淆分析 | `results/analysis/`；脚本 `scripts/analyze_errors.py` |
| 图表 | `results/figures/`；脚本 `scripts/make_figures.py` |
| 最终报告 | 单独提交的 PDF |
| 实验说明 | `README.md` |
