# EfficientViM 课程项目1：轻量视觉模型复现与效率分析

GitHub 仓库：<https://github.com/Hyw-ui/efficientvim-project1>

**一句话简介：** 在 CIFAR-100 上以统一训练预算复现课程版 EfficientViM，并完成
HSM 消融、效率测量与误差分析。

## 项目概览

- **问题与场景：** 在课程可承受的 32×32、100 类、100 epoch 预算下，比较轻量视觉
  主干在精度、参数量、FLOPs、延迟和吞吐之间的相对关系，作为视觉状态空间模型
  的课程规模复现与教学实验。
- **主要功能：** 统一数据管线、三个基线与课程版 EfficientViM 的训练/验证/测试、
  HSM-SSD 参数等容量消融、效率测量、逐类误差/混淆矩阵分析和报告图表生成。
- **方法概述：** 固定分层验证集与统一训练配方；课程版 EfficientViM-mini 保留
  官方 HSM-SSD/FFN 结构并调整 stem 下采样率以适配 32×32；用 `ConvLocalMixer`
  替换 HSM-SSD 完成参数等容量消融。架构细节见
  [docs/architecture.md](docs/architecture.md)，实验设置与结果见
  [docs/experiments.md](docs/experiments.md)。

当前代码包含：

- CIFAR-100 数据管线（官方 train/test + 固定分层 10% 验证集）
- 统一单卡训练器（ResNet-18、MobileNetV3-Small、课程版 EfficientViM）
- 课程版 EfficientViM-mini 的 HSM 消融模型（`efficientvim_mini_conv`）
- 效率测量、逐类误差/混淆矩阵分析与报告图表脚本
- 冒烟测试（随机数据下的前向、反向、优化器 step 和完整 epoch）

一键运行三个模型 × 三个种子的脚本是
[scripts/run_main_experiments.ps1](scripts/run_main_experiments.ps1)，HSM 消融的
三个种子由 [scripts/run_ablation_experiments.ps1](scripts/run_ablation_experiments.ps1)
运行。实验日志见 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)，最终实验报告单独提交。

## 目录结构

```text
project1/
├─ .github/workflows/ci.yml # 格式、静态检查与测试工作流
├─ .gitignore
├─ LICENSE                  # 本项目 MIT 许可证
├─ pyproject.toml           # 项目元数据、依赖和工具配置
├─ configs/                 # 每个实验唯一配置
├─ data/                    # 数据说明和固定划分文件（CIFAR-100 运行时下载）
├─ docs/                    # 架构、实验与复现说明
├─ results/                 # 配置、日志、指标、效率、误差分析和图表
│  ├─ cifar100/             # 主实验与 HSM 消融的原始运行目录
│  ├─ efficiency/           # 参数量、FLOPs、延迟、吞吐、显存和训练时间
│  ├─ analysis/             # 逐类准确率、混淆矩阵和汇总结果
│  └─ figures/              # 报告用图（PNG + PDF）
├─ scripts/
│  ├─ run_main_experiments.ps1
│  ├─ run_ablation_experiments.ps1
│  ├─ run_postprocessing.ps1
│  ├─ summarize_results.py
│  ├─ measure_efficiency.py
│  ├─ analyze_errors.py
│  └─ make_figures.py
├─ src/efficientvim_course/
│  ├─ __init__.py
│  ├─ data.py               # 数据、划分、增强、DataLoader
│  ├─ models.py             # 四个模型的统一构建入口（含 HSM 消融）
│  └─ train.py              # 训练/验证/测试和断点保存
├─ tests/
├─ third_party/
│  └─ EfficientViM-main/    # 官方 classification 分支、许可证与来源说明
├─ CONTRIBUTING.md
├─ EXPERIMENT_LOG.md        # 按工作顺序整理的实验日志
├─ requirements-lock.txt    # 环境锁定文件
└─ README.md
```

## 环境要求与安装

需要 Python 3.11–3.12；正式实验在 Python 3.12.4、PyTorch 2.14.1+cu130、
CUDA 13.0、NVIDIA GeForce RTX 4060 Laptop（8GB）上完成。从 GitHub 克隆后
进入 `efficientvim-project1/`，或解压代码包后进入 `project1/`，后续命令均在
仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

也可以用 `requirements-lock.txt` 复现当前环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

以下命令都在 `project1` 目录执行；`$PY` 指向上面的虚拟环境：

```powershell
$PY = ".\.venv\Scripts\python.exe"
```

环境锁定文件 `requirements-lock.txt` 保存了 torch、torchvision、timm、fvcore、
matplotlib、pytest、ruff 等依赖的当前版本。

## 主要结果与指标口径

| 模型 | 参数量 | FLOPs (M) | Test Top-1 (%) | Test Top-5 (%) |
|---|---:|---:|---:|---:|
| ResNet-18 | 11,227,812 | 37.16 | 56.74±0.14 | 78.31±0.32 |
| MobileNetV3-Small | 1,620,356 | 2.33 | 43.92±0.28 | 73.11±0.54 |
| EfficientViM-mini | 1,494,682 | 16.74 | 48.10±1.06 | 71.02±1.84 |
| EfficientViM-mini（conv 消融） | 1,494,402 | 17.98 | 48.94±0.75 | 70.89±0.72 |

报告的是三个随机种子的均值±标准差；Top-1/Top-5 只在验证集选出
checkpoint 后，于 CIFAR-100 官方测试集评估一次。FLOPs 采用官方仓库一致的
`fvcore.nn.flop_count` 口径（1 MAC 计为 1 FLOP）。完整结果和效率表见
[docs/experiments.md](docs/experiments.md) 与 `results/`。

## 1. 测试与代码检查

```powershell
& $PY -m ruff check .
& $PY -m ruff format --check .
& $PY -m pytest tests -q
```

仓库同时提供 [.github/workflows/ci.yml](.github/workflows/ci.yml)，在推送主分支
和提交 Pull Request 时运行同样的格式、静态检查和测试门禁。工程规范细节见
[docs/engineering.md](docs/engineering.md)。

应看到所有测试通过，其中包括：

- 分层划分人数正确、无重叠；
- 四个模型（含 HSM 消融）都能完成 32×32、100 类的前向和反向；
- HSM 消融与主模型的参数总量匹配在 1% 以内，且消融网络中不再包含 HSMSSD；
- 随机数据上的一个完整训练 step 能成功执行。

## 2. 最小可运行示例

先用随机 32×32 数据跑通训练器，不下载 CIFAR-100：

```powershell
& $PY -m efficientvim_course.train --config configs/smoke.yaml --fake-data `
    --max-train-batches 3 --max-val-batches 2
```

输出位于 `results/smoke/<model>/seed0/`，至少包含：

- `config.yaml`：实际生效配置
- `log.txt`：运行日志
- `metrics.jsonl`：逐 epoch 训练/验证指标
- `best.pth`、`last.pth`
- `summary.json`：最终测试指标

四个模型都试一遍：

```powershell
& $PY -m efficientvim_course.train --config configs/smoke.yaml --fake-data --model resnet18 `
    --max-train-batches 3 --max-val-batches 2
& $PY -m efficientvim_course.train --config configs/smoke.yaml --fake-data --model mobilenet_v3_small `
    --max-train-batches 3 --max-val-batches 2
& $PY -m efficientvim_course.train --config configs/smoke.yaml --fake-data --model efficientvim_mini `
    --max-train-batches 3 --max-val-batches 2
& $PY -m efficientvim_course.train --config configs/smoke.yaml --fake-data --model efficientvim_mini_conv `
    --max-train-batches 3 --max-val-batches 2
```

## 3. 数据获取与目录放置

首次训练时会自动通过 torchvision 下载 CIFAR-100 到 `data/`。

如果网络较慢，也可以先手动下载并把压缩包放到 `data/cifar-100-python.tar.gz`，训练脚本会校验并解压：

```powershell
curl.exe -L -C - -o data\cifar-100-python.tar.gz `
    https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
```

```powershell
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml `
    --epochs 1 --max-train-batches 20 --max-val-batches 10
```

该命令会同时生成固定划分文件：

```text
data/splits/cifar100_val10_seed42.json
```

之后所有模型和所有种子都必须使用同一个划分文件，不能重新生成或修改。

## 4. 正式训练

```powershell
# ResNet-18，3 个种子
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_resnet18.yaml --seed 2

# MobileNetV3-Small，3 个种子
& $PY -m efficientvim_course.train --config configs/cifar100_mobilenetv3_small.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_mobilenetv3_small.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_mobilenetv3_small.yaml --seed 2

# 课程版 EfficientViM，3 个种子
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini.yaml --seed 2
```

## 5. HSM 消融训练

指导书的最低完成线要求一项消融。新增模型 `efficientvim_mini_conv` 与
`efficientvim_mini` 的唯一结构差异是：每个 `EfficientViMBlock` 中的
`HSMSSD` 都被替换为 `ConvLocalMixer`（depthwise 3×3 卷积 + 门控的 1×1
瓶颈投影），其余 stem、`embed_dim`、`depths`、dwconv、FFN、LayerScale、
分类头和训练配置完全不变。瓶颈宽度按 stage 自动选择，使每个替换模块的
参数量匹配原 HSMSSD；消融模型总参数量为 1,494,402，主模型为 1,494,682
（相差约 0.02%）。注意这是**参数量等容量**的替代：按官方 fvcore 口径，
消融模型的 FLOPs 为 17.98M，主模型为 16.74M，报告中必须如实说明，不能
称其为计算量完全匹配。另外，ConvLocalMixer 返回给 stage 分类头的隐状态 h
长度为 H×W，而官方 HSM 的 h 长度为 state_dim；分类头通过自适应平均池化
可以处理这种长度差异，但这属于消融的接口差异，报告中一并说明。

一键训练 3 个种子（缺少 `summary.json` 时会自动续训；预计合计约
1.5—2 小时）：

```powershell
.\scripts\run_ablation_experiments.ps1
```

如果执行策略阻止脚本，使用：

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\run_ablation_experiments.ps1
```

也可以手动运行：

```powershell
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini_conv.yaml --seed 0
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini_conv.yaml --seed 1
& $PY -m efficientvim_course.train --config configs/cifar100_efficientvim_mini_conv.yaml --seed 2
```

输出目录为 `results\cifar100\efficientvim_mini_conv\seed{0,1,2}`，文件结构
与主实验一致。训练完成后重新运行后处理（见第 9 节），消融行会自动进入
主表和图表。

## 6. 效率测量

```powershell
& $PY scripts/measure_efficiency.py

# 也可以只测量部分模型
& $PY scripts/measure_efficiency.py --models resnet18 efficientvim_mini_conv
```

脚本不需要 checkpoint，可以在消融训练前先测架构效率。协议对所有模型一致：

- 输入 32×32、fp32、CUDA，batch = 1 / 32 / 128；
- 先做 50 次模型预热，并用短时大矩阵乘法先把 GPU 时钟拉高；
- 延迟为 CUDA event 的中位数，另记录 p95；吞吐为一段连续调用加一次同步的
  wall-clock 结果；每个 batch 重复测量 3 次并取中位数；
- 显存峰值为 `torch.cuda.max_memory_allocated`，包括模型、输入和激活；
  训练显存是 batch=128 下完整 AdamW 一步（含优化器状态与梯度）；
- FLOPs 使用官方仓库相同的 `fvcore.nn.flop_count` 口径（1 MAC 计为 1
  FLOP，逐元素激活/池化等不计）；
- 训练 epoch 时间读取自已完成的 `results\cifar100\...\metrics.jsonl`
  （剔除首个 epoch，不含验证时间）。

输出：

```text
results\efficiency\efficiency.json   # 供 summarize_results.py 读取
results\efficiency\efficiency.csv    # 所有标量指标
results\efficiency\efficiency.md     # 可直接放进报告的表格
```

本机实测中，batch-1 延迟与吞吐的排序和 FLOPs 排序并不一致；小模型在
Windows/PyTorch eager 下明显受 host launch 开销影响。这是 H3 的有效证据，
必须在报告中区分“所测延迟”和“论文理论效率”。

## 7. 逐类误差与混淆矩阵

```powershell
& $PY scripts/analyze_errors.py
```

脚本读取 `results\cifar100\<model>\seed<k>\summary.json` 指定的验证集最优
checkpoint（`best.pth`），在官方测试集上推理一次，并检查重算的 Top-1 与
`summary.json` 完全一致。测试集只用于最终报告，不能用于选模型、早停或调参。
尚未训练的消融模型会自动跳过。

主要输出：

```text
results\analysis\predictions\<model>_seed<k>.npz   # logits / y_true / y_pred
results\analysis\per_class_accuracy.csv
results\analysis\per_class_accuracy_summary.csv
results\analysis\per_superclass_accuracy*.csv      # 20 个粗类
results\analysis\confusion_{counts,normalized}_<model>.npy
results\analysis\confusion_normalized_<model>.csv
results\analysis\top_confusions.csv
results\analysis\per_class_comparison.csv
results\analysis\class_deltas_efficientvim_mini_vs_*.csv
results\analysis\summary.json
```

## 8. 报告图表

```powershell
& $PY scripts/make_figures.py
```

脚本只读取已经落盘的 CSV/JSON/NPY，不加载模型、不触碰测试集。输出位于
`results\figures\`（PNG 和 PDF 各一份）：

- `accuracy_vs_params` / `accuracy_vs_flops` / `accuracy_vs_latency`；
- `training_curves`（train/val，均值 ± 标准差带）；
- `batch_scaling`（吞吐和延迟随 batch 的变化）；
- `confusion_matrix_<model>`；
- `per_class_accuracy`；
- `class_deltas`（EfficientViM-mini 相对最强基线的逐类增益/损失）。

## 9. 一键后处理

完成主实验和/或消融训练后，可以一次重建全部表格、效率数据、误差分析和
图（依次运行 `measure_efficiency.py`、`summarize_results.py`、
`analyze_errors.py`、`make_figures.py`）：

```powershell
.\scripts\run_postprocessing.ps1
```

也可以：

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\run_postprocessing.ps1
```

该步骤需要在空闲 GPU 上运行数分钟；即使某个模型尚未训练，效率部分仍会
测量它的架构，而准确率/误差部分只处理已经有 `summary.json` 的运行。

## 课程规模设置说明

- 数据：CIFAR-100 官方训练集划出 10% 分层验证集，测试集只评估一次。
- 增强：RandomCrop(32, padding=4) + RandomHorizontalFlip；所有模型（含消融）完全一致。
- 优化器：AdamW + warmup + cosine 调度；配置文件中的 lr 是初始值，后续应通过验证集做相同预算的调参。
- 精度：当前配置统一使用 fp32（`amp: false`）。在 RTX 4060 上实测，EfficientViM-mini 开启 fp16 AMP 后梯度出现 NaN，而 ResNet-18/MobileNetV3-Small 正常；为保证三个模型预算一致，暂不启用 AMP，后续可单独验证 bf16 或对 HSM 关键算子保持 fp32。
- 模型选择：当前固定跑完设定 epoch，并按验证集 Top-1 保存 best checkpoint；尚未启用 early stopping。如果后续启用，所有模型必须使用同一 patience 和同一验证集。
- EfficientViM-mini：
  - `embed_dim=[64, 96, 160]`
  - `depths=[2, 2, 2]`
  - `state_dim=[16, 9, 4]`
  - 官方 Stem 的 stride 从 (2,2,2,2) 改为 (2,2,1,1)，以适配 32×32 输入，保证每个 stage 的特征图仍为正方形。
  - 这不是论文的 ImageNet M1 配置，报告中必须单独说明。

## 已知边界

- 当前 baseline 使用 torchvision 默认 ResNet-18/MobileNetV3-Small 结构（无预训练），后续需在验证集上确认是否需要 CIFAR 风格 stem 等适配。
- EfficientViM-mini 的 fp16 AMP 稳定性尚未解决，当前用 fp32；如果后续要报告 AMP 效率，需先修复并重新验证。
- HSM 消融已完成 3 个种子：测试 Top-1 为 48.94±0.75%，比 HSM 主模型 48.10±1.06% 高 0.84 个百分点；两者参数量接近，但消融 FLOPs 高约 7.4%（见第 5 节）。
- 效率测量使用官方 fvcore 口径（1 MAC 计为 1 FLOP，逐元素激活/池化不计）；batch-1 延迟在 Windows/PyTorch eager 下受 host launch 影响较大，不能直接等同于论文的部署延迟。GPU 时钟预热和测量协议见第 6 节。
- 逐类准确率、混淆矩阵和逐样本预测来自官方测试集，只用于最终报告，不参与任何模型选择或超参调整。
- MobileNetV3-Small 在统一配方下训练集准确率约 70%，相对 ResNet-18 和 EfficientViM-mini（都超过 99%）明显欠拟合；这是共享训练配方的局限，应在报告中讨论，不能用单独调参后的结果替换主结果。
- 结果目录中的 `summary.json` 来自验证集选出的 checkpoint，测试集仅用于最终报告。

## 团队分工与贡献说明

- 项目协调：黄彦玮（202425310309）
- 数据与评测：赖逸恒（202425310310）
- 模型与训练：黄彦玮、庄佳鹏（202425310328）
- 脚本、图表与报告整理：黄彦玮

具体角色、产出与报告中的贡献说明见提交的最终实验报告附录 C。协作流程见
[CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证、数据与第三方代码来源

- **本项目代码：** MIT License，见 [LICENSE](LICENSE)。
- **数据：** CIFAR-100（Krizhevsky, 2009），官方下载地址和划分约定见
  [data/README.md](data/README.md)。原始数据不随代码包提交。
- **第三方代码：** 官方 EfficientViM 仓库
  <https://github.com/mlvlab/EfficientViM> 的 `classification` 分支（MIT License）作为
  未修改的模型实现副本放在
  [third_party/EfficientViM-main](third_party/EfficientViM-main)。本项目只调整了
  加载路径，并补充了课程版 stem、训练器、消融和评测代码；官方原许可证随副本保留。

## 本机实测速度

在 RTX 4060 Laptop 8GB、fp32、batch size 128、CIFAR-100 32×32 上测得：

| 模型 | 稳定后每 epoch 训练时间 | 100 epoch 约需 |
|---|---:|---:|
| ResNet-18 | 6.01 s | 约 10 分钟 |
| MobileNetV3-Small | 6.84 s | 约 11 分钟 |
| EfficientViM-mini | 14.41 s | 约 24 分钟 |

以上是正式 3 个种子 `metrics.jsonl` 的实测均值（剔除首个 epoch，不含验证）；
最早的估算表格偏保守，已用正式结果替换。Windows 下首个 epoch 的 DataLoader
worker（`num_workers=4`）启动还会额外多花约 10—30 秒，第二个 epoch 起进入
稳定速度。HSM 消融的 3 个种子已按同样的 100 epoch 预算完成。
