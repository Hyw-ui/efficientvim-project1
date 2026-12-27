# 实验说明

## 1. 固定设置

| 项目 | 设置 |
|---|---|
| 数据 | CIFAR-100，45,000 训练 / 5,000 验证 / 10,000 测试 |
| 输入 | 32×32，RandomCrop(pad=4) + RandomHorizontalFlip |
| 训练 | 100 epoch，batch 128，AdamW，标签平滑 0.1，fp32 |
| 模型选择 | 按验证集 Top-1 保存 checkpoint；测试集只评估一次 |
| 随机性 | 三个种子 0/1/2；报告均值与标准差 |
| 硬件 | NVIDIA GeForce RTX 4060 Laptop 8GB |

## 2. 主结果

| 模型 | 参数量 | FLOPs (M) | Test Top-1 (%) |
|---|---:|---:|---:|
| ResNet-18 | 11,227,812 | 37.16 | 56.74±0.14 |
| MobileNetV3-Small | 1,620,356 | 2.33 | 43.92±0.28 |
| EfficientViM-mini | 1,494,682 | 16.74 | 48.10±1.06 |
| EfficientViM-mini（conv 消融） | 1,494,402 | 17.98 | 48.94±0.75 |

## 3. 效率与误差分析

`scripts/measure_efficiency.py` 在 32×32、fp32 条件下测量参数量、FLOPs、batch-1
延迟、batch-128 吞吐、推理/训练显存和训练时间。`scripts/analyze_errors.py` 从
验证集选出的 checkpoint 在测试集上重新推理，输出逐类准确率、粗类准确率、
混淆矩阵、主要混淆类对和逐样本预测。`scripts/make_figures.py` 生成报告用图。

## 4. 结果文件

```text
results/
├── cifar100/        # 每个模型、每个种子的配置、日志、指标和 summary
├── efficiency/      # 效率测量 JSON/CSV/Markdown
├── analysis/        # 逐类准确率、混淆矩阵、主要混淆对等汇总
├── figures/         # 报告图（PNG + PDF）
├── main_results.csv
├── main_results.md
└── training_curves.csv
```

实验的完整时间线和参数选择见根目录 `EXPERIMENT_LOG.md`；正式报告单独提交。
