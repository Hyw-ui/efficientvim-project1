# 架构说明

## 1. 代码组织

```text
src/efficientvim_course/
├── data.py       # CIFAR-100、固定划分、增强和 DataLoader
├── models.py     # ResNet-18、MobileNetV3-Small、EfficientViM-mini 与 HSM 消融
└── train.py      # 单卡训练、验证、测试、检查点和断点续训
```

`scripts/` 存放可重复运行的数据/模型实验入口：效率测量、结果汇总、误差分析和
报告图表。`tests/` 覆盖固定划分、数据变换、四个模型的前向/反向、参数等容量约束
和一个完整训练 step。

官方 EfficientViM 的 classification 分支作为第三方代码放在
`third_party/EfficientViM-main/`，只保留 `classification/`、`LICENSE`、`README.md`
和 `requirements.txt`。官方模型代码未修改；`models.py` 只调整了加载路径以适配
本仓库的目录结构。来源与许可见根目录 `README.md` 和
`third_party/EfficientViM-main/LICENSE`（MIT）。

## 2. 数据与训练流程

1. `data.py` 读取 CIFAR-100，按类别分层生成固定 45,000/5,000 训练/验证划分，并
   写出 `data/splits/cifar100_val10_seed42.json`。
2. 三个基线和课程版 EfficientViM 共用同一增强、AdamW、warmup+cosine 调度、
   100 epoch 预算和随机种子设置。
3. 验证集用于选择最佳 checkpoint；测试集只在训练完成后评估一次。
4. 训练输出写入 `results/cifar100/<model>/seed<k>/`，包含配置、日志、逐 epoch
   指标、最佳/最后 checkpoint 和 `summary.json`。
5. 后处理脚本从落盘文件重建效率表、逐类/混淆矩阵分析和全部图。

## 3. 模型与 HSM 消融

课程版 EfficientViM-mini 保留官方 EfficientViM block 的 HSM-SSD、FFN、
LayerNorm 和 PatchMerging，只把 stem 下采样率从 16 改为 4 以适配 32×32 输入。
`efficientvim_mini_conv` 将每个 block 的 HSM-SSD 替换为 `ConvLocalMixer`
（depthwise 3×3 卷积加门控 1×1 瓶颈投影），其余结构不变。两者参数量相差
280（1,494,682 对 1,494,402），但消融的 FLOPs 更高，隐状态长度也不同，
因此结论只限定为参数等容量替代。

## 4. 可复现性约定

- 固定划分文件、随机种子、配置文件、冻结依赖、代码提交和实验日志同时保留。
- 随机性目标是“同一流程与统计结论”，不承诺跨硬件逐位一致。
- 不提交完整数据集、训练缓存或大权重；训练和推理均由脚本生成。
- 报告中的数据版本、指标口径和文件路径与仓库内结果保持一致。
