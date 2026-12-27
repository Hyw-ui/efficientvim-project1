# 数据说明

本项目使用 CIFAR-100 数据集：

- Krizhevsky, A. *Learning Multiple Layers of Features from Tiny Images*. University of Toronto, 2009.
- 官方下载地址：<https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz>
- 训练集 50,000 张、测试集 10,000 张，图像尺寸 32×32，共 100 类。

仓库不提交原始 CIFAR-100 图像。首次运行训练脚本时，`torchvision.datasets.CIFAR100`
会下载数据到 `data/cifar-100-python/`；也可以在离线环境提前下载压缩包并放到
`data/cifar-100-python.tar.gz`，训练脚本会校验并解压。

数据划分使用固定的分层划分文件：

```text
data/splits/cifar100_val10_seed42.json
```

官方训练集 50,000 张按类别分层划为 45,000 张训练集和 5,000 张验证集，seed=42。
所有模型、所有种子和 HSM 消融均复用这一份划分。官方测试集只用于最终报告，
不参与模型选择、早停或超参数调整。

数据只用于本课程实验，不用于真实部署或其他用途；数据集的版权和使用范围遵循
CIFAR-100 官方及相关引用约定。
