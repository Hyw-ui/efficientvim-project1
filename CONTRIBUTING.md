# 协作说明

本项目由课程小组共同完成。协作流程：

1. 用 Issue 记录问题、目标、验收条件和负责人。
2. 从最新 `main` 创建短分支，例如 `feature/...`、`fix/...`、`docs/...`。
3. 提交信息采用 `type(scope): summary`，一次提交只解决一个逻辑问题。
4. 推送分支并创建 Pull Request，说明变更、验证方法与对结果的影响。
5. 本地通过格式、静态检查和测试后再合并。

提交前执行：

```powershell
ruff check .
ruff format --check .
pytest -q
```

数据和模型配置放入 `configs/` 与 `data/`；实验输出保留在 `results/` 中，数据集、
`.pth` 权重和逐样本预测不随代码包提交。报告与实验日志随最终提交单独提供。
