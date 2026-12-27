# 工程规范与质量门禁

## 1. 仓库规范

- 根目录提供 `README.md`、`pyproject.toml`、`LICENSE`、`.gitignore` 和环境锁定文件。
- 可复用业务代码位于 `src/efficientvim_course/`，实验入口位于 `scripts/`，测试位于
  `tests/`，配置位于 `configs/`。
- 官方 EfficientViM 分类代码位于 `third_party/EfficientViM-main/`，保留原始许可证与
  来源说明；本项目只调整了加载路径。
- 不提交 CIFAR-100 原始数据、训练缓存或 `.pth` 权重；数据由 `data/README.md`
  说明，训练和预测文件由脚本生成。

## 2. 依赖与环境

`pyproject.toml` 声明项目元数据和直接依赖，`requirements-lock.txt` 记录当前
完整环境。安装方式：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## 3. 质量门禁

本地提交前执行：

```powershell
ruff check .
ruff format --check .
pytest -q
```

`.github/workflows/ci.yml` 在推送到主分支和 Pull Request 时执行相同检查；
`.github/PULL_REQUEST_TEMPLATE.md` 提供变更、验证和风险检查模板。

## 4. 版本与协作

- Git 提交使用 `type(scope): summary` 格式。
- 远程仓库：<https://github.com/Hyw-ui/efficientvim-project1>。
- `main` 为稳定分支；`feature/engineering-standards` 经分支合并进入 `main`，
  最终代码标记为 `v1.0.0`，代码包包含提交历史。
- 分支、Issue、PR 和审查流程见 `CONTRIBUTING.md`；`.github/workflows/ci.yml`
  在推送 `main` 和提交 Pull Request 时执行质量门禁。

## 5. 数据与第三方代码

- 数据：CIFAR-100，来源、划分和不提交原始数据的原因见 `data/README.md`。
- 第三方模型代码：<https://github.com/mlvlab/EfficientViM>，MIT License。
- 本项目代码：MIT License，见根目录 `LICENSE`。
