# 运行 HSM 消融的 3 个种子；已有 summary.json 则跳过，否则从 last.pth 续训。

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$WorkspaceRoot = Split-Path -Parent $ProjectRoot
$Python = Join-Path $WorkspaceRoot "EfficientViM-main\.venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python"
}

Set-Location -LiteralPath $ProjectRoot

$model = "efficientvim_mini_conv"
$config = "configs\cifar100_efficientvim_mini_conv.yaml"
$seeds = @(0, 1, 2)

foreach ($seed in $seeds) {
    $runDir = Join-Path $ProjectRoot "results\cifar100\$model\seed$seed"
    $summary = Join-Path $runDir "summary.json"
    $lastCheckpoint = Join-Path $runDir "last.pth"

    if (Test-Path -LiteralPath $summary) {
        Write-Host "[skip] $model seed=$seed already has summary.json"
        continue
    }

    $arguments = @(
        "src\train.py",
        "--config", $config,
        "--seed", "$seed"
    )
    if (Test-Path -LiteralPath $lastCheckpoint) {
        Write-Host "[resume] $model seed=$seed from $lastCheckpoint"
        $arguments += @("--resume", $lastCheckpoint)
    }

    Write-Host "============================================================"
    Write-Host "[run] $model seed=$seed"
    Write-Host "============================================================"
    & $Python @arguments

    if ($LASTEXITCODE -ne 0) {
        throw "Training failed: $model seed=$seed exit=$LASTEXITCODE"
    }
}

Write-Host "HSM ablation finished. Results: $ProjectRoot\results\cifar100\$model"
