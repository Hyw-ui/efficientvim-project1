# 依次训练 3 个模型 × 3 个种子；已有 summary.json 则跳过，否则从 last.pth 续训。

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$WorkspaceRoot = Split-Path -Parent $ProjectRoot
$Python = Join-Path $WorkspaceRoot "EfficientViM-main\.venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python"
}

Set-Location -LiteralPath $ProjectRoot

$runs = @(
    @{ Model = "resnet18";            Config = "configs\cifar100_resnet18.yaml" },
    @{ Model = "mobilenet_v3_small";  Config = "configs\cifar100_mobilenetv3_small.yaml" },
    @{ Model = "efficientvim_mini";   Config = "configs\cifar100_efficientvim_mini.yaml" }
)

$seeds = @(0, 1, 2)

foreach ($run in $runs) {
    foreach ($seed in $seeds) {
        $runDir = Join-Path $ProjectRoot "results\cifar100\$($run.Model)\seed$seed"
        $summary = Join-Path $runDir "summary.json"
        $lastCheckpoint = Join-Path $runDir "last.pth"

        if (Test-Path -LiteralPath $summary) {
            Write-Host "[skip] $($run.Model) seed=$seed already has summary.json"
            continue
        }

        $arguments = @(
            "src\train.py",
            "--config", $run.Config,
            "--seed", "$seed"
        )
        if (Test-Path -LiteralPath $lastCheckpoint) {
            Write-Host "[resume] $($run.Model) seed=$seed from $lastCheckpoint"
            $arguments += @("--resume", $lastCheckpoint)
        }

        Write-Host "============================================================"
        Write-Host "[run] $($run.Model) seed=$seed"
        Write-Host "============================================================"
        & $Python @arguments

        if ($LASTEXITCODE -ne 0) {
            throw "Training failed: $($run.Model) seed=$seed exit=$LASTEXITCODE"
        }
    }
}

Write-Host "All main experiments finished. Results: $ProjectRoot\results\cifar100"
