# 依次重建效率测量、汇总表、误差分析和图表。

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$WorkspaceRoot = Split-Path -Parent $ProjectRoot
$Python = Join-Path $WorkspaceRoot "EfficientViM-main\.venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python"
}

Set-Location -LiteralPath $ProjectRoot

$steps = @(
    @{ Name = "efficiency measurement"; Script = "scripts\measure_efficiency.py" },
    @{ Name = "summary tables"; Script = "scripts\summarize_results.py" },
    @{ Name = "error analysis"; Script = "scripts\analyze_errors.py" },
    @{ Name = "figures"; Script = "scripts\make_figures.py" }
)

foreach ($step in $steps) {
    Write-Host "============================================================"
    Write-Host "[run] $($step.Name)"
    Write-Host "============================================================"
    & $Python $step.Script
    if ($LASTEXITCODE -ne 0) {
        throw "Postprocessing failed: $($step.Name) exit=$LASTEXITCODE"
    }
}

Write-Host "Postprocessing finished. Outputs are under $ProjectRoot\results"
