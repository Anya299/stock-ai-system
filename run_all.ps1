$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
$RunId = "20261205T145030Z"

if (!(Test-Path $Python)) {
    throw "Virtual environment Python not found."
}

if (!(Test-Path ".\data\processed\$RunId\features\feature_panel.parquet")) {
    throw "Baseline feature panel not found. Pipeline stopped."
}

# Preserve existing outputs before rebuilding.
$Backup = ".\backups\before_rebuild_$(Get-Date -Format 'yyyyMMdd_HHmmss')"

$PathsToBackup = @(
    "reports\ml",
    "reports\eda",
    "reports\sentiment",
    "reports\portfolio",
    "reports\recommendations",
    "models\ml"
)

foreach ($Path in $PathsToBackup) {
    if (Test-Path $Path) {
        $Destination = Join-Path $Backup $Path
        New-Item -ItemType Directory -Force -Path $Destination | Out-Null
        Copy-Item "$Path\*" $Destination -Recurse -Force
    }
}

Write-Host "`n======================================"
Write-Host " STOCK AI SYSTEM - ANALYSIS REBUILD"
Write-Host " Run ID: $RunId"
Write-Host "======================================"

function Run-Stage {
    param(
        [string]$Name,
        [string]$Script
    )

    Write-Host "`n--------------------------------------"
    Write-Host $Name
    Write-Host "--------------------------------------"

    & $Python $Script

    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed. Pipeline stopped."
    }

    Write-Host "$Name completed."
}

# 1. EDA
Write-Host "`n[1/8] Exploratory data analysis"

$EdaCommand = "import importlib.util; p='src/eda.py'; s=importlib.util.spec_from_file_location('eda_module',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); m.main('$RunId')"

& $Python -c $EdaCommand

if ($LASTEXITCODE -ne 0) {
    throw "EDA failed."
}

# 2. ML training
Run-Stage "2/8 - Machine learning training" ".\src\models_ml.py"

# 3. Walk-forward evaluation
Run-Stage "3/8 - Quarterly walk-forward evaluation" ".\src\ml_walk_forward.py"

# 4. Statistical testing
Run-Stage "4/8 - Diebold-Mariano statistical testing" ".\src\ml_statistical_tests.py"

# 5. Sentiment analysis
Run-Stage "5/8 - Sentiment analysis" ".\src\sentiment.py"

# 6. Portfolio optimization
Run-Stage "6/8 - Portfolio optimization" ".\src\portfolio.py"

# 7. Recommendation engine
Run-Stage "7/8 - Final recommendations" ".\src\recommend.py"

# 8. Regression tests
Write-Host "`n[8/8] Running regression tests"

& $Python -m pytest -q

if ($LASTEXITCODE -ne 0) {
    throw "Regression tests failed."
}

# Verify important outputs.
$Required = @(
    ".\reports\eda\regime_labels.parquet",
    ".\reports\ml\test_predictions.parquet",
    ".\reports\ml\walk_forward_predictions.parquet",
    ".\reports\portfolio\optimized_weights.csv",
    ".\reports\recommendations\latest_recommendations.csv",
    ".\reports\recommendations\phase10_summary.json",
    ".\data\processed\$RunId\sentiment\feature_panel_with_sentiment.parquet"
)

foreach ($File in $Required) {
    if (!(Test-Path $File)) {
        throw "Required output missing: $File"
    }
}

Write-Host "`n======================================"
Write-Host " FULL ANALYSIS REBUILD SUCCESSFUL"
Write-Host " All required outputs verified."
Write-Host " Regression tests passed."
Write-Host "======================================"
Write-Host "`nBackup location: $Backup"