$ErrorActionPreference = "Stop"

Write-Host "================================"
Write-Host " STOCK AI SYSTEM - PIPELINE"
Write-Host "================================"

Write-Host "[1/5] Installing dependencies..."

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

Write-Host "[2/5] Running unit tests..."

python -m pytest -q

Write-Host "[3/5] Running data pipeline..."

python -m src.pipeline data

Write-Host "[4/5] Training models..."

python -m src.pipeline train

Write-Host "[5/5] Evaluating models..."

python -m src.pipeline eval

Write-Host "================================"
Write-Host " PIPELINE COMPLETED"
Write-Host "================================"