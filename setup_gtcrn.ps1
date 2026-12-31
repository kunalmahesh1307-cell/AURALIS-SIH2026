$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    $python = $venvPython
} else {
    $python = (Get-Command python -ErrorAction Stop).Source
}

Write-Host "[AURALIS] Installing optional GTCRN dependencies..."
& $python -m pip install -r (Join-Path $root "requirements-gtcrn.txt")
if ($LASTEXITCODE -ne 0) { throw "GTCRN dependency installation failed." }

$checkpointDir = Join-Path $root "models\checkpoints"
New-Item -ItemType Directory -Force -Path $checkpointDir | Out-Null
$checkpoint = Join-Path $checkpointDir "model_trained_on_dns3.tar"
$url = "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/main/checkpoints/model_trained_on_dns3.tar"

if (-not (Test-Path $checkpoint) -or (Get-Item $checkpoint).Length -lt 100000) {
    Write-Host "[AURALIS] Downloading official GTCRN DNS3 checkpoint..."
    Invoke-WebRequest -Uri $url -OutFile $checkpoint
}

if ((Get-Item $checkpoint).Length -lt 100000) {
    throw "Downloaded GTCRN checkpoint looks incomplete. Delete it and rerun this script."
}

Write-Host "[AURALIS] GTCRN setup complete:"
Write-Host "  Python: $python"
Write-Host "  Checkpoint: $checkpoint"
Write-Host "Launch the GUI with .\run_auralis.ps1 and select GTCRN (Backup)."
