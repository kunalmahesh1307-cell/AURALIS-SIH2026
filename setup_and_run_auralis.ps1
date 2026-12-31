$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== AURALIS Windows setup ===" -ForegroundColor Cyan
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if (-not $pyLauncher) {
    Write-Error "Python Launcher 'py' not found. Install Python 3.12 from python.org and enable the Python Launcher, then reopen PowerShell."
    exit 1
}

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[1/4] Creating Python 3.12 virtual environment..."
    & py -3.12 -m venv (Join-Path $PSScriptRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Could not create .venv. Confirm Python 3.12 is installed with: py -0p" }
} else {
    Write-Host "[1/4] Existing .venv found; keeping it."
}

Write-Host "[2/4] Updating pip..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

Write-Host "[3/4] Installing CPU-only PyTorch 2.2.0 (compatible pair)..."
& $venvPython -m pip install torch==2.2.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "PyTorch CPU install failed. Keep this terminal open and share the final error lines." }

Write-Host "[4/4] Installing project dependencies..."
& $venvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Project dependencies failed to install. Keep this terminal open and share the final error lines." }

Write-Host "Launching AURALIS GUI..." -ForegroundColor Green
& $venvPython (Join-Path $PSScriptRoot "auralis_app.py")
exit $LASTEXITCODE
