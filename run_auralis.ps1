$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = (Get-Command python -ErrorAction SilentlyContinue).Source }
if (-not $python) { Write-Error "Python not found. Install Python 3.12 or create .venv."; exit 1 }
& $python (Join-Path $PSScriptRoot "auralis_app.py")
exit $LASTEXITCODE
