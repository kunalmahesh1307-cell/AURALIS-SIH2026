@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "auralis_app.py"
) else (
  python "auralis_app.py"
)
pause
