@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo AURALIS virtual environment not found.
  echo Create it with: py -3.12 -m venv .venv
  echo Then activate it and install requirements.txt.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" auralis_run.py mic --seconds 5 --play
echo.
pause
