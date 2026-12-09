@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Run Setup_Local.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" tools\prepare_local_data.py
if errorlevel 1 (
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "%~dp0semantic_search_console.py"
