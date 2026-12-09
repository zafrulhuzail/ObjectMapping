@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
if not exist "mapping-settings.json" copy "mapping-settings.example.json" "mapping-settings.json" >nul
".venv\Scripts\python.exe" tools\fetch_clip_model.py
if errorlevel 1 goto failed
".venv\Scripts\python.exe" tools\prepare_local_data.py
if errorlevel 1 goto failed
echo Setup finished. Double-click Open_Object_Search.cmd.
pause
exit /b 0
:failed
echo Setup stopped. Read the error above. Install Python 3.13 for your user account if Python is missing.
echo See README.md. Administrator rights are not needed for this virtual environment.
pause
exit /b 1
