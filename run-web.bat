@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem This copy has no venv or models of its own: it borrows them from the
rem original project. Change DLC_HOME if the project lives somewhere else.
set "DLC_HOME=C:\Users\e2meeting\Deep-Live-Cam"
set "DLC_MODELS_DIR=%DLC_HOME%\models"
if not exist "%DLC_HOME%\venv\Scripts\python.exe" (
  echo [ERROR] venv not found: %DLC_HOME%\venv\Scripts\python.exe
  pause
  exit /b 1
)
"%DLC_HOME%\venv\Scripts\python.exe" "webapp\run.py" %*
if errorlevel 1 pause
