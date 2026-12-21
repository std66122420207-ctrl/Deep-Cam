@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem Opens the web app to the internet through a Cloudflare quick tunnel,
rem protected by a secret link (?key=...). Needs cloudflared:
rem   winget install Cloudflare.cloudflared
rem The secret link is printed below once the tunnel is up.
set "DLC_HOME=C:\Users\e2meeting\Deep-Live-Cam"
set "DLC_MODELS_DIR=%DLC_HOME%\models"
if not exist "%DLC_HOME%\venv\Scripts\python.exe" (
  echo [ERROR] venv not found: %DLC_HOME%\venv\Scripts\python.exe
  pause
  exit /b 1
)
"%DLC_HOME%\venv\Scripts\python.exe" "webapp\public.py" %*
pause
