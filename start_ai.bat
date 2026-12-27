@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PYTHONUTF8=1"
if not defined OLLAMA_MODELS (
  for %%I in ("%ROOT%\..\OllamaModels") do set "OLLAMA_MODELS=%%~fI"
)

set "PY_EXE="
for /f "delims=" %%P in ('where python 2^>nul') do (
  if not defined PY_EXE set "PY_EXE=%%P"
)
if not defined PY_EXE (
  for %%C in (
    "%LocalAppData%\Programs\Python\Python312\python.exe"
    "C:\Python312\python.exe"
  ) do (
    if exist "%%~C" if not defined PY_EXE set "PY_EXE=%%~C"
  )
)
if not defined PY_EXE (
  where py >nul 2>&1 && set "PY_EXE=py -3"
)
if not defined PY_EXE (
  echo [LOI] Khong tim thay Python.
  pause
  exit /b 1
)

echo [1/3] Kiem tra Ollama (thu muc model: %OLLAMA_MODELS%)...
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  where ollama >nul 2>&1
  if errorlevel 1 (
    echo [CANH BAO] Khong tim thay lenh ollama trong PATH.
  ) else (
    echo [OLLAMA] Dang khoi dong ollama serve...
    start "Ollama Serve" /min cmd /k "set OLLAMA_MODELS=%OLLAMA_MODELS%&& ollama serve"
    timeout /t 4 /nobreak >nul
  )
) else (
  echo [OLLAMA] Da san sang.
)

echo [2/3] Mo trinh duyet http://127.0.0.1:8000 sau 2 giay...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"

echo [3/3] Khoi dong Mini Gemini Local AI v7.2...
cd /d "%ROOT%"
"%PY_EXE%" "%ROOT%\web_app.py"
pause
