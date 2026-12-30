@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Build MiniAI.exe (PyInstaller)

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

echo [1/2] Checking PyInstaller...
python -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
  echo [INFO] Installing PyInstaller...
  python -m pip install --upgrade pyinstaller
  if errorlevel 1 (
    echo [ERROR] Could not install PyInstaller.
    pause
    exit /b 1
  )
)

echo [2/2] Building dist\MiniAI.exe...
python -m PyInstaller --noconfirm --clean --onefile ^
  --name MiniAI ^
  --add-data "static;static" ^
  --hidden-import cloud_client ^
  --hidden-import ollama_client ^
  --hidden-import rag ^
  --hidden-import agent_tools ^
  --hidden-import local_v3 ^
  --hidden-import local_word_v4 ^
  web_app.py

if errorlevel 1 (
  echo [ERROR] Build failed.
  pause
  exit /b 1
)

echo.
echo [DONE] File created: %ROOT%\dist\MiniAI.exe
echo Place MiniAI.exe next to corpus_vi.txt, notes\, cloud_config.json (optional) and *.pth files when running.
pause
