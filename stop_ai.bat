@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Dung Mini Gemini Local AI

echo [1/2] Dang dung server web_app.py (cong 8000)...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*web_app.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; Write-Host ('  Da dung PID ' + $_.ProcessId) }"

echo [2/2] Dang dung Ollama serve...
taskkill /F /IM ollama.exe >nul 2>&1
if not errorlevel 1 (
  echo   Da dung ollama.exe
) else (
  echo   ollama.exe khong dang chay.
)

echo.
echo [OK] Da tat sach server. Ban co the Eject o E: an toan!
timeout /t 2 /nobreak >nul
