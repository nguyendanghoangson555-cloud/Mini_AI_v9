@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "OLLAMA_MODEL=gemma4:e4b"
if not defined OLLAMA_MODELS set "OLLAMA_MODELS=E:\OllamaModels"

where ollama >nul 2>&1
if errorlevel 1 (
  echo [LOI] Khong tim thay lenh ollama trong PATH.
  pause
  exit /b 1
)

echo [LUU Y] Model %OLLAMA_MODEL% nang ~6.6 GB tren may RAM 8 GB, co the chay cham!
echo         Neu muon nhanh hon, hay dung qwen2.5:1.5b trong start_ai.bat.
echo.

echo [1/3] Kiem tra API Ollama (127.0.0.1:11434)...
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  echo [2/3] Chua chay, dang mo cua so Ollama Serve...
  start "Ollama Serve" cmd /k "set OLLAMA_MODELS=%OLLAMA_MODELS%&& ollama serve"
  timeout /t 4 /nobreak >nul
) else (
  echo [2/3] Ollama da chay san.
)

echo [3/3] Nap san model %OLLAMA_MODEL% vao bo nho...
ollama run %OLLAMA_MODEL% "Xin chao, tra loi ngan gon: san sang."

echo.
echo [XONG] Kiem tra trang thai model:
ollama ps
pause
