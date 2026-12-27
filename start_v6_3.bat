@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "ROOT=E:\mini_ai"
set "PYTHONUTF8=1"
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
  echo [LOI] Khong tim thay python.exe.
  pause
  exit /b 1
)

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "BAK_DIR=%ROOT%\backups\%STAMP%"
mkdir "%BAK_DIR%" >nul 2>&1

echo [1/4] Sao luu vao %BAK_DIR%...
if exist "%ROOT%\mini_ai_v3.pth" copy /y "%ROOT%\mini_ai_v3.pth" "%BAK_DIR%\mini_ai_v3.pth" >nul
if exist "%ROOT%\web_app.py" copy /y "%ROOT%\web_app.py" "%BAK_DIR%\web_app.py" >nul

echo [2/4] Kiem tra va xoa BOM UTF-8...
"%PY_EXE%" -c "from pathlib import Path; import py_compile; root=Path(r'E:\mini_ai'); [p.write_text(p.read_text(encoding='utf-8-sig').replace('\ufeff',''), encoding='utf-8') for n in ('web_app.py','train_v3.py','corpus_vi.txt') for p in [root/n] if p.exists()]; py_compile.compile(str(root/'web_app.py'), doraise=True); print('BOM OK - compile OK')"
if errorlevel 1 (
  echo [LOI] Kiem tra BOM hoac compile web_app.py that bai.
  pause
  exit /b 1
)

echo [3/4] Kiem tra Ollama (127.0.0.1:11434)...
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  where ollama >nul 2>&1
  if errorlevel 1 (
    echo [CANH BAO] Khong tim thay lenh ollama. Van tiep tuc chay v3 offline.
  ) else (
    echo [OLLAMA] Chua chay, dang mo cua so ollama serve...
    start "Ollama Serve" cmd /k "ollama serve"
    timeout /t 3 /nobreak >nul
  )
) else (
  echo [OLLAMA] Dang san sang.
)

echo [4/4] Khoi dong Mini Gemini v6.3 (0.0.0.0:8000)...
cd /d "%ROOT%"
"%PY_EXE%" "%ROOT%\web_app.py"
pause
