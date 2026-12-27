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

echo [1/3] Sao luu checkpoint va web_app.py vao %BAK_DIR%...
if exist "%ROOT%\mini_ai_v3.pth" copy /y "%ROOT%\mini_ai_v3.pth" "%BAK_DIR%\mini_ai_v3.pth" >nul
if exist "%ROOT%\web_app.py" copy /y "%ROOT%\web_app.py" "%BAK_DIR%\web_app.py" >nul

echo [2/3] Kiem tra BOM UTF-8 va compile...
"%PY_EXE%" -c "from pathlib import Path; import py_compile; root=Path(r'E:\mini_ai'); [p.write_text(p.read_text(encoding='utf-8-sig').replace('\ufeff',''), encoding='utf-8') for n in ('web_app.py','train_v3.py','corpus_vi.txt') for p in [root/n] if p.exists()]; py_compile.compile(str(root/'web_app.py'), doraise=True); print('BOM OK - compile OK')"
if errorlevel 1 (
  echo [LOI] Kiem tra BOM hoac compile that bai.
  pause
  exit /b 1
)

echo [3/3] Khoi dong Mini Gemini v6.3 (0.0.0.0:8000)...
cd /d "%ROOT%"
"%PY_EXE%" "%ROOT%\web_app.py"
pause
