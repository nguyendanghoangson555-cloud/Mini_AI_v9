@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem Huan luyen word-v4 lien tuc den 12h dem (00:00) roi tu luu & dung.
rem Co the truyen moc khac, vi du: train_until_midnight.bat 23:30

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "CPU_THREADS=2"
if not defined TRAIN_UNTIL set "TRAIN_UNTIL=midnight"
if not defined SAVE_BEST_ONLY set "SAVE_BEST_ONLY=1"
if not "%~1"=="" set "TRAIN_UNTIL=%~1"

set "PYEXE=python"
where python >nul 2>&1
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  ) else (
    echo [ERROR] Khong tim thay Python.
    pause
    exit /b 1
  )
)

cd /d "%ROOT%"
echo Huan luyen word-v4 den moc %TRAIN_UNTIL% (11-12h dem). Nhan Ctrl+C de dung som.
"%PYEXE%" "%ROOT%\train_word_v4.py"
pause
