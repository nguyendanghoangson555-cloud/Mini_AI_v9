@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Train Mini AI Word v4 (Safe CPU/RAM Mode)

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "CPU_THREADS=2"
if not defined TRAIN_STEPS set "TRAIN_STEPS=250"
if not defined SAVE_BEST_ONLY set "SAVE_BEST_ONLY=1"

echo [1/3] Kiem tra RAM trong tren may...
powershell -NoProfile -Command "$os = Get-CimInstance Win32_OperatingSystem; $freeMB = [math]::Round($os.FreePhysicalMemory/1024); Write-Host ('  RAM trong: ' + $freeMB + ' MB'); if ($freeMB -lt 1024) { Write-Host '  [CANH BAO] RAM trong duoi 1 GB, nen dong bot tab trinh duyet!' }"

echo [2/3] Tron deu & loai trung corpus_vi.txt...
python "%ROOT%\shuffle_corpus.py"
if errorlevel 1 (
  echo [LOI] shuffle_corpus.py that bai.
  pause
  exit /b 1
)

echo [3/3] Huan luyen train_word_v4.py (steps=%TRAIN_STEPS%, threads=2, SAVE_BEST_ONLY=%SAVE_BEST_ONLY%)...
python "%ROOT%\train_word_v4.py"
echo.
echo [DONE] Nhan phim bat ky de thoat.
pause >nul
