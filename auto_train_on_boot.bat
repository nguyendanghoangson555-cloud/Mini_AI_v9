@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "LOGDIR=%ROOT%\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "LOGFILE=%LOGDIR%\auto_train.log"

set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=2"
set "MKL_NUM_THREADS=2"
set "CPU_THREADS=2"
if not defined TRAIN_STEPS set "TRAIN_STEPS=250"
if not defined SAVE_BEST_ONLY set "SAVE_BEST_ONLY=1"

echo. >> "%LOGFILE%"
echo ============================================================ >> "%LOGFILE%"
echo [%DATE% %TIME%] START auto_train_on_boot >> "%LOGFILE%"
echo ============================================================ >> "%LOGFILE%"

echo [1/4] Checking free RAM... >> "%LOGFILE%"
powershell -NoProfile -Command "$os = Get-CimInstance Win32_OperatingSystem; $freeMB = [math]::Round($os.FreePhysicalMemory/1024); Write-Output ('  Free RAM: ' + $freeMB + ' MB'); if ($freeMB -lt 1024) { Write-Output '  [WARNING] Free RAM below 1024 MB!' }" >> "%LOGFILE%" 2>&1

set "PYEXE=python"
where python >nul 2>&1
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  ) else (
    echo [ERROR] Python executable not found. >> "%LOGFILE%"
    exit /b 1
  )
)
echo Using Python: %PYEXE% >> "%LOGFILE%"

cd /d "%ROOT%"

echo [2/4] Running shuffle_corpus.py... >> "%LOGFILE%"
"%PYEXE%" "%ROOT%\shuffle_corpus.py" >> "%LOGFILE%" 2>&1
if errorlevel 1 (
  echo [ERROR] shuffle_corpus.py failed (exit %ERRORLEVEL%). >> "%LOGFILE%"
) else (
  echo [OK] shuffle_corpus.py completed. >> "%LOGFILE%"
)

echo [3/4] Running train_word_v4.py (steps=%TRAIN_STEPS%, threads=%CPU_THREADS%, SAVE_BEST_ONLY=%SAVE_BEST_ONLY%)... >> "%LOGFILE%"
"%PYEXE%" "%ROOT%\train_word_v4.py" >> "%LOGFILE%" 2>&1
if errorlevel 1 (
  echo [ERROR] train_word_v4.py failed (exit %ERRORLEVEL%). >> "%LOGFILE%"
) else (
  echo [OK] train_word_v4.py completed. >> "%LOGFILE%"
)

echo [4/4] Running train_v3.py... >> "%LOGFILE%"
"%PYEXE%" "%ROOT%\train_v3.py" >> "%LOGFILE%" 2>&1
if errorlevel 1 (
  echo [ERROR] train_v3.py failed (exit %ERRORLEVEL%). >> "%LOGFILE%"
) else (
  echo [OK] train_v3.py completed. >> "%LOGFILE%"
)

echo [%DATE% %TIME%] END auto_train_on_boot >> "%LOGFILE%"
exit /b 0
