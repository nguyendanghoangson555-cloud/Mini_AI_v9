@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Mini Agent (CLI)

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"
set "PYTHONUTF8=1"

python "%ROOT%\mini_agent.py" %*
pause
