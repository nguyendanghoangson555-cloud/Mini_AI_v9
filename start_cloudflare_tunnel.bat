@echo off
chcp 65001 >nul
setlocal EnableExtensions
title Mini AI - Cloudflare Quick Tunnel

set "TARGET_URL=http://127.0.0.1:8000"

where cloudflared >nul 2>&1
if errorlevel 1 (
  echo [MISSING] Chua cai cloudflared tren may.
  echo Cai nhanh bang lenh:
  echo   winget install --id Cloudflare.cloudflared
  echo Hoac tai tai: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
  pause
  exit /b 1
)

echo ========================================================
echo   Dang mo Cloudflare Quick Tunnel toi %TARGET_URL%
echo   (Nho dam bao web_app.py dang chay o cong 8000)
echo   Luu y: Cac API quan tri van bi khoa voi IP ngoai (403)
echo ========================================================
echo.
cloudflared tunnel --url %TARGET_URL%
pause
