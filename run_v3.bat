@echo off
chcp 65001 >nul
cd /d E:\mini_ai
echo Dang khoi dong Mini AI v3 tai http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
"C:\Users\Ho?ng S?n\AppData\Local\Programs\Python\Python312\python.exe" E:\mini_ai\web_app.py
pause
