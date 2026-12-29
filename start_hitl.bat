@echo off
chcp 65001 >nul
cd /d "%~dp0"
python main.py --hitl --port 8090 %*
pause
