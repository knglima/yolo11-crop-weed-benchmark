@echo off
REM Lanca a demo Gradio (3 modelos YOLO11 lado-a-lado)
cd /d "%~dp0"
.venv\Scripts\python.exe src\demo\app.py
pause
