@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python src\realtime_wlasl_webcam.py --variant asl100 --camera 0 --conf 0.05
pause
