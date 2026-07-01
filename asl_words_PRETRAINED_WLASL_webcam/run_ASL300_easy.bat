@echo off
cd /d "%~dp0"

echo Starting ASL 300 Word Detector...
echo.

call venv\Scripts\activate.bat

python src\realtime_wlasl_webcam.py --variant asl300 --camera 1 --conf 0.05

pause