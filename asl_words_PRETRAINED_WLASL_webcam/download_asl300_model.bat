@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python src\download_wlasl_model.py --variant asl300
pause
