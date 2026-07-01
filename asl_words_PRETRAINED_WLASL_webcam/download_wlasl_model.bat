@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo.
echo Downloading pretrained WLASL ASL word model...
echo Default: asl100, because it is lighter and faster.
echo.
python src\download_wlasl_model.py --variant asl100
pause
