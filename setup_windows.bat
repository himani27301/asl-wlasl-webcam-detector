@echo off
cd /d "%~dp0"
echo.
echo Setting up Pretrained ASL Word Detector...
echo Recommended Python: 3.10 or 3.11
echo.

if not exist venv (
    python -m venv venv
)

call venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo Installing PyTorch CPU. This can take some time...
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

echo.
echo Installing other packages...
python -m pip install -r requirements.txt

echo.
echo Setup complete.
echo Next run:
echo   .\download_wlasl_model.bat
echo   .\run_asl_words_webcam.bat
echo.
pause
