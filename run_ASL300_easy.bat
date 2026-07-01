@echo off
set "OUTER=C:\Users\HIMANI\OneDrive\Desktop\asl_words_PRETRAINED_WLASL_webcam"
set "INNER=%OUTER%\asl_words_PRETRAINED_WLASL_webcam"

echo Starting ASL 300 Word Detector...
echo.

REM Case 1: normal folder
if exist "%OUTER%\venv\Scripts\activate.bat" if exist "%OUTER%\src\realtime_wlasl_webcam.py" (
    cd /d "%OUTER%"
    call "%OUTER%\venv\Scripts\activate.bat"
    python "%OUTER%\src\realtime_wlasl_webcam.py" --variant asl300 --camera 0 --conf 0.05
    pause
    exit /b
)

REM Case 2: venv in outer folder, src inside duplicate inner folder
if exist "%OUTER%\venv\Scripts\activate.bat" if exist "%INNER%\src\realtime_wlasl_webcam.py" (
    cd /d "%OUTER%"
    call "%OUTER%\venv\Scripts\activate.bat"
    python "%INNER%\src\realtime_wlasl_webcam.py" --variant asl300 --camera 0 --conf 0.05
    pause
    exit /b
)

REM Case 3: everything inside duplicate inner folder
if exist "%INNER%\venv\Scripts\activate.bat" if exist "%INNER%\src\realtime_wlasl_webcam.py" (
    cd /d "%INNER%"
    call "%INNER%\venv\Scripts\activate.bat"
    python "%INNER%\src\realtime_wlasl_webcam.py" --variant asl300 --camera 0 --conf 0.05
    pause
    exit /b
)

echo ERROR: Could not find correct project files.
echo.
echo Check these folders:
echo %OUTER%
echo %INNER%
echo.
echo You need venv folder and src folder.
pause