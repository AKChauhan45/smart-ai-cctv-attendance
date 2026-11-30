@echo off
title Smart AI CCTV Attendance System - Laptop Launcher
color 0A

echo =====================================================================
echo           SMART AI CCTV ATTENDANCE MANAGEMENT SYSTEM
echo =====================================================================
echo.
echo [*] Checking Python runtime on your laptop...

set "PYTHON_EXE="

:: 1. Check local virtual environment in Attendance project
if exist "..\Attendance-Management-system-using-face-recognition-master\Attendance-Management-system-using-face-recognition-master\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=..\Attendance-Management-system-using-face-recognition-master\Attendance-Management-system-using-face-recognition-master\.venv\Scripts\python.exe"
    goto :FOUND_PYTHON
)

:: 2. Check py launcher for Python 3.11
py -3.11 --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set "PYTHON_EXE=py -3.11"
    goto :FOUND_PYTHON
)

:: 3. Check system default python
python --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set "PYTHON_EXE=python"
    goto :FOUND_PYTHON
)

echo [!] ERROR: Python 3 was not detected in your PATH or virtual environment.
echo     Please install Python 3.11 or run inside Docker.
pause
exit /b 1

:FOUND_PYTHON
echo [*] Using Python interpreter: %PYTHON_EXE%

:: Ensure dependencies are present
echo [*] Verifying libraries (Flask, OpenCV, OpenPyXL, Pandas)...
%PYTHON_EXE% -m pip install flask werkzeug openpyxl pandas >nul 2>&1

echo.
echo =====================================================================
echo  [+] STARTING SMART ATTENDANCE SERVER ON PORT 5000
echo  [+] Access URL: http://localhost:5000
echo  [+] Default Admin Credentials:
echo      - Username: admin
echo      - Password: admin123
echo =====================================================================
echo.

:: Automatically open browser after 2 seconds
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:5000"

:: Start the server from app directory
cd /d "%~dp0app"
%PYTHON_EXE% server.py

pause
