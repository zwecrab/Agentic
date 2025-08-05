@echo off
echo Document-to-CSV Extraction Service
echo ===================================

REM Activate the specified virtual environment
echo [INFO] Activating virtual environment...
call "D:\DSAI\ESG\env\Scripts\activate.bat"

REM Check if activation was successful
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment
    echo Please check if the path exists: D:\DSAI\ESG\env\Scripts\activate.bat
    pause
    exit /b 1
)

echo [OK] Virtual environment activated successfully

REM Set the working directory to the project root
cd /d "D:\DSAI\Agentic"

REM Set environment variables
set GEMINI_API_KEY=AIzaSyDwqYiEAKqQr0UYqb4wQEqOOPmxEU7ytuc
set OPENAI_API_KEY=
set CLAUDE_API_KEY=

echo [INFO] Environment variables configured
echo [INFO] Starting the application...
echo.

REM Run the application
python start_server.py

REM Deactivate virtual environment when done
echo.
echo [INFO] Deactivating virtual environment...
call deactivate

echo.
echo [INFO] Application stopped
pause