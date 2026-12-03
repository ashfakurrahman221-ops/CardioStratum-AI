@echo off
title CardioStratum AI - Web Application Launcher
echo =====================================================================
echo           CardioStratum AI - Clinical Decision Support Web App
echo      Daffodil International University (DIU) Final Year Defense
echo =====================================================================
echo.
echo Launching Streamlit Clinical Dashboard...
cd /d "%~dp0"

:: Try python -m streamlit first (standard across all Windows setups)
python -m streamlit run app.py
if %ERRORLEVEL% EQU 0 goto :eof

:: Try py -m streamlit (Python launcher)
py -m streamlit run app.py
if %ERRORLEVEL% EQU 0 goto :eof

:: Try "C:\Program Files\Python310\python.exe"
"C:\Program Files\Python310\python.exe" -m streamlit run app.py
if %ERRORLEVEL% EQU 0 goto :eof

:: If all fail, prompt error
echo.
echo [ERROR] Could not start Streamlit automatically.
echo Please ensure Python and Streamlit are installed.
pause
