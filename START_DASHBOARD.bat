@echo off
title Fraud Detection - Dashboard
color 0A
cls

echo ================================================
echo   FRAUD DETECTION SYSTEM - AutoML Dashboard
echo ================================================
echo.

cd /d "C:\Users\HP\OneDrive\Desktop\project\fraud-detection-system"

:: Write streamlit credentials to skip email prompt
if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
echo [general] > "%USERPROFILE%\.streamlit\credentials.toml"
echo email = "" >> "%USERPROFILE%\.streamlit\credentials.toml"

echo [1/2] Starting Dashboard on http://localhost:8501
echo [2/2] Starting API on http://localhost:8000
echo.
echo ================================================
echo   Open your browser and go to:
echo   http://localhost:8501   (Dashboard)
echo   http://localhost:8000/docs  (API)
echo ================================================
echo.
echo   DO NOT close this window!
echo.

:: Start API in background
start "Fraud API" C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe -m uvicorn fraud_detection_automl.api:app --host 0.0.0.0 --port 8000

:: Start Dashboard (keeps window open)
C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe -m streamlit run fraud_detection_automl/dashboard.py --server.port 8501 --server.headless true --browser.gatherUsageStats false

pause
