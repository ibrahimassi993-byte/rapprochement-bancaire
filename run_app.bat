@echo off
echo ========================================================
echo   Lancement de l'Application Streamlit - Audit IA & Rapprochement
echo ========================================================
cd /d "%~dp0"
"C:\Users\alias\AppData\Local\Programs\Python\Python312\python.exe" -m streamlit run app_streamlit.py
pause
