@echo off
cd /d "%~dp0"
echo Launching Telco Customer Churn Streamlit App...
python -m streamlit run app.py
pause
