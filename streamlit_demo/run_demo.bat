@echo off
rem Double-click to start the demo.
cd /d "%~dp0.."
set "PY=%USERPROFILE%\anaconda3_2\envs\gpuenv\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m streamlit run streamlit_demo\app.py %*
pause
