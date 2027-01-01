@echo off
rem Starts AeroPredict from any folder. Uses "python -m streamlit" because some Windows
rem Application Control policies block streamlit.exe (the launcher) but allow python itself.
cd /d "%~dp0"
python -m streamlit run app.py %*
