@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\streamlit.exe
    echo Run setup first: see README.md
    pause
    exit /b 1
)
echo Starting Cognitive Load Estimation Dashboard...
echo Close this window or press Ctrl+C to stop the server.
".venv\Scripts\streamlit.exe" run "app.py" --server.port 8501 --browser.gatherUsageStats false
pause
