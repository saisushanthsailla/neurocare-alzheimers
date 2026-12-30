@echo off
cd /d "%~dp0"
if not exist ".venv-win\Scripts\python.exe" python -m venv .venv-win
".venv-win\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv-win\Scripts\python.exe" manage.py migrate
if errorlevel 1 exit /b 1
".venv-win\Scripts\python.exe" manage.py runserver 127.0.0.1:8000
pause
