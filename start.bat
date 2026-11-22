@echo off
rem Starts TEM-AtomTrace in its own Python environment (.venv inside this folder).
rem The packages are installed there, never into the system Python. Delete the .venv folder to start fresh.
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if errorlevel 1 (
  echo Python 3.9 or newer was not found. Install it from https://www.python.org ^(tick "Add python.exe to PATH"^) and try again.
  pause & exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First start: creating the Python environment in .venv ^(one time, about a minute^)...
  %PY% -m venv .venv
  if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
)

rem (Re)install the packages only when requirements.txt changed since the last install.
fc /b requirements.txt ".venv\requirements-installed.txt" >nul 2>nul
if errorlevel 1 (
  echo Installing the required packages into .venv...
  ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
  if errorlevel 1 ( echo Package installation failed ^(check the internet connection^). & pause & exit /b 1 )
  copy /y requirements.txt ".venv\requirements-installed.txt" >nul
)

".venv\Scripts\python.exe" server.py %*
pause
