@echo off
setlocal
cd /d "%~dp0"
if not defined RICE_PYTHON set "RICE_PYTHON=%LOCALAPPDATA%\Newton\venv-3.13\Scripts\python.exe"
if not exist "%RICE_PYTHON%" (
  echo Newton Python environment not found: "%RICE_PYTHON%"
  echo Set RICE_PYTHON to your configured Newton Python executable.
  pause
  exit /b 1
)
"%RICE_PYTHON%" -u "%~dp0run_newton.py" %*
if errorlevel 1 (
  pause
  exit /b 1
)
endlocal
