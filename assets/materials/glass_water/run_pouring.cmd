@echo off
setlocal
set "POUR_PYTHON=%LOCALAPPDATA%\Newton\venv-3.13\Scripts\python.exe"
if defined NEWTON_PYTHON set "POUR_PYTHON=%NEWTON_PYTHON%"
if not exist "%POUR_PYTHON%" (
  echo Set NEWTON_PYTHON to your Newton Python executable.
  pause
  exit /b 1
)
"%POUR_PYTHON%" -u "%~dp0runtime\viewer.py" --demo %*
if errorlevel 1 pause
endlocal
