@echo off
setlocal
set "rajuPython=%~dp0..\..\work\candyGameEnv\Scripts\python.exe"
if not exist "%rajuPython%" set "rajuPython=python"
"%rajuPython%" -B -u "%~dp0raju.py" %1
if errorlevel 1 pause
