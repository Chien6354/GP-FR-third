@echo off
setlocal
cd /d "%~dp0"
rem Override PYTHON_EXE in your terminal if python is not your GP environment.
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" run_sampling_experiments.py %*
exit /b %errorlevel%
