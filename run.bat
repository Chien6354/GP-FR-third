@echo off
setlocal
cd /d "%~dp0"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
set "GENERATIONS=50"
if not "%~1"=="" set "GENERATIONS=%~1"
"%PYTHON_EXE%" run_sampling_experiments.py --generations %GENERATIONS%
exit /b %errorlevel%
