@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
rem Group A: uniform class-balanced sampling.
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" run_sampling_experiments.py %* --groups A
exit /b %errorlevel%
