@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
rem Group C: SPE-inspired difficulty-bin sampling.
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" run_sampling_experiments.py %* --groups C
exit /b %errorlevel%
