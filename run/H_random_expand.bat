@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem H: random warmup, then retain each slot subset and add difficulty-based random samples.
"%PYTHON_EXE%" run_sampling_experiments.py --output_root quota_experiments_H_expand %* --groups H
exit /b %errorlevel%
