@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem F v3: maximum original class size times cumulative error; variable total.
"%PYTHON_EXE%" run_sampling_experiments.py --output_root quota_experiments_F_cumulative_variable %* --groups F
exit /b %errorlevel%
