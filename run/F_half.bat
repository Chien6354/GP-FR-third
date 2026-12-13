@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem G v2: maximum original class size times fixed half/half error; variable total.
"%PYTHON_EXE%" run_sampling_experiments.py --output_root quota_experiments_F_half_variable %* --groups G
exit /b %errorlevel%
