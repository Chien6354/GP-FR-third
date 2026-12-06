@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem Fresh B4 control in the same environment/version as B_no_random.bat.
"%PYTHON_EXE%" run_sampling_experiments.py --output_root sampling_experiments_B_with_random %* --groups B --exploration_samples 4
exit /b %errorlevel%
