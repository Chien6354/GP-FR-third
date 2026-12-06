@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem Paired ablation: compare against B_hard.bat; only exploration changes (4 to 0).
"%PYTHON_EXE%" run_sampling_experiments.py --output_root sampling_experiments_B_no_random %* --groups B --exploration_samples 0
exit /b %errorlevel%
