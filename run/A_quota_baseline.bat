@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem Same A baseline in the quota study root, enabling paired A/E/F summaries.
"%PYTHON_EXE%" run_sampling_experiments.py --output_root quota_experiments %* --groups A
exit /b %errorlevel%
