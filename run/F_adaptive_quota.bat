@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem Adaptive class quotas based only on previous training OOF class errors.
"%PYTHON_EXE%" run_sampling_experiments.py --output_root quota_experiments %* --groups F
exit /b %errorlevel%
