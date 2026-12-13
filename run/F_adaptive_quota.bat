@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem F v2: direct quotas from cumulative OOF errors/seen; preserve old F results.
"%PYTHON_EXE%" run_sampling_experiments.py --output_root quota_experiments_F_cumulative %* --groups F
exit /b %errorlevel%
