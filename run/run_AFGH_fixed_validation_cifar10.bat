@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
if not defined PYTHON_EXE set "PYTHON_EXE=python"
rem New protocol: fixed 50/class holdout; exact archived training subset refits.
rem A baseline + F/G/H, no warmup (generation 1 initializes), 5 runs/group.
"%PYTHON_EXE%" run_sampling_experiments.py --groups A F G H --output_root fixed_validation_experiments --warmup_generations 0 --datasets cifar10 --seeds 1 2 3 4 5 %*
exit /b %errorlevel%
