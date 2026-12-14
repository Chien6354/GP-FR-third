@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
rem No warmup: generation 1 initializes 20/class; strategies start at generation 2.
rem Preserve the original warmup-10 results and fix CIFAR-10, seeds 1-5.
call "%~dp0F_adaptive_quota.bat" %* --output_root quota_experiments_F_no_warmup --warmup_generations 0 --datasets cifar10 --seeds 1 2 3 4 5
if not "%errorlevel%"=="0" exit /b %errorlevel%
call "%~dp0F_half.bat" %* --output_root quota_experiments_G_no_warmup --warmup_generations 0 --datasets cifar10 --seeds 1 2 3 4 5
if not "%errorlevel%"=="0" exit /b %errorlevel%
call "%~dp0H_random_expand.bat" %* --output_root quota_experiments_H_no_warmup --warmup_generations 0 --datasets cifar10 --seeds 1 2 3 4 5
exit /b %errorlevel%
