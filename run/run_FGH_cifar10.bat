@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
rem Run cumulative F, half/half G, then subset-expansion H in sequence.
rem Fix CIFAR-10 and seeds 1-5; forward other options, preserving each output root.
call "%~dp0F_adaptive_quota.bat" %* --datasets cifar10 --seeds 1 2 3 4 5
if not "%errorlevel%"=="0" exit /b %errorlevel%
call "%~dp0F_half.bat" %* --datasets cifar10 --seeds 1 2 3 4 5
if not "%errorlevel%"=="0" exit /b %errorlevel%
call "%~dp0H_random_expand.bat" %* --datasets cifar10 --seeds 1 2 3 4 5
exit /b %errorlevel%
