@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1
rem Run A/E/F quota experiments and the B0 ablation in sequence.
rem Forward all extra arguments; stop immediately when any group fails or is interrupted.
call "%~dp0A_quota_baseline.bat" %*
if not "%errorlevel%"=="0" exit /b %errorlevel%
call "%~dp0E_static_quota.bat" %*
if not "%errorlevel%"=="0" exit /b %errorlevel%
call "%~dp0F_adaptive_quota.bat" %*
if not "%errorlevel%"=="0" exit /b %errorlevel%
call "%~dp0B_no_random.bat" %*
exit /b %errorlevel%
