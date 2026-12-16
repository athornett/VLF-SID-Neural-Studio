@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem Part of VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
rem Scripts from 1420MHz Galaxy Studio Standalone V1.6 / RadioScope (Andrew Thornett), adapted.
rem Start VLF SID Neural Studio Standalone (no GNU Radio needed). Drag another .grc onto this file to run that instead.
setlocal
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
cd /d "%~dp0"
set "RT="
if exist "%~dp0ra_runtime.txt" set /p RT=<"%~dp0ra_runtime.txt"
if not defined RT set "RT=%LOCALAPPDATA%\EzRA_GUI\miniforge3"
echo "%RT%"| find " " >nul && if not exist "%RT%\python.exe" set "RT=%SystemDrive%\EzRA_GUI_runtime\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RadioScope\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RadioScope\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RA_Suite\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RA_Suite\miniforge3"
if not exist "%RT%\python.exe" (
  echo VLF SID Neural Studio is not installed yet. Run _1_INSTALL_VLF_SID_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat first.
  pause
  exit /b 1
)
call "%RT%\Scripts\activate.bat" "%RT%"
start "VLF SID Neural Studio" "%RT%\pythonw.exe" "%~dp0vlf_gui\vlf_sid_studio.py" %*
exit /b 0
