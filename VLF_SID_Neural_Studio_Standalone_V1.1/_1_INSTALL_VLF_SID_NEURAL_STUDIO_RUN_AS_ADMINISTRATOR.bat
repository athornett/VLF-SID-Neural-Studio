@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem Part of VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
rem Scripts from 1420MHz Galaxy Studio Standalone V1.6 / RadioScope (Andrew Thornett), adapted.
rem ======================================================================
rem  VLF SID Neural Studio - one-time installer (Windows 10/11, 64-bit)
rem  Installs a private Python (Miniforge, conda-forge) with everything the program needs, including PyTorch
rem  (CPU). GNU Radio is NOT needed and is not installed. Nothing is added to your PATH.
rem  With an offline bundle (VLF_SID_offline\windows, made by Make_Offline_Bundle_Run-as-administrator.bat) next
rem  to this file, everything is installed from it and no internet connection is needed.
rem ======================================================================
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
title VLF SID Neural Studio installer
cd /d "%~dp0"
set "RT="
if exist "%~dp0ra_runtime.txt" set /p RT=<"%~dp0ra_runtime.txt"
if not defined RT set "RT=%LOCALAPPDATA%\EzRA_GUI\miniforge3"
echo "%RT%"| find " " >nul && if not exist "%RT%\python.exe" set "RT=%SystemDrive%\EzRA_GUI_runtime\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RadioScope\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RadioScope\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RA_Suite\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RA_Suite\miniforge3"

set "OFF=%~dp0VLF_SID_offline\windows"
set "OFFLINE="
if exist "%OFF%\Miniforge3-Windows-x86_64.exe" if exist "%OFF%\packages_explicit.txt" if exist "%OFF%\pkgs" set "OFFLINE=1"

echo.
echo  VLF SID Neural Studio Standalone installer
echo  ------------------------------------------
echo  I will now install a private copy of Python (Miniforge3, from conda-forge), the Python
echo  packages VLF SID Neural Studio uses and PyTorch (CPU). GNU Radio is not needed.
echo  The first time it takes several minutes (usually 5-15), about 3 GB of disk space and an
echo  internet connection (not with an offline bundle). Leave this window open until it says
echo  "Installation finished".
echo.
echo  Python runtime folder: %RT%
if defined OFFLINE echo  Offline bundle found in VLF_SID_offline\windows: no internet connection is needed.
echo.

if exist "%RT%\python.exe" goto havepy
set "MF=%TEMP%\Miniforge3-Windows-x86_64.exe"
if not defined OFFLINE goto mfdownload
set "MF=%OFF%\Miniforge3-Windows-x86_64.exe"
echo [1/5] Using Miniforge3 from the offline bundle.
goto mfready
:mfdownload
echo [1/5] Downloading Miniforge3 (about 90 MB)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/conda-forge/miniforge/releases/download/25.11.0-0/Miniforge3-Windows-x86_64.exe' -OutFile '%MF%'"
if not exist "%MF%" curl.exe -L -o "%MF%" "https://github.com/conda-forge/miniforge/releases/download/25.11.0-0/Miniforge3-Windows-x86_64.exe"
if not exist "%MF%" goto dlfail
:mfready
rem run a copy from %TEMP%: the Miniforge installer fails when its own path is long (deep folders)
set "MFRUN=%TEMP%\VLF_SID_Miniforge3_setup.exe"
copy /y "%MF%" "%MFRUN%" >nul
if not exist "%MFRUN%" goto dlfail
set "GOT="
for /f "usebackq delims=" %%H in (`powershell -NoProfile -Command "(Get-FileHash -Algorithm SHA256 -LiteralPath '%MFRUN%').Hash.ToLower()"`) do set "GOT=%%H"
if /i not "%GOT%"=="92df4871de8838c5651aa799aff9cdf2c770e1d0695e4654a5419640802b6b4c" goto hashfail
echo       SHA-256 checked - this is the published Miniforge3 25.11.0-0.
echo [2/5] Installing Miniforge3 into %RT% (a few minutes; the window may look idle) ...
start /wait "" "%MFRUN%" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=%RT%
del "%MFRUN%" >nul 2>&1
if not exist "%RT%\python.exe" goto instfail
if not defined OFFLINE del "%MF%" >nul 2>&1

:havepy
call "%RT%\Scripts\activate.bat" "%RT%"
if errorlevel 1 goto instfail
if defined OFFLINE goto offinst

echo [3/5] Installing the Python packages (Qt, numpy, scipy, plotting, GOES files, pictures, 3D views).
echo       This is the longest step - several minutes, with long pauses between messages.
call conda install -y -c conda-forge "python>=3.10,<3.14" numpy scipy pyqt pyyaml matplotlib h5py pillow plotly
if errorlevel 1 (
  echo  Package installation reported an error. Trying the essential packages only...
  call conda install -y -c conda-forge "python>=3.10,<3.14" numpy scipy pyqt pyyaml matplotlib h5py
  if errorlevel 1 goto pkgfail
)
echo [4/5] Installing PyTorch (CPU version, about 200 MB) for training the SID network...
python -m pip install --no-input torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 echo    (PyTorch could not be installed - everything works without it except training the network)
goto pkgsdone

:offinst
echo [3/5] Installing the Python packages from the offline bundle (several minutes)...
if not exist "%RT%\pkgs" mkdir "%RT%\pkgs"
python "%~dp0vlf_gui\offline_bundle.py" verify "%OFF%"
if errorlevel 1 goto offfail
rem conda only takes an archive from its cache when it knows the archive's address, so install straight from
rem the bundle's own files: the exact package list with each address changed to the local file (MD5 still checked)
set "LOCALX=%TEMP%\VLF_SID_packages_local.txt"
powershell -NoProfile -Command "$p=(Resolve-Path -LiteralPath '%OFF%\pkgs').Path.Replace('\','/').Replace(' ', [string][char]37 + '20'); (Get-Content -LiteralPath '%OFF%\packages_explicit.txt') -replace '^https?://[^#]*/([^/#]+)(#.*)?$', ('file:///' + $p + '/$1$2') | Set-Content -Encoding ascii -LiteralPath '%LOCALX%'"
if not exist "%LOCALX%" goto offfail
call conda install -y --offline --file "%LOCALX%"
if errorlevel 1 goto offfail
del "%LOCALX%" >nul 2>&1
echo [4/5] Installing PyTorch (CPU) from the offline bundle...
python -m pip install --no-input --no-index --find-links "%OFF%\wheels" torch
if errorlevel 1 echo    (PyTorch could not be installed - everything works without it except training the network)

:pkgsdone
echo [5/5] GOES X-ray data from the offline bundle (if there is any)...
if exist "%~dp0VLF_SID_offline\GOES\*.nc" (
  if not exist "%LOCALAPPDATA%\VLF_SID_Neural_Studio\GOES" mkdir "%LOCALAPPDATA%\VLF_SID_Neural_Studio\GOES"
  xcopy /y /q "%~dp0VLF_SID_offline\GOES\*.nc" "%LOCALAPPDATA%\VLF_SID_Neural_Studio\GOES\" >nul
  echo       copied to %LOCALAPPDATA%\VLF_SID_Neural_Studio\GOES
)
> "%~dp0ra_runtime.txt" echo %RT%
call conda list --explicit --md5 > "%~dp0installed_packages_lock.txt" 2>nul
python -m pip freeze >> "%~dp0installed_packages_lock.txt" 2>nul
echo.
echo  Checking the installation...
python "%~dp0vlf_gui\vlf_sid_studio.py" --selftest
if errorlevel 1 goto testfail
echo.
echo  ===============================================================
echo   Installation finished. Start VLF SID Neural Studio with
echo   _2_RUN_VLF_SID_NEURAL_STUDIO.bat (you can make a desktop shortcut to it).
echo  ===============================================================
pause
exit /b 0

:hashfail
echo.
echo  The Miniforge3 installer is NOT the published file (its SHA-256 differs). It has not been run.
del "%MFRUN%" >nul 2>&1
if not defined OFFLINE del "%MF%" >nul 2>&1
pause
exit /b 1
:dlfail
echo.
echo  Could not download Miniforge. Check the internet connection and run this installer again.
pause
exit /b 1
:instfail
echo.
echo  Miniforge did not install into %RT%. Delete that folder if it exists and run this again.
pause
exit /b 1
:testfail
echo.
echo  The installation check found a problem (lines marked MISSING or FAILED above).
echo  Run this installer again; if the problem stays, see "Troubleshooting" in the manual.
pause
exit /b 1
:offfail
echo.
echo  The packages could not be installed from the offline bundle (see above). Make the bundle
echo  again, or remove the VLF_SID_offline folder to install from the internet.
pause
exit /b 1
:pkgfail
echo.
echo  The Python packages could not be installed. See the messages above.
pause
exit /b 1
