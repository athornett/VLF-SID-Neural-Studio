@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem Part of VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
rem Scripts from 1420MHz Galaxy Studio Standalone V1.6 / RadioScope (Andrew Thornett), adapted.
rem ======================================================================
rem  VLF SID Neural Studio - make the Windows offline bundle
rem  Run ONCE on a Windows PC WITH internet. It downloads everything the installer would download (Miniforge3,
rem  the conda-forge packages, PyTorch CPU) plus the GOES X-ray files for the years you choose, into
rem  VLF_SID_offline next to this file, with the licences and the source-code notice, then makes ONE ZIP of this
rem  whole Standalone folder with the bundle inside. On the other computer unzip it and run the installer.
rem  It does not change an existing installation.
rem ======================================================================
setlocal EnableExtensions
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
title VLF SID Neural Studio offline bundle maker
cd /d "%~dp0"
set "B=%~dp0VLF_SID_offline\windows"
set "G=%~dp0VLF_SID_offline\GOES"
set "TM=%TEMP%\VLF_SID_bundle_mf"
echo "%TM%"| find " " >nul && set "TM=%SystemDrive%\VLF_SID_bundle_tmp"

echo.
echo  VLF SID Neural Studio offline bundle maker (Windows)
echo  ----------------------------------------------------
echo  This downloads Miniforge3, the Python packages, PyTorch (CPU) and GOES X-ray data, so that the
echo  program can be installed on a computer WITHOUT internet. It takes 10-30 minutes and makes a
echo  bundle of about 1-2 GB (each year of GOES data is about 15-40 MB).
echo.
set "YEARS=2010-2026"
set /p YEARS=Years of GOES data to include (for example 2012-2016,2023-2026) [Enter = 2010-2026]:
echo.
if exist "%B%" rmdir /s /q "%B%"
if exist "%TM%" rmdir /s /q "%TM%"
mkdir "%B%\pkgs" "%B%\wheels" "%G%" >nul 2>&1

echo [1/7] Downloading Miniforge3 (about 90 MB)...
set "MF=%B%\Miniforge3-Windows-x86_64.exe"
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/conda-forge/miniforge/releases/download/25.11.0-0/Miniforge3-Windows-x86_64.exe' -OutFile '%MF%'"
if not exist "%MF%" curl.exe -L -o "%MF%" "https://github.com/conda-forge/miniforge/releases/download/25.11.0-0/Miniforge3-Windows-x86_64.exe"
if not exist "%MF%" goto fail_dl
rem run a copy from %TEMP%: the Miniforge installer fails when its own path is long (deep folders)
set "MFRUN=%TEMP%\VLF_SID_Miniforge3_setup.exe"
copy /y "%MF%" "%MFRUN%" >nul
set "GOT="
for /f "usebackq delims=" %%H in (`powershell -NoProfile -Command "(Get-FileHash -Algorithm SHA256 -LiteralPath '%MFRUN%').Hash.ToLower()"`) do set "GOT=%%H"
if /i not "%GOT%"=="92df4871de8838c5651aa799aff9cdf2c770e1d0695e4654a5419640802b6b4c" (
  echo  The downloaded Miniforge3 is NOT the published 25.11.0-0 file - stopping.
  del "%MF%" "%MFRUN%" >nul 2>&1
  pause
  exit /b 1
)
echo [2/7] Installing a temporary Miniforge3 into %TM% ...
start /wait "" "%MFRUN%" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=%TM%
del "%MFRUN%" >nul 2>&1
if not exist "%TM%\python.exe" goto fail_mf
call "%TM%\Scripts\activate.bat" "%TM%"
if errorlevel 1 goto fail_mf
echo [3/7] Installing the Python packages there, exactly as the installer does (several minutes)...
call conda install -y -c conda-forge "python>=3.10,<3.14" numpy scipy pyqt pyyaml matplotlib h5py pillow plotly
if errorlevel 1 goto fail_pkg
echo [4/7] Recording the exact package list and downloading every package into the bundle...
call conda list --explicit --md5 > "%B%\packages_explicit.txt"
set "CONDA_PKGS_DIRS=%B%\pkgs"
call conda create -y -p "%TM%\envs\vs_download" --download-only --file "%B%\packages_explicit.txt"
set "CONDA_PKGS_DIRS="
echo [5/7] Downloading PyTorch (CPU) and the wheels it needs (about 250 MB)...
python -m pip download --no-input -d "%B%\wheels" torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
if errorlevel 1 goto fail_pip
echo [6/7] Downloading the GOES X-ray files for %YEARS% ...
python "%~dp0vlf_gui\vlf_bundle_goes.py" "%G%" "%YEARS%"
echo [7/7] Licences, the source-code notice, and the self-contained ZIP...
python "%~dp0vlf_gui\offline_bundle.py" finish "%B%" "%TM%" "%B%\pkgs" "%TM%\pkgs"
set "RC=%errorlevel%"
copy /y "%~dp0LICENSE.txt" "%B%\VLF_SID_Neural_Studio_LICENSE.txt" >nul
copy /y "%~dp0LICENSING.txt" "%B%\VLF_SID_Neural_Studio_LICENSING.txt" >nul
if "%RC%"=="0" "%TM%\python.exe" "%~dp0vlf_gui\offline_bundle.py" zip "%~dp0." Windows
call conda deactivate >nul 2>&1
rmdir /s /q "%TM%" >nul 2>&1
if not "%RC%"=="0" goto fail_finish
echo.
echo  ===============================================================
echo   Offline bundle finished: %~dp0VLF_SID_offline
echo   Copy the self-contained ZIP (named above) to the other computer, unzip it and run
echo   _1_INSTALL_VLF_SID_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat - it needs no internet.
echo   Give SOURCES_AND_LICENCES.txt with the bundle.
echo  ===============================================================
pause
exit /b 0
:fail_dl
echo  Could not download Miniforge3. Check the internet connection and try again.
goto failend
:fail_mf
echo  The temporary Miniforge3 did not install into %TM%. Run this file again.
goto failend
:fail_pkg
echo  The Python packages could not be downloaded. See the messages above.
goto failend
:fail_pip
echo  PyTorch could not be downloaded. See the messages above.
goto failend
:fail_finish
echo  The bundle is not complete (see the WARNING above). Run this again.
goto failend
:failend
call conda deactivate >nul 2>&1
if exist "%TM%" rmdir /s /q "%TM%" >nul 2>&1
pause
exit /b 1
