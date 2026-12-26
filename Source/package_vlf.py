"""Package VLF SID Neural Studio V1.4 (251226): the release folder with the GRC, small-blocks and Standalone
versions (with the offline-bundle maker), the manuals, the analysis report and the source, the licence files, a
SHA-256 manifest and the ZIP.

Usage: python package_vlf.py <release parent folder> [--test-report file]
Run build_vlf.py and make_manuals.js first."""
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, 'package')
GS = os.path.join(PKG, 'from_galaxy_studio_V1.6')      # LICENSE.txt and the offline-bundle tool
VER, DATE, LONG = 'V1.4', '251226', '25 Dec 2026'
FN = 'VLF_SID_Neural_Studio'
REL = FN + '_%s_Complete_%s' % (VER, DATE)
GRC = FN + '_%s.grc' % VER
GRC_SB = FN + '_%s_small_blocks.grc' % VER
MAN = dict(grc='%s_%s_Manual_%s.docx' % (FN, VER, DATE), small='%s_%s_small_blocks_Manual_%s.docx' % (FN, VER, DATE),
           sa='%s_Standalone_%s_Manual_%s.docx' % (FN, VER, DATE),
           bg='%s_%s_small_blocks_Block_Guide_%s.docx' % (FN, VER, DATE))
CRLF = lambda s: s.replace('\r\n', '\n').replace('\n', '\r\n')
CONDA_PKGS = 'numpy scipy pyqt pyyaml matplotlib h5py pillow plotly'
MF_URL = 'https://github.com/conda-forge/miniforge/releases/download/25.11.0-0/Miniforge3-Windows-x86_64.exe'
MF_SHA = '92df4871de8838c5651aa799aff9cdf2c770e1d0695e4654a5419640802b6b4c'

DISCLAIMER = '''VLF SID Neural Studio @V@ BETA (@D@) - DISCLAIMER

EXPERIMENTAL. VLF SID Neural Studio is an experimental machine-learning project. Its physics model and neural network
learn from a limited set of recordings at one observatory, and what they report are approximations that can be
imprecise or wrong. They are not an authoritative account of how the ionosphere responds to solar flares, and they are
not new measurements. Where they agree with established ionospheric physics, that is a check on the method; where they
disagree, the likeliest cause is the method or the data, not a discovery. For anything important, rely on the GOES
record, established physics and the peer-reviewed literature.

PERMANENT BETA. This is amateur-produced software, given free in the hope that it is useful, with NO GUARANTEE of any
kind. No liability is accepted for any damage or loss from its use (to your data, computer or anything else), and its
security is not guaranteed. Use it at your own risk.

The results - SID detections, response parameters, clock corrections, the network's SID probabilities and its
estimates of flare class - are estimates. Check them against your own judgement and the GOES record before relying
on them.

Please report problems and ideas: Feedback... in the program, or email contact@astronomy.me.uk (astronomy.me.uk).
'''

LICENSING = '''VLF SID Neural Studio @V@ BETA (@D@) - LICENSING

Copyright (C) 2026 Andrew Thornett, Lichfield Radio Observatory (astronomy.me.uk), with the assistance of Claude AI
(Anthropic).

VLF SID Neural Studio is free software: you can redistribute it and/or modify it under the terms of the GNU Affero
General Public License version 3 as published by the Free Software Foundation (AGPL-3.0-only). The full text is in
LICENSE.txt.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
details, and DISCLAIMER.txt.

What is covered: the flowgraphs (.grc) and everything embedded in them (the calculations, the C++ core and its
source, the window, the training script, the network weights and the manuals), the Standalone launcher and engine,
the installer and offline-bundle scripts, the analysis scripts in Source/ and the manuals.

Parts from Andrew Thornett's other programs, under the same licence: the Standalone engine grlite and the offline
bundle tools (RadioScope Standalone / 1420MHz Galaxy Studio Standalone), the Manuals window and the Send feedback
form (1420MHz Drift Scan Studio / 1420MHz Galaxy Studio), the program pattern (1420MHz Neural Studio).

The Python packages the program uses (numpy, scipy, PyQt5, matplotlib, PyYAML, h5py, Pillow, plotly, PyTorch) are
not part of it and keep their own licences; the installer downloads them from conda-forge and the PyTorch package
index (or takes them from an offline bundle, with their licences: see SOURCES_AND_LICENCES.txt there).
GOES X-ray data: NOAA National Centers for Environmental Information (public domain, US Government work).

If you change the program and let other people use it over a network, the AGPL asks you to offer them its source.
'''

FEEDBACK_README = '''VLF SID Neural Studio - feedback address

feedback_address.txt holds the address the Send feedback form uses: contact@astronomy.me.uk
To send feedback somewhere else, set the environment variable VS_FEEDBACK_TO to another address before starting.
'''

README_TOP = '''=====  VLF SID NEURAL STUDIO  @V@ BETA  (@D@)  =====
Sudden ionospheric disturbances (SIDs) from VLF receivers, with the GOES X-ray satellites and a neural network.
Andrew Thornett, Lichfield Radio Observatory (astronomy.me.uk), with the assistance of Claude AI (Anthropic).
Free software, GNU AGPL-3.0.

WHAT IT DOES
  * Reads Radio SkyPipe .spd files (UKRAA VLF receiver), SuperSID .csv files (any number of transmitters),
    Spectrum Lab .txt logs and even Spectrum Lab chart screenshots (the coloured traces are digitised).
  * Downloads the NOAA GOES X-ray flux (1-minute XRS-B) and the official flare lists for your data's years, or
    reads them from a folder (for example from the offline bundle).
  * Turns Radio SkyPipe times into UTC with the time setting stored in each file and UK clock time, and checks every
    receiver's clock with three independent signs: the times its files were saved, DHO38's daily break (07:00-08:00
    UT) and the GOES flares. It corrects a clock that is wrong, and says NOT CHECKED where it cannot tell.
  * Leaves out bad data by the same rules for every receiver: times when the receiver was dead, the recorder at full
    scale or the transmitter off. Dawn and dusk dips and switching transmitters do not count as SIDs. (A transmitter
    that is silent for days cannot be told from a weak signal: see chapter 4.2 of the manual.)
  * Fits a physics model of the ionosphere's response to every flare (C++ core): how big the SID is, how sluggish
    the D region is (time constant tau) and the delay - with detection thresholds calibrated by a null test.
  * Scans your recordings with a neural network that finds SIDs without GOES and estimates the flare class; you can
    teach it your own receiver (Network tab) and carry it in a .vlfsid file.
  * Day view with quiet-day curves, 3D views of the relationships, CSV catalogue and HTML report.

FIRST, ON THE DATA TAB
  Enter your own latitude and longitude. The program starts with 53 N, 2 W, Lichfield's position in whole degrees.

THREE VERSIONS (the same program)
  VLF_SID_Neural_Studio_@V@_GRC/               open VLF_SID_Neural_Studio_@V@.grc in GNU Radio Companion (3.10+)
  VLF_SID_Neural_Studio_@V@_small_blocks_GRC/  the same, its code split into small blocks (see the Block Guide)
  VLF_SID_Neural_Studio_Standalone_@V@/        no GNU Radio needed: run _1_INSTALL_... once, then _2_RUN_...
                                                Make_Offline_Bundle_Run-as-administrator.bat makes a ZIP with every
                                                file needed (Python, packages, PyTorch, GOES data) for a computer
                                                without internet.
  Manuals/                                      all the manuals (they also open inside the program: F1)
  Analysis_Report/                              the Lichfield Radio Observatory results (HTML report, figures,
                                                interactive 3D views, flare-by-flare table, SIDs per quarter with
                                                old and new figures side by side)
  Source/                                       the analysis scripts, the C++ core and the build scripts

  GNU Radio versions: also install h5py, Pillow and plotly (and PyTorch for training) into GNU Radio's Python -
  run Install_extra_packages_for_GNU_Radio.bat in the GRC folder (radioconda), or see the manual.

EXPERIMENTAL machine-learning project and PERMANENT BETA - see DISCLAIMER.txt. Licence: LICENSE.txt and LICENSING.txt.
Feedback: Feedback... in the program, or contact@astronomy.me.uk
'''

READ_ME_FIRST = '''VLF SID Neural Studio Standalone @V@ BETA (@D@) - no GNU Radio needed
1. Unzip to a short path you can write, e.g. D:\\VLF (not in Program Files; very deep folders can pass
   Windows' 260-character path limit and make the installer fail).
2. Right-click _1_INSTALL_VLF_SID_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat -> Run as administrator (once). It uses the
   same Python as the other Standalone programs (%LOCALAPPDATA%\\EzRA_GUI\\miniforge3) - if that is installed it is
   found and only the extra packages (h5py, Pillow, plotly, PyTorch CPU) are added. Needs an internet connection
   and about 3 GB of disk space - or an offline bundle (below).
3. Start: _2_RUN_VLF_SID_NEURAL_STUDIO.bat (or ..._SMALL_BLOCKS.bat for the small-blocks flowgraph).
   Check_VLF_SID_Neural_Studio.bat tests the installation, the C++ core and the network.

OFFLINE BUNDLE (to give the program to someone whose computer has no internet)
   On a Windows PC with internet run Make_Offline_Bundle_Run-as-administrator.bat. It downloads Miniforge3, every
   Python package, PyTorch (CPU) and the GOES X-ray files for the years you choose into VLF_SID_offline\\, with
   their licences, then makes ONE ZIP of this whole folder with the bundle inside. On the other computer unzip it
   and run the installer: it installs everything from the bundle, with no internet, and puts the GOES files
   where the program looks for them (GOES tab - Load GOES from folder).

Linux / macOS: sh _1_INSTALL_VLF_SID_NEURAL_STUDIO.sh, then sh _2_RUN_VLF_SID_NEURAL_STUDIO.sh (internet needed).
Manual: VLF_SID_Neural_Studio_Standalone_@V@_Manual_@D@.docx (also inside the program: F1).
PERMANENT BETA - see DISCLAIMER.txt.
'''

REQUIREMENTS = '''# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio Standalone - packages for installing into an existing Python 3.10-3.13.
# For PyTorch without a graphics card use:  pip install torch --index-url https://download.pytorch.org/whl/cpu
numpy>=1.24,<3
scipy>=1.10,<2
PyQt5>=5.15,<5.16
pyyaml>=6,<7
matplotlib>=3.7,<4
h5py>=3.8,<4
pillow>=9,<13
plotly>=5.18,<8
torch>=2.1,<3
'''

BAT_HEAD = r'''@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem Part of VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt.
rem Scripts from 1420MHz Galaxy Studio Standalone V1.6 / RadioScope (Andrew Thornett), adapted.
'''
FIND_RT = r'''set "RT="
if exist "%~dp0ra_runtime.txt" set /p RT=<"%~dp0ra_runtime.txt"
if not defined RT set "RT=%LOCALAPPDATA%\EzRA_GUI\miniforge3"
echo "%RT%"| find " " >nul && if not exist "%RT%\python.exe" set "RT=%SystemDrive%\EzRA_GUI_runtime\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RadioScope\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RadioScope\miniforge3"
if not exist "%RT%\python.exe" if exist "%LOCALAPPDATA%\RA_Suite\miniforge3\python.exe" set "RT=%LOCALAPPDATA%\RA_Suite\miniforge3"
'''

INSTALL_BAT = BAT_HEAD + r'''rem ======================================================================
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
''' + FIND_RT + r'''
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
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '@MFURL@' -OutFile '%MF%'"
if not exist "%MF%" curl.exe -L -o "%MF%" "@MFURL@"
if not exist "%MF%" goto dlfail
:mfready
rem run a copy from %TEMP%: the Miniforge installer fails when its own path is long (deep folders)
set "MFRUN=%TEMP%\VLF_SID_Miniforge3_setup.exe"
copy /y "%MF%" "%MFRUN%" >nul
if not exist "%MFRUN%" goto dlfail
set "GOT="
for /f "usebackq delims=" %%H in (`powershell -NoProfile -Command "(Get-FileHash -Algorithm SHA256 -LiteralPath '%MFRUN%').Hash.ToLower()"`) do set "GOT=%%H"
if /i not "%GOT%"=="@MFSHA@" goto hashfail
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
call conda install -y -c conda-forge "python>=3.10,<3.14" @PKGS@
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
'''

BUNDLE_BAT = BAT_HEAD + r'''rem ======================================================================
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
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '@MFURL@' -OutFile '%MF%'"
if not exist "%MF%" curl.exe -L -o "%MF%" "@MFURL@"
if not exist "%MF%" goto fail_dl
rem run a copy from %TEMP%: the Miniforge installer fails when its own path is long (deep folders)
set "MFRUN=%TEMP%\VLF_SID_Miniforge3_setup.exe"
copy /y "%MF%" "%MFRUN%" >nul
set "GOT="
for /f "usebackq delims=" %%H in (`powershell -NoProfile -Command "(Get-FileHash -Algorithm SHA256 -LiteralPath '%MFRUN%').Hash.ToLower()"`) do set "GOT=%%H"
if /i not "%GOT%"=="@MFSHA@" (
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
call conda install -y -c conda-forge "python>=3.10,<3.14" @PKGS@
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
'''

RUN_BAT = BAT_HEAD + r'''rem Start VLF SID Neural Studio Standalone (no GNU Radio needed). @WHAT@
setlocal
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
cd /d "%~dp0"
''' + FIND_RT + r'''if not exist "%RT%\python.exe" (
  echo VLF SID Neural Studio is not installed yet. Run _1_INSTALL_VLF_SID_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat first.
  pause
  exit /b 1
)
call "%RT%\Scripts\activate.bat" "%RT%"
@CMD@
'''

GRC_EXTRA_BAT = r'''@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem VLF SID Neural Studio - add the packages the GNU Radio version needs to radioconda / GNU Radio's Python.
rem Run it from the "radioconda Prompt" (or with radioconda's Python on the PATH).
setlocal
echo Installing h5py, Pillow and plotly from conda-forge into this Python...
call conda install -y -c conda-forge h5py pillow plotly
echo Installing PyTorch (CPU) for training the SID network (optional, about 200 MB)...
python -m pip install --no-input torch --index-url https://download.pytorch.org/whl/cpu
echo Done. Open VLF_SID_Neural_Studio_@V@.grc in GNU Radio Companion and press Run (F6).
pause
'''

INSTALL_SH = r'''#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - one-time installer for Linux and macOS: a private Miniforge3 (conda-forge) with the packages
# the program needs and PyTorch (CPU). Needs an internet connection and about 3 GB of disk space.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$HOME/.local/share/EzRA_GUI/miniforge3"
OS="$(uname -s)"; ARCH="$(uname -m)"
[ "$OS" = Darwin ] && MFOS=MacOSX || MFOS=Linux
if [ ! -x "$RT/bin/python" ]; then
  URL="https://github.com/conda-forge/miniforge/releases/download/25.11.0-0/Miniforge3-$MFOS-$ARCH.sh"
  MF="${TMPDIR:-/tmp}/Miniforge3-$MFOS-$ARCH.sh"
  echo "[1/4] Downloading Miniforge3 ..."
  if command -v curl >/dev/null 2>&1; then curl -fsSL -o "$MF" "$URL"; else wget -q -O "$MF" "$URL"; fi
  echo "[2/4] Installing Miniforge3 into $RT ..."
  bash "$MF" -b -p "$RT"; rm -f "$MF"
fi
echo "[3/4] Installing the Python packages (several minutes) ..."
"$RT/bin/conda" install -y -q -c conda-forge "python>=3.10,<3.14" @PKGS@
echo "[4/4] Installing PyTorch (CPU) for training the SID network ..."
if [ "$MFOS" = MacOSX ]; then "$RT/bin/python" -m pip install -q --no-input torch || echo "  (PyTorch not installed - only training needs it)"
else "$RT/bin/python" -m pip install -q --no-input torch --index-url https://download.pytorch.org/whl/cpu || echo "  (PyTorch not installed - only training needs it)"; fi
echo "$RT" > "$HERE/ra_runtime.txt"
"$RT/bin/python" "$HERE/vlf_gui/vlf_sid_studio.py" --selftest && echo "Installation finished. Start with: sh _2_RUN_VLF_SID_NEURAL_STUDIO.sh"
'''
RUN_SH = r'''#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Start VLF SID Neural Studio Standalone. @WHAT@
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$(cat "$HERE/ra_runtime.txt" 2>/dev/null || echo "$HOME/.local/share/EzRA_GUI/miniforge3")"
[ -x "$RT/bin/python" ] || { echo "Not installed yet: run sh _1_INSTALL_VLF_SID_NEURAL_STUDIO.sh first."; exit 1; }
PYTHONUTF8=1 PYTHONNOUSERSITE=1 exec "$RT/bin/python" "$HERE/vlf_gui/vlf_sid_studio.py" @ARGS@ "$@"
'''

BUNDLE_GOES = '''# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - download the GOES X-ray files for an offline bundle (used by Make_Offline_Bundle).
# Usage: python vlf_bundle_goes.py <folder> <years, e.g. 2012-2016,2023-2026>
import os
import sys
import importlib.util
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
GRC = os.path.join(os.path.dirname(HERE), '@GRC@')


def years(spec):
    out = set()
    for part in spec.replace(' ', '').split(','):
        if '-' in part:
            a, b = part.split('-')
            out |= set(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def main():
    folder, spec = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '2010-2026'
    d = yaml.safe_load(open(GRC, encoding='utf-8'))
    code = [b for b in d['blocks'] if b['name'] == 'vs_core'][0]['parameters']['source_code']
    core = importlib.util.module_from_spec(importlib.util.spec_from_loader('vs_core_bundle', loader=None))
    exec(compile(code, 'vs_core', 'exec'), core.__dict__)
    ys = years(spec)
    urls = core.goes_urls(ys) + core.flsum_urls()
    print('  %d GOES files for %s' % (len(urls), spec), flush=True)
    got = core.download(urls, folder, lambda i, n, s: print('   %d/%d %s' % (i + 1, n, s), flush=True) if s else None)
    print('  %d files in %s' % (len(got), folder))
    return 0 if got else 1


if __name__ == '__main__':
    sys.exit(main())
'''


def offline_bundle_py():
    s = open(GS + '/offline_bundle.py', encoding='utf-8').read()
    for a, b in (('1420MHz Galaxy Studio', 'VLF SID Neural Studio'), ('EzRA_GUI_offline', 'VLF_SID_offline'),
                 ('(pyrtlsdr, setuptools)', '(PyTorch CPU from https://download.pytorch.org/whl/cpu and its dependencies)'),
                 ('Part of the VLF SID Neural Studio (from RadioScope)', 'Part of VLF SID Neural Studio (tools from RadioScope / '
                  '1420MHz Galaxy Studio)')):
        s = s.replace(a, b)
    s = re.sub(r'The SDRplay API \(needed for SDRplay receivers\) is NOT included:.*?are not included either\.\n',
               'The GOES X-ray files (../GOES) are NOAA data (public domain).\n', s, flags=re.S)
    bad = [l for l in s.splitlines() if 'SDRplay' in l or ('Galaxy' in l and 'tools from' not in l)]
    assert not bad, bad
    return s


def tx(s):
    """the version and date in a text"""
    return s.replace('@V@', VER).replace('@D@', DATE)


DISCLAIMER, LICENSING, README_TOP, READ_ME_FIRST, GRC_EXTRA_BAT = map(tx, (DISCLAIMER, LICENSING, README_TOP, READ_ME_FIRST, GRC_EXTRA_BAT))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(p, s, crlf=False):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf-8', newline='') as fh:
        fh.write(CRLF(s) if crlf else s.replace('\r\n', '\n'))


def common_files(d):
    shutil.copy(GS + '/LICENSE.txt', os.path.join(d, 'LICENSE.txt'))
    write(os.path.join(d, 'LICENSING.txt'), LICENSING, True)
    write(os.path.join(d, 'DISCLAIMER.txt'), DISCLAIMER, True)


def sub(s):
    return s.replace('@MFURL@', MF_URL).replace('@MFSHA@', MF_SHA).replace('@PKGS@', CONDA_PKGS)


def standalone(d):
    grc = os.path.join(PKG, 'grc')
    mans = os.path.join(PKG, 'manuals')
    for g in (GRC, GRC_SB):
        shutil.copy(os.path.join(grc, g), d)
    for k in ('sa', 'bg'):
        p = os.path.join(mans, MAN[k])
        if os.path.exists(p):
            shutil.copy(p, d)
    common_files(d)
    write(os.path.join(d, 'README.txt'), README_TOP, True)
    write(os.path.join(d, 'READ_ME_FIRST.txt'), READ_ME_FIRST, True)
    write(os.path.join(d, 'requirements.txt'), REQUIREMENTS)
    write(os.path.join(d, '_1_INSTALL_VLF_SID_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat'), sub(INSTALL_BAT), True)
    write(os.path.join(d, 'Make_Offline_Bundle_Run-as-administrator.bat'), sub(BUNDLE_BAT), True)
    runs = (('_2_RUN_VLF_SID_NEURAL_STUDIO', 'Drag another .grc onto this file to run that instead.',
             'start "VLF SID Neural Studio" "%RT%\\pythonw.exe" "%~dp0vlf_gui\\vlf_sid_studio.py" %*\nexit /b 0', ''),
            ('_2_RUN_VLF_SID_NEURAL_STUDIO_SMALL_BLOCKS', 'The small-blocks flowgraph.',
             'start "VLF SID Neural Studio" "%RT%\\pythonw.exe" "%~dp0vlf_gui\\vlf_sid_studio.py" --small-blocks\nexit /b 0',
             '--small-blocks'),
            ('Check_VLF_SID_Neural_Studio', 'Checks the packages, the window, the C++ core and the network.',
             '"%RT%\\python.exe" "%~dp0vlf_gui\\vlf_sid_studio.py" --selftest\npause', '--selftest'),
            ('VLF_SID_Neural_Studio_with_console', 'With a console window that shows every message.',
             '"%RT%\\python.exe" "%~dp0vlf_gui\\vlf_sid_studio.py" %*\npause', None))
    for name, what, cmd, sh_args in runs:
        write(os.path.join(d, name + '.bat'), RUN_BAT.replace('@WHAT@', what).replace('@CMD@', cmd), True)
        if sh_args is not None:
            write(os.path.join(d, name + '.sh'), RUN_SH.replace('@WHAT@', what).replace('@ARGS@', sh_args))
    write(os.path.join(d, '_1_INSTALL_VLF_SID_NEURAL_STUDIO.sh'), sub(INSTALL_SH))
    eng = os.path.join(d, 'vlf_gui')
    shutil.copytree(os.path.join(PKG, 'standalone', 'vlf_gui'), eng, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    write(os.path.join(eng, 'offline_bundle.py'), offline_bundle_py())
    write(os.path.join(eng, 'vlf_bundle_goes.py'), BUNDLE_GOES.replace('@GRC@', GRC))
    hashes = {g: sha(os.path.join(d, g)) for g in (GRC, GRC_SB)}
    lp = os.path.join(eng, 'vlf_sid_studio.py')
    s = open(lp, encoding='utf-8').read()
    s = re.sub(r'^BUNDLED_GRC_SHA256 = \{.*?\}', 'BUNDLED_GRC_SHA256 = %r' % hashes, s, flags=re.M)
    assert GRC in s and GRC_SB in s and '%s BETA (%s)' % (VER, LONG) in s, 'version in vlf_sid_studio.py'
    write(lp, s)


def source(d):
    os.makedirs(d)
    for f in sorted(glob.glob(os.path.join(HERE, '*.py'))):
        shutil.copy(f, d)
    p = os.path.join(d, 'common.py')                   # the published copy names no folders of the observatory's PC
    s = open(p, encoding='utf-8').read()
    for k, v in (('RAW', 'r"D:/VLF_recordings"'), ('UKRAA_DIR', 'RAW + "/UKRAA"'), ('SSID_DIR', 'RAW + "/SuperSID"'), ('LOOP_DIR', 'RAW + "/loop"')):
        s, n = re.subn(r'^%s = .*$' % k, lambda m: '%s = %s' % (k, v), s, flags=re.M)
        assert n == 1, k
    write(p, s)
    os.makedirs(os.path.join(d, 'tables'))
    for f in ('timefig.py', 'cyclefig.py', 'compare_old_new.py'):
        shutil.copy(os.path.join(ROOT, 'tables', f), os.path.join(d, 'tables', f))
    os.makedirs(os.path.join(d, 'nn'))
    for f in ('decision_rule.txt', 'build_nn.py', 'train_nn.py', 'score_nn.py', 'seed_choice.json', 'score.json', 'score.log'):
        shutil.copy(os.path.join(ROOT, 'nn', f), os.path.join(d, 'nn', f))
    os.makedirs(os.path.join(d, 'cpp'))
    for f in ('vlfsid_core.cpp', 'vlfsid_core.dll'):
        shutil.copy(os.path.join(HERE, 'cpp', f), os.path.join(d, 'cpp', f))
    write(os.path.join(d, 'README_SOURCE.txt'), tx('''VLF SID Neural Studio @V@ (@D@) - the analysis and build scripts

The analysis of the Lichfield Radio Observatory data (run in this order; paths to the raw data are in common.py):
  ingest.py          Radio SkyPipe (.spd) and SuperSID (.csv) files -> 1-minute series
  loop_digitise.py   Spectrum Lab chart screenshots of the 134 cm loop -> 1-minute series (by trace colour)
  goes.py            NOAA GOES XRS-B 1-minute flux and flare lists (download + merge)
  quality.py         day quality screen
  clock.py           receiver clocks: Radio SkyPipe -> UTC (time setting + UK clock time), DHO38's break, file times
  flare_lags.py      how well the flares line up with a channel at every trial clock error
  ssid_clock.py      the SuperSID's clock from the times its files were saved
  clock_audit.py     all receiver clocks: corrections, and the check of the corrected times
  silent.py          finds the spells in which a French or British transmitter was silent, with the receiver's own noise
                     (SuperSID record only) -> spells.py and tables/LRO_silent_transmitters_V1.0_251226.csv
  screen.py          minutes that cannot show a flare: receiver dead, recorder at full scale, transmitter off, the known
                     spells of spells.py; sudden steps
  screen_all.py      the screen for every channel, and the days that count as recorded
  response.py        flare-by-flare response model, with the same minutes of the 14 neighbouring days
  fit_all.py         the fits of every channel at the flares and at the fake flare times
  calibrate.py       detection thresholds per channel from the fake flares (<= 3% on recordings not used for choosing)
  run_figs.py, figures.py, fig3d.py   figures and statistics (results.json, results_3d.json)
  statements.py      what the report and the manuals say in words, with its 95% range (statements.json)
  tables/timefig.py, cyclefig.py, compare_old_new.py   SIDs per quarter, the charts, old and new figures side by side
  nn_data.py, train_vlfsid.py, vlfsid_model.py   the SID network: windows, training (PyTorch), model files
  nn/                the network retrained for V1.3 against the old one: the rule written before the training
                     (decision_rule.txt; what it calls V1.4 is a release with the new network, which was never made),
                     the scripts, and the scores on this version's recordings. A tie, so the program keeps the old
                     network of 15 December 2026 (its file is now VLF SID LRO V1.2: the same weights, with the
                     receiver site rounded to whole degrees).
  fastcore.py + cpp/vlfsid_core.cpp   the C++ core (QDC, response fit, network inference) and its ctypes bridge.
     Build: python -m ziglang c++ -O3 -std=c++17 -shared -target x86_64-windows-gnu vlfsid_core.cpp -o vlfsid_core.dll
     (Linux: g++ -O3 -std=c++17 -shared -fPIC vlfsid_core.cpp -o libvlfsid_core.so)
The program: app_layer.py (program layer), vs_gui.py (window), build_vlf.py (GRC files), package_vlf.py (release),
test_program.py (presses the window's buttons on real recordings, invisibly).
'''), True)


TABLES = ('LRO_SID_rates_quarterly_V1.2_251226.csv', 'LRO_SID_rates_old_and_new_V1.2_251226.csv', 'LRO_SID_rates_through_solar_cycles_V1.2_251226.png',
          'LRO_SID_rates_by_flare_type_V1.2_251226.png', 'LRO_SID_rates_old_and_new_V1.2_251226.png', 'LRO_silent_transmitters_V1.0_251226.csv')


def report(d):
    out = os.path.join(ROOT, 'out')
    shutil.copytree(os.path.join(out, 'report'), d)
    os.replace(os.path.join(d, 'index.html'), os.path.join(d, tx('VLF_SID_Analysis_Report_@V@_@D@.html')))
    for f in ('results.json', 'results_3d.json', 'thresholds.json', 'calibration.json', 'screen_summary.json', 'statements.json', 'clock_model.json'):
        if os.path.exists(os.path.join(out, f)):       # file names only, no folders of this PC
            s = re.sub(r'"[A-Za-z]:(?:[^"]*(?:\\\\|/))([^"\\/]+)"', r'"\1"', open(os.path.join(out, f), encoding='utf-8').read())
            json.loads(s)
            write(os.path.join(d, f), s)
    # SIDs per quarter: the table, old and new side by side, and the charts
    for f in TABLES:
        shutil.copy(os.path.join(ROOT, 'tables', f), d)
    # flare-by-flare table as CSV
    import csv
    R = json.load(open(os.path.join(out, 'flare_responses.json')))
    from response import usable
    from spells import SECOND

    def listed(r, t):
        """where a second source often covered a signal: only the flares that gave a SID and the judged M and X flares (the report says so)"""
        a = SECOND.get(r['chan'])
        return not a or not a[0][:16] <= t <= a[0][17:] or (r['judged'] and (r['det'] or r['peak_flux'] >= 1e-5))
    for r in R:
        r['judged'] = usable(r)
    keys = ['chan', 'flare_id', 'sat', 'cls', 'peak_flux', 'dlogF', 'chi_mid', 'chi_max', 'contaminated', 'det', 'k', 'snr',
            'kerr', 'amp', 'amp_sig', 'tau', 'delay', 't_model_peak_lag', 'frac', 'nz', 'near_n', 'step', 'spoiled', 'judged']
    with open(os.path.join(d, tx('flare_responses_@V@_@D@.csv')), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['peak_utc'] + keys)
        for r in R:
            t = str(datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=r['peak']))[:16]
            if listed(r, t):
                w.writerow([t] + [r.get(k) for k in keys])


def main(parent, test_report=None):
    out = os.path.join(parent, REL)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    grc = os.path.join(PKG, 'grc')
    mans = os.path.join(PKG, 'manuals')
    common_files(out)
    write(os.path.join(out, 'README.txt'), README_TOP, True)
    write(os.path.join(out, 'feedback_address.txt'), 'contact@astronomy.me.uk\n', True)
    write(os.path.join(out, 'Feedback_address_READ_ME.txt'), FEEDBACK_README, True)
    os.makedirs(os.path.join(out, 'Manuals'))
    for m in MAN.values():
        if os.path.exists(os.path.join(mans, m)):
            shutil.copy(os.path.join(mans, m), os.path.join(out, 'Manuals', m))
    d = os.path.join(out, FN + '_%s_GRC' % VER)
    os.makedirs(d)
    shutil.copy(os.path.join(grc, GRC), d)
    if os.path.exists(os.path.join(mans, MAN['grc'])):
        shutil.copy(os.path.join(mans, MAN['grc']), d)
    write(os.path.join(d, 'Install_extra_packages_for_GNU_Radio.bat'), GRC_EXTRA_BAT, True)
    common_files(d)
    d = os.path.join(out, FN + '_%s_small_blocks_GRC' % VER)
    os.makedirs(d)
    shutil.copy(os.path.join(grc, GRC_SB), d)
    for k in ('small', 'bg'):
        if os.path.exists(os.path.join(mans, MAN[k])):
            shutil.copy(os.path.join(mans, MAN[k]), d)
    write(os.path.join(d, 'Install_extra_packages_for_GNU_Radio.bat'), GRC_EXTRA_BAT, True)
    common_files(d)
    d = os.path.join(out, FN + '_Standalone_%s' % VER)
    os.makedirs(d)
    standalone(d)
    report(os.path.join(out, 'Analysis_Report'))
    source(os.path.join(out, 'Source'))
    if test_report and os.path.exists(test_report):
        shutil.copy(test_report, os.path.join(out, 'RELEASE_TEST_REPORT.txt'))
    man = {}
    for root, _, files in os.walk(out):
        for f in sorted(files):
            p = os.path.join(root, f)
            man[os.path.relpath(p, out).replace('\\', '/')] = sha(p)
    with open(os.path.join(out, 'RELEASE_MANIFEST_SHA256.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(release=REL, made=datetime.datetime.now().isoformat(timespec='seconds'), files=man), fh, indent=1)
    zp = out + '.zip'
    if os.path.exists(zp):
        os.remove(zp)
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for root, _, files in os.walk(out):
            for f in sorted(files):
                p = os.path.join(root, f)
                z.write(p, os.path.join(REL, os.path.relpath(p, out)))
    print('release:', out)
    print('zip:', zp, '%.1f MB' % (os.path.getsize(zp) / 1e6), len(man) + 1, 'files')
    return out, zp


if __name__ == '__main__':
    rep = sys.argv[sys.argv.index('--test-report') + 1] if '--test-report' in sys.argv else None
    main(sys.argv[1], rep)
