VLF SID Neural Studio Standalone V1.1 BETA (161226) - no GNU Radio needed
1. Unzip to a short path you can write, e.g. D:\VLF (not in Program Files; very deep folders can pass
   Windows' 260-character path limit and make the installer fail).
2. Right-click _1_INSTALL_VLF_SID_NEURAL_STUDIO_RUN_AS_ADMINISTRATOR.bat -> Run as administrator (once). It uses the
   same Python as the other Standalone programs (%LOCALAPPDATA%\EzRA_GUI\miniforge3) - if that is installed it is
   found and only the extra packages (h5py, Pillow, plotly, PyTorch CPU) are added. Needs an internet connection
   and about 3 GB of disk space - or an offline bundle (below).
3. Start: _2_RUN_VLF_SID_NEURAL_STUDIO.bat (or ..._SMALL_BLOCKS.bat for the small-blocks flowgraph).
   Check_VLF_SID_Neural_Studio.bat tests the installation, the C++ core and the network.

OFFLINE BUNDLE (to give the program to someone whose computer has no internet)
   On a Windows PC with internet run Make_Offline_Bundle_Run-as-administrator.bat. It downloads Miniforge3, every
   Python package, PyTorch (CPU) and the GOES X-ray files for the years you choose into VLF_SID_offline\, with
   their licences, then makes ONE ZIP of this whole folder with the bundle inside. On the other computer unzip it
   and run the installer: it installs everything from the bundle, with no internet, and puts the GOES files
   where the program looks for them (GOES tab - Load GOES from folder).

Linux / macOS: sh _1_INSTALL_VLF_SID_NEURAL_STUDIO.sh, then sh _2_RUN_VLF_SID_NEURAL_STUDIO.sh (internet needed).
Manual: VLF_SID_Neural_Studio_Standalone_V1.1_Manual_161226.docx (also inside the program: F1).
PERMANENT BETA - see DISCLAIMER.txt.
