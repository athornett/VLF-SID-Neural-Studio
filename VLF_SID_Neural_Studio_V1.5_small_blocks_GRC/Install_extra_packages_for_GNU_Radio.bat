@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem VLF SID Neural Studio - add the packages the GNU Radio version needs to radioconda / GNU Radio's Python.
rem Run it from the "radioconda Prompt" (or with radioconda's Python on the PATH).
setlocal
echo Installing h5py, Pillow and plotly from conda-forge into this Python...
call conda install -y -c conda-forge h5py pillow plotly
echo Installing PyTorch (CPU) for training the SID network (optional, about 200 MB)...
python -m pip install --no-input torch --index-url https://download.pytorch.org/whl/cpu
echo Done. Open VLF_SID_Neural_Studio_V1.5_small_blocks.grc in GNU Radio Companion and press Run (F6).
pause
