#!/bin/sh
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
"$RT/bin/conda" install -y -q -c conda-forge "python>=3.10,<3.14" numpy scipy pyqt pyyaml matplotlib h5py pillow plotly
echo "[4/4] Installing PyTorch (CPU) for training the SID network ..."
if [ "$MFOS" = MacOSX ]; then "$RT/bin/python" -m pip install -q --no-input torch || echo "  (PyTorch not installed - only training needs it)"
else "$RT/bin/python" -m pip install -q --no-input torch --index-url https://download.pytorch.org/whl/cpu || echo "  (PyTorch not installed - only training needs it)"; fi
echo "$RT" > "$HERE/ra_runtime.txt"
"$RT/bin/python" "$HERE/vlf_gui/vlf_sid_studio.py" --selftest && echo "Installation finished. Start with: sh _2_RUN_VLF_SID_NEURAL_STUDIO.sh"
