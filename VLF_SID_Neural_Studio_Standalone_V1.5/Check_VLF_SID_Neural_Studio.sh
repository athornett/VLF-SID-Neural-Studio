#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Start VLF SID Neural Studio Standalone. Checks the packages, the window, the C++ core and the network.
HERE="$(cd "$(dirname "$0")" && pwd)"
RT="$(cat "$HERE/ra_runtime.txt" 2>/dev/null || echo "$HOME/.local/share/EzRA_GUI/miniforge3")"
[ -x "$RT/bin/python" ] || { echo "Not installed yet: run sh _1_INSTALL_VLF_SID_NEURAL_STUDIO.sh first."; exit 1; }
PYTHONUTF8=1 PYTHONNOUSERSITE=1 exec "$RT/bin/python" "$HERE/vlf_gui/vlf_sid_studio.py" --selftest "$@"
