VLF SID Neural Studio V1.1 (161226) - the analysis and build scripts

The analysis of the Lichfield Radio Observatory data (run in this order; paths to the raw data are in common.py):
  ingest.py          Radio SkyPipe (.spd) and SuperSID (.csv) files -> 1-minute series
  loop_digitise.py   Spectrum Lab chart screenshots of the 134 cm loop -> 1-minute series (by trace colour)
  goes.py            NOAA GOES XRS-B 1-minute flux and flare lists (download + merge)
  quality.py         day quality screen
  clock_audit.py     receiver clocks against GOES flares -> clock corrections
  response.py        flare-by-flare response model (also --null for the null test at shifted times)
  calibrate.py       detection thresholds per channel from the null test (false-alarm rate <= 3%)
  run_figs.py, figures.py, fig3d.py   figures and statistics (results.json, results_3d.json)
  nn_data.py, train_vlfsid.py, vlfsid_model.py   the SID network: windows, training (PyTorch), model files
  fastcore.py + cpp/vlfsid_core.cpp   the C++ core (QDC, response fit, network inference) and its ctypes bridge.
     Build: python -m ziglang c++ -O3 -std=c++17 -shared -target x86_64-windows-gnu vlfsid_core.cpp -o vlfsid_core.dll
     (Linux: g++ -O3 -std=c++17 -shared -fPIC vlfsid_core.cpp -o libvlfsid_core.so)
The program: app_layer.py (program layer), vs_gui.py (window), build_vlf.py (GRC files), package_vlf.py (release).
