VLF SID Neural Studio V1.5 (261226) - the analysis and build scripts
The scripts are those of V1.4, unchanged. V1.5 adds only the film maker: its source is in the flowgraphs
themselves, in the blocks lro_film, film_pack and snippet_film.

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
