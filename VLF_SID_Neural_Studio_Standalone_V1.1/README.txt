=====  VLF SID NEURAL STUDIO  V1.1 BETA  (161226)  =====
Sudden ionospheric disturbances (SIDs) from VLF receivers, with the GOES X-ray satellites and a neural network.
Andrew Thornett, Lichfield Radio Observatory (astronomy.me.uk), with the assistance of Claude AI (Anthropic).
Free software, GNU AGPL-3.0.

WHAT IT DOES
  * Reads Radio SkyPipe .spd files (UKRAA VLF receiver), SuperSID .csv files (any number of transmitters),
    Spectrum Lab .txt logs and even Spectrum Lab chart screenshots (the coloured traces are digitised).
  * Downloads the NOAA GOES X-ray flux (1-minute XRS-B) and the official flare lists for your data's years, or
    reads them from a folder (for example from the offline bundle).
  * Checks your receivers' clocks against the GOES flares (flares are GPS-timed markers) and corrects them.
  * Fits a physics model of the ionosphere's response to every flare (C++ core): how big the SID is, how sluggish
    the D region is (time constant tau) and the delay - with detection thresholds calibrated by a null test.
  * Scans your recordings with a neural network that finds SIDs without GOES and estimates the flare class; you can
    teach it your own receiver (Network tab) and carry it in a .vlfsid file.
  * Day view with quiet-day curves, 3D views of the relationships, CSV catalogue and HTML report.

THREE VERSIONS (the same program)
  VLF_SID_Neural_Studio_V1.1_GRC/               open VLF_SID_Neural_Studio_V1.1.grc in GNU Radio Companion (3.10+)
  VLF_SID_Neural_Studio_V1.1_small_blocks_GRC/  the same, its code split into small blocks (see the Block Guide)
  VLF_SID_Neural_Studio_Standalone_V1.1/        no GNU Radio needed: run _1_INSTALL_... once, then _2_RUN_...
                                                Make_Offline_Bundle_Run-as-administrator.bat makes a ZIP with every
                                                file needed (Python, packages, PyTorch, GOES data) for a computer
                                                without internet.
  Manuals/                                      all the manuals (they also open inside the program: F1)
  Analysis_Report/                              the Lichfield Radio Observatory results (HTML report, figures,
                                                interactive 3D views, flare-by-flare tables)
  Source/                                       the analysis scripts, the C++ core and the build scripts

  GNU Radio versions: also install h5py, Pillow and plotly (and PyTorch for training) into GNU Radio's Python -
  run Install_extra_packages_for_GNU_Radio.bat in the GRC folder (radioconda), or see the manual.

EXPERIMENTAL machine-learning project and PERMANENT BETA - see DISCLAIMER.txt. Licence: LICENSE.txt and LICENSING.txt.
Feedback: Feedback... in the program, or contact@astronomy.me.uk
