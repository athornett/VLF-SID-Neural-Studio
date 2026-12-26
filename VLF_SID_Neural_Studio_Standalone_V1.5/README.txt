=====  VLF SID NEURAL STUDIO  V1.5 BETA  (261226)  =====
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

  * Makes narrated films of itself (a tour), of the results of your recordings, or of both, in a length that you
    choose, with two synthesised voices: button "Make a film...".

FIRST, ON THE DATA TAB
  Enter your own latitude and longitude. The program starts with 53 N, 2 W, Lichfield's position in whole degrees.

THREE VERSIONS (the same program)
  VLF_SID_Neural_Studio_V1.5_GRC/               open VLF_SID_Neural_Studio_V1.5.grc in GNU Radio Companion (3.10+)
  VLF_SID_Neural_Studio_V1.5_small_blocks_GRC/  the same, its code split into small blocks (see the Block Guide)
  VLF_SID_Neural_Studio_Standalone_V1.5/        no GNU Radio needed: run _1_INSTALL_... once, then _2_RUN_...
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

FILMS (new in V1.5)
  They need the voices of Windows 10 or 11 (on Linux: espeak-ng). The films are made by LRO Film Maker V1.1 by
  Andrew Thornett, which is part of this program. It uses NumPy (BSD licence) and Pillow (MIT-CMU licence), the
  voices that belong to Windows, and FFmpeg (LGPL/GPL, ffmpeg.org) if that is installed on the computer. FFmpeg is
  not supplied with this program. The analysis has not changed since V1.4; the reports, tables and scripts in
  Analysis_Report and Source are those of V1.4.

EXPERIMENTAL machine-learning project and PERMANENT BETA - see DISCLAIMER.txt. Licence: LICENSE.txt and LICENSING.txt.
Feedback: Feedback... in the program, or contact@astronomy.me.uk
