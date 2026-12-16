# VLF SID Neural Studio

> [!WARNING]
> **Experimental machine-learning project.** The physics model and the neural network in VLF SID Neural Studio learn from a limited set of recordings at one observatory. Their results are approximations that can be imprecise or wrong. They are **not an authoritative account of how the ionosphere responds to solar flares**, and they are not new measurements. Where they agree with established ionospheric physics, that is a check on the method. Where they disagree, the likeliest cause is a limitation of the method or the data. For anything important, rely on the GOES record, established physics and the peer-reviewed literature. See [DISCLAIMER.txt](DISCLAIMER.txt).

Sudden ionospheric disturbances (SIDs) recorded on VLF receivers, modelled against the **GOES** X-ray satellites with a physics model (C++ core) and a neural network. Built for the receivers at **Lichfield Radio Observatory** (central UK): a UKRAA VLF receiver on 23.4 kHz (DHO38), a multi-channel SuperSID, and a 134 cm loop antenna.

Andrew Thornett ([astronomy.me.uk](https://astronomy.me.uk)), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0. **Permanent beta**: see [DISCLAIMER.txt](DISCLAIMER.txt). Feedback: contact@astronomy.me.uk

## Demo video

**[Watch the 5-minute demonstration (V1.2)](../../releases/latest)**: download `VLF_SID_Neural_Studio_Demo_V1.2_151226.mp4` from the latest release. Each scene is badged **REAL DATA** (LRO recordings, GOES) or **ILLUSTRATION** (simulated explainer).

## What it does

- Reads Radio SkyPipe `.spd` files (UKRAA receiver), SuperSID `.csv` files (any number of transmitters), Spectrum Lab `.txt` logs and even Spectrum Lab chart screenshots (the coloured traces are digitised).
- Downloads the NOAA GOES 1-minute X-ray flux and the official flare lists, or reads them from a folder (for example the offline bundle).
- Checks each receiver's clock against the GOES flares and corrects it.
- Fits a physics model to every flare, in C++ (`Source/cpp/vlfsid_core.cpp`, with a numpy twin): v = a + b(t−t0) + k·y(t), where y is a first-order relaxation (time constant tau, delay) of log10 of the X-ray flux rise. Detection thresholds are calibrated by a null test with flare times shifted by ±2 days.
- Scans recordings with a 1-D convolutional neural network that finds SIDs without GOES and estimates the flare class. You can train it on your own receiver and carry it in a `.vlfsid` file.
- Day view with quiet-day curves, 3D views of the relationships (paths on a globe, response surfaces, epoch landscapes), CSV catalogue and HTML report.

## Three versions

| Folder | How to run |
|---|---|
| `VLF_SID_Neural_Studio_V1.1_GRC/` | Open the `.grc` in GNU Radio Companion 3.10+ (run `Install_extra_packages_for_GNU_Radio.bat` once) |
| `VLF_SID_Neural_Studio_V1.1_small_blocks_GRC/` | The same, split into small blocks (see the Block Guide) |
| `VLF_SID_Neural_Studio_Standalone_V1.1/` | No GNU Radio: run `_1_INSTALL_...bat` once, then `_2_RUN_...bat`. `Make_Offline_Bundle_Run-as-administrator.bat` makes a ZIP with everything (Python, packages, PyTorch, GOES data) for a PC with no internet |

Manuals: [`Manuals/`](Manuals) (also inside the program: F1). Source and build scripts: [`Source/`](Source).

## Results from Lichfield Radio Observatory

- [`Analysis_Report/`](Analysis_Report): HTML report, figures, interactive 3D views and the flare-by-flare table.
- [`LRO_SID_rates/`](LRO_SID_rates): SID rates through solar cycles 24 and 25 per receiver (quarterly table and graphs) and by flare class.
- [`your_vlf_model/`](your_vlf_model): the trained model `VLF_SID_LRO_V1.0_151226.vlfsid`. Load it in the Network tab.

Highlights (experimental results from this one observatory; see the notice above):
- The SID amplitude grows as roughly the two-thirds power of the X-ray flux (fitted powers 0.61–0.69 on four receiver paths).
- Share of flares that produced a detected SID: B class 3–10% (the false-alarm floor), C 5–28%, M 22–76%, X 28–100%. SuperSID caught all 15 X flares of cycle 24.
- SuperSID SID rate: about 1.5 a day near the 2014 maximum, 0.2–0.3 a day in 2016, about 1.1 a day in 2024–25.
- Longer M-class flares are more often seen (UKRAA: 13% → 24% → 29% from short to long).

## Versions

- **V1.1 (16 Dec 2026):** marked as an experimental machine-learning project (this page, DISCLAIMER.txt, the About tab, manuals). Calculations unchanged.
- **V1.0 (15 Dec 2026):** first version.

## Downloads

The [latest release](../../releases/latest) has the complete package as a ZIP, the trained model, the SID-rate graphs and the demo video. See [RELEASE_TEST_REPORT.txt](RELEASE_TEST_REPORT.txt) for what was tested.
