# VLF SID Neural Studio

> [!WARNING]
> **Experimental machine-learning project.** The physics model and the neural network in VLF SID Neural Studio learn from a limited set of recordings at one observatory. Their results are approximations that can be imprecise or wrong. They are **not an authoritative account of how the ionosphere responds to solar flares**, and they are not new measurements. Where they agree with established ionospheric physics, that is a check on the method. Where they disagree, the likeliest cause is a limitation of the method or the data. For anything important, rely on the GOES record, established physics and the peer-reviewed literature. See [DISCLAIMER.txt](DISCLAIMER.txt).

> [!IMPORTANT]
> **Have you used V1.0 or V1.1? Please change to V1.5 and run your recordings again.** Those versions could leave Radio SkyPipe recordings an hour out, and could be more than an hour wrong about a SuperSID's clock. Even a few minutes' error hides SIDs. The SID rates shown here before 24 December 2026 were affected and have been replaced.
>
> **V1.3** (24 December 2026) had the clocks right, but five statements in its report and manuals were wrong or too exact, and its SuperSID figures counted hours in which a transmitter was silent. Both are corrected here: see "What V1.3 had wrong" (chapter 5.7) in the manual.

Sudden ionospheric disturbances (SIDs) recorded on VLF receivers, modelled against the **GOES** X-ray satellites with a physics model (C++ core) and a neural network. Built for the receivers at **Lichfield Radio Observatory** (central UK): a UKRAA VLF receiver on 23.4 kHz (DHO38), a multi-channel SuperSID, and a 134 cm loop antenna.

Current version: **V1.5 BETA, 26 December 2026 (261226)**. New: the program can make films. The analysis is that of V1.4.

Andrew Thornett ([astronomy.me.uk](https://astronomy.me.uk)), with the assistance of Claude AI (Anthropic). Free software, GNU AGPL-3.0. **Permanent beta**: amateur-produced, no guarantees, no liability for damage, no guaranteed security, use at your own risk. See [DISCLAIMER.txt](DISCLAIMER.txt). Please report problems to contact@astronomy.me.uk

## What it does

- Reads Radio SkyPipe `.spd` files (UKRAA receiver), SuperSID `.csv` files (any number of transmitters), Spectrum Lab `.txt` logs and even Spectrum Lab chart screenshots (the coloured traces are digitised).
- Downloads the NOAA GOES 1-minute X-ray flux and the official flare lists, or reads them from a folder (for example the offline bundle).
- Checks each receiver's clock with three independent signs: the times its files were saved, DHO38's daily break (07:00-08:00 UT) and the GOES flares. It corrects a clock that is wrong, and says NOT CHECKED where it cannot tell.
- Leaves out bad data by the same rules for every receiver: times when the receiver was dead, the recorder at full scale or the transmitter off. Dips at dawn and dusk and switching transmitters do not count as SIDs. A transmitter that is silent for days cannot be told from a weak signal: the manual (chapter 4.2) says what to look for.
- Fits a physics model to every flare, in C++ (`Source/cpp/vlfsid_core.cpp`, with a numpy twin): v = a + b(t−t0) + k·y(t), where y is a first-order relaxation (time constant tau, delay) of log10 of the X-ray flux rise. The thresholds let through about 3% of fake flares on each channel, tested on recordings that were not used to choose them.
- Scans recordings with a 1-D convolutional neural network that finds SIDs without GOES and estimates the flare class. You can train it on your own receiver and carry it in a `.vlfsid` file.
- Day view with quiet-day curves, 3D views of the relationships (paths on a globe, response surfaces, epoch landscapes), CSV catalogue and HTML report.
- **Makes narrated films** (.mp4, with subtitles) of itself, of the results of the recordings you have loaded, or of both: press "Make a film...", choose a length of about 2, 5, 10 or 15 minutes, and two synthesised voices, a woman and a man, do the rest. Everything is made on your computer; nothing is sent anywhere. The voices are those of Windows 10 or 11.

## Before you add your recordings

Two settings on the Data tab start with Lichfield's values:

- **Receiver site:** enter your own latitude and longitude. The program starts with 53 N, 2 W, which is only a rough position for central England.
- **Radio SkyPipe files (.spd):** the normal choice is for a PC that follows UK clock time (GMT/BST). If yours keeps UTC or follows another country's time, choose "leave the times in the files as they are" *before* you add the files, then use the clock check on the GOES tab.

## Three versions

| Folder | How to run |
|---|---|
| `VLF_SID_Neural_Studio_V1.5_GRC/` | Open the `.grc` in GNU Radio Companion 3.10+ (run `Install_extra_packages_for_GNU_Radio.bat` once) |
| `VLF_SID_Neural_Studio_V1.5_small_blocks_GRC/` | The same, split into small blocks (see the Block Guide) |
| `VLF_SID_Neural_Studio_Standalone_V1.5/` | No GNU Radio: run `_1_INSTALL_...bat` once, then `_2_RUN_...bat`. `Make_Offline_Bundle_Run-as-administrator.bat` makes a ZIP with everything (Python, packages, PyTorch, GOES data) for a PC with no internet |

Manuals: [`Manuals/`](Manuals) (also inside the program: F1). Source and build scripts: [`Source/`](Source).

## Results from Lichfield Radio Observatory

- [`Analysis_Report/`](Analysis_Report): HTML report, figures, interactive 3D views and the flare-by-flare table.
- [`LRO_SID_rates/`](LRO_SID_rates): SIDs per quarter through solar cycles 24 and 25 for each receiver (table and chart), and the share of flares seen by flare class. Rebuilt on 25 December 2026.
- [`your_vlf_model/`](your_vlf_model): the trained model `VLF_SID_LRO_V1.2_251226.vlfsid`. It is the network of V1.0, with the same weights. Load it in the Network tab.

Highlights (experimental results from this one observatory; see the notice above):

- **Flares seen:** the share that gave a detected SID on at least one channel was 1-12% for B class (about what chance gives), 7-28% for C, 36-83% for M and 47-87% for X, depending on the receiver and the solar cycle. The SuperSID caught 13 of the 15 X flares it could judge in cycle 24.
- **SuperSID, SIDs per day:** 0.9-1.5 in 2014, 0.3-0.5 from January to September 2016, and 1.1-1.5 from April 2024 to March 2025.
- **Some of these are chance matches.** Going by the test with fake flare times, that is about 3 in 10 of the SuperSID's SIDs and 2 in 10 of the UKRAA receiver's and the loop's.
- **SID size grows with the flare:** flares that raise the X-rays tenfold change the signal about 2 to 3 times as much as flares that raise them threefold, on all nine signals of the UKRAA receiver and the SuperSID. The exact figure depends on the signal and on how the flares are grouped.
- **Up or down?** On the SuperSID the signals from DHO38 (23.4 kHz) and Sainte-Assise (20.9 kHz) nearly always fall, and those from the USA (24.0 kHz) and Iceland (37.5 kHz) nearly always rise. Anthorn (19.6 kHz), Rosnay (21.75 kHz) and Skelton (22.1 kHz) turn round with the height of the Sun. Why is not known.
- **The American signal (24.0 kHz):** up to 2016 it showed 38% of the M and X flares. From August 2023 to March 2025 another source often covered it at Lichfield. In the hours that are left it was too weak, so there is no figure for the time since then.
- **UKRAA receiver in 2026:** it was dead from 21 March to 27 May and weak until mid-October, so its low counts in those months say nothing about the Sun.

## Versions

Only the current version is kept here.

- **V1.5 (26 Dec 2026):** the button "Make a film...": a tour of the program, the results of the loaded recordings, or both. The physics model, the network, the SID rates and the report are those of V1.4.
- **V1.4 (25 Dec 2026):** silent transmitters, and corrections. In the Lichfield SuperSID record the hours in which a French or British transmitter was silent for days or months, or another source covered the American signal, are left out. The result of the rule for short pauses hardly depends any more on how much is loaded. The SID rates and the report were made again, and five statements corrected.
- **V1.3 (24 Dec 2026):** leaves out bad data and has new rules for what counts as a SID. The SID rates were rebuilt. It also mends several faults: one of them used the Sun's height at Lichfield for receivers elsewhere.
- **V1.2 (24 Dec 2026, not published):** Radio SkyPipe and SuperSID clocks put right. V1.3 includes this.
- **V1.1 (16 Dec 2026):** marked as an experimental machine-learning project.
- **V1.0 (15 Dec 2026):** first version.

## Downloads

The [latest release](../../releases/latest) has the complete package as a ZIP, the trained model, and the SID-rate table and charts. [RELEASE_TEST_REPORT.txt](RELEASE_TEST_REPORT.txt) says what was tested and what was not.

The release also has a demonstration video (six and a half minutes, MP4, spoken, with subtitles). It shows the program at work and what it found in Lichfield's recordings. It was made with V1.4: only the "Make a film..." button is missing in it.
