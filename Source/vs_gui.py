# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""VLF SID Neural Studio - the window (block vs_gui).

Tabs: Data (your VLF files: UKRAA / Radio SkyPipe .spd, SuperSID .csv, Spectrum Lab .txt exports and chart images),
GOES (NOAA X-ray data: download or load), Day view (signals, quiet-day curve, GOES flux and the network's SID
probability for one day), SIDs (the physics model fitted flare by flare, the network's scan, the SID catalogue,
CSV and HTML report), Network (the SID network: load, save, make training windows from your data, train) and About."""
import os
import sys
import json
import time
import datetime as _dt
import traceback

import numpy as np
from PyQt5 import QtWidgets as QW, QtCore as QC, QtGui as QG
import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas, NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure


# ------------------------------------------------------------------------------------------ helpers
class Worker(QC.QThread):
    """runs fn(progress) in a thread; progress(done, total, text) is forwarded to the window"""
    prog = QC.pyqtSignal(int, int, str)
    done = QC.pyqtSignal(object, str)

    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def run(self):
        try:
            r = self.fn(lambda a, b, s="": self.prog.emit(int(a), int(max(b, 1)), str(s)))
            self.done.emit(r, "")
        except Exception:
            self.done.emit(None, traceback.format_exc())


def hbox(*ws, stretch=True):
    w = QW.QWidget(); l = QW.QHBoxLayout(w); l.setContentsMargins(0, 0, 0, 0)
    for x in ws:
        if isinstance(x, str): l.addWidget(QW.QLabel(x))
        else: l.addWidget(x)
    if stretch: l.addStretch(1)
    return w


def table(rows, keys, widget=None):
    t = widget or QW.QTableWidget()
    t.setSortingEnabled(False); t.clear()
    t.setColumnCount(len(keys)); t.setRowCount(len(rows)); t.setHorizontalHeaderLabels(keys)
    for i, r in enumerate(rows):
        for j, k in enumerate(keys):
            v = r.get(k, "")
            if isinstance(v, float): v = "%.3g" % v
            it = QW.QTableWidgetItem(str(v)); it.setFlags(it.flags() & ~QC.Qt.ItemIsEditable)
            t.setItem(i, j, it)
    t.setSortingEnabled(True); t.resizeColumnsToContents()
    return t


class LogBridge(QC.QObject):
    """messages from a worker thread are shown by the window's own thread"""
    sig = QC.pyqtSignal(str)


# ------------------------------------------------------------------------------------------ the program object
class App(object):
    def __init__(self, tb, core, viewer=None, feedback=None, scripts=None, default_model=None):
        self.tb, self.core, self.viewer, self.feedback, self.scripts = tb, core, viewer, feedback, scripts
        self.default_model = default_model
        self.P = core.Project(); self.P.log = self.log
        self.workers = []; self.scan_results = {}; self.logbox = None
        self.bridge = LogBridge(); self.bridge.sig.connect(self._show_log)
        self.settings = self._load_settings()
        try:
            if default_model is not None:
                self.P.set_model(core.ModelPackage.load(default_model.data()))
        except Exception as e:
            print("VLF SID Neural Studio: built-in network not loaded:", e, flush=True)
        self.tabs = QW.QTabWidget()
        for name, maker in (("Data", self.tab_data), ("GOES", self.tab_goes), ("Day view", self.tab_day),
                            ("SIDs", self.tab_sids), ("3D views", self.tab_3d), ("Network", self.tab_net),
                            ("About", self.tab_about)):
            self.tabs.addTab(maker(), name)
        self.logbox = QW.QPlainTextEdit(); self.logbox.setReadOnly(True); self.logbox.setMaximumBlockCount(4000)
        self.logbox.setFixedHeight(110)
        self.bar = QW.QProgressBar(); self.bar.setTextVisible(True); self.bar.setFormat("%p%  %v/%m")
        w = QW.QWidget(); l = QW.QVBoxLayout(w); l.setContentsMargins(2, 2, 2, 2)
        l.addWidget(self.tabs, 1); l.addWidget(self.bar); l.addWidget(self.logbox)
        tb.top_layout.addWidget(w)
        sc = QW.QShortcut(QG.QKeySequence("F1"), w); sc.activated.connect(self.show_manuals)
        lib = core.lib()
        self.log("%s %s ready. C++ core: %s. Built-in network: %s." % (
            core.APP_NAME, core.APP_VERSION, (lib.vlf_version().decode() if lib else "not available (numpy used)"),
            self.P.model.manifest.get("name", "-") if self.P.model else "none"))
        if self.settings.get("goes_dir") and os.path.isdir(self.settings["goes_dir"]):
            self.goes_dir.setText(self.settings["goes_dir"])

    # -- plumbing
    def _settings_path(self): return os.path.join(self.core.app_dir(), "settings.json")
    def _load_settings(self):
        try: return json.load(open(self._settings_path()))
        except Exception: return {}
    def _save_settings(self):
        try: json.dump(self.settings, open(self._settings_path(), "w"), indent=1)
        except Exception: pass

    def log(self, s):
        print(s, flush=True)
        try:
            if QC.QThread.currentThread() is self.bridge.thread(): self._show_log(str(s))
            else: self.bridge.sig.emit(str(s))
        except Exception:
            pass

    def _show_log(self, s):
        if self.logbox is not None: self.logbox.appendPlainText(s)

    def run(self, fn, then=None, what="working"):
        w = Worker(fn)
        w.prog.connect(lambda a, b, s: (self.bar.setMaximum(b), self.bar.setValue(a), self.bar.setFormat("%s  %%p%%  %s" % (what, s))))
        def fin(r, err):
            self.bar.setValue(self.bar.maximum()); self.bar.setFormat(what + " - done")
            if err: self.log("ERROR in %s:\n%s" % (what, err))
            elif then: then(r)
            self.workers.remove(w)
        w.done.connect(fin); self.workers.append(w); w.start()
        self.log(what + " ...")

    def show_manuals(self):
        if self.viewer is not None:
            try: self.viewer.show(self.tabs)
            except Exception as e: self.log("Manuals window not available: %s" % e)

    # ------------------------------------------------------------------ Data tab
    def tab_data(self):
        w = QW.QWidget(); l = QW.QVBoxLayout(w)
        info = QW.QLabel("<b>Your VLF recordings.</b> Add Radio SkyPipe files (.spd - the UKRAA VLF receiver), SuperSID "
                         "files (.csv), Spectrum Lab exports (.txt: 'YYYY-MM-DD hh:mm:ss,18k3,19k6,...') or Spectrum Lab "
                         "chart images (plotDDMMYY-HHMM.jpg, read by colour). Folders are searched with their sub-folders.")
        info.setWordWrap(True); l.addWidget(info)
        self.lat = QW.QDoubleSpinBox(); self.lat.setRange(-90, 90); self.lat.setDecimals(3); self.lat.setValue(self.core.RX[0])
        self.lon = QW.QDoubleSpinBox(); self.lon.setRange(-180, 180); self.lon.setDecimals(3); self.lon.setValue(self.core.RX[1])
        self.lat.valueChanged.connect(self._site); self.lon.valueChanged.connect(self._site)
        l.addWidget(hbox("Receiver site: latitude", self.lat, "longitude (east +)", self.lon,
                         "  Enter your own site. The program starts with Lichfield's position rounded to whole degrees (53 N, 2 W)."))
        self.spd_clock = QW.QComboBox()
        self.spd_clock.addItem("the PC followed UK clock time (GMT / BST) - work out UTC", "uk")
        self.spd_clock.addItem("leave the times in the files as they are", "file")
        self.spd_clock.setToolTip("Radio SkyPipe subtracts a fixed number of hours from the PC's clock and calls the result UT.\n"
                                  "On a PC that follows UK clock time that is an hour out whenever the setting does not match the\n"
                                  "season. The program reads the setting stored in each file and works out the right time.\n"
                                  "This applies to files added after you choose it.")
        self.spd_clock.setCurrentIndex(0 if self.P.skypipe_clock == "uk" else 1)
        self.spd_clock.activated.connect(self._spd_clock)
        l.addWidget(hbox("Radio SkyPipe files (.spd):", self.spd_clock))
        b1 = QW.QPushButton("Add files..."); b1.clicked.connect(self.add_files)
        b2 = QW.QPushButton("Add folder..."); b2.clicked.connect(self.add_folder)
        b3 = QW.QPushButton("Quality screen"); b3.clicked.connect(self.quality)
        b3.setToolTip("Leaves out the times that cannot show a flare: the receiver dead (a flat line for an hour or more), the recorder at\n"
                      "full scale, the transmitter off (DHO38 stops every day 07:00-08:00 UT). Then drops days with fewer than 10 good\n"
                      "hours or without a carrier. Your files are not changed. 'Fit flares' does this by itself if you have not.")
        b4 = QW.QPushButton("Clear"); b4.clicked.connect(self.clear_data)
        l.addWidget(hbox(b1, b2, b3, b4))
        self.chan_table = QW.QTableWidget(); l.addWidget(self.chan_table, 1)
        tx = QW.QLabel("Transmitters known: " + ", ".join("%s %g kHz (%s)" % (v[3], v[2], v[4]) for v in self.core.TX.values()))
        tx.setWordWrap(True); tx.setStyleSheet("color:#555"); l.addWidget(tx)
        return w

    def _site(self):
        self.P.rx = (self.lat.value(), self.lon.value())
        if not getattr(self, "spd_chosen", False):                    # follow the site until the user has chosen
            self.P.skypipe_clock = "uk" if self.core.in_uk(self.P.rx) else "file"
            self.spd_clock.setCurrentIndex(0 if self.P.skypipe_clock == "uk" else 1)

    def _spd_clock(self, *a):
        self.spd_chosen = True; self.P.skypipe_clock = self.spd_clock.currentData()
        self.log("Radio SkyPipe files added from now on: %s." % self.spd_clock.currentText())
        if "UKRAA_DHO23.4" in self.P.channels: self.log("   (files already added keep their times: Clear and add them again to change them)")

    def _added(self, n):
        self.log("%d channel files added" % n)
        note = self.P.skypipe_note()
        if note: self.log(note)
        self.refresh_channels()

    def add_files(self):
        fs, _ = QW.QFileDialog.getOpenFileNames(None, "VLF data files", self.settings.get("last_dir", ""),
                                                "VLF data (*.spd *.csv *.txt *.jpg);;All files (*)")
        if not fs: return
        self.settings["last_dir"] = os.path.dirname(fs[0]); self._save_settings()
        def job(prog):
            n = 0
            for i, f in enumerate(fs):
                n += self.P.add_file(f); prog(i+1, len(fs), os.path.basename(f))
            return n
        self.run(job, self._added, "reading files")

    def add_folder(self):
        d = QW.QFileDialog.getExistingDirectory(None, "Folder with VLF data", self.settings.get("last_dir", ""))
        if not d: return
        self.settings["last_dir"] = d; self._save_settings()
        self.run(lambda prog: self.P.add_folder(d, prog), self._added, "reading folder")

    def quality(self):
        def done(d):
            for s in self.P.screen_lines(): self.log("   " + s)
            self.log("quality screen: %d days dropped in %d channels" % (sum(d.values()), len(d))); self.refresh_channels()
        self.run(lambda prog: self.P.screen_quality(prog), done, "quality screen")

    def clear_data(self):
        self.P.clear(); self.clock_res = None; self.refresh_channels()

    def refresh_channels(self):
        rows = self.P.channel_info()
        table(rows, ["name", "receiver", "transmitter", "first", "last", "days", "path_km"], self.chan_table)
        self.day_chans.clear()
        for r in rows:
            it = QW.QListWidgetItem(r["name"]); it.setFlags(it.flags() | QC.Qt.ItemIsUserCheckable)
            it.setCheckState(QC.Qt.Checked); self.day_chans.addItem(it)
        if rows:
            last = max(r["last"] for r in rows)[:10]
            self.date.setDate(QC.QDate.fromString(last, "yyyy-MM-dd"))

    # ------------------------------------------------------------------ GOES tab
    def tab_goes(self):
        w = QW.QWidget(); l = QW.QVBoxLayout(w)
        t = QW.QLabel("<b>GOES X-ray data</b> (NOAA NCEI, science-quality XRS 1-minute averages and flare summaries; "
                      "GOES-15 for 2010-2019, GOES-16/18/19 from 2017). The program downloads the years your data "
                      "covers into the folder below, or reads files already there (for example from an offline bundle).")
        t.setWordWrap(True); l.addWidget(t)
        self.goes_dir = QW.QLineEdit(self.core.default_goes_dir())
        b = QW.QPushButton("Browse..."); b.clicked.connect(self._goes_browse)
        l.addWidget(hbox("Folder:", self.goes_dir, b, stretch=False))
        b1 = QW.QPushButton("Download GOES for my data's years"); b1.clicked.connect(self.goes_download)
        b2 = QW.QPushButton("Load GOES from folder"); b2.clicked.connect(self.goes_load)
        l.addWidget(hbox(b1, b2))
        b3 = QW.QPushButton("Check the receivers' clocks"); b3.clicked.connect(self.clock_check)
        b4 = QW.QPushButton("Correct the clocks (periods found wrong)"); b4.clicked.connect(self.clock_apply)
        b3.setToolTip("Uses three signs that do not depend on each other: the times at which the files were saved,\n"
                      "DHO38's daily break (off the air 07:00-08:00 UT) and the solar flares (GOES time is exact).\n"
                      "Periods without a clear match are reported as NOT CHECKED, never as right.")
        l.addWidget(hbox(b3, b4))
        self.goes_status = QW.QLabel("No GOES data loaded."); l.addWidget(self.goes_status)
        self.goes_fig = Figure(figsize=(8, 3)); self.goes_canvas = FigureCanvas(self.goes_fig)
        l.addWidget(self.goes_canvas, 1)
        return w

    def _goes_browse(self):
        d = QW.QFileDialog.getExistingDirectory(None, "GOES folder", self.goes_dir.text())
        if d: self.goes_dir.setText(d)

    def goes_download(self):
        d = self.goes_dir.text(); self.settings["goes_dir"] = d; self._save_settings()
        if not self.P.channels:
            self.log("Add VLF data first (the years to download come from it)."); return
        self.run(lambda prog: self.P.fetch_goes(d, prog), self._goes_loaded, "downloading GOES")

    def goes_load(self):
        d = self.goes_dir.text(); self.settings["goes_dir"] = d; self._save_settings()
        self.run(lambda prog: self.P.load_goes(d), self._goes_loaded, "loading GOES")

    def _goes_loaded(self, r):
        nf, nm = r
        self.goes_status.setText("%d flares, %d minutes of XRS-B flux." % (nf, nm))
        f = self.goes_fig; f.clear(); ax = f.add_subplot(111)
        if self.P.flares:
            pk = np.array([x["peak"] for x in self.P.flares]); fx = np.array([x["peak_flux"] for x in self.P.flares])
            d = pk/86400.0
            ax.semilogy(d.astype("datetime64[D]") if False else [_dt.datetime(1970, 1, 1) + _dt.timedelta(days=float(x)) for x in d],
                        fx, ".", ms=2, color="#d9480f")
            for v, c in ((1e-6, "C"), (1e-5, "M"), (1e-4, "X")): ax.axhline(v, lw=0.5, color="k"); ax.text(ax.get_xlim()[0], v*1.1, c)
            ax.set_ylabel("flare peak XRS-B (W/m2)")
        f.tight_layout(); self.goes_canvas.draw()

    def clock_check(self):
        if not self.P.channels: self.log("Load VLF data first."); return
        if self.P.xrs_t is None: self.log("No GOES data loaded: the flares cannot help, only the files' save times and DHO38's break.")
        rxs = sorted({n.split("_", 1)[0] for n in self.P.channels})
        def job(prog):
            return {rx: self.P.clock_check(rx, progress=prog) for rx in rxs}
        def done(res):
            self.clock_res = res; words = {"right": "right", "conflict": "signs disagree", "not checked": "NOT CHECKED"}
            for rx, bins in res.items():
                self.log(self.P.clock_summary(rx))
                for b in bins:
                    self.log("   %s  %-16s %s" % (b["day0"], words.get(b["state"]) or "%+d min wrong" % b["offset"], b["text"]))
            n = sum(b["state"] in ("conflict", "not checked") for r in res.values() for b in r)
            self.log("'Correct the clocks' shifts the periods found wrong and leaves the others alone.")
            if n: self.log("WARNING: the clock could not be confirmed in %d period%s. Flares there may look as if they gave no SID when only the clock is wrong." % (n, "s" if n != 1 else ""))
        self.run(job, done, "checking clocks")

    def clock_apply(self):
        res = getattr(self, "clock_res", None)
        if not res: self.log("Check the clocks first."); return
        left = sum(b["state"] in ("conflict", "not checked") for r in res.values() for b in r); self.clock_res = None
        def done(L):
            for rx, line in L: self.log("   %s %s" % (rx, line))
            s = lambda k: "%d period%s" % (k, "" if k == 1 else "s")
            self.log("Clock corrected in %s of 10 days%s." % (s(len(L)), "; %s still NOT CHECKED and left as recorded" % s(left) if left else ""))
            self.refresh_channels()
        self.run(lambda prog: [(rx, line) for rx in res for line in self.P.correct_clocks(rx)], done, "correcting clocks")

    # ------------------------------------------------------------------ Day view tab
    def tab_day(self):
        w = QW.QWidget(); l = QW.QHBoxLayout(w)
        left = QW.QWidget(); ll = QW.QVBoxLayout(left); left.setMaximumWidth(260)
        self.date = QW.QDateEdit(QC.QDate.currentDate()); self.date.setCalendarPopup(True); self.date.setDisplayFormat("yyyy-MM-dd")
        bp = QW.QPushButton("<"); bn = QW.QPushButton(">"); bp.setMaximumWidth(30); bn.setMaximumWidth(30)
        bp.clicked.connect(lambda: (self.date.setDate(self.date.date().addDays(-1)), self.draw_day()))
        bn.clicked.connect(lambda: (self.date.setDate(self.date.date().addDays(1)), self.draw_day()))
        ll.addWidget(hbox(bp, self.date, bn))
        self.day_chans = QW.QListWidget(); ll.addWidget(self.day_chans, 1)
        self.cb_qdc = QW.QCheckBox("quiet-day curve (median of +-7 days)"); self.cb_qdc.setChecked(True)
        self.cb_net = QW.QCheckBox("network SID probability"); self.cb_net.setChecked(True)
        self.cb_norm = QW.QCheckBox("normalise each signal"); self.cb_norm.setChecked(True)
        for c in (self.cb_qdc, self.cb_net, self.cb_norm): ll.addWidget(c)
        b = QW.QPushButton("Draw"); b.clicked.connect(self.draw_day); ll.addWidget(b)
        bs = QW.QPushButton("Save picture..."); bs.clicked.connect(self.save_day); ll.addWidget(bs)
        l.addWidget(left)
        right = QW.QWidget(); rl = QW.QVBoxLayout(right)
        self.day_fig = Figure(figsize=(9, 6)); self.day_canvas = FigureCanvas(self.day_fig)
        rl.addWidget(NavToolbar(self.day_canvas, right)); rl.addWidget(self.day_canvas, 1)
        l.addWidget(right, 1)
        return w

    def draw_day(self):
        core = self.core; P = self.P
        day = int(np.datetime64(self.date.date().toString("yyyy-MM-dd")).astype("datetime64[D]").astype(int))
        chans = [self.day_chans.item(i).text() for i in range(self.day_chans.count())
                 if self.day_chans.item(i).checkState() == QC.Qt.Checked]
        f = self.day_fig; f.clear()
        n = 3 if self.cb_net.isChecked() and P.model is not None else 2
        axs = f.subplots(n, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2, 1][:n]))
        hrs = lambda m: (m - day*1440)/60.0; col = {}
        for k, name in enumerate(chans):
            t, v = P.channels[name]
            sel = (t >= day*1440) & (t < (day+1)*1440)
            if not sel.any(): continue
            y = v[sel]; off = 0
            if self.cb_norm.isChecked():
                lo, hi = np.nanpercentile(y, [2, 98]); y = (y - lo)/max(hi - lo, 1e-9); off = k*0.6
            if name in P.screened and name in P.raw:                       # what the quality screen left out, in grey
                tr, vr = P.raw[name]; k = (tr >= day*1440) & (tr < (day+1)*1440); a = np.full(1440, np.nan); a[tr[k] - day*1440] = vr[k]
                if self.cb_norm.isChecked(): a = np.clip((a - lo)/max(hi - lo, 1e-9), -0.6, 1.6)
                axs[0].plot(np.arange(1440)/60.0, a + off, lw=0.7, color="0.75", zorder=0)
            a = np.full(1440, np.nan); a[t[sel] - day*1440] = y; col[name] = axs[0].plot(np.arange(1440)/60.0, a + off, lw=0.8, label=name)[0].get_color()      # no line across a gap
            if self.cb_qdc.isChecked():
                q = core.quiet_curve_for_day(t, v, day)
                if q is not None:
                    qq = q
                    if self.cb_norm.isChecked(): qq = (q - lo)/max(hi - lo, 1e-9)
                    axs[0].plot(np.arange(1440)/60.0, qq + off, "--", lw=0.6, color="0.5")
        axs[0].legend(fontsize=7, loc="upper left", ncol=2); axs[0].set_ylabel("signal" + (" (normalised, offset)" if self.cb_norm.isChecked() else ""))
        if P.xrs_t is not None:
            sel = (P.xrs_t >= day*1440) & (P.xrs_t < (day+1)*1440)
            axs[1].semilogy(hrs(P.xrs_t[sel]), P.xrs_b[sel], color="#d9480f", lw=0.9)
            for v, c in ((1e-6, "C"), (1e-5, "M"), (1e-4, "X")): axs[1].axhline(v, lw=0.4, color="k")
            for fl in P.flares:
                if day*86400 <= fl["peak"] < (day+1)*86400 and fl["peak_flux"] >= 1e-6:
                    axs[1].annotate(fl["cls"], ((fl["peak"]/60 - day*1440)/60, fl["peak_flux"]), fontsize=6, ha="center")
        axs[1].set_ylabel("GOES XRS-B\n(W/m2)")
        if n == 3:
            for name in chans:
                tm, p, lf = P.scan(name, day=day)
                if len(tm):                                                # no line across a gap here either
                    i = np.flatnonzero(np.diff(tm) > 10) + 1; axs[2].plot(np.insert(hrs(tm), i, np.nan), np.insert(p.astype(float), i, np.nan), lw=0.8, color=col.get(name), label=name)
            axs[2].set_ylim(0, 1); axs[2].axhline(self.pthr.value(), color="k", lw=0.6, ls="--"); axs[2].text(0, self.pthr.value() + 0.02, "threshold", fontsize=7); axs[2].set_ylabel("P(SID onset)")
        axs[-1].set_xlabel("UT (hours), %s" % self.date.date().toString("yyyy-MM-dd")); axs[-1].set_xlim(0, 24)
        f.tight_layout(); self.day_canvas.draw()

    def save_day(self):
        fn, _ = QW.QFileDialog.getSaveFileName(None, "Save picture", "VLF_day_%s.png" % self.date.date().toString("yyyyMMdd"), "PNG (*.png)")
        if fn: self.day_fig.savefig(fn, dpi=150)

    # ------------------------------------------------------------------ SIDs tab
    def tab_sids(self):
        w = QW.QWidget(); l = QW.QVBoxLayout(w)
        t = QW.QLabel("<b>Find the SIDs.</b> <i>Fit flares</i>: for every GOES flare (C1 and larger) on a sunlit path the "
                      "physics model (straight-line trend + the ionosphere relaxing to the X-ray forcing with time "
                      "constant tau, after a delay) is fitted to each signal. A response counts as a SID only if it passes the "
                      "channel's thresholds, stands out from the same minutes of the neighbouring days (dips at dawn and dusk come back "
                      "every day) and is much larger than any sudden step around it. <i>Scan with the network</i>: the SID network "
                      "looks at every daylight minute and gives the probability that a SID starts there and an estimate "
                      "of the flare's class - this needs no GOES data, so it also works for today's recordings.")
        t.setWordWrap(True); l.addWidget(t)
        self.min_cls = QW.QComboBox(); self.min_cls.addItems(["B5", "C1", "C5", "M1"]); self.min_cls.setCurrentText("C1")
        b1 = QW.QPushButton("Fit flares (physics model)"); b1.clicked.connect(self.fit_flares)
        self.pthr = QW.QDoubleSpinBox(); self.pthr.setRange(0.05, 0.99); self.pthr.setSingleStep(0.01); self.pthr.setValue(float(getattr(self.P, 'net_threshold', None) or 0.86))
        self.pthr.setToolTip('0.86 lets through 2-3% of quiet daytime windows (built-in network); lower finds more SIDs and more false ones')
        b2 = QW.QPushButton("Scan with the network"); b2.clicked.connect(self.scan_all)
        b3 = QW.QPushButton("Export CSV..."); b3.clicked.connect(self.export_csv)
        b4 = QW.QPushButton("HTML report..."); b4.clicked.connect(self.html_report)
        l.addWidget(hbox("smallest flare:", self.min_cls, b1, "   network threshold:", self.pthr, b2, "   ", b3, b4))
        self.sid_tabs = QW.QTabWidget()
        self.resp_table = QW.QTableWidget(); self.cat_table = QW.QTableWidget()
        self.sum_text = QW.QTextBrowser()
        self.sid_tabs.addTab(self.sum_text, "Summary"); self.sid_tabs.addTab(self.resp_table, "Flare responses")
        self.sid_tabs.addTab(self.cat_table, "Network SID catalogue")
        l.addWidget(self.sid_tabs, 1)
        return w

    def fit_flares(self):
        mf = {"B5": 5e-7, "C1": 1e-6, "C5": 5e-6, "M1": 1e-5}[self.min_cls.currentText()]
        if self.P.xrs_t is None: self.log("Load the GOES data first (GOES tab)."); return
        self.run(lambda prog: self.P.fit_flares(mf, prog), self._fits_done, "fitting flares")

    def _fits_done(self, rows):
        keys = ["chan", "cls", "peak_utc", "chi_mid", "judged", "det", "amp", "amp_sig", "snr", "nz", "step", "tau", "delay", "t_model_peak_lag", "frac"]
        for r in rows: r["peak_utc"] = str(_dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=r["peak"]))[:16]
        table(rows, keys, self.resp_table)
        self.sum_text.setHtml(self.core.summary_html(rows))
        self.sid_tabs.setCurrentIndex(0)
        self.c3.clear(); self._chans3d()

    def scan_all(self):
        if self.P.model is None: self.log("No network loaded (Network tab)."); return
        thr = self.pthr.value()
        def job(prog):
            cat = []
            names = sorted(self.P.channels)
            for i, n in enumerate(names):
                tm, p, lf = self.P.scan(n, progress=lambda a, b, s: prog(i, len(names), n))
                self.scan_results[n] = (tm, p, lf)
                cat += self.P.catalogue_from_scan(n, tm, p, lf, thr)
            prog(len(names), len(names), "")
            return cat
        self.run(job, self._scan_done, "network scan")

    def _scan_done(self, cat):
        self.P.catalogue = cat
        table(cat, ["channel", "onset", "p", "est_class", "goes_class", "goes_peak"], self.cat_table)
        n = len(cat); m = sum(1 for c in cat if c.get("goes_class"))
        self.log("network: %d SID candidates, %d with a GOES flare starting within 10 min" % (n, m))
        self.sid_tabs.setCurrentIndex(2)

    def export_csv(self):
        d = QW.QFileDialog.getExistingDirectory(None, "Folder for the CSV files", self.settings.get("last_dir", ""))
        if not d: return
        stamp = _dt.datetime.now().strftime("%d%m%y_%H%M")
        if self.P.responses: self.core.write_csv(self.P.responses, os.path.join(d, "VLF_SID_flare_responses_%s.csv" % stamp))
        if self.P.catalogue: self.core.write_csv(self.P.catalogue, os.path.join(d, "VLF_SID_network_catalogue_%s.csv" % stamp))
        self.log("CSV written to " + d)

    def html_report(self):
        d = QW.QFileDialog.getExistingDirectory(None, "Folder for the report", self.settings.get("last_dir", ""))
        if not d: return
        self.run(lambda prog: self.core.html_report(self.P, d), lambda p: (self.log("report: " + p),
                 QG.QDesktopServices.openUrl(QC.QUrl.fromLocalFile(p))), "writing report")

    # ------------------------------------------------------------------ 3D views tab
    def tab_3d(self):
        w = QW.QWidget(); l = QW.QHBoxLayout(w)
        left = QW.QWidget(); ll = QW.QVBoxLayout(left); left.setMaximumWidth(300)
        t = QW.QLabel("<b>3D views</b> of the relationships found by <i>Fit flares</i> (SIDs tab): how big the SID is, "
                      "how likely it is to be seen and how sluggish the ionosphere is, against the flare's size and the "
                      "Sun's height over the path. Drag the picture to turn it.")
        t.setWordWrap(True); ll.addWidget(t)
        self.v3 = QW.QComboBox(); self.v3.addItems(list(self.core.VIEWS_3D)); ll.addWidget(self.v3)
        self.c3 = QW.QListWidget(); ll.addWidget(QW.QLabel("channels:")); ll.addWidget(self.c3, 1)
        b = QW.QPushButton("Draw"); b.clicked.connect(self.draw3d); ll.addWidget(b)
        b2 = QW.QPushButton("Open interactive (web browser)"); b2.clicked.connect(self.open3d); ll.addWidget(b2)
        l.addWidget(left)
        self.fig3 = Figure(figsize=(9, 7)); self.can3 = FigureCanvas(self.fig3); l.addWidget(self.can3, 1)
        return w

    def _chans3d(self):
        if self.c3.count() == 0 and self.P.responses:
            for n in sorted({r["chan"] for r in self.P.responses}):
                it = QW.QListWidgetItem(n); it.setFlags(it.flags() | QC.Qt.ItemIsUserCheckable)
                it.setCheckState(QC.Qt.Checked if "DHO" in n else QC.Qt.Unchecked); self.c3.addItem(it)
        return [self.c3.item(i).text() for i in range(self.c3.count()) if self.c3.item(i).checkState() == QC.Qt.Checked]

    def draw3d(self):
        if not self.P.responses: self.log("Fit the flares first (SIDs tab)."); return
        n = self.core.draw_3d(self.fig3, self.P, self.v3.currentText(), self._chans3d())
        self.can3.draw()
        if not n: self.log("Not enough flares on the chosen channels for this view.")

    def open3d(self):
        if not self.P.responses: self.log("Fit the flares first (SIDs tab)."); return
        try:
            p = os.path.join(self.core.app_dir(), "3d_view_%s.html" % _dt.datetime.now().strftime("%H%M%S"))
            self.core.html_3d(self.P, self.v3.currentText(), self._chans3d(), p)
            QG.QDesktopServices.openUrl(QC.QUrl.fromLocalFile(p)); self.log("interactive 3D view: " + p)
        except ImportError:
            self.log("The interactive view needs plotly (pip install plotly); the picture here works without it.")

    # ------------------------------------------------------------------ Network tab
    def tab_net(self):
        w = QW.QWidget(); l = QW.QVBoxLayout(w)
        t = QW.QLabel("<b>The SID network</b> (a 1-D convolutional neural network; the same model-file idea as 1420MHz "
                      "Neural Studio: weights, PyTorch state, training history and a replay memory travel together in "
                      "one .vlfsid file, so you can carry a network to another computer and teach it more). Training "
                      "needs PyTorch and GOES data; it runs as a separate process. Before you give a network to others: the "
                      "replay memory holds pieces of the recordings it was trained on, and the receiver's position can be worked out from them.")
        t.setWordWrap(True); l.addWidget(t)
        self.net_info = QW.QTextBrowser(); self.net_info.setMaximumHeight(160); l.addWidget(self.net_info)
        b1 = QW.QPushButton("Load .vlfsid..."); b1.clicked.connect(self.load_model)
        b2 = QW.QPushButton("Save copy..."); b2.clicked.connect(self.save_model)
        b3 = QW.QPushButton("Use the built-in network"); b3.clicked.connect(self.builtin_model)
        l.addWidget(hbox(b1, b2, b3))
        b4 = QW.QPushButton("Make training windows from my data"); b4.clicked.connect(self.make_windows)
        self.steps = QW.QSpinBox(); self.steps.setRange(100, 50000); self.steps.setValue(1500); self.steps.setSingleStep(500)
        b5 = QW.QPushButton("Train (continue from the network in use)"); b5.clicked.connect(self.train)
        b6 = QW.QPushButton("Stop"); b6.clicked.connect(self.stop_train)
        l.addWidget(hbox(b4, "  steps:", self.steps, b5, b6))
        self.train_fig = Figure(figsize=(8, 2.5)); self.train_canvas = FigureCanvas(self.train_fig); l.addWidget(self.train_canvas, 1)
        self.proc = None; self.train_log = []
        self._show_model()
        return w

    def _show_model(self):
        m = self.P.model
        if m is None: self.net_info.setHtml("No network loaded."); return
        man = m.manifest
        num = lambda k: "%.2f" % man[k] if isinstance(man.get(k), (int, float)) and man[k] == man[k] else "-"
        self.net_info.setHtml("<b>%s</b><br>trained on: %s<br>windows: %s training, %s test; test AUC %s in daylight (%s over day and night); "
                              "flux estimate rms %s dex<br>saved %s" % (
                                  man.get("name"), ", ".join(man.get("trained_on", []) or ["-"]), man.get("n_train"),
                                  man.get("n_test"), num("day_auc"), num("test_auc"), num("test_logF_rms_dex"), man.get("saved")))

    def load_model(self):
        fn, _ = QW.QFileDialog.getOpenFileName(None, "SID network", "", "VLF SID network (*.vlfsid)")
        if fn:
            self.P.set_model(self.core.ModelPackage.load(fn)); self._show_model(); self.log("network loaded: " + fn)

    def builtin_model(self):
        if self.default_model is not None:
            self.P.set_model(self.core.ModelPackage.load(self.default_model.data())); self._show_model()

    def save_model(self):
        if self.P.model is None: return
        fn, _ = QW.QFileDialog.getSaveFileName(None, "Save network", "my_network_%s.vlfsid" % _dt.date.today().strftime("%d%m%y"),
                                               "VLF SID network (*.vlfsid)")
        if fn: self.P.model.save(fn); self.log("saved " + fn)

    def make_windows(self):
        if self.P.xrs_t is None or not self.P.channels: self.log("Load VLF data and GOES data first."); return
        out = os.path.join(self.core.app_dir(), "my_windows_%s.npz" % _dt.datetime.now().strftime("%d%m%y_%H%M"))
        self.run(lambda prog: self.core.make_training_windows(self.P, out, prog), lambda r: (
            self.log("training windows: %s (%d SID, %d non-SID)" % r), setattr(self, "windows_file", r[0])), "making windows")

    def train(self):
        wf = getattr(self, "windows_file", None)
        if not wf: self.log("Make training windows from your data first."); return
        folder = os.path.join(self.core.app_dir(), "scripts"); self.scripts.extract(folder, overwrite=True)
        init = os.path.join(self.core.app_dir(), "start_network.vlfsid")
        if self.P.model is not None: self.P.model.save(init)
        out = os.path.join(self.core.app_dir(), "trained_%s.vlfsid" % _dt.datetime.now().strftime("%d%m%y_%H%M"))
        self.train_out = out; self.train_log = []
        args = ["-u", os.path.join(folder, "train_vlfsid.py"), "--data", wf, "--out", out, "--steps", str(self.steps.value()),
                "--name", "Continued on my data %s" % _dt.date.today().isoformat()]
        if self.P.model is not None: args += ["--init", init]
        self.proc = QC.QProcess(); self.proc.setWorkingDirectory(folder)
        env = QC.QProcessEnvironment.systemEnvironment(); env.insert("PYTHONUNBUFFERED", "1"); env.insert("MPLBACKEND", "Agg")
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self._train_out)
        self.proc.readyReadStandardError.connect(lambda: self.log(bytes(self.proc.readAllStandardError()).decode(errors="replace").rstrip()))
        self.proc.finished.connect(self._train_finished)
        self.proc.start(sys.executable, args); self.log("training started")

    def _train_out(self):
        for ln in bytes(self.proc.readAllStandardOutput()).decode(errors="replace").splitlines():
            if ln.startswith("@@"):
                try: d = json.loads(ln[2:])
                except Exception: continue
                if d.get("stage") == "train":
                    self.train_log.append(d); self.bar.setMaximum(d["steps"]); self.bar.setValue(d["step"])
                    self.bar.setFormat("training %p%")
                    f = self.train_fig; f.clear(); ax = f.add_subplot(111)
                    ax.plot([x["step"] for x in self.train_log], [x["test_auc"] for x in self.train_log], "o-", ms=3)
                    ax.set_xlabel("step"); ax.set_ylabel("test AUC"); f.tight_layout(); self.train_canvas.draw()
                else:
                    self.log("training: %s" % d)
            elif ln.strip():
                self.log(ln)

    def _train_finished(self):
        if os.path.exists(self.train_out):
            self.P.set_model(self.core.ModelPackage.load(self.train_out)); self._show_model()
            self.log("new network in use: " + self.train_out + "  (Save copy... to keep it elsewhere)")

    def stop_train(self):
        if getattr(self, "train_out", None): open(self.train_out + ".stop", "w").close()

    # ------------------------------------------------------------------ About tab
    def tab_about(self):
        w = QW.QWidget(); l = QW.QVBoxLayout(w)
        t = QW.QTextBrowser(); t.setOpenExternalLinks(True)
        t.setHtml(self.core.ABOUT_HTML); l.addWidget(t, 1)
        b = QW.QPushButton("Manuals (F1)"); b.clicked.connect(self.show_manuals)
        items = [b]
        if self.feedback is not None:
            try: items.append(self.feedback.feedback_button(w, "Feedback..."))
            except Exception: pass
        l.addWidget(hbox(*items))
        return w


# ------------------------------------------------------------------------------------------ install
def install(tb, core, viewer=None, feedback=None, scripts=None, default_model=None):
    """build the window inside a GNU Radio Qt top block (or the Standalone engine's)"""
    app = App(tb, core, viewer, feedback, scripts, default_model)
    tb._vs_app = app
    return app
