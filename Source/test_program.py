# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - end-to-end test of a flowgraph: presses the window's own buttons, invisibly  V1.4_251226
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
"""python test_program.py <flowgraph.grc | GNU Radio's generated .py> --home <scratch folder> --out <folder> [parts]

The window is built but never shown (Qt's WA_DontShowOnScreen), no web browser is opened and all settings go to the
scratch folder, so the test does not disturb a copy of the program that is in use.
  --data FOLDER      recordings for the main run, --goes FOLDER with the GOES files
  --day YYYY-MM-DD   day drawn in the Day view;  --site LAT,LON
  --train N          also make training windows and train N steps
  --clock FOLDER     a second run: only read this folder, check the clocks, correct them and check again
  --asis             Radio SkyPipe files: leave the times in the files as they are
A .py flowgraph (made by GNU Radio's grcc) is run by GNU Radio itself; a .grc by the Standalone engine (--engine FOLDER)."""
import os, sys, json, time, argparse, traceback

ap = argparse.ArgumentParser()
ap.add_argument("flowgraph"); ap.add_argument("--home", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--engine"); ap.add_argument("--data"); ap.add_argument("--goes"); ap.add_argument("--day", default="2024-05-14")
ap.add_argument("--site"); ap.add_argument("--train", type=int, default=0); ap.add_argument("--clock"); ap.add_argument("--asis", action="store_true")
ap.add_argument("--no-pictures", action="store_true"); ap.add_argument("--no-scan", action="store_true")
A = ap.parse_args()
for d in (A.home, A.out): os.makedirs(d, exist_ok=True)
os.environ["LOCALAPPDATA"] = os.path.abspath(A.home); os.environ["EZRA_GUI_STANDALONE"] = "1"
sys.dont_write_bytecode = True

import numpy as np, matplotlib; matplotlib.use("Qt5Agg")
from PyQt5 import QtCore as QC, QtWidgets as QW, QtGui as QG
qa = QW.QApplication(sys.argv[:1]); qa.setStyle("Fusion")
opened = []                                                          # web pages the program wanted to open
QG.QDesktopServices.openUrl = staticmethod(lambda u: opened.append(u.toString()) or True)
_show = QW.QWidget.show
def hidden_show(w):
    if w.isWindow(): w.setAttribute(QC.Qt.WA_DontShowOnScreen, True)
    _show(w)
QW.QWidget.show = hidden_show
for box in ("warning", "critical", "information", "question"):       # a message box would wait for ever
    setattr(QW.QMessageBox, box, staticmethod(lambda *a, _b=box: (print("MESSAGE BOX", _b, [x for x in a if isinstance(x, str)], flush=True), QW.QMessageBox.No)[1]))

T0 = time.time(); R = dict(flowgraph=os.path.basename(A.flowgraph), steps={}, checks=[]); lines = []
def say(*a): print("[%6.1f s]" % (time.time() - T0), *a, flush=True)
def check(name, ok, detail=""):
    R["checks"].append([name, bool(ok), str(detail)]); say("OK  " if ok else "FAIL", name, detail)

if A.flowgraph.endswith(".grc"):
    sys.path[:0] = [os.path.abspath(A.engine), os.path.join(os.path.abspath(A.engine), "grlite", "compat")]
    from grlite.flowgraph import Flowgraph
    mods = os.path.join(os.path.abspath(A.home), "modules"); os.makedirs(mods, exist_ok=True)
    tb = Flowgraph(os.path.abspath(A.flowgraph), module_dir=mods); R["engine"] = "Standalone engine"
else:
    import importlib.util
    sys.path.insert(0, os.path.dirname(os.path.abspath(A.flowgraph))); name = os.path.splitext(os.path.basename(A.flowgraph))[0]
    spec = importlib.util.spec_from_file_location(name, A.flowgraph); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    from gnuradio import gr
    tb = getattr(m, name)(); m.snippets_main_after_init(tb); R["engine"] = "GNU Radio " + gr.version()    # as in GNU Radio's own main(): the snippet builds the window
R["python"] = sys.version.split()[0]; say("window built by", R["engine"], "Python", R["python"])
tb.setAttribute(QC.Qt.WA_DontShowOnScreen, True); tb.resize(1500, 950); tb.start(); tb.show()
app = tb._vs_app; core = app.core; P = app.P
_log = app.log
def log(s): lines.append(str(s)); _log(s)
app.log = log; P.log = log

def spin(sec):
    e = time.time() + sec
    while time.time() < e: qa.processEvents(QC.QEventLoop.AllEvents, 50); time.sleep(0.01)
def wait(what, limit=5400):
    t = time.time(); spin(0.05)
    while app.workers or (app.proc is not None and app.proc.state() != QC.QProcess.NotRunning):
        spin(0.1)
        if time.time() - t > limit: raise SystemExit("TOO LONG: " + what)
    spin(0.1); R["steps"][what] = round(time.time() - t, 1); say(what, "took %.1f s" % (time.time() - t))
    bad = [s for s in lines if s.startswith("ERROR")]; check(what, not bad, bad[:1] and bad[0][-900:]); lines[:] = [s for s in lines if not s.startswith("ERROR")]
def pic(name, tab=None):
    if A.no_pictures: return
    if tab is not None: app.tabs.setCurrentIndex(tab)
    box = app.logbox; txt = neat = box.toPlainText()                 # the pictures are for the manuals: no folder names of this PC
    for a, b in ((A.home, "C:\\Users\\you\\AppData\\Local"), (A.out, "C:\\VLF")): neat = neat.replace(os.path.abspath(a), b)
    if neat != txt: box.setPlainText(neat); box.moveCursor(QG.QTextCursor.End)
    spin(0.4); tb.grab().save(os.path.join(A.out, name))
    if neat != txt: box.setPlainText(txt); box.moveCursor(QG.QTextCursor.End)
def folder(d): QW.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: os.path.abspath(d))
def savefile(p): QW.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (os.path.abspath(p), ""))
def tail(k): return lines[k:]

def np_any(t):
    """any minute of 07:00-08:00 UT left in?"""
    m = t % 1440; return bool(((m >= 420) & (m <= 480)).any())

def clocks(tag):
    n = len(lines); app.clock_check(); wait("clock check " + tag); r = {}
    for rx, bins in (app.clock_res or {}).items(): r[rx] = [[b["day0"], b["state"], b["offset"], b["text"]] for b in bins]
    R["clock " + tag] = r; R["clock log " + tag] = tail(n); return r

try:
    check("title and version", core.APP_VERSION.replace(" ", "") in tb.windowTitle(), tb.windowTitle())
    check("C++ core", core.lib() is not None, core.lib() and core.lib().vlf_version().decode())
    check("built-in network", P.model is not None, P.model and P.model.manifest.get("name")); R["network"] = P.model and P.model.manifest.get("name")
    ks = getattr(core, "known_spells", lambda *a: None)
    check("known spells: for the Lichfield SuperSID only", ks("SSID_HWU18.3", core.RX) and ks("SSID_NAA24.0", core.RX) and ks("SSID_HWU18.3", (40.0, -105.0)) is None and ks("UKRAA_DHO23.4", core.RX) is None and ks("LOOP_HWU18.3", core.RX) is None)
    check("receiver site given in whole degrees", all(float(x) == round(x) for x in core.RX) and app.lat.value() == core.RX[0] and app.lon.value() == core.RX[1], core.RX)
    km = [core.gc_dist_km(core.RX, x[:2])/1000 for x in core.TX.values()]; far = sorted({round(float(v), 4) for v in np.asarray(P.model.replay["S"])[:, 4]})
    check("training windows inside the network: path lengths of the site in whole degrees", len(far) > 4 and all(min(abs(v - k)/k for k in km) < 1e-3 for v in far), far)
    if A.site:
        la, lo = map(float, A.site.split(",")); app.lat.setValue(la); app.lon.setValue(lo); R["site clock choice"] = app.spd_clock.currentText()
        check("UK clock rule chosen from the site", (P.skypipe_clock == "uk") == core.in_uk((la, lo)), P.skypipe_clock); app.lat.setValue(core.RX[0]); app.lon.setValue(core.RX[1])
    if A.asis: app.spd_clock.setCurrentIndex(1); app._spd_clock()
    app.goes_dir.setText(os.path.abspath(A.goes))
    if A.clock:
        folder(A.clock); app.add_folder(); wait("read clock folder"); R["note"] = P.skypipe_note()
        app.goes_load(); wait("GOES")
        clocks("before"); n = len(lines); mark = lambda: {c: [int(x) for x in P.channels[c][0][[0, 1200]]] for c in P.channels if c.startswith("SSID_") and len(P.channels[c][0]) > 1200}
        was = mark(); app.clock_apply(); wait("correct clocks"); R["applied"] = tail(n); moved = {c: [b - a for a, b in zip(was[c], m)] for c, m in mark().items()}
        if was: check("a recording that began before the first file is put right from its first minute", all(abs(a - b) <= 3 for a, b in moved.values()), moved)
        clocks("after")
        h = core.clock_html(P); check("the report says how the clock was checked", "NOT been checked" not in h and "periods of 10 days" in h, len(h))
    if A.data:
        folder(A.data); app.add_folder(); wait("read recordings"); R["note"] = P.skypipe_note()
        R["channels"] = P.channel_info(); check("channels read", len(R["channels"]) > 0, [(c["name"], c["days"]) for c in R["channels"]])
        app.quality(); wait("quality screen"); R["after screen"] = [(c["name"], c["days"]) for c in P.channel_info()]; pic("gui_1_data.png", 0)
        app.goes_load(); wait("GOES"); R["flares"] = len(P.flares); check("flares read", len(P.flares) > 100, len(P.flares))
        clocks("before"); n = len(lines); app.clock_apply(); wait("correct clocks"); R["applied"] = tail(n); clocks("after"); pic("gui_2_goes.png", 1)
        app.date.setDate(QC.QDate.fromString(A.day, "yyyy-MM-dd")); app.draw_day(); spin(0.2); pic("gui_3_day.png", 2)
        jump = {l.get_label(): round(60*float(np.nanmax(np.diff(l.get_xdata()))), 1) for l in app.day_fig.axes[-1].get_lines() if l.get_label() in P.channels}
        check("day view: no line across the hours left out", len(jump) > 0 and all(m <= 10 for m in jump.values()), jump)
        savefile(os.path.join(A.out, "day_view.png")); app.save_day(); check("day picture saved", os.path.getsize(os.path.join(A.out, "day_view.png")) > 20000)
        app.fit_flares(); wait("fit flares"); rows = P.responses; det = [r for r in rows if r["det"]]
        R["left out"] = P.screen_lines(); R["judged"] = sum(r["judged"] for r in rows); check("a SID is always a judged flare", all(r["judged"] for r in det), "%d judged" % R["judged"])
        gone = [c for c in P.channels if c.endswith("DHO23.4") and np_any(P.channels[c][0])]; check("DHO38's daily break left out", not gone, gone)
        known = {}
        for c, (t, v) in P.channels.items():
            k = ks(c, core.RX)
            if k: known[c] = int(sum(((t >= a) & (t <= b)).sum() for a, b in k["silent"]) + sum(((t >= a) & (t <= b) & (v >= z)).sum() for a, b, z in k["second"]))
        if known: check("known spells of the Lichfield SuperSID left out", not any(known.values()), known)
        R["fits"] = len(rows); R["SIDs"] = len(det); R["SIDs per channel"] = {c: sum(r["chan"] == c for r in det) for c in sorted({r["chan"] for r in rows})}
        check("SIDs found by the physics model", len(det) > 0, "%d of %d fits" % (len(det), len(rows)))
        app.tabs.setCurrentIndex(3); app.sid_tabs.setCurrentIndex(0); pic("gui_4_sids.png", 3); app.sid_tabs.setCurrentIndex(1); pic("gui_4b_responses.png", 3)
        if not A.no_scan:
            app.scan_all(); wait("network scan"); R["network candidates"] = len(P.catalogue); R["with a GOES flare"] = sum(1 for c in P.catalogue if c.get("goes_class")); pic("gui_4c_network.png", 3)
        folder(A.out); app.export_csv(); app.html_report(); wait("HTML report"); check("report opened", any(".html" in u for u in opened), opened[-1:])
        for i, v in enumerate(core.VIEWS_3D):
            app.v3.setCurrentIndex(i); n = len(lines); app.draw3d(); spin(0.2); check("3D view %d drawn" % (i + 1), not any("Not enough" in s for s in tail(n)), v)
            if i == 0: pic("gui_5_3d.png", 4)
            n = len(lines); app.open3d(); spin(0.2); R["3D html %d" % (i + 1)] = [s.replace(os.path.abspath(A.home), "") for s in tail(n)]
        savefile(os.path.join(A.out, "saved.vlfsid")); app.save_model(); check("network saved", os.path.getsize(os.path.join(A.out, "saved.vlfsid")) > 1e6)
        QW.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (os.path.join(os.path.abspath(A.out), "saved.vlfsid"), "")); app.load_model(); app.builtin_model(); pic("gui_6_network.png", 5)
        if A.train:
            app.make_windows(); wait("training windows"); R["windows"] = [s for s in lines if s.startswith("training windows")][-1:]
            app.steps.setValue(A.train); app.train(); wait("training"); check("training gave a new network", os.path.exists(app.train_out), P.model.manifest.get("name")); app.builtin_model()
        pic("gui_7_about.png", 6)
    if app.viewer is not None:
        app.show_manuals(); spin(1.0); win = app.viewer._WINDOW[0]; got = []
        for i, e in enumerate(win.entries if win is not None else []):
            win.load(i); spin(0.3); txt = win.text.toPlainText(); got.append([e["title"], len(txt), core.APP_VERSION in txt])
        check("manuals window shows the manuals of this version", len(got) >= 1 and all(n > 2000 and v for _, n, v in got), got)
        if win is not None: win.close()
except BaseException:
    traceback.print_exc(); check("no crash", False, traceback.format_exc()[-1500:])
R["seconds"] = round(time.time() - T0); R["ok"] = all(c[1] for c in R["checks"])
json.dump(R, open(os.path.join(A.out, "test_program.json"), "w", encoding="utf-8"), indent=1, default=str)
say("TEST", "OK" if R["ok"] else "FAILED", "- %d checks, %d failed" % (len(R["checks"]), sum(not c[1] for c in R["checks"])))
tb.stop(); tb.close(); sys.stdout.flush(); os._exit(0 if R["ok"] else 1)
