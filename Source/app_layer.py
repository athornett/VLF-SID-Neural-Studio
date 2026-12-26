# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - the program layer: projects, GOES store, analysis, scanning, reports  V1.4_251226
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
import os, glob, json, re, csv, datetime as dt
import numpy as np
from common import RX, TX, SSID_MAP, ssid_canon, gc_dist_km, gc_point, solar_zenith, unix, from_unix
from ingest import read_spd, read_ssid, to_minutes, minute_stats
from goes import goes_urls, flsum_urls, download, flux_to_cls, J2000
from quality import day_quality
from screen import screen
from spells import known_spells
from series import MIN_GOOD
from clock import skypipe_to_utc, uk_offset, dho_break, agree, lag_from_files, shift_pieces, clock_verdict
from flare_lags import flare_lags, clear_peak
from response import TAUS, DELAYS, Series, Dense, fit_channels, usable, passes
from fastcore import qdc_raw, fit_response, lib
from vlfsid_model import (ModelPackage, window_planes, static_features, T_WIN, T_PRE, N_PLANES, N_STATIC, RECEIVERS)

# ------------------------------------------------------------------------------------------ project (program layer)
APP_NAME = "VLF SID Neural Studio"
APP_VERSION = "V1.4"
APP_DATE = "251226"

def app_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    d = os.path.join(base, "VLF_SID_Neural_Studio"); os.makedirs(d, exist_ok=True); return d

def default_goes_dir():
    d = os.path.join(app_dir(), "GOES"); os.makedirs(d, exist_ok=True); return d

def tx_for_freq(khz):
    best = min(TX, key=lambda k: abs(TX[k][2] - khz))
    return best if abs(TX[best][2] - khz) < 0.2 else None

LOOP_COLS = {"18k3": "HWU18.3", "19k6": "GQD19.6", "20k27": "ICV20.27", "20k9": "FTA20.9", "23k4": "DHO23.4",
             "22k1": "GQD22.1", "21k75": "HWU21.75", "24k0": "NAA24.0", "24k": "NAA24.0", "37k5": "TFK37.5"}

def read_spectrumlab_txt(path):
    """Spectrum Lab watch-window export: 'YYYY-MM-DD hh:mm:ss,18k3,19k6,...' -> {tx: (minutes, values)}"""
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.readline().strip().split(",")
        rows = [ln.strip().split(",") for ln in fh if ln.strip()]
    cols = [c.strip() for c in head[1:]]
    ts = np.array([np.datetime64(r[0].strip().replace(" ", "T")[:19]) for r in rows]).astype("datetime64[s]").astype(np.int64).astype(float)
    out = {}
    for k, c in enumerate(cols):
        tx = LOOP_COLS.get(c.lower()) or (tx_for_freq(float(c.lower().replace("k", "."))) if re.match(r"^\d+k\d*$", c.lower()) else None)
        if not tx: continue
        v = np.array([float(r[k+1]) if len(r) > k+1 and r[k+1].strip() not in ("", "nan") else np.nan for r in rows])
        m, x, n = to_minutes(ts, v)
        out[tx] = (m, x.astype(float))
    return out

def in_uk(site):
    """is the receiver in the United Kingdom (roughly)?"""
    return 49.8 <= site[0] <= 61.0 and -8.7 <= site[1] <= 1.9

class Project:
    """All the data of one session: channels {name: (minutes, values)}, receiver site, GOES, results."""
    def __init__(self, rx=RX):
        self.rx = tuple(rx); self.sources = []
        self.raw = {}              # the channels as read, on corrected clocks: name -> (minutes, values)
        self.channels = {}         # what the rest of the program works on: raw, or the part of it that passed the quality screen
        self.full = {}             # Radio SkyPipe channels: (minute, samples at full scale, all samples)
        self.steps = {}            # channel -> (minutes, sizes) of its sudden steps, from the quality screen
        self.screened = {}         # channel -> what the quality screen left out (hours by reason, days read and kept)
        self.skypipe_clock = "uk" if in_uk(rx) else "file"     # how Radio SkyPipe times are read (see clock.py)
        self.files = {}            # receiver -> [(first minute, last minute, save minute, info)] of each file
        self.clock_log = {}        # receiver -> what was done to its clock and what the check found
        self.xrs_t = None; self.xrs_b = None; self.flares = []
        self.responses = []; self.catalogue = []; self.model = None; self.log = print

    # -- adding data
    def clear(self):
        """forget all recordings (GOES data and the network stay)"""
        for d in (self.raw, self.channels, self.full, self.steps, self.screened, self.files, self.clock_log): d.clear()
        self.sources = []; self.responses = []; self.catalogue = []

    def _add(self, name, m, v):
        if name in self.raw:
            t0, v0 = self.raw[name]
            T = np.r_[t0, m]; V = np.r_[v0, v]
            o = np.argsort(T, kind="stable"); T, V = T[o], V[o]
            u, i = np.unique(T, return_index=True); self.raw[name] = (u, V[i])
        else:
            self.raw[name] = (np.asarray(m, np.int64), np.asarray(v, float))
        self.channels[name] = self.raw[name]; self.screened.pop(name, None); self.steps.pop(name, None)      # new data: not screened yet

    def _add_full(self, name, m, full, total):
        old = self.full.get(name, (np.zeros(0, np.int64), np.zeros(0), np.zeros(0)))
        S = [np.r_[a, b] for a, b in zip(old, (m, full, total))]; u, i = np.unique(S[0], return_index=True); self.full[name] = (u, S[1][i], S[2][i])

    def add_file(self, path):
        p = path.lower(); n = 0
        if p.endswith(".spd"):
            i = {}; r = read_spd(path, self.skypipe_clock, i)
            if r is not None:
                t, v = r; v = np.array(v, float); st = minute_stats(t, v); self._add_full("UKRAA_DHO23.4", st[0], st[3], st[4]); v[(v <= 0.01) | (v >= 2.46)] = np.nan
                self.files.setdefault("UKRAA", []).append((t[0]/60, t[-1]/60, i["saved"]/60, i))
                m, x, _ = to_minutes(t, v); self._add("UKRAA_DHO23.4", m, x.astype(float)); n = 1
        elif p.endswith(".csv"):
            res = read_ssid(path)
            for c, m, x, off in (res or []):
                self._add("SSID_" + c, m, x.astype(float)); n += 1
                if len(m): self.files.setdefault("SSID", []).append((float(m[0]), float(m[-1]) + 1, os.path.getmtime(path)/60, None))
        elif p.endswith(".txt") or "spectrumlab" in p.replace("_", "").lower():
            for tx, (m, x) in read_spectrumlab_txt(path).items():
                self._add("LOOP_" + tx, m, x); n += 1
        elif p.endswith((".jpg", ".png")) and os.path.basename(p).startswith("plot"):
            from loop_digitise import digitise
            res = digitise(path)
            for tx, (tt, vv) in (res or {}).items():
                ok = np.isfinite(vv)
                if ok.any():
                    m, x, _ = to_minutes(tt[ok], vv[ok]); self._add("LOOP_" + tx, m, x.astype(float)); n += 1
        if n: self.sources.append(path)
        return n

    def add_folder(self, folder, progress=None):
        pats = ("*.spd", "*.csv", "*.txt", "plot*.jpg")
        files = sorted(set(f for pat in pats for f in glob.glob(os.path.join(folder, "**", pat), recursive=True)))
        files = [f for f in files if not os.path.basename(f).startswith(("hourly_current", "Peaks on"))]
        tot = 0
        for i, f in enumerate(files):
            try: tot += self.add_file(f)
            except Exception as e: self.log(f"skipped {os.path.basename(f)}: {e}")
            if progress and i % 20 == 0: progress(i, len(files), os.path.basename(f))
        if progress: progress(len(files), len(files), "")
        return tot

    def channel_info(self):
        out = []
        for name, (t, v) in sorted(self.channels.items()):
            rx, tx = name.split("_", 1)
            out.append(dict(name=name, receiver=rx, transmitter=f"{TX[tx][3]} {TX[tx][2]:g} kHz ({TX[tx][4]})",
                            first=str(from_unix(t[0]*60))[:16], last=str(from_unix(t[-1]*60))[:16],
                            days=int(len(np.unique(t//1440))), path_km=round(float(gc_dist_km(self.rx, TX[tx][:2])))))
        return out

    def screen_quality(self, progress=None, names=None):
        """Leave out what cannot show a flare: minutes with a dead receiver, a full-scale recorder or a silent transmitter
        (screen.py; for the Lichfield SuperSID also the known spells of spells.py), then days with fewer than 600 good minutes
        or without a carrier.  The recordings stay in raw, so the screen
        can be run again after a clock was corrected.  -> {channel: days dropped}"""
        dropped = {}; todo = sorted(names or self.raw)
        for i, name in enumerate(todo):
            t, v = self.raw[name]; good, why, st = screen(t, v, name.split("_", 1)[1], self.full.get(name), known_spells(name, self.rx))
            q = day_quality(t[good], v[good]) if good.any() else {}
            days = [d for d, x in q.items() if x[0] and x[1] >= MIN_GOOD]; k = good & np.isin(t//1440, days); nd = len(np.unique(t//1440))
            if k.any(): self.channels[name] = (t[k], v[k]); self.steps[name] = st
            else: self.channels.pop(name, None); self.steps.pop(name, None)
            dropped[name] = nd - len(days)
            self.screened[name] = dict(days_read=nd, days_kept=len(days), hours_read=len(t)/60, **{r: float(m.sum())/60 for r, m in why.items()})
            if progress: progress(i+1, len(todo), name)
        return dropped

    def screen_lines(self):
        """what the quality screen did, one line per channel"""
        out = []
        for n, s in sorted(self.screened.items()):
            more = "".join(", %s %.1f h" % (x, s[k]) for k, x in (("silent", "transmitter known to be silent"), ("second", "covered by a second source")) if s.get(k))
            out.append("%s: %d of %d days kept; left out: receiver dead %.1f h, full scale %.1f h, transmitter off %.1f h%s (of %.0f h)" % (
                n, s["days_kept"], s["days_read"], s["flat"], s["full"], s["off"], more, s["hours_read"]))
        return out

    # -- GOES
    def years(self):
        ys = set()
        for t, v in self.channels.values(): ys |= set(from_unix(x*60).year for x in (t[0], t[-1]))
        if ys: ys |= set(range(min(ys), max(ys)+1))
        return sorted(ys)

    def fetch_goes(self, folder=None, progress=None):
        folder = folder or default_goes_dir()
        download(goes_urls(self.years()) + flsum_urls(), folder, progress)
        return self.load_goes(folder)

    def load_goes(self, folder=None):
        import h5py
        folder = folder or default_goes_dir()
        pri = {"g15": 0, "g16": 1, "g18": 2, "g19": 3, "g17": 4, "g14": 5, "g13": 6}
        yrs = set(self.years())
        files = [f for f in glob.glob(os.path.join(folder, "sci_xrsf-l2-avg1m_*_y*.nc"))
                 if not yrs or int(re.search(r"_y(\d{4})", os.path.basename(f)).group(1)) in yrs]   # only the data's years
        files = sorted(files,
                       key=lambda f: pri.get(os.path.basename(f).split("_")[2], 9))
        M, B = [], []
        for f in files:
            try:
                h = h5py.File(f, "r")
                t = np.round((h["time"][:] + J2000)/60).astype(np.int64); b = h["xrsb_flux"][:].astype(float)
                b[(h["xrsb_flag"][:] != 0) | ~(b > 0)] = np.nan; ok = np.isfinite(b)
                M.append(t[ok]); B.append(b[ok])
            except Exception as e:
                self.log(f"GOES file not readable: {os.path.basename(f)} ({e})")
        if M:
            M = np.concatenate(M); B = np.concatenate(B)
            self.xrs_t, i = np.unique(M, return_index=True); self.xrs_b = B[i]
        fl = []
        for f in sorted(glob.glob(os.path.join(folder, "sci_xrsf-l2-flsum_*.nc"))):
            sat = os.path.basename(f).split("_")[2]
            try:
                h = h5py.File(f, "r")
                t = h["time"][:] + J2000
                st = np.array([s.decode() if isinstance(s, bytes) else s for s in h["status"][:]])
                cl = np.array([s.decode() if isinstance(s, bytes) else s for s in h["flare_class"][:]])
                fid = h["flare_id"][:]; flux = h["xrsb_flux"][:]; bkg = h["background_flux"][:]
                order = np.argsort(fid, kind="stable"); fid, t, st, cl, flux, bkg = fid[order], t[order], st[order], cl[order], flux[order], bkg[order]
                u, idx = np.unique(fid, return_index=True)
                for a, b in zip(idx, np.r_[idx[1:], len(fid)]):
                    dd = {s: j for j, s in zip(range(a, b), st[a:b])}
                    if "EVENT_PEAK" not in dd: continue
                    pk = dd["EVENT_PEAK"]
                    fl.append(dict(sat=sat, id=int(fid[pk]), start=float(t[dd.get("EVENT_START", pk)]), peak=float(t[pk]),
                                   end=float(t[dd["EVENT_END"]]) if "EVENT_END" in dd else float(t[pk]) + 1800,
                                   peak_flux=float(flux[pk]), bkg=float(bkg[pk]), cls=str(cl[pk]).strip()))
            except Exception as e:
                self.log(f"GOES flare file not readable: {os.path.basename(f)} ({e})")
        fl.sort(key=lambda r: (pri.get(r["sat"], 9), r["peak"]))
        from bisect import bisect_left                      # (V1.1 turned the whole list into an array for every flare)
        kept, peaks = [], []
        for r in fl:
            j = bisect_left(peaks, r["peak"])
            if any(abs(peaks[x] - r["peak"]) < 300 for x in (j-1, j) if 0 <= x < len(peaks)): continue
            kept.append(r); peaks.insert(int(j), r["peak"])
        self.flares = sorted(kept, key=lambda r: r["peak"])
        return len(self.flares), (0 if self.xrs_t is None else len(self.xrs_t))

    # -- physics model, flare by flare
    def fit_flares(self, min_flux=1e-6, progress=None, thresholds=None):
        """the physics model for every flare on a sunlit path.  r['judged']: could this flare have shown (usable)?  r['det']: is it a SID?"""
        if self.xrs_t is None: raise RuntimeError("load the GOES data first")
        todo = [n for n in self.raw if n not in self.screened]
        if todo: self.log("quality screen first (%d channels)" % len(todo)); self.screen_quality(progress, todo); [self.log("   " + s) for s in self.screen_lines()]
        X = Series(self.xrs_t, self.xrs_b); thr = thresholds or DEFAULT_THRESHOLDS; self.responses = []
        D = {n: Dense(*self.channels[n], self.steps.get(n)) for n in sorted(self.channels)}
        if not D: return []
        lo, hi = min(d.t0 for d in D.values())*60, max(d.t1 for d in D.values())*60
        F = [f for f in self.flares if f["peak_flux"] >= min_flux and lo - 7200 < f["peak"] < hi]
        rows = fit_channels(D, F, X, rx=self.rx, chi_limit=95, progress=progress)
        for r in rows: r["judged"] = usable(r); r["det"] = is_detection(r, thr.get(r["chan"], thr.get(r["chan"].split("_")[0], thr["default"])))
        rows.sort(key=lambda r: (r["chan"], r["peak"])); self.responses = rows
        return rows

    # -- receiver clocks
    def skypipe_note(self):
        """what the reader did to the times of the Radio SkyPipe files, in words"""
        F = [f for f in self.files.get("UKRAA", []) if f[3]]
        if not F: return ""
        d = lambda m: str(from_unix(m*60))[:10]
        if all(f[3]["clock"] == "file" for f in F):
            return "Radio SkyPipe: the times of %d files were left as they are." % len(F)
        F.sort(key=lambda f: f[0]); runs = []
        for f in F:
            o = f[3]["end_off"]
            if runs and runs[-1][0] == o: runs[-1][2] = f[1]
            else: runs.append([o, f[0], f[1]])
        txt = "; ".join("%s to %s: %s" % (d(a), d(b), "right as recorded" if not o else "%d min %s" % (abs(o), "taken off" if o > 0 else "added")) for o, a, b in runs)
        s = np.array([f[2] - f[1] for f in F]); k = (s > -70) & (s < 720)
        chk = " Save times: %d of %d files were saved within 2 min of the corrected end." % (int((np.abs(s[k]) <= 2).sum()), int(k.sum())) if k.any() else " The files' save times are not original, so they cannot confirm this."
        return "Radio SkyPipe: UTC worked out for %d files from UK clock time and the time setting in each file (%s).%s" % (len(F), txt, chk)

    def _saved_lags(self, receiver):
        """(first, last, lag) per recording file, lag = save time - last stamp in minutes, nan where the save time is not original"""
        S = {}
        for a, b, m, i in self.files.get(receiver, []): S.setdefault(int(a//1440), []).append((a, b, m - b))
        rows = []
        for d in sorted(S):
            L = np.array(S[d]); g = float(np.median(L[:, 2])); rows.append([float(L[:, 0].min()), float(L[:, 1].max()), g if -70 < g < 720 else np.nan])
        # original save times form a smooth line: from one day to the next the lag grows by a few minutes or falls to about 0
        ok = [i for i in range(len(rows)) if np.isfinite(rows[i][2])]
        for i in ok:
            near = [j for j in ok if j != i and abs(rows[j][0] - rows[i][0]) < 2.6*1440]
            if not any(abs(rows[i][2] - rows[j][2]) <= 7*max(1, abs(rows[j][0] - rows[i][0])/1440) for j in near) and abs(rows[i][2]) > 5: rows[i][2] = np.nan
        return [tuple(r) for r in rows]

    def clock_check(self, receiver, bin_days=10, iono_delay=2, progress=None):
        """Is this receiver's clock right?  Three signs that do not depend on each other, for every 10 days of data:
        the times at which its files were saved, DHO38's daily break (off the air 07:00-08:00 UT) and the solar flares
        (GOES time is exact).  A flare match alone can be chance, so it counts only where it is strong and a neighbouring
        period agrees, or where it falls on a right clock or on another sign.
        Returns a list of dict(day0, state, offset, text, ok, n, snr): state is 'right', 'off' (offset = recorded minus
        true time, minutes), 'conflict' or 'not checked'."""
        names = [n for n in sorted(self.raw) if n.split("_", 1)[0] == receiver]                    # as read: the quality screen leaves out DHO38's break
        if not names: return []
        P, C = [], []; BD, BO = [], []
        for ci, name in enumerate(names):
            t, v = self.raw[name]; tx = name.split("_", 1)[1]
            if self.xrs_t is not None and self.flares:
                p, f, cc = flare_lags(t, v, tx, self.flares, self.xrs_t, self.xrs_b, rx_pos=self.rx)
                if len(p): P.append(p); C.append(cc)
            if tx == "DHO23.4": BD, BO = dho_break(t, v)
            if progress: progress(ci+1, len(names), name)
        P = np.concatenate(P) if P else np.zeros(0, np.int64); C = np.concatenate(C) if C else np.zeros((0, 341))
        B = np.unique(np.concatenate([self.raw[n][0]//1440//bin_days for n in names])); fl = {}
        for b in B:
            k = P//1440//bin_days == b
            if k.sum() < 3:                                                   # few flares: look 10 days either side as well
                k = np.abs(P//1440//bin_days - b) <= 1
                if k.sum() < 3: continue
            l, q = clear_peak(C[k]); fl[int(b)] = [float(l - iono_delay), q, int(k.sum())]
        sv = self._saved_lags(receiver); out = []
        for b in B:
            b = int(b); lo, hi = b*bin_days*1440, (b + 1)*bin_days*1440; f = fl.get(b); br = None; sa = None
            if f: f = tuple(f) + (any(o in fl and o != b and fl[o][1] >= 5 and abs(fl[o][0] - f[0]) <= 6 + 0.6*bin_days*abs(o - b) for o in range(b - 3, b + 4)),)
            k = (np.asarray(BD) >= b*bin_days) & (np.asarray(BD) < (b + 1)*bin_days)
            if k.any(): br = agree(np.asarray(BO)[k], 4.0)
            g = [-r[2] for r in sv if lo <= r[1] < hi and np.isfinite(r[2])]
            if receiver == "UKRAA": g = [f_[1] - f_[2] for f_ in self.files.get("UKRAA", []) if lo <= f_[1] < hi and -70 < f_[2] - f_[1] < 720]
            if len(g) >= 3: sa = (float(np.median(g)), len(g))
            st, off, txt = clock_verdict(f, br, sa)
            out.append(dict(day0=str(from_unix(b*bin_days*86400))[:10], days=bin_days, state=st, offset=off, text=txt, ok=st in ("right", "off"),
                            n=f[2] if f else 0, snr=round(f[1], 1) if f else 0.0, by_files=sa is not None))
        self.clock_log[receiver] = dict(check=out, applied=self.clock_log.get(receiver, {}).get("applied", []))
        return out

    def clock_summary(self, receiver):
        """the result of the last clock check in one line, plainly"""
        r = self.clock_log.get(receiver, {}).get("check", [])
        if not r: return "The clock of %s has not been checked." % receiver
        n = {s: sum(x["state"] == s for x in r) for s in ("right", "off", "conflict", "not checked")}
        s = "Clock of %s: %d period%s of 10 days: %d right, %d wrong" % (receiver, len(r), "" if len(r) == 1 else "s", n["right"], n["off"])
        if n["conflict"]: s += ", %d with signs that disagree" % n["conflict"]
        if n["not checked"]: s += ", %d NOT CHECKED (no clear match, so the clock there may be wrong)" % n["not checked"]
        return s + "."

    def correct_clocks(self, receiver):
        """shift the periods that the last check found wrong; nothing else is touched.  Returns lines of what was done."""
        res = self.clock_log.get(receiver, {}).get("check", []); lines = []; done = []
        t_all = np.unique(np.concatenate([self.raw[n][0] for n in self.raw if n.split("_", 1)[0] == receiver])) if res else np.zeros(0, np.int64)
        lag = lag_from_files(self._saved_lags(receiver), t_all) if receiver == "SSID" and len(t_all) else np.full(len(t_all), np.nan)
        sh = np.zeros(len(t_all))
        for b in res:
            if b["state"] != "off": continue
            d0 = int(np.datetime64(b["day0"], "D").astype(int)); k = (t_all//1440 >= d0) & (t_all//1440 < d0 + b["days"])
            s = np.full(k.sum(), -float(b["offset"]))
            if b["by_files"] and receiver == "SSID": L = lag[k]; s = np.where(np.isfinite(L), L, s)          # follows the drift minute by minute
            sh[k] = s; done.append(b["day0"]); lines.append("%s: %+d min (%s)" % (b["day0"], round(float(np.median(s))), b["text"]))
        if done:
            pc = shift_pieces(t_all, sh); self._move(receiver, lambda t: _shifted(t, pc))
            self.files.pop(receiver, None)                                    # the files' times no longer describe the data
            self.clock_log[receiver]["applied"] += lines; self.clock_log[receiver]["check"] = []
        return lines

    def _move(self, receiver, new_time):
        """give a receiver's recordings new times, and screen them again if they had been screened (DHO38's break is at a fixed UTC)"""
        N = [n for n in self.raw if n.split("_", 1)[0] == receiver]
        for name in N:
            t, v = self.raw[name]; u = new_time(t); o = np.argsort(u, kind="stable"); w, i = np.unique(u[o], return_index=True); self.raw[name] = (w, v[o][i])
            if name in self.full:
                m, a, b = self.full[name]; u = new_time(m); o = np.argsort(u, kind="stable"); w, i = np.unique(u[o], return_index=True); self.full[name] = (w, a[o][i], b[o][i])
            if name not in self.screened: self.channels[name] = self.raw[name]
        N = [n for n in N if n in self.screened]
        if N: self.screen_quality(names=N)
        self.responses = []; self.catalogue = []                                # results of the old times

    def apply_clock(self, receiver, offset_min, first_day=None, last_day=None):
        """shift the receiver's channels by -offset_min minutes (between optional 'YYYY-MM-DD' days)"""
        d0 = int(np.datetime64(first_day, "D").astype(int)) if first_day else -10**9
        d1 = int(np.datetime64(last_day, "D").astype(int)) if last_day else 10**9
        self._move(receiver, lambda t: np.where((t//1440 >= d0) & (t//1440 <= d1), t - int(offset_min), t))

    # -- the network: scan days
    def set_model(self, pkg): self.model = pkg

    def scan(self, name, day=None, step=2, progress=None):
        """slide the SID network along a channel (every `step` minutes, daylight only).
           returns (t_minutes, P(SID onset), predicted log10 peak flux)"""
        if self.model is None: raise RuntimeError("no network loaded")
        t, v = self.channels[name]; rx, tx = name.split("_", 1)
        mid = gc_point(self.rx, TX[tx][:2], 0.5)
        st = static_features(rx, TX[tx][2], float(gc_dist_km(self.rx, TX[tx][:2])))
        nf = noise_floor(t, v)
        lut = np.full(t[-1]-t[0]+1, np.nan, np.float32); lut[t-t[0]] = v
        if day is not None:
            d0 = int(day)*1440; cand = np.arange(d0, d0+1440, step)
        else:
            cand = np.arange(t[0] + T_PRE, t[-1] - (T_WIN - T_PRE), step)
        cz_all = np.cos(np.radians(solar_zenith(cand*60.0, *mid)))
        cand = cand[cz_all > np.cos(np.radians(95))]
        Xs, keep = [], []
        for t0 in cand:
            a = t0 - T_PRE - t[0]
            if a < 0 or a + T_WIN > len(lut): continue
            w = lut[a:a+T_WIN].astype(float)
            if np.isfinite(w).mean() < 0.75: continue
            tm = (t0 - T_PRE + np.arange(T_WIN))*60.0
            X = window_planes(w, np.cos(np.radians(solar_zenith(tm, *mid))), nf)
            if X is None: continue
            Xs.append(X); keep.append(t0)
        if not Xs: return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        p, lf = [], []
        for i in range(0, len(Xs), 2048):
            X = np.array(Xs[i:i+2048]); S = np.repeat(st[None], len(X), 0)
            pp, ll = self.model.predict(X, S); p.append(pp); lf.append(ll)
            if progress: progress(i, len(Xs), name)
        return np.array(keep), np.concatenate(p), np.concatenate(lf)

    def catalogue_from_scan(self, name, tm, p, lf, thr=0.5, min_sep=30):
        """local maxima of P above thr, at least min_sep minutes apart -> SID events, matched to GOES"""
        ev = []
        order = np.argsort(-p)
        taken = []
        for i in order:
            if p[i] < thr: break
            if any(abs(tm[i] - x) < min_sep for x in taken): continue
            taken.append(tm[i])
            e = dict(channel=name, onset=str(from_unix(tm[i]*60))[:16], t=int(tm[i]), p=float(p[i]),
                     est_flux=float(10**lf[i]), est_class=flux_to_cls(10**lf[i]))
            if self.flares:
                st = np.array([f["start"]//60 for f in self.flares])
                k = np.where(np.abs(st - tm[i]) <= 10)[0]
                if len(k):
                    f = self.flares[k[np.argmax([self.flares[j]["peak_flux"] for j in k])]]
                    e.update(goes_class=f["cls"], goes_peak=str(from_unix(f["peak"]))[:16])
            ev.append(e)
        return sorted(ev, key=lambda e: e["t"])

def _shifted(t, pieces):
    """times t (minutes) with every piece (first, last, shift) moved"""
    u = t.copy()
    for a, b, x in pieces: k = (t >= a) & (t <= b); u[k] = t[k] + x
    return u

def noise_floor(t, v):
    d = np.diff(v)[np.diff(t) == 1]
    return float(np.nanpercentile(np.abs(d), 50))*0.5 + 1e-6

# Detection thresholds of the physics model, one set per channel, from the false-flare test (the same fit at fake flare times,
# 2 days before or after).  V1.3: chosen on three quarters of the 30-day periods and measured on the rest, so that no more than
# 3% of false flares pass on recordings that were not used to choose them.  nz = how far the flare day stands out from the same
# minutes of the neighbouring days.
DEFAULT_THRESHOLDS = {
    'LOOP_DHO23.4': {'snr': 3, 'amp_sig': 10, 'frac': 0.0, 'lag': (-5, 40), 'nz': 4},
    'LOOP_FTA20.9': {'snr': 6, 'amp_sig': 1, 'frac': 0.0, 'lag': (-5, 40), 'nz': 4},
    'LOOP_GQD19.6': {'snr': 3, 'amp_sig': 1, 'frac': 0.5, 'lag': (-5, 40), 'nz': 2.5},
    'LOOP_HWU18.3': {'snr': 3, 'amp_sig': 5, 'frac': 0.5, 'lag': (-5, 40), 'nz': 2.5},
    'LOOP_ICV20.27': {'snr': 3, 'amp_sig': 6, 'frac': 0.0, 'lag': (-5, 40), 'nz': 2.5},
    'SSID_DHO23.4': {'snr': 7, 'amp_sig': 1, 'frac': 0.0, 'lag': (0, 20), 'nz': 3},
    'SSID_FTA20.9': {'snr': 8, 'amp_sig': 1, 'frac': 0.0, 'lag': (-5, 40), 'nz': 2.5},
    'SSID_GQD19.6': {'snr': 3, 'amp_sig': 1, 'frac': 0.5, 'lag': (0, 30), 'nz': 3},
    'SSID_GQD22.1': {'snr': 3, 'amp_sig': 5, 'frac': 0.4, 'lag': (0, 20), 'nz': 3},
    'SSID_HWU18.3': {'snr': 7, 'amp_sig': 5, 'frac': 0.0, 'lag': (-5, 40), 'nz': 4},
    'SSID_HWU21.75': {'snr': 8, 'amp_sig': 4, 'frac': 0.0, 'lag': (-5, 40), 'nz': 2.5},
    'SSID_NAA24.0': {'snr': 8, 'amp_sig': 1, 'frac': 0.0, 'lag': (0, 20), 'nz': 2},
    'SSID_TFK37.5': {'snr': 8, 'amp_sig': 1, 'frac': 0.0, 'lag': (0, 20), 'nz': 2.5},
    'UKRAA_DHO23.4': {'snr': 12, 'amp_sig': 1, 'frac': 0.0, 'lag': (0, 20), 'nz': 2},
    'default': {'snr': 12, 'amp_sig': 1, 'frac': 0.0, 'lag': (-5, 40), 'nz': 2.5},
}

def is_detection(r, th):
    """a SID: a flare that could be judged, and a response that passes the channel's thresholds"""
    return usable(r) and passes(r, th)

# ------------------------------------------------------------------------------------------ export
def write_csv(rows, path, keys=None):
    if not rows: return
    keys = keys or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow(r)

# ------------------------------------------------------------------------------------------ quiet-day curve for one day
def quiet_curve_for_day(t, v, day, half=7, min_days=4):
    """Quiet-day curve (median of the same UT minute over +-half days, excluding the day itself) for one day.
       Returns 1440 values (NaN where too few days), or None."""
    days = np.arange(int(day) - half, int(day) + half + 1)
    M = np.full((len(days), 1440), np.nan)
    sel = (t >= days[0]*1440) & (t < (days[-1]+1)*1440)
    tt = t[sel]; M[tt//1440 - days[0], tt % 1440] = v[sel]
    Q, S = qdc_raw(M, half, min_days)
    q = Q[half]
    if not np.isfinite(q).any(): return None
    from scipy.ndimage import uniform_filter1d
    ok = np.isfinite(q); num = uniform_filter1d(np.where(ok, q, 0), 15, mode="nearest")
    den = uniform_filter1d(ok.astype(float), 15, mode="nearest")
    with np.errstate(all="ignore"): r = num/den
    r[den < 0.5] = np.nan
    return r

# ------------------------------------------------------------------------------------------ network training windows
def make_training_windows(P, out, progress=None):
    """GOES-labelled training windows from the project's own data (for 'Teach the network my receiver')"""
    from nn_data import build_windows
    if P.xrs_t is None or not P.flares: raise RuntimeError("load the GOES data first")
    D = build_windows(P.channels, P.flares, P.rx, out, progress=progress, log=P.log, xrs=(P.xrs_t, P.xrs_b))
    return out, int(D["y"].sum()), int((D["y"] == 0).sum())

# ------------------------------------------------------------------------------------------ summaries and report
CLASS_BINS = [("C1-C5", 1e-6, 5e-6), ("C5-M1", 5e-6, 1e-5), ("M1-M5", 1e-5, 5e-5), ("M5-X1", 5e-5, 1e-4), (">=X1", 1e-4, 1)]

def detection_table(rows):
    """per channel: number judged and number seen, by flare class"""
    out = {}
    for r in rows:
        if not usable(r): continue
        for lab, lo, hi in CLASS_BINS:
            if lo <= r["peak_flux"] < hi:
                d = out.setdefault(r["chan"], {}).setdefault(lab, [0, 0]); d[0] += 1; d[1] += bool(r.get("det"))
    return out

def not_judged(rows):
    """why flares were fitted but not judged, in words"""
    n = [r for r in rows if not usable(r)]; a = sum(r["chi_max"] >= 90 for r in n); b = sum(r["chi_max"] < 90 and r["contaminated"] for r in n)
    return "%d of %d fits were judged. Not judged: %d where part of the path was dark, %d in the hour after a bigger flare, %d without five comparable days in the week either side. Flares while the receiver or the transmitter was off are not fitted at all." % (
        len(rows) - len(n), len(rows), a, b, len(n) - a - b)

def summary_html(rows):
    if not rows: return "<p>No flares fitted.</p>"
    T = detection_table(rows)
    h = ["<h3>SIDs by flare class: seen / judged</h3><p>%s About 3 in 100 flares per channel would pass by chance.</p><table border=1 cellpadding=3 cellspacing=0>" % not_judged(rows),
         "<tr><th>channel</th>" + "".join(f"<th>{b[0]}</th>" for b in CLASS_BINS) + "</tr>"]
    for ch in sorted(T):
        cells = []
        for lab, *_ in CLASS_BINS:
            n, k = T[ch].get(lab, [0, 0])
            cells.append(f"<td>{k}/{n} ({100*k/n:.0f}%)</td>" if n else "<td>-</td>")
        h.append(f"<tr><td>{ch}</td>{''.join(cells)}</tr>")
    h.append("</table>")
    det = [r for r in rows if r.get("det")]
    if det:
        h.append("<h3>Detected SIDs: response parameters (medians)</h3><table border=1 cellpadding=3 cellspacing=0>"
                 "<tr><th>channel</th><th>n</th><th>tau (min)</th><th>delay (min)</th><th>peak lag (min)</th><th>sensitivity k</th></tr>")
        for ch in sorted({r["chan"] for r in det}):
            d = [r for r in det if r["chan"] == ch]
            med = lambda k: np.median([r[k] for r in d])
            h.append(f"<tr><td>{ch}</td><td>{len(d)}</td><td>{med('tau'):.1f}</td><td>{med('delay'):.0f}</td>"
                     f"<td>{med('t_model_peak_lag'):.0f}</td><td>{med('k'):+.3g}</td></tr>")
        h.append("</table>")
    return "\n".join(h)

def _png(fig):
    import io, base64
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=90, bbox_inches="tight")
    import matplotlib.pyplot as plt; plt.close(fig)
    return "<img src='data:image/png;base64,%s'>" % base64.b64encode(b.getvalue()).decode()

def clock_html(P):
    """what is known about each receiver's clock: what was corrected, what was checked and what was not"""
    h = []
    if P.skypipe_note(): h.append("<p>%s</p>" % P.skypipe_note())
    for rx in sorted({n.split("_", 1)[0] for n in P.channels}):
        L = P.clock_log.get(rx, {})
        if L.get("applied"): h.append("<p><b>%s</b>, corrected in this session: %s.</p>" % (rx, "; ".join(L["applied"])))
        if not L.get("check"):
            h.append("<p><b>%s: the clock has NOT been checked%s.</b> A wrong clock makes flares look as if they gave no SID.</p>" % (rx, " since it was corrected" if L.get("applied") else "")); continue
        h.append("<p><b>%s</b></p><table border=1 cellpadding=3 cellspacing=0><tr><th>10 days from</th><th>clock</th><th>how it was checked</th></tr>" % P.clock_summary(rx))
        for b in L["check"]:
            w = {"right": "right", "off": "%+d min wrong" % (b["offset"] or 0), "conflict": "signs disagree", "not checked": "<b>NOT CHECKED</b>"}[b["state"]]
            h.append("<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (b["day0"], w, b["text"]))
        h.append("</table>")
    return "\n".join(h)

def html_report(P, folder):
    """self-contained HTML report of the project's analysis -> path"""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    stamp = dt.datetime.now().strftime("%d%m%y_%H%M")
    path = os.path.join(folder, f"VLF_SID_Report_{APP_VERSION}_{stamp}.html")
    parts = [f"<html><head><meta charset='utf-8'><title>VLF SID report</title><style>body{{font-family:Segoe UI,Arial;max-width:1100px;margin:auto}}"
             "td,th{font-size:12px}</style></head><body>",
             f"<h1>VLF SID report</h1><p>{APP_NAME} {APP_VERSION}_{APP_DATE}, made {dt.datetime.now():%Y-%m-%d %H:%M}. "
             f"Receiver at {P.rx[0]:.2f}, {P.rx[1]:.2f}.</p>"]
    info = P.channel_info()
    if info:
        parts.append("<h2>Data</h2><table border=1 cellpadding=3 cellspacing=0><tr>" + "".join(f"<th>{k}</th>" for k in info[0]) + "</tr>")
        parts += ["<tr>" + "".join(f"<td>{r[k]}</td>" for k in r) + "</tr>" for r in info]
        parts.append("</table>")
    parts.append("<h2>Receiver clocks</h2>" + clock_html(P))
    if P.screened: parts.append("<h2>Bad data left out</h2><ul>" + "".join("<li>%s</li>" % s for s in P.screen_lines()) + "</ul>")
    if P.responses:
        parts.append("<h2>Flare-by-flare physics model</h2>" + summary_html(P.responses))
        fig, ax = plt.subplots(figsize=(9, 4))
        for ch in sorted({r["chan"] for r in P.responses}):
            d = [r for r in P.responses if r["chan"] == ch and usable(r)]
            if len(d) < 20: continue
            f = np.log10([r["peak_flux"] for r in d]); y = np.array([r.get("det", False) for r in d], float)
            e = np.arange(-6.25, -3.5, 0.25); c = 0.5*(e[1:]+e[:-1])
            frac = [y[(f >= a) & (f < b)].mean() if ((f >= a) & (f < b)).sum() >= 5 else np.nan for a, b in zip(e[:-1], e[1:])]
            ax.plot(10**c, frac, "o-", label=ch)
        ax.set_xscale("log"); ax.set_xlabel("GOES XRS-B peak flux (W m$^{-2}$)"); ax.set_ylabel("fraction detected"); ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3); ax.legend(fontsize=7); parts.append(_png(fig))
    if P.catalogue:
        parts.append("<h2>Network SID catalogue</h2><table border=1 cellpadding=3 cellspacing=0><tr>"
                     "<th>channel</th><th>onset UTC</th><th>P</th><th>estimated class</th><th>GOES class</th></tr>")
        parts += [f"<tr><td>{e['channel']}</td><td>{e['onset']}</td><td>{e['p']:.2f}</td><td>{e['est_class']}</td>"
                  f"<td>{e.get('goes_class', '')}</td></tr>" for e in P.catalogue]
        parts.append("</table>")
    parts.append("<p style='color:#777'>Lichfield Radio Observatory - www.astronomy.me.uk</p></body></html>")
    open(path, "w", encoding="utf-8").write("\n".join(parts))
    return path

ABOUT_HTML = f"""
<h2>{APP_NAME} {APP_VERSION}_{APP_DATE}</h2>
<p style='background:#fff4e0;border:1px solid #e0a040;padding:6px'><b>Status: Experimental.</b> The physics model and the neural network learn from a limited set of recordings; their results are approximations that can be wrong. They are not an authoritative account of how the ionosphere responds to flares, and not new measurements. Rely on the GOES record, established physics and the peer-reviewed literature for anything important. See DISCLAIMER.txt.</p>
<p>Sudden ionospheric disturbance (SID) analysis for VLF receivers, built from three receivers of
<b>Lichfield Radio Observatory</b> (Andrew Thornett, <a href='https://www.astronomy.me.uk'>www.astronomy.me.uk</a>):
a UKRAA VLF receiver on DHO38 23.4 kHz (Radio SkyPipe), a SuperSID monitor on several transmitters and a 134 cm loop
antenna logged with Spectrum Lab.</p>
<ul>
<li><b>Data</b>: reads Radio SkyPipe .spd, SuperSID .csv, Spectrum Lab .txt logs and Spectrum Lab chart screenshots
(the traces are digitised by colour).</li>
<li><b>Bad data</b>: a dead receiver, a recorder at full scale and a silent transmitter are found and left out, by the same rules
for every receiver and year; the daily break of DHO38 and the usual dips at dawn and dusk do not count as SIDs. A transmitter that is
silent for days cannot be told from a weak signal, so such a spell stays in, except the ones known from the Lichfield SuperSID record.</li>
<li><b>GOES</b>: downloads NOAA GOES-15/16/18/19 XRS 1-minute flux and the official flare lists (or reads them from a folder
for off-line use).</li>
<li><b>Physics model</b>: for every flare the VLF signal is modelled as a first-order, sluggish response of the D region
to the X-ray flux, with its own time constant and delay; detection thresholds are calibrated against a null test
at fake flare times.</li>
<li><b>Network</b>: a small 1-D convolutional network, trained on GOES-labelled windows of the observatory's data,
finds SIDs without GOES and estimates the flare class. You can teach it your own receiver.</li>
<li>Heavy routines run in C++ (vlfsid_core) with numpy fall-backs.</li>
</ul>
<p>GNU AGPL-3.0. GOES data courtesy NOAA NCEI.</p>
"""

# ------------------------------------------------------------------------------------------ 3D views
VIEWS_3D = ("SID size vs flare size and Sun height", "Detection probability vs flare class and Sun height",
            "SID growth landscape (time x flare size)", "Sluggishness tau vs flare size and Sun height")

def _orient(rows, ch):
    k = [r["k"] for r in rows if r["chan"] == ch and r.get("det")]
    return -1.0 if (k and np.median(k) < 0) else 1.0

def data_3d(P, view, chans):
    """the numbers behind one 3D view: list of traces dict(kind='surface'|'points', name, x, y, z)"""
    rows = P.responses; out = []
    day = lambda ch: [r for r in rows if r["chan"] == ch and usable(r) and r["dlogF"] > 0]
    if view == VIEWS_3D[0]:
        for ch in chans:
            d = day(ch); s = _orient(rows, ch)
            if len(d) < 20: continue
            x = np.array([r["dlogF"] for r in d]); y = np.array([r["chi_mid"] for r in d])
            z = np.clip([s*np.sign(r["k"])*r["amp_sig"] for r in d], -30, 60)
            xe = np.linspace(0, 2, 9); ye = np.linspace(15, 90, 9); Z = np.full((8, 8), np.nan)
            for i in range(8):
                for j in range(8):
                    m = (y >= ye[i]) & (y < ye[i+1]) & (x >= xe[j]) & (x < xe[j+1])
                    if m.sum() >= 5: Z[i, j] = np.median(z[m])
            XC, YC = np.meshgrid(0.5*(xe[1:]+xe[:-1]), 0.5*(ye[1:]+ye[:-1]))
            out += [dict(kind="points", name=ch + " flares", x=x, y=y, z=z), dict(kind="surface", name=ch, x=XC, y=YC, z=Z)]
        labels = ("flare size log10(F/Fpre)", "zenith angle (deg)", "change / noise (usual direction = plus)")
    elif view == VIEWS_3D[1]:
        from scipy.optimize import minimize
        xs = np.linspace(-6, -3.5, 30); ys = np.linspace(20, 90, 30); XX, YY = np.meshgrid(xs, ys)
        for ch in chans:
            d = [r for r in day(ch) if r["peak_flux"] >= 1e-6]
            if len(d) < 30: continue
            lf = np.log10([r["peak_flux"] for r in d]); cz = np.cos(np.radians([r["chi_mid"] for r in d]))
            yv = np.array([bool(r.get("det")) for r in d], float)
            def nll(p):
                pr = np.clip(1/(1+np.exp(-(p[0] + p[1]*(lf+5) + p[2]*cz))), 1e-9, 1-1e-9)
                return -(yv*np.log(pr) + (1-yv)*np.log(1-pr)).sum()
            p = minimize(nll, [-2, 1, 1], method="Nelder-Mead").x
            out.append(dict(kind="surface", name=ch, x=XX, y=YY, z=1/(1+np.exp(-(p[0] + p[1]*(XX+5) + p[2]*np.cos(np.radians(YY)))))))
        labels = ("log10 GOES peak flux (-5 = M1)", "zenith angle (deg)", "P(detected SID)")
    elif view == VIEWS_3D[2]:
        tt = np.arange(-40, 90); edges = np.arange(-6.0, -3.49, 0.25); Y = 0.5*(edges[1:]+edges[:-1])
        for ch in chans[:1]:
            t, v = P.channels[ch]; arr = np.full(t[-1]-t[0]+1, np.nan, np.float32); arr[t-t[0]] = v
            s = _orient(rows, ch); Z = np.full((len(Y), len(tt)), np.nan)
            for i in range(len(Y)):
                W = []
                for r in day(ch):
                    if not (edges[i] <= np.log10(r["peak_flux"]) < edges[i+1]) or r["chi_max"] > 80: continue
                    a = int(r["peak"]//60) - 40 - t[0]
                    if a < 0 or a + len(tt) > len(arr): continue
                    w = arr[a:a+len(tt)].astype(float); pre = w[:25]
                    if np.isfinite(pre).sum() >= 15: W.append(s*(w - np.nanmedian(pre))/(np.nanstd(pre) + 1e-9))
                if len(W) >= 3: Z[i] = np.nanmedian(np.clip(W, -50, 50), 0)
            TT, YY = np.meshgrid(tt, Y); out.append(dict(kind="surface", name=ch, x=TT, y=YY, z=Z))
        labels = ("minutes from X-ray peak", "log10 GOES peak flux", "median change / noise (usual direction = plus)")
    else:
        for ch in chans:
            d = [r for r in day(ch) if r.get("det")]
            if d: out.append(dict(kind="points", name=ch, x=np.log10([r["peak_flux"] for r in d]),
                                  y=np.array([r["chi_mid"] for r in d]), z=np.log10([r["tau"] for r in d])))
        labels = ("log10 GOES peak flux", "zenith angle (deg)", "log10 tau (min)")
    return out, labels

def draw_3d(fig, P, view, chans):
    """draw one 3D view on a matplotlib Figure (rotate it with the mouse)"""
    import mpl_toolkits.mplot3d  # noqa: F401  (registers the 3D projection on older matplotlib)
    tr, (lx, ly, lz) = data_3d(P, view, chans)
    fig.clear(); ax = fig.add_subplot(111, projection="3d")
    cmaps = ["viridis", "plasma", "cividis", "magma", "inferno"]
    for k, t in enumerate(tr):
        if t["kind"] == "surface":
            ax.plot_surface(t["x"], t["y"], np.ma.masked_invalid(t["z"]), cmap=cmaps[k % 5], alpha=0.8, edgecolor="k", lw=0.2)
            ax.plot([], [], label=t["name"], color=matplotlib_cm(cmaps[k % 5]))
        else:
            ax.scatter(t["x"], t["y"], t["z"], s=4, alpha=0.4, label=t["name"])
    ax.set_xlabel(lx); ax.set_ylabel(ly); ax.set_zlabel(lz); ax.set_title(view, fontsize=10)
    if tr: ax.legend(fontsize=7, loc="upper left")
    return len(tr)

def matplotlib_cm(name):
    import matplotlib.pyplot as plt
    return plt.get_cmap(name)(0.7)

def html_3d(P, view, chans, path):
    """the same view as an interactive page (plotly), opened in the web browser"""
    import plotly.graph_objects as go
    tr, (lx, ly, lz) = data_3d(P, view, chans)
    f = go.Figure()
    for t in tr:
        if t["kind"] == "surface":
            f.add_trace(go.Surface(x=t["x"], y=t["y"], z=t["z"], name=t["name"], opacity=0.85, showscale=False))
        else:
            f.add_trace(go.Scatter3d(x=t["x"], y=t["y"], z=t["z"], mode="markers", name=t["name"], marker=dict(size=2, opacity=0.5)))
    f.update_layout(title=view, template="plotly_white", scene=dict(xaxis_title=lx, yaxis_title=ly, zaxis_title=lz), height=760)
    f.write_html(path, include_plotlyjs=True)
    return path
