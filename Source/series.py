# LRO VLF SID analysis - channel loading, day x minute grids, quiet-day curves  V1.3_241226
import os, glob, numpy as np
from common import *

def list_channels():
    out = {}
    for p in sorted(glob.glob(os.path.join(DATA, "*.npz"))):
        n = os.path.basename(p)[:-4]
        if n.startswith(("UKRAA_", "SSID_", "LOOP_")): out[n] = p
    return out

UNITS = {"UKRAA": "V", "SSID": "dB", "LOOP": "SL units"}
RECEIVER = {"UKRAA": "UKRAA VLF receiver (23.4 kHz)", "SSID": "SuperSID (LRO-SID3)", "LOOP": "134 cm loop + Spectrum Lab (LRO-SIDS5)"}
def chan_tx(name): return name.split("_", 1)[1]
def chan_rx(name): return name.split("_", 1)[0]

_QUAL = None
CLOCK_FIX = {}     # channel -> list of (first_minute, last_minute, shift_minutes) applied on load (from clock_audit)
MIN_GOOD = 600     # good minutes that make a day count as recorded

def screen_path(name): return os.path.join(DATA, "screen", name + ".npz")

def load(name, quality=True, timing=True, screened=True, steps=False):
    """1-minute series on corrected time.  screened (V1.3): minutes with a dead receiver, a full-scale recorder or a silent
    transmitter are left out (screen.py, stored by build_screen), then days with fewer than 600 good minutes or without a
    carrier (quality.py); screened=False: V1.2's rules (whole days only).  steps=True: also (minutes, sizes) of the sudden steps"""
    global _QUAL
    import json
    z = np.load(list_channels()[name]); t = z["t"].astype(np.int64); v = z["v"].astype(float); S = None
    if screened and quality:
        if not os.path.exists(screen_path(name)): raise RuntimeError("run screen_all.py first")
        q = np.load(screen_path(name)); k = q["good"] & np.isin(t//1440, q["days"]); t, v = t[k], v[k]; S = [q["step_t"].astype(np.int64), q["step_v"].astype(float)]
    elif quality:
        if _QUAL is None:
            p = os.path.join(DATA, "day_quality.json"); _QUAL = json.load(open(p)) if os.path.exists(p) else {}
        q = _QUAL.get(name)
        if q:
            good = np.array(sorted(int(k) for k, x in q.items() if x[0]))
            keep = np.isin(t//1440, good); t, v = t[keep], v[keep]
    p = os.path.join(DATA, "clock_fix.json"); fixes = json.load(open(p)).get(name, []) if os.path.exists(p) else CLOCK_FIX.get(name, [])
    pu = os.path.join(DATA, "clock_unverified.json")
    if timing and os.path.exists(pu):                      # (days as logged, before correction)
        un = np.array(json.load(open(pu)).get(name, []), np.int64)
        if len(un):
            keep = ~np.isin(t//1440, un); t, v = t[keep], v[keep]
    if fixes:                                              # looked up on the times as logged (V1.1 looked them up on times
        t0 = t.copy()                                      # already shifted, so minutes near midnight could move twice)
        if S is not None: s0 = S[0].copy()
        for a, b, s in fixes:
            i, j = np.searchsorted(t0, [a, b + 1]); t[i:j] += int(s)
            if S is not None: i, j = np.searchsorted(s0, [a, b + 1]); S[0][i:j] += int(s)
        o = np.argsort(t, kind="stable"); t, v = t[o], v[o]
        u, i = np.unique(t, return_index=True); t, v = u, v[i]
    if not steps: return t, v
    if S is None: S = [np.zeros(0, np.int64), np.zeros(0)]
    o = np.argsort(S[0], kind="stable"); return t, v, (S[0][o], S[1][o])

def grid(name):
    """day x 1440 matrix (NaN where missing). returns days (int, unix day), M"""
    t, v = load(name)
    d = t // 1440; m = t % 1440
    days = np.arange(d.min(), d.max()+1)
    M = np.full((len(days), 1440), np.nan, np.float32)
    M[d - days[0], m] = v
    return days, M

def despike(M, k=5, thr=6.0):
    """remove isolated spikes (sferics/ADC glitches): compare to running median over k minutes"""
    from scipy.ndimage import median_filter
    X = M.copy()
    filled = np.where(np.isfinite(X), X, np.nanmedian(X))
    med = median_filter(filled, size=(1, k), mode="nearest")
    r = X - med
    s = 1.4826*np.nanmedian(np.abs(r)) + 1e-9
    X[np.abs(r) > thr*s] = np.nan
    return X

def quiet_day_curve(M, half=7, min_days=4):
    """QDC for each day = median of the same UT minute over +-half neighbouring days (excluding the day itself);
       sigma = robust scatter over those days.  Both lightly smoothed in time."""
    from scipy.ndimage import uniform_filter1d
    from fastcore import qdc_raw          # C++ (vlfsid_core) when available, numpy otherwise
    Q, S = qdc_raw(M, half, min_days)
    # smooth over 15 min (nan-aware)
    def nsmooth(A, w):
        ok = np.isfinite(A); B = np.where(ok, A, 0)
        num = uniform_filter1d(B, w, axis=1, mode="nearest"); den = uniform_filter1d(ok.astype(float), w, axis=1, mode="nearest")
        with np.errstate(all="ignore"): R = num/den
        R[den < 0.5] = np.nan; return R
    return nsmooth(Q, 15), nsmooth(S, 31)
