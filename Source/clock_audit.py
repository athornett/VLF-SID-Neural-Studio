# LRO VLF SID analysis - the clocks of the three receivers, corrected and checked  V1.2_241226
#
# UKRAA (Radio SkyPipe): UTC is worked out while reading, from the time setting in each file's header (clock.py).
# SuperSID: the lag between each file's last stamp and its save time (ssid_clock.py); where the save times were lost, the
#           path of lag through the flares (flare_lags.lag_path); then the PC's own small error of 2012-2016, measured on
#           DHO38's daily break.
# Loop: charts named with the PC's time; used as they are.
# Afterwards every receiver is checked with two signs that know nothing of the corrections: the flares (30-day periods) and
# DHO38's break at 07:00-08:00 UT.  Days whose clock could not be settled are listed in clock_unverified.json and left out.
import json, os, numpy as np
from common import *
from clock import dho_break, agree
from flare_lags import flare_lags, clear_peak, lag_path
from ssid_clock import lag_curve, pieces, present
from goes import load_xrs, load_flares

D = lambda d: str(np.datetime64(int(d), "D"))

def raw(ch, quality=None):
    z = np.load(os.path.join(DATA, ch + ".npz")); t, v = z["t"].astype(np.int64), z["v"].astype(float)
    if quality:
        k = np.isin(t//1440, np.array([int(a) for a, x in quality[ch].items() if x[0]])); t, v = t[k], v[k]
    return t, v

def shifted(t, v, fixes):
    out = t.copy()
    for a, b, s in fixes: k = (t >= a) & (t <= b); out[k] += int(s)
    o = np.argsort(out, kind="stable"); t, v = out[o], v[o]; u, i = np.unique(t, return_index=True); return u, v[i]

def main():
    Q = json.load(open(os.path.join(DATA, "day_quality.json"))); xt, xb, _ = load_xrs(); FL = load_flares()
    chans = sorted(f[:-4] for f in os.listdir(DATA) if f.startswith(("UKRAA_", "SSID_", "LOOP_")) and f.endswith(".npz"))
    fix = {c: [] for c in chans}; un = {c: [] for c in chans}; model = {}
    # ---- SuperSID: lag from save times, then the periods without them
    ss = [c for c in chans if c.startswith("SSID_")]; t, lag = lag_curve()
    need = np.unique(t[np.isnan(lag)]//1440); groups = np.split(need, np.where(np.diff(need) > 5)[0] + 1); path = {}; tests = []
    for g in groups:
        if len(g) < 20: continue
        lo, hi = int(g[0]), int(g[-1]) + 1
        P, F, C, H = [], [], [], []
        for c in ss:
            tt, vv = raw(c, Q); k = (tt >= lo*1440 - 400) & (tt < hi*1440 + 400)
            p, f, cc = flare_lags(tt[k], vv[k], c.split("_", 1)[1], FL, xt, xb, d0=lo, d1=hi)
            if len(p): P.append(p); F.append(f); C.append(cc)
        P, F, C = np.concatenate(P), np.concatenate(F), np.concatenate(C); w = np.clip(np.log10(F/3e-6) + 0.5, 0.5, 2)
        tt, vv = raw("SSID_DHO23.4", Q); k = (tt >= lo*1440 - 400) & (tt < hi*1440 + 400); bd, bo = dho_break(tt[k], vv[k])
        br = [(d, o, 5.0) for d, o in zip(bd, bo)]
        days, L = lag_path(P//1440, C, w, lo, hi, br); path.update({int(d): float(x) for d, x in zip(days, L)})
        ids = np.unique(P, return_inverse=True)[1]; A = [lag_path(P[k]//1440, C[k], w[k], lo, hi)[1] for k in (ids % 2 == 0, ids % 2 == 1)]
        tests.append(dict(first=D(lo), last=D(hi-1), flares=int(len(P)), halves_differ=[float(x) for x in np.percentile(np.abs(A[0] - A[1]), [50, 90])],
                          breaks=[[D(d), float(o), float(-L[int(d) - lo])] for d, o in zip(bd, bo)]))
        print("path", tests[-1]["first"], tests[-1]["last"], len(P), "flares; the two halves differ by (median, 90%):", tests[-1]["halves_differ"], flush=True)
    # test of the path where the save times are known: 17 April - 11 May and 20 September - 10 November 2024
    for a, b in (("2024-04-17", "2024-05-12"), ("2024-09-20", "2024-11-10")):
        lo, hi = (int(np.datetime64(x, "D").astype(int)) for x in (a, b)); P, F, C = [], [], []
        for c in ss:
            tt, vv = raw(c, Q); k = (tt >= lo*1440 - 400) & (tt < hi*1440 + 400); p, f, cc = flare_lags(tt[k], vv[k], c.split("_", 1)[1], FL, xt, xb, d0=lo, d1=hi)
            if len(p): P.append(p); F.append(f); C.append(cc)
        P, F, C = np.concatenate(P), np.concatenate(F), np.concatenate(C); days, L = lag_path(P//1440, C, np.clip(np.log10(F/3e-6) + 0.5, 0.5, 2), lo, hi)
        known = np.array([np.nanmedian(lag[(t//1440 == d)]) if (t//1440 == d).any() else np.nan for d in days]); e = L - known; e = e[np.isfinite(e)]
        tests.append(dict(first=a, last=b, known=True, median=float(np.median(e)), within5=float(np.mean(np.abs(e) <= 5)), days=len(e)))
        print("path against known save times", a, b, "median difference %+.1f, within 5 min %d%% of %d days" % (np.median(e), 100*np.mean(np.abs(e) <= 5), len(e)), flush=True)
    t, lag = lag_curve(path)
    # ---- the PC's own error, from DHO38's break on the lag-corrected times
    tt, vv = raw("SSID_DHO23.4", Q); k = np.isin(tt, t[np.isfinite(lag)]); bt, bv = shifted(tt[k], vv[k], pieces(t, lag)); bd, bo = dho_break(bt, bv, 60)
    old = bd < 17500; e = np.zeros(0); ed = np.zeros(0)
    if old.sum() > 10:
        ed = np.arange(bd[old].min(), bd[old].max() + 1, 15); e = np.array([np.median(bo[old][np.abs(bd[old] - x) <= 45]) if (np.abs(bd[old] - x) <= 45).sum() >= 3 else np.nan for x in ed]); k = np.isfinite(e); ed, e = ed[k], e[k]
    pc = np.where(t//1440 < 17500, np.interp(t/1440.0, ed, e) if len(ed) else 0.0, 0.0); total = lag - pc
    for c in ss: fix[c] = pieces(t, total); un[c] = [int(x) for x in np.setdiff1d(np.unique(t//1440), np.unique(t[np.isfinite(total)]//1440))]
    dd = np.unique(t[np.isfinite(total)]//1440); m = np.searchsorted(t, dd*1440 + 720).clip(0, len(t) - 1)
    model["SSID"] = dict(per_day=[[int(d), float(-np.nanmedian(total[t//1440 == d]))] for d in dd], tests=tests, pc_error=[[int(a), float(b)] for a, b in zip(ed, e)],
                         source={D(d): "flares" for d in path})
    # ---- UKRAA: what was taken off while reading
    F = [r for r in json.load(open(os.path.join(DATA, "ukraa_file_clock.json"))) if r["read"]]
    s = np.array([(r["saved"] - r["last"])/60 for r in F]); orig = np.abs(s) < 720
    model["UKRAA"] = dict(per_day=[[int(r["first"]//86400), float(r["start_off"])] for r in F],
                          saved=dict(files=len(F), original=int(orig.sum()), within2=int((np.abs(s[orig]) <= 2).sum()), as_logged=int((np.abs(s[orig] - np.array([r["end_off"] for r in F])[orig]) <= 2).sum())))
    model["LOOP"] = dict(per_day=[[int(d), 0.0] for d in np.unique(np.concatenate([raw(c)[0]//1440 for c in chans if c.startswith("LOOP_")]))])
    json.dump(fix, open(os.path.join(DATA, "clock_fix.json"), "w")); json.dump(un, open(os.path.join(DATA, "clock_unverified.json"), "w"))
    # ---- checks on the corrected times
    for rx in ("UKRAA", "SSID", "LOOP"):
        P, C = [], []; off = dict(map(lambda x: (x[0], x[1]), model[rx]["per_day"]))
        for c in chans:
            if not c.startswith(rx): continue
            tt, vv = raw(c, Q); k = ~np.isin(tt//1440, un[c]); tt, vv = shifted(tt[k], vv[k], fix[c])
            p, f, cc = flare_lags(tt, vv, c.split("_", 1)[1], FL, xt, xb, min_flux=5e-6)
            if len(p): P.append(p); C.append(cc)
            if c.endswith("DHO23.4"): bd, bo = dho_break(tt, vv, 100)
            print("  ", c, len(p), flush=True)
        P, C = np.concatenate(P), np.concatenate(C); b = (P//1440)//30; bins = []
        for q in np.unique(b):
            k = b == q; l, sn = clear_peak(C[k]); bins.append(dict(day0=int(q*30), n=int(k.sum()), lag=int(l), snr=sn, left=int(l) - 2, offset=int(l) - 2 + float(np.median([off[d] for d in off if q*30 <= d < q*30 + 30] or [0])), accepted=bool(sn > 5 and abs(l - 2) <= 6)))
        model[rx].update(bins=bins, breaks=[[int(d), float(o), float(o + off.get(int(d), 0))] for d, o in zip(bd, bo)])
        g = [x for x in bins if x["n"] >= 3 and x["snr"] > 5]; m, n = agree(bo)
        print("%s: %d of %d clear 30-day flare matches within 6 min; DHO38 break left over: median %+.1f, %d of %d days within 3 min of %+.1f" % (rx, sum(x["accepted"] for x in g), len(g), np.median(bo) if len(bo) else np.nan, n, len(bo), m), flush=True)
    json.dump(model, open(os.path.join(OUT, "clock_model.json"), "w"))
    print("days without a settled clock:", {c: len(x) for c, x in un.items() if x})

if __name__ == "__main__":
    main()
