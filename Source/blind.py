# LRO VLF SID analysis - blind SID detection against quiet-day curves, then GOES matching  V1.0_151226
#
# A SID candidate is a sudden departure of the signal from its quiet-day curve (QDC) in daylight:
#   z(t) = (v - QDC) / sigma_QDC, smoothed over 3 min;
#   onset: z changes by >= 4 within <= 10 min, and |z| stays >= 3 for >= 5 min afterwards;
#   path midpoint solar zenith < 90 deg at onset.
# Candidates are matched to GOES flares whose X-ray peak falls within -20..+15 min of the VLF extremum.
import numpy as np, json, os
from common import *
from series import grid, despike, quiet_day_curve, chan_tx
from goes import load_flares

def detect(name):
    days, M = grid(name)
    M = despike(M)
    Q, S = quiet_day_curve(M)
    floor = np.nanpercentile(S, 20)
    Z = (M - Q) / np.maximum(S, floor)
    tx = chan_tx(name)
    mid = gc_point(RX, TX[tx][:2], 0.5)
    events = []
    from scipy.ndimage import uniform_filter1d
    for i, d in enumerate(days):
        z = Z[i]
        if np.isfinite(z).sum() < 600: continue
        zz = np.where(np.isfinite(z), z, 0)
        zs = uniform_filter1d(zz, 3)
        tm = (d*1440 + np.arange(1440))*60.0
        chi = solar_zenith(tm, *mid)
        from scipy.ndimage import minimum_filter1d, maximum_filter1d
        pmin = np.r_[np.full(10, np.inf), minimum_filter1d(zs, 10, origin=0)[5:-5]]   # min of zs[m-10:m]
        pmax = np.r_[np.full(10, -np.inf), maximum_filter1d(zs, 10, origin=0)[5:-5]]
        fmin = minimum_filter1d(zs, 5, origin=-2)       # min of zs[m:m+5]
        fmax = maximum_filter1d(zs, 5, origin=-2)
        fin = uniform_filter1d(np.isfinite(z).astype(float), 15, origin=-2)
        cand = np.where((chi <= 90) & (fin > 0.8) & (((zs - pmin >= 4) & (fmin >= 3)) | ((zs - pmax <= -4) & (fmax <= -3))))[0]
        last = -999
        for m in cand:
            if m < 10 or m > 1430 or m < last + 30: continue
            rise = zs[m] - pmin[m]; fall = zs[m] - pmax[m]
            for sgn, jump in ((1, rise), (-1, fall)):
                if sgn*jump >= 4 and np.all(sgn*zs[m:m+5] >= 3):
                    seg = sgn*zs[m:m+60]
                    j = int(np.argmax(seg))
                    events.append(dict(chan=name, t_onset=float(tm[m-10+int(np.argmax(np.abs(np.diff(zs[m-10:m+1]))))]),
                                       t_ext=float(tm[min(m+j, 1439)]), sign=sgn, zmax=float(seg[j]), chi=float(chi[m])))
                    last = m
                    break
    return events, days, M, Q, S

def match(events, flares):
    pk = np.array([f["peak"] for f in flares])
    for e in events:
        k = np.where((pk >= e["t_ext"] - 20*60) & (pk <= e["t_ext"] + 15*60))[0]
        if len(k):
            f = flares[k[np.argmax([flares[x]["peak_flux"] for x in k])]]
            e.update(matched=True, cls=f["cls"], peak_flux=f["peak_flux"], lag_min=(e["t_ext"] - f["peak"])/60)
        else:
            e.update(matched=False)
    return events

if __name__ == "__main__":
    import sys
    from series import list_channels
    fl = load_flares(); allev = []
    for ch in (sys.argv[1:] or list_channels()):
        ev, *_ = detect(ch)
        ev = match(ev, fl)
        n = len(ev); m = sum(e["matched"] for e in ev)
        print(f"{ch}: {n} candidates, {m} matched to GOES flares ({100*m/max(n,1):.0f}%)")
        allev += ev
    json.dump(allev, open(os.path.join(OUT, "blind_events.json"), "w"))
