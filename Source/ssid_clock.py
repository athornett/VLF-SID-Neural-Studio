# LRO VLF SID analysis - the SuperSID's clock from the times its files were saved  V1.2_241226
#
# The SuperSID program of 2012-March 2025 stamps its samples by counting them, so its stamps fall behind (by 0 to 5 minutes
# a day) until it is restarted.  Windows saves each day's file when the last sample is in, so
#        lag = save time - last stamp        (true time = stamp + lag)
# measures the delay at every midnight; between midnights it grows evenly, and it starts again from 0 at a restart (seen as
# a fall of the lag, with a hole in the data).  Files whose save time was lost by copying (12 May - 13 September 2024) get
# their lag from the flares: the best continuous path of lag against day through the flare correlations of all channels.
import json, os, numpy as np, datetime as dt
from common import *
from clock import lag_from_files, shift_pieces

NEW_SOFTWARE = 20209*1440          # 2025-05-01: from the next recording on (June 2025) every whole-day file is saved within a
                                   # minute of its last stamp

def spans():
    """one row per day file: first stamp, last stamp (minutes), lag at the end (minutes) or nan when the save time is lost"""
    S = lambda s: float(np.datetime64(s.replace(" ", "T")).astype("datetime64[s]").astype(np.int64))/60
    F = {}
    for n, off, a, b, mt in json.load(open(os.path.join(DATA, "ssid_file_times.json"))):
        a, b = S(a), S(b)
        if 0 < b - a < 1.6*1440: F.setdefault((round(a), round(b)), []).append(mt/60 - b)
    out = []
    for (a, b), L in sorted(F.items()):
        lag = float(np.median(L))
        if a >= NEW_SOFTWARE: lag = 0.0                                    # this version stamps from the PC's clock
        out.append((a, b, lag if -70 < lag < 720 else np.nan))
    return out

def present():
    """minutes with data in any SuperSID channel"""
    T = [np.load(os.path.join(DATA, f))["t"].astype(np.int64) for f in sorted(os.listdir(DATA)) if f.startswith("SSID_") and f.endswith(".npz")]
    return np.unique(np.concatenate(T))

def lag_curve(path=None):
    """(minute stamps, lag) for every minute with data; nan where unknown.  path: {day: lag at noon} for days without save times"""
    t = present(); lag = lag_from_files(spans(), t)
    if path:
        d = np.array(sorted(path)); m = d*1440 + 720.0; v = np.array([path[x] for x in d], float)
        k = np.isnan(lag) & np.isin(t//1440, d); lag[k] = np.interp(t[k], m, v)
    return t, lag

pieces = shift_pieces

if __name__ == "__main__":
    t, lag = lag_curve(); print(len(t), "minutes,", int(np.isfinite(lag).sum()), "with a lag")
    y = 1970 + t/525960
    for Y in (2012, 2013, 2014, 2015, 2016, 2023, 2024, 2025, 2026):
        k = (y >= Y) & (y < Y + 1); print(Y, "days %d, with lag %d, lag 0/50/100%%:" % (len(np.unique(t[k]//1440)), len(np.unique(t[k & np.isfinite(lag)]//1440))), np.round(np.nanpercentile(lag[k], [0, 50, 100]), 1) if np.isfinite(lag[k]).any() else "-")
