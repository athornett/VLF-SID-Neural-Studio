# LRO VLF SID analysis - ingest UKRAA (.spd) and SuperSID (.csv) to 1-minute series  V1.2_241226
# V1.2: Radio SkyPipe times are turned into UTC with the time setting in the file's header (see clock.py)
import os, glob, re, struct, sys, numpy as np, datetime as dt
from concurrent.futures import ProcessPoolExecutor
from common import *
from clock import skypipe_to_utc

EPOCH_DELPHI = dt.datetime(1899, 12, 30)
DELPHI_OFF = (EPOCH_DELPHI - dt.datetime(1970, 1, 1)).total_seconds()

def to_minutes(tsec, v):
    """median per UTC minute -> (minute index int64, value float32, n)"""
    m = np.floor(tsec / 60).astype(np.int64)
    ok = np.isfinite(v)
    m, v = m[ok], v[ok]
    if len(m) == 0: return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int16)
    o = np.lexsort((v, m)); m, v = m[o], v[o]          # sorted by minute, then value
    u, idx, cnt = np.unique(m, return_index=True, return_counts=True)
    med = v[idx + cnt//2].astype(np.float32)            # vectorised median per minute
    return u, med, np.minimum(cnt, 32000).astype(np.int16)

def minute_stats(tsec, v, lo=0.01, hi=2.46):
    """per UTC minute: (minute, scatter of the samples inside it, samples in range, samples at full scale, all samples)"""
    m = np.floor(tsec/60).astype(np.int64)
    if len(m) == 0: return [np.zeros(0, np.int64)] + [np.zeros(0, np.float32)] + [np.zeros(0, np.int16)]*3
    o = np.argsort(m, kind="stable"); m, v = m[o], np.asarray(v, float)[o]
    u, i = np.unique(m, return_index=True); ok = np.isfinite(v) & (v > lo) & (v < hi); x = np.where(ok, v, 0.0)
    n = np.add.reduceat(ok.astype(float), i); a = np.add.reduceat(x, i)/np.maximum(n, 1); b = np.add.reduceat(x*x, i)/np.maximum(n, 1)
    full = np.add.reduceat((v >= hi).astype(float), i); tot = np.diff(np.r_[i, len(m)])
    c = lambda q: np.minimum(q, 32000).astype(np.int16)
    return [u, np.sqrt(np.maximum(b - a*a, 0)).astype(np.float32), c(n), c(full), c(tot)]

# ---------------- UKRAA / Radio SkyPipe ----------------
def read_spd(p, clock="uk", info=None):
    """Radio SkyPipe recording -> (UTC seconds, values).
    clock="uk": the PC follows UK clock time (GMT / BST), so the time setting in the header and the season give UTC;
    clock="file": the file's times are taken as they are.  info (a dict) is filled with what was done: setting, start_off
    and end_off (minutes taken off the first and last sample), changed (setting changed while recording), end (last sample
    as logged), saved (when Windows last wrote the file; only worth something if the file was not copied)."""
    b = open(p, "rb").read()
    if len(b) < 70: return None
    start = struct.unpack("<d", b[10:18])[0]; setting = struct.unpack("<h", b[58:60])[0]
    if not -14 <= setting <= 14: setting = 0; clock = "file"             # not a time setting: leave the times alone
    off = b.find(b"*]]*")
    if off < 0: return None
    off += 4
    for ch in (1, 2, 3, 4):
        rs = 8*(1+ch); n = (len(b)-off)//rs
        if n < 3: return None
        a = np.frombuffer(b[off:off+rs*n], dtype="<f8").reshape(-1, 1+ch)
        t = a[:, 0]
        if np.all(np.diff(t) >= 0) and abs(t[0]-start) < 0.01:
            t = t*86400 + DELPHI_OFF; o0 = o1 = 0; changed = False; logged_end = float(t[-1])
            if clock == "uk": t, o0, o1, changed = skypipe_to_utc(t, setting)
            if info is not None: info.update(setting=setting, clock=clock, start_off=o0, end_off=o1, changed=changed, end=logged_end, saved=os.path.getmtime(p))
            return t, a[:, 1]
    return None

def ingest_ukraa():
    files = sorted(glob.glob(UKRAA_DIR + "/**/*.spd", recursive=True))
    T, V, N = [], [], []; rows = []; ST = []
    for p in files:
        i = {}; r = read_spd(p, "uk", i)
        if r is None: rows.append(dict(file=os.path.basename(p), read=False)); continue
        t, v = r
        rows.append(dict(i, file=os.path.basename(p), read=True, first=float(t[0]), last=float(t[-1])))
        v = v.astype(float); ST.append(minute_stats(t, v))
        v[(v <= 0.01) | (v >= 2.46)] = np.nan   # zero = no data, 2.4644 = ADC saturation/spike
        m, x, c = to_minutes(t, v)
        T.append(m); V.append(x); N.append(c)
    T = np.concatenate(T); V = np.concatenate(V); N = np.concatenate(N)
    o = np.argsort(T, kind="stable"); T, V, N = T[o], V[o], N[o]
    u, i = np.unique(T, return_index=True)
    np.savez_compressed(os.path.join(DATA, "UKRAA_DHO23.4.npz"), t=u, v=V[i], n=N[i])
    S = [np.concatenate([x[k] for x in ST]) for k in range(5)]; o = np.argsort(S[0], kind="stable"); S = [x[o] for x in S]
    u2, i = np.unique(S[0], return_index=True); os.makedirs(os.path.join(DATA, "stats"), exist_ok=True)
    np.savez_compressed(os.path.join(DATA, "stats", "UKRAA_DHO23.4_minutes.npz"), t=u2, sd=S[1][i], n=S[2][i], full=S[3][i], total=S[4][i])
    import json
    json.dump(rows, open(os.path.join(DATA, "ukraa_file_clock.json"), "w"))
    print("UKRAA", len(files), "files", len(u), "minutes", from_unix(u[0]*60), from_unix(u[-1]*60))

# ---------------- SuperSID ----------------
def read_ssid(p):
    hdr = {}; rows = []
    with open(p, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("#"):
                mm = re.match(r"#\s*([^=]+?)\s*=\s*(.*)", line.strip())
                if mm: hdr[mm.group(1)] = mm.group(2).strip()
                continue
            rows.append(line)
    if not rows: return None
    if "Stations" in hdr:
        stations = [s.strip() for s in hdr["Stations"].split(",")]
        freqs = [s.strip() for s in hdr.get("Frequencies", "").split(",")]
    else:
        stations = [hdr.get("StationID", os.path.basename(p).split("_")[1])]
        freqs = [hdr.get("Frequency")]
    try:
        ts = np.array([np.datetime64(r[:19].replace(" ", "T")) for r in rows]).astype("datetime64[s]").astype(np.int64).astype(float)
        vals = np.array([[float(x) for x in r.split(",")[1:1+len(stations)]] for r in rows])
    except Exception:
        good = []
        for r in rows:
            try:
                parts = r.split(","); t = np.datetime64(parts[0].strip()[:19].replace(" ", "T"))
                good.append((t.astype("datetime64[s]").astype(np.int64), [float(x) for x in parts[1:1+len(stations)]]))
            except Exception: pass
        if not good: return None
        ts = np.array([g[0] for g in good], float); vals = np.array([g[1] for g in good if len(g[1]) == len(stations)])
        if len(vals) != len(ts): return None
    # guard against corrupted time stamps: keep rows within the file's own day (+-1 day)
    t0 = None
    try: t0 = float(np.datetime64(hdr["UTC_StartTime"].replace(" ", "T")[:19]).astype("datetime64[s]").astype(np.int64))
    except Exception: pass
    if t0 is None:
        mm = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(p))
        t0 = float(np.datetime64(mm.group(1)).astype("datetime64[s]").astype(np.int64)) if mm else None
    if t0 is not None:
        keep = (ts >= t0 - 86400) & (ts <= t0 + 2*86400)
        ts, vals = ts[keep], vals[keep]
    out = []
    for k, (s, f) in enumerate(zip(stations, freqs)):
        c = ssid_canon(s, f)
        if c is None: continue
        v = vals[:, k].copy()
        v[v <= 0] = np.nan
        m, x, n = to_minutes(ts, 10*np.log10(v))
        out.append((c, m, x, hdr.get("UTC_Offset", "?")))
    return out

def ingest_ssid():
    files = sorted(glob.glob(SSID_DIR + "/20*/*_20*.csv"))
    print("SuperSID files", len(files))
    acc = {}; offs = []
    with ProcessPoolExecutor(3) as ex:
        for p, res in zip(files, ex.map(read_ssid, files, chunksize=8)):
            if not res: continue
            for c, m, x, off in res:
                acc.setdefault(c, []).append((m, x))
                if len(m): offs.append((c, int(m[0]//1440), off, os.path.basename(p)))
    for c, lst in acc.items():
        T = np.concatenate([a for a, b in lst]); V = np.concatenate([b for a, b in lst])
        o = np.argsort(T, kind="stable"); T, V = T[o], V[o]
        u, i = np.unique(T, return_index=True)
        np.savez_compressed(os.path.join(DATA, f"SSID_{c}.npz"), t=u, v=V[i])
        print(c, len(u), "min", from_unix(u[0]*60).date(), from_unix(u[-1]*60).date())
    import json
    json.dump(offs, open(os.path.join(DATA, "ssid_file_offsets.json"), "w"))

if __name__ == "__main__":
    what = sys.argv[1:] or ["ukraa", "ssid"]
    if "ukraa" in what: ingest_ukraa()
    if "ssid" in what: ingest_ssid()
