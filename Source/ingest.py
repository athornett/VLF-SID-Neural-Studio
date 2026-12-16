# LRO VLF SID analysis - ingest UKRAA (.spd) and SuperSID (.csv) to 1-minute series  V1.0_151226
import os, glob, re, struct, sys, numpy as np, datetime as dt
from concurrent.futures import ProcessPoolExecutor
from common import *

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

# ---------------- UKRAA / Radio SkyPipe ----------------
def read_spd(p):
    b = open(p, "rb").read()
    start = struct.unpack("<d", b[10:18])[0]
    off = b.find(b"*]]*")
    if off < 0: return None
    off += 4
    for ch in (1, 2, 3, 4):
        rs = 8*(1+ch); n = (len(b)-off)//rs
        if n < 3: return None
        a = np.frombuffer(b[off:off+rs*n], dtype="<f8").reshape(-1, 1+ch)
        t = a[:, 0]
        if np.all(np.diff(t) >= 0) and abs(t[0]-start) < 0.01:
            return t*86400 + DELPHI_OFF, a[:, 1]
    return None

def ingest_ukraa():
    files = sorted(glob.glob(UKRAA_DIR + "/**/*.spd", recursive=True))
    T, V, N = [], [], []
    for p in files:
        r = read_spd(p)
        if r is None: continue
        t, v = r
        v = v.astype(float)
        v[(v <= 0.01) | (v >= 2.46)] = np.nan   # zero = no data, 2.4644 = ADC saturation/spike
        m, x, c = to_minutes(t, v)
        T.append(m); V.append(x); N.append(c)
    T = np.concatenate(T); V = np.concatenate(V); N = np.concatenate(N)
    o = np.argsort(T, kind="stable"); T, V, N = T[o], V[o], N[o]
    u, i = np.unique(T, return_index=True)
    np.savez_compressed(os.path.join(DATA, "UKRAA_DHO23.4.npz"), t=u, v=V[i], n=N[i])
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
    files = sorted(glob.glob(SSID_DIR + "/20*/StMichaels_*.csv"))
    print("SuperSID files", len(files))
    acc = {}; offs = []
    with ProcessPoolExecutor(8) as ex:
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
