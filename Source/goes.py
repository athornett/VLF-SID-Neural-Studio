# LRO VLF SID analysis - GOES XRS 1-min fluxes and flare list  V1.0_151226
import glob, os, numpy as np, h5py, json
from common import *

G = os.path.join(DATA, "goes")
J2000 = 946728000.0   # 2000-01-01 12:00:00 UTC in unix seconds

NGDC = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes"
NCEI15 = "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/goes15"

def goes_urls(years):
    """NOAA NCEI science-quality GOES XRS files for the given years: 1-min averages (yearly files) and the flare
    summaries.  GOES-15 for 2010-2019, GOES-16 (2017 - Apr 2025), GOES-18 (2022 on) and GOES-19 (2025 on)."""
    urls = []
    ys = sorted(set(int(y) for y in years))
    for y in ys:
        if 2010 <= y <= 2019:
            urls.append(f"{NCEI15}/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g15_y{y}_v2-2-1.nc")
        if 2017 <= y <= 2025:
            urls.append(f"{NGDC}/goes16/l2/data/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g16_y{y}_v2-2-2.nc")
        if y >= 2022:
            urls.append(f"{NGDC}/goes18/l2/data/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g18_y{y}_v2-2-2.nc")
        if y >= 2025:
            urls.append(f"{NGDC}/goes19/l2/data/xrsf-l2-avg1m_science/sci_xrsf-l2-avg1m_g19_y{y}_v2-2-2.nc")
    return urls

def flsum_urls():
    """the whole-mission flare summary files: their names carry the end date, so they are found from the listing"""
    import re, urllib.request
    out = [f"{NCEI15}/xrsf-l2-flsum_science/sci_xrsf-l2-flsum_g15_s20100407_e20200304_v2-3-0.nc"]
    for g in ("goes16", "goes18", "goes19"):
        base = f"{NGDC}/{g}/l2/data/xrsf-l2-flsum_science/"
        try:
            html = urllib.request.urlopen(base, timeout=30).read().decode("utf-8", "replace")
            names = sorted(set(re.findall(r'href="(sci_xrsf-l2-flsum_g\d+_s\d+_e\d+_v[\d-]+\.nc)"', html)))
            if names: out.append(base + names[-1])
        except Exception:
            pass
    return out

def download(urls, folder, progress=None, overwrite=False):
    """download into folder (skips files already there); progress(done, total, name)"""
    import urllib.request, shutil
    os.makedirs(folder, exist_ok=True); got = []
    for i, u in enumerate(urls):
        fn = os.path.join(folder, u.rsplit("/", 1)[1])
        if progress: progress(i, len(urls), os.path.basename(fn))
        if os.path.exists(fn) and not overwrite: got.append(fn); continue
        tmp = fn + ".part"
        try:
            with urllib.request.urlopen(u, timeout=120) as r, open(tmp, "wb") as fh: shutil.copyfileobj(r, fh, 1 << 20)
            os.replace(tmp, fn); got.append(fn)
        except Exception as e:
            if os.path.exists(tmp): os.remove(tmp)
            print("GOES download failed:", u, e, flush=True)
    if progress: progress(len(urls), len(urls), "")
    return got

def _load_avg(f):
    h = h5py.File(f)
    t = h["time"][:] + J2000
    b = h["xrsb_flux"][:].astype(float); a = h["xrsa_flux"][:].astype(float)
    fb = h["xrsb_flag"][:]; fa = h["xrsa_flag"][:]
    b[(fb != 0) | ~(b > 0)] = np.nan; a[(fa != 0) | ~(a > 0)] = np.nan
    return np.round(t/60).astype(np.int64), b, a

def build_xrs():
    """1-minute XRS-B / XRS-A on a minute grid. Priority: g15 (2012-16); g16 then g18 then g19 (2023-26)."""
    pri = {"g15": 0, "g16": 1, "g18": 2, "g19": 3}
    files = sorted(glob.glob(G + "/sci_xrsf-l2-avg1m_*_y*.nc"), key=lambda f: pri[os.path.basename(f).split("_")[2]])
    M, Bs, As, Ss = [], [], [], []
    for f in files:
        sat = os.path.basename(f).split("_")[2]
        m, b, a = _load_avg(f)
        ok = np.isfinite(b)
        M.append(m[ok]); Bs.append(b[ok]); As.append(a[ok]); Ss.append(np.full(ok.sum(), pri[sat], np.int8))
    M = np.concatenate(M); Bs = np.concatenate(Bs); As = np.concatenate(As); Ss = np.concatenate(Ss)
    T, i = np.unique(M, return_index=True)       # first occurrence = highest-priority satellite
    B, A, S = Bs[i], As[i], Ss[i]
    np.savez_compressed(os.path.join(DATA, "goes_xrs_1m.npz"), t=T, b=B, a=A, sat=S)
    print("XRS minutes", len(T))

def build_flares():
    rows = []
    for f in sorted(glob.glob(G + "/sci_xrsf-l2-flsum_*.nc")):
        sat = os.path.basename(f).split("_")[2]
        h = h5py.File(f)
        t = h["time"][:] + J2000
        st = np.array([s.decode() if isinstance(s, bytes) else s for s in h["status"][:]])
        cl = np.array([s.decode() if isinstance(s, bytes) else s for s in h["flare_class"][:]])
        fid = h["flare_id"][:]; flux = h["xrsb_flux"][:]; bkg = h["background_flux"][:]
        for k in np.unique(fid):
            i = np.where(fid == k)[0]
            d = {s: j for j, s in zip(i, st[i])}
            if "EVENT_PEAK" not in d: continue
            p = d["EVENT_PEAK"]
            rows.append(dict(sat=sat, id=int(k), start=float(t[d.get("EVENT_START", p)]), peak=float(t[p]),
                             end=float(t[d["EVENT_END"]]) if "EVENT_END" in d else float(t[p]) + 1800,
                             peak_flux=float(flux[p]), bkg=float(bkg[p]), cls=str(cl[p]).strip()))
    # de-duplicate between satellites: keep first (by priority) flare whose peak is within 3 min
    pri = {"g15": 0, "g16": 1, "g18": 2, "g19": 3}
    rows.sort(key=lambda r: (pri[r["sat"]], r["peak"]))
    kept = []; peaks = []
    for r in rows:
        if peaks:
            j = np.searchsorted(peaks, r["peak"])
            near = [peaks[x] for x in (j-1, j) if 0 <= x < len(peaks)]
            if any(abs(n - r["peak"]) < 300 for n in near): continue
        kept.append(r); peaks.insert(int(np.searchsorted(peaks, r["peak"])), r["peak"])
    kept.sort(key=lambda r: r["peak"])
    json.dump(kept, open(os.path.join(DATA, "goes_flares.json"), "w"))
    print("flares", len(kept))

def load_xrs():
    z = np.load(os.path.join(DATA, "goes_xrs_1m.npz")); return z["t"], z["b"], z["a"]
def load_flares():
    return json.load(open(os.path.join(DATA, "goes_flares.json")))

def cls_to_flux(c):
    return {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[c[0]] * float(c[1:] or 1)
def flux_to_cls(f):
    for L, v in (("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7), ("A", 1e-8)):
        if f >= v: return f"{L}{f/v:.1f}"
    return "A0"

if __name__ == "__main__":
    build_xrs(); build_flares()
