# LRO VLF SID analysis - digitise Spectrum Lab hourly plot images of the 134 cm loop (LRO-SIDS5)  V1.0_151226
#
# The 'plotDDMMYY-HHMM.jpg' images are Spectrum Lab watch-window charts: 5 coloured traces on a grey field,
# y = signal level 0..100, x = time at 6 px per minute, a solid white vertical line on each whole hour.
# Calibration is found from each image itself:
#   * plot area left/right edges = full-height white columns at the extremes;
#   * hour lines = full-height white columns in between (time anchor: the last whole hour before the file
#     time that is consistent with the right-hand edge);
#   * y axis: bottom white row = 0.0; the dashed horizontal grid lines (every 10 units) give px per unit.
# Each trace is extracted by nearest-colour classification; per pixel column the median row of the pixels of
# that colour gives the value.  Columns where a trace is hidden under another one are left empty.
import os, re, glob, numpy as np, datetime as dt
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from common import *

TRACES = {   # Spectrum Lab legend colours
    "HWU18.3":  (255, 255, 0),    # 18k3 yellow
    "GQD19.6":  (0, 128, 0),      # 19k6 green
    "ICV20.27": (0, 255, 255),    # 20k27 cyan
    "FTA20.9":  (128, 0, 0),      # 20k9 dark red
    "DHO23.4":  (255, 0, 255),    # 23k4 magenta
}
PX_PER_MIN = 6.0

def calibrate(a):
    H, W, _ = a.shape
    white = (a[..., 0] > 225) & (a[..., 1] > 225) & (a[..., 2] > 225)
    body = slice(int(0.06*H), int(0.75*H))
    colfrac = white[body].mean(0)
    full = np.where(colfrac > 0.8)[0]
    if len(full) < 2: return None
    x0, x1 = full[0], full[-1]
    # merge adjacent columns
    groups = np.split(full, np.where(np.diff(full) > 2)[0]+1)
    hours = [int(np.round(g.mean())) for g in groups if g.mean() > x0+3 and g.mean() < x1-3]
    rowfrac = white[:, x0+2:x1-2].mean(1)
    rows = np.where(rowfrac > 0.35)[0]
    rows = rows[(rows > 3) & (rows < int(0.9*H))]
    if len(rows) < 3: return None
    y0 = rows.max()
    # grid spacing: most common difference between successive gridline rows
    rr = np.unique(np.round(rows))
    diffs = np.diff(rr); diffs = diffs[diffs > 4]
    if not len(diffs): return None
    sp = np.median(diffs)
    # dashed grid lines are every 10 units on the 0..100 scale when there are ~5-10 of them; every 5 if ~20
    unit = 10.0 if (y0 / sp) < 14 else 5.0
    return dict(x0=x0, x1=x1, hours=hours, y0=y0, ppu=sp/unit)

def classify(a):
    """JPEG blends 1-px traces with the grey field: model each pixel as bg + alpha*(trace - bg) and pick the
       trace with the smallest residual.  Returns names, index map, residual and alpha."""
    # Classify by chroma direction (pixel minus its own grey level), which survives JPEG blending and the
    # darkening of thin lines.  Returns names, index map, 'residual' (1 - cosine) and chroma magnitude.
    names = list(TRACES); cols = np.array([TRACES[n] for n in names], float)
    ref = cols - cols.mean(1, keepdims=True); ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    p = a.astype(float)
    ch = p - p.mean(-1, keepdims=True)
    mag = np.linalg.norm(ch, axis=-1)
    cos = (ch @ ref.T) / np.maximum(mag, 1e-6)[..., None]
    k = cos.argmax(-1)
    return names, k, 1 - cos.max(-1), mag

def digitise(path):
    m = re.search(r"plot(\d{2})(\d{2})(\d{2})-(\d{2})(\d{2})", os.path.basename(path))
    if not m: return None
    ft = dt.datetime(2000+int(m.group(3)), int(m.group(2)), int(m.group(1)), int(m.group(4)), int(m.group(5)))
    try:
        a = np.asarray(Image.open(path).convert("RGB"))
    except Exception:
        return None
    c = calibrate(a)
    if c is None or not c["hours"]: return None
    # time of right edge ~ file time.  The hour line nearest (x1 - 60*6 px) ... choose the whole hour H such that
    # right-edge time = H + (x1 - xh)/6 min is closest to file time.
    xh = c["hours"][-1]
    t_right_rel = (c["x1"] - xh)/PX_PER_MIN
    cands = [ft.replace(minute=0) - dt.timedelta(hours=h) for h in range(-1, 4)]
    best = min(cands, key=lambda H: abs((H + dt.timedelta(minutes=t_right_rel) - ft).total_seconds()))
    t_hour = unix(best)
    names, k, res, mag = classify(a[:, c["x0"]+2:c["x1"]-1])
    ok = (res < 0.12) & (mag > 28)
    out = {}
    ys = np.arange(a.shape[0])[:, None]
    for i, n in enumerate(names):
        mask = ok & (k == i)
        mask[: max(0, int(c["y0"] - 101*c["ppu"]))] = False
        mask[int(c["y0"])+2:] = False
        cnt = mask.sum(0)
        with np.errstate(all="ignore"):
            yc = (mask*ys).sum(0) / cnt
        yc[cnt == 0] = np.nan
        val = (c["y0"] - yc) / c["ppu"]
        xs = np.arange(c["x0"]+2, c["x1"]-1)
        tt = t_hour + (xs - xh)/PX_PER_MIN*60
        out[n] = (tt, val)
    return out

def run(limit=None):
    files = sorted(glob.glob(LOOP_DIR + "/Plots/plot*.jpg"))[:limit]
    acc = {n: ([], []) for n in TRACES}
    with ProcessPoolExecutor(6) as ex:
        for res in ex.map(digitise, files, chunksize=16):
            if not res: continue
            for n, (tt, v) in res.items():
                acc[n][0].append(tt); acc[n][1].append(v)
    for n, (T, V) in acc.items():
        if not T: continue
        T = np.concatenate(T); V = np.concatenate(V)
        mins = np.floor(T/60).astype(np.int64)
        ok = np.isfinite(V)
        mins, V = mins[ok], V[ok]
        o = np.lexsort((V, mins)); mins, V = mins[o], V[o]
        u, idx, cnt = np.unique(mins, return_index=True, return_counts=True)
        med = V[idx + cnt//2]
        np.savez_compressed(os.path.join(DATA, f"LOOP_{n}.npz"), t=u, v=med.astype(np.float32), n=cnt)
        print(n, len(u), "minutes", from_unix(u[0]*60), from_unix(u[-1]*60))

if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv) > 1 else None)
