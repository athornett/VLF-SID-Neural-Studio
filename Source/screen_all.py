# LRO VLF SID analysis - run the bad-data screen on every channel and day  V1.4_251226
# Writes data/screen/<channel>.npz (good minutes, reasons, sudden steps, the days that count as recorded) and
# out/screen_summary.json (hours left out per year and reason).  The daily break of DHO38 is placed in UTC, so the screen of
# the SuperSID and the loop runs on corrected times and is stored on the times as logged.  Run silent.py first (it writes spells.py).
# Usage: python screen_all.py [channels]     (three channels at a time)
import json, os, sys, numpy as np
from common import *
from series import list_channels, chan_tx, MIN_GOOD
from quality import day_quality
from screen import screen
from spells import known_spells

def one(name):
    z = np.load(list_channels()[name]); t = z["t"].astype(np.int64); v = z["v"].astype(float); u = t.copy()
    fx = json.load(open(os.path.join(DATA, "clock_fix.json"))).get(name, [])
    for a, b, s in fx: i, j = np.searchsorted(t, [a, b + 1]); u[i:j] = t[i:j] + int(s)
    o = np.argsort(u, kind="stable"); uu, i = np.unique(u[o], return_index=True); pick = o[i]; vv = v[pick]            # corrected time -> index into t
    p = os.path.join(DATA, "stats", name + "_minutes.npz"); st = None
    if os.path.exists(p): q = np.load(p); st = (q["t"], q["full"], q["total"])
    g, r, (sm, sz) = screen(uu, vv, chan_tx(name), st, known_spells(name, RX))
    good = np.zeros(len(t), bool); good[pick] = g; m = {k: np.zeros(len(t), bool) for k in r}
    for k in r: m[k][pick] = r[k]
    q = day_quality(t[good], v[good]); days = np.array(sorted(d for d, x in q.items() if x[0] and x[1] >= MIN_GOOD), np.int64)
    back = dict(zip(uu.tolist(), pick.tolist())); si = np.array([back.get(int(x), -1) for x in sm]); k = si >= 0
    os.makedirs(os.path.join(DATA, "screen"), exist_ok=True)
    np.savez_compressed(os.path.join(DATA, "screen", name + ".npz"), good=good, days=days, step_t=t[si[k]], step_v=sz[k], **m)
    y = (1970 + t/525960).astype(int); q0 = json.load(open(os.path.join(DATA, "day_quality.json")))[name]; old = np.array([int(a) for a, x in q0.items() if x[0]])
    out = {int(Y): dict(recorded=float((y == Y).sum()/60), **{a: float((m[a] & (y == Y)).sum()/60) for a in m}, days_before=int(((1970 + old*1440/525960).astype(int) == Y).sum()), days_now=int(((1970 + days*1440/525960).astype(int) == Y).sum()),
                       steps=int(((1970 + t[si[k]]/525960).astype(int) == Y).sum())) for Y in np.unique(y)}
    print(name, " ".join("%d: %d->%d days, flat %d h, full %d h, off %d h, silent %d h, second source %d h, %d steps;" % (Y, a["days_before"], a["days_now"], a["flat"], a["full"], a["off"], a["silent"], a["second"], a["steps"]) for Y, a in out.items()), flush=True)
    return out

if __name__ == "__main__":
    names = sys.argv[1:] or list(list_channels()); p = os.path.join(OUT, "screen_summary.json"); R = json.load(open(p)) if os.path.exists(p) else {}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:
        for n, x in zip(names, ex.map(one, names)): R[n] = x
    json.dump(R, open(p, "w"), indent=1)
