# LRO VLF SID analysis - day-by-day data quality screen  V1.0_151226
#
# A real VLF carrier varies smoothly from minute to minute (lag-1 autocorrelation of 1-minute data ~0.95-1.0); a
# receiver that records only noise (no carrier, antenna or sound-card fault) gives ~0.3-0.6; a dead receiver gives a
# flat line.  A day is used only if it has >= 10 h of data, lag-1 autocorrelation >= 0.85 and a non-trivial spread.
import numpy as np, json, os
from common import *
from series import list_channels, chan_rx

def day_quality(t, v):
    d = t//1440; out = {}
    for day in np.unique(d):
        k = d == day; x = v[k].astype(float); tt = t[k]
        if len(x) < 600: out[int(day)] = (False, len(x), np.nan, np.nan); continue
        cont = np.diff(tt) == 1
        a, b = x[:-1][cont], x[1:][cont]
        ac = np.corrcoef(a, b)[0, 1] if len(a) > 100 and a.std() > 0 and b.std() > 0 else 0.0
        spread = np.percentile(x, 95) - np.percentile(x, 5)
        out[int(day)] = (bool(ac >= 0.85 and spread > 1e-3), len(x), float(ac), float(spread))
    return out

if __name__ == "__main__":
    Q = {}
    for ch, p in list_channels().items():
        z = np.load(p); q = day_quality(z["t"], z["v"])
        Q[ch] = {str(k): v for k, v in q.items()}
        g = sum(v[0] for v in q.values())
        print(f"{ch}: {g}/{len(q)} days pass", flush=True)
    json.dump(Q, open(os.path.join(DATA, "day_quality.json"), "w"))
