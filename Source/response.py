# LRO VLF SID analysis - flare-by-flare response model fitting  V1.4_251226
#
# For each GOES flare and each VLF channel the pre-flare trend (40 min) is fitted with a straight line, and the
# departure d(t) from it is modelled as the ionosphere responding sluggishly to the X-ray forcing:
#     x(t) = log10( F_xrsb(t - delay) / F_pre )          (X-ray forcing, decades above pre-flare level)
#     dy/dt = (x - y) / tau                              (first-order relaxation, "ionospheric sluggishness")
#     d(t)  = k * y(t)                                    (k = channel sensitivity, signal units per decade)
# tau and delay are found on a grid, k by linear least squares.
#
# V1.3: a flare is counted only if the channel could have shown it, and a SID must be more than the day's ordinary changes:
#  - minutes with a dead receiver, a full-scale recorder or a silent transmitter are left out (screen.py); a flare without
#    enough good minutes is not counted at all;
#  - a response that is not at least twice as large as the sudden steps (a switching transmitter or receiver) before and after
#    the flare's own rise is no SID;
#  - the same response is looked for at the same minutes on the 7 days before and after.  nz = how far the flare day stands
#    out from those days, in units of their scatter.  Dawn and dusk dips come back every day, so their nz is small.
# The same fits at fake flare times (+-2 days) give the false-alarm rate (calibrate.py).
import numpy as np, json, os
from common import *
from goes import load_xrs, load_flares
from series import list_channels, load

TAUS = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 14, 20])
DELAYS = np.arange(0, 7)
NEAR = np.array([-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7])          # the neighbouring days
MIN_NEAR = 5

class Series:
    def __init__(self, t, v):
        self.t = t; self.v = v
    def window(self, a, b):
        i, j = np.searchsorted(self.t, [a, b+1])
        out = np.full(b-a+1, np.nan); out[self.t[i:j]-a] = self.v[i:j]; return out

class Dense:
    """a channel on a minute grid: bad minutes are nan; steps = (minutes, sizes) of its sudden steps"""
    def __init__(self, t, v, steps=None):
        t = np.asarray(t, np.int64); self.t0 = int(t[0]); self.t1 = int(t[-1]); self.a = np.full(self.t1 - self.t0 + 1, np.nan, np.float32); self.a[t - self.t0] = v
        self.sm, self.ss = steps if steps is not None else (np.zeros(0, np.int64), np.zeros(0))
    def windows(self, a, n, days):
        """n minutes from minute a, on each of the given days (offsets) -> days x n"""
        out = np.full((len(days), n), np.nan)
        for i, d in enumerate(days):
            j = a + int(d)*1440 - self.t0; p, q = max(j, 0), min(j + n, len(self.a))
            if q > p: out[i, p-j: q-j] = self.a[p:q]
        return out

def smooth3(x):
    from scipy.ndimage import median_filter
    y = median_filter(np.where(np.isfinite(x), x, np.nanmedian(x)), 3, mode="nearest")
    y[~np.isfinite(x)] = np.nan
    return y

def smooth3_rows(V):
    """smooth3 for every row at once"""
    k = np.isfinite(V)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore", RuntimeWarning); m = np.nanmedian(V, 1, keepdims=True)
    F = np.where(k, V, np.where(np.isfinite(m), m, 0.0)); P = np.concatenate([F[:, :1], F, F[:, -1:]], 1)
    a, b, c = P[:, :-2], P[:, 1:-1], P[:, 2:]
    y = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c)); return np.where(k, y, np.nan)

def forcing(X, fl):
    """everything about one flare that does not depend on the channel: its window and the candidate responses y(t) for every
    delay and tau (rows of Y).  None if the X-ray data are missing"""
    from scipy.signal import lfilter
    s = int(fl["start"]//60); p = int(fl["peak"]//60); e = int(fl["end"]//60); a = s - 40; b = min(max(e, p + 20), p + 45); n = b - a + 1
    F = X.window(a - 10, b)
    if np.isfinite(F).mean() < 0.8: return None
    F = np.interp(np.arange(len(F)), np.where(np.isfinite(F))[0], F[np.isfinite(F)]); Fpre = max(np.nanmin(F[:50]), 1e-9)
    xf = np.clip(np.log10(F/Fpre), 0, None); X7 = np.array([xf[10-d: 10-d+n] for d in DELAYS]); Y = []
    for tau in TAUS: al = 1 - np.exp(-1/tau); Y.append(lfilter([al], [1, -(1-al)], X7, axis=1))
    Y = np.array(Y).transpose(1, 0, 2).reshape(-1, n)                          # delay by delay, tau by tau
    u = (np.arange(n) - 40)/60.0
    return dict(a=a, b=b, n=n, s=s, p=p, Fpre=float(Fpre), Y=Y, u=u, Y2=Y*Y, uY=u*Y, U=np.c_[np.ones(n), u, u*u], top=Y.max(1))

def solve(V, G, cand=None):
    """least squares v = a + b*u + k*y for every row of V and every candidate y (or one candidate for all rows).
    -> k, ss, kerr2 (variance factor), a, b, ss0 (straight line only), n"""
    M = np.isfinite(V).astype(float); W = np.where(M > 0, V, 0.0); mu = W.sum(1)/np.maximum(M.sum(1), 1); W = (W - mu[:, None])*M
    Y, Y2, uY = (G["Y"], G["Y2"], G["uY"]) if cand is None else (G["Y"][cand:cand+1], G["Y2"][cand:cand+1], G["uY"][cand:cand+1])
    n, su, suu = (M @ G["U"]).T; sv = W.sum(1); suv = W @ G["u"]; svv = (W*W).sum(1)
    det = n*suu - su*su; det = np.where(det > 1e-9, det, np.nan)
    b0 = (n*suv - su*sv)/det; a0 = (sv - b0*su)/n; ss0 = svv - a0*sv - b0*suv                          # straight line
    sy, syy, suy, svy = M @ Y.T, M @ Y2.T, M @ uY.T, W @ Y.T
    # y with its straight line taken out
    q = lambda z: z[:, None]; by = (q(n)*suy - q(su)*sy)/q(det); ay = (sy - by*q(su))/q(n)
    ryy = syy - ay*sy - by*suy; rvy = svy - q(a0)*sy - q(b0)*suy
    with np.errstate(all="ignore"): k = np.where(ryy > 1e-12*np.maximum(syy, 1e-30), rvy/ryy, np.nan); ss = q(ss0) - k*rvy
    return k, ss, 1/ryy, q(a0) - k*ay + q(mu), q(b0) - k*by, ss0, n

def fit_flare_days(ch, G, fl, chan, shift_days=0, near=True, rx=None):
    """the fit of one flare in one channel (a Dense), at the flare or at a fake time shift_days later; rx: the receiver's site"""
    rx = rx or RX
    days = np.array([shift_days] + ([d + shift_days for d in NEAR] if near else [])); V = ch.windows(G["a"], G["n"], days)
    pre, post = np.isfinite(V[:, :40]).sum(1), np.isfinite(V[:, 40:]).mean(1); ok = (pre >= 25) & (post >= 0.7)
    if not ok[0]: return None
    V = smooth3_rows(V); k, ss, var, a0, b0, ss0, n = solve(V[:1], G); ss1 = np.where(np.isfinite(ss[0]), ss[0], np.inf); c = int(np.argmin(ss1))
    if not np.isfinite(ss1[c]): return None
    k, ss, var, a0, b0, ss0, n = float(k[0, c]), max(float(ss[0, c]), 0.0), float(var[0, c]), float(a0[0, c]), float(b0[0, c]), float(ss0[0]), int(n[0])
    dl, tau = divmod(c, len(TAUS)); tau = float(TAUS[tau]); dl = int(DELAYS[dl]); y = G["Y"][c]; kerr = float(np.sqrt(max(ss/max(n - 4, 1)*var, 0)))
    v = V[0]; tt = np.arange(G["n"]); pr = np.isfinite(v[:40]); q = np.polyfit(tt[:40][pr], v[:40][pr], 1); sig = float(np.std(v[:40][pr] - np.polyval(q, tt[:40][pr]))) + 1e-12
    amp = float(k*y.max()); win = (v - (a0 + b0*(tt - 40)/60.0))[40:]; j = int(np.nanargmax(np.abs(win))) if np.isfinite(win).any() else 0
    # the same response on the neighbouring days
    nz = np.nan; nn = 0; nm = np.nan
    if near and ok[1:].sum() >= MIN_NEAR:
        kk = solve(V[1:][ok[1:]], G, c)[0][:, 0]; kk = kk[np.isfinite(kk)]; nn = len(kk)
        if nn >= MIN_NEAR: A = kk*y.max(); nm = float(np.median(A)); nz = float(abs(amp - nm)/max(1.4826*np.median(np.abs(A - nm)), 1e-3*abs(amp), 1e-12))
    # sudden steps in the window
    off = shift_days*1440; i, e = np.searchsorted(ch.sm, [G["a"] + off, G["b"] + off + 1]); sm, sz = ch.sm[i:e] - off, np.abs(ch.ss[i:e])
    out = (sm < G["s"] - 1) | (sm > G["p"] + 4); step = float(sz[out].max()) if out.any() else 0.0
    tx = chan_tx_of(chan); mid = gc_point(rx, TX[tx][:2], 0.5); pk = fl["peak"] + off*60
    chi = [float(solar_zenith(pk, *mid)), float(solar_zenith(pk, *rx)), float(solar_zenith(pk, *TX[tx][:2]))]
    return dict(chan=chan, flare_id=fl["id"], sat=fl["sat"], peak=fl["peak"], cls=fl["cls"], peak_flux=fl["peak_flux"], bkg=fl["bkg"], Fpre=G["Fpre"],
                dlogF=float(np.log10(max(fl["peak_flux"], 1e-9)/G["Fpre"])), k=k, kerr=kerr, snr=float(abs(k)/max(kerr, 1e-12)), tau=tau, delay=dl,
                frac=float(1 - ss/ss0) if ss0 > 0 else 0.0, sigma=sig, amp=amp, amp_sig=float(abs(amp)/sig), dA=float(win[j]), t_ext_lag=int(G["s"] + j - G["p"]),
                t_model_peak_lag=int(G["a"] + int(np.argmax(np.abs(y))) - G["p"]), slope=b0, chi_mid=chi[0], chi_rx=chi[1], chi_tx=chi[2], chi_max=max(chi), shift=off,
                nz=nz, near_n=nn, near_med=nm, step=step, spoiled=bool(step >= 0.5*abs(amp)))

def fit_flare(S, X, fl, chan, shift=0):
    """one flare without the neighbouring days (kept for scripts of V1.0-V1.2)"""
    G = forcing(X, fl)
    if G is None or shift % 1440: return None
    return fit_flare_days(S if isinstance(S, Dense) else Dense(S.t, S.v), G, fl, chan, shift//1440, near=False)

def passes(r, th):
    """is this response a SID by the thresholds th?  (one that sudden steps could have made never is)"""
    return bool(r["snr"] >= th["snr"] and r["amp_sig"] >= th["amp_sig"] and r["frac"] >= th["frac"]
                and th["lag"][0] <= r["t_model_peak_lag"] <= th["lag"][1] and not r.get("spoiled", False) and ("nz" not in th or r.get("nz", np.nan) >= th["nz"]))

def usable(r):
    """was this flare judged?  The whole path sunlit, no bigger flare in the hour before, enough neighbouring days to compare"""
    return bool(r["chi_max"] < 90 and not r["contaminated"] and np.isfinite(r["snr"]) and ("nz" not in r or np.isfinite(r["nz"])))

def chan_tx_of(chan): return chan.split("_", 1)[1]

def contaminated(fl, pk, fx):
    """a bigger flare peaked in the 60 min before this one's start"""
    return bool(((pk > fl["start"] - 3600) & (pk < fl["start"]) & (fx >= fl["peak_flux"])).any())

def fit_channels(chans, flares, X, rx=None, chi_limit=100, null=False, near=True, progress=None):
    """chans: {name: Dense}.  All flares in all channels; null=True: at fake times, 2 days earlier or later in turn"""
    rows = []; pk = np.array([f["peak"] for f in flares]); fx = np.array([f["peak_flux"] for f in flares]); rx = rx or RX
    mids = {c: gc_point(rx, TX[chan_tx_of(c)][:2], 0.5) for c in chans}
    Z = {c: solar_zenith(pk, *m) for c, m in mids.items()} if len(pk) else {}
    for i, fl in enumerate(flares):
        G = None; cont = None; sh = (2 if (i % 2) else -2) if null else 0
        for c, ch in chans.items():
            if Z[c][i] > chi_limit or not (ch.t0*60 < fl["peak"] < ch.t1*60): continue
            if G is None:
                G = forcing(X, fl)
                if G is None: break
                cont = contaminated(fl, pk, fx)
            r = fit_flare_days(ch, G, fl, c, sh, near, rx)
            if r is None: continue
            r["contaminated"] = cont; rows.append(r)
        if progress and i % 500 == 0: progress(i, len(flares), "")
    return rows

def run(channels=None, min_flux=5e-7, null=False, clean=True):
    """clean=False: V1.2's data (no screen) for the step-by-step comparison"""
    xt, xb, xa = load_xrs(); X = Series(xt, xb); flares = [f for f in load_flares() if f["peak_flux"] >= min_flux]; D = {}
    for ch in channels or list(list_channels()):
        t, v, st = load(ch, steps=True) if clean else (*load(ch, screened=False), None); D[ch] = Dense(t, v, st); print(ch, len(t), "minutes", flush=True)
    order = {c: i for i, c in enumerate(D)}; rows = fit_channels(D, flares, X, null=null, progress=lambda a, b, s: print("%d of %d flares" % (a, b), flush=True) if a % 10000 == 0 else None)
    rows.sort(key=lambda r: (order[r["chan"]], r["peak"]))
    json.dump(rows, open(os.path.join(OUT, ("flare_responses_null" if null else "flare_responses") + os.environ.get("VLF_TAG", "") + ".json"), "w"))
    for c in D: print(c, sum(r["chan"] == c for r in rows), "flares fitted", flush=True)
    return rows

if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run(args or None, null="--null" in sys.argv, clean="--raw" not in sys.argv)
