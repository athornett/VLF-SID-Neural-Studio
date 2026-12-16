# LRO VLF SID analysis - flare-by-flare response model fitting  V1.0_151226
#
# For each GOES flare and each VLF channel the pre-flare trend (40 min) is fitted with a straight line, and the
# departure d(t) from it is modelled as the ionosphere responding sluggishly to the X-ray forcing:
#     x(t) = log10( F_xrsb(t - delay) / F_pre )          (X-ray forcing, decades above pre-flare level)
#     dy/dt = (x - y) / tau                              (first-order relaxation, "ionospheric sluggishness")
#     d(t)  = k * y(t)                                    (k = channel sensitivity, signal units per decade)
# tau and delay are found on a grid, k by linear least squares.  A SID is "detected" when k is significant
# (|k|/err > 5), the model explains the departure (R2 > 0.5) and the peak departure exceeds 4x the pre-flare noise.
import numpy as np, json, os
from common import *
from goes import load_xrs, load_flares
from series import list_channels, load

TAUS = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 7, 10, 14, 20])
DELAYS = np.arange(0, 7)

class Series:
    def __init__(self, t, v):
        self.t = t; self.v = v
    def window(self, a, b):
        i, j = np.searchsorted(self.t, [a, b+1])
        out = np.full(b-a+1, np.nan); out[self.t[i:j]-a] = self.v[i:j]; return out

def smooth3(x):
    from scipy.ndimage import median_filter
    y = median_filter(np.where(np.isfinite(x), x, np.nanmedian(x)), 3, mode="nearest")
    y[~np.isfinite(x)] = np.nan
    return y

def destep(v, k=8.0):
    """Remove instantaneous level steps (transmitter power/mode switches, receiver gain changes).
    A step is a single-minute change much larger than the typical minute-to-minute change AND
    much larger than the changes either side of it; an ionospheric response is spread over
    several minutes (X-ray rise + sluggishness) and is kept."""
    ok = np.isfinite(v)
    if ok.sum() < 10: return v, 0
    idx = np.where(ok)[0]; x = v[idx]
    d = np.diff(x)
    s = 1.4826*np.median(np.abs(d - np.median(d))) + 1e-12
    nb = np.maximum(np.abs(np.r_[0, d[:-1]]), np.abs(np.r_[d[1:], 0]))
    jump = (np.abs(d) > k*s) & (np.abs(d) > 3*nb)
    d = np.where(jump, 0.0, d)
    out = np.full_like(v, np.nan); out[idx] = x[0] + np.r_[0, np.cumsum(d)]
    return out, int(jump.sum())

def fit_flare(S, X, fl, chan, shift=0):
    """shift (minutes): move the flare in time for the null test (VLF data at shifted time, GOES forcing unchanged)"""
    s = int(fl["start"]//60); p = int(fl["peak"]//60); e = int(fl["end"]//60)
    a = s - 40; b = min(max(e, p + 20), p + 45)
    v = S.window(a + shift, b + shift)
    if np.isfinite(v[:40]).sum() < 25 or np.isfinite(v[40:]).mean() < 0.7: return None
    v = smooth3(v)
    nsteps = 0
    if os.environ.get("VLF_DESTEP"): v, nsteps = destep(v)   # optional: tested, no gain in null-calibrated separation
    tt = np.arange(len(v)); pre = np.isfinite(v[:40])
    c = np.polyfit(tt[:40][pre], v[:40][pre], 1)
    sig = float(np.std(v[:40][pre] - np.polyval(c, tt[:40][pre]))) + 1e-12
    F = X.window(a - 10, b)
    if np.isfinite(F).mean() < 0.8: return None
    F = np.interp(np.arange(len(F)), np.where(np.isfinite(F))[0], F[np.isfinite(F)])
    Fpre = max(np.nanmin(F[:50]), 1e-9)
    xf = np.clip(np.log10(F/Fpre), 0, None)
    from fastcore import fit_response     # C++ (vlfsid_core) when available, numpy otherwise
    fr = fit_response(v, xf, 10, TAUS, int(DELAYS[-1]), t_ref=40)
    if fr is None: return None
    k, tau, dl, ss, kerr, frac, a0, b0, y = fr
    amp = float(k*np.max(y))                                   # model peak change (signal units, signed)
    resid = v - (a0 + b0*(tt - 40)/60.0)                         # departure from the fitted trend
    win = resid[40:]
    j = int(np.nanargmax(np.abs(win))) if np.isfinite(win).any() else 0
    tx = chan_tx_of(chan)
    mid = gc_point(RX, TX[tx][:2], 0.5)
    pk = fl["peak"] + shift*60
    chi_mid = float(solar_zenith(pk, *mid))
    chi_rx = float(solar_zenith(pk, *RX)); chi_tx = float(solar_zenith(pk, *TX[tx][:2]))
    return dict(chan=chan, flare_id=fl["id"], sat=fl["sat"], peak=fl["peak"], cls=fl["cls"], peak_flux=fl["peak_flux"],
                bkg=fl["bkg"], Fpre=float(Fpre), dlogF=float(np.log10(max(fl["peak_flux"], 1e-9)/Fpre)),
                k=float(k), kerr=float(kerr), snr=float(abs(k)/max(kerr, 1e-12)), tau=float(tau), delay=int(dl),
                frac=float(frac), sigma=sig, amp=amp, amp_sig=float(abs(amp)/sig), dA=float(win[j]),
                t_ext_lag=int(s + j - p), t_model_peak_lag=int(a + int(np.argmax(np.abs(y))) - p),
                slope=float(b0), chi_mid=chi_mid, chi_rx=chi_rx, chi_tx=chi_tx,
                chi_max=max(chi_rx, chi_tx, chi_mid), shift=shift, nsteps=nsteps)

def chan_tx_of(chan): return chan.split("_", 1)[1]

def run(channels=None, min_flux=5e-7, null=False):
    xt, xb, xa = load_xrs()
    X = Series(xt, xb)
    flares = [f for f in load_flares() if f["peak_flux"] >= min_flux]
    pk = np.array([f["peak"] for f in flares]); fx = np.array([f["peak_flux"] for f in flares])
    chans = channels or list(list_channels())
    rows = []
    for ch in chans:
        t, v = load(ch); S = Series(t, v)
        tx = chan_tx_of(ch)
        lo, hi = t[0]*60, t[-1]*60
        n0 = len(rows)
        for i, fl in enumerate(flares):
            if not (lo < fl["peak"] < hi): continue
            mid = gc_point(RX, TX[tx][:2], 0.5)
            if solar_zenith(fl["peak"], *mid) > 100: continue   # night path: skip (record only day/twilight)
            r = fit_flare(S, X, fl, ch, shift=(2880 if (i % 2) else -2880) if null else 0)
            if r is None: continue
            # contamination: a bigger flare peaking in the 60 min before this one's start
            near = (pk > fl["start"] - 3600) & (pk < fl["start"]) & (fx >= fl["peak_flux"])
            r["contaminated"] = bool(near.any())
            rows.append(r)
        print(ch, len(rows)-n0, "flares fitted", flush=True)
    json.dump(rows, open(os.path.join(OUT, ("flare_responses_null" if null else "flare_responses") + os.environ.get("VLF_TAG", "") + ".json"), "w"))
    return rows

if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if a != "--null"]
    run(args or None, null="--null" in sys.argv)
