# LRO VLF SID analysis - training windows for the SID network, labelled by GOES  V1.0_151226
#
# Positives: GOES flares that at least triple the X-ray flux (dlogF >= 0.5) while the path midpoint is sunlit
#            (chi < 85 deg); window onset = flare start + random jitter of -4..+4 min. Label 1, target log10 peak flux.
# Negatives: random minutes with no flare (dlogF >= 0.15) starting within +-40 min; 75% by day, 25% by night;
#            plus flares on dark paths (a flare cannot make a SID on an unlit path). Label 0.
# Split by calendar month: months with (12*year + month) % 5 == 0 are held out as the test set.
import numpy as np, os, json
from common import *
from series import list_channels, load, chan_rx, chan_tx
from goes import load_flares
import vlfsid_model as VM

def noise_floor(t, v):
    d = np.diff(v)[np.diff(t) == 1]
    return float(np.nanpercentile(np.abs(d), 50))*0.5 + 1e-6

def build_windows(channels, flares, rx=RX, out=None, seed=1, neg_per_pos=3, progress=None, log=print, pos_dlog=0.5, pos_chi=85, xrs=None):
    """channels: {name: (minutes, values)} -> labelled training windows (dict of arrays; saved to `out` if given).
    xrs = (minutes, XRS-B flux): random 'no SID' windows are taken where the X-ray flux rises by less than 1.4x
    (0.15 decades) from 40 min before to 80 min after the window's reference minute."""
    rng = np.random.default_rng(seed)
    fs = np.array([f["start"]//60 for f in flares], np.int64)
    if xrs is None:
        from goes import load_xrs
        xt, xb, _ = load_xrs()
    else:
        xt, xb = xrs[0], xrs[1]
    xa = np.full(int(xt[-1]-xt[0]+1), np.nan); xa[np.asarray(xt)-xt[0]] = np.log10(np.asarray(xb))
    def rise(t0):
        a = int(t0 - 40 - xt[0])
        if a < 0 or a + 120 > len(xa): return np.inf
        pre, post = xa[a:a+40], xa[a+30:a+120]
        if np.isfinite(pre).sum() < 20 or np.isfinite(post).sum() < 60: return np.inf
        return float(np.nanmax(post) - np.nanmedian(pre))
    Xs, Ss, Y, F, TM, CH = [], [], [], [], [], []
    names = sorted(channels)
    for ci, ch in enumerate(names):
        t, v = channels[ch]
        if len(t) < VM.T_WIN: continue
        tx = chan_tx(ch); mid = gc_point(rx, TX[tx][:2], 0.5)
        st = VM.static_features(chan_rx(ch), TX[tx][2], float(gc_dist_km(rx, TX[tx][:2]))); nf = noise_floor(t, v)
        lookup = np.full(t[-1]-t[0]+1, np.nan, np.float32); lookup[t-t[0]] = v
        def win(t0):
            a = t0 - VM.T_PRE - t[0]
            if a < 0 or a + VM.T_WIN > len(lookup): return None
            w = lookup[a:a+VM.T_WIN].astype(float)
            if np.isfinite(w).mean() < 0.75: return None
            tm = (t0 - VM.T_PRE + np.arange(VM.T_WIN))*60.0
            cz = np.cos(np.radians(solar_zenith(tm, *mid)))
            return VM.window_planes(w, cz, nf)
        npos = 0; nneg = 0
        for f, s0 in zip(flares, fs):
            if not (t[0] + 60 < s0 < t[-1] - 100): continue
            dlog = np.log10(max(f["peak_flux"], 1e-9)/max(f.get("bkg", 1e-9), 1e-9))
            chi = solar_zenith(f["peak"], *mid)
            t0 = int(s0 + rng.integers(-4, 5))
            X = win(t0)
            if X is None: continue
            if chi < pos_chi and dlog >= pos_dlog:
                Xs.append(X); Ss.append(st); Y.append(1); F.append(np.log10(f["peak_flux"])); TM.append(t0); CH.append(ch); npos += 1
            elif chi > 98:
                Xs.append(X); Ss.append(st); Y.append(0); F.append(np.nan); TM.append(t0); CH.append(ch); nneg += 1
        # random 'no SID' windows: their own quota (night-time flares above do not count towards it), 75% by day
        want = neg_per_pos*max(npos, 50); tries = 0; nrand = 0
        while nrand < want and tries < want*30:
            tries += 1
            t0 = int(t[rng.integers(0, len(t))])
            if rise(t0) >= 0.15: continue            # the X-ray flux must stay (nearly) flat: no SID possible
            chi = solar_zenith(t0*60.0, *mid)
            if (chi < 90) != (rng.random() < 0.75): continue
            X = win(t0)
            if X is None: continue
            Xs.append(X); Ss.append(st); Y.append(0); F.append(np.nan); TM.append(t0); CH.append(ch); nneg += 1; nrand += 1
        log(f"{ch}: {npos} SID windows, {nneg} non-SID windows")
        if progress: progress(ci+1, len(names), ch)
    TM = np.array(TM, np.int64)
    month = np.array([from_unix(m*60).year*12 + from_unix(m*60).month for m in TM], np.int64)
    D = dict(X=np.array(Xs, np.float32).reshape(-1, VM.N_PLANES, VM.T_WIN), S=np.array(Ss, np.float32).reshape(-1, VM.N_STATIC),
             y=np.array(Y, np.float32), logF=np.array(F, np.float32), t=TM, ch=np.array(CH), test=(month % 5 == 0))
    if out: np.savez_compressed(out, **D)
    log(f"total {len(Y)} positives {int(np.sum(Y))} test {int(D['test'].sum())}")
    return D

def build(seed=1, neg_per_pos=3):
    chans = {ch: load(ch) for ch in list_channels()}
    build_windows(chans, load_flares(), RX, os.path.join(DATA, "nn_windows.npz"), seed, neg_per_pos)

if __name__ == "__main__":
    build()
