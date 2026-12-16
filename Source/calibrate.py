"""Calibrate SID detection thresholds per channel against the null test.

The null run fits the same response model at flare times shifted by +-2 days,
so any 'detection' there is a false alarm.  For each channel we search a small
grid of (snr, amp_sig, frac) thresholds for the one that keeps the daytime
false-alarm rate <= FAR while detecting the most real flares >= C5.
Writes out/thresholds.json and adds a boolean 'det' to both result files.
"""
import json, itertools, os
import numpy as np
from common import OUT

FAR = 0.03
LAG = (-5, 40)
LAGS = [(-5, 40), (0, 30), (0, 20)]
GRID = dict(snr=[3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30],
            amp_sig=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20],
            frac=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


def clean_null(N):
    """Drop null windows that contain a genuine flare at the shifted time:
    those are not a fair 'no flare' sample."""
    from goes import load_flares
    F = load_flares()
    pk = np.array([f["peak"] for f in F])
    strong = np.array([np.log10(max(f["peak_flux"], 1e-9) / max(f["bkg"], 1e-9)) >= 0.15 for f in F])
    pk = pk[strong]; pk.sort()
    keep = []
    for r in N:
        t = r["peak"] + r["shift"] * 60
        i0, i1 = np.searchsorted(pk, [t - 90 * 60, t + 45 * 60])
        if i1 == i0:
            keep.append(r)
    return keep


def passes(r, th):
    return (r["snr"] >= th["snr"] and r["amp_sig"] >= th["amp_sig"]
            and r["frac"] >= th["frac"]
            and th["lag"][0] <= r["t_model_peak_lag"] <= th["lag"][1])


def usable(r):
    return r["chi_max"] < 90 and not r["contaminated"] and np.isfinite(r["snr"])


def calibrate(R, N):
    chans = sorted({r["chan"] for r in R})
    out = {}
    for c in chans:
        rr = [r for r in R if r["chan"] == c and usable(r)]
        nn = [r for r in N if r["chan"] == c and usable(r)]
        big = [r for r in rr if r["peak_flux"] >= 5e-6]
        if len(nn) < 30 or len(big) < 5:
            continue
        best = None
        for s, a, f, lag in itertools.product(GRID["snr"], GRID["amp_sig"], GRID["frac"], LAGS):
            th = dict(snr=s, amp_sig=a, frac=f, lag=lag)
            far = np.mean([passes(r, th) for r in nn])
            if far > FAR:
                continue
            pd = np.mean([passes(r, th) for r in big])
            key = (pd, -far)
            if best is None or key > best[0]:
                best = (key, th, far, pd)
        if best is None:
            continue
        _, th, far, pd = best
        th = dict(th, far=round(float(far), 4), pd_ge_C5=round(float(pd), 3),
                  n_null=len(nn), n_big=len(big))
        out[c] = th
        print(f"{c:16s} snr>={th['snr']:<3} amp/s>={th['amp_sig']:<2} frac>={th['frac']:<4}"
              f" FAR={far:.3f} (n={len(nn)})  P(det|>=C5)={pd:.2f} (n={len(big)})")
    return out


def main():
    R = json.load(open(os.path.join(OUT, "flare_responses.json")))
    N = json.load(open(os.path.join(OUT, "flare_responses_null.json")))
    Nc = clean_null(N)
    print(f"null windows: {len(N)} -> {len(Nc)} without a real flare at the shifted time")
    TH = calibrate(R, Nc)
    # generic default for new receivers: the most conservative calibrated set
    if TH:
        TH["default"] = dict(snr=max(t["snr"] for t in TH.values()),
                             amp_sig=float(np.median([t["amp_sig"] for t in TH.values()])),
                             frac=float(np.median([t["frac"] for t in TH.values()])), lag=LAG)
    else:
        TH["default"] = dict(snr=8, amp_sig=4, frac=0.3, lag=LAG)
    json.dump(TH, open(os.path.join(OUT, "thresholds.json"), "w"), indent=1)
    for name, L in (("flare_responses.json", R), ("flare_responses_null.json", N)):
        for r in L:
            th = TH.get(r["chan"], TH["default"])
            r["det"] = bool(np.isfinite(r["snr"]) and passes(r, th))
        json.dump(L, open(os.path.join(OUT, name), "w"))


if __name__ == "__main__":
    main()
