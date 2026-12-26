"""LRO VLF SID analysis - detection thresholds per channel from the false-flare test  V1.4_251226

The null run fits the same response at flare times shifted by +-2 days, so any 'detection' there is a false alarm.  For each
channel a grid of thresholds is searched for the one that finds the most real flares >= C5 while no more than 3% of the false
flares pass.
  snr      k divided by its error                  amp_sig  size of the response in units of the pre-flare scatter
  frac     share of the unrest the model explains  lag      minutes from the X-ray peak to the peak of the response
  nz (V1.3)  how far the flare day stands out from the same minutes of the 14 neighbouring days (dawn and dusk dips do not)
A response less than twice as large as the sudden steps around it (a switching transmitter or receiver) is never a SID (V1.3).
A flare is judged ('usable') only if the whole path was sunlit, no bigger flare came in the hour before and (V1.3) at least 5
neighbouring days could be compared.
V1.3 measures the 3% on flares that were not used to choose the thresholds: the 30-day periods are dealt into four groups, the
thresholds are chosen on three and tried on the fourth.  Choosing the best of many thresholds flatters them, so the limit used
for choosing is lowered (3, 2.5, 2 ... %) until the measured rate is 3% or less.  (V1.1 measured it on the same flares.)
Writes out/thresholds.json and out/calibration.json and adds 'det' to both result files."""
import json, os, sys
import numpy as np
from common import OUT
from response import passes, usable

FAR = 0.03
TARGETS = (0.03, 0.025, 0.02, 0.015, 0.01, 0.005)
LAG = (-5, 40)
LAGS = [(-5, 40), (0, 30), (0, 20)]
GRID = dict(snr=[3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30], amp_sig=[1, 2, 3, 4, 5, 6, 8, 10, 15, 20],
            frac=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], nz=[2, 2.5, 3, 4, 5, 6, 8])
FOLDS = 4


def clean_null(N):
    """drop false-flare windows that hold a genuine flare at the shifted time: they are not a fair 'no flare' sample"""
    from goes import load_flares
    F = load_flares(); pk = np.array([f["peak"] for f in F])
    strong = np.array([np.log10(max(f["peak_flux"], 1e-9)/max(f["bkg"], 1e-9)) >= 0.15 for f in F]); pk = np.sort(pk[strong])
    t = np.array([r["peak"] + r["shift"]*60 for r in N]); i0, i1 = np.searchsorted(pk, t - 90*60), np.searchsorted(pk, t + 45*60)
    return [r for r, a, b in zip(N, i0, i1) if a == b]


def table(L):
    T = {k: np.array([r.get(k, np.inf) for r in L], float) for k in ("snr", "amp_sig", "frac", "t_model_peak_lag", "nz")}
    T["nz"] = np.where([r.get("spoiled", False) for r in L], -1.0, T["nz"]); return T              # spoilt by a step: never a SID


def fold(L): return np.array([int(r["peak"]//(30*86400)) % FOLDS for r in L], int)


def grid_counts(L, grid=GRID):
    """how many of the flares pass every combination of thresholds, per group of 30-day periods -> (settings, counts, n)"""
    T = table(L); g = np.zeros((len(L), FOLDS), np.float32); g[np.arange(len(L)), fold(L)] = 1; S, C = [], []
    snr = np.array([T["snr"] >= s for s in grid["snr"]]).reshape(len(grid["snr"]), len(L)).astype(np.float32)
    for nz in grid["nz"]:
        a = T["nz"] >= nz
        for lag in LAGS:
            b = a & (T["t_model_peak_lag"] >= lag[0]) & (T["t_model_peak_lag"] <= lag[1])
            for f in grid["frac"]:
                c = b & (T["frac"] >= f)
                for m in grid["amp_sig"]:
                    C.append((snr*(c & (T["amp_sig"] >= m))) @ g); S += [(s, m, f, lag, nz) for s in grid["snr"]]
    return S, np.concatenate(C), g.sum(0)


def choose(pd, far, target):
    """the setting with the best share of real flares found among those within the target; ties: fewer false alarms"""
    k = np.where(far <= target)[0]
    return int(k[np.lexsort((far[k], -pd[k]))[0]]) if len(k) else None


def calibrate(R, N, verbose=True):
    out = {}
    for c in sorted({r["chan"] for r in R}):
        rr = [r for r in R if r["chan"] == c and usable(r) and r["peak_flux"] >= 5e-6]; nn = [r for r in N if r["chan"] == c and usable(r)]
        if len(nn) < 30 or len(rr) < 5: continue
        S, A, na = grid_counts(rr); _, B, nb = grid_counts(nn); pd, far = A.sum(1)/na.sum(), B.sum(1)/nb.sum(); got = None
        for target in TARGETS:                                               # lower the limit until it holds on flares not used for choosing
            h = [choose((A.sum(1) - A[:, i])/max(na.sum() - na[i], 1), (B.sum(1) - B[:, i])/max(nb.sum() - nb[i], 1), target) for i in range(FOLDS)]
            if any(x is None for x in h): continue
            f, p = sum(B[h[i], i] for i in range(FOLDS))/nb.sum(), sum(A[h[i], i] for i in range(FOLDS))/na.sum()
            if got is None or f < got[1]: got = (target, f, p)
            if f <= FAR: break
        if got is None: continue
        k = choose(pd, far, got[0])
        if k is None: continue
        s, m, f, lag, nz = S[k]
        th = out[c] = dict(snr=s, amp_sig=m, frac=f, lag=list(lag), nz=nz, far=round(float(got[1]), 4), pd_ge_C5=round(float(got[2]), 3), far_same_flares=round(float(far[k]), 4), limit=got[0], n_null=len(nn), n_big=len(rr))
        if verbose: print(f"{c:14s} snr>={s:<3} amp/s>={m:<2} frac>={f:<4} lag {lag} nz>={nz:<4} limit {100*got[0]:.1f}% | on other flares: false {100*th['far']:.1f}% of {len(nn)}, found >=C5 {100*th['pd_ge_C5']:.0f}% of {len(rr)}", flush=True)
    return out


def per_receiver(L):
    """share of (false or real) flares counted as seen by a receiver when any of its channels may say so"""
    S = {}
    for r in L:
        if usable(r): s = S.setdefault((r["chan"].split("_")[0], r["flare_id"], round(r["peak"])), [0, 0]); s[0] += 1; s[1] |= bool(r["det"])
    return {rx: dict(n=len(a), seen=float(np.mean([x[1] for x in a])), channels=float(np.mean([x[0] for x in a]))) for rx in sorted({k[0] for k in S}) for a in [[v for k, v in S.items() if k[0] == rx]]}


def main(tag=""):
    R = json.load(open(os.path.join(OUT, "flare_responses%s.json" % tag))); N = json.load(open(os.path.join(OUT, "flare_responses_null%s.json" % tag))); Nc = clean_null(N)
    print(f"false-flare windows: {len(N)} -> {len(Nc)} without a real flare at the shifted time", flush=True)
    TH = calibrate(R, Nc)
    TH["default"] = (dict(snr=max(t["snr"] for t in TH.values()), amp_sig=float(np.median([t["amp_sig"] for t in TH.values()])), frac=float(np.median([t["frac"] for t in TH.values()])),
                          lag=list(LAG), nz=float(np.median([t["nz"] for t in TH.values()]))) if TH else dict(snr=8, amp_sig=4, frac=0.3, lag=list(LAG), nz=3))
    for L in (R, N):
        for r in L: r["det"] = bool(usable(r) and passes(r, TH.get(r["chan"], TH["default"])))
    X = dict(null_windows=len(N), null_clean=len(Nc), false_per_receiver=per_receiver(Nc), real_per_receiver=per_receiver([r for r in R if r["peak_flux"] >= 1e-6]))
    print("false flares counted as seen, per receiver:", {k: "%.1f%% of %d (%.1f channels each)" % (100*v["seen"], v["n"], v["channels"]) for k, v in X["false_per_receiver"].items()})
    if not tag: json.dump(TH, open(os.path.join(OUT, "thresholds.json"), "w"), indent=1); json.dump(X, open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
    else: json.dump(dict(thresholds=TH, checks=X), open(os.path.join(OUT, "calibration%s.json" % tag), "w"), indent=1)
    for n, L in (("flare_responses", R), ("flare_responses_null", N)): json.dump(L, open(os.path.join(OUT, n + tag + ".json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
