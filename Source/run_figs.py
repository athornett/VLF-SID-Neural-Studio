# LRO VLF SID analysis - make all result figures and the summary statistics  V1.0_151226
import json, os, numpy as np
from figures import *
from calibrate import clean_null, passes

def fig_clock():
    M = json.load(open(os.path.join(OUT, "clock_model.json")))
    fig, axs = plt.subplots(len(M), 1, figsize=(10, 2.4*len(M)), sharex=True)
    for ax, (rx, m) in zip(np.atleast_1d(axs), M.items()):
        B = m["bins"]
        d0 = np.array([b["day0"] + 5 for b in B]); off = np.array([b["offset"] for b in B], float)
        acc = np.array([b.get("accepted", False) for b in B])
        dts = np.array(d0*86400, "datetime64[s]")
        ax.plot(dts[~acc], off[~acc], "x", color="#adb5bd", ms=4, label="10-day bin, rejected")
        ax.plot(dts[acc], off[acc], "o", color=RXCOL[rx], ms=4, label="10-day bin, accepted")
        pd_ = np.array(m["per_day"], float)
        if len(pd_):
            ax.plot(np.array(pd_[:, 0]*86400, "datetime64[s]"), pd_[:, 1], "-", color="k", lw=0.8, label="clock model")
        ax.set_ylabel("clock offset (min)"); ax.set_title(RXNAME[rx], fontsize=9); ax.set_ylim(-200, 120)
        ax.legend(fontsize=6.5, loc="lower left")
    return save(fig, "clock_audit.png")

def fig_null(R, N, chans):
    fig, axs = plt.subplots(1, len(chans), figsize=(3.6*len(chans), 3.2))
    for ax, ch in zip(axs, chans):
        rr = [r for r in R if r["chan"] == ch and r["chi_max"] < 90 and not r["contaminated"] and r["dlogF"] >= 0.6]
        nn = [r for r in N if r["chan"] == ch and r["chi_max"] < 90 and not r["contaminated"] and r["dlogF"] >= 0.6]
        b = np.logspace(-0.5, 2.3, 30)
        ax.hist([r["snr"] for r in nn], b, histtype="step", color="k", density=True, label=f"null: fake times (n={len(nn)})")
        ax.hist([r["snr"] for r in rr], b, histtype="stepfilled", alpha=0.5, color=RXCOL[chan_rx(ch)], density=True,
                label=f"real flares (n={len(rr)})")
        ax.set_xscale("log"); ax.set_xlabel("response significance |k|/σ$_k$"); ax.set_title(label(ch), fontsize=8)
        ax.legend(fontsize=6.5)
    fig.suptitle("Real flares vs the null test (flares that at least quadruple the X-ray flux, daylit path)", fontsize=9)
    return save(fig, "null_test.png")

def fig_cycles(R):
    """solar cycle 24 (2012-16) vs 25 (2023-26) on the SuperSID DHO and GQD paths"""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    xs = np.linspace(-7, -3, 200)
    for ch, col in (("SSID_DHO23.4", "#d9480f"), ("SSID_GQD19.6", "#7048e8")):
        for (lo, hi), ls, nm in (((2010, 2019), "--", "cycle 24"), ((2022, 2030), "-", "cycle 25")):
            rr = [r for r in R if r["chan"] == ch and r["chi_max"] < 85 and not r["contaminated"]
                  and lo <= from_unix(r["peak"]).year < hi]
            if len(rr) < 30: continue
            lf = np.log10([r["peak_flux"] for r in rr]); det = np.array([r["det"] for r in rr], float)
            a, b = logistic_fit(lf, det)
            ax.plot(xs, 1/(1+np.exp(-(a+b*xs))), ls, color=col, label=f"{label(ch)} {nm} (n={len(rr)})")
    for v, c in ((-6, "C"), (-5, "M"), (-4, "X")): ax.axvline(v, color="k", lw=0.5, alpha=0.4); ax.text(v+0.05, 1.02, c)
    ax.set_ylim(0, 1.08); ax.set_xlabel("GOES XRS-B peak flux, log10 (W m$^{-2}$)"); ax.set_ylabel("probability of a detected SID")
    ax.legend(fontsize=7); ax.set_title("Solar cycle 24 vs 25 (SuperSID)")
    return save(fig, "cycle24_vs_25.png")

def main():
    R = load_resp()
    N = clean_null(json.load(open(os.path.join(OUT, "flare_responses_null.json"))))
    TH = json.load(open(os.path.join(OUT, "thresholds.json")))
    S = response_stats(R)
    res = dict(thresholds=TH, stats=S)
    res["fig_detection"] = fig_detection(R, S)
    dho = [c for c in ("UKRAA_DHO23.4", "SSID_DHO23.4", "LOOP_DHO23.4") if c in S]
    res["fig_amplitude"], fits = fig_amplitude(R, dho)
    res["amplitude_fits"] = {f"{k[0]} {'+' if k[1] > 0 else '-'}": v for k, v in fits.items()}
    res["fig_tau"], res["tau"] = fig_tau(R)
    res["epoch"] = {ch: fig_epoch(R, ch) for ch in dho + ["SSID_GQD19.6", "SSID_NAA24.0"] if ch in S}
    res["fig_clock"] = fig_clock()
    res["fig_null"] = fig_null(R, N, ["UKRAA_DHO23.4", "SSID_DHO23.4", "SSID_GQD19.6", "LOOP_DHO23.4"])
    res["fig_cycles"] = fig_cycles(R)
    # cross-receiver agreement on the same flares (DHO 23.4 kHz)
    by = {}
    for r in R:
        if r["chan"] in dho and r["chi_max"] < 85 and not r["contaminated"]:
            by.setdefault(r["flare_id"], {})[r["chan"]] = r["det"]
    pair = {}
    for i, a in enumerate(dho):
        for b in dho[i+1:]:
            both = [v for v in by.values() if a in v and b in v]
            if both:
                n11 = sum(v[a] and v[b] for v in both); n10 = sum(v[a] and not v[b] for v in both)
                n01 = sum(v[b] and not v[a] for v in both)
                pair[f"{a} vs {b}"] = dict(n=len(both), both=n11, only_first=n10, only_second=n01)
    res["cross_receiver"] = pair
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    for ch, s in S.items():
        print(f"{ch:15s} n={s['n']:5d} det={s['n_det']:4d}  P(C)={s['frac_C']:.2f} P(M)={s['frac_M']:.2f} (n={s['n_M']}) "
              f"P(X)={s['frac_X']:.2f} (n={s['n_X']})  50%: {s['f50_cls']}  tau={s['tau_med']:.1f} lag={s['lag_med']:.0f} k+={s['frac_pos']:.2f}")
    print(json.dumps(res["tau"])); print(json.dumps(pair, indent=0))

if __name__ == "__main__":
    main()
