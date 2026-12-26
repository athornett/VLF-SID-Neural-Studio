# LRO VLF SID analysis - make all result figures and the summary statistics  V1.4_251226
import json, os, numpy as np
from figures import *
from calibrate import clean_null, passes

def fig_clock():
    """the error taken off each receiver's clock, and what the flares and DHO38's break say about it (2023-2026; the
    SuperSID's first years are a panel of their own)"""
    M = json.load(open(os.path.join(OUT, "clock_model.json")))
    t = lambda d: np.array(np.asarray(d, float)*86400, "datetime64[s]")
    cut = 17500                                                # between the two recording periods of the SuperSID
    panels = [("UKRAA", 0, 1), ("SSID", cut, 1), ("SSID", 0, cut), ("LOOP", 0, 1)]
    panels = [(rx, a, 99999 if b == 1 else b) for rx, a, b in panels if rx in M]
    fig, axs = plt.subplots(len(panels), 1, figsize=(10, 2.5*len(panels)), layout="constrained")
    for ax, (rx, lo, hi) in zip(np.atleast_1d(axs), panels):
        m = M[rx]; pd_ = np.array(m["per_day"], float); pd_ = pd_[(pd_[:, 0] >= lo) & (pd_[:, 0] < hi)]
        x, y = pd_[:, 0].copy(), pd_[:, 1].copy(); g = np.where(np.diff(x) > 3)[0] + 1    # no line across the gaps
        ax.plot(t(np.insert(x, g, x[g - 1] + 1)), np.insert(y, g, np.nan), "-", color="k", lw=1.6, label="clock error taken off", zorder=3)
        br = np.array(m["breaks"], float)
        if len(br):
            k = (br[:, 0] >= lo) & (br[:, 0] < hi)
            ax.plot(t(br[k, 0]), br[k, 2], ".", color="#868e96", ms=3.5, label="error shown by DHO38's daily break", zorder=2)
        B = [b for b in m["bins"] if b["n"] >= 3 and b["snr"] > 5 and lo <= b["day0"] < hi]
        ok = [b for b in B if b["accepted"]]; no = [b for b in B if not b["accepted"]]
        ax.plot(t([b["day0"] + 15 for b in ok]), [b["offset"] for b in ok], "o", color=RXCOL[rx], ms=6, mec="w", mew=0.8, label="error shown by the flares of 30 days", zorder=4)
        if no: ax.plot(t([b["day0"] + 15 for b in no]), [b["offset"] for b in no], "x", color=RXCOL[rx], ms=6, label="flares: chance match", zorder=4)
        ax.axhline(0, color="k", lw=0.5, alpha=0.4); ax.set_ylabel("recorded minus UTC (min)")
        ax.set_title(RXNAME[rx] + (" - 2012-2016" if rx == "SSID" and lo == 0 else ""), fontsize=9)
        y = np.r_[y, [b["offset"] for b in B]]; ax.set_ylim(min(-20, y.min() - 25), max(20, y.max() + 25))
    from matplotlib.lines import Line2D as L2
    fig.legend(handles=[L2([], [], color="k", lw=1.6, label="clock error taken off"),
                        L2([], [], color="#868e96", marker=".", ls="", ms=5, label="error shown by DHO38's daily break"),
                        L2([], [], color="#495057", marker="o", ls="", ms=6, label="error shown by the flares of 30 days"),
                        L2([], [], color="#495057", marker="x", ls="", ms=6, label="flares: a chance match, not used")],
               loc="outside upper center", ncols=4, fontsize=7.5, frameon=False)
    return save(fig, "clock_audit.png")

def fig_null(R, N, chans):
    fig, axs = plt.subplots(1, len(chans), figsize=(3.6*len(chans), 3.2))
    for ax, ch in zip(axs, chans):
        rr = [r for r in R if r["chan"] == ch and usable(r) and r["dlogF"] >= 0.6]
        nn = [r for r in N if r["chan"] == ch and usable(r) and r["dlogF"] >= 0.6]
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
            rr = [r for r in R if r["chan"] == ch and judged(r) and lo <= from_unix(r["peak"]).year < hi]
            if len(rr) < 30: continue
            lf = np.log10([r["peak_flux"] for r in rr]); det = np.array([r["det"] for r in rr], float)
            a, b = logistic_fit(lf, det)
            ax.plot(xs, 1/(1+np.exp(-(a+b*xs))), ls, color=col, label=f"{label(ch)} {nm} (n={len(rr)})")
    for v, c in ((-6, "C"), (-5, "M"), (-4, "X")): ax.axvline(v, color="k", lw=0.5, alpha=0.4); ax.text(v+0.05, 1.02, c)
    ax.set_ylim(0, 1.08); ax.set_xlabel("GOES XRS-B peak flux, log10 (W m$^{-2}$)"); ax.set_ylabel("probability of a detected SID")
    ax.legend(fontsize=7); ax.set_title("Solar cycle 24 vs 25 (SuperSID)")
    return save(fig, "cycle24_vs_25.png")

def recorded():
    """days that count as recorded, per receiver and channel, with the first and last"""
    import series
    need = getattr(series, "MIN_GOOD", 1); out = {}; S = {}
    for c in list_channels():
        d, n = np.unique(load(c)[0]//1440, return_counts=True); S[c] = set(d[n >= need].tolist()); S.setdefault(chan_rx(c), set()).update(S[c])
    for c, s in S.items():
        if s: out[c] = dict(days=len(s), first=str(np.datetime64(min(s), "D")), last=str(np.datetime64(max(s), "D")))
    return out

def heatmaps():
    fig_heatmap("UKRAA_DHO23.4"); fig_heatmap("LOOP_DHO23.4")
    fig_heatmap("SSID_DHO23.4", "2012-06-01", "2016-12-31", "heatmap_SSID_DHO23.4_cycle24.png")
    fig_heatmap("SSID_DHO23.4", "2023-08-01", "2026-12-31", "heatmap_SSID_DHO23.4_cycle25.png")
    fig_heatmap("SSID_NAA24.0", "2023-08-01", "2026-12-31", "heatmap_SSID_NAA24.0_cycle25.png")

def main():
    R = load_resp()
    N0 = json.load(open(os.path.join(OUT, "flare_responses_null.json"))); N = clean_null(N0)
    TH = json.load(open(os.path.join(OUT, "thresholds.json")))
    S = response_stats(R)
    fig_coverage(); heatmaps()
    res = dict(thresholds=TH, stats=S, recorded=recorded(), null=dict(windows=len(N0), clean=len(N)))
    res["fig_detection"] = fig_detection(R, S)
    dho = [c for c in ("UKRAA_DHO23.4", "SSID_DHO23.4", "LOOP_DHO23.4") if c in S]
    res["fig_amplitude"], fits = fig_amplitude(R, dho)
    res["amplitude_fits"] = {f"{k[0]} {'+' if k[1] > 0 else '-'}": v for k, v in fits.items()}
    res["fig_tau"], res["tau"] = fig_tau(R)
    res["epoch"] = {ch: fig_epoch(R, ch, (10, 30) if ch == "SSID_GQD19.6" else None) for ch in dho + ["SSID_GQD19.6", "SSID_NAA24.0"] if ch in S}
    res["fig_clock"] = fig_clock()
    res["fig_null"] = fig_null(R, N, ["UKRAA_DHO23.4", "SSID_DHO23.4", "SSID_GQD19.6", "LOOP_DHO23.4"])
    res["fig_cycles"] = fig_cycles(R)
    # cross-receiver agreement on the same flares (DHO 23.4 kHz)
    by = {}
    for r in R:
        if r["chan"] in dho and judged(r):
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
