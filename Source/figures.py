# LRO VLF SID analysis - figures and summary statistics  V1.4_251226
import os, json, numpy as np, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from common import *
from series import list_channels, load, grid, chan_rx, chan_tx, UNITS
from goes import load_xrs, load_flares, flux_to_cls
from calibrate import usable
warnings.simplefilter("ignore")

FIG = os.path.join(OUT, "fig"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})
RXCOL = {"UKRAA": "#2a6fdb", "SSID": "#d9480f", "LOOP": "#2b8a3e"}
RXNAME = {"UKRAA": "UKRAA receiver", "SSID": "SuperSID", "LOOP": "134 cm loop"}

def judged(r, chi=85):
    """is this fit one that counts (see calibrate.usable), with the whole path under this zenith angle?"""
    return r["chi_max"] < chi and usable(r)

def label(ch):
    tx = chan_tx(ch); return f"{RXNAME[chan_rx(ch)]} · {TX[tx][3]} {TX[tx][2]:g} kHz"

def save(fig, name):
    p = os.path.join(FIG, name); fig.savefig(p, bbox_inches="tight"); plt.close(fig); return p

def chan_order():
    order = {"UKRAA": 0, "SSID": 1, "LOOP": 2}
    return sorted(list_channels(), key=lambda c: (order[chan_rx(c)], TX[chan_tx(c)][2]))

# ------------------------------------------------------------------------------------------ coverage
def fig_coverage():
    chans = chan_order()
    fl = load_flares()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
    stats = {}
    for i, ch in enumerate(chans):
        t, v = load(ch)
        d = np.unique(t//1440)
        dd = np.array([np.datetime64(int(x), "D") for x in d])
        a1.plot(dd, np.full(len(dd), i), "|", ms=7, color=RXCOL[chan_rx(ch)])
        stats[ch] = dict(days=int(len(d)), first=str(dd[0]), last=str(dd[-1]), minutes=int(len(t)))
    a1.set_yticks(range(len(chans))); a1.set_yticklabels([label(c) for c in chans], fontsize=7.5); a1.grid(False)
    a1.set_title("Days with data, per receiver and transmitter")
    pk = np.array([f["peak"] for f in fl]); cl = np.array([f["cls"][:1] for f in fl])
    mo = np.array([np.datetime64(int(p//86400), "D").astype("datetime64[M]") for p in pk])
    for c, col in (("C", "#94a3b8"), ("M", "#f59f00"), ("X", "#e03131")):
        u, n = np.unique(mo[cl == c], return_counts=True)
        a2.bar(u.astype("datetime64[D]"), n, width=25, color=col, label=f"{c}-class", alpha=0.9)
    a2.set_yscale("log"); a2.set_ylabel("flares / month"); a2.legend(fontsize=7, ncol=3, loc="upper left")
    a2.set_title("GOES flares per month (solar cycles 24 and 25)")
    a2.set_xlim(np.datetime64("2012-05-01"), np.datetime64("2027-01-01"))
    return save(fig, "coverage.png"), stats

# ------------------------------------------------------------------------------------------ diurnal heatmaps
def fig_heatmap(ch, start=None, end=None, name=None):
    days, M = grid(ch)
    if start:
        s = (np.datetime64(start).astype("datetime64[D]").astype(int)); e = np.datetime64(end).astype("datetime64[D]").astype(int)
        k = (days >= s) & (days <= e); days, M = days[k], M[k]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    M = M - np.nanmedian(M, axis=1, keepdims=True)          # each day relative to its own median level
    lo, hi = np.nanpercentile(M, [3, 97])
    ext = [0, 24, days[-1]+1, days[0]]
    im = ax.imshow(M, aspect="auto", extent=[0, 24, days[-1]+1, days[0]], vmin=lo, vmax=hi, cmap="viridis", interpolation="nearest")
    # path-midpoint sunrise / sunset (chi = 90 and 98 deg)
    tx = chan_tx(ch); mid = gc_point(RX, TX[tx][:2], 0.5)
    for chi0, ls in ((90, "-"), (98, ":")):
        rise, sett = [], []
        for d in days[::3]:
            tm = d*86400.0 + np.arange(0, 1440, 2)*60.0
            z = solar_zenith(tm, *mid); up = z < chi0
            ch_ = np.where(np.diff(up.astype(int)) != 0)[0]
            r = [x for x in ch_ if up[x+1]]; s_ = [x for x in ch_ if not up[x+1]]
            rise.append(r[0]*2/60 if r else np.nan); sett.append(s_[-1]*2/60 if s_ else np.nan)
        dd = days[::3] + 0.5
        ax.plot(rise, dd, "w"+ls, lw=0.8); ax.plot(sett, dd, "w"+ls, lw=0.8)
    yt = np.linspace(days[0], days[-1], 7).astype(int)
    ax.set_yticks(yt); ax.set_yticklabels([str(np.datetime64(int(x), "D")) for x in yt])
    ax.set_xlabel("UT (hours)"); ax.set_xticks(range(0, 25, 3)); ax.grid(False)
    ax.set_title(f"{label(ch)} — signal by day and time (white: path-midpoint sunrise/sunset, χ=90° solid, 98° dotted)", fontsize=8.5)
    plt.colorbar(im, ax=ax, label=UNITS[chan_rx(ch)] + " (minus daily median)", fraction=0.03)
    return save(fig, name or f"heatmap_{ch}.png")

# ------------------------------------------------------------------------------------------ response results
def load_resp():
    R = json.load(open(os.path.join(OUT, "flare_responses.json")))
    return R

def logistic_fit(x, y):
    from scipy.optimize import minimize
    def nll(p):
        z = p[0] + p[1]*x; pr = 1/(1+np.exp(-z)); pr = np.clip(pr, 1e-9, 1-1e-9)
        return -(y*np.log(pr) + (1-y)*np.log(1-pr)).sum()
    r = minimize(nll, [0, 1], method="Nelder-Mead")
    return r.x

def response_stats(R):
    out = {}
    for ch in chan_order():
        rr = [r for r in R if r["chan"] == ch and judged(r)]
        if len(rr) < 20: continue
        lf = np.log10([r["peak_flux"] for r in rr]); det = np.array([r["det"] for r in rr], float)
        a, b = logistic_fit(lf, det)
        f50 = 10**(-a/b) if b > 0 else np.nan
        d = [r for r in rr if r["det"]]
        k = np.array([r["k"] for r in d]); dA = np.array([r["dA"] for r in d])
        out[ch] = dict(n=len(rr), n_det=int(det.sum()), frac=float(det.mean()),
                       f50=float(f50) if np.isfinite(f50) and f50 <= 1e-3 else float("nan"), f50_cls=(flux_to_cls(f50) if f50 <= 1e-3 else ">X10") if np.isfinite(f50) else "-", slope=float(b),
                       frac_C=float(det[(lf >= -6) & (lf < -5)].mean()) if ((lf >= -6) & (lf < -5)).any() else np.nan,
                       frac_M=float(det[(lf >= -5) & (lf < -4)].mean()) if ((lf >= -5) & (lf < -4)).any() else np.nan,
                       frac_X=float(det[lf >= -4].mean()) if (lf >= -4).any() else np.nan,
                       n_M=int(((lf >= -5) & (lf < -4)).sum()), n_X=int((lf >= -4).sum()),
                       tau_med=float(np.median([r["tau"] for r in d])) if d else np.nan,
                       delay_med=float(np.median([r["delay"] for r in d])) if d else np.nan,
                       lag_med=float(np.median([r["t_ext_lag"] for r in d])) if d else np.nan,
                       k_med=float(np.median(k)) if d else np.nan, frac_pos=float((k > 0).mean()) if d else np.nan,
                       path_km=float(gc_dist_km(RX, TX[chan_tx(ch)][:2])))
    return out

def fig_detection(R, S):
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xs = np.linspace(-7, -3, 200)
    for ch in chan_order():
        if ch not in S: continue
        rr = [r for r in R if r["chan"] == ch and judged(r)]
        lf = np.log10([r["peak_flux"] for r in rr]); det = np.array([r["det"] for r in rr], float)
        a, b = logistic_fit(lf, det)
        rx = chan_rx(ch)
        ls = {"UKRAA": "-", "SSID": "--", "LOOP": ":"}[rx]
        ax.plot(xs, 1/(1+np.exp(-(a+b*xs))), ls, lw=2 if rx == "UKRAA" else 1.2, label=f"{label(ch)} (n={len(rr)})")
    for v, c in ((-7, "B"), (-6, "C"), (-5, "M"), (-4, "X")): ax.axvline(v, color="k", lw=0.5, alpha=0.4); ax.text(v+0.05, 1.02, c)
    ax.set_xlabel("GOES XRS-B peak flux, log10 (W m$^{-2}$)"); ax.set_ylabel("probability of a detected SID")
    ax.set_title("Detection probability vs flare size (fully sunlit paths, χ$_{max}$ < 85°)")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left"); ax.set_ylim(0, 1.08)
    return save(fig, "detection_probability.png")

def fig_amplitude(R, chans):
    n = len(chans); fig, axs = plt.subplots(1, n, figsize=(3.6*n, 3.4))
    axs = np.atleast_1d(axs); fits = {}
    for ax, ch in zip(axs, chans):
        d = [r for r in R if r["chan"] == ch and r["det"] and judged(r)]
        if not d: continue
        x = np.array([r["dlogF"] for r in d]); y = np.array([r["dA"] for r in d]); chi = np.array([r["chi_mid"] for r in d])
        sc = ax.scatter(x, y, c=chi, s=8, cmap="plasma", vmin=20, vmax=85)
        A = np.c_[x, np.ones_like(x)]
        for sgn in (1, -1):
            m = np.sign(y) == sgn
            if m.sum() > 8:
                c = np.linalg.lstsq(A[m], y[m], rcond=None)[0]
                xx = np.linspace(x[m].min(), x[m].max(), 10); ax.plot(xx, c[0]*xx + c[1], "k-", lw=1)
                fits[(ch, sgn)] = (float(c[0]), int(m.sum()))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("flare size: log10(peak / pre-flare flux)"); ax.set_ylabel(f"peak change ({UNITS[chan_rx(ch)]})")
        ax.set_title(label(ch), fontsize=8)
    plt.colorbar(sc, ax=axs[-1], label="path-midpoint χ (deg)")
    return save(fig, "amplitude_vs_flux.png"), fits

def fig_tau(R):
    d = [r for r in R if r["det"] and judged(r)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    tau = np.array([r["tau"] for r in d]); dl = np.array([r["delay"] for r in d]); lf = np.log10([r["peak_flux"] for r in d])
    chi = np.array([r["chi_mid"] for r in d]); lag = np.array([r["t_ext_lag"] for r in d])
    axs[0].hist(tau, bins=np.r_[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 4.5, 6, 8.5, 12, 17, 25, 35], color="#2a6fdb")
    axs[0].set_xscale("log"); axs[0].set_xlabel("relaxation time τ (min)"); axs[0].set_ylabel("detected SIDs")
    axs[0].set_title("Ionospheric sluggishness (all receivers)")
    bins = np.arange(-6.5, -3, 0.5); mids = 0.5*(bins[1:]+bins[:-1])
    med = [np.median(tau[(lf >= a) & (lf < b)]) if ((lf >= a) & (lf < b)).sum() > 5 else np.nan for a, b in zip(bins[:-1], bins[1:])]
    axs[1].scatter(lf, tau, s=4, alpha=0.3, color="#868e96"); axs[1].plot(mids, med, "o-", color="#d9480f", label="median")
    axs[1].set_yscale("log"); axs[1].set_xlabel("log10 peak flux"); axs[1].set_ylabel("τ (min)"); axs[1].legend(fontsize=7)
    axs[1].set_title("τ vs flare size")
    axs[2].hist(lag, bins=np.arange(-10, 41, 2), color="#2b8a3e")
    axs[2].set_xlabel("VLF extremum − X-ray peak (min)"); axs[2].set_title("Time of largest VLF change after X-ray peak")
    return save(fig, "tau_delay.png"), dict(tau_median=float(np.median(tau)), tau_iqr=[float(x) for x in np.percentile(tau, [25, 75])],
                                             delay_median=float(np.median(dl)), lag_median=float(np.median(lag)),
                                             lag_iqr=[float(x) for x in np.percentile(lag, [25, 75])], n=int(len(d)))

def fig_epoch(R, ch, sun=None):
    """superposed epoch: median normalised departure, aligned on the X-ray peak, by flare class.  sun: only flares with the Sun this many degrees up over the
    middle of the path (V1.4): where the direction turns round with the Sun's height, rises and dips would cancel in the average"""
    from series import load
    t, v = load(ch); lut = {int(a): b for a, b in zip(t, v)} if len(t) < 3e6 else None
    i0 = t[0]; arr = np.full(t[-1]-t[0]+1, np.nan, np.float32); arr[t-i0] = v
    xt, xb, _ = load_xrs(); xa = np.full(xt[-1]-xt[0]+1, np.nan); xa[xt-xt[0]] = xb
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4), sharey=False); fig.subplots_adjust(wspace=0.55)
    out = {}
    kd = [r["k"] for r in R if r["chan"] == ch and r.get("det")]
    sgn = -1.0 if (kd and np.median(kd) < 0) else 1.0        # one fixed orientation per channel (dominant response sign)
    for ax, (cname, lo, hi) in zip(axs, (("C1–C9", 1e-6, 1e-5), ("M1–M9", 1e-5, 1e-4), ("≥X1", 1e-4, 1))):
        d = [r for r in R if r["chan"] == ch and lo <= r["peak_flux"] < hi and judged(r) and (not sun or sun[0] <= 90 - r["chi_mid"] < sun[1])]
        rows, xrows = [], []
        for r in d:
            p = int(r["peak"]//60); a = p - 40 - i0
            if a < 0 or a + 120 > len(arr): continue
            w = arr[a:a+120].astype(float)
            pre = w[:25]
            if np.isfinite(pre).sum() < 15: continue
            w = sgn*(w - np.nanmedian(pre))/(np.nanstd(pre) + 1e-9)
            rows.append(w)
            xa0 = p - 40 - xt[0]
            if 0 <= xa0 and xa0 + 120 <= len(xa): xrows.append(np.log10(xa[xa0:xa0+120]/np.nanmin(xa[xa0:xa0+25])))
        if not rows: continue
        Rw = np.array(rows); tt = np.arange(-40, 80)
        sig = np.nanstd(Rw[:, :25])
        Z = np.clip(Rw, -50, 50)
        m = np.nanmedian(Z, 0); q1, q3 = np.nanpercentile(Z, [25, 75], axis=0)
        ax.fill_between(tt, q1, q3, color=RXCOL[chan_rx(ch)], alpha=0.2); ax.plot(tt, m, color=RXCOL[chan_rx(ch)], lw=1.6, label="VLF (median, IQR)")
        if xrows:
            X = np.nanmedian(np.array(xrows), 0); ax2 = ax.twinx(); ax2.plot(tt, X, "k--", lw=1, label="GOES XRS-B"); ax2.set_ylabel("log10 F/F$_{pre}$", fontsize=7)
            ax2.grid(False)
        ax.axvline(0, color="k", lw=0.5); ax.set_title(f"{cname} flares (n={len(rows)})", fontsize=8.5)
        ax.set_xlabel("minutes from X-ray peak"); ax.set_ylabel(("−" if sgn < 0 else "") + "departure / pre-flare noise")
        i = int(np.nanargmax(m)); out[cname[0] if cname[0] in "CM" else "X"] = dict(n=len(rows), largest=float(m[i]), at=int(tt[i]))
    fig.suptitle(f"Superposed-epoch SID profile — {label(ch)}" + (", Sun %d to %d° up" % sun if sun else ""), fontsize=9.5)
    return save(fig, f"epoch_{ch}.png"), out
