"""LRO VLF SID analysis - what the report and the manuals say in words, worked out from the results with its range  V1.4_251226

V1.3 gave some figures that its own results did not bear out: one share for the American signal over two very different periods, a power law for the size
of a SID, "the Sun's height shows no clear effect", and the minute at which the average SID is deepest as if it were exact.  Here each is worked out so
that its range shows.  A range is the 95% range: of a share by Wilson's formula, of anything else by drawing the flares again, with repeats, 1,000 times.
Usage: python statements.py [flare_responses.json flare_responses_null.json statements.json]   (after calibrate.py)
Writes out/statements.json and out/fig/seen_by_period.png, size_three_and_ten.png, direction.png."""
import json, os, sys
import numpy as np
from common import OUT, TX, from_unix
from calibrate import clean_null, usable

NAME = {"UKRAA": "UKRAA receiver", "SSID": "SuperSID", "LOOP": "134 cm loop"}; COL = {"UKRAA": "#2a6fdb", "SSID": "#d9480f", "LOOP": "#2b8a3e"}
PLACE = {"DHO23.4": "DHO38, Germany", "GQD19.6": "Anthorn, UK", "GQD22.1": "Skelton, UK", "HWU18.3": "Rosnay, France", "HWU21.75": "Rosnay, France", "FTA20.9": "Sainte-Assise, France", "NAA24.0": "Cutler, USA", "TFK37.5": "Iceland", "ICV20.27": "Tavolara, Italy"}
MX = 1e-5; PERIODS = (("to 2016", 2010, 2016), ("since 2023", 2023, 2099)); DRAWS = 1000; MIN_JUDGED = 20           # fewer flares than this give no share worth quoting


def year(r): return from_unix(r["peak"]).year
def sun(r): return 90 - r["chi_mid"]                                        # height of the Sun over the middle of the path, degrees
def strong(r): return usable(r) and r["chi_max"] < 85 and r["peak_flux"] >= MX       # the M and X flares of the detection tables


def wilson(k, n, z=1.96):
    if not n: return [None, None]
    p = k/n; m = (p + z*z/2/n)/(1 + z*z/n); w = z*np.sqrt(p*(1 - p)/n + z*z/4/n/n)/(1 + z*z/n); return [round(float(m - w), 4), round(float(m + w), 4)]


def share(k, n): return dict(seen=int(k), judged=int(n), share=round(k/n, 4) if n else None, range=wilson(k, n))


def periods(R, N, chans):
    """share of the M and X flares that gave a SID, up to 2016 and since 2023, and the same for the fake flare times"""
    out = {}
    for ch in chans:
        out[ch] = {}
        for nm, a, b in PERIODS:
            q = [bool(r["det"]) for r in R if r["chan"] == ch and strong(r) and a <= year(r) <= b]; f = [bool(r["det"]) for r in N if r["chan"] == ch and usable(r) and a <= year(r) <= b]
            if q: out[ch][nm] = dict(share(sum(q), len(q)), fakes=share(sum(f), len(f)))
    return out


def usual(R, ch):
    """+1 if most SIDs of this signal are rises, -1 if most are dips"""
    k = [r["k"] for r in R if r["chan"] == ch and usable(r) and r.get("det")]; return -1.0 if k and np.mean(np.array(k) < 0) > .5 else 1.0


def size(R, ch, g):
    """the middle size of the response, in the signal's usual direction and in units of the noise, for flares that raise the X-rays about threefold and about
    tenfold.  Every judged flare counts, seen or not, with the Sun 10 degrees up or more"""
    q = [r for r in R if r["chan"] == ch and usable(r) and r["dlogF"] > 0 and r["chi_mid"] <= 80]
    if not q: return None
    x = np.array([r["dlogF"] for r in q]); z = usual(R, ch)*np.sign([r["k"] for r in q])*np.array([r["amp_sig"] for r in q]); a, b = z[(x >= .35) & (x < .65)], z[(x >= .85) & (x < 1.15)]
    if min(len(a), len(b)) < 20 or np.median(a) <= 0: return None
    d = [np.median(g.choice(b, len(b)))/max(np.median(g.choice(a, len(a))), 1e-3) for _ in range(DRAWS)]
    return dict(threefold=round(float(np.median(a)), 2), tenfold=round(float(np.median(b)), 2), ratio=round(float(np.median(b)/np.median(a)), 2), range=[round(float(v), 2) for v in np.percentile(d, [2.5, 97.5])], n=[len(a), len(b)])


def rises(R, ch, lo, hi, seen=True, a=0, b=9999):
    """how many of the responses to M and X flares are rises, with the Sun lo to hi degrees up: of the SIDs, or (seen=False) of every flare judged"""
    q = [r["k"] > 0 for r in R if r["chan"] == ch and usable(r) and r["dlogF"] > 0 and r["chi_mid"] <= 80 and r["peak_flux"] >= MX and (r["det"] or not seen) and lo <= sun(r) < hi and a <= year(r) <= b]; return [int(sum(q)), len(q)]


def direction(R, ch, seen=True):
    out = dict(bands=[[lo, *rises(R, ch, lo, lo + 10, seen)] for lo in range(10, 60, 10)], low=rises(R, ch, 10, 30, seen), high=rises(R, ch, 40, 90, seen))
    for nm, a, b in PERIODS: out[nm] = dict(low=rises(R, ch, 10, 30, seen, a, b), high=rises(R, ch, 40, 90, seen, a, b))
    return out


def deepest(R, ch, lo, hi, g):
    """the average curve of the judged flares of one size: how many, the minute (from the X-ray peak) and the size of its largest change, and the range of that minute"""
    from series import load
    t, v = load(ch); arr = np.full(t[-1] - t[0] + 1, np.nan, np.float32); arr[t - t[0]] = v; Z = []; s = usual(R, ch)
    for r in R:
        i = int(r["peak"]//60) - 40 - t[0]
        if r["chan"] == ch and lo <= r["peak_flux"] < hi and r["chi_max"] < 85 and usable(r) and 0 <= i and i + 120 <= len(arr):
            y = arr[i:i + 120].astype(float); p = y[:25]
            if np.isfinite(p).sum() >= 15: Z.append(s*(y - np.nanmedian(p))/(np.nanstd(p) + 1e-9))
    if len(Z) < 10: return None
    Z = np.clip(np.array(Z), -50, 50); q = np.nanmedian(Z, 0); i = int(np.nanargmax(q)); w = [np.nanargmax(np.nanmedian(Z[g.integers(0, len(Z), len(Z))], 0)) - 40 for _ in range(DRAWS)]
    return dict(n=len(Z), minute=i - 40, size=round(float(q[i]), 1), range=[int(round(x)) for x in np.percentile(w, [2.5, 97.5])])


def counts(R):
    """how many GOES flares of class C1 and above could be judged: on at least one signal of each receiver, on any signal, and signal by signal"""
    q = [r for r in R if usable(r) and r["peak_flux"] >= 1e-6]; ids = lambda f: len({r["flare_id"] for r in q if f(r)})
    return dict(any_signal=ids(lambda r: True), **{rx: ids(lambda r, rx=rx: r["chan"].startswith(rx)) for rx in NAME}, by_signal={ch: ids(lambda r, ch=ch: r["chan"] == ch) for ch in sorted({r["chan"] for r in q})},
                by_signal_table={ch: len([r for r in R if r["chan"] == ch and usable(r) and r["chi_max"] < 85]) for ch in sorted({r["chan"] for r in q})})


# ------------------------------------------------------------------------------------------------------------------------- the figures
def lab(ch): return "%s, %g kHz" % (PLACE[ch.split("_")[1]], TX[ch.split("_")[1]][2])


def figures(S):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}); D = os.path.join(OUT, "fig"); os.makedirs(D, exist_ok=True)
    save = lambda fig, nm: (fig.savefig(os.path.join(D, nm), bbox_inches="tight", dpi=130), plt.close(fig))
    # --- seen by period: the SuperSID, the only receiver that recorded in both
    P = S["periods"]; L = [c for c in P if c.startswith("SSID")]; L.sort(key=lambda c: max(P[c][k]["share"] for k in P[c] if P[c][k]["judged"] >= MIN_JUDGED))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for y, c in enumerate(L):
        for (k, _, _), full, dy in zip(PERIODS, (False, True), (.17, -.17)):
            q = P[c].get(k)
            if not q or q["judged"] < MIN_JUDGED: ax.text(4.2, y + dy, "not recorded" if not q else "only %d flares could be judged" % q["judged"], va="center", fontsize=7.5, color="#6c757d"); continue
            ax.plot([100*v for v in q["range"]], [y + dy]*2, "-", color=COL["SSID"], lw=2.2, alpha=.4, solid_capstyle="butt"); ax.plot(100*q["share"], y + dy, "o", ms=8, mfc=COL["SSID"] if full else "w", mec="w" if full else COL["SSID"], mew=1 if full else 1.8, zorder=3)
            ax.text(100*q["range"][1] + 1.2, y + dy, "%.0f%%  (%d of %d)" % (100*q["share"], q["seen"], q["judged"]), va="center", fontsize=7.8, color="#212529")
    ax.axvline(3, color="k", lw=.8, ls=":"); ax.text(3.4, len(L) - .42, "fake flare times: about 3%", fontsize=7.5, color="#495057", va="bottom")
    ax.set_yticks(range(len(L))); ax.set_yticklabels([lab(c) for c in L]); ax.set_ylim(-.6, len(L) - .1); ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 20)); ax.set_xticklabels(["%d%%" % v for v in range(0, 101, 20)]); ax.grid(axis="x", alpha=.25); ax.set_axisbelow(True)
    ax.legend([plt.Line2D([], [], color=COL["SSID"], marker="o", ms=7.5, mfc="w", mew=1.8, lw=0), plt.Line2D([], [], color=COL["SSID"], marker="o", ms=8, mec="w", lw=0)], ["2012 to 2016", "since 2023"], loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("SuperSID: M and X flares that gave a SID, by signal and period (bars: 95% range)", fontsize=9.5, loc="left"); save(fig, "seen_by_period.png")
    # --- the size of a SID after a threefold and a tenfold rise of the X-rays
    Z = {c: v for c, v in S["size"].items() if v and not c.startswith("LOOP")}; L = sorted(Z, key=lambda c: Z[c]["tenfold"]); fig, ax = plt.subplots(figsize=(8.6, 4.2)); top = max(v["tenfold"] for v in Z.values())
    for y, c in enumerate(L):
        v = Z[c]; k = COL[c.split("_")[0]]; ax.plot([v["threefold"], v["tenfold"]], [y, y], "-", color=k, lw=2.5, alpha=.45, solid_capstyle="butt"); ax.plot(v["threefold"], y, "o", ms=7.5, mfc="w", mec=k, mew=1.8); ax.plot(v["tenfold"], y, "o", ms=9, color=k, mec="w")
        ax.text(v["tenfold"] + .025*top, y, "%.1f times as big  (%.1f to %.1f)" % (v["ratio"], *v["range"]), va="center", fontsize=8)
    ax.set_yticks(range(len(L))); ax.set_yticklabels(["%s: %s" % (NAME[c.split("_")[0]].replace(" receiver", ""), lab(c)) for c in L]); ax.set_ylim(-.6, len(L) - .4); ax.set_xlim(0, top*1.42); ax.grid(axis="x", alpha=.25); ax.set_axisbelow(True); ax.set_xlabel("middle size of the response, in units of the noise, in the signal's usual direction")
    ax.legend([plt.Line2D([], [], color="#495057", lw=0, marker="o", ms=7.5, mfc="w", mew=1.8), plt.Line2D([], [], color="#495057", lw=0, marker="o", ms=9)], ["flares that raise the X-rays about threefold", "about tenfold"], loc="lower right", frameon=False, fontsize=8.5)
    ax.set_title("A bigger flare makes a bigger SID (every flare judged, Sun 10° up or more; in brackets the 95% range)", fontsize=9.5, loc="left"); save(fig, "size_three_and_ten.png")
    # --- the direction against the Sun's height
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.08)); G = S["direction"]; H = S["direction_loop"]
    for ax, Q, W, tt in ((axs[0], G, (("SSID_GQD19.6", "#d9480f", "o"), ("SSID_HWU21.75", "#0ca678", "^"), ("SSID_GQD22.1", "#7048e8", "s"), ("SSID_DHO23.4", "#868e96", "D")), "SuperSID: SIDs after M and X flares"), (axs[1], H, (("LOOP_GQD19.6", "#d9480f", "o"), ("LOOP_HWU18.3", "#1c7ed6", "s"), ("LOOP_FTA20.9", "#2b8a3e", "D")), "134 cm loop, 2026: every M and X flare judged")):
        ax.axhline(50, color="#495057", lw=.8, ls="--")
        for i, (c, col, mk) in enumerate(W):
            b = [(lo + 5, k, n) for lo, k, n in Q[c]["bands"] if n >= 5] if c in Q else []
            if not b: continue
            x = np.array([q[0] for q in b]) + (i - (len(W) - 1)/2)*.7; p = np.array([100*q[1]/q[2] for q in b]); w = 100*np.array([wilson(q[1], q[2]) for q in b]); ax.vlines(x, w[:, 0], w[:, 1], color=col, lw=1.4, alpha=.55); ax.plot(x, p, "-" + mk, color=col, lw=1.8, ms=6.5, mec="w", label=lab(c))
        ax.set_xlim(8, 62); ax.set_ylim(-4, 104); ax.set_xticks(range(10, 61, 10)); ax.set_xticklabels(["%d°" % v for v in range(10, 61, 10)]); ax.set_xlabel("height of the Sun over the middle of the path"); ax.set_title(tt, fontsize=9.5, loc="left"); ax.grid(alpha=.2); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False)
    axs[0].set_yticks(range(0, 101, 25)); axs[0].set_yticklabels(["%d%%" % v for v in range(0, 101, 25)]); axs[0].set_ylabel("share that are rises (the rest are dips)"); save(fig, "direction.png")


def work_out(R, N):
    chans = sorted({r["chan"] for r in R}, key=lambda c: (("UKRAA", "SSID", "LOOP").index(c.split("_")[0]), TX[c.split("_")[1]][2])); g = np.random.default_rng(1)
    S = dict(periods=periods(R, N, chans), size={c: size(R, c, g) for c in chans}, direction={c: direction(R, c) for c in chans}, direction_loop={c: direction(R, c, False) for c in chans if c.startswith("LOOP")}, usual={c: int(usual(R, c)) for c in chans}, counts=counts(R))
    S["deepest"] = {"%s %s" % (c, cl): deepest(R, c, lo, hi, g) for c in ("UKRAA_DHO23.4", "SSID_DHO23.4") for cl, lo, hi in (("C", 1e-6, 1e-5), ("M", 1e-5, 1e-4), ("X", 1e-4, 1))}
    return S


if __name__ == "__main__":
    a = sys.argv[1:]; R = json.load(open(a[0] if a else os.path.join(OUT, "flare_responses.json"))); N = clean_null(json.load(open(a[1] if a else os.path.join(OUT, "flare_responses_null.json")))); S = work_out(R, N)
    json.dump(S, open(a[2] if a else os.path.join(OUT, "statements.json"), "w"), indent=1)
    if not a: figures(S)
    for c, v in S["periods"].items(): print(c, {k: "%d of %d = %.0f%% (%.0f to %.0f), fakes %.1f%% of %d" % (q["seen"], q["judged"], 100*q["share"], *(100*x for x in q["range"]), 100*(q["fakes"]["share"] or 0), q["fakes"]["judged"]) for k, q in v.items()})
    for c, v in S["size"].items(): print("size", c, v)
    for k in ("direction", "direction_loop"):
        for c, v in S[k].items(): print(k, c, "low %d/%d high %d/%d" % (*v["low"], *v["high"]), "to 2016 %s, since 2023 %s" % tuple("%d/%d %d/%d" % (*v[p]["low"], *v[p]["high"]) for p in ("to 2016", "since 2023")), v["bands"])
    for c, v in S["deepest"].items(): print("deepest", c, v)
    print("counts", S["counts"])
