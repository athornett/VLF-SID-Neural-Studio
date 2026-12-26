# LRO VLF SID analysis - 3D views of the relationships (matplotlib PNG + interactive plotly HTML)  V1.4_251226
#
# 1. Response surface: SID size (departure / pre-flare noise, in the channel's usual direction) against flare size
#    (log10 peak / pre-flare X-ray flux) and the path-midpoint solar zenith angle - binned medians of ALL daylit flares
#    (not only detections, so no selection bias).  V1.3 fitted a power law here.  It left out the groups with a middle size of 0.2 or less and did not
#    describe the strongest flares, so V1.4 has no law: statements.py compares flares that raise the X-rays tenfold and threefold instead.
# 2. Detection-probability surface P(SID | flare size, zenith angle), two-variable logistic fit, three receivers on DHO38.
# 3. Sluggishness: tau of detected SIDs against flare size and zenith angle.
# 4. Superposed-epoch landscape: median departure against time from the X-ray peak and flare size.
# 5. The paths: great circles from the transmitters to Lichfield on two globes (2012 to 2016, and since 2023), height = share of M/X flares that gave a SID
#    on the SuperSID, the only receiver that recorded in both periods.  (V1.3 had one figure for all years, which hid what happened to the American signal.)
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from series import chan_rx, chan_tx
from calibrate import usable
import plotly.graph_objects as go

FIG = os.path.join(OUT, "fig"); H3 = os.path.join(OUT, "fig3d")
os.makedirs(FIG, exist_ok=True); os.makedirs(H3, exist_ok=True)
NAME = {"UKRAA": "UKRAA receiver", "SSID": "SuperSID", "LOOP": "134 cm loop"}


def lab(ch):
    return f"{NAME[chan_rx(ch)]} · {TX[chan_tx(ch)][3]} {TX[chan_tx(ch)][2]:g} kHz"


def daylit(R, ch):
    return [r for r in R if r["chan"] == ch and usable(r) and r["dlogF"] > 0]


def orient(R, ch):
    k = [r["k"] for r in R if r["chan"] == ch and r.get("det")]
    return -1.0 if (k and np.median(k) < 0) else 1.0


def html(fig, name, title):
    fig.update_layout(title=title, template="plotly_white", margin=dict(l=0, r=0, t=50, b=0), height=720)
    p = os.path.join(H3, name)
    fig.write_html(p, include_plotlyjs=True, full_html=True)
    return p


def response_surface(R, ch):
    d = daylit(R, ch); s = orient(R, ch)
    x = np.array([r["dlogF"] for r in d]); y = np.array([r["chi_mid"] for r in d])
    z = np.array([s*np.sign(r["k"])*r["amp_sig"] for r in d])
    z = np.clip(z, -30, 60)
    xe = np.linspace(0, 2.0, 9); ye = np.linspace(min(15, y.min()), 90, 9)
    Z = np.full((len(ye)-1, len(xe)-1), np.nan)
    for i in range(len(ye)-1):
        for j in range(len(xe)-1):
            m = (y >= ye[i]) & (y < ye[i+1]) & (x >= xe[j]) & (x < xe[j+1])
            if m.sum() >= 8: Z[i, j] = np.median(z[m])
    XC, YC = np.meshgrid(0.5*(xe[1:]+xe[:-1]), 0.5*(ye[1:]+ye[:-1])); way = "dips count as plus" if s < 0 else "rises count as plus"
    # PNG
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x, y, z, s=3, c=z, cmap="viridis", alpha=0.25, vmin=-5, vmax=20)
    ax.plot_surface(XC, YC, np.where(np.isfinite(Z), Z, np.nan), cmap="plasma", alpha=0.85, edgecolor="k", lw=0.3)
    ax.set_xlabel("flare size  log10(F/F$_{pre}$)"); ax.set_ylabel("path zenith angle χ (°)"); ax.set_zlabel("SID size / noise")
    ax.set_zlim(-5, 30); ax.view_init(25, -55)
    ax.set_title(f"SID size vs flare size and Sun height — {lab(ch)}\n(points: flares; surface: middle values; {way})", fontsize=9)
    p = os.path.join(FIG, f"3d_response_{ch}.png"); fig.savefig(p, bbox_inches="tight", dpi=110); plt.close(fig)
    # HTML
    f = go.Figure([go.Scatter3d(x=x, y=y, z=z, mode="markers", name="flares",
                                marker=dict(size=2, color=z, colorscale="Viridis", cmin=-5, cmax=20, opacity=0.4)),
                   go.Surface(x=XC, y=YC, z=Z, colorscale="Plasma", opacity=0.85, name="binned median", showscale=False)])
    f.update_layout(scene=dict(xaxis_title="flare size log10(F/Fpre)", yaxis_title="zenith angle χ (deg)",
                               zaxis_title="SID size / noise", zaxis=dict(range=[-5, 30])))
    h = html(f, f"3d_response_{ch}.html", f"SID size vs flare size and solar zenith angle — {lab(ch)} ({way})")
    return p, h, dict(plus=way, flares=len(d))


def detection_surface(R, chans):
    from scipy.optimize import minimize
    xs = np.linspace(-6, -3.5, 40); ys = np.linspace(20, 90, 40); XX, YY = np.meshgrid(xs, ys)
    fig = plt.figure(figsize=(8.5, 6)); ax = fig.add_subplot(111, projection="3d")
    f = go.Figure(); cmaps = ["Blues", "Oranges", "Greens"]; mcol = ["#2a6fdb", "#d9480f", "#2b8a3e"]; fits = {}
    for k, ch in enumerate(chans):
        d = [r for r in daylit(R, ch) if r["peak_flux"] >= 1e-6]
        if len(d) < 50: continue
        lf = np.log10([r["peak_flux"] for r in d]); chi = np.array([r["chi_mid"] for r in d]); y = np.array([r["det"] for r in d], float)
        cz = np.cos(np.radians(chi))
        def nll(p):
            z = p[0] + p[1]*(lf + 5) + p[2]*cz; pr = np.clip(1/(1+np.exp(-z)), 1e-9, 1-1e-9)
            return -(y*np.log(pr) + (1-y)*np.log(1-pr)).sum()
        p = minimize(nll, [-2, 1, 1], method="Nelder-Mead").x
        fits[ch] = [float(v) for v in p]
        P = 1/(1+np.exp(-(p[0] + p[1]*(XX + 5) + p[2]*np.cos(np.radians(YY)))))
        ax.plot_surface(XX, YY, P, cmap=cmaps[k], alpha=0.55, edgecolor="none")
        ax.plot([], [], color=mcol[k], label=lab(ch))
        f.add_trace(go.Surface(x=XX, y=YY, z=P, colorscale=cmaps[k], opacity=0.7, showscale=False, name=lab(ch)))
        f.add_trace(go.Scatter3d(x=lf, y=chi, z=y + np.random.default_rng(0).uniform(-0.02, 0.02, len(y)), mode="markers",
                                 marker=dict(size=1.6, color=mcol[k], opacity=0.35), name=lab(ch) + " flares"))
    ax.set_xlabel("log10 GOES peak flux"); ax.set_ylabel("zenith angle χ (°)"); ax.set_zlabel("P(detected SID)")
    ax.set_xticks([-6, -5, -4]); ax.set_xticklabels(["C1", "M1", "X1"]); ax.view_init(22, -130); ax.legend(fontsize=7)
    ax.set_title("Detection probability vs flare class and Sun height (DHO38 23.4 kHz)", fontsize=9)
    p = os.path.join(FIG, "3d_detection.png"); fig.savefig(p, bbox_inches="tight", dpi=110); plt.close(fig)
    f.update_layout(scene=dict(xaxis_title="log10 GOES peak flux (-6=C1, -5=M1, -4=X1)", yaxis_title="zenith angle χ (deg)",
                               zaxis_title="P(detected SID)"))
    return p, html(f, "3d_detection.html", "Probability of a detected SID vs flare class and solar zenith angle (DHO38)"), fits


def tau_cloud(R):
    d = [r for r in R if r.get("det") and usable(r)]
    lf = np.log10([r["peak_flux"] for r in d]); chi = np.array([r["chi_mid"] for r in d]); tau = np.array([r["tau"] for r in d])
    rx = [chan_rx(r["chan"]) for r in d]; col = {"UKRAA": "#2a6fdb", "SSID": "#d9480f", "LOOP": "#2b8a3e"}
    j = np.random.default_rng(1).uniform(-0.12, 0.12, len(tau))
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    for k in col:
        m = np.array([x == k for x in rx])
        ax.scatter(lf[m], chi[m], np.log10(tau[m]) + j[m], s=5, c=col[k], alpha=0.5, label=NAME[k])
    ax.set_xlabel("log10 GOES peak flux"); ax.set_ylabel("zenith angle χ (°)"); ax.set_zlabel("log10 τ (min)")
    ax.legend(fontsize=7); ax.view_init(20, -60); ax.set_title("Ionospheric sluggishness τ of detected SIDs", fontsize=9)
    p = os.path.join(FIG, "3d_tau.png"); fig.savefig(p, bbox_inches="tight", dpi=110); plt.close(fig)
    f = go.Figure([go.Scatter3d(x=lf[np.array(rx) == k], y=chi[np.array(rx) == k], z=tau[np.array(rx) == k]*10**j[np.array(rx) == k],
                                mode="markers", marker=dict(size=2.5, color=col[k], opacity=0.6), name=NAME[k]) for k in col])
    f.update_layout(scene=dict(xaxis_title="log10 GOES peak flux", yaxis_title="zenith angle χ (deg)",
                               zaxis_title="τ (min)", zaxis_type="log"))
    return p, html(f, "3d_tau.html", "Ionospheric sluggishness τ of detected SIDs vs flare size and zenith angle")


def epoch_landscape(R, ch, sun=None):
    """sun: only flares with the Sun this many degrees up over the middle of the path; needed where the direction of the SIDs turns round with its height"""
    from series import load
    from goes import load_xrs
    t, v = load(ch); arr = np.full(t[-1]-t[0]+1, np.nan, np.float32); arr[t-t[0]] = v
    s = orient(R, ch)
    d = daylit(R, ch)
    edges = np.arange(-6.0, -3.49, 0.25); tt = np.arange(-40, 90)
    Z = np.full((len(edges)-1, len(tt)), np.nan); counts = []
    for i in range(len(edges)-1):
        rows = []
        for r in d:
            lf = np.log10(r["peak_flux"])
            if not (edges[i] <= lf < edges[i+1]) or r["chi_max"] > 80 or (sun and not sun[0] <= 90 - r["chi_mid"] < sun[1]): continue
            p = int(r["peak"]//60); a = p - 40 - t[0]
            if a < 0 or a + len(tt) > len(arr): continue
            w = arr[a:a+len(tt)].astype(float); pre = w[:25]
            if np.isfinite(pre).sum() < 15: continue
            rows.append(s*(w - np.nanmedian(pre))/(np.nanstd(pre) + 1e-9))
        counts.append(len(rows))
        if len(rows) >= 5: Z[i] = np.nanmedian(np.clip(rows, -50, 50), 0)
    Y = 0.5*(edges[1:]+edges[:-1])
    TT, YY = np.meshgrid(tt, Y)
    fig = plt.figure(figsize=(9, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(TT, YY, np.nan_to_num(Z), cmap="inferno", edgecolor="none", alpha=0.95)
    ax.set_xlabel("minutes from X-ray peak"); ax.set_ylabel("log10 GOES peak flux"); ax.set_zlabel("median SID / noise")
    ax.set_yticks([-6, -5, -4]); ax.set_yticklabels(["C1", "M1", "X1"]); ax.view_init(30, -120)
    when = "Sun %d to %d° up" % sun if sun else "χ < 80°"
    ax.set_title(f"How the SID grows with flare size — {lab(ch)} ({when})", fontsize=9)
    p = os.path.join(FIG, f"3d_epoch_{ch}.png"); fig.savefig(p, bbox_inches="tight", dpi=110); plt.close(fig)
    f = go.Figure([go.Surface(x=TT, y=YY, z=Z, colorscale="Inferno")])
    f.update_layout(scene=dict(xaxis_title="minutes from X-ray peak", yaxis_title="log10 GOES peak flux (-5 = M1)",
                               zaxis_title="median SID / noise"))
    return p, html(f, f"3d_epoch_{ch}.html", f"Superposed-epoch landscape — {lab(ch)} ({when})"), dict(zip([f"{e:.2f}" for e in Y], counts))


def globe_paths(R, rx="SSID"):
    """great-circle paths to Lichfield on two globes, one per recording period of the SuperSID; each path is a 'wall' whose height is the share of the M and X
    flares that gave a SID.  A path with too few such flares in a period to give a share is left out.  (The same shares with their ranges: seen_by_period.png)"""
    from plotly.subplots import make_subplots
    from statements import MIN_JUDGED, PERIODS, share, strong, year
    def xyz(lat, lon, r=1.0):
        la, lo = np.radians(lat), np.radians(lon)
        return r*np.cos(la)*np.cos(lo), r*np.cos(la)*np.sin(lo), r*np.sin(la)
    got = {}
    for nm, y0, y1 in PERIODS:
        q = {}
        for r in R:
            if chan_rx(r["chan"]) == rx and strong(r) and y0 <= year(r) <= y1: q.setdefault(chan_tx(r["chan"]), []).append(bool(r["det"]))
        got[nm] = {tx: share(sum(v), len(v)) for tx, v in q.items() if len(v) >= MIN_JUDGED}
    title = {"to 2016": "2012 to 2016", "since 2023": "since 2023"}; cm = plt.get_cmap("plasma"); top = max(v["share"] for q in got.values() for v in q.values())
    f = make_subplots(1, 2, specs=[[dict(type="scene"), dict(type="scene")]], subplot_titles=[title[k] + " (red dot: Lichfield)" for k in got], horizontal_spacing=0.01)
    u, w = np.mgrid[0:2*np.pi:120j, 0:np.pi:60j]
    for i, (nm, best) in enumerate(got.items()):
        at = dict(row=1, col=i + 1); names = {}
        f.add_trace(go.Surface(x=np.cos(u)*np.sin(w)*0.99, y=np.sin(u)*np.sin(w)*0.99, z=np.cos(w)*0.99, showscale=False,
                               colorscale=[[0, "#dbe7f3"], [1, "#9fbcd9"]], opacity=1.0, hoverinfo="skip"), **at)
        for la in range(0, 90, 10):                         # graticule every 10 degrees
            lo = np.linspace(-180, 180, 181); gx, gy, gz = xyz(np.full_like(lo, la), lo, 1.0); f.add_trace(go.Scatter3d(x=gx, y=gy, z=gz, mode="lines", line=dict(color="#8aa0b8", width=1), hoverinfo="skip"), **at)
        for lo0 in range(-180, 180, 20):
            la = np.linspace(0, 88, 60); gx, gy, gz = xyz(la, np.full_like(la, lo0), 1.0); f.add_trace(go.Scatter3d(x=gx, y=gy, z=gz, mode="lines", line=dict(color="#8aa0b8", width=1), hoverinfo="skip"), **at)
        for tx, v in sorted(best.items()):
            fr = v["share"]; lat, lon = TX[tx][0], TX[tx][1]; nice = f"{TX[tx][3]} {TX[tx][2]:g} kHz"
            pts = np.array([gc_point(RX, (lat, lon), s) for s in np.linspace(0, 1, 60)])
            X, Y, Z = xyz(pts[:, 0], pts[:, 1]); X2, Y2, Z2 = xyz(pts[:, 0], pts[:, 1], 1 + 0.35*fr)
            words = (f"{nice} ({TX[tx][4]}), {title[nm]}:<br>{100*fr:.0f}% of {v['judged']} M and X flares gave a SID "
                     f"(95% range {100*v['range'][0]:.0f} to {100*v['range'][1]:.0f}%)<br>{NAME[rx]}")
            f.add_trace(go.Mesh3d(x=np.r_[X, X2], y=np.r_[Y, Y2], z=np.r_[Z, Z2],
                                  i=list(range(59)) + list(range(1, 60)), j=list(range(1, 60)) + list(range(61, 120)),
                                  k=list(range(60, 119)) + list(range(60, 119)), color=matplotlib.colors.to_hex(cm(0.9*fr/top)), opacity=0.8, name=nice, hovertext=words, hoverinfo="text"), **at)
            names.setdefault((round(lat), round(lon)), []).append((float(X2[-1]), float(Y2[-1]), float(Z2[-1]), f"{TX[tx][3]} {TX[tx][2]:g}: {100*fr:.0f}%", words))
        side = {(55, -3): "top left", (47, 2): "bottom right", (53, 8): "middle right", (49, 3): "middle right", (45, -67): "top right"}
        for place, q in names.items():                      # signals from the same place share one label, at the top of the highest wall
            x, y, z = max((a[:3] for a in q), key=lambda p: p[2]*p[2] + p[1]*p[1] + p[0]*p[0])
            f.add_trace(go.Scatter3d(x=[1.02*x], y=[1.02*y], z=[1.02*z], mode="text", text=["<br>".join(a[3] for a in q)], textposition=side.get(place, "top center"), textfont=dict(size=11), hovertext="<br><br>".join(a[4] for a in q), hoverinfo="text"), **at)
        Xr, Yr, Zr = xyz(*RX)
        f.add_trace(go.Scatter3d(x=[Xr], y=[Yr], z=[Zr*1.01], mode="markers", marker=dict(size=5, color="red"), hoverinfo="skip"), **at)
    view = dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, aspectmode="data", camera=dict(eye=dict(x=0.93, y=-0.46, z=1.08), center=dict(x=0.20, y=-0.07, z=0.30)))
    f.update_layout(scene=view, scene2=view, showlegend=False)
    return html(f, "3d_paths_globe.html", f"Paths to Lichfield Radio Observatory, {NAME[rx]} — wall height = share of the M and X flares that gave a SID"), got


def main():
    R = json.load(open(os.path.join(OUT, "flare_responses.json")))
    res = {}
    for ch in ("UKRAA_DHO23.4", "SSID_DHO23.4", "SSID_GQD19.6", "SSID_NAA24.0"):
        res["response_" + ch] = response_surface(R, ch)
    res["detection"] = detection_surface(R, ["UKRAA_DHO23.4", "SSID_DHO23.4", "LOOP_DHO23.4"])
    res["tau"] = tau_cloud(R)
    res["epoch_UKRAA"] = epoch_landscape(R, "UKRAA_DHO23.4")
    res["epoch_SSID_GQD"] = epoch_landscape(R, "SSID_GQD19.6", (10, 30))     # with a low Sun nearly all SIDs of this signal are dips; with a high Sun most are rises
    res["globe"] = globe_paths(R)
    json.dump(res, open(os.path.join(OUT, "results_3d.json"), "w"), indent=1, default=str)
    for k, v in res.items(): print(k, v[-1] if len(v) > 2 else "")


if __name__ == "__main__":
    main()
