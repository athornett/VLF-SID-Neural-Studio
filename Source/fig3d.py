# LRO VLF SID analysis - 3D views of the relationships (matplotlib PNG + interactive plotly HTML)  V1.0_151226
#
# 1. Response surface: SID size (departure / pre-flare noise, in the channel's usual direction) against flare size
#    (log10 peak / pre-flare X-ray flux) and the path-midpoint solar zenith angle - binned medians of ALL daylit flares
#    (not only detections, so no selection bias), with the fitted law  size = a * dlogF^b * cos(chi)^c.
# 2. Detection-probability surface P(SID | flare size, zenith angle), two-variable logistic fit, three receivers on DHO38.
# 3. Sluggishness: tau of detected SIDs against flare size and zenith angle.
# 4. Superposed-epoch landscape: median departure against time from the X-ray peak and flare size.
# 5. The paths: great circles from the transmitters to Lichfield on a globe, height = fraction of M/X flares detected.
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from series import chan_rx, chan_tx
import plotly.graph_objects as go

FIG = os.path.join(OUT, "fig"); H3 = os.path.join(OUT, "fig3d")
os.makedirs(FIG, exist_ok=True); os.makedirs(H3, exist_ok=True)
NAME = {"UKRAA": "UKRAA receiver", "SSID": "SuperSID", "LOOP": "134 cm loop"}


def lab(ch):
    return f"{NAME[chan_rx(ch)]} · {TX[chan_tx(ch)][3]} {TX[chan_tx(ch)][2]:g} kHz"


def daylit(R, ch):
    return [r for r in R if r["chan"] == ch and r["chi_max"] < 90 and not r["contaminated"] and r["dlogF"] > 0]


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
    # law: size = a * dlogF^b * cos(chi)^c  (fit on positive medians, log space)
    XC, YC = np.meshgrid(0.5*(xe[1:]+xe[:-1]), 0.5*(ye[1:]+ye[:-1]))
    ok = np.isfinite(Z) & (Z > 0.2)
    law = None
    if ok.sum() >= 6:
        A = np.c_[np.ones(ok.sum()), np.log(XC[ok]), np.log(np.cos(np.radians(YC[ok])))]
        c = np.linalg.lstsq(A, np.log(Z[ok]), rcond=None)[0]
        law = dict(a=float(np.exp(c[0])), b=float(c[1]), c=float(c[2]))
    # PNG
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x, y, z, s=3, c=z, cmap="viridis", alpha=0.25, vmin=-5, vmax=20)
    ax.plot_surface(XC, YC, np.where(np.isfinite(Z), Z, np.nan), cmap="plasma", alpha=0.85, edgecolor="k", lw=0.3)
    ax.set_xlabel("flare size  log10(F/F$_{pre}$)"); ax.set_ylabel("path zenith angle χ (°)"); ax.set_zlabel("SID size / noise")
    ax.set_zlim(-5, 30); ax.view_init(25, -55)
    ax.set_title(f"SID size vs flare size and Sun height — {lab(ch)}" +
                 (f"\nlaw: {law['a']:.2f}·dlogF^{law['b']:.2f}·cos(χ)^{law['c']:.2f}" if law else ""), fontsize=9)
    p = os.path.join(FIG, f"3d_response_{ch}.png"); fig.savefig(p, bbox_inches="tight", dpi=110); plt.close(fig)
    # HTML
    f = go.Figure([go.Scatter3d(x=x, y=y, z=z, mode="markers", name="flares",
                                marker=dict(size=2, color=z, colorscale="Viridis", cmin=-5, cmax=20, opacity=0.4)),
                   go.Surface(x=XC, y=YC, z=Z, colorscale="Plasma", opacity=0.85, name="binned median", showscale=False)])
    f.update_layout(scene=dict(xaxis_title="flare size log10(F/Fpre)", yaxis_title="zenith angle χ (deg)",
                               zaxis_title="SID size / noise", zaxis=dict(range=[-5, 30])))
    h = html(f, f"3d_response_{ch}.html", f"SID size vs flare size and solar zenith angle — {lab(ch)}")
    return p, h, law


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
    d = [r for r in R if r.get("det") and r["chi_max"] < 90 and not r["contaminated"]]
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


def epoch_landscape(R, ch):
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
            if not (edges[i] <= lf < edges[i+1]) or r["chi_max"] > 80: continue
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
    ax.set_title(f"How the SID grows with flare size — {lab(ch)} (χ < 80°)", fontsize=9)
    p = os.path.join(FIG, f"3d_epoch_{ch}.png"); fig.savefig(p, bbox_inches="tight", dpi=110); plt.close(fig)
    f = go.Figure([go.Surface(x=TT, y=YY, z=Z, colorscale="Inferno")])
    f.update_layout(scene=dict(xaxis_title="minutes from X-ray peak", yaxis_title="log10 GOES peak flux (-5 = M1)",
                               zaxis_title="median SID / noise"))
    return p, html(f, f"3d_epoch_{ch}.html", f"Superposed-epoch landscape — {lab(ch)}"), dict(zip([f"{e:.2f}" for e in Y], counts))


def globe_paths(R):
    """great-circle paths to Lichfield on a globe; each path drawn as a 'wall' whose height is the fraction of
    M/X flares detected (SuperSID / loop / UKRAA, best receiver per transmitter)"""
    def xyz(lat, lon, r=1.0):
        la, lo = np.radians(lat), np.radians(lon)
        return r*np.cos(la)*np.cos(lo), r*np.cos(la)*np.sin(lo), r*np.sin(la)
    frac = {}
    for r in R:
        if r["chi_max"] < 85 and not r["contaminated"] and r["peak_flux"] >= 1e-5:
            frac.setdefault(r["chan"], []).append(r["det"])
    best = {}
    for ch, v in frac.items():
        if len(v) >= 10:
            tx = chan_tx(ch); best[tx] = max(best.get(tx, (0, "")), (float(np.mean(v)), ch))
    f = go.Figure()
    u, w = np.mgrid[0:2*np.pi:120j, 0:np.pi:60j]
    f.add_trace(go.Surface(x=np.cos(u)*np.sin(w)*0.99, y=np.sin(u)*np.sin(w)*0.99, z=np.cos(w)*0.99, showscale=False,
                           colorscale=[[0, "#dbe7f3"], [1, "#9fbcd9"]], opacity=1.0, hoverinfo="skip"))
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(np.cos(u)*np.sin(w), np.sin(u)*np.sin(w), np.cos(w), color="#cfdff0", alpha=0.25, edgecolor="none")
    cm = plt.get_cmap("plasma")
    for tx, (fr, ch) in sorted(best.items()):
        lat, lon = TX[tx][0], TX[tx][1]
        pts = np.array([gc_point(RX, (lat, lon), s) for s in np.linspace(0, 1, 60)])
        X, Y, Z = xyz(pts[:, 0], pts[:, 1]); X2, Y2, Z2 = xyz(pts[:, 0], pts[:, 1], 1 + 0.35*fr)
        col = matplotlib.colors.to_hex(cm(fr))
        f.add_trace(go.Mesh3d(x=np.r_[X, X2], y=np.r_[Y, Y2], z=np.r_[Z, Z2],
                              i=list(range(59)) + list(range(1, 60)), j=list(range(1, 60)) + list(range(61, 120)),
                              k=list(range(60, 119)) + list(range(60, 119)), color=col, opacity=0.8,
                              name=f"{TX[tx][3]} {TX[tx][2]:g} kHz", hovertext=f"{TX[tx][3]} {TX[tx][2]:g} kHz ({TX[tx][4]}): "
                              f"{100*fr:.0f}% of M/X flares detected ({lab(ch)})", hoverinfo="text"))
        f.add_trace(go.Scatter3d(x=[X[-1]], y=[Y[-1]], z=[Z[-1]*1.01], mode="text", text=[f"{TX[tx][3]}"], showlegend=False))
        for a in range(0, 60, 3): ax.plot([X[a], X2[a]], [Y[a], Y2[a]], [Z[a], Z2[a]], color=col, lw=1.5)
        ax.plot(X2, Y2, Z2, color=col, lw=2); ax.text(X[-1], Y[-1], Z[-1], TX[tx][3], fontsize=7)
    Xr, Yr, Zr = xyz(*RX)
    f.add_trace(go.Scatter3d(x=[Xr], y=[Yr], z=[Zr*1.01], mode="markers+text", text=["Lichfield"], marker=dict(size=5, color="red"),
                             name="Lichfield Radio Observatory"))
    ax.scatter([Xr], [Yr], [Zr], c="r", s=30); ax.text(Xr, Yr, Zr, " Lichfield", fontsize=8)
    for la in range(-10, 90, 10):                       # graticule every 10 degrees
        lo = np.linspace(-180, 180, 361); gx, gy, gz = xyz(np.full_like(lo, la), lo, 1.001); ax.plot(gx, gy, gz, color="#8aa", lw=0.4)
    for lo0 in range(-180, 180, 10):
        la = np.linspace(-10, 90, 101); gx, gy, gz = xyz(la, np.full_like(la, lo0), 1.001); ax.plot(gx, gy, gz, color="#8aa", lw=0.4)
    cx, cy, cz = xyz(50.0, -22.0); hw = 0.34
    ax.set_box_aspect((1, 1, 1)); ax.view_init(50, -22); ax.set_axis_off()
    ax.set_xlim(cx-hw, cx+hw); ax.set_ylim(cy-hw, cy+hw); ax.set_zlim(cz-hw, cz+hw)
    ax.set_title("VLF paths to Lichfield: wall height and colour = fraction of M/X flares detected", fontsize=9)
    p = os.path.join(FIG, "3d_paths_globe.png"); fig.savefig(p, bbox_inches="tight", dpi=110); plt.close(fig)
    f.update_layout(scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, aspectmode="data",
                               camera=dict(eye=dict(x=0.9, y=-0.6, z=1.2))))
    return p, html(f, "3d_paths_globe.html", "VLF paths to Lichfield Radio Observatory — wall height = fraction of M/X flares detected"), \
        {tx: v[0] for tx, v in best.items()}


def main():
    R = json.load(open(os.path.join(OUT, "flare_responses.json")))
    res = {}
    for ch in ("UKRAA_DHO23.4", "SSID_DHO23.4", "SSID_GQD19.6", "SSID_NAA24.0"):
        res["response_" + ch] = response_surface(R, ch)
    res["detection"] = detection_surface(R, ["UKRAA_DHO23.4", "SSID_DHO23.4", "LOOP_DHO23.4"])
    res["tau"] = tau_cloud(R)
    res["epoch_UKRAA"] = epoch_landscape(R, "UKRAA_DHO23.4")
    res["epoch_SSID_GQD"] = epoch_landscape(R, "SSID_GQD19.6")
    res["globe"] = globe_paths(R)
    json.dump(res, open(os.path.join(OUT, "results_3d.json"), "w"), indent=1, default=str)
    for k, v in res.items(): print(k, v[-1] if len(v) > 2 else "")


if __name__ == "__main__":
    main()
