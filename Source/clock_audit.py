# LRO VLF SID analysis - clock audit and clock-correction model  V1.0_151226
#
# Solar flares are sharp, independently timed markers (GOES time is GPS-disciplined).  For every flare >= C3 on a
# sunlit path, the first difference of the VLF signal is correlated with the first difference of log10 XRS-B flux over
# trial lags -170..+170 min.  All channels recorded by the same receiver/PC share one clock, so their |correlation|
# curves are summed per 10-day bin; the lag of the maximum is the bin's clock offset plus the ionospheric delay
# (the delay itself is found as the most common lag over the whole record, ~1 min).
# Bins with a clear peak (peak/scatter > 5) are accepted; the offset is then interpolated day by day between accepted
# bins (only across gaps of <= 45 days, and only where neighbouring bins agree within 10 min - otherwise the days in
# between are marked 'timing unverified' and left out of timing-sensitive work).  The corrections are written to
# data/clock_fix.json and applied by series.load().
import numpy as np, json, os
from numpy.lib.stride_tricks import sliding_window_view as swv
from common import *
from series import list_channels, load, chan_tx, chan_rx
from goes import load_xrs, load_flares

LAGS = np.arange(-170, 171)

BIN = 10   # days

DST = None
def flare_ccs(ch, xt, xb, flares):
    t, v = load_raw(ch)
    arr = np.full(t[-1]-t[0]+1, np.nan, np.float32); arr[t-t[0]] = v
    xa = np.full(xt[-1]-xt[0]+1, np.nan); xa[xt-xt[0]] = np.log10(xb)
    mid = gc_point(RX, TX[chan_tx(ch)][:2], 0.5)
    out = []
    for f in flares:
        if f["peak_flux"] < 3e-6: continue
        p = int(f["peak"]//60)
        if solar_zenith(f["peak"], *mid) > 80: continue
        a = p - 30 - 170 - t[0]; b = p + 60 + 170 - t[0]
        if a < 0 or b >= len(arr): continue
        xs = p - 30 - xt[0]
        if xs < 0 or xs + 91 >= len(xa): continue
        x = np.diff(xa[xs:xs+91])
        if not np.isfinite(x).all() or x.std() == 0: continue
        x = (x - x.mean())/x.std()
        seg = np.diff(arr[a:b+1].astype(float))
        W = swv(seg, 90)[170 + LAGS]                  # (n_lags, 90)
        ok = np.isfinite(W)
        frac = ok.mean(1)
        Wf = np.where(ok, W, 0.0); n = ok.sum(1).clip(1)
        mu = Wf.sum(1)/n
        sd = np.sqrt(np.where(ok, (W - mu[:, None])**2, 0).sum(1)/n)
        cc = (np.where(ok, (W - mu[:, None]), 0) @ x)/(n*np.where(sd > 0, sd, np.inf))
        cc[frac < 0.8] = np.nan
        if np.isfinite(cc).sum() < 250: continue
        out.append((p, np.abs(cc)))
    return out

def load_raw(ch):
    """quality-screened but NOT clock-corrected series"""
    import series
    keep = series.CLOCK_FIX
    p = os.path.join(DATA, "clock_fix.json")
    if os.path.exists(p): os.replace(p, p + ".bak")
    try:
        return series.load(ch, quality=True, timing=False)
    finally:
        if os.path.exists(p + ".bak"): os.replace(p + ".bak", p)

def peak(C):
    C0 = np.nanmedian(C); i = int(np.nanargmax(C))
    return int(LAGS[i]), float((C[i] - C0)/(np.nanstd(C) + 1e-9))

def model_receiver(rx, xt, xb, flares):
    rows = []
    for ch in list_channels():
        if chan_rx(ch) != rx: continue
        for p, cc in flare_ccs(ch, xt, xb, flares):
            rows.append((p, cc))
        print("  ", ch, len(rows), flush=True)
    if not rows: return None
    P = np.array([r[0] for r in rows]); CC = np.array([r[1] for r in rows])
    # ionospheric delay: the most common lag over the whole record (bins in which the clock is right dominate)
    bins = (P//1440)//BIN
    res = []
    for b in np.unique(bins):
        k = bins == b
        C = np.nansum(CC[k], 0)
        lag, sn = peak(C)
        res.append(dict(bin=int(b), day0=int(b*BIN), n=int(k.sum()), lag=lag, snr=sn))
    lags = np.array([r["lag"] for r in res if r["snr"] > 5])
    vals, cnt = np.unique(lags, return_counts=True)
    iono = int(vals[np.argmax(cnt)]) if len(vals) else 1
    for r in res: r["offset"] = r["lag"] - iono
    return dict(iono_delay=iono, bins=res)

def dst_days(y0=2010, y1=2030):
    """UK/EU clock-change days (unix day numbers): last Sundays of March and October"""
    out = []
    for y in range(y0, y1+1):
        for m in (3, 10):
            d = np.datetime64(f"{y}-{m+1:02d}-01") - np.timedelta64(1, "D")
            while (d.astype("datetime64[D]").astype(int) + 4) % 7 != 0: d -= np.timedelta64(1, "D")   # Sunday
            out.append(int(d.astype("datetime64[D]").astype(int)))
    return np.array(out)

def build_fixes(model, rx, iono=1):
    """per-day offsets -> list of (first_minute, last_minute, shift) to apply; plus unverified days.
    A bin is accepted when its peak is clear (snr > 5) AND a neighbouring clear bin within 40 days agrees with it
    (within 8 min + 0.6 min per day of separation, which allows a drifting PC clock).  Between consecutive accepted
    bins the offset is interpolated linearly when the change is consistent with a drift (|change| <= 8 + 0.6/day,
    gap <= 120 days); otherwise only the 5 days next to each bin are corrected and the rest is 'unverified'."""
    for b in model["bins"]: b["offset"] = b["lag"] - iono
    clear = [b for b in model["bins"] if b["snr"] > 5]
    days = np.array([b["day0"] + BIN/2 for b in clear], float); off = np.array([b["offset"] for b in clear], float)
    ok = np.zeros(len(clear), bool)
    for i in range(len(clear)):
        for j in range(len(clear)):
            if i != j and abs(days[i]-days[j]) <= 40 and abs(off[i]-off[j]) <= 8 + 0.6*abs(days[i]-days[j]): ok[i] = True; break
    days, off = days[ok], off[ok]
    for b, k in zip(clear, ok): b["accepted"] = bool(k)
    fixes, unverified = [], []
    if not len(days): return fixes, unverified, []
    d0 = int(min(b["day0"] for b in model["bins"])); d1 = int(max(b["day0"] for b in model["bins"])) + BIN
    per_day = {}
    for d in range(d0, d1):
        j = np.searchsorted(days, d)
        lo = j-1 if j > 0 else None; hi = j if j < len(days) else None
        s = None
        if lo is not None and hi is not None:
            gap = days[hi] - days[lo]; ch = off[hi] - off[lo]
            dst = [x for x in DST if days[lo] < x <= days[hi]]
            if abs(ch) <= 3 and gap <= 240: s = off[lo] + ch*(d - days[lo])/max(gap, 1)
            elif gap <= 120 and abs(ch) <= 8 + 0.6*gap: s = off[lo] + ch*(d - days[lo])/max(gap, 1)
            elif abs(abs(ch) - 60) <= 5 and len(dst) == 1: s = off[lo] if d < dst[0] else off[hi]   # clock change
            elif d - days[lo] <= 5: s = off[lo]
            elif days[hi] - d <= 5: s = off[hi]
        elif lo is not None and d - days[lo] <= 20: s = off[lo]
        elif hi is not None and days[hi] - d <= 20: s = off[hi]
        if s is None: unverified.append(d); continue
        s = int(round(s)); per_day[d] = s
        if s != 0: fixes.append((d*1440, d*1440 + 1439, -s))   # stamps late by s -> subtract
    return fixes, unverified, sorted(per_day.items())

DST = dst_days()

if __name__ == "__main__":
    xt, xb, _ = load_xrs(); fl = load_flares()
    allfix, allun, models = {}, {}, {}
    for rx in ("UKRAA", "SSID", "LOOP"):
        print(rx, flush=True)
        m = model_receiver(rx, xt, xb, fl); models[rx] = m
        fx, un, pdays = build_fixes(m, rx)
        m["per_day"] = pdays
        good = [b for b in m["bins"] if b.get("accepted")]
        print(f"{rx}: most common lag {m['iono_delay']} min (1 min assumed for all); {len(good)}/{len(m['bins'])} bins accepted; "
              f"{len(fx)} days corrected, {len(un)} days unverified", flush=True)
        print("   offsets:", " ".join(f"{str(np.datetime64(b['day0'],'D'))[2:]}:{b['offset']:+d}" for b in good), flush=True)
        for ch in list_channels():
            if chan_rx(ch) == rx: allfix[ch] = fx; allun[ch] = un
    json.dump(models, open(os.path.join(OUT, "clock_model.json"), "w"))
    json.dump(allfix, open(os.path.join(DATA, "clock_fix.json"), "w"))
    json.dump(allun, open(os.path.join(DATA, "clock_unverified.json"), "w"))
