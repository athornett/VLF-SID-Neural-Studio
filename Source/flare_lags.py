# LRO VLF SID analysis - how well each flare lines up with a VLF channel at every trial clock error  V1.2_241226
#
# GOES time is exact, so solar flares are time marks.  For every flare the minute-to-minute change of the VLF signal is
# correlated with the change of log10 X-ray flux at trial lags; a clear peak of the summed |correlation| gives the clock.
import numpy as np
from common import *

def flare_lags(t, v, tx, flares, xt, xb, max_lag=170, min_flux=3e-6, rx_pos=RX, d0=None, d1=None, shift=0):
    """-> (peak minutes, peak fluxes, |correlation| [flares x lags]) for daylight flares; lags -max_lag..max_lag.
    shift (minutes): look at the VLF data that much later instead, where there is no such flare (chance test)"""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    LAGS = np.arange(-max_lag, max_lag + 1); t = np.asarray(t, np.int64); P, F, C = [], [], []
    if len(t) < 500: return np.zeros(0, np.int64), np.zeros(0), np.zeros((0, len(LAGS)))
    arr = np.full(t[-1]-t[0]+1, np.nan, np.float32); arr[t-t[0]] = v
    xa = np.full(xt[-1]-xt[0]+1, np.nan); xa[xt-xt[0]] = np.log10(xb); mid = gc_point(rx_pos, TX[tx][:2], 0.5)
    for f in flares:
        if f["peak_flux"] < min_flux: continue
        p = int(f["peak"]//60)
        if (d0 is not None and p < d0*1440) or (d1 is not None and p >= d1*1440): continue
        a = p + shift - 30 - max_lag - t[0]; b = a + 90 + 2*max_lag
        if a < 0 or b >= len(arr): continue
        if solar_zenith(f["peak"], *mid) > 80: continue
        xs = p - 30 - xt[0]
        if xs < 0 or xs + 91 >= len(xa): continue
        x = np.diff(xa[xs:xs+91])
        if not np.isfinite(x).all() or x.std() == 0: continue
        x = (x - x.mean())/x.std(); w = swv(np.diff(arr[a:b+1].astype(float)), 90)[max_lag + LAGS]
        ok = np.isfinite(w); n = ok.sum(1).clip(1); wf = np.where(ok, w, 0.0); mu = wf.sum(1)/n
        sd = np.sqrt(np.where(ok, (w - mu[:, None])**2, 0).sum(1)/n)
        cc = (np.where(ok, w - mu[:, None], 0) @ x)/(n*np.where(sd > 0, sd, np.inf)); cc[ok.mean(1) < 0.8] = np.nan
        if np.isfinite(cc).mean() >= 0.73: P.append(p); F.append(f["peak_flux"]); C.append(np.abs(cc).astype(np.float32))
    return np.array(P, np.int64), np.array(F), (np.array(C) if C else np.zeros((0, len(LAGS))))

def clear_peak(C, max_lag=170):
    """(lag of the best match, peak/scatter) of the summed curves"""
    s = np.nansum(C, 0); i = int(np.nanargmax(s))
    return i - max_lag, float((s[i] - np.nanmedian(s))/(np.nanstd(s) + 1e-9))

def lag_path(day, C, w, d0, d1, breaks=(), max_lag=170, delay=2, restart=25.0):
    """The best continuous path  lag(day) = true time - stamp >= 0  for a clock that falls behind by 0-6 min a day and is put
    right at restarts.  day, w: day and weight of each flare curve in C; breaks: (day, offset, score) from DHO38's break;
    delay: mean delay of the ionosphere's response."""
    days = np.arange(d0, d1); L = np.arange(0, max_lag - 4); E = np.zeros((len(days), len(L)))
    C = C - np.nanmedian(C, 1, keepdims=True); C = C/(1.4826*np.nanmedian(np.abs(C), 1, keepdims=True) + 1e-9)
    C = np.clip(np.where(np.isfinite(C), C, 0), -3, 6)
    for d, c, ww in zip(day, C, w):
        if d0 <= d < d1: E[d - d0] += ww*c[max_lag - L + delay]/3
    for d, o, s in breaks:
        if d0 <= d < d1: E[int(d) - d0] += min(s, 8)*1.2*np.exp(-0.5*((L + o)/3.0)**2)
    T = np.zeros_like(E); prev = np.zeros(E.shape, int); T[0] = E[0]
    for i in range(1, len(days)):
        m = int(T[i-1].argmax())
        for j in range(len(L)):
            a = max(0, j - 6); c = T[i-1, a:j+1] - 0.15*np.abs(j - np.arange(a, j+1) - 1.0); k = int(c.argmax())
            T[i, j] = c[k]; prev[i, j] = a + k
            if j < 4 and T[i-1, m] - restart > T[i, j]: T[i, j] = T[i-1, m] - restart; prev[i, j] = m
        T[i] += E[i]
    j = int(T[-1].argmax()); out = [j]
    for i in range(len(days) - 1, 0, -1): j = prev[i, j]; out.append(j)
    return days, np.array(out[::-1], float)
