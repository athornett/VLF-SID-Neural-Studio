# SPDX-License-Identifier: AGPL-3.0-only
# LRO VLF SID analysis - spells in which a transmitter was silent, and the second source on 24.0 kHz (SuperSID)  V1.4_251226
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
#
# V1.3 kept long spells at a low level as good data, and a flare in them counted as "not seen".  Which level is the transmitter?
#
# FRANCE AND BRITAIN (18.3, 19.6, 20.9, 21.75, 22.1 kHz).  The low level is the receiver's own noise, so the transmitter was silent.
#   The noise is known: DHO38 (23.4 kHz) is off the air 07:00-08:00 UT every day, and what the receiver shows from 07:07 to 07:47 UT
#   is noise (the lowest of its signals in that time, middle of the days within a week).  Two signs, neither of which looks at flares:
#   1  up to 2016, when these stations stood 10-30 dB above the noise: a sudden change (4 dB or more within 2 minutes, or across a gap
#      in the recording) between a station on the air (8 dB or more above the noise for 40% of the day beside it) and the noise (within
#      4 dB), which the other signals do not share.  Silent until the station is back (8 dB or more above the noise for 25% of a day).
#   2  any year: a flat line at the noise, day and night: for 24 hours 90% of the minutes within 2 dB of the noise and no daily rhythm
#      (90th minus 10th percentile 2.5 dB or less).  A signal that is received is 5-15 dB stronger at night than by day.
#   Bursts of up to three hours inside a silent spell are left out with it.  The American and the Icelandic signals are too weak for
#   this: they are often no stronger than the noise although they are received, so nothing is left out for them.
# USA (24.0 kHz), 1 August 2023 to 31 March 2025.  Here the HIGH level is not the transmitter: it comes on suddenly at fixed clock
#   times (they moved with the UK's clock changes, not with those of the USA), and it lacks the weekly pause of the American
#   station.  A second source near the receiver covers the station: minutes at 52 dB or more are left out.  The low level stays in.
#
# Writes spells.py (used by the quality screen and by the program) and tables/LRO_silent_transmitters_V1.0_251226.csv.
# Times are UT on the corrected clock.  Usage: python silent.py
import csv, json, os, sys, numpy as np
from scipy.ndimage import median_filter
from common import *
from series import list_channels
from screen import _runs, find_steps

NEAR = ("SSID_HWU18.3", "SSID_GQD19.6", "SSID_FTA20.9", "SSID_HWU21.75", "SSID_GQD22.1")
MIN = lambda s: int(np.datetime64(s.replace(" ", "T")).astype("datetime64[m]").astype(np.int64))
STR = lambda m: str(np.datetime64(int(m), "m")).replace("T", " ")
SECOND = {"SSID_NAA24.0": ("2023-08-01 00:00", "2025-03-31 23:59", 52.0)}
LAST = MIN("2025-04-01 00:00")                 # from June 2025 the SuperSID's files are on another scale: its signals cannot be compared with each other
EVENTS_TO = MIN("2017-01-01 00:00")
JUMP, NOISE, CLEAR, ON, STAY = 4.0, 4.0, 5.0, 8.0, 6.0                  # dB: sudden change; at the noise; clear of it; on the air; still silent
ON_SHARE, BACK, HOUR, ALONE, DRIFT = 0.4, 0.25, 0.8, 1.5, 6.0
FLAT, FLAT_SHARE, RHYTHM, BURST, EDGE = 2.0, 0.9, 2.5, 180, 150

def corrected(name):
    """every recorded minute of a channel on the corrected clock"""
    z = np.load(list_channels()[name]); t = z["t"].astype(np.int64); v = z["v"].astype(float); u = t.copy()
    for a, b, s in json.load(open(os.path.join(DATA, "clock_fix.json"))).get(name, []): i, j = np.searchsorted(t, [a, b + 1]); u[i:j] = t[i:j] + int(s)
    o = np.argsort(u, kind="stable"); w, i = np.unique(u[o], return_index=True); return w, v[o[i]]

def grid(t, v): a = np.full(int(t[-1] - t[0]) + 1, np.nan); a[t - t[0]] = v; return a, int(t[0])

def receiver_noise(C, w=7):
    """the receiver's own noise per day.  C: {channel: (minutes, dB)} -> days, dB"""
    X = {}
    for ch, (t, v) in C.items():
        if ch == "SSID_TFK37.5": continue                                   # far from the other frequencies
        m = t % 1440; k = (m >= 427) & (m < 468) & np.isfinite(v); d, x = t[k]//1440, v[k]; u, s, n = np.unique(d, return_index=True, return_counts=True)
        for a, i, c in zip(u, s, n):
            if c >= 20: X[int(a)] = min(X.get(int(a), 1e9), float(np.median(x[i:i+c])))
    D = np.array(sorted(X), int); L = np.array([X[d] for d in D]); return D, np.array([np.median(L[np.abs(D - d) <= w]) for d in D])

def noise_at(m, noise):
    D, L = noise; d = m//1440; j = np.clip(np.searchsorted(D, d), 0, len(D) - 1); i = np.clip(j - 1, 0, len(D) - 1)
    q = np.where(np.abs(D[j] - d) <= np.abs(D[i] - d), j, i); return np.where(np.abs(D[q] - d) <= 10, L[q], np.nan)

def change(G, m, m2, w):
    """middle size of the change of the other signals from the w minutes before m to the w minutes after m2"""
    d = []
    for a, t0 in G:
        p, q = a[max(m - t0 - w, 0): max(m - t0 - 1, 0)], a[max(m2 - t0 + 2, 0): max(m2 - t0 + w + 1, 0)]; p, q = p[np.isfinite(p)], q[np.isfinite(q)]
        if len(p) > w//3 and len(q) > w//3: d.append(abs(np.median(q) - np.median(p)))
    return float(np.median(d)) if len(d) >= 2 else np.nan

def spells(t, v, noise, G):
    """silent spells of one signal -> [(first minute, last minute, sign)]; G: grids of the receiver's other signals"""
    a, t0 = grid(t, v); n = len(a); ok = np.isfinite(a); i = np.arange(n); N = noise_at(t0 + i, noise); f = median_filter(np.interp(i, i[ok], a[ok]), 5, mode="nearest")
    E = np.where(ok, f - N, np.nan); kn = np.isfinite(E); low, high = np.where(kn, E, -99), np.where(kn, E, 99); C = lambda k: np.r_[0, np.cumsum(k)]; ck, con, ccl = C(kn), C(low >= ON), C(low >= CLEAR)
    def share(c, x, y, least): x, y = max(0, x), min(n, y); q = ck[y] - ck[x] if y > x else 0; return (c[y] - c[x])/q if q >= least else np.nan
    med = lambda x, y: float(np.median(f[max(x, 0): min(y, n)])) if min(y, n) > max(x, 0) else np.inf
    A, B = _runs(low > STAY); k = (B - A + 1) >= 5; HA, HB = A[k], B[k]; up = np.zeros(n, bool)                         # well above the noise for 5 minutes or more
    for p, q in zip(HA, HB): up[p: q+1] = True
    # 1  sudden changes (and changes hidden in a gap of up to 3 days) between a station on the air and the noise
    sm, sz = find_steps(t, v); ev = [(int(m), int(m), float(z)) for m, z in zip(sm - t0, sz) if abs(z) >= JUMP]
    for x, y in zip(*_runs(~ok)):
        if 10 <= y - x + 1 <= 4320 and x > 60 and y + 61 < n:
            p, q = a[x-60: x], a[y+1: y+61]; p, q = p[np.isfinite(p)], q[np.isfinite(q)]
            if len(p) >= 30 and len(q) >= 30 and abs(np.median(q) - np.median(p)) >= 2*JUMP: ev.append((x - 1, y + 1, float(np.median(q) - np.median(p))))
    one = np.zeros(n, bool)
    for p, q, z in sorted(ev):
        if t0 + p >= EVENTS_TO or p < 10 or q + 10 >= n or not (np.isfinite(N[p]) and np.isfinite(N[q])): continue
        fall = z < 0 and min(med(q + 2, q + 8), med(q + 30, q + 60)) - N[q] <= NOISE and share(con, p - 1440, p - 1, 360) >= ON_SHARE and share(ccl, p - 61, p - 1, 30) >= HOUR
        rise = z > 0 and min(med(p - 7, p - 1), med(p - 60, p - 30)) - N[p] <= NOISE and share(con, q + 2, q + 1441, 360) >= ON_SHARE and share(ccl, q + 2, q + 62, 30) >= HOUR
        if not (fall or rise) or not (change(G, p + t0, q + t0, 12) <= ALONE if p == q else change(G, p + t0 + 1, q + t0, 1440) <= 2*ALONE): continue
        if fall:
            k = np.searchsorted(HA, q + 3); e = min(int(HA[k]) if k < len(HA) else n, q + 1440); w = q + 1
            while w < n and not (share(con, w, w + 1440, 240) >= BACK or abs(N[w] - N[q]) > DRIFT): w += 60              # hour by hour until it is back, or the noise is another one
            one[q + 1: max(e, min(w, n))] = True
        else:
            k = np.searchsorted(HB, p - 3) - 1; e = max(int(HB[k]) if k >= 0 else 0, p - 1440); w = p - 1
            if med(p - 7, p - 1) - N[p] > NOISE: e = min(e, p - 60)                                                       # it came on in stages
            while w > 0 and not (share(con, w - 1440, w, 240) >= BACK or abs(N[w] - N[p]) > DRIFT): w -= 60
            one[min(e, max(w, 0)): p] = True
    one &= kn & ~up
    for p, q in zip(*_runs(one | (~kn & ~up))):
        g = one[p: q+1]
        if g.any() and (g.sum() < 5 or np.median(E[p: q+1][g]) > NOISE): one[p: q+1] = False
    # 2  a flat line at the noise for 24 hours, day and night
    two = np.zeros(n, bool); cf = C(high <= FLAT)
    if n > 1440:
        K, W = ck[1440:] - ck[:-1440], cf[1440:] - cf[:-1440]; inside = np.zeros(n + 1, int)
        for w in np.where((K >= 1080) & (W >= FLAT_SHARE*K))[0][::10]:                                                    # every tenth minute is enough
            x = E[w: w + 1440: 5]; x = x[np.isfinite(x)]; p, q = np.percentile(x, [10, 90])
            if q - p <= RHYTHM: inside[w] += 1; inside[w + 1440] -= 1
        A, B = _runs(np.cumsum(inside)[:n] > 0)
        for p, q in zip(A, B):                                                                                            # its ends: not before the station went off, not after it came back
            above = _runs(low[p: q+1] > NOISE); first, last = p, q
            for x, y in zip(*above):
                if y - x + 1 >= 5 and x <= EDGE: first = p + y + 1
                if y - x + 1 >= 5 and q - p - y <= EDGE and last == q: last = p + x - 1
            if last > first: two[first: last+1] = True
        two &= kn & (high <= NOISE)
    out = one | two; x = np.where(out)[0]
    for p, q in zip(x[:-1][np.diff(x) > 1], x[1:][np.diff(x) > 1]):
        if kn[p+1: q].sum() <= BURST and q - p <= 4320: out[p: q] = True
    return [(int(p + t0), int(q + t0), "sudden change" if one[p: q+1].any() else "flat line", int(ok[p: q+1].sum())) for p, q in zip(*_runs(out))]

def pieces(t, gap=30*1440):
    c = np.r_[0, np.where(np.diff(t) > gap)[0] + 1, len(t)]; return [(int(a), int(b)) for a, b in zip(c[:-1], c[1:]) if b - a > 1440]

def find_all(names=NEAR):
    C = {}
    for ch in list_channels():
        if not ch.startswith("SSID"): continue
        t, v = corrected(ch); k = t < LAST
        if ch in SECOND: a, b, lev = SECOND[ch]; k &= ~((t >= MIN(a)) & (t <= MIN(b)) & (v >= lev))
        C[ch] = (t[k], v[k])
    noise = receiver_noise(C); G = {}
    for ch in C: t, v = C[ch]; G[ch] = [grid(t[a:b], v[a:b]) for a, b in pieces(t)]
    R = {}
    for ch in names:
        t, v = C[ch]; R[ch] = []
        for a, b in pieces(t): others = [g for c in G if c != ch for g in G[c] if g[1] < t[b-1] and g[1] + len(g[0]) > t[a]]; R[ch] += spells(t[a:b], v[a:b], noise, others)
        y = np.array([1970 + p/525960 for p, *_ in R[ch]]).astype(int); print("%s: %d spells, %.0f of %.0f h; %s" % (ch, len(R[ch]), sum(s[3] for s in R[ch])/60, len(t)/60, ", ".join("%d %.0f h" % (Y, sum(s[3] for s, z in zip(R[ch], y) if z == Y)/60) for Y in np.unique(y))), flush=True)
    return R

HEAD = '''# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - known spells of the Lichfield SuperSID record  V%s_%s
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.   (written by silent.py of the analysis; the signs are described there and in the manual)
#
# SILENT: spells in which a transmitter in France or Britain was off the air; the receiver showed its own noise (UT, first and last minute).
# SECOND: spells in which a second source near the receiver covered a signal: minutes at or above the level (dB) are not the transmitter.
# They belong to one receiver, so they are used only for SuperSID recordings with the site set to that station (53 N, 2 W).
import numpy as np

SPELL_SITE = (53.0, -2.0)

'''
TAIL = '''
def spell_minutes(s):
    """'2014-06-04 07:12 2014-09-10 13:59, ...' -> [(first, last), ...] in minutes since 1970"""
    out = []
    for x in s.replace("\\n", " ").split(","):
        w = x.split()
        if len(w) == 4: out.append(tuple(int(np.datetime64(d + "T" + h).astype("datetime64[m]").astype(np.int64)) for d, h in (w[:2], w[2:])))
    return out

def known_spells(name, site):
    """what is known about this recording: {'silent': [(first, last)], 'second': [(first, last, level)]}, or None"""
    if abs(site[0] - SPELL_SITE[0]) > 0.5 or abs(site[1] - SPELL_SITE[1]) > 0.5: return None
    a, b = SILENT.get(name), SECOND.get(name)
    return dict(silent=spell_minutes(a) if a else [], second=[spell_minutes(b[0])[0] + (b[1],)] if b else []) if a or b else None
'''

if __name__ == "__main__":
    import textwrap
    R = find_all(); body = "SILENT = {\n"
    for ch in R:
        if R[ch]: body += '    "%s": """\n%s""",\n' % (ch, textwrap.indent("\n".join(textwrap.wrap(", ".join("%s %s" % (STR(p), STR(q)) for p, q, *_ in R[ch]), 139, break_on_hyphens=False)), "        "))
    body += "}\nSECOND = {\n" + "".join('    "%s": ("%s %s", %.1f),\n' % (ch, a, b, lev) for ch, (a, b, lev) in SECOND.items()) + "}\n"
    open("spells.py", "w", encoding="utf-8", newline="\n").write(HEAD % (VERSION, RELEASE_DATE) + body + TAIL)
    p = os.path.join(ROOT, "..", "tables", "LRO_silent_transmitters_V1.0_%s.csv" % RELEASE_DATE)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["signal_kHz", "transmitter", "first_minute_UT", "last_minute_UT", "hours_recorded", "sign"])
        for ch in R:
            for a, b, sign, m in R[ch]: x = TX[ch.split("_", 1)[1]]; w.writerow(["%g" % x[2], "%s, %s" % (x[3], x[4]), STR(a), STR(b), "%.1f" % (m/60), sign])
    print("spells.py and", os.path.basename(p), "written")
