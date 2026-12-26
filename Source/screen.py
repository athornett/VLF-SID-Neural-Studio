# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - minutes that cannot show a flare  V1.4_251226
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
#
# The same rules for every receiver and every year:
#   flat   - the trace moves by no more than two steps of the recorder for an hour or more: a dead receiver, a stopped
#            program or a trace stuck at the edge of a chart.
#   full   - the recorder is at full scale (interference): those minutes, the short gaps between them and 10 minutes each side.
#   off    - the transmitter is off.  DHO38 stops every day 07:00-08:00 UT and comes back in steps over about 10 minutes, so
#            06:57-08:12 UT is left out on every DHO38 channel.  At other times the sign is a sudden fall (1-2 minutes; a SID
#            takes longer) right down to the level of the daily break, until it comes back.  DHO38 also changes between power
#            levels; SIDs still show at reduced power, so those hours stay in.  Other stations: a very large sudden fall (60% of the
#            range of the 31 days around it) to the lowest level of the surrounding days and a sudden return within 12 hours.
#            (V1.3 took the range of the whole recording, so the result depended on how much was loaded, and in a long recording
#            whose level had changed the rule never fired.)
#   silent, second - what the analysis of the Lichfield SuperSID record found (spells.py): spells of days to months in which a
#            transmitter was silent, and hours in which a second source covered the American signal.  Used for that station only.
#            In other recordings a long spell at a low level stays in: from one signal alone nobody can say whether the transmitter
#            was off, was weak or is simply not received, so look at the day view.
#   steps  - sudden changes of level (85% or more within 2 minutes): a transmitter or a receiver switching, not the ionosphere.
#            They are listed; a response that is not at least twice as large as the steps around it is no SID (response.py).
import numpy as np

FLAT_MIN = 60          # minutes
GUARD_FULL = 10
OFF_BEFORE, OFF_AFTER = 3, 12


def _grid(t, v):
    t = np.asarray(t, np.int64); a = np.full(int(t[-1] - t[0]) + 1, np.nan); a[t - t[0]] = v; return a


def _runs(k):
    """(first, last) index of every run of True"""
    d = np.diff(np.r_[0, np.asarray(k, np.int8), 0]); return np.where(d == 1)[0], np.where(d == -1)[0] - 1


def _grow(k, before, after):
    out = k.copy()
    for a, b in zip(*_runs(k)): out[max(0, a - before): b + after + 1] = True
    return out


def _fill(k, longest):
    """join runs of True that are no more than `longest` apart"""
    a, b = _runs(k); out = k.copy()
    for i in range(len(a) - 1):
        if a[i+1] - b[i] - 1 <= longest: out[b[i]: a[i+1]] = True
    return out


def recorder_step(v):
    """smallest step the recorder can make (0 for a recorder that is as good as continuous)"""
    d = np.abs(np.diff(np.asarray(v, float))); d = d[np.isfinite(d) & (d > 0)]
    return float(np.percentile(d, 1)) if len(d) > 100 else 0.0


def flat_minutes(t, v, minutes=FLAT_MIN):
    """True where the trace stays within two recorder steps for `minutes` or longer"""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d, median_filter
    a = _grid(t, v); q = recorder_step(v); ok = np.isfinite(a)
    if len(a) < minutes: return np.zeros(len(t), bool)
    i = np.arange(len(a)); f = np.interp(i, i[ok], a[ok]); f = median_filter(f, 3, mode="nearest")          # single odd minutes do not count
    w = minutes | 1; r = maximum_filter1d(f, w) - minimum_filter1d(f, w)
    k = r <= 2.2*q + 1e-9; h = w//2; k[:h] = False; k[len(a)-h:] = False
    return _grow(k, h, h)[np.asarray(t, np.int64) - int(t[0])]


def full_minutes(t, stats):
    """True for the minutes spoilt by full-scale readings.  stats: (minute, samples at full scale, all samples)"""
    m, full, total = stats; bad = np.asarray(m)[np.asarray(full) >= 0.25*np.maximum(total, 1)]
    if not len(bad) or not len(t): return np.zeros(len(t), bool)
    t0 = min(int(t[0]), int(bad[0])) - 60; k = np.zeros(max(int(t[-1]), int(bad[-1])) - t0 + 61, bool); k[bad - t0] = True
    return _grow(_fill(k, 30), GUARD_FULL, GUARD_FULL)[np.asarray(t, np.int64) - t0]


def break_level(t, v):
    """the days on which DHO38's daily break is clearly seen, as a sudden fall at 07:00 UT and a low level until 07:48:
    (days, level without DHO38, level before the break)"""
    a = _grid(t, v); t0 = int(t[0]); D, L, B = [], [], []
    for d in np.unique(np.asarray(t)//1440):
        i = int(d)*1440 - t0
        if i + 395 < 0 or i + 520 > len(a): continue
        x, b, c = a[i+428: i+468], a[max(i+395, 0): i+415], a[i+495: i+520]
        if min(np.isfinite(x).sum(), 2*np.isfinite(b).sum(), 2*np.isfinite(c).sum()) < 24: continue
        m = np.nanmedian(x); s = max(1.4826*np.nanmedian(np.abs(x - m)), np.nanmedian(np.abs(np.diff(x))), 1e-9); p, q = a[i+409: i+417], a[i+424: i+431]
        if min(np.nanmedian(b), np.nanmedian(c)) - m <= 5*s or min(np.isfinite(p).sum(), np.isfinite(q).sum()) < 4: continue
        if np.nanmedian(p) - np.nanmedian(q) >= 0.6*(np.nanmedian(p) - m) > 3*s: D.append(int(d)); L.append(float(m)); B.append(float(np.nanmedian(p)))
    return np.array(D, int), np.array(L), np.array(B)


def find_steps(t, v):
    """sudden steps: (minutes, sizes).  Size = median of the 5 minutes after minus the 5 before, one minute left out on each
    side; sudden = 85% or more of it within 2 minutes, and well above the unrest on both sides"""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    a = _grid(t, v); M, Z = [], []
    if len(a) < 13: return np.zeros(0, np.int64), np.zeros(0)
    nf = np.nanmedian(np.abs(np.diff(a)))
    for i0 in range(0, len(a) - 12, 200000):
        w = swv(a[i0: i0 + 200012], 13); b, c = np.sort(w[:, 0:5], 1), np.sort(w[:, 8:13], 1)                 # nan sorts last
        ok = np.isfinite(b[:, 4]) & np.isfinite(c[:, 4]); S = np.where(ok, c[:, 2] - b[:, 2], 0.0)
        with np.errstate(all="ignore"): J = np.fmax(np.fmax(np.abs(w[:, 6] - w[:, 4]), np.abs(w[:, 7] - w[:, 5])), np.abs(w[:, 8] - w[:, 6]))
        q = 0.5*((b[:, 3] - b[:, 1]) + (c[:, 3] - c[:, 1])); z = np.abs(S)
        k = np.where(ok & (z > 8*nf) & (J >= 0.85*z) & (q < 0.35*z))[0]
        for g in np.split(k, np.where(np.diff(k) > 4)[0] + 1):
            if len(g): m = g[np.argmax(z[g])]; M.append(i0 + int(m) + 6 + int(t[0])); Z.append(float(S[m]))
    return np.array(M, np.int64), np.array(Z)


def _low_spells(f, falls, rises, longest, sharp_end=False):
    """spells after a sudden fall: until a sudden rise of at least half its size, or (unless sharp_end) until the level is back
    above the middle for 5 minutes.  falls: (index, level before, level after); rises: (index, size)"""
    out = []; last = -1; n = len(f); ri = np.array([r[0] for r in rises], int); rz = np.array([r[1] for r in rises], float)
    for i, b, c in falls:
        if i <= last or not b > c: continue
        up = f[i+1: i+1+longest] > c + 0.5*(b - c); r = np.convolve(up, np.ones(5, int))[4:] if len(up) >= 5 else np.zeros(0)
        j = np.where(r[:max(len(up)-4, 0)] >= 5)[0]; k = np.where((ri > i + 3) & (ri < i + longest) & (rz >= 0.5*(b - c)))[0]
        e = [i + 1 + int(j[0])] if len(j) else []; s = [int(ri[k[0]])] if len(k) else []
        if not e and not s: continue                                              # low for longer than a pause lasts: a change of the receiver
        x = min(e + s)
        if sharp_end and not (s and s[0] <= x + 6): continue
        if x - i >= 5: out.append((i, x)); last = x
    return out


def local_range(a, days=15):
    """5-95% range of the values within `days` days, one number for every day of the minute grid a"""
    nd = (len(a) + 1439)//1440; x = np.full(nd*1440, np.nan); x[:len(a)] = a; x = x.reshape(nd, 1440)[:, ::10]; out = np.full(nd, np.nan)
    for d in range(nd):
        w = x[max(0, d - days): d + days + 1]; w = w[np.isfinite(w)]
        if len(w) >= 20: p, q = np.percentile(w, [5, 95]); out[d] = q - p
    return out


def off_minutes(t, v, tx):
    """True for the minutes in which the transmitter is off (pauses of up to 12 hours; DHO38: up to 2 days)"""
    from scipy.ndimage import median_filter
    t = np.asarray(t, np.int64); a = _grid(t, v); t0 = int(t[0]); n = len(a); ok = np.isfinite(a); i = np.arange(n); k = np.zeros(n, bool)
    if ok.sum() < 200: return np.zeros(len(t), bool)
    f = median_filter(np.interp(i, i[ok], a[ok]), 3, mode="nearest"); sm, sz = find_steps(t, v); R = [(int(m), float(z)) for m, z in zip(sm - t0, sz) if z > 0]; F = []
    if tx == "DHO23.4":
        D, L, B = break_level(t, v)
        for m in (sm[sz < 0] - t0 if len(D) else ()):
            j = int(np.argmin(np.abs(D - (t0 + m)//1440)))
            if abs(D[j] - (t0 + m)//1440) > 1 or m < 8: continue                    # the break of the same day, or of the day before or after
            b, c, h = float(np.median(f[m-7: m-1])), float(np.median(f[m+2: m+7])), float(B[j] - L[j])
            if c <= L[j] + 0.15*h and b >= L[j] + 0.5*h: F.append((int(m) - 1, b, c))
        S = _low_spells(f, F, R, 2*1440)
    else:
        big = 0.6*np.repeat(local_range(a), 1440)[:n]; big = np.where(np.isfinite(big), big, np.inf); W = 2; d = np.zeros(n); d[W:] = f[W:] - f[:-W]; dn = np.where(d < -big)[0]
        for g in np.split(dn, np.where(np.diff(dn) > 3)[0] + 1):
            if not len(g) or g[-1] + 2 >= n: continue
            b, c = float(np.median(f[max(0, g[0]-12): max(1, g[0]-W)])), float(np.median(f[g[-1]+1: g[-1]+6])); w = a[max(0, g[0]-4320): g[0]+4320]; w = w[np.isfinite(w)]
            if b - c > 0.7*big[g[0]] and len(w) and c <= np.percentile(w, 10) + 0.05*(b - c): F.append((int(g[0]) - W, b, c))
        S = _low_spells(f, F, R, 720, True)
    for p, q in S: k[p: q] = True
    k = _grow(k, OFF_BEFORE, OFF_AFTER)
    if tx == "DHO23.4": m = (t0 + i) % 1440; k |= (m >= 420 - OFF_BEFORE) & (m <= 480 + OFF_AFTER)                 # the daily break itself
    return k[t - t0]


def known_minutes(t, v, known):
    """what is known about this recording (spells.py) -> (transmitter silent, second source): masks"""
    t = np.asarray(t, np.int64); n = int(t[-1] - t[0]) + 1; out = []
    s = np.zeros(n, bool)
    for a, b in known.get("silent", ()): s[max(a - int(t[0]), 0): max(b - int(t[0]) + 1, 0)] = True
    out.append(s[t - t[0]]); s = np.zeros(n, bool)
    for a, b, level in known.get("second", ()): k = (t >= a) & (t <= b) & (np.nan_to_num(np.asarray(v, float), nan=-1e9) >= level); s[t[k] - t[0]] = True
    out.append(_grow(s, OFF_BEFORE, OFF_AFTER)[t - t[0]]); return out


def screen(t, v, tx, stats=None, known=None):
    """-> (good, reasons, steps): good = minutes that can show a flare; reasons = {'flat', 'full', 'off', 'silent', 'second': masks}
    (a minute can be both flat and full); steps = (minutes, sizes) of the sudden steps in the good part.  known: see spells.py"""
    no = np.zeros(len(t), bool); r = dict(flat=flat_minutes(t, v), full=full_minutes(t, stats) if stats is not None else no.copy(), off=no.copy(), silent=no.copy(), second=no.copy())
    live = ~(r["flat"] | r["full"])
    if known and len(t): a, b = known_minutes(t, v, known); r["silent"] = a & live; r["second"] = b & live & ~a; live &= ~(a | b)
    if live.sum() > 200: r["off"] = off_minutes(t, np.where(live, v, np.nan), tx) & live
    good = live & ~r["off"]
    return good, r, find_steps(t, np.where(good, v, np.nan))
