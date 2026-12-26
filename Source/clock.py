# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - receiver clocks  V1.2_241226
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
#
# 1. Radio SkyPipe files.  SkyPipe takes the PC's clock time, subtracts the time setting stored in the file's header (a
#    whole number of hours) and calls the result UT.  On a PC that follows UK clock time that is right only while the
#    setting matches the season, so  UTC = file time + setting - UK clock offset (0 in winter, 1 h in summer).
#    Tested on 1,199 files of Lichfield Radio Observatory (August 2023 to December 2026): 1,076 still have their original
#    save times, and for every one of them the corrected end agrees within 2 minutes with the moment Windows saved it.
# 2. Three independent checks of a clock: the time the file was saved, DHO38's daily break (it is off the air 07:00-08:00
#    UT) and the solar flares.  No single weak sign is enough: a flare match of peak/scatter 5 turns up by chance in one
#    10-day period in eight.
import datetime as dt
import numpy as np

HOUR = 3600.0


def uk_clock_change(year, month):
    """unix time of the UK clock change of March or October: 01:00 UTC on the last Sunday"""
    d = dt.date(year, month, 31)
    d -= dt.timedelta(days=(d.weekday() + 1) % 7)
    return (d - dt.date(1970, 1, 1)).days*86400.0 + HOUR


def uk_offset(wall):
    """UK clock time (seconds, as if it were UTC) -> seconds that the clock is ahead of UTC: 0 (GMT) or 3600 (BST).
    01:00-02:00 comes twice on the October morning; it is taken as the first time round, because SkyPipe records nothing
    until its clock has passed the last time it wrote."""
    w = np.atleast_1d(np.asarray(wall, float)); o = np.zeros(len(w))
    if not len(w): return o
    y0, y1 = (dt.datetime(1970, 1, 1) + dt.timedelta(seconds=float(x)) for x in (np.nanmin(w), np.nanmax(w)))
    for y in range(y0.year, y1.year + 1):
        o[(w >= uk_clock_change(y, 3)) & (w < uk_clock_change(y, 10) + HOUR)] = HOUR
    return o


def skypipe_to_utc(t, setting):
    """File times of one SkyPipe recording (seconds) and the time setting in its header (hours) -> (UTC seconds,
    minutes taken off the first and the last sample, True if the setting was changed while recording).
    The header holds the setting at the end of the file.  A jump of a whole hour that the UK clock change does not
    explain is a change of the setting, so the part before it is worked back from the part after it."""
    t = np.asarray(t, float); n = len(t); s = np.full(n, float(setting))
    utc = lambda x, h: x + h*HOUR - uk_offset(x + h*HOUR)
    changed = False
    if n > 2:
        d = np.diff(t); step = float(np.median(d))
        for i in np.where(np.abs(np.abs(d - step) - HOUR) < max(30.0, 3*step))[0][::-1]:
            if abs(utc(t[i+1:i+2], s[i+1])[0] - utc(t[i:i+1], s[i+1])[0] - step) < 600: continue     # the clocks changed
            s[:i+1] = s[i+1] + round((d[i] - step)/HOUR); changed = True
    u = t + s*HOUR; u = u - uk_offset(u)
    return u, int(round((t[0] - u[0])/60)), int(round((t[-1] - u[-1])/60)), changed


def dho_break(t, v, max_off=200, min_score=4.0):
    """DHO38 (23.4 kHz) is off the air 07:00-08:00 UT every day.  Finds that hour in each day of a 1-minute series.
    Returns arrays (day, offset): offset = recorded minus true time in minutes, for the days on which it is clear."""
    t = np.asarray(t, np.int64); v = np.asarray(v, float)
    if len(t) < 1000: return np.zeros(0, np.int64), np.zeros(0)
    t0 = int(t[0]) - 400; a = np.full(int(t[-1]) - t0 + 401, np.nan); a[t - t0] = v
    f = np.isfinite(a); x = np.where(f, a, 0.0)
    cs, cn, c2 = np.r_[0, np.cumsum(x)], np.r_[0, np.cumsum(f)], np.r_[0, np.cumsum(x*x)]
    lag = np.arange(-max_off, max_off + 1); D, O = [], []
    def st(i, j):
        n = np.maximum(cn[j] - cn[i], 1); m = (cs[j] - cs[i])/n
        return m, np.maximum((c2[j] - c2[i])/n - m*m, 0), cn[j] - cn[i]
    for d in np.unique(t//1440):
        s = int(d)*1440 + 420 - t0                                           # recorded minute 07:00
        if s - max_off - 30 < 0 or s + 60 + max_off + 30 > len(a): continue
        if cn[s + 60 + max_off] - cn[s - max_off] < 0.8*(2*max_off + 60): continue
        k = s + lag
        mi, vi, ni = st(k + 2, k + 58); mb, vb, nb = st(k - 22, k - 2); ma, va, na = st(k + 62, k + 82)
        q = np.minimum(mb - mi, ma - mi)/np.sqrt(vi + 0.5*(vb + va) + 1e-12)
        q[(ni < 40) | (nb < 12) | (na < 12)] = -9
        i = int(np.argmax(q))
        if q[i] >= min_score: D.append(int(d)); O.append(float(lag[i]))
    return np.array(D, np.int64), np.array(O)


def agree(offsets, tol=3.0):
    """(median, how many) of the largest group of offsets that lie within tol of their middle one"""
    o = np.sort(np.asarray(offsets, float)); best = np.zeros(0)
    for c in o:
        g = o[np.abs(o - c) <= tol]
        if len(g) > len(best): best = g
    return (float(np.median(best)), len(best)) if len(best) else (0.0, 0)


def lag_from_files(rows, t):
    """Clock error of a program that stamps by counting samples (SuperSID): its stamps fall behind until it is restarted.
    rows: (first stamp, last stamp, lag at the end = save time - last stamp or nan), minutes, in order; t: minutes with data.
    Between file ends the lag grows evenly, by no more than 10 minutes a day.  When it falls or jumps, the program was
    restarted in that file (after a hole in the data) and the lag starts again from 0; a negative lag cannot come from
    counting, so there the program was started on a clock that was ahead and the whole run has it.  A file that is full
    from its first minute, with no earlier file to go by, belongs to a run that began before it: it gets the lag at its end,
    less the growth seen in the next file.  Returns the lag of every minute of t (nan where unknown)."""
    t = np.asarray(t, np.int64); lag = np.full(len(t), np.nan); prev = None; rate = 0.0; rows = list(rows)
    grows = lambda L0, L1, a, b: -1.0 <= L1 - L0 <= 10.0*(b - a)/1440 + 1.0
    for n, (a, b, L) in enumerate(rows):
        i, j = np.searchsorted(t, [a, b]); x = t[i:j]
        if not np.isfinite(L): prev = None; continue
        if len(x) == 0: prev = (b, L); continue
        cont = prev is not None and abs(a - prev[0]) <= 3
        if cont and grows(prev[1], L, a, b):                                # same run: even growth
            lag[i:j] = prev[1] + (L - prev[1])*(x - a)/(b - a); rate = (L - prev[1])/(b - a)
        else:
            gap = np.where(np.diff(x) > 5)[0]; s = x[gap[-1] + 1] if len(gap) else x[0]; k = x >= s
            if not len(gap) and x[0] - a < 5:                                # full from its first minute
                if not cont:                                                # running since before this file
                    q = rows[n + 1] if n + 1 < len(rows) else None; r = 0.0
                    if q is not None and abs(q[0] - b) <= 3 and np.isfinite(q[2]) and grows(L, q[2], q[0], q[1]): r = (q[2] - L)/(q[1] - q[0])
                    lag[i:j] = L - r*(b - x)
                # else: the lag fell or jumped, but no hole shows where: leave unknown
            else:                                                           # restarted at s, somewhere in this file
                lag[i:j][k] = L*(x[k] - s)/max(b - s, 1) if L > -5 else L
                if cont: lag[i:j][~k] = prev[1] + rate*(x[~k] - a)
                elif len(gap): lag[i:j][~k] = 0.0 if abs(L) < 5 else np.nan
        prev = (b, L)
    return lag


def shift_pieces(t, shift):
    """(first minute, last minute, whole minutes to add) for a shift that changes slowly along t"""
    t = np.asarray(t, np.int64); k = np.isfinite(shift); t = t[k]; s = np.round(np.asarray(shift, float)[k]).astype(int)
    if not len(t): return []
    cut = np.where((np.diff(s) != 0) | (np.diff(t) > 1440))[0]; i = np.r_[0, cut + 1]; j = np.r_[cut, len(t) - 1]
    return [(int(t[a]), int(t[b]), int(s[a])) for a, b in zip(i, j) if s[a] != 0]


CLOCK_TOL = 3.0      # minutes: a clock this close is called right


def clock_verdict(flares, breaks, saved):
    """Puts the three signs of one period together.
    flares = (offset, peak/scatter, number of flare curves, confirmed by a neighbouring period?), breaks = (offset, days that
    agree), saved = (offset, files that agree); None where there is no such sign.  Offsets are recorded minus true time in minutes.
    Returns (state, offset, reason) with state 'right', 'off', 'conflict' or 'not checked'."""
    good = []
    if saved and saved[1] >= 3: good.append(("save times of %d files" % saved[1], float(saved[0])))
    if breaks and breaks[1] >= 3: good.append(("DHO38's break on %d days" % breaks[1], float(breaks[0])))
    if flares:
        o, q, n, near = flares; txt = "%d flare matches (peak/scatter %.1f)" % (n, q)
        fits = any(abs(o - x) <= 5 for x in [0.0] + [g[1] for g in good])      # a weak match counts only where it is expected
        if (q >= 5 and n >= 3 and fits) or (q >= 7 and n >= 10 and near): good.append((txt, float(o)))
    if not good:
        why = "no clear match" + (" (best flare match %+d min, peak/scatter %.1f from %d: could be chance)" % (round(flares[0]), flares[1], flares[2]) if flares else " (no flares to compare with)")
        return "not checked", None, why
    v = [g[1] for g in good]; txt = " and ".join("%s: %+d min" % (g[0], round(g[1])) for g in good)
    if max(v) - min(v) > 8: return "conflict", None, "the signs disagree - " + txt
    o = good[0][1]
    return ("right" if abs(o) <= (CLOCK_TOL if not good[0][0].endswith(")") else 5) else "off"), float(round(o)), txt
