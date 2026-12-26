"""SID rates at Lichfield Radio Observatory through solar cycles 24 and 25, quarter by quarter (real data)  V1.4_251226
python timefig.py table          -> rates_quarterly.json, LRO_SID_rates_quarterly_V1.2_251226.csv
python timefig.py static         -> LRO_SID_rates_through_solar_cycles_V1.2_251226.png, LRO_SID_rates_old_and_new_V1.2_251226.png
python timefig.py frames N       -> tl/t_0000.png ... (time-lapse: the curves draw from 2011 to 2027)
A flare is 'seen' by a receiver when any of its channels gave a SID (V1.3 rules: response.py, calibrate.py) on a sunlit path with
no bigger flare in the hour before.  V1.3: a day counts as recorded only with 600 or more good minutes on one channel, and a
flare only if the receiver was working and could be compared with at least five neighbouring days.  V1.4: without the hours in which a
transmitter was silent or a second source covered its signal (screen.py, spells.py)."""
import os, sys, json, datetime as dt, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BG = '#081633'; PAN = '#0d1f45'; INK = '#e8ecf6'; EDGE = '#4d6fb3'
COL = {'UKRAA': '#ffcf5a', 'SSID': '#7fd1ff', 'LOOP': '#7ee0a1'}
NAME = {'UKRAA': 'UKRAA receiver (DHO38)', 'SSID': 'SuperSID (up to 8 transmitters)', 'LOOP': '134 cm loop (5 transmitters)'}
TAB = os.path.join(HERE, 'rates_quarterly.json'); CSV = 'LRO_SID_rates_quarterly_V1.2_251226.csv'; MIN_DAYS = 15
HEAD = 'receiver,quarter_start,days_recorded,SIDs_detected,SIDs_per_day,MX_flares,pct_MX_with_SID,C_flares,pct_C_with_SID\n'
quarter = lambda t: (lambda d: d.year + (d.month - 1)//3*0.25)(dt.datetime.fromtimestamp(t, dt.UTC))
cls = lambda f: 'X' if f >= 1e-4 else 'M' if f >= 1e-5 else 'C' if f >= 1e-6 else 'B'


def flares_seen(R, usable):
    """{(receiver, flare id): [judged, seen]} from the fits of single channels"""
    seen = collections.defaultdict(lambda: [False, False])
    for r in R:
        if usable(r): s = seen[(r['chan'].split('_')[0], r['flare_id'])]; s[0] = True; s[1] |= bool(r.get('det'))
    return seen


def good_days(load, channels, need=600):
    """{receiver: days with at least `need` good minutes on one channel}, corrected time"""
    days = collections.defaultdict(set)
    for ch in channels:
        d, n = np.unique(np.asarray(load(ch)[0])//1440, return_counts=True); days[ch.split('_')[0]] |= set(d[n >= need].tolist())
    return days


def rows_per_quarter(seen, days, F, receivers=('SSID', 'UKRAA', 'LOOP')):
    out = {}
    for k in receivers:
        nd = collections.Counter(quarter(d*86400) for d in days[k]); fl = collections.defaultdict(list); rows = []
        for (kk, fid), (c, d) in seen.items():
            if kk == k: fl[quarter(F[fid]['peak'])].append((cls(F[fid]['peak_flux']), d))
        for x in sorted(set(nd) | set(fl)):
            v = fl.get(x, []); mx = [d for c, d in v if c in 'MX']; cc = [d for c, d in v if c == 'C']; n = nd.get(x, 0); s = int(sum(d for c, d in v))
            rows.append(dict(q=x, days=n, sids=s, per_day=s/n if n else None, n_MX=len(mx), pct_MX=100*np.mean(mx) if len(mx) >= 5 else None,
                             n_C=len(cc), pct_C=100*np.mean(cc) if len(cc) >= 10 else None, sid_MX=int(sum(mx)), sid_C=int(sum(cc)), n_all=len(v)))
        out[k] = rows
    return out


def write_csv(rx, path):
    with open(path, 'w') as f:
        f.write(HEAD)
        for k, rows in rx.items():
            for r in rows:
                f.write('%s,%.2f,%d,%d,%.3f,%d,%s,%d,%s\n' % (k, r['q'], r['days'], r['sids'], r['per_day'], r['n_MX'],
                        '' if r['pct_MX'] is None else '%.1f' % r['pct_MX'], r['n_C'], '' if r['pct_C'] is None else '%.1f' % r['pct_C']))


def table():
    sys.path.insert(0, os.path.join(ROOT, 'vlf_sid')); os.chdir(os.path.join(ROOT, 'vlf_sid'))
    from goes import load_flares
    from series import list_channels, load
    from calibrate import usable
    R = json.load(open(os.path.join(ROOT, 'out', 'flare_responses.json'))); FL = load_flares(); F = {f['id']: f for f in FL}
    rx = rows_per_quarter(flares_seen(R, usable), good_days(load, list_channels()), F)
    gq = collections.Counter((quarter(f['peak']), cls(f['peak_flux'])) for f in FL); Q = sorted(set(k[0] for k in gq))
    out = dict(goes=[dict(q=x, C=gq[(x, 'C')]/91.3, MX=(gq[(x, 'M')] + gq[(x, 'X')])/91.3) for x in Q], rx={k: [r for r in v if r['days'] >= MIN_DAYS] for k, v in rx.items()}, all_quarters=rx)
    json.dump(out, open(TAB, 'w'), indent=1); write_csv(out['rx'], os.path.join(HERE, CSV))
    print('table', {k: len(v) for k, v in out['rx'].items()}); print(open(os.path.join(HERE, CSV)).read())


def draw(T, upto=2027.0, fade=1.0, video=False):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(16, 7.1) if video else (16, 8.6), dpi=120 if video else 100, sharex=True, facecolor=BG, gridspec_kw=dict(height_ratios=[0.8, 1, 1]))
    g = [r for r in T['goes'] if r['q'] < upto]
    xq = np.array([r['q'] + 0.125 for r in g])
    ax[0].fill_between(xq, [r['C'] for r in g], step='mid', color='#8fa3c7', alpha=0.55, label='C-class flares per day')
    ax[0].fill_between(xq, [r['MX'] for r in g], step='mid', color='#f0a030', alpha=0.9, label='M and X-class flares per day')
    ax[0].set_ylabel('GOES flares\nper day', color=INK, fontsize=15); ax[0].set_ylim(0, 9.5)
    for k in ('SSID', 'UKRAA', 'LOOP'):
        rows = [r for r in T['rx'][k] if r['q'] < upto]
        if not rows: continue
        x = np.array([r['q'] + 0.125 for r in rows])
        seg = np.r_[0, np.where(np.diff(x) > 0.3)[0] + 1, len(x)]        # do not join across gaps in recording
        for i in range(len(seg) - 1):
            s = slice(seg[i], seg[i+1])
            ax[1].plot(x[s], [r['per_day'] for r in rows][s], '-o', color=COL[k], lw=2.5, ms=6, label=NAME[k] if i == 0 else None)
            p = [np.nan if r['pct_MX'] is None else r['pct_MX'] for r in rows][s]
            ax[2].plot(x[s], p, '-o', color=COL[k], lw=2.5, ms=6)
            pc = [np.nan if r['pct_C'] is None else r['pct_C'] for r in rows][s]
            ax[2].plot(x[s], pc, '--', color=COL[k], lw=1.5, alpha=0.6)
    ax[1].set_ylabel('SIDs detected\nper day recorded', color=INK, fontsize=15); ax[1].set_ylim(0, 2.45)
    ax[2].set_ylabel('% of flares\ngiving a SID', color=INK, fontsize=15); ax[2].set_ylim(0, 105)
    ax[2].text(2019.4, 88, 'solid: M and X flares      dashed: C flares', color=INK, fontsize=13, ha='center')
    for a in ax:
        a.set_facecolor(PAN); a.tick_params(colors=INK, labelsize=13); a.grid(alpha=0.15)
        for s_ in a.spines.values(): s_.set_color(EDGE)
        for xm in (2014.3, 2024.8): a.axvline(xm, color=INK, ls=':', lw=1.2, alpha=0.7)
    ax[0].text(2019.1, 0.6, 'solar minimum', color=INK, fontsize=12, alpha=0.8); ax[0].text(2014.4, 8.2, 'cycle 24 maximum', color=INK, fontsize=12); ax[0].text(2024.9, 8.2, 'cycle 25 maximum', color=INK, fontsize=12)
    ax[0].legend(fontsize=12, facecolor=PAN, edgecolor=EDGE, labelcolor=INK, loc='upper center', bbox_to_anchor=(0.6, 0.98), ncol=1)
    ax[1].legend(fontsize=12, facecolor=PAN, edgecolor=EDGE, labelcolor=INK, loc='upper center', bbox_to_anchor=(0.55, 0.98), ncol=1)
    ax[2].set_xlim(2010.5, 2027.0); ax[2].set_xticks(range(2011, 2027, 1))
    ax[2].set_xticklabels([str(y) if y % 2 == 0 else '' for y in range(2011, 2027)])
    if upto < 2027:
        for a in ax: a.axvline(upto, color='#ffffff', lw=2, alpha=0.8)
        ax[0].text(upto, 9.4, ' %d' % int(upto), color='white', fontsize=16, fontweight='bold', va='top')
    fig.suptitle('SID rates at Lichfield Radio Observatory, quarter by quarter  -  V1.2, 25 December 2026 (corrected clocks, bad data left out)', color=INK, fontsize=17, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig, plt


def draw_change():
    """old (V1.0 table, 151226) and new (V1.2 table, 251226) figures, receiver by receiver; the white ticks are the V1.1 table (241226, program V1.3)"""
    import csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    C = list(csv.DictReader(open(os.path.join(HERE, 'LRO_SID_rates_old_and_new_V1.2_251226.csv')))); num = lambda s: float(s) if s not in ('', None) else np.nan
    fig, ax = plt.subplots(3, 3, figsize=(16, 9.6), dpi=100, facecolor=BG, gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    cols = (('days_recorded', 'days recorded'), ('SIDs_per_day', 'SIDs detected per day recorded'), ('pct_MX_with_SID', '% of M and X flares giving a SID'))
    for i, k in enumerate(('UKRAA', 'SSID', 'LOOP')):
        rows = [r for r in C if r['receiver'] == k]; x = np.arange(len(rows)); lab = ["%s Q%d" % (r['quarter_start'][:4], 1 + int(round(float(r['quarter_start']) % 1*4))) for r in rows]
        for j, (c, t) in enumerate(cols):
            a = ax[i, j]; o = np.array([num(r[c + '_old']) for r in rows]); n = np.array([num(r[c + '_new']) for r in rows])
            a.bar(x - 0.21, np.nan_to_num(o), 0.4, color='#8fa3c7', label='old (15 Dec 2026)'); a.bar(x + 0.21, np.nan_to_num(n), 0.4, color=COL[k], label='new (25 Dec 2026)')
            v = np.array([num(r[c + '_V1.3']) for r in rows]); h = np.isfinite(v); a.hlines(v[h], x[h] + 0.01, x[h] + 0.41, color='white', lw=1.6, label='table of 24 Dec 2026')
            a.set_facecolor(PAN); a.tick_params(colors=INK, labelsize=9.5); a.grid(alpha=0.15, axis='y'); a.set_axisbelow(True)
            a.set_xticks(x); a.set_xticklabels(lab, rotation=90 if len(rows) > 5 else 0, fontsize=8.5 if len(rows) > 20 else 9.5); a.margins(x=0.01)
            for s_ in a.spines.values(): s_.set_color(EDGE)
            if i == 0: a.set_title(t, color=INK, fontsize=13.5, loc='left')
            if j == 0: a.set_ylabel(NAME[k].split(' (')[0], color=INK, fontsize=14); a.set_ylim(0, 125); a.legend(fontsize=9.5, facecolor=PAN, edgecolor=EDGE, labelcolor=INK, loc='upper left', ncols=2)
            if j == 2: a.set_ylim(0, 105)
    fig.suptitle('Old and new figures, quarter by quarter  -  V1.2, 25 December 2026   (no bar: no row, or fewer than five M and X flares)', color=INK, fontsize=16, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.97)); return fig, plt


def _frame(job):
    i, n = job; p = os.path.join(HERE, 'tl', 't_%04d.png' % i)
    if os.path.exists(p): return
    u = min(1.0, i/(n*0.8))                        # sweep over 80% of the clip, then hold
    f, plt = draw(json.load(open(TAB)), upto=2010.5 + u*16.5 if u < 1 else 2027.0, video=True)
    f.savefig(p, facecolor=BG); plt.close(f)

if __name__ == '__main__':
    if sys.argv[1] == 'table':
        table()
    elif sys.argv[1] == 'static':
        f, plt = draw(json.load(open(TAB))); f.savefig(os.path.join(HERE, 'LRO_SID_rates_through_solar_cycles_V1.2_251226.png'), facecolor=BG); plt.close(f)
        f, plt = draw_change(); f.savefig(os.path.join(HERE, 'LRO_SID_rates_old_and_new_V1.2_251226.png'), facecolor=BG); plt.close(f); print('static ok')
    elif sys.argv[1] == 'frames':
        n = int(sys.argv[2]); os.makedirs(os.path.join(HERE, 'tl'), exist_ok=True)
        from multiprocessing import Pool
        with Pool(max(2, (os.cpu_count() or 4) - 2)) as pool:
            pool.map(_frame, [(i, n) for i in range(n)], chunksize=4)
        print('frames ok', n)

