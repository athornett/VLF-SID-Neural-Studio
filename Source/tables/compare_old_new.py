"""Old and new SID rates side by side, receiver by receiver and quarter by quarter, and why each quarter changed  V1.4_251226

python compare_old_new.py  -> LRO_SID_rates_old_and_new_V1.2_251226.csv, compare.json
old    the published table LRO_SID_rates_quarterly_V1.0_151226.csv (program V1.0 and V1.1)
V1.3   the table LRO_SID_rates_quarterly_V1.1_241226.csv (program V1.3)
new    LRO_SID_rates_quarterly_V1.2_251226.csv (program V1.4), quarters with under 15 good days included
Between old and new, one change at a time:
  clock     the corrected clocks alone, everything else as in V1.1 (program V1.2's results)
  bad data  the bad data left out as well (V1.4's screen), thresholds chosen in V1.1's way
  rules     the new rules for what counts as a SID as well (this is the new table)
Between V1.3 and new: the clocks and the rules are the same.  The screen leaves out more (transmitters known to be silent, a second source that covered the
American signal, short pauses that V1.3 missed), and the thresholds were chosen again on what is left.
False flares are the null test: the same fit 2 days before or after a real flare, where there was no flare."""
import collections, csv, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); VLF = os.path.dirname(ROOT)
find = lambda *n: next(p for p in (os.path.join(VLF, *a, x) for x in n for a in ((), ('Old versions',))) if os.path.exists(p))       # superseded versions move into 'Old versions'
OLD = find('VLF SID Neural Studio - working files'); CLK = find('VLF_SID_Neural_Studio_Working_Files_V1.2_241226'); W13 = find('VLF_SID_Neural_Studio_Working_Files_V1.3_241226')
OLDCSV = find('LRO_SID_rates_quarterly_V1.0_151226.csv'); CSV = 'LRO_SID_rates_old_and_new_V1.2_251226.csv'
RX = ('SSID', 'UKRAA', 'LOOP'); NAME = {'SSID': 'SuperSID', 'UKRAA': 'UKRAA', 'LOOP': '134 cm loop'}
DAYS = '''import sys, json, os, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.getcwd())
from series import list_channels, load
D = {}
for c in list_channels():
    d, n = np.unique(np.asarray(load(c)[0])//1440, return_counts=True); D[c] = [[int(a), int(b)] for a, b in zip(d, n)]
print(json.dumps(D))'''


def days(n): return '%d day%s' % (n, '' if n == 1 else 's')


def left_out_since(quarter):
    """hours that V1.3 kept and V1.4 leaves out: {(receiver, quarter): {(reason, signal): hours}}"""
    from common import DATA, TX; from series import list_channels, chan_tx
    D = collections.defaultdict(lambda: collections.defaultdict(float))
    for c, p in list_channels().items():
        t = np.load(p)['t'].astype(np.int64); a = np.load(os.path.join(W13, 'data', 'screen', c + '.npz')); b = np.load(os.path.join(DATA, 'screen', c + '.npz')); lost = a['good'] & ~b['good']; d = t//1440
        for k in WHY:
            for day, n in zip(*np.unique(d[lost & b[k]], return_counts=True)): D[(c.split('_')[0], quarter(int(day)*86400.0))][(k, '%g kHz' % TX[chan_tx(c)][2])] += n/60
    return D


WHY = {'silent': 'transmitter silent', 'second': 'a second source over the signal', 'off': 'short pauses of the transmitter'}


def since(L):
    """the same in words, the largest first"""
    out = []
    for k in WHY:
        x = sorted(((h, c) for (r, c), h in L.items() if r == k and h >= 0.5), reverse=True)
        if x: out.append('%s %s h (%s)' % (WHY[k], '{:,}'.format(int(round(sum(h for h, _ in x)))), ', '.join('%s: %s' % (c, '{:,}'.format(int(round(h)))) if len(x) > 1 else c for h, c in x)))
    return out


def chance(k, mu):
    """probability of k or more SIDs when mu are expected by chance (Poisson)"""
    p = t = np.exp(-mu)
    for i in range(1, k): t *= mu/i; p += t
    return 1.0 if k < 1 else 1.0 - p


def day_sets(tree, need):
    """{receiver: days with at least `need` minutes on one channel} from a tree of working files"""
    s = json.loads(subprocess.run([sys.executable, '-B', '-c', DAYS], cwd=os.path.join(tree, 'vlf_sid'), capture_output=True, text=True, check=True).stdout.splitlines()[-1])
    out = collections.defaultdict(set)
    for c, L in s.items(): out[c.split('_')[0]] |= {d for d, n in L if n >= need}
    return out


def shifts(tree, channel):
    """{logged day: minutes added to the stamps by clock_fix.json} of one channel"""
    fix = json.load(open(os.path.join(tree, 'data', 'clock_fix.json'))).get(channel, []); out = {}
    for a, b, s in fix:
        for d in range(int(a)//1440, int(b)//1440 + 1): out[d] = float(s) if d not in out or abs(s) > abs(out[d]) else out[d]
    return out


def main():
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'vlf_sid')); sys.dont_write_bytecode = True; os.chdir(os.path.join(ROOT, 'vlf_sid'))
    from timefig import flares_seen, rows_per_quarter, quarter
    from goes import load_flares
    from calibrate import usable, clean_null, grid_counts, choose, GRID
    F = {f['id']: f for f in load_flares()}; J = lambda *p: json.load(open(os.path.join(*p)))
    old_usable = lambda r: r['chi_max'] < 90 and not r['contaminated'] and np.isfinite(r['snr'])
    # ---- the four stages
    R3 = J(ROOT, 'out', 'flare_responses.json'); N3 = clean_null(J(ROOT, 'out', 'flare_responses_null.json')); strip = lambda L: [{k: v for k, v in r.items() if k not in ('nz', 'spoiled', 'det')} for r in L if old_usable(r)]
    mid, nul = strip(R3), strip(N3); g = dict(GRID, nz=[-9])
    for c in sorted({r['chan'] for r in mid}):                               # V1.1's way: the best setting that lets 3% of the same false flares pass
        rr = [r for r in mid if r['chan'] == c]; nn = [r for r in nul if r['chan'] == c]
        for r in rr + nn: r['nz'] = 0.0
        S, A, na = grid_counts([r for r in rr if r['peak_flux'] >= 5e-6], g); _, B, nb = grid_counts(nn, g); s, m, f, lag, _n = S[choose(A.sum(1)/na.sum(), B.sum(1)/nb.sum(), 0.03)]
        for r in rr: r['det'] = bool(r['snr'] >= s and r['amp_sig'] >= m and r['frac'] >= f and lag[0] <= r['t_model_peak_lag'] <= lag[1])
    d11, d12, d13 = day_sets(OLD, 1), day_sets(CLK, 1), day_sets(ROOT, 600)
    st = {'old': rows_per_quarter(flares_seen(J(OLD, 'out', 'flare_responses.json'), lambda r: r['chi_max'] < 90 and not r['contaminated']), d11, F),
          'clock': rows_per_quarter(flares_seen(J(CLK, 'out', 'flare_responses.json'), lambda r: r['chi_max'] < 90 and not r['contaminated']), d12, F),
          'bad data': rows_per_quarter(flares_seen(mid, lambda r: True), d13, F), 'new': rows_per_quarter(flares_seen(R3, usable), d13, F)}
    st['V1.3'] = J(W13, 'tables', 'rates_quarterly.json')['all_quarters']; more = left_out_since(quarter)
    T = {k: {(rx, r['q']): r for rx in RX for r in v[rx]} for k, v in st.items()}
    pub = {(r['receiver'], float(r['quarter_start'])): r for r in csv.DictReader(open(OLDCSV))}
    bad = [k for k, r in pub.items() if (int(r['days_recorded']), int(r['SIDs_detected']), int(r['MX_flares']), int(r['C_flares'])) != tuple(T['old'][k][x] for x in ('days', 'sids', 'n_MX', 'n_C'))]
    print('published rows not reproduced from V1.1\'s files:', bad)
    # ---- the false flares, per quarter and per year
    Z = collections.defaultdict(lambda: [0, 0]); Y = collections.defaultdict(lambda: [0, 0]); one = {}
    for r in N3:
        if usable(r): k = (r['chan'].split('_')[0], r['flare_id'], round(r['peak']), r['shift']); one[k] = one.get(k, False) | bool(r['det'])
    for (rx, fid, p, s), d in one.items():
        for D, k in ((Z, (rx, quarter(p + s*60))), (Y, (rx, int(quarter(p + s*60))))): D[k][0] += 1; D[k][1] += d
    # ---- the clock: V1.1's correction against the present one, per logged day
    dc = {}
    m = J(CLK, 'out', 'clock_model.json')
    for rx, c in (('UKRAA', 'UKRAA_DHO23.4'), ('SSID', 'SSID_GQD19.6'), ('LOOP', 'LOOP_FTA20.9')):
        a = shifts(OLD, c); dc[rx] = {int(d): (-a.get(int(d), 0.0)) - o for d, o in m[rx]['per_day']}
    scr = J(ROOT, 'out', 'screen_summary.json'); rows = []; q0 = lambda x: '%d Q%d' % (int(x), round((x % 1)*4) + 1)
    lost = {rx: collections.Counter(quarter(d*86400.0) for d in d12[rx] - d13[rx]) for rx in RX}; back = {rx: collections.Counter(quarter(d*86400.0) for d in d13[rx] - d11[rx]) for rx in RX}
    gone = {rx: collections.Counter(quarter(d*86400.0) for d in d11[rx] - d13[rx]) for rx in RX}
    for k in sorted(set(T['new']) | set(pub), key=lambda k: (RX.index(k[0]), k[1])):
        rx, q = k; n = T['new'].get(k); o = pub.get(k); w = []
        if n is None or (n['days'] == 0 and not o): continue
        ch = [abs(v) for d, v in dc[rx].items() if quarter(d*86400.0) == q and abs(v) >= 5]
        if ch: w.append('clock correction changed on %s (by up to %d min)' % (days(len(ch)), max(ch)))
        if back[rx][q]: w.append('%s that V1.1 left out now count%s' % (days(back[rx][q]), 's' if back[rx][q] == 1 else ''))
        if gone[rx][q]: w.append('%s no longer count%s (receiver dead or at full scale, transmitter off or silent, or under 10 hours of good data)' % (days(gone[rx][q]), 's' if gone[rx][q] == 1 else ''))
        if not o: w.append('no row in the old table: under 15 days there')
        s = [T[x].get(k, {}).get('sids', 0) for x in ('old', 'clock', 'bad data', 'new')]
        w.append('SIDs %s: %d with V1.1, %d with the clock corrected, %d with bad data left out, %d with the new SID rules' % (q0(q), *s))
        y = Y[(rx, int(q))]; z = Z[k]; v = lambda r, x, f: '' if r is None or r[x] in (None, '') else f % float(r[x]); m3 = T['V1.3'].get(k)
        e = since(more.get(k, {})); e = ('Left out now: ' + '; '.join(e) if e else 'Nothing more left out') + ('. Thresholds chosen again. ' if rx != 'UKRAA' else '. ') + ('Days %d, before %d. SIDs %d, before %d' % (n['days'], m3['days'], n['sids'], m3['sids']) if m3 else "No row in V1.3's table")
        rows.append({'receiver': rx, 'quarter_start': '%.2f' % q, 'days_recorded_V1.3': m3['days'] if m3 else '', 'SIDs_V1.3': m3['sids'] if m3 else '', 'SIDs_per_day_V1.3': v(m3, 'per_day', '%.3f'), 'MX_flares_V1.3': m3['n_MX'] if m3 else '', 'pct_MX_with_SID_V1.3': v(m3, 'pct_MX', '%.1f'),
                     'C_flares_V1.3': m3['n_C'] if m3 else '', 'pct_C_with_SID_V1.3': v(m3, 'pct_C', '%.1f'), 'changed_since_V1.3': e} | dict(days_recorded_old=o['days_recorded'] if o else '', days_recorded_new=n['days'], SIDs_old=o['SIDs_detected'] if o else '', SIDs_new=n['sids'],
                         SIDs_per_day_old=o['SIDs_per_day'] if o else '', SIDs_per_day_new='%.3f' % n['per_day'] if n['days'] else '', MX_flares_old=o['MX_flares'] if o else '', MX_flares_new=n['n_MX'],
                         pct_MX_with_SID_old=o['pct_MX_with_SID'] if o else '', pct_MX_with_SID_new=v(n, 'pct_MX', '%.1f'), C_flares_old=o['C_flares'] if o else '', C_flares_new=n['n_C'],
                         pct_C_with_SID_old=o['pct_C_with_SID'] if o else '', pct_C_with_SID_new=v(n, 'pct_C', '%.1f'), false_flares_tried=z[0], false_flares_passed=z[1],
                         SIDs_expected_by_chance='%.1f' % (n['n_all']*y[1]/y[0]) if y[0] >= 20 else '',
                         above_chance='' if y[0] < 20 else 'yes' if chance(n['sids'], n['n_all']*y[1]/y[0]) < 0.05 else 'no', in_main_table='yes' if n['days'] >= 15 else 'no: under 15 good days', SIDs_clock_only=s[1], SIDs_bad_data_out=s[2], why='; '.join(w)))
    order = ['receiver', 'quarter_start'] + [k + s for k in ('days_recorded', 'SIDs', 'SIDs_per_day', 'MX_flares', 'pct_MX_with_SID', 'C_flares', 'pct_C_with_SID') for s in ('_old', '_V1.3', '_new')]; last = ['changed_since_V1.3', 'why']
    rows = [{k: r[k] for k in order + [k for k in r if k not in order + last] + last} for r in rows]
    with open(os.path.join(HERE, CSV), 'w', newline='', encoding='utf-8') as fh:
        x = csv.DictWriter(fh, fieldnames=list(rows[0])); x.writeheader(); x.writerows(rows)
    tot = {}
    for rx in RX:
        a = [r for r in rows if r['receiver'] == rx]; f = [sum(int(r[c] or 0) for r in a) for c in ('days_recorded_old', 'days_recorded_V1.3', 'days_recorded_new', 'SIDs_old', 'SIDs_clock_only', 'SIDs_bad_data_out', 'SIDs_V1.3', 'SIDs_new')]
        tot[rx] = dict(zip(('days_old', 'days_V1.3', 'days_new', 'sids_old', 'sids_clock', 'sids_bad', 'sids_V1.3', 'sids_new'), f)); ys = {y: Y[(rx, y)] for r_, y in sorted(Y) if r_ == rx}
        tot[rx]['false_by_year'] = {str(y): v for y, v in ys.items()}; print(NAME[rx], tot[rx])
    json.dump(dict(rows=rows, totals=tot), open(os.path.join(HERE, 'compare.json'), 'w'), indent=1); print(open(os.path.join(HERE, CSV), encoding='utf-8').read())


if __name__ == '__main__':
    main()
