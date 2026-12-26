"""Which flares gave a SID at Lichfield Radio Observatory, by class and by duration (real data)  V1.4_251226
-> LRO_SID_rates_by_flare_type_V1.2_251226.png and by_type.json
A flare counts as 'seen' by a receiver when any of its channels gave a SID (V1.3 rules: response.py, calibrate.py) on a
sunlit path, with no bigger flare in the hour before.  White ticks: the same count at fake flare times (each flare moved
by two days, with no real flare there), so the height that chance alone would give."""
import os, sys, json, datetime as dt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'vlf_sid')); os.chdir(os.path.join(ROOT, 'vlf_sid'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from goes import load_flares
from calibrate import usable, clean_null
from timefig import flares_seen, BG, PAN, INK, EDGE

R = json.load(open(os.path.join(ROOT, 'out', 'flare_responses.json'))); N = json.load(open(os.path.join(ROOT, 'out', 'flare_responses_null.json')))
F = {f['id']: f for f in load_flares()}
yr = lambda t: dt.datetime.fromtimestamp(t, dt.UTC).year
cl = lambda f: 'X' if f >= 1e-4 else 'M' if f >= 1e-5 else 'C' if f >= 1e-6 else 'B'
seen = flares_seen(R, usable); fake = flares_seen(clean_null(N), usable)


def style(ax):
    ax.set_facecolor(PAN); ax.tick_params(colors=INK, labelsize=14); ax.grid(alpha=0.15)
    for s in ax.spines.values(): s.set_color(EDGE)


groups = [('SuperSID, cycle 24 (2012-16)', 'SSID', lambda y: y <= 2017, '#7fd1ff'),
          ('SuperSID, cycle 25 (2023-26)', 'SSID', lambda y: y >= 2023, '#3f8fd8'),
          ('UKRAA receiver (2023-26)', 'UKRAA', lambda y: True, '#ffcf5a'),
          ('134 cm loop (2026)', 'LOOP', lambda y: True, '#7ee0a1')]
pick = lambda S, k, sel, test: [d for (kk, fid), (c, d) in S.items() if kk == k and sel(yr(F[fid]['peak'])) and test(F[fid])]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(16, 8.4), dpi=100, facecolor=BG, gridspec_kw=dict(width_ratios=[1.25, 1])); out = {}; first = [True]


def bar(ax, x, w, v, u, col, name):
    p = 100*np.mean(v); ax.bar(x, p, width=w, color=col, label=name)
    c = 100*np.mean(u) if len(u) >= 20 else None
    if c is not None:
        ax.plot([x - w/2, x + w/2], [c, c], color='white', lw=2.2, solid_capstyle='butt', label='chance: the same test at fake flare times' if ax is b1 and first[0] else None); first[0] = False
    ax.text(x, max(p, c or 0) + 1.5, '%d' % len(v), color=INK, fontsize=10, ha='center', rotation=90, va='bottom')
    return dict(pct=round(p, 1), n=len(v), chance_pct=None if c is None else round(c, 1), n_fake=len(u))


for gi, (nm, k, sel, col) in enumerate(groups):
    done = False
    for ci, c in enumerate('BCMX'):
        test = lambda f: cl(f['peak_flux']) == c
        v, u = pick(seen, k, sel, test), pick(fake, k, sel, test)
        if len(v) >= 5: out['%s, %s' % (nm, c)] = bar(b1, ci + (gi - 1.5)*0.2, 0.19, v, u, col, None if done else nm); done = True
b1.set_xticks(range(4)); b1.set_xticklabels(['B\n(tiny)', 'C\n(small)', 'M\n(medium)', 'X\n(large)'], color=INK, fontsize=15)
b1.set_ylabel('flares that gave a SID (%)', color=INK, fontsize=16); b1.set_ylim(0, 118); b1.set_yticks(range(0, 101, 20)); style(b1)
b1.legend(fontsize=12, facecolor=PAN, edgecolor=EDGE, labelcolor=INK, loc='upper left')
b1.set_title('By flare class  (numbers: flares judged, sunlit path)', color=INK, fontsize=16, loc='left')
for gi, (nm, k, sel, col) in enumerate([groups[2], groups[3], ('SuperSID (both cycles)', 'SSID', lambda y: True, '#7fd1ff')]):
    for di, (lo, hi, dn) in enumerate(((0, 15, 'short'), (15, 30, 'medium'), (30, 1e9, 'long'))):
        test = lambda f: cl(f['peak_flux']) == 'M' and lo <= (f['end'] - f['start'])/60 < hi
        v, u = pick(seen, k, sel, test), pick(fake, k, sel, test)
        if len(v) >= 5: out['M %s, %s' % (dn, nm)] = bar(b2, di + (gi - 1)*0.26, 0.25, v, u, col, nm if di == 0 else None)
b2.set_xticks(range(3)); b2.set_xticklabels(['short\n(< 15 min)', 'medium\n(15-30 min)', 'long-duration\n(> 30 min)'], color=INK, fontsize=15)
b2.set_ylim(0, 118); b2.set_yticks(range(0, 101, 20)); style(b2); b2.legend(fontsize=12, facecolor=PAN, edgecolor=EDGE, labelcolor=INK, loc='upper left')
b2.set_title('M-class flares by duration', color=INK, fontsize=16, loc='left')
fig.suptitle('Which flares gave a SID at Lichfield Radio Observatory  -  V1.2, 25 December 2026 (corrected clocks, bad data left out)', color=INK, fontsize=17, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(HERE, 'LRO_SID_rates_by_flare_type_V1.2_251226.png'), facecolor=BG); plt.close(fig)
json.dump(out, open(os.path.join(HERE, 'by_type.json'), 'w'), indent=1)
for k, v in out.items(): print('%-36s %5.1f%% of %-5d chance %s' % (k, v['pct'], v['n'], v['chance_pct']))
