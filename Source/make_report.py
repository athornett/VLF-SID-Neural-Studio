"""VLF SID analysis report V1.4 (251226): out/report/index.html + figures + interactive 3D views (one shared plotly.min.js).
Usage: python make_report.py"""
import html
import json
import os
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'out')
REP = os.path.join(OUT, 'report')
FACTS = os.path.join(os.path.dirname(HERE), 'package', 'manuals', 'facts.json')
MODEL = os.path.join(OUT, 'models', 'VLF_SID_LRO_V1.2_251226.vlfsid')
E = html.escape
VER, DATE, LONG = 'V1.4', '251226', '25 December 2026'

# what a reader of this edition must know first
NOTICE = ('<p><b>New in this edition:</b> hours in which one of the SuperSID\'s transmitters was silent, or another source covered it, no longer count: {left} in all, added up over its signals. So its figures have changed. '
          'Five statements in the edition of 24 December were wrong or too exact: <a href="#corrections">what was wrong and what is right</a>.</p>')
NNOTE = '<p>%s</p><div class="scroll"><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>'



TAB = os.path.join(os.path.dirname(HERE), 'tables')
TABLES = 'V1.2_251226'
CHARTS = tuple('LRO_SID_rates_%s_%s.png' % (n, TABLES) for n in ('old_and_new', 'through_solar_cycles', 'by_flare_type'))


def since(r):
    """what changed since the edition of 24 December (V1.3), if anything did"""
    t = r['changed_since_V1.3'].split(' Days ')[0].replace('Thresholds chosen again.', '').strip()
    if r['SIDs_V1.3'] == r['SIDs_new'] and r['days_recorded_V1.3'] == r['days_recorded_new']: return ''
    return t[:1].lower() + t[1:].rstrip('.') if t else 'thresholds chosen again'


def quarters():
    """every receiver and quarter, old and new, as rows of an HTML table; -> (rows, UKRAA SIDs of 2026 old, new)"""
    import csv
    R = list(csv.DictReader(open(os.path.join(TAB, 'LRO_SID_rates_old_and_new_%s.csv' % TABLES), encoding='utf-8-sig')))
    names = (('UKRAA', 'UKRAA receiver - DHO38 23.4 kHz'), ('SSID', 'SuperSID - up to eight transmitters'), ('LOOP', '134 cm loop - five transmitters'))
    out, h = [], lambda v, c='': '<td class="n%s">%s</td>' % (c, v if v != '' else '-')
    p = lambda v: v + '%' if v else ''
    for rx, nm in names:
        out.append('<tr class="g"><th colspan="18">%s</th></tr>' % nm)
        for r in R:
            if r['receiver'] != rx:
                continue
            why = r['why'].split('; SIDs ')[0]; why = 'New rules for SIDs only' if why.startswith('SIDs ') else why
            y, q = r['quarter_start'][:4], round(float(r['quarter_start']) % 1 * 4) + 1; few = r['in_main_table'] != 'yes'; had = bool(r['days_recorded_old'])
            doubt = r['above_chance'] == 'no'
            out.append('<tr%s><td>%s Q%d%s</td>' % (' class="hot"' if rx == 'UKRAA' and y == '2026' else '', y, q, ('*' if few else '') + ('&dagger;' if doubt else '')) + h(r['days_recorded_old'], ' o') + h(r['days_recorded_new']) + h(r['SIDs_old'], ' o') +
                       h(r['SIDs_clock_only'] if had else '', ' o') + h(r['SIDs_bad_data_out'] if had else '', ' o') + h(r['SIDs_V1.3'], ' o') + h(r['SIDs_new']) + h(r['SIDs_expected_by_chance'], ' o') + h(r['SIDs_per_day_old'], ' o') + h(r['SIDs_per_day_new']) +
                       h(r['MX_flares_old'], ' o') + h(r['MX_flares_new']) + h(p(r['pct_MX_with_SID_old']), ' o') + h(p(r['pct_MX_with_SID_new'])) + h(p(r['pct_C_with_SID_old']), ' o') + h(p(r['pct_C_with_SID_new'])) +
                       '<td class="y">%s</td></tr>' % E(why[:1].upper() + why[1:] + ('. Since 24 December: ' + since(r) if since(r) else '')))
    u = [r for r in R if r['receiver'] == 'UKRAA' and r['quarter_start'].startswith('2026')]
    return ''.join(out), sum(int(r['SIDs_old'] or 0) for r in u), sum(int(r['SIDs_new']) for r in u)


def main():
    import plotly.offline as po
    if os.path.isdir(REP):
        shutil.rmtree(REP)
    os.makedirs(os.path.join(REP, 'fig'))
    os.makedirs(os.path.join(REP, '3d'))
    for f in os.listdir(os.path.join(OUT, 'fig')):
        if f.startswith('heatmap_'):                 # every day by the hour: it would show when things near the receiver are switched on and off
            continue
        shutil.copy(os.path.join(OUT, 'fig', f), os.path.join(REP, 'fig', f))
    js = po.get_plotlyjs()
    with open(os.path.join(REP, '3d', 'plotly.min.js'), 'w', encoding='utf-8') as fh:
        fh.write(js)
    views = []
    for f in sorted(os.listdir(os.path.join(OUT, 'fig3d'))):
        h = open(os.path.join(OUT, 'fig3d', f), encoding='utf-8').read()
        assert js in h, f
        h = h.replace('<script>' + js + '</script>', '<script src="plotly.min.js"></script>')
        if js in h:
            h = h.replace(js, '')
        h = h.replace('<head>', '<head><title>%s</title>' % f[3:-5].replace('_', ' '), 1)
        open(os.path.join(REP, '3d', f), 'w', encoding='utf-8').write(h)
        views.append(f)
    for f in CHARTS:
        shutil.copy(os.path.join(TAB, f), os.path.join(REP, 'fig', f))
    F = json.load(open(FACTS, encoding='utf-8'))
    qrows, q_old, q_new = quarters(); C = json.load(open(os.path.join(TAB, 'compare.json')))['totals']
    st = F['screen_table']
    R = json.load(open(os.path.join(OUT, 'results.json'), encoding='utf-8'))
    man = json.loads(zipfile.ZipFile(MODEL).read('manifest.json'))
    S = R['stats']
    det = F['det_table'][1:]
    rows = ''.join('<tr><td>%s</td><td>%s</td><td><span class=bar style="--w:%s">%s</span></td><td>%s</td><td>%s</td></tr>' % (
        E(r[0]), E(r[1]), E(r[3].split(' ')[0]), E(r[3]), E(r[4]), E(r[5])) for r in det)
    nfits = sum(s['n'] for s in S.values())
    vname = {'3d_detection.html': 'Detection probability - DHO38, three receivers',
             '3d_epoch_SSID_GQD19.6.html': 'SID growth landscape - SuperSID, GQD 19.6 kHz',
             '3d_epoch_UKRAA_DHO23.4.html': 'SID growth landscape - UKRAA, DHO38 23.4 kHz',
             '3d_paths_globe.html': 'Paths globe - SuperSID, two periods',
             '3d_response_SSID_DHO23.4.html': 'SID size - SuperSID, DHO38',
             '3d_response_SSID_GQD19.6.html': 'SID size - SuperSID, GQD 19.6 kHz',
             '3d_response_SSID_NAA24.0.html': 'SID size - SuperSID, NAA',
             '3d_response_UKRAA_DHO23.4.html': 'SID size - UKRAA, DHO38',
             '3d_tau.html': 'Sluggishness: tau cloud'}
    opts = ''.join('<button data-v="%s">%s</button>' % (E(v), E(vname.get(v, v))) for v in views)

    def fig(name, cap, cls=''):
        return '<figure class="%s"><img src="fig/%s" alt="%s" loading="lazy"><figcaption>%s</figcaption></figure>' % (
            cls, E(name), E(cap), E(cap))

    def md(t):
        t = E(t)
        while '**' in t:
            t = t.replace('**', '<b>', 1).replace('**', '</b>', 1)
        return t
    trs = lambda T: ''.join('<tr>' + ''.join('<td>%s</td>' % E(str(c)) for c in r) + '</tr>' for r in T[1:]); ths = lambda T: ''.join('<th>%s</th>' % E(str(c)) for c in T[0])
    page = TEMPLATE.format(
        notice=NOTICE.replace('{left}', F['left_out_hours']), nnote=NNOTE % (md(F['nn_choice'].replace('(chapter 5.2)', '(section Bad data)')), ''.join('<th>%s</th>' % E(c) for c in F['nn_table'][0]), ''.join('<tr>' + ''.join('<td>%s</td>' % E(c) for c in r) + '</tr>' for r in F['nn_table'][1:])), nsids='{:,}'.format(sum(c['sids_new'] for c in C.values())), nuk=C['UKRAA']['sids_new'], nss='{:,}'.format(C['SSID']['sids_new']), nlo=C['LOOP']['sids_new'],
        nuko=C['UKRAA']['sids_old'], qrows=qrows, q_old=q_old, q_new=q_new, dead=st[-1][2].replace(' h', ''), screen=md(F['screen_text']), screen2=md(F['screen_text2']), qtext=md(F['quarter_text']), qsince=md(F['since_text'].replace('(chapter 5.2)', '(section Bad data)')), ttext=md(F['type_text']), falses=F['false_text'],
        srows=trs(st), shead=ths(st), srows2=trs(F['screen_table2']), shead2=ths(F['screen_table2']), prows=trs(F['period_table']), phead=ths(F['period_table']), crows=trs([0] + F['corrections']),
        f_change=fig(CHARTS[0], 'Days recorded, SIDs per day and share of M and X flares seen: old and new table', 'wide'), f_rates=fig(CHARTS[1], 'SIDs per day and share of flares seen, quarter by quarter, with the number of flares', 'wide'),
        f_type=fig(CHARTS[2], 'Share of flares that gave a SID, by flare size and by how long the flare lasted; white ticks: fake flare times', 'wide'),
        nflares=F['n_flares'], nfits='{:,}'.format(nfits),
        ukm=round(100 * S['UKRAA_DHO23.4']['frac_M']),
        ftm=round(100 * S['SSID_FTA20.9']['frac_M']), auc=man['day_auc_M'], rows=rows, opts=opts,
        ver=VER, d6=DATE, long=LONG, worst=F['clock_worst'], r0=F['size_low'], r1=F['size_high'], tau=F['tau'], tauq=F['tau_iqr'], mlow=F['M_low'], mhigh=F['M_high'],
        nnull='{:,}'.format(R['null']['windows']), nclean='{:,}'.format(R['null']['clean']), nwin=F['nn_n'], ntest=F['nn_test'],
        thr=F['nn_threshold'], nnq=F['nn_quiet'], nnm=F['nn_found'], data=md(F['data_text']), clock=md(F['clock_text']), epoch=md(F['epoch_text']), dett=md(F['det_text']),
        size=md(F['size_text']), direct=md(F['direction_text']), period=md(F['period_text'].replace('(chapter 5.2)', '(section Bad data)')), nn=md(F['nn_text']),
        f_cov=fig('coverage.png', 'Data coverage: every channel of the three receivers, day by day', 'wide'),
        f_clock=fig('clock_audit.png', 'The clock error taken off each receiver (line), and the error that DHO38\'s daily break and the flares show'),
        f_ep=''.join(fig('epoch_%s.png' % c, 'Median signal around the X-ray peak - %s' % c.replace('_', ' '), 'wide')
                     for c in ('UKRAA_DHO23.4', 'SSID_DHO23.4', 'SSID_GQD19.6', 'SSID_NAA24.0', 'LOOP_DHO23.4')),
        f_hero='fig/3d_epoch_UKRAA_DHO23.4.png',
        f_det=fig('3d_detection.png', 'Detection probability against flare class and Sun height') +
        fig('detection_probability.png', 'Detection probability against flare class, every channel'),
        f_size=fig('size_three_and_ten.png', 'The signal change after flares that raise the X-rays threefold and tenfold, UKRAA receiver and SuperSID', 'wide') +
        fig('3d_response_UKRAA_DHO23.4.png', 'SID size against flare size and Sun height - UKRAA receiver, DHO38 (dips count as plus)') +
        fig('3d_response_SSID_NAA24.0.png', 'SID size against flare size and Sun height - SuperSID, NAA (rises count as plus)') +
        fig('amplitude_vs_flux.png', 'Signal change against flare flux, DHO38 on three receivers'),
        f_direct=fig('direction.png', 'Share of the signal changes that are rises, by the height of the Sun over the middle of the path; the bars are 95% ranges', 'wide'),
        f_period=fig('seen_by_period.png', 'M and X flares that gave a SID on the SuperSID, up to 2016 and since 2023; the bars are 95% ranges', 'wide'),
        f_tau=fig('tau_delay.png', 'Time constant tau and delay of detected SIDs') +
        fig('3d_tau.png', 'Tau against flare size and Sun height'),
        f_null=fig('null_test.png', 'Real flares against fake flare times: the null test that sets the thresholds'),
        f_cyc=fig('cycle24_vs_25.png', 'Solar cycle 24 (2012-2016) against cycle 25 (2023-2026), SuperSID'),
    )
    open(os.path.join(REP, 'index.html'), 'w', encoding='utf-8').write(page)
    print(REP, sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(REP) for f in fs) / 1e6, 'MB')


TEMPLATE = '''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VLF SID analysis {ver} ({d6}) - Lichfield Radio Observatory</title>
<meta name="claude:search" content="Results report of sudden ionospheric disturbance (SID) monitoring with three VLF receivers compared with GOES X-ray solar flares: receiver clock checks, a physics model of the ionosphere's response, detection rates by transmitter path, a neural network, and rotatable 3D plots. A scientific results poster with figures, tables and interactive 3D views.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@500;700&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#070f26);--ink:light-dark(#111a2e,#e8ecf6);--band:#0b1f4b;--soft:light-dark(#eef1f7,#101a3a);--acc:#e0115f;--sun:#ff8a1f;--mut:light-dark(#4a5570,#a9b3cc)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 "Red Hat Text",system-ui,sans-serif;overflow-x:clip}}
h1,h2,h3{{font-family:"Red Hat Display",system-ui,sans-serif;line-height:1.08;margin:0 0 .5em}}
h1{{font-size:clamp(32px,4.6vw,52px);font-weight:700}}h2{{font-size:clamp(26px,3vw,36px);font-weight:700}}h3{{font-size:20px}}
a{{color:inherit}}b{{color:var(--acc)}}
.w{{max-width:1240px;margin:0 auto;padding:0 20px}}
header{{background:var(--band);color:#fff;padding:28px 0 36px}}
header .w{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:32px;align-items:center}}
header p{{color:#d6dcf0;max-width:62ch}}header b{{color:#ff6fa3}}
.kick{{font-size:14px;color:#9fb0dd;margin-bottom:10px}}
.hero{{background:#fff;border-radius:6px;padding:6px}}.hero img{{width:100%;display:block}}
.hero figcaption{{color:#333;font-size:13px;padding:4px 6px}}
.kpi{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-top:22px}}
.kpi div{{border-top:2px solid #4b63a8;padding-top:8px}}.kpi strong{{display:block;font:700 30px/1.1 "Red Hat Display";color:#fff}}
.kpi span{{font-size:13.5px;color:#c4cde6}}.kpi .hot strong{{color:#ff6fa3}}
nav{{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--soft)}}
nav .w{{display:flex;gap:18px;overflow-x:auto;padding-block:10px;white-space:nowrap;font-size:14.5px}}nav a{{text-decoration:none;color:var(--mut);flex:none}}nav a:hover{{color:var(--acc)}}
@media(max-width:900px){{nav{{position:static}}header .w{{grid-template-columns:minmax(0,1fr)}}.kpi{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
section{{padding:44px 0;border-bottom:1px solid var(--soft)}}section:nth-of-type(even){{background:var(--soft)}}
.two{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px;align-items:start}}
@media(max-width:800px){{.two{{grid-template-columns:minmax(0,1fr)}}}}
p{{max-width:72ch}}
figure{{margin:0 0 18px;background:#fff;border-radius:6px;padding:8px}}figure img{{width:100%;display:block;height:auto}}
figcaption{{font-size:13.5px;color:#3c4660;padding:6px 4px 0}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px}}
.figs .wide{{grid-column:1/-1}}
table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid color-mix(in srgb,var(--ink) 15%,transparent)}}
table.q{{font-size:13px}}table.q th,table.q td{{padding:5px 7px}}table.q thead th{{vertical-align:bottom}}td.n{{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}}td.o{{color:var(--mut);font-weight:400}}td.y{{min-width:300px;font-size:12.5px;line-height:1.35}}table.q td:first-child{{white-space:nowrap}}tr.g th{{padding-top:16px;color:var(--ink);font-size:15px}}tr.hot{{background:color-mix(in srgb,var(--acc) 9%,transparent)}}
th{{font-family:"Red Hat Display";font-size:14px;color:var(--mut)}}
.bar{{display:inline-block;min-width:4.5em;padding:2px 6px;background:linear-gradient(90deg,color-mix(in srgb,var(--acc) 35%,transparent) var(--w),transparent var(--w));border:1px solid var(--acc);border-radius:3px;font-variant-numeric:tabular-nums}}
.scroll{{overflow-x:auto}}section .scroll{{margin-bottom:18px}}
.v3 .pick{{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}}
.v3 button{{font:600 14.5px "Red Hat Text";min-height:44px;padding:8px 14px;border-radius:6px;border:1px solid var(--band);background:var(--bg);color:var(--ink);cursor:pointer}}
.v3 button[aria-pressed=true]{{background:var(--band);color:#fff}}
.v3 button:focus-visible{{outline:3px solid var(--acc);outline-offset:2px}}
.stage{{background:#fff;border-radius:6px;height:min(76vh,760px);display:grid;place-items:center;color:#333}}
.stage iframe{{width:100%;height:100%;border:0;border-radius:6px}}
.note{{font-size:14px;color:var(--mut)}}
footer{{padding:30px 0 50px;font-size:14px;color:var(--mut)}}
@media(max-width:600px){{table{{font-size:13px}}}}
</style></head><body>
<header><div class="w"><div>
<div class="kick">Lichfield Radio Observatory - VLF sudden ionospheric disturbances, 2012-2026 - report {ver}, {long}</div>
<h1>Over a third of M flares show on the UKRAA receiver, over half on the SuperSID</h1>
<p>Three VLF receivers at Lichfield, compared minute by minute with the GOES X-ray satellites. The receivers' clocks were put right and the times when a receiver was dead or a transmitter off were left out; then a physics model of the D region was fitted to every flare and checked against fake flare times. Bigger flares make bigger SIDs. Most signals nearly always change the same way, but on some the direction turns round with the Sun's height. With thresholds that let through about 3% of fake flares per signal, the UKRAA receiver on DHO38 shows <b>{ukm}% of M flares</b>, and the SuperSID's best signal (Sainte-Assise, 20.9 kHz, 2012 to 2016) {ftm}%.</p>{notice}
<div class="kpi"><div><strong>{nflares}</strong><span>GOES flares of class C1 or more that could be judged on at least one signal</span></div>
<div><strong>{nsids}</strong><span>SIDs found: {nuk} UKRAA, {nss} SuperSID, {nlo} loop</span></div>
<div class="hot"><strong>{worst} min</strong><span>worst clock error found and corrected</span></div>
<div><strong>{dead} h</strong><span>of 2026 with the UKRAA receiver dead, now left out</span></div></div>
</div><figure class="hero"><img src="{f_hero}" alt="Median SID on DHO38 against time and flare size"><figcaption>The median SID on DHO38 23.4 kHz (UKRAA receiver): signal against minutes from the X-ray peak and flare size.</figcaption></figure></div></header>
<nav><div class="w scroll"><a href="#data">Data and clocks</a><a href="#bad">Bad data</a><a href="#shape">Shape</a><a href="#detect">How often seen</a><a href="#quarters">SIDs per quarter</a><a href="#law">Size and direction</a><a href="#tau">Sluggishness</a><a href="#null">Null test</a><a href="#net">Neural network</a><a href="#views">3D views</a><a href="#corrections">Corrections</a><a href="#prog">The program</a></div></nav>
<section id="data"><div class="w"><h2>Two receiver clocks were wrong - one by an hour, one by up to {worst} minutes</h2>
<div class="two"><div><p>The analysis used {data}</p><p>{clock}</p></div><div>{f_clock}</div></div>
<div class="figs">{f_cov}</div></div></section>
<section id="bad"><div class="w"><h2>For {dead} hours of 2026 the UKRAA receiver was dead, and some of the SuperSID's transmitters were silent for months at a time</h2>
<div class="scroll"><table><thead><tr>{shead}</tr></thead><tbody>{srows}</tbody></table></div>
<p>{screen}</p>
<div class="scroll"><table><thead><tr>{shead2}</tr></thead><tbody>{srows2}</tbody></table></div>
<p>{screen2}</p>
<p><b>The rules.</b> Four are the same for every receiver and every year. A trace that moves by no more than two steps of the recorder for an hour is a dead receiver. A recorder at full scale, with 10 minutes on either side, shows interference. DHO38 is off every day from 07:00 to 08:00 UT, and at any time when its signal suddenly falls to that level. Any other signal that falls very suddenly to the lowest level of the days around it, and comes back as suddenly within 12 hours, had a pause of its transmitter. The long silences and the second source were found in the SuperSID's own record and are kept as a list, LRO_silent_transmitters_V1.0_251226.csv in this folder. A day counts as recorded if at least 10 good hours are left on one channel.</p></div></section>
<section id="shape"><div class="w"><h2>A SID is a dip on some signals and a rise on others, usually largest within minutes of the X-ray peak</h2><p>{epoch}</p>
<div class="figs">{f_ep}</div></div></section>
<section id="detect"><div class="w"><h2>Between {mlow} and {mhigh} of M flares give a detected SID, depending on the signal and the receiver</h2>
<div class="scroll"><table><thead><tr><th>Signal</th><th>Path km</th><th>M flares detected (n)</th><th>X flares (n)</th><th>Half seen at</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">The path lengths are approximate, because the receivers' position is rounded to whole degrees (53° N, 2° W).</p>
<p>{dett}</p>
<div class="figs">{f_period}</div><p>{period}</p>
<div class="scroll"><table><thead><tr>{phead}</tr></thead><tbody>{prows}</tbody></table></div>
<div class="figs">{f_det}</div></div></section>
<section id="quarters"><div class="w"><h2>The rebuilt table has {nuk} UKRAA SIDs instead of {nuko}, and {q_new} instead of {q_old} in 2026</h2><p>{qtext}</p><p>{qsince}</p>
<div class="figs">{f_rates}{f_change}{f_type}</div><p>{ttext}</p>
<div class="scroll"><table class="q"><thead><tr><th rowspan="2">Quarter</th><th colspan="2">Days recorded</th><th colspan="6">SIDs</th><th colspan="2">SIDs per day</th><th colspan="2">M and X flares</th><th colspan="2">... with a SID</th><th colspan="2">C flares with a SID</th><th rowspan="2">What changed</th></tr>
<tr><th>old</th><th>new</th><th>old</th><th>clock right</th><th>bad data out</th><th>24 Dec</th><th>new</th><th>by chance</th><th>old</th><th>new</th><th>old</th><th>new</th><th>old</th><th>new</th><th>old</th><th>new</th></tr></thead><tbody>{qrows}</tbody></table></div>
<p class="note">Old: LRO_SID_rates_quarterly_V1.0_151226.csv. "Clock right" and "bad data out" show how the old count changes step by step before the new rules for SIDs are applied (each step has its own thresholds). "24 Dec" is the table of the edition of 24 December (V1.1_241226, program V1.3), and the last column says what has changed since. "By chance" is the number of new SIDs to expect if no flare had any effect; &dagger; marks the quarters whose SIDs are no more than chance could give (5% test). A dash: no row in the old table, or fewer than 5 M and X flares or 10 C flares. * Under 15 good days, so not in the main table. The files LRO_SID_rates_quarterly_V1.2_251226.csv and LRO_SID_rates_old_and_new_V1.2_251226.csv in this folder hold the numbers.</p></div></section>
<section id="law"><div class="w"><h2>A tenfold rise in X-rays gives a SID {r0} to {r1} times as big as a threefold rise</h2><p>{size}</p>
<div class="figs">{f_size}</div><h2>On three SuperSID signals the direction turns round with the Sun's height</h2><p>{direct}</p>
<div class="figs">{f_direct}</div></div></section>
<section id="tau"><div class="w"><h2>The D region answers in a few minutes</h2><p>The fitted time constant tau has a median of {tau} minutes (middle half {tauq}). The scatter from flare to flare is large: the 3D view shows no strong dependence on flare size or Sun height.</p><div class="figs">{f_tau}</div></div></section>
<section id="null"><div class="w"><h2>Thresholds are set so that only about 3% of fake flares pass on each signal</h2>
<p>The same model was fitted at {nnull} fake flare times (each real flare on each channel, moved by two days). Fake times with a real flare nearby were removed, leaving {nclean}. A response counts as a SID only if it is large and clear, stands out from the same minutes of the 14 days around it, and is at least twice as large as any sudden step beside it. So the ordinary dips at dawn and dusk and a switching transmitter do not count.</p>
<p>Each channel's thresholds were chosen on three quarters of the recordings and tested on the other quarter, in turn, so that about 3% of fake flares pass in recordings that were not used to choose them. A receiver with several channels has more chances to be fooled: {falses}.</p>
<div class="figs">{f_null}{f_cyc}</div></div></section>
<section id="net"><div class="w"><h2>A neural network gives a second opinion without GOES</h2>
<p>A small 1-D convolutional network looks at two hours of one channel and gives the probability that a SID starts, plus an estimate of the flare size. It was trained with PyTorch on {nwin} GOES-labelled windows from the Lichfield data, tested on {ntest} from other months, and runs in C++ inside the program, where you can teach it your own receiver. Measured on held-out months, with the corrected clocks and without the bad data: {nn}</p>
<p>The default threshold ({thr}) lets through {nnq} of the quiet daytime windows and finds {nnm} of the M flares.</p>{nnote}</div></section>
<section id="views" class="v3"><div class="w"><h2>Turn the relationships round in 3D</h2>
<p>Choose a view. Drag to rotate, scroll to zoom, hover for values. Each view loads on demand (about 5 MB the first time, for the plotting library).</p>
<div class="pick" id="pick">{opts}</div><div class="stage" id="stage"><span>Choose a view above</span></div></div></section>
<section id="corrections"><div class="w"><h2>Five statements in the edition of 24 December were wrong or too exact</h2>
<div class="scroll"><table><thead><tr><th>About</th><th>What V1.3 said</th><th>What the results show</th></tr></thead><tbody>{crows}</tbody></table></div>
<p>The figures on the right come from this edition's results. The clocks have not changed since V1.3.</p></div></section>
<section id="prog"><div class="w"><h2>VLF SID Neural Studio {ver}: the program behind this report</h2>
<p>Everything here can be repeated on other recordings with <b>VLF SID Neural Studio</b>. It reads Radio SkyPipe, SuperSID and Spectrum Lab files and screenshots, downloads GOES, checks and corrects clocks, fits the response model and scans with the network. It also has day views, 3D views, CSV export and an HTML report. There are three versions: a GNU Radio flowgraph, a small-blocks flowgraph, and a Standalone version with an offline bundle maker for computers without internet. The heavy routines are in C++. It is free software under the GNU AGPL-3.0 and permanently in beta, with manuals included.</p>
<p class="note">By Andrew Thornett, Lichfield Radio Observatory (astronomy.me.uk), with the assistance of Claude AI (Anthropic). GOES X-ray data: NOAA NCEI. Feedback: contact@astronomy.me.uk</p></div></section>
<footer><div class="w">VLF SID analysis report {ver} ({d6}). Permanent beta: amateur-produced, no guarantees, use at your own risk. Results are estimates; see the manual for the methods. The figures, flare-by-flare table and interactive views are in the Analysis_Report folder of the release. The table lists every fit, with one exception: on the American signal from August 2023 to March 2025, when another source often covered it, it lists only the flares that gave a SID and the M and X flares that could be judged. The results were worked out from all fits. So a few figures for this signal, such as the size of a SID after a tenfold rise, come out slightly different from the table.</div></footer>
<script>{{
const pick=document.getElementById('pick'),stage=document.getElementById('stage');
pick.addEventListener('click',e=>{{const b=e.target.closest('button');if(!b)return;
for(const x of pick.querySelectorAll('button'))x.setAttribute('aria-pressed',x===b?'true':'false');
stage.textContent='';const f=document.createElement('iframe');f.title=b.textContent;f.src='3d/'+b.dataset.v;stage.appendChild(f);}});
}}</script>
</body></html>
'''

if __name__ == '__main__':
    main()
