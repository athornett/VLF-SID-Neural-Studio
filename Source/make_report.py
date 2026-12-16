"""VLF SID analysis report V1.0 (151226): out/report/index.html + figures + interactive 3D views (one shared plotly.min.js).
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
MODEL = os.path.join(OUT, 'models', 'VLF_SID_LRO_V1.0_151226.vlfsid')
E = html.escape


def main():
    import plotly.offline as po
    if os.path.isdir(REP):
        shutil.rmtree(REP)
    os.makedirs(os.path.join(REP, 'fig'))
    os.makedirs(os.path.join(REP, '3d'))
    for f in os.listdir(os.path.join(OUT, 'fig')):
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
    F = json.load(open(FACTS, encoding='utf-8'))
    R = json.load(open(os.path.join(OUT, 'results.json'), encoding='utf-8'))
    man = json.loads(zipfile.ZipFile(MODEL).read('manifest.json'))
    S = R['stats']
    det = F['det_table'][1:]
    rows = ''.join('<tr><td>%s</td><td>%s</td><td><span class=bar style="--w:%s">%s</span></td><td>%s</td><td>%s</td></tr>' % (
        E(r[0]), E(r[1]), E(r[3].split(' ')[0]), E(r[3]), E(r[4]), E(r[5])) for r in det)
    nflares = max(s['n'] for s in S.values())
    nfits = sum(s['n'] for s in S.values())
    vname = {'3d_detection.html': 'Detection probability - DHO38, three receivers',
             '3d_epoch_SSID_GQD19.6.html': 'SID growth landscape - SuperSID, GQD 19.6 kHz',
             '3d_epoch_UKRAA_DHO23.4.html': 'SID growth landscape - UKRAA, DHO38 23.4 kHz',
             '3d_paths_globe.html': 'Paths globe - detection by transmitter',
             '3d_response_SSID_DHO23.4.html': 'SID size law - SuperSID, DHO38',
             '3d_response_SSID_GQD19.6.html': 'SID size law - SuperSID, GQD',
             '3d_response_SSID_NAA24.0.html': 'SID size law - SuperSID, NAA (rising signal)',
             '3d_response_UKRAA_DHO23.4.html': 'SID size law - UKRAA, DHO38',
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
    page = TEMPLATE.format(
        nflares='{:,}'.format(nflares), nfits='{:,}'.format(nfits),
        ukm=round(100 * S['UKRAA_DHO23.4']['frac_M']), gqm=round(100 * S['SSID_GQD19.6']['frac_M']),
        ftm=round(100 * S['SSID_FTA20.9']['frac_M']), auc=man['day_auc_M'], rows=rows, opts=opts,
        data=md(F['data_text']), clock=md(F['clock_text']), epoch=md(F['epoch_text']), dett=md(F['det_text']),
        law=md(F['law_text']), path=md(F['path_text']), nn=md(F['nn_text']),
        f_cov=fig('coverage.png', 'Data coverage: every channel of the three receivers, day by day'),
        f_clock=fig('clock_audit.png', 'Clock offsets found from GOES flares, by 10-day period'),
        f_ep=''.join(fig('epoch_%s.png' % c, 'Median signal around the X-ray peak - %s' % c.replace('_', ' '), 'wide')
                     for c in ('UKRAA_DHO23.4', 'SSID_DHO23.4', 'SSID_GQD19.6', 'SSID_NAA24.0', 'LOOP_DHO23.4')),
        f_hero='fig/3d_epoch_UKRAA_DHO23.4.png',
        f_det=fig('3d_detection.png', 'Detection probability against flare class and Sun height') +
        fig('detection_probability.png', 'Detection probability against flare class, every channel'),
        f_law=fig('3d_response_UKRAA_DHO23.4.png', 'SID size law - UKRAA, DHO38 (signal falls)') +
        fig('3d_response_SSID_NAA24.0.png', 'SID size law - SuperSID, NAA (signal rises)') +
        fig('amplitude_vs_flux.png', 'Signal change against flare flux, DHO38 on three receivers'),
        f_globe=fig('3d_paths_globe.png', 'The paths to Lichfield; wall height = fraction of M and X flares detected'),
        f_tau=fig('tau_delay.png', 'Time constant tau and delay of detected SIDs') +
        fig('3d_tau.png', 'Tau against flare size and Sun height'),
        f_null=fig('null_test.png', 'Real flares against fake flare times: the null test that sets the thresholds'),
        f_cyc=fig('cycle24_vs_25.png', 'Solar cycle 24 (2012-2016) against cycle 25 (2023-2026), SuperSID'),
        f_heat=fig('heatmap_UKRAA_DHO23.4.png', 'UKRAA DHO38: every day (rows) by time of day (columns)', 'wide'),
    )
    open(os.path.join(REP, 'index.html'), 'w', encoding='utf-8').write(page)
    print(REP, sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(REP) for f in fs) / 1e6, 'MB')


TEMPLATE = '''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VLF SID analysis - Lichfield Radio Observatory</title>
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
nav .w{{display:flex;gap:18px;overflow-x:auto;padding-block:10px;white-space:nowrap;font-size:14.5px}}nav a{{text-decoration:none;color:var(--mut)}}nav a:hover{{color:var(--acc)}}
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
th{{font-family:"Red Hat Display";font-size:14px;color:var(--mut)}}
.bar{{display:inline-block;min-width:4.5em;padding:2px 6px;background:linear-gradient(90deg,var(--acc) var(--w),transparent var(--w));border:1px solid var(--acc);border-radius:3px;font-variant-numeric:tabular-nums}}
.scroll{{overflow-x:auto}}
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
<div class="kick">Lichfield Radio Observatory - VLF sudden ionospheric disturbances, 2012-2026 - report V1.0, 15 December 2026</div>
<h1>Solar flares dim the 23.4 kHz signal from Germany for half an hour - but most M flares hide in the noise</h1>
<p>Three VLF receivers at Lichfield, compared minute by minute with the GOES X-ray satellites. After correcting the receivers' clocks, a physics model of the D region was fitted to every flare and checked against fake flare times. SIDs grow steadily with flare size and the sign of the change depends on the path. At a 3% false-alarm rate the short paths to GQD and FTA catch about <b>{gqm}-{ftm}% of M flares</b>, while DHO38 catches {ukm}%.</p>
<div class="kpi"><div><strong>{nflares}</strong><span>GOES flares C1+ in the recording periods</span></div>
<div><strong>{nfits}</strong><span>flare-by-channel fits, 14 channels</span></div>
<div class="hot"><strong>-161 min</strong><span>worst clock error found and corrected</span></div>
<div><strong>{auc:.2f}</strong><span>network daytime AUC, M flares, without GOES</span></div></div>
</div><figure class="hero"><img src="{f_hero}" alt="Median SID on DHO38 against time and flare size"><figcaption>The median SID on DHO38 23.4 kHz (UKRAA receiver): signal against minutes from the X-ray peak and flare size.</figcaption></figure></div></header>
<nav><div class="w scroll"><a href="#data">Data and clocks</a><a href="#shape">What a SID looks like</a><a href="#detect">How often a SID is seen</a><a href="#law">Size and sign</a><a href="#tau">Sluggishness</a><a href="#null">Null test</a><a href="#net">Neural network</a><a href="#views">Interactive 3D</a><a href="#prog">The program</a></div></nav>
<section id="data"><div class="w"><h2>Two receiver clocks were wrong - one by an hour, one by up to 161 minutes</h2>
<div class="two"><div><p>The analysis used {data}</p><p>{clock}</p></div><div>{f_clock}</div></div>
<div class="figs">{f_cov}{f_heat}</div></div></section>
<section id="shape"><div class="w"><h2>The signal falls on short paths and rises on long ones, peaking well after the X-rays</h2><p>{epoch}</p>
<div class="figs">{f_ep}</div></div></section>
<section id="detect"><div class="w"><h2>A SID is seen for a quarter to a half of M flares, depending on the path</h2>
<div class="scroll"><table><thead><tr><th>Channel</th><th>Path km</th><th>M flares detected (n)</th><th>X flares (n)</th><th>Half seen at</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>{dett}</p><div class="figs">{f_det}</div></div></section>
<section id="law"><div class="w"><h2>SID size follows the flare's flux rise to the power 0.6-0.7 on every path</h2><p>{law}</p>
<div class="figs">{f_law}</div><div class="two"><div>{f_globe}</div><div><h3>Which transmitters work best from Lichfield</h3><p>{path}</p></div></div></div></section>
<section id="tau"><div class="w"><h2>The D region answers in about 3 minutes</h2><p>The fitted time constant tau has a median of 3 minutes (middle half 1-10). The scatter from flare to flare is large: the 3D view shows no strong dependence on flare size or Sun height.</p><div class="figs">{f_tau}</div></div></section>
<section id="null"><div class="w"><h2>Thresholds are set so that only 3% of fake flares pass</h2>
<p>The same model was fitted at 43,184 fake flare times (each real flare moved by two days). Fake times with a real flare nearby were removed, leaving 19,676. On every channel the thresholds were then chosen so that at most 3% of fake flares count as SIDs, while catching as many flares of C5 and above as possible. VLF signals wander and the DHO38 transmitter often steps its power, so even big flares separate from fake ones only moderately. This is why the detection rates above are honest rather than high.</p>
<div class="figs">{f_null}{f_cyc}</div></div></section>
<section id="net"><div class="w"><h2>A neural network finds SIDs without GOES about as well as the physics model</h2>
<p>A small 1-D convolutional network looks at two hours of one channel and gives the probability that a SID starts, plus an estimate of the flare size. It was trained with PyTorch on 56,493 GOES-labelled windows from the Lichfield data and runs in C++ inside the program, where you can teach it your own receiver. Measured on held-out months: {nn}</p>
<p>The default threshold (0.86) lets through 3% of quiet daytime windows and finds about 29% of M-flare SIDs, close to the physics model's rate on DHO38.</p></div></section>
<section id="views" class="v3"><div class="w"><h2>Turn the relationships round in 3D</h2>
<p>Choose a view. Drag to rotate, scroll to zoom, hover for values. Each view loads on demand (about 5 MB the first time, for the plotting library).</p>
<div class="pick" id="pick">{opts}</div><div class="stage" id="stage"><span>Choose a view above</span></div></div></section>
<section id="prog"><div class="w"><h2>VLF SID Neural Studio V1.0: the program behind this report</h2>
<p>Everything here can be repeated on other recordings with <b>VLF SID Neural Studio</b>. It reads Radio SkyPipe, SuperSID and Spectrum Lab files and screenshots, downloads GOES, checks and corrects clocks, fits the response model and scans with the network. It also has day views, 3D views, CSV export and an HTML report. There are three versions: a GNU Radio flowgraph, a small-blocks flowgraph, and a Standalone version with an offline bundle maker for computers without internet. The heavy routines are in C++. It is free software under the GNU AGPL-3.0 and permanently in beta, with manuals included.</p>
<p class="note">By Andrew Thornett, Lichfield Radio Observatory (astronomy.me.uk), with the assistance of Claude AI (Anthropic). GOES X-ray data: NOAA NCEI. Feedback: contact@astronomy.me.uk</p></div></section>
<footer><div class="w">VLF SID analysis report V1.0 (151226). Results are estimates; see the manual for the methods. The figures, flare-by-flare table and interactive views are in the Analysis_Report folder of the release.</div></footer>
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
