"""Build VLF SID Neural Studio V1.4 (251226): the calculations module (vs_core, with the C++ core embedded), the
embedded scripts and network, the GNU Radio flowgraph (main edition) and the small-blocks edition.

Pattern and the manuals window / feedback form from Andrew Thornett's 1420MHz Neural Studio and 1420MHz Galaxy Studio
V1.6 (renamed). The calculations are the analysis modules of this project, unchanged, joined into one module.

Usage: python build_vlf.py [--no-manuals] [--model path.vlfsid]
"""
import ast
import base64
import io
import json
import os
import re
import sys
import textwrap
import zipfile
import zlib

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), 'package')
GEN = os.path.join(PKG, 'generated')
OUT = os.path.join(PKG, 'grc')
MAN = os.path.join(PKG, 'manuals')
GS_GRC = os.path.join(PKG, 'from_galaxy_studio_V1.6', '1420MHz_Galaxy_Studio_V1.6.grc')     # the Manuals window and feedback form
VER, DATE, FN = 'V1.4', '251226', 'VLF_SID_Neural_Studio'
NAME = 'VLF SID Neural Studio'
M = dict(grc='%s_%s_Manual_%s.docx' % (FN, VER, DATE), small='%s_%s_small_blocks_Manual_%s.docx' % (FN, VER, DATE),
         sa='%s_Standalone_%s_Manual_%s.docx' % (FN, VER, DATE),
         bg='%s_%s_small_blocks_Block_Guide_%s.docx' % (FN, VER, DATE))
MODEL_SRC = os.path.join(os.path.dirname(HERE), 'out', 'models', 'VLF_SID_LRO_V1.2_251226.vlfsid')
DISCLAIMER = ('EXPERIMENTAL. VLF SID Neural Studio is an experimental machine-learning project. Its physics model and neural network learn from a limited set of recordings at one observatory, and what they report are approximations that can be imprecise or wrong. They are not an authoritative account of how the ionosphere responds to solar flares, and they are not new measurements. Where they agree with established ionospheric physics, that is a check on the method; where they disagree, the likeliest cause is the method or the data, not a discovery. For anything important, rely on the GOES record, established physics and the peer-reviewed literature.'
              ' PERMANENT BETA. Amateur-produced software, given free in the hope that it is useful, with NO GUARANTEE of '
              'any kind. No liability is accepted for any damage or loss from its use; its security is not guaranteed. '
              'Use it at your own risk. Please report problems and ideas (Feedback..., or contact@astronomy.me.uk).')
README = '''=====  VLF SID NEURAL STUDIO  ''' + VER + ''' BETA  (''' + DATE + ''')  =====
Sudden ionospheric disturbances (SIDs) from VLF receivers, with the GOES X-ray satellites: read UKRAA / Radio SkyPipe,
SuperSID and Spectrum Lab data (even chart screenshots), work out and check the receivers' clocks, leave out
bad data (receiver dead, recorder at full scale, transmitter off), download the GOES flux and flare lists, fit the
ionosphere's response to every flare (physics model, C++ core), scan for SIDs with a neural network that you can teach
your own receiver, and write a catalogue and report.
Andrew Thornett, Lichfield Radio Observatory (astronomy.me.uk), with the assistance of Claude AI (Anthropic).

THE FLOWGRAPH: no receiver - the program works on recorded files. The window (tabs Data, GOES, Day view, SIDs,
Network, About) is built by the snippet vs_finish from the modules vs_core (the calculations: file formats, GOES,
quiet-day curves, the flare response model, the network, the C++ core), vs_gui (the window), vs_scripts (the training
script, installed into a folder when needed) and vs_default_model (the built-in network). Manuals: F1 or About tab.
A tiny stream (vs_idle_src -> vs_idle_sink) gives the scheduler something to run; it does nothing.

''' + DISCLAIMER + '''

VERSION HISTORY
  V1.0  15 Dec 2026  First version: Lichfield Radio Observatory UKRAA (DHO38 23.4 kHz), SuperSID (8 transmitters)
                     and 134 cm loop data, clock audit against GOES, null-calibrated flare response model, SID network.
  V1.1  16 Dec 2026  Marked as an experimental machine-learning project (About tab, DISCLAIMER.txt, manuals).
  V1.2  24 Dec 2026  Receiver clocks. Radio SkyPipe times are turned into UTC with the time setting stored in each file
                     and UK clock time, so every clock change is handled, future ones too. The clock check now uses
                     three independent signs (file save times, DHO38's daily break, GOES flares) and says NOT CHECKED
                     where it finds no clear match. The Lichfield UKRAA receiver had been an hour fast from 29 March
                     to 25 October 2026, and the SuperSID corrections of V1.0 and V1.1 were wrong in places.
                     Also mended: F1 and the Manuals button did not open the manuals in V1.0 and V1.1.
  V1.3  24 Dec 2026  Bad data and false SIDs. A dead receiver, a recorder at full scale and a silent transmitter are found
                     and left out, by the same rules for every receiver and year. A SID must stand out from the same
                     minutes of the neighbouring days (dawn and dusk dips do not) and be much larger than any sudden step
                     around it. New thresholds, tested on recordings that were not used to choose them. The Lichfield
                     table of SIDs per quarter was rebuilt; old and new figures are side by side in Analysis_Report.
                     The built-in network is still that of V1.0: one retrained on the corrected data scored the same
                     on held-out months, not better.
  V1.4  25 Dec 2026  Silent transmitters, and corrections. In the Lichfield SuperSID record the hours in which a French or
                     British transmitter was silent for days or months, or another source covered the American signal, are
                     left out (a list in the program, used for that station only). The rule for short pauses compares a
                     signal with the 31 days around it, so its result hardly depends on how much is loaded. Thresholds,
                     tables and report made again. Five statements in the manuals and the report of V1.3 were wrong or too
                     exact; they are corrected (manual, chapter 5.7).
'''

# ====================================================================== the calculations: vs_core
MODULES = [  # (module, heading)
    ('common', 'constants, transmitters, geometry'),
    ('fastcore', 'the C++ core (vlfsid_core) and numpy fall-backs'),
    ('clock', 'receiver clocks'),
    ('flare_lags', 'lining flares up with the signal'),
    ('ingest', 'file formats: Radio SkyPipe and SuperSID'),
    ('loop_digitise', 'file formats: Spectrum Lab chart screenshots'),
    ('goes', 'GOES X-ray data'),
    ('quality', 'day quality screen'),
    ('spells', 'known spells of the Lichfield SuperSID record'),
    ('screen', 'minutes that cannot show a flare'),
    ('series', 'channels and quiet-day curves'),
    ('response', 'the flare response model'),
    ('vlfsid_model', 'the SID network and .vlfsid model files'),
    ('nn_data', 'training windows'),
    ('app_layer', 'the program layer: projects, reports'),
]
SKIP = {'common': {'ROOT', 'DATA', 'OUT', 'RAW', 'UKRAA_DIR', 'SSID_DIR', 'LOOP_DIR'},
        'flare_lags': {'lag_path'}, 'ingest': {'ingest_ukraa', 'ingest_ssid'}, 'goes': {'G', 'build_xrs', 'build_flares', 'load_xrs', 'load_flares'},
        'series': {'list_channels', 'load', 'grid', '_QUAL', 'CLOCK_FIX', 'screen_path'}, 'response': {'run'},
        'loop_digitise': {'run'}, 'nn_data': {'build'}}
LOCAL = r'(common|fastcore|clock|flare_lags|ingest|goes|quality|spells|screen|series|response|loop_digitise|vlfsid_model|nn_data|app_layer)'

CORE_HEAD = '''# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""VLF SID Neural Studio - the calculations (block vs_core).

Sudden ionospheric disturbances from VLF receivers: Radio SkyPipe (.spd), SuperSID (.csv) and Spectrum Lab (.txt
logs and chart screenshots) files, NOAA GOES X-ray flux and flare lists, quiet-day curves, the flare-by-flare
response model of the D region (first-order sluggish response, with delay), the SID network (numpy / C++ inference,
.vlfsid model files) and the program layer. The C++ core (vlfsid_core) is embedded and written to the program's
folder on first use; every routine has a numpy fall-back. Needs numpy and scipy (h5py for GOES files, Pillow for
screenshots, matplotlib for reports)."""
import os
import sys
import io
import re
import csv
import glob
import json
import struct
import ctypes
import zipfile
import datetime as dt
import datetime as _dt
import numpy as np
'''

DLL_PART = '''
# ------------------------------------------------------------------------------------------ the embedded C++ core
VS_CORE_VERSION = "@VER@"
_DLL_B64 = (
@DLL@
)
_CPP_B64 = (
@CPP@
)

def cpp_source():
    """the C++ source of vlfsid_core (for building it on Linux / macOS: see the manual)"""
    return zlib.decompress(base64.b64decode("".join(_CPP_B64.split()))).decode("utf-8")

def _dll_dirs():
    """folders where lib() looks for vlfsid_core: the program folder (the embedded Windows DLL is written there
    on first use), then next to this module"""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    d = os.path.join(base, "VLF_SID_Neural_Studio", "bin", "@VERTAG@")
    try:
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "vlfsid_core.dll")
        if sys.platform.startswith("win") and _DLL_B64.strip() and not os.path.exists(p):
            with open(p + ".part", "wb") as fh:
                fh.write(zlib.decompress(base64.b64decode("".join(_DLL_B64.split()))))
            os.replace(p + ".part", p)
    except OSError:
        pass
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    return [d, here, os.path.join(here, "cpp")]
'''


def defs(src, skip):
    tree = ast.parse(src)
    out = []
    for n in tree.body:
        name = None
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            name = n.name
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Tuple):
            name = tuple(e.id for e in n.targets[0].elts)
            if set(name) & skip:
                continue
        else:
            continue
        if name in skip:
            continue
        seg = ast.get_source_segment(src, n)
        # comments directly above
        out.append(seg)
    return out


def clean(code):
    code = re.sub(r'^[ \t]*from %s import [^\n]*\n' % LOCAL, '', code, flags=re.M)
    code = re.sub(r'^[ \t]*import vlfsid_model as VM\n', '', code, flags=re.M)
    code = code.replace('VM.', '')
    return code


def b64_lines(data, indent='    '):
    return '\n'.join('%s"%s"' % (indent, l) for l in textwrap.wrap(base64.b64encode(data).decode(), 100))


def build_core():
    parts = [CORE_HEAD, 'import base64\nimport zlib\n']
    where = {}
    for mod, head in MODULES:
        src = open(os.path.join(HERE, mod + '.py'), encoding='utf-8').read()
        parts.append('\n\n# ' + '-' * 90 + ' ' + head + '\n')
        for code in defs(src, SKIP.get(mod, set())):
            code = clean(code)
            m = re.match(r'(?:def|class) (\w+)|(\w+) *=', code)                # two modules must not use one name for different things
            nm = m and (m.group(1) or m.group(2))
            assert not nm or where.setdefault(nm, (mod, code))[1] == code, '%s is defined in %s and in %s' % (nm, where[nm][0], mod)
            parts.append(code + '\n\n')
        if mod == 'common':
            parts.append('# data folders of the program (not the analysis project): see app_dir()\n'
                         'DATA = OUT = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share"),'
                         ' "VLF_SID_Neural_Studio")\n\n')
    dll = open(os.path.join(HERE, 'cpp', 'vlfsid_core.dll'), 'rb').read()
    cpp = open(os.path.join(HERE, 'cpp', 'vlfsid_core.cpp'), 'rb').read()
    parts.append(DLL_PART.replace('@VER@', '%s_%s (%s %s_%s)' % (VER, DATE, NAME, VER, DATE))
                 .replace('@VERTAG@', '%s_%s' % (VER, DATE))
                 .replace('@DLL@', b64_lines(zlib.compress(dll, 9))).replace('@CPP@', b64_lines(zlib.compress(cpp, 9))))
    src = ''.join(parts)
    # the DLL search of fastcore.lib(): use the program folder
    old = '    here = os.path.dirname(os.path.abspath(__file__))\n'
    assert old in src
    src = src.replace(old, '', 1).replace('    for d in (here, os.path.join(here, "cpp")):\n',
                                          '    for d in _dll_dirs():\n', 1)
    assert '_dll_dirs()' in src
    tree = ast.parse(src)
    # every name used must be defined (cheap check: compile and run in a fresh namespace)
    ns = {'__name__': 'vs_core_check'}
    exec(compile(src, 'vs_core', 'exec'), ns)
    for need in ('Project', 'ModelPackage', 'fit_flare', 'qdc_raw', 'fit_response', 'read_spd', 'read_ssid', 'digitise',
                 'build_windows', 'html_report', 'quiet_curve_for_day', 'make_training_windows', 'ABOUT_HTML', 'lib',
                 'skypipe_to_utc', 'uk_offset', 'dho_break', 'clock_verdict', 'flare_lags', 'clear_peak', 'screen', 'find_steps',
                 'fit_channels', 'usable', 'passes', 'MIN_GOOD', 'known_spells', 'known_minutes', 'local_range', 'SILENT', 'SECOND'):
        assert need in ns, need
    return src


# ====================================================================== the embedded scripts: vs_scripts
SCRIPTS = ['train_vlfsid.py', 'vlfsid_model.py', 'fastcore.py', 'cpp/vlfsid_core.cpp']
SCRIPTS_CODE = '''# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""VLF SID Neural Studio - the training script of the SID network, embedded (block vs_scripts).

train_vlfsid.py (PyTorch) with vlfsid_model.py (the network and .vlfsid files), fastcore.py and the C++ source of
vlfsid_core. Training runs as a separate Python process, so they are written into a folder first: extract(folder)."""
import base64
import os
import zlib

SCRIPTS_VERSION = '@VER@'
FILES = {}
@FILES@

def text(rel):
    """The text of one embedded script."""
    return zlib.decompress(base64.b64decode(''.join(FILES[rel].split()))).decode('utf-8')


def extract(folder, overwrite=False):
    """Write the scripts into folder (only missing ones unless overwrite). Returns the files written."""
    written = []
    for rel in sorted(FILES):
        p = os.path.join(folder, *rel.split('/'))
        new = text(rel)
        if os.path.exists(p) and not overwrite:
            continue
        os.makedirs(os.path.dirname(p) or '.', exist_ok=True)
        with open(p, 'w', encoding='utf-8', newline='\\n') as fh:
            fh.write(new)
        written.append(rel)
    return written
'''


def build_scripts():
    files = []
    for rel in SCRIPTS:
        src = open(os.path.join(HERE, *rel.split('/')), encoding='utf-8').read().replace('\r\n', '\n')
        blob = base64.b64encode(zlib.compress(src.encode('utf-8'), 9)).decode()
        files.append("FILES[%r] = (\n%s\n)" % (rel, '\n'.join('    "%s"' % l for l in textwrap.wrap(blob, 100))))
    return SCRIPTS_CODE.replace('@VER@', '%s (%s)' % (VER, DATE)).replace('@FILES@', '\n'.join(files))


def build_default_model(path):
    data = open(path, 'rb').read()
    man = json.loads(zipfile.ZipFile(path).read('manifest.json'))
    return ('# SPDX-License-Identifier: AGPL-3.0-only\n# VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. '
            'GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.\n"""VLF SID Neural Studio - the built-in SID network '
            '(block vs_default_model), as a .vlfsid model (weights, training history, replay memory).\n'
            'Trained on Lichfield Radio Observatory UKRAA, SuperSID and 134 cm loop data labelled with GOES flares."""\n'
            'import base64\n\nNAME = %r\nLABEL = "Lichfield Radio Observatory (UKRAA + SuperSID + loop)"\n'
            'MANIFEST = %r\nDATA = (\n' % (os.path.basename(path), {k: man[k] for k in man if k != 'arch'})
            + b64_lines(data) + '\n)\n\n\ndef data():\n    """The built-in .vlfsid file as bytes."""\n'
            '    return base64.b64decode("".join(DATA.split()))\n'), len(data)


def docx_module(doc, name, path):
    return ('# SPDX-License-Identifier: AGPL-3.0-only\n"""%s"""\nMANUAL_NAME = %r\nMANUAL_DOCX = (\n%s\n)\n'
            % (doc, name, b64_lines(open(path, 'rb').read())))


def manuals_module(doc, items):
    out = ['# SPDX-License-Identifier: AGPL-3.0-only\n"""%s"""\nMANUALS = []\n' % doc]
    for name, path in items:
        out.append("\nMANUALS.append(dict(name=%r, data=(\n%s\n)))\n" % (name, b64_lines(open(path, 'rb').read())))
    return ''.join(out)


# ====================================================================== modules from 1420MHz Galaxy Studio
_GS = {}


def yload(path):
    """a .grc file (YAML), read with the C library where there is one: 10 times faster"""
    with open(path, encoding='utf-8') as fh:
        return yaml.load(fh, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))


def gs_blocks():
    if _GS:
        return _GS['d'], _GS['b']
    d = yload(GS_GRC)
    _GS.update(d=d, b={b['name']: b for b in d['blocks']})
    return _GS['d'], _GS['b']


RENAMES = (('1420MHz Galaxy Studio', NAME), ('1420MHz_Galaxy_Studio', FN), ('1420MHz-Galaxy-Studio', 'VLF-SID-Neural-Studio'),
           ('Galaxy_Studio', FN), ('Galaxy Studio', NAME), ('_gs_app', '_vs_app'), ('EZG_FEEDBACK', 'VS_FEEDBACK'),
           ('V1.6 BETA (091226)', '%s BETA (%s)' % (VER, DATE)), ('block gs_feedback', 'block vs_feedback'))


def renamed(src):
    for a, b in RENAMES:
        src = src.replace(a, b)
    src = src.replace('VLF_SID_Neural_Studio.*Manual', 'VLF_SID_Neural_Studio.*Manual')
    return src


def viewer_text(src):
    src = renamed(src).replace("from 1420MHz Drift Scan Studio V6.7", "from 1420MHz Drift Scan Studio V6.7 / 1420MHz Galaxy Studio V1.6")
    assert "re.search(r'%s', n, re.I)" % FN in src, 'viewer filter'
    return src


def feedback_text(src):
    src = renamed(src)
    src = src.replace('(block vs_feedback; from %s V6.7)' % NAME,
                      '(block vs_feedback; from 1420MHz Galaxy Studio V1.6 / 1420MHz Drift Scan Studio V6.7)')
    assert '_vs_app' in src
    return src


# ====================================================================== the flowgraph
def block(name, bid, params, xy, comment=''):
    p = dict(params)
    p.setdefault('comment', comment)
    return dict(name=name, id=bid, parameters=p, states=dict(bus_sink=False, bus_source=False, bus_structure=None,
                                                             coordinate=list(xy), rotation=0, state='enabled'))


def epy_module(name, code, xy, comment=''):
    return block(name, 'epy_module', dict(alias='', source_code=code), xy, comment)


def variable(name, value, xy, comment=''):
    return block(name, 'variable', dict(value=value), xy, comment)


def note(name, text, xy):
    return block(name, 'note', dict(alias='', note=text), xy)


def idle_chain(x, y):
    src = block('vs_idle_src', 'blocks_vector_source_x', dict(affinity='', alias='', maxoutbuf='0', minoutbuf='0',
                                                              repeat='False', tags='[]', type='float', vector='(0.0,)',
                                                              vlen='1'), (x, y),
                'A tiny stream (one zero) so the scheduler has something to run; the program itself works on files.')
    snk = block('vs_idle_sink', 'blocks_null_sink', dict(affinity='', alias='', bus_structure_sink='[[0,],]',
                                                         num_inputs='1', type='float', vlen='1'), (x + 240, y))
    return [src, snk], [['vs_idle_src', '0', 'vs_idle_sink', '0']]


FINISH = '''# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio: the window (tabs from @GUI@), the header, the manuals, the feedback form
print('VLF SID Neural Studio: all blocks created - building the window', flush=True)
from PyQt5 import QtWidgets as _QW, QtCore as _QC
self.setWindowTitle('VLF SID Neural Studio %s@TITLE@ (@DATE@)' % self.vs_version)
try:
    vs_manual_viewer.add_sources([@MANSRC@])
    _viewer = vs_manual_viewer
except Exception as _ex:
    print('VLF SID Neural Studio: Manuals window not available: %s' % _ex, flush=True)
    _viewer = None
self._vs_header = _QW.QLabel('<span style="font-size:15pt; color:#fff"><b>VLF SID</b> Neural Studio</span> '
                             '<span style="color:#ffd27f">%s</span> &nbsp; <span style="color:#cfe2ff">sudden ionospheric '
                             'disturbances, GOES flares and a neural network &nbsp;|&nbsp; Lichfield Radio Observatory, '
                             'Andrew Thornett</span>' % self.vs_version)
self._vs_header.setStyleSheet('QLabel { background: #1b1f3b; padding: 6px 10px; border-radius: 3px; }')
try:
    vs_feedback.install(self, self.vs_version, '@EDITION@')
    _fb = vs_feedback
except Exception as _ex:
    print('VLF SID Neural Studio: feedback form not available: %s' % _ex, flush=True)
    _fb = None
_hdr = _QW.QFrame()
_hdr.setStyleSheet('QFrame { background: #1b1f3b; border-radius: 3px; }')
_hl = _QW.QHBoxLayout(_hdr)
_hl.setContentsMargins(0, 0, 8, 0)
_hl.addWidget(self._vs_header, 1)
if _fb is not None:
    _hl.addWidget(_fb.feedback_button(self, 'Feedback...', header=True))
self.top_layout.insertWidget(0, _hdr)
self._vs_app = @GUI@.install(self, vs_core, viewer=_viewer, feedback=_fb, scripts=vs_scripts, default_model=vs_default_model)
_QC.QTimer.singleShot(0, lambda: print('VLF SID Neural Studio: flowgraph started and running', flush=True))
'''


def options(gs, small):
    o = json.loads(json.dumps(gs['options']))
    p = o['parameters']
    p.update(id='VLF_SID_Neural_Studio_' + VER.replace('.', '_') + ('_small_blocks' if small else ''),
             title='VLF SID Neural Studio %s BETA%s (%s)' % (VER, ' small blocks' if small else '', DATE),
             author='Andrew Thornett, Lichfield Radio Observatory (with the assistance of Claude AI, Anthropic).',
             copyright='Copyright (C) 2026 Andrew Thornett, GNU AGPL-3.0 (AGPL-3.0-only). See LICENSE.txt.',
             description='Sudden ionospheric disturbances from VLF receivers, GOES X-ray flares and a neural network.',
             window_size='(1560,980)')
    return o


def common_vars(readme):
    return [note('vs_readme', readme, (8, 8)),
            variable('vs_version', "'%s BETA'" % VER, (8, 140), 'Version shown in the title bar.')]


def build_main(core_src, gui_src, scripts_src, model_src, viewer_src, feedback_src, with_manuals):
    gs, _ = gs_blocks()
    blocks = common_vars(README)
    blocks += [epy_module('vs_core', core_src, (8, 240), 'The calculations: file formats, GOES, quiet-day curves, the '
                          'flare response model, the SID network, the C++ core.'),
               epy_module('vs_gui', gui_src, (168, 240), 'The window.'),
               epy_module('vs_scripts', scripts_src, (328, 240), 'The training script of the SID network.'),
               epy_module('vs_default_model', model_src, (488, 240), 'The built-in SID network (Lichfield Radio Observatory).'),
               epy_module('vs_manual_viewer', viewer_src, (648, 240), 'Manuals window (F1).'),
               epy_module('vs_feedback', feedback_src, (808, 240), 'Send feedback form.')]
    mansrc = ''
    if with_manuals:
        blocks += [epy_module('vs_manual', docx_module('Embedded copy of the user manual (%s, %s).' % (VER, DATE), M['grc'],
                                                       os.path.join(MAN, M['grc'])), (968, 240)),
                   epy_module('vs_manuals_docx', manuals_module('%s (%s): the Standalone manual, embedded.' % (VER, DATE),
                                                                [(M['sa'], os.path.join(MAN, M['sa']))]), (1128, 240))]
        mansrc = 'vs_manual, vs_manuals_docx'
    ch, conns = idle_chain(8, 400)
    blocks += ch
    fin = (FINISH.replace('@DATE@', DATE).replace('@GUI@', 'vs_gui').replace('@TITLE@', '').replace('@MANSRC@', mansrc)
           .replace('@EDITION@', 'GNU Radio Companion'))
    blocks.append(block('vs_finish', 'snippet', dict(alias='', code=fin, priority='0', section='main_after_init'),
                        (8, 520), 'Builds the window: header, tabs, manuals, feedback.'))
    return dict(options=options(gs, False), blocks=blocks, connections=conns, metadata=gs['metadata'])


# ---------------------------------------------------------------------- small-blocks edition
SIB = '''

_THIS = '@THIS@'      # this module's block ID
def _sib(name):
    """Another embedded module of this flowgraph, by its block ID. GNU Radio Companion and the Standalone version
    save each embedded module as <flowgraph id>_<block id>.py, so the block IDs of these modules must not change."""
    import sys
    import os
    import importlib
    import importlib.util
    me = __name__
    pre = me[:-len(_THIS)] if me.endswith('_' + _THIS) else os.environ.get('EZG_MODULE_PREFIX', '')
    for full in ([pre + name] if pre else []) + [name]:
        if full in sys.modules:
            return sys.modules[full]
    if pre:
        try:
            return importlib.import_module(pre + name)
        except ImportError:
            pass
        fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), pre + name + '.py')
        if os.path.exists(fn):
            spec = importlib.util.spec_from_file_location(pre + name, fn)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[pre + name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ImportError('embedded module "%s" not found - copy that block into this flowgraph too' % name)


_KEEP = ('_THIS', '_sib', '_KEEP', '_Here', '_here')
for _n in @DEPS@:                      # every name of the blocks this one builds on
    globals().update(dict((k, v) for k, v in vars(_sib(_n)).items() if not k.startswith('__') and k not in _KEEP))
'''
FOOTER = '''

# GNU Radio Companion's editor runs embedded modules under their block IDs without saving them as files; so that the
# other small blocks can find this one there, it is listed under its block ID.
if not __name__.endswith('_' + _THIS):
    import sys as _sys

    class _Here(object):
        pass
    _here = _Here()
    _here.__dict__ = globals()
    _sys.modules[_THIS] = _here
'''
CORE_PARTS = [
    ('vs_geometry', ['', 'constants, transmitters, geometry'], 'constants, transmitters, paths, solar zenith angle'),
    ('vs_cpp', ['the C++ core (vlfsid_core) and numpy fall-backs', 'the embedded C++ core'],
     'the C++ core (embedded DLL and source) and its numpy fall-backs'),
    ('vs_clock', ['receiver clocks', 'lining flares up with the signal'],
     'receiver clocks: UTC from Radio SkyPipe and UK clock time, and the checks with file times, DHO38 and flares'),
    ('vs_formats', ['file formats: Radio SkyPipe and SuperSID', 'file formats: Spectrum Lab chart screenshots'],
     'Radio SkyPipe, SuperSID and Spectrum Lab (chart screenshots) files'),
    ('vs_goes', ['GOES X-ray data'], 'GOES X-ray data: download and flare classes'),
    ('vs_quiet', ['day quality screen', 'channels and quiet-day curves'], 'day quality screen, quiet-day curves'),
    ('vs_screen', ['known spells of the Lichfield SuperSID record', 'minutes that cannot show a flare'], 'bad data: receiver dead, recorder at full scale, transmitter off; '
     'the known spells of the Lichfield SuperSID; sudden steps'),
    ('vs_response', ['the flare response model'], 'the flare-by-flare response model of the D region'),
    ('vs_network', ['the SID network and .vlfsid model files', 'training windows'], 'the SID network, model files, '
     'training windows'),
    ('vs_program', ['the program layer: projects, reports'], 'the program layer: projects, GOES store, scanning, reports'),
]
GUI_PARTS = [
    ('vs_gui_common', ['', 'helpers'], 'imports and helpers (worker thread, tables)'),
    ('vs_app', ['the program object'], 'the program object: all the tabs'),
    ('vs_window', ['install'], 'install(): the whole window'),
]


def sections(src):
    out, cur, buf = {}, '', []
    for ln in src.splitlines(True):
        m = re.match(r'^# -{20,} (.+)$', ln)
        if m:
            out[cur] = ''.join(buf)
            cur, buf = m.group(1).strip(), [ln]
        else:
            buf.append(ln)
    out[cur] = ''.join(buf)
    return out


def split_module(src, parts, title):
    secs = sections(src)
    used = set()
    pre = secs['']
    imports = ''.join(l for l in pre.splitlines(True) if re.match(r'^(import |from )', l))
    out = []
    for k, (name, heads, what) in enumerate(parts):
        body = ''.join(secs[h] for h in heads if h != '')
        used.update(heads)
        if '' in heads:
            body = re.sub(r'^"""[\s\S]*?"""\n', '', pre.split('\n', 2)[2], count=1) + body
            body = ''.join(l for l in body.splitlines(True) if not re.match(r'^(import |from )', l))
        deps = [p[0] for p in parts[:k]]
        head = ('# SPDX-License-Identifier: AGPL-3.0-only\n# VLF SID Neural Studio - Copyright (C) 2026 Andrew '
                'Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.\n"""%s - %s.\nPart of the module %s of the '
                'GNU Radio version, as a small block. Builds on: %s."""\n' % (title, what, title.split()[-1],
                                                                            ', '.join(deps) or 'nothing'))
        code = head + imports + SIB.replace('@THIS@', name).replace('@DEPS@', repr(tuple(deps))) + '\n\n' + body + FOOTER
        ast.parse(code)
        out.append((name, code, what))
    missing = set(secs) - used
    assert not missing, missing
    return out


def build_small(core_src, gui_src, scripts_src, model_src, viewer_src, feedback_src, with_manuals):
    gs, _ = gs_blocks()
    blocks = common_vars(README.replace('THE FLOWGRAPH:', 'SMALL BLOCKS VERSION - the same program as the GNU Radio '
                                        'version, its code split into small blocks (see the Block Guide).\nTHE FLOWGRAPH:'))
    x = 8
    for name, code, what in split_module(core_src, CORE_PARTS, 'VLF SID Neural Studio - vs_core'):
        blocks.append(epy_module(name, code, (x, 240), what))
        x += 160
    merge = ('# SPDX-License-Identifier: AGPL-3.0-only\n"""VLF SID Neural Studio - all the calculations in one '
             'namespace (as the module vs_core of the GNU Radio version), for the window."""\n'
             + SIB.replace('@THIS@', 'vs_core').replace('@DEPS@', repr(tuple(p[0] for p in CORE_PARTS))) + FOOTER)
    blocks.append(epy_module('vs_core', merge, (x, 240), 'All the calculations in one namespace, for the window.'))
    x = 8
    for name, code, what in split_module(gui_src, GUI_PARTS, 'VLF SID Neural Studio - vs_gui'):
        blocks.append(epy_module(name, code, (x, 400), what))
        x += 160
    blocks += [epy_module('vs_scripts', scripts_src, (8, 560), 'The training script of the SID network.'),
               epy_module('vs_default_model', model_src, (168, 560), 'The built-in SID network.'),
               epy_module('vs_manual_viewer', viewer_src, (328, 560), 'Manuals window (F1).'),
               epy_module('vs_feedback', feedback_src, (488, 560), 'Send feedback form.')]
    mansrc = ''
    if with_manuals:
        blocks += [epy_module('vs_manual', docx_module('Embedded copy of the user manual (%s small blocks, %s).' % (VER, DATE),
                                                       M['small'], os.path.join(MAN, M['small'])), (648, 560)),
                   epy_module('vs_manuals_docx', manuals_module(
                       '%s small blocks (%s): the Block Guide and the Standalone manual, embedded.' % (VER, DATE),
                       [(M['bg'], os.path.join(MAN, M['bg'])), (M['sa'], os.path.join(MAN, M['sa']))]), (808, 560))]
        mansrc = 'vs_manual, vs_manuals_docx'
    ch, conns = idle_chain(8, 720)
    blocks += ch
    fin = (FINISH.replace('@DATE@', DATE).replace('@GUI@', 'vs_window').replace('@TITLE@', ' small blocks')
           .replace('@MANSRC@', mansrc).replace('@EDITION@', 'GNU Radio Companion (small blocks)'))
    blocks.append(block('vs_finish', 'snippet', dict(alias='', code=fin, priority='0', section='main_after_init'),
                        (8, 840), 'Builds the window: header, tabs, manuals, feedback.'))
    return dict(options=options(gs, True), blocks=blocks, connections=conns, metadata=gs['metadata'])


# ---------------------------------------------------------------------- writing the .grc (YAML)
class _Dumper(yaml.SafeDumper):
    pass


def _str(dumper, s):
    if '\n' in s:
        return dumper.represent_scalar('tag:yaml.org,2002:str', s, style='|')
    return dumper.represent_scalar('tag:yaml.org,2002:str', s)


_Dumper.add_representer(str, _str)


def dump(d, path):
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        yaml.dump(d, fh, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=4096, default_flow_style=False)
    back = yload(path)
    assert len(back['blocks']) == len(d['blocks'])
    for a, b in zip(back['blocks'], d['blocks']):
        for k in ('source_code', 'code', 'note'):
            if k in b['parameters']:
                assert a['parameters'][k] == b['parameters'][k], (b['name'], k)


def main_build(with_manuals=True, model=MODEL_SRC):
    for d in (OUT, GEN):
        os.makedirs(d, exist_ok=True)
    core_src = build_core()
    gui_src = open(os.path.join(HERE, 'vs_gui.py'), encoding='utf-8').read()
    scripts_src = build_scripts()
    model_src, nmodel = build_default_model(model)
    _, B = gs_blocks()
    viewer_src = viewer_text(B['gs_manual_viewer']['parameters']['source_code'])
    feedback_src = feedback_text(B['gs_feedback']['parameters']['source_code'])
    for n, s in (('vs_core.py', core_src), ('vs_gui.py', gui_src), ('vs_scripts.py', scripts_src),
                 ('vs_default_model.py', model_src), ('vs_manual_viewer.py', viewer_src), ('vs_feedback.py', feedback_src)):
        open(os.path.join(GEN, n), 'w', encoding='utf-8', newline='\n').write(s)
    print('vs_core %d kB, vs_gui %d kB, vs_scripts %d kB, default model %d kB (file %d kB)' % (
        len(core_src) / 1e3, len(gui_src) / 1e3, len(scripts_src) / 1e3, len(model_src) / 1e3, nmodel / 1e3))
    out = []
    args = (core_src, gui_src, scripts_src, model_src, viewer_src, feedback_src, with_manuals)
    for fn, d in ((FN + '_%s.grc' % VER, build_main(*args)), (FN + '_%s_small_blocks.grc' % VER, build_small(*args))):
        dump(d, os.path.join(OUT, fn))
        out.append(os.path.join(OUT, fn))
        print(fn, os.path.getsize(os.path.join(OUT, fn)) // 1000, 'kB', len(d['blocks']), 'blocks')
    return out


if __name__ == '__main__':
    mp = sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else MODEL_SRC
    main_build('--no-manuals' not in sys.argv, mp)
