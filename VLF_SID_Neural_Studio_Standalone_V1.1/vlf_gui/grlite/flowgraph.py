# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Load a GNU Radio Companion .grc file and run it without GNU Radio.

Follows what GRC's generated Python does for a qt_gui flowgraph:
  * evaluates variables in dependency order and creates their Qt widgets,
  * builds every block (standard, DSPIRA, Qt sinks, osmocom source, embedded
    Python blocks/modules) and wires stream and message connections,
  * places widgets according to their GUI hints (tab@index: row,col,rs,cs),
  * provides self.set_<var>() callbacks that update dependent variables and
    block parameters, and runs the Python snippets with self = the window.
"""
import os
import re
import io
import sys
import math
import time
import keyword
import inspect
import tokenize
import builtins
import importlib.util
import threading
import traceback

import yaml
import numpy as np
from PyQt5 import Qt, QtCore, QtGui, QtWidgets

from . import engine as eng
from . import blocks_std, radio_astro, sdr, qtsinks, widgets
from .filters import window, firdes
_COMPAT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'compat')
if _COMPAT not in sys.path:
    sys.path.insert(0, _COMPAT)
from gnuradio import gr  # the stand-in, same module object the embedded blocks import

SKIP_IDS = {'note', 'import', 'epy_module', 'snippet', 'options', 'qtgui_tab_widget',
            'virtual_sink', 'virtual_source', 'pad_source', 'pad_sink', 'parameter'}
VAR_IDS = {'variable', 'variable_qtgui_range', 'variable_qtgui_chooser', 'variable_qtgui_entry',
           'variable_qtgui_check_box', 'variable_qtgui_push_button', 'variable_qtgui_label',
           'variable_qtgui_toggle_button_msg', 'variable_config'}
STD_KEYS = {'alias', 'comment', 'affinity', 'maxoutbuf', 'minoutbuf', 'gui_hint', 'showports',
            'bus_structure_sink', 'bus_structure_source', '_io_cache', '_source_code'}
RAW_KEYS = {'type', 'widget', 'rangeType', 'orient', 'entry_signal', 'sync', 'section', 'intype',
            'graph_type'}
STRING_KEYS = re.compile(r'^(label\d*|name|title|ylabel|yunit|units|unit\d+|x_axis_label|y_axis_label|'
                         r'x_units|y_units|device_name|file|address|tr_tag|location|prefix|graphinfo)$')


class _Consts(object):
    def __init__(self, **kw):
        self.__dict__.update(kw)


qtgui_consts = _Consts(TRIG_MODE_FREE=0, TRIG_MODE_AUTO=1, TRIG_MODE_NORM=2, TRIG_MODE_TAG=3,
                       TRIG_SLOPE_POS=0, TRIG_SLOPE_NEG=1, NUM_GRAPH_HORIZ=0, NUM_GRAPH_VERT=1,
                       NUM_GRAPH_NONE=2, INTENSITY_COLOR_MAP_TYPE_WHITE_HOT=1)
analog_consts = _Consts(GR_CONST_WAVE=100, GR_SIN_WAVE=101, GR_COS_WAVE=102, GR_SQR_WAVE=103,
                        GR_TRI_WAVE=104, GR_SAW_WAVE=105)


def expr_names(expr):
    out = set()
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(str(expr)).readline))
    except Exception:
        return out
    prev = None
    for t in toks:
        if t.type == tokenize.NAME and not keyword.iskeyword(t.string) and not (prev and prev.string == '.'):
            out.add(t.string)
        if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT):
            prev = t
    return out


class Invoker(QtCore.QObject):
    sig = QtCore.pyqtSignal(object)

    def __init__(self):
        QtCore.QObject.__init__(self)
        self.sig.connect(self._run, QtCore.Qt.QueuedConnection)

    def _run(self, fn):
        try:
            fn()
        except Exception:
            traceback.print_exc()

    def call(self, fn):
        app = QtWidgets.QApplication.instance()
        if app is None or QtCore.QThread.currentThread() == app.thread():
            fn()
        else:
            self.sig.emit(fn)


class EpyAdapter(eng.Block):
    """Runs an embedded Python block (gr.sync_block / decim_block / basic_block)."""

    def __init__(self, e, name, inst):
        eng.Block.__init__(self, e, name, {})
        self.inst = inst
        self.in_ports = list(inst._grl_in)
        self.out_ports = list(inst._grl_out)
        self.kind = 'decim' if isinstance(inst, gr.decim_block) else (
            'sync' if isinstance(inst, gr.sync_block) else 'general')
        if self.kind == 'decim':
            self.need = inst._grl_decim
        inst._grl_pub = lambda port, msg: e.publish(self, port, msg)
        for port, fn in inst._grl_handlers.items():
            self.msg_handlers[port] = fn

    def start(self):
        try:
            self.inst.start()
        except Exception as ex:
            self.engine.log('RadioScope %s start: %s' % (self.name, ex))
        # Easy Radio Astronomy GUI V1.5: an embedded block with outputs and no inputs - a source written in
        # Python, such as the receiver inputs ez_rx and ifa_rx - is run in its own thread, as GNU Radio's
        # scheduler runs it, and its output handed to the engine
        if not self.in_ports and self.out_ports and self.kind == 'sync':
            self._src_run = True
            threading.Thread(target=self._source_loop, name='epy-source-' + self.name, daemon=True).start()

    def _source_loop(self):
        outs = self._outs(32768)
        while getattr(self, '_src_run', False):
            try:
                n = self.inst.work([], outs)
            except Exception as ex:
                self.engine.log('%s: %s' % (self.name, ex))
                time.sleep(0.5)
                continue
            if n is not None and n == gr.WORK_DONE:
                break
            if n and n > 0:
                for i, o in enumerate(outs):
                    self.inst._grl_written[i] += int(n)
                    self.push(i, o[:n].copy())

    def stop(self):
        self._src_run = False
        try:
            self.inst.stop()
        except Exception:
            pass

    def _outs(self, n):
        return [np.zeros((n, vl) if vl > 1 else n, dtype=dt) for (dt, vl) in self.out_ports]

    def work(self, ins):
        inst = self.inst
        nin = len(ins)
        if self.kind in ('sync', 'decim'):
            if nin == 0:
                return [], []
            n = eng.sync_n(ins)
            if self.kind == 'decim':
                d = inst._grl_decim
                nout = n // d
                if not nout:
                    return [0] * nin, []
                n = nout * d
            else:
                nout = n
            if not n:
                return [0] * nin, []
            outs = self._outs(nout)
            r = inst.work([a[:n] for a in ins], outs)
            if r is None or r < 0:
                r = nout if r != gr.WORK_DONE else 0
            r = min(int(r), nout)
            for i in range(len(outs)):
                inst._grl_written[i] += r
            used = r * (inst._grl_decim if self.kind == 'decim' else 1)
            if not self.out_ports:
                used = n if r == 0 and nout else used
            for i in range(nin):
                inst._grl_read[i] += used
            return [used] * nin, [o[:r] for o in outs]
        # general_work
        inst._grl_consumed = [0] * nin
        inst._grl_produced = [0] * len(self.out_ports)
        cap = 256
        outs = self._outs(cap)
        r = inst.general_work([a if a is not None else np.zeros(0, dt) for a, (dt, _) in zip(ins, self.in_ports)], outs)
        produced = []
        for i in range(len(outs)):
            k = inst._grl_produced[i] + (r if (r is not None and r > 0) else 0)
            k = min(k, cap)
            produced.append(outs[i][:k])
            inst._grl_written[i] += k
        consumed = list(inst._grl_consumed)
        for i in range(nin):
            inst._grl_read[i] += consumed[i]
        return consumed, produced


class FunctionProbe(object):
    def __init__(self, fg, name, p):
        self.fg, self.name, self.p = fg, name, p
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._poll)
        rate = float(p.get('poll_rate', 10) or 10)
        self.timer.start(max(20, int(1000.0 / rate)))

    def _poll(self):
        blk = getattr(self.fg, str(self.p.get('block_id', '')), None)
        fn = getattr(blk, str(self.p.get('function_name', '')), None)
        if fn is None:
            return
        try:
            args = self.p.get('function_args', '')
            v = fn(*args) if isinstance(args, (list, tuple)) else fn()
        except Exception:
            return
        self.fg.set_var(self.name, v)


class Flowgraph(QtWidgets.QWidget):
    def __init__(self, grc_path, log=print, module_dir=None):
        QtWidgets.QWidget.__init__(self)
        self.grc_path = os.path.abspath(grc_path)
        self.log = log
        with open(self.grc_path, encoding='utf-8') as fh:
            self.doc = yaml.safe_load(fh)
        opt = self.doc['options']['parameters']
        self.fg_id = opt.get('id', 'top_block')
        self.setWindowTitle(str(opt.get('title') or self.fg_id))
        self.invoker = Invoker()
        self.engine = eng.Engine(log=log)
        self.engine.ui_error = self.ui_error
        self.vars = {}
        self.var_blocks = {}
        self.show_fns = {}
        self.widgets = {}
        self.dep_vars = {}       # var -> [dependent variable names]
        self.dep_params = {}     # var -> [(block name, param key)]
        self.blk_params = {}     # block name -> raw params
        self.eng_blocks = {}     # block name -> engine block
        self.epy_insts = {}
        self.probes = []
        self.module_dir = module_dir or self._default_module_dir()
        os.makedirs(self.module_dir, exist_ok=True)
        self.blocks_yaml = [b for b in self.doc['blocks'] if b['states'].get('state', 'enabled') == 'enabled']
        self.byname = {b['name']: b for b in self.blocks_yaml}
        self._layout()
        self._namespace()
        self._load_modules()
        self._make_tabs()
        self._make_variables()
        self._make_blocks()
        self._make_probes()
        self._connect()
        self.engine.finalize()
        self._resize(opt.get('window_size', '(1000,800)'))
        self._snippets('main_after_init')

    # ------------------------------------------------------------------ setup
    def _default_module_dir(self):
        d = os.path.join(os.path.dirname(self.grc_path), 'radioscope_modules')
        try:
            os.makedirs(d, exist_ok=True)
            t = os.path.join(d, '.w')
            open(t, 'w').close()
            os.remove(t)
            return d
        except Exception:
            base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~/.cache')
            d = os.path.join(base, 'RadioScope', 'modules')
            os.makedirs(d, exist_ok=True)
            return d

    def _layout(self):
        self.top_scroll_layout = Qt.QVBoxLayout()
        self.setLayout(self.top_scroll_layout)
        self.top_scroll = Qt.QScrollArea()
        self.top_scroll.setFrameStyle(Qt.QFrame.NoFrame)
        self.top_scroll_layout.addWidget(self.top_scroll)
        self.top_scroll.setWidgetResizable(True)
        self.top_widget = Qt.QWidget()
        self.top_scroll.setWidget(self.top_widget)
        self.top_layout = Qt.QVBoxLayout(self.top_widget)
        self.top_grid_layout = Qt.QGridLayout()
        self.top_layout.addLayout(self.top_grid_layout)
        self.settings = Qt.QSettings('GNU Radio', self.fg_id)
        try:
            geo = self.settings.value('geometry')
            if geo:
                self.restoreGeometry(geo)
        except Exception:
            pass

    def _resize(self, ws):
        try:
            if self.settings.value('geometry'):
                return
        except Exception:
            pass
        try:
            w, h = eval(str(ws))
            self.resize(int(w), int(h))
        except Exception:
            pass

    def _namespace(self):
        ns = {'__builtins__': builtins, 'np': np, 'numpy': np, 'math': math, 'os': os, 'sys': sys,
              'time': time, 'threading': threading, 'Qt': Qt, 'QtCore': QtCore, 'QtGui': QtGui,
              'QtWidgets': QtWidgets, 'window': window, 'firdes': firdes, 'qtgui': qtgui_consts,
              'analog': analog_consts, 'gr': gr}
        try:
            from PyQt5 import sip
            ns['sip'] = sip
        except Exception:
            pass
        import pmt
        ns['pmt'] = pmt
        for b in self.blocks_yaml:
            if b['id'] == 'import':
                try:
                    exec(b['parameters'].get('imports', ''), ns)
                except Exception as ex:
                    self.log('RadioScope: import block %s: %s' % (b['name'], ex))
        self.ns = ns

    def _write_module(self, name, src):
        fn = os.path.join(self.module_dir, '%s_%s.py' % (self.fg_id, name))
        try:
            old = open(fn, encoding='utf-8').read() if os.path.exists(fn) else None
        except Exception:
            old = None
        if old != src:
            with open(fn, 'w', encoding='utf-8') as fh:
                fh.write(src)
        modname = '%s_%s' % (self.fg_id, name)
        spec = importlib.util.spec_from_file_location(modname, fn)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
        return mod

    def _load_modules(self):
        for b in self.blocks_yaml:
            if b['id'] == 'epy_module':
                try:
                    self.ns[b['name']] = self._write_module(b['name'], b['parameters'].get('source_code', ''))
                except Exception as ex:
                    self.log('RadioScope: module %s failed: %s' % (b['name'], ex))
                    traceback.print_exc()

    # ------------------------------------------------------------------ evaluation
    def ev(self, expr):
        return eval(str(expr), self.ns)

    def eval_param(self, key, raw, block_id=''):
        if not isinstance(raw, str):
            return raw
        if key in RAW_KEYS:
            return raw
        if STRING_KEYS.match(key):
            try:
                v = self.ev(raw)
                return v if isinstance(v, str) else raw
            except Exception:
                return raw
        try:
            return self.ev(raw)
        except Exception:
            return raw

    def eval_value(self, b, raw):
        """value of a variable block, honouring its declared type."""
        t = str(b['parameters'].get('type', 'raw'))
        if b['id'] in ('variable_qtgui_entry', 'variable_qtgui_chooser', 'variable_qtgui_push_button',
                       'variable_qtgui_check_box', 'variable_qtgui_label') and t == 'string':
            try:
                v = self.ev(raw)
                return v if isinstance(v, str) else str(raw)
            except Exception:
                return str(raw)
        v = self.ev(raw)
        if t == 'int' and isinstance(v, (float, np.floating)):
            v = int(v)
        elif t in ('real', 'float') and isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            v = float(v)
        return v

    # ------------------------------------------------------------------ tabs & placement
    def _place(self, w, hint):
        hint = (hint or '').strip()
        if '@' in hint:
            tab, rest = hint.split('@', 1)
            idx_s, _, pos = rest.partition(':')
            idx = int(idx_s)
            grid = getattr(self, '%s_grid_layout_%d' % (tab.strip(), idx))
            lay = getattr(self, '%s_layout_%d' % (tab.strip(), idx))
        else:
            pos = hint
            grid, lay = self.top_grid_layout, self.top_layout
        pos = pos.strip()
        if pos:
            r, c, rs, cs = [int(x) for x in pos.split(',')]
            grid.addWidget(w, r, c, rs, cs)
            for i in range(r, r + rs):
                grid.setRowStretch(i, 1)
            for i in range(c, c + cs):
                grid.setColumnStretch(i, 1)
        else:
            lay.addWidget(w)

    def _make_tabs(self):
        tabs = [b for b in self.blocks_yaml if b['id'] == 'qtgui_tab_widget']
        made = set()
        while len(made) < len(tabs):
            prog = False
            for b in tabs:
                if b['name'] in made:
                    continue
                gh = str(b['parameters'].get('gui_hint', '') or '')
                parent = gh.split('@')[0].strip() if '@' in gh else None
                if parent and parent not in made and parent in [t['name'] for t in tabs]:
                    continue
                self._make_tab(b)
                made.add(b['name'])
                prog = True
            if not prog:
                break

    def _make_tab(self, b):
        p = b['parameters']
        name = b['name']
        tw = Qt.QTabWidget()
        setattr(self, name, tw)
        for i in range(int(p.get('num_tabs', 1))):
            w = Qt.QWidget()
            lay = Qt.QBoxLayout(Qt.QBoxLayout.TopToBottom, w)
            grid = Qt.QGridLayout()
            lay.addLayout(grid)
            setattr(self, '%s_widget_%d' % (name, i), w)
            setattr(self, '%s_layout_%d' % (name, i), lay)
            setattr(self, '%s_grid_layout_%d' % (name, i), grid)
            lab = self.eval_param('label%d' % i, str(p.get('label%d' % i, 'Tab %d' % i)))
            tw.addTab(w, str(lab))
        self._place(tw, p.get('gui_hint', ''))

    # ------------------------------------------------------------------ variables
    def _make_variables(self):
        vblocks = [b for b in self.blocks_yaml if b['id'] in VAR_IDS]
        names = {b['name'] for b in vblocks}
        deps = {}
        for b in vblocks:
            d = set()
            for k, v in b['parameters'].items():
                if k in ('comment', 'gui_hint', 'label') or not isinstance(v, str):
                    continue
                d |= expr_names(v) & names
            d.discard(b['name'])
            deps[b['name']] = d
            for x in expr_names(b['parameters'].get('value', '')) & names:
                if x != b['name']:
                    self.dep_vars.setdefault(x, []).append(b['name'])
        done, order = set(), []
        pending = [b['name'] for b in vblocks]
        while pending:
            nxt = [n for n in pending if deps[n] <= done]
            if not nxt:          # cycle: just take the rest in file order
                nxt = pending[:]
            for n in nxt:
                order.append(n)
                done.add(n)
            pending = [n for n in pending if n not in done]
        bmap = {b['name']: b for b in vblocks}
        for n in order:
            self._make_var(bmap[n])

    def _setter_for(self, name):
        return lambda v: self.set_var(name, v)

    def _make_var(self, b):
        name = b['name']
        p = b['parameters']
        try:
            value = self.eval_value(b, p.get('value', '0'))
        except Exception as ex:
            self.log('RadioScope: variable %s = %r failed: %s' % (name, p.get('value'), ex))
            traceback.print_exc()
            value = 0
        self.vars[name] = value
        self.ns[name] = value
        setattr(self, name, value)
        self.var_blocks[name] = b
        setattr(self, 'set_' + name, self._setter_for(name))
        setattr(self, 'get_' + name, (lambda n: (lambda: self.vars[n]))(name))
        bid = b['id']
        if bid == 'variable' or bid == 'variable_config':
            return
        ep = {k: (self.eval_param(k, v) if k not in ('value',) else v) for k, v in p.items()}
        if bid == 'variable_qtgui_chooser':
            t = str(p.get('type', 'int'))
            for k in list(ep):
                if re.match(r'^option\d+$', k):
                    raw = p[k]
                    if t == 'string':
                        try:
                            ev = self.ev(raw)
                            ep[k] = ev if isinstance(ev, str) else str(raw)
                        except Exception:
                            ep[k] = str(raw)
                    else:
                        try:
                            ep[k] = self.ev(raw)
                        except Exception:
                            ep[k] = raw
        if bid == 'variable_qtgui_push_button' or bid == 'variable_qtgui_check_box':
            t = str(p.get('type', 'int'))
            for k in ('pressed', 'released', 'true', 'false'):
                if k in p:
                    raw = p[k]
                    if t == 'string':
                        try:
                            ev = self.ev(raw)
                            ep[k] = ev if isinstance(ev, str) else str(raw)
                        except Exception:
                            ep[k] = str(raw)
        setter = self._setter_for(name)
        try:
            self._make_var_widget(b, bid, name, p, ep, setter, value)
        except Exception as ex:
            self.log('RadioScope: control %s could not be created: %s' % (name, ex))
            traceback.print_exc()

    def _make_var_widget(self, b, bid, name, p, ep, setter, value):
        if bid == 'variable_qtgui_range':
            w, show = widgets.make_range(ep, setter, value)
            setattr(self, '_%s_range' % name, w)
        elif bid == 'variable_qtgui_chooser':
            w, show = widgets.make_chooser(ep, setter, value)
        elif bid == 'variable_qtgui_entry':
            w, show = widgets.make_entry(ep, setter, value, self.ev)
        elif bid == 'variable_qtgui_check_box':
            w, show = widgets.make_check(ep, setter, value)
        elif bid == 'variable_qtgui_push_button':
            w, show = widgets.make_push(ep, setter, value)
        elif bid == 'variable_qtgui_label':
            w, show = widgets.make_label(ep, setter, value)
        else:
            return
        self.show_fns[name] = show
        setattr(self, '_%s_win' % name, w)
        setattr(self, '_%s_tool_bar' % name, w)
        self.widgets[name] = w
        self._place(w, p.get('gui_hint', ''))

    def set_var(self, name, value):
        if threading.current_thread() is not threading.main_thread() and QtWidgets.QApplication.instance() is not None:
            self.invoker.sig.emit(lambda: self._set_var(name, value, set()))
            return
        self._set_var(name, value, set())

    def _store_var(self, name, value):
        self.vars[name] = value
        self.ns[name] = value
        setattr(self, name, value)
        show = self.show_fns.get(name)
        if show:
            try:
                show(value)
            except Exception:
                pass

    def _dependents(self, name):
        """Every variable that depends on name, directly or through others, in an order where each comes
        after all the variables it uses (RadioScope V6.1)."""
        post, state = [], {}

        def visit(n):
            state[n] = 1
            for dv in self.dep_vars.get(n, ()):
                if dv not in state:
                    visit(dv)
            state[n] = 2
            post.append(n)
        visit(name)
        post.reverse()
        return [n for n in post if n != name]

    def _set_var(self, name, value, seen):
        # RadioScope V6.1 (6 Nov 2026): the dependent variables are recomputed once each, in dependency order,
        # and the block parameters are then updated once from the final values. Before, a variable that used
        # both the changed variable and another variable derived from it could be recomputed from the old value
        # of that other variable and then not again.
        if name in seen:
            return
        seen.add(name)
        self._store_var(name, value)
        changed = [name]
        for dv in self._dependents(name):
            if dv in seen:
                continue
            seen.add(dv)
            b = self.var_blocks[dv]
            try:
                self._store_var(dv, self.eval_value(b, b['parameters'].get('value')))
                changed.append(dv)
            except Exception as ex:
                self.log('RadioScope: update of %s failed: %s' % (dv, ex))
        pairs = []
        for n in changed:
            for pr in self.dep_params.get(n, ()):
                if pr not in pairs:
                    pairs.append(pr)
        self._update_params(pairs)

    def _update_params(self, pairs):
        for (bn, key) in pairs:
            try:
                v = self.eval_param(key, self.blk_params[bn][key])
            except Exception:
                continue
            with self.engine.lock:
                if bn in self.epy_insts:
                    try:
                        setattr(self.epy_insts[bn], key, v)
                    except Exception as ex:
                        self.log('RadioScope: %s.%s: %s' % (bn, key, ex))
                eb = self.eng_blocks.get(bn)
                if eb is not None and bn not in self.epy_insts:
                    try:
                        eb.update(key, v)
                    except Exception as ex:
                        self.log('RadioScope: %s.%s: %s' % (bn, key, ex))

    # ------------------------------------------------------------------ blocks
    def _make_blocks(self):
        reg = {}
        for r in (blocks_std.REGISTRY, radio_astro.REGISTRY, sdr.REGISTRY, qtsinks.REGISTRY):
            reg.update(r)
        for b in self.blocks_yaml:
            bid, name, p = b['id'], b['name'], b['parameters']
            if bid in SKIP_IDS or bid in VAR_IDS or bid == 'variable_function_probe':
                continue
            if bid == 'radio_astro_systemp_calibration' and 'rx_gain' not in p:
                # RadioScope V8.4: the original block has no gain setting, so the receiver's gain settings are
                # given to it as one extra parameter; a change of any of them makes its calibration invalid
                p = dict(p)
                p['rx_gain_sig'] = self._rx_gain_expr()
            self.blk_params[name] = dict(p)
            for k, v in p.items():
                if k in STD_KEYS or not isinstance(v, str):
                    continue
                for x in expr_names(v):
                    if x in self.vars:
                        self.dep_params.setdefault(x, []).append((name, k))
            try:
                if bid == 'epy_block':
                    self._make_epy(b)
                    continue
                ep = {k: self.eval_param(k, v, bid) for k, v in p.items() if k not in STD_KEYS}
                if bid == 'blocks_msgpair_to_var':
                    target = str(p.get('target', ''))
                    blk = blocks_std.MsgPairToVar(self.engine, name, ep, self._setter_for(target))
                elif bid in reg:
                    blk = reg[bid](self.engine, name, ep)
                else:
                    self.log('RadioScope: block type %s (%s) is not supported - skipped' % (bid, name))
                    continue
            except Exception as ex:
                self.log('RadioScope: could not create %s (%s): %s' % (name, bid, ex))
                traceback.print_exc()
                continue
            self.engine.add(blk)
            self.eng_blocks[name] = blk
            setattr(self, name, blk)
            w = getattr(blk, 'widget', None)
            if w is not None:
                self._place(w, p.get('gui_hint', ''))

    def _rx_gain_expr(self):
        """RadioScope V8.4: the gain settings (AGC, RF, IF, BB gain) of the flowgraph's receiver blocks, as one
        expression, e.g. "(gain_mode, rf_gain, if_gain, 0)"."""
        parts = []
        for sb in self.blocks_yaml:
            if sb['id'] in sdr.REGISTRY:
                sp = sb['parameters']
                for k in ('gain_mode0', 'gain0', 'if_gain0', 'bb_gain0'):
                    v = sp.get(k)
                    if isinstance(v, str) and v.strip():
                        parts.append('(%s)' % v)
        return '(%s,)' % ', '.join(parts) if parts else '()'

    def _make_epy(self, b):
        name, p = b['name'], b['parameters']
        mod = self._write_module(name, p.get('_source_code', ''))
        # RadioScope V5.6: the class named "blk" (GNU Radio Companion's convention) is used when there is one;
        # otherwise the first block class in the module, as before.
        cls = getattr(mod, 'blk', None)
        if not (inspect.isclass(cls) and issubclass(cls, gr.basic_block)):
            cls = None
            for obj in vars(mod).values():
                if inspect.isclass(obj) and obj.__module__ == mod.__name__ and issubclass(obj, gr.basic_block):
                    cls = obj
                    break
        if cls is None:
            raise RuntimeError('no block class found in embedded block %s' % name)
        kwargs = {}
        sig = inspect.signature(cls.__init__)
        for k, v in p.items():
            if k in STD_KEYS:
                continue
            if k in sig.parameters:
                kwargs[k] = self.eval_param(k, v)
        inst = cls(**kwargs)
        # like GNU Radio, snippets can use the block's module under the block's name (V4.1)
        self.ns.setdefault(name, mod)
        self.epy_insts[name] = inst
        setattr(self, name, inst)
        blk = EpyAdapter(self.engine, name, inst)
        self.engine.add(blk)
        self.eng_blocks[name] = blk

    def _make_probes(self):
        for b in self.blocks_yaml:
            if b['id'] == 'variable_function_probe':
                p = b['parameters']
                name = b['name']
                try:
                    v = self.ev(p.get('value', '0'))
                except Exception:
                    v = 0
                self.vars[name] = v
                self.ns[name] = v
                setattr(self, name, v)
                self.var_blocks[name] = b
                setattr(self, 'set_' + name, self._setter_for(name))
                ep = {k: self.eval_param(k, x) for k, x in p.items()}
                if isinstance(ep.get('function_args'), str) and not ep['function_args'].strip():
                    ep['function_args'] = ()
                self.probes.append(FunctionProbe(self, name, ep))
        # variables that depend on probes (e.g. labels) were created earlier; wire them
        names = {b['name'] for b in self.blocks_yaml if b['id'] == 'variable_function_probe'}
        for b in self.blocks_yaml:
            if b['id'] in VAR_IDS:
                for x in expr_names(b['parameters'].get('value', '')) & names:
                    self.dep_vars.setdefault(x, []).append(b['name'])

    def _connect(self):
        for c in self.doc.get('connections', []):
            s, sp, d, dp = [str(x) for x in c]
            if s not in self.engine.blocks or d not in self.engine.blocks:
                continue
            if sp.isdigit() and dp.isdigit():
                self.engine.connect(s, int(sp), d, int(dp))
            else:
                self.engine.msg_connect(s, sp, d, dp)

    # ------------------------------------------------------------------ snippets & run
    def _snippets(self, section):
        sn = [b for b in self.blocks_yaml if b['id'] == 'snippet' and b['parameters'].get('section') == section]
        sn.sort(key=lambda b: int(b['parameters'].get('priority', 0) or 0))
        for b in sn:
            code = b['parameters'].get('code', '')
            src = 'def __ra_snip(self):\n' + '\n'.join('    ' + l for l in code.split('\n')) + '\n    pass\n'
            try:
                g = self.ns
                exec(compile(src, '<snippet %s>' % b['name'], 'exec'), g)
                g['__ra_snip'](self)
            except Exception as ex:
                self.log('RadioScope: snippet %s failed: %s' % (b['name'], ex))
                traceback.print_exc()

    def ui_error(self, title, text):
        def show():
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, title, text, QtWidgets.QMessageBox.Ok, self)
            box.setModal(False)
            box.show()
            self._last_box = box
        self.invoker.call(show)

    def start(self):
        self.engine.start()

    def stop(self):
        for pr in self.probes:
            pr.timer.stop()
        self.engine.stop()

    def closeEvent(self, event):
        try:
            self.settings.setValue('geometry', self.saveGeometry())
        except Exception:
            pass
        self.stop()
        event.accept()
