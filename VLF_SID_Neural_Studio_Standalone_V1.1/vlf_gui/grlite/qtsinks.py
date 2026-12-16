# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Qt GUI sinks (GNU Radio qtgui look-alikes) drawn with pyqtgraph.

The DSP thread only stores the newest data; a Qt timer in the GUI thread
redraws at the block's update_time, and only while the plot is visible."""
import threading
import numpy as np

from PyQt5 import QtCore, QtWidgets, QtGui
from .engine import Block, dtype_of
from .filters import window

try:
    import pyqtgraph as pg
    pg.setConfigOptions(antialias=False, background='w', foreground='k')
    HAVE_PG = True
except Exception:  # pragma: no cover
    pg = None
    HAVE_PG = False

COLORS = ['#1f3cff', '#e3191c', '#2ca02c', '#000000', '#ff7f0e', '#9467bd', '#17becf',
          '#8c564b', '#e377c2', '#7f7f7f']


def _colour(p, i):
    """V2.2: the line colour set in the flowgraph (color1 ..., e.g. "dark red"), else the default colour."""
    try:
        c = QtGui.QColor(_s(p.get('color%d' % (i + 1), '')).strip('"\' ').replace(' ', '').lower())
        if c.isValid():
            return c
    except Exception:
        pass
    return COLORS[i % 10]


def _s(v, default=''):
    if v is None:
        return default
    return str(v)


class _Sink(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.lock = threading.Lock()
        self.widget = QtWidgets.QWidget()
        self.layout = QtWidgets.QVBoxLayout(self.widget)
        self.layout.setContentsMargins(0, 0, 0, 0)
        if not HAVE_PG:
            self.layout.addWidget(QtWidgets.QLabel('%s\n(install pyqtgraph to see this display)' % _s(p.get('name'))))
            self.plot = None
        else:
            self.plot = pg.PlotWidget()
            self.layout.addWidget(self.plot)
            t = _s(p.get('name'), '')
            if t:
                self.plot.setTitle(t, size='9pt')
            self.plot.showGrid(x=bool(p.get('grid', True)), y=bool(p.get('grid', True)), alpha=0.3)
        self.nconn = max(1, int(p.get('nconnections', 1) or 1))
        self.timer = QtCore.QTimer(self.widget)
        self.timer.timeout.connect(self._tick)
        self.timer.start(max(30, int(float(p.get('update_time', 0.1) or 0.1) * 1000)))
        self.dirty = False

    def _labels(self):
        return [_s(self.p.get('label%d' % (i + 1), ''), '') or ('Data %d' % i) for i in range(self.nconn)]

    def _visible(self):
        try:
            # Easy Radio Astronomy GUI V2.4: visible tab and window not minimised (visibleRegion() is empty for
            # widgets inside the window's scroll area, so the plots were never drawn)
            return self.widget.isVisible() and not self.widget.window().isMinimized()
        except Exception:
            return True

    def _tick(self):
        if self.plot is None or not self.dirty or not self._visible():
            return
        try:
            self.redraw()
        except Exception as ex:
            if not self.error_reported:
                self.error_reported = True
                self.engine.log('RadioScope display %s: %s' % (self.name, ex))

    def _yrange(self):
        if self.plot is None:
            return
        if self.p.get('autoscale', False) in (True, 'True', 1):
            self.plot.enableAutoRange(axis='y')
        else:
            try:
                self.plot.setYRange(float(self.p.get('ymin', -1)), float(self.p.get('ymax', 1)), padding=0)
            except Exception:
                pass

    def on_update(self, k, v):
        if k in ('ymin', 'ymax', 'autoscale'):
            QtCore.QTimer.singleShot(0, self._yrange)
        self.dirty = True


class FreqSink(_Sink):
    def __init__(self, e, n, p):
        _Sink.__init__(self, e, n, p)
        self.cplx = _s(p.get('type', 'complex')) == 'complex'
        dt = np.dtype(np.complex64 if self.cplx else np.float32)
        self.in_ports = [(dt, 1)] * self.nconn
        self.N = int(p.get('fftsize', 1024))
        self.tail = [np.zeros(0, dt) for _ in range(self.nconn)]
        self.avg = [None] * self.nconn
        if self.plot is not None:
            self.curves = [self.plot.plot(pen=pg.mkPen(_colour(p, i), width=1), name=lab)
                           for i, lab in enumerate(self._labels())]
            self.plot.setLabel('bottom', 'Frequency', units='Hz')
            self.plot.setLabel('left', _s(p.get('label', 'Relative Gain')), units=_s(p.get('units', 'dB')))
            self._yrange()

    def work(self, ins):
        with self.lock:
            for i, a in enumerate(ins):
                if a is not None and len(a):
                    t = np.concatenate([self.tail[i], a])[-self.N:]
                    self.tail[i] = t
        self.dirty = True
        return [len(a) if a is not None else 0 for a in ins], []

    def redraw(self):
        N = self.N
        w = window.build(self.p.get('wintype', window.WIN_BLACKMAN_hARRIS), N)
        fc = float(self.p.get('fc', 0) or 0)
        bw = float(self.p.get('bw', 1) or 1)
        al = float(self.p.get('average', 1.0) or 1.0)
        for i in range(self.nconn):
            with self.lock:
                x = self.tail[i]
            if len(x) < N:
                continue
            X = np.fft.fft(x * w)
            pw = (np.abs(X) / np.sum(w)) ** 2
            if self.cplx:
                pw = np.fft.fftshift(pw)
                f = fc - bw / 2 + np.arange(N) * bw / N
            else:
                pw = pw[:N // 2] * 4
                f = fc + np.arange(N // 2) * bw / N
            if self.avg[i] is None or len(self.avg[i]) != len(pw) or al >= 1.0:
                self.avg[i] = pw
            else:
                self.avg[i] = al * pw + (1 - al) * self.avg[i]
            self.curves[i].setData(f, 10 * np.log10(np.maximum(self.avg[i], 1e-20)))
        self.dirty = False


class WaterfallSink(_Sink):
    ROWS = 200

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.lock = threading.Lock()
        self.widget = QtWidgets.QWidget()
        self.layout = QtWidgets.QVBoxLayout(self.widget)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.cplx = _s(p.get('type', 'complex')) == 'complex'
        dt = np.dtype(np.complex64 if self.cplx else np.float32)
        self.nconn = 1
        self.in_ports = [(dt, 1)] * max(1, int(p.get('nconnections', 1) or 1))
        self.N = int(p.get('fftsize', 1024))
        self.tail = np.zeros(0, dt)
        self.img = None
        self.dirty = False
        if HAVE_PG:
            self.plot = pg.PlotWidget()
            t = _s(p.get('name'), '')
            if t:
                self.plot.setTitle(t, size='9pt')
            self.layout.addWidget(self.plot)
            self.item = pg.ImageItem(axisOrder='row-major')
            self.plot.addItem(self.item)
            try:
                self.item.setLookupTable(pg.colormap.get('viridis').getLookupTable(0.0, 1.0, 256))
            except Exception:
                pass
            self.plot.setLabel('bottom', 'Frequency', units='Hz')
            self.plot.setLabel('left', 'Time (rows)')
            self.plot.invertY(True)
        else:
            self.plot = None
            self.layout.addWidget(QtWidgets.QLabel('%s\n(install pyqtgraph)' % _s(p.get('name'))))
        self.timer = QtCore.QTimer(self.widget)
        self.timer.timeout.connect(self._tick)
        self.timer.start(max(30, int(float(p.get('update_time', 0.1) or 0.1) * 1000)))

    def work(self, ins):
        a = ins[0]
        if a is not None and len(a):
            with self.lock:
                self.tail = np.concatenate([self.tail, a])[-self.N:]
            self.dirty = True
        return [len(x) if x is not None else 0 for x in ins], []

    def _tick(self):
        # rows are added even when hidden so the history is there when you look
        with self.lock:
            x = self.tail
        if len(x) < self.N or not self.dirty:
            return
        self.dirty = False
        N = self.N
        w = window.build(self.p.get('wintype', window.WIN_BLACKMAN_hARRIS), N)
        X = np.fft.fft(x * w)
        pw = (np.abs(X) / np.sum(w)) ** 2
        pw = np.fft.fftshift(pw) if self.cplx else pw[:N // 2] * 4
        row = 10 * np.log10(np.maximum(pw, 1e-20)).astype(np.float32)
        if self.img is None or self.img.shape[1] != len(row):
            self.img = np.full((self.ROWS, len(row)), float(self.p.get('int_min', -120)), np.float32)
        self.img = np.roll(self.img, 1, axis=0)
        self.img[0] = row
        if self.plot is not None and self._visible():
            fc = float(self.p.get('fc', 0) or 0)
            bw = float(self.p.get('bw', 1) or 1)
            f0 = fc - bw / 2 if self.cplx else fc
            span = bw if self.cplx else bw / 2
            self.item.setImage(self.img, autoLevels=False,
                               levels=(float(self.p.get('int_min', -120)), float(self.p.get('int_max', 0))))
            self.item.setRect(QtCore.QRectF(f0, 0, span, self.ROWS))


class TimeSink(_Sink):
    def __init__(self, e, n, p):
        _Sink.__init__(self, e, n, p)
        self.cplx = _s(p.get('type', 'float')) == 'complex'
        dt = np.dtype(np.complex64 if self.cplx else np.float32)
        self.in_ports = [(dt, 1)] * self.nconn
        self.size = int(p.get('size', 1024))
        self.buf = [np.zeros(0, dt) for _ in range(self.nconn)]
        if self.plot is not None:
            if self.nconn > 1:
                self.plot.addLegend(offset=(5, 5))
            self.curves = []
            labs = self._labels()
            for i in range(self.nconn):
                if self.cplx:
                    self.curves.append((self.plot.plot(pen=pg.mkPen(COLORS[(2 * i) % 10]), name='Re{%s}' % labs[i]),
                                        self.plot.plot(pen=pg.mkPen(COLORS[(2 * i + 1) % 10]), name='Im{%s}' % labs[i])))
                else:
                    self.curves.append(self.plot.plot(pen=pg.mkPen(COLORS[i % 10]), name=labs[i]))
            self.plot.setLabel('bottom', 'Time', units='s')
            self.plot.setLabel('left', _s(p.get('ylabel', 'Amplitude')), units=_s(p.get('yunit', '')))
            self._yrange()

    def work(self, ins):
        with self.lock:
            for i, a in enumerate(ins):
                if a is not None and len(a):
                    self.buf[i] = np.concatenate([self.buf[i], a])[-self.size:]
        self.dirty = True
        return [len(a) if a is not None else 0 for a in ins], []

    def redraw(self):
        sr = float(self.p.get('srate', 1) or 1)
        for i in range(self.nconn):
            with self.lock:
                y = self.buf[i]
            t = np.arange(len(y)) / sr
            if self.cplx:
                self.curves[i][0].setData(t, y.real)
                self.curves[i][1].setData(t, y.imag)
            else:
                self.curves[i].setData(t, y)
        self.dirty = False


class VectorSink(_Sink):
    def __init__(self, e, n, p):
        _Sink.__init__(self, e, n, p)
        self.vl = int(p.get('vlen', 1024))
        self.in_ports = [(np.dtype(np.float32), self.vl)] * self.nconn
        self.last = [None] * self.nconn
        self.avg = [None] * self.nconn
        if self.plot is not None:
            if self.nconn > 1:
                self.plot.addLegend(offset=(5, 5))
            self.curves = [self.plot.plot(pen=pg.mkPen(COLORS[i % 10]), name=lab)
                           for i, lab in enumerate(self._labels())]
            self.plot.setLabel('bottom', _s(p.get('x_axis_label', '')), units=_s(p.get('x_units', '')))
            self.plot.setLabel('left', _s(p.get('y_axis_label', '')), units=_s(p.get('y_units', '')))
            self._yrange()

    def work(self, ins):
        al = float(self.p.get('average', 1.0) or 1.0)
        for i, a in enumerate(ins):
            if a is not None and len(a):
                v = np.asarray(a[-1], np.float64)
                with self.lock:
                    if self.avg[i] is None or al >= 1.0 or len(self.avg[i]) != len(v):
                        self.avg[i] = v
                    else:
                        for row in a[-min(len(a), 64):]:
                            self.avg[i] = al * row + (1 - al) * self.avg[i]
        self.dirty = True
        return [len(a) if a is not None else 0 for a in ins], []

    def redraw(self):
        x0 = float(self.p.get('x_start', 0) or 0)
        dx = float(self.p.get('x_step', 1) or 1)
        for i in range(self.nconn):
            with self.lock:
                y = self.avg[i]
            if y is None:
                continue
            self.curves[i].setData(x0 + np.arange(len(y)) * dx, y)
        self.dirty = False


class NumberSink(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.nconn = max(1, int(p.get('nconnections', 1) or 1))
        self.in_ports = [(np.dtype(np.float32), 1)] * self.nconn
        self.vals = [0.0] * self.nconn
        self.widget = QtWidgets.QGroupBox(_s(p.get('name', '')))
        g = QtWidgets.QGridLayout(self.widget)
        self.bars, self.labs = [], []
        for i in range(self.nconn):
            lab = QtWidgets.QLabel(_s(p.get('label%d' % (i + 1), '')))
            val = QtWidgets.QLabel('-')
            f = val.font()
            f.setPointSize(f.pointSize() + 6)
            f.setBold(True)
            val.setFont(f)
            bar = QtWidgets.QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            g.addWidget(lab, i, 0)
            g.addWidget(bar, i, 1)
            g.addWidget(val, i, 2)
            self.bars.append(bar)
            self.labs.append(val)
        self.timer = QtCore.QTimer(self.widget)
        self.timer.timeout.connect(self._tick)
        self.timer.start(max(30, int(float(p.get('update_time', 0.1) or 0.1) * 1000)))

    def work(self, ins):
        avg = float(self.p.get('avg', 0) or 0)
        for i, a in enumerate(ins):
            if a is not None and len(a):
                v = float(a[-1]) * float(self.p.get('factor%d' % (i + 1), 1) or 1)
                self.vals[i] = v if avg <= 0 else avg * v + (1 - avg) * self.vals[i]
        return [len(a) if a is not None else 0 for a in ins], []

    def _tick(self):
        lo = float(self.p.get('min', 0))
        hi = float(self.p.get('max', 1))
        for i in range(self.nconn):
            v = self.vals[i]
            self.labs[i].setText('%.2f %s' % (v, _s(self.p.get('unit%d' % (i + 1), ''))))
            frac = 0 if hi == lo else (v - lo) / (hi - lo)
            self.bars[i].setValue(int(max(0, min(1, frac)) * 1000))


class HistogramSink(_Sink):
    def __init__(self, e, n, p):
        _Sink.__init__(self, e, n, p)
        self.in_ports = [(np.dtype(np.float32), 1)] * self.nconn
        self.size = int(p.get('size', 1024))
        self.buf = [np.zeros(0, np.float32) for _ in range(self.nconn)]
        if self.plot is not None:
            self.curves = [self.plot.plot(stepMode='center', fillLevel=0, pen=pg.mkPen(COLORS[i % 10]),
                                          brush=(31, 60, 255, 60)) for i in range(self.nconn)]

    def work(self, ins):
        with self.lock:
            for i, a in enumerate(ins):
                if a is not None and len(a):
                    self.buf[i] = np.concatenate([self.buf[i], a])[-self.size:]
        self.dirty = True
        return [len(a) if a is not None else 0 for a in ins], []

    def redraw(self):
        bins = int(self.p.get('bins', 100))
        auto = self.p.get('autoscale', False) in (True, 'True', 1)
        for i in range(self.nconn):
            with self.lock:
                y = self.buf[i]
            if not len(y):
                continue
            rng = (float(y.min()), float(y.max()) or 1.0) if auto else (float(self.p.get('xmin', -1)), float(self.p.get('xmax', 1)))
            if rng[0] == rng[1]:
                rng = (rng[0] - 1, rng[1] + 1)
            h, edges = np.histogram(y, bins=bins, range=rng)
            self.curves[i].setData(edges, h)
        self.dirty = False


REGISTRY = {
    'qtgui_freq_sink_x': FreqSink,
    'qtgui_waterfall_sink_x': WaterfallSink,
    'qtgui_time_sink_x': TimeSink,
    'qtgui_vector_sink_f': VectorSink,
    'qtgui_number_sink': NumberSink,
    'qtgui_histogram_sink_x': HistogramSink,
}
