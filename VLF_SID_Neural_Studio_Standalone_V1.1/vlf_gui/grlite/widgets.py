# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Qt widgets for GRC variable blocks (variable_qtgui_range, _chooser, _entry,
_check_box, _push_button, _label). Each make_* returns (widget, show_value),
where show_value(v) updates the display without firing the callback."""
from PyQt5 import QtCore, QtWidgets


def _orient(o):
    s = str(o)
    return QtCore.Qt.Vertical if 'Vertical' in s or 'QVBox' in s else QtCore.Qt.Horizontal


class RangeWidget(QtWidgets.QWidget):
    def __init__(self, label, start, stop, step, value, kind, is_int, setter, min_len=150, orient='Horizontal'):
        QtWidgets.QWidget.__init__(self)
        self.setter = setter
        self.start, self.stop, self.step = float(start), float(stop), float(step) or 1.0
        if self.stop < self.start:
            self.start, self.stop = self.stop, self.start
        self.is_int = is_int
        lay = QtWidgets.QHBoxLayout(self) if _orient(orient) == QtCore.Qt.Horizontal else QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(QtWidgets.QLabel(str(label)))
        self.spin = None
        self.slider = None
        kind = str(kind)
        if 'counter' in kind or kind in ('eng', 'eng_slider'):
            if is_int:
                self.spin = QtWidgets.QSpinBox()
                self.spin.setRange(int(self.start), int(self.stop))
                self.spin.setSingleStep(max(1, int(self.step)))
            else:
                self.spin = QtWidgets.QDoubleSpinBox()
                dec = 0
                s = self.step
                while dec < 8 and abs(round(s) - s) > 1e-9:
                    s *= 10
                    dec += 1
                self.spin.setDecimals(max(dec, 1 if self.step < 1 else 0))
                self.spin.setRange(self.start, self.stop)
                self.spin.setSingleStep(self.step)
            self.spin.setKeyboardTracking(False)
            self.spin.valueChanged.connect(self._from_spin)
            lay.addWidget(self.spin)
        if 'slider' in kind or 'dial' in kind or self.spin is None:
            self.slider = QtWidgets.QSlider(_orient(orient))
            self.nsteps = max(1, int(round((self.stop - self.start) / self.step)))
            self.slider.setRange(0, self.nsteps)
            self.slider.setMinimumWidth(int(min_len) if str(min_len).isdigit() else 150)
            self.slider.valueChanged.connect(self._from_slider)
            lay.addWidget(self.slider, 1)
        self.show_value(value)

    def _val(self, v):
        v = min(max(float(v), self.start), self.stop)
        return int(round(v)) if self.is_int else v

    def show_value(self, v):
        try:
            v = self._val(v)
        except Exception:
            return
        if self.spin is not None:
            self.spin.blockSignals(True)
            self.spin.setValue(v)
            self.spin.blockSignals(False)
        if self.slider is not None:
            self.slider.blockSignals(True)
            self.slider.setValue(int(round((v - self.start) / self.step)))
            self.slider.blockSignals(False)

    def _from_spin(self, v):
        v = self._val(v)
        if self.slider is not None:
            self.slider.blockSignals(True)
            self.slider.setValue(int(round((v - self.start) / self.step)))
            self.slider.blockSignals(False)
        self.setter(v)

    def _from_slider(self, i):
        v = self._val(self.start + i * self.step)
        if self.spin is not None:
            self.spin.blockSignals(True)
            self.spin.setValue(v)
            self.spin.blockSignals(False)
        self.setter(v)


def make_range(p, setter, value):
    is_int = str(p.get('rangeType', 'float')) == 'int'
    w = RangeWidget(p.get('label', ''), p.get('start', 0), p.get('stop', 100), p.get('step', 1), value,
                    p.get('widget', 'counter_slider'), is_int, setter, p.get('min_len', 150), p.get('orient', ''))
    return w, w.show_value


def chooser_options(p):
    n = int(p.get('num_opts', 0) or 0)
    if n > 0:
        opts = [p.get('option%d' % i) for i in range(n)]
        labs = [str(p.get('label%d' % i, '') or opts[i]) for i in range(n)]
    else:
        opts = list(p.get('options', []) or [])
        labs = [str(x) for x in (p.get('labels', []) or [])]
        if len(labs) < len(opts):
            labs = labs + [str(o) for o in opts[len(labs):]]
    return opts, labs


def make_chooser(p, setter, value):
    opts, labs = chooser_options(p)
    kind = str(p.get('widget', 'combo_box'))
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    lay.setContentsMargins(2, 2, 2, 2)
    if str(p.get('label', '')):
        lay.addWidget(QtWidgets.QLabel(str(p.get('label', ''))))

    def idx_of(v):
        for i, o in enumerate(opts):
            try:
                if o == v or (isinstance(o, (int, float)) and isinstance(v, (int, float)) and float(o) == float(v)):
                    return i
            except Exception:
                pass
        return -1

    if kind == 'combo_box':
        cb = QtWidgets.QComboBox()
        cb.addItems(labs)
        lay.addWidget(cb, 1)

        def show(v):
            i = idx_of(v)
            if i >= 0:
                cb.blockSignals(True)
                cb.setCurrentIndex(i)
                cb.blockSignals(False)
        cb.currentIndexChanged.connect(lambda i: setter(opts[i]) if 0 <= i < len(opts) else None)
    else:
        grp = QtWidgets.QButtonGroup(box)
        inner = QtWidgets.QWidget()
        il = QtWidgets.QVBoxLayout(inner) if 'VBox' in str(p.get('orient', '')) else QtWidgets.QHBoxLayout(inner)
        il.setContentsMargins(0, 0, 0, 0)
        btns = []
        for i, lab in enumerate(labs):
            b = QtWidgets.QRadioButton(lab) if kind == 'radio_buttons' else QtWidgets.QPushButton(lab)
            if kind != 'radio_buttons':
                b.setCheckable(True)
            grp.addButton(b, i)
            il.addWidget(b)
            btns.append(b)
        grp.setExclusive(True)
        lay.addWidget(inner, 1)

        def show(v):
            i = idx_of(v)
            if i >= 0:
                grp.blockSignals(True)
                btns[i].setChecked(True)
                grp.blockSignals(False)
        grp.buttonClicked[int].connect(lambda i: setter(opts[i]))
    show(value)
    return box, show


def make_entry(p, setter, value, ev):
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    lay.setContentsMargins(2, 2, 2, 2)
    lay.addWidget(QtWidgets.QLabel(str(p.get('label', ''))))
    le = QtWidgets.QLineEdit()
    lay.addWidget(le, 1)
    t = str(p.get('type', 'string'))

    def fmt(v):
        if t == 'eng':
            try:
                from .compat_eng import eng_str
                return eng_str(v)
            except Exception:
                return str(v)
        return str(v)

    def show(v):
        le.blockSignals(True)
        le.setText(fmt(v))
        le.blockSignals(False)

    def commit():
        s = le.text()
        try:
            if t == 'int':
                v = int(float(ev(s)))
            elif t in ('real', 'float', 'eng'):
                v = float(ev(s))
            elif t == 'raw':
                v = ev(s)
            else:
                v = s
        except Exception:
            return
        setter(v)
    sig = str(p.get('entry_signal', 'editingFinished'))
    (le.returnPressed if sig == 'returnPressed' else le.editingFinished).connect(commit)
    show(value)
    return box, show


def make_check(p, setter, value):
    tv, fv = p.get('true', True), p.get('false', False)
    cb = QtWidgets.QCheckBox(str(p.get('label', '')))

    def show(v):
        cb.blockSignals(True)
        cb.setChecked(v == tv or (not isinstance(v, str) and bool(v) and v != fv))
        cb.blockSignals(False)
    cb.toggled.connect(lambda on: setter(tv if on else fv))
    show(value)
    return cb, show


def make_push(p, setter, value):
    b = QtWidgets.QPushButton(str(p.get('label', '')))
    pv, rv = p.get('pressed', 1), p.get('released', 0)
    b.pressed.connect(lambda: setter(pv))
    b.released.connect(lambda: setter(rv))
    return b, (lambda v: None)


def make_label(p, setter, value):
    lab = QtWidgets.QLabel()
    text = str(p.get('label', ''))
    fmt = p.get('formatter', None)

    def show(v):
        try:
            s = fmt(v) if callable(fmt) else str(v)
        except Exception:
            s = str(v)
        lab.setText(('%s: %s' % (text, s)) if text else s)
    show(value)
    return lab, show
