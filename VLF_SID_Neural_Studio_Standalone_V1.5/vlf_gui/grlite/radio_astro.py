# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""gr-radio_astro (DSPIRA, WVURAIL) blocks used by the FRO calibrated spectrometer,
re-implemented for RadioScope.

integration              average of n_integrations input vectors -> one output vector
vector_moving_average    running mean of the last averaging_length vectors
systemp_calibration      hot/cold (Y-factor) calibration -> calibrated spectrum, gain, Tsys
csv_filesink             writes spectra to CSV while saving is on
png_print_spectrum       saves a PNG of the current spectrum when the button is pressed
"""
import os
import time
import datetime
import numpy as np

from .engine import Block

T_HOT = 290.0     # K, ambient load / absorber ("hot")
T_COLD = 10.0     # K, cold sky ("cold")


def _truthy(v):
    if isinstance(v, str):
        return v.strip().strip('"\'').lower() in ('true', '1', 'yes', 'on')
    return bool(v)


def _strval(v):
    return str(v).strip().strip('"\'')


class Integration(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.vl = int(p.get('vec_length', 4096))
        self.in_ports = [(np.dtype(np.float32), self.vl)]
        self.out_ports = [(np.dtype(np.float32), self.vl)]
        self.acc = np.zeros(self.vl)
        self.k = 0

    def work(self, ins):
        a = ins[0]
        N = max(1, int(self.p.get('n_integrations', 1)))
        outs = []
        for v in a:
            self.acc += v
            self.k += 1
            if self.k >= N:
                outs.append(self.acc / self.k)
                self.acc = np.zeros(self.vl)
                self.k = 0
        return [len(a)], [np.array(outs, dtype=np.float32).reshape(-1, self.vl)]


class VectorMovingAverage(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.vl = int(p.get('vec_length', 4096))
        self.in_ports = [(np.dtype(np.float32), self.vl)]
        self.out_ports = [(np.dtype(np.float32), self.vl)]
        self.hist = []
        self.sum = np.zeros(self.vl)
        self.last_reset = p.get('reset_integration', 0)

    def on_update(self, k, v):
        if k == 'reset_integration' and v and v != self.last_reset:
            self.hist = []
            self.sum = np.zeros(self.vl)
        if k == 'reset_integration':
            self.last_reset = v

    def work(self, ins):
        a = ins[0]
        L = max(1, int(self.p.get('averaging_length', 1)))
        out = np.empty((len(a), self.vl), np.float32)
        for i, v in enumerate(a):
            v = np.asarray(v, dtype=np.float64)
            self.hist.append(v)
            self.sum += v
            while len(self.hist) > L:
                self.sum -= self.hist.pop(0)
            out[i] = self.sum / len(self.hist)
        return [len(a)], [out]


class SystempCalibration(Block):
    """collect: "nocal" filtered spectrum, "nocal_nofilter", "hot", "cold", "cal".
    Capture stores the current spectrum as the hot or cold reference (when
    collect is hot/cold) and writes it to <prefix>hot_spectrum.csv / cold.

    RadioScope V8.4 (15 Nov 2026, Andrew Thornett) - as the GNU Radio version's fro_cal block (V6.4/V7.7):
    - a hot or cold spectrum belongs to the receiver settings it was taken at: centre frequency, sample rate,
      number of channels and receiver gain (the RF/IF/BB gains and AGC of the flowgraph's receiver). A change
      of any of them makes the calibration invalid until hot and cold are captured again;
    - a saved hot/cold file records those settings and is reloaded only when they and its frequency column
      match the present receiver; otherwise the console says why it was not used;
    - the calibration is used only where 1.02 < Y < Thot/Tcold (Y = hot/cold, finite, both positive) and only
      when that holds in at least half of the channels shown. Elsewhere the calibrated spectrum, gain and Tsys
      are 0. Without a valid calibration "Spectrum with calibration" shows 0 and the console says why; a
      median Tsys above 3000 K is warned about. Before, any hot and cold of the right length were used, so for
      example hot = cold gave Tsys = 1e32 K and hot < cold a negative Tsys, with no message."""

    Y_MIN = 1.02          # below this, Tsys = (Thot - Y Tcold)/(Y - 1) is ill-conditioned
    MIN_FRACTION = 0.5    # at least this share of the shown channels must be usable
    TSYS_WARN = 3000.0    # K

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.vl = int(p.get('vec_length', 4096))
        f = np.dtype(np.float32)
        self.in_ports = [(f, self.vl)]
        self.out_ports = [(f, self.vl)] * 3
        self.hot = None
        self.cold = None
        self.hot_sig = None
        self.cold_sig = None
        self.last = None
        self.valid = False
        self.g = None
        self.trx = None
        self.ok = None
        self._said = None
        self._load()
        self._check()
        self.cap_prev = _truthy(p.get('spectrumcapture_toggle', False))

    # ---- receiver settings the calibration belongs to
    def _sig(self):
        def num(k, d=0.0):
            try:
                return round(float(self.p.get(k, d)), 3)
            except (TypeError, ValueError):
                return str(self.p.get(k, d))
        g = self.p.get('rx_gain', self.p.get('rx_gain_sig', ''))
        if isinstance(g, (list, tuple)):
            g = tuple(round(float(x), 3) if isinstance(x, (int, float)) else str(x) for x in g)
        elif isinstance(g, (int, float)):
            g = round(float(g), 3)
        else:
            g = str(g)
        return (num('freq'), num('samp_rate', 1), int(self.vl), g)

    def _axis(self):
        fc = float(self.p.get('freq', 0))
        fs = float(self.p.get('samp_rate', 1))
        return (fc - fs / 2 + np.arange(self.vl) * fs / self.vl) / 1e6

    def _say(self, msg, force=False):
        if force or msg != self._said:
            self.engine.log('RadioScope FRO calibration: ' + msg)
            self._said = msg

    def _path(self, which):
        return os.path.join(_strval(self.p.get('prefix', './')) or './', '%s_spectrum.csv' % which)

    def _load(self):
        for which in ('hot', 'cold'):
            path = self._path(which)
            if not os.path.exists(path):
                continue
            try:
                meta = {}
                skip = 0
                with open(path, encoding='utf-8', errors='replace') as fh:
                    for line in fh:
                        s = line.strip()
                        if s.startswith('#'):
                            skip += 1
                            for kv in s.lstrip('#').split():
                                if '=' in kv:
                                    k, v = kv.split('=', 1)
                                    meta[k] = v
                            continue
                        try:
                            [float(x) for x in s.split(',')]
                        except ValueError:
                            skip += 1                 # the column-name line
                            continue
                        break
                d = np.loadtxt(path, delimiter=',', skiprows=skip, ndmin=2)
            except Exception as ex:
                self.engine.log('RadioScope FRO calibration: could not read %s (%s) - not used' % (path, ex))
                continue
            if d.shape[0] != self.vl or d.shape[1] < 2:
                self.engine.log('RadioScope FRO calibration: %s has %d channels, the receiver %d - not used'
                                % (path, d.shape[0], self.vl))
                continue
            sig = meta.get('signature')
            if sig is None:
                self.engine.log('RadioScope FRO calibration: %s does not record the receiver settings it was taken '
                                'at (saved by RadioScope before V8.4) - not used; capture %s again' % (path, which))
                continue
            now = repr(self._sig()).replace(' ', '')
            if sig != now:
                self.engine.log('RadioScope FRO calibration: %s was taken at other receiver settings (%s; now %s) - '
                                'not used; capture %s again' % (path, sig, now, which))
                continue
            fr = d[:, 0]
            step = abs(float(self.p.get('samp_rate', 1))) / self.vl / 1e6
            if not np.all(np.isfinite(fr)) or np.max(np.abs(fr - self._axis())) > max(step / 2, 1e-6):
                self.engine.log('RadioScope FRO calibration: the frequency column of %s does not match the present '
                                'receiver - not used' % path)
                continue
            setattr(self, which, np.asarray(d[:, -1], np.float64))
            setattr(self, which + '_sig', self._sig())
            self.engine.log('RadioScope FRO calibration: %s spectrum loaded from %s' % (which, path))

    # ---- validity (as fro_cal in the GNU Radio version)
    def _check(self, why=''):
        self.valid = False
        self.g = self.trx = self.ok = None
        sig = self._sig()
        if self.hot is None or self.cold is None:
            self._say('no valid calibration yet - select "Hot calibration" and capture with the antenna on a hot '
                      'load, then "Cold calibration" pointing at cold sky.')
            return
        if self.hot_sig != sig or self.cold_sig != sig:
            self._say('calibration no longer valid (%s) - capture hot and cold again.'
                      % (why or 'hot and cold were taken at other receiver settings'))
            return
        hot = np.asarray(self.hot, np.float64)
        cold = np.asarray(self.cold, np.float64)
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            y = hot / cold
            ok = (np.isfinite(hot) & np.isfinite(cold) & (hot > 0) & (cold > 0) & np.isfinite(y)
                  & (y > self.Y_MIN) & (y < T_HOT / T_COLD))
        shown = np.ones(self.vl, bool)
        if _truthy(self.p.get('clip_toggle', True)):
            m = max(1, self.vl // 20)
            shown[:m] = False
            shown[-m:] = False
        frac = float(ok[shown].mean()) if shown.any() else 0.0
        if frac < self.MIN_FRACTION:
            self._say('calibration not valid: hot/cold ratio Y is outside %.2f < Y < %.0f in %.0f %% of the channels '
                      '(is the hot load more than 2 %% hotter than the cold sky?) - capture hot and cold again.'
                      % (self.Y_MIN, T_HOT / T_COLD, 100 * (1 - frac)))
            return
        with np.errstate(divide='ignore', invalid='ignore'):
            g = np.where(ok, (hot - cold) / (T_HOT - T_COLD), np.nan)
            trx = np.where(ok, hot / g - T_HOT, np.nan)
        self.g, self.trx, self.ok, self.valid = g, trx, ok, True
        tm = float(np.median(trx[ok & shown]))
        self._say('valid - Tsys = %.1f K (%.0f %% of channels usable)' % (tm, 100 * frac), force=True)
        if tm > self.TSYS_WARN:
            self._say('warning - Tsys above %.0f K: hot and cold differ little, so the calibration is uncertain '
                      '(check the hot load and the receiver gain).' % self.TSYS_WARN, force=True)

    def on_update(self, k, v):
        if k == 'spectrumcapture_toggle':
            now = _truthy(v)
            if now and not self.cap_prev:
                self._capture()
            self.cap_prev = now
        elif k in ('freq', 'samp_rate', 'rx_gain', 'rx_gain_sig'):
            why = {'freq': 'the receiver was retuned', 'samp_rate': 'the sample rate changed'}.get(
                k, 'the receiver gain changed')
            self._check(why)
        elif k == 'clip_toggle':
            self._check()

    def _capture(self):
        mode = _strval(self.p.get('collect', 'nocal'))
        if self.last is None or mode not in ('hot', 'cold'):
            self.engine.log('RadioScope FRO: set Cal: display to Hot or Cold calibration, then capture')
            return
        v = self.last.copy()
        if not np.all(np.isfinite(v)):
            self.engine.log('RadioScope FRO: the %s spectrum contains invalid values - not captured' % mode)
            return
        setattr(self, mode, v)
        setattr(self, mode + '_sig', self._sig())
        self._check()
        try:
            os.makedirs(os.path.dirname(self._path(mode)) or '.', exist_ok=True)
            hdr = ('# RadioScope FRO %s spectrum  utc=%s  signature=%s\n'
                   '# signature = (centre frequency Hz, sample rate, channels, receiver gain)\n'
                   'freq_MHz,%s' % (mode, datetime.datetime.utcnow().isoformat(timespec='milliseconds'),
                                    repr(self._sig()).replace(' ', ''), mode))
            np.savetxt(self._path(mode), np.column_stack([self._axis(), v]), delimiter=',',
                       header=hdr, comments='')
            self.engine.log('RadioScope FRO: %s spectrum captured -> %s' % (mode, self._path(mode)))
        except Exception as ex:
            self.engine.log('RadioScope FRO: could not save %s spectrum: %s' % (mode, ex))

    def _clip(self, s):
        if _truthy(self.p.get('clip_toggle', True)):
            m = max(1, self.vl // 20)
            s = s.copy()
            s[:m] = s[m]
            s[-m:] = s[-m - 1]
        return s

    def work(self, ins):
        a = ins[0]
        mode = _strval(self.p.get('collect', 'nocal'))
        n = len(a)
        spec = np.empty((n, self.vl), np.float32)
        gain = np.zeros((n, self.vl), np.float32)
        temp = np.zeros((n, self.vl), np.float32)
        if self.valid and self._sig() != self.hot_sig:      # a setting changed without a callback
            self._check('the receiver settings changed')
        have = self.valid
        if have:
            ok = self.ok
            gmed = float(np.median(np.abs(self.g[ok])))
            gnorm = np.where(ok, self.g / gmed, 0.0)
            tout = np.where(ok, self.trx, 0.0)
        elif mode == 'cal' and self._said is None:
            self._check()
        for i, v in enumerate(a):
            v = np.asarray(v, np.float64)
            self.last = v
            if mode == 'cal':
                if have:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        s = np.where(ok, v / np.where(ok, self.g, 1.0) - np.where(ok, self.trx, 0.0), 0.0)
                else:
                    s = np.zeros(self.vl)
            elif mode == 'hot' and self.hot is not None:
                s = self.hot
            elif mode == 'cold' and self.cold is not None:
                s = self.cold
            else:
                s = v
            if mode != 'nocal_nofilter':
                s = self._clip(s)
            spec[i] = s
            if have:
                gain[i] = gnorm
                temp[i] = tout
        return [n], [spec, gain, temp]


class CsvFileSink(Block):
    """gr-radio_astro csv_filesink. RadioScope V8.4 (15 Nov 2026, Andrew Thornett): writes the same files as
    the original block and the GNU Radio version's fro_csv block - one file per spectrum (every integration,
    or every short_long_time_scale-th one with Long Integration), named
    <prefix><local time to 0.1 s>_<location>_<az>_<elev>_spectrum.csv, with two columns: frequency (MHz, on the
    receiver's present axis) and value. Before, this Standalone re-implementation appended all spectra of a day
    to one file whose frequency header was written once, so spectra after a retune were given the old
    frequencies, and every spectrum of a batch got the same time to the second. A file name is never used
    twice: when two spectra arrive within the same 0.1 s, the second is named 0.1 s later."""

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.vl = int(p.get('vec_length', 4096))
        self.in_ports = [(np.dtype(np.float32), self.vl)]
        self.n_long = 0
        self.last_t = None
        self.stopped = False

    def _axis(self):
        fc = float(self.p.get('freq', 0))
        fs = float(self.p.get('samp_rate', 1))
        return fc - fs / 2 + np.arange(self.vl) * (fs / self.vl)

    def _write(self, v):
        t = datetime.datetime.now()
        if self.last_t is not None and t < self.last_t + datetime.timedelta(seconds=0.1):
            t = self.last_t + datetime.timedelta(seconds=0.1)
        self.last_t = t
        stamp = t.strftime("%Y-%m-%d_%H.%M.%S.%f")[:-5]
        fn = (_strval(self.p.get('prefix', './')) + stamp + '_' + _strval(self.p.get('location', '')) + '_'
              + _strval(self.p.get('az', '')) + '_' + _strval(self.p.get('elev', '')) + '_spectrum.csv')
        d = os.path.dirname(fn)
        if d:
            os.makedirs(d, exist_ok=True)
        arr = np.column_stack([np.round(self._axis() / 1e6, decimals=4), np.round(np.asarray(v, float), decimals=4)])
        np.savetxt(fn, arr, delimiter=',')

    def work(self, ins):
        a = ins[0]
        if self.stopped or not _truthy(self.p.get('save_toggle', False)):
            return [len(a)], []
        long_mode = int(self.p.get('integration_select', 0) or 0) != 0
        every = max(1, int(float(self.p.get('short_long_time_scale', 1) or 1)))
        try:
            for v in a:
                if not np.any(v):          # V8.5: zeros = no valid calibration ("Spectrum with calibration")
                    if not getattr(self, '_zero_said', False):
                        self._zero_said = True
                        self.engine.log('RadioScope FRO csv files: not written while the spectrum is all zeros '
                                        '(no valid calibration)')
                    continue
                self._zero_said = False
                if not long_mode:
                    self._write(v)
                    self.n_long += 1
                elif self.n_long >= every - 1:
                    self._write(v)
                    self.n_long = 0
                else:
                    self.n_long += 1
        except OSError as ex:
            self.stopped = True
            self.engine.log('RadioScope FRO csv files: cannot write (%s) - writing stopped; RadioScope carries on.'
                            % ex)
        return [len(a)], []

    def start(self):
        self.stopped = False

    def stop(self):
        self.last_t = None


class PngPrintSpectrum(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.vl = int(p.get('vec_length', 4096))
        self.in_ports = [(np.dtype(np.float32), self.vl)]
        self.last = None
        self.prev = _truthy(p.get('graphprint_toggle', False))

    def on_update(self, k, v):
        if k == 'graphprint_toggle':
            now = _truthy(v)
            if now and not self.prev:
                self._save()
            self.prev = now

    def _save(self):
        if self.last is None:
            return
        try:
            import matplotlib
            matplotlib.use('Agg', force=False)
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            fc = float(self.p.get('freq', 0))
            fs = float(self.p.get('samp_rate', 1))
            fr = (fc - fs / 2 + np.arange(self.vl) * fs / self.vl) / 1e6
            fig = Figure(figsize=(10, 5))
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            ax.plot(fr, self.last, lw=0.8)
            ax.set_xlabel('Frequency (MHz)')
            ax.set_ylabel('Signal')
            ax.grid(True, alpha=0.3)
            ts = datetime.datetime.utcnow()
            ax.set_title('%s  %s UTC' % (_strval(self.p.get('graphinfo', '')), ts.strftime('%Y-%m-%d %H:%M:%S')))
            pre = _strval(self.p.get('prefix', './')) or './'
            fn = os.path.join(pre, 'spectrum_%s.png' % ts.strftime('%Y%m%d_%H%M%S'))
            os.makedirs(os.path.dirname(fn) or '.', exist_ok=True)
            fig.savefig(fn, dpi=110)
            self.engine.log('RadioScope FRO: saved %s' % fn)
        except Exception as ex:
            self.engine.log('RadioScope FRO png: %s' % ex)

    def work(self, ins):
        a = ins[0]
        if len(a):
            self.last = np.asarray(a[-1], np.float64)
        return [len(a)], []


REGISTRY = {
    'radio_astro_integration': Integration,
    'radio_astro_vector_moving_average': VectorMovingAverage,
    'radio_astro_systemp_calibration': SystempCalibration,
    'radio_astro_csv_filesink': CsvFileSink,
    'radio_astro_png_print_spectrum': PngPrintSpectrum,
}
