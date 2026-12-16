# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Standard GNU Radio blocks re-implemented with numpy/scipy for RadioScope.

Each class reproduces the behaviour of the GNU Radio block of the same id
for the parameters used in RadioScope."""
import os
import time
import threading
import numpy as np

from .engine import Block, dtype_of, sync_n, MAX_ITEMS
from .filters import window, firdes

try:
    from scipy import signal as _sig
except Exception:  # pragma: no cover
    _sig = None


def _vlen(p, key='vlen'):
    try:
        return max(1, int(p.get(key, 1)))
    except Exception:
        return 1


def _shape(dt, vlen):
    return (dt, vlen)


class _Typed(Block):
    def __init__(self, engine, name, params, nin=1, nout=1, intype=None, outtype=None, vin=None, vout=None):
        Block.__init__(self, engine, name, params)
        vl = _vlen(params)
        it = dtype_of(intype or params.get('type', 'float'))
        ot = dtype_of(outtype or params.get('type', 'float'))
        self.in_ports = [(it, vin or vl)] * nin
        self.out_ports = [(ot, vout or vl)] * nout


# --------------------------------------------------------------- arithmetic
class AddXX(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p, nin=int(p.get('num_inputs', 2)))

    def work(self, ins):
        n = sync_n(ins)
        if not n:
            return [0] * len(ins), []
        out = ins[0][:n].copy()
        for a in ins[1:]:
            out = out + a[:n]
        return [n] * len(ins), [out.astype(self.out_ports[0][0], copy=False)]


class MultiplyXX(AddXX):
    def work(self, ins):
        n = sync_n(ins)
        if not n:
            return [0] * len(ins), []
        out = ins[0][:n].copy()
        for a in ins[1:]:
            out = out * a[:n]
        return [n] * len(ins), [out.astype(self.out_ports[0][0], copy=False)]


class MultiplyConjugate(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p, nin=2, intype='complex', outtype='complex')

    def work(self, ins):
        n = sync_n(ins)
        if not n:
            return [0, 0], []
        return [n, n], [(ins[0][:n] * np.conj(ins[1][:n])).astype(np.complex64)]


class MultiplyConst(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p)
        self._set(p.get('const', 1))

    def _set(self, c):
        self.c = np.asarray(c, dtype=np.complex128 if np.iscomplexobj(c) else np.float64)

    def on_update(self, k, v):
        if k == 'const':
            self._set(v)

    def work(self, ins):
        a = ins[0]
        out = (a * self.c).astype(self.out_ports[0][0], copy=False)
        return [len(a)], [out]


class ComplexToMag2(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p, intype='complex', outtype='float')

    def work(self, ins):
        a = ins[0]
        return [len(a)], [(a.real * a.real + a.imag * a.imag).astype(np.float32)]


class ComplexToReal(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p, intype='complex', outtype='float')

    def work(self, ins):
        a = ins[0]
        return [len(a)], [a.real.astype(np.float32)]


class FloatToComplex(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p, nin=2, intype='float', outtype='complex')

    def lazy_want(self, port, ins):
        return Block.lazy_want(self, port, ins)

    def work(self, ins):
        if ins[1] is None:
            n = len(ins[0])
            return [n, 0], [ins[0][:n].astype(np.complex64)]
        n = sync_n(ins)
        if not n:
            return [0, 0], []
        return [n, n], [(ins[0][:n] + 1j * ins[1][:n]).astype(np.complex64)]


class NLog10(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p, intype='float', outtype='float')
        self.k = float(p.get('k', 0))
        self.nn = float(p.get('n', 1))

    def on_update(self, k, v):
        if k == 'k':
            self.k = float(v)
        elif k == 'n':
            self.nn = float(v)

    def work(self, ins):
        a = ins[0]
        with np.errstate(divide='ignore', invalid='ignore'):
            out = self.nn * np.log10(np.maximum(a, 1e-30)) + self.k
        return [len(a)], [out.astype(np.float32)]


# --------------------------------------------------------------- rate changers
class StreamToVector(_Typed):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        dt = dtype_of(p.get('type', 'complex'))
        self.n = int(p.get('num_items', 1))
        self.need = self.n
        vl = _vlen(p)
        self.in_ports = [(dt, vl)]
        self.out_ports = [(dt, vl * self.n)]

    def work(self, ins):
        a = ins[0]
        k = len(a) // self.n
        if not k:
            return [0], []
        return [k * self.n], [a[:k * self.n].reshape(k, -1)]


class KeepOneInN(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p)
        self.n = max(1, int(p.get('n', 1)))
        self.cnt = 0

    def on_update(self, k, v):
        if k == 'n':
            self.n = max(1, int(v))

    def work(self, ins):
        a = ins[0]
        L = len(a)
        first = (self.n - 1 - self.cnt) % self.n
        idx = np.arange(first, L, self.n)
        self.cnt = (self.cnt + L) % self.n
        return [L], [a[idx]]


class IntegrateXX(_Typed):
    """Sum of every decim consecutive items (keeps a running sum across calls)."""

    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p)
        self.d = max(1, int(p.get('decim', 1)))
        self.acc = None
        self.k = 0

    def on_update(self, k, v):
        if k == 'decim':
            self.d = max(1, int(v))
            self.acc, self.k = None, 0

    def work(self, ins):
        a = ins[0]
        L = len(a)
        d = self.d
        outs = []
        i = 0
        if self.k:
            take = min(d - self.k, L)
            self.acc = self.acc + a[:take].sum(axis=0, dtype=np.float64)
            self.k += take
            i = take
            if self.k == d:
                outs.append(self.acc[np.newaxis, ...] if a.ndim > 1 else np.array([self.acc]))
                self.acc, self.k = None, 0
        m = (L - i) // d
        if m:
            x = a[i:i + m * d]
            blk = x.reshape((m, d) + a.shape[1:]).sum(axis=1, dtype=np.float64)
            outs.append(blk)
            i += m * d
        if i < L:
            self.acc = a[i:].sum(axis=0, dtype=np.float64)
            self.k = L - i
        if not outs:
            return [L], []
        out = np.concatenate([np.asarray(o).reshape((-1,) + a.shape[1:]) for o in outs])
        return [L], [out.astype(self.out_ports[0][0], copy=False)]


class MovingAverage(_Typed):
    """scale * sum of the last `length` items, using a running sum (O(new items))."""

    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p)
        self.len = max(1, int(p.get('length', 1)))
        self.scale = float(np.real(p.get('scale', 1)))
        self.ring = None

    def on_update(self, k, v):
        if k == 'length':
            self.len = max(1, int(v))
            self.ring = None
        elif k == 'scale':
            self.scale = float(np.real(v))

    def work(self, ins):
        a = ins[0]
        L = self.len
        cplx = np.iscomplexobj(a)
        if self.ring is None:
            self.ring = np.zeros((L,) + a.shape[1:], dtype=np.complex64 if cplx else np.float32)
            self.pos = 0
            self.S = np.zeros(a.shape[1:], dtype=np.complex128 if cplx else np.float64)
            self.iters = 0
        n = len(a)
        out = np.empty((n,) + a.shape[1:], dtype=self.S.dtype)
        i = 0
        while i < n:
            m = min(n - i, L - self.pos)            # contiguous stretch of the ring
            new = a[i:i + m]
            old = self.ring[self.pos:self.pos + m]
            diff = new.astype(self.S.dtype) - old
            cs = np.cumsum(diff, axis=0)
            out[i:i + m] = self.S + cs
            self.S = self.S + cs[-1]
            self.ring[self.pos:self.pos + m] = new
            self.pos = (self.pos + m) % L
            i += m
        self.iters += n
        if self.iters > 100000 * max(1, L // 1000):      # re-sum now and then to stop drift
            self.S = self.ring.sum(axis=0, dtype=self.S.dtype)
            self.iters = 0
        return [n], [(out * self.scale).astype(self.out_ports[0][0], copy=False)]


class Delay(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p)
        self.d = int(p.get('delay', 0))
        self.fifo = None

    def on_update(self, k, v):
        if k == 'delay':
            self.d = int(v)
            self.fifo = None

    def work(self, ins):
        a = ins[0]
        if self.fifo is None:
            self.fifo = np.zeros((self.d,) + a.shape[1:], dtype=a.dtype)
        x = np.concatenate([self.fifo, a])
        out = x[:len(a)]
        self.fifo = x[len(a):]
        return [len(a)], [out]


class SinglePoleIIR(_Typed):
    def __init__(self, e, n, p):
        _Typed.__init__(self, e, n, p)
        self.alpha = float(p.get('alpha', 1.0))
        self.y = None

    def on_update(self, k, v):
        if k == 'alpha':
            self.alpha = float(v)

    def work(self, ins):
        a = ins[0].astype(np.float64)
        al = self.alpha
        if self.y is None:
            self.y = np.zeros(a.shape[1:])
        if _sig is not None:
            zi = ((1 - al) * self.y)[np.newaxis, ...]
            out, zf = _sig.lfilter([al], [1.0, -(1 - al)], a, axis=0, zi=zi)
            self.y = out[-1]
        else:
            out = np.empty_like(a)
            y = self.y
            for i in range(len(a)):
                y = y + al * (a[i] - y)
                out[i] = y
            self.y = y
        return [len(a)], [out.astype(np.float32)]


class DCBlocker(_Typed):
    """GNU Radio dc_blocker_cc / _ff (R. Yates, "DC Blocker Algorithms", 2008): the long form subtracts four
    cascaded moving averages of length D from the input delayed by 2D-2 samples; the short form subtracts two
    from the input delayed by D-1 (V5.9: was two and one, which gave a narrower notch and a passband ripple)."""

    def __init__(self, e, n, p):
        t = str(p.get('type', 'cc'))
        _Typed.__init__(self, e, n, p, intype='complex' if t == 'cc' else 'float',
                        outtype='complex' if t == 'cc' else 'float')
        self.D = max(2, int(p.get('length', 32)))
        self.long = bool(p.get('long_form', True))
        self.hist = None

    def _ma(self, x, hist):
        D = self.D
        y = np.concatenate([hist, x])
        c = np.cumsum(y, axis=0)
        c = np.concatenate([[0], c])
        return (c[D:] - c[:-D]) / D, y[-(D - 1):]

    def work(self, ins):
        a = ins[0].astype(np.complex128 if np.iscomplexobj(ins[0]) else np.float64)
        D = self.D
        nma = 4 if self.long else 2
        if self.hist is None:
            self.hist = [np.zeros(D - 1, a.dtype) for _ in range(nma)]
            self.dl = np.zeros(2 * D - 2 if self.long else D - 1, a.dtype)
        m = a
        for k in range(nma):
            m, self.hist[k] = self._ma(m, self.hist[k])
        x = np.concatenate([self.dl, a])
        delayed = x[:len(a)]
        self.dl = x[len(a):]
        out = delayed - m
        return [len(a)], [out.astype(self.out_ports[0][0])]


class FFT(_Typed):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.N = int(p.get('fft_size', 1024))
        self.fwd = bool(p.get('forward', True))
        self.shift = bool(p.get('shift', False))
        w = p.get('window', None)
        self.win = np.asarray(w, dtype=np.float64) if w is not None and len(w) else None
        dt = np.dtype(np.complex64)
        self.in_ports = [(dt, self.N)]
        self.out_ports = [(dt, self.N)]

    def on_update(self, k, v):
        if k == 'window':
            self.win = np.asarray(v, dtype=np.float64) if v is not None and len(v) else None

    def work(self, ins):
        a = ins[0]
        x = a * self.win if self.win is not None and len(self.win) == a.shape[-1] else a
        y = np.fft.fft(x, axis=-1) if self.fwd else np.fft.ifft(x, axis=-1) * x.shape[-1]
        if self.shift:
            y = np.fft.fftshift(y, axes=-1)
        return [len(a)], [y.astype(np.complex64)]


class _FIRDecim(object):
    """Decimating FIR with state, evaluated only at the kept output points."""

    def __init__(self, taps, decim, complex_in):
        self.set_taps(taps)
        self.d = max(1, int(decim))
        self.hist = None
        self.phase = 0
        self.cplx = complex_in

    def set_taps(self, taps):
        self.taps = np.asarray(taps, dtype=np.float64)
        self.rtaps = self.taps[::-1].copy()
        self.hist = None

    def __call__(self, x):
        nt = len(self.taps)
        if self.hist is None:
            self.hist = np.zeros(nt - 1, dtype=x.dtype)
        y = np.concatenate([self.hist, x])
        self.hist = y[len(y) - (nt - 1):] if nt > 1 else y[:0]
        # RadioScope V6.1: long filters (128 taps or more, e.g. the meteor and GRAVES low-pass filters with
        # 1,157-1,445 taps) are computed by FFT (overlap-add), about 5 times faster at 2.4 MS/s; the outputs
        # are the same to within rounding.
        fast = _sig is not None and nt >= 128 and hasattr(_sig, 'oaconvolve') and len(y) >= nt
        if self.d == 1 and _sig is not None:
            if fast:
                return _sig.oaconvolve(y, self.taps, mode='valid')
            return _sig.lfilter(self.taps, [1.0], y)[nt - 1:]
        d = self.d
        start = self.phase                    # first wanted output, counted from y index nt-1
        nvalid = len(y) - nt + 1
        if nvalid <= start:
            self.phase = start - max(0, nvalid)
            return y[:0]
        last = start + ((nvalid - 1 - start) // d) * d
        self.phase = last + d - nvalid
        if fast and nvalid > 4 * nt:
            return _sig.oaconvolve(y, self.taps, mode='valid')[start:last + 1:d]
        if _sig is not None and hasattr(_sig, 'upfirdn'):
            p0 = start + nt - 1               # y index of the first wanted output
            r = (-p0) % d
            yp = np.concatenate([np.zeros(r, y.dtype), y]) if r else y
            full = _sig.upfirdn(self.taps, yp, 1, d)
            j0 = (p0 + r) // d
            cnt = (last - start) // d + 1
            return full[j0:j0 + cnt]
        idx = np.arange(start, nvalid, d)
        win = np.lib.stride_tricks.sliding_window_view(y, nt)[idx]
        return win @ self.rtaps


class LowPassFilter(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        t = str(p.get('type', 'fir_filter_ccf'))
        self.cplx = t.startswith('fir_filter_c') or t.startswith('interp_fir_filter_c')
        dt = np.dtype(np.complex64 if self.cplx else np.float32)
        self.in_ports = [(dt, 1)]
        self.out_ports = [(dt, 1)]
        self._design()

    def _design(self):
        p = self.p
        taps = firdes.low_pass(float(p.get('gain', 1)), float(p.get('samp_rate', 1)),
                               float(p.get('cutoff_freq', 0.25)), float(p.get('width', 0.1)),
                               p.get('win', window.WIN_HAMMING), float(p.get('beta', 6.76)))
        self.f = _FIRDecim(taps, int(p.get('decim', 1)), self.cplx)

    def on_update(self, k, v):
        if k in ('gain', 'samp_rate', 'cutoff_freq', 'width', 'win', 'beta', 'decim'):
            self._design()

    def work(self, ins):
        a = ins[0]
        out = self.f(a.astype(np.complex128 if self.cplx else np.float64))
        return [len(a)], [out.astype(self.out_ports[0][0])]


class FreqXlatingFIR(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        t = str(p.get('type', 'ccc'))
        self.in_ports = [(np.dtype(np.complex64 if t[0] == 'c' else np.float32), 1)]
        self.out_ports = [(np.dtype(np.complex64), 1)]
        self.f = _FIRDecim(np.real(p.get('taps', [1.0])), int(p.get('decim', 1)), True)
        self.ph = 0.0

    def on_update(self, k, v):
        if k == 'taps':
            self.f.set_taps(np.real(v))
        elif k == 'decim':
            self.f.d = max(1, int(v))

    def work(self, ins):
        a = ins[0].astype(np.complex128)
        fc = float(self.p.get('center_freq', 0))
        fs = float(self.p.get('samp_rate', 1))
        if fc:
            w = -2 * np.pi * fc / fs
            ph = self.ph + w * np.arange(len(a))
            a = a * np.exp(1j * ph)
            self.ph = (self.ph + w * len(a)) % (2 * np.pi)
        return [len(ins[0])], [self.f(a).astype(np.complex64)]


class RationalResampler(Block):
    """rational_resampler_xxx (RadioScope V5.3): polyphase resampling by interpolation / decimation, with state,
    as GNU Radio's block (taps designed here when none are given)."""

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        t = str(p.get('type', 'fff'))
        self.cplx = t[0] == 'c'
        dti = np.dtype(np.complex64 if t[0] == 'c' else np.float32)
        dto = np.dtype(np.complex64 if t[1] == 'c' else np.float32)
        self.in_ports = [(dti, 1)]
        self.out_ports = [(dto, 1)]
        self._design()

    def _design(self):
        from math import gcd
        L = max(1, int(self.p.get('interp', 1)))
        M = max(1, int(self.p.get('decim', 1)))
        g = gcd(L, M)
        L, M = L // g, M // g
        self.L, self.M = L, M
        taps = self.p.get('taps', None)
        try:
            taps = list(taps) if taps is not None and not isinstance(taps, str) else []
        except TypeError:
            taps = []
        if not taps:
            if L == 1 and M == 1:
                taps = [1.0]
            else:
                k = max(L, M)
                ntaps = 24 * k + 1
                fbw = float(self.p.get('fbw', 0) or 0.4)
                fc = min(1.0, 2.0 * fbw / k)
                nn = np.arange(ntaps) - (ntaps - 1) / 2.0
                taps = L * fc * np.sinc(fc * nn) * np.kaiser(ntaps, 7.0)
        h = np.asarray(taps, dtype=np.float64)
        T = int(np.ceil(len(h) / float(L)))
        hp = np.zeros(L * T)
        hp[:len(h)] = h
        self.HpR = hp.reshape(T, L).T[:, ::-1].copy()      # row = phase, columns = oldest .. newest input
        self.T = T
        self.hist = None
        self.n_out = 0
        self.n_in = 0

    def on_update(self, k, v):
        if k in ('interp', 'decim', 'taps', 'fbw'):
            self._design()

    def work(self, ins):
        x = ins[0].astype(np.complex128 if self.cplx else np.float64)
        T, L, M = self.T, self.L, self.M
        if self.hist is None:
            self.hist = np.zeros(T - 1, dtype=x.dtype)
        buf = np.concatenate([self.hist.astype(x.dtype), x])
        g0 = self.n_in - (T - 1)                  # global input index of buf[0]
        avail = self.n_in + len(x)                # inputs known: 0 .. avail-1
        n0 = self.n_out
        n1 = (avail * L + M - 1) // M             # outputs whose newest input is < avail
        if n1 > n0:
            ns = np.arange(n0, n1, dtype=np.int64)
            j = ns * M
            b = j // L - g0                       # buf index of the newest input used
            ph = j % L
            W = np.lib.stride_tricks.sliding_window_view(buf, T)[b - (T - 1)]
            y = np.einsum('ij,ij->i', W, self.HpR[ph])
            self.n_out = n1
        else:
            y = np.zeros(0, dtype=x.dtype)
        self.n_in = avail
        self.hist = buf[len(buf) - (T - 1):] if T > 1 else buf[:0]
        if not self.cplx and self.out_ports[0][0] != np.complex64:
            y = np.real(y)
        return [len(x)], [y.astype(self.out_ports[0][0])]


# --------------------------------------------------------------- routing
class Selector(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        dt = dtype_of(p.get('type', 'float'))
        vl = _vlen(p)
        self.in_ports = [(dt, vl)] * int(p.get('num_inputs', 2))
        self.out_ports = [(dt, vl)] * int(p.get('num_outputs', 1))

    def work(self, ins):
        sel = int(self.p.get('input_index', 0))
        osel = int(self.p.get('output_index', 0))
        en = bool(self.p.get('enabled', True))
        consumed = [len(a) if a is not None else 0 for a in ins]
        outs = [None] * len(self.out_ports)
        if en and 0 <= sel < len(ins) and ins[sel] is not None and 0 <= osel < len(outs):
            outs[osel] = ins[sel]
        return consumed, outs


class Copy(Block):
    """blocks_copy (RadioScope V9.6): passes its input on while enabled; while disabled the input is taken and
    dropped, as in GNU Radio. Used as the Solar recording Start / Stop gate in front of the file sink."""

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        dt = dtype_of(p.get('type', 'float'))
        vl = _vlen(p)
        self.in_ports = [(dt, vl)]
        self.out_ports = [(dt, vl)]

    def work(self, ins):
        a = ins[0]
        n = len(a) if a is not None else 0
        if not n:
            return [0], [None]
        en = self.p.get('enabled', True)
        if isinstance(en, str):
            en = en.strip().lower() not in ('false', '0', '')
        return [n], [a if en else None]


class NullSink(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.in_ports = [(dtype_of(p.get('type', 'float')), _vlen(p))] * int(p.get('num_inputs', 1))

    def work(self, ins):
        return [len(a) if a is not None else 0 for a in ins], []


class NullSource(Block):
    lazy = True

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.dt = dtype_of(p.get('type', 'float'))
        self.vl = _vlen(p)
        self.out_ports = [(self.dt, self.vl)] * int(p.get('num_outputs', 1))

    def generate(self, n):
        return np.zeros((n, self.vl) if self.vl > 1 else n, dtype=self.dt)


class SigSource(Block):
    lazy = True

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.cplx = str(p.get('type', 'complex')) == 'complex'
        self.out_ports = [(np.dtype(np.complex64 if self.cplx else np.float32), 1)]
        self.ph = float(p.get('phase', 0))

    def generate(self, n):
        p = self.p
        fs = float(p.get('samp_rate', 1))
        f = float(p.get('freq', 0))
        amp = float(p.get('amp', 1))
        off = p.get('offset', 0)
        wf = int(p.get('waveform', 102))
        w = 2 * np.pi * f / fs
        ph = self.ph + w * np.arange(n)
        self.ph = (self.ph + w * n) % (2 * np.pi)
        if wf == 100:       # constant
            y = np.full(n, amp, dtype=np.complex128)
        elif wf == 103:     # square
            y = amp * ((np.mod(ph, 2 * np.pi) < np.pi).astype(float))
        else:               # cos (102) / sin (101)
            y = amp * (np.exp(1j * ph) if self.cplx else (np.cos(ph) if wf != 101 else np.sin(ph)))
        y = y + off
        return y.astype(self.out_ports[0][0])


class VectorSource(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.dt = dtype_of(p.get('type', 'float'))
        self.vl = _vlen(p)
        self.out_ports = [(self.dt, self.vl)]
        self.vec = np.asarray(p.get('vector', (0,)), dtype=self.dt).ravel()
        self.repeat = bool(p.get('repeat', False))
        self.lazy = self.repeat
        self.one_shot = not self.repeat
        self.pos = 0

    def _shape(self, a):
        return a.reshape(-1, self.vl) if self.vl > 1 else a

    def generate_once(self):
        return [self._shape(self.vec)]

    def generate(self, n):
        L = len(self.vec) // self.vl or 1
        idx = (self.pos + np.arange(n)) % L
        self.pos = (self.pos + n) % L
        return self._shape(self.vec.reshape(L, -1)[idx].ravel())


class Throttle(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        dt = dtype_of(p.get('type', 'float'))
        self.in_ports = [(dt, _vlen(p))]
        self.out_ports = [(dt, _vlen(p))]
        self.t0 = None
        self.count = 0

    def _allowed(self):
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        rate = float(self.p.get('samples_per_second', 1000))
        allow = int((now - self.t0) * rate) - self.count
        if allow > rate * 2:      # do not burst after a stall
            self.t0 = now - 0.0
            self.count = 0
            allow = 0
        return max(0, min(allow, MAX_ITEMS))

    def lazy_want(self, port, ins):
        return self._allowed()

    def work(self, ins):
        a = ins[0]
        n = min(len(a), self._allowed())
        self.count += n
        return [n], [a[:n]]


class FileSink(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.in_ports = [(dtype_of(p.get('type', 'float')), _vlen(p))]
        self.fh = None
        self.opened = None                       # V7.1: file name already opened in this session

    def _open(self):
        fn = str(self.p.get('file', ''))
        if not fn:
            return
        try:
            # V7.1: after Stop and Start the same file is continued (it was left closed: "write to closed file")
            self.fh = open(fn, 'ab' if self.p.get('append', False) or self.opened == fn else 'wb')
            self.opened = fn
        except Exception as e:
            self.engine.log('RadioScope: cannot open %s: %s' % (fn, e))
            self.fh = False

    def on_update(self, k, v):
        if k == 'file':
            if self.fh:
                self.fh.close()
            self.fh = None

    def work(self, ins):
        a = ins[0]
        if self.fh is None:
            self._open()
        if self.fh:
            self.fh.write(np.ascontiguousarray(a).tobytes())
            if self.p.get('unbuffered', False):
                self.fh.flush()
        return [len(a)], []

    def stop(self):
        if self.fh:
            self.fh.close()
        self.fh = None


class MsgPairToVar(Block):
    def __init__(self, e, n, p, setter):
        Block.__init__(self, e, n, p)
        self.setter = setter
        self.msg_handlers['inpair'] = self._h

    def _h(self, msg):
        import pmt
        try:
            v = pmt.to_python(pmt.cdr(msg)) if pmt.is_pair(msg) else pmt.to_python(msg)
        except Exception:
            return
        self.setter(v)


# --------------------------------------------------------------- audio (sound card)
class AudioSource(Block):
    paced = True

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.nch = int(p.get('num_outputs', 1))
        self.out_ports = [(np.dtype(np.float32), 1)] * self.nch
        self.stream = None

    def start(self):
        try:
            import sounddevice as sd
        except Exception as ex:
            self.engine.log('RadioScope: sound card input unavailable (%s); SID tab gets no data' % ex)
            return
        dev = self.p.get('device_name', '') or None
        rate = int(float(self.p.get('samp_rate', 48000)))

        def cb(indata, frames, t, status):
            for c in range(self.nch):
                self.push(c, indata[:, min(c, indata.shape[1] - 1)].astype(np.float32).copy())
        try:
            self.stream = sd.InputStream(device=dev, channels=self.nch, samplerate=rate,
                                         dtype='float32', blocksize=max(256, rate // 20), callback=cb)
            self.stream.start()
        except Exception as ex:
            self.engine.log('RadioScope: could not open sound card input at %d Hz (%s)' % (rate, ex))
            self.stream = None
            # RadioScope V6.8: say so on screen - before, the SID tab just stayed empty
            hint = ''
            try:
                info = sd.query_devices(dev, 'input')
                hint = (' The sound card "%s" reports a default rate of %d Hz.'
                        % (info.get('name', ''), int(info.get('default_samplerate', 0))))
            except Exception:
                pass
            try:
                self.engine.ui_error('Sound card input',
                                     'The sound card input could not be opened at %d Hz (%s).%s\n\nThe SID tab '
                                     'needs a sound card that records at this rate. Choose a card that does, or set '
                                     'the variable sid_rate in RadioScope.grc to a rate the card offers (for example '
                                     '96000 or 48000; transmitters above half that rate are then out of reach). The '
                                     'rest of RadioScope keeps running.' % (rate, ex, hint))
            except Exception:
                pass

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass


class AudioSink(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.nch = int(p.get('num_inputs', 1))
        self.in_ports = [(np.dtype(np.float32), 1)] * self.nch
        self.stream = None
        self.q = []
        self.qlen = 0
        self.lock = threading.Lock()
        self.failed = False

    def start(self):
        try:
            import sounddevice as sd
        except Exception as ex:
            self.engine.log('RadioScope: sound card output unavailable (%s)' % ex)
            self.failed = True
            return
        rate = int(float(self.p.get('samp_rate', 48000)))
        dev = self.p.get('device_name', '') or None

        def cb(outdata, frames, t, status):
            with self.lock:
                buf = np.concatenate(self.q) if self.q else np.zeros((0, self.nch), np.float32)
                take = buf[:frames]
                rest = buf[frames:]
                self.q = [rest] if len(rest) else []
                self.qlen = len(rest)
            outdata[:len(take)] = take
            outdata[len(take):] = 0
        try:
            self.stream = sd.OutputStream(device=dev, channels=self.nch, samplerate=rate,
                                          dtype='float32', blocksize=max(256, rate // 20), callback=cb)
            self.stream.start()
            self.rate = rate
        except Exception as ex:
            self.engine.log('RadioScope: could not open sound card output (%s)' % ex)
            self.failed = True

    def work(self, ins):
        n = sync_n(ins)
        if not n:
            return [0] * len(ins), []
        if self.stream is not None:
            frame = np.stack([a[:n] for a in ins], axis=1).astype(np.float32)
            with self.lock:
                if self.qlen < getattr(self, 'rate', 48000):     # keep at most ~1 s queued
                    self.q.append(np.clip(frame, -1, 1))
                    self.qlen += n
        return [n] * len(ins), []

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass


# --------------------------------------------------------------- ZeroMQ messages
class ZmqPullMsgSource(Block):
    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.th = None
        self.ev = None

    def start(self):
        # V7.7: each run has its own stop event, and a new run waits for the previous thread (which closes its
        # socket) to end, so two threads never share or compete for the port after a quick Stop and Start
        try:
            import zmq
        except Exception:
            self.engine.log('RadioScope: pyzmq not installed - ZeroMQ command port %s disabled'
                            % self.p.get('address'))
            return
        if self.th is not None and self.th.is_alive():
            self.stop()
            if self.th is not None and self.th.is_alive():
                self.engine.log('RadioScope: ZeroMQ %s still closing - command port not restarted'
                                % self.p.get('address'))
                return
        ev = self.ev = threading.Event()

        def loop():
            import pmt
            ctx = zmq.Context.instance()
            s = ctx.socket(zmq.PULL)
            addr = str(self.p.get('address', 'tcp://127.0.0.1:5557'))
            try:
                if self.p.get('bind', False):
                    s.bind(addr)
                else:
                    s.connect(addr)
            except Exception as ex:
                self.engine.log('RadioScope: ZeroMQ %s: %s' % (addr, ex))
                s.close(0)                       # V8.4: the socket is closed when the port cannot be used
                return
            s.setsockopt(zmq.RCVTIMEO, int(self.p.get('timeout', 100)))
            while not ev.is_set():
                try:
                    data = s.recv()
                except zmq.Again:
                    continue
                except Exception:
                    break
                try:
                    msg = pmt.deserialize_str(data)
                except Exception:
                    continue
                if ev.is_set():
                    break
                with self.engine.lock:
                    self.publish('out', msg)
            s.close(0)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()

    def stop(self):
        if self.ev is not None:
            self.ev.set()
        th = self.th
        if th is not None and th is not threading.current_thread():
            th.join(1.0)                         # the receive timeout is 0.1 s
            if not th.is_alive():
                self.th = None


class ZmqPushSink(Block):
    """zeromq_push_sink (RadioScope V5.4): sends each batch of items as one ZeroMQ message of raw bytes,
    as GNU Radio's block does without tags, so the FRO client receives the raw (5556) and spectrum (5558)
    streams in the Standalone version too. Messages that cannot be sent at once are dropped rather than
    holding up the rest of RadioScope."""

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.in_ports = [(dtype_of(p.get('type', 'float')), _vlen(p))]
        self.sock = None
        self.zmq = None
        self.dropped = 0

    def start(self):
        try:
            import zmq
        except Exception:
            self.engine.log('RadioScope: pyzmq not installed - ZeroMQ data port %s disabled' % self.p.get('address'))
            return
        self.zmq = zmq
        addr = str(self.p.get('address', 'tcp://127.0.0.1:5556'))
        try:
            s = zmq.Context.instance().socket(zmq.PUSH)
            hwm = int(self.p.get('hwm', -1))
            if hwm >= 0:
                s.setsockopt(zmq.SNDHWM, hwm)
            s.setsockopt(zmq.LINGER, 0)
            if self.p.get('bind', True):
                s.bind(addr)
            else:
                s.connect(addr)
            self.sock = s
        except Exception as ex:
            self.engine.log('RadioScope: ZeroMQ %s: %s' % (addr, ex))

    def work(self, ins):
        a = ins[0]
        n = len(a) if a is not None else 0
        if n and self.sock is not None:
            try:
                self.sock.send(np.ascontiguousarray(a, dtype=self.in_ports[0][0]).tobytes(), self.zmq.NOBLOCK)
            except Exception:
                self.dropped += 1         # no client connected / client too slow
        return [n], []

    def stop(self):
        if self.sock is not None:
            try:
                self.sock.close(0)
            except Exception:
                pass
            self.sock = None


REGISTRY = {
    'blocks_add_xx': AddXX,
    'blocks_multiply_xx': MultiplyXX,
    'blocks_multiply_conjugate_cc': MultiplyConjugate,
    'blocks_multiply_const_vxx': MultiplyConst,
    'blocks_multiply_const_xx': MultiplyConst,
    'blocks_complex_to_mag_squared': ComplexToMag2,
    'blocks_complex_to_real': ComplexToReal,
    'blocks_float_to_complex': FloatToComplex,
    'blocks_nlog10_ff': NLog10,
    'blocks_stream_to_vector': StreamToVector,
    'blocks_keep_one_in_n': KeepOneInN,
    'blocks_integrate_xx': IntegrateXX,
    'blocks_moving_average_xx': MovingAverage,
    'blocks_delay': Delay,
    'single_pole_iir_filter_xx': SinglePoleIIR,
    'dc_blocker_xx': DCBlocker,
    'fft_vxx': FFT,
    'low_pass_filter': LowPassFilter,
    'freq_xlating_fir_filter_xxx': FreqXlatingFIR,
    'rational_resampler_xxx': RationalResampler,
    'blocks_selector': Selector,
    'blocks_copy': Copy,
    'blocks_null_sink': NullSink,
    'blocks_null_source': NullSource,
    'analog_sig_source_x': SigSource,
    'blocks_vector_source_x': VectorSource,
    'blocks_throttle': Throttle,
    'blocks_throttle2': Throttle,
    'blocks_file_sink': FileSink,
    'audio_source': AudioSource,
    'audio_sink': AudioSink,
    'zeromq_pull_msg_source': ZmqPullMsgSource,
    'zeromq_push_sink': ZmqPushSink,
}
