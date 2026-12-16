# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""firdes / window stand-ins (GNU Radio filter design), numpy only."""
import math
import numpy as np


class _Window(object):
    WIN_HAMMING = 0
    WIN_HANN = 1
    WIN_HANNING = 1
    WIN_BLACKMAN = 2
    WIN_RECTANGULAR = 3
    WIN_KAISER = 4
    WIN_BLACKMAN_hARRIS = 5
    WIN_BLACKMAN_HARRIS = 5
    WIN_BARTLETT = 6
    WIN_FLATTOP = 7
    WIN_NUTTALL = 8
    WIN_NUTTALL_CFD = 8
    WIN_WELCH = 9
    WIN_PARZEN = 10
    WIN_EXPONENTIAL = 11
    WIN_RIEMANN = 12
    WIN_GAUSSIAN = 13
    WIN_TUKEY = 14

    @staticmethod
    def blackmanharris(n, atten=92):
        n = int(n)
        k = np.arange(n)
        a = (0.35875, 0.48829, 0.14128, 0.01168)
        if n == 1:
            return np.ones(1)
        x = 2 * np.pi * k / (n - 1)
        return a[0] - a[1] * np.cos(x) + a[2] * np.cos(2 * x) - a[3] * np.cos(3 * x)

    blackman_harris = blackmanharris

    @staticmethod
    def hamming(n):
        return np.hamming(int(n))

    @staticmethod
    def hann(n):
        return np.hanning(int(n))

    hanning = hann

    @staticmethod
    def blackman(n):
        return np.blackman(int(n))

    @staticmethod
    def rectangular(n):
        return np.ones(int(n))

    @staticmethod
    def kaiser(n, beta=6.76):
        return np.kaiser(int(n), beta)

    @staticmethod
    def bartlett(n):
        return np.bartlett(int(n))

    @staticmethod
    def flattop(n):
        n = int(n)
        k = np.arange(n)
        x = 2 * np.pi * k / max(1, n - 1)
        return (1 - 1.93 * np.cos(x) + 1.29 * np.cos(2 * x) - 0.388 * np.cos(3 * x) + 0.028 * np.cos(4 * x))

    @staticmethod
    def nuttall(n):
        n = int(n)
        k = np.arange(n)
        x = 2 * np.pi * k / max(1, n - 1)
        return 0.3635819 - 0.4891775 * np.cos(x) + 0.1365995 * np.cos(2 * x) - 0.0106411 * np.cos(3 * x)

    @classmethod
    def build(cls, wtype, n, beta=6.76):
        f = {cls.WIN_HAMMING: cls.hamming, cls.WIN_HANN: cls.hann, cls.WIN_BLACKMAN: cls.blackman,
             cls.WIN_RECTANGULAR: cls.rectangular, cls.WIN_BLACKMAN_hARRIS: cls.blackmanharris,
             cls.WIN_BARTLETT: cls.bartlett, cls.WIN_FLATTOP: cls.flattop, cls.WIN_NUTTALL: cls.nuttall}
        if wtype == cls.WIN_KAISER:
            return cls.kaiser(n, beta)
        return f.get(wtype, cls.hamming)(n)

    @classmethod
    def max_attenuation(cls, wtype, beta=6.76):
        return {cls.WIN_HAMMING: 53.0, cls.WIN_HANN: 44.0, cls.WIN_BLACKMAN: 74.0,
                cls.WIN_RECTANGULAR: 21.0, cls.WIN_BLACKMAN_hARRIS: 92.0, cls.WIN_BARTLETT: 27.0,
                cls.WIN_FLATTOP: 93.0, cls.WIN_NUTTALL: 114.0}.get(
                    wtype, beta / 0.1102 + 8.7 if wtype == cls.WIN_KAISER else 53.0)


window = _Window


class _Firdes(object):
    WIN_HAMMING = window.WIN_HAMMING
    WIN_HANN = window.WIN_HANN
    WIN_BLACKMAN = window.WIN_BLACKMAN
    WIN_RECTANGULAR = window.WIN_RECTANGULAR
    WIN_KAISER = window.WIN_KAISER
    WIN_BLACKMAN_hARRIS = window.WIN_BLACKMAN_hARRIS

    @staticmethod
    def _ntaps(fs, tw, wtype, beta):
        a = window.max_attenuation(wtype, beta)
        n = int(a * fs / (22.0 * tw))
        if n % 2 == 0:
            n += 1
        return max(n, 3)

    @classmethod
    def low_pass(cls, gain, sampling_freq, cutoff_freq, transition_width,
                 window_type=window.WIN_HAMMING, beta=6.76):
        n = cls._ntaps(sampling_freq, transition_width, window_type, beta)
        w = window.build(window_type, n, beta)
        m = (n - 1) / 2.0
        fwt0 = 2 * np.pi * cutoff_freq / sampling_freq
        k = np.arange(n) - m
        with np.errstate(divide='ignore', invalid='ignore'):
            h = np.where(k == 0, fwt0 / np.pi, np.sin(k * fwt0) / (np.pi * k))
        h = h * w
        return list(h * (gain / np.sum(h)))

    low_pass_2 = low_pass

    @classmethod
    def high_pass(cls, gain, sampling_freq, cutoff_freq, transition_width,
                  window_type=window.WIN_HAMMING, beta=6.76):
        lp = np.array(cls.low_pass(1.0, sampling_freq, cutoff_freq, transition_width, window_type, beta))
        hp = -lp
        hp[len(hp) // 2] += 1.0
        return list(hp * gain)

    @classmethod
    def band_pass(cls, gain, sampling_freq, low_cutoff, high_cutoff, transition_width,
                  window_type=window.WIN_HAMMING, beta=6.76):
        hi = np.array(cls.low_pass(1.0, sampling_freq, high_cutoff, transition_width, window_type, beta))
        lo = np.array(cls.low_pass(1.0, sampling_freq, low_cutoff, transition_width, window_type, beta))
        n = min(len(hi), len(lo))
        bp = hi[:n] - lo[:n]
        k = np.arange(n) - (n - 1) / 2.0
        fc = 2 * np.pi * 0.5 * (low_cutoff + high_cutoff) / sampling_freq
        g = np.abs(np.sum(bp * np.exp(-1j * fc * k)))
        return list(bp * (gain / (g if g else 1)))


firdes = _Firdes
