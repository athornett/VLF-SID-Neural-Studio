# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""RadioScope V9.5: direct receiver drivers for the RTL-SDR, the Airspy and the LimeSDR.

They talk to each receiver's own library - librtlsdr, libairspy and LimeSuite - the way the gr-osmosdr
(RTL-SDR, Airspy) and gr-limesdr (LimeSDR) blocks of GNU Radio do, instead of going through SoapySDR. On
some Windows PCs SoapySDR could list these receivers but not open them ("SoapySDR::Device::make() no match"),
while the same receivers worked in GNU Radio, SDR# and SDRangel.

Each driver offers the part of the SoapySDR Python device API that RadioScope uses (sample rate, frequency,
gain, antenna, bandwidth, settings, streams), so that the SoapySDR stand-in in grlite/compat/SoapySDR.py can
hand them to every part of RadioScope - the single-receiver sections, the Interferometer, the Oscilloscope &
VNA and two receivers with a shared clock - without changing those parts.

Listing receivers does not open them (an RTL-SDR's serial number is read only when two or more are plugged
in, an Airspy's only when two or more are plugged in), so that a receiver is never held by the listing.

The libraries come with RadioScope's Python: rtl-sdr (librtlsdr), airspy (libairspy) and limesuite
(LimeSuite), installed by the installer with the SoapySDR modules that depend on them.
"""
import os
import sys
import time
import ctypes
import ctypes.util
import threading
import collections

import numpy as np

# SoapySDR constants (the same values as SoapySDR's own)
SOAPY_SDR_TX, SOAPY_SDR_RX = 0, 1
SOAPY_SDR_TIMEOUT, SOAPY_SDR_STREAM_ERROR, SOAPY_SDR_OVERFLOW = -1, -2, -4
DEBUG = os.environ.get('RADIOSCOPE_SDR_DEBUG', '') == '1'


def _log(*a):
    if DEBUG:
        print('[direct_sdr]', *a)


# ------------------------------------------------------------------ library loading
def _lib_dirs():
    out = []
    for base in (sys.prefix, os.environ.get('CONDA_PREFIX', '')):
        if base:
            out += [os.path.join(base, 'Library', 'bin'), os.path.join(base, 'lib'), os.path.join(base, 'bin')]
    return [d for d in out if os.path.isdir(d)]


_LIBS = {}


def load_lib(key):
    """Loads a receiver library from RadioScope's own Python first. Returns (lib, path) or (None, reason)."""
    if key in _LIBS:
        return _LIBS[key]
    names = {'rtlsdr': ['rtlsdr.dll', 'librtlsdr.dll', 'librtlsdr.so.0', 'librtlsdr.so', 'librtlsdr.dylib',
                        'librtlsdr.0.dylib'],
             'airspy': ['airspy.dll', 'libairspy.dll', 'libairspy.so.0', 'libairspy.so', 'libairspy.dylib',
                        'libairspy.0.dylib'],
             'lime': ['LimeSuite.dll', 'libLimeSuite.dll', 'libLimeSuite.so', 'libLimeSuite.dylib']}[key]
    find = {'rtlsdr': 'rtlsdr', 'airspy': 'airspy', 'lime': 'LimeSuite'}[key]
    errors = []
    for d in _lib_dirs():
        if sys.platform.startswith('win'):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
        for n in names:
            p = os.path.join(d, n)
            if not os.path.exists(p):
                # versioned names on Linux, e.g. libLimeSuite.so.23.11-1
                if not sys.platform.startswith('win'):
                    try:
                        cand = [f for f in os.listdir(d) if f.startswith(n.split('.so')[0] + '.so')]
                    except Exception:
                        cand = []
                    if cand:
                        p = os.path.join(d, sorted(cand)[0])
                    else:
                        continue
                else:
                    continue
            try:
                lib = ctypes.CDLL(p)
                _LIBS[key] = (lib, p)
                return _LIBS[key]
            except Exception as e:
                errors.append('%s: %s' % (p, e))
    p = ctypes.util.find_library(find)
    if p:
        try:
            lib = ctypes.CDLL(p)
            _LIBS[key] = (lib, p)
            return _LIBS[key]
        except Exception as e:
            errors.append('%s: %s' % (p, e))
    _LIBS[key] = (None, '; '.join(errors) or 'library not found')
    return _LIBS[key]


def available():
    """{driver: (True/False, library path or reason)} for the three direct drivers."""
    out = {}
    for drv, key in (('rtlsdr', 'rtlsdr'), ('airspy', 'airspy'), ('lime', 'lime')):
        lib, info = load_lib(key)
        out[drv] = (lib is not None, info)
    return out


# ------------------------------------------------------------------ small SoapySDR-like helper objects
class Range(object):
    def __init__(self, lo, hi, step=0.0):
        self._lo, self._hi, self._st = float(lo), float(hi), float(step)

    def minimum(self):
        return self._lo

    def maximum(self):
        return self._hi

    def step(self):
        return self._st

    def __repr__(self):
        return '%g..%g' % (self._lo, self._hi)


class ArgInfo(object):
    def __init__(self, key, desc='', value='false'):
        self.key, self.name, self.description, self.value = key, key, desc, value


class StreamResult(object):
    def __init__(self, ret, flags=0, timeNs=0):
        self.ret, self.flags, self.timeNs = int(ret), int(flags), int(timeNs)

    def __repr__(self):
        return 'StreamResult(ret=%d)' % self.ret


def _truth(v):
    return str(v).strip().lower() in ('1', 'true', 'yes', 'on')


class _Ring(object):
    """Sample buffer filled by a receiver thread or callback and emptied by readStream."""

    def __init__(self, max_samples):
        self.q = collections.deque()
        self.n = 0
        self.max = int(max_samples)
        self.cv = threading.Condition()
        self.overflow = False

    def put(self, arr):
        with self.cv:
            self.q.append(arr)
            self.n += len(arr)
            while self.n > self.max and len(self.q) > 1:
                self.n -= len(self.q.popleft())
                self.overflow = True
            self.cv.notify()

    def get(self, out, timeout):
        """Copies up to len(out) samples into out. Returns the count, 0 on timeout, -4 once after an overflow."""
        end = time.time() + timeout
        with self.cv:
            while self.n == 0:
                left = end - time.time()
                if left <= 0:
                    return 0
                self.cv.wait(left)
            if self.overflow:
                self.overflow = False
                return SOAPY_SDR_OVERFLOW
            got = 0
            want = len(out)
            while got < want and self.q:
                a = self.q[0]
                k = min(len(a), want - got)
                out[got:got + k] = a[:k]
                got += k
                if k == len(a):
                    self.q.popleft()
                else:
                    self.q[0] = a[k:]
                self.n -= k
            return got

    def clear(self):
        with self.cv:
            self.q.clear()
            self.n = 0
            self.overflow = False


class _Base(object):
    """Common SoapySDR-style methods. Subclasses fill in the hardware calls."""
    driver = ''
    nch = 1

    def __init__(self):
        self._closed = False
        self._settings = {}

    # identification
    def getDriverKey(self):
        return self.driver

    def getHardwareKey(self):
        return self.hardware

    def getHardwareInfo(self):
        return {'driver': self.driver, 'origin': 'RadioScope direct driver (%s)' % self.libpath}

    def getNumChannels(self, direction=SOAPY_SDR_RX):
        return self.nch if direction == SOAPY_SDR_RX else 0

    def getFullDuplex(self, direction=SOAPY_SDR_RX, ch=0):
        return False

    # settings
    def getSettingInfo(self, *a):
        return [ArgInfo(k) for k in self.setting_keys]

    def readSetting(self, *a):
        key = a[-1]
        return self._settings.get(key, '')

    def writeSetting(self, *a):
        key, value = a[-2], a[-1]
        self._settings[key] = str(value)
        self._apply_setting(key, str(value))

    def _apply_setting(self, key, value):
        pass

    # clocks: the direct drivers use the receiver's own clock
    def listClockSources(self):
        return ['internal']

    def setClockSource(self, name):
        if str(name).lower() not in ('internal', ''):
            raise RuntimeError('%s direct driver: only the internal clock can be chosen' % self.driver)

    def getClockSource(self):
        return 'internal'

    def listTimeSources(self):
        return []

    # gains
    def getGainMode(self, direction=SOAPY_SDR_RX, ch=0):
        return getattr(self, '_agc', False)

    def hasGainMode(self, direction=SOAPY_SDR_RX, ch=0):
        return True

    # DC offset and corrections: not offered by these libraries
    def setDCOffsetMode(self, *a):
        pass

    def hasDCOffsetMode(self, *a):
        return False

    def getStreamMTU(self, stream):
        return 16384

    def getSampleRateRange(self, direction=SOAPY_SDR_RX, ch=0):
        r = self.listSampleRates(direction, ch)
        return [Range(min(r), max(r))] if r else []

    def getBandwidthRange(self, direction=SOAPY_SDR_RX, ch=0):
        return []

    def listBandwidths(self, direction=SOAPY_SDR_RX, ch=0):
        return []

    def getBandwidth(self, direction=SOAPY_SDR_RX, ch=0):
        return getattr(self, '_bw', 0.0)

    def setBandwidth(self, direction, ch, bw):
        self._bw = float(bw)

    def getFrequencyCorrection(self, direction=SOAPY_SDR_RX, ch=0):
        return getattr(self, '_ppm', 0.0)

    def listFrequencies(self, direction=SOAPY_SDR_RX, ch=0):
        return ['RF']

    def getFrequencyRange(self, direction=SOAPY_SDR_RX, ch=0, *a):
        return [Range(*self.freq_range)]

    def unmake(self):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ------------------------------------------------------------------ RTL-SDR (librtlsdr)
_RTL_RATES = [250000.0, 1024000.0, 1536000.0, 1792000.0, 1920000.0, 2048000.0, 2160000.0, 2400000.0,
              2560000.0, 2880000.0, 3200000.0]


def _rtl_lib():
    lib, info = load_lib('rtlsdr')
    if lib is None:
        return None
    if not getattr(lib, '_rs_typed', False):
        vp = ctypes.c_void_p
        lib.rtlsdr_get_device_count.restype = ctypes.c_uint32
        lib.rtlsdr_get_device_name.restype = ctypes.c_char_p
        lib.rtlsdr_get_device_name.argtypes = [ctypes.c_uint32]
        lib.rtlsdr_get_device_usb_strings.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p,
                                                      ctypes.c_char_p]
        lib.rtlsdr_get_index_by_serial.argtypes = [ctypes.c_char_p]
        lib.rtlsdr_open.argtypes = [ctypes.POINTER(vp), ctypes.c_uint32]
        for f, at in (('rtlsdr_close', [vp]), ('rtlsdr_set_sample_rate', [vp, ctypes.c_uint32]),
                      ('rtlsdr_get_sample_rate', [vp]), ('rtlsdr_set_center_freq', [vp, ctypes.c_uint32]),
                      ('rtlsdr_get_center_freq', [vp]), ('rtlsdr_set_freq_correction', [vp, ctypes.c_int]),
                      ('rtlsdr_get_tuner_gains', [vp, ctypes.POINTER(ctypes.c_int)]),
                      ('rtlsdr_set_tuner_gain', [vp, ctypes.c_int]), ('rtlsdr_get_tuner_gain', [vp]),
                      ('rtlsdr_set_tuner_gain_mode', [vp, ctypes.c_int]), ('rtlsdr_set_agc_mode', [vp, ctypes.c_int]),
                      ('rtlsdr_set_direct_sampling', [vp, ctypes.c_int]),
                      ('rtlsdr_set_offset_tuning', [vp, ctypes.c_int]), ('rtlsdr_reset_buffer', [vp]),
                      ('rtlsdr_read_sync', [vp, vp, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]),
                      ('rtlsdr_get_tuner_type', [vp])):
            getattr(lib, f).argtypes = at
        lib.rtlsdr_get_sample_rate.restype = ctypes.c_uint32
        lib.rtlsdr_get_center_freq.restype = ctypes.c_uint32
        for f, at in (('rtlsdr_set_bias_tee', [vp, ctypes.c_int]), ('rtlsdr_set_tuner_bandwidth',
                                                                     [vp, ctypes.c_uint32])):
            if hasattr(lib, f):
                getattr(lib, f).argtypes = at
        lib._rs_typed = True
    return lib


def rtl_enumerate():
    lib = _rtl_lib()
    if lib is None:
        return []
    n = int(lib.rtlsdr_get_device_count())
    out = []
    for i in range(n):
        name = (lib.rtlsdr_get_device_name(i) or b'RTL-SDR').decode('utf-8', 'replace')
        d = {'driver': 'rtlsdr', 'index': str(i), 'label': '%s :: %d' % (name, i), 'product': name}
        if n > 1:   # only then is the serial needed to tell them apart (reading it opens the dongle briefly)
            m, p, s = (ctypes.create_string_buffer(256) for _ in range(3))
            if lib.rtlsdr_get_device_usb_strings(i, m, p, s) == 0:
                d['serial'] = s.value.decode('utf-8', 'replace')
                d['manufacturer'] = m.value.decode('utf-8', 'replace')
                d['label'] = '%s :: %s' % (name, d['serial'])
        out.append(d)
    return out


class RtlDevice(_Base):
    driver = 'rtlsdr'
    setting_keys = ['biastee', 'direct_samp', 'offset_tune', 'digital_agc']
    freq_range = (24e6, 1766e6)

    def __init__(self, args):
        _Base.__init__(self)
        self.lib = lib = _rtl_lib()
        if lib is None:
            raise RuntimeError('RTL-SDR direct driver: librtlsdr not found (%s)' % load_lib('rtlsdr')[1])
        self.libpath = load_lib('rtlsdr')[1]
        idx = 0
        if args.get('serial'):
            idx = int(lib.rtlsdr_get_index_by_serial(args['serial'].encode()))
            if idx < 0:
                raise RuntimeError('no RTL-SDR with serial number %s is plugged in' % args['serial'])
        else:
            for k in ('index', 'rtl'):
                if str(args.get(k, '')).strip().isdigit():
                    idx = int(args[k])
                    break
        n = int(lib.rtlsdr_get_device_count())
        if idx >= n:
            raise RuntimeError('RTL-SDR number %d asked for, but %d is plugged in' % (idx, n))
        self.dev = ctypes.c_void_p()
        r = lib.rtlsdr_open(ctypes.byref(self.dev), idx)
        if r != 0 or not self.dev:
            raise RuntimeError('the RTL-SDR could not be opened (librtlsdr error %d). It is usually in use by '
                               'another program, or has no WinUSB driver (Zadig).' % r)
        self.hardware = (lib.rtlsdr_get_device_name(idx) or b'RTL-SDR').decode('utf-8', 'replace')
        self.gains = []
        cnt = lib.rtlsdr_get_tuner_gains(self.dev, None)
        if cnt > 0:
            arr = (ctypes.c_int * cnt)()
            lib.rtlsdr_get_tuner_gains(self.dev, arr)
            self.gains = [g / 10.0 for g in arr]
        self._agc = False
        self._gain = 0.0
        self._ppm = 0.0
        self._rate = 2.4e6
        lib.rtlsdr_set_sample_rate(self.dev, int(self._rate))
        lib.rtlsdr_set_tuner_gain_mode(self.dev, 1)
        self.ring = None
        self.thread = None
        self.running = False
        for k in ('biastee', 'bias', 'direct_samp', 'offset_tune', 'digital_agc'):
            if k in args:
                self.writeSetting('biastee' if k == 'bias' else k, args[k])
        _log('RTL-SDR opened:', self.hardware)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop()
        try:
            self.lib.rtlsdr_close(self.dev)
        except Exception:
            pass

    def _apply_setting(self, key, value):
        lib, on = self.lib, int(_truth(value) or (value.isdigit() and int(value) or 0))
        if key in ('biastee', 'bias'):
            if hasattr(lib, 'rtlsdr_set_bias_tee'):
                lib.rtlsdr_set_bias_tee(self.dev, 1 if _truth(value) else 0)
        elif key == 'direct_samp':
            lib.rtlsdr_set_direct_sampling(self.dev, int(value) if value.isdigit() else on)
        elif key == 'offset_tune':
            lib.rtlsdr_set_offset_tuning(self.dev, 1 if _truth(value) else 0)
        elif key == 'digital_agc':
            lib.rtlsdr_set_agc_mode(self.dev, 1 if _truth(value) else 0)

    def listSampleRates(self, direction=SOAPY_SDR_RX, ch=0):
        return list(_RTL_RATES)

    def getSampleRateRange(self, direction=SOAPY_SDR_RX, ch=0):
        return [Range(225001, 300000), Range(900001, 3200000)]

    def setSampleRate(self, direction, ch, rate):
        r = self.lib.rtlsdr_set_sample_rate(self.dev, int(round(float(rate))))
        if r != 0:
            raise RuntimeError('the RTL-SDR cannot use %g S/s' % float(rate))
        self._rate = float(self.lib.rtlsdr_get_sample_rate(self.dev) or rate)

    def getSampleRate(self, direction=SOAPY_SDR_RX, ch=0):
        return self._rate

    def setFrequency(self, direction, ch, *a):
        if len(a) == 2:
            name, f = a[0], a[1]
            if str(name).upper() == 'CORR':
                return self.setFrequencyCorrection(direction, ch, f)
        else:
            f = a[0]
        self.lib.rtlsdr_set_center_freq(self.dev, int(round(float(f))))

    def getFrequency(self, direction=SOAPY_SDR_RX, ch=0, *a):
        return float(self.lib.rtlsdr_get_center_freq(self.dev))

    def setFrequencyCorrection(self, direction, ch, ppm):
        self._ppm = float(ppm)
        if int(round(self._ppm)) != 0:
            self.lib.rtlsdr_set_freq_correction(self.dev, int(round(self._ppm)))

    def listGains(self, direction=SOAPY_SDR_RX, ch=0):
        return ['TUNER']

    def getGainRange(self, direction=SOAPY_SDR_RX, ch=0, *a):
        return Range(min(self.gains or [0]), max(self.gains or [49.6]), 0.0)

    def setGain(self, direction, ch, *a):
        g = float(a[-1])
        if self.gains:
            g = min(self.gains, key=lambda x: abs(x - g))
        self._gain = g
        if not self._agc:
            self.lib.rtlsdr_set_tuner_gain_mode(self.dev, 1)
            self.lib.rtlsdr_set_tuner_gain(self.dev, int(round(g * 10)))

    def getGain(self, direction=SOAPY_SDR_RX, ch=0, *a):
        return self._gain

    def setGainMode(self, direction, ch, auto):
        self._agc = bool(auto)
        self.lib.rtlsdr_set_tuner_gain_mode(self.dev, 0 if self._agc else 1)
        if not self._agc:
            self.lib.rtlsdr_set_tuner_gain(self.dev, int(round(self._gain * 10)))

    def listAntennas(self, direction=SOAPY_SDR_RX, ch=0):
        return ['RX']

    def setAntenna(self, direction, ch, name):
        pass

    def getAntenna(self, direction=SOAPY_SDR_RX, ch=0):
        return 'RX'

    def setBandwidth(self, direction, ch, bw):
        self._bw = float(bw)
        if bw and hasattr(self.lib, 'rtlsdr_set_tuner_bandwidth'):
            self.lib.rtlsdr_set_tuner_bandwidth(self.dev, int(bw))

    # streaming: a thread reads blocks with rtlsdr_read_sync into a buffer
    def setupStream(self, direction, fmt, chans=None, *a):
        if direction != SOAPY_SDR_RX:
            raise RuntimeError('the RTL-SDR can only receive')
        return 'rtl-stream'

    def activateStream(self, stream, *a):
        if self.running:
            return 0
        self.ring = _Ring(max(int(self._rate * 2), 1 << 20))
        self.lib.rtlsdr_reset_buffer(self.dev)
        self.running = True
        self.thread = threading.Thread(target=self._reader, name='rtlsdr-reader', daemon=True)
        self.thread.start()
        return 0

    def _reader(self):
        size = 16384 * 16
        buf = (ctypes.c_uint8 * size)()
        n = ctypes.c_int(0)
        while self.running:
            r = self.lib.rtlsdr_read_sync(self.dev, buf, size, ctypes.byref(n))
            if r != 0 or n.value <= 0:
                time.sleep(0.01)
                continue
            raw = np.frombuffer(buf, dtype=np.uint8, count=n.value).astype(np.float32)
            raw = (raw - 127.4) / 128.0                  # as gr-osmosdr's rtl source
            self.ring.put((raw[0::2] + 1j * raw[1::2]).astype(np.complex64))

    def readStream(self, stream, buffs, numElems, flags=0, timeoutUs=100000):
        if not self.running:
            return StreamResult(SOAPY_SDR_STREAM_ERROR)
        out = buffs[0]
        k = self.ring.get(out[:numElems], timeoutUs / 1e6)
        return StreamResult(k if k else SOAPY_SDR_TIMEOUT)

    def _stop(self):
        if self.running:
            self.running = False
            if self.thread is not None:
                self.thread.join(1.0)
            self.thread = None

    def deactivateStream(self, stream, *a):
        self._stop()
        return 0

    def closeStream(self, stream):
        self._stop()


# ------------------------------------------------------------------ Airspy (libairspy)
class _AirspyTransfer(ctypes.Structure):
    _fields_ = [('device', ctypes.c_void_p), ('ctx', ctypes.c_void_p), ('samples', ctypes.c_void_p),
                ('sample_count', ctypes.c_int), ('dropped_samples', ctypes.c_uint64), ('sample_type', ctypes.c_int)]


_AIRSPY_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_AirspyTransfer))


def _airspy_lib():
    lib, info = load_lib('airspy')
    if lib is None:
        return None
    if not getattr(lib, '_rs_typed', False):
        vp, u8, u32 = ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint32
        lib.airspy_open.argtypes = [ctypes.POINTER(vp)]
        lib.airspy_open_sn.argtypes = [ctypes.POINTER(vp), ctypes.c_uint64]
        lib.airspy_list_devices.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
        lib.airspy_close.argtypes = [vp]
        lib.airspy_get_samplerates.argtypes = [vp, ctypes.POINTER(u32), u32]
        lib.airspy_set_samplerate.argtypes = [vp, u32]
        lib.airspy_set_sample_type.argtypes = [vp, ctypes.c_int]
        lib.airspy_start_rx.argtypes = [vp, _AIRSPY_CB, vp]
        lib.airspy_stop_rx.argtypes = [vp]
        lib.airspy_set_freq.argtypes = [vp, u32]
        for f in ('airspy_set_lna_gain', 'airspy_set_mixer_gain', 'airspy_set_vga_gain', 'airspy_set_lna_agc',
                  'airspy_set_mixer_agc', 'airspy_set_linearity_gain', 'airspy_set_sensitivity_gain',
                  'airspy_set_rf_bias', 'airspy_set_packing'):
            if hasattr(lib, f):
                getattr(lib, f).argtypes = [vp, u8]
        if hasattr(lib, 'airspy_error_name'):
            lib.airspy_error_name.restype = ctypes.c_char_p
            lib.airspy_error_name.argtypes = [ctypes.c_int]
        if hasattr(lib, 'airspy_init'):
            try:
                lib.airspy_init()
            except Exception:
                pass
        lib._rs_typed = True
    return lib


def _airspy_err(lib, r):
    try:
        return '%s (%d)' % (lib.airspy_error_name(r).decode(), r)
    except Exception:
        return str(r)


def airspy_enumerate():
    lib = _airspy_lib()
    if lib is None:
        return []
    n = int(lib.airspy_list_devices(None, 0))
    if n <= 0:
        return []
    if n == 1:
        return [{'driver': 'airspy', 'index': '0', 'label': 'Airspy', 'product': 'Airspy'}]
    arr = (ctypes.c_uint64 * n)()
    lib.airspy_list_devices(arr, n)
    return [{'driver': 'airspy', 'index': str(i), 'serial': '%016x' % s, 'label': 'Airspy [%016x]' % s,
             'product': 'Airspy'} for i, s in enumerate(arr)]


class AirspyDevice(_Base):
    driver = 'airspy'
    setting_keys = ['biastee', 'bitpack']
    freq_range = (24e6, 1800e6)

    def __init__(self, args):
        _Base.__init__(self)
        self.lib = lib = _airspy_lib()
        if lib is None:
            raise RuntimeError('Airspy direct driver: libairspy not found (%s)' % load_lib('airspy')[1])
        self.libpath = load_lib('airspy')[1]
        self.dev = ctypes.c_void_p()
        serial = args.get('serial', '')
        if serial:
            r = lib.airspy_open_sn(ctypes.byref(self.dev), int(str(serial), 16))
        else:
            raw = str(args.get('index', args.get('airspy', '0')) or '0').strip()
            idx = int(raw) if raw.isdigit() else 0
            if idx:
                lst = airspy_enumerate()
                if idx >= len(lst):
                    raise RuntimeError('Airspy number %d asked for, but %d is plugged in' % (idx, len(lst)))
                r = lib.airspy_open_sn(ctypes.byref(self.dev), int(lst[idx]['serial'], 16))
            else:
                r = lib.airspy_open(ctypes.byref(self.dev))
        if r != 0 or not self.dev:
            raise RuntimeError('the Airspy could not be opened (libairspy %s). It is usually in use by another '
                               'program (SDR#, SDR++, SDRangel ...).' % _airspy_err(lib, r))
        cnt = (ctypes.c_uint32 * 1)()
        lib.airspy_get_samplerates(self.dev, cnt, 0)
        n = int(cnt[0])
        rates = (ctypes.c_uint32 * max(n, 1))()
        if n:
            lib.airspy_get_samplerates(self.dev, rates, n)
        self.rates = sorted(float(x) for x in rates[:n]) or [3e6, 6e6]
        self.hardware = 'Airspy'
        self._rate = self.rates[0]
        lib.airspy_set_samplerate(self.dev, int(self._rate))
        lib.airspy_set_sample_type(self.dev, 0)          # AIRSPY_SAMPLE_FLOAT32_IQ
        self._agc = False
        self._gain = 0.0
        self._named = {'LNA': 0.0, 'MIX': 0.0, 'VGA': 0.0}
        self._freq = 0.0
        self.ring = None
        self.running = False
        self._cb = _AIRSPY_CB(self._callback)          # kept, so that it is not garbage-collected
        for k in ('biastee', 'bias', 'bitpack'):
            if k in args:
                self.writeSetting('biastee' if k == 'bias' else k, args[k])
        _log('Airspy opened, rates', self.rates)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop()
        try:
            self.lib.airspy_close(self.dev)
        except Exception:
            pass

    def _apply_setting(self, key, value):
        if key in ('biastee', 'bias') and hasattr(self.lib, 'airspy_set_rf_bias'):
            self.lib.airspy_set_rf_bias(self.dev, 1 if _truth(value) else 0)
        elif key == 'bitpack' and hasattr(self.lib, 'airspy_set_packing'):
            self.lib.airspy_set_packing(self.dev, 1 if _truth(value) else 0)

    def listSampleRates(self, direction=SOAPY_SDR_RX, ch=0):
        return list(self.rates)

    def setSampleRate(self, direction, ch, rate):
        rate = float(rate)
        if self.rates and min(abs(r - rate) for r in self.rates) > 1:
            raise RuntimeError('the Airspy cannot use %g S/s (it offers %s MS/s)'
                               % (rate, ', '.join('%g' % (r / 1e6) for r in self.rates)))
        r = self.lib.airspy_set_samplerate(self.dev, int(round(rate)))
        if r != 0:
            raise RuntimeError('Airspy sample rate %g: %s' % (rate, _airspy_err(self.lib, r)))
        self._rate = rate

    def getSampleRate(self, direction=SOAPY_SDR_RX, ch=0):
        return self._rate

    def setFrequency(self, direction, ch, *a):
        if len(a) == 2 and str(a[0]).upper() == 'CORR':
            return self.setFrequencyCorrection(direction, ch, a[1])
        f = float(a[-1])
        self._freq = f
        self.lib.airspy_set_freq(self.dev, int(round(f * (1.0 + getattr(self, '_ppm', 0.0) * 1e-6))))

    def getFrequency(self, direction=SOAPY_SDR_RX, ch=0, *a):
        return self._freq

    def setFrequencyCorrection(self, direction, ch, ppm):
        self._ppm = float(ppm)
        if self._freq:
            self.setFrequency(direction, ch, self._freq)

    def listGains(self, direction=SOAPY_SDR_RX, ch=0):
        return ['LNA', 'MIX', 'VGA']

    def getGainRange(self, direction=SOAPY_SDR_RX, ch=0, *a):
        if a:
            return Range(0, 14 if a[0] == 'LNA' else 15, 1)
        return Range(0, 45, 1)

    def setGain(self, direction, ch, *a):
        lib = self.lib
        if len(a) == 2:                                   # a named stage, as SoapyAirspy
            name, g = str(a[0]).upper(), float(a[1])
            self._named[name] = g
            fn = {'LNA': 'airspy_set_lna_gain', 'MIX': 'airspy_set_mixer_gain', 'VGA': 'airspy_set_vga_gain'}.get(name)
            if fn:
                getattr(lib, fn)(self.dev, int(max(0, min(15, round(g)))))
            return
        # overall gain 0-45 (as SoapyAirspy) -> linearity gain index 0-21 (as gr-osmosdr's airspy source)
        self._gain = float(a[0])
        idx = int(max(0, min(21, round(self._gain / 45.0 * 21))))
        if hasattr(lib, 'airspy_set_linearity_gain'):
            lib.airspy_set_linearity_gain(self.dev, idx)

    def getGain(self, direction=SOAPY_SDR_RX, ch=0, *a):
        if a:
            return self._named.get(str(a[0]).upper(), 0.0)
        return self._gain

    def setGainMode(self, direction, ch, auto):
        self._agc = bool(auto)
        self.lib.airspy_set_lna_agc(self.dev, 1 if auto else 0)
        self.lib.airspy_set_mixer_agc(self.dev, 1 if auto else 0)
        if not auto:
            self.setGain(direction, ch, self._gain)

    def listAntennas(self, direction=SOAPY_SDR_RX, ch=0):
        return ['RX']

    def setAntenna(self, direction, ch, name):
        pass

    def getAntenna(self, direction=SOAPY_SDR_RX, ch=0):
        return 'RX'

    def setupStream(self, direction, fmt, chans=None, *a):
        if direction != SOAPY_SDR_RX:
            raise RuntimeError('the Airspy can only receive')
        return 'airspy-stream'

    def _callback(self, tp):
        try:
            t = tp.contents
            n = int(t.sample_count)
            if n > 0 and self.ring is not None:
                a = np.ctypeslib.as_array(ctypes.cast(t.samples, ctypes.POINTER(ctypes.c_float)), shape=(2 * n,))
                self.ring.put(a.view(np.complex64).copy())
        except Exception:
            pass
        return 0 if self.running else -1

    def activateStream(self, stream, *a):
        if self.running:
            return 0
        self.ring = _Ring(max(int(self._rate * 2), 1 << 20))
        self.running = True
        r = self.lib.airspy_start_rx(self.dev, self._cb, None)
        if r != 0:
            self.running = False
            raise RuntimeError('the Airspy did not start streaming: %s' % _airspy_err(self.lib, r))
        return 0

    def readStream(self, stream, buffs, numElems, flags=0, timeoutUs=100000):
        if not self.running:
            return StreamResult(SOAPY_SDR_STREAM_ERROR)
        k = self.ring.get(buffs[0][:numElems], timeoutUs / 1e6)
        return StreamResult(k if k else SOAPY_SDR_TIMEOUT)

    def _stop(self):
        if self.running:
            self.running = False
            try:
                self.lib.airspy_stop_rx(self.dev)
            except Exception:
                pass

    def deactivateStream(self, stream, *a):
        self._stop()
        return 0

    def closeStream(self, stream):
        self._stop()


# ------------------------------------------------------------------ LimeSDR (LimeSuite)
class _LmsStream(ctypes.Structure):
    _fields_ = [('handle', ctypes.c_size_t), ('isTx', ctypes.c_bool), ('channel', ctypes.c_uint32),
                ('fifoSize', ctypes.c_uint32), ('throughputVsLatency', ctypes.c_float), ('dataFmt', ctypes.c_int),
                ('linkFmt', ctypes.c_int)]


class _LmsMeta(ctypes.Structure):
    _fields_ = [('timestamp', ctypes.c_uint64), ('waitForTimestamp', ctypes.c_bool),
                ('flushPartialPacket', ctypes.c_bool)]


class _LmsRange(ctypes.Structure):
    _fields_ = [('min', ctypes.c_double), ('max', ctypes.c_double), ('step', ctypes.c_double)]


_LMS_INFO = ctypes.c_char * 256
LIME_ANTENNAS = ['NONE', 'LNAH', 'LNAL', 'LNAW']        # gr-limesdr lna_path: 1 LNAH, 2 LNAL, 3 LNAW


def _lime_lib():
    lib, info = load_lib('lime')
    if lib is None:
        return None
    if not getattr(lib, '_rs_typed', False):
        vp, b, sz, d = ctypes.c_void_p, ctypes.c_bool, ctypes.c_size_t, ctypes.c_double
        lib.LMS_GetDeviceList.argtypes = [ctypes.POINTER(_LMS_INFO)]
        lib.LMS_Open.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p, vp]
        lib.LMS_Close.argtypes = [vp]
        lib.LMS_Init.argtypes = [vp]
        lib.LMS_GetNumChannels.argtypes = [vp, b]
        lib.LMS_EnableChannel.argtypes = [vp, b, sz, b]
        lib.LMS_SetSampleRate.argtypes = [vp, d, sz]
        lib.LMS_GetSampleRate.argtypes = [vp, b, sz, ctypes.POINTER(d), ctypes.POINTER(d)]
        lib.LMS_GetSampleRateRange.argtypes = [vp, b, ctypes.POINTER(_LmsRange)]
        lib.LMS_SetLOFrequency.argtypes = [vp, b, sz, d]
        lib.LMS_GetLOFrequency.argtypes = [vp, b, sz, ctypes.POINTER(d)]
        lib.LMS_SetAntenna.argtypes = [vp, b, sz, sz]
        lib.LMS_SetGaindB.argtypes = [vp, b, sz, ctypes.c_uint]
        lib.LMS_SetLPFBW.argtypes = [vp, b, sz, d]
        lib.LMS_Calibrate.argtypes = [vp, b, sz, d, ctypes.c_uint]
        lib.LMS_SetupStream.argtypes = [vp, ctypes.POINTER(_LmsStream)]
        lib.LMS_DestroyStream.argtypes = [vp, ctypes.POINTER(_LmsStream)]
        lib.LMS_StartStream.argtypes = [ctypes.POINTER(_LmsStream)]
        lib.LMS_StopStream.argtypes = [ctypes.POINTER(_LmsStream)]
        lib.LMS_RecvStream.argtypes = [ctypes.POINTER(_LmsStream), vp, sz, ctypes.POINTER(_LmsMeta), ctypes.c_uint]
        if hasattr(lib, 'LMS_GetLastErrorMessage'):
            lib.LMS_GetLastErrorMessage.restype = ctypes.c_char_p
        lib._rs_typed = True
    return lib


def _lime_err(lib):
    try:
        return lib.LMS_GetLastErrorMessage().decode('utf-8', 'replace')
    except Exception:
        return 'LimeSuite error'


def lime_enumerate():
    lib = _lime_lib()
    if lib is None:
        return []
    n = int(lib.LMS_GetDeviceList(None))
    if n <= 0:
        return []
    arr = (_LMS_INFO * n)()
    n = int(lib.LMS_GetDeviceList(arr))
    out = []
    for i in range(max(n, 0)):
        info = arr[i].value.decode('utf-8', 'replace')
        d = {'driver': 'lime', 'index': str(i), 'info': info, 'label': info.split(',')[0].strip() or 'LimeSDR'}
        for part in info.split(','):
            if '=' in part:
                k, v = part.split('=', 1)
                d.setdefault(k.strip(), v.strip())
        if d.get('serial'):
            d['label'] = '%s [%s]' % (d['label'], d['serial'])
        out.append(d)
    return out


class LimeDevice(_Base):
    driver = 'lime'
    setting_keys = []
    freq_range = (100e3, 3800e6)

    def __init__(self, args):
        _Base.__init__(self)
        self.lib = lib = _lime_lib()
        if lib is None:
            raise RuntimeError('LimeSDR direct driver: LimeSuite not found (%s)' % load_lib('lime')[1])
        self.libpath = load_lib('lime')[1]
        lst = lime_enumerate()
        if not lst:
            raise RuntimeError('no LimeSDR is plugged in (LimeSuite lists none)')
        pick = None
        if args.get('serial'):
            pick = next((d for d in lst if d.get('serial', '').lower() == str(args['serial']).lower()), None)
            if pick is None:
                raise RuntimeError('no LimeSDR with serial number %s is plugged in' % args['serial'])
        else:
            i = str(args.get('index', '0'))
            pick = lst[int(i)] if i.isdigit() and int(i) < len(lst) else lst[0]
        self.dev = ctypes.c_void_p()
        if lib.LMS_Open(ctypes.byref(self.dev), pick['info'].encode(), None) != 0 or not self.dev:
            raise RuntimeError('the LimeSDR could not be opened: %s. It is usually in use by another program.'
                               % _lime_err(lib))
        if lib.LMS_Init(self.dev) != 0:
            lib.LMS_Close(self.dev)
            raise RuntimeError('the LimeSDR could not be set up: %s' % _lime_err(lib))
        self.hardware = pick['label']
        self.nch = max(1, int(lib.LMS_GetNumChannels(self.dev, False)))
        self._rate = 2e6
        self._freq = 0.0
        self._gain = [40.0] * self.nch
        self._bw = 0.0
        self._ant = [3] * self.nch                     # LNAW, as gr-limesdr's lna_path 3
        self._enabled = set()
        self.streams = []
        self.active = False
        self._calibrated = False
        _log('LimeSDR opened:', pick['info'], 'channels', self.nch)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop()
        try:
            self.lib.LMS_Close(self.dev)
        except Exception:
            pass

    def _enable(self, ch):
        if ch not in self._enabled:
            if self.lib.LMS_EnableChannel(self.dev, False, ch, True) != 0:
                raise RuntimeError('LimeSDR: channel %d could not be enabled: %s' % (ch, _lime_err(self.lib)))
            self._enabled.add(ch)
            self.lib.LMS_SetAntenna(self.dev, False, ch, self._ant[ch])

    def listSampleRates(self, direction=SOAPY_SDR_RX, ch=0):
        return [1e6, 2e6, 2.5e6, 4e6, 5e6, 8e6, 10e6, 16e6, 20e6, 30.72e6]

    def getSampleRateRange(self, direction=SOAPY_SDR_RX, ch=0):
        r = _LmsRange()
        if self.lib.LMS_GetSampleRateRange(self.dev, False, ctypes.byref(r)) == 0 and r.max > 0:
            return [Range(r.min, r.max, r.step)]
        return [Range(100e3, 61.44e6)]

    def setSampleRate(self, direction, ch, rate):
        self._enable(int(ch))
        if self.lib.LMS_SetSampleRate(self.dev, float(rate), 0) != 0:
            raise RuntimeError('LimeSDR sample rate %g: %s' % (float(rate), _lime_err(self.lib)))
        self._rate = float(rate)
        self._calibrated = False

    def getSampleRate(self, direction=SOAPY_SDR_RX, ch=0):
        host, rf = ctypes.c_double(), ctypes.c_double()
        if self.lib.LMS_GetSampleRate(self.dev, False, int(ch), ctypes.byref(host), ctypes.byref(rf)) == 0 and host.value:
            return host.value
        return self._rate

    def setFrequency(self, direction, ch, *a):
        if len(a) == 2 and str(a[0]).upper() == 'CORR':
            return self.setFrequencyCorrection(direction, ch, a[1])
        f = float(a[-1])
        self._enable(int(ch))
        if self.lib.LMS_SetLOFrequency(self.dev, False, int(ch), f) != 0:
            raise RuntimeError('LimeSDR frequency %g: %s' % (f, _lime_err(self.lib)))
        self._freq = f
        self._calibrated = False

    def getFrequency(self, direction=SOAPY_SDR_RX, ch=0, *a):
        f = ctypes.c_double()
        if self.lib.LMS_GetLOFrequency(self.dev, False, int(ch), ctypes.byref(f)) == 0:
            return f.value
        return self._freq

    def setFrequencyCorrection(self, direction, ch, ppm):
        self._ppm = float(ppm)                        # LimeSuite has no ppm setting; kept for getFrequencyCorrection

    def listGains(self, direction=SOAPY_SDR_RX, ch=0):
        return ['TOTAL']

    def getGainRange(self, direction=SOAPY_SDR_RX, ch=0, *a):
        return Range(0, 73, 1)

    def setGain(self, direction, ch, *a):
        ch = int(ch)
        g = float(a[-1])
        self._enable(ch)
        self._gain[ch] = g
        self.lib.LMS_SetGaindB(self.dev, False, ch, int(max(0, min(73, round(g)))))

    def getGain(self, direction=SOAPY_SDR_RX, ch=0, *a):
        return self._gain[int(ch)]

    def setGainMode(self, direction, ch, auto):
        self._agc = False                              # LimeSuite has no AGC

    def hasGainMode(self, direction=SOAPY_SDR_RX, ch=0):
        return False

    def listAntennas(self, direction=SOAPY_SDR_RX, ch=0):
        return ['LNAH', 'LNAL', 'LNAW']

    def setAntenna(self, direction, ch, name):
        ch = int(ch)
        n = str(name).upper().replace(' ', '')
        if n in LIME_ANTENNAS:
            self._ant[ch] = LIME_ANTENNAS.index(n)
            if ch in self._enabled:
                self.lib.LMS_SetAntenna(self.dev, False, ch, self._ant[ch])

    def getAntenna(self, direction=SOAPY_SDR_RX, ch=0):
        return LIME_ANTENNAS[self._ant[int(ch)]]

    def setBandwidth(self, direction, ch, bw):
        self._bw = float(bw)
        if bw:
            self._enable(int(ch))
            self.lib.LMS_SetLPFBW(self.dev, False, int(ch), max(1.5e6, float(bw)))

    def getBandwidthRange(self, direction=SOAPY_SDR_RX, ch=0):
        return [Range(1.4e6, 130e6)]

    def setupStream(self, direction, fmt, chans=None, *a):
        if direction != SOAPY_SDR_RX:
            raise RuntimeError('RadioScope uses the LimeSDR for receiving only')
        chans = [int(c) for c in (chans or [0])]
        for c in chans:
            if c >= self.nch:
                raise RuntimeError('this LimeSDR has %d receive channel(s), channel %d was asked for' % (self.nch, c))
            self._enable(c)
        return list(chans)

    def activateStream(self, stream, *a):
        if self.active:
            return 0
        lib = self.lib
        if not self._calibrated:                       # as gr-limesdr: calibrate each channel after tuning
            for c in stream:
                if lib.LMS_Calibrate(self.dev, False, c, max(2.5e6, self._rate), 0) != 0:
                    print('LimeSDR: calibration of channel %d did not succeed (%s) - continuing' % (c, _lime_err(lib)))
                if not self._bw:
                    lib.LMS_SetLPFBW(self.dev, False, c, max(1.5e6, self._rate))
            self._calibrated = True
        self.streams = []
        for c in stream:
            s = _LmsStream()
            s.isTx, s.channel, s.fifoSize, s.throughputVsLatency, s.dataFmt, s.linkFmt = False, c, 1024 * 1024, 1.0, 0, 0
            if lib.LMS_SetupStream(self.dev, ctypes.byref(s)) != 0:
                raise RuntimeError('LimeSDR stream for channel %d: %s' % (c, _lime_err(lib)))
            self.streams.append(s)
        for s in self.streams:
            lib.LMS_StartStream(ctypes.byref(s))
        self.active = True
        return 0

    def readStream(self, stream, buffs, numElems, flags=0, timeoutUs=100000):
        if not self.active:
            return StreamResult(SOAPY_SDR_STREAM_ERROR)
        meta = _LmsMeta()
        n = None
        for s, b in zip(self.streams, buffs):
            want = int(numElems if n is None else n)
            view = b[:want]
            got = self.lib.LMS_RecvStream(ctypes.byref(s), view.ctypes.data_as(ctypes.c_void_p), want,
                                          ctypes.byref(meta), max(1, int(timeoutUs / 1000)))
            if got < 0:
                return StreamResult(SOAPY_SDR_STREAM_ERROR)
            if n is None:
                n = got
                if n == 0:
                    return StreamResult(SOAPY_SDR_TIMEOUT)
        return StreamResult(n or 0, timeNs=int(meta.timestamp))

    def _stop(self):
        if self.active:
            self.active = False
            for s in self.streams:
                try:
                    self.lib.LMS_StopStream(ctypes.byref(s))
                    self.lib.LMS_DestroyStream(self.dev, ctypes.byref(s))
                except Exception:
                    pass
            self.streams = []

    def deactivateStream(self, stream, *a):
        self._stop()
        return 0

    def closeStream(self, stream):
        self._stop()


# ------------------------------------------------------------------ registry
DRIVERS = {'rtlsdr': (rtl_enumerate, RtlDevice), 'airspy': (airspy_enumerate, AirspyDevice),
           'lime': (lime_enumerate, LimeDevice)}
DIRECT_KINDS = (RtlDevice, AirspyDevice, LimeDevice)


def enabled():
    """The direct drivers are used unless RADIOSCOPE_DIRECT=0 is set (then SoapySDR is used for every receiver)."""
    return os.environ.get('RADIOSCOPE_DIRECT', '1') != '0'
