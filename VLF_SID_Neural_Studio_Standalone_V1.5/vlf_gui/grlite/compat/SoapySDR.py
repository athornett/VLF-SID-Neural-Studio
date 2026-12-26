# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""RadioScope V9.5: SoapySDR stand-in for RadioScope Standalone.

Every part of RadioScope Standalone that does "import SoapySDR" gets this module (its folder is first on
the Python path). It offers SoapySDR's Python interface, and:

  * RTL-SDR (driver=rtlsdr), Airspy (driver=airspy) and LimeSDR (driver=lime) are opened by RadioScope's
    own direct drivers (grlite/direct_sdr.py), which use each receiver's own library as GNU Radio's
    gr-osmosdr and gr-limesdr blocks do;
  * every other receiver (HackRF, PlutoSDR, Airspy HF+, bladeRF, USRP, SDRplay ...) is passed to the real
    SoapySDR, unchanged.

If a direct driver's library is missing, that receiver also goes to the real SoapySDR. Setting the
environment variable RADIOSCOPE_DIRECT=0 sends every receiver to the real SoapySDR (as before V9.5).
The GNU Radio version of RadioScope does not use this file.
"""
import os
import sys
import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_real():
    for p in sys.path:
        try:
            if not p or os.path.abspath(p) == _HERE:
                continue
        except Exception:
            continue
        f = os.path.join(p, 'SoapySDR.py')
        if os.path.isfile(f):
            spec = importlib.util.spec_from_file_location('_radioscope_real_SoapySDR', f)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                return mod, ''
            except Exception as e:
                return None, '%s: %s' % (f, e)
    return None, 'SoapySDR is not installed'


_real, REAL_ERROR = _load_real()

from grlite import direct_sdr as _direct   # noqa: E402

# constants: the real module's if present, otherwise SoapySDR's documented values
SOAPY_SDR_TX, SOAPY_SDR_RX = 0, 1
SOAPY_SDR_CF32, SOAPY_SDR_CS16, SOAPY_SDR_CS8, SOAPY_SDR_CU8 = 'CF32', 'CS16', 'CS8', 'CU8'
SOAPY_SDR_TIMEOUT, SOAPY_SDR_STREAM_ERROR, SOAPY_SDR_CORRUPTION, SOAPY_SDR_OVERFLOW = -1, -2, -3, -4
SOAPY_SDR_NOT_SUPPORTED, SOAPY_SDR_TIME_ERROR, SOAPY_SDR_UNDERFLOW = -5, -6, -7
SOAPY_SDR_END_BURST, SOAPY_SDR_HAS_TIME, SOAPY_SDR_END_ABRUPT, SOAPY_SDR_ONE_PACKET = 2, 4, 8, 16
SOAPY_SDR_FATAL, SOAPY_SDR_CRITICAL, SOAPY_SDR_ERROR, SOAPY_SDR_WARNING = 1, 2, 3, 4
SOAPY_SDR_NOTICE, SOAPY_SDR_INFO, SOAPY_SDR_DEBUG, SOAPY_SDR_TRACE, SOAPY_SDR_SSI = 5, 6, 7, 8, 9
if _real is not None:
    for _k in dir(_real):
        if _k.startswith('SOAPY_SDR_'):
            globals()[_k] = getattr(_real, _k)

# drivers RadioScope lists when the real SoapySDR is asked, besides the direct ones (asking per driver keeps
# SoapySDR away from the receivers the direct drivers handle)
_OTHER_DRIVERS = ('hackrf', 'plutosdr', 'airspyhf', 'bladerf', 'uhd', 'sdrplay', 'remote', 'audio', 'redpitaya',
                  'netsdr', 'osmosdr', 'iris', 'xtrx', 'mirisdr', 'fcdpp', 'rfspace', 'spyserver')


def _parse(args):
    if args is None:
        return {}
    if isinstance(args, dict):
        return dict((str(k), str(v)) for k, v in args.items())
    if isinstance(args, str):
        out = {}
        for part in args.split(','):
            if '=' in part:
                k, v = part.split('=', 1)
                out[k.strip()] = v.strip()
            elif part.strip():
                out[part.strip()] = ''
        return out
    try:                                            # SoapySDRKwargs and other mappings
        return dict((str(k), str(v)) for k, v in dict(args).items())
    except Exception:
        return {}


def _direct_ok(drv):
    if not _direct.enabled() or drv not in _direct.DRIVERS:
        return False
    key = {'rtlsdr': 'rtlsdr', 'airspy': 'airspy', 'lime': 'lime'}[drv]
    return _direct.load_lib(key)[0] is not None


def _matches(d, filt):
    for k, v in filt.items():
        if k in ('driver',):
            if d.get('driver') != v:
                return False
        elif k in d and str(d[k]) != str(v) and k in ('serial', 'label', 'index'):
            return False
    return True


def _enumerate(args=None):
    filt = _parse(args)
    drv = filt.get('driver')
    out = []
    for name, (enum_fn, _cls) in _direct.DRIVERS.items():
        if drv and drv != name:
            continue
        if _direct_ok(name):
            try:
                out += [d for d in enum_fn() if _matches(d, filt)]
            except Exception as e:
                print('RadioScope: listing %s receivers failed: %s' % (name, e))
    if _real is not None:
        names = [drv] if drv else list(_OTHER_DRIVERS) + [n for n in _direct.DRIVERS if not _direct_ok(n)]
        for name in names:
            if drv and _direct_ok(name):
                break
            f = dict(filt)
            f['driver'] = name
            try:
                out += [dict(x) for x in _real.Device.enumerate(f)]
            except Exception:
                pass
    return out


class Device(object):
    """SoapySDR.Device: returns a direct device for rtlsdr / airspy / lime, a real SoapySDR device otherwise."""

    def __new__(cls, *args, **kwargs):
        return cls.make(*args, **kwargs)

    @staticmethod
    def make(*args, **kwargs):
        if args and isinstance(args[0], (list, tuple)):
            return [Device.make(a) for a in args[0]]
        a = _parse(args[0] if args else kwargs or None)
        drv = a.get('driver', '')
        if not drv:                                  # no driver given: take the first receiver listed
            found = _enumerate(a)
            if not found:
                raise RuntimeError('SoapySDR::Device::make() no match')
            a = dict(found[0], **a)
            drv = a.get('driver', '')
        if _direct_ok(drv):
            return _direct.DRIVERS[drv][1](a)
        if _real is None:
            raise RuntimeError('SoapySDR is not installed (%s)' % REAL_ERROR)
        return _real.Device(a)

    @staticmethod
    def enumerate(args=None):
        return _enumerate(args)

    @staticmethod
    def unmake(dev):
        if isinstance(dev, (list, tuple)):
            for d in dev:
                Device.unmake(d)
            return
        if isinstance(dev, _direct.DIRECT_KINDS):
            dev.close()
        elif _real is not None:
            _real.Device.unmake(dev)


def listModules(*a):
    mods = list(_real.listModules(*a)) if _real is not None else []
    return mods


def direct_drivers():
    """{'rtlsdr': (in use, library or reason), ...} - for the installation check."""
    out = {}
    for k, (ok, info) in _direct.available().items():
        out[k] = (ok and _direct.enabled(), info if ok else info)
    return out


def __getattr__(name):                              # everything else: the real SoapySDR's
    if _real is not None:
        return getattr(_real, name)
    raise AttributeError('SoapySDR has no attribute %r (SoapySDR is not installed: %s)' % (name, REAL_ERROR))
