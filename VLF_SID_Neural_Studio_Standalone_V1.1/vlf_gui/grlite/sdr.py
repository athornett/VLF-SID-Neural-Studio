# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Receiver access for RadioScope without GNU Radio / gr-osmosdr.

The flowgraph keeps using osmosdr device strings (rtl=0,bias=1 / airspy=0 /
hackrf=0 / soapy=0,driver=sdrplay / uhd,type=b200 / file=...,rate=...).
They are translated here to:
  * SoapySDR (RTL-SDR, Airspy, HackRF, SDRplay, PlutoSDR, LimeSDR, BladeRF, USRP)
  * pyrtlsdr (RTL-SDR only) when SoapySDR is not installed
  * a built-in rtl_tcp network client (rtl_tcp=host:port)
  * a built-in file source (file=path,rate=...,repeat=true,throttle=true)
"""
import os
import time
import socket
import struct
import threading
import numpy as np

from .engine import Block

CHUNK_S = 0.05      # seconds of samples per chunk handed to the engine


def parse_args(s):
    s = str(s or '').strip()
    out = {}
    for tok in s.replace(' ', ',').split(','):
        tok = tok.strip()
        if not tok:
            continue
        if '=' in tok:
            k, v = tok.split('=', 1)
            out[k.strip()] = v.strip()
        else:
            out[tok] = ''
    return out


def _truthy(v):
    return str(v).lower() in ('1', 'true', 'yes', 'on')


# ------------------------------------------------------------------ discovery
SOAPY_TO_OSMO = {'rtlsdr': 'rtl', 'airspy': 'airspy', 'hackrf': 'hackrf', 'bladerf': 'bladerf',
                 'uhd': 'uhd', 'sdrplay': 'soapy={i},driver=sdrplay', 'lime': 'soapy={i},driver=lime',
                 'plutosdr': 'soapy={i},driver=plutosdr', 'airspyhf': 'soapy={i},driver=airspyhf'}


def find_devices_osmo():
    out = []
    try:
        import SoapySDR
        counts = {}
        for d in SoapySDR.Device.enumerate():
            d = dict(d)
            drv = d.get('driver', '')
            i = counts.get(drv, 0)
            counts[drv] = i + 1
            key = SOAPY_TO_OSMO.get(drv, 'soapy={i},driver=%s' % drv)
            if '{i}' in key:
                s = key.format(i=i)
            elif key == 'uhd':
                s = 'uhd' + (',type=%s' % d['type'] if d.get('type') else '')
            else:
                s = '%s=%d' % (key, i)
            label = d.get('label') or d.get('product') or ''
            out.append(s + (',label=%s' % label.replace(',', ' ') if label else ''))
    except Exception:
        pass
    # V7.7: also when SoapySDR is installed but found no RTL-SDR (for example without its RTL-SDR module),
    # as open_backend() then opens an RTL-SDR with pyrtlsdr
    if not any(x.startswith('rtl=') for x in out):
        try:
            from rtlsdr import RtlSdr
            for i, sn in enumerate(RtlSdr.get_device_serial_addresses()):
                out.append('rtl=%d,serial=%s' % (i, sn))
        except Exception:
            pass
    return out


# ------------------------------------------------------------------ backends
class _Backend(object):
    name = 'none'

    def set_rate(self, r):
        pass

    def set_freq(self, f):
        pass

    def set_ppm(self, p):
        pass

    def set_gain(self, g, which='RF'):
        pass

    def set_agc(self, on):
        pass

    def set_bw(self, bw):
        pass

    def read(self, n):
        raise NotImplementedError

    def close(self):
        pass


class FileBackend(_Backend):
    name = 'file'

    def __init__(self, a):
        self.path = a.get('file', '')
        self.rate = float(a.get('rate', 1e6) or 1e6)
        self.repeat = _truthy(a.get('repeat', 'true'))
        self.throttle = _truthy(a.get('throttle', 'true'))
        fmt = a.get('format', 'fc32')
        raw = np.fromfile(self.path, dtype=np.complex64 if fmt == 'fc32' else np.int8)
        if fmt != 'fc32':
            raw = ((raw[0::2].astype(np.float32) + 1j * raw[1::2]) / 128).astype(np.complex64)
        self.data = raw if len(raw) else np.zeros(1024, np.complex64)
        self.pos = 0
        self.t0 = time.time()
        self.sent = 0

    def set_rate(self, r):
        if r and r > 0:
            self.rate = float(r)
            self.t0 = time.time()
            self.sent = 0

    def read(self, n):
        if self.throttle:
            due = (time.time() - self.t0) * self.rate - self.sent
            if due < n:
                time.sleep(max(0.0, (n - due) / self.rate))
        L = len(self.data)
        if self.pos >= L and not self.repeat:
            time.sleep(0.1)
            return np.zeros(0, np.complex64)
        idx = (self.pos + np.arange(n)) % L if self.repeat else np.arange(self.pos, min(L, self.pos + n))
        self.pos = (self.pos + len(idx)) % L if self.repeat else self.pos + len(idx)
        self.sent += len(idx)
        return self.data[idx]


class SoapyBackend(_Backend):
    name = 'soapy'

    def __init__(self, a):
        import SoapySDR
        from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_CF32
        self.S = SoapySDR
        self.RX = SOAPY_SDR_RX
        drv, idx = None, 0
        for k, d in (('rtl', 'rtlsdr'), ('airspy', 'airspy'), ('hackrf', 'hackrf'), ('bladerf', 'bladerf'),
                     ('airspyhf', 'airspyhf'), ('uhd', 'uhd')):
            if k in a:
                drv = d
                try:
                    idx = int(a[k] or 0)
                except ValueError:
                    idx = 0
                break
        if 'soapy' in a:
            drv = a.get('driver')
            try:
                idx = int(a['soapy'] or 0)
            except ValueError:
                idx = 0
        if not drv:
            drv = a.get('driver')
        filt = {'driver': drv} if drv else {}
        for k in ('serial', 'type', 'label', 'addr', 'uri', 'mode'):
            if a.get(k):
                filt[k] = a[k]
        found = [dict(x) for x in SoapySDR.Device.enumerate(filt)]
        if not found and 'mode' in filt:          # RadioScope V4.3: some drivers do not list a mode
            found = [dict(x) for x in SoapySDR.Device.enumerate(dict((k, v) for k, v in filt.items() if k != 'mode'))]
        if not found:
            raise RuntimeError(_not_found_text(drv, SoapySDR))
        if idx >= len(found):                     # RadioScope V5.2: say so instead of guessing
            key = next((k for k in ('rtl', 'airspy', 'hackrf', 'bladerf', 'airspyhf', 'soapy') if k in a), 'rtl')
            raise RuntimeError('the device string asks for receiver number %d of this type (numbers start at 0), '
                               'but %d was found, so use %s=%d. Found: %s'
                               % (idx, len(found), key, len(found) - 1, _describe(found)))
        args = found[idx]
        if a.get('mode'):
            args['mode'] = a['mode']
        if a.get('num_recv_frames'):              # V9.8: UHD device option (USRP B210), given when opening
            args['num_recv_frames'] = a['num_recv_frames']
        self.drv = args.get('driver', drv or '')
        self.dev = _make_device(SoapySDR, args, only_one=len(found) == 1)
        self.stream = None
        if a.get('antenna'):                      # e.g. antenna=Tuner_2_50_ohm (RSPduo input, V4.3)
            self.set_antenna(a['antenna'].replace('_', ' '))
        # bias tee, direct sampling and other settings
        if _truthy(a.get('bias', '0')):
            for key in ('biastee', 'bias_tee', 'bias_tx', 'bias'):
                try:
                    self.dev.writeSetting(key, 'true')
                except Exception:
                    pass
        for k in ('direct_samp', 'offset_tune', 'iq_swap', 'digital_agc', 'rfnotch_ctrl', 'dabnotch_ctrl'):
            if k in a:
                try:
                    self.dev.writeSetting(k, a[k])
                except Exception:
                    pass
        self.rate = None
        self._mtu = 0

    def set_antenna(self, name):
        try:
            names = list(self.dev.listAntennas(self.RX, 0))
        except Exception:
            names = []
        pick = name
        for n in names:
            if n.lower() == name.lower():
                pick = n
                break
        try:
            self.dev.setAntenna(self.RX, 0, pick)
        except Exception:
            pass

    def _ensure_stream(self):
        if self.stream is None:
            from SoapySDR import SOAPY_SDR_CF32
            self.stream = self.dev.setupStream(self.RX, SOAPY_SDR_CF32)
            self.dev.activateStream(self.stream)
            try:
                self._mtu = self.dev.getStreamMTU(self.stream)
            except Exception:
                self._mtu = 16384

    def set_rate(self, r):
        self.rate = float(r)
        self.rate_problem = ''
        try:
            rates = sorted(float(x) for x in self.dev.listSampleRates(self.RX, 0))
        except Exception:
            rates = []
        err = None
        try:
            self.dev.setSampleRate(self.RX, 0, self.rate)
        except Exception as ex:
            err = ex
        try:
            got = float(self.dev.getSampleRate(self.RX, 0))
        except Exception:
            got = self.rate
        # RadioScope V5.2: a rate the receiver cannot use (e.g. 2.4 MS/s on an Airspy Mini) is reported.
        # V5.4: tolerance 100 ppm (was 1 %), since the flowgraph's frequency scales and timing use the
        # requested rate; a smaller difference is logged with the real rate.
        tol = 1e-4 * self.rate
        bad = err is not None or abs(got - self.rate) > tol or \
            bool(rates and min(abs(x - self.rate) for x in rates) > tol)
        if bad:
            self.rate_problem = _rate_text(self.drv, self.rate, got, rates, err)
        elif abs(got - self.rate) > 1e-6 * self.rate:
            self.rate_note = ('the receiver runs at %.3f S/s for a requested %.0f S/s (%.1f ppm); frequency scales '
                              'are out by that fraction' % (got, self.rate, 1e6 * (got - self.rate) / self.rate))

    def set_freq(self, f):
        self.dev.setFrequency(self.RX, 0, float(f))

    def set_ppm(self, p):
        try:
            self.dev.setFrequencyCorrection(self.RX, 0, float(p))
        except Exception:
            try:
                self.dev.setFrequency(self.RX, 0, 'CORR', float(p))
            except Exception:
                pass

    def set_gain(self, g, which='RF'):
        g = float(g)
        try:
            if self.drv == 'hackrf':
                name = {'RF': 'AMP', 'IF': 'LNA', 'BB': 'VGA'}[which]
                self.dev.setGain(self.RX, 0, name, g)
            elif which == 'RF':
                if self.drv == 'airspy':
                    g = g / 21.0 * 45.0          # osmosdr linearity index 0-21 -> Soapy total 0-45
                self.dev.setGain(self.RX, 0, g)
        except Exception:
            pass

    def set_agc(self, on):
        try:
            self.dev.setGainMode(self.RX, 0, bool(on))
        except Exception:
            pass

    def set_bw(self, bw):
        if bw:
            try:
                self.dev.setBandwidth(self.RX, 0, float(bw))
            except Exception:
                pass

    def read(self, n):
        self._ensure_stream()
        buf = np.empty(n, np.complex64)
        got = 0
        tries = 0
        while got < n and tries < 50 and not getattr(self, 'abort', False):   # V5.6: stops at once on close
            sr = self.dev.readStream(self.stream, [buf[got:]], n - got, timeoutUs=200000)
            if sr.ret > 0:
                got += sr.ret
            else:
                tries += 1
                if sr.ret == -4:             # V7.8: overflow (samples lost) - counted and reported
                    self.overflows = getattr(self, 'overflows', 0) + 1
                if sr.ret not in (-1, -4):   # timeout / overflow are not fatal
                    time.sleep(0.01)
        return buf[:got]

    def close(self):
        try:
            if self.stream is not None:
                self.dev.deactivateStream(self.stream)
                self.dev.closeStream(self.stream)
        except Exception:
            pass
        self.stream = None
        # RadioScope V5.2: release the receiver, so that it can be opened again at once
        dev, self.dev = getattr(self, 'dev', None), None
        if dev is not None:
            try:
                self.S.Device.unmake(dev)
            except Exception:
                pass


class PyRtlSdrBackend(_Backend):
    name = 'pyrtlsdr'

    def __init__(self, a):
        from rtlsdr import RtlSdr
        idx = int(a.get('rtl', 0) or 0)
        if a.get('serial'):
            idx = RtlSdr.get_device_index_by_serial(a['serial'])
        self.dev = RtlSdr(device_index=idx)
        if _truthy(a.get('bias', '0')):
            try:
                self.dev.set_bias_tee(True)
            except Exception:
                pass
        if a.get('direct_samp'):
            try:
                self.dev.set_direct_sampling(int(a['direct_samp']))
            except Exception:
                pass

    def set_rate(self, r):
        self.dev.sample_rate = float(r)

    def set_freq(self, f):
        self.dev.center_freq = float(f)

    def set_ppm(self, p):
        p = int(round(float(p)))
        if p:
            try:
                self.dev.freq_correction = p
            except Exception:
                pass

    def set_gain(self, g, which='RF'):
        if which == 'RF':
            try:
                self.dev.gain = float(g)
            except Exception:
                pass

    def set_agc(self, on):
        if on:
            self.dev.gain = 'auto'

    def read(self, n):
        n = max(512, (n // 512) * 512)
        # RadioScope V6.1: pyrtlsdr scales the bytes as (x - 127.5) / 127.5; gr-osmosdr (and SoapyRTLSDR) use
        # (x - 127.4) / 128. Converted here, so that levels are the same as in the GNU Radio version.
        x = np.asarray(self.dev.read_samples(n), dtype=np.complex64)
        return (x * np.float32(127.5 / 128.0) + np.complex64((0.1 + 0.1j) / 128.0)).astype(np.complex64)

    def close(self):
        try:
            self.dev.close()
        except Exception:
            pass


class RtlTcpBackend(_Backend):
    name = 'rtl_tcp'

    def __init__(self, a):
        hp = a.get('rtl_tcp') or '127.0.0.1:1234'
        host, _, port = hp.partition(':')
        self.sock = socket.create_connection((host or '127.0.0.1', int(port or 1234)), timeout=5)
        self.sock.settimeout(2)
        hdr = self._recv(12)
        if hdr[:4] != b'RTL0':
            raise RuntimeError('not an rtl_tcp server at %s' % hp)
        if _truthy(a.get('bias', '0')):
            self._cmd(0x0e, 1)
        if a.get('direct_samp'):
            self._cmd(0x09, int(a['direct_samp']))

    def _recv(self, n):
        b = b''
        while len(b) < n:
            c = self.sock.recv(n - len(b))
            if not c:
                raise RuntimeError('rtl_tcp connection closed')
            b += c
        return b

    def _cmd(self, c, v):
        self.sock.sendall(struct.pack('>BI', c, int(v) & 0xffffffff))

    def set_rate(self, r):
        self._cmd(0x02, int(r))

    def set_freq(self, f):
        self._cmd(0x01, int(f))

    def set_ppm(self, p):
        self._cmd(0x05, int(round(float(p))))

    def set_gain(self, g, which='RF'):
        if which == 'RF':
            self._cmd(0x03, 1)
            self._cmd(0x04, int(round(float(g) * 10)))

    def set_agc(self, on):
        self._cmd(0x03, 0 if on else 1)

    def read(self, n):
        b = self._recv(2 * n)
        x = (np.frombuffer(b, dtype=np.uint8).astype(np.float32) - 127.4) / 128.0   # V6.1: as gr-osmosdr's rtl_tcp
        return (x[0::2] + 1j * x[1::2]).astype(np.complex64)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def open_backend(argstr):
    a = parse_args(argstr)
    if 'file' in a:
        return FileBackend(a)
    if 'rtl_tcp' in a:
        return RtlTcpBackend(a)
    errs = []
    try:
        import SoapySDR  # noqa: F401
        have_soapy = True
    except Exception as e:
        have_soapy = False
        errs.append('SoapySDR is not installed (%s): run Install_RadioScope_Run-as-administrator.bat' % e)
    if have_soapy:
        try:
            return SoapyBackend(a)
        except Exception as e:
            if a and 'rtl' not in a:
                raise RuntimeError('cannot open receiver "%s":\n%s' % (argstr, e))
            errs.append('SoapySDR: %s' % e)
    if 'rtl' in a or not a:
        try:
            return PyRtlSdrBackend(a)
        except Exception as e:
            t = str(e)
            if 'dithering' in t or 'rtlsdr_set' in t:
                t = ('this pyrtlsdr version is too new for the RTL-SDR driver library (%s). Run '
                     'Install_RadioScope_Run-as-administrator.bat again, or: python -m pip install "pyrtlsdr<0.4" "setuptools<82"' % t)
            errs.append('pyrtlsdr (tried when SoapySDR cannot open an RTL-SDR): %s' % t)
    raise RuntimeError('cannot open receiver "%s":\n- %s' % (argstr, '\n- '.join(errs)))


# ------------------------------------------------------------------ messages (RadioScope V5.2)
def _describe(found):
    out = []
    for d in found:
        d = dict(d)
        out.append('%s %s%s' % (d.get('driver', '?'), d.get('label') or d.get('product') or '',
                                (' serial %s' % d['serial']) if d.get('serial') else ''))
    return '; '.join(out) or 'none'


def _not_found_text(drv, S):
    try:
        allf = [dict(x) for x in S.Device.enumerate()]
    except Exception:
        allf = []
    t = 'no %s receiver was found. Receivers SoapySDR can see now: %s.' % (drv or 'SDR', _describe(allf))
    if drv == 'rtlsdr':
        t += (' For an RTL-SDR on Windows: plug it in, close other SDR programs (SDR#, SDR++, HDSDR), and make '
              'sure it uses the WinUSB driver - run Zadig (zadig.akeo.ie), Options > List All Devices, choose '
              '"Bulk-In, Interface (Interface 0)" (or "RTL2838UHIDIR"), select WinUSB, Replace Driver. Then run '
              'Check_RadioScope.bat: the RTL-SDR must be listed under "Receivers found".')
    elif drv == 'airspy':
        t += ' For an Airspy: plug it in (a powered USB port helps) and close SDR# and other SDR programs.'
    else:
        t += ' Check that it is plugged in, has its driver installed and is not in use by another program.'
    return t


def _make_device(S, args, only_one=False):
    # Opens a receiver. Tries again for a few seconds (it may still be held by a program that has just
    # closed), and also with only driver and serial, as some modules refuse extra keys.
    # RadioScope V9.3: when it is the only receiver of its type, also with the driver alone. On Windows an
    # RTL-SDR briefly cannot report its serial number just after it was enumerated (rtlsdr_get_device_usb_strings
    # fails), and a serial that cannot be read then matches nothing ("SoapySDR::Device::make() no match").
    last = None
    full = dict(args)
    tries = [full]
    small = dict((k, v) for k, v in full.items() if k in ('driver', 'serial'))
    if small and small != full:
        tries.append(small)
    if only_one and full.get('driver') and {'driver': full['driver']} not in tries:
        tries.append({'driver': full['driver']})
    for attempt in range(4):
        for t in tries:
            try:
                return S.Device(t)
            except Exception as ex:
                last = ex
        if attempt < 3:
            time.sleep(1.0)
    raise RuntimeError('the %s receiver %s was found but could not be opened (%s). It is usually in use: close '
                       'SDR#, SDR++, HDSDR, SDR Console and any other copy of RadioScope (inside RadioScope only '
                       'one section can use a receiver - see the start-up dialog), then unplug it, wait 5 '
                       'seconds, plug it in again and restart RadioScope.' % (full.get('driver', ''), full.get('label') or full.get('serial') or '',
                                                last))


def _rate_text(drv, want, got, rates, err):
    t = 'the receiver cannot use a sample rate of %g MS/s' % (want / 1e6)
    if err is not None:
        t += ' (%s)' % err
    elif abs(got - want) > 0.01 * want:
        t += ' (it runs at %g MS/s instead, so frequencies and spectra would be wrong)' % (got / 1e6)
    if rates:
        t += '. Rates it offers: %s MS/s' % ', '.join('%g' % (x / 1e6) for x in rates)
    if drv == 'airspy':
        t += '. Airspy Mini: 3, 6 or 10 MS/s; Airspy R2: 2.5 or 10 MS/s'
    t += ('. Restart RadioScope and choose one of these in the start-up dialog (Radio Astronomy Projects: '
          'Sample rate) or in the IF Average / HALO receiver dialog.')
    return t


# ------------------------------------------------------------------ the block
class OsmoSource(Block):
    paced = True

    def __init__(self, e, n, p):
        Block.__init__(self, e, n, p)
        self.out_ports = [(np.dtype(np.complex64), 1)]
        self.be = None
        self.run = False
        self.th = None
        self.lock = threading.Lock()
        self.status = ''
        self._pending = {}                   # V6.1: settings waiting to be applied by the reader thread
        self._plock = threading.Lock()
        self._hand = threading.Lock()        # V6.4: decides who closes the receiver after stop()

    def _apply_all(self):
        p = self.p
        be = self.be
        for fn, key in ((be.set_rate, 'sample_rate'), (be.set_freq, 'freq0'), (be.set_ppm, 'corr0')):
            try:
                if key in p:
                    fn(p[key])
            except Exception as ex:
                self.engine.log('RadioScope %s: %s: %s' % (self.name, key, ex))
        try:
            be.set_agc(_truthy(p.get('gain_mode0', False)))
        except Exception:
            pass
        for key, which in (('gain0', 'RF'), ('if_gain0', 'IF'), ('bb_gain0', 'BB')):
            if key in p:
                try:
                    be.set_gain(p[key], which)
                except Exception:
                    pass
        try:
            be.set_bw(p.get('bw0', 0))
        except Exception:
            pass

    _ORDER = ('sample_rate', 'freq0', 'corr0', 'gain_mode0', 'gain0', 'if_gain0', 'bb_gain0', 'bw0')

    def on_update(self, k, v):
        # RadioScope V6.1 (6 Nov 2026): a setting changed while running (for example ezCol retuning between
        # antenna and reference) is queued and applied by the reader thread between two reads. Before, it waited
        # for the read in progress (up to about 0.1 s) while holding the engine's lock, so all processing stopped
        # at every retune.
        if self.be is None or k not in self._ORDER:
            return
        if self.th is None or not self.th.is_alive():
            self._apply(k, v)
            return
        with self._plock:
            self._pending[k] = v

    def _apply_pending(self):
        with self._plock:
            pend, self._pending = self._pending, {}
        for k in self._ORDER:
            if k in pend:
                self._apply(k, pend[k])

    def _apply(self, k, v):
        try:
            with self.lock:
                if k == 'sample_rate':
                    self.be.set_rate(v)
                elif k == 'freq0':
                    self.be.set_freq(v)
                elif k == 'corr0':
                    self.be.set_ppm(v)
                elif k == 'gain0':
                    self.be.set_gain(v, 'RF')
                elif k == 'if_gain0':
                    self.be.set_gain(v, 'IF')
                elif k == 'bb_gain0':
                    self.be.set_gain(v, 'BB')
                elif k == 'gain_mode0':
                    self.be.set_agc(_truthy(v))
                elif k == 'bw0':
                    self.be.set_bw(v)
        except Exception as ex:
            self.engine.log('RadioScope %s: %s' % (self.name, ex))

    def start(self):
        args = self.p.get('args', '')
        old = getattr(self, '_old_th', None)
        if old is not None and old.is_alive():               # V6.4: the previous run's read is still ending
            old.join(10.0)
        try:
            self.be = open_backend(args)
            self._apply_all()
            if self.p.get('ant0') and hasattr(self.be, 'set_antenna'):
                self.be.set_antenna(str(self.p['ant0']).strip("'\""))
            self.status = 'running (%s)' % self.be.name
            if getattr(self.be, 'rate_note', ''):               # RadioScope V5.4
                self.engine.log('RadioScope %s: %s' % (self.name, self.be.rate_note))
            if getattr(self.be, 'rate_problem', ''):            # RadioScope V5.2
                self.engine.log('RadioScope %s: %s' % (self.name, self.be.rate_problem))
                self.engine.ui_error('Sample rate not available', '%s\n\nDevice: %s' % (self.be.rate_problem, args))
        except Exception as ex:
            self.be = None
            self.status = str(ex)
            self.engine.log('RadioScope %s: %s' % (self.name, ex))
            self.engine.ui_error('Receiver could not be opened', '%s\n\nDevice: %s\n\nThe rest of RadioScope keeps '
                                 'running; this section shows no data.' % (ex, args))
            return
        self.run = True
        self._ev = threading.Event()
        self.th = threading.Thread(target=self._loop, args=(self.be, self._ev), name='RA-Suite-%s' % self.name,
                                   daemon=True)
        self.th.start()

    # RadioScope V6.4 (7 Nov 2026): each run has its own stop event and its own receiver, which only that run's
    # thread reads. The receiver is closed either by stop() once the thread has ended, or by the thread itself
    # when its last read returns - never while a read is running. Before, stop() closed the receiver after
    # 10 s even if a read was still running, and a read thread that was slow to stop could carry on reading
    # from the receiver opened by the next start.
    def _loop(self, be, ev):
        try:
            while not ev.is_set():
                if self._pending and be is self.be:
                    self._apply_pending()
                rate = float(self.p.get('sample_rate', 1e6) or 1e6)
                n = int(max(1024, rate * CHUNK_S))
                try:
                    with self.lock:
                        if ev.is_set():
                            break
                        x = be.read(n)
                except Exception as ex:
                    if ev.is_set():
                        break
                    self.engine.log('RadioScope %s: read error: %s' % (self.name, ex))
                    ev.wait(0.5)
                    continue
                if len(x) and not ev.is_set():
                    self.push(0, x)
                ov = getattr(be, 'overflows', 0)
                if ov and time.time() - getattr(self, '_ov_said', 0) > 30:
                    # V7.8: as GNU Radio prints "O" for each overflow, say how often samples were lost
                    self._ov_said = time.time()
                    self.engine.log('RadioScope %s: receiver overflow - samples lost %d times (the PC did not '
                                    'read in time)' % (self.name, ov))
                    be.overflows = 0
        finally:
            with self._hand:
                be._rs_done = True
                close_now = getattr(be, '_rs_close_pending', False)
            if close_now:
                self._close(be)

    def _close(self, be):
        try:
            be.close()
        except Exception as ex:
            self.engine.log('RadioScope %s: closing the receiver: %s' % (self.name, ex))

    def set_antenna(self, name, chan=0):
        """As osmosdr's set_antenna; applied when the receiver opens if it is not open yet."""
        self.p['ant0'] = name
        if self.be is not None and hasattr(self.be, 'set_antenna'):
            with self.lock:
                self.be.set_antenna(name)

    def stop(self):
        self.run = False
        be, th, ev = self.be, self.th, getattr(self, '_ev', None)
        self.be = None                                          # settings changed from now on wait for start()
        if ev is not None:
            ev.set()
        if be is None:
            return
        be.abort = True                                         # a SoapySDR read stops retrying at once
        if th is not None:
            th.join(3.0)
        with self._hand:
            if th is not None and th.is_alive() and not getattr(be, '_rs_done', False):
                be._rs_close_pending = True                     # the thread closes it when its read returns
                self._old_th = th
                close_now = False
            else:
                close_now = True
        if close_now:
            self._close(be)
        else:
            self.engine.log('RadioScope %s: the receiver read is slow to stop; it is closed when the read ends'
                            % self.name)


REGISTRY = {'osmosdr_source': OsmoSource, 'soapy_custom_source': OsmoSource}
