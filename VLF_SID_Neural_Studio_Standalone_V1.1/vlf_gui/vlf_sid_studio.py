# SPDX-License-Identifier: AGPL-3.0-only
# Part of VLF SID Neural Studio - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""VLF SID Neural Studio Standalone - runs the VLF SID Neural Studio flowgraph without GNU Radio.

Author: Andrew Thornett, with the assistance of Claude AI (Anthropic).
This launcher and the engine (grlite) come from 1420MHz Neural Studio / 1420MHz Galaxy Studio Standalone V1.6 / RadioScope Standalone
(Andrew Thornett).

Usage:
    python vlf_sid_studio.py [flowgraph.grc]      start VLF SID Neural Studio
    python vlf_sid_studio.py --small-blocks       start the small blocks version
    python vlf_sid_studio.py --selftest           check the installation and the neural network, then exit
    python vlf_sid_studio.py --check              list which packages are available
"""
import os
import sys
import time
import argparse
import datetime
import traceback

if os.name == 'nt':
    # A conda Python started without "activate" cannot find its own DLLs (numpy's MKL, Qt): another program's copy
    # (for example a libiomp5md.dll in System32) is then loaded instead and numpy can crash. Put this Python's own
    # Library\bin first, as activate does.
    _lib = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(_lib):
        os.environ['PATH'] = _lib + os.pathsep + os.environ.get('PATH', '')
        try:
            os.add_dll_directory(_lib)
        except (AttributeError, OSError):
            pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, 'grlite', 'compat'))   # gnuradio / pmt stand-ins
sys.path.insert(0, HERE)

DEFAULT_GRC = os.path.join(ROOT, 'VLF_SID_Neural_Studio_V1.1.grc')
SMALL_BLOCKS_GRC = os.path.join(ROOT, 'VLF_SID_Neural_Studio_V1.1_small_blocks.grc')
VERSION = 'V1.1 BETA (16 Dec 2026) - EXPERIMENTAL'
os.environ['EZRA_GUI_STANDALONE'] = '1'   # the Manuals window opens at the Standalone manual


def log_dir():
    base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~/.local/share')
    d = os.path.join(base, 'VLF_SID_Neural_Studio')
    os.makedirs(d, exist_ok=True)
    return d


class _Tee(object):
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass

    def flush(self):
        pass


def setup_logging():
    fn = os.path.join(log_dir(), 'vlf_sid_studio.log')
    fh = open(fn, 'w', encoding='utf-8', buffering=1)
    sys.stdout = _Tee(sys.__stdout__, fh)
    sys.stderr = _Tee(sys.__stderr__, fh)
    print('VLF SID Neural Studio %s  -  %s  -  Python %s' % (VERSION, datetime.datetime.now().isoformat(timespec='seconds'),
                                                            sys.version.split()[0]))
    print('Copyright (C) 2026 Andrew Thornett. Free software under the GNU AGPL-3.0, with ABSOLUTELY NO WARRANTY;'
          ' see LICENSE.txt and LICENSING.txt.')
    print('Log file:', fn)
    return fn


ESSENTIAL = ('numpy', 'scipy', 'yaml', 'PyQt5', 'matplotlib')      # VLF SID Neural Studio cannot start without these
OPTIONAL = (('h5py', 'reading GOES files'), ('PIL', 'Spectrum Lab chart screenshots (Pillow)'),
            ('torch', 'training the SID network'), ('pyqtgraph', 'not needed'))


def gui_test():
    """Opens and closes a Qt window off-screen, to show that the window can start."""
    try:
        from PyQt5 import QtWidgets
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(['vlf-sid-studio-check'])
        w = QtWidgets.QWidget()
        w.resize(10, 10)
        w.show()
        app.processEvents()
        w.close()
        import matplotlib  # noqa: F401
        return True, ''
    except Exception as ex:
        return False, str(ex)


def check_packages(verbose=True):
    import importlib.util
    ok = {}
    for m, what in [(m, 'essential') for m in ESSENTIAL] + list(OPTIONAL):
        try:
            ok[m] = importlib.util.find_spec(m) is not None
        except Exception:
            ok[m] = False
        if verbose and m != 'pyqtgraph':
            tag = 'OK' if ok[m] else ('MISSING' if m in ESSENTIAL else '--')
            print('  %-11s: %-7s %s' % (m, tag, '' if m in ESSENTIAL else '(' + what + ')'))
    return ok


def selftest():
    """The calculations on synthetic data: a SID made by a known response to a known flare must be recovered by the
    physics model (C++ core), and the built-in network must give a higher SID probability to it than to a quiet day."""
    print('\nSelf-test of the calculations:')
    try:
        import importlib.util
        import yaml
        import numpy as np
        d = yaml.safe_load(open(DEFAULT_GRC, encoding='utf-8'))
        B = dict((b['name'], b) for b in d['blocks'])
        core = importlib.util.module_from_spec(importlib.util.spec_from_loader('vs_core_selftest', loader=None))
        exec(compile(B['vs_core']['parameters']['source_code'], 'vs_core', 'exec'), core.__dict__)
        dm = importlib.util.module_from_spec(importlib.util.spec_from_loader('vs_default_model_selftest', loader=None))
        exec(compile(B['vs_default_model']['parameters']['source_code'], 'vs_default_model', 'exec'), dm.__dict__)
        L = core.lib()
        print('  C++ core: %s' % (L.vlf_version().decode() if L else 'not available - numpy is used (slower)'))
        # a flare: X-ray flux rising 1.5 decades; the VLF signal answers with tau 5 min, delay 3 min, k = -2.5
        n = 105
        t = np.arange(n, dtype=float)
        xf = np.zeros(n + 10)
        xf[10 + 40:] = 1.5 * np.exp(-np.maximum(t[40:] - 52, 0) / 15.0) * np.clip((t[40:] - 40) / 12.0, 0, 1)
        x = xf[10 - 3:10 - 3 + n]
        y = np.zeros(n)
        for i in range(1, n):
            y[i] = y[i - 1] + (x[i] - y[i - 1]) / 5.0
        rng = np.random.default_rng(3)
        v = 1.0 + 0.002 * (t - 40) - 2.5 * y + 0.02 * rng.standard_normal(n)
        fr = core.fit_response(v, xf, 10, core.TAUS, 6, t_ref=40)
        k, tau, dl = fr[0], fr[1], fr[2]
        print('  physics model: k = %.2f (true -2.5), tau = %g min (true 5), delay = %d min (true 3)' % (k, tau, dl))
        ok1 = abs(k + 2.5) < 0.3 and abs(tau - 5) <= 2 and abs(dl - 3) <= 1
        # the network: the same day with and without the SID
        pkg = core.ModelPackage.load(dm.data())
        T = core.T_WIN
        tm = np.arange(T, dtype=float)
        cz = np.cos(np.radians(40.0)) * np.ones(T)
        quiet = 1.0 + 0.002 * (tm - 40) + 0.02 * rng.standard_normal(T)
        sid = quiet.copy()
        yy = np.zeros(T)
        for i in range(1, T):
            src = 1.5 if 40 <= i < 70 else 1.5 * np.exp(-(i - 70) / 15.0) if i >= 70 else 0.0
            yy[i] = yy[i - 1] + (src - yy[i - 1]) / 5.0
        sid = sid - 0.8 * yy
        Xq = core.window_planes(quiet, cz, 0.01)
        Xs = core.window_planes(sid, cz, 0.01)
        S = core.static_features('UKRAA', 23.4, 635.0)
        p, lf = pkg.predict(np.array([Xq, Xs]), np.array([S, S]))
        print('  network: P(SID) quiet day %.2f, day with a SID %.2f' % (p[0], p[1]))
        ok2 = p[1] > p[0]
        good = ok1 and ok2
        print('  Self-test: %s' % ('OK' if good else 'FAILED'))
        return good
    except Exception:
        traceback.print_exc()
        print('  Self-test: FAILED')
        return False


BUNDLED_GRC_SHA256 = {'VLF_SID_Neural_Studio_V1.1.grc': '741813488f17c56a000cef73a3d7a54b8f642161cdee848f77a80fb1da7e6854', 'VLF_SID_Neural_Studio_V1.1_small_blocks.grc': '92970e3e0a4011d1c0d5d54923ed792c6dcef14d68414189237eb639000862b9'}      # written by the package build


def grc_trust(path):
    """(trusted, reason): True only for the flowgraphs shipped with this program, unchanged."""
    import hashlib
    name = os.path.basename(path)
    want = BUNDLED_GRC_SHA256.get(name)
    if not want or os.path.normcase(os.path.dirname(os.path.abspath(path))) != os.path.normcase(ROOT):
        return False, 'This is not one of the flowgraphs shipped with VLF SID Neural Studio.'
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    if h.hexdigest() != want:
        return False, 'This flowgraph has been changed since it was shipped (its SHA-256 differs).'
    return True, ''


def main():
    ap = argparse.ArgumentParser(description='VLF SID Neural Studio Standalone - VLF SID Neural Studio without GNU Radio')
    ap.add_argument('grc', nargs='?', default=DEFAULT_GRC)
    ap.add_argument('--small-blocks', action='store_true', help='start the small blocks version')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.small_blocks:
        a.grc = SMALL_BLOCKS_GRC
    setup_logging()
    if a.check or a.selftest:
        print('Packages:')
        ok = check_packages()
        missing = [m for m in ESSENTIAL if not ok.get(m)]
        good = not missing
        if missing:
            print('\n  MISSING essential packages: %s - VLF SID Neural Studio cannot start without them.' % ', '.join(missing))
        headless = sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or
                                                             os.environ.get('WAYLAND_DISPLAY') or
                                                             os.environ.get('QT_QPA_PLATFORM'))
        if not missing and headless:
            print('  Window test : skipped - no display (run the check on the desktop to test the window)')
        elif not missing:
            gok, gerr = gui_test()
            print('  Window test : %s' % ('OK' if gok else 'FAILED - %s' % gerr))
            good = good and gok
        if a.selftest and not missing:
            good = selftest() and good
        print('\nAll done.' if good else '\nThe check FAILED - see the lines marked MISSING or FAILED above.')
        return 0 if good else 1
    if not os.path.exists(a.grc):
        print('Flowgraph not found:', a.grc)
        return 2
    trusted, why = grc_trust(a.grc)
    try:
        import matplotlib
        matplotlib.use('Qt5Agg')
    except Exception:
        pass
    from PyQt5 import Qt, QtCore, QtWidgets
    try:
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    except Exception:
        pass
    app = Qt.QApplication(sys.argv)
    app.setApplicationName('VLF SID Neural Studio')
    app.setStyle('Fusion')
    if not trusted:
        # a .grc file is a program - its Python blocks and snippets run when it is opened
        r = QtWidgets.QMessageBox.warning(
            None, 'VLF SID Neural Studio', '%s\n\n%s\n\nA .grc flowgraph contains Python code that runs when it '
            'is opened, with your permissions. Only open flowgraphs from people you trust.\n\nOpen it?' % (a.grc, why),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
        if r != QtWidgets.QMessageBox.Yes:
            return 0
    from grlite.flowgraph import Flowgraph
    print('Loading', a.grc)
    try:
        fg = Flowgraph(a.grc)
    except SystemExit:
        return 0
    except Exception as ex:
        traceback.print_exc()
        QtWidgets.QMessageBox.critical(None, 'VLF SID Neural Studio', 'Could not load the flowgraph:\n\n%s\n\nSee the log '
                                       'file in %s' % (ex, log_dir()))
        return 1
    fg.setWindowTitle(fg.windowTitle() + '   [VLF SID Neural Studio Standalone]')
    fg.start()
    fg.show()
    import signal

    def sig_handler(*args):
        fg.close()
        Qt.QApplication.quit()
    signal.signal(signal.SIGINT, sig_handler)
    timer = Qt.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)
    rc = app.exec_()
    fg.stop()
    return rc


if __name__ == '__main__':
    sys.exit(main())
