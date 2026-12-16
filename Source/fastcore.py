# LRO VLF SID analysis - ctypes bridge to the C++ core, with numpy fallbacks  V1.0_151226
import ctypes, os, sys, numpy as np

_lib = None
def lib():
    global _lib
    if _lib is not None: return _lib or None
    here = os.path.dirname(os.path.abspath(__file__))
    names = ["vlfsid_core.dll"] if sys.platform.startswith("win") else ["libvlfsid_core.so", "libvlfsid_core.dylib"]
    for d in (here, os.path.join(here, "cpp")):
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                try:
                    L = ctypes.CDLL(p)
                    F = ctypes.POINTER(ctypes.c_float); D = ctypes.POINTER(ctypes.c_double)
                    L.vlf_qdc.argtypes = [F, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, F, F]
                    L.vlf_fit_response.argtypes = [D, ctypes.c_int, D, ctypes.c_int, D, ctypes.c_int, ctypes.c_int, ctypes.c_int, D]
                    L.vlf_cnn_load.restype = ctypes.c_void_p
                    L.vlf_cnn_load.argtypes = [ctypes.c_char_p, ctypes.c_int64]
                    L.vlf_cnn_free.argtypes = [ctypes.c_void_p]
                    L.vlf_cnn_forward.argtypes = [ctypes.c_void_p, F, ctypes.c_int, ctypes.c_int, ctypes.c_int, F,
                                                  ctypes.c_int, F, ctypes.c_int]
                    L.vlf_version.restype = ctypes.c_char_p
                    _lib = L; return L
                except OSError:
                    pass
    _lib = False
    return None

def _fp(a): return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
def _dp(a): return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

def qdc_raw(M, half=7, min_days=4, force_numpy=False):
    """median / robust scatter of each UT minute over +-half neighbouring days (day itself excluded)"""
    M = np.ascontiguousarray(M, np.float32)
    nd, nm = M.shape
    L = None if force_numpy else lib()
    if L:
        Q = np.empty_like(M); S = np.empty_like(M)
        L.vlf_qdc(_fp(M), nd, nm, half, min_days, _fp(Q), _fp(S))
        return Q, S
    Q = np.full_like(M, np.nan); S = np.full_like(M, np.nan)
    for i in range(nd):
        lo, hi = max(0, i-half), min(nd, i+half+1)
        sub = np.delete(M[lo:hi], i-lo, axis=0)
        n = np.isfinite(sub).sum(0)
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore")
            q = np.nanmedian(sub, 0); s = 1.4826*np.nanmedian(np.abs(sub - q), 0)
        q[n < min_days] = np.nan; s[n < min_days] = np.nan
        if np.isfinite(q).sum() < 60: q[:] = np.nan; s[:] = np.nan
        Q[i] = q; S[i] = s
    return Q, S

def fit_response(d, xf, pad, taus, maxdelay, t_ref=0, force_numpy=False):
    """joint fit v = a + b*(t-t_ref)/60 + k*y(t); y = first-order relaxation of the forcing xf (delayed).
       returns (k, tau, delay, ss, kerr, frac_explained, a, b, y_best) or None"""
    from scipy.signal import lfilter
    d = np.ascontiguousarray(d, float); xf = np.ascontiguousarray(xf, float); taus = np.ascontiguousarray(taus, float)
    L = None if force_numpy else lib()
    if L:
        out = np.zeros(8)
        if L.vlf_fit_response(_dp(d), len(d), _dp(xf), pad, _dp(taus), len(taus), maxdelay, int(t_ref), _dp(out)) != 0: return None
        k, tau, dl = out[0], out[1], int(out[2])
        a = 1 - np.exp(-1/tau); y = lfilter([a], [1, -(1-a)], xf[pad-dl: pad-dl+len(d)])
        return (k, tau, dl, out[3], out[4], out[5], out[6], out[7], y)
    ok = np.isfinite(d); n = ok.sum()
    if n < 10: return None
    u = (np.arange(len(d)) - t_ref)/60.0
    B = np.c_[np.ones(n), u[ok]]
    c0 = np.linalg.lstsq(B, d[ok], rcond=None)[0]; ss0 = ((d[ok] - B @ c0)**2).sum()
    best = None
    for dl in range(0, min(maxdelay, pad)+1):
        xs = xf[pad-dl: pad-dl+len(d)]
        for tau in taus:
            al = 1 - np.exp(-1/tau); y = lfilter([al], [1, -(1-al)], xs)
            A = np.c_[B, y[ok]]
            AtA = A.T @ A
            try: x = np.linalg.solve(AtA, A.T @ d[ok]); inv = np.linalg.inv(AtA)[2, 2]
            except np.linalg.LinAlgError: continue
            ss = ((d[ok] - A @ x)**2).sum()
            if best is None or ss < best[0]: best = (ss, x, inv, tau, dl, y)
    if best is None: return None
    ss, x, inv, tau, dl, y = best
    kerr = np.sqrt(max(ss/max(n-4, 1)*inv, 0))
    return (x[2], tau, dl, ss, kerr, 1-ss/ss0 if ss0 > 0 else 0, x[0], x[1], y)
