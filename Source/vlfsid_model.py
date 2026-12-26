# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - the SID network and portable .vlfsid model files  V1.0_151226
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
"""The SID network: a small 1-D convolutional network that looks at a 2-hour window of one VLF channel (40 min before
a candidate onset, 80 min after) and gives (1) the probability that a solar-flare SID starts there and (2) an estimate
of the flare's GOES XRS-B peak flux (log10 W/m2).

Inputs per minute (4 planes): the signal's departure from its pre-window straight-line trend in units of the
pre-window noise (signed log scale), its first difference, cos(solar zenith angle) at the path midpoint, and a
data-present mask.  Static inputs (5): receiver type (UKRAA / SuperSID / loop+Spectrum Lab), frequency, path length.

.vlfsid files follow the .hirfi pattern of 1420MHz Neural Studio: a ZIP with manifest.json, weights.npz (numpy
inference), weights.bin (C++ inference, vlfsid_core), model.pt (PyTorch state, to continue training), train_log.json,
replay.npz (a sample of training windows so later training on new data does not forget) and README.txt.  With each
window go the length of its path and the Sun's height at the middle of the path, so the receiver's position can be
worked out from the file."""
import io, json, zipfile, struct, datetime as _dt
import numpy as np

FORMAT = "vlfsid-model"; FORMAT_VERSION = 1
T_WIN, T_PRE = 120, 40
N_PLANES, N_STATIC = 4, 5
ARCH = [("conv", 4, 16, 5, 1), ("conv", 16, 32, 5, 2), ("conv", 32, 32, 5, 2), ("pool",), ("static",),
        ("dense", 64 + N_STATIC, 32), ("linear", 32, 2)]
RECEIVERS = ("UKRAA", "SSID", "LOOP")

# ------------------------------------------------------------------------------------------ window features
def static_features(receiver, freq_khz, path_km):
    s = np.zeros(N_STATIC, np.float32)
    s[RECEIVERS.index(receiver)] = 1
    s[3] = (freq_khz - 21.0)/3.0
    s[4] = path_km/1000.0
    return s

def window_planes(v, cos_chi, noise_floor):
    """v: T_WIN values (NaN = missing); cos_chi: T_WIN; returns (N_PLANES, T_WIN) float32"""
    t = np.arange(T_WIN, dtype=float)
    ok = np.isfinite(v)
    pre = ok.copy(); pre[T_PRE:] = False
    X = np.zeros((N_PLANES, T_WIN), np.float32)
    if pre.sum() < 20: return None
    c = np.polyfit(t[pre] - T_PRE, v[pre], 1)
    base = np.polyval(c, t - T_PRE)
    sig = max(np.std(v[pre] - base[pre]), noise_floor)
    z = np.where(ok, (v - base)/sig, 0.0)
    z = np.sign(z)*np.log1p(np.abs(z))
    X[0] = z
    X[1] = np.r_[0, np.diff(z)]
    X[2] = cos_chi
    X[3] = ok
    return X

# ------------------------------------------------------------------------------------------ numpy inference
def _conv(x, w, b, s):
    # x (C, L); w (O, C, K); 'same' padding K//2, stride s, relu
    O, C, K = w.shape; p = K//2
    xp = np.pad(x, ((0, 0), (p, p)))
    Lo = (x.shape[1] + 2*p - K)//s + 1
    idx = np.arange(Lo)[:, None]*s + np.arange(K)[None]
    cols = xp[:, idx]                      # C, Lo, K
    y = np.einsum("clk,ock->ol", cols, w) + b[:, None]
    return np.maximum(y, 0)

def forward_numpy(W, X, S):
    """X (B, 4, T), S (B, 5) -> (B, 2): logit of SID probability, log10 peak flux"""
    out = []
    for x, s in zip(X, S):
        h = x
        for i in range(3): h = _conv(h, W[f"c{i}_w"], W[f"c{i}_b"], (1, 2, 2)[i])
        h = np.r_[h.mean(1), h.max(1), s]
        h = np.maximum(W["d0_w"] @ h + W["d0_b"], 0)
        out.append(W["d1_w"] @ h + W["d1_b"])
    return np.array(out, np.float32)

def weights_bin(W):
    b = io.BytesIO(); b.write(b"VLFSID1\0"); b.write(struct.pack("<i", len(ARCH)))
    ci = 0; di = 0
    for L in ARCH:
        if L[0] == "conv":
            w, bb = W[f"c{ci}_w"], W[f"c{ci}_b"]; ci += 1
            b.write(struct.pack("<5i", 1, L[1], L[2], L[3], L[4])); b.write(w.astype("<f4").tobytes()); b.write(bb.astype("<f4").tobytes())
        elif L[0] == "pool": b.write(struct.pack("<5i", 4, 0, 0, 0, 0))
        elif L[0] == "static": b.write(struct.pack("<5i", 5, N_STATIC, 0, 0, 0))
        else:
            w, bb = W[f"d{di}_w"], W[f"d{di}_b"]; di += 1
            b.write(struct.pack("<5i", 2 if L[0] == "dense" else 3, L[1], L[2], 0, 0))
            b.write(w.astype("<f4").tobytes()); b.write(bb.astype("<f4").tobytes())
    return b.getvalue()

class CppNet:
    """the network run by the C++ core (vlfsid_core); falls back to numpy"""
    def __init__(self, W):
        from fastcore import lib
        self.W = W; self.L = lib(); self.h = None
        if self.L:
            buf = weights_bin(W); self._buf = buf
            self.h = self.L.vlf_cnn_load(buf, len(buf))
    def __call__(self, X, S):
        if not self.h: return forward_numpy(self.W, X, S)
        import ctypes
        X = np.ascontiguousarray(X, np.float32); S = np.ascontiguousarray(S, np.float32)
        out = np.zeros((len(X), 2), np.float32)
        F = ctypes.POINTER(ctypes.c_float)
        self.L.vlf_cnn_forward(self.h, X.ctypes.data_as(F), len(X), X.shape[1], X.shape[2], S.ctypes.data_as(F), S.shape[1],
                               out.ctypes.data_as(F), 2)
        return out
    def __del__(self):
        try:
            if self.h: self.L.vlf_cnn_free(self.h)
        except Exception: pass

# ------------------------------------------------------------------------------------------ model files
class ModelPackage:
    def __init__(self, weights, manifest=None, torch_state=None, log=None, replay=None):
        self.W = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.manifest = manifest or {}
        self.torch_state = torch_state; self.log = log or []; self.replay = replay
    @classmethod
    def load(cls, path_or_bytes):
        z = zipfile.ZipFile(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes)
        man = json.loads(z.read("manifest.json"))
        if man.get("format") != FORMAT: raise ValueError("not a .vlfsid model")
        W = dict(np.load(io.BytesIO(z.read("weights.npz"))))
        ts = z.read("model.pt") if "model.pt" in z.namelist() else None
        log = json.loads(z.read("train_log.json")) if "train_log.json" in z.namelist() else []
        rp = dict(np.load(io.BytesIO(z.read("replay.npz")))) if "replay.npz" in z.namelist() else None
        return cls(W, man, ts, log, rp)
    def save(self, path):
        m = dict(self.manifest); m.update(format=FORMAT, format_version=FORMAT_VERSION, arch=[list(a) for a in ARCH],
                                          t_win=T_WIN, t_pre=T_PRE, saved=_dt.datetime.utcnow().isoformat(timespec="seconds"))
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("manifest.json", json.dumps(m, indent=1))
            b = io.BytesIO(); np.savez_compressed(b, **self.W); z.writestr("weights.npz", b.getvalue())
            z.writestr("weights.bin", weights_bin(self.W))
            if self.torch_state: z.writestr("model.pt", self.torch_state)
            z.writestr("train_log.json", json.dumps(self.log))
            if self.replay is not None:
                b = io.BytesIO(); np.savez_compressed(b, **self.replay); z.writestr("replay.npz", b.getvalue())
            z.writestr("README.txt", __doc__)
    def predict(self, X, S, use_cpp=True):
        o = CppNet(self.W)(X, S) if use_cpp else forward_numpy(self.W, X, S)
        p = 1/(1 + np.exp(-o[:, 0]))
        return p, o[:, 1]
