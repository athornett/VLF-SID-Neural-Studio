// SPDX-License-Identifier: AGPL-3.0-only
// VLF SID Neural Studio - C++ core routines  V1.0_151226
// Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
//
// Plain C API, loaded by Python through ctypes (vlfsid_core.dll / libvlfsid_core.so). Every routine has an
// identical pure-numpy version in the Python core, which is used when the library is not present.
//
//   vlf_qdc            quiet-day curve: per day, median and robust scatter (1.4826 MAD) of the same UT minute over the
//                      +-half neighbouring days (the day itself excluded); NaN where fewer than min_days have data.
//   vlf_fit_response   flare response model: d(t) = k * y(t), dy/dt = (x(t - delay) - y)/tau, grid over tau and
//                      delay, k by least squares. Returns k, tau, delay, sum of squares, k error, R^2.
//   vlf_cnn_forward    forward pass of the SID network (1-D convolutions + pooling + dense), weights from
//                      the 'weights.bin' entry of a .vlfsid model.
//
// Build (Windows, no Visual Studio needed):
//   python -m ziglang c++ -O3 -std=c++17 -shared -target x86_64-windows-gnu vlfsid_core.cpp -o vlfsid_core.dll
// Linux / macOS:
//   g++ -O3 -std=c++17 -shared -fPIC vlfsid_core.cpp -o libvlfsid_core.so
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <limits>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

static const float FNAN = std::numeric_limits<float>::quiet_NaN();

API const char* vlf_version() { return "VLF SID Neural Studio core V1.0_151226"; }

// ------------------------------------------------------------------------------------------ quiet-day curve
static float median_inplace(std::vector<float>& v) {
    size_t n = v.size(); if (!n) return FNAN;
    size_t h = n / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    float m = v[h];
    if (n % 2 == 0) { float lo = *std::max_element(v.begin(), v.begin() + h); m = 0.5f * (m + lo); }
    return m;
}

API int vlf_qdc(const float* M, int nd, int nm, int half, int min_days, float* Q, float* S) {
    std::vector<float> col, dev;
    col.reserve(2 * half + 2); dev.reserve(2 * half + 2);
    for (int i = 0; i < nd; ++i) {
        int lo = std::max(0, i - half), hi = std::min(nd, i + half + 1);
        int good = 0;
        for (int m = 0; m < nm; ++m) {
            col.clear();
            for (int j = lo; j < hi; ++j) {
                if (j == i) continue;
                float x = M[(size_t)j * nm + m];
                if (std::isfinite(x)) col.push_back(x);
            }
            if ((int)col.size() < min_days) { Q[(size_t)i * nm + m] = FNAN; S[(size_t)i * nm + m] = FNAN; continue; }
            float q = median_inplace(col);
            dev.clear();
            for (float x : col) dev.push_back(std::fabs(x - q));
            float s = 1.4826f * median_inplace(dev);
            Q[(size_t)i * nm + m] = q; S[(size_t)i * nm + m] = s; ++good;
        }
        if (good < 60) for (int m = 0; m < nm; ++m) { Q[(size_t)i * nm + m] = FNAN; S[(size_t)i * nm + m] = FNAN; }
    }
    return 0;
}

// ------------------------------------------------------------------------------------------ response model
// Joint model  v(t) = a + b*(t - t0)/60 + k*y(t)   (straight-line trend fitted together with the response, so a
// slow diurnal drift is not mistaken for a SID).  d: n samples (NaN = missing), t0 = index t_ref;
// xf: forcing, n + pad samples, xf[pad + t - delay] is used for d[t].
// out: k, tau, delay, ss, k_err, fraction of the trend-only residual explained, a, b.
static bool solve3(double A[3][3], double r[3], double x[3], double inv22[1]) {
    double M[3][4];
    for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) M[i][j] = A[i][j]; M[i][3] = r[i]; }
    // inverse element [2][2] via cofactor
    double det = A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1]) - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])
               + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]);
    if (std::fabs(det) < 1e-300) return false;
    inv22[0] = (A[0][0]*A[1][1]-A[0][1]*A[1][0]) / det;
    for (int c = 0; c < 3; ++c) {
        int p = c; for (int i = c+1; i < 3; ++i) if (std::fabs(M[i][c]) > std::fabs(M[p][c])) p = i;
        if (std::fabs(M[p][c]) < 1e-300) return false;
        for (int j = 0; j < 4; ++j) std::swap(M[c][j], M[p][j]);
        for (int i = 0; i < 3; ++i) if (i != c) { double f = M[i][c]/M[c][c]; for (int j = c; j < 4; ++j) M[i][j] -= f*M[c][j]; }
    }
    for (int i = 0; i < 3; ++i) x[i] = M[i][3]/M[i][i];
    return true;
}

API int vlf_fit_response(const double* d, int n, const double* xf, int pad, const double* taus, int ntau,
                         int maxdelay, int t_ref, double* out) {
    double best = std::numeric_limits<double>::infinity();
    std::vector<double> y(n);
    double bx[3] = {0, 0, 0}, binv = 0, btau = 0; int bdl = 0;
    // trend-only fit (for the explained fraction)
    double S0 = 0, S1 = 0, S2 = 0, R0 = 0, R1 = 0; int nok = 0;
    for (int t = 0; t < n; ++t) if (std::isfinite(d[t])) {
        double u = (t - t_ref) / 60.0; ++nok; S0 += 1; S1 += u; S2 += u*u; R0 += d[t]; R1 += u*d[t];
    }
    if (nok < 10) return -1;
    double dt0 = S0*S2 - S1*S1; double a0 = (R0*S2 - R1*S1)/dt0, b0 = (S0*R1 - S1*R0)/dt0, ss0 = 0;
    for (int t = 0; t < n; ++t) if (std::isfinite(d[t])) { double r = d[t] - a0 - b0*(t - t_ref)/60.0; ss0 += r*r; }
    for (int dl = 0; dl <= maxdelay && dl <= pad; ++dl) {
        for (int it = 0; it < ntau; ++it) {
            double al = 1.0 - std::exp(-1.0 / taus[it]);
            double yy = 0;
            for (int t = 0; t < n; ++t) { yy = (1 - al) * yy + al * xf[pad - dl + t]; y[t] = yy; }
            double A[3][3] = {{0}}, r[3] = {0};
            for (int t = 0; t < n; ++t) if (std::isfinite(d[t])) {
                double c[3] = {1.0, (t - t_ref)/60.0, y[t]};
                for (int i = 0; i < 3; ++i) { r[i] += c[i]*d[t]; for (int j = 0; j < 3; ++j) A[i][j] += c[i]*c[j]; }
            }
            double x[3], inv;
            if (!solve3(A, r, x, &inv)) continue;
            double ss = 0;
            for (int t = 0; t < n; ++t) if (std::isfinite(d[t])) { double e = d[t] - x[0] - x[1]*(t - t_ref)/60.0 - x[2]*y[t]; ss += e*e; }
            if (ss < best) { best = ss; bx[0] = x[0]; bx[1] = x[1]; bx[2] = x[2]; binv = inv; btau = taus[it]; bdl = dl; }
        }
    }
    if (!std::isfinite(best)) return -2;
    double s2 = best / std::max(nok - 4, 1);
    out[0] = bx[2]; out[1] = btau; out[2] = bdl; out[3] = best;
    out[4] = std::sqrt(std::max(s2 * binv, 0.0)); out[5] = ss0 > 0 ? 1 - best/ss0 : 0;
    out[6] = bx[0]; out[7] = bx[1];
    return 0;
}

// ------------------------------------------------------------------------------------------ the network
// weights.bin layout (little endian):
//   char magic[8] = "VLFSID1\0"; int32 nlayers;
//   per layer: int32 type (1 = conv1d+relu, 2 = dense+relu, 3 = dense linear, 4 = global avg+max pool,
//              5 = concat static features), int32 a, b, c, d  (conv: cin, cout, kernel, stride; dense: nin, nout)
//              then float32 weights (cout*cin*k or nout*nin) and float32 bias (cout / nout) for types 1-3.
struct Layer { int type, a, b, c, d; std::vector<float> w, bias; };
struct Net { std::vector<Layer> layers; };

API void* vlf_cnn_load(const unsigned char* buf, int64_t len) {
    if (len < 12 || std::memcmp(buf, "VLFSID1", 7) != 0) return nullptr;
    const unsigned char* p = buf + 8; const unsigned char* end = buf + len;
    auto rd_i = [&](int32_t& v) { if (p + 4 > end) return false; std::memcpy(&v, p, 4); p += 4; return true; };
    int32_t nl; if (!rd_i(nl)) return nullptr;
    Net* net = new Net();
    for (int i = 0; i < nl; ++i) {
        Layer L; int32_t v[5];
        for (int k = 0; k < 5; ++k) if (!rd_i(v[k])) { delete net; return nullptr; }
        L.type = v[0]; L.a = v[1]; L.b = v[2]; L.c = v[3]; L.d = v[4];
        size_t nw = 0, nb = 0;
        if (L.type == 1) { nw = (size_t)L.b * L.a * L.c; nb = L.b; }
        if (L.type == 2 || L.type == 3) { nw = (size_t)L.b * L.a; nb = L.b; }
        if (p + 4 * (nw + nb) > end) { delete net; return nullptr; }
        L.w.resize(nw); L.bias.resize(nb);
        std::memcpy(L.w.data(), p, 4 * nw); p += 4 * nw;
        std::memcpy(L.bias.data(), p, 4 * nb); p += 4 * nb;
        net->layers.push_back(std::move(L));
    }
    return net;
}
API void vlf_cnn_free(void* h) { delete (Net*)h; }

// x: batch x cin x T (float32); stat: batch x nstat; out: batch x nout
API int vlf_cnn_forward(void* h, const float* x, int batch, int cin, int T, const float* stat, int nstat, float* out, int nout) {
    Net* net = (Net*)h; if (!net) return -1;
    for (int bi = 0; bi < batch; ++bi) {
        std::vector<float> cur(x + (size_t)bi * cin * T, x + (size_t)(bi + 1) * cin * T);
        int C = cin, L = T; bool flat = false;
        for (const Layer& ly : net->layers) {
            if (ly.type == 1) {                                   // conv1d, 'same' padding k/2, stride s, relu
                int co = ly.b, k = ly.c, s = ly.d, pad = k / 2;
                int Lo = (L + 2 * pad - k) / s + 1;
                std::vector<float> nx((size_t)co * Lo);
                for (int o = 0; o < co; ++o)
                    for (int t = 0; t < Lo; ++t) {
                        float acc = ly.bias[o];
                        for (int c = 0; c < C; ++c) {
                            const float* wr = &ly.w[((size_t)o * C + c) * k];
                            const float* xr = &cur[(size_t)c * L];
                            for (int j = 0; j < k; ++j) {
                                int ti = t * s + j - pad;
                                if (ti >= 0 && ti < L) acc += wr[j] * xr[ti];
                            }
                        }
                        nx[(size_t)o * Lo + t] = acc > 0 ? acc : 0;
                    }
                cur.swap(nx); C = co; L = Lo;
            } else if (ly.type == 4) {                            // global average + max pool -> 2C
                std::vector<float> nx(2 * C);
                for (int c = 0; c < C; ++c) {
                    float s = 0, m = -1e30f;
                    for (int t = 0; t < L; ++t) { float v = cur[(size_t)c * L + t]; s += v; m = std::max(m, v); }
                    nx[c] = s / L; nx[C + c] = m;
                }
                cur.swap(nx); C = 2 * C; L = 1; flat = true;
            } else if (ly.type == 5) {                            // append static features
                for (int j = 0; j < nstat; ++j) cur.push_back(stat[(size_t)bi * nstat + j]);
                C += nstat;
            } else if (ly.type == 2 || ly.type == 3) {
                int ni = ly.a, no = ly.b;
                if ((int)cur.size() != ni) return -2;
                std::vector<float> nx(no);
                for (int o = 0; o < no; ++o) {
                    float acc = ly.bias[o];
                    for (int i = 0; i < ni; ++i) acc += ly.w[(size_t)o * ni + i] * cur[i];
                    nx[o] = (ly.type == 2 && acc < 0) ? 0 : acc;
                }
                cur.swap(nx); C = no;
            }
        }
        (void)flat;
        for (int j = 0; j < nout && j < (int)cur.size(); ++j) out[(size_t)bi * nout + j] = cur[j];
    }
    return 0;
}
