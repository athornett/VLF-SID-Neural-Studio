"""Old and new network on the same corrected held-out months, as laid down in decision_rule.txt  V1.4_251226

python score_nn.py          -> score.json, score.log
The held-out windows are made afresh from V1.4's recordings (windows_score.npz), so without the silent transmitters and the second source.  Both networks
were trained before those were known.  The choice between them was made for V1.3 by a rule written down beforehand; V1.4 only measures them again.
The old network is the one inside V1.0-V1.4 (in V1.4 its file is VLF_SID_LRO_V1.2_251226.vlfsid, with the same weights), the new one is VLF_SID_LRO_V1.1_241226.vlfsid.  Scores on daytime windows; 2,000 bootstrap samples
of whole days, the same samples for both."""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.dirname(os.path.dirname(HERE)); V = os.path.join(os.path.dirname(HERE), 'vlf_sid'); find = lambda *n: next(p for p in (os.path.join(WORK, *a, *n) for a in ((), ('Old versions',))) if os.path.exists(p))
sys.dont_write_bytecode = True; sys.path.insert(0, V); os.chdir(V)
from common import *
from vlfsid_model import ModelPackage
from train_vlfsid import auc_score
OLD = os.path.join(os.path.dirname(HERE), 'out', 'models', 'VLF_SID_LRO_V1.2_251226.vlfsid'); NEW = os.path.join(HERE, 'VLF_SID_LRO_V1.1_241226.vlfsid'); N = 2000


def windows():
    p = os.path.join(HERE, 'windows_score.npz')
    if not os.path.exists(p):
        from series import list_channels, load
        from goes import load_flares
        from nn_data import build_windows
        D = build_windows({c: load(c) for c in list_channels()}, load_flares(), RX, None, 1, 3, log=lambda s: None)
        np.savez_compressed(p, **{k: v[D['test']] for k, v in D.items()})
    return dict(np.load(p, allow_pickle=True))


def wauc(y, p, w):
    """area under the ROC curve with whole-number weights (days drawn w times)"""
    u, i = np.unique(p, return_inverse=True); a = np.bincount(i, w*y, len(u)); b = np.bincount(i, w*(1 - y), len(u))
    return float((a*(np.cumsum(b) - b/2)).sum()/(a.sum()*b.sum()))


def scores(y, F, p, f, w):
    """the four scores of decision_rule.txt; y SID window or not, F true log10 flux, p probability, f estimated log10 flux, w weights"""
    mx = (y > 0) & (F >= -5); k = (y == 0) | mx; q = y == 0
    o = np.argsort(-p[q], kind='stable'); c = np.cumsum(w[q][o]); thr = p[q][o][min(np.searchsorted(c, 0.03*c[-1], 'right'), len(c) - 1)]          # 3% of quiet windows lie above
    e = (y > 0) & np.isfinite(F)
    return np.array([wauc(y, p, w), wauc(y[k], p[k], w[k]), (w[mx]*(p[mx] > thr)).sum()/w[mx].sum(), np.sqrt((w[e]*(f[e] - F[e])**2).sum()/w[e].sum())]), float(thr)


def one_day(day='2024-09-20'):
    """training windows from the one day whose SuperSID clock was put right only after the training (-> how many, of how many)"""
    A = np.load(find('VLF_SID_Neural_Studio_Working_Files_V1.3_241226', 'nn', 'windows_all.npz')); k = (A['t']//1440 == int(np.datetime64(day, 'D').astype(int))) & np.char.startswith(A['ch'].astype(str), 'SSID') & ~A['test']
    return [day, int(k.sum()), int((~A['test']).sum())]


def silent_windows():
    """windows that the retrained network learned from (V1.3's windows_all.npz) and that V1.4 would leave out: {kind: [how many, of how many]}"""
    A = np.load(find('VLF_SID_Neural_Studio_Working_Files_V1.3_241226', 'nn', 'windows_all.npz')); k = ~A['test']; ch, t, y = A['ch'].astype(str)[k], A['t'][k].astype(np.int64), A['y'][k] > 0; out = np.zeros(len(t), bool)
    from series import list_channels, load
    for c in np.unique(ch):
        g = load(c)[0]; i = ch == c; u = t[i] if t.max() < 1e8 else t[i]//60; j = np.clip(np.searchsorted(g, u), 0, len(g) - 1); out[i] = np.abs(g[j] - u) > 20
    return dict(sid=[int((out & y).sum()), int(y.sum())], quiet=[int((out & ~y).sum()), int((~y).sum())])


def main():
    D = windows(); day = D['X'][:, 2, 40] > 0.1; X, S = D['X'][day], D['S'][day]; y = (D['y'][day] > 0).astype(float); F = D['logF'][day].astype(float); d = np.unique(D['t'][day]//1440, return_inverse=True)[1]
    P = {}; T = {}
    for n, path in (('old', OLD), ('new', NEW)):
        m = ModelPackage.load(path); p, f = m.predict(X, S)[:2]; P[n] = np.asarray(p, float), np.asarray(f, float); p, f = m.predict(D['X'], D['S'])[:2]; T[n] = auc_score(D['y'], np.asarray(p, float))
    one = np.ones(len(y)); res = {n: scores(y, F, *P[n], one) for n in P}; assert abs(res['old'][0][0] - auc_score(y, P['old'][0])) < 1e-9
    rng = np.random.default_rng(241226); B = {n: [] for n in P}; nd = d.max() + 1
    for _ in range(N):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[d].astype(float)
        for n in P: B[n].append(scores(y, F, *P[n], w)[0])
    B = {n: np.array(b) for n, b in B.items()}; diff = B['new'] - B['old']; lo, hi = np.percentile(diff, [2.5, 97.5], axis=0); sign = np.array([1, 1, 1, -1]); r0, r1 = res['old'][0], res['new'][0]
    names = ['AUC, all flares (main score)', 'AUC, M and X flares', 'M and X flares found at 3% false alarms', 'flare size, rms error (decades)']; out = []
    k = lambda a, b: (y == 0) | ((y > 0) & (F >= a) & (F < b)); cls = {c: k(a, b) for c, a, b in (('C', -6, -5), ('M', -5, -4), ('X', -4, 9))}
    print('held-out daytime windows: %d on %d days, %d of them SIDs (%s)' % (len(y), nd, y.sum(), ', '.join('%d %s' % (y[m].sum(), c) for c, m in cls.items())))
    for i, nme in enumerate(names):
        bad = hi[i] < 0 if sign[i] > 0 else lo[i] > 0; good = lo[i] > 0 if sign[i] > 0 else hi[i] < 0
        out.append(dict(score=nme, old=float(r0[i]), new=float(r1[i]), old_95=np.percentile(B['old'][:, i], [2.5, 97.5]).tolist(), new_95=np.percentile(B['new'][:, i], [2.5, 97.5]).tolist(), difference_95=[float(lo[i]), float(hi[i])], worse_beyond_chance=bool(bad), better_beyond_chance=bool(good)))
        print('%-42s old %.3f  new %.3f  difference %+.3f (95%%: %+.3f to %+.3f)%s' % (nme, r0[i], r1[i], r1[i] - r0[i], lo[i], hi[i], '  WORSE' if bad else '  better' if good else ''))
    go = bool(r1[0] >= r0[0] and not any(o['worse_beyond_chance'] for o in out)); base = float(np.sqrt(np.mean((F[(y > 0)] - F[y > 0].mean())**2)))
    det = lambda n: {c: round(float((P[n][0][m & (y > 0)] > res[n][1]).mean()), 3) for c, m in cls.items() if (m & (y > 0)).any()}
    q = P['old'][0]; quiet = y == 0; at = dict(threshold=0.86, quiet_above=round(float((q[quiet] > 0.86).mean()), 4), found={c: round(float((q[m & (y > 0)] > 0.86).mean()), 3) for c, m in cls.items()})
    J = dict(old_network_at_its_threshold=at, scores=out, adopt_new=go, windows=len(y), days=int(nd), sids=int(y.sum()), sids_by_class={c: int(y[m].sum()) for c, m in cls.items()}, windows_all_hours=int(len(D['y'])),
             per_class={n: {c: auc_score(y[m], P[n][0][m]) for c, m in cls.items() if y[m].any()} for n in P}, all_hours={n: float(v) for n, v in T.items()}, threshold_3pct={n: res[n][1] for n in P},
             found_at_3pct={n: det(n) for n in P}, size_error_of_the_average=base, training_windows_with_a_wrong_clock=one_day(), training_windows_left_out_by_v14=silent_windows())
    json.dump(J, open(os.path.join(HERE, 'score.json'), 'w'), indent=1)
    for q in ('old_network_at_its_threshold', 'per_class', 'all_hours', 'threshold_3pct', 'found_at_3pct', 'size_error_of_the_average', 'training_windows_with_a_wrong_clock', 'training_windows_left_out_by_v14'): print(q, J[q])
    print('RULE: the new network', 'GOES INTO the package' if go else 'stays out; the package keeps the old one')


if __name__ == '__main__':
    main()
