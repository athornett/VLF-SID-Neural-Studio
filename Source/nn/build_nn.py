"""Training windows from V1.3's corrected recordings, and the split of decision_rule.txt  V1.3_241226
-> windows_all.npz (test = the held-out months), windows_choose.npz (held-out months removed, test = the choosing months)"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V3 = next((p for p in (os.path.join(os.path.dirname(os.path.dirname(HERE)), *a, 'VLF_SID_Neural_Studio_Working_Files_V1.3_241226', 'vlf_sid') for a in ((), ('Old versions',))) if os.path.isdir(p)), HERE)
sys.dont_write_bytecode = True; sys.path.insert(0, V3); os.chdir(V3)
from common import *
from series import list_channels, load
from goes import load_flares
from nn_data import build_windows
D = build_windows({c: load(c) for c in list_channels()}, load_flares(), RX, None, 1, 3, log=lambda s: print(s, flush=True))
month = np.array([from_unix(m*60).year*12 + from_unix(m*60).month for m in D['t']], np.int64); assert (D['test'] == (month % 5 == 0)).all()
np.savez_compressed(os.path.join(HERE, 'windows_all.npz'), **D)
k = ~D['test']; C = {a: v[k] for a, v in D.items()}; C['test'] = (month % 5 == 2)[k]; np.savez_compressed(os.path.join(HERE, 'windows_choose.npz'), **C)
day = D['X'][:, 2, 40] > 0.1
for n, m in (('training', ~D['test']), ('of these for choosing the seed', month % 5 == 2), ('held out', D['test'])):
    p = m & (D['y'] > 0); print('%-32s %6d windows, %5d SID windows (%d M, %d X), %d quiet by day' % (n, m.sum(), p.sum(), (p & (D['logF'] >= -5) & (D['logF'] < -4)).sum(), (p & (D['logF'] >= -4)).sum(), (m & (D['y'] == 0) & day).sum()))
