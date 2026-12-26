"""Trains the SID network on V1.3's corrected windows, as laid down in decision_rule.txt  V1.3_241226
1. seeds 0, 1, 2 without the choosing months; 2. the best of them (daytime AUC on those months) once more on all training months."""
import json, os, subprocess, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); V3 = next((p for p in (os.path.join(os.path.dirname(os.path.dirname(HERE)), *a, 'VLF_SID_Neural_Studio_Working_Files_V1.3_241226', 'vlf_sid') for a in ((), ('Old versions',))) if os.path.isdir(p)), HERE)
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
def start(data, out, seed, name):
    cmd = [sys.executable, os.path.join(V3, 'train_vlfsid.py'), '--data', os.path.join(HERE, data), '--out', os.path.join(HERE, out), '--seed', str(seed), '--steps', '10000', '--name', name]
    return subprocess.Popen(cmd, stdout=open(os.path.join(HERE, out.replace('.vlfsid', '.log')), 'w'), stderr=subprocess.STDOUT, env=env, cwd=V3)
P = [start('windows_choose.npz', 'choose_seed%d.vlfsid' % s, s, 'choosing run, seed %d' % s) for s in range(3)]
for p in P: assert p.wait() == 0, 'training failed'
M = [json.loads(zipfile.ZipFile(os.path.join(HERE, 'choose_seed%d.vlfsid' % s)).read('manifest.json')) for s in range(3)]
for s, m in enumerate(M): print('seed %d: daytime AUC on the choosing months %.4f (%d windows), all windows %.4f' % (s, m['day_auc'], m['n_day'], m['test_auc']), flush=True)
best = max(range(3), key=lambda s: M[s]['day_auc']); json.dump(dict(best=best, day_auc=[m['day_auc'] for m in M]), open(os.path.join(HERE, 'seed_choice.json'), 'w'))
print('chosen: seed', best, flush=True)
p = start('windows_all.npz', 'VLF_SID_LRO_V1.1_241226.vlfsid', best, 'VLF SID LRO V1.1 (241226)'); assert p.wait() == 0
print('final network trained', flush=True)
