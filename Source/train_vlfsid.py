# SPDX-License-Identifier: AGPL-3.0-only
# VLF SID Neural Studio - training the SID network  V1.0_151226
# Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0.
"""Trains (or continues training) the SID network on labelled windows (an .npz made by nn_data.py or by the
program's 'Add my data' step) and writes a .vlfsid model.  Runs as its own process, the same way 1420MHz Neural
Studio trains: progress lines on stdout start with '@@' followed by JSON; create the file <out>.stop to stop early
(the model so far is saved).

  python train_vlfsid.py --data nn_windows.npz --out model.vlfsid [--init old.vlfsid] [--steps 3000] [--seed 0]
"""
import argparse, io, json, os, sys, time
import numpy as np
import vlfsid_model as VM

def progress(**kw): print("@@" + json.dumps(kw), flush=True)

def auc_score(y, p):
    """area under the ROC curve (Mann-Whitney), no scikit-learn needed"""
    y = np.asarray(y) > 0; n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    from scipy.stats import rankdata
    r = rankdata(p)
    return float((r[y].sum() - n1*(n1+1)/2)/(n1*n0))

def make_torch():
    import torch, torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.ModuleList([nn.Conv1d(a, b, k, stride=s, padding=k//2) for _, a, b, k, s in VM.ARCH[:3]])
            self.d0 = nn.Linear(64 + VM.N_STATIC, 32); self.d1 = nn.Linear(32, 2); self.drop = nn.Dropout(0.2)
        def forward(self, x, s):
            for c in self.c: x = torch.relu(c(x))
            h = torch.cat([x.mean(2), x.amax(2), s], 1)
            return self.d1(self.drop(torch.relu(self.d0(h))))
    return torch, Net

def to_numpy_weights(net):
    W = {}
    for i, c in enumerate(net.c):
        W[f"c{i}_w"] = c.weight.detach().numpy().copy(); W[f"c{i}_b"] = c.bias.detach().numpy().copy()
    W["d0_w"] = net.d0.weight.detach().numpy().copy(); W["d0_b"] = net.d0.bias.detach().numpy().copy()
    W["d1_w"] = net.d1.weight.detach().numpy().copy(); W["d1_b"] = net.d1.bias.detach().numpy().copy()
    return W

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--init"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="VLF SID network"); ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    torch, Net = make_torch()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    parts = [dict(np.load(p, allow_pickle=True)) for p in a.data]
    init = VM.ModelPackage.load(a.init) if a.init else None
    if init is not None and init.replay is not None:
        parts.append(init.replay)                         # replay memory: do not forget the earlier data
    keys = ("X", "S", "y", "logF", "test")
    D = {k: np.concatenate([p[k] if k in p else np.zeros(len(p["y"]), bool) for p in parts]) for k in keys}
    tr = ~D["test"].astype(bool); te = D["test"].astype(bool)
    progress(stage="loading", done=1, total=1, n_train=int(tr.sum()), n_test=int(te.sum()), positives=int(D["y"][tr].sum()))
    net = Net()
    if init is not None and init.torch_state:
        net.load_state_dict(torch.load(io.BytesIO(init.torch_state)))
        a.lr = min(a.lr, 4e-4)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    X = torch.tensor(D["X"]); S = torch.tensor(D["S"]); y = torch.tensor(D["y"]); F = torch.tensor(np.nan_to_num(D["logF"], nan=0))
    fm = torch.tensor(np.isfinite(D["logF"]) & (D["y"] > 0)).float()
    itr = np.where(tr)[0]; ite = np.where(te)[0]
    pos_w = float((1 - D["y"][tr]).sum()/max(D["y"][tr].sum(), 1))
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(pos_w, 5.0)))
    log = list(init.log) if init else []
    stopf = a.out + ".stop"; t0 = time.time()
    def evaluate(idx, full=False):
        net.eval()
        with torch.no_grad():
            o = net(X[idx], S[idx]).numpy()
        net.train()
        p = 1/(1+np.exp(-o[:, 0])); yy = D["y"][idx]
        auc = auc_score(yy, p)
        m = (yy > 0) & np.isfinite(D["logF"][idx])
        rms = float(np.sqrt(np.mean((o[m, 1] - D["logF"][idx][m])**2))) if m.any() else float("nan")
        if full:
            day = D["X"][idx, 2, VM.T_PRE] > 0.1                 # cos(zenith) plane: daylit path at the flare time
            ftr = D["logF"][itr][(D["y"][itr] > 0) & np.isfinite(D["logF"][itr])]
            base = float(np.sqrt(np.mean((np.mean(ftr) - D["logF"][idx][m])**2))) if m.any() else float("nan")
            return auc, rms, dict(day_auc=auc_score(yy[day], p[day]) if day.any() else float("nan"),
                                  n_day=int(day.sum()), logF_rms_constant_baseline=base)
        return auc, rms
    for step in range(1, a.steps+1):
        b = rng.choice(itr, 256)
        xb = X[b].clone()
        xb[:, :2] *= torch.tensor(rng.uniform(0.8, 1.25, (len(b), 1, 1)), dtype=torch.float32)   # amplitude jitter
        o = net(xb, S[b])
        loss = bce(o[:, 0], y[b]) + 0.3*((o[:, 1] - F[b])**2*fm[b]).sum()/fm[b].sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == a.steps:
            auc, rms = evaluate(ite) if len(ite) else (float("nan"), float("nan"))
            rec = dict(step=step, loss=float(loss), test_auc=auc, test_logF_rms=rms, t=round(time.time()-t0, 1))
            log.append(rec); progress(stage="train", steps=a.steps, **rec)
        if os.path.exists(stopf):
            os.remove(stopf); progress(stage="stopped", step=step); break
    W = to_numpy_weights(net.eval())
    b = io.BytesIO(); torch.save(net.state_dict(), b)
    # replay memory: up to 3000 windows, balanced
    pi = itr[D["y"][itr] > 0]; ni = itr[D["y"][itr] == 0]
    keep = np.r_[rng.choice(pi, min(len(pi), 1000), replace=False), rng.choice(ni, min(len(ni), 2000), replace=False)]
    replay = {k: D[k][keep] for k in keys}
    auc, rms, extra = evaluate(ite, full=True) if len(ite) else (float("nan"), float("nan"), {})
    man = dict(name=a.name, n_train=int(tr.sum()), n_test=int(te.sum()), test_auc=auc, test_logF_rms_dex=rms, **extra,
               trained_on=[os.path.basename(p) for p in a.data], init=os.path.basename(a.init) if a.init else None)
    VM.ModelPackage(W, man, b.getvalue(), log, replay).save(a.out)
    progress(stage="done", out=a.out, test_auc=auc, test_logF_rms=rms, **extra)

if __name__ == "__main__":
    main()
