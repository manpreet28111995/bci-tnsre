import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data
import data_bnci
import eegnet
from eegnet import FastEEGNet, bn_names
from config import RESULTS_DIR

OUT_DIR = os.path.join(RESULTS_DIR, "bench")
CFG = {"rounds": 100, "local_epochs": 2, "lr": 0.005, "momentum": 0.9, "weight_decay": 1e-4, "frac": 0.5,
       "central_epochs": 100, "test_batch": 8, "prox_mu": 1.0, "moon_mu": 1.0, "moon_tau": 0.5, "sam_rho": 0.1}
BATCHES = {"bnci2a": 32, "bnci002": 16, "bnci001": 32}
METHODS = ["central", "fedavg", "fedprox", "scaffold", "moon", "fedbs"]


def aligned_subjects(key):
    X, y = data_bnci.load(key)
    xs = []
    for s in range(X.shape[0]):
        x = X[s].astype(np.float64)
        W = data.euclidean_alignment(x)
        xs.append(eegnet.pack(torch.from_numpy(data.apply_alignment(x.astype(np.float32), W))))
    return xs, [torch.from_numpy(y[s]) for s in range(y.shape[0])]


def sam_step(model, opt, x, y, rho):
    opt.zero_grad()
    F.cross_entropy(model(x), y).backward()
    params = [p for p in model.parameters() if p.grad is not None]
    norm = torch.sqrt(sum((p.grad ** 2).sum() for p in params))
    with torch.no_grad():
        eps = [p.grad * (rho / (norm + 1e-12)) for p in params]
        for p, e in zip(params, eps):
            p.add_(e)
    opt.zero_grad()
    F.cross_entropy(model(x), y).backward()
    with torch.no_grad():
        for p, e in zip(params, eps):
            p.sub_(e)
    opt.step()


def local_train(method, model, x, y, batch, gen, extra):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=CFG["lr"], momentum=CFG["momentum"], weight_decay=CFG["weight_decay"])
    steps = 0
    for _ in range(CFG["local_epochs"]):
        perm = torch.randperm(x.shape[0], generator=gen)
        for s in range(0, x.shape[0], batch):
            ib = perm[s:s + batch]
            if ib.numel() < 2:
                continue
            xb, yb = x[ib], y[ib]
            if method == "fedbs":
                sam_step(model, opt, xb, yb, CFG["sam_rho"])
            else:
                opt.zero_grad()
                if method == "moon":
                    z = model.features(xb)
                    loss = F.cross_entropy(model.head(z), yb)
                    with torch.no_grad():
                        zg = extra["global_model"].features(xb)
                        zp = extra["prev_model"].features(xb)
                    logits = torch.stack([F.cosine_similarity(z, zg), F.cosine_similarity(z, zp)], dim=1) / CFG["moon_tau"]
                    loss = loss + CFG["moon_mu"] * F.cross_entropy(logits, torch.zeros(xb.shape[0], dtype=torch.long))
                else:
                    loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                with torch.no_grad():
                    if method == "fedprox":
                        for p, g in zip(model.parameters(), extra["global_params"]):
                            p.grad.add_(CFG["prox_mu"] * (p - g))
                    if method == "scaffold":
                        for p, c, ci in zip(model.parameters(), extra["c"], extra["ci"]):
                            p.grad.add_(c - ci)
                opt.step()
            steps += 1
    return steps


def mean_states(states):
    out = {}
    for k in states[0]:
        v = torch.stack([s[k].float() for s in states]).mean(dim=0)
        out[k] = v.to(states[0][k].dtype)
    return out


def run_federated(method, xs, ys, n_classes, batch, seed, rounds=None):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    rng = np.random.RandomState(seed + 2)
    n_ch, n_t = xs[0].shape[1], xs[0].shape[2]
    model = FastEEGNet(n_ch, n_t, n_classes, batch_stats=method == "fedbs")
    global_state = copy.deepcopy(model.state_dict())
    n = len(xs)
    m = max(1, int(n * CFG["frac"]))
    local_bn = [None] * n
    bnk = bn_names(model)
    prev = [None] * n
    c = [torch.zeros_like(p) for p in model.parameters()]
    ci = [[torch.zeros_like(p) for p in model.parameters()] for _ in range(n)]
    for _ in range(rounds or CFG["rounds"]):
        chosen = rng.choice(n, m, replace=False)
        states, dcs = [], []
        for k in chosen:
            start = dict(global_state)
            if method == "fedbs" and local_bn[k] is not None:
                start.update(local_bn[k])
            model.load_state_dict(start)
            extra = {}
            if method == "fedprox":
                extra["global_params"] = [p.detach().clone() for p in model.parameters()]
            if method == "moon":
                g = copy.deepcopy(model).eval()
                pv = copy.deepcopy(model)
                pv.load_state_dict(prev[k] if prev[k] is not None else global_state)
                extra = {"global_model": g, "prev_model": pv.eval()}
            if method == "scaffold":
                extra = {"c": c, "ci": ci[k]}
                before = [p.detach().clone() for p in model.parameters()]
            steps = local_train(method, model, xs[k], ys[k], batch, gen, extra)
            st = copy.deepcopy(model.state_dict())
            states.append(st)
            if method == "fedbs":
                local_bn[k] = {name: st[name] for name in bnk}
            if method == "moon":
                prev[k] = st
            if method == "scaffold":
                scale = (1.0 - CFG["momentum"]) / (steps * CFG["lr"])
                new = [ci_p - c_p + (b - p.detach()) * scale for ci_p, c_p, b, p in zip(ci[k], c, before, model.parameters())]
                dcs.append([a - b for a, b in zip(new, ci[k])])
                ci[k] = new
        global_state = mean_states(states)
        if method == "scaffold":
            for i in range(len(c)):
                c[i] = c[i] + sum(d[i] for d in dcs) / n
    model.load_state_dict(global_state)
    return model


def run_central(xs, ys, n_classes, batch, seed, epochs=None):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    x, y = torch.cat(xs), torch.cat(ys)
    model = FastEEGNet(x.shape[1], x.shape[2], n_classes)
    opt = torch.optim.SGD(model.parameters(), lr=CFG["lr"], momentum=CFG["momentum"], weight_decay=CFG["weight_decay"])
    model.train()
    for _ in range(epochs or CFG["central_epochs"]):
        perm = torch.randperm(x.shape[0], generator=gen)
        for s in range(0, x.shape[0], batch):
            ib = perm[s:s + batch]
            if ib.numel() < 2:
                continue
            opt.zero_grad()
            F.cross_entropy(model(x[ib]), y[ib]).backward()
            opt.step()
    return model


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(x[s:s + CFG["test_batch"]]).argmax(1) for s in range(0, x.shape[0], CFG["test_batch"])])
    return float((pred == y).float().mean())


def job_path(key, method, fold, seed):
    return os.path.join(OUT_DIR, "%s_%s_f%02d_s%d.json" % (key, method, fold, seed))


def run_job(key, method, fold, seed, subjects, labels):
    path = job_path(key, method, fold, seed)
    if os.path.exists(path):
        return
    t0 = time.time()
    xs = [x for i, x in enumerate(subjects) if i != fold]
    ys = [y for i, y in enumerate(labels) if i != fold]
    nc = data_bnci.SPECS[key]["classes"]
    if method == "central":
        model = run_central(xs, ys, nc, BATCHES[key], seed)
    else:
        model = run_federated(method, xs, ys, nc, BATCHES[key], seed)
    res = {"dataset": key, "method": method, "test_subject": fold + 1, "seed": seed,
           "accuracy": evaluate(model, subjects[fold], labels[fold]), "seconds": time.time() - t0}
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, path)
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(BATCHES))
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = {}
    jobs = []
    for seed in a.seeds:
        for key in a.datasets:
            for method in a.methods:
                for fold in range(data_bnci.SPECS[key]["subjects"]):
                    jobs.append((key, method, fold, seed))
    for j, (key, method, fold, seed) in enumerate(jobs):
        if j % a.workers != a.worker:
            continue
        if key not in cache:
            cache[key] = aligned_subjects(key)
        run_job(key, method, fold, seed, *cache[key])


if __name__ == "__main__":
    main()
