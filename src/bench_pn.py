import json
import os
import time

import numpy as np
import torch

import bench
import data
import eegnet
from accountant import epsilon
from config import CLIP, DELTA, N_FOLDS, Q_CLIENTS, RESULTS_DIR, ROUNDS

OUT_DIR = os.path.join(RESULTS_DIR, "bench_pn")
Z_DP = 2.0
BATCH = 16
KT = 32
_CACHE = {}


def load():
    if not _CACHE:
        X, y = data.load_cache()
        clients = [data.make_client(X, y, s) for s in range(X.shape[0])]
        dev, folds = data.split_subjects(X.shape[0])
        for c in clients:
            c["xp"] = eegnet.pack(torch.from_numpy(c["x"]), KT).numpy()
        _CACHE.update(clients=clients, dev=dev, folds=folds)
    return _CACHE["clients"], _CACHE["dev"], _CACHE["folds"]


def split_of(fold):
    clients, dev, folds = load()
    if fold < 0:
        test = [int(s) for s in dev]
    else:
        test = sorted(int(s) for s in folds[fold])
    train = [s for s in range(len(clients)) if s not in set(test)]
    return clients, train, test


def vectorise(state, names):
    return torch.cat([state[k].reshape(-1).float() for k in names])


def run_fedbs(clients, train_ids, seed, lr, private):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    rng = np.random.RandomState(seed + 2)
    x0 = clients[train_ids[0]]["xp"]
    model = eegnet.FastEEGNet(x0.shape[1], x0.shape[2], 2, batch_stats=True, kt=KT)
    names = [n for n, _ in model.named_parameters()]
    shapes = [p.shape for _, p in model.named_parameters()]
    bnk = bench.bn_names(model) & set(names)
    global_vec = vectorise(model.state_dict(), names).clone()
    local_bn = {}
    cfg = dict(bench.CFG)
    bench.CFG.update(lr=lr, momentum=0.0, weight_decay=0.0, local_epochs=2)
    n = len(train_ids)
    norms = []
    for _ in range(ROUNDS):
        if private:
            chosen = [k for k in range(n) if rng.random_sample() < Q_CLIENTS]
        else:
            chosen = rng.choice(n, int(n * Q_CLIENTS), replace=False).tolist()
        total = torch.zeros_like(global_vec)
        for k in chosen:
            c = clients[train_ids[k]]
            idx = c["train"]
            x = torch.from_numpy(c["xp"][idx])
            y = torch.from_numpy(c["y"][idx]).long()
            state = {}
            off = 0
            for name, shape in zip(names, shapes):
                m = int(np.prod(shape))
                state[name] = global_vec[off:off + m].view(shape).clone()
                off += m
            if k in local_bn:
                state.update(local_bn[k])
            model.load_state_dict(state, strict=False)
            bench.local_train("fedbs", model, x, y, BATCH, gen, {})
            st = model.state_dict()
            local_bn[k] = {name: st[name].clone() for name in bnk}
            delta = vectorise(st, names) - global_vec
            if private:
                nrm = float(delta.norm())
                norms.append(nrm)
                delta = delta * min(1.0, CLIP / max(nrm, 1e-12))
            total += delta
        if private:
            noise = torch.from_numpy(rng.standard_normal(global_vec.numel()).astype(np.float32)) * (Z_DP * CLIP)
            global_vec = global_vec + (total + noise) / (Q_CLIENTS * n)
        else:
            global_vec = global_vec + total / max(1, len(chosen))
    bench.CFG.clear()
    bench.CFG.update(cfg)
    off = 0
    state = {}
    for name, shape in zip(names, shapes):
        m = int(np.prod(shape))
        state[name] = global_vec[off:off + m].view(shape).clone()
        off += m
    model.load_state_dict(state, strict=False)
    return model, (float(np.median(norms)) if norms else None)


def job_path(mode, fold, seed, lr):
    return os.path.join(OUT_DIR, "%s_f%d_s%d_lr%g.json" % (mode, fold, seed, lr))


def run_job(mode, fold, seed, lr):
    path = job_path(mode, fold, seed, lr)
    if os.path.exists(path):
        return
    t0 = time.time()
    clients, train_ids, test_ids = split_of(fold)
    private = mode == "dpfedbs"
    model, med = run_fedbs(clients, train_ids, seed, lr, private)
    acc = [bench.evaluate(model, torch.from_numpy(clients[s]["xp"]), torch.from_numpy(clients[s]["y"]).long()) for s in test_ids]
    res = {"mode": mode, "fold": fold, "seed": seed, "lr": lr, "test_ids": test_ids, "accuracy": acc,
           "mean": float(np.mean(acc)), "median_update_norm": med,
           "epsilon": float(epsilon(Z_DP, Q_CLIENTS, ROUNDS, DELTA)) if private else None, "seconds": time.time() - t0}
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    print(mode, fold, seed, lr, round(res["mean"], 4), round(res["seconds"]), flush=True)
