import argparse
import json
import os
import time

import numpy as np
import torch
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import data
import integrity
from accountant import noise_for_epsilon
from config import *
from fl import (client_epsilon, membership_metrics, run_federation, sample_epsilon, seen_heldout_accuracy,
                train_central, train_local_only, unseen_accuracies, accuracy)

torch.set_num_threads(1)

HEADLINE_EPS = client_epsilon(HEADLINE_Z)
SAMPLE_Z = noise_for_epsilon(HEADLINE_EPS, 0.5, ROUNDS * 2 * LOCAL_EPOCHS, DELTA)


def load_all():
    X, y = data.load_cache()
    Xs, ys = np.load(data.STROKE_EXT_CACHE)["X"], np.load(data.STROKE_EXT_CACHE)["y"]
    clients = [data.make_client(X, y, s) for s in range(X.shape[0])]
    stroke = [data.make_client(Xs, ys, s) for s in range(Xs.shape[0])]
    dev, folds = data.split_subjects(X.shape[0])
    return X, y, clients, stroke, dev, folds


def fold_sets(clients, dev, folds, f):
    test_ids = set(folds[f].tolist())
    train = [c for c in clients if c["subject"] not in test_ids]
    test = [c for c in clients if c["subject"] in test_ids]
    return train, test


def classical(train, test, kind):
    xtr = np.concatenate([c["x"][c["train"]] for c in train]).astype(np.float64)
    ytr = np.concatenate([c["y"][c["train"]] for c in train])
    if kind == "tslr":
        pipe = make_pipeline(Covariances(estimator="oas"), TangentSpace(), LogisticRegression(C=0.1, max_iter=3000))
    else:
        raise ValueError(kind)
    pipe.fit(xtr, ytr)
    return [float((pipe.predict(c["x"].astype(np.float64)) == c["y"]).mean()) for c in test]


def eval_model(model, train, test, stroke, attack=False, seed=0):
    out = {}
    acc = unseen_accuracies(model, test)
    out["unseen_acc"] = acc
    out["unseen_mean"] = float(np.mean(acc))
    out["seen_heldout"] = seen_heldout_accuracy(model, train)
    out.update(membership_metrics(model, train, test))
    ext = unseen_accuracies(model, stroke)
    out["stroke_ext_mean"] = float(np.mean(ext))
    out["stroke_ext_acc"] = ext
    if attack:
        out["attack"] = integrity.attacked_decoder_eval(model, test, seed)
    return out


def run_job(job, ctx):
    X, y, clients, stroke, dev, folds = ctx
    t0 = time.time()
    m, f, seed = job["method"], job["fold"], job["seed"]
    p = job.get("params", {})
    res = dict(job)
    if m == "local":
        accs = []
        for c in clients:
            model = train_local_only(c, seed)
            accs.append(accuracy(model, c, "held"))
        res["local_heldout_acc"] = accs
        res["local_heldout_mean"] = float(np.mean(accs))
    elif m == "detector":
        ids_test = folds[f].tolist()
        ids_train = [c["subject"] for c in clients if c["subject"] not in set(ids_test)]
        res.update(integrity.detector_eval(X, ids_train, ids_test, seed))
    else:
        train, test = fold_sets(clients, dev, folds, f)
        if m == "tslr":
            acc = classical(train, test, m)
            res["unseen_acc"] = acc
            res["unseen_mean"] = float(np.mean(acc))
        elif m == "central":
            model = train_central(train, seed, **{k: v for k, v in p.items() if k in ("epochs", "lr", "batch")})
            res.update(eval_model(model, train, test, stroke))
        else:
            z = p.get("z", 0.0)
            kw = {k: v for k, v in p.items() if k in ("rounds", "q", "clip", "epochs", "lr", "mu")}
            if m == "dpsgd":
                kw.update(sample_z=SAMPLE_Z, sample_clip=1.0, sample_q=0.5)
                res["eps_sample"] = sample_epsilon(SAMPLE_Z)
                res["sample_z"] = SAMPLE_Z
            fed_method = "dpfedavg" if m in ("dpfedavg", "clip_only") else m
            if m == "clip_only":
                z = 0.0
            q = p.get("q", Q_CLIENTS)
            rounds = p.get("rounds", ROUNDS)
            model = run_federation(train, fed_method, seed, z=z, **kw)
            if fed_method == "dpfedavg" and z > 0:
                res["eps_client"] = client_epsilon(z, rounds=rounds, q=q)
            res.update(eval_model(model, train, test, stroke, attack=job.get("attack", False), seed=seed))
    res["seconds"] = time.time() - t0
    return res


def build_jobs():
    jobs = []
    for seed in SEEDS:
        for f in range(N_FOLDS):
            for m, p in [("fedavg", {}), ("dpfedavg", {"z": HEADLINE_Z}), ("fedprox", {}), ("dpsgd", {}), ("central", {})]:
                if m in ("fedprox", "dpsgd") and seed > 0:
                    continue
                jobs.append({"name": "main_%s_f%d_s%d" % (m, f, seed), "group": "main", "method": m, "fold": f, "seed": seed, "params": p,
                             "attack": m in ("fedavg", "dpfedavg")})
            jobs.append({"name": "detector_f%d_s%d" % (f, seed), "group": "detector", "method": "detector", "fold": f, "seed": seed})
    for f in range(N_FOLDS):
        jobs.append({"name": "tslr_f%d" % f, "group": "main", "method": "tslr", "fold": f, "seed": 0})
    jobs.append({"name": "local_only", "group": "main", "method": "local", "fold": -1, "seed": 0})
    def tag(base, seed):
        return base if seed == 0 else "%s_s%d" % (base, seed)

    for seed in SEEDS:
        for f in range(N_FOLDS):
            for z in NOISE_GRID:
                if z == HEADLINE_Z:
                    continue
                jobs.append({"name": tag("sweep_z%g_f%d" % (z, f), seed), "group": "sweep", "method": "dpfedavg", "fold": f, "seed": seed, "params": {"z": z}})
            jobs.append({"name": tag("sweep_clip_only_f%d" % f, seed), "group": "sweep", "method": "clip_only", "fold": f, "seed": seed, "params": {}})
    for seed in SEEDS:
        for f in range(N_FOLDS):
            for c in CLIP_GRID:
                if c != CLIP:
                    jobs.append({"name": tag("abl_clip%g_f%d" % (c, f), seed), "group": "ablation", "method": "dpfedavg", "fold": f, "seed": seed, "params": {"z": HEADLINE_Z, "clip": c}})
            for q in Q_GRID:
                if q != Q_CLIENTS:
                    jobs.append({"name": tag("abl_q%g_f%d" % (q, f), seed), "group": "ablation", "method": "dpfedavg", "fold": f, "seed": seed, "params": {"z": HEADLINE_Z, "q": q}})
            for e in EPOCH_GRID:
                if e != LOCAL_EPOCHS:
                    jobs.append({"name": tag("abl_ep%d_f%d" % (e, f), seed), "group": "ablation", "method": "dpfedavg", "fold": f, "seed": seed, "params": {"z": HEADLINE_Z, "epochs": e}})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--groups", default="main,detector,sweep,ablation")
    a = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "runs_w%d.jsonl" % a.worker)
    done = set()
    for fn in os.listdir(RESULTS_DIR):
        if fn.startswith("runs_w") and fn.endswith(".jsonl"):
            for line in open(os.path.join(RESULTS_DIR, fn)):
                done.add(json.loads(line)["name"])
    ctx = load_all()
    jobs = [j for j in build_jobs() if j["group"] in a.groups.split(",") and j["name"] not in done]
    jobs = [j for i, j in enumerate(jobs) if i % a.nworkers == a.worker]
    for j in jobs:
        r = run_job(j, ctx)
        with open(out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(j["name"], "%.0fs" % r["seconds"], r.get("unseen_mean"), flush=True)


if __name__ == "__main__":
    main()
