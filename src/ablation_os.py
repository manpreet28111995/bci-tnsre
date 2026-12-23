import json
import os

import numpy as np

import data
import oneshot as O
from config import *
from experiments_os import rng_for


def raw_features(X, y, aligned):
    out = {}
    for s in range(X.shape[0]):
        W = None if aligned else np.eye(X.shape[2])
        c = data.make_client(X, y, s, W)
        out[s] = {"f": O.window_features(c["x"].astype(np.float64)), "y": c["y"], "train": c["train"]}
    return out


def local_bank(raw):
    bank = {}
    for s, r in raw.items():
        f, tr = r["f"], r["train"]
        bank[s] = {"f_train": O.zscore(f[tr]), "y_train": r["y"][tr], "f_all": O.zscore(f), "y": r["y"]}
    return bank


def global_bank(raw, train_ids):
    pool = np.concatenate([raw[s]["f"][raw[s]["train"]] for s in train_ids])
    m, sd = pool.mean(axis=0), pool.std(axis=0) + 1e-6
    bank = {}
    for s, r in raw.items():
        f, tr = r["f"], r["train"]
        bank[s] = {"f_train": (f[tr] - m) / sd, "y_train": r["y"][tr], "f_all": (f - m) / sd, "y": r["y"]}
    return bank


def evaluate(bank, train_ids, test_ids, clip, f, tag):
    D = O.client_directions(bank, train_ids)
    res = {}
    res["nonprivate"] = float(np.mean([O.subject_accuracy(O.release(D, clip, 0.0, np.random.RandomState(0)), bank, s) for s in test_ids]))
    for ei, eps in enumerate((1.0, 8.8)):
        z = O.gaussian_z_for_epsilon(eps)
        res["%g" % eps] = float(np.mean([np.mean([O.subject_accuracy(O.release(D, clip, z, rng_for(f, tag, ei, r)), bank, s) for s in test_ids]) for r in range(OS_DRAWS)]))
    return res


def main():
    X, y = data.load_cache()
    dev, folds = data.split_subjects(X.shape[0])
    raw_ea = raw_features(X, y, True)
    raw_no = raw_features(X, y, False)
    out = {"config": {"draws": OS_DRAWS, "clip_grid": [1.0, 2.0, 4.0, 8.0, 16.0]}, "folds": {}}
    for f in range(N_FOLDS):
        test_ids = sorted(int(s) for s in folds[f])
        ts = set(test_ids)
        train_ids = [s for s in range(X.shape[0]) if s not in ts]
        fr = {}
        bank = local_bank(raw_ea)
        for ci, c in enumerate(out["config"]["clip_grid"]):
            fr["clip_%g" % c] = evaluate(bank, train_ids, test_ids, c, f, 10 + ci)
        fr["no_alignment"] = evaluate(local_bank(raw_no), train_ids, test_ids, OS_CLIP, f, 20)
        fr["global_norm"] = evaluate(global_bank(raw_ea, train_ids), train_ids, test_ids, OS_CLIP, f, 21)
        out["folds"][str(f)] = fr
        print("fold", f, flush=True)
    json.dump(out, open(os.path.join(RESULTS_DIR, "ablation_os.json"), "w"))
    keys = list(out["folds"]["0"])
    summ = {}
    for k in keys:
        summ[k] = {m: [float(np.mean([out["folds"][str(f)][k][m] for f in range(N_FOLDS)])), float(np.std([out["folds"][str(f)][k][m] for f in range(N_FOLDS)], ddof=1))] for m in ("nonprivate", "1", "8.8")}
    json.dump(summ, open(os.path.join(RESULTS_DIR, "ablation_os_summary.json"), "w"), indent=1)
    for k, v in summ.items():
        print(k, {m: round(a[0], 3) for m, a in v.items()})


if __name__ == "__main__":
    main()
