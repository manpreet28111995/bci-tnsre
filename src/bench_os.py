import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression

import data
import data_bnci
import oneshot as O
from config import OS_CLIP, OS_DRAWS, OS_EPS_GRID, RESULTS_DIR

SEED = 20261222


def features(key):
    X, y = data_bnci.load(key)
    out = []
    for s in range(X.shape[0]):
        x = X[s].astype(np.float64)
        W = data.euclidean_alignment(x)
        xa = data.apply_alignment(x.astype(np.float32), W).astype(np.float64)
        out.append(O.zscore(O.window_features(xa)))
    return out, [y[s] for s in range(y.shape[0])]


def direction(f, y, n_classes):
    if n_classes == 2:
        return O.class_direction(f, y)
    return np.concatenate([f[y == c].mean(axis=0) - f.mean(axis=0) for c in range(n_classes)])


def accuracy(w, f, y, n_classes):
    if n_classes == 2:
        return float(((f @ w > 0).astype(int) == y).mean())
    return float(((f @ w.reshape(n_classes, -1).T).argmax(axis=1) == y).mean())


def main():
    res = {}
    for di, key in enumerate(data_bnci.SPECS):
        nc = data_bnci.SPECS[key]["classes"]
        feats, labels = features(key)
        n = len(feats)
        dirs = np.stack([direction(feats[s], labels[s], nc) for s in range(n)])
        out = {"n_subjects": n, "n_features": int(feats[0].shape[1]),
               "median_direction_norm": float(np.median(np.linalg.norm(dirs, axis=1))),
               "nonprivate": [], "tslr_central": [], "eps": {str(e): [] for e in OS_EPS_GRID}}
        for t in range(n):
            train = [s for s in range(n) if s != t]
            w = O.release(dirs[train], OS_CLIP, 0.0, np.random.RandomState(0))
            out["nonprivate"].append(accuracy(w, feats[t], labels[t], nc))
            m = LogisticRegression(C=0.1, max_iter=3000).fit(np.concatenate([feats[s] for s in train]),
                                                            np.concatenate([labels[s] for s in train]))
            out["tslr_central"].append(float(m.score(feats[t], labels[t])))
            for ei, eps in enumerate(OS_EPS_GRID):
                z = O.gaussian_z_for_epsilon(eps)
                rng = np.random.RandomState((SEED + 100000 * di + 1000 * t + ei) % (2 ** 31 - 1))
                out["eps"][str(eps)].append([accuracy(O.release(dirs[train], OS_CLIP, z, rng), feats[t], labels[t], nc)
                                             for _ in range(OS_DRAWS)])
        res[key] = out
        print(key, "p=%d" % out["n_features"], "nonprivate %.4f" % np.mean(out["nonprivate"]),
              "tslr %.4f" % np.mean(out["tslr_central"]),
              {e: round(float(np.mean(v)), 4) for e, v in out["eps"].items()}, flush=True)
    with open(os.path.join(RESULTS_DIR, "bench_oneshot.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
