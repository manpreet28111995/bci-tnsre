import json
import os

import numpy as np

import data
import oneshot as O
from config import N_FOLDS, OS_CLIP, OS_DRAWS, RESULTS_DIR

K_GRID = [0, 5, 10, 20, 30]
EVAL_START = 30
LEVELS = {"nonprivate": None, "8.8": 8.8, "1.0": 1.0}
SEED = 20261223


def raw_features(x_raw, W):
    return O.window_features(data.apply_alignment(x_raw.astype(np.float32), W).astype(np.float64))


def main():
    X, y = data.load_cache()
    clients = [data.make_client(X, y, s) for s in range(X.shape[0])]
    dev, folds = data.split_subjects(X.shape[0])
    bank = O.build_bank(clients)
    plain = [O.window_features(c["x"].astype(np.float64)) for c in clients]
    modes = ["all"] + ["first%d" % k for k in K_GRID] + ["causal"]
    acc = {lv: {m: [] for m in modes} for lv in LEVELS}
    subjects = []
    weights = {lv: [] for lv in LEVELS}
    for f in range(N_FOLDS):
        test_ids = sorted(int(s) for s in folds[f])
        train_ids = [s for s in range(len(clients)) if s not in set(test_ids)]
        D = O.client_directions(bank, train_ids)
        rel = {}
        for li, (lv, eps) in enumerate(LEVELS.items()):
            if eps is None:
                rel[lv] = [O.release(D, OS_CLIP, 0.0, np.random.RandomState(0))]
            else:
                z = O.gaussian_z_for_epsilon(eps)
                rng = np.random.RandomState(SEED + 100 * f + li)
                rel[lv] = [O.release(D, OS_CLIP, z, rng) for _ in range(OS_DRAWS)]
            weights[lv].append([w.tolist() for w in rel[lv]])
        covs = [np.einsum("nct,ndt->cd", c["x_raw"].astype(np.float64), c["x_raw"].astype(np.float64))
                / (c["x_raw"].shape[0] * c["x_raw"].shape[-1]) for c in (clients[s] for s in train_ids)]
        pop_w, pop_v = np.linalg.eigh(np.mean(covs, axis=0))
        pop_w = np.maximum(pop_w, 1e-6 * pop_w.max())
        W_pop = (pop_v / np.sqrt(pop_w)) @ pop_v.T
        pooled = np.concatenate([plain[s] for s in train_ids])
        for s in test_ids:
            c = clients[s]
            raw = c["x_raw"].astype(np.float64)
            yv = c["y"]
            subjects.append(s)
            variants = {"all": (bank[s]["f_all"][EVAL_START:], yv[EVAL_START:])}
            for k in K_GRID:
                if k == 0:
                    ft = O.zscore(raw_features(raw[EVAL_START:], W_pop), pooled)
                else:
                    Wk = data.euclidean_alignment(raw[:k])
                    ft = O.zscore(raw_features(raw[EVAL_START:], Wk), raw_features(raw[:k], Wk))
                variants["first%d" % k] = (ft, yv[EVAL_START:])
            causal = []
            for t in range(EVAL_START, raw.shape[0]):
                Wt = data.euclidean_alignment(raw[:t + 1])
                fs = raw_features(raw[:t + 1], Wt)
                causal.append(O.zscore(fs)[-1])
            variants["causal"] = (np.stack(causal), yv[EVAL_START:])
            for lv in LEVELS:
                for m, (ft, yt) in variants.items():
                    acc[lv][m].append(float(np.mean([((ft @ w > 0).astype(int) == yt).mean() for w in rel[lv]])))
        print("fold", f, {m: round(float(np.mean(acc["nonprivate"][m])), 4) for m in modes}, flush=True)
    out = {"subjects": subjects, "eval_start": EVAL_START, "k_grid": K_GRID, "accuracy": acc}
    with open(os.path.join(RESULTS_DIR, "online_os.json"), "w") as f:
        json.dump(out, f)
    with open(os.path.join(RESULTS_DIR, "online_weights.json"), "w") as f:
        json.dump(weights, f)
    for lv in LEVELS:
        print(lv, {m: round(100 * float(np.mean(acc[lv][m])), 2) for m in modes})


if __name__ == "__main__":
    main()
