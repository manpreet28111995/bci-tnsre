import json
import os

import numpy as np

import data
import oneshot as O
from config import COMMON_CHANNELS, N_FOLDS, OS_CLIP, OS_DRAWS, RESULTS_DIR

SUBSETS = {
    "all29": COMMON_CHANNELS,
    "sensorimotor8": ["FCz", "FC3", "FC4", "Cz", "C3", "C4", "CP3", "CP4"],
    "centroparietal14": ["Cz", "C3", "C4", "T7", "T8", "CP3", "CP4", "TP7", "TP8", "Pz", "P3", "P4", "P7", "P8"],
    "frontal4": ["Fp1", "Fp2", "F7", "F8"],
}
LEVELS = {"nonprivate": None, "8.8": 8.8, "1.0": 1.0}
SEED = 20261224


def subset_features(clients, names):
    idx = [COMMON_CHANNELS.index(c) for c in names]
    out = []
    for c in clients:
        x = c["x_raw"][:, idx].astype(np.float64)
        x = x - x.mean(axis=1, keepdims=True)
        cov = np.einsum("nct,ndt->cd", x, x) / (x.shape[0] * x.shape[-1])
        val, vec = np.linalg.eigh(cov)
        inv = np.where(val > 1e-8 * val.max(), 1.0 / np.sqrt(np.maximum(val, 1e-30)), 0.0)
        xa = np.clip(np.einsum("cd,ndt->nct", (vec * inv) @ vec.T, x), -10.0, 10.0)
        out.append(O.zscore(O.window_features(xa)))
    return out


def main():
    X, y = data.load_cache()
    clients = [data.make_client(X, y, s) for s in range(X.shape[0])]
    dev, folds = data.split_subjects(X.shape[0])
    res = {}
    for name, chans in SUBSETS.items():
        feats = subset_features(clients, chans)
        acc = {lv: [] for lv in LEVELS}
        for f in range(N_FOLDS):
            test = sorted(int(s) for s in folds[f])
            train = [s for s in range(len(clients)) if s not in set(test)]
            D = np.stack([O.class_direction(feats[s][clients[s]["train"]], clients[s]["y"][clients[s]["train"]]) for s in train])
            for li, (lv, eps) in enumerate(LEVELS.items()):
                if eps is None:
                    ws = [O.release(D, OS_CLIP, 0.0, np.random.RandomState(0))]
                else:
                    z = O.gaussian_z_for_epsilon(eps)
                    rng = np.random.RandomState(SEED + 100 * f + li)
                    ws = [O.release(D, OS_CLIP, z, rng) for _ in range(OS_DRAWS)]
                for s in test:
                    acc[lv].append(float(np.mean([((feats[s] @ w > 0).astype(int) == clients[s]["y"]).mean() for w in ws])))
        res[name] = {"channels": chans, "n_features": int(feats[0].shape[1]), "subjects": [s for f in range(N_FOLDS) for s in sorted(int(v) for v in folds[f])], "accuracy": acc}
        print(name, {lv: round(100 * float(np.mean(v)), 2) for lv, v in acc.items()}, flush=True)
    with open(os.path.join(RESULTS_DIR, "channel_control.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
