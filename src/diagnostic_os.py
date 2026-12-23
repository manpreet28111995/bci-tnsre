import json
import os

import numpy as np

import data
import oneshot as O
from config import *
from experiments_os import rng_for


def main():
    X, y = data.load_cache()
    clients = [data.make_client(X, y, s) for s in range(X.shape[0])]
    bank = O.build_bank(clients)
    dev, folds = data.split_subjects(X.shape[0])
    p = bank[0]["f_train"].shape[1]
    rhos, clipped = [], []
    cos = {"%g" % e: [] for e in OS_EPS_GRID}
    for f in range(N_FOLDS):
        ts = set(int(s) for s in folds[f])
        tr = [s for s in range(X.shape[0]) if s not in ts]
        D = O.client_directions(bank, tr)
        s = O.clip_rows(D, OS_CLIP).mean(axis=0)
        rhos.append(float(np.linalg.norm(s) / OS_CLIP))
        clipped.append(float((np.linalg.norm(D, axis=1) > OS_CLIP).mean()))
        for ei, e in enumerate(OS_EPS_GRID):
            z = O.gaussian_z_for_epsilon(e)
            for r in range(OS_DRAWS):
                w = O.release(D, OS_CLIP, z, rng_for(f, ei, r))
                cos["%g" % e].append(float(w @ s / np.linalg.norm(w) / np.linalg.norm(s)))
    rho = float(np.mean(rhos))
    n = len(tr)
    out = {"rho_mean": rho, "rho_folds": rhos, "fraction_clipped": float(np.mean(clipped)), "p": int(p), "n_train": n, "eps": {}}
    for e in OS_EPS_GRID:
        z = O.gaussian_z_for_epsilon(e)
        out["eps"]["%g" % e] = {"z": z, "cos_empirical": float(np.mean(cos["%g" % e])), "cos_predicted": float(rho / np.sqrt(rho ** 2 + p * z ** 2 / n ** 2))}
    json.dump(out, open(os.path.join(RESULTS_DIR, "diagnostic_os.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
