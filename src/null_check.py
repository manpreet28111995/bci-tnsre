import json
import os

import numpy as np
import torch

import experiments as E
from config import RESULTS_DIR
from fl import membership_metrics
from models import EEGNet


def main():
    X, y, clients, stroke, dev, folds = E.load_all()
    out = {}
    for f in range(2):
        train, test = E.fold_sets(clients, dev, folds, f)
        res = []
        for seed in range(5):
            torch.manual_seed(seed)
            res.append(membership_metrics(EEGNet(), train, test))
        out["fold%d" % f] = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
        print(f, out["fold%d" % f], flush=True)
    json.dump(out, open(os.path.join(RESULTS_DIR, "null_mia_random_init.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
