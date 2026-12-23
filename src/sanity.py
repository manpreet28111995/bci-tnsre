import json
import os

import numpy as np

import experiments as E
from config import RESULTS_DIR
from fl import train_central, unseen_accuracies


def main():
    X, y, clients, stroke, dev, folds = E.load_all()
    out = {}
    for f in (0, 1):
        train, test = E.fold_sets(clients, dev, folds, f)
        rng = np.random.RandomState(7 + f)
        shuffled = []
        for c in train:
            d = dict(c)
            yy = c["y"].copy()
            yy[c["train"]] = rng.permutation(yy[c["train"]])
            d["y"] = yy
            shuffled.append(d)
        model = train_central(shuffled, 0)
        acc = unseen_accuracies(model, test)
        out["fold%d" % f] = {"permuted_label_unseen_mean": float(np.mean(acc))}
        print(f, np.mean(acc), flush=True)
    json.dump(out, open(os.path.join(RESULTS_DIR, "sanity_label_permutation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
