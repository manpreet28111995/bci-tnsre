import json
import sys
import time

import numpy as np
import torch

import data
from config import *
from fl import (accuracy, client_epsilon, membership_metrics, run_federation, seen_heldout_accuracy, unseen_accuracies)

torch.set_num_threads(1)


def dev_setup():
    X, y = data.load_cache()
    dev, folds = data.split_patients()
    cv = np.concatenate(folds)
    train = [data.make_client(X, y, int(p), 0) for p in cv]
    test = [data.make_client(X, y, int(p), 0) for p in dev]
    return train, test


if __name__ == "__main__":
    train, test = dev_setup()
    print("dev: train clients", len(train), "test (dev) clients", len(test))
    method = sys.argv[1] if len(sys.argv) > 1 else "fedavg"
    kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    seed = int(kw.pop("seed", 0))
    t = time.time()
    m = run_federation(train, method, seed, **kw)
    acc = unseen_accuracies(m, test)
    print(method, kw, "dev unseen acc %.4f" % np.mean(acc), "per-patient", np.round(acc, 2).tolist(), "seen-heldout %.4f" % seen_heldout_accuracy(m, train), "time %.1fs" % (time.time() - t))
