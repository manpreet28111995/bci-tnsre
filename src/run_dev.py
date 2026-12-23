import json
import sys
import time

import numpy as np
import torch

import experiments as E
from config import *
from fl import run_federation, train_central, unseen_accuracies

torch.set_num_threads(1)

if __name__ == "__main__":
    X, y, clients, stroke, dev, folds = E.load_all()
    dev_ids = set(dev.tolist())
    train = [c for c in clients if c["subject"] not in dev_ids]
    test = [c for c in clients if c["subject"] in dev_ids]
    method = sys.argv[1]
    kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    seed = int(kw.pop("seed", 0))
    z = kw.pop("z", 0.0)
    t = time.time()
    if method == "central":
        m = train_central(train, seed, **kw)
    elif method == "tslr":
        acc = E.classical(train, test, "tslr")
        print("tslr dev acc %.4f" % np.mean(acc))
        sys.exit()
    else:
        fm = "dpfedavg" if method in ("dpfedavg", "clip_only") else method
        m = run_federation(train, fm, seed, z=z, **kw)
    acc = unseen_accuracies(m, test)
    print(method, kw, "z", z, "dev acc %.4f" % np.mean(acc), "n_dev_subjects", len(test), "trials", len(test) * 45, "time %.0fs" % (time.time() - t), flush=True)
