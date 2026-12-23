import itertools
import json
import sys

import numpy as np

import data
import oneshot as O
from config import *


def setup():
    X, y = data.load_cache()
    clients = [data.make_client(X, y, s) for s in range(X.shape[0])]
    dev, folds = data.split_subjects(X.shape[0])
    bank = O.build_bank(clients)
    dev_ids = sorted(int(s) for s in dev)
    train_ids = [s for s in range(X.shape[0]) if s not in set(dev_ids)]
    return bank, train_ids, dev_ids


def dev_acc(w, bank, dev_ids):
    return float(np.mean([O.subject_accuracy(w, bank, s) for s in dev_ids]))


if __name__ == "__main__":
    bank, train_ids, dev_ids = setup()
    mode = sys.argv[1]
    if mode == "oneshot":
        D = O.client_directions(bank, train_ids)
        norms = np.linalg.norm(D, axis=1)
        print("median client direction norm %.3f" % np.median(norms))
        for clip_mult in (0.5, 1.0, 2.0):
            c = float(np.median(norms)) * clip_mult
            row = []
            for eps in (None, 8.8, 4.0, 2.0, 1.0, 0.5):
                z = 0.0 if eps is None else O.gaussian_z_for_epsilon(eps)
                rng = np.random.RandomState(0)
                accs = [dev_acc(O.release(D, c, z, rng), bank, dev_ids) for _ in range(1 if eps is None else 40)]
                row.append("eps=%s %.3f" % ("inf" if eps is None else eps, np.mean(accs)))
            print("clip %.2f (x%.1f median): %s" % (c, clip_mult, " | ".join(row)), flush=True)
    if mode == "lr":
        rng = np.random.RandomState(0)
        z = 2.0
        eps_it = O.client_epsilon(z)
        print("iterative eps at z=2: %.2f" % eps_it)
        for lr, steps, clip, l2 in itertools.product((0.05, 0.2, 0.5), (2, 5), (0.1, 0.3, 1.0), (1e-2,)):
            res = []
            for noisy in (False, True):
                accs = [dev_acc(O.dp_fedavg_logistic(bank, train_ids, np.random.RandomState(r), z, clip, steps, lr, l2, noisy=noisy), bank, dev_ids) for r in range(2 if noisy else 1)]
                res.append(np.mean(accs))
            print("lr %.2f steps %d clip %.1f l2 %.0e: clip-only %.3f | z=2 noisy %.3f" % (lr, steps, clip, l2, res[0], res[1]), flush=True)

    if mode == "lr2":
        from accountant import noise_for_epsilon
        for eps in (1.0, 4.0):
            for rounds, q, clip, lr in itertools.product((3, 10, 30, 60), (0.5, 1.0), (0.03, 0.1), (0.5, 2.0)):
                z = noise_for_epsilon(eps, q, rounds, DELTA)
                accs = [dev_acc(O.dp_fedavg_logistic(bank, train_ids, np.random.RandomState(r), z, clip, 5, lr, 1e-2, rounds=rounds, q=q), bank, dev_ids) for r in range(2)]
                print("eps %.1f rounds %2d q %.1f clip %.2f lr %.1f z %.2f: %.3f" % (eps, rounds, q, clip, lr, z, np.mean(accs)), flush=True)
