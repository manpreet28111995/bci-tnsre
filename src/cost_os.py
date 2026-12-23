import json
import os
import time

import numpy as np

import data
import oneshot as O
from config import *


def main():
    X, y = data.load_cache()
    c = data.make_client(X, y, 0)
    reps = 50
    t0 = time.perf_counter()
    for _ in range(reps):
        f = O.zscore(O.window_features(c["x"].astype(np.float64))[c["train"]])
        d = O.class_direction(f, c["y"][c["train"]])
    client = (time.perf_counter() - t0) / reps
    bank = O.build_bank([data.make_client(X, y, s) for s in range(20)])
    D = O.client_directions(bank, list(bank))
    t0 = time.perf_counter()
    for _ in range(200):
        O.release(D, OS_CLIP, 1.0, np.random.RandomState(0))
    server = (time.perf_counter() - t0) / 200
    d_feat = D.shape[1]
    one_shot_values = d_feat
    eeg_params = 1634
    eeg_values = int(round(eeg_params * ROUNDS * Q_CLIENTS))
    cost = json.load(open(os.path.join(RESULTS_DIR, "cost.json"))) if os.path.exists(os.path.join(RESULTS_DIR, "cost.json")) else {}
    out = {"client_seconds": client, "server_seconds": server, "uploaded_values_per_client_oneshot": one_shot_values, "uploaded_values_per_client_eegnet_dpfedavg_expected": eeg_values, "eegnet_cost_json": cost}
    json.dump(out, open(os.path.join(RESULTS_DIR, "cost_os.json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
