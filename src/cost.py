import glob
import json
import os
import time

import numpy as np

import experiments as E
import integrity
from config import RESULTS_DIR, ROUNDS
from models import EEGNet, n_params


def main():
    runs = [json.loads(l) for f in glob.glob(os.path.join(RESULTS_DIR, "runs_w*.jsonl")) for l in open(f)]
    out = {"parameters": n_params(EEGNet())}
    out["update_bytes_float32"] = out["parameters"] * 4
    for m in ("central", "fedavg", "fedprox", "dpfedavg", "dpsgd"):
        s = [r["seconds"] for r in runs if r["group"] == "main" and r["method"] == m]
        out["job_seconds_median_" + m] = float(np.median(s))
        out["job_seconds_n_" + m] = len(s)
    X, y, clients, stroke, dev, folds = E.load_all()
    x = X[0].astype(np.float64)
    enrol, calib, ev = x[:15], x[15:25], x[25:]
    det = integrity.CovarianceDetector(enrol, calib)
    t0 = time.perf_counter()
    for _ in range(200):
        det.score(ev[:1])
    out["detector_ms_per_window"] = 1000 * (time.perf_counter() - t0) / 200
    t0 = time.perf_counter()
    for _ in range(20):
        integrity.CovarianceDetector(enrol, calib)
    out["detector_enrol_ms"] = 1000 * (time.perf_counter() - t0) / 20
    out["expected_uploads_per_client"] = 0.5 * ROUNDS
    json.dump(out, open(os.path.join(RESULTS_DIR, "cost.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
