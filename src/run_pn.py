import json
import os
import sys

import torch

import bench_pn as P

LRS = {"fedbs": [0.05, 0.1, 0.2, 0.4, 0.8], "dpfedbs": [0.05, 0.1, 0.2, 0.4]}


def chosen_lr(mode):
    scores = {}
    for lr in LRS[mode]:
        with open(P.job_path(mode, -1, 0, lr)) as f:
            scores[lr] = json.load(f)["mean"]
    return max(scores, key=scores.get), scores


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    os.makedirs(P.OUT_DIR, exist_ok=True)
    stage = sys.argv[1]
    if stage == "tune":
        for mode, lrs in LRS.items():
            for lr in lrs:
                P.run_job(mode, -1, 0, lr)
            print("chosen", mode, chosen_lr(mode), flush=True)
    else:
        picked = {mode: chosen_lr(mode)[0] for mode in LRS}
        print("lr", picked, flush=True)
        for seed in [int(s) for s in sys.argv[2:]]:
            for mode in ("fedbs", "dpfedbs"):
                for fold in range(5):
                    P.run_job(mode, fold, seed, picked[mode])


if __name__ == "__main__":
    main()
