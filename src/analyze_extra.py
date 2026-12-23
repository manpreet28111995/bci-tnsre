import json
import os

import numpy as np
from scipy.stats import wilcoxon

import analyze as A
from config import RESULTS_DIR


def paired(a, b):
    d = a - b
    return {"a": float(a.mean()), "b": float(b.mean()), "diff": float(d.mean()), "ci": list(A.boot_ci(d)),
            "p": float(wilcoxon(a, b).pvalue) if np.any(d) else 1.0}


def adjust(tests):
    for t, q in zip(tests.values(), A.holm(np.array([t["p"] for t in tests.values()]))):
        t["p_holm"] = float(q)


def online():
    res = json.load(open(os.path.join(RESULTS_DIR, "online_os.json")))
    acc = {lv: {k: np.array(v) for k, v in modes.items()} for lv, modes in res["accuracy"].items()}
    means = {lv: {k: [float(v.mean()), *A.boot_ci(v)] for k, v in modes.items()} for lv, modes in acc.items()}
    tests = {}
    for lv in acc:
        tests[lv + "|causal-all"] = paired(acc[lv]["causal"], acc[lv]["all"])
        tests[lv + "|first10-all"] = paired(acc[lv]["first10"], acc[lv]["all"])
        tests[lv + "|first30-all"] = paired(acc[lv]["first30"], acc[lv]["all"])
    adjust(tests)
    return {"means": means, "tests": tests, "n": len(next(iter(acc["nonprivate"].values())))}


def channels():
    res = json.load(open(os.path.join(RESULTS_DIR, "channel_control.json")))
    acc = {name: {k: np.array(v) for k, v in r["accuracy"].items()} for name, r in res.items()}
    means = {name: {k: [float(v.mean()), *A.boot_ci(v)] for k, v in modes.items()} for name, modes in acc.items()}
    order = {name: np.argsort(res[name]["subjects"]) for name in res}
    tests = {}
    for name in res:
        if name == "all29":
            continue
        for k in acc[name]:
            tests["%s|%s" % (name, k)] = paired(acc[name][k][order[name]], acc["all29"][k][order["all29"]])
    adjust(tests)
    return {"means": means, "tests": tests, "n_features": {n: r["n_features"] for n, r in res.items()}}


def main():
    res = {"online": online(), "channels": channels()}
    json.dump(res, open(os.path.join(RESULTS_DIR, "summary_extra.json"), "w"), indent=1)
    for part, r in res.items():
        for k, v in r["means"].items():
            print(part, k, {m: [round(100 * x, 1) for x in a] for m, a in v.items()})
        for k, t in r["tests"].items():
            print(part, k, round(100 * t["diff"], 1), [round(100 * x, 1) for x in t["ci"]], "%.4f %.4f" % (t["p"], t["p_holm"]))


if __name__ == "__main__":
    main()
