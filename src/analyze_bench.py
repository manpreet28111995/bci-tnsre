import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

import analyze as A
import data_bnci
from config import N_FOLDS, RESULTS_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "..", "tables")
KEYS = ["bnci2a", "bnci002", "bnci001"]


def load_bench():
    runs = {}
    for f in glob.glob(os.path.join(RESULTS_DIR, "bench", "*.json")):
        d = json.load(open(f))
        runs.setdefault((d["dataset"], d["method"]), {}).setdefault(d["seed"], {})[d["test_subject"]] = d["accuracy"]
    out = {}
    for (key, method), by_seed in runs.items():
        n = data_bnci.SPECS[key]["subjects"]
        full = {s: v for s, v in by_seed.items() if len(v) == n}
        if not full:
            continue
        out[(key, method)] = (np.array([[full[s][i] for i in range(1, n + 1)] for s in sorted(full)]).mean(axis=0), len(full))
    return out


def benchmark():
    runs = load_bench()
    one = json.load(open(os.path.join(RESULTS_DIR, "bench_oneshot.json")))
    rows = {}
    for key in KEYS:
        o = one[key]
        for method in ("central", "fedavg", "fedbs"):
            if (key, method) in runs:
                rows.setdefault(method, {})[key] = runs[(key, method)][0]
        rows.setdefault("tslr", {})[key] = np.array(o["tslr_central"])
        rows.setdefault("os", {})[key] = np.array(o["nonprivate"])
        for e in ("8.8", "1.0"):
            rows.setdefault("os" + e, {})[key] = np.mean(np.array(o["eps"][e]), axis=1)
    tests = []
    for other in ("central", "fedavg", "fedbs"):
        for key in KEYS + ["all"]:
            ks = KEYS if key == "all" else [key]
            a = np.concatenate([rows["os"][k] for k in ks])
            b = np.concatenate([rows[other][k] for k in ks])
            d = a - b
            tests.append({"vs": other, "dataset": key, "n": len(d), "diff": float(d.mean()), "ci": list(A.boot_ci(d)), "p": float(wilcoxon(a, b).pvalue)})
    for t, q in zip(tests, A.holm(np.array([t["p"] for t in tests]))):
        t["p_holm"] = float(q)
    labels = [("central", "EEGNet, centralised"), ("fedavg", "EEGNet, FedAvg"), ("fedbs", "EEGNet, FedBS~\\cite{jia2024}"), (None, None),
              ("tslr", "Tangent space + LR, pooled"), ("os", "One-shot, non-private"), ("os8.8", "One-shot, $\\varepsilon=8.8$"), ("os1.0", "One-shot, $\\varepsilon=1$")]
    lines, summary = [], {}
    for name, label in labels:
        if name is None:
            lines.append("\\midrule")
            continue
        cells, means = [], []
        for key in KEYS:
            v = 100 * rows[name][key]
            cells.append("%.1f $\\pm$ %.1f" % (v.mean(), v.std(ddof=1)))
            means.append(v.mean())
        summary[name] = {k: float(100 * rows[name][k].mean()) for k in KEYS}
        summary[name]["average"] = float(np.mean(means))
        lines.append("%s & %s & %.1f \\\\" % (label, " & ".join(cells), np.mean(means)))
    head = ("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nMethod & 001-2014 & 002-2014 & 001-2015 & Mean \\\\\n"
            " & 4 classes, $N=9$ & 2 classes, $N=14$ & 2 classes, $N=12$ & \\\\\n\\midrule\n")
    open(os.path.join(TABLES, "bench.tex"), "w").write(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    per_subject = {name: {k: [float(x) for x in rows[name][k]] for k in KEYS} for name in rows}
    return {"summary": summary, "tests": tests, "per_subject": per_subject, "seeds": {"%s_%s" % k: v[1] for k, v in runs.items()}}


def physionet():
    folds = A.fold_subjects()
    out = {}
    for mode in ("fedbs", "dpfedbs"):
        acc = {}
        for f in range(N_FOLDS):
            for path in glob.glob(os.path.join(RESULTS_DIR, "bench_pn", "%s_f%d_s*.json" % (mode, f))):
                d = json.load(open(path))
                for s, a in zip(d["test_ids"], d["accuracy"]):
                    acc.setdefault(s, {})[d["seed"]] = a
        order = [s for f in folds for s in f]
        seeds = set.intersection(*[set(acc[s]) for s in order])
        v = np.array([np.mean([acc[s][k] for k in sorted(seeds)]) for s in order])
        out[mode] = {"per_subject": v.tolist(), "mean_ci": [float(v.mean()), *A.boot_ci(v)], "seeds": len(seeds),
                     "fold_sd": float(np.std([v[i:i + 18].mean() for i in range(0, 90, 18)], ddof=1))}
    return out


def main():
    res = {"bench": benchmark(), "physionet": physionet()}
    json.dump(res, open(os.path.join(RESULTS_DIR, "summary_bench.json"), "w"), indent=1)
    for k, v in res["bench"]["summary"].items():
        print(k, {a: round(b, 1) for a, b in v.items()})
    for t in res["bench"]["tests"]:
        print(t["vs"], t["dataset"], round(100 * t["diff"], 1), [round(100 * x, 1) for x in t["ci"]], "p %.4f holm %.4f" % (t["p"], t["p_holm"]))
    for k, v in res["physionet"].items():
        print(k, v["seeds"], [round(100 * x, 1) for x in v["mean_ci"]], round(100 * v["fold_sd"], 1))
    print(res["bench"]["seeds"])


if __name__ == "__main__":
    main()
