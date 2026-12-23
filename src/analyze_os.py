import json
import os

import numpy as np
from scipy.stats import wilcoxon

import analyze as A
from config import *

RES = A.RES


def per_subject_mean(fold_entries, key, folds_order):
    return np.concatenate([np.mean([d[key] for d in fold_entries[f]], axis=0) for f in folds_order])


def ci(v):
    lo, hi = A.boot_ci(v)
    return [float(np.mean(v)), lo, hi]


def fold_sd(per_subject, size=18):
    return float(np.std([per_subject[i:i + size].mean() for i in range(0, len(per_subject), size)], ddof=1))


def draw_sd(entry_by_fold):
    m = np.array([[np.mean(d["acc"]) for d in entry_by_fold[f]] for f in sorted(entry_by_fold)])
    return float(np.std(m.mean(axis=0), ddof=1))


def summarise_a(out):
    a = json.load(open(os.path.join(RES, "oneshot_a.json")))
    folds = sorted(a["folds"], key=int)
    F = a["folds"]
    ps = {}
    ps["clip_only"] = np.concatenate([F[f]["clip_only"]["acc"] for f in folds])
    ps["no_clip"] = np.concatenate([F[f]["no_clip"]["acc"] for f in folds])
    ps["pooled_lr"] = np.concatenate([F[f]["pooled_lr"]["acc"] for f in folds])
    ps["fedavg_lr"] = np.concatenate([F[f]["fedavg_lr"]["acc"] for f in folds])
    for e in OS_EPS_GRID:
        k = "%g" % e
        ps["dp_%s" % k] = np.concatenate([np.mean([[x for x in d["acc"]] for d in F[f]["dp"][k]["draws"]], axis=0) for f in folds])
        ps["it_%s" % k] = np.concatenate([np.mean([[x for x in d["acc"]] for d in F[f]["dp_iterative"][k]["draws"]], axis=0) for f in folds])
    res = {"accuracy": {}}
    for name, v in ps.items():
        res["accuracy"][name] = {"mean_ci": ci(v), "fold_sd": fold_sd(v)}
    for e in OS_EPS_GRID:
        k = "%g" % e
        res["accuracy"]["dp_%s" % k]["z"] = F["0"]["dp"][k]["z"]
        res["accuracy"]["dp_%s" % k]["draw_sd"] = draw_sd({f: F[f]["dp"][k]["draws"] for f in folds})
        res["accuracy"]["it_%s" % k]["z"] = F["0"]["dp_iterative"][k]["z"]
    runs = A.load_runs()
    folds_sub = A.fold_subjects()
    ref = {}
    for name, prefix in {"central": "main_central", "fedavg": "main_fedavg", "dpfedavg": "main_dpfedavg", "fedprox": "main_fedprox", "dpsgd": "main_dpsgd"}.items():
        ref[name] = A.seed_mean(A.per_subject(runs, prefix, folds_sub))
    ref["tslr"] = np.array([x for f in range(N_FOLDS) for x in runs["tslr_f%d" % f]["unseen_acc"]])
    extra = json.load(open(os.path.join(RES, "summary_bench.json")))["physionet"]
    for name in ("fedbs", "dpfedbs"):
        ref[name] = np.array(extra[name]["per_subject"])
    for name in ref:
        res["accuracy"]["eegnet_" + name] = {"mean_ci": ci(ref[name])}
    pairs = [("dp_1", "dpfedavg", "DP one-shot (eps 1) vs DP-FedAvg EEGNet (eps 8.8)"),
             ("dp_8.8", "dpfedavg", "DP one-shot vs DP-FedAvg EEGNet, both eps 8.8"),
             ("dp_1", "it_1", "DP one-shot vs iterative DP logistic, eps 1"),
             ("dp_8.8", "it_8.8", "DP one-shot vs iterative DP logistic, eps 8.8"),
             ("dp_2", "it_2", "DP one-shot vs iterative DP logistic, eps 2"),
             ("clip_only", "fedavg", "one-shot non-private vs FedAvg EEGNet"),
             ("clip_only", "central", "one-shot non-private vs centralised EEGNet"),
             ("clip_only", "tslr", "one-shot non-private vs pooled TS+LR"),
             ("dp_8.8", "clip_only", "DP one-shot eps 8.8 vs non-private one-shot"),
             ("dp_1", "clip_only", "DP one-shot eps 1 vs non-private one-shot"),
             ("dp_8.8", "dpfedbs", "DP one-shot vs DP-FedBS EEGNet, both eps 8.8"),
             ("dp_1", "dpfedbs", "DP one-shot (eps 1) vs DP-FedBS EEGNet (eps 8.8)"),
             ("clip_only", "fedbs", "one-shot non-private vs FedBS EEGNet")]
    tests = []

    def vec(name):
        return ps[name] if name in ps else ref[name]

    for a_, b_, label in pairs:
        va, vb = vec(a_), vec(b_)
        single = b_ in ("dpsgd", "fedprox")
        d = va - vb
        stat, p = wilcoxon(va, vb)
        tests.append({"a": a_, "b": b_, "label": label, "diff": float(d.mean()), "ci": list(A.boot_ci(d)), "p": float(p)})
    chance = []
    for name in ("dp_0.5", "dp_1", "dp_2", "dp_4", "dp_8.8", "clip_only"):
        stat, p = wilcoxon(ps[name] - 0.5)
        chance.append({"method": name, "mean": float(ps[name].mean()), "p": float(p)})
    allp = np.array([t["p"] for t in tests] + [c["p"] for c in chance])
    adj = A.holm(allp)
    for t, q in zip(tests, adj[:len(tests)]):
        t["p_holm"] = float(q)
    for c, q in zip(chance, adj[len(tests):]):
        c["p_holm"] = float(q)
    res["paired_tests"] = tests
    res["vs_chance"] = chance
    mia = {}
    for label, getter in [("clip_only", lambda f: [F[f]["clip_only"]["mia"]]), ("no_clip", lambda f: [F[f]["no_clip"]["mia"]]), ("pooled_lr", lambda f: [F[f]["pooled_lr"]["mia"]])] + \
            [("dp_%g" % e, (lambda e: lambda f: [d["mia"] for d in F[f]["dp"]["%g" % e]["draws"]])(e)) for e in OS_EPS_GRID] + \
            [("it_%g" % e, (lambda e: lambda f: [d["mia"] for d in F[f]["dp_iterative"]["%g" % e]["draws"]])(e)) for e in OS_EPS_GRID]:
        row = {}
        for k in ("patient_auc", "trial_auc", "trial_tpr1"):
            vals = [float(np.mean([m[k] for m in getter(f)])) for f in folds]
            row[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
        mia[label] = row
    res["mia"] = mia
    sc = {}
    for n in [str(x) for x in OS_SCALE_N]:
        row = {}
        for kind in ("dp", "nonprivate"):
            vals = [float(np.mean(F[f]["scaling"][n][kind])) for f in folds]
            row[kind] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
        sc[n] = row
    res["scaling"] = sc
    stroke = {}
    for label, getter in [("clip_only", lambda f: [F[f]["clip_only"]["stroke"]])] + \
            [("dp_%g" % e, (lambda e: lambda f: [d["stroke"] for d in F[f]["dp"]["%g" % e]["draws"]])(e)) for e in OS_EPS_GRID]:
        per_patient = np.mean([np.mean(getter(f), axis=0) for f in folds], axis=0)
        stat, p = wilcoxon(per_patient - 0.5)
        stroke[label] = {"mean_ci": ci(per_patient), "p": float(p)}
    adj = A.holm(np.array([v["p"] for v in stroke.values()]))
    for (k, v), q in zip(stroke.items(), adj):
        v["p_holm"] = float(q)
    res["stroke"] = stroke
    att = {}
    for k in F["0"]["attack"]:
        att[k] = {m: {"mean": float(np.mean([F[f]["attack"][k][m] for f in folds]))} for m in F["0"]["attack"][k]}
    res["attack"] = att
    out["a"] = res


def summarise_b(out):
    b = json.load(open(os.path.join(RES, "oneshot_b.json")))
    res = {"n_pn": b["config"]["n_pn"], "n_dr": b["config"]["n_dr"]}
    for tag, test_key in (("pn_to_dr", "dr"), ("dr_to_pn", "pn")):
        e = b[tag]
        row = {"n_train": e["n_train"], "n_test": e["test_sizes"][test_key]}
        row["nonprivate"] = ci(np.array(e["nonprivate"][test_key]))
        row["pooled_lr"] = ci(np.array(e["pooled_lr"][test_key]))
        row["dp"] = {}
        for k in e["dp"]:
            v = np.mean([d[test_key] for d in e["dp"][k]["draws"]], axis=0)
            row["dp"][k] = ci(v)
        res[tag] = row
    pooled = {}
    folds = sorted(b["pooled"], key=int)
    for train in ("pooled", "pn_only", "dr_only"):
        for ds in ("pn", "dr"):
            row = {}
            row["n_train"] = float(np.mean([b["pooled"][f][train]["n_train"] for f in folds]))
            row["nonprivate"] = ci(np.concatenate([b["pooled"][f][train]["nonprivate"][ds] for f in folds]))
            row["dp"] = {}
            for k in b["pooled"]["0"][train]["dp"]:
                row["dp"][k] = ci(np.concatenate([np.mean([d[ds] for d in b["pooled"][f][train]["dp"][k]["draws"]], axis=0) for f in folds]))
            pooled["%s_%s" % (train, ds)] = row
    res["pooled"] = pooled
    tests = []
    for ds in ("pn", "dr"):
        for k in ("1", "8.8"):
            va = np.concatenate([np.mean([d[ds] for d in b["pooled"][f]["pooled"]["dp"][k]["draws"]], axis=0) for f in folds])
            for other in ("pn_only", "dr_only"):
                vb = np.concatenate([np.mean([d[ds] for d in b["pooled"][f][other]["dp"][k]["draws"]], axis=0) for f in folds])
                d = va - vb
                stat, p = wilcoxon(va, vb)
                tests.append({"test": ds, "eps": k, "vs": other, "diff": float(d.mean()), "ci": list(A.boot_ci(d)), "p": float(p)})
    adj = A.holm(np.array([t["p"] for t in tests]))
    for t, q in zip(tests, adj):
        t["p_holm"] = float(q)
    res["pooled_tests"] = tests
    out["b"] = res


if __name__ == "__main__":
    out = {}
    summarise_a(out)
    if os.path.exists(os.path.join(RES, "oneshot_b.json")):
        summarise_b(out)
    json.dump(out, open(os.path.join(RES, "summary_os.json"), "w"), indent=1)
    a = out["a"]
    for k in ("clip_only", "dp_8.8", "dp_4", "dp_2", "dp_1", "dp_0.5", "it_1", "eegnet_dpfedavg", "eegnet_fedavg", "eegnet_central", "eegnet_tslr"):
        print(k, np.round(a["accuracy"][k]["mean_ci"], 3))
    for t in a["paired_tests"]:
        print(t["label"], round(t["diff"], 3), np.round(t["ci"], 3), "holm %.4f" % t["p_holm"])
    for c in a["vs_chance"]:
        print(c["method"], round(c["mean"], 3), "holm %.4f" % c["p_holm"])
