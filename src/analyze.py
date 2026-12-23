import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

import data
from config import *
from fl import client_epsilon

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load_runs():
    runs = {}
    for fn in sorted(glob.glob(os.path.join(RES, "runs_w*.jsonl"))):
        for line in open(fn):
            r = json.loads(line)
            runs[r["name"]] = r
    return runs


def fold_subjects(n=105):
    _, folds = data.split_subjects(n)
    return [sorted(int(s) for s in f) for f in folds]


def per_subject(runs, prefix, folds, key="unseen_acc", seeds=SEEDS):
    out = np.full((len(seeds), N_FOLDS * 18), np.nan)
    for i, s in enumerate(seeds):
        for f in range(N_FOLDS):
            r = runs.get("%s_f%d_s%d" % (prefix, f, s))
            if r is not None and key in r:
                out[i, f * 18:(f + 1) * 18] = r[key]
    return out


def seed_mean(arr):
    with np.errstate(all="ignore"):
        return np.nanmean(arr, axis=0)


def boot_ci(v, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    v = np.asarray(v)
    m = v[rng.randint(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def fold_metric(runs, prefix, key, seeds=SEEDS):
    vals = []
    for f in range(N_FOLDS):
        v = [runs["%s_f%d_s%d" % (prefix, f, s)][key] for s in seeds if "%s_f%d_s%d" % (prefix, f, s) in runs and key in runs["%s_f%d_s%d" % (prefix, f, s)]]
        if v:
            vals.append(float(np.mean(v)))
    return vals


def summarise(vals):
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "n": len(vals)}


def main():
    runs = load_runs()
    folds = fold_subjects()
    out = {"n_runs": len(runs)}
    methods = {"central": "main_central", "fedavg": "main_fedavg", "dpfedavg": "main_dpfedavg", "fedprox": "main_fedprox", "dpsgd": "main_dpsgd"}
    ps = {}
    table = {}
    for name, prefix in methods.items():
        arr = per_subject(runs, prefix, folds)
        ps[name] = seed_mean(arr)
        row = {"unseen_mean": None}
        if np.isfinite(ps[name]).all():
            row["unseen_mean"] = float(ps[name].mean())
            row["ci"] = boot_ci(ps[name])
            row["fold_sd"] = float(np.std([ps[name][f * 18:(f + 1) * 18].mean() for f in range(N_FOLDS)], ddof=1))
            row["n_seeds"] = int(np.isfinite(arr).all(axis=1).sum())
        for k in ("mia_trial_auc", "mia_trial_tpr1", "mia_patient_auc", "stroke_ext_mean", "seen_heldout"):
            row[k] = summarise(fold_metric(runs, prefix, k))
        table[name] = row
    tslr = np.array([a for f in range(N_FOLDS) for a in runs.get("tslr_f%d" % f, {}).get("unseen_acc", [])])
    if len(tslr) == N_FOLDS * 18:
        ps["tslr"] = tslr
        table["tslr"] = {"unseen_mean": float(tslr.mean()), "ci": boot_ci(tslr)}
    if "local_only" in runs:
        table["local"] = {"heldout_mean": runs["local_only"]["local_heldout_mean"], "ci": boot_ci(runs["local_only"]["local_heldout_acc"])}
    out["table"] = table
    out["epsilon_headline"] = client_epsilon(HEADLINE_Z)
    if "dpsgd" in table:
        recs = [r for k, r in runs.items() if k.startswith("main_dpsgd")]
        if recs:
            out["dpsgd_eps_sample"] = recs[0].get("eps_sample")
            out["dpsgd_z"] = recs[0].get("sample_z")
    pairs = [("central", "fedavg"), ("fedavg", "dpfedavg"), ("fedavg", "fedprox"), ("dpfedavg", "dpsgd"), ("fedavg", "dpsgd"), ("central", "dpfedavg"), ("tslr", "fedavg"), ("tslr", "central")]
    tests = []
    ps0 = {name: per_subject(runs, prefix, folds, seeds=[0])[0] for name, prefix in methods.items()}
    ps0["tslr"] = ps.get("tslr")
    for a, b in pairs:
        single = a in ("fedprox", "dpsgd") or b in ("fedprox", "dpsgd")
        src = ps0 if single else ps
        if a in src and b in src and src[a] is not None and src[b] is not None and np.isfinite(src[a]).all() and np.isfinite(src[b]).all():
            d = src[a] - src[b]
            if np.allclose(d, 0):
                continue
            stat, p = wilcoxon(src[a], src[b])
            tests.append({"a": a, "b": b, "diff": float(d.mean()), "ci": boot_ci(d), "p": float(p), "seed0_only": bool(single)})
    if tests:
        adj = holm(np.array([t["p"] for t in tests]))
        for t, q in zip(tests, adj):
            t["p_holm"] = float(q)
    out["paired_tests"] = tests
    chance = []
    for name in ps:
        if np.isfinite(ps[name]).all():
            stat, p = wilcoxon(ps[name] - 0.5)
            chance.append({"method": name, "mean": float(ps[name].mean()), "p": float(p)})
    if chance:
        adj = holm(np.array([c["p"] for c in chance]))
        for c, q in zip(chance, adj):
            c["p_holm"] = float(q)
    out["vs_chance"] = chance
    stroke = []
    for name, prefix in methods.items():
        mats = [r["stroke_ext_acc"] for k, r in runs.items() if k.startswith(prefix + "_f") and "stroke_ext_acc" in r]
        if mats:
            v = np.mean(np.array(mats), axis=0)
            stat, p = wilcoxon(v - 0.5)
            stroke.append({"method": name, "mean": float(v.mean()), "ci": boot_ci(v), "p": float(p), "n_runs": len(mats)})
    if stroke:
        adj = holm(np.array([c["p"] for c in stroke]))
        for c, q in zip(stroke, adj):
            c["p_holm"] = float(q)
    out["stroke_vs_chance"] = stroke
    def tag(base, seed):
        return base if seed == 0 else "%s_s%d" % (base, seed)

    def fold_rows(names_by_seed, keys):
        per_fold = []
        for f in range(N_FOLDS):
            recs = [runs[n(f)] for n in names_by_seed if n(f) in runs]
            if recs:
                per_fold.append({k: float(np.mean([r[k] for r in recs])) for k in keys})
        return per_fold

    def agg(per_fold, keys):
        return {k: summarise([p[k] for p in per_fold]) for k in keys}

    keys = ["unseen_mean", "mia_trial_auc", "mia_patient_auc", "mia_trial_tpr1"]
    sweep = {}
    for z in NOISE_GRID:
        if z == HEADLINE_Z:
            fns = [(lambda f, s=s: "main_dpfedavg_f%d_s%d" % (f, s)) for s in SEEDS]
        else:
            fns = [(lambda f, s=s, z=z: tag("sweep_z%g_f%d" % (z, f), s)) for s in SEEDS]
        pf = fold_rows(fns, keys)
        if pf:
            r = agg(pf, keys)
            sweep["%g" % z] = {"eps": client_epsilon(z), "acc": r["unseen_mean"], "mia_trial_auc": r["mia_trial_auc"], "mia_patient_auc": r["mia_patient_auc"],
                               "mia_trial_tpr1": r["mia_trial_tpr1"], "n": len(pf), "n_seeds": sum(1 for s in SEEDS if all(fns[s](f) in runs for f in range(N_FOLDS)))}
    fns = [(lambda f, s=s: tag("sweep_clip_only_f%d" % f, s)) for s in SEEDS]
    pf = fold_rows(fns, keys)
    if pf:
        r = agg(pf, keys)
        sweep["clip_only"] = {"acc": r["unseen_mean"], "mia_trial_auc": r["mia_trial_auc"], "mia_patient_auc": r["mia_patient_auc"], "n": len(pf),
                              "n_seeds": sum(1 for s in SEEDS if all(fns[s](f) in runs for f in range(N_FOLDS)))}
    out["sweep"] = sweep
    det = defaultdict(list)
    for k, r in runs.items():
        if r["method"] == "detector":
            for kk, v in r.items():
                if isinstance(v, float) and kk != "seconds":
                    det[kk].append((r["fold"], r["seed"], v))
    dsum = {}
    for kk, lst in det.items():
        per_fold = defaultdict(list)
        for f, s, v in lst:
            per_fold[f].append(v)
        vals = [float(np.mean(v)) for v in per_fold.values()]
        dsum[kk] = summarise(vals)
    out["detector"] = dsum
    att = {}
    for name in ("fedavg", "dpfedavg"):
        rows = defaultdict(list)
        for f in range(N_FOLDS):
            for s in SEEDS:
                r = runs.get("main_%s_f%d_s%d" % (name, f, s))
                if r and "attack" in r:
                    for kk, v in r["attack"].items():
                        rows[kk].append((f, v))
        res = {}
        for kk, lst in rows.items():
            per_fold = defaultdict(list)
            for f, v in lst:
                per_fold[f].append(v)
            res[kk] = summarise([float(np.nanmean(v)) for v in per_fold.values()])
        att[name] = res
    out["attack"] = att
    abl = {}
    fns = [(lambda f, s=s: "main_dpfedavg_f%d_s%d" % (f, s)) for s in SEEDS]
    pf = fold_rows(fns, keys)
    if pf:
        r = agg(pf, keys)
        abl["base"] = {"acc": r["unseen_mean"], "mia_trial_auc": r["mia_trial_auc"], "eps": client_epsilon(HEADLINE_Z), "n": len(pf)}
    for t, vals in [("clip", CLIP_GRID), ("q", Q_GRID), ("ep", EPOCH_GRID)]:
        default = {"clip": CLIP, "q": Q_CLIENTS, "ep": LOCAL_EPOCHS}[t]
        for v in vals:
            if v == default:
                continue
            name = "abl_%s%g" % (t, v)
            fns = [(lambda f, s=s, name=name: tag("%s_f%d" % (name, f), s)) for s in SEEDS]
            pf = fold_rows(fns, keys)
            if pf:
                r = agg(pf, keys)
                eps = client_epsilon(HEADLINE_Z, q=v) if t == "q" else client_epsilon(HEADLINE_Z)
                abl[name] = {"acc": r["unseen_mean"], "mia_trial_auc": r["mia_trial_auc"], "eps": eps, "n": len(pf),
                             "n_seeds": sum(1 for s in SEEDS if all(fns[s](f) in runs for f in range(N_FOLDS)))}
    out["ablation"] = abl
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_runs", "table", "paired_tests")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
