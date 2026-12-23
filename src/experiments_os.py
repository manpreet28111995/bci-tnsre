import argparse
import json
import os
import time

import numpy as np

import data
import integrity
import oneshot as O
from config import *

DR_OFFSET = 1000


def rng_for(*parts):
    seed = 0
    for p in parts:
        seed = (seed * 1000003 + int(p) + 17) % (2 ** 31 - 1)
    return np.random.RandomState(seed)


def it_cfg(eps):
    return OS_IT_CFG["low"] if eps <= 2.0 else OS_IT_CFG["high"]


def eval_release(w, bank, train_ids, test_ids, stroke_bank=None):
    out = {"acc": [O.subject_accuracy(w, bank, s) for s in test_ids]}
    out["mia"] = O.mia_metrics(w, bank, train_ids, test_ids)
    if stroke_bank is not None:
        out["stroke"] = [O.subject_accuracy(w, stroke_bank, s) for s in sorted(stroke_bank)]
    return out


def attacked_linear_eval(w, clients, seed, alpha=DET_ALPHA):
    rng = np.random.RandomState(seed + 99)
    rows = []
    for c in clients:
        order = integrity.trial_order(len(c["y"]), c["subject"])
        raw = c["x_raw"].astype(np.float64)[order]
        enrol, calib = raw[:ENROL_TRIALS], raw[ENROL_TRIALS:ENROL_TRIALS + CALIB_TRIALS]
        ev = raw[ENROL_TRIALS + CALIB_TRIALS:]
        y = c["y"][order][ENROL_TRIALS + CALIB_TRIALS:]
        det = integrity.CovarianceDetector(enrol, calib, alpha)
        att = integrity.am_injection(ev, rng)
        f_clean = O.zscore(O.window_features(data.apply_alignment(ev.astype(np.float32), c["W"]).astype(np.float64)))
        f_att = O.zscore(O.window_features(data.apply_alignment(att.astype(np.float32), c["W"]).astype(np.float64)))
        pc = (f_clean @ w > 0).astype(int)
        pa = (f_att @ w > 0).astype(int)
        flag_att = det.flag(att)
        flag_clean = det.flag(ev)
        rows.append([float((pc == y).mean()), float((pa == y).mean()), float(1 - flag_clean.mean()), float(1 - flag_att.mean())])
    r = np.array(rows)
    return {k: float(r[:, i].mean()) for i, k in enumerate(["acc_clean", "acc_attacked", "accept_clean", "accept_attacked"])}


def load_banks():
    X, y = data.load_cache()
    clients = [data.make_client(X, y, s) for s in range(X.shape[0])]
    z = np.load(data.STROKE_EXT_CACHE)
    stroke = [data.make_client(z["X"], z["y"], s) for s in range(z["X"].shape[0])]
    dev, folds = data.split_subjects(X.shape[0])
    return clients, stroke, dev, folds


def suite_a(out_path):
    clients, stroke, dev, folds = load_banks()
    bank = O.build_bank(clients)
    sbank = O.build_bank(stroke)
    res = {"config": {"clip": OS_CLIP, "eps_grid": OS_EPS_GRID, "draws": OS_DRAWS, "it_cfg": OS_IT_CFG}, "folds": {}}
    for f in range(N_FOLDS):
        t0 = time.time()
        test_ids = sorted(int(s) for s in folds[f])
        test_set = set(test_ids)
        train_ids = [s for s in range(len(clients)) if s not in test_set]
        D = O.client_directions(bank, train_ids)
        fr = {"test_ids": test_ids}
        fr["clip_only"] = eval_release(O.release(D, OS_CLIP, 0.0, np.random.RandomState(0)), bank, train_ids, test_ids, sbank)
        fr["no_clip"] = eval_release(D.mean(axis=0), bank, train_ids, test_ids, sbank)
        fr["pooled_lr"] = eval_release(O.pooled_logistic(bank, train_ids), bank, train_ids, test_ids, sbank)
        w_fa = O.dp_fedavg_logistic(bank, train_ids, rng_for(f, 1), 0.0, 0.0, OS_IT_CFG["high"]["steps"], OS_IT_CFG["high"]["lr"], OS_IT_CFG["l2"], noisy=False)
        fr["fedavg_lr"] = eval_release(w_fa, bank, train_ids, test_ids, sbank)
        fr["dp"] = {}
        fr["dp_iterative"] = {}
        for ei, eps in enumerate(OS_EPS_GRID):
            z = O.gaussian_z_for_epsilon(eps)
            fr["dp"]["%g" % eps] = {"z": z, "draws": [eval_release(O.release(D, OS_CLIP, z, rng_for(f, ei, r)), bank, train_ids, test_ids, sbank) for r in range(OS_DRAWS)]}
            cfg = it_cfg(eps)
            zi = O.gaussian_z_for_epsilon(eps) * np.sqrt(cfg["rounds"])
            fr["dp_iterative"]["%g" % eps] = {"z": zi, "cfg": cfg, "draws": [eval_release(
                O.dp_fedavg_logistic(bank, train_ids, rng_for(f, ei, 500 + r), zi, cfg["clip"], cfg["steps"], cfg["lr"], OS_IT_CFG["l2"], rounds=cfg["rounds"], q=cfg["q"]),
                bank, train_ids, test_ids, sbank) for r in range(OS_IT_DRAWS)]}
        fr["scaling"] = {}
        z1 = O.gaussian_z_for_epsilon(OS_HEADLINE_EPS)
        for n in OS_SCALE_N:
            accs_dp, accs_np = [], []
            for r in range(OS_DRAWS):
                rng = rng_for(f, 99, n, r)
                pick = np.sort(rng.choice(len(train_ids), n, replace=False)) if n < len(train_ids) else np.arange(len(train_ids))
                Dn = D[pick]
                w_dp = O.release(Dn, OS_CLIP, z1, rng)
                w_np = O.release(Dn, OS_CLIP, 0.0, rng)
                accs_dp.append(float(np.mean([O.subject_accuracy(w_dp, bank, s) for s in test_ids])))
                accs_np.append(float(np.mean([O.subject_accuracy(w_np, bank, s) for s in test_ids])))
            fr["scaling"][str(n)] = {"dp": accs_dp, "nonprivate": accs_np}
        test_clients = [c for c in clients if c["subject"] in test_set]
        w_np = O.release(D, OS_CLIP, 0.0, np.random.RandomState(0))
        fr["attack"] = {"nonprivate": attacked_linear_eval(w_np, test_clients, f)}
        for eps in (OS_HEADLINE_EPS, 8.8):
            z = O.gaussian_z_for_epsilon(eps)
            runs = [attacked_linear_eval(O.release(D, OS_CLIP, z, rng_for(f, 77, int(eps * 10), r)), test_clients, f + r) for r in range(5)]
            fr["attack"]["%g" % eps] = {k: float(np.mean([a[k] for a in runs])) for k in runs[0]}
        res["folds"][str(f)] = fr
        print("fold", f, "%.0fs" % (time.time() - t0), flush=True)
    json.dump(res, open(out_path, "w"))


def bank_from_cache(path, offset):
    z = np.load(path)
    X, y = z["X"], z["y"]
    bank = {}
    for s in range(X.shape[0]):
        c = data.make_client(X, y, s)
        bank[offset + s] = O.build_bank([c])[s]
        del c
    return bank


def load_cross():
    bp = bank_from_cache(data.PN27_CACHE, 0)
    bd = bank_from_cache(data.DR_CACHE, DR_OFFSET)
    bank = dict(bp)
    bank.update(bd)
    return bank, sorted(bp), sorted(bd)


def release_sweep(bank, train_ids, test_sets, tag, rng_key, res):
    D = O.client_directions(bank, train_ids)
    entry = {"n_train": len(train_ids), "test_sizes": {k: len(v) for k, v in test_sets.items()}}
    w_np = O.release(D, OS_CLIP, 0.0, np.random.RandomState(0))
    entry["nonprivate"] = {k: [O.subject_accuracy(w_np, bank, s) for s in v] for k, v in test_sets.items()}
    w_pl = O.pooled_logistic(bank, train_ids)
    entry["pooled_lr"] = {k: [O.subject_accuracy(w_pl, bank, s) for s in v] for k, v in test_sets.items()}
    entry["dp"] = {}
    for ei, eps in enumerate(OS_EPS_GRID):
        z = O.gaussian_z_for_epsilon(eps)
        draws = []
        for r in range(OS_DRAWS):
            w = O.release(D, OS_CLIP, z, rng_for(rng_key, ei, r))
            draws.append({k: [O.subject_accuracy(w, bank, s) for s in v] for k, v in test_sets.items()})
        entry["dp"]["%g" % eps] = {"z": z, "draws": draws}
    res[tag] = entry


def suite_b(out_path):
    bank, pn_ids, dr_ids = load_cross()
    res = {"config": {"clip": OS_CLIP, "eps_grid": OS_EPS_GRID, "draws": OS_DRAWS, "n_pn": len(pn_ids), "n_dr": len(dr_ids)}}
    release_sweep(bank, pn_ids, {"dr": dr_ids}, "pn_to_dr", 1, res)
    release_sweep(bank, dr_ids, {"pn": pn_ids}, "dr_to_pn", 2, res)
    allids = pn_ids + dr_ids
    perm = np.random.RandomState(CROSS_SEED).permutation(len(allids))
    cv = np.array_split(perm, N_FOLDS)
    res["pooled"] = {}
    for f in range(N_FOLDS):
        test = sorted(allids[i] for i in cv[f])
        tset = set(test)
        train = [s for s in allids if s not in tset]
        tests = {"pn": [s for s in test if s < DR_OFFSET], "dr": [s for s in test if s >= DR_OFFSET]}
        fr = {}
        release_sweep(bank, train, tests, "pooled", 10 + f, fr)
        release_sweep(bank, [s for s in train if s < DR_OFFSET], tests, "pn_only", 20 + f, fr)
        release_sweep(bank, [s for s in train if s >= DR_OFFSET], tests, "dr_only", 30 + f, fr)
        res["pooled"][str(f)] = fr
        print("cross fold", f, flush=True)
    json.dump(res, open(out_path, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["a", "b"])
    args = ap.parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if args.suite == "a":
        suite_a(os.path.join(RESULTS_DIR, "oneshot_a.json"))
    else:
        suite_b(os.path.join(RESULTS_DIR, "oneshot_b.json"))
