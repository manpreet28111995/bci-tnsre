import numpy as np
import torch
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from config import CALIB_TRIALS, DET_ALPHA, ENROL_TRIALS, FS, RHO_GRID

BANDS = [(4, 8), (8, 13), (13, 20), (20, 30)]


def trial_order(n, subject):
    return np.random.RandomState(5000 + int(subject) * 13).permutation(n)


def am_injection(x, rng, fs=FS, rho_fixed=None):
    n, c, t = x.shape
    out = x.copy()
    tt = np.arange(t) / fs
    for i in range(n):
        f = rng.uniform(8, 30)
        fm = rng.uniform(0.5, 4.0)
        rho = rng.uniform(0.5, 1.5) if rho_fixed is None else rho_fixed
        gain = np.abs(rng.normal(1.0, 0.3, size=c))
        phase = rng.normal(0.0, 0.3, size=c) + rng.uniform(0, 2 * np.pi)
        sd = x[i].std(axis=1)
        env = 1.0 + 0.8 * np.sin(2 * np.pi * fm * tt + rng.uniform(0, 2 * np.pi))
        sig = np.sin(2 * np.pi * f * tt[None, :] + phase[:, None]) * env[None, :]
        out[i] = x[i] + (rho * sd * gain)[:, None] * sig
    return out


def phase_surrogate(x, rng):
    f = np.fft.rfft(x, axis=-1)
    ph = rng.uniform(0, 2 * np.pi, size=f.shape)
    ph[..., 0] = 0.0
    if x.shape[-1] % 2 == 0:
        ph[..., -1] = 0.0
    return np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=x.shape[-1], axis=-1)


def replay(x, pool, rng):
    idx = rng.randint(0, pool.shape[0], size=x.shape[0])
    return pool[idx].copy()


def log_cov(x, reg=1e-2):
    n, c, t = x.shape
    covs = np.einsum("nct,ndt->ncd", x, x) / t
    tr = np.trace(covs, axis1=1, axis2=2) / c
    covs = covs + reg * tr[:, None, None] * np.eye(c)[None]
    w, v = np.linalg.eigh(covs)
    return np.einsum("ncd,nd,ned->nce", v, np.log(w), v)


class CovarianceDetector:
    def __init__(self, enrol, calib, alpha=DET_ALPHA):
        self.mean = log_cov(enrol).mean(axis=0)
        cal = np.sort(self.score(calib))
        k = int(np.ceil((len(cal) + 1) * (1 - alpha))) - 1
        self.threshold = float(cal[min(k, len(cal) - 1)])

    def score(self, x):
        return np.linalg.norm(log_cov(x) - self.mean[None], axis=(1, 2))

    def flag(self, x):
        return self.score(x) > self.threshold


def band_features(x, fs=FS):
    f, p = welch(x, fs=fs, nperseg=min(x.shape[-1], 128), axis=-1)
    feats = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        feats.append(np.log(p[..., m].mean(-1) + 1e-12))
    return np.concatenate(feats, axis=1)


def normalise(feats, ref):
    mu = ref.mean(axis=0, keepdims=True)
    sd = ref.std(axis=0, keepdims=True) + 1e-6
    return (feats - mu) / sd


def attack_windows(kind, x, pool, rng):
    if kind == "am":
        return am_injection(x, rng)
    if kind == "surrogate":
        return phase_surrogate(x, rng)
    if kind == "replay":
        return replay(x, pool, rng)
    raise ValueError(kind)


def other_pool(X, subject, rng, size=200):
    ids = [s for s in range(X.shape[0]) if s != subject]
    chosen = rng.choice(ids, size=min(size, len(ids) * X.shape[1]), replace=True)
    trials = rng.randint(0, X.shape[1], size=len(chosen))
    return np.stack([X[s, t] for s, t in zip(chosen, trials)])


def detector_eval(X, train_ids, test_ids, seed, alpha=DET_ALPHA):
    rng = np.random.RandomState(seed)
    feats, labels = [], []
    for s in train_ids:
        x = X[s].astype(np.float64)[trial_order(X[s].shape[0], s)]
        ref = band_features(x[:ENROL_TRIALS])
        clean = normalise(band_features(x), ref)
        feats.append(clean); labels.append(np.zeros(len(clean)))
        for kind in ("am", "surrogate"):
            a = attack_windows(kind, x, None, rng)
            feats.append(normalise(band_features(a), ref)); labels.append(np.ones(len(a)))
    F = np.concatenate(feats); Y = np.concatenate(labels)
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(F, Y)
    clean_scores = []
    for s in train_ids:
        x = X[s].astype(np.float64)[trial_order(X[s].shape[0], s)]
        ref = band_features(x[:ENROL_TRIALS])
        clean_scores.append(clf.decision_function(normalise(band_features(x[ENROL_TRIALS + CALIB_TRIALS:]), ref)))
    thr_learned = float(np.quantile(np.concatenate(clean_scores), 1 - alpha))
    out = {k: {"cov_auc": [], "cov_tpr": [], "lr_auc": [], "lr_tpr": []} for k in ("am", "surrogate", "replay")}
    fpr_cov, fpr_lr = [], []
    rho_res = {}
    for s in test_ids:
        x = X[s].astype(np.float64)[trial_order(X[s].shape[0], s)]
        enrol, calib, ev = x[:ENROL_TRIALS], x[ENROL_TRIALS:ENROL_TRIALS + CALIB_TRIALS], x[ENROL_TRIALS + CALIB_TRIALS:]
        det = CovarianceDetector(enrol, calib, alpha)
        ref = band_features(enrol)
        sc_clean = det.score(ev)
        lr_clean = clf.decision_function(normalise(band_features(ev), ref))
        fpr_cov.append(float((sc_clean > det.threshold).mean()))
        fpr_lr.append(float((lr_clean > thr_learned).mean()))
        pool = other_pool(X.astype(np.float64), s, rng)
        for kind in out:
            a = attack_windows(kind, ev, pool, rng)
            sc_a = det.score(a)
            lr_a = clf.decision_function(normalise(band_features(a), ref))
            y = np.r_[np.zeros(len(sc_clean)), np.ones(len(sc_a))]
            out[kind]["cov_auc"].append(roc_auc_score(y, np.r_[sc_clean, sc_a]))
            out[kind]["lr_auc"].append(roc_auc_score(y, np.r_[lr_clean, lr_a]))
            out[kind]["cov_tpr"].append(float((sc_a > det.threshold).mean()))
            out[kind]["lr_tpr"].append(float((lr_a > thr_learned).mean()))
        for rho in RHO_GRID:
            a = am_injection(ev, rng, rho_fixed=rho)
            sc_a = det.score(a)
            lr_a = clf.decision_function(normalise(band_features(a), ref))
            y = np.r_[np.zeros(len(sc_clean)), np.ones(len(sc_a))]
            for tag, val in (("cov_auc", roc_auc_score(y, np.r_[sc_clean, sc_a])), ("lr_auc", roc_auc_score(y, np.r_[lr_clean, lr_a])),
                             ("cov_tpr", float((sc_a > det.threshold).mean())), ("lr_tpr", float((lr_a > thr_learned).mean()))):
                rho_res.setdefault("rho%g_%s" % (rho, tag), []).append(val)
    res = {"fpr_cov": float(np.mean(fpr_cov)), "fpr_lr": float(np.mean(fpr_lr))}
    for k, v in rho_res.items():
        res[k] = float(np.mean(v))
    for kind, d in out.items():
        for m, v in d.items():
            res["%s_%s" % (kind, m)] = float(np.mean(v))
    return res


def attacked_decoder_eval(model, clients, seed, alpha=DET_ALPHA):
    from data import apply_alignment
    from fl import predict
    rng = np.random.RandomState(seed + 99)
    rows = []
    for c in clients:
        order = trial_order(len(c["y"]), c["subject"])
        raw = c["x_raw"].astype(np.float64)[order]
        enrol, calib, ev = raw[:ENROL_TRIALS], raw[ENROL_TRIALS:ENROL_TRIALS + CALIB_TRIALS], raw[ENROL_TRIALS + CALIB_TRIALS:]
        y = c["y"][order][ENROL_TRIALS + CALIB_TRIALS:]
        det = CovarianceDetector(enrol, calib, alpha)
        att = am_injection(ev, rng)
        xa_clean = torch.from_numpy(apply_alignment(ev.astype(np.float32), c["W"]))
        xa_att = torch.from_numpy(apply_alignment(att.astype(np.float32), c["W"]))
        yt = torch.from_numpy(y).long()
        pc = predict(model, xa_clean).argmax(1)
        pa = predict(model, xa_att).argmax(1)
        flag_att = det.flag(att)
        flag_clean = det.flag(ev)
        acc_c = (pc == yt).float().mean().item()
        acc_a = (pa == yt).float().mean().item()
        acc_acc = float((pa[~torch.from_numpy(flag_att)] == yt[~torch.from_numpy(flag_att)]).float().mean().item()) if (~flag_att).any() else float("nan")
        rows.append([acc_c, acc_a, acc_acc, float(1 - flag_clean.mean()), float(1 - flag_att.mean()), float((pa == 1).float().mean().item()), float((pc == 1).float().mean().item())])
    r = np.array(rows, dtype=float)
    keys = ["acc_clean", "acc_attacked", "acc_attacked_accepted", "accept_clean", "accept_attacked", "right_rate_attacked", "right_rate_clean"]
    return {k: float(np.nanmean(r[:, i])) for i, k in enumerate(keys)}
