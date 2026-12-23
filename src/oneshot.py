import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from config import DELTA, ROUNDS, Q_CLIENTS, TS_REG
from fl import client_epsilon, tpr_at_fpr


def window_features(x, reg=TS_REG):
    n, c, t = x.shape
    cov = np.einsum("nct,ndt->ncd", x, x) / t
    tr = np.trace(cov, axis1=1, axis2=2)[:, None, None] / c
    cov = (1.0 - reg) * cov + reg * tr * np.eye(c)[None]
    w, v = np.linalg.eigh(cov)
    lg = np.einsum("ncd,nd,ned->nce", v, np.log(np.maximum(w, 1e-12)), v)
    iu = np.triu_indices(c)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return lg[:, iu[0], iu[1]] * scale


def zscore(f, ref=None):
    ref = f if ref is None else ref
    return (f - ref.mean(axis=0)) / (ref.std(axis=0) + 1e-6)


def build_bank(clients):
    bank = {}
    for c in clients:
        f = window_features(c["x"].astype(np.float64))
        tr = c["train"]
        bank[c["subject"]] = {
            "f_train": zscore(f[tr]),
            "y_train": c["y"][tr],
            "f_all": zscore(f),
            "f_held_by_train": zscore(f[c["held"]], f[tr]),
            "y_held": c["y"][c["held"]],
            "f_train_by_train": zscore(f[tr]),
            "y": c["y"],
        }
    return bank


def gaussian_epsilon(z, delta=DELTA):
    mu = 1.0 / z

    def gap(e):
        return norm.cdf(-e / mu + mu / 2.0) - np.exp(e) * norm.cdf(-e / mu - mu / 2.0) - delta

    return brentq(gap, 0.0, 400.0)


def gaussian_z_for_epsilon(eps, delta=DELTA):
    return brentq(lambda z: gaussian_epsilon(z, delta) - eps, 0.2, 200.0)


def class_direction(f, y):
    return f[y == 1].mean(axis=0) - f[y == 0].mean(axis=0)


def client_directions(bank, ids):
    return np.stack([class_direction(bank[s]["f_train"], bank[s]["y_train"]) for s in ids])


def clip_rows(d, c):
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return d * np.minimum(1.0, c / np.maximum(n, 1e-12))


def release(directions, clip, z, rng):
    clipped = clip_rows(directions, clip)
    noise = rng.standard_normal(clipped.shape[1]) * z * clip
    return (clipped.sum(axis=0) + noise) / directions.shape[0]


def subject_accuracy(w, bank, s):
    return float((((bank[s]["f_all"] @ w) > 0).astype(int) == bank[s]["y"]).mean())


def margins(w, f, y):
    return (2 * y - 1) * (f @ w) / (np.linalg.norm(w) + 1e-12)


def mia_metrics(w, bank, train_ids, test_ids):
    member = np.array([margins(w, bank[s]["f_all"], bank[s]["y"]).mean() for s in train_ids])
    outsider = np.array([margins(w, bank[s]["f_all"], bank[s]["y"]).mean() for s in test_ids])
    patient_auc = roc_auc_score(np.r_[np.ones(len(member)), np.zeros(len(outsider))], np.r_[member, outsider])
    m_in = np.concatenate([margins(w, bank[s]["f_train_by_train"], bank[s]["y_train"]) for s in train_ids])
    m_out = np.concatenate([margins(w, bank[s]["f_held_by_train"], bank[s]["y_held"]) for s in train_ids])
    lab = np.r_[np.ones(len(m_in)), np.zeros(len(m_out))]
    sc = np.r_[m_in, m_out]
    return {"patient_auc": float(patient_auc), "trial_auc": float(roc_auc_score(lab, sc)), "trial_tpr1": float(tpr_at_fpr(lab, sc, 0.01))}


def logistic_grad(w, f, y, l2):
    p = 1.0 / (1.0 + np.exp(-np.clip(f @ w, -30, 30)))
    return f.T @ (p - y) / f.shape[0] + l2 * w


def local_logistic(w_global, f, y, steps, lr, l2):
    w = w_global.copy()
    for _ in range(steps):
        w -= lr * logistic_grad(w, f, y, l2)
    return w - w_global


def dp_fedavg_logistic(bank, ids, rng, z, clip, steps, lr, l2, rounds=ROUNDS, q=Q_CLIENTS, noisy=True):
    d = bank[ids[0]]["f_train"].shape[1]
    w = np.zeros(d)
    n = len(ids)
    for _ in range(rounds):
        mask = rng.random_sample(n) < q
        total = np.zeros(d)
        for k in np.flatnonzero(mask):
            s = ids[k]
            delta = local_logistic(w, bank[s]["f_train"], bank[s]["y_train"], steps, lr, l2)
            nrm = np.linalg.norm(delta)
            total += delta * min(1.0, clip / max(nrm, 1e-12)) if clip else delta
        if noisy:
            total += rng.standard_normal(d) * z * clip
        w = w + total / (q * n)
    return w


def pooled_logistic(bank, ids, c=0.1):
    from sklearn.linear_model import LogisticRegression

    f = np.concatenate([bank[s]["f_train"] for s in ids])
    y = np.concatenate([bank[s]["y_train"] for s in ids])
    m = LogisticRegression(C=c, max_iter=3000, fit_intercept=False).fit(f, y)
    return m.coef_[0]


def rdp_reference_epsilon(z, delta=DELTA):
    return client_epsilon(z, rounds=1, q=1.0, delta=delta)


def vec_to_matrix(w, c):
    iu = np.triu_indices(c)
    m = np.zeros((c, c))
    scale = np.where(iu[0] == iu[1], 1.0, 1.0 / np.sqrt(2.0))
    m[iu] = w * scale
    m = m + m.T - np.diag(np.diag(m))
    return m


def matrix_to_vec(m):
    c = m.shape[0]
    iu = np.triu_indices(c)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return m[iu] * scale


def low_rank_release(w, rank, c):
    if rank is None:
        return w
    vals, vecs = np.linalg.eigh(vec_to_matrix(w, c))
    keep = np.argsort(-np.abs(vals))[:rank]
    m = (vecs[:, keep] * vals[keep]) @ vecs[:, keep].T
    return matrix_to_vec(m)
