import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from scipy.signal import sosfiltfilt, butter
import data
from config import *

X, y = data.load_cache()
dev, folds = data.split_patients()
cv = np.concatenate(folds)
bands = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 30), (30, 38)]


def csp_fit(xa, xb, k=2):
    ca = np.mean([x @ x.T / np.trace(x @ x.T) for x in xa], 0)
    cb = np.mean([x @ x.T / np.trace(x @ x.T) for x in xb], 0)
    w, v = np.linalg.eigh(ca + cb + 1e-6 * np.eye(ca.shape[0]))
    P = v / np.sqrt(np.maximum(w, 1e-9))
    s = P.T @ ca @ P
    ev, U = np.linalg.eigh(s)
    W = (P @ U).T
    return np.vstack([W[:k], W[-k:]])


def feats(x, filters):
    out = []
    for W in filters:
        z = np.einsum("fc,nct->nft", W, x)
        v = z.var(-1)
        out.append(np.log(v / v.sum(1, keepdims=True)))
    return np.concatenate(out, 1)


def band(x, b):
    sos = butter(4, b, btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def prep(p):
    return data.apply_alignment(X[p], data.euclidean_alignment(X[p]))


tr = [prep(p) for p in cv]
ytr = [y[p] for p in cv]
xtr = np.concatenate(tr); ytr_ = np.concatenate(ytr)
filters = []
for b in bands:
    xb = band(xtr, b)
    filters.append(csp_fit(xb[ytr_ == 0], xb[ytr_ == 1]))
Ftr = np.concatenate([feats(band(xtr, b), [filters[i]]) for i, b in enumerate(bands)], 1)
clf = LDA().fit(Ftr, ytr_)
accs = []
for p in dev:
    xp = prep(p)
    Fp = np.concatenate([feats(band(xp, b), [filters[i]]) for i, b in enumerate(bands)], 1)
    accs.append((clf.predict(Fp) == y[p]).mean())
print("pooled FBCSP+LDA cross-patient dev acc %.3f" % np.mean(accs), np.round(accs, 2).tolist())
wa = []
for p in dev:
    xp = prep(p); yp = y[p]
    cor = 0
    for i in range(40):
        trn = np.array([j for j in range(40) if j != i])
        fl = [csp_fit(band(xp[trn], b)[yp[trn] == 0], band(xp[trn], b)[yp[trn] == 1]) for b in bands]
        Ft = np.concatenate([feats(band(xp[trn], b), [fl[k]]) for k, b in enumerate(bands)], 1)
        c = LDA(solver="eigen", shrinkage="auto").fit(Ft, yp[trn])
        Fi = np.concatenate([feats(band(xp[[i]], b), [fl[k]]) for k, b in enumerate(bands)], 1)
        cor += int(c.predict(Fi)[0] == yp[i])
    wa.append(cor / 40)
print("within-patient FBCSP+LDA LOO dev acc %.3f" % np.mean(wa), np.round(wa, 2).tolist())
