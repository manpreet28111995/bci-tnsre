import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from scipy.signal import sosfiltfilt, butter
import data
from config import *

X, y = data.load_cache()
dev, folds = data.split_patients()
cv = np.concatenate(folds)


def band(x, lo, hi):
    sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


for lo, hi in [(4, 30), (8, 30), (8, 13), (13, 30)]:
    wp = []
    for p in dev:
        xb = band(X[p].astype(np.float64), lo, hi)
        pipe = make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann"), LDA(solver="lsqr", shrinkage="auto"))
        accs = []
        for rs in range(5):
            cvk = StratifiedKFold(5, shuffle=True, random_state=rs)
            accs.append(cross_val_score(pipe, xb, y[p], cv=cvk).mean())
        wp.append(np.mean(accs))
    tr = np.concatenate([band(X[p].astype(np.float64), lo, hi) for p in cv]); ytr = np.concatenate([y[p] for p in cv])
    pipe = make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann"), LogisticRegression(C=0.1, max_iter=2000))
    pipe.fit(tr, ytr)
    xp = [band(X[p].astype(np.float64), lo, hi) for p in dev]
    cp = [(pipe.predict(a) == y[p]).mean() for a, p in zip(xp, dev)]
    print("band %d-%d: within-patient TS+LDA 5x5CV %.3f | pooled cross-patient TS+LR %.3f" % (lo, hi, np.mean(wp), np.mean(cp)), np.round(wp, 2).tolist())
