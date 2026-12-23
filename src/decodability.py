import json
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from scipy.signal import sosfiltfilt, butter
from scipy.stats import binomtest
import data
from config import *

X, y = data.load_cache()
dev, folds = data.split_patients()


def band(x, lo, hi):
    sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


lo, hi = 4, 30
Xb = np.stack([band(X[p].astype(np.float64), lo, hi) for p in range(N_PATIENTS)])
res = {"band": [lo, hi]}
wp = []
for p in range(N_PATIENTS):
    pipe = make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann"), LDA(solver="lsqr", shrinkage="auto"))
    a = [cross_val_score(pipe, Xb[p], y[p], cv=StratifiedKFold(5, shuffle=True, random_state=r)).mean() for r in range(5)]
    wp.append(float(np.mean(a)))
res["within_patient_acc_per_patient"] = wp
res["within_patient_mean"] = float(np.mean(wp))
cp = []
correct = 0; total = 0
for f in folds:
    trn = [p for p in range(N_PATIENTS) if p not in set(f)]
    pipe = make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann"), LogisticRegression(C=0.1, max_iter=2000))
    pipe.fit(np.concatenate([Xb[p] for p in trn if p not in set(dev) or True]), np.concatenate([y[p] for p in trn]))
    for p in f:
        c = (pipe.predict(Xb[p]) == y[p]).sum(); correct += c; total += 40; cp.append(c / 40)
res["cross_patient_acc_mean"] = float(np.mean(cp)); res["cross_patient_correct"] = int(correct); res["cross_patient_total"] = total
res["cross_patient_binom_p_vs_0.5"] = float(binomtest(int(correct), total, 0.5).pvalue)
res["n_patients_within_gt_0.6"] = int(np.sum(np.array(wp) > 0.6))
print(json.dumps({k: v for k, v in res.items() if k != "within_patient_acc_per_patient"}, indent=1))
print("within-patient accuracy quantiles", np.round(np.quantile(wp, [0, .25, .5, .75, 1]), 3).tolist())
json.dump(res, open("../results/decodability_check.json", "w"), indent=1)
