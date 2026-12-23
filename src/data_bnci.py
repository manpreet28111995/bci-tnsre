import hashlib
import json
import os
import urllib.request

import numpy as np
import scipy.io as sio
from scipy.signal import butter, resample_poly, sosfiltfilt

from config import CACHE_DIR, ROOT

BASE = "https://lampx.tugraz.at/~bci/database"
FS_OUT = 80
BAND = (8.0, 30.0)
SPECS = {
    "bnci2a": {"code": "001-2014", "subjects": 9, "files": ["A%02dT.mat", "A%02dE.mat"], "n_ch": 22,
               "interval": (2.0, 6.0), "classes": 4, "trials": 576},
    "bnci002": {"code": "002-2014", "subjects": 14, "files": ["S%02dT.mat", "S%02dE.mat"], "n_ch": 15,
                "interval": (3.0, 8.0), "classes": 2, "trials": 160},
    "bnci001": {"code": "001-2015", "subjects": 12, "files": ["S%02dA.mat", "S%02dB.mat"], "n_ch": 13,
                "interval": (3.0, 8.0), "classes": 2, "trials": 398},
}
RAW_DIR = os.path.join(ROOT, "data_raw", "bnci")


def cache_path(key):
    return os.path.join(CACHE_DIR, "%s_80hz.npz" % key)


def download(key):
    spec = SPECS[key]
    out = os.path.join(RAW_DIR, spec["code"])
    os.makedirs(out, exist_ok=True)
    paths = []
    for s in range(1, spec["subjects"] + 1):
        for pattern in spec["files"]:
            name = pattern % s
            path = os.path.join(out, name)
            if not os.path.exists(path):
                urllib.request.urlretrieve("%s/%s/%s" % (BASE, spec["code"], name), path + ".part")
                os.replace(path + ".part", path)
            paths.append(path)
    return paths


def runs_of(path):
    data = sio.loadmat(path, struct_as_record=False, squeeze_me=True)["data"]
    return list(np.atleast_1d(data))


def read_subject(key, s):
    spec = SPECS[key]
    xs, ys = [], []
    for pattern in spec["files"]:
        for run in runs_of(os.path.join(RAW_DIR, spec["code"], pattern % s)):
            onsets = np.atleast_1d(run.trial).astype(int)
            if onsets.size == 0:
                continue
            fs = int(run.fs)
            x = np.asarray(run.X, dtype=np.float64)[:, :spec["n_ch"]].T
            x = np.nan_to_num(x)
            sos = butter(4, BAND, btype="bandpass", fs=fs, output="sos")
            x = sosfiltfilt(sos, x, axis=-1)
            a = int(round(spec["interval"][0] * fs))
            n = int(round((spec["interval"][1] - spec["interval"][0]) * fs))
            keep = onsets - 1 + a + n <= x.shape[1]
            ep = np.stack([x[:, t - 1 + a:t - 1 + a + n] for t in onsets[keep]])
            g = np.gcd(FS_OUT, fs)
            ep = resample_poly(ep, FS_OUT // g, fs // g, axis=-1)
            xs.append(ep.astype(np.float32))
            ys.append(np.atleast_1d(run.y).astype(np.int64)[keep] - 1)
    return np.concatenate(xs), np.concatenate(ys)


def build(key):
    spec = SPECS[key]
    paths = download(key)
    X, y = [], []
    for s in range(1, spec["subjects"] + 1):
        xs, ys = read_subject(key, s)
        if xs.shape[0] != spec["trials"]:
            raise RuntimeError("%s subject %d has %d trials" % (key, s, xs.shape[0]))
        X.append(xs)
        y.append(ys)
    X, y = np.stack(X), np.stack(y)
    np.savez_compressed(cache_path(key), X=X, y=y)
    digest = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            digest.update(f.read())
    return {"key": key, "shape": list(X.shape), "class_counts": np.bincount(y.ravel()).tolist(),
            "files": len(paths), "sha256_of_concatenated_files": digest.hexdigest(),
            "sd_microvolt": float(X.std())}


def load(key):
    z = np.load(cache_path(key))
    return z["X"], z["y"]


if __name__ == "__main__":
    info = [build(k) for k in SPECS]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "bnci_data.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
