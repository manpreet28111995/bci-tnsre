import glob
import hashlib
import os
import sys
import urllib.request
import zipfile

import mne
import numpy as np
import scipy.io as sio
from scipy.signal import butter, resample_poly, sosfiltfilt

from config import (DR_CHANNELS, DR_FS_RAW, DR_RUNS, DR_START_S, DR_TRIALS, DR_ZENODO_URL, BAND, CACHE_DIR, COMMON_CHANNELS, DEV_SEED, EEG_INDEX, FOLD_SEED, FS, FS_RAW, HELDOUT_PER_CLIENT,
                    MI_LEN_S, N_DEV, N_FOLDS, N_PATIENTS, N_SAMPLES, N_TRIALS, PN_BAND, PN_DECIM, PN_DIR, PN_FS_RAW,
                    PN_RUNS, PN_SUBJECTS, PN_TRIALS, SOURCEDATA_MD5, SOURCEDATA_URL, SOURCE_DIR, STROKE_FS,
                    STROKE_TO_COMMON, DECIM)

mne.set_log_level("ERROR")
STROKE_N = int(MI_LEN_S * STROKE_FS)
STROKE_CACHE = os.path.join(CACHE_DIR, "stroke_mi_125hz.npz")
PN_CACHE = os.path.join(CACHE_DIR, "physionet_mi_80hz.npz")
STROKE_EXT_CACHE = os.path.join(CACHE_DIR, "stroke_external_80hz.npz")
PN27_CACHE = os.path.join(CACHE_DIR, "physionet_mi_80hz_27ch.npz")
DR_CACHE = os.path.join(CACHE_DIR, "dreyer_mi_80hz_27ch.npz")
PN_URL = "https://physionet.org/files/eegmmidb/1.0.0/S%03d/S%03dR%s.edf"


def md5_of(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_stroke(dest_root):
    os.makedirs(dest_root, exist_ok=True)
    zpath = os.path.join(dest_root, "sourcedata.zip")
    if not os.path.exists(zpath):
        urllib.request.urlretrieve(SOURCEDATA_URL, zpath)
    if md5_of(zpath) != SOURCEDATA_MD5:
        raise RuntimeError("checksum mismatch")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest_root)
    return os.path.join(dest_root, "sourcedata")


def download_physionet(dest=PN_DIR):
    os.makedirs(dest, exist_ok=True)
    for s in range(1, PN_SUBJECTS + 1):
        for r in PN_RUNS:
            path = os.path.join(dest, "S%03dR%s.edf" % (s, r))
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                urllib.request.urlretrieve(PN_URL % (s, s, r), path)
    return dest


def norm_name(n):
    return n.strip().strip(".").upper()


def load_stroke_patient(idx, source_dir=SOURCE_DIR):
    name = "sub-%02d" % idx
    path = os.path.join(source_dir, name, "%s_task-motor-imagery_eeg.mat" % name)
    rec = sio.loadmat(path)["eeg"][0, 0]
    return np.asarray(rec["rawdata"], dtype=np.float64), np.asarray(rec["label"]).ravel().astype(int) - 1


def mi_onsets(raw, marker_index=32, nominal=1000):
    m = np.rint(raw[:, marker_index, :]).astype(int)
    out = np.zeros(raw.shape[0], dtype=int)
    ok = np.zeros(raw.shape[0], dtype=bool)
    for t in range(raw.shape[0]):
        idx = np.where(m[t, 900:] == 2)[0]
        if len(idx):
            out[t] = 900 + idx[0]
            ok[t] = True
        else:
            out[t] = nominal
    return out, ok


def preprocess_stroke_patient(raw):
    onsets, ok = mi_onsets(raw)
    x = raw[:, EEG_INDEX, :]
    sos = butter(4, [BAND[0], BAND[1]], btype="bandpass", fs=FS_RAW, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    n = int(MI_LEN_S * FS_RAW)
    x = np.stack([x[t, :, onsets[t]:onsets[t] + n] for t in range(x.shape[0])])
    x = resample_poly(x, 1, DECIM, axis=-1)
    x = x - x.mean(axis=1, keepdims=True)
    return x.astype(np.float32), onsets, ok


def build_stroke_cache(source_dir=SOURCE_DIR, out=STROKE_CACHE):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    X = np.zeros((N_PATIENTS, N_TRIALS, len(EEG_INDEX), STROKE_N), dtype=np.float32)
    y = np.zeros((N_PATIENTS, N_TRIALS), dtype=np.int64)
    onsets = np.zeros((N_PATIENTS, N_TRIALS), dtype=np.int64)
    found = np.zeros((N_PATIENTS, N_TRIALS), dtype=bool)
    for p in range(N_PATIENTS):
        raw, lab = load_stroke_patient(p + 1, source_dir)
        X[p], onsets[p], found[p] = preprocess_stroke_patient(raw)
        y[p] = lab
    np.savez_compressed(out, X=X, y=y, onsets=onsets, found=found)
    return out


STROKE_CHANNELS_ORDER = ["FP1", "FP2", "Fz", "F3", "F4", "F7", "F8", "FCz", "FC3", "FC4", "FT7", "FT8", "Cz", "C3", "C4", "T3", "T4",
                         "CPz", "CP3", "CP4", "TP7", "TP8", "Pz", "P3", "P4", "T5", "T6", "Oz", "O1", "O2"]


def build_stroke_external(out=STROKE_EXT_CACHE):
    z = np.load(STROKE_CACHE)
    X, y = z["X"], z["y"]
    names = [n for i, n in enumerate(STROKE_CHANNELS_ORDER) if i != 17]
    common = [STROKE_TO_COMMON.get(n.upper(), n) for n in names]
    order = [common.index(c) for c in COMMON_CHANNELS]
    sos = butter(4, [PN_BAND[0], PN_BAND[1]], btype="bandpass", fs=STROKE_FS, output="sos")
    Xf = sosfiltfilt(sos, X[:, :, order, :].astype(np.float64), axis=-1)
    Xr = resample_poly(Xf, 16, 25, axis=-1)
    Xr = Xr - Xr.mean(axis=2, keepdims=True)
    np.savez_compressed(out, X=Xr.astype(np.float32), y=y)
    return out, Xr.shape


def read_pn_subject(s, dest=PN_DIR, channels=None):
    channels = channels or COMMON_CHANNELS
    xs, ys, runs = [], [], []
    for r in PN_RUNS:
        path = os.path.join(dest, "S%03dR%s.edf" % (s, r))
        raw = mne.io.read_raw_edf(path, preload=True)
        if int(round(raw.info["sfreq"])) != PN_FS_RAW:
            return None
        names = {norm_name(n): i for i, n in enumerate(raw.ch_names)}
        idx = [names[c.upper()] for c in channels]
        data = raw.get_data()[idx]
        sos = butter(4, [PN_BAND[0], PN_BAND[1]], btype="bandpass", fs=PN_FS_RAW, output="sos")
        data = sosfiltfilt(sos, data, axis=-1)
        data = data - data.mean(axis=0, keepdims=True)
        for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
            if desc in ("T1", "T2"):
                a = int(round(onset * PN_FS_RAW))
                seg = data[:, a:a + int(MI_LEN_S * PN_FS_RAW)]
                if seg.shape[1] == int(MI_LEN_S * PN_FS_RAW):
                    xs.append(resample_poly(seg, 1, PN_DECIM, axis=-1))
                    ys.append(0 if desc == "T1" else 1)
                    runs.append(r)
    return np.stack(xs).astype(np.float32), np.array(ys), np.array(runs)


def build_physionet_cache(dest=PN_DIR, out=PN_CACHE, channels=None):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Xs, ys, ids, excluded = [], [], [], []
    for s in range(1, PN_SUBJECTS + 1):
        res = read_pn_subject(s, dest, channels)
        if res is None:
            excluded.append((s, "sampling rate"))
            continue
        x, y, runs = res
        if x.shape[0] != PN_TRIALS or x.shape[-1] != N_SAMPLES:
            excluded.append((s, "trials=%d" % x.shape[0]))
            continue
        Xs.append(x)
        ys.append(y)
        ids.append(s)
    np.savez_compressed(out, X=np.stack(Xs), y=np.stack(ys), ids=np.array(ids))
    return out, excluded


def load_cache(path=None):
    z = np.load(path or PN_CACHE)
    return z["X"], z["y"]


def euclidean_alignment(x, eps=1e-6):
    cov = np.einsum("nct,ndt->cd", x, x) / (x.shape[0] * x.shape[-1])
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, eps * w.max())
    return (v * (1.0 / np.sqrt(w))) @ v.T


def apply_alignment(x, W, clip=10.0):
    out = np.einsum("cd,ndt->nct", W, x)
    return np.clip(out, -clip, clip).astype(np.float32)


def split_subjects(n):
    rng = np.random.RandomState(DEV_SEED)
    perm = rng.permutation(n)
    dev = np.sort(perm[:N_DEV])
    cv = np.sort(perm[N_DEV:])
    rng2 = np.random.RandomState(FOLD_SEED)
    cv_perm = rng2.permutation(cv)
    return dev, [np.sort(f) for f in np.array_split(cv_perm, N_FOLDS)]


def make_client(X, y, subject, W=None):
    xp = X[subject]
    if W is None:
        W = euclidean_alignment(xp)
    xa = apply_alignment(xp, W)
    n = xp.shape[0]
    order = np.random.RandomState(1000 + subject * 7).permutation(n)
    held = np.sort(order[:HELDOUT_PER_CLIENT])
    train = np.sort(order[HELDOUT_PER_CLIENT:])
    return {"subject": subject, "W": W, "x": xa, "x_raw": xp, "y": y[subject], "train": train, "held": held}


def dreyer_subjects(infos):
    out = {}
    for i in infos:
        parts = i.filename.split("/")
        if len(parts) == 5 and parts[1] == "Signals" and parts[4].endswith(".gdf"):
            out.setdefault(parts[3], []).append(i.filename)
    return out


def process_dreyer_file(path):
    raw = mne.io.read_raw_gdf(path, preload=True)
    if int(round(raw.info["sfreq"])) != DR_FS_RAW:
        return None
    names = {n.upper(): i for i, n in enumerate(raw.ch_names)}
    idx = [names[c.upper()] for c in DR_CHANNELS]
    x = raw.get_data()[idx]
    sos = butter(4, [PN_BAND[0], PN_BAND[1]], btype="bandpass", fs=DR_FS_RAW, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    x = x - x.mean(axis=0, keepdims=True)
    ev, ed = mne.events_from_annotations(raw)
    inv = {v: k for k, v in ed.items()}
    xs, ys = [], []
    for samp, _, code in ev:
        label = inv[code]
        if label in ("769", "770"):
            a = int(round(samp + DR_START_S * DR_FS_RAW))
            seg = x[:, a:a + int(MI_LEN_S * DR_FS_RAW)]
            if seg.shape[1] == int(MI_LEN_S * DR_FS_RAW):
                xs.append(resample_poly(seg, 5, 32, axis=-1))
                ys.append(0 if label == "769" else 1)
    return np.stack(xs).astype(np.float32), np.array(ys)


def fetch_dreyer_subject(zf, sid, members, tmp, part_dir):
    out = os.path.join(part_dir, sid + ".npz")
    if os.path.exists(out):
        return out
    xs, ys = [], []
    for run in DR_RUNS:
        name = [m for m in members if m.endswith("_%s.gdf" % run)][0]
        path = zf.extract(name, tmp)
        res = process_dreyer_file(path)
        os.remove(path)
        if res is None:
            return None
        xs.append(res[0])
        ys.append(res[1])
    np.savez_compressed(out, X=np.concatenate(xs), y=np.concatenate(ys))
    return out


def build_dreyer_cache(out=DR_CACHE, workers=3):
    from concurrent.futures import ThreadPoolExecutor
    from remotezip import RemoteZip
    part_dir = os.path.join(CACHE_DIR, "dreyer_parts")
    tmp_root = os.path.join(CACHE_DIR, "dreyer_tmp")
    os.makedirs(part_dir, exist_ok=True)
    with RemoteZip(DR_ZENODO_URL) as z:
        subjects = dreyer_subjects(z.infolist())
    ids = sorted(subjects, key=lambda s: int(s[1:]))

    def work(k):
        sid = ids[k]
        tmp = os.path.join(tmp_root, sid)
        os.makedirs(tmp, exist_ok=True)
        for attempt in range(4):
            try:
                with RemoteZip(DR_ZENODO_URL) as zf:
                    return sid, fetch_dreyer_subject(zf, sid, subjects[sid], tmp, part_dir)
            except Exception as e:
                last = repr(e)
        return sid, "failed: " + last

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(work, range(len(ids))))
    Xs, ys, kept, dropped = [], [], [], []
    for sid, path in results:
        if path is None or str(path).startswith("failed"):
            dropped.append((sid, str(path)))
            continue
        z = np.load(path)
        if z["X"].shape[0] != DR_TRIALS or z["X"].shape[-1] != N_SAMPLES:
            dropped.append((sid, "trials=%d" % z["X"].shape[0]))
            continue
        Xs.append(z["X"])
        ys.append(z["y"])
        kept.append(int(sid[1:]))
    np.savez_compressed(out, X=np.stack(Xs), y=np.stack(ys), ids=np.array(kept))
    return out, kept, dropped


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "physionet27":
        print(build_physionet_cache(out=PN27_CACHE, channels=DR_CHANNELS))
    if which == "dreyer":
        print(build_dreyer_cache())
    if which == "physionet":
        print(build_physionet_cache())
    elif which == "stroke":
        print(build_stroke_cache(sys.argv[2] if len(sys.argv) > 2 else SOURCE_DIR))
        print(build_stroke_external())
