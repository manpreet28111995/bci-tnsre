import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "data_cache")
RESULTS_DIR = os.path.join(ROOT, "results")
LOGS_DIR = os.path.join(ROOT, "logs")
FIG_DIR = os.path.join(ROOT, "figures")
SOURCE_DIR = os.environ.get("STROKE_EEG_SOURCE", os.path.join(ROOT, "data_raw", "sourcedata"))

FIGSHARE_ARTICLE = "21679035"
SOURCEDATA_URL = "https://ndownloader.figshare.com/files/38516555"
SOURCEDATA_MD5 = "4336b1ddbde42f89edb82f513a5c0721"

N_PATIENTS = 50
N_TRIALS = 40
FS_RAW = 500
DECIM = 4
MI_START_S = 2.0
MI_LEN_S = 4.0
BAND = (4.0, 40.0)
STROKE_FS = 125
FS = 80
N_SAMPLES = int(MI_LEN_S * FS)
PN_BAND = (4.0, 30.0)
PN_FS_RAW = 160
PN_DECIM = 2
PN_RUNS = ("04", "08", "12")
PN_SUBJECTS = 109
PN_TRIALS = 45
PN_DIR = os.environ.get("PHYSIONET_DIR", os.path.join(ROOT, "data_raw", "eegmmidb"))
COMMON_CHANNELS = ["Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FCz", "FC3", "FC4", "FT7", "FT8", "Cz", "C3", "C4", "T7", "T8",
                   "CP3", "CP4", "TP7", "TP8", "Pz", "P3", "P4", "P7", "P8", "Oz", "O1", "O2"]
STROKE_TO_COMMON = {"FP1": "Fp1", "FP2": "Fp2", "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
CPZ_INDEX = 17
EEG_INDEX = [i for i in range(30) if i != CPZ_INDEX]
N_CH = len(EEG_INDEX)

N_DEV = 15
DEV_SEED = 20261205
N_FOLDS = 5
FOLD_SEED = 20261206
HELDOUT_PER_CLIENT = 9
ENROL_TRIALS = 15
CALIB_TRIALS = 10
DET_ALPHA = 0.1
RHO_GRID = [0.05, 0.1, 0.25, 0.5, 1.0]

F1, D, F2, KT, KS = 8, 2, 16, 32, 16
DROPOUT = 0.25

LOCAL_LR = 0.2
LOCAL_EPOCHS = 2
BATCH = 16
ROUNDS = 60
Q_CLIENTS = 0.5
CLIP = 0.5
DELTA = 1e-3
PROX_MU = 0.1
SERVER_LR = 1.0

NOISE_GRID = [0.5, 1.0, 2.0, 4.0, 8.0]
HEADLINE_Z = 2.0
CLIP_GRID = [0.25, 0.5, 1.0, 2.0]
Q_GRID = [0.25, 0.5]
EPOCH_GRID = [1, 2]

SEEDS = [0, 1, 2]

DR_CHANNELS = ["Fz", "FCz", "Cz", "CPz", "Pz", "C1", "C3", "C5", "C2", "C4", "C6", "F4", "FC2", "FC4", "FC6", "CP2", "CP4", "CP6",
               "P4", "F3", "FC1", "FC3", "FC5", "CP1", "CP3", "CP5", "P3"]
DR_FS_RAW = 512
DR_RUNS = ("R1_acquisition", "R2_acquisition")
DR_START_S = 1.0
DR_ZENODO_URL = "https://zenodo.org/api/records/8089820/files/BCI%20Database.zip/content"
DR_TRIALS = 80
TS_REG = 1e-3

OS_CLIP = 4.0
OS_EPS_GRID = [0.5, 1.0, 2.0, 4.0, 8.8]
OS_HEADLINE_EPS = 1.0
OS_DRAWS = 20
OS_IT_DRAWS = 5
OS_SCALE_N = [10, 20, 40, 60, 87]
CROSS_SEED = 20261208
OS_IT_CFG = {"low": {"rounds": 10, "q": 1.0, "clip": 0.1, "lr": 0.5, "steps": 5},
             "high": {"rounds": 10, "q": 1.0, "clip": 0.03, "lr": 2.0, "steps": 5},
             "l2": 1e-2}
