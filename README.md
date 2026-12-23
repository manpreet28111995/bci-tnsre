# Client-Level Differentially Private Federated Motor Imagery Decoding with One-Shot Tangent-Space Aggregation

Code, raw results, logs, tables and figures of the paper.

Each participant (client) computes the difference between the class means of standardised log-covariance features, clips it, and uploads it once. The server releases a single Gaussian-noised average, which a new user applies after normalising unlabelled trials.

## Main results

Accuracy (%) on unseen subjects, left versus right hand motor imagery, delta = 1e-3.

PhysioNet, 90 test subjects:

| Method | No privacy | epsilon = 8.8 | epsilon = 1 |
|---|---|---|---|
| Centralised EEGNet | 80.0 | | |
| FedBS | 77.4 | | |
| Federated EEGNet (FedAvg) | 67.2 | | |
| DP-FedBS | | 50.5 | |
| DP-FedAvg (EEGNet) | | 53.5 | |
| Logistic regression on the same features, DP-FedAvg (10 rounds) | 70.4 | 70.7 | 60.6 |
| One-shot (this work) | 71.2 | 70.5 | 60.7 |

Mean over BNCI Horizon 001-2014, 002-2014 and 001-2015 (35 subjects):

| Method | Accuracy |
|---|---|
| FedBS | 67.2 |
| Centralised EEGNet | 64.4 |
| Tangent space + logistic regression, pooled | 61.5 |
| One-shot, no privacy | 60.6 |
| FedAvg | 60.1 |
| One-shot, epsilon = 8.8 | 56.1 |
| One-shot, epsilon = 1 | 46.8 |

The one-shot release is not the most accurate decoder without privacy. Under client-level differential privacy, the linear decoders on covariance features stay usable while the private EEGNet variants are near chance. The one-shot release and the iterative logistic control differ by little in accuracy; the former needs a single upload per client.

## Layout

| Path | Content |
|---|---|
| `src/config.py` | constants: splits, privacy settings, grids, seeds |
| `src/data.py`, `src/data_bnci.py` | download, preprocessing and subject splits |
| `src/oneshot.py` | one-shot release, analytic Gaussian accounting, iterative DP logistic control, membership audit |
| `src/experiments_os.py` | PhysioNet evaluation (`a`) and cross-dataset study (`b`) |
| `src/run_dev_os.py`, `src/run_dev.py` | tuning on the development subjects |
| `src/ablation_os.py`, `src/diagnostic_os.py`, `src/cost_os.py` | ablation, signal-to-noise diagnostic, timing |
| `src/models.py`, `src/fl.py`, `src/experiments.py` | EEGNet, federated and private training, resumable job runner |
| `src/eegnet.py`, `src/bench.py`, `src/bench_os.py` | leave-one-subject-out benchmarks: centralised, FedAvg, FedBS, one-shot |
| `src/bench_pn.py`, `src/run_pn.py` | FedBS and DP-FedBS on PhysioNet |
| `src/online_os.py`, `src/channel_control.py` | calibration trials, released weights, channel subsets |
| `src/integrity.py` | simulated input attacks and detectors |
| `src/analyze*.py`, `src/make_tables*.py` | statistics and LaTeX tables |
| `src/figs/` | figure scripts |
| `src/sanity.py`, `src/null_check.py` | label-permutation and random-initialisation controls |
| `src/run_pilot.py`, `src/csp_check.py`, `src/riem_check.py`, `src/decodability.py` | stroke-data pilot |
| `src/accountant.py` | RDP accountant for the sampled Gaussian mechanism |
| `tests/` | checks of the faster EEGNet first block against reference layers |
| `results/`, `logs/` | raw and processed results, run logs |
| `tables/`, `figures/` | generated tables and figures (some tables are not used in the paper) |
| `PREREG.md`, `INTERIM_REPORT.md` | dated protocol with addenda, and the stroke pilot report |

## Setup

Results were produced on CPU with Python 3.13.

```
pip install -r requirements.txt
```

## Regenerate tables and figures from the stored results

No data download is needed.

```
cd src
python analyze.py
python analyze_os.py
python analyze_bench.py
python analyze_extra.py
python make_tables.py
python make_tables_os.py
for f in figs/fig_*.py; do PYTHONPATH=. python "$f"; done
```

## Data

Data sets are not redistributed here. Follow the terms of each provider.

| Data set | Source | Licence |
|---|---|---|
| PhysioNet EEG Motor Movement/Imagery | DOI 10.13026/C28G6P | ODC-By 1.0 |
| Dreyer et al., 2023 | DOI 10.5281/zenodo.8089820 | CC BY 4.0 |
| Acute stroke motor imagery, Liu et al., 2024 | DOI 10.6084/m9.figshare.21679035 | no explicit data licence |
| BNCI Horizon 001-2014, 002-2014, 001-2015 | https://bnci-horizon-2020.eu/database/data-sets | see provider |

From the repository root:

```
(cd src && python -c "import data; data.download_physionet()")
python src/data.py physionet
python src/data.py physionet27
python src/data.py dreyer
python src/data.py stroke
```

`data_bnci.py` downloads and prepares the BNCI Horizon sets. The stroke command needs `sourcedata.zip` unpacked to `data_raw/sourcedata`, or its path in `STROKE_EEG_SOURCE`. Caches are written to `data_cache/`.

PhysioNet subjects S088, S092, S100 (sampling rate other than 160 Hz) and S104 (42 instead of 45 trials) are excluded, which leaves 105.

## Rerun the experiments

`experiments.py`, `bench.py` and `bench_pn.py` skip jobs whose results already exist. Move `results/` elsewhere to train from scratch.

```
cd src
python experiments.py --worker 0 --nworkers 2 &
python experiments.py --worker 1 --nworkers 2 &
wait
python run_dev_os.py oneshot
python experiments_os.py a
python experiments_os.py b
python ablation_os.py
python diagnostic_os.py
python cost_os.py
python data_bnci.py
python bench_os.py
python bench.py --methods central fedavg fedbs --seeds 0
python run_pn.py tune
python run_pn.py main 0 1 2
python online_os.py
python channel_control.py
```

Then regenerate the tables and figures as above. Seeds are fixed in `config.py` and in the job lists. The full EEGNet grid takes several hours on two CPU cores.

## Notes on the experimental record

- The stroke data set was the first choice of primary data. Decoding was at chance in a pilot, so PhysioNet became the primary set and the stroke data an external test (`INTERIM_REPORT.md`).
- The one-shot method was designed after the EEGNet results were known. Its clipping norm and the privacy grid were fixed on 15 development subjects, who are also training clients in the evaluation folds. This tuning is not covered by the privacy accounting (`PREREG.md`).
- The protocol file was kept with the project and was not registered with an external service.
- FedBS is a reimplementation: 100 rounds instead of 200, one seed on the BNCI sets, 80 Hz sampling. FedProx, SCAFFOLD and MOON in `bench.py` were not run to completion. DP-FedBS is an adaptation made for this work.
- `results/bench_pn_superseded/` holds three FedBS runs made before the learning-rate grid was extended, and `results/oneshot_a_rdp_baseline.json` an earlier accounting of the iterative control. Neither is used in the paper.
- Input attacks are software simulations on real recordings.

## Citation

Citation details will be added on publication.
