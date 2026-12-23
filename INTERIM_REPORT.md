# Phase 2 interim report: pilot gate (2026-12-05)

Status: stopped at the pilot gate declared in the Phase 1 proposal (section 0, item 5). No full experiment, figure or manuscript has been produced.

## Data handling (corrections to Phase 1)
- The per-patient source files (sourcedata.zip, 1.87 GB, md5 verified) hold epoched 8 s trials with labels. Labels are identical to the shared events sequence for all 50 patients, 20 + 20 per patient.
- The earlier "14 patients misaligned" finding came from the continuous EDF files and is not a labelling problem. The MI window is now aligned to the per-trial marker (value 2), as in the dataset authors' MATLAB code. 1982 of 2000 trials carry a marker; 18 use the nominal 1000-sample onset. Patients 6, 20 and 40 have delayed onsets in some trials (median onset 1009 samples, max 1830).
- Channels: 29 EEG selected by name (CPz reference, EOG and marker channels excluded). Band 4 to 40 Hz, 125 Hz, 4 s windows, common average reference, per-patient Euclidean alignment.

## Decodability results (all real runs, scripts in src/)
| Method | Protocol | Accuracy |
|---|---|---|
| FedAvg EEGNet, 60 rounds, lr 0.05 | train 40 CV patients, test 10 dev patients | 0.515 (400 trials) |
| FedAvg EEGNet, 60 rounds, lr 0.2 | same | 0.493 |
| Pooled FBCSP+LDA | same | 0.542 |
| Pooled tangent-space + LR (4 to 30 Hz) | 5-fold leave-patients-out over 40 CV patients | 0.531 (849/1600, binomial p = 0.015 vs 0.5) |
| Tangent-space + LDA, within patient, 5x5 CV | all 50 patients | mean 0.546; 15 of 50 patients above 0.60; range 0.325 to 0.91 |
| Pooled tangent-space + LR (4 to 30 Hz) | 20 healthy PhysioNet EEGMMIDB subjects, leave-subject-out | 0.568 (quick check, naive epoching) |

Conclusion: the stroke left/right motor-imagery signal is weak. Cross-patient decoding is 49 to 54%, close to chance for the available trials.
Adding client-level DP noise to a model that is already near chance cannot yield a meaningful privacy-utility trade-off on this dataset alone.

## Not done
Full baseline grid, privacy sweep, MIA runs, integrity detector, ablations, figures, manuscript. All pending a decision.
