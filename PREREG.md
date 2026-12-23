# Declared protocol (written before any experiment was run)

Date: 2026-12-05. Data: 50 stroke patients, left/right hand motor imagery, 29 EEG channels, 125 Hz, 4 s windows.

Patient split: 10 development patients (hyperparameter tuning only), 40 cross-validation patients in 5 folds of 8.
In each fold the federation trains on 42 clients (32 CV patients + 10 development patients) and is tested on 8 unseen patients.
Each client uses 32 trials for training and keeps 8 trials held out (16+16 / 4+4 per class).

Privacy operating point (declared before results): client-level DP-FedAvg, Poisson client sampling q = 0.5, 60 rounds, clipping norm C = 1.0,
noise multiplier z = 2.0, delta = 1e-3 (tighter than the 1/N^1.1 in the Phase 1 proposal), RDP accountant, epsilon = 8.80 for these settings.
Noise grid: z in {0.5, 1, 2, 4, 8} with epsilon {87.09, 25.06, 8.80, 3.53, 1.51}.
Headline epsilon is 8.80 and is used in every table and ablation.

Seeds: 0, 1, 2 for every method and fold (3 seeds instead of the 5 in the Phase 1 plan, to fit the compute budget).
Statistics: paired Wilcoxon signed-rank across the 40 test patients (seed-averaged), Holm correction; bootstrap 95% CIs over patients.
Membership inference: trial-level loss-threshold (members = trained trials, non-members = held-out trials of the same clients) and patient-level mean-loss
(members = 42 training patients, non-members = 8 unseen patients); AUC with 0.5 as chance, and TPR at 1% FPR for the trial-level attack.
Integrity detectors: covariance-consistency detector (no training) and a learned spectral detector, calibrated at 5% false alarm on clean windows;
attack families: amplitude-modulated narrowband injection, phase-randomised surrogate, cross-patient replay (held out of detector training).

## Addendum, 2026-12-05 (before any main run)
Primary dataset changed to PhysioNet EEG Motor Movement/Imagery (left vs right fist imagery, runs 4, 8, 12) after the stroke pilot showed near-chance decoding (see INTERIM_REPORT.md).
The stroke dataset is kept as an external test set (50 patients, 29 common channels, resampled to 80 Hz).
Subjects: 109 minus 4 excluded automatically (S088, S092, S100: sampling rate not 160 Hz; S104: 42 instead of 45 trials) = 105.
Split: 15 development subjects (hyperparameter tuning only, always training clients in the final folds), 90 subjects in 5 folds of 18; each fold trains on 87 clients and tests on 18 unseen subjects.
Each client keeps 9 trials held out and trains on 36. Window: 4 s after the cue, 4 to 30 Hz, 80 Hz, 29 channels, common average reference, per-subject Euclidean alignment.
Development tuning (15 dev subjects, train on the 90 CV subjects, one seed each): FedAvg lr 0.05: 0.541; lr 0.1: 0.606; lr 0.2: 0.668; lr 0.5: 0.553; lr 0.2 with 4 local epochs: 0.658 (twice the cost, not adopted).
Centralised EEGNet lr 3e-3: 0.793. Pooled tangent-space + LR: 0.683. DP-FedAvg z = 2 (epsilon 8.80): clip 1.0: 0.519; clip 0.5: 0.535; clip 0.25: 0.532.
Adopted: local lr 0.2, 2 local epochs, clip norm 0.5 (about the median client update norm, 0.5 to 0.64 measured on development subjects), z = 2 headline kept as declared.
Compute reductions versus the plan: FedProx and sample-level DP-SGD use seed 0 only; ablation grid reduced to clip {0.25, 1, 2}, q = 0.25, one local epoch.

## Addendum 2, 2026-12-06 (after the seed-0 main results were seen)
The seed-0 sweep and ablation values for DP-FedAvg (0.566 at z = 2) turned out to be higher than the three-seed main value (0.535; per-seed fold means 0.566, 0.501, 0.537).
Seed-0-only sweep and ablation tables would therefore not be comparable with the main table. The sweep (z in {0.5, 1, 4, 8} and clipping only) and the ablation variants are extended to seeds 1 and 2.
The seed-0 results already obtained are kept unchanged and included. The extension was decided after seeing the main results; no other configuration was changed.

## Addendum 3, 2026-12-08 (after all EEGNet results were seen; before any evaluation-fold run of the new method)
Reason: the EEGNet-based DP-FedAvg reached only 53.5% at epsilon 8.80, which leaves no usable private decoder. A second method family was developed on the 15 development subjects only (training on the 90 cross-validation subjects, testing on the 15 development subjects). The evaluation folds were not used for any choice below.

Method (one-shot release). Each client k, on its own data: Euclidean alignment, regularised window covariance (shrinkage 1e-3 towards the scaled identity), matrix logarithm, vectorisation (435 values for 29 channels), z-scoring of every feature with the client's own training windows, and the difference of the two class means d_k. The client vector is clipped to L2 norm C = 4.0. The server releases w = (sum_k clip(d_k) + N(0, (zC)^2 I)) / N once. The decoder is sign(w . f) on features of an unseen subject, z-scored with that subject's own unlabelled windows. The release is a Gaussian mechanism with L2 sensitivity C under add/remove of one client; epsilon is computed with the exact (analytic) Gaussian mechanism at delta = 1e-3 (Balle and Wang, 2018) and cross-checked against the RDP accountant, which gives a larger value.
Privacy grid: epsilon in {0.5, 1, 2, 4, 8.8} (z = 4.61, 2.58, 1.45, 0.82, 0.45). Headline operating point declared in advance: epsilon = 1. 8.8 matches the earlier DP-FedAvg headline. 20 independent noise draws per setting.

Development results (15 development subjects): non-private 0.719; epsilon 8.8: 0.704; 4: 0.690; 2: 0.659; 1: 0.616; 0.5: 0.575. Clip norm tried: 3.69, 7.38, 14.76 and 4.0 (C = 4.0 adopted).
Tried on the development subjects and not adopted: motor-cortex channel subsets (9, 12, 16 channels) and mu/beta sub-band features (all worse or equal at equal noise); low-rank (rank 1 to 12) projection of the released matrix (no gain, best rank 6 to 8 within 1 point). 
Iterative baseline on the same features (DP-FedAvg for logistic regression, 5 local gradient steps, l2 = 1e-2): tuned on the development subjects for epsilon = 1 and 4 over 64 configurations (rounds 3, 10, 30, 60; client sampling 0.5 or 1.0; clip 0.03 or 0.1; local lr 0.5 or 2.0), two noise seeds each. Selected: epsilon <= 2: 10 rounds, q = 1.0, clip 0.1, lr 0.5 (development accuracy 0.610 at epsilon 1); epsilon >= 4: 10 rounds, q = 1.0, clip 0.03, lr 2.0 (0.676 at epsilon 4). The one-shot method received 4 clip values, so the baseline had the larger tuning budget.
Caveat stated in the paper: hyperparameter tuning on the development subjects is not covered by the privacy accounting, and the development subjects are clients in the evaluation folds.

Datasets added: Dreyer et al. 2023 (Zenodo 10.5281/zenodo.8089820, CC BY 4.0), 87 subjects, left versus right hand imagery, runs R1 and R2 (acquisition without feedback, 40 trials each), 27 EEG channels at 512 Hz; window 1.0 s to 5.0 s after the cue (ends at the end-of-trial marker), 4 to 30 Hz, common average reference, 80 Hz. PhysioNet is re-extracted on the same 27 channels (same four exclusions). These choices were fixed before looking at any Dreyer result.

Protocols (all subject-disjoint):
A. PhysioNet, 29 channels, the existing 5 folds (87 training clients, 18 test subjects): non-private release (clip only), epsilon grid, iterative baseline, pooled logistic regression, scaling with the number of clients n in {10, 20, 40, 60, 87} at epsilon 1 (20 random client subsets per fold), membership audit (patient level and trial level), the 50 stroke patients as external test, the amplitude-modulated injection attack with the covariance gate.
B1. Train on all PhysioNet subjects (27 channels), test on all Dreyer subjects. B2. Train on all Dreyer subjects, test on all PhysioNet subjects. B3. Pooled federation of both datasets (192 clients), 5 subject-disjoint folds drawn at random; every fold is also trained with PhysioNet clients only and with Dreyer clients only.
Statistics: seed-averaged per-subject accuracy, paired Wilcoxon signed-rank with Holm correction, bootstrap 95% intervals over subjects, fold standard deviations.
Disclosure: this method was designed after the EEGNet results were known; the headline epsilon and clip were fixed on development subjects before the evaluation folds were run.

## Addendum 4, 2026-12-08 (after the first evaluation-fold runs of the one-shot method)
1. Accounting of the iterative logistic baseline. The first evaluation run calibrated the noise of the iterative baseline with the RDP accountant (10 rounds, no client sampling), which is looser than the analytic Gaussian accounting used for the one-shot release (for example z = 9.18 instead of 8.14 at epsilon 1). Because 10 full-participation Gaussian rounds compose exactly to one Gaussian mechanism with z_eff = z / sqrt(10), the baseline was rerun with z = sqrt(10) times the analytic z of the one-shot release, so that both methods use the same accountant. The first run is kept as results/oneshot_a_rdp_baseline.json. The one-shot results are unchanged because their random streams do not depend on this setting. The baseline hyperparameters were not re-tuned.
2. Dreyer data: all 87 subjects were retained (no exclusions); 80 windows per subject, 40 per run, balanced classes.
3. Ablation (clip norm, no Euclidean alignment, global instead of client-local z-scoring) was run on the five evaluation folds after the main results, at epsilon 1 and 8.8, 20 noise draws per fold (src/ablation_os.py). It was not used to select any setting.
4. The cross-dataset suite was first started with a loader that exhausted memory and was killed before writing any output; the loader was changed to build the feature bank per subject and the suite was rerun unchanged.

## Addendum 5, 2026-12-22 (revision 3; written after the first three centralised folds on BNCI2014-002 and the first PhysioNet tuning run were seen)
Purpose: compare the method with a published federated EEG method (FedBS, Jia et al., TNSRE 2024) on public benchmarks used by that study.
Benchmarks: BNCI2014-001 (9 subjects, 4 classes), BNCI2014-002 (14 subjects, 2 classes), BNCI2015-001 (12 subjects, 2 classes); 8 to 30 Hz, Euclidean alignment per subject, leave-one-subject-out; signals resampled to 80 Hz to fit the compute budget (FedBS used 250 Hz and 512 Hz sources). BNCI2015-001 keeps 398 trials per subject because the last epoch of two runs exceeds the recording.
Frozen one-shot method: clip 4, epsilon grid, delta 1e-3, no tuning on the benchmarks; for 4 classes the client vector is the concatenation of (class mean minus overall mean) for all classes, clipped jointly.
Deep baselines: centralised EEGNet (100 epochs), FedAvg and FedBS (100 communication rounds instead of 200, half of the clients per round, 2 local epochs, SGD lr 0.005, momentum 0.9, weight decay 1e-4), seed 0 first; FedBS used 6 seeds. FedProx, SCAFFOLD and MOON are implemented but not run unless compute allows.
PhysioNet: FedBS without privacy and with client-level DP (Poisson q 0.5, 60 rounds, clip 0.5, z 2, epsilon 8.80; each client keeps its own batch-normalisation affine parameters between rounds, and their changes are also part of the clipped, noised update that forms the model given to unseen users); local learning rate chosen on the 15 development subjects, separately with and without privacy (grid first {0.05, 0.1, 0.2}, extended to 0.4 and 0.8 for FedBS after 0.2 sat on the edge; {0.05 to 0.4} with privacy); 5 folds, 3 seeds.
Online-style evaluation: unseen subject aligned and standardised using only the first k windows (k = 0, 5, 10, 20, 30) or all past windows (causal); scored on windows 31 to 45.
Implementation change: the first EEGNet block (temporal filter, batch normalisation, spatial filter) is computed in an algebraically equivalent order (spatial filter first, temporal filter by FFT, batch statistics from lag Gram matrices). Outputs and gradients match the direct implementation to below 1e-15 in double precision; the first centralised folds gave identical accuracies.
Correction, 2026-12-22: an earlier wording of this addendum said that the batch-normalisation parameters stay on the client; the code also averages them into the shared model, inside the clipped and noised update. Three FedBS fold runs made with learning rate 0.2 before the grid was extended are kept in results/bench_pn_superseded and are not used.
