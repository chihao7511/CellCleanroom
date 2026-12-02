# Workstream E3 — the expression baseline on counts masked to each encoder's per-cell input

Protocol version 1. Manuscript ADVS-26-20257 (CellCleanroom), reviewer item R2.3 (do encoder-versus-expression
differences arise from model representations, gene coverage or preprocessing). Follow-up to workstream E2
(`claude_v1/E2_expression_factorial`, protocol sha256 ba5a6347fc1b5ce226bc9c4396479199d297e7e9c83bcafdd77a0b5e350779d9), requested by
the coordinator.

**This analysis is POST HOC.** It was decided after the results of E2 had been seen and after an external audit
had pointed out that E2 manipulated gene coverage only at the vocabulary level (change of the expression baseline
at most 1.2 points) while the count share that reaches each model's input is much lower (median 34–41 % scGPT,
66–70 % UCE, 92–97 % Geneformer) and was only described. It must be labelled post hoc wherever it is used.

This file was written before any classifier of this workstream was fitted on study data and before any per-cell
input gene set was regenerated. Its SHA-256 and UTC time are in `PROTOCOL.sha256.json`. It is not edited
afterwards; changes go to a dated `AMENDMENTS.md` and are reported.

## 0. What was known when this file was frozen

- All E2 results: the 48 expression cells per cohort (in particular the published cell and the cell
  (`log1p_cp10k`, `R5000`, `Ps`) with fine-label macro recall 60.61 / 62.05 / 76.69 and 75.14 / 62.55 / 77.51 in
  blood / skin / lung), every encoder-minus-expression contrast against them, the vocabulary-restricted refits, and
  the per-cell count shares in each model's vocabulary and input.
- The README of workstream E1b (training-size curves and readouts against the R5000-Ps arm), read for its
  thread and gate rules and table formats.
- Done in this workstream before the freeze: reading of E1/E1b/E2 code and receipts; `results/E2_REFERENCE.json`
  (SHA-256 of 107 E2 files that E3 reads or must reproduce; sha256 of that file
  387e8d7f492638e941485dbcec636989e1c76edce6f43cd0e15bd2b1e88588b9); a plumbing test of the new code on E2's synthetic cohort of
  random numbers with random masks (`scripts/selftest_make.py`, `cache/selftest_01/`). No timing pilot: cost is
  taken from E2's stored fit times.
- Not known: any expression fit, prediction or score on masked counts of study cells; the per-cell gene sets
  themselves (E2 stored only their count shares).

## 1. Question and claim ceiling

If the expression baseline is given, cell by cell, only the genes that an encoder's input construction passed to
that encoder, how far does the baseline fall, and how much of the encoder's distance to the unmasked baseline is
then left?

Claim ceiling. The experiment removes genes from the expression baseline; it does not give genes back to an
encoder, so it cannot show what an encoder would do with a longer input. The masked baseline still receives the
exact counts of the retained genes, whereas Geneformer receives their rank order, scGPT a per-cell 51-bin value and
UCE a sampling multiplicity; value coarsening is not tested here. One linear probe, three cohorts, intervals
conditional on the fitted probes and the four fixed folds.

## 2. Inputs (read-only)

Cohorts, counts, assignments, labels, donor folds, stored encoder predictions, stored resampling weights and
pinned kernels: exactly as E2 protocol section 2 (blood `full_counts.h5ad` bb317986…cda7a5, 64,000 cells / 64
donors; skin `master_counts.h5ad` 6b9d439b…0d746d, 34,000 / 17; lung `lung_counts.h5ad` b5041b6a…ce8e9d,
27,000 / 27; label levels blood `AIFI_L3` (fine, primary), `AIFI_L2`, `AIFI_L1`; skin `Cell_type_granular_v2`
(fine), `Cell_type`; lung `fine_label` (fine), `coarse_label`). The cohort definitions and the pinned kernel loader
are copied from E2's `e2common.py` (sha256 c2d8d501…d81f69b) into `scripts/e3common.py`.
From E2 (hashes in `results/E2_REFERENCE.json`): the stored fits of the published cell (single-thread duplicate
`G_t1diag` and anchor `G`) and of (`log1p_cp10k`, `R5000`, `Ps`); `cells_long.tsv` (03141875…84b1b2a) and
`thread_sensitivity.tsv` (0462f044…53692f6); the vocabulary masks `masks_<cohort>.npz`; the per-cell share tables
`retention_<model>_<cohort>.tsv.gz`; the replay scripts `cov_geneformer.py`, `cov_scgpt.py`, `cov_uce.py`.
Stored encoder jobs (token datasets, pre-processing files, per-batch records): as in E2.
Interpreters: `venv-geneformer` (fits, analysis, Geneformer masks), `venv-scgpt-repair-v2`, `venv-uce-repair-v2`
(mask replay only); executed only, nothing installed. No encoder forward pass.

## 3. Per-cell input masks

One mask per cohort and model family: a boolean matrix cells x source genes, true where the gene was present in
the model input of that cell in the stored production run.
- Geneformer V1: genes whose token is in the cell's stored production token list (rank-value encoding, at most
  2,048 tokens). Source genes that the tokenizer collapsed onto one token are all kept.
- scGPT CP: the checkpoint's preprocessing keeps the non-zero genes of the vocabulary-matched matrix and, when a
  cell has more than 511, draws 511 of them uniformly at random (the remaining genes never reach the model). The
  mask is the sample of the stored production run, recovered by replaying the production batch construction
  through the pinned kernel without a forward call (E2's replay; every rebuilt batch must have the input hash and
  random state stored by the production job). It is not a new draw.
- UCE (one mask for the 4-layer and the 33-layer model, which received identical inputs): genes drawn at least once
  among the 1,024 draws with replacement (probability proportional to log1p count) of the stored production run,
  recovered by replaying the sampling as one continuous random stream from seed 0 (E2 amendment); every rebuilt
  batch must have the input hash stored by both UCE jobs.
The mask scripts are E2's replay scripts with one addition (the gene columns of every cell are kept, not only
their count share).

Mask gate (per cohort and model; a mask that fails is not used and that is reported): (a) the replay is exact for
every cell (token count check for Geneformer; batch hashes for scGPT and UCE); (b) the mask is a subset of the
cell's non-zero counts; (c) the count share of the mask, recomputed from the cohort counts (masked total / total),
equals the per-cell `input_count_share` stored by E2 for every cell exactly (floating-point equality), and for
scGPT and UCE the number of genes equals E2's stored `input_genes` for every cell.
Fallback fixed here: if the scGPT sample of a cohort cannot be recovered exactly, that is stated and the scGPT arms
of that cohort are run on five independent draws of the same sampling rule (seeds 1–5), reporting every draw and
their spread; no single draw is then presented as the production input.

## 4. Arms

Masked counts: for every cell, every count outside that cell's mask is set to zero; nothing else changes (same
cells, genes, dtype conventions: float32 counts for skin and lung, cast to float64 for blood, as in E2).

Two expression configurations, each computed exactly as the corresponding E2 cell (order of operations of E2's
`run_unit.py`, sha256 f8aadd6b…f20a0a1), with the masked matrix in place of the count matrix:
- **P** (published): CP10K and natural log1p (pinned `count_features`), the 1,000 genes with the highest
  training-fold raw-count variance (pinned `select_panel`), StandardScaler, the unchanged probe.
- **S** (second baseline, E2 cell (`log1p_cp10k`, `R5000`, `Ps`)): the same with 5,000 genes, StandardScaler,
  `PCA(n_components=50, svd_solver="covariance_eigh")`, StandardScaler, the unchanged probe.
Probe: class-balanced logistic regression, C = 1, lbfgs, tol 1e-4, max_iter 1000, random_state 0 (pinned probe
environment record). Gene panel, scalers and PCA are fitted on the training fold of the masked matrix only. No
tuning. A fit that does not converge is kept, flagged and reported.

Library-size variants:
- **primary — masked totals**: every step, including the library total of CP10K, is computed on the masked
  counts (the baseline knows only what the model was given);
- **sensitivity — unmasked totals**: the library total is the cell's total over all genes of the unmasked
  counts; gene selection, scaling and PCA are still computed on the masked values.

Arms per cohort: 3 masks x 2 variants x 2 configurations = 12 masked arms, plus the unmasked reference arms
through the same code with an all-ones mask (every stored count kept): P and S.

Threads (rules of E1b): every fit of this workstream runs with one numerical thread on one pinned CPU, and the
reference of every contrast is the single-thread all-ones arm of the same configuration, so that masked and
unmasked arms differ only by the mask. One exception serves the gate only: configuration P with the all-ones mask
is fitted a second time with the thread count of the stored production fits (blood 4, skin 2, lung 2; one pinned
CPU per thread) — this arm must reproduce the published predictions and is reported next to the single-thread
reference (E2 found that the thread count alone changes 546 / 51 / 1 fine-label predictions of the published
cell).

## 5. Gate of the fitting code (per cohort, before any masked fit of that cohort)

With the all-ones mask, through the masking code path:
- P, one thread: predictions identical to E2's stored single-thread fits of the published cell (`G_t1diag`);
- P, stored thread count: predictions identical to E2's stored anchor fits of the published cell (`G`), which E2
  showed to be identical to the stored production predictions;
- S, one thread: predictions identical to E2's stored fits of (`log1p_cp10k`, `R5000`, `Ps`).
PASS = identical prediction, support flag and gene panel for every held-out cell in every fold and label level
of all three comparisons, and E2's table values reproduced within 1e-12 (`cells_long.tsv`: macro recall with
interval limits and accuracy of the published cell and of the R5000-Ps cell; `thread_sensitivity.tsv`: macro recall
and accuracy of the single-thread published cell). Coefficient and feature-hash identity and iteration counts are
recorded. A cohort that does not pass is stopped: no masked fit is run for it, the failure is reported, and no
setting is changed to obtain agreement. The gate is evaluated once.

## 6. Endpoints, contrasts and reading rules

Endpoints and uncertainty as in E2: out-of-fold predictions of the four donor folds, every cell in the
denominator; primary endpoint fine-label macro recall averaged per test donor; secondary accuracy, and both on the
coarser label levels. 95 % percentile intervals (2.5, 97.5) over the 5,000 stored donor resamples of each cohort
(blood stored `donor_weights`; skin seed 20261112; lung seed 20261125), the same resamples for every arm, so every
contrast is paired by donor; probes are not refitted in resamples. Status of a contrast: above / below (interval
excludes 0) / not distinguishable.

For every cohort, label level, endpoint, configuration (P, S) and library-size variant:
1. each arm with interval;
2. masked minus unmasked expression, for each of the three masks (reference: single-thread all-ones arm of the
   same configuration; for P also against the stored-thread-count arm, labelled as such);
3. encoder minus unmasked expression (the existing contrast; for P both against the single-thread reference and
   against the stored-thread-count arm, the latter being the published contrast, checked against the stored
   production value);
4. encoder minus the expression baseline masked to that encoder's own input (Geneformer against the Geneformer
   mask, scGPT against the scGPT mask, UCE 4-layer and UCE 33-layer against the UCE mask);
5. change of the encoder contrast by masking = (4) minus (3) = unmasked minus masked expression, with interval;
6. fraction of the deficit removed = (unmasked minus masked) / (unmasked minus encoder), recomputed in every
   resample, reported only where the encoder is below the unmasked baseline (interval of (3) below 0).

Reading rule for "does input truncation account for the gap" (per encoder, cohort and configuration; primary
variant; fine-label macro recall; the sensitivity variant and accuracy are reported next to it):
- `no_deficit_to_explain`: the encoder is not below the unmasked baseline (interval of (3) includes 0 or is above);
- `accounts_for_gap`: the encoder is below the unmasked baseline, masking lowers the baseline (interval of (2)
  below 0) and the encoder is no longer below the masked baseline (interval of (4) includes 0 or is above);
- `accounts_for_part`: masking lowers the baseline but the encoder is still below the masked baseline;
- `does_not_account`: masking does not lower the baseline (interval of (2) includes 0 or is above) and the encoder
  is still below the masked baseline;
- `inconclusive`: masking does not detectably lower the baseline and the encoder is not detectably below the
  masked baseline.
No p-values, no multiplicity adjustment; the number of contrasts is stated. Differences below about 0.3 points are
within the solver noise documented by E2.

Tables (long format, proportions): `arms_long.tsv`, `contrasts_long.tsv`, `MAIN_NUMBERS.tsv` (one row per cohort,
encoder, configuration and endpoint at the fine label level), `encoder_reference.tsv`, `per_donor_scores_long.tsv`,
`fit_inventory.tsv`, `mask_summary.tsv`.

## 7. Execution

Units: cohort x mask x variant x configuration x donor fold (all label levels of a unit share its features):
36 all-ones units (24 single-thread, 12 at the stored thread count) + 144 masked units = 180 units, 420 fits;
9 mask tasks (no fit). Expected cost from E2's stored fit times: below 10 CPU-hours.
Order: mask tasks and all-ones units -> gate per cohort -> masked units of cohorts that passed and of masks that
passed their gate -> analysis -> receipt. Detached resumable driver (`scripts/e3_driver.py`, `scripts/launch.sh`,
nohup/setsid), at most 10 CPUs chosen among idle cores after checking the running jobs, every worker pinned;
`STATUS.json`; a finished unit is never rerun and no finished fit or mask is overwritten.
Writes only under `claude_v1/E3_input_truncation/` and its small local mirror; E2, E1 and every other directory
are read-only. No figures, no manuscript text, nothing leaves the machine.

## 8. Deviations

A deviation is any change, after this file is hashed, to: cohorts, cells, labels, folds; the definition of a mask
or of its gate; the two configurations, the library-size variants, the probe or thread settings of fits that
enter the analysis; the gate criterion; endpoints, contrasts, resampling, interval or reading rules; exclusion of
any cell, donor, fold or fit. Each is recorded in `AMENDMENTS.md` with UTC time, reason and whether results had
been seen, and reported to the coordinator. Code corrections that change none of these, reruns after technical
stops and additional descriptive tables from the same predictions are listed there as technical notes.

## 9. Reporting

Every arm and contrast is reported whatever its sign or size, including failed gates, failed masks and
non-converged fits. `README.md` states, per model and cohort, whether input truncation accounts for the gap by the
reading rule above; `RECEIPT.json` lists file hashes.
