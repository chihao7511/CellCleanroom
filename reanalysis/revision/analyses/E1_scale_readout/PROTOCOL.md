# Workstream E1 — training-size curves and classifier readouts (blood, skin, lung)

Protocol version 1. Manuscript: Advanced Science ADVS-26-20257 (CellCleanroom). Reviewer comments answered:
R1.1 (are the findings relevant beyond small data?) and R2.3 (do differences from the expression baseline
come from the model representations, i.e. do they depend on the classifier that reads them out?).

This file was written before any classifier was fitted on study data inside this workstream. Its SHA-256 and the
UTC time of recording are in `PROTOCOL.sha256.json`. It is never edited afterwards; any later change is a dated
entry in `AMENDMENTS.md`.

## 0. What existed when this file was frozen (complete list)

1. Read-only inspection of code, receipts, assignments (cell, donor, label, fold columns) and the stored full-size
   results of the three cohorts. The full-size results (the 100 % point of every curve below, logistic regression)
   are therefore known: they are the numbers already in the manuscript and in workstream D. Nothing about any
   reduced training size or any other classifier was known.
2. `scripts/00_timing_synthetic.py` on synthetic Gaussian data only (`logs/00_timing_*.log`): single-thread cost of
   the probe at the cohort shapes; brute-force kNN and MLP cost; and the observation that the number of numerical
   threads changes the fitted logistic-regression coefficients in the last bits (1 vs 2 vs 4 threads: maximum
   absolute coefficient difference about 2e-15 after 16 iterations). This fixes how the gate is run (section 8).
3. `scripts/01_inputs_manifest.py`: SHA-256 of every input and of every stored fit that the gate must reproduce
   (`results/INPUTS.json`, sha256 fc0b8f34324845fc6c64d2a010750c25b4df0e7fbb07acba7243f02125f0ea94). Hashing only.
4. `scripts/02_synthetic_test.py`: a plumbing test of the whole pipeline on a synthetic cohort of random numbers
   (12 donors x 200 cells; `results/synthetic/`, kept apart from all results). No study data were read by it.

No feature matrix, gene panel, classifier, prediction or score for any study cell had been computed in this
workstream.

## 1. Questions and claim ceiling

Q1 (R1.1). For each cohort, is the difference between each frozen encoder and the expression baseline at the full
training size a small-sample result that changes as training data increase, or is it stable over the available
range? Q2 (R2.3). At the full training size, does the position of each encoder relative to expression depend on
the classifier used to read the representation out?

Ceiling. Three cohorts, one annotation task each, fine labels only, frozen encoders that are not rerun. Training
size is varied only downwards from the existing cohorts (1/8 to 1 of the training donors; 125 cells per donor to
all cells). Statements are limited to this range; nothing is extrapolated beyond the full size. Q2 separates
"representation" from "readout" only; gene coverage and preprocessing are not varied here, apart from the two
pre-specified kNN input variants of section 6.

## 2. Inputs (read-only; all hashes re-checked by the code before use)

| cohort | cells / donors / fine labels | donor folds (test donors) | fine-label column |
|---|---|---|---|
| lung (HLCA core, Banovich_Kropski_2020) | 27,000 / 27 / 57; 1,000 cells per donor | 7/7/7/6 | `fine_label` |
| skin (atopic dermatitis atlas) | 34,000 / 17 / 86; 2,000 cells per donor | 5/4/4/4 | `Cell_type_granular_v2` |
| blood (HIHA) | 64,000 / 64 / 71; 1,000 cells per donor | 16/16/16/16 | `AIFI_L3` |

Paths are relative to `work/as_revision_20261102/`.

| file | sha256 |
|---|---|
| lung assignments `claude_v1/D_lung_encoders/data/lung/assignments.csv` | 0f4cc7805f103e4c3bef7b3d7dcefb61c54bcd53b84924fee3cc4b57661cf04f |
| lung counts `claude_v1/D_lung_encoders/data/lung/lung_counts.h5ad` | b5041b6a3e69c6343c0df5639d14095f24849f595519dc3c539906dab9ce8e9d |
| lung Geneformer `claude_v1/D_lung_encoders/runs/lung_geneformer_v1/invocations/a20261125T234904288943/embedding.npy` | fe2d99432030bb676771820c74dd2e42da8de6bda2192fd556e27561d8791700 |
| lung scGPT `.../lung_scgpt_cp/invocations/a20261126T001929835162/embedding.npy` | b1e641cbd22abfb9b6f4c6f2eff9878a4761e7da5f99859df677d5e91897716e |
| lung UCE-4L `.../lung_uce_4l/invocations/a20261126T010022592965/embedding.npy` | 062b83b3616e3cab706efcd8612111b8ea8215a3741baafd2c986668756538b5 |
| lung UCE-33L `.../lung_uce_33l/invocations/a20261126T025646187447/embedding.npy` | 1d1918593a17ae8e236a591d8312fff8f6b770cc1f94f33278df122c9049c451 |
| lung stored summary `claude_v1/D_lung_encoders/results/tables/summary.json` | bbec56e8c01cb55ede908c95533a28f36a1f3f1219a5b5b555989ab2cac5b6c4 |
| lung donor draws `claude_v1/D_lung_encoders/results/tables/donor_weights.npz` | a2192e60de7f6b566cad77ffc4612cd1f84254b188e78ddaf90f4c1395abbbc3 |
| skin assignments `skin_encoder_bridge_v1/attempt01/master_assignments.csv` | a926394890b94912bcb17539b1ac6a2a9890949721d3730bcfae8b272bb6684a |
| skin counts `skin_encoder_bridge_v1/attempt01/master_counts.h5ad` | 6b9d439bbb42effe2f66c1a6eef7a7d493589802834e2c6bf14166da390d746d |
| skin Geneformer `skin_inference_v1/jobs/skin34k_v1_geneformer_v1/invocations/a20261112T081712156217/embedding.npy` | 3580e9261e670c4a4b6c3519be73a6bda8d85e3def110399d317b2294583c832 |
| skin scGPT `.../skin34k_v1_scgpt_cp/invocations/a20261112T090356945039/embedding.npy` | 7e778d908fe0d3de50999aec4c137eff678ce421091a890037c4beb43379b4bb |
| skin UCE-4L `.../skin34k_v1_uce_4l/invocations/a20261112T095751032959/embedding.npy` | be15b16c836069837bfa6d7a7be53832d8bd044ff8076d766c8ba11c1852396d |
| skin UCE-33L `.../skin34k_v1_uce_33l/invocations/a20261112T125323465042/embedding.npy` | 6b195890b42c6b0ca05fe47e38ce595184867c705600305bffb226aff96d286c |
| skin stored summary `skin_annotation_production_v2/runs/skin34k_01/sessions/6ed92433bd964091ac34e1330514e693/summary/summary.json` | cba1d4aa467fcbaa8f85b6dba7e17b55578a5e9d3780b0c10debcfda340ef3d0 |
| skin donor draws `.../summary/weights.npz` | 1368f2b8d828b31401e5e4690c176b144f6dea411bd1a9821c642f2138b03cb3 |
| blood assignments `external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz` | 812f05a72ec94b0a6cb693862fa2a9bf07afcfb5b13293e99f73eda4d60f3e50 |
| blood counts `external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad` | bb317986e53c5135d95745dbb3e36d8fd491e271564cf5dabb337c1ef1cda7a5 |
| blood Geneformer `external_inference_v2/jobs/hiha64k_v1_geneformer_v1/invocations/a20261104T062152409183/embedding.npy` | 2b57660495f18cc222a73dd53d5cffe2c23fe478ad5ca038316949b102b0db48 |
| blood scGPT `.../hiha64k_v1_scgpt_cp/invocations/a20261104T080600709906/embedding.npy` | da32c3d79f366a71d0b7941a0f1fe3815ba76469b599b42f666a1fbfacfcb8e5 |
| blood UCE-4L `.../hiha64k_v1_uce_4l/invocations/a20261104T095602910117/embedding.npy` | c00c4b2a2e74bf406bcb1790742c5326b4fcdfa2e3e1a9a47639f88c668cf68e |
| blood UCE-33L `.../hiha64k_v1_uce_33l/invocations/a20261104T145447523370/embedding.npy` | 2c88f3d350d08892eced42b22251121561ba08bae5f1e1651f5143c148702699 |
| blood stored table `external_annotation_v2/common_primary/verified_endpoints_and_contrasts.csv` | 91461527e385779add98570c29b2b50e19044e7046555e0adc1e23096a313d97 |
| blood donor draws `external_scale_v2/evaluation_freeze/frozen/uncertainty_weights.npz` (`donor_weights`) | bbdbc8fe770a3f9ded143cecd1d8480f0f3458533e976c9197e2cb5d2f053764 |
| pinned kernel loader `claude_v1/D_lung_encoders/scripts/probe_kernels.py` | 94aeeb907453d51c6bc7e5239c73e1ed595e56ce7634a7dee42cbb7731ff6e49 |

Embeddings are the stored L2-normalised `embedding.npy` of the single independently verified invocation of each
job (Geneformer: final layer). Each embedding is used only if its hash equals the job's `VERIFIED.json`, the job's
input hash equals the counts hash above, and its cell-ID file equals the assignment order. The stored production
fits that the gate must reproduce (60 prediction files) are pinned by hash in `results/INPUTS.json`.
Authoritative blood annotation run: `external_annotation_v2/arms/<representation>/fits/AIFI_L3__donor<fold>/`.

Software: the frozen interpreter `venv-geneformer` (scikit-learn 1.6.1, numpy 2.2.6, scipy 1.15.3, pandas 2.2.3,
PyTorch 2.6.0+cpu), executed only. No package is installed anywhere.

## 3. Representations and features (unchanged recipe)

Five representations: expression; Geneformer V1-10M final layer; scGPT CP; UCE 4-layer; UCE 33-layer.

- Expression: counts per 10,000 of the full library total, natural log1p, the 1,000 genes with the highest
  raw-count variance **in the training cells of the fit at hand** (for a reduced training set: in that reduced
  set), computed by the pinned functions `select_panel` and `count_features` of `external_annotation_v2/core.py`,
  loaded unmodified through workstream D's `probe_kernels.py`. Counts keep the source dtype for lung and skin and
  are cast to float64 first for blood, exactly as in the respective production code.
- Encoders: stored embedding cast to float64, no other transformation.
- All representations: `StandardScaler` (defaults) fitted on the training cells of the fit at hand.

## 4. Folds, test cells and training subsets

The stored donor-holdout folds are used unchanged. In every fit the query set is the complete held-out fold, so
every cell is predicted exactly once per unit and all test cells and test donors are identical across training
sizes, representations and readouts. Only the training set changes. Fine labels only.

Two axes, each with 10 nested random orders (order index o = 0..9), identical for all five representations
(a subset is a set of cells, so every encoder-versus-expression comparison is paired on the same training cells):

- **Donor axis.** For fold f the training donors are ranked by the hex digest
  SHA256("E1-donor-order|<cohort>|fold<f>|order<o>|<donor_id>") (ties by donor_id). Size p in {1/8, 1/4, 1/2, 3/4}
  keeps the first ceil(p x n) of the n training donors with all their cells. Training donors per fold:
  blood 6/12/24/36 of 48; lung 3/5/10/15 of 20 (3/6/11/16 of 21); skin 2/3/6/9 of 12 (2/4/7/10 of 13).
- **Cells-per-donor axis.** Within each donor the cells are ranked by
  SHA256("E1-cell-order|<cohort>|order<o>|<cell_id>") (ties by cell_id). Size m keeps the first m cells of every
  training donor; m in {125, 250, 500} for blood and lung (1,000 = full) and {125, 250, 500, 1,000} for skin
  (2,000 = full).
- **Full size** (all training donors, all cells) is one fit per representation and fold and is the common end
  point of both axes.

Cohort (lung, skin, blood), `<cohort>` strings "lung", "skin", "blood". Subsets are random with respect to label,
disease and batch; no stratification. Labels without a training cell in a subset stay in the test denominator.

## 5. Classifier for the size curves

The existing probe, unchanged: class-balanced L2 logistic regression, C = 1, lbfgs, tol 1e-4, max_iter 1000,
random_state 0 (the parameter set of `external_scale_v2/evaluation_freeze/PROBE_ENVIRONMENT.json`). A fit that
does not converge within 1,000 iterations is kept as fitted and flagged; no parameter is changed.
Logistic-regression fits: per representation and fold 2 full-size fits (section 8) + 10 x 4 donor-axis + 10 x 3
(skin 10 x 4) cells-axis = 72 (skin 82); total 5 x 4 x (72 + 72 + 82) = 4,520.

## 6. Readouts at full training size (Q2), fixed here, no tuning

Same folds, same full training sets, same standardized features as the logistic regression unless stated.

- **Logistic regression**: the stored probe (the gate fit).
- **kNN (primary kNN)**: exact brute-force Euclidean neighbours among the training cells
  (`sklearn.neighbors.NearestNeighbors(algorithm="brute", metric="euclidean")`), k = 15, unweighted majority vote,
  ties to the lexicographically smallest label (scikit-learn convention), on the standardized features.
  Sensitivity, from the same neighbour lists (50 stored): k = 5 and k = 50; and a class-balanced vote in which each
  neighbour counts 1 / (training size of its class), for k = 5, 15, 50.
  Second input variant ("conventional kNN inputs", sensitivity): encoders = the stored L2 embedding without the
  scaler; expression = the first 50 principal components (`PCA(n_components=50, svd_solver="full")` fitted on the
  standardized training features, scores not rescaled). Same k and votes.
- **MLP (primary MLP)**: one hidden layer of 512 ReLU units, linear output over the training labels,
  cross-entropy weighted by the scikit-learn "balanced" class weights n / (K x n_class), Adam (learning rate 1e-3,
  weight decay 1e-4), mini-batch 256, 30 epochs, reshuffled every epoch, no early stopping, no validation split,
  last-epoch weights, float32, PyTorch default initialisation, seed 0 (`torch.manual_seed` and the shuffling
  generator). Seeds 1 and 2 are run as sensitivity; the mean of the per-donor scores over the three seeds is
  reported as well. No setting is chosen from any test result.

Readout fits: per representation and fold 2 neighbour searches + 3 MLP fits; total 300.
The kNN vote does not use class weights by default whereas the logistic regression and the MLP do; the balanced
vote is reported for that reason. Readouts are not run at reduced training sizes.

## 7. Endpoints, uncertainty, summaries

Scoring uses the pinned functions `score` (core.py) and `interval` (summarize.py).

- Primary endpoint: fine-label macro recall per test donor (mean recall over the true labels observed in that
  donor), averaged equally over all donors of the cohort; all query cells in the denominator (unsupported labels
  count as errors). Secondary: accuracy (per-donor accuracy averaged over donors; identical to pooled accuracy
  here because every donor has the same number of cells); and both endpoints on the training-supported closed set.
- For a reduced size the per-donor score is first averaged over the 10 orders. The between-order standard
  deviation and range of the cohort-level value are reported separately.
- Interval: the conditional 2.5–97.5 percentile interval over the 5,000 stored donor-multinomial draws of each
  cohort (the same draws as the stored results; identical draws for every representation, size and readout).
  It resamples test donors only and is conditional on the fitted models, folds and training subsets.
- Paired difference: representation minus expression per test donor on the same training set, same draws, at
  every size and for every readout. Status of a difference: "above_expression" (interval above 0),
  "below_expression" (interval below 0), otherwise "not_distinguishable".
- Trend, per cohort, axis and encoder: (i) change = difference at full size minus difference at the smallest
  size, with interval; class "toward_encoder" (interval above 0), "toward_expression" (interval below 0) or
  "no_detectable_change"; (ii) slope of the difference per doubling of training size (per-donor least-squares
  slope of the order-averaged difference on log2 size over all sizes of the axis, averaged over donors), with
  interval; (iii) the change over the last step (largest reduced size to full); (iv) the status at every size and
  whether it is the same at all sizes. The same gain and slope are reported for each representation on its own.
- Order of the five representations by the primary endpoint at every size and for every readout variant, and
  whether it equals the order at full size / under logistic regression. This is a description, not a ranking claim.
- Readout: for each variant the endpoint, the paired difference from expression under the same variant, and the
  interaction (difference under the variant minus difference under logistic regression) with interval.

Reading rule fixed here: the full-size encoder-versus-expression result is called stable over the tested range
if its status is the same at every size of both axes; a "toward_encoder" or "toward_expression" class is reported
as a trend whatever its sign. All results are reported, including null results and results unfavourable to any side.

## 8. Reproduction gate (before any other fit of a cohort)

For every cohort, representation and fold the full-size logistic regression is refitted by the E1 worker and
compared with the stored production fit. Because the thread count changes the last bits of the coefficients, the
gate fit uses the numerical thread count of the stored fit (lung and skin 2, blood 4; one pinned CPU per thread).
PASS for a cohort = (a) identical predictions and training-support flags for every held-out cell in all 20 fits,
and (b) every stored endpoint and encoder-minus-expression contrast of the fine-label donor-holdout analysis
(accuracy, equal-donor macro recall and its interval limits; all-query and closed-set) reproduced from the E1
predictions within 1e-12. Coefficient and iteration agreement are recorded. If a cohort does not pass, no further
fit is run for that cohort; the failure is reported and no setting is changed to obtain agreement.
The gate fit is the full-size point of every curve and the logistic-regression row of the readout comparison.
A second full-size fit with one thread is run for every representation and fold as a numerical-noise check
(number of changed predictions and endpoint difference are reported).

## 9. Execution

Server only, at most 10 CPUs (160–169). Gate fits: thread count of the stored fit, one CPU per thread. Every other
worker is single-threaded (OMP/OpenBLAS/MKL = 1, torch threads 1) and pinned to one CPU. Detached resumable driver
(`scripts/e1_driver.py`) with `STATUS.json`; each unit is written once and never overwritten or refitted.
Order: gate fits (lung, skin, blood), gate comparison, grid for cohorts that passed, scoring, receipt.
Estimated cost from the synthetic pilot and the stored iteration counts: about 30 CPU-hours.
Runtime contingency (decided from runtime only, before any result is inspected): if the projected wall time of
the grid exceeds 30 hours, orders 5–9 of both axes are dropped for all cohorts (orders are executed in ascending
order) and this is recorded as an amendment.
Writes only under `claude_v1/E1_scale_readout/` and its small local mirror. No figures. Nothing leaves the machine.

## 10. Deviations

A deviation is any change to: cohorts, cells, labels, folds, test sets, representation recipes, the training-size
grid, the number or definition of orders, classifier or readout settings, seeds, endpoints, the bootstrap, the
gate criterion, or the summary and reading rules above. Every deviation is a dated entry in `AMENDMENTS.md` stating
the reason and whether any result had been seen. Code corrections that change none of these are also listed there;
units affected by a corrected defect are set aside (not deleted) and refitted, unaffected finished units are kept.
