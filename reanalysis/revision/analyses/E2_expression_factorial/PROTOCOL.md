# Workstream E2 — factorial of the expression baseline and gene coverage in the three matched cohorts

Protocol version 1. Manuscript ADVS-26-20257 (CellCleanroom). Reviewer items: R2.6 (separate the
contributions of normalization, gene selection and input representation) and R2.3 (do encoder-versus-
expression differences arise from model representations, gene coverage or preprocessing).

This file was written before any classifier fit of this workstream on study data. Its SHA-256 and the UTC
time of recording are in `PROTOCOL.sha256.json`. It is never edited afterwards; later changes go into a dated
`AMENDMENTS.md`.

## 0. What existed when this was written

Done before hashing (complete list):
1. Read-only inspection of code, receipts and stored result tables of the revision tree (lung workstream D,
   skin production run and its earlier two-factor experiment, blood annotation run, inference kernels).
2. Three timing pilots on **synthetic data only** (`scripts/00_timing_synthetic.py`,
   `00b_timing_threads_synthetic.py`, `00c_timing_gradient_synthetic.py`; logs in `logs/`).
3. A synthetic end-to-end self-test of the code (`scripts/selftest_make.py`, `cache/selftest_01/`;
   8 synthetic donors x 150 synthetic cells).
4. SHA-256 of the input files listed in section 2; var/obs column names of the three count files.

Results known to the author at this point: the stored (published) expression and encoder results of the three
cohorts, and the stored four cells and five contrasts of the earlier two-factor skin experiment (log transform
+5.57 points at raw-variance selection, interaction -1.44). No count value of a study cell had been read by this
workstream, no E2 fit, prediction or score existed, and no coverage or retention share had been computed for
blood or skin (dictionary-level coverage of lung exists in workstream D and had been seen only as a file listing).

## 1. Questions and claim ceiling

Part 1 (R2.6). On identical cells, labels and donor-held-out folds, how much does the expression baseline move
when normalization, gene selection and the representation handed to the classifier are varied in a full factorial,
and how do these movements compare with the encoder-versus-expression differences already reported?

Part 2 (R2.3). (i) Does the published expression baseline change when it may only use the genes that each encoder
can accept? (ii) What share of each cell's counts lies in each encoder's vocabulary, and what share is still
present after the encoder's own input construction?

Claim ceiling: descriptive sensitivity analysis of one linear probe in three cohorts. No encoder is run or
retrained, so nothing here shows what an encoder would do with other inputs. The factorial concerns the expression
baseline only. Intervals are conditional on the fitted probes, the selected cells and the folds.

## 2. Inputs (read-only)

| Cohort | Cells / donors | Counts (`X` = raw counts) | sha256 | Assignments (cells, labels, donor folds) | sha256 |
|---|---|---|---|---|---|
| blood (HIHA) | 64,000 / 64 | `external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad` | bb317986e53c5135d95745dbb3e36d8fd491e271564cf5dabb337c1ef1cda7a5 | `external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz` | 812f05a72ec94b0a6cb693862fa2a9bf07afcfb5b13293e99f73eda4d60f3e50 |
| skin | 34,000 / 17 | `skin_encoder_bridge_v1/attempt01/master_counts.h5ad` | 6b9d439bbb42effe2f66c1a6eef7a7d493589802834e2c6bf14166da390d746d | `skin_encoder_bridge_v1/attempt01/master_assignments.csv` | a926394890b94912bcb17539b1ac6a2a9890949721d3730bcfae8b272bb6684a |
| lung | 27,000 / 27 | `claude_v1/D_lung_encoders/data/lung/lung_counts.h5ad` | b5041b6a3e69c6343c0df5639d14095f24849f595519dc3c539906dab9ce8e9d | `claude_v1/D_lung_encoders/data/lung/assignments.csv` | 0f4cc7805f103e4c3bef7b3d7dcefb61c54bcd53b84924fee3cc4b57661cf04f |

Label levels (all native levels of the stored runs; no pooling, no removal of rare classes):
blood `AIFI_L3` (71, fine, primary), `AIFI_L2` (29, intermediate, secondary), `AIFI_L1` (9, coarse, secondary);
skin `Cell_type_granular_v2` (86, fine, primary), `Cell_type` (16, coarse, secondary);
lung `fine_label` (57, fine, primary), `coarse_label` (27, coarse, secondary). Folds: column `donor_fold` (4 folds).

Stored results that must be reproduced or are compared against (read-only):
- blood expression fits `external_annotation_v2/arms/expression/fits/<level>__donor<fold>/`; summary
  `external_annotation_v2/common_primary/verified_endpoints_and_contrasts.csv`
  (91461527e385779add98570c29b2b50e19044e7046555e0adc1e23096a313d97); resampling weights
  `external_scale_v2/evaluation_freeze/frozen/uncertainty_weights.npz`
  (bbdbc8fe770a3f9ded143cecd1d8480f0f3458533e976c9197e2cb5d2f053764, array `donor_weights`).
- skin expression fits `skin_annotation_production_v2/runs/skin34k_01/fits/expression/donor<fold>/<level>/`;
  summary `.../sessions/6ed92433bd964091ac34e1330514e693/summary/summary.json`
  (cba1d4aa467fcbaa8f85b6dba7e17b55578a5e9d3780b0c10debcfda340ef3d0); earlier two-factor experiment
  `skin_factorial_execution_v1/runs/skin34k_C1_v1/ledger/fits/<arm>__<level>__donor__<fold>/` and
  `.../report/summary.json` (b6c37ab00894c69daeb283a73287e32e57bb1ab060a6b79b367a852db237235b).
- lung expression fits `claude_v1/D_lung_encoders/results/probes/fits/expression/donor<fold>/<level>/`;
  summary `claude_v1/D_lung_encoders/results/tables/summary.json`
  (bbec56e8c01cb55ede908c95533a28f36a1f3f1219a5b5b555989ab2cac5b6c4).
- stored encoder predictions (Geneformer V1-10M final layer, scGPT CP, UCE 4-layer, UCE 33-layer) of the same
  three runs (`.../arms/<method>/fits/`, `.../fits/<method>/`); stored encoder jobs under
  `external_inference_v2/jobs/hiha64k_v1_*`, `skin_inference_v1/jobs/skin34k_v1_*`,
  `claude_v1/D_lung_encoders/runs/lung_*` (token datasets, pre-processing files, per-batch records).

Pinned code, loaded as unmodified function bodies and checked by SHA-256 at every use:
`external_annotation_v2/core.py` (0736927d…78c75c: `select_panel`, `count_features`, `score`),
`external_annotation_v2/summarize.py` (6d825981…1010a1: `interval`, `matched`),
`external_annotation_v2/replay.py` (44b80cea…bbc0a: `manual_predict`),
`skin_annotation_production_v2/pipeline.py` (0c49064f…65d211: `endpoint`),
`external_scale_v2/evaluation_freeze/PROBE_ENVIRONMENT.json` (95c7e82d…f6dfdb: classifier and scaler parameters,
package versions), `external_inference_v1/run_inference.py` (9ea555ab…29cf7) and
`claude_v1/D_lung_encoders/scripts/batch_store.py` (a5bdf468…6ea08) for Part 2(ii).
Interpreter: `venv-geneformer` (scikit-learn 1.6.1, numpy 2.2.6, scipy 1.15.3, pandas 2.2.3), executed only;
`venv-scgpt-repair-v2` and `venv-uce-repair-v2` executed only for Part 2(ii). No package is installed anywhere.

## 3. Design of Part 1

Three factors, fully crossed, on the same cells, labels and donor folds; everything data-dependent (library
totals excepted, which are per-cell) is learned on the training fold only.

**Normalization (4 levels = library-size scaling x log transform).**
`raw` (counts as they are), `cp10k` (count x 10,000 / library total), `log1p_raw` (natural log1p of the count),
`log1p_cp10k` (natural log1p of CP10K; **published**). The library total is the cell's total over all retained
genes of the count file, in the storage convention of the stored run of that cohort (float32 totals for skin and
lung, float64 for blood).

**Gene selection (4 levels = variance criterion x panel size), training fold only.**
`R1000` (the 1,000 genes with the highest raw-count variance; pinned `select_panel`; **published**),
`L1000` (the 1,000 genes with the highest variance of log1p(CP10K) values; same pinned ordering rule applied to
the log-normalized training matrix, as in the earlier skin experiment), `R5000`, `L5000` (the same two criteria,
5,000 genes). The criterion is independent of the normalization level used for the features.

**Representation handed to the classifier (2 primary levels + 1 supplementary).**
`G` (the selected genes, standardized with a training-fold StandardScaler; **published**);
`Ps` (50 principal components of the training-fold-standardized genes);
`Pu` (supplementary: 50 principal components of the unstandardized normalized values, i.e. PCA centres but does
not rescale genes — the usual log-normalize -> HVG -> PCA route).
PCA: `sklearn.decomposition.PCA(n_components=50, svd_solver="covariance_eigh")`, fitted on the training fold,
no whitening. Component scores are then standardized with a training-fold StandardScaler before the classifier,
exactly as every representation in the paper (genes or embeddings) is.

Cells of the design: 4 x 4 x 2 = 32 primary cells and 16 supplementary `Pu` cells = 48 per cohort.
The primary factorial is equivalently a 2^5 design in five binary sub-factors: A library-size scaling (none /
CP10K), B log1p (no / yes), C selection criterion (raw-count / log-normalized variance), D panel size (1,000 /
5,000), R representation (genes / 50 PCs of standardized genes). Reviewer factor "normalization" = {A, B},
"gene selection" = {C, D}, "input representation" = {R}.
Published cell: (`log1p_cp10k`, `R1000`, `G`). The four cells of the earlier two-factor skin experiment are
contained: N1S0 = published, N0S0 = (`cp10k`, `R1000`, `G`), N0S1 = (`cp10k`, `L1000`, `G`),
N1S1 = (`log1p_cp10k`, `L1000`, `G`).

## 4. Probe and execution of the fits

Classifier, identical in every cell: scikit-learn `LogisticRegression` with the parameters of the pinned probe
environment record (C = 1, class_weight = "balanced", L2, lbfgs, tol = 1e-4, max_iter = 1000, random_state = 0);
StandardScaler(copy, with_mean, with_std defaults) fitted on the training fold. No tuning of any kind. One fit per
cohort x cell x donor fold x label level. A fit that does not converge within 1,000 iterations is kept as fitted,
flagged in every table that uses it, and reported; no parameter is changed.

Numerical threads. All fits run single-threaded on one pinned core, with one exception fixed here in advance:
the *anchor* fits — the cells that have a stored counterpart (published cell in every cohort; the three further
cells of the earlier skin experiment), representation `G` — run with the thread count of the stored fits they
must reproduce (blood 4, skin 2, lung 2), pinned to exactly that many cores and counted against the 8-core
limit. Reason: the synthetic thread test (`logs/00b_timing_threads_synthetic.log`) showed that coefficients of
this classifier differ at the 1e-16 level between 1, 2 and 4 threads, so bitwise reproduction of stored fits is
only to be expected at the stored thread count. The anchor fits are the design's values for those cells. As a
diagnostic, the same cells are also fitted single-threaded (`G_t1diag`); these duplicates never enter the
analysis and are reported only as the number of predictions that differ from the anchors.

Seeds: the classifier's random_state is 0 (lbfgs is deterministic); PCA (`covariance_eigh`) has no random
component; resampling weights are the stored ones of each cohort (section 6). No other randomness exists in
Part 1 and Part 2(i).

## 5. Endpoints

Out-of-fold predictions of the four donor-held-out folds; every cell of the cohort is in the denominator
(all-query scope, including cells whose true label has no training support in that fold).
Primary: fine-label macro recall averaged per test donor (recall averaged over the true labels observed in a donor,
then averaged equally over donors; pinned `score`). Secondary: fine-label accuracy (mean of per-donor accuracy;
equal to pooled accuracy because every donor contributes the same number of cells); both endpoints on the coarse
(and, for blood, intermediate) labels.

## 6. Effects, intervals and comparisons (all fixed here)

Let m(cell) be the equal-donor mean of the endpoint in a design cell. All quantities are reported for every
cohort, label level and endpoint; the fine-label macro recall is primary.

1. Cell table: m for all 48 cells with interval, difference from the published cell (paired), rank among the 32
   primary cells, number of non-converged folds.
2. Main effects, averaged over the other two factors (32 primary cells): marginal mean of each level; every
   pairwise difference between levels of normalization (6) and of gene selection (6); `Ps` minus `G`.
3. Simple effects at the published cell: published minus each other normalization (3), each other selection minus
   published (3), `Ps` minus `G` (1), supplementary `Pu` minus `G` (1).
4. Two-way interactions as differences of differences against the published level of each factor, averaged over
   the third factor: normalization x selection (9), normalization x representation (3), selection x representation
   (3). Three-way interaction: the nine normalization x selection differences of differences at `Ps` minus the same
   at `G`.
5. Binary decomposition: the 31 factorial effects of the 2^5 design (5 main effects, 10 two-way, 10 three-way,
   5 four-way, 1 five-way), each defined as a difference (main effect) or difference of differences averaged over
   the remaining sub-factors (coefficient = product of signs / 2^(5 - order)).
6. Variance decomposition of the 32 primary cell means: with the standard orthogonal 2^5 effects E_T,
   sum over T of (E_T / 2)^2 equals the variance of the 32 cell means; reported are the share of that variance and
   the root-mean-square deviation attributable to normalization ({A, B, AB}), gene selection ({C, D, CD}),
   representation ({R}), normalization x selection, normalization x representation, selection x representation,
   and the three-way term (all terms containing all three factors).
7. Range across the design: best and worst cell and their difference, for the 32 primary cells and for all 48;
   rank of the published cell; published minus best cell.
8. The five contrasts of the earlier skin experiment (N at S0, N at S1, S at N0, S at N1, NxS; `G` only),
   computed in every cohort.
9. Encoder comparison (stored encoder predictions, no encoder is run or refitted): for each of the four encoders
   and each of the 48 expression cells, encoder minus expression cell (paired); per encoder the number of cells in
   which the interval lies above 0, includes 0, or lies below 0, and the smallest and largest contrast. The stored
   encoder-minus-expression values are re-read from the stored tables; the recomputation at the published cell
   must equal them (reported as a check).
10. Supplementary: `Pu` minus `Ps` and `Pu` minus `G`, averaged over the 16 normalization x selection cells.

Intervals: 95 % percentile intervals (2.5 %, 97.5 %; pinned `interval`) over the 5,000 donor-multinomial
resamples already used for each cohort — blood: the stored `donor_weights`; skin:
`numpy.random.default_rng(20261112).multinomial(17, uniform, 5000)`; lung:
`numpy.random.default_rng(20261125).multinomial(27, uniform, 5000)` over the sorted donor IDs. The same resamples
are used for every cell and contrast, so all contrasts are paired by donor. Linear contrasts are resampled as
per-donor contrast values; the variance shares, root-mean-square deviations and the range (maximum minus minimum
of resampled cell means) are recomputed in every resample. Probes are not refitted in resamples.
No p-values and no multiplicity adjustment; the number of contrasts is stated wherever intervals are counted.
Known bias, stated with the results: the range and the variance shares of small terms are biased upward by
sampling noise (a maximum of noisy estimates); the range is therefore also given with the best and worst cell held
fixed.

How the comparison with encoders will be worded: by the numbers of item 7 and item 9 only (range of the expression
baseline across the design next to each encoder-minus-published-expression difference, and the count of cells
in which the sign or the interval verdict of an encoder contrast differs from that at the published cell).
Choosing the best-scoring expression cell after the fact is not proposed as a new baseline.

## 7. Gates (before the grid of a cohort is started)

Per cohort, for the anchor fits of the published cell, every label level and fold:
(a) every out-of-fold prediction identical to the stored production prediction (same cells in the same order,
same truth, same support flag), identical training-fold gene panel and class list;
(b) macro recall, its interval and accuracy, recomputed from these predictions with the pinned `endpoint` and
with E2's own assembly, equal to the stored summary values within 1e-12.
Skin additionally: (c) the anchor fits of N0S0, N0S1 and N1S1 give predictions and panels identical to the stored
fits of the earlier experiment (both label levels, donor folds), and the four stored cell endpoints and five
stored contrasts (donor split, all-query, all donors) are reproduced within 1e-12.
Coefficient equality is recorded but is not part of the criterion.
A cohort whose gate fails is stopped: none of its other units is started, the failure is reported, and no
setting is changed to make it pass. The gate of a cohort is evaluated once and never re-evaluated.
A cohort enters the analysis of section 6 only if its gate passed and all fits of its 48 cells exist.

## 8. Part 2

**(i) Vocabulary-restricted refits of the published recipe** (`log1p_cp10k`, `R1000`, `G`, single-threaded),
one per gene universe: Geneformer V1 (Ensembl ID -> 30M mapping -> present in the 30M gene-median and token
dictionaries), scGPT CP (gene symbol in the checkpoint vocabulary; count must equal the stored mapping receipt),
UCE (source features retained by the protein-embedding filter as listed in the stored mapping receipts; the
4-layer and 33-layer models share it, the lists must be identical), and the genes accepted by all of them.
Primary variant: the published pipeline applied to the count matrix restricted to the universe (selection and
library totals within the universe). Sensitivity variant: selection within the universe, library totals over
all retained genes. Reported: endpoint with interval, change from the unrestricted published cell (paired
interval), size of the universe, how many of the published 1,000 genes lie inside it, panel overlap.

**(ii) Count shares per cell**, without any model forward pass:
- vocabulary share = counts in genes of the model's vocabulary / the cell's total counts;
- input share = counts in genes that are present in the model's input sequence / the cell's total counts
  (also: number of genes in the input, number of accepted genes with a non-zero count, share of cells limited by
  the input construction).
  - Geneformer V1: the stored token datasets of the production jobs (rank-value encoding, at most 2,048 tokens);
    a gene is present when its token is in the cell's token list. Check: token count = min(2,048, number of
    accepted genes with a non-zero count) for every cell.
  - scGPT CP: replay of the production batch construction through the pinned kernel up to the batch loop
    (vocabulary matching, model construction and weight loading as in production, no forward call): non-zero
    genes, 51-bin value binning, uniform random sampling of 511 genes when a cell has more. A gene is present when
    it is among the sampled genes.
  - UCE (both depths): replay of the package's sampling from the stored pre-processing files: 1,024 gene tokens
    drawn with replacement with probability proportional to log1p(count); a gene is present when it is drawn at
    least once.
  For scGPT and UCE the replay is random; it counts as the production input only where the hash of the rebuilt
  batch equals the input hash stored for that batch by the production job (and, for UCE, by both jobs). Before each
  batch the stored post-forward random state of the preceding production batch is restored (the production resume
  mechanism). Cells in batches whose hash does not match are excluded from the input-share summaries and counted.
  If the input share of a model cannot be obtained in this verified way, that is stated and only the vocabulary
  share is reported for it.
  What these shares do not measure: scGPT replaces values by per-cell rank bins and UCE keeps expression only
  as sampling frequency; a count share says which genes reach the model, not how much quantitative information
  survives.
Summaries: median, quartiles, 2.5–97.5 percentiles, minimum and maximum per cohort and per broad lineage
(blood `AIFI_L1`, skin `Cell_type`, lung `ann_level_1`).

## 9. Grid, timing and execution

Units of work: cohort x (normalization, selection) x donor fold; all label levels and representations of a unit
share its features. Part 1: 192 single-threaded units + 24 anchor units (blood 4, skin 16, lung 4); Part 2(i): 96 units.
Fits: 1,344 (grid; 448 on genes, 896 on principal components) + 52 single-thread duplicates of anchors
+ 224 (restriction) = 1,620. Part 2(ii): 9 tasks (3 models x 3 cohorts), no fit.

Timing pilot (synthetic data of the cohort shapes, one thread; `logs/00*_synthetic.log`): one loss-gradient
evaluation costs 0.34 s (blood, 1,000 genes, 71 classes), 1.43 s (blood, 5,000 genes, 71 classes), 0.82 s (skin,
5,000, 86), 0.52 s (lung, 5,000, 57); PCA at 5,000 genes and 48,000 cells 35 s; peak memory about 9 GB per
worker. Worst case (every fit runs the full 1,000 iterations): about 34 + 14 + 11 CPU-hours for the gene-level
fits of blood, skin and lung, about 10 for the PCA cells, about 11 for the restricted refits, i.e. roughly
80 CPU-hours or 10 hours on 8 cores; expected much less because the published cell converges in 40–190 iterations.
The grid of section 3 is therefore run in full; nothing is subsampled.

Order: vocabulary masks -> anchor units -> gate per cohort -> remaining units of cohorts that passed, restricted
refits, coverage tasks -> analysis -> receipt. A detached driver (`scripts/driver.py`, started by
`scripts/launch.sh` under nohup/setsid) runs at most 8 cores in total, each worker pinned to its own core(s);
it writes `STATUS.json`, never reruns a finished unit and never overwrites a finished fit (partial or failed fit
folders are kept under a different name). Restarting the driver resumes in place.
Writes only under `claude_v1/E2_expression_factorial/`; everything else is read-only; no existing fit, embedding
or download is rerun or overwritten; no encoder forward pass; nothing leaves the machine; no figures.

## 10. Deviations

A deviation is any change, after this file is hashed, to: cohorts, cells, labels or folds; factor levels or the
set of design cells; classifier, scaler, PCA or thread settings of fits that enter the analysis; endpoints, effect
definitions, resampling or interval rule; gate criteria; exclusion of any cell, donor, fold or fit; the definition
of a vocabulary or of a count share. Each is recorded in `AMENDMENTS.md` with UTC time, reason and whether results
had been seen. Corrections of code errors that do not alter any of these definitions, reruns of units that
stopped for technical reasons, and additional descriptive tables computed from the same predictions are recorded
there as technical notes.

## 11. Reporting

All 48 cells, all effects and all restricted refits are reported, whatever their sign or size, including
non-converged fits and a failed gate. Tables are long-format TSV in `results/tables/`; `README.md` gives the
main numbers; `RECEIPT.json` lists file hashes.
