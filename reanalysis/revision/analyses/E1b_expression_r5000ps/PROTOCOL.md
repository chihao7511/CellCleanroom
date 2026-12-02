# Workstream E1b — the E1 size curves and readouts against a second expression arm (`expression_r5000ps`)

Protocol version 1. Manuscript ADVS-26-20257; reviewer items R1.1 and R2.3. Follow-up to workstream E1
(`claude_v1/E1_scale_readout`, protocol sha256 3e68e362e428b883a0ae4864e9faac2afd94a906a2b602e160e8d70782f7e49c) requested by the coordinator.

**This analysis is post hoc.** It was decided after the results of E1 (size curves and readouts against the
published expression arm) and of E2 (32 expression pipelines at full size) had been seen, and the arm studied here
was chosen because of its E2 result. It must be labelled post hoc wherever it is used.

This file was written before any classifier of this workstream was fitted on study data; its SHA-256 and UTC time
are in `PROTOCOL.sha256.json`. It is not edited afterwards; changes go to `AMENDMENTS.md` and are reported.

## 0. What was known when this file was frozen

- All E1 results. All E2 results, in particular for E2 cell (`log1p_cp10k`, `R5000`, `Ps`) at full training size:
  fine-label macro recall 75.14 blood, 62.55 skin, 77.51 lung, and its full-size position against the encoders
  (e.g. blood UCE 33-layer minus this cell -8.94; against the published cell +5.59). The full-size
  logistic-regression point of every comparison below is therefore known.
- Not known: this arm at any reduced training size, and this arm under kNN or MLP.
- Done before the freeze in this workstream: reading of E1/E2 code, receipts and tables; `results/E2_REFERENCE.json`
  (hashes of the 12 E2 prediction files that the gate must reproduce; sha256 20239ea28bd3008c0f22ef3bc09cf1bcaaaf9f815928a6d7daf37004265cc085); a plumbing test of
  the new code on E1's synthetic cohort of random numbers (`scripts/02_synthetic_test.py`, `results/synthetic/`);
  a run of the scoring self-check on stored E1 units of lung (reproduces the stored E1 tables; no new fit).
  Timing was taken from E2's stored unit wall times; no further pilot. No feature, panel, classifier, prediction
  or score of the new arm on study cells existed.

## 1. Question

E1 made two headline statements against the published expression arm (log1p CP10K, 1,000 raw-variance genes,
standardized genes): (i) the margin of scGPT and UCE over expression is largest at small training size and moves
towards expression with more training data; (ii) under a kNN readout both UCE models are above expression in all
three cohorts. Do they hold against the expression arm `expression_r5000ps`? Three cohorts, fine labels, frozen
encoders not rerun; nothing is extrapolated beyond the tested sizes. Only the expression side is changed; the
encoder embeddings get no corresponding treatment (no PCA), which limits what the comparison can show.

## 2. The new arm

`expression_r5000ps` = E2 cell (`log1p_cp10k`, `R5000`, `Ps`), computed as in E2's `run_unit.py`
(sha256 f8aadd6bd1b70215e133e4844d84852f18a2645676b557771d344a301f20a0a1):
counts per 10,000 of the library total over all genes, natural log1p (pinned `count_features`) -> the 5,000 genes
with the highest raw-count variance (pinned `select_panel`) -> `StandardScaler` -> `PCA(n_components=50,
svd_solver="covariance_eigh")` -> `StandardScaler` -> the unchanged probe (class-balanced logistic regression,
C = 1, lbfgs, tol 1e-4, max_iter 1000, random_state 0). Counts in the source dtype for skin and lung, cast to
float64 for blood, as in E1 and E2. One numerical thread everywhere (E2 fitted this cell single-threaded).

The gene panel, both scalers and the PCA are fitted on the training cells of the unit at hand — for a reduced
training set on that reduced set only, never on the full fold. Query cells are transformed with the fitted steps.

## 3. Grid (identical to E1)

Cohorts, labels, donor folds, complete held-out fold as query, donor axis (1/8, 1/4, 1/2, 3/4 of the training
donors), cells-per-donor axis (125, 250, 500; skin also 1,000), 10 nested orders per axis, and the full size: all
as in E1 (definitions imported from E1's `e1_common.py`, sha256 5f3fff9514533a69fb526a91b849096cf8399fc9fe8a8388fa56aa9a31054cc6). Before every fit the worker
asserts that the ordered training-cell digest equals the digest stored by E1 for the same unit for all five E1
representations; otherwise it stops. The four encoders and the published expression arm are taken from the stored
E1 units (inputs manifest sha256 fc0b8f34324845fc6c64d2a010750c25b4df0e7fbb07acba7243f02125f0ea94); nothing of E1 is refitted or changed.

Fits of the new arm, per cohort and fold: logistic regression at full size (1) and at every reduced size
(10 x 4 + 10 x 3; skin 10 x 4 + 10 x 4); at full size also two neighbour searches (50 neighbours stored) and
three MLP fits. Units: lung 304, skin 344, blood 304 (952; 892 logistic-regression fits).

## 4. Readouts at full size (settings of E1, unchanged)

- Logistic regression: the probe above.
- MLP: E1 settings (512 ReLU units, class-weighted cross-entropy, Adam 1e-3, weight decay 1e-4, batch 256,
  30 epochs, seed 0 primary; seeds 1, 2 and the three-seed mean as sensitivity) on the 50 standardized PCs.
- kNN: exact Euclidean neighbours, k = 15 unweighted vote primary; k = 5, 50 and the class-balanced vote as
  sensitivity; on (a) the 50 standardized PCs and (b) the 50 PCs without rescaling.
  Pairing with the stored E1 kNN units, fixed here: (a) is compared with the E1 "standardized features" variant
  of each encoder and of the published expression arm; (b) with the E1 "conventional inputs" variant (encoders:
  unscaled L2 embedding; published expression: 50 PCs of 1,000 standardized genes).

## 5. Gate (before any other fit of a cohort)

The full-size logistic-regression predictions of the new arm are compared with E2's stored predictions of this
cell in every donor fold (`E2_expression_factorial/results/fits/<cohort>/grid/log1p_cp10k-R5000/fold<k>/Ps/<fine
label>/predictions.csv.gz`). PASS for a cohort = identical predictions and support flags for every held-out cell
in all four folds, and E2's table values of the cell (fine-label macro recall and accuracy with interval limits,
`cells_long.tsv` sha256 03141875c652af734040478e75e28d9b4feb4ba1ff2edd6d2b7116f5784b1b2a) reproduced within 1e-12. Reported per fold: identical or number
differing, iteration counts, identity of panel and feature hashes. If a cohort does not pass, no further fit is
run for it, the failure is reported to the coordinator, and no setting is changed to obtain agreement.
The gate fit is the full-size point of the new arm.

## 6. Endpoints, uncertainty, rules (E1 protocol section 7, unchanged)

Primary: fine-label macro recall per test donor averaged over donors, all query cells. Secondary: accuracy; both
on the training-supported closed set. Reduced sizes: per-donor score averaged over the 10 orders; between-order
SD reported. Interval: 2.5–97.5 percentiles of the stored 5,000 donor draws of each cohort, conditional on fits
and subsets. Status of a difference: above / below (interval excludes 0) / not distinguishable. Trend: change =
difference at full size minus difference at the smallest size (class toward_encoder / toward_expression /
no_detectable_change), slope per doubling, last step, status at every size, same status at all sizes.

Reported: (a) curves of the new arm on both axes; (b) each encoder minus the new arm at every size with the trend
quantities; (c) the new arm minus the published expression arm at every size with the same quantities; (d) order
of the six representations at every size; (e) the new arm under every readout variant and each encoder minus the
new arm under the same readout (pairing of section 4), with the difference from the same contrast under logistic
regression.

Whether an E1 conclusion "holds against this arm" is read as follows, fixed here:
- Trend statement: for scGPT, UCE 4-layer and UCE 33-layer on both axes in the three cohorts (18 trends, all
  "toward_expression" in E1), the number that are again "toward_expression"; it holds for a combination only if
  the class is the same. Geneformer (E1: no detectable change in 5 of 6) is reported the same way.
- "UCE is above expression at small training size" (E1: lung and blood on both axes, skin at 125 cells per donor):
  the status of each UCE model at the smallest size of each axis.
- Status at full size and at every size, and the order of the representations, are tabulated next to E1's.
- kNN statement: status of each UCE model against the new arm under the primary kNN (k = 15, unweighted) in each
  cohort, for pairing (a) and for pairing (b); it holds for a cohort and pairing if the UCE model is above.
- Logistic regression versus MLP: number of encoder x cohort pairs with the same status under both.
All results are reported, including those that contradict E1's statements or support them.

## 7. Verification planned

(1) The scoring code, pointed at the published expression arm, must reproduce E1's stored contrast and trend tables
for every cohort (assertion inside scoring). (2) After the grid, six reduced-size units (three cohorts, fold 0,
1/8 of the donors order 0 and 125 cells per donor order 3) are refitted by independent code that rebuilds the
subset from the E1 protocol text and follows E2's `run_unit.py` literally; predictions must be identical
(`results/verify/`). These six refits are verification only.

## 8. Execution

Server only; CPUs 160–169, at most 10, every worker single-threaded and pinned to one CPU; one detached resumable
driver (`scripts/e1b_driver.py`) with `STATUS.json`; units written once, never overwritten. Estimated cost from
E2's stored unit times: 10–25 CPU-hours. Runtime contingency (from runtime only, before any result is inspected):
if the projected wall time of the grid exceeds 24 hours, orders 5–9 of both axes are dropped for all cohorts and
this is recorded as an amendment. Writes only under `claude_v1/E1b_expression_r5000ps/` and its small local
mirror. No figures, no manuscript text, nothing leaves the machine.

## 9. Deviations

Any change to the arm definition, the grid, the readout settings or pairing, the gate criterion, the endpoints,
the bootstrap or the reading rules above is a deviation: dated entry in `AMENDMENTS.md` with the reason and
whether results had been seen, and reported to the coordinator. Code corrections that change none of these are
listed there as well.
