# Workstream G1 — reference panels embedded with the four frozen encoders (reviewer comment R2.7)

Protocol version 1. Written before any classifier fit of this workstream on study data, before any encoder
forward pass on a reference cell, and before any prediction or score of this workstream existed. Its SHA-256
and the UTC time of recording are in `PROTOCOL.sha256.json`. Later changes are allowed only as dated entries
in `AMENDMENTS.md`, each with its reason and whether results had been seen; this file is never edited after
hashing.

Manuscript: ADVS-26-20257 (CellCleanroom). Reviewer item R2.7: "Reference selection changes the direction of
several benchmark comparisons. Could the authors systematically evaluate a larger collection of reference
datasets to determine whether the observed sensitivity is specific to the selected skin and gastrointestinal
references?"

## 0. What was known when this was written

- Workstream B2 (`claude_v1/B2_lung_reference_transfer`): expression-only classifiers trained on five lung
  reference studies and applied to one query study. Its results exist; they show that accuracy depends on the
  reference. They contain no encoder and therefore no comparison between methods.
- Workstream D (`claude_v1/D_lung_encoders`): the four frozen encoders and the expression baseline on 27,000
  cells of the same query study, cross-validated within that study. Its results exist.
- For this workstream, before hashing: metadata, identifiers, gene axes and raw count values were read
  (`scripts/00_explore_inputs.py`, `scripts/01_build_inputs.py`; `results/explore/EXPLORE.json`,
  `data/MATERIALIZED.json`); the fit and scoring code was exercised on synthetic Poisson counts, synthetic
  embeddings and seeded random predictions (`logs/selftest_*.log`, `results/selftest_random/`, numbers
  meaningless). No classifier was fitted on a reference panel, no reference cell was passed through an encoder,
  and no prediction for a query cell from any reference-trained model of this workstream existed.

## 1. Question

B2 cannot say whether the comparison between methods changes with the reference. This workstream asks: on one
fixed set of query cells, does "pretrained encoder minus expression baseline" change sign, status or rank
order when the classifier is trained on a different reference study?

## 2. Cells

Reference panels: the ten primary L8 panels of B2, exactly the cells of the B2 manifests
(`B2/results/panels/L8_{native,matched}_<study>.csv.gz`, hashes in `PANELS.json`): five studies
(Misharin_Budinger_2018, Lafyatis_Rojas_2019, Teichmann_Meyer_2019 with manual labels; Meyer_2021,
Schiller_2021 with transferred labels) x two label compositions (native = the study's own label mix;
matched = identical label totals in every reference). 1,800 cells and six donors per panel. The union is
13,591 distinct cells (2,734 / 2,719 / 2,448 / 2,858 / 2,832 per study in the order above; 742 to 1,152
cells per study belong to both compositions). Panel labels are those of the manifests (HLCA `ann_level_3`).

Query: the workstream-D lung cohort (27 donors x 1,000 cells of Banovich_Kropski_2020, HLCA core), restricted
to cells that carry one of the 8 labels. D and B2 use the same cell identifiers (obs names); the mapping is by
identifier through B2's query manifest `L8_query_Banovich_Kropski_2020.csv.gz`. Result of the mapping, from
metadata only: 19,757 cells, all 27 donors, labels identical in both sources for every cell; every D cell with
an L8 label is in the B2 manifest. Label counts: AT2 4,128; Dendritic cells 538; EC venous 645; Fibroblasts 611;
Macrophages 7,092; Monocytes 3,084; Secretory 676; T cell lineage 2,983. Cells per donor 323 to 973 (median
722); 23 donors have all 8 labels, 4 have 7. Query donors and reference donors are different studies. No query
cell, label or count enters any fitted step.

The 8 labels (L8): AT2, Dendritic cells, EC venous, Fibroblasts, Macrophages, Monocytes, Secretory,
T cell lineage. Only the primary collection and L8 are analysed (no L11, no 3-donor studies).

## 3. Counts and gene axis

- Reference cells: `raw/X` of the HLCA full object (CELLxGENE dataset 9f222629-9e39-47d0-b83f-e08d610c7479,
  sha256 ab7348fb...4308), the object and rows B2 used, read directly with a backed reader and found identical to
  B2's cached counts. One rule for all five references, although the three manual-label studies also exist in
  the HLCA core object: a per-reference choice of source object would itself be a difference between references.
- Query cells: `raw/X` of the HLCA core object as materialised by D (`D/data/lung/lung_counts.h5ad`,
  27,402 genes), because the stored query embeddings were computed from exactly these counts.
- Gene axis for the encoders: D's 27,402 Ensembl IDs in D's order. Reference counts are placed on this axis;
  519 of its genes do not exist on the full-object axis and are zero for reference cells; counts of full-object
  genes outside the axis are dropped (0.03 % to 0.07 % of the count mass of each study's panel cells). Counts
  stay in the source dtype (float32, integer-valued); `n_counts` is the total over the 27,402 genes.
- Known consequence, stated in advance: for the same query cell the two objects are not identical (3.1 % of the
  core count mass lies on genes absent from the full-object axis; on the genes used by the expression arms the
  full-object total is 1.000 to 1.034 times the core total, median 1.0017). Every reference is therefore trained
  on full-object counts and applied to core-object query counts, for the expression arms and the encoders
  alike. Section 9 (S1) measures what this does to the expression arms. For the encoders it cannot be measured
  without re-embedding the query and is carried as a limitation.
- Gene universe of the expression arms P and S: the 15,757 genes of D's axis that are on B2's shared axis
  (Ensembl gene IDs with a non-zero raw count in at least one eligible cell of each of the eight B2 studies; a
  presence rule fixed in B2 before any fit). Counts are restricted to these genes before anything else, so the
  library total of the expression arms is the total over the universe. This is the adaptation needed to carry a
  within-cohort recipe to a cross-study setting; the encoders receive the full 27,402-gene input and apply their
  own dictionaries.

## 4. Representations

Six representations enter the primary analysis; every fitted step is fitted on the reference panel only.

Four frozen encoders, same checkpoints, kernels, environments and preprocessing as D (D protocol section 6):
Geneformer V1-10M final layer, scGPT CP, UCE 4-layer, UCE 33-layer; CPU, seed 0, 8 threads, one encoder at a
time, order Geneformer, scGPT, UCE-4L, UCE-33L. The encoder wrapper (`run_encoder_d.py`, `adapters.py`,
`batch_store.py`, `common.py`) is a byte-identical copy of D's; only the non-scientific driver was adapted
(paths, job names). The 13,591 reference cells are embedded once, in the order "study in the B2 primary order,
then cell identifier ascending" (UCE samples genes with a seeded generator, so the order is part of the
specification). Query embeddings are D's stored, verified embeddings (rows of the 19,757 query cells).
Features: the L2-normalised embedding as float64, StandardScaler fitted on the panel, then the probe.

Two expression arms:

- **P** (published baseline of the matched-cohort analyses): log1p of counts per 10,000, the 1,000 genes with
  the highest raw-count variance in the panel, StandardScaler, probe. Pinned functions `select_panel` and
  `count_features` of `external_annotation_v2/core.py`.
- **S** (second baseline, the E1b / E2 construction): as P with 5,000 genes, StandardScaler, 50 principal
  components (`PCA(svd_solver="covariance_eigh")`), StandardScaler, probe.

Probe for all six: class-balanced L2 logistic regression, C = 1, lbfgs, tol 1e-4, max_iter 1000,
random_state 0 (parameters read from the pinned `PROBE_ENVIRONMENT.json`); scikit-learn 1.6.1, numpy 2.2.6,
scipy 1.15.3, pandas 2.2.3 (`venv-geneformer`); one numerical thread per fit, each fit on one pinned core, at
most eight fits at a time. No tuning. A fit that does not converge within 1,000 iterations is kept as fitted,
flagged in every table that uses it, and reported; no parameter is changed.

Third expression arm, consistency check only: B2's own recipe (shared 15,777-gene axis of the full object,
log1p CP10K over that axis, 2,000 genes, centred randomized PCA with 50 components and seed 42, unweighted
logistic regression, 8 threads, interpreter `envs/B`), refitted with B2's frozen functions on B2's selected
counts; reference and query counts both from the full object, as in B2. It is not part of any contrast of
interest, rank order or summary.

Fits: 6 representations x 10 panels = 60, plus 10 for the consistency arm.

## 5. Gates (all before the fits they protect; a failed gate stops the workstream and is reported)

- **A. Embedding equivalence.** This workstream's copy of the wrapper embeds the first 64 cells of D's lung
  cohort (D's master order) and is compared with rows 0–63 of D's stored embeddings (L2 and raw files; for
  Geneformer also the penultimate-layer files). Pass per encoder, D's criterion: bitwise equality, or maximum
  absolute difference <= 1e-6 together with minimum per-cell cosine >= 0.999999. An encoder that does not pass is
  not run on the reference cells. Every finished encoder job is checked by the unchanged independent verifier
  `skin_inference_v1/verify_production.py`.
- **B. Reproduction of B2.** The consistency arm must reproduce B2's stored predictions. For each of the ten
  panels the 89,004 L8 query cells are predicted exactly as in B2 and compared cell by cell with B2's stored
  files. PASS_EXACT: identical selected-gene hash and no differing prediction among the 19,757 G1 query cells in
  any panel. PASS_WITHIN_TOLERANCE: identical gene hashes and at most 20 differing predictions (0.1 %) in any
  panel. Otherwise FAIL. No score is computed in this gate.
- **C. Determinism.** One unit per kind of representation (P and S on the native Misharin_Budinger_2018 panel
  before the expression fits; Geneformer on the same panel before the encoder fits) is fitted twice in separate
  processes; all stored arrays (predictions, coefficients, intercepts, scalers, gene panel, principal axes)
  must be byte-identical. Thread count (1) and core are recorded for every fit.

## 6. Endpoints and uncertainty (definitions of B2's `05_score.py`)

On the 19,757 query cells, for every fit:

- **Donor-equal accuracy**: mean over the 27 query donors of the within-donor accuracy.
- **Macro recall**: unweighted mean over the 8 labels of the pooled per-label recall (correct cells of the
  label / cells of the label, all query cells pooled).

Pooled accuracy and per-label recall are listed without intervals.

Intervals: 5,000 resamples of the 27 query donors with replacement,
`numpy.random.default_rng(20261129).integers(0, 27, size=(5000, 27))` over the sorted donor identifiers, one
draw matrix for every statistic of this workstream (all arms, references, compositions and contrasts are
paired). Predictions are fixed. In a draw, donor-equal accuracy is the mean of the drawn donors' accuracies and
macro recall is recomputed from the drawn donors' pooled per-label counts; a label without a cell in a draw is
left out of that draw's mean (the number of such draws is reported). Limits: 2.5 % and 97.5 % percentiles,
linear interpolation. Status of a difference: **above** (lower limit > 0), **below** (upper limit < 0),
**includes 0** otherwise. Pointwise intervals; no test, no multiplicity adjustment, no significance claim.
Both endpoints are reported side by side with equal standing.

## 7. Primary contrasts

Encoder minus expression arm P, for each of the 4 encoders x 5 references x 2 compositions x 2 endpoints, with
interval and status; the same against S.

## 8. Primary summaries

1. **Status counts.** For each encoder, expression arm (P, S), composition and endpoint: the number of
   references in which the encoder is above / includes 0 / below.
2. **Direction changes.** For each encoder, expression arm, composition and endpoint, and each of the 10 pairs
   of references: a *direction change* is declared when the two encoder-minus-expression differences have
   opposite signs and both intervals exclude 0. Listed pair by pair, together with (i) opposite signs of the
   point estimates regardless of intervals and (ii) the difference between the two references' contrasts
   (contrast under A minus contrast under B) with its paired interval. Comparisons are between references within
   a composition.
3. **Rank order.** Per reference, composition and endpoint: the order of the six representations by point
   estimate. Per pair of references: the Kendall distance (number of the 15 pairs of representations ordered
   differently), and the same count restricted to pairs of representations whose paired difference has an
   interval excluding 0 under both references with opposite signs. Reported: the 10 distances, their sum, the
   largest, the number of distinct orders among the five references.
4. **Spread.** Maximum minus minimum across the five references of each representation's score and of each
   encoder-minus-expression difference, per composition and endpoint, with the percentile interval of the
   spread over the same draws. The spread of noisy estimates is biased upward; it is a description.

Plain statement to be made in the README, fixed here: "the reference changes the direction of an encoder-versus-
expression comparison" means at least one direction change in summary 2 against arm P; the count is given per
endpoint and for S beside it. A change of status without reversal (for example above under one reference and
includes 0 under another) is reported as such and not called a direction change. "By how much" is answered by
the spread of each contrast (summary 4) and the largest pairwise difference between contrasts (summary 2 ii).

## 9. Secondary, descriptive (not part of any primary summary)

- **S1, source object of the query counts.** The fitted P and S models of every panel also predict the same
  19,757 query cells from their full-object counts (same axis and universe). Reported: both endpoints and the
  paired difference "full-object query minus core-object query" with interval. No additional fit.
- **Consistency with B2.** The consistency arm's endpoints on the 19,757 cells beside B2's published values on
  its 89,004-cell, 37-donor query; and its difference from P.
- **S minus P** per panel.

Nothing else is analysed. In particular: no L11, no additional references, no other label composition, no
hyper-parameter variation, no per-label claims, no Geneformer penultimate layer.

## 10. Outputs

`results/tables/`: `scores_long.tsv`, `contrasts_long.tsv`, `direction_changes.tsv`, `rank_orders.tsv`,
`spread.tsv`, `per_donor_scores.tsv`, `fit_inventory.tsv`, `MAIN_NUMBERS.tsv`, `COMPLETE.json`,
`INDEPENDENT_REPLAY.json` (separate-process recomputation of endpoints, intervals, contrasts, direction changes
and Kendall distances without shared scoring code). `results/equivalence_gate/`, `results/gate_b2/`,
`results/gate_determinism/`. `README.md` with the plain statement, `RECEIPT.json` with file hashes, local
mirror of the small files.

## 11. Interpretation limits carried into every output

- One query study, one tissue, 27 query donors, 8 coarse labels; five reference studies, each one draw of
  1,800 cells from six donors (B2's robustness analysis A1 showed that the panel draw matters for the expression
  classifier). Intervals resample query donors only: no refitting, no reference-donor or panel-draw
  uncertainty, no annotation uncertainty.
- All labels come from one harmonised HLCA annotation built on an embedding that included the query study; the
  labels of Meyer_2021 and Schiller_2021 are kNN transfers from the core.
- Matched panels concentrate several labels in one or two donors (B2 manifest property).
- Chemistry is confounded with study (query 5'; references 3' v1/v2/v3, Meyer_2021 mixed) and not corrected.
- The HLCA is listed in training inventories of UCE; per-cell training membership of any model is unknown. No
  statement about pre-training exposure is made.
- Source-object asymmetry of section 3. Meyer_2021 raw counts: see B2 protocol section 2.
- The expression arms use a common gene universe; the encoders use their own dictionaries.
- UCE embeddings depend on a seeded sampling of genes; one seed, as in D.

## 12. Execution

Server only, directory `claude_v1/G1_reference_encoders/`; every other directory is read-only. Encoders:
detached serial driver, 8 threads, pinned to 8 cores, batch-level resumable, independent verification of each
job. Analysis: detached resumable driver, at most 8 single-thread workers on 8 further cores (16 cores in
total). Order: gate A -> reference embeddings; in parallel gate B -> gate C (expression) -> expression fits;
after the last embedding is verified: gate C (encoder) -> encoder fits -> inventory -> scoring -> independent
replay. Nothing is scored before all 70 fits exist. Expected encoder run time from D's logs
(13,591 / 27,000 of 1,814 s, 2,446 s, 6,950 s, 56,832 s): about 15 min, 21 min, 58 min and 7.9 h, 9.5 h in
total. Failure records are kept and never overwritten. Results are reported as they are.
