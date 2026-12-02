# Workstream D — Lung (HLCA, Banovich_Kropski_2020) matched encoder comparison

Protocol version 1. Written before any classifier fit, any encoder forward pass on a
lung cell, and before any prediction or score for this cohort existed. Its SHA-256 and
the UTC time of recording are in `PROTOCOL.sha256.json`. Later changes are allowed only
as dated entries in `AMENDMENTS.md`; this file is never edited after hashing.

Manuscript: ADVS-26-20257 (CellCleanroom). Reviewer items: R1.1 (more tissues, larger
and more complex data), R2.4 (common task set for all four checkpoints), link to R2.1
(a cohort documented inside training inventories, set beside two post-snapshot cohorts;
descriptive only, never causal).

What was known when this was written: only the obs/var/uns metadata of the HLCA core
object (study, donor, assay, tissue, development stage, annotation columns) and the
storage layout of its matrices. No lung expression value had been read, no lung cell
had been passed through an encoder and no lung classifier had been fitted.

## 1. Source

- CELLxGENE collection 6f6d381a-7701-4781-935c-db10d30de293, "The integrated Human Lung
  Cell Atlas" (Sikkema et al., Nat Med 2023, doi 10.1038/s41591-023-02327-2).
- Dataset: HLCA core, dataset_id 066943a2-fdac-4b29-b348-40cede398e4e,
  dataset_version_id 688185ad-11c2-4172-a53a-f4f1f4076860, schema 7.1.0,
  sha256 1cbdde1e513a31bdb6a3f70296e2d0612760d2af4032e239c94596ea87b44007
  (file downloaded by workstream B; read-only here; hash is re-checked before use).
- Study inside the core: obs `study == "Banovich_Kropski_2020"` (Habermann et al.,
  Sci Adv 2020, GSE135893, plus further control donors of the same laboratory as
  distributed in the HLCA core). Labels are the HLCA manual consensus annotation.

## 2. Raw-count gate (stop rule)

Before the cohort is materialised, `scripts/01_count_evidence.py` must show, for every
study cell that passes the eligibility rule of section 3, that the `raw/X` matrix is
finite, non-negative and integer-valued, that every cell has a positive total, and it
must record: the storage dtype, whether `X` differs from `raw/X` (i.e. `X` is the
normalised matrix), agreement of the raw row totals / detected-gene counts with the
obs fields `log10_total_counts` / `n_genes_detected` as far as those fields allow, and
the documentary statements of the HLCA paper about which core datasets were delivered
ambient-corrected. If `raw/X` is not integer-valued for these cells, or the
documentation says this study's counts were ambient-corrected or otherwise transformed,
the workstream STOPS. Nothing is rounded or back-transformed.

Counts are used in the source storage dtype (float32); no cast before the expression
baseline's row-total reduction (same convention as the skin cohort).

## 3. Cohort selection (metadata only)

Eligible cell: `study == "Banovich_Kropski_2020"` and adult (`development_stage` of the
form "N-year-old stage" with N >= 18, or a decade stage from the third decade on;
"unknown" is not adult — the rule used by workstream B) and `disease == "normal"` and
`suspension_type == "cell"` and `assay` starting with "10x" and
`tissue == "lung parenchyma"` and a finest-level label (`ann_finest_level`) that is not
missing and not one of "", "nan", "None", "Unknown", "unknown".

Cell identifier: the exact obs index string of the source object. Duplicate or empty
identifiers cause a stop.

Donor: `donor_id` exactly as in the source. A donor qualifies with at least 1,000
eligible cells. Per qualifying donor the first 1,000 cells are taken in ascending order
of SHA256("hlca-lung-cell-42" + ":" + cell_id) (hex digest), ties broken by cell_id.
All qualifying donors are used if there are at most 32; if more than 32 qualify, the 32
with the smallest SHA256("hlca-lung-donor-select-42" + "|" + donor_id) are used. If
fewer than 16 donors qualify at 1,000 cells, the same rule is applied at 800 and then
600 cells per donor, and the level used is reported. The decision uses metadata only.
(Metadata inspection before this protocol showed 38 donors / 121,894 cells in the
study, one of them a 15-year-old donor with 47 cells; 27 adult donors have >= 1,000
eligible cells, so the 1,000-cell level with 27 donors and 27,000 cells is expected.)

Master order (as for skin): donors sorted lexicographically by donor_id; cells
interleaved — rank 0 of every donor, then rank 1, ... rank 999.

## 4. Labels

Two native HLCA levels, evaluated separately, no pooling or removal of rare classes:

- fine = `ann_finest_level` as given.
- coarse = `ann_level_3`. In the HLCA hierarchy some lineages are annotated only down to
  level 2 and carry the string "None" at level 3 (in this study: 713 of 121,894 cells;
  smooth muscle, mesothelium, haematopoietic stem cells). For these cells the coarse
  label is the level-2 label written as "L2:<ann_level_2>" (the HLCA convention of
  carrying the coarser label forward). They stay in the cohort and in every primary
  denominator. A descriptive restriction of the coarse-level endpoints to cells with a
  native level-3 label is reported from the same predictions (no refit).
  This carry-forward is a specification that the task brief did not spell out; it was
  fixed here, from metadata only, before any fit.

Label counts per level (overall and per donor) are reported.

## 5. Folds

- Donor-held-out: donors ranked by SHA256("hlca-lung-donor-fold-42" + "|" + donor_id),
  ties by donor_id; fold = rank mod 4 (as balanced as possible; 27 donors -> 7/7/7/6).
- Random-cell: within each donor the selected cells are ranked by
  SHA256("hlca-lung-random-fold-42" + "|" + cell_id), ties by cell_id; fold = rank mod 4
  (250 cells of every donor in every fold at the 1,000-cell level).

Every representation uses the same cells, labels and folds.

## 6. Representations

Five primary: expression baseline; Geneformer V1-10M final layer; scGPT CP; UCE 4-layer;
UCE 33-layer. One separate secondary: Geneformer penultimate layer, saved from the same
forward pass; it never replaces the primary layer, whatever the scores.

Encoders are frozen and run on CPU with the per-model contracts of the skin cohort
(`skin_inference_v1`, kernels in `external_inference_v1/run_inference.py`, pinned by
SHA-256): Geneformer V1 tokenizer with the 30M gene-median / token / Ensembl
dictionaries, model input size 2,048, n_counts = full retained-gene library total,
attention-mask-weighted mean of the final hidden layer, L2 normalisation, batch 8;
scGPT CP with checkpoint-vocabulary matching on the canonical gene symbol, 51 bins,
max length 512, CLS embedding, batch 32; UCE human setting via uce-model, protein-
supported gene filter, sample size 1,024, pad length 1,536, batch 8; seed 0, 8 torch
threads, deterministic algorithms, one encoder at a time. Gene identifiers: Ensembl IDs
from the var index; gene symbols from the CELLxGENE `feature_name` column.

The frozen environments (`venv-geneformer`, `venv-scgpt-repair-v2`,
`venv-uce-repair-v2`) and model assets are executed/read only. A thin wrapper
(`scripts/run_encoder_d.py`) calls the same kernel functions and the same batch-loop
adapters (byte-identical copies of `skin_inference_v1/adapters.py` and
`batch_store.py`) without the skin-specific authorisation, registry and GO files.

### Equivalence gate (mandatory, before any lung forward pass)

For each encoder the wrapper is run on the first 64 cells of the verified skin master
counts (`skin_encoder_bridge_v1/attempt01/master_counts.h5ad`, same order) and compared
with rows 0–63 of the stored skin production embeddings (L2 and raw files; for
Geneformer also the penultimate-layer files). Recorded per encoder: bitwise equality,
maximum absolute difference, minimum and mean per-cell cosine similarity.
Pass: bitwise equality, or maximum absolute difference <= 1e-6 together with minimum
cosine >= 0.999999 (floating-point noise). An encoder that does not pass is not run on
lung; the failure is diagnosed and reported.

## 7. Probe (identical to skin)

Expression features: counts normalised by the full retained-gene library total to
10,000, natural log1p, the 1,000 genes with the highest training-fold raw-count
variance (pinned `select_panel` / `count_features` of `external_annotation_v2/core.py`:
row totals in the source dtype, selected values and variances in float64). Embedding
features: the stored L2-normalised matrices cast to float64. For every representation:
StandardScaler fitted on the training fold only (copy, with_mean, with_std defaults),
then class-balanced L2 logistic regression: C = 1, lbfgs, tol = 1e-4, max_iter = 1000,
random_state = 0, scikit-learn 1.6.1 / numpy 2.2.6 / scipy 1.15.3 / pandas 2.2.3 (the
`venv-geneformer` interpreter that produced the skin fits), two numerical threads per
fit, at most four fits at a time (<= 8 threads).

Fits: 6 representations x 2 splits x 4 folds x 2 label levels = 96 (80 primary, 16
secondary). No tuning. A fit that does not converge within 1,000 iterations is kept
as fitted, flagged in every table that uses it, and reported; no parameter is changed.

## 8. Scoring (identical to skin)

One out-of-fold prediction per cell; every selected cell is in the primary (all-query)
denominator, including cells whose true label has no training support in that fold.
Endpoints: pooled accuracy (point estimate only, no interval); equal-donor macro recall
= recall averaged over the true labels observed in a donor, then averaged equally over
donors. Secondary: the same two endpoints on the training-supported closed set
(intersection support for paired contrasts). Uncertainty: conditional percentile
intervals (2.5 %, 97.5 %) from 5,000 donor-multinomial resamples,
`numpy.random.default_rng(20261125).multinomial(n_donors, uniform, size=5000)` over the
sorted donor IDs, the same resamples for every representation, split, level and
contrast. Paired contrasts with the same resamples: encoder minus expression (per
split and level) and donor-held-out minus random-cell (per representation and level).
Scoring functions are the pinned `score`, `matched`, `interval` of
`external_annotation_v2` and the `endpoint` logic of `skin_annotation_production_v2/
pipeline.py`; the scoring code is checked by reproducing the stored skin summary from
the stored skin predictions before it is applied to lung.

No interval is reported for pooled accuracy. No ranking claim. All donors are healthy,
so there is no disease stratum.

## 9. Input coverage (secondary, descriptive)

Per cell and per model: fraction of detected genes and of count mass retained by the
Geneformer Ensembl/token dictionaries, the scGPT vocabulary and the UCE protein-
embedding dictionary (the dictionary-mask audit used for skin), plus the tokenizer
receipts written by the kernels. Run only if it cannot disturb the main run.

## 10. Provenance status

Study-level, documented status only: whether the HLCA dataset IDs appear in
`provenance_work/uce_inventory_v1/training_inventory.csv` and
`training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv`, and
whether the Habermann et al. 2020 citation appears in
`A_provenance_validation/results/geneformer_citation_truth.tsv`. Per-cell training
membership is unknown and is reported as unknown. No causal statement about
pre-training exposure is made from this cohort.

## 11. Execution rules

Write only under `claude_v1/D_lung_encoders/` (server) and its small local mirror.
Encoders strictly one at a time, 8 threads; probes <= 8 threads. Detached, batch-level
resumable jobs with logs and `STATUS.json`. Failure records are kept and never
overwritten. Results are reported as they are.
