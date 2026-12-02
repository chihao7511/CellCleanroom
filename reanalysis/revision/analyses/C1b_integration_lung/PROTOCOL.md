# Workstream C1b — the C1 batch-integration protocol applied to the lung cohort

Manuscript: Advanced Science ADVS-26-20257 (CellCleanroom). Reviewer comment answered: R2.2 (integration half), third cohort.
Status of this file: **written and hashed before any lung PCA, HVG selection, Harmony fit, scVI fit, neighbour graph or
integration metric existed.** Its sha256 and the UTC time of recording are in `PROTOCOL.sha256`. This file is not edited
after hashing; any later change is a dated entry in `AMENDMENTS.md`, operational notes go to `DEVIATIONS.json`.

## 0. What had been done, and what was known, when this file was hashed (complete list)
1. Directory `claude_v1/C1b_integration_lung/` created; the C1 scripts copied into `scripts/`. Byte-identical to C1:
   `03_build_pca.py`, `04_harmony.py`, `06_validate_E2.py`, `07_metrics_unit.py`, `c1_fast_silhouette.py` (representations, E2
   kernel, every metric call). Adapted copies (paths, keys, file names, protocol-file layout, annotation numbers; no analysis
   setting): `c1_common.py`, `02_alignment_proof.py`, `05_scvi.py` (output path only), `08_assemble.py`, `09_receipt.py`,
   `10_run_cohort.py` (PCA task weight 16 -> 1, see section 11), `11_print_summary.py`, `12_finalize.sh`, `poll.sh`.
   New: `02b_batch_key_nesting.py` (metadata tabulation), `13_pattern_check.py` (section 9, differences of assembled
   aggregates), `run_all.sh` (single detached launcher), `00_selftest_bookkeeping_synthetic.*`.
   Nothing inside `C1_integration/` or `D_lung_encoders/` was written.
2. Read-only inspection of the C1 protocol, deviations, code and result tables, and of the workstream-D documents and
   receipts. **The C1 results for blood and skin and the lung annotation results of workstream D were therefore known
   when this file was written.** No lung integration result of any kind existed.
3. Row-alignment proof for lung (`scripts/02_alignment_proof.py` -> `results/alignment/ALIGNMENT_PROOF_lung.json`): PASS.
4. Metadata-only tabulation of donor / sample nesting, donor covariates and label sizes
   (`scripts/02b_batch_key_nesting.py` -> `results/alignment/BATCH_KEY_NESTING_lung.json`, `donor_table_lung.tsv`).
5. `pip freeze` of the two environments (`results/env_C1_pip_freeze.txt`, `results/env_C1_scvi_pip_freeze.txt`): both
   byte-identical to the freeze files recorded by C1 (0795...ee70, 88d2...0ea6). Nothing was installed.
6. A dry run of the bookkeeping chain (assemble -> summary -> pattern check -> receipt) on **synthetic uniform random
   numbers** in a sandbox that was deleted afterwards (`logs/00_selftest_bookkeeping_synthetic.log`). The reference part
   of that dry run re-read the finished C1 tables of blood and skin. No lung value was involved.

## 1. Relation to C1
The C1 protocol (`claude_v1/C1_integration/PROTOCOL.md`, current sha256 32c3f1ee...1909d; frozen text
`PROTOCOL_v0_frozen.md`, sha256 0829f8b7...faa979) is applied **unchanged** to the lung cohort: its sections 1 (question and
claim ceiling), 3 (representations), 5 (metrics, scope, aggregates, engineering decisions E1 and E2), 6 (uncertainty),
7 (comparison with annotation ranks; method) and 8 (reporting rules) hold as written, with "cohort" = lung. The code fix of
C1 amendment A2 (C-contiguous neighbour slices) is part of the copied code. C1 section 9 and amendment A1 (compute policy)
are replaced by the stricter section 11 below. Everything that is specific to lung is listed in sections 2 to 11; where a
section restates a C1 rule it does so for readability and does not change it.
Claim ceiling: a descriptive benchmark on a third cohort with pre-existing frozen embeddings; no encoder forward pass; three
cohorts do not establish generality; nothing here tests perturbation prediction.

## 2. Inputs (read-only; alignment proven before use)
Cohort (workstream D, protocol sha256 3a275221...549f58): Human Lung Cell Atlas core, study Banovich_Kropski_2020,
27 healthy adult donors x 1,000 cells = 27,000 cells, lung parenchyma, 27,402 genes, raw integer counts in `X` (float32).

| file | sha256 |
|---|---|
| `D_lung_encoders/data/lung/lung_counts.h5ad` | b5041b6a3e69c6343c0df5639d14095f24849f595519dc3c539906dab9ce8e9d |
| `D_lung_encoders/data/lung/assignments.csv` | 0f4cc7805f103e4c3bef7b3d7dcefb61c54bcd53b84924fee3cc4b57661cf04f |
| `D_lung_encoders/data/lung/cell_ids.txt` | 5cb9a31158bc7a7fdc7df5132ee38bbec6367b30885cea2a5042cfd0f340d8ac |
| `D_lung_encoders/data/lung/lung_receipt.json` | 040504f1dc7a667ab232d93d2b3695e16e1c3c77fae2176f08105ca8a30b00fa |
| `D_lung_encoders/data/lung/MATERIALIZED.json` | 0f39d847c42ef238fce305b4c51c1884c87b281ec43a1512cc8d4e9598b899b6 |
| `runs/lung_geneformer_v1/invocations/a20261125T234904288943/embedding.npy` (27,000 x 256, final layer) | fe2d99432030bb676771820c74dd2e42da8de6bda2192fd556e27561d8791700 |
| `runs/lung_scgpt_cp/invocations/a20261126T001929835162/embedding.npy` (27,000 x 512) | b1e641cbd22abfb9b6f4c6f2eff9878a4761e7da5f99859df677d5e91897716e |
| `runs/lung_uce_4l/invocations/a20261126T010022592965/embedding.npy` (27,000 x 1,280) | 062b83b3616e3cab706efcd8612111b8ea8215a3741baafd2c986668756538b5 |
| `runs/lung_uce_33l/invocations/a20261126T025646187447/embedding.npy` (27,000 x 1,280) | 1d1918593a17ae8e236a591d8312fff8f6b770cc1f94f33278df122c9049c451 |
| `D_lung_encoders/results/tables/MAIN_NUMBERS_donor_heldout_all_query.tsv` (annotation numbers, section 8) | 7ff9333182909c13bb19e4cd4bbaba9ca942d3370a59c466d9e5df2758e2b99b |
| `C1b_integration_lung/results/frozen_obs_lung.tsv` (metadata table used by every step) | 556a5ffc7a1be9ecac541ed547ce279fc19bdf1ec39f1ae2597140ba401d2315 |
| `C1b_integration_lung/results/alignment/ALIGNMENT_PROOF_lung.json` | b86a1a73c0f9e796241b62cd62f683beca85e88b265979830105f2103f861a5e |
| `C1b_integration_lung/results/alignment/BATCH_KEY_NESTING_lung.json` | a1d52d2ef87168ed6687f33fd7be6bd26f4dd6e903b6a2aca02d0fc3cb561c3e |

Embeddings are the `embedding.npy` of the single verified invocation of each lung job (rows unit-L2-norm as stored).
Geneformer: the final-layer file (binding `geneformer_primary_layer = -1`), as in C1; the penultimate-layer file is used
nowhere in C1b.

Alignment proof (all asserted on explicit ordered cell-ID arrays; any failure stops the workstream):
- counts sha256 = `lung_receipt.json` `input_sha256` = `MATERIALIZED.json`; ordered cell-ID digest recomputed from the h5ad
  equals the receipt (6ef5788d...510fe2);
- `assignments.csv`: `cell_id` column == h5ad `obs_names` (27,000 unique, same order), `master_row` == 0..26,999, its sha256
  equals the receipt and the materialisation record, and the ten metadata columns kept here equal the h5ad `obs` columns;
  `cell_ids.txt` == `obs_names`;
- each embedding: sha256 == job `VERIFIED.json` == invocation `COMPLETE.json`; encoder `input_sha256` == counts sha256;
  `embedding_cell_ids.txt` == `embedding_cell_ids.json` == `obs_names`; shape (27,000, d); all finite; no duplicate rows;
  status `PASS_INDEPENDENT_OUTPUT_AND_BATCH_INTEGRITY`; Geneformer primary file is not a secondary-layer file.
Hence embedding rows = counts rows = assignments rows. Every later load re-checks the embedding and metadata hashes.

## 3. Representations (C1 section 3, unchanged)
Uncorrected, 5: `expression_pca` (manuscript recipe on all 27,000 cells: normalize_total 1e4 -> log1p -> 2,000 HVGs,
flavor "seurat", n_bins 20, no batch key, no labels -> PCA 50, randomized, iterated_power 7, random_state 20261102, centred,
unscaled; exactly 2,000 HVGs required) and the four stored embeddings `geneformer_v1`, `scgpt_cp`, `uce_4l`, `uce_33l`
without any transformation.
Trained baselines on the same counts, 2 per batch key: `expression_pca+harmony`; `expression_scvi` (scvi-tools 1.4.2, raw
counts of the same 2,000 HVGs, batch_key = the key under evaluation, package defaults, seed 20261102, CPU, posterior mean
latent; feasibility rule 6 h).
Encoder + Harmony, 4 per batch key: Harmony on each stored embedding in its native dimensionality.
Harmony: harmonypy 0.0.10, theta 2.0, lamb 1.0, sigma 0.1, tau 0, block_size 0.05, max_iter_harmony 20, max_iter_kmeans 20,
epsilon_cluster 1e-5, epsilon_harmony 1e-4, nclust = min(100, max(2, round(N/30))) = 100, random_state 20261102, run once
globally; non-convergence is reported, not repaired.
That is 11 representations per batch key (5 + 1 + 1 + 4) and 17 distinct objects for the two keys. Labels are never used to
build a representation. PCA, HVG selection, Harmony and scVI are transductive.

## 4. Batch and label keys (fixed here, from metadata only)
| | key | levels |
|---|---|---|
| primary batch | `donor_id` | 27 (1,000 cells each) |
| secondary batch | `sample` | 29 (305 to 1,000 cells) |
| primary label | `fine_label` (HLCA `ann_finest_level`) | 57 |
| secondary label | `coarse_label` (HLCA `ann_level_3`, level 2 carried forward where level 3 is absent) | 27 |

For each batch key, Harmony and scVI are fitted with that key and evaluated against that key; the five uncorrected
representations are evaluated against both keys. All label levels are kept as they are (no rare-label filtering).

Why `donor_id` is primary: the donor is the resampling unit (section 7), the hold-out unit of the annotation results this
is compared with, and the primary batch key of the skin cohort in C1.

Nesting. Every sample belongs to exactly one donor. 26 of 27 donors contribute a single sample; one donor (…THD0005)
contributes three (377 / 318 / 305 cells). The two keys are therefore identical for 26,000 of 27,000 cells. **The secondary
batch key is a near-replicate of the primary one, not an independent analysis**, and is reported as such.
The cohort contains no processing batch above the donor (one study, one laboratory): "batch" in this cohort means donor.

Confounding (interpretation rule, as in C1). Donor is completely confounded with every donor-level covariate: sex (22
male, 5 female), smoking status (10 active, 10 never, 5 former, 2 not recorded), age (25 to 69 years, median 53, 20
distinct values) and assay chemistry (25 donors 10x 5' v1, 2 donors 10x 5' v2; both v2 donors are male active smokers).
All donors are healthy and all cells are lung parenchyma, so there is no disease or tissue stratum. Removing "donor"
variation can therefore remove sex-, smoking- or age-related biology as well as technical variation, and the two cannot
be separated in this cohort. Batch-mixing metrics are always reported next to bio-conservation metrics, and a higher
batch-mixing score is NOT treated as unconditionally better. Assay chemistry is not evaluated as a batch key (2 levels,
2 donors in the smaller one, nested above donor).

Label sizes (known in advance, no rule changed because of them). `fine_label`: 2 levels with a single cell, 10 levels
below 10 cells, 28 below 50 cells, 3 levels present in only one donor, 7 present in all donors. `coarse_label`: smallest
level 2 cells, 5 levels below 10 cells, none restricted to one donor. Consequence to expect: `isolated_labels` (scIB
definition: the labels present in the fewest batches) will rest on the three single-donor fine labels, two of which are
single cells, for which a silhouette is not informative (in C1, the blood label level with one single-cell label gave an
isolated-label score of 0.5 for every representation). The metric stays in the Bio aggregate as defined in C1; the raw
value is reported so that this can be seen, and sensitivity aggregate S4 and the raw metrics allow the reader to discount it.

## 5. Metrics (C1 section 5, unchanged)
scib-metrics 0.5.8 functions called directly with the `Benchmarker` argument conventions; one k = 90 neighbour table per
representation (self included), sliced to 15 / 50 / 90.
Batch correction: `ilisi_knn` (90), `kbet_per_label` (50), `silhouette_batch`, `graph_connectivity` (15), `pcr_comparison`
(X_pre = uncorrected `expression_pca` of the same cells; categorical batch); additional raw quantities `bras` and the raw
`principal_component_regression` R2 of batch.
Bio conservation: `nmi_ari_cluster_labels_leiden` (15 nn, 10 package-default resolutions, seed 42),
`nmi_ari_cluster_labels_kmeans`, `silhouette_label`, `clisi_knn` (90), `isolated_labels`. Package defaults otherwise.
Scope: full-cell point estimates for every metric, both batch keys, both label keys, except KMeans NMI/ARI (primary label
key only). Donor-level resamples: primary batch key x primary label key, all metrics except KMeans NMI/ARI.
E1: exact brute-force Euclidean kNN (scikit-learn), k = 90, identical for all representations.
E2: the scib-metrics silhouette distance kernel replaced by the float64 BLAS formulation of C1, for every representation.
Validation for lung (deliverable): on a fixed random subset of 3,000 cells (`numpy.random.default_rng(0)`), per-cell
silhouettes from the original and the replaced kernel are compared for the five uncorrected lung representations
(euclidean/nearest with the primary labels; cosine/mean_other with the primary batch). If the maximum absolute per-cell
difference exceeds 1e-4 for any representation, E2 is withdrawn for the affected metric and that is reported.
A metric that is NaN or fails is reported as such; an aggregate is then the mean of the available metrics and is flagged.

## 6. Aggregates (C1 definitions; a convention, not a finding)
Primary: Batch = mean(ASW batch, iLISI, kBET, graph connectivity, PCR comparison); Bio = mean(isolated labels, Leiden NMI,
Leiden ARI, silhouette label, cLISI); Total = 0.4 Batch + 0.6 Bio; metrics unscaled.
Sensitivity: S1 BRAS in place of ASW batch; S2 KMeans NMI/ARI in place of Leiden (full cells, primary label only); S3 Batch
without PCR comparison (0 by construction for the PCA reference); S4 metrics min-max scaled across the 11 representations
of a (batch key, label key) before aggregation.

## 7. Uncertainty (C1 section 6, unchanged)
Point estimate: all 27,000 cells, no cell subsampling. Donor-level resamples: 20 subsets, each leaving out 25% of donors
uniformly at random without replacement (`int(round(0.25 * 27))` = 7 left out, 20 kept, 20,000 cells); resample r (1..20)
uses `numpy.random.default_rng(20261125 + r)` over the sorted donor IDs (same seeds as C1). Representations are NOT
refitted per resample; kNN graphs are recomputed on each subset. Reported per metric: full-cell value, resample median and
2.5-97.5 percentile range (numpy linear interpolation), minimum and maximum. This is a descriptive resampling range, not a
calibrated confidence interval; it does not include refit variability of PCA, Harmony or scVI.
Paired differences: metric(representation) - metric(uncorrected `expression_pca`) on the same donors; full-cell
difference, resample median, 2.5-97.5 percentile range, number of resamples with a positive and with a negative difference.
No p-values. Cells are not treated as independent replicates.
Runtime contingency (C1 rule): if the projected wall time of all resample units exceeds 10 h, only resamples 1..10 are run
and this is recorded in `AMENDMENTS.md`. Projection made before launch from the C1 skin unit runtimes (34,000 cells:
98,295 CPU-s full units + 79,362 CPU-s resample units), scaled to 27,000 cells and 8 CPUs: about 5 h in total. All 20
resamples are therefore scheduled.

## 8. Comparison with the lung annotation ranking (not recomputed)
Fine-label donor-held-out equal-donor macro recall over all 27,000 queries, taken as given from workstream D
(`MAIN_NUMBERS_donor_heldout_all_query.tsv`, rows `endpoint` / `fine_label` / `primary`), x 100:
expression 76.69, Geneformer 68.79, scGPT 71.10, UCE-4L 77.91, UCE-33L 77.02
(annotation ranks: UCE-4L 1, UCE-33L 2, expression 3, scGPT 4, Geneformer 5). The assembly script asserts that these
numbers equal the table (file hash and values). For the five uncorrected representations the ranks by Batch, Bio, Total,
every sensitivity aggregate and every raw metric are tabulated next to the annotation rank for both batch and both label
keys, with Spearman rho (n = 5, descriptive only, no test). The annotation "expression" baseline is a supervised classifier
on expression features and is not the same object as the unsupervised PCA scored here.

## 9. Reading across the three cohorts (rule fixed here, before any lung result)
C1 summarised blood and skin in three statements. Whether each holds in lung is decided by the rule below, applied to the
primary Total aggregate under the primary keys (lung: `donor_id` x `fine_label`); Batch and Bio are tabulated next to it
without a verdict. The same rule is applied to the finished C1 tables of blood and skin for reference
(`scripts/13_pattern_check.py` -> `results/tables/C1b_pattern_check_three_cohorts.tsv`).
- A. "Uncorrected Geneformer and scGPT below PCA": x = `geneformer_v1`, `scgpt_cp`; y = `expression_pca`; expectation x < y.
- B. "UCE about equal to PCA and scVI": x = `uce_4l`, `uce_33l`; y = `expression_pca`, `expression_scvi`; expectation
  |x - y| small.
- C. "Harmony on PCA above every uncorrected encoder embedding": x = `expression_pca+harmony`; y = each of the four
  uncorrected encoders; expectation x > y.
Rule. A directional comparison HOLDS if the full-cell difference has the expected sign and at least 18 of the 20 resample
differences have the same sign; it is REVERSED if the full-cell difference and at least 18 of 20 resample differences have
the opposite sign; otherwise NOT CLEAR. An "about equal" comparison HOLDS if the absolute full-cell difference in Total is
at most 0.05, otherwise it is NOT EQUAL (direction given). A statement holds in a cohort only if every one of its
comparisons holds. Disclosure: the thresholds (18 of 20; 0.05) were chosen knowing the C1 tables, so that the rule returns
HOLDS for all three statements in blood and skin (largest "about equal" gap there: 0.044, skin UCE-33L vs scVI, with the
same sign in all 20 resamples); they were chosen without any lung integration value. The tolerance of 0.05 is generous and
is a convention; exact differences and resample sign counts are always reported next to the verdict. No test, no p-value.

## 10. Reporting rules (C1 section 8, unchanged)
Every metric and every representation is reported, for both batch keys and both label keys, including null or
unflattering results. No setting is changed after results are seen; anything that fails or is dropped is listed in
`RECEIPT.json`, `DEVIATIONS.json` and the README. No figures. Outputs: the same tables as C1 with the prefix `C1b_`
(metrics long table with full-cell value and resample range, paired differences from the uncorrected expression PCA, rank
comparison with annotation, per-resample values, representation fit records, E2 validation, unit runtimes, metric
failures, summary print), plus `C1b_pattern_check_three_cohorts.tsv`, `README.md` and `RECEIPT.json`.

## 11. Compute policy (replaces C1 section 9 and amendment A1; concurrency only, no analysis setting)
Server only, shared machine, no GPU. At most 8 CPUs in total: one driver confined to a fixed range of 8 CPUs
(`sched_setaffinity`), every worker pinned to its own exclusive CPU, BLAS / OpenMP / MKL / numba / XLA thread counts of 1
per worker; a scVI fit gets 3 CPUs and 3 torch threads; at most 3 KMeans-heavy units at a time (driver default). The PCA
task, which C1 ran with 16 threads, runs here on one CPU with one thread (weight 16 -> 1 in `10_run_cohort.py`); thread
count can change a randomized-SVD result only at floating-point rounding level. One driver invocation at a time, enforced
by a file lock (`scripts/run_all.sh`; the C1 overload came from a second driver on the same CPUs). The launcher runs
detached on the server (setsid/nohup), is resumable (finished outputs are skipped), and runs the bookkeeping finalisation
itself when the driver ends, so nothing depends on a connection from the coordinating machine. The CPU range is chosen
at launch from idle CPUs and recorded in the driver log. Outputs only under `claude_v1/C1b_integration_lung/`; nothing
pre-existing is modified; nothing leaves the server except the small result files mirrored to the coordinating machine.
