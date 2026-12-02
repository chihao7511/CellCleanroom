# Workstream C1 — zero-shot batch-integration evaluation (scIB metric suite)

Manuscript: Advanced Science ADVS-26-20257 (CellCleanroom). Reviewer comment answered: R2.2.
Status of this file: **frozen before any integration metric was computed.** Its sha256 and UTC freeze time are in
`PROTOCOL.sha256`. Any later change is appended under "Amendments" with a date; the frozen text above that heading is not edited.

## 0. What had been done before this file was frozen (complete list)
1. Two isolated virtual environments were provisioned (`claude_v1/envs/C1`, `claude_v1/envs/C1_scvi`); no existing environment was modified.
2. Read-only inspection of receipts, manifests and code of the existing revision tree (to learn file layout, batch/label fields,
   and the manuscript PCA/Harmony recipe in `integration_analysis_v1/benchmark.py` + `protocol.json`).
3. Row-alignment proof (`scripts/02_alignment_proof.py` -> `results/alignment/ALIGNMENT_PROOF_{hiha,skin}.json`): both PASS.
4. A timing probe on **synthetic Gaussian random data only** (`scripts/00_timing_synthetic.py`, `logs/00_timing_synthetic.log`).
   It showed that the scib-metrics 0.5.8 silhouette distance kernel needs ~220 CPU-min for one silhouette call on a
   64,000 x 1,280 matrix (the UCE embedding size). This motivates engineering decision E2 below. No study data were used.
No metric, clustering, PCA, Harmony or scVI fit on study data existed when this file was frozen.

## 1. Question and claim ceiling
Does the ordering of representations seen for cell annotation carry over to a standard zero-shot batch-integration
evaluation? This is a descriptive benchmark on two cohorts with pre-existing frozen embeddings. No new encoder forward pass.
It does not test perturbation prediction, and two cohorts cannot establish generality.

## 2. Inputs (read-only; alignment proven before use)
| cohort | cells / donors | counts (X = raw integer counts) | sha256 |
|---|---|---|---|
| HIHA | 64,000 / 64 (1,000 per donor) | `external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad` | bb317986...1cda7a5 |
| Skin (atopic dermatitis atlas) | 34,000 / 17 (2,000 per donor; 11 eczema, 6 control) | `skin_encoder_bridge_v1/attempt01/master_counts.h5ad` | 6b9d439b...90d746d |

Skin master choice: `public_alternatives_v1/skin34k_input_02/master_counts.h5ad` (7636...9659) is the independently
count-replayed raw master; the bridge copy above is a metadata-only copy of it (adds `obs.n_counts`, `var.gene_symbols`) and is the
file whose sha256 is bound as `input_sha256` in all four encoder `VERIFIED.json` receipts. The bridge copy is used so that counts,
obs and embeddings share one hash chain; X, obs_names, var_names and label columns were re-verified identical to the parent.

Frozen encoder embeddings (`embedding.npy` of the single verified invocation of each job; rows are unit-L2-norm as stored):
`external_inference_v2/jobs/hiha64k_v1_{geneformer_v1,scgpt_cp,uce_4l,uce_33l}` and
`skin_inference_v1/jobs/skin34k_v1_{geneformer_v1,scgpt_cp,uce_4l,uce_33l}`; dimensions 256 / 512 / 1280 / 1280.
Geneformer: the final-layer file `embedding.npy` (binding `geneformer_primary_layer = -1`) is used; the penultimate-layer
sensitivity file is not used anywhere in C1.
Alignment rule: an embedding is used only if (a) its sha256 equals the job `VERIFIED.json`, (b) the encoder `input_sha256`
equals the sha256 of the counts file used here, and (c) `embedding_cell_ids.txt` == `embedding_cell_ids.json` == `obs_names`
as explicit ordered arrays. Otherwise the cohort stops.

## 3. Representations (per cohort)
Uncorrected ("zero-shot"), 5:
- `expression_pca`: the manuscript recipe of `integration_analysis_v1` re-applied to all cells of the cohort:
  `normalize_total(1e4)` -> `log1p` -> `highly_variable_genes(flavor="seurat", n_top_genes=2000, n_bins=20)` on all cells
  (no batch key, no labels) -> dense HVG matrix -> `sklearn.decomposition.PCA(50, svd_solver="randomized", iterated_power=7,
  whiten=False, random_state=20261102)` (centred, no variance scaling). Exactly 2,000 HVGs are required.
- `geneformer_v1`, `scgpt_cp`, `uce_4l`, `uce_33l`: stored embeddings, no transformation of any kind.

Trained integration baselines on the same counts, 2:
- `expression_pca+harmony`: Harmony on the 50 PCs.
- `expression_scvi`: scVI (scvi-tools) on the raw counts of the same 2,000 HVGs, `batch_key` = the batch key under evaluation,
  default architecture and training (n_latent 10, n_layers 1, n_hidden 128, default likelihood, default `max_epochs` heuristic,
  default batch size, no early stopping), `scvi.settings.seed = 20261102`, CPU; representation = posterior mean latent.
  Feasibility rule: if a scVI fit cannot finish within ~6 h per cohort it is dropped and documented.

Zero-shot + standard correction, 4: `{geneformer_v1, scgpt_cp, uce_4l, uce_33l}+harmony`: Harmony applied directly to the
stored embedding in its native dimensionality (no PCA reduction).

Harmony (all uses): harmonypy 0.0.10 `run_harmony(X, meta, [batch_key])` with the hyper-parameters already used in the
manuscript chip-mixing analysis: theta 2.0, lamb 1.0, sigma 0.1, tau 0, block_size 0.05, max_iter_harmony 20,
max_iter_kmeans 20, epsilon_cluster 1e-5, epsilon_harmony 1e-4, nclust = min(100, max(2, round(N/30))) (= 100 here),
random_state 20261102. Here Harmony is run once globally over all cells of a cohort (not within pools). Convergence within
20 iterations is recorded; non-convergence is reported, not repaired.

Labels are never used to build any representation. PCA, HVG selection, Harmony and scVI are transductive (fitted on all cells).

## 4. Batch and label keys (fixed in advance)
| cohort | primary batch | secondary batch | primary label | secondary labels |
|---|---|---|---|---|
| HIHA | `batch_id` (atlas processing batch, 30 levels) | `donor_id` (64) | `AIFI_L2` (29) | `AIFI_L1` (9), `AIFI_L3` (71) |
| Skin | `donor_id` (17) | `channel` (processing channel, 39) | `Cell_type_granular_v2` (fine, 86) | `Cell_type` (coarse, 16) |

For each batch key, Harmony and scVI are fitted with that key and evaluated against that key; the five uncorrected
representations are evaluated against both keys. All label levels are kept as they are (no rare-label filtering).

**Confounding (interpretation rule).** HIHA: every donor belongs to exactly one processing batch, 13 of 30 batches contain a
single donor, and donors differ in age group (children / young adult / older adult; 7 of 30 batches mix two age groups, the
rest contain one). Skin: channels are nested in donors and donor is completely confounded with disease status (11 eczema,
6 control). Therefore "batch removal" here can remove donor-, age- or disease-related biology. Batch-mixing metrics are
always reported next to bio-conservation metrics, and a higher batch-mixing score is NOT treated as unconditionally better.

## 5. Metrics
scib-metrics 0.5.8 functions called directly with the argument conventions of its `Benchmarker`:
one k = 90 neighbour table per representation (self included), sliced to 15 / 50 / 90.

Batch correction: `ilisi_knn` (90 nn), `kbet_per_label` (50 nn), `silhouette_batch` (ASW batch, euclidean),
`graph_connectivity` (15 nn), `pcr_comparison` (X_pre = the uncorrected `expression_pca` of the same cells; categorical batch),
plus two additional raw quantities: `bras` (scib-metrics 0.5.8 Benchmarker default replacement of ASW batch) and the raw
`principal_component_regression` R2 of batch on each representation.
Bio conservation: `nmi_ari_cluster_labels_leiden` (15 nn, resolution-optimised over the package default 10 resolutions, seed 42),
`nmi_ari_cluster_labels_kmeans` (package defaults), `silhouette_label`, `clisi_knn` (90 nn), `isolated_labels`.
All functions use package defaults unless stated. Every raw metric is reported.

Scope of each metric (decided on compute cost before any result):
- full-cell point estimates: every metric, both batch keys, all label keys; except KMeans NMI/ARI, which is computed for the
  primary label key only (the package KMeans always runs >= 300 iterations with a (cells x clusters x dims) update).
- donor-level resamples: primary batch key x primary label key, all metrics except KMeans NMI/ARI.

Aggregates (a **convention**, not a finding; scib-metrics 0.5.8 default = unscaled metrics, 0.4 x batch + 0.6 x bio):
- primary: Batch = mean(ASW batch, iLISI, kBET, graph connectivity, PCR comparison); Bio = mean(isolated labels,
  Leiden NMI, Leiden ARI, silhouette label, cLISI); Total = 0.4 Batch + 0.6 Bio.
- sensitivity S1: BRAS in place of ASW batch. S2: KMeans NMI/ARI in place of Leiden (full cells, primary label only).
  S3: Batch without PCR comparison (it is 0 by construction for the PCA reference). S4: metrics min-max scaled across the 11
  representations of a (cohort, batch key, label key) before aggregation (original scIB-paper convention).
A metric that is NaN/failed is reported as such; an aggregate is then the mean of the available metrics and is flagged.

Engineering decisions (fixed before any result; neither is a tunable analysis choice):
- E1 neighbours: exact brute-force Euclidean kNN (`sklearn.neighbors.NearestNeighbors(algorithm="brute")`, k = 90, query = all
  cells so that self is included) instead of the Benchmarker default approximate pynndescent; identical for all representations.
- E2 silhouette distance kernel: in `scib_metrics.utils._silhouette` the chunked pairwise-distance kernel `cdist` (an
  element-wise jax vmap) is replaced by a mathematically identical BLAS formulation evaluated in float64
  (euclidean: sqrt(max(|x|^2+|y|^2-2x.y, 0)); cosine: clip(1 - x.y/(|x||y|), 0, 2)), returned as float32 to the unchanged
  scib-metrics reduction code. Applied to every representation. Reason: ~220 CPU-min per silhouette call at 64,000 x 1,280 with the
  original kernel (synthetic timing). Validation (deliverable): on a fixed random subset of 3,000 cells, per-cell silhouettes from
  the original and the replaced kernel are compared for every uncorrected representation of both cohorts (euclidean/nearest and
  cosine/mean_other); the maximum absolute difference is reported. If it exceeds 1e-4 for any representation, E2 is withdrawn
  for the affected metric and that is reported.
KMeans, kBET, LISI, graph connectivity, PCR and Leiden use unmodified scib-metrics code.

## 6. Uncertainty
- Point estimate: all cells of the cohort (64,000 / 34,000). No cell subsampling.
- Donor-level resamples: 20 subsets, each leaving out 25% of donors chosen uniformly at random without replacement
  (HIHA: 16 of 64 left out, 48 kept; skin: 4 of 17 left out, 13 kept); resample r (1..20) uses
  `numpy.random.default_rng(20261125 + r)`. All cells of kept donors are evaluated.
- Representations are NOT refitted per resample: PCA/HVG, Harmony and scVI are fitted once on all cells and subset
  (frozen embeddings are per-cell and unaffected). The resampling range therefore reflects donor-sampling variability of the
  evaluation, not refit variability of the trained baselines. kNN graphs are recomputed on each subset.
- Reported per metric: full-cell value, and across resamples the median and the 2.5-97.5 percentile range
  (numpy linear interpolation). With 20 leave-25%-out subsets this is a descriptive resampling range, not a calibrated
  confidence interval, and it is narrower than a bootstrap interval would be.
- Paired differences: for each resample, metric(representation) - metric(uncorrected `expression_pca`) on the same donors;
  full-cell difference, median and 2.5-97.5 percentile range; plus the number of resamples with a positive difference.
- No p-values. Cells are not treated as independent replicates.
- Runtime contingency (decided on runtime only, before resample results are inspected): if the projected wall time of all
  resample units exceeds 10 h, only resamples 1..10 are run and this is recorded as an amendment.

## 7. Comparison with the published annotation ranking (not recomputed)
Fine-label donor-held-out macro recall, taken as given: HIHA — expression 60.61, Geneformer 54.81, scGPT 48.57, UCE-4L 64.28,
UCE-33L 66.20; skin — expression 62.05, Geneformer 50.56, scGPT 50.99, UCE-4L 58.22, UCE-33L 56.42.
For the five uncorrected representations (primary batch and label key) the ranks by Bio, Batch and Total and by each raw metric
are tabulated next to the annotation rank, with Spearman rho (n = 5, descriptive only; no test). Note that the annotation
"expression" baseline is a supervised classifier on expression and is not the same object as the unsupervised PCA here.

## 8. Reporting rules
All metrics, all representations, both cohorts are reported, including null or unflattering results. No setting is changed
after results are seen; anything that fails or is dropped is listed in `RECEIPT.json` and the README. No figures.

## 9. Compute policy
Server only (shared machine, no GPU). At most 2 jobs at once; each job is pinned with `sched_setaffinity` to a fixed set of
16 CPUs, and its worker processes run single-threaded (BLAS/OpenMP/numba/XLA = 1) with at most 16 workers, or one process
with <= 16 threads (scVI). Outputs only under `claude_v1/C1_integration/`; nothing pre-existing is modified.

## Amendments
(none at freeze)

### A1 — 2026-11-25 (UTC ~23:02), operational only: concurrency reduced; no analysis setting changed
Section 9 is superseded as follows. On the coordinator's instruction (server load average ~120 on a shared machine), the C1
footprint was reduced from 2 x 16 CPUs to **at most 24 CPUs in total**: each cohort job is confined to 12 fixed CPUs
(HIHA 96-107, skin 112-123), and every worker is additionally pinned to its own exclusive CPU (one CPU per metric unit, three
per scVI fit) with BLAS/OpenMP/MKL/numba/XLA thread counts of 1 per unit, so worker thread pools cannot oversubscribe.
Cause of the overload on the C1 side: (i) while the scVI/Harmony build tasks of the first driver invocation were still
running, a second driver invocation per cohort was started on the same 16 pinned CPUs with its own 16 worker slots
(up to 26 runnable processes on 16 CPUs per cohort); (ii) metric workers were pinned to the shared 16-CPU set rather than to
one CPU each, so library thread pools could size themselves to 16.
What was kept / redone: the three metric units that had already finished (skin, full cells) were kept unchanged; units in
flight were terminated and restarted from scratch under the new pinning; the four scVI fits and the one Harmony fit still
running were NOT restarted (they were re-pinned in place with taskset; their thread counts did not change).
No metric, representation, key, seed, resample definition or aggregate changed. Longer wall time only.

### A2 — 2026-11-25, record of an aborted first launch (code defect, fixed before any unit output existed)
The first launch of the metric units (22:47 UTC) was stopped after ~3 min because nmi_ari_cluster_labels_leiden and
kbet_per_label raised a numba typing error in every unit: NeighborsResults.subset_neighbors returns column slices that are
not C-contiguous, which the installed umap-learn fuzzy_simplicial_set signature rejects. Fix: the 15/50/90-neighbour tables are
passed as C-contiguous copies of the same slices (memory layout only, numerically identical). No unit JSON had been written by
the aborted launch; its partial log lines (a few metric values for skin) remain in logs/tasks/ for transparency. The fix was
not informed by any metric value.
