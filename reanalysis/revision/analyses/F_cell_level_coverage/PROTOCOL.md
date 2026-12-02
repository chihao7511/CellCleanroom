# Workstream F — From "study is listed" to "how much of the study was in the corpus": cell- and donor-level coverage of documented training inventories

Manuscript ADVS-26-20257, reviewer comment R2.1. Protocol version F-v1.
This file is frozen BEFORE any coverage fraction is computed in this workstream. Its SHA-256 and UTC time are
recorded separately in `PROTOCOL_FREEZE.json`. It is not edited afterwards; changes and implementation notes go
into the dated file `AMENDMENTS.md`.

## 0. What was known before freezing (disclosure)

- Workstream A (frozen 2026-11-25) validated the record matcher at STUDY level against three documented
  inventories (UCE 33-layer, scCello, Geneformer V1-10M). It did no per-cell or per-donor analysis.
- scCello public corpus (`katarinayuan/scCello_pretrain_unsplitted`, revision e04dea67…): 22,316,072 rows,
  267 dataset identifiers, 4,103 dataset-local donor categories (READBACK.json). Paper Table 8: pre-training
  22,293,755 + in-distribution hold-out 22,317 = 22,316,072 cells; 4,103 donors; 267 "batches"; 5,153 donors
  over all pre-training and downstream sets; six out-of-distribution (OOD) sets of 486,810 / 435,791 / 335,675 /
  341,681 / 2,528,134 / 2,521,868 cells. Paper Appendix B: Census version 2023-07-25, 291 human datasets,
  non-primary cells removed, only 10x-based protocols kept, cancer cells excluded, then OOD cell types / tissues /
  donors held out. Released code (`data_proc.py`, commit 767585b6…): cells kept if organism is Homo sapiens AND
  assay is one of seven 10x labels AND `is_primary_data`; `cell_dataset_id` = H5AD file name;
  `cell_donor_local_ids` = position of the cell's `donor_id` in a Python `set` of the kept cells' donor IDs.
- UCE paper (Methods): 33.9 million cells / 285 datasets from CELLxGENE Census v.2023-07-10, "duplicate cells
  were removed by selecting primary cells only", cells with fewer than 200 expressed genes removed; 2.3 million
  cells / 28 datasets from other sources. Supplementary Table 16 lists `num_cells` per dataset.
- From workstream D's provenance note: HLCA full object 9f222629… — UCE lists 1,176,083 cells, the scCello corpus
  holds 837,055 rows in 164 donor categories, the current object holds 2,282,447 cells. (The two ratios implied
  by these three numbers are the only coverage ratios known before freezing.)
- While probing the API schema (2026-11-29, about 08:07 UTC) the version history of 9f222629… was printed:
  14 versions, `cell_count` 2,282,447 in all; `primary_cell_count` null (version of 2023-05-09), 1,186,240
  (2023-08-22), 1,959,503 (2023-11-01 to 2024-10-10), 1,926,653 (2024-11-11 onward); 484 donors.
- Census 2023-07-25 summary table: total 61,656,118 cells, 37,447,773 unique; human `obs` 56,400,873 rows;
  `datasets` table 593 rows (row count only).
- Retrieval of the raw deposit-side metadata (scripts 01 and 02) was started before the freeze so that the
  input hashes below could be recorded. These scripts only download, aggregate by metadata fields and hash;
  their outputs were not opened, joined to any corpus or summarised before the freeze (only progress lines of
  the logs were read).

## 1. Question

For every dataset identifier in the scCello pre-training corpus and in the UCE training inventory: what
fraction of the cells (and, for scCello, donors) of that dataset as deposited in CELLxGENE is in the documented
corpus? What does this imply at the level of the study families used in workstream A, how many datasets of a
"listed" study are absent, and what are the numbers for the cohorts used in the manuscript? Which causes of
partial coverage are documented, which are inferred, and what cannot be determined?

This is a descriptive census of all listed identifiers. No hypothesis test; no model is run; no expression
matrix is read.

## 2. Inputs

### 2.1 Fixed inputs (read-only; SHA-256)

| Input | SHA-256 |
|---|---|
| `training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv` | 0f8b9cde309b064b7bb9763115aa37cd3d9867acff335ff1e1508468f887a1f1 |
| `…/runtime_DATASET_LOCAL_DONOR_PRESENCE.tsv` | 277abc12d679a7c38867fc43d3f77570314513e6c56119a955901517044deca8 |
| `…/READBACK.json` | c9738c4f404fe8ebe1888e62b8b4f3d2e861d2c4120f4292d77aaf8ac13bae2f |
| `…/runtime_FINAL_SEAL.json` | 92ac923737ce06680a35e302ec545e6ad5042ac8a7af61c0b57cd10c5fbafb89 |
| `provenance_work/uce_inventory_v1/training_inventory.csv` | da1078e581a843a3520d73ab5f16d5b5a99cb3782a58444ec0620b0f49107c04 |
| `claude_v1/A_provenance_validation/PROTOCOL.md` | 0bfa4fae2f5426ad713749b85298e6b7e3cbae154467b7ee9f563890fd2e1067 |
| `claude_v1/A_provenance_validation/data/inputs/cellxgene_collections.json` (CELLxGENE snapshot of 2026-11-02) | e9cdb7151f31c72201ee90dd032db75890d18ec64cef20657214a84b07210fc8 |
| `claude_v1/A_provenance_validation/results/truth_table.tsv` | b82cb0134254c0806279df166f3ca96e13cb1db7c5cfb496266bd68a0ac3c6b0 |
| `claude_v1/A_provenance_validation/results/cohort_status.tsv` | 1b54cb11ceb7565a118856356df0678d1ee016dd7ad79f3f7d6894ef346c55ef |
| `claude_v1/D_lung_encoders/results/provenance/PROVENANCE_STATUS.json` | f0ecfc4295558bcf09d006e9a55e1af87f2387f4361403a4b3ebadfb9ca41125 |
| `claude_v1/D_lung_encoders/results/provenance/MEMBERSHIP_IN_FULL_OBJECT.json` | 8a6ec019827599251e4150026c720f83f2d481b4fcf0077f357d3ef69203b9f7 |
| `claude_v1/D_lung_encoders/data/lung/assignments.csv` (27,000 selected lung cells, 27 donors) | 0f4cc7805f103e4c3bef7b3d7dcefb61c54bcd53b84924fee3cc4b57661cf04f |
| `claude_v1/B_reference_screen/data/obs/lung_hlca_full.obs.parquet` (cell metadata of the current HLCA full object, version 5f863718…) | c8c85e42e9cf91608bc9775d64cb812604b22316769d2cfa0a3b24e79e46e20b |
| `provenance_validation_v2/geneformer_inventory.csv` (descriptive note only, Section 11) | ecccdd0e4847f16f2fc87f29891d1c5fa958e38c6843ec65cf5fe7b9c4a301fe |
| Documentation, local archive: scCello paper text `training_membership_public_audit_v1/paper_extracted.txt` | c817fbe9428893ef6f8d16995da50bcf7cc7817a67f88696e7ea99f151a557bf |
| Documentation: scCello `data_proc.py` at commit 767585b6… | 984023c4517c8a5787a199b6e5714deadb97dad72bc17b6a05fb0045e6604228 |
| Documentation: UCE article XML `provenance_work/public_sources_v1/uce_article.xml` | 80e821707b726ee80c2842d1bdfd9b224e58f10826e1b215c09b59dc47990147 |

### 2.2 Deposit-side counts retrieved for this workstream (public, metadata only)

Workstream A's snapshot contains dataset identifiers and ontology labels but NO per-dataset cell or donor
counts (verified: dataset keys are assay, dataset_id, dataset_version_id, disease, organism, suspension_type,
tissue, perturbation fields). The counts were therefore retrieved on the server on 2026-11-29 (UTC) with a
generic client name and no personal information. Every request (URL, UTC time, status, bytes, SHA-256 of the
response body) is in `data/NETWORK_LEDGER.tsv`; SHA-256 of the files are in `data/INPUT_MANIFEST.json`, whose own
SHA-256 is recorded in `PROTOCOL_FREEZE.json`. Key hashes:

| Source | What | SHA-256 |
|---|---|---|
| S1 `https://api.cellxgene.cziscience.com/curation/v1/datasets` | all current public datasets | b2aea6df75c0645ebec53a95bf879e3e4f9bfe9a84ec1f3b190c018a72471d0d |
| S1b `https://api.cellxgene.cziscience.com/curation/v1/collections` | all current public collections | db58d8d9e5e89094d978bf368b17db551b924efe0957246a5974f211d9ffd5e6 |
| S2 `https://api.cellxgene.cziscience.com/curation/v1/datasets/{id}/versions` | version history (cell_count, primary_cell_count, donor_id, published_at per version) of 783 dataset IDs: all scCello and UCE CELLxGENE IDs, every dataset of a family that is POSITIVE for either model in workstream A, the datasets of the cohort collections | manifest of per-file hashes: f972d1915bcaf56e4ce5865709d3e74dfb769cd3088a6db687fd6002246eb7cf |
| S3 `s3://cellxgene-census-public-us-west-2/cell-census/2023-07-25/soma/` (anonymous) | Census LTS 2023-07-25: `census_info/summary`, `census_info/datasets`, and the `obs` data frames of homo_sapiens and mus_musculus read for seven metadata columns only (dataset_id, donor_id, is_primary_data, assay, disease, suspension_type, tissue_general) and aggregated on the server to group counts | summary 0abf309dc8c07934d873b86427a01c77b57134d39359b5655236eb1ee1e317da; datasets 8150ea21aa0aaea1affbda33518c2595af1fde0a35bc90661a21f54d2cc0fdf0; human groups 4964dad6a3ca3797a2194362ad52c27bc8b0606c7c18a2203de0ce2d07633b01; mouse groups 6eecbca83143c25eb8c08394ddae9751777ca12629a2aa006d185986926c96ec |
| S4 `https://census.cellxgene.cziscience.com/cellxgene-census/v1/release.json` | Census release directory (which releases are hosted) | 409739c0a0d385b16b3b9dd1b6abdc68a59232dc23d6b1d0b4ec57401fa3f191 |

S3 is read through TileDB-SOMA, so there is no single HTTP response to hash; the canonical sorted TSV exports
written by script 02 are hashed instead, and the release's own summary values (build date, cell totals, obs row
count) are recorded in `data/census_2023-07-25/CENSUS_READ_RECEIPT.json`. Script 02 asserts that the group counts
sum to the obs row count. The `X` (expression) arrays are never opened.

Software for S3 only: an isolated environment `env/` inside this directory (tiledbsoma 2.3.0, pyarrow 26.0.1,
pandas 2.3.3; `pip freeze` in `logs/00_env_setup.log`). All other steps use the Python standard library plus
pandas/pyarrow from that environment.

## 3. Identifiers and joins

- Corpus side. scCello: `cell_dataset_id` (the H5AD file name used by the authors; a CELLxGENE dataset ID) with
  `rows`; donors = rows of the local-donor table for that dataset with a non-null local index. UCE: column
  "Dataset (CxG ID)" with `num_cells`; rows flagged "From CZI Cell X Gene Census = yes" are CELLxGENE rows (285),
  the other 28 have no CELLxGENE identifier and are counted but cannot receive a deposit denominator.
- Deposit side. Join by exact, case-sensitive string equality of the dataset ID to (i) Census 2023-07-25
  `obs.dataset_id` / `census_info/datasets.dataset_id`, (ii) the Discover version history, (iii) the current
  Discover dataset list. No fuzzy or title-based joining. Dataset VERSION identifiers are never substituted for
  dataset identifiers.
- Identifiers that do not join to a source are listed in `results/nonjoining_and_over100.tsv` with what was
  tried; they are not dropped silently. A dataset that joins to none of the three sources has no fraction and is
  counted as NON_JOINING in every denominator statement.
- Study family = workstream A's family (`truth_table.tsv`: CELLxGENE collections of the 2026-11-02 snapshot merged
  by lower-cased DOI). A family is analysed for model M if A labelled it POSITIVE for M (109 UCE, 105 scCello).
  Corpus identifiers that belong to no in-scope family (for example non-human-only collections in the UCE
  inventory) are analysed at dataset level and reported as outside the study-level denominator.

## 4. Deposit-side quantities

For dataset d, from Census 2023-07-25 (`obs` rows carrying that dataset ID; human and mouse kept separately):
- `N_all`  all rows; `N_prim` rows with `is_primary_data` true.
- scCello documented-filter tiers (human rows only):
  `N_E2` = primary AND assay in {10x 5' v1, 10x 5' v2, 10x 3' v1, 10x 3' v2, 10x 3' v3, 10x 3' transcription
  profiling, 10x 5' transcription profiling} (the released code's filter);
  `N_E3` = `N_E2` minus rows whose Census `disease` label matches, case-insensitively,
  `cancer|carcinoma|tumou?r|neoplas|leuk(a)?emia|lymphoma|melanoma|glioma|glioblastoma|sarcoma|myeloma|blastoma|malignan|metasta`.
  The paper says cancer cells were excluded but the criterion is not in the archived public material; `N_E3` is
  therefore an ASSUMPTION-BASED reconstruction and is never used as a headline denominator.
- UCE documented-filter tier: `N_prim` (human + mouse). The ">= 200 expressed genes" cell filter cannot be
  reconstructed from metadata (Census schema 1.0.0 has no per-cell gene-count column).
- Donors: `G_all`, `G_prim`, `G_E2`, `G_E3` = number of distinct `donor_id` strings among the corresponding
  rows of that dataset (labels such as "unknown" or pooled donors count as one value each; flagged).
From Discover: `N_cur`, `P_cur`, `G_cur` = `cell_count`, `primary_cell_count`, number of `donor_id` values of the
current version (2026-11-29); `N_ver(T)`, `G_ver(T)` = the same for the version in effect at cutoff date T, i.e.
the version with the latest `published_at` (UTC date) not later than T. T = 2023-07-25 for scCello and
2023-07-10 for UCE (the Census versions stated by the authors).

## 5. Coverage definitions

Dataset level, model M with corpus count n_M(d):
- HEADLINE `f_release` = n_M(d) / `N_all`(d) of Census 2023-07-25 (human rows for scCello; human + mouse for
  UCE). For scCello this is the release the authors state they used. For UCE the stated release (2023-07-10,
  a weekly build) is expected not to be hosted any more (checked and recorded by script 02 and source S4), so the
  nearest hosted release (15 days later) is used and flagged per Section 6.
  If the ID is not in Census 2023-07-25: denominator falls back to `N_ver(T)`, then to `N_cur`; the source of the
  denominator is recorded per row (`denominator_source`), and every distribution is also given restricted to
  rows whose denominator is the Census release.
- Explanatory fractions (all reported): n/`N_prim`; n/`N_E2` and n/`N_E3` (scCello); n/`N_ver(T)`; n/`N_cur`
  ("the deposit a user downloads today"); n/`P_cur`.
- Donors (scCello only; UCE and Geneformer publish no donor information): HEADLINE `g_release` = corpus donor
  categories / `G_all`; also / `G_E2`, / `G_E3`, / `G_cur`.
- Classes, applied to a fraction f: OVER_100 (f > 1); FULL (0.95 <= f <= 1); HIGH_PARTIAL (0.50 <= f < 0.95);
  PARTIAL_BELOW_50 (0.05 <= f < 0.50); MINIMAL (0 < f < 0.05); ABSENT (n = 0, only possible for unlisted
  datasets of a listed study). Reported shares: "full" = FULL + OVER_100 (OVER_100 also shown separately),
  "below 50%" = PARTIAL_BELOW_50 + MINIMAL, "minimal" = MINIMAL; plus EXACT (n equals the denominator).
- Distribution statistics: n, minimum, first quartile, median, third quartile, maximum, mean (quartiles by
  linear interpolation), the pooled ratio (sum of numerators / sum of denominators), and class counts and shares.

Study level, family F and model M. Release-matched dataset set `S_rel(F)` = datasets present in Census 2023-07-25
whose Census `collection_id` is one of F's collections or whose dataset ID is in F in the 2026-11-02 snapshot,
plus any listed ID of F that is not in the Census release (with its fallback denominator, flagged).
- HEADLINE `F_all` = sum of n_M over F's listed datasets / sum of `N_all` over `S_rel(F)` ("share of the study's
  deposited rows"; rows of the same cell deposited in two objects of the study count twice in the denominator,
  which is itself one of the mechanisms examined).
- CO-PRIMARY `F_prim` = same numerator / sum of `N_prim` over `S_rel(F)` ("share of the study's primary, i.e.
  de-duplicated, cells"). Undefined if the denominator is 0 (flag DENOM_ZERO).
- Also: numerator / sum of `N_cur` over F's datasets in the 2026-11-02 snapshot ("the study as found today");
  for scCello numerator / sum of `N_E2` and / sum of `N_E3`.
- scCello denominators use human rows only (the corpus is documented as human-only; mouse rows of a family are
  given in a separate column). UCE denominators use human + mouse.
- Donors (scCello): sum over datasets of corpus donor categories / sum over `S_rel(F)` of `G_all`. Donor
  categories are dataset-local on the corpus side, so a donor present in two datasets of a study is counted in
  each; the deposit side is counted the same way (dataset-donor pairs). A de-duplicated count of the study's
  distinct `donor_id` strings is given alongside for the deposit side only.
- Dataset presence: number of datasets in `S_rel(F)`, number listed, number absent; the same against the
  2026-11-02 snapshot. Each absent dataset gets the first applicable reason code —
  release-matched, scCello: NON_HUMAN (no human rows), NO_PRIMARY_ROWS, NO_10X_PRIMARY_ROWS (`N_E2` = 0),
  ONLY_CANCER_BY_RULE (`N_E3` = 0; assumption-based), ELIGIBLE_BUT_ABSENT (`N_E3` > 0);
  release-matched, UCE: NO_PRIMARY_ROWS, PRIMARY_BUT_ABSENT;
  snapshot-only datasets: FIRST_PUBLISHED_AFTER_CUTOFF (earliest version date after T) or
  BEFORE_CUTOFF_NOT_IN_CENSUS_RELEASE (published by T but not in the Census release, e.g. an assay or organism
  the Census does not ingest), or VERSION_HISTORY_UNAVAILABLE.

## 6. Version mismatches: handling and flags

A corpus count and a deposit count are only comparable if they refer to the same state of the dataset. Rules:
- The headline denominator is release-matched (Section 5); the current deposit is always shown next to it.
- Per dataset flags: `CELLCOUNT_CHANGED_SINCE_CUTOFF` (`N_cur` != `N_ver(T)`), `CENSUS_VS_DISCOVER_DIFF`
  (`N_all` != `N_ver(T)`; expected where the Census ingests only some assays or organisms),
  `PRIMARY_FLAG_CHANGED` (`P_cur` != `N_prim`, both available), `REVISED_BETWEEN_0710_AND_0725` (UCE only: a
  version published after 2023-07-10 and not later than 2023-07-25), `FIRST_VERSION_AFTER_CUTOFF` (no version
  dated on or before T although the ID is listed), `ID_NOT_IN_CENSUS_RELEASE`, `NOT_IN_CURRENT_DISCOVER`
  (withdrawn or replaced since), `OVER_100`, and for scCello `EXCEEDS_DOCUMENTED_ELIGIBLE` (n > `N_E2`).
- Fractions above 1 and non-joining identifiers are reported in their own table with the candidate explanation
  that the recorded evidence supports, or "unexplained".
- No denominator is chosen per dataset to make a fraction look better; the hierarchy above is fixed.

## 7. Reconstruction checks (reported as obtained, not tuned)

To show how well the documented scCello filters are reconstructed from release metadata: number of human
datasets with `N_E2` > 0 against the paper's 291; number of corpus datasets against 267; sum of `G_E2` and of
`G_E3` over those datasets against the paper's 5,153 donors; sum of `N_E2` and `N_E3` against the total implied
by Table 8 (22,316,072 plus the six OOD sets, which may overlap: upper bound 28,966,031); corpus donor
categories against 4,103. For UCE: sum of `num_cells` over CELLxGENE rows against the paper's 33.9 million and
against the sum of `N_prim` over the same IDs. Disagreements are findings.

## 8. Causes of partial coverage: how they are attributed

A waterfall is computed over all listed datasets of a model (cells summed), and per dataset:
scCello: `N_all` -> `N_prim` (non-primary rows removed) -> `N_E2` (non-10x assays removed) -> `N_E3` (cancer rule)
-> n (residual). UCE: `N_all` -> `N_prim` -> n (residual). Plus the version step `N_cur` versus `N_all`.
Each step is labelled with its evidential status:
- DOCUMENTED AND RECONSTRUCTED: the authors state the filter and the release metadata reproduce it (primary-only;
  10x-only via the released code's assay list).
- DOCUMENTED, RECONSTRUCTED UNDER AN ASSUMPTION: cancer exclusion (criterion not public; keyword rule).
- DOCUMENTED IN AGGREGATE, NOT ATTRIBUTABLE PER DATASET: scCello OOD hold-outs of cell types, tissues and donors
  (sizes in Table 8; the held-out categories are not in the material examined); UCE's 200-gene cell filter.
- VERSION DRIFT: documented by the Discover version history (dates and counts), with the effect on a specific
  corpus count inferred.
- UNEXPLAINED: whatever remains. A residual is never assigned to a cause by default.

## 9. Manuscript cohorts

For each cohort of `cohort_status.tsv` (HIHA, AIDA v2, OneK1K, Atopic Dermatitis Atlas, Indonesia PBMC, Tabula
Sapiens, cross-tissue immune atlas, GI Nowicki-Osuch 2023, Ganier skin 2024, pancreas GSE84133) and each of
UCE and scCello: the family-level numbers of Section 5, and object-level rows for every listed dataset ID of
the cohort's collection and every dataset ID named in the cohort's evidence field. Geneformer rows state that
no quantitative comparison is possible (Section 11).
HLCA: object-level rows for the full object 9f222629… and the core object 066943a2…. For the study
Banovich_Kropski_2020 inside the full object: cells and donors of the study in the current object (local obs
table), and — by joining `donor_id` strings of that table to the Census 2023-07-25 rows of 9f222629… — the
study's rows, primary rows, `N_E2`, `N_E3` and donors at the release the corpora were built from; the same
breakdown for every HLCA study, and for the 27 donors used in workstream D. Donors of the Census release that
are not in the current obs table, or that map to more than one study, are reported. The corpora carry no study
field, so the number of corpus cells belonging to a given HLCA study is NOT directly observable. Two things
are given instead. (i) Arithmetic bounds: if the corpus rows of the object are a subset of the release rows
passing the documented filter (checked through n <= `N_E2`, respectively n <= `N_prim` for UCE), then the corpus
cells of study S lie between max(0, n - sum of the other studies' eligible rows) and S's own eligible rows.
(ii) The exploratory count fingerprint of Section 10.

## 10. Exploratory count fingerprint (scCello only; inference, labelled as such everywhere)

The corpus gives, per dataset, the number of rows of each local donor category; the Census release gives, per
dataset and `donor_id`, the number of rows passing the released code's filter (`N_E2` per donor). A corpus
donor category is called EXACT-COUNT MATCHED if exactly one Census donor of that dataset has that exact count
and no other corpus category of the dataset has the same count. Reported per dataset: categories matched /
categories; and, descriptively, the number of Census donors for which some corpus category has between 90% and
100% of the donor's `N_E2` count. For HLCA the matched donors are tabulated by study and for the 27 donors of
workstream D. An exact match is strong circumstantial evidence that the donor's eligible cells are in the
corpus in full; a non-match is uninformative (the donor may be present with fewer cells because of held-out
cell types or tissues, or absent because the donor was held out). Nothing here identifies individual cells.
The same counts with `N_E3` are given as a sensitivity analysis.

## 11. Geneformer V1-10M

The Genecorpus-30M composition table gives, per source row, the authors' own `Total_cells` and
`Total_cells_passed` and a literature citation, but no repository or dataset identifier that joins to a
deposit. A deposit-side denominator would require locating and counting each source's matrices, which is outside
a metadata-only analysis. Geneformer is therefore left out of the quantitative comparison; the authors'
own passed/total ratio is summarised once, labelled as author-reported and not deposit-verified.

## 12. Outputs

`results/`: `dataset_coverage_scCello.tsv`, `dataset_coverage_UCE.tsv`, `study_coverage.tsv`,
`study_absent_datasets.tsv`, `distribution_summary.tsv`, `waterfall_causes.tsv`, `reconstruction_checks.tsv`,
`version_drift.tsv`, `nonjoining_and_over100.tsv`, `cohort_coverage.tsv`, `hlca_study_breakdown.tsv`,
`hlca_selected_donors.tsv`, `donor_count_fingerprint_by_dataset.tsv`, `geneformer_author_reported.tsv`,
`plot_ready_long.tsv`, `SUMMARY.json`, and `INDEPENDENT_RECHECK.txt` (headline numbers recomputed by a
separately written script from the raw inputs). Plus `README.md` and `RECEIPT.json` (SHA-256 of all deliverables).

## 13. Interpretation limits (carried into every output)

1. A corpus count is a count. Equality of counts does not prove identity of cells; a coverage fraction of 1 is
   necessary, not sufficient, for "every deposited cell was in the corpus".
2. Neither corpus exposes a cell identifier (Section 14), so membership of an individual evaluation cell cannot
   be determined, and for partially covered datasets it cannot be said which cells were kept.
3. "In the documented corpus" is not "used to fit the released checkpoint" (rows actually sampled: unknown).
4. Denominators come from a registry whose flags and counts change over time; the release-matched denominator is
   exact for scCello (stated release, still hosted) and a 15-day-later proxy for UCE.
5. Study families follow CELLxGENE collections/DOIs; cells of one study re-deposited in another study's atlas
   object are attributed to the atlas's family.

## 14. Fields available for membership questions (to be verified in the outputs and stated in the README)

scCello corpus schema (13 columns): gene_expression_nums, gene_token_ids, cell_dataset_id, cell_disease,
cell_assay_ids, cell_donor_local_ids, cell_ct_ontology, cell_type, cell_tissue, cell_tissue_ontology, cell_dev,
cell_counts, length. No cell barcode, obs index, Census `soma_joinid`, sample identifier or donor string. Only
`cell_dataset_id` and `cell_donor_local_ids` were projected by the earlier audit; this workstream uses only
those two. UCE Supplementary Table 16: dataset ID, species, num_cells, num_genes, titles/links; no cell or
donor information. Geneformer: Section 11.

## 15. Execution

Server only (Arashi), directory `claude_v1/F_cell_level_coverage/{scripts,data,results,logs}`; at most 2 CPU
cores; long steps under nohup with logs. Network: api.cellxgene.cziscience.com (curation API),
census.cellxgene.cziscience.com (release directory), the public Census S3 bucket (metadata arrays), and PyPI for
the isolated environment; generic client name; no personal information. Nothing outside this directory is
modified. No figures.
