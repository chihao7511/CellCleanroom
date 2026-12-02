# Workstream F — what a study-level "listed" call implies at the cell and donor level (R2.1)

Run 2026-11-29 (UTC) on Arashi; metadata only; no model, no expression matrix. Design frozen in `PROTOCOL.md`
(SHA-256 `d4413b41f31cff122d66d60e51e85186aa6901e72147f42cf89fe145363d9427`, frozen 2026-11-29T08:36:50Z, before
any coverage fraction was computed; `PROTOCOL_FREEZE.json`). Deviations, two code fixes after the first run and all
post hoc tables are in `AMENDMENTS.md`. Every number below is in `results/`; headline numbers were recomputed by a
separately written script (`results/INDEPENDENT_RECHECK.txt`: 38 comparisons, all agree).

## Question

Workstream A showed that the matcher recognises that a STUDY is in a documented training inventory. This workstream
asks how much of such a study's deposited data was actually in the corpus, for the two inventories that carry
counts: the scCello public pre-training corpus (22,316,072 rows, 267 dataset IDs, 4,103 dataset-local donor
categories) and the UCE training inventory (313 rows; 285 CELLxGENE dataset IDs with 33,941,647 cells; 28 other
sources with 2,296,769 cells).

## Sources and dates of the deposit-side counts

Workstream A's CELLxGENE snapshot (2026-11-02) has dataset identifiers and labels but no per-dataset cell or donor
counts, so counts were retrieved on 2026-11-29 between 08:13 and 08:36 UTC (786 requests, all HTTP 200, generic client
name; `data/NETWORK_LEDGER.tsv` has URL, UTC time, bytes and SHA-256 of every response; `data/INPUT_MANIFEST.json`).

| Source | Content | Role |
|---|---|---|
| CELLxGENE Census LTS 2023-07-25, public S3 (`census_info/summary`, `census_info/datasets`, and seven metadata columns of `obs` for human, 56,400,873 rows, and mouse, 5,255,245 rows, aggregated on the server) | rows per dataset x donor x primary flag x assay x disease | release-matched denominator: the release scCello states it used; nearest hosted release for UCE |
| Discover curation API `/datasets/{id}/versions` for 783 dataset IDs | cell count, primary cell count, donor list and date of every published version | version in effect at the stated cutoff (scCello 2023-07-25, UCE 2023-07-10); version drift |
| Discover curation API `/datasets`, `/collections` | current deposit (2,299 datasets) | "as deposited today" |
| Census release directory `release.json`; attempt to open release 2023-07-10 | — | the release named in the UCE paper is no longer hosted (array does not exist) |

Checks on the Census read: group counts sum to the `obs` row counts; the primary rows sum to 37,447,773, equal to the
release's own `unique_cell_count`.

## Definitions (short)

- Dataset coverage, HEADLINE `f_release` = cells in the corpus / rows of that dataset in Census 2023-07-25 (fallback
  for identifiers outside the release: Discover version at the cutoff). Also against the primary rows (`f_prim`),
  against rows passing scCello's released-code filter (`f_E2`: human, primary, one of seven 10x assay labels), and
  against today's deposit (`f_cur`).
- Study = workstream A family (CELLxGENE collections sharing a DOI); only families A labelled POSITIVE
  (105 scCello, 109 UCE). HEADLINE `F_all` = corpus cells of the study / all rows the study had in the release;
  CO-PRIMARY `F_prim` = the same / the study's primary (de-duplicated) rows.
- Donors (scCello only): corpus donor categories / distinct donor IDs of the dataset in the release.
- Classes: full >= 95%; high partial 50–95%; below 50%; minimal < 5%; over 100% reported separately.

## Results

### 1. Dataset level

| | scCello (267 IDs) | UCE (285 CELLxGENE IDs) |
|---|---|---|
| share of deposited rows in corpus, median (quartiles) | 82.8% (63.6–100%) | 100% (100–100%) |
| full (>= 95%) | 100 = 37.5% (78 exactly equal; 1 over 100%) | 262 = 91.9% (206 exactly equal; 4 over 100%) |
| 50–95% | 124 = 46.4% | 17 = 6.0% |
| below 50% | 43 = 16.1% | 6 = 2.1% |
| minimal (< 5%) | 2 = 0.7% | 1 = 0.4% |
| pooled (all cells) | 70.5% | 92.1% |
| against primary rows of the release | median 81.0% (65.4–100%), n = 237 | 275 of 277 = 99.3% full, 216 exactly equal, minimum 88.9% |
| against rows passing the released-code filter | median 81.0% (65.6–100%), pooled 78.9%, 54 exactly equal, n = 237 | — |
| against today's deposit | median 82.3% (62.7–100%) | median 100%; 19 at 50–95%, 8 below 50% |
| donors: corpus categories / donors in release | median 80.2% (66.7–100%); all donors in 84 of 238; below 50% in 25 | no donor information |
| donors against donors with eligible rows | median 82.4% (66.7–100%); pooled 79.0%; below 50% in 10 of 237 | — |

### 2. Study level

| | scCello (105 studies) | UCE (109 studies) |
|---|---|---|
| `F_all`, share of the study's deposited rows, median (quartiles) | 62.8% (37.8–81.5%) | 99.9% (53.3–100%) |
| full / 50–95% / below 50% / minimal | 8 (7.6%) / 52 (49.5%) / 45 (42.9%) / 0 | 64 (58.7%) / 29 (26.6%) / 16 (14.7%) / 1 (0.9%) |
| `F_prim`, share of the study's primary rows | median 76.2% (63.9–86.9%); below 50%: 15 of 102; over 100%: 4 | median 100%; 104 of 106 = 98.1% full; over 100%: 2 |
| share of the study as deposited today | median 50.0% (34.5–76.9%); below 50%: 53 = 50.5% | median 98.3% (50.1–100%); below 50%: 27 = 24.8% |
| studies with one / several datasets in the release, median `F_all` | 46: 77.9% / 59: 45.9% | 49: 100% / 60: 59.3% |
| donors (dataset-donor pairs) | median 57.3% (24.4–81.2%); against eligible donors 80.0% (75.0–87.4%) | — |

Datasets of a listed study that are absent although the study is "listed":

| | scCello | UCE |
|---|---|---|
| studies whose release datasets are all listed | 62 of 105 | 71 of 109 |
| studies with at least one absent release dataset | 43 (maximum 42 absent in one study) | 38 (maximum 34) |
| release datasets of listed studies: listed / absent | 267 / 264 | 269 / 247 |
| reasons for absent release datasets | 235 no primary rows; 12 no human rows; 2 primary but no 10x rows; 1 only cancer-labelled rows; 14 eligible rows but absent | 241 no primary rows; 6 primary rows but absent |
| datasets of the study today (2026-11-02 snapshot): total / absent | 695 / 428 | 661 / 392 |
| of the absent, in today's snapshot only | 97 first published after the cutoff; 70 published before but not in the Census release | 87; 61 |

An absent dataset is not the same as absent cells: 235 (scCello) and 241 (UCE) of the absent release datasets consist
only of non-primary rows, i.e. copies whose primary record is elsewhere and may well be in the corpus under another
dataset ID (the Tabula Sapiens tissue objects are of this kind). The reverse also happens (section 4).

### 3. Where the missing cells go (causes)

Cells of the listed datasets that join to the release (scCello 238 datasets, UCE 281):

| Step | scCello | UCE | Status |
|---|---|---|---|
| deposited rows in the release | 31,150,620 | 35,799,261 | denominator |
| minus non-primary rows | −3,045,361 (9.8%) | −3,067,864 (8.6%) | DOCUMENTED and reproduced (scCello App. B and released code; UCE Methods "primary cells only") |
| minus primary rows not from the seven 10x assays | −455,278 (1.5%) | not applied | DOCUMENTED and reproduced (scCello App. B; assay list in the released code) |
| remaining minus corpus | −5,781,050 (18.6%): corpus 21,868,931 | +147,135: inventory 32,878,532 against 32,731,397 primary rows | scCello: cancer-cell exclusion and held-out cell types, tissues and donors, DOCUMENTED only in aggregate; UCE: 200-gene filter (documented) offset by rows the Census omits |

Documented and reproduced from the public record
- Primary-only corpora. UCE's listed count equals the release's primary rows exactly for 216 of 277 datasets and is
  within 5% for 275. scCello never exceeds the rows passing its released filter except in one dataset (below).
  At study level this is the main cause of low coverage: the largest loss is the non-primary rows in 34 of the 45
  scCello studies below 50% and in 15 of the 16 UCE studies below 50% (`posthoc_study_largest_gap_component.tsv`).
- scCello keeps only seven 10x assay labels and human cells (12 non-human and 2 non-10x datasets of listed studies).
- Chronology: 97 (scCello) and 87 (UCE) datasets of listed studies were first published after the cutoff.

Documented in aggregate, not attributable to a given dataset
- scCello held out two donor sets (525 + 525 of 5,153 donors, Table 8), two cell-type sets and two tissue sets before
  pre-training. The corpus has 4,103 donor categories = 79.6% of 5,153; the median dataset keeps 82% of its eligible
  donors and 81% of its eligible cells. The loss after the documented filters is the largest loss in 104 of the 124
  datasets at 50–95% and in 29 of the 43 below 50%. WHICH donors, cell types and tissues were held out is not in the
  material examined, so for any one dataset this attribution is inference.
- scCello "excluded cancer cells". The criterion is not public. A disease-label keyword rule does not reproduce it:
  in 9 datasets the corpus holds more cells than pass the rule (at least 1,079,724 cells with a cancer disease label
  are in the corpus; `posthoc_cancer_rule_exceedances.tsv`). The exclusion was therefore not by disease label, and the
  18.6% residual cannot be split between cancer exclusion and hold-outs.
- UCE removed cells with fewer than 200 expressed genes; not reconstructable from metadata; where visible it is small
  (the lowest dataset keeps 88.9% of its primary rows).

Version drift (documented by the registry's version history; effect on a given count inferred)
- Primary flags changed after the release in 36 listed datasets: 11 gained primary cells (+2,054,457), 25 lost them
  (−2,356,427) (`posthoc_primary_flag_changes.tsv`). Cell counts changed in 5 (scCello) and 10 (UCE) listed datasets.
  Examples: HLCA full, primary cells 1,186,240 → 1,926,653; Tabula Sapiens "all cells", 483,152 → 1,136,218 cells;
  AIDA v1, primary cells 1,058,909 → 10,282 (now marked as copies).
- UCE names Census 2023-07-10, which is no longer hosted; the 2023-07-25 release is a proxy. Only 2 UCE datasets had a
  new version between the two dates.

Inferred, not documented
- Both corpora appear to have been built from the deposited H5AD files rather than from the Census arrays: 29 scCello
  and 4 UCE identifiers are not in the hosted Census 2023-07-25 release, and one dataset (4023a2bc…) has 60,415
  (scCello) and 61,399 (UCE) cells against 9,096 rows in the Census, which omits its organoid rows. For scCello this
  agrees with the released code (it reads a directory of H5AD files); for UCE it is inference.

Unexplained
- Why 24 tissue-type datasets (23 from one longitudinal COVID-19 collection) are in the scCello corpus but not in the
  hosted Census release; why 16 release datasets with rows passing the released-code filter are absent from scCello (15 of them in
  listed studies); three UCE datasets of one motor-cortex collection whose listed counts exceed the release rows.
- The paper's "291 datasets" is not reproduced (253 release datasets have eligible rows; 29 corpus datasets lie outside
  the release).

### 4. Manuscript cohorts

| Cohort | UCE 33-layer | scCello | Remark |
|---|---|---|---|
| OneK1K (3faad104…) | 1,248,980 of 1,248,980 cells (100%) | 993,628 cells (79.6%); 780 of 981 donors (79.5%) | single-dataset study; counts equal today |
| AIDA v1 (b0e547f0…, listed) | 1,058,909 of 1,058,909 (100%) | 853,111 (80.6%); 401 of 508 donors (78.9%) | the v2 object used in the paper (c838aec3…, 1,265,624 cells, first published 2025-03-12) is not in either corpus by ID; v1's primary count has since dropped to 10,282, i.e. its cells are now registered as copies of cells deposited elsewhere — consistent with v2 containing them, not verified cell by cell. Study as deposited today: 45.6% / 36.7% |
| Tabula Sapiens (listed object 53d208b0…) | 482,696 of 483,152 release rows (99.9%); study: 33.3% of 1,449,445 deposited rows, 99.9% of primary | 329,841 (68.3% of rows, 72.3% of eligible); 10 of 14 eligible donors; study: 22.8% of rows, 68.3% of primary | 28 further release objects of the study are non-primary subsets; 6 objects were published after the cutoff; the listed object has since grown to 1,136,218 cells, so against today's study deposit: 14.2% / 9.7% |
| Cross-tissue immune atlas (listed 1b9d8702…) | 329,762 of 329,762 (100%); study 50.5% of rows, 100% of primary | 288,905 (87.6%); 11 of 12 donors; study 44.3% of rows, 87.6% of primary | the three other objects used (51,552 / 216,611 / 54,934 cells) had no primary rows and are not listed |
| GI, Nowicki-Osuch 2023 (listed 7bb64315…) | 276,809 of 293,823 (94.2%; 99.0% of primary); study 49.7% of rows | 192,515 (65.5%; 68.9% of eligible); 50 of 65 eligible donors; study 34.6% | 7 other objects of the study had no primary rows |
| HLCA full object (9f222629…) | 1,176,083 of 2,282,447 (51.5%); 99.1% of the 1,186,240 primary rows | 837,055 (36.7%; 77.2% of the 1,083,597 eligible rows); 164 of 484 donors (33.9%), 164 of 206 eligible donors (79.6%) | HLCA core object (066943a2…, 584,944 cells) not listed, no primary rows |
| Banovich_Kropski_2020 inside the HLCA full object (lung cohort of workstream D) | 0 of 204,586 cells eligible; bounds 0–0 | 0 of 204,586 cells eligible; bounds 0–0 | see below |
| HIHA, Atopic Dermatitis Atlas, Indonesia PBMC, Ganier skin | no listed dataset | no listed dataset | objects first published 2024–2026; nothing to quantify |
| Pancreas GSE84133 | not quantifiable | not quantifiable | no CELLxGENE object |
| Geneformer V1-10M, all cohorts | not quantifiable | | see section 6 |

Banovich_Kropski_2020. In the release from which both corpora were built, all 204,586 cells of this study in the HLCA
full object (58 donors; among them the 27 donors of workstream D with 117,120 cells, of which 27,000 were used) carried
`is_primary_data = False`. Both corpora kept primary cells only (documented), and their counts for the object do not
exceed the primary / eligible rows (UCE 1,176,083 <= 1,186,240; scCello 837,055 <= 1,083,597). A search of all human
rows of the release for the study's 58 donor tokens finds them in five datasets (HLCA full and core, two LuCA atlases,
an Azimuth lung reference; 511,381 rows), none of them primary. So the documented filters imply that none of this
study's CELLxGENE cells entered either corpus, although the object's dataset ID is "listed" in both and all 27,000
selected cells are rows of that object. The object version published on 2023-11-01 has 773,263 more primary cells, exactly the size of the six HLCA
studies that are non-primary in the release and primary today, so a corpus built from a later release would include them. This is an inference from release
metadata, documented filters and counts; it is not a cell-level observation, a deposit of the same donors under
unrelated donor labels would not be found by the token search, and it says nothing about Geneformer, whose source list
cites the original study (Habermann 2020) directly.

### 5. What a study-level match does and does not imply

- UCE: if a dataset ID is listed, essentially all of its then-primary cells were in the documented corpus (99.3% of
  datasets at >= 95%). A listed STUDY had a median of 99.9% of its deposited rows in the corpus, but 41% of studies had
  less than 95% and 15% less than half — almost always because the rest of the deposit consisted of non-primary copies.
- scCello: a listed dataset had a median of 83% of its deposited rows, 81% of its eligible cells and about 80% of its
  donors in the corpus; one dataset in six had less than half. A listed study had a median of 63% of its deposited rows
  (76% of its primary rows); 43% of studies had less than half.
- Against the study as a user downloads it today the figures are lower (median 50% for scCello; below half for 51% of
  scCello and 25% of UCE studies), because deposits have grown and flags have changed.
- "Listed" is a statement about an identifier. It does not say that a given subset of the deposit was in the corpus:
  the Banovich cells are a case of listed object, zero eligible cells. Nor does "not listed" say that the cells were
  absent: non-primary subset objects (Tabula Sapiens tissues, AIDA v2) are unlisted although their cells' primary
  records were largely in the corpora.

### 6. What cannot be determined

- No public corpus exposes cell identifiers. scCello corpus schema (13 columns): gene_expression_nums, gene_token_ids,
  cell_dataset_id, cell_disease, cell_assay_ids, cell_donor_local_ids, cell_ct_ontology, cell_type, cell_tissue,
  cell_tissue_ontology, cell_dev, cell_counts, length. There is no cell barcode, obs index, Census `soma_joinid`,
  sample identifier or donor string; the donor field is an integer assigned by enumerating a Python set, so it is
  arbitrary within a dataset and unlinkable across datasets. Only `cell_dataset_id` and `cell_donor_local_ids` were
  read here. UCE Supplementary Table 16 gives dataset ID, species, number of cells and genes, titles and links; no
  cell or donor information. Geneformer's composition table gives the authors' own totals per source (27,406,217 of
  29,900,531 loaded cells passed their filters, 91.7%; author-reported, not deposit-verified) and a citation, but no
  identifier that joins to a deposit, so it is left out of the quantitative part.
- Therefore: whether an individual evaluation cell was in a corpus cannot be determined for any model; for a partially
  covered dataset it cannot be said which cells were kept; and equality of counts is necessary, not sufficient, for
  identity of cells.
- Exploratory count fingerprint (inference): 1,559 of the 4,103 scCello donor categories (38.0%; 8,401,330 cells) have
  a row count equal to the eligible count of exactly one donor of the same dataset in the release; in 54 datasets the
  whole set of counts is identical. For those donors the corpus very probably holds all eligible cells; for the rest
  nothing follows (HLCA: 4 of 164).
- "In the documented corpus" is not "used to fit the released checkpoint".

## Weakest points

1. Counts, not identities (above).
2. For 29 scCello and 4 UCE identifiers the denominator is the Discover version at the cutoff, not the Census release;
   primary / eligible / donor tiers are undefined for them, so those distributions rest on 237–238 scCello datasets.
3. UCE is compared with a release built 15 days after the one it names.
4. scCello's 18.6% residual mixes cancer exclusion and hold-outs; neither is reproducible from public material.
5. Study-level `F_all` counts duplicate rows in the denominator by design; `F_prim` relies on submitter-assigned
   primary flags, which are imperfect (four scCello and two UCE studies exceed 100%; the HLCA flags were later revised).
6. The Banovich conclusion depends on the flags of one release, the stated filters and a donor-token search.
7. Donor counts treat labels such as "unknown" or pooled donors as one donor (flagged in 4–5 datasets) and count a donor
   once per dataset.
8. The recheck recomputes from the same aggregated tables with different code; it does not re-read the Census.
9. Software was installed from PyPI into `env/` (disclosed in `AMENDMENTS.md`).

## Files

- `PROTOCOL.md`, `PROTOCOL_FREEZE.json`, `AMENDMENTS.md`, `README.md`, `RECEIPT.json`
- `scripts/`: `common.py`, `01_fetch_discover.py`, `02_census_aggregate.py`, `03_input_manifest.py`, `04_analyze.py`,
  `05_independent_recheck.py`, `06_posthoc.py`, `07_receipt.py`
- `data/`: `INPUT_MANIFEST.json`, `NETWORK_LEDGER.tsv`, `census_2023-07-25/` (summary, datasets table, group counts,
  read receipt), `docs/` (archived public documentation), `raw/discover/` (API responses, 46 MB, server only)
- `results/` (plot-ready): `dataset_coverage_scCello.tsv`, `dataset_coverage_UCE.tsv`, `study_coverage.tsv`,
  `study_absent_datasets.tsv`, `dataset_presence_summary.tsv`, `distribution_summary.tsv`, `plot_ready_long.tsv`,
  `waterfall_causes.tsv`, `dataset_largest_gap_component.tsv`, `reconstruction_checks.tsv`, `version_drift.tsv`,
  `flag_counts.tsv`, `nonjoining_and_over100.tsv`, `cohort_coverage.tsv`, `hlca_study_breakdown.tsv`,
  `hlca_selected_donors.tsv`, `donor_count_fingerprint_by_dataset.tsv`, `donor_count_fingerprint_summary.tsv`,
  `sccello_release_eligible_but_absent_datasets.tsv`, `geneformer_author_reported.tsv`, `SUMMARY.json`,
  `INDEPENDENT_RECHECK.txt`, and the post hoc tables `posthoc_*.tsv`, `posthoc_SUMMARY.json`
- `results_run1_before_amendments/`: outputs of the first run (before amendments A1–A3)
- `logs/`
