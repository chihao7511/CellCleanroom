# Workstream A — Study-level validation of CellCleanroom linkage calls against documented training inventories

Manuscript: ADVS-26-20257. Reviewer comments addressed: R2.1 (validation against models with fully documented
training datasets) and R1.3 (empirical support for the 0.52 / 0.78 thresholds).
Protocol version: A-v1. Frozen BEFORE any matcher score is computed in this workstream; its SHA-256 and UTC
timestamp are recorded in `PROTOCOL_FREEZE.json`. Later changes go into a dated "Amendments" section appended at
the end; frozen text above that section is never edited.

## 0. What was known before freezing (disclosure)

Truth-side facts inspected before freezing (no matcher score from this workstream was computed):
- Pinned CELLxGENE Discover snapshot of 2026-11-02: 404 collections, 2,269 datasets, 1,636 human datasets.
- UCE 33-layer inventory (Rosen et al., Supplementary Table 16): 313 rows, 285 CELLxGENE (CxG) dataset IDs
  (all 285 present in the snapshot), 28 non-CxG sources. Paper text: CxG Census v.2023-07-10.
- scCello public pretraining corpus projection: 267 CxG dataset IDs (all in the snapshot), 22,316,072 rows;
  Census LTS 2023-07-25. Only dataset IDs and local donor IDs were projected from the public corpus.
- Of 1,636 human datasets, 888 are in 213 collections first published on CxG after 2023-07-25; 0/888 are listed
  by UCE or scCello. 748 are in earlier collections: 263 UCE-listed, 267 scCello-listed, 452 in neither.
- Earlier internal retrieval tests (provenance_validation_v2, provenance_geneformer_v3) already showed that, with
  title/dataset-name/organism/cell-count or title/author/year records, the composite score has a structural ceiling
  below 0.78 (0.737 and 0.6875). The "likely" tier is therefore expected to be unreachable in most conditions
  below; this is a known property of the matcher, not a result that will be tuned around.
- Earlier agents declined to treat "published later" or "no literal match" as verified negatives. This protocol
  deliberately adopts an explicit time-based negative definition and states its assumptions and residual risks
  (Section 9) instead of leaving specificity undefined.

## 1. Matcher (unchanged)

`cellcleanroom/risk.py::compare_records` and `_fuzzy_metadata_score`, with `cellcleanroom/records.py` and
`cellcleanroom/io.py`, copied byte-identical into `scripts/matcher_frozen/cellcleanroom/`.
Required SHA-256: risk.py `064282f4364f99c69dd4485d4407684433e8e740d94ad2e5013e758664ba3a18` (equal to the
submitted-code hash frozen in `provenance_work/inputs`), records.py
`d637492546c4a8079c24e547f51aea308981eb02b3241fbeeaea8e9b19c18ab6`, io.py
`c2ef779f58e82bb04ac9b992d062a2d5ac41dbea3255f136d48d679f250a2b58`. The run aborts on any mismatch.
Records are written to CSV and loaded through the unchanged `io.load_records` (so an empty `dataset_name`
falls back to the record identifier, as in the original 54-asset grid).
Tier per pair = `compare_records(...).risk` (`exact`, `likely`, `possible`; `unknown`/`clean` = no call).
Unrounded fuzzy score and contributing fields come from `_fuzzy_metadata_score`.

## 2. Unit, scope and models

- Unit of analysis: study family = CxG collection, collections sharing the same (lower-cased) DOI merged.
  Collections without a DOI are single-collection families.
- Scope: families with at least one `Homo sapiens` dataset in the snapshot. Non-human-only families are counted
  and excluded.
- Primary models: UCE 33-layer (inventory = 313 rows of Supplementary Table 16) and scCello (inventory = 267
  dataset IDs observed in the complete public corpus).
- Secondary, separately reported model: Geneformer V1-10M (Section 8).
- Cutoffs. Registry cutoff `C_reg`: UCE 2023-07-10 (Census version stated in the paper); scCello 2023-07-25.
  Article cutoff `C_art`: scCello 2023-07-25 (corpus is entirely Census-derived: 267/267 IDs are CxG IDs);
  UCE 2023-11-29 (Crossref posting date of the UCE preprint 10.1101/2023.11.28.568918) because 28 inventory
  rows come from non-Census sources whose acquisition dates are undocumented and are only bounded above by the
  preprint. This is stricter than using 2023-07-10 for UCE articles and was chosen before scoring.

## 3. Truth labels (per model M, per family)

1. POSITIVE: at least one dataset ID of the family is listed in M's inventory.
2. STRICT_NEGATIVE: not positive AND all of:
   a. every member collection's CxG `published_at` (UTC date) is after `C_reg(M)`;
   b. the family has a DOI and an "earliest public date" could be obtained (rule below) and it is after
      `C_art(M)`;
   c. no GEO series linked from the collection (`GSE\d+` in link URL or link name) has a GEO public-release
      date on or before `C_art(M)`;
   d. the family is not flagged by the integrative/reuse keyword rule (below);
   e. no dataset ID of the family is in M's inventory (implied by "not positive").
3. AMBIGUOUS: every other unlisted family, with reason codes: `EARLIER_UNLISTED` (fails a), `NO_DOI`,
   `NO_ARTICLE_DATE`, `ARTICLE_NOT_AFTER_CUTOFF`, `GEO_PUBLIC_BEFORE_CUTOFF`, `INTEGRATIVE_FLAG`,
   `LINKED_GEO_FETCH_FAILED` (a linked GSE could not be dated). Ambiguous families are excluded from primary
   sensitivity/specificity and tabulated by reason.

Earliest public date of a family = minimum over all dates obtained for the collection DOI of: Crossref
`posted`, `published-online`, `published-print`, `published`, `issued`, `created`; the same fields for any
preprint DOI given by Crossref `relation.has-preprint`; bioRxiv/medRxiv API preprint date for the DOI
(`/pubs/{biorxiv,medrxiv}/{doi}`) or, if the DOI is itself a bioRxiv/medRxiv preprint, its first posted
version; PubMed `epubdate`/`pubdate` and the PubMed "entrez" history date when a PMID is found for the DOI.
Partial dates are completed to the earliest possible day (YYYY-MM -> first of month, YYYY -> 1 January).
Manuscript "received"/"accepted" dates are recorded if available but not used (not public dates).
The CxG snapshot's own `publisher_metadata.published_at` is also recorded and enters the minimum.

Integrative/reuse keyword rule (case-insensitive, applied to the concatenation of CxG collection name, CxG
collection description and Crossref article title). PRIMARY rule — flag if any pattern matches:
`integrat`, `meta-analy`, `meta analy`, `metaanaly`, `harmoni[sz]`, `compendium`, `atlas of atlases`,
`publicly available`, `public(ly)? (data|dataset|datasets|single)`, `previously (published|reported|generated)`,
`published (data|dataset|datasets|studies)`, `existing (data|dataset|datasets)`, `re-?analy`, `re-?process`,
`curated`, `compil`, `aggregat`, `cross-study`, `across studies`, `multiple studies`, `multi-study`,
`\bcensus\b`, `foundation model`, `benchmark`, `pan-?cancer`, `reference mapping`, `label transfer`,
`\bv\d(\.\d)?\b`, `\b2\.0\b`, `\bextended\b`, `\bextension\b`, `\bexpanded\b`, `\bupdated?\b`.
BROAD rule (sensitivity analysis only) — primary rule plus `atlas`, `consorti`, `\breference\b`.
The rule is deliberately over-inclusive: a flagged family becomes AMBIGUOUS, never a negative.

Meaning of STRICT_NEGATIVE: "chronologically cannot be in the documented corpus as an original deposit".
Residual risk: a new article/collection that re-uses older cells without triggering the keyword rule.

## 4. Query records (independent of CxG titles)

One record per family and view. Record identifiers are opaque (`Q<view>_<n>`); `dataset_name` is left empty
(so it falls back to the opaque identifier, as on the asset side of the original grid).

- Publication view (PUB): from Crossref for the collection DOI: `title` = article title, `authors`, `year` =
  year of Crossref `issued`, `doi`; `pmid` from NCBI E-utilities (`esearch` DOI[AID]) when found. No organism,
  tissue, disease, assay or cell count (Crossref does not supply them; nothing is invented). Families without a
  DOI or without a Crossref record have no PUB record ("missing", reported in denominators).
- Repository view (GEO): only when the family's CxG links contain a GEO series. If several series are linked:
  choose the single SuperSeries if exactly one linked series is a SuperSeries; otherwise the lowest-numbered
  linked accession. `title` = GEO series title, `authors` = GEO contributors, `year` = year of GEO public
  release, `organism` = GEO taxon name(s) ("; "-joined, sorted), `geo_accession`, `pmid` (first GEO-listed
  PubMed ID, if any), `n_samples` (recorded; not scored by the matcher). Families without a GEO link, or whose
  series cannot be fetched, are "missing".
- Author formatting (all records, both sides, wherever an author list exists): family names of all listed
  authors/contributors in source order, joined by "; ". No truncation. (Known property: Python
  `SequenceMatcher` auto-junk heuristics apply to strings of 200+ characters; this is part of the unchanged
  matcher's behaviour.)

## 5. Disclosure records

- AS-PUBLISHED.
  - UCE: one record per inventory row (313). CxG rows: `cellxgene_dataset_id` = ID, `dataset_name` = "CZI
    Cell X Gene Dataset Title", `title` = "CZI Cell X Gene Census Collection Title", `organism` = species
    mapped by a fixed table (human -> Homo sapiens, mouse -> Mus musculus, zebrafish -> Danio rerio,
    macaca_fascicularis -> Macaca fascicularis, macaca_mulatta -> Macaca mulatta, pig -> Sus scrofa,
    frog -> Xenopus tropicalis, mouse_lemur -> Microcebus murinus), `n_cells` = num_cells. Non-CxG rows:
    `dataset_name` = listed ID string, `title` = "Dataset Source if not CXG", `url` = listed link,
    `geo_accession` = `GSE\d+` parsed from the link when present, organism and n_cells as above.
  - scCello: one record per dataset ID (267) with `cellxgene_dataset_id` only. The public corpus exposes bare
    dataset IDs to this audit; the as-published scCello condition is therefore IDENTIFIER-ONLY and metadata
    matching is structurally impossible. It is still scored and reported.
- REGISTRY-RESOLVED: every inventory dataset ID found in the pinned snapshot is mechanically joined to its
  collection: `doi` = collection DOI, `title` = collection name, `authors` = snapshot `publisher_metadata`
  authors (formatting of Section 4), `year` = `publisher_metadata.published_year`, `organism`, `tissue`,
  `disease`, `assay` = dataset-level ontology labels ("; "-joined, sorted), plus the as-published fields
  (UCE dataset title and n_cells). IDs not in the snapshot (UCE non-CxG rows) keep their as-published record.
  No manual curation. Note: CxG imports author/year metadata from Crossref by DOI, so in PUB x
  REGISTRY-RESOLVED the author/year agreement of a true pair is partly mechanical; the GEO view is the more
  independent query.

## 6. Scoring and calls

Every query record of a POSITIVE or STRICT_NEGATIVE family of model M is compared with all disclosure records
of M, per view x disclosure condition, under two identifier settings:
- IDS_AVAILABLE: records as built;
- IDS_MASKED: all ten accession fields (`doi`, `pmid`, `geo_accession`, `sra_accession`, `ena_accession`,
  `bioproject`, `arrayexpress_accession`, `cellxgene_dataset_id`, `hca_project_id`, `scp_study_id`) blanked on
  both sides before the unchanged matcher is called.
A query's call = best tier over all disclosure records (exact > likely > possible > none).
Primary operating point: original thresholds 0.52 / 0.78 as hard-coded in risk.py; "called" = possible or
better. "Likely or better" is reported alongside.
Secondary, positives only: target-concordant call = a called positive for which at least one record achieving
the query's best tier/score belongs to the query's own family.
Ambiguous families are also scored and summarised separately (call rates only; no sensitivity/specificity).

## 7. Metrics, uncertainty, threshold evidence

- Per model x view x disclosure condition x identifier setting: n positives, n strict negatives with a query
  record; TP, FN, FP, TN; sensitivity, specificity, false-positive rate, PPV (at the design prevalence of this
  sample; not a population PPV); numbers of families missing the view.
- 95% CIs: family-level bootstrap, 2,000 resamples, seed 20261125, resampling families with replacement within
  class (positives, negatives); percentile intervals. Wilson 95% intervals for sensitivity and specificity are
  given as well because the bootstrap is degenerate at 0 or 1.
- Continuous score per query for ROC: `s` = maximum over disclosure records of the unrounded fuzzy score among
  pairs whose contributing fields include title, dataset_name, authors or n_cells (the matcher's
  specific-evidence requirement), else 0; under IDS_AVAILABLE an exact pair gives `s` = 1. AUC =
  Mann-Whitney probability (ties 0.5) with bootstrap CI; ROC points and per-query scores are exported.
- Threshold sweep: possible in {0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70} x likely in {0.55, 0.60, 0.65,
  0.70, 0.75, 0.78, 0.80, 0.85, 0.90}, possible < likely (62 settings, the manuscript's grid). For each
  setting: sensitivity and FPR for "possible or better" (`s` >= possible, or exact) and "likely or better"
  (`s` >= likely, or exact), computed from unrounded scores. At 0.52/0.78 the derived calls must equal the
  tiers returned by `compare_records` for every query; the run asserts this.
- Hard-negative sensitivity analysis, per model: T = negative shares at least one CxG tissue label with at
  least one positive family of M; A = the first or last author of the negative's article (key = accent-folded
  lower-case family name + first initial of the given name; Crossref list, CxG `publisher_metadata` fallback)
  occurs anywhere in the author list of at least one positive family of M. Strata: A (any T), T-only,
  neither ("easy"). FPR per stratum with Wilson intervals. If a stratum is empty or nearly all negatives fall
  in one stratum, that is reported as such.
- Keyword-rule sensitivity: the primary table is recomputed with the BROAD rule.
- No rule, threshold, stratum or denominator is changed after scores are seen. Unflattering results are
  reported as obtained.

## 8. Geneformer V1-10M (secondary)

Inventory: Supplementary Table 1 (561 rows; 112 distinct literal source citations; no identifiers). The model
card dates the V1 model to June 2021; the latest cited year in the inventory is 2021 (7 citations).
- Positives: distinct citations. A citation is evaluable if it resolves mechanically to a Crossref DOI:
  (1) a DOI literal inside the citation; otherwise (2) Crossref `query.bibliographic` with the citation string
  (rows=5), accepting the first candidate whose first-author family name equals the cited first surname
  (accent-folded) AND whose publication year (print, online or issued) equals the cited year AND whose volume
  or first page/article number equals the cited one. No title similarity is used for acceptance.
  Unresolved citations (and the non-article "10x Genomics datasets" row) are NOT EVALUABLE and are counted.
- Query: PUB view of the resolved DOI (Section 4). No GEO view (the inventory gives no accessions; article ->
  GEO linking would need curation).
- Strict negatives: in-scope CxG families with a DOI whose earliest public date (Section 3) is on or after
  2022-01-01, with no linked GEO series public before 2022-01-01, not flagged by the primary keyword rule,
  and whose DOI / known preprint DOI is not among the resolved citation DOIs. Other CxG families are not used.
- Disclosure, AS-PUBLISHED: one record per inventory row: `title` = title span parsed mechanically from the
  citation (text after the author prefix — up to and including "et al." or the run of "Surname, Initials"
  groups — up to the first sentence terminator; on parse failure the whole citation string), `authors` = first
  cited family name, `year` = cited year, `tissue` = Organ_major, `assay` = Platform, `n_cells` = Total_cells,
  `organism` = Homo sapiens (corpus documented as human). CITATION-RESOLVED: the same plus Crossref `doi`,
  title, authors and year of the resolved DOI; for positives this is identical to the query by construction,
  so only its false-positive rate is informative, and it is labelled so.
- Same scoring, metrics, sweep and bootstrap as above (bootstrap unit: citation for positives, family for
  negatives). If fewer than 50% of article citations resolve, the analysis is reported as not defensible.

## 9. Evaluation-cohort status table

For HIHA, AIDA v2, OneK1K, Atopic Dermatitis Atlas, Indonesia PBMC, Tabula Sapiens, cross-tissue immune atlas
(Dominguez Conde), GI (Nowicki-Osuch 2023), Ganier skin 2024 and pancreas GSE84133 (Baron 2016): documented
status per model, LISTED / POST-CUTOFF / UNLISTED-AMBIGUOUS, by ID lookup in the inventories and the dates of
Section 3, with the evidence (IDs, dates, source). CxG dataset version history (public API) may be consulted
for AIDA; anything not resolved stays UNLISTED-AMBIGUOUS. This table is descriptive and uses no matcher score.

## 10. Interpretation limits (carried into every output)

1. This validates study/dataset-level DOCUMENTED corpus membership, not per-cell exposure.
2. Which rows a given checkpoint actually sampled remains UNKNOWN.
3. Strict negatives are time-based ("cannot chronologically be an original deposit in the documented corpus");
   undetected re-use of older cells is a residual risk. Ambiguous families are not negatives.
4. Positives and registry-resolved disclosure metadata both pass through CxG/Crossref; the PUB x
   REGISTRY-RESOLVED condition is partly mechanical. Identifier matching, once both sides carry a DOI, is a
   lookup rather than a statistical inference.
5. The thresholds 0.52/0.78 remain heuristics; this analysis adds empirical operating characteristics for the
   record types tested here and does not make the score an exposure probability.
6. Query-field formatting (Section 4) is a frozen design choice; other formattings would give other numbers.

## 11. Execution

Server only (Arashi), new directory `claude_v1/A_provenance_validation/{data,scripts,results,logs}`; Python
standard library; at most 4 worker processes; metadata only (no expression matrices, model fits or forwards).
Network: api.crossref.org, eutils.ncbi.nlm.nih.gov, www.ncbi.nlm.nih.gov/geo, api.biorxiv.org,
api.cellxgene.cziscience.com (cohort table only); generic User-Agent, no personal identifiers; every request,
status and failure is logged with access time. Nothing outside the new directories is modified.
