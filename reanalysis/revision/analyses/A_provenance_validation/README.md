# Workstream A — study-level validation of CellCleanroom linkage calls (R2.1, R1.3)

Run 2026-11-25 (UTC) on Arashi; metadata only. Design frozen in `PROTOCOL.md` (SHA-256 `0bfa4fae…1067`,
frozen 22:30:55Z, before any matcher score existed); notes and one cohort-table fix in `PROTOCOL_AMENDMENTS.md`.
Matcher = unchanged `cellcleanroom/risk.py` (SHA-256 `064282f4…3a18`, identical to the submitted code).

## What was tested

Can the unchanged matcher recognise that a study is in a model's DOCUMENTED training inventory when the user holds
an independent record of that study (Crossref/PubMed publication view "PUB", or NCBI GEO view "GEO") and the
inventory is given either as published or after a mechanical ID -> CELLxGENE-collection lookup?
Unit = study family (CELLxGENE collections merged by DOI; 339 human-containing families of 400).

| Model | Inventory | Positives | Strict negatives | Ambiguous (excluded) |
|---|---|---|---|---|
| UCE 33-layer | 313 rows (Suppl. Table 16) | 109 families | 64 | 166 |
| scCello | 267 dataset IDs (public corpus) | 105 families | 78 | 156 |
| Geneformer V1-10M (secondary) | 561 rows / 112 citations | 108 of 111 article citations resolved | 119 CxG families | — |

Strict negative = first published on CELLxGENE after the Census version used, article (earliest preprint/online
date) after the model's cutoff, no linked GEO series public before the cutoff, not flagged by a frozen
integrative/reuse keyword rule, no listed dataset. Everything else unlisted is AMBIGUOUS, not negative.

## Main results (original thresholds 0.52 / 0.78; "called" = possible or better)

| Model | Query view | Disclosure | Identifiers | Sensitivity | False positives |
|---|---|---|---|---|---|
| UCE | PUB | as published | available = masked | 79/108 = 73.1% (boot 64.8–81.5) | 0/64 (spec. Wilson LB 94.3%) |
| UCE | PUB | registry-resolved | available | 108/108 (DOI equality) | 0/64 |
| UCE | PUB | registry-resolved | masked | 88/108 = 81.5% (74.1–88.9) | 0/64 |
| UCE | GEO | as published | either | 22/50 = 44.0% (30–58) | 0/20 (LB 83.9%) |
| UCE | GEO | registry-resolved | either | 31/50 = 62.0% (48–76) | 0/20 |
| scCello | PUB / GEO | as published (IDs only) | either | 0/104, 0/46 (structurally impossible) | 0/78, 0/28 |
| scCello | PUB | registry-resolved | available | 104/104 (DOI equality) | 0/78 (LB 95.3%) |
| scCello | PUB | registry-resolved | masked | 84/104 = 80.8% (73.1–88.5) | 0/78 |
| scCello | GEO | registry-resolved | either | 25/46 = 54.3% (39.1–69.6) | 0/28 (LB 87.9%) |
| Geneformer | PUB | as published (citations) | either | 108/108 | 0/119 (LB 96.9%) |

- No strict negative was called in any condition (0 false positives; PPV 1.0 at the design prevalence wherever
  anything was called). Bootstrap CIs are degenerate at 0/1, so Wilson bounds are given.
- "Likely" (>= 0.78) was never reached without a shared identifier: the score ceiling for these record types is
  0.565–0.714. The 0.78 cutoff is therefore not empirically testable with publication/GEO-style records.
- Identifier matching only helps when both sides carry the same identifier type: GEO-view queries (GSE, PMID) never
  matched DOI-bearing registry-resolved records exactly; as-published UCE rows carry no DOI.
- Score separation (identifiers masked): AUC 0.90 (UCE PUB as published), 0.995 (UCE and scCello PUB resolved),
  0.80–0.84 (GEO views), 1.0 (Geneformer). All 64 UCE negatives score exactly 0; the highest negative score anywhere
  is 0.503 (a same-laboratory retina atlas, scCello GEO view), just under 0.52.
- Threshold sweep (62 settings): no false positive at any setting with possible >= 0.52. Lowering "possible" to
  0.40–0.50 gives 1/28 (GEO) and, at 0.40, 1/78 (PUB) false positives for scCello. At 0.45 or below,
  PUB/registry-resolved sensitivity rises to 99% — but that gain comes from author-list + year agreement, which is
  mechanically coupled to the DOI (see limits). Raising "possible" to 0.60 removes all as-published UCE calls (ceiling 0.565).
- Hard negatives: 0 false positives in every stratum (UCE: 22 same-lab, 28 same-tissue-only, 14 easy; scCello:
  28 / 35 / 15; Geneformer: 34 same-author, 85 other). Broad keyword rule (37 / 47 / 73 negatives): still 0.
- Ambiguous families (truth undefined): UCE 3/157 called in PUB view, scCello 0/147. The three UCE calls are late
  CELLxGENE deposits of studies that UCE lists as non-CELLxGENE sources (colorectal cancer immune hubs, congenital
  heart disease, dopamine neurons/Parkinson) — i.e. documented members that a date-only rule would have
  mislabelled as negatives.
- Independent recheck (`results/INDEPENDENT_RECHECK.txt`): labels re-derived from evidence columns, all 40
  primary metric rows, and a literal rescoring of 131,271 pairs with the repository matcher all agree.

## Evaluation cohorts (`results/cohort_status.tsv`)

| Cohort | UCE-33L | scCello | Geneformer V1-10M |
|---|---|---|---|
| HIHA | POST-CUTOFF | POST-CUTOFF | POST-CUTOFF |
| AIDA v2 | UNLISTED-AMBIGUOUS: v2 object first published 2025-03-12, but AIDA v1 (b0e547f0…) is LISTED | same | POST-CUTOFF |
| OneK1K | LISTED | LISTED | POST-CUTOFF |
| Atopic Dermatitis Atlas | POST-CUTOFF (keyword-rule caveat) | POST-CUTOFF (caveat) | POST-CUTOFF (caveat) |
| Indonesia PBMC | POST-CUTOFF | POST-CUTOFF | POST-CUTOFF |
| Tabula Sapiens | LISTED at study level (1/35 used objects listed) | same | UNLISTED-AMBIGUOUS |
| Cross-tissue immune atlas | LISTED at study level (1/4 used objects listed) | same | UNLISTED-AMBIGUOUS |
| GI (Nowicki-Osuch 2023) | UNLISTED-AMBIGUOUS (study listed via 7bb64315…; used object not identified here) | same | POST-CUTOFF |
| Ganier skin 2024 | POST-CUTOFF (keyword-rule caveat) | POST-CUTOFF (caveat) | POST-CUTOFF (caveat) |
| Pancreas GSE84133 (Baron 2016) | UNLISTED-AMBIGUOUS | UNLISTED-AMBIGUOUS | LISTED (citation GC004) |

## Limits (apply to every table here)

1. This is study/dataset-level DOCUMENTED corpus membership, not per-cell exposure; which rows a checkpoint
   actually sampled remains UNKNOWN.
2. Strict negatives are time-based ("cannot chronologically be an original deposit"); a new article re-using older
   cells is a residual risk, and preprints not linked by Crossref/bioRxiv are missed by the date rule.
3. Specificity is measured only against chronologically later studies. Contemporaneous-but-unlisted studies are
   the AMBIGUOUS class, where truth is unknown; specificity there is not estimated.
4. Sensitivity is partly registry-coupled: CELLxGENE collection names are often the article title (70/108 UCE
   positives match at the title ceiling) and CELLxGENE author/year metadata are imported from Crossref by DOI.
   The GEO view is the more independent test and is the weaker one (44–62%).
5. Query-field formatting (full family-name author list; no tissue/disease/assay in PUB/GEO views) is a frozen
   design choice; other formattings give other numbers.
6. 0.52/0.78 remain heuristics. This adds operating characteristics for these record types; it does not make the
   score an exposure probability.

## Files

- `PROTOCOL.md`, `PROTOCOL_FREEZE.json`, `PROTOCOL_AMENDMENTS.md`, `RECEIPT.json`
- `scripts/01…07_*.py`, `common.py`, `08_independent_recheck_local.py`; `scripts/matcher_frozen/` (server only)
- `data/INPUT_MANIFEST.json`, `data/NETWORK_LEDGER.tsv`, `data/built/` (query and disclosure records, maps);
  raw API responses are cached on the server under `data/raw/` (36 MB, not mirrored)
- `results/truth_table.tsv` (per-family labels, dates, reasons, strata), `label_counts.json`,
  `geneformer_citation_truth.tsv`, `geo_series_evidence.tsv`
- `results/pair_scores.tsv.gz` (806,854 pairs), `query_calls.tsv` (per query best tier/score)
- `results/metrics_primary.tsv`, `threshold_sweep.tsv`, `roc_points.tsv`, `auc_and_score_distributions.tsv`,
  `score_distribution_plot_data.tsv`, `hard_negative_strata.tsv`, `ambiguous_call_rates.tsv`, `cohort_status.tsv`
- `results/INDEPENDENT_RECHECK.txt`
