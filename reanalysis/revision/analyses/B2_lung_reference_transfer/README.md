# B2 — lung multi-reference transfer (reviewer comment R2.7)

Seven lung-parenchyma training references from the HLCA, one fixed query study (Banovich_Kropski_2020, 37 donors). Expression classifiers only (normalize, 2,000 variable genes, 50-component PCA, logistic regression), same recipe as the blood two-reference analysis. No figures.

Read in this order:

1. `PROTOCOL.md` — design, rules, adaptations. Frozen before any fit: sha256 and UTC time in `FREEZE.json`.
2. `results/RESULTS.md` — all result tables in readable form.
3. `RECEIPT.json` — hashes of every file, timeline, software, replay status.

## What is where

| Path | Content |
|---|---|
| `results/COUNT_EVIDENCE.json`, `results/COUNT_EVIDENCE_Meyer_2021_raw_vs_soupX_by_donor.tsv` | raw-count tests per study; Meyer_2021 raw vs soupX layer |
| `results/gene_detection_by_study.tsv.gz`, `results/shared_features.tsv.gz` | per-gene detection per study; the 15,777-gene shared axis |
| `results/population_ledger.tsv`, `results/donor_selection.tsv`, `results/donor_quotas.tsv` | eligible populations, donor hash ranks and selection, per-donor quotas |
| `results/panels/PANELS.json` + manifests | 28 reference panels and 2 query manifests with sha256, label counts, donor support, matched targets, strict-feasibility flag |
| `results/attempt1_strict_transport_only/` | first selection under the unrelaxed blood transport rule (3 matched panels infeasible); kept as record |
| `results/INPUTS.json` | selected-count files and gene axis hashes |
| `results/fits/*.json`, `results/RUN_COMPLETE.json` | one record per fit (iterations, training label counts, selected-gene hash, prediction hashes) |
| `results/predictions/` (server only) | per-cell predictions on the query and on the rotating targets |
| `results/scores/metrics_long.tsv` | long table: every metric, per-label values, baselines, intervals |
| `results/scores/confusion_long.tsv` | confusion counts |
| `results/scores/pairwise_contrasts.tsv` | every reference pair: differences with intervals, native, matched, and matched minus native |
| `results/scores/collection_summaries.tsv` | spread, order changes, transferred-vs-manual; for all references and for the strict-feasible subset |
| `results/scores/transfer_matrix_*.tsv` | study × study transfer (native classifiers; rotating targets are 1,800-cell panels) |
| `results/scores/query_donor_accuracy.tsv` | accuracy per query donor with the donor's assay |
| `results/scores/INDEPENDENT_REPLAY.json` | separate-process recomputation of metrics, contrasts and intervals |
| `results/selftest_random/` | scorer self-test on random label draws made before the freeze; numbers are meaningless |
| `scripts/`, `logs/` | numbered in execution order |
| `data/` (server only) | cached raw counts of eligible cells and the selected count matrices |

## Reading the tables

- `T` / `transferred`: Meyer_2021 and Schiller_2021 labels are kNN transfers from the HLCA core. `M` / `manual`: consensus labels of the core.
- `small 3-donor`: Krasnow_2020 and Meyer_2019, used only in sensitivity collection (b).
- `relaxed` / `strict_blood_transport_feasible = False`: the label-matched panel could not keep the per-donor totals of the native panel; label totals are still exact.
- All intervals resample the 37 query donors with predictions fixed. They do not include refitting, the choice of reference donors or cells, or annotation uncertainty.
- All labels come from one harmonized HLCA annotation, built on an embedding that included the query study.

## Post hoc amendment A1 (robustness to the panel draw)

Added after the primary results were seen; it does not change them. Rules: `PROTOCOL_AMENDMENTS.md` (hash and time in `results/robustness_A1/AMENDMENT_FREEZE.json`, recorded before any A1 fit). Read `results/robustness_A1/A1_SUMMARY.md` first.

| Path | Content |
|---|---|
| `results/robustness_A1/A1_SUMMARY.md` | all A1 tables in readable form |
| `results/robustness_A1/A1_draw_metrics.tsv` | every A1 fit: accuracy, macro recall, per-label recall |
| `results/robustness_A1/A1_panel_label_counts.tsv` | label counts, donor support, donors and per-donor cells of every A1 panel |
| `results/robustness_A1/A1ab_summary_by_reference.tsv`, `A1ab_spread.tsv`, `A1ab_pair_order.tsv`, `A1a_native_vs_matched_reordering.tsv` | A1a (20 cell redraws) and A1b (10 donor redraws) summaries |
| `results/robustness_A1/A1c_capped_vs_primary.tsv` | A1c: native panels capped at 2,000 cells per donor against the primary 1,800-cell panels |
| `results/robustness_A1/A1_primary_replication_check.tsv` | the A1 code path reproduces the ten primary L8 fits cell for cell |
| `results/robustness_A1/predictions/` (server only) | predicted label codes of every A1 fit |
