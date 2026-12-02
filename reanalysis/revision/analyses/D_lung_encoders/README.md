# Workstream D — lung (HLCA core, Banovich_Kropski_2020): expression vs four frozen encoders

Third matched tissue for ADVS-26-20257 (R1.1, R2.4; descriptive link to R2.1). Same cells,
labels and folds for an expression baseline and Geneformer V1-10M (final layer primary,
penultimate layer secondary), scGPT CP, UCE 4-layer and UCE 33-layer. Design, rules and
stop conditions are in `PROTOCOL.md` (hashed in `PROTOCOL.sha256.json` before any lung
fit, forward pass or prediction). Changes after hashing, if any, are in `AMENDMENTS.md`.

Server root: `/path/to/cellcleanroom_work/work/revision/D_lung_encoders`
Local mirror (small files only): `revision_local/D_lung_encoders`

## Where things are

| Path | Content |
|---|---|
| `STATUS.json` | live machine-readable state of every stage (rewritten by the drivers) |
| `RECEIPT.json` / `RECEIPT_<utc>.json` | final inventory: stage results, per-encoder receipts, main numbers, SHA-256 of deliverables |
| `results/count_evidence/COUNT_EVIDENCE.json` | raw-count gate: every stored raw/X value of the study checked; documentary evidence |
| `data/lung/` | `assignments.csv` (ordered cells, donors, labels, folds), `cell_ids.*`, `SELECTION.json`, `lung_counts.h5ad` (server only), `lung_receipt.json`, `MATERIALIZED.json` |
| `results/selection/` | donor table, label counts per level / fold / donor |
| `data/gate/`, `results/equivalence_gate/<attempt>/` | 64-cell skin gate input; `equivalence_gate.tsv`, `GATE.json` |
| `results/selftest_skin/` | probe and scoring code reproduced on stored skin fits / summary |
| `runs/gate_<model>/`, `runs/lung_<model>/` | encoder jobs: `batch_store/` (immutable per-batch outputs), `invocations/<id>/` (STARTED, COMPLETE or FAILED, embeddings, work files), `RECEIPT_<id>.json`, `EXIT_<id>.json`, `VERIFIED.json`, `STATUS.json` |
| `results/probes/` | `CONFIG.json`, `fits/<representation>/<split><fold>/<level>/` (predictions, parameters, decisions, COMPLETE), `COMPLETE.json` |
| `results/tables/` | `annotation_results_long.tsv` (plot-ready long format), `annotation_summary_wide.tsv` (same columns as the skin extract), `paired_contrasts_long.tsv`, `per_donor_scores.tsv`, `per_label_pooled_recall.tsv`, `fit_inventory.tsv`, `summary.json`, `donor_weights.npz`, `MAIN_NUMBERS_donor_heldout_all_query.tsv` |
| `results/coverage/` | dictionary-level input coverage per model |
| `results/provenance/` | study-level documented provenance status; identifier containment in the HLCA full object |
| `logs/` | one log per step / invocation |
| `scripts/` | all code (below) |

## Scripts

| Script | Role |
|---|---|
| `common.py` | paths, hashing, eligibility rule |
| `01_count_evidence.py` | raw-count gate; caches the study's raw/X rows |
| `02_select_cohort.py` | metadata-only selection, labels, folds |
| `03_materialize_counts.py` | writes `lung_counts.h5ad` + receipt; independent replay from the source file |
| `04_make_gate_input.py` | first 64 cells of the verified skin master counts |
| `run_encoder_d.py` | thin encoder wrapper: pinned kernels of `external_inference_v1/run_inference.py`, byte-identical `adapters.py` / `batch_store.py` of the skin run; no skin GO/authority files |
| `05_gate_compare.py` | gate comparison against stored skin embeddings |
| `pipeline_encoders.py`, `launch_encoders.sh` | detached serial encoder driver (`gate` or `lung`) |
| `probe_kernels.py` | pinned probe/scoring functions loaded from the skin/HIHA code by SHA-256 |
| `run_probes.py` | one fold task (both label levels) |
| `score.py` | out-of-fold assembly, endpoints, donor resampling, tables |
| `06_selftest_skin.py` | reproduces stored skin fits and the stored skin summary with the code above |
| `pipeline_probes.py`, `launch_probes.sh` | detached probe scheduler (<= 4 workers x 2 threads), then scoring |
| `07_coverage.py` | dictionary-level input coverage |
| `08_provenance_status.py` | provenance status table (runs on the local mirror) |
| `09_finalize.py` | `RECEIPT.json` and the main-number table |
| `status.py` | assembles `STATUS.json` |

## How to pick up if a job stopped

1. Read `STATUS.json` (`stages`, `parts.encoders_lung`, `parts.probes`) and the newest file in `logs/`.
2. Nothing is ever overwritten: a failed encoder invocation leaves `invocations/<id>/FAILED.json`
   and its log; a failed fit leaves a `<level>.failed-<id>` folder.
3. Encoders: `bash scripts/launch_encoders.sh lung` — verified models are skipped, an incomplete
   model resumes at batch level from `batch_store/` in a new invocation folder (committed batches are
   replayed with RNG-state and input-hash checks, never recomputed). One encoder at a time, 8 threads.
4. Probes: `bash scripts/launch_probes.sh` — completed fits are never refitted; representations whose
   embedding is not yet verified are waited for; scoring runs once all 48 fold tasks are complete.
5. Finalise: `<venv-geneformer python> -B scripts/09_finalize.py`.
Interpreters: the frozen project environments are executed read-only through
`/path/to/cellcleanroom_work/<venv>/bin/python`; caches go to `cache/`.

## Boundaries

- Per-cell membership of this cohort in any model's training data is unknown; the provenance
  status is study/dataset-level documentation only and supports no causal statement.
- Counts are the CELLxGENE HLCA core `raw/X` values (27,402 retained genes); library totals are
  totals over retained genes.
- Coarse labels use HLCA `ann_level_3`; for the lineages that the HLCA annotates only down to level 2
  the level-2 label is carried forward as `L2:<label>` (protocol section 4).

## Outcome (2026-11-26; details in `RECEIPT.json` and `results/tables/`)

Cohort: 27 donors x 1,000 cells = 27,000 cells; 27 coarse labels (24 native level-3 labels plus
3 carried-forward level-2 labels, 121 cells) and 57 fine labels; donor folds 7/7/7/6.
All four encoders passed the 64-cell equivalence gate bit for bit; all four lung jobs were
independently verified; 96 of 96 fits converged.

Donor-held-out, all 27,000 queries, 27 donors; macro recall = equal-donor macro recall with the
conditional 95 % percentile interval; contrast = representation minus expression (paired).

| Representation | Coarse accuracy | Coarse macro recall | Coarse contrast | Fine accuracy | Fine macro recall | Fine contrast |
|---|---|---|---|---|---|---|
| Expression | 0.940 | 0.860 (0.835, 0.885) | — | 0.869 | 0.767 (0.746, 0.788) | — |
| Geneformer V1-10M, final layer | 0.909 | 0.811 (0.788, 0.834) | -0.049 (-0.062, -0.035) | 0.820 | 0.688 (0.667, 0.708) | -0.079 (-0.098, -0.060) |
| scGPT CP | 0.922 | 0.842 (0.817, 0.867) | -0.018 (-0.035, -0.002) | 0.834 | 0.711 (0.687, 0.736) | -0.056 (-0.073, -0.039) |
| UCE 4-layer | 0.942 | 0.872 (0.851, 0.892) | +0.011 (-0.005, +0.030) | 0.872 | 0.779 (0.757, 0.802) | +0.012 (-0.002, +0.027) |
| UCE 33-layer | 0.938 | 0.869 (0.847, 0.892) | +0.009 (-0.009, +0.027) | 0.863 | 0.770 (0.746, 0.795) | +0.003 (-0.015, +0.022) |
| Geneformer penultimate layer (secondary) | 0.877 | 0.757 (0.728, 0.787) | -0.103 (-0.122, -0.086) | 0.768 | 0.603 (0.576, 0.630) | -0.163 (-0.181, -0.146) |

Six fine-label queries (none at the coarse level) had no training support under donor hold-out and
stay in the denominator. Changes and additions after the protocol hash are in `AMENDMENTS.md`.
A kill-and-resume test of the wrapper is in `results/equivalence_gate/RESUME_TEST.json`.
