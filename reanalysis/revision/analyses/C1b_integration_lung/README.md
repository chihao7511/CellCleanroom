# Workstream C1b: batch-integration metrics on the frozen lung embeddings (HLCA core, Banovich_Kropski_2020, 27 donors x 1,000 cells)

Third cohort for the integration half of reviewer comment R2.2 (ADVS-26-20257). The C1 protocol (blood, skin) is applied
unchanged to the lung cohort of workstream D. No encoder was rerun: the four stored lung embeddings are scored with
scib-metrics 0.5.8 next to an expression PCA, Harmony on every representation, and scVI on counts.
Design and rules: `PROTOCOL.md` (sha256 and UTC time in `PROTOCOL.sha256`, recorded before any lung fit or metric; never
edited). Changes after hashing: `AMENDMENTS.md` (absent = none). Operational notes and inherited decisions: `DEVIATIONS.json`.

| Path | Content |
|---|---|
| `results/tables/C1b_metrics_long.tsv` | every metric and aggregate, full cells plus the range over 20 donor resamples |
| `results/tables/C1b_paired_diff_vs_pca.tsv` | difference of each representation from the uncorrected expression PCA |
| `results/tables/C1b_rank_vs_annotation.tsv` | ranks of the five uncorrected representations next to the lung annotation rank (n = 5, descriptive) |
| `results/tables/C1b_resample_values_long.tsv` | per-resample values |
| `results/tables/C1b_representation_fits.tsv` | PCA, Harmony and scVI fit records |
| `results/tables/C1b_E2_silhouette_kernel_validation.tsv` | validation of the replaced silhouette distance kernel on lung |
| `results/tables/C1b_pattern_check_three_cohorts.tsv` | the three cross-cohort statements (PROTOCOL.md section 9) in blood, skin (C1 tables) and lung, one fixed rule |
| `results/tables/C1b_unit_runtime.tsv`, `C1b_metric_failures.tsv` | runtimes; failed or NaN metrics |
| `results/tables/C1b_summary_print.txt` | human-readable summary of all of the above |
| `results/alignment/` | proof that embeddings, counts and assignments are the same ordered cells; batch-key nesting and confounding; donor table |
| `results/validation/` | E2 validation records |
| `results/units/lung/{full,rs01..rs20}/` | one JSON per metric unit (server only) |
| `reps/lung/` | fitted representations (`.npy`, server only) and their fit records (`.json`) |
| `RECEIPT.json` | inputs with sha256, versions, unit inventory, runtimes, failures, output hashes |
| `logs/` | driver log, task journal, one log per task, finalisation log |

## Scripts
Byte-identical to C1: `03_build_pca.py`, `04_harmony.py`, `06_validate_E2.py`, `07_metrics_unit.py`, `c1_fast_silhouette.py`.
Adapted copies (paths, keys, names): `c1_common.py`, `02_alignment_proof.py`, `05_scvi.py`, `08_assemble.py`, `09_receipt.py`,
`10_run_cohort.py` (PCA task on one CPU), `11_print_summary.py`, `12_finalize.sh`, `poll.sh`.
New: `02b_batch_key_nesting.py`, `13_pattern_check.py`, `run_all.sh`, `00_selftest_bookkeeping_synthetic.*`.
`RECEIPT.json` (`scripts_vs_C1_template`) records this file by file.

## How to pick up if the job stopped
`bash scripts/poll.sh` prints the state. The run is one detached launcher,
`setsid nohup bash scripts/run_all.sh <lo-hi> > logs/run_all.out 2>&1 < /dev/null &` (at most 8 CPUs, one pinned CPU per
worker, single-threaded libraries, 3 threads per scVI fit). It refuses to start while another invocation or any of its
units is alive (file lock), skips finished outputs, and runs `scripts/12_finalize.sh` itself when the driver ends
(`logs/RUN_ALL_DONE.jsonl`). Finalisation alone: `bash scripts/12_finalize.sh <cpu>` (bookkeeping, no metric recomputed).

## Limits
Resamples reuse representations fitted on all cells; 20 leave-25%-of-donors-out subsets (7 of 27 donors left out) give a
descriptive range, not a confidence interval. "Batch" in this cohort is the donor: there is no processing batch above
it, and donor is completely confounded with sex, smoking status, age and assay chemistry, so a higher batch-mixing score
is not unconditionally better. The secondary batch key (`sample`) equals the donor for 26 of 27 donors and is a
near-replicate, not an independent analysis. The fine label key has 10 levels below 10 cells (2 single cells), which
limits `isolated_labels`. The rank comparison with annotation has five points. The aggregates are a convention.

## Outcome

Run: 2026-11-29, 08:13 to 12:13 UTC, one unattended launch on 8 pinned CPUs; 34 of 34 full-cell units and 220 of 220
resample units present, no failed task, no failed or NaN metric; 10 of 10 Harmony fits converged (3 to 5 iterations),
both scVI fits ran the default 296 epochs; E2 kernel validation passed for the five uncorrected lung representations
(largest per-cell difference 1.1e-6, threshold 1e-4). PROTOCOL.md unchanged since hashing; additions in `AMENDMENTS.md`.

Primary keys (batch = `donor_id`, label = `fine_label`): full-cell value [resample median; 2.5-97.5 percentile range of
20 leave-7-of-27-donors-out subsets]. Aggregates are the scib-metrics convention (Total = 0.4 Batch + 0.6 Bio).

| Representation | Batch | Bio | Total |
|---|---|---|---|
| Expression PCA | 0.442 [0.441; 0.436-0.451] | 0.714 [0.711; 0.696-0.728] | 0.605 [0.604; 0.594-0.613] |
| Geneformer V1 | 0.402 [0.404; 0.388-0.416] | 0.639 [0.635; 0.624-0.646] | 0.544 [0.543; 0.536-0.552] |
| scGPT CP | 0.479 [0.486; 0.469-0.500] | 0.684 [0.678; 0.659-0.699] | 0.602 [0.603; 0.586-0.617] |
| UCE 4-layer | 0.470 [0.477; 0.460-0.494] | 0.737 [0.726; 0.712-0.738] | 0.630 [0.625; 0.613-0.638] |
| UCE 33-layer | 0.456 [0.468; 0.448-0.482] | 0.731 [0.721; 0.711-0.737] | 0.621 [0.621; 0.609-0.634] |
| Expression PCA + Harmony | 0.551 [0.554; 0.535-0.571] | 0.682 [0.680; 0.660-0.696] | 0.629 [0.629; 0.615-0.640] |
| Geneformer V1 + Harmony | 0.562 [0.570; 0.551-0.577] | 0.626 [0.611; 0.590-0.629] | 0.601 [0.593; 0.581-0.607] |
| scGPT CP + Harmony | 0.631 [0.637; 0.626-0.644] | 0.680 [0.668; 0.656-0.685] | 0.660 [0.654; 0.646-0.666] |
| UCE 4-layer + Harmony | 0.604 [0.609; 0.595-0.623] | 0.705 [0.696; 0.681-0.717] | 0.665 [0.659; 0.650-0.677] |
| UCE 33-layer + Harmony | 0.595 [0.601; 0.592-0.610] | 0.694 [0.683; 0.677-0.700] | 0.654 [0.650; 0.645-0.660] |
| scVI on counts | 0.545 [0.552; 0.539-0.571] | 0.744 [0.718; 0.698-0.742] | 0.664 [0.653; 0.636-0.670] |

Paired difference in Total from the uncorrected expression PCA, full cells [resample median; range], resamples with a
positive difference: Geneformer -0.061 [-0.062; -0.067 to -0.049], 0/20; scGPT -0.003 [-0.002; -0.016 to +0.014], 7/20;
UCE-4L +0.025 [+0.020; +0.011 to +0.035], 20/20; UCE-33L +0.016 [+0.017; +0.003 to +0.029], 20/20; PCA + Harmony +0.024
[+0.026; +0.009 to +0.039], 20/20; Geneformer + Harmony -0.005 [-0.007; -0.027 to +0.004], 4/20; scGPT + Harmony +0.055
[+0.053; +0.039 to +0.062], 20/20; UCE-4L + Harmony +0.059 [+0.059; +0.045 to +0.072], 20/20; UCE-33L + Harmony +0.049
[+0.049; +0.036 to +0.057], 20/20; scVI +0.059 [+0.049; +0.036 to +0.066], 20/20. Batch and Bio differences are in
`C1b_paired_diff_vs_pca.tsv` and in the summary print.

The three statements read from blood and skin in C1, by the rule fixed in PROTOCOL.md section 9 (Total, primary keys):
- A, "uncorrected Geneformer and scGPT below PCA": holds for Geneformer (-0.061, 0 of 20 resamples positive). It does
  **not** hold for scGPT (-0.003, 7 positive and 13 negative: no clear difference); scGPT is higher than PCA in Batch
  (+0.037, 20/20) and lower in Bio (-0.030, 0/20).
- B, "UCE about equal to PCA and scVI": holds by the 0.05 tolerance, with a consistent order inside it: both UCE
  checkpoints are above PCA in all 20 resamples (+0.025, +0.016) and below scVI in all 20 (-0.034, -0.043).
- C, "Harmony on PCA above every uncorrected encoder embedding": holds against Geneformer (+0.085, 20/20), scGPT
  (+0.027, 20/20) and, narrowly, UCE-33L (+0.008, 18/20); it does **not** hold against UCE-4L (-0.001, 12/20).
So in lung only statement B holds in full; A and C hold for some comparisons only. Blood and skin return "holds" for
all three under the same rule (`C1b_pattern_check_three_cohorts.tsv`).

Dependence on the aggregate convention (full cells, primary keys). Harmony on PCA lowers Bio (-0.033, 0/20) and gains
in Batch (+0.109), of which PCR comparison contributes most. Without PCR comparison (S3) PCA + Harmony (0.647) is no
longer above uncorrected PCA (0.650), UCE-4L (0.665) or UCE-33L (0.649). With min-max scaling (S4) it is 0.439, below
uncorrected PCA (0.566), scGPT (0.491), UCE-33L (0.653) and UCE-4L (0.740). Harmony applied to Geneformer and scGPT
removes the linear donor variance (PCR R2 0.002) while local mixing does not improve (Geneformer: iLISI 0.066 -> 0.031,
kBET 0.424 -> 0.288), so their Batch gain comes from PCR comparison alone.

Rank comparison with the lung annotation ranks (five uncorrected representations, n = 5, descriptive): Total and Bio
order the representations exactly as fine-label annotation does (UCE-4L, UCE-33L, expression, scGPT, Geneformer;
Spearman rho 1.00); Batch does not (scGPT first, rho 0.40).

Secondary keys. With `sample` as batch key the primary Batch, Bio and Total aggregates differ from the donor-key values
by at most 0.013 (raw metrics by at most 0.041), as expected from the nesting (26 of 27 donors have one sample); it is a
near-replicate, not independent evidence. With the coarse label key scGPT is above PCA in Total (0.644 vs 0.627);
Geneformer stays lowest (0.564); PCA + Harmony is 0.663, scVI 0.681, UCE 0.646 and 0.643.

Recheck (`results/validation/RECHECK_lung.json`): 132 full-cell and 660 resample aggregates rebuilt from the unit
files (largest difference from the tables 5e-7, rounding of the stored tables); silhouette_label recomputed with
scikit-learn for the expression PCA and scVI (differences 2e-8 and 3e-8); raw PCR R2 of donor recomputed with numpy
for the expression PCA (0.193088, difference 4e-8); every resample unit has 20 donors, 20,000 cells and the seeded
left-out donors.
