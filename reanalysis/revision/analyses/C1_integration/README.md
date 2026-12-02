# Workstream C1: batch-integration metrics on the frozen blood (HIHA, 64,000 cells) and skin (34,000 cells) embeddings

Answers the integration half of reviewer comment R2.2 for ADVS-26-20257. No encoder was rerun: the four stored
embeddings per cohort are scored with scib-metrics 0.5.8 next to an expression PCA, Harmony on every representation,
and scVI on counts. Design and rules: PROTOCOL.md (frozen text in PROTOCOL_v0_frozen.md, sha256 in PROTOCOL.sha256,
2026-11-25T22:33:28Z; amendments A1 and A2 are operational). Operational notes: DEVIATIONS.json (OP1 to OP4).

| Path | Content |
|---|---|
| results/tables/C1_metrics_long.tsv | every metric and aggregate, full cells plus the range over 20 donor resamples |
| results/tables/C1_paired_diff_vs_pca.tsv | difference of each representation from the uncorrected expression PCA |
| results/tables/C1_rank_vs_annotation.tsv | ranks of the five uncorrected representations next to the annotation rank (n = 5, descriptive) |
| results/tables/C1_resample_values_long.tsv | per-resample values |
| results/tables/C1_representation_fits.tsv | Harmony and scVI fit records |
| results/tables/C1_E2_silhouette_kernel_validation.tsv | validation of the replaced silhouette distance kernel |
| results/tables/C1_summary_print.txt | human-readable summary of all of the above |
| results/alignment/ | proof that embeddings, counts and metadata refer to the same ordered cells |
| RECEIPT.json | unit inventory and file hashes |

Limits: resamples reuse representations fitted on all cells; 20 leave-25%-of-donors-out subsets give a descriptive range,
not a confidence interval; batch is nested in donor and age group (HIHA) and donor is confounded with disease (skin), so
a higher batch-mixing score is not unconditionally better; the rank comparison with annotation has five points.

Lead recheck (2026-11-29, ../lead_recheck/lead_recheck_c1.py): all primary aggregates recomputed from the raw metrics
(maximum difference 6e-7); silhouette_label recomputed with scikit-learn for two skin representations (equal to six
decimals); raw principal-component regression R2 recomputed for skin PCA (0.0798, equal).
