# Workstream E2b — 50 principal components of the encoder embeddings (post hoc, lead)

Symmetric counterpart of E2's representation factor (R2.6, R2.3). POST HOC: decided after the E2 result was seen.
Protocol `PROTOCOL.md` sha256 d0ebba8a049210b190c484ab4209c299a8a0c6b0113b44c4de23f00c31680ce3, recorded
2026-11-29T10:35:10Z before any fit. No deviation. 48 fits (3 cohorts x 4 encoders x 4 donor folds), all converged.
Scoring gate passed: stored fine-label macro recall of the published expression cell and of the four full-embedding
probes reproduced from stored predictions in all three cohorts (see `results/e2b_status_<cohort>.json`).
Server: `revision/E2b_embedding_pcs/`. Script: `scripts/e2b_run.py`. Tables: `results/e2b_contrasts_<cohort>.tsv`
(paired by donor, 95 % percentile interval of 5,000 donor resamples, seed 20261129; intervals are the independent
resamples, not the stored weights, so they differ from E2's in the second decimal), `results/e2b_per_donor_<cohort>.tsv`.

Fine-label macro recall per donor, percentage points. "PC" = standardized embedding -> 50 PCs -> standardized -> same probe.

| Cohort | Encoder | full embedding | 50 PCs | PC minus full | PC minus expression (log1p CP10K, 5,000 genes, 50 PCs) |
|---|---|---|---|---|---|
| blood | Geneformer | 54.81 | 52.30 | -2.51 (-3.48, -1.54) | -22.84 (-23.86, -21.84) |
| blood | scGPT | 48.57 | 45.45 | -3.12 (-4.05, -2.19) | -29.69 (-30.84, -28.54) |
| blood | UCE 4-layer | 64.28 | 68.08 | +3.80 (2.86, 4.76) | -7.06 (-7.98, -6.10) |
| blood | UCE 33-layer | 66.20 | 71.53 | +5.33 (4.44, 6.19) | -3.61 (-4.50, -2.70) |
| skin | Geneformer | 50.56 | 48.50 | -2.06 (-3.00, -1.16) | -14.05 (-15.14, -12.85) |
| skin | scGPT | 50.99 | 50.74 | -0.25 (-1.48, 1.03) | -11.81 (-13.18, -10.35) |
| skin | UCE 4-layer | 58.22 | 57.90 | -0.31 (-1.48, 0.79) | -4.65 (-5.52, -3.58) |
| skin | UCE 33-layer | 56.42 | 59.74 | +3.32 (1.60, 5.05) | -2.81 (-3.96, -1.52) |
| lung | Geneformer | 68.79 | 64.74 | -4.05 (-5.75, -2.28) | -12.77 (-14.88, -10.71) |
| lung | scGPT | 71.10 | 70.85 | -0.24 (-1.43, 0.94) | -6.66 (-8.86, -4.42) |
| lung | UCE 4-layer | 77.91 | 76.16 | -1.74 (-3.87, 0.19) | -1.34 (-3.39, 0.70) |
| lung | UCE 33-layer | 77.02 | 77.06 | +0.04 (-1.49, 1.67) | -0.45 (-1.84, 0.94) |

Accuracy falls with the reduction for every encoder in every cohort (blood -3.3 to -11.3, skin -3.6 to -8.7,
lung -1.8 to -6.4), as it does for the expression baseline.

Reading. The reduction raises macro recall for UCE in blood (and UCE 33-layer in skin) as it does for expression, and
lowers it for Geneformer and scGPT. With the same reduction on both sides, UCE 33-layer in blood is above the
1,000-gene expression baseline (+4.44; 3.48, 5.40) and below the 5,000-gene one (-3.61; -4.50, -2.70). The blood
sign therefore turns on the size of the gene panel given to the baseline, not on the reduction alone. Geneformer and
scGPT are below every expression cell under either treatment in all three cohorts.

Independent re-implementation of three blood E2 cells (different code, LAPACK SVD instead of covariance
eigendecomposition): `revision/lead_recheck/lead_recheck_e2.py`, `e2_recheck/lead_recheck_e2_blood.json` —
(R1000, G) 60.62 / 75.74 (E2 60.61 / 75.68); (R1000, Ps) 66.97 / 66.87 (67.09 / 66.89); (R5000, Ps) 75.05 / 76.67
(75.14 / 76.65), macro recall / accuracy. Pooled label recall by label-frequency tertile, (R1000, G) vs (R1000, Ps):
rare 41.4 vs 60.5, middle 57.1 vs 73.0, common 73.7 vs 68.6.
