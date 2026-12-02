# Workstream E2 — factorial of the expression baseline and gene coverage in the three matched cohorts

For ADVS-26-20257, reviewer items R2.6 (separate normalization, gene selection and input representation) and
R2.3 (model representation vs gene coverage vs preprocessing). Blood (HIHA, 64 donors, 64,000 cells, 71 fine
labels), skin (17 donors, 34,000 cells, 86 fine labels), lung (27 donors, 27,000 cells, 57 fine labels); donor
hold-out, same cells, labels and folds as the stored runs. No encoder forward pass was run; no existing fit,
embedding or download was touched.

Design, definitions and gates: `PROTOCOL.md` (sha256 `ba5a6347fc1b5ce226bc9c4396479199d297e7e9c83bcafdd77a0b5e350779d9`,
recorded 2026-11-29T08:35:56Z in `PROTOCOL.sha256.json`, before any fit on study data). Changes and technical
notes after hashing: `AMENDMENTS.md`.

Server root: `/path/to/cellcleanroom_work/work/revision/E2_expression_factorial`
Local mirror (small files): `revision_local/E2_expression_factorial`

All numbers below are percentage points; intervals are 95 % percentile intervals over the 5,000 stored donor
resamples of each cohort, conditional on the fitted probes. Primary endpoint: fine-label macro recall averaged per
test donor.

## 1. Design that was run

4 normalizations (`raw`, `cp10k`, `log1p_raw`, `log1p_cp10k`) x 4 gene selections (top 1,000 or 5,000 genes by
raw-count variance `R` or by variance of log-normalized values `L`, training fold only) x 2 representations
(`G` standardized genes; `Ps` 50 principal components of the standardized genes) = 32 primary cells per cohort,
plus 16 supplementary cells `Pu` (50 PCs of unscaled genes). Published cell: (`log1p_cp10k`, `R1000`, `G`).
Same class-balanced logistic regression everywhere. 1,620 fits (1,344 grid, 52 single-thread duplicates of the
anchor fits, 224 vocabulary-restricted refits); all converged; 7.3 CPU-hours of fitting, 1.6 h wall on 8 cores.

## 2. Gates (all passed, evaluated once, before the grid)

| Cohort | Fits compared with stored fits | Predictions identical | Coefficients bitwise identical | Stored endpoints reproduced |
|---|---|---|---|---|
| blood | 12 (published cell, 3 label levels x 4 folds) | 12 of 12 (0 of 192,000 predictions differ) | 12 of 12 | yes (max. difference 1e-16) |
| skin | 32 (published cell + the 3 further cells of the earlier two-factor experiment, 2 levels x 4 folds) | 32 of 32 | 32 of 32 | yes; the earlier contrasts are reproduced: log transform +5.57 (4.79, 6.36), interaction -1.44 (-2.66, -0.16) |
| lung | 8 | 8 of 8 | 8 of 8 | yes |

Files: `results/gate/GATE_<cohort>.json`. The recomputed encoder-minus-expression contrasts at the published cell
equal the stored ones in all 56 cases (`results/tables/encoder_reference.tsv`).

## 3. Part 1 — fine-label macro recall

Published cell: blood 60.61 (59.55, 61.64), skin 62.05 (59.62, 64.40), lung 76.69 (74.64, 78.81).

### Main effects (averaged over all other factors of the 32 primary cells)

| Effect | blood | skin | lung |
|---|---|---|---|
| library-size scaling (CP10K vs none) | +0.29 (+0.07, +0.53) | +0.53 (+0.01, +1.10) | +1.10 (+0.54, +1.69) |
| log1p (yes vs no) | +1.52 (+1.26, +1.78) | +4.02 (+3.29, +4.73) | +1.35 (+0.62, +2.03) |
| selection criterion (log-normalized vs raw-count variance) | -2.40 (-2.70, -2.12) | -2.62 (-2.97, -2.30) | -2.68 (-3.27, -2.09) |
| panel size (5,000 vs 1,000) | +3.97 (+3.47, +4.48) | +1.41 (+0.76, +2.05) | +1.79 (+0.82, +2.83) |
| representation (50 PCs vs standardized genes) | +9.30 (+8.62, +9.99) | +0.88 (-0.01, +1.74) | +0.46 (-0.61, +1.60) |
| `log1p_cp10k` minus `raw` | +1.82 (+1.45, +2.18) | +4.55 (+3.59, +5.55) | +2.45 (+1.44, +3.45) |
| `log1p_cp10k` minus `cp10k` | +1.22 (+0.88, +1.54) | +3.42 (+2.88, +3.96) | +0.17 (-0.53, +0.90) |
| `log1p_cp10k` minus `log1p_raw` | -0.01 (-0.24, +0.21) | -0.07 (-0.52, +0.39) | -0.09 (-0.60, +0.40) |
| `L1000` minus `R1000` | -2.10 (-2.55, -1.67) | -3.42 (-4.01, -2.83) | -3.17 (-4.01, -2.38) |
| `R5000` minus `R1000` | +4.27 (+3.68, +4.85) | +0.61 (-0.14, +1.40) | +1.31 (+0.45, +2.23) |

### Simple effects at the published cell (one factor changed)

| Change | blood | skin | lung |
|---|---|---|---|
| published minus `raw` | +0.74 (+0.08, +1.41) | +4.38 (+3.06, +5.82) | +3.59 (+2.15, +5.06) |
| published minus `cp10k` (= log transform) | +1.34 (+0.64, +2.05) | +5.57 (+4.79, +6.36) | +1.60 (+0.25, +2.96) |
| published minus `log1p_raw` | +0.05 (-0.37, +0.46) | -0.13 (-0.80, +0.46) | -0.76 (-1.67, +0.20) |
| `L1000` minus published | -2.33 (-3.21, -1.46) | -3.74 (-4.62, -2.89) | -2.83 (-4.02, -1.57) |
| `R5000` minus published | +1.54 (+0.54, +2.49) | -0.81 (-2.25, +0.55) | +0.70 (-0.54, +1.95) |
| `Ps` minus published | +6.47 (+5.41, +7.51) | -0.40 (-1.56, +0.80) | -0.34 (-2.01, +1.26) |

### Interactions

Largest two-way terms (difference of differences, averaged over the remaining sub-factors):
panel size x representation +5.62 (+4.86, +6.40) blood, +1.66 (+0.96, +2.37) skin, +1.82 (+0.60, +3.00) lung
(the gain from 50 PCs is larger with 5,000 genes); scaling x log1p -0.61 (-0.98, -0.25) blood, -1.20 (-2.00, -0.47)
skin, -2.38 (-3.12, -1.63) lung (scaling and log transform substitute for each other); criterion x size
-0.60 (-1.14, -0.08) blood, +1.59 (+0.78, +2.42) skin, +0.97 (+0.14, +1.85) lung.
The interaction of the earlier skin experiment (log x selection criterion at 1,000 genes, standardized genes) is
-0.44 (-1.35, +0.46) blood, -1.44 (-2.66, -0.16) skin, -0.73 (-2.27, +0.83) lung.
All 15 two-way and 9 three-way contrasts against the published levels and all 31 effects of the 2^5 decomposition
are in `results/tables/effects_long.tsv`. Of the nine three-way contrasts per cohort, the interval excludes 0 in
1 (blood), 3 (skin), 0 (lung).

### Share of the variance between the 32 cell means

| Term | blood | skin | lung |
|---|---|---|---|
| normalization | 2.1 % (1.5, 2.9) | 57.5 % (46.0, 64.0) | 23.7 % (12.9, 33.4) |
| gene selection | 18.1 % (14.5, 22.1) | 32.4 % (25.6, 39.8) | 56.6 % (40.3, 64.7) |
| representation | 72.5 % (67.7, 76.4) | 2.7 % (0.0, 9.6) | 1.1 % (0.0, 11.3) |
| normalization x selection | 0.5 % (0.3, 0.7) | 2.8 % (1.9, 5.4) | 6.3 % (3.5, 12.9) |
| normalization x representation | 0.1 % (0.0, 0.3) | 1.2 % (0.5, 3.0) | 4.6 % (1.3, 11.1) |
| selection x representation | 6.7 % (5.0, 8.7) | 2.4 % (0.8, 5.6) | 6.2 % (1.9, 13.6) |
| three-way | 0.1 % (0.1, 0.3) | 0.9 % (0.6, 2.7) | 1.5 % (1.0, 5.5) |
| SD of the 32 cell means | 5.47 (5.19, 5.77) | 2.70 (2.41, 3.11) | 2.17 (1.87, 2.68) |

Shares of small terms are biased upward by sampling noise.

### Range across the design

| Cohort | Best primary cell | Worst primary cell | Range, 32 cells | Range, all 48 | Published: rank, distance to best |
|---|---|---|---|---|---|
| blood | `log1p_cp10k`, `R5000`, `Ps` 75.14 | `raw`, `L1000`, `G` 57.26 | 17.88 (17.04, 19.04) | 26.48 (25.56, 27.62) | 20 of 32; -14.53 (-15.56, -13.52) |
| skin | `log1p_raw`, `R5000`, `Ps` 62.99 | `raw`, `L1000`, `G` 52.82 | 10.17 (8.84, 11.86) | 16.35 (15.00, 18.24) | 4 of 32; -0.94 (-2.12, +0.12) |
| lung | `cp10k`, `R5000`, `Ps` 78.10 | `raw`, `L1000`, `G` 70.01 | 8.08 (6.78, 10.70) | 24.24 (22.65, 26.88) | 9 of 32; -1.41 (-2.81, +0.03) |

(Range interval: maximum minus minimum recomputed in each resample; biased upward. With best and worst cell held
fixed: 16.83–18.94, 8.43–11.77, 5.86–10.32.) The worst cells of the 48 are always `Pu` on values without log
transform (PCA of unscaled raw or CP10K values: 47–67).

### Against the encoder-versus-expression differences (stored encoder predictions; nothing rerun)

Stored contrast at the published cell, and its span when the expression side is replaced by each of the 32 primary
cells; counts = cells in which the encoder is higher / the interval includes 0 / the encoder is lower.

| Cohort | Encoder | Stored, published cell | Span over 32 cells | Higher / includes 0 / lower |
|---|---|---|---|---|
| blood | Geneformer | -5.80 (-7.13, -4.45) | -20.33 to -2.45 | 0 / 0 / 32 |
| blood | scGPT | -12.04 (-13.42, -10.72) | -26.57 to -8.69 | 0 / 0 / 32 |
| blood | UCE 4-layer | +3.67 (+2.55, +4.76) | -10.86 to +7.03 | 16 / 5 / 11 |
| blood | UCE 33-layer | +5.59 (+4.41, +6.74) | -8.94 to +8.94 | 19 / 5 / 8 |
| skin | Geneformer | -11.49 (-12.90, -10.29) | -12.43 to -2.26 | 0 / 0 / 32 |
| skin | scGPT | -11.06 (-12.89, -9.47) | -12.01 to -1.83 | 0 / 2 / 30 |
| skin | UCE 4-layer | -3.84 (-4.99, -2.72) | -4.78 to +5.40 | 8 / 13 / 11 |
| skin | UCE 33-layer | -5.63 (-7.52, -4.13) | -6.57 to +3.60 | 4 / 5 / 23 |
| lung | Geneformer | -7.90 (-9.81, -6.01) | -9.31 to -1.23 | 0 / 2 / 30 |
| lung | scGPT | -5.59 (-7.25, -3.94) | -7.00 to +1.08 | 0 / 9 / 23 |
| lung | UCE 4-layer | +1.22 (-0.17, +2.65) | -0.19 to +7.89 | 20 / 12 / 0 |
| lung | UCE 33-layer | +0.33 (-1.47, +2.16) | -1.08 to +7.00 | 15 / 17 / 0 |

Plainly:
- The expression baseline moves by 17.9 (blood), 10.2 (skin) and 8.1 (lung) points across the 32 primary cells.
  These ranges are larger than every UCE-versus-expression difference in the paper (+5.59, -3.84, +1.22 for the
  three numbers quoted in the task) and of the same size as, or larger than, the Geneformer and scGPT deficits.
- Geneformer and scGPT are never above the expression baseline in any primary cell and are below it in 32 and 32
  (blood), 32 and 30 (skin), 30 and 23 (lung) of the 32 cells; that ordering barely depends on the expression
  pipeline, although its size does (e.g. blood Geneformer -2.5 to -20.3).
- The UCE-versus-expression sign does depend on the expression pipeline. In blood, UCE 33-layer is above all 16
  cells that hand standardized genes to the classifier (+3.7 to +8.9), not distinguishable from or slightly above
  the 8 cells with 50 PCs of 1,000 genes (-0.9 to +2.4), and below all 8 cells with 50 PCs of 5,000 genes
  (-3.0 to -8.9). In skin, UCE 4-layer is below the published cell and 10 others, above 8 poorer cells. In lung
  UCE 4-layer is never below an expression cell.
- The blood result rests on one factor: giving the classifier 50 PCs instead of the standardized genes raises
  blood fine-label macro recall in each of the 16 normalization x selection cells (+5.5 to +13.1) and lowers
  accuracy in each of them (-3.8 to -10.8). It is a trade-off between rare and common labels, not a uniform gain
  (section 4).

## 4. Secondary endpoints

Fine-label accuracy (`results/tables/*`, `results/summary_accuracy.md`): `Ps` minus `G` is -7.57 (-8.33, -6.80)
blood, -6.41 (-8.00, -4.94) skin, -2.58 (-3.20, -1.94) lung, i.e. opposite in sign to macro recall. Panel size
5,000 vs 1,000 (`R5000` minus `R1000`): +6.80, +1.57, +2.18; `L1000` minus `R1000`: -2.27, -1.84, -0.91;
`log1p_cp10k` minus `cp10k`: +1.93, +3.14, +1.64. Best accuracy cell in every cohort: (`log1p_raw`, `R5000`, `G`)
80.86 / 77.70 / 89.34 against 75.68 / 76.64 / 86.90 for the published cell (published minus best -5.17, -1.06,
-2.44; all intervals exclude 0). Range over 32 cells: 18.85, 16.56, 9.36.
Coarse labels (macro recall; blood `AIFI_L1`, skin `Cell_type`, lung `coarse_label`; `results/summary_coarse.md`):
SD of the 32 cell means 0.89 / 1.61 / 1.07; range 2.92 / 6.40 / 4.09; `Ps` minus `G` +1.58 (+0.98, +2.18) /
+1.86 (+0.43, +3.25) / -0.30 (-1.38, +0.86). Blood `AIFI_L2` is in the tables.

## 5. Part 2(i) — published recipe restricted to each encoder's genes

Change of fine-label macro recall from the unrestricted published cell. Primary: pipeline applied to the
restricted matrix; in brackets the sensitivity variant with library totals over all genes.

| Vocabulary (genes kept) | blood | skin | lung |
|---|---|---|---|
| Geneformer V1 (19,907 / 19,739 / 18,464) | -1.09 (-1.72, -0.49) [-1.21] | -0.34 (-0.88, +0.22) [-0.24] | +0.86 (-0.10, +1.78) [+0.55] |
| scGPT CP (23,718 / 23,624 / 21,167) | +0.23 (-0.13, +0.60) [+0.25] | -0.42 (-0.97, +0.24) [-0.35] | -0.38 (-1.21, +0.44) [-0.57] |
| UCE, both depths (19,453 / 19,322 / 18,051) | -0.14 (-0.62, +0.34) [-0.26] | -0.51 (-1.10, +0.13) [-0.27] | -0.40 (-1.30, +0.45) [-0.22] |
| accepted by all (18,837 / 18,722 / 17,647) | -1.04 (-1.67, -0.44) [-1.12] | -0.59 (-1.10, -0.09) [-0.11] | +0.34 (-0.72, +1.31) [+0.79] |

Of the published 1,000 genes, 918–995 lie inside each vocabulary (mean over folds). No restriction changes the
baseline by more than 1.2 points; the interval excludes 0 for the Geneformer and the joint vocabulary in blood
(both variants) and for the joint vocabulary in skin (primary variant only). Gene availability therefore
accounts for at most about one point of the 5.6–12.0 point deficits of Geneformer and scGPT against the
expression baseline. (This restricts the *expression baseline*; it does not show what an encoder would do with
more genes.)

## 6. Part 2(ii) — count shares per cell (exact for every cell; no forward pass)

Median (2.5–97.5 percentile) over cells.

| Cohort | Model | Counts in vocabulary | Counts in the model input | Accepted genes detected (median) | Genes in input (median) | Cells limited by the input construction |
|---|---|---|---|---|---|---|
| blood | Geneformer V1 | 93.4 (86.8–99.0) | 92.4 (83.6–98.9) | 1,484 | 1,484 | 10,823 of 64,000 (> 2,048 genes) |
| blood | scGPT CP | 99.5 (99.0–99.7) | 33.7 (15.6–64.9) | 1,504 | 511 | 63,635 (> 511 genes) |
| blood | UCE (4- and 33-layer) | 93.7 (87.1–99.1) | 66.1 (46.5–83.5) | 1,481 | 687 | 64,000 (not every expressed gene drawn) |
| skin | Geneformer V1 | 96.2 (85.3–99.2) | 94.7 (80.6–99.2) | 1,301 | 1,301 | 8,981 of 34,000 |
| skin | scGPT CP | 99.5 (98.7–99.8) | 38.8 (11.6–99.7) | 1,313 | 511 | 30,455 |
| skin | UCE | 96.1 (85.4–99.1) | 69.6 (43.4–92.6) | 1,297 | 659 | 33,994 |
| lung | Geneformer V1 | 97.4 (88.3–99.1) | 96.5 (79.4–99.0) | 1,242 | 1,242 | 6,654 of 27,000 |
| lung | scGPT CP | 99.0 (96.4–99.6) | 40.5 (11.4–96.4) | 1,252 | 511 | 26,604 |
| lung | UCE | 97.3 (88.6–99.0) | 69.2 (42.0–87.6) | 1,238 | 656 | 27,000 |

Per broad lineage (medians; full table `results/tables/coverage_long.tsv`): vocabulary shares are 91–100 % in every
lineage except skin plasma cells under Geneformer (38.6 %, n = 58; immunoglobulin transcripts are outside its
dictionary). Input shares: Geneformer 87–100 % in every lineage except those plasma cells; scGPT 16.5 %
(progenitors) to 40.1 % (ILC) in nucleated blood lineages, 30–65 % in most skin lineages, 33–56 % in lung;
UCE 52–69 % in nucleated blood lineages, 62–92 % in skin, 68–73 % in lung. Cell types in which scGPT's 511-gene limit rarely binds (platelets, erythrocytes, mast
cells, neutrophils, sweat-gland cells) pass through scGPT almost completely (98.8–99.9 %).
How exactness was established: Geneformer — stored production token datasets; token count equals
min(2,048, accepted detected genes) in all 125,000 cells. scGPT — replay of the production batch construction;
every rebuilt batch has the input hash and random state stored by the production job (2,000 / 1,063 / 844
batches). UCE — replay of the sampling; every rebuilt batch has the input hash stored by both the 4-layer and the
33-layer job (8,000 / 4,250 / 3,375 batches). These shares say which genes reach the model, not how much
quantitative information survives (scGPT bins values per cell, UCE keeps expression only as sampling frequency,
Geneformer keeps ranks).

## 7. Deviations and notes

- No deviation in the sense of protocol section 10 in Part 1 or Part 2(i): no factor level, cell, fit setting,
  endpoint, effect definition, resampling rule or gate criterion was changed; nothing was excluded.
- Part 2(ii): three code corrections after hashing (`AMENDMENTS.md`), made before any share of the affected
  model/cohort existed. One of them departs from the protocol's wording for UCE (the stored random state is not
  restored before each batch; the production loader builds one batch ahead); the acceptance rule (batch hash
  equal to the stored production hash) is unchanged and was met for every batch.
- Departure from the brief, fixed in the protocol before any fit: the 52 anchor fits ran with the thread count of
  the stored fits (blood 4, skin 2, lung 2), pinned to that many cores and counted in the 8-core limit; all other
  fits single-threaded. See the next section for why this mattered.
- Five coverage tasks stopped on code errors and were rerun on the core of a paused grid worker
  (`scripts/supplement_coverage.sh`); the first driver run therefore ended as `COMPLETE_WITH_FAILURES`; the driver
  was started once more after everything existed (it only repeats analysis and receipt; the earlier tables are
  kept as `results/tables.previous-*`).

## 8. Weakest points

1. Solver noise. The same published cell fitted with 1 thread instead of the stored thread count gives 546 of
   64,000 different fine-label predictions in blood (macro recall 60.84 instead of 60.61), 51 in skin (61.97
   instead of 62.05), 1 in lung; the `cp10k`, `R1000` cell of skin differs in 298 predictions (+0.07). lbfgs
   stops at tol = 1e-4 before the optimum is pinned down, so the fits depend on floating-point summation order.
   Effects below roughly 0.3 points are within this noise and the stored published numbers carry it too
   (`results/tables/thread_sensitivity.tsv`). The donor intervals do not include it.
2. Intervals are conditional on the fitted probes and the four fixed folds (donors are resampled, probes are not
   refitted). 52 contrasts per endpoint and cohort plus 31 binary effects are reported without multiplicity
   adjustment.
3. The representation factor has one PCA setting (50 components, exact eigendecomposition); the gain in blood
   macro recall and the loss in accuracy may shift with the number of components. "Larger gene set" is 5,000, not
   all genes.
4. One classifier (class-balanced logistic regression, C = 1, never tuned). The PCA effect is a property of this
   classifier on these features; a regularization-tuned classifier on genes might close part of it. The encoders
   were not given any corresponding treatment (no PCA of embeddings), so the encoder comparison of section 3 varies
   only the expression side.
5. Range and variance shares are biased upward (maximum of noisy estimates); the best cell is identified after
   the fact and is not proposed as a new baseline.
6. Blood donor folds do not hold out processing batches; skin donors are confounded with disease; inherited from
   the stored designs.
7. Count shares of scGPT and UCE describe the one random draw that the production run used.

## 9. Where things are

| Path | Content |
|---|---|
| `PROTOCOL.md`, `PROTOCOL.sha256.json`, `AMENDMENTS.md` | protocol, hash/time, later notes |
| `STATUS.json`, `RECEIPT.json`, `RECEIPT_<utc>.json` | driver state; inventory with SHA-256 of deliverables |
| `results/gate/GATE_<cohort>.json` | gate evidence per fit and endpoint |
| `results/tables/cells_long.tsv` | 48 cells x cohort x label level x endpoint: estimate, interval, difference from published, rank |
| `results/tables/effects_long.tsv` | marginal means, main effects, simple effects, two-/three-way interactions, 31 binary effects, earlier skin contrasts, PCA variant |
| `results/tables/variance_shares.tsv`, `range.tsv` | variance decomposition; best/worst cell and range |
| `results/tables/encoder_vs_cells_long.tsv`, `encoder_vs_cells_summary.tsv`, `encoder_reference.tsv` | each encoder against each expression cell; counts; check against stored contrasts |
| `results/tables/restriction_long.tsv` | vocabulary-restricted refits |
| `results/tables/coverage_long.tsv`, `coverage_status.tsv`, `results/coverage/retention_<model>_<cohort>.tsv.gz` | count shares per cohort and lineage; per-cell values; replay receipts (`*.COMPLETE.json`) |
| `results/tables/thread_sensitivity.tsv`, `fit_inventory.tsv` | thread diagnostic; every fit (convergence, iterations, time, receipt hash) |
| `results/summary_{fine,accuracy,coarse,coverage}.md` | the tables above rendered as Markdown (from `scripts/summarize.py`) |
| `results/verification/REPLAY.json` | independent replay of 18 fits from stored parameters and independent rescoring of 18 cells |
| `results/fits/<cohort>/{grid,restrict}/<spec>/fold<k>/<rep>/<level>/` | predictions, parameters, receipt of every fit (server only) |
| `scripts/` | `e2common.py` (design, pinned kernels), `run_unit.py` (fits), `driver.py`/`launch.sh`, `gate.py`, `e2stats.py`, `analyze.py`, `cov_*.py` (masks, Geneformer/scGPT/UCE shares), `finalize.py`, `summarize.py`, `verify_replay.py`, `selftest_make.py` and `00*_synthetic.py` (synthetic only) |
| `logs/` | driver, tasks, gates, synthetic pilots |

To resume after an interruption: `bash scripts/launch.sh` (finished units are skipped; nothing is overwritten).
