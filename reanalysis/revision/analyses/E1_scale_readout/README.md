# Workstream E1 — training-size curves and classifier readouts (blood, skin, lung)

New analysis for ADVS-26-20257. Reviewer items: R1.1 (do the findings hold beyond small data?) and R2.3 (do the
differences from the expression baseline depend on how the representation is read out?).
Expression baseline and four frozen encoders (Geneformer V1-10M final layer, scGPT CP, UCE 4-layer, UCE 33-layer)
on identical cells, fine labels, stored donor-holdout folds. No encoder was rerun; no stored file was changed.

- Design, grid, seeds, endpoints, gate and reading rules: `PROTOCOL.md`
  (sha256 `3e68e362e428b883a0ae4864e9faac2afd94a906a2b602e160e8d70782f7e49c`, recorded 2026-11-29T08:23:51Z in
  `PROTOCOL.sha256.json`, before the first fit on study data at 08:24:00Z).
- Changes after the hash: `AMENDMENTS.md` (no deviation; additions and execution notes only).
- Server root: `/path/to/cellcleanroom_work/work/revision/E1_scale_readout`
- Local mirror (small files): `revision_local/E1_scale_readout`

## What was run

| Part | Content | Fits |
|---|---|---|
| Gate | full-size logistic regression, 5 representations x 4 folds x 3 cohorts, thread count of the stored fits | 60 |
| Size curves | same probe refitted on nested training subsets, test folds fixed: donor axis 1/8, 1/4, 1/2, 3/4 of the training donors; cells-per-donor axis 125, 250, 500 (skin also 1,000); 10 random nested orders each | 4,400 |
| Numerical check | full-size logistic regression with one thread | 60 |
| Readouts at full size | kNN (two input variants; k = 5, 15, 50; plain and class-balanced vote from one neighbour search each), one-hidden-layer MLP (3 seeds) | 120 + 180 |

4,820 units in total, 32.0 CPU-hours of fit time, 4 h 03 min wall time on 10 pinned CPUs, one driver invocation,
no failed worker, 0 of 4,520 logistic-regression fits not converged.

## Gate (protocol section 8)

| Cohort | Fits with identical predictions | Held-out predictions compared | Coefficients bitwise identical | Stored endpoint values reproduced | Status |
|---|---|---|---|---|---|
| lung | 20 / 20 | 135,000 | 20 / 20 | 72 / 72 (max difference 0) | PASS |
| skin | 20 / 20 | 170,000 | 20 / 20 | 72 / 72 (max difference 0) | PASS |
| blood | 20 / 20 | 320,000 | 20 / 20 | 126 / 126 (max difference 9.7e-17) | PASS |

Records: `results/gate/<cohort>/{GATE.json, gate_fits.tsv, gate_endpoints.tsv}`.
Further checks after the run: every one of the 4,820 units has an intact array, the same ordered training cells for
all five representations, the protocol's training size, nested subsets and the complete held-out fold as query
(`results/verify/VERIFY_*.json`); 12 reduced-size units refitted by independent code gave identical predictions
(`results/verify/REPLAY_CHECK_*.json`).

## Results

Primary endpoint: fine-label macro recall per test donor, averaged over donors, all query cells. Intervals: 2.5–97.5
percentiles of the stored 5,000 donor-multinomial draws of each cohort, conditional on fits and subsets.
All tables with every size, endpoint and scope: `results/tables/`; a formatted view: `results/SUMMARY_TABLES.md`.

### 1. Training size (R1.1): representation minus expression at the smallest and at the full size

Donor axis (1/8 of the training donors -> all training donors):

| Cohort (training donors) | Representation | 1/8 of donors | full | change (full - 1/8) | class |
|---|---|---|---|---|---|
| lung (3 -> 20) | Geneformer | -0.086 (-0.096, -0.077) | -0.079 (-0.098, -0.060) | +0.007 (-0.011, +0.026) | no detectable change |
| | scGPT | -0.013 (-0.023, -0.002) | -0.056 (-0.073, -0.039) | -0.043 (-0.058, -0.028) | toward expression |
| | UCE-4L | +0.057 (+0.048, +0.065) | +0.012 (-0.002, +0.027) | -0.045 (-0.059, -0.030) | toward expression |
| | UCE-33L | +0.060 (+0.050, +0.069) | +0.003 (-0.015, +0.022) | -0.056 (-0.073, -0.039) | toward expression |
| skin (2 -> 13) | Geneformer | -0.111 (-0.119, -0.103) | -0.115 (-0.129, -0.103) | -0.004 (-0.017, +0.007) | no detectable change |
| | scGPT | -0.069 (-0.079, -0.059) | -0.111 (-0.129, -0.095) | -0.042 (-0.057, -0.027) | toward expression |
| | UCE-4L | -0.009 (-0.016, -0.002) | -0.038 (-0.050, -0.027) | -0.029 (-0.041, -0.017) | toward expression |
| | UCE-33L | -0.003 (-0.013, +0.006) | -0.056 (-0.075, -0.041) | -0.053 (-0.068, -0.041) | toward expression |
| blood (6 -> 48) | Geneformer | -0.048 (-0.054, -0.042) | -0.058 (-0.071, -0.045) | -0.010 (-0.021, +0.001) | no detectable change |
| | scGPT | -0.087 (-0.095, -0.080) | -0.120 (-0.134, -0.107) | -0.033 (-0.044, -0.022) | toward expression |
| | UCE-4L | +0.085 (+0.078, +0.092) | +0.037 (+0.026, +0.048) | -0.048 (-0.059, -0.038) | toward expression |
| | UCE-33L | +0.114 (+0.106, +0.122) | +0.056 (+0.044, +0.067) | -0.058 (-0.070, -0.046) | toward expression |

Cells-per-donor axis (125 cells per training donor -> all cells):

| Cohort (cells per donor) | Representation | 125 cells | full | change (full - 125) | class |
|---|---|---|---|---|---|
| lung (125 -> 1,000) | Geneformer | -0.086 (-0.095, -0.078) | -0.079 (-0.098, -0.060) | +0.007 (-0.011, +0.027) | no detectable change |
| | scGPT | -0.023 (-0.033, -0.013) | -0.056 (-0.073, -0.039) | -0.033 (-0.048, -0.019) | toward expression |
| | UCE-4L | +0.048 (+0.040, +0.055) | +0.012 (-0.002, +0.027) | -0.036 (-0.049, -0.021) | toward expression |
| | UCE-33L | +0.055 (+0.045, +0.065) | +0.003 (-0.015, +0.022) | -0.052 (-0.068, -0.036) | toward expression |
| skin (125 -> 2,000) | Geneformer | -0.093 (-0.099, -0.087) | -0.115 (-0.129, -0.103) | -0.022 (-0.036, -0.010) | toward expression |
| | scGPT | -0.050 (-0.056, -0.043) | -0.111 (-0.129, -0.095) | -0.061 (-0.076, -0.047) | toward expression |
| | UCE-4L | +0.012 (+0.006, +0.018) | -0.038 (-0.050, -0.027) | -0.051 (-0.061, -0.041) | toward expression |
| | UCE-33L | +0.014 (+0.007, +0.020) | -0.056 (-0.075, -0.041) | -0.070 (-0.089, -0.057) | toward expression |
| blood (125 -> 1,000) | Geneformer | -0.052 (-0.059, -0.045) | -0.058 (-0.071, -0.045) | -0.006 (-0.018, +0.005) | no detectable change |
| | scGPT | -0.095 (-0.103, -0.087) | -0.120 (-0.134, -0.107) | -0.026 (-0.037, -0.015) | toward expression |
| | UCE-4L | +0.080 (+0.074, +0.086) | +0.037 (+0.026, +0.048) | -0.043 (-0.054, -0.033) | toward expression |
| | UCE-33L | +0.106 (+0.099, +0.114) | +0.056 (+0.044, +0.067) | -0.050 (-0.062, -0.039) | toward expression |

Reading, by the rules fixed in the protocol:

- Of the 24 encoder x cohort x axis trends, 19 are "toward expression", 5 are "no detectable change" (all five are
  Geneformer) and none is "toward encoder". Slopes: -0.009 to -0.020 macro recall per doubling of training data for
  scGPT and both UCE models in every cohort and on both axes (all intervals below zero).
- Every representation improves with more data; expression gains more than scGPT and UCE over the same range
  (donor axis, 1/8 -> full: expression +0.139 lung, +0.139 skin, +0.136 blood; UCE-33L +0.082, +0.087, +0.078;
  Geneformer gains about as much as expression: +0.146, +0.135, +0.126; `size_gain_by_representation.tsv`).
- Status (above / below / not distinguishable from expression) is the same at every tested size for 17 of the 24
  combinations: Geneformer and scGPT are below expression at every size in all three cohorts; both UCE models are
  above expression at every size in blood, with the margin roughly halved at full size. The 7 changes are all UCE:
  lung: above expression up to 1/2 of the donors and up to 500 cells per donor, not distinguishable at 3/4 of the
  donors and at full size; skin, cells axis: above at 125 cells, not distinguishable at 250, below from 500 cells on; skin, donor
  axis, UCE-33L: not distinguishable at 1/8, below from 1/4 on.
- The sign of the difference is the same at every size except for the two UCE models on the skin cells axis.
- Order of the five representations: identical at every size in blood; in lung only UCE-4L and UCE-33L swap; in
  skin expression is first at every donor-axis size and from 250 cells per donor on (both UCE models are ahead
  at 125 cells).
- Last step (largest reduced size -> full): 19 of 24 intervals include zero; the five that do not are all negative
  (skin scGPT and UCE-33L on both axes, blood UCE-4L on the cells axis).

So the full-size result is not a small-sample result that turns in favour of the encoders with more training data:
within the tested range (1/8 to 1 of the training donors; 125 cells per donor to all cells) more training data
moves scGPT and UCE towards or below the expression baseline, and leaves the Geneformer deficit unchanged. The
other side of the same finding: with little training data the UCE embeddings do better relative to expression
than at full size (above expression in lung and blood, level with it in skin). Nothing here says what happens
beyond the full size of these cohorts.

Secondary endpoints (in the tables): the training-supported closed set gives the same classes as above for all 24
trends. Accuracy does not: its trends are mixed (blood: all eight toward expression; lung: Geneformer on both axes
and scGPT on the cells axis toward the encoder; skin: Geneformer on the donor axis toward the encoder), and the
accuracy status of UCE-33L changes with size in blood (donor axis: above expression at 1/8, below from 1/4 on;
cells axis: not distinguishable at 125 cells, below from 250 on) and that of both UCE models in lung (donor axis:
above at 1/8, not distinguishable from 1/4 on).

### 2. Readout at full size (R2.3): representation minus expression under the same readout

| Cohort | Representation | Logistic regression | MLP, seed 0 | MLP, mean of 3 seeds | kNN k=15, standardized features | kNN k=15, conventional inputs |
|---|---|---|---|---|---|---|
| lung | Geneformer | -0.079 (-0.098, -0.060) | -0.093 (-0.108, -0.078) | -0.084 (-0.096, -0.073) | -0.064 (-0.083, -0.048) | -0.113 (-0.131, -0.097) |
| | scGPT | -0.056 (-0.073, -0.039) | -0.064 (-0.082, -0.048) | -0.064 (-0.078, -0.050) | +0.041 (+0.019, +0.061) | -0.017 (-0.042, +0.006) |
| | UCE-4L | +0.012 (-0.002, +0.027) | -0.005 (-0.022, +0.011) | -0.012 (-0.025, -0.001) | +0.141 (+0.122, +0.159) | +0.081 (+0.060, +0.101) |
| | UCE-33L | +0.003 (-0.015, +0.022) | +0.007 (-0.009, +0.024) | +0.007 (-0.009, +0.024) | +0.155 (+0.133, +0.174) | +0.095 (+0.072, +0.116) |
| skin | Geneformer | -0.115 (-0.129, -0.103) | -0.128 (-0.147, -0.111) | -0.117 (-0.133, -0.102) | -0.090 (-0.109, -0.071) | -0.134 (-0.143, -0.125) |
| | scGPT | -0.111 (-0.129, -0.095) | -0.130 (-0.144, -0.117) | -0.127 (-0.139, -0.115) | -0.043 (-0.063, -0.023) | -0.091 (-0.106, -0.076) |
| | UCE-4L | -0.038 (-0.050, -0.027) | -0.060 (-0.073, -0.048) | -0.064 (-0.072, -0.056) | +0.046 (+0.031, +0.063) | +0.003 (-0.013, +0.020) |
| | UCE-33L | -0.056 (-0.075, -0.041) | -0.045 (-0.064, -0.026) | -0.049 (-0.063, -0.035) | +0.056 (+0.041, +0.069) | +0.016 (+0.003, +0.030) |
| blood | Geneformer | -0.058 (-0.071, -0.045) | -0.082 (-0.095, -0.070) | -0.083 (-0.093, -0.073) | +0.012 (+0.004, +0.021) | -0.114 (-0.122, -0.106) |
| | scGPT | -0.120 (-0.134, -0.107) | -0.175 (-0.188, -0.163) | -0.171 (-0.182, -0.161) | -0.026 (-0.034, -0.019) | -0.160 (-0.167, -0.152) |
| | UCE-4L | +0.037 (+0.026, +0.048) | +0.004 (-0.008, +0.016) | +0.015 (+0.007, +0.022) | +0.206 (+0.197, +0.217) | +0.074 (+0.063, +0.084) |
| | UCE-33L | +0.056 (+0.044, +0.067) | +0.043 (+0.032, +0.053) | +0.045 (+0.037, +0.053) | +0.253 (+0.244, +0.262) | +0.118 (+0.110, +0.127) |

Macro recall of each representation under each readout (logistic regression / MLP seed 0 / kNN standardized /
kNN conventional):

| Cohort | Expression | Geneformer | scGPT | UCE-4L | UCE-33L |
|---|---|---|---|---|---|
| lung | 0.767 / 0.780 / 0.569 / 0.627 | 0.688 / 0.687 / 0.505 / 0.514 | 0.711 / 0.715 / 0.610 / 0.611 | 0.779 / 0.774 / 0.710 / 0.708 | 0.770 / 0.787 / 0.723 / 0.722 |
| skin | 0.621 / 0.649 / 0.434 / 0.477 | 0.506 / 0.520 / 0.344 / 0.344 | 0.510 / 0.519 / 0.392 / 0.387 | 0.582 / 0.588 / 0.480 / 0.481 | 0.564 / 0.604 / 0.490 / 0.493 |
| blood | 0.606 / 0.637 / 0.328 / 0.461 | 0.548 / 0.554 / 0.340 / 0.347 | 0.486 / 0.461 / 0.302 / 0.302 | 0.643 / 0.641 / 0.534 / 0.535 | 0.662 / 0.680 / 0.581 / 0.580 |

Reading:

- Logistic regression versus MLP: the status of every encoder relative to expression is the same in 11 of 12
  cohort x encoder pairs with MLP seed 0 (the exception is blood UCE-4L: above expression under logistic
  regression, not distinguishable with seed 0, above again with seeds 1 and 2 and with the three-seed mean). The
  MLP raises expression by 0.013 to 0.031 and the encoders by less (exception: UCE-33L in lung and skin), so 10 of
  the 12 differences from expression are more negative under the MLP than under logistic regression. The order of the representations changes only among neighbours
  (lung: UCE-33L first instead of UCE-4L, expression second instead of third; skin: UCE-33L/UCE-4L and
  Geneformer/scGPT swap; blood: unchanged).
- kNN changes the picture. On the same standardized features that the logistic regression uses, expression loses
  0.19 to 0.28 macro recall, the UCE embeddings 0.05 to 0.11; both UCE models are then above expression in all
  three cohorts, scGPT is above expression in lung, Geneformer in blood. With conventional kNN inputs (expression
  reduced to 50 principal components, embeddings unscaled) expression recovers part of that loss, Geneformer and
  scGPT are again below or not distinguishable from expression in all three cohorts, and UCE remains above
  expression in lung and blood and is level or slightly above in skin (UCE-4L +0.003, interval includes zero;
  UCE-33L +0.016). Across the other vote and k variants (class-balanced vote; k = 5, 50) the UCE result holds:
  above expression in every variant on standardized features, and with conventional inputs above in every variant
  in lung and blood and, in skin, UCE-33L above in all six and UCE-4L above in two and not distinguishable in four.
  Geneformer and scGPT vary between variants on standardized features (from below to above expression) and stay
  below or not distinguishable with conventional inputs (`readout_long.tsv`, `readout_contrasts_long.tsv`).
- The k = 15 plain-vote kNN is below logistic regression and MLP for every representation in every cohort, with
  both inputs. Across all 12 kNN variants, kNN exceeds the logistic regression of the same representation
  only for UCE-33L in skin with the class-balanced vote (up to 0.574 vs 0.564). The readout with the highest macro recall for expression
  and for the best encoder is the MLP (seed 0) in all three cohorts: lung expression 0.780 vs UCE-33L 0.787;
  skin 0.649 vs 0.604; blood 0.637 vs 0.680.

So the order of the representations relative to expression does not depend on whether the trained readout is
linear or a one-hidden-layer network, and it does depend on whether the readout is trained or neighbour-based:
a neighbour vote reads the compact UCE embeddings much better than it reads 1,000 standardized genes or 50
expression components. This part varies only the readout; gene coverage and preprocessing are not addressed here.

### 3. Numerical noise of the probe (protocol section 8, one thread versus the stored thread count)

Refitting the full-size logistic regression with one thread instead of two (lung, skin) or four (blood) changes
0 to 1.6 % of the fine-label predictions (lung 1–248 of 27,000 per representation; skin 51–504 of 34,000; blood
546–1,000 of 64,000) and the cohort macro recall by at most 0.0023; per-donor macro recall by up to 0.036
(`thread_noise.tsv`). The fit stops at a tolerance at which the last-bit rounding of the BLAS thread layout decides
a small share of predictions. Differences of a few thousandths in macro recall are within this noise.

## Weak points

1. Training size is only reduced within three existing cohorts (at most 48 training donors, 48,000 training
   cells). The trends are observed inside this range; whether they continue beyond it is not known, and in lung
   and blood the last step to full size is mostly within noise.
2. The intervals resample test donors only and are conditional on the fitted models and on the drawn subsets.
   The between-order standard deviation of a difference is up to 0.015 at the smallest sizes (about 0.005 for the
   mean of 10 orders) and is reported next to, not inside, the intervals. The full-size point is a single fit.
   Subsets are nested and all sizes share the same test donors, so points on a curve are not independent.
3. The smallest donor subsets are very small (skin 2 of 12–13 training donors, lung 3 of 20–21). Skin donors are
   confounded with disease status (11 eczema, 6 control); subsets were not stratified.
4. Readout settings were fixed in advance and not tuned: one k, one PCA dimension, one MLP architecture and
   training length. MLP seed-to-seed spread of macro recall is up to 0.024 (skin UCE-33L), as large as some differences
   from expression. The primary kNN vote has no class weighting, unlike the two trained readouts.
5. The kNN result for expression depends strongly on its input (1,000 standardized genes versus 50 principal
   components); other common inputs (more components, cosine distance on expression) were not run.
6. Macro recall and accuracy give different trend classes for Geneformer (lung, skin) and scGPT (lung cells axis).
7. Fine labels only, one annotation task per cohort, frozen encoders not rerun. Many intervals are reported without
   adjustment for their number.
8. Optimizer-level noise (section 3 above) is not part of any interval.

## Files

| Path | Content |
|---|---|
| `PROTOCOL.md`, `PROTOCOL.sha256.json`, `AMENDMENTS.md` | protocol, its hash and time, later additions |
| `STATUS.json` | machine-readable state written by the driver (final state `COMPLETE`) |
| `RECEIPT.json`, `RECEIPT_<utc>.json` | file hashes, gate records, unit counts and marker digests |
| `results/INPUTS.json` | SHA-256 of all inputs and of the 60 stored fits reproduced by the gate |
| `results/gate/<cohort>/` | gate records |
| `results/fits/<cohort>/<representation>/fold<k>/<unit>.{npz,json}` | one array and one write-once marker per unit (server only) |
| `results/tables/size_curves_long.tsv` | every representation, size, endpoint and scope: estimate, interval, between-order spread, training donors and cells, support, convergence |
| `results/tables/size_contrasts_long.tsv` | representation minus expression at every size |
| `results/tables/size_trend_summary.tsv` | smallest versus full, change, slope per doubling, last step, status by size |
| `results/tables/size_gain_by_representation.tsv` | gain and slope of each representation on its own |
| `results/tables/size_rank_order.tsv` | order of the representations at every size |
| `results/tables/readout_long.tsv`, `readout_contrasts_long.tsv`, `readout_vs_lr_long.tsv`, `readout_rank_order.tsv` | readout comparison, all variants |
| `results/tables/thread_noise.tsv` | one thread versus stored thread count |
| `results/tables/per_donor_scores_long.tsv` | per test donor and variant |
| `results/tables/fit_inventory.tsv` | one row per unit (sizes, iterations, convergence, seconds, array hash) |
| `results/tables/MAIN_NUMBERS.tsv` | one row per cohort and encoder |
| `results/SUMMARY_TABLES.md` | formatted view of the tables above |
| `results/verify/` | unit integrity check and independent replay of 12 reduced-size units |
| `results/synthetic/` | plumbing test on random numbers (not a result) |
| `logs/` | timing pilot, synthetic test, driver, one log and one exit record per worker |
| `scripts/` | `e1_common.py` (all settings), `e1_task.py` (worker), `e1_gate.py`, `e1_scoring.py`, `e1_score.py`, `e1_driver.py`, `e1_finalize.py`, `e1_verify.py`, `e1_replay_check.py`, `e1_readme_tables.py`, `00_timing_synthetic.py`, `01_inputs_manifest.py`, `02_synthetic_test.py`, `launch.sh`, `sync_local.sh` |

## If something has to be rerun

`bash scripts/launch.sh` starts the detached driver; it skips every finished unit, refuses to run if `PROTOCOL.md`
no longer matches its hash, and writes `STATUS.json`. Scoring writes `results/tables/` only if that folder has no
`COMPLETE.json`; an unfinished earlier attempt is moved aside, never overwritten. Interpreter: the frozen
`venv-geneformer`, executed only.
