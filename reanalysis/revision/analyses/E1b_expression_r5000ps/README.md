# Workstream E1b — the E1 size curves and readouts against a second expression arm (post hoc)

Follow-up to E1 (`revision/E1_scale_readout`) for ADVS-26-20257, reviewer items R1.1 and R2.3.
**Post hoc:** this analysis was decided after the results of E1 and E2 had been seen, and the expression arm
studied here was chosen because of its E2 result (the best of 32 expression pipelines for blood fine-label macro
recall at full size). It must be labelled post hoc wherever it is used.

New arm `expression_r5000ps` = E2 cell (`log1p_cp10k`, `R5000`, `Ps`): log1p(CP10K), the 5,000 genes with the
highest raw-count variance, standardized, 50 principal components (`covariance_eigh`), standardized, the unchanged
probe. Gene panel, both scalers and the PCA are fitted on the training cells of each unit (each reduced subset
separately). Same cohorts, folds, test cells, nested training subsets, readout settings, endpoints, donor draws and
rules as E1. The four encoders and the published expression arm are the stored E1 units; nothing in E1 or E2 was
refitted or changed.

- Protocol: `PROTOCOL.md`, sha256 `110a54a6ae901d08c6c9a856c48752eae0f247711999e09075b012c8b41c1ede`, recorded
  2026-11-29T12:43:21Z (`PROTOCOL.sha256.json`), before the first fit on study data (12:43:24Z).
- After the hash: `AMENDMENTS.md` (no deviation).
- Server root: `/path/to/cellcleanroom_work/work/revision/E1b_expression_r5000ps`
- Local mirror (small files): `revision_local/E1b_expression_r5000ps`

## What was run

952 units of the new arm (892 logistic-regression fits, 0 not converged; 24 neighbour searches; 36 MLP fits),
9.4 CPU-hours, 1 h 14 min wall time on 10 pinned CPUs, one driver invocation, no failed worker. Before every fit
the worker asserted that the ordered training cells equal those stored by E1 for the same unit (all five E1
representations).

## Gate: reproduction of E2's stored fits of this cell (all passed)

| Cohort | Folds with identical predictions | Predictions differing | PC-feature hash and gene panel identical | Macro recall, E1b | E2 value |
|---|---|---|---|---|---|
| lung | 4 / 4 | 0 of 27,000 | 4 / 4 | 0.7750733871 | 77.51 |
| skin | 4 / 4 | 0 of 34,000 | 4 / 4 | 0.6254711360 | 62.55 |
| blood | 4 / 4 | 0 of 64,000 | 4 / 4 | 0.7513849536 | 75.14 |

E2's table values (macro recall and accuracy with interval limits) are reproduced with difference 0; iteration
counts are identical (`results/gate/<cohort>/`).

## Results

Primary endpoint: fine-label macro recall per test donor averaged over donors, all query cells; 95 % intervals from
the stored 5,000 donor draws, conditional on fits and subsets. "E1" columns repeat the stored E1 result against
the published expression arm. All sizes, endpoints and variants: `results/tables/`, formatted in
`results/SUMMARY_TABLES.md`.

### (a) The new arm on both axes (macro recall)

| Cohort | Donor axis: 1/8 | 1/4 | 1/2 | 3/4 | full | Cells axis: 125 | 250 | 500 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|
| lung | 0.621 | 0.689 | 0.743 | 0.766 | 0.775 | 0.664 | 0.714 | 0.747 | — |
| skin | 0.483 | 0.547 | 0.588 | 0.610 | 0.625 | 0.427 | 0.503 | 0.559 | 0.595 |
| blood | 0.545 | 0.641 | 0.708 | 0.735 | 0.751 | 0.570 | 0.654 | 0.712 | — |

### (b) Encoder minus the new expression arm

Donor axis (1/8 of the training donors -> all):

| Cohort | Encoder | 1/8 of donors | full | change (full - 1/8) | class | status by size (1/8, 1/4, 1/2, 3/4, full) | E1: change, class |
|---|---|---|---|---|---|---|---|
| lung | Geneformer | -0.079 (-0.090, -0.068) | -0.087 (-0.111, -0.066) | -0.008 (-0.030, +0.012) | no detectable change | below at all | +0.007, no detectable change |
| | scGPT | -0.005 (-0.015, +0.006) | -0.064 (-0.087, -0.041) | -0.059 (-0.076, -0.042) | toward expression | n.d., then below | -0.043, toward expression |
| | UCE-4L | +0.065 (+0.056, +0.072) | +0.004 (-0.013, +0.018) | -0.061 (-0.076, -0.047) | toward expression | above, above, n.d., n.d., n.d. | -0.045, toward expression |
| | UCE-33L | +0.067 (+0.058, +0.076) | -0.005 (-0.024, +0.014) | -0.072 (-0.090, -0.055) | toward expression | above, above, n.d., n.d., n.d. | -0.056, toward expression |
| skin | Geneformer | -0.112 (-0.120, -0.105) | -0.120 (-0.132, -0.107) | -0.007 (-0.017, +0.003) | no detectable change | below at all | -0.004, no detectable change |
| | scGPT | -0.071 (-0.084, -0.057) | -0.116 (-0.135, -0.098) | -0.045 (-0.055, -0.035) | toward expression | below at all | -0.042, toward expression |
| | UCE-4L | -0.011 (-0.019, -0.002) | -0.043 (-0.057, -0.029) | -0.032 (-0.046, -0.018) | toward expression | below at all | -0.029, toward expression |
| | UCE-33L | -0.005 (-0.013, +0.002) | -0.061 (-0.077, -0.047) | -0.056 (-0.071, -0.042) | toward expression | n.d., then below | -0.053, toward expression |
| blood | Geneformer | -0.123 (-0.127, -0.119) | -0.203 (-0.214, -0.193) | -0.081 (-0.090, -0.071) | toward expression | below at all | -0.010, no detectable change |
| | scGPT | -0.162 (-0.170, -0.154) | -0.266 (-0.278, -0.253) | -0.104 (-0.115, -0.093) | toward expression | below at all | -0.033, toward expression |
| | UCE-4L | +0.010 (+0.005, +0.015) | -0.109 (-0.118, -0.099) | -0.118 (-0.127, -0.109) | toward expression | above, then below | -0.048, toward expression |
| | UCE-33L | +0.039 (+0.035, +0.044) | -0.089 (-0.100, -0.079) | -0.129 (-0.139, -0.119) | toward expression | above, then below | -0.058, toward expression |

Cells-per-donor axis (125 cells per training donor -> all):

| Cohort | Encoder | 125 cells | full | change (full - 125) | class | status by size (125, 250, 500, [1,000,] full) | E1: change, class |
|---|---|---|---|---|---|---|---|
| lung | Geneformer | -0.085 (-0.095, -0.074) | -0.087 (-0.111, -0.066) | -0.002 (-0.023, +0.017) | no detectable change | below at all | +0.007, no detectable change |
| | scGPT | -0.021 (-0.033, -0.009) | -0.064 (-0.087, -0.041) | -0.043 (-0.060, -0.026) | toward expression | below at all | -0.033, toward expression |
| | UCE-4L | +0.049 (+0.040, +0.058) | +0.004 (-0.013, +0.018) | -0.045 (-0.059, -0.033) | toward expression | above, above, n.d., n.d. | -0.036, toward expression |
| | UCE-33L | +0.057 (+0.049, +0.064) | -0.005 (-0.024, +0.014) | -0.062 (-0.079, -0.046) | toward expression | above, above, n.d., n.d. | -0.052, toward expression |
| skin | Geneformer | -0.081 (-0.087, -0.075) | -0.120 (-0.132, -0.107) | -0.039 (-0.052, -0.026) | toward expression | below at all | -0.022, toward expression |
| | scGPT | -0.038 (-0.047, -0.029) | -0.116 (-0.135, -0.098) | -0.078 (-0.091, -0.064) | toward expression | below at all | -0.061, toward expression |
| | UCE-4L | +0.024 (+0.018, +0.032) | -0.043 (-0.057, -0.029) | -0.068 (-0.081, -0.055) | toward expression | above, then below | -0.051, toward expression |
| | UCE-33L | +0.026 (+0.019, +0.033) | -0.061 (-0.077, -0.047) | -0.087 (-0.103, -0.072) | toward expression | above, then below | -0.070, toward expression |
| blood | Geneformer | -0.134 (-0.141, -0.128) | -0.203 (-0.214, -0.193) | -0.069 (-0.080, -0.058) | toward expression | below at all | -0.006, no detectable change |
| | scGPT | -0.177 (-0.186, -0.169) | -0.266 (-0.278, -0.253) | -0.089 (-0.100, -0.077) | toward expression | below at all | -0.026, toward expression |
| | UCE-4L | -0.002 (-0.008, +0.003) | -0.109 (-0.118, -0.099) | -0.106 (-0.115, -0.097) | toward expression | n.d., then below | -0.043, toward expression |
| | UCE-33L | +0.024 (+0.018, +0.029) | -0.089 (-0.100, -0.079) | -0.113 (-0.123, -0.103) | toward expression | above, then below | -0.050, toward expression |

Slopes per doubling of training data: -0.010 to -0.025 (lung, skin) and -0.029 to -0.043 (blood) for scGPT and
both UCE models, all intervals below zero (`size_trend_summary.tsv`).

### (c) The new arm minus the published expression arm

| Cohort | Axis | smallest size | full | change (full - smallest) | class | status by size |
|---|---|---|---|---|---|---|
| lung | donors | -0.007 (-0.015, -0.000) | +0.008 (-0.005, +0.022) | +0.016 (+0.002, +0.030) | toward new arm | below at 1/8, then n.d. |
| lung | cells | -0.002 (-0.011, +0.008) | +0.008 (-0.005, +0.022) | +0.010 (-0.001, +0.022) | no detectable change | n.d. at all |
| skin | donors | +0.002 (-0.007, +0.010) | +0.005 (-0.009, +0.018) | +0.003 (-0.008, +0.015) | no detectable change | n.d., above at 1/4 (+0.011), then n.d. |
| skin | cells | -0.012 (-0.017, -0.006) | +0.005 (-0.009, +0.018) | +0.017 (+0.004, +0.029) | toward new arm | below at 125, then n.d. |
| blood | donors | +0.075 (+0.069, +0.081) | +0.145 (+0.135, +0.156) | +0.071 (+0.060, +0.081) | toward new arm | above at all |
| blood | cells | +0.082 (+0.076, +0.089) | +0.145 (+0.135, +0.156) | +0.063 (+0.052, +0.073) | toward new arm | above at all |

In lung and skin the two expression arms are within about one point of each other at every size (the new arm
slightly behind at the very smallest sizes). In blood the new arm is 7.5 to 14.5 points ahead of the published
arm at every size and the gap grows with training size.

### (d) Order of the six representations

- lung: UCE-33L, UCE-4L first at the reduced sizes; at 3/4 of the donors and at full size UCE-4L > new arm >
  UCE-33L > published expression; scGPT and Geneformer last at every size.
- skin: the new arm first and the published arm second at every size, except 125 cells per donor (UCE-33L, UCE-4L,
  published, new arm).
- blood: the new arm first from 1/4 of the donors and from 250 cells per donor on; at the smallest sizes UCE-33L
  is first (1/8 of donors: UCE-33L > UCE-4L > new arm; 125 cells: UCE-33L > new arm > UCE-4L). Published
  expression fourth, Geneformer and scGPT last at every size.

### (e) Readouts at full size

Macro recall of the new arm: logistic regression / MLP seed 0 / kNN k=15 on the 50 standardized PCs / kNN k=15 on
the 50 PCs not rescaled: lung 0.775 / 0.789 / 0.676 / 0.661; skin 0.625 / 0.626 / 0.510 / 0.492;
blood 0.751 / 0.752 / 0.510 / 0.527.

Encoder minus the new arm under the same readout (kNN pairing fixed in the protocol: "standardized" = the new arm's
standardized PCs against the encoder's standardized embedding; "conventional" = the new arm's unrescaled PCs
against the encoder's unscaled embedding):

| Cohort | Encoder | Logistic regression | MLP, seed 0 | MLP, mean of 3 seeds | kNN k=15, standardized | kNN k=15, conventional |
|---|---|---|---|---|---|---|
| lung | Geneformer | -0.087 (-0.111, -0.066) | -0.102 (-0.122, -0.084) | -0.092 (-0.109, -0.077) | -0.172 (-0.187, -0.155) | -0.147 (-0.161, -0.133) |
| | scGPT | -0.064 (-0.087, -0.041) | -0.074 (-0.097, -0.051) | -0.072 (-0.091, -0.053) | -0.067 (-0.085, -0.049) | -0.051 (-0.073, -0.030) |
| | UCE-4L | +0.004 (-0.013, +0.018) | -0.015 (-0.035, +0.003) | -0.021 (-0.036, -0.008) | +0.033 (+0.022, +0.044) | +0.047 (+0.030, +0.064) |
| | UCE-33L | -0.005 (-0.024, +0.014) | -0.002 (-0.021, +0.016) | -0.002 (-0.018, +0.014) | +0.047 (+0.033, +0.060) | +0.061 (+0.043, +0.078) |
| skin | Geneformer | -0.120 (-0.132, -0.107) | -0.106 (-0.119, -0.091) | -0.106 (-0.118, -0.094) | -0.166 (-0.176, -0.156) | -0.148 (-0.158, -0.138) |
| | scGPT | -0.116 (-0.135, -0.098) | -0.107 (-0.125, -0.089) | -0.115 (-0.134, -0.097) | -0.118 (-0.139, -0.097) | -0.105 (-0.121, -0.089) |
| | UCE-4L | -0.043 (-0.057, -0.029) | -0.038 (-0.051, -0.023) | -0.052 (-0.064, -0.039) | -0.030 (-0.044, -0.015) | -0.011 (-0.029, +0.008) |
| | UCE-33L | -0.061 (-0.077, -0.047) | -0.023 (-0.037, -0.009) | -0.037 (-0.048, -0.027) | -0.020 (-0.037, -0.000) | +0.002 (-0.013, +0.017) |
| blood | Geneformer | -0.203 (-0.214, -0.193) | -0.198 (-0.208, -0.188) | -0.194 (-0.203, -0.185) | -0.169 (-0.179, -0.161) | -0.180 (-0.187, -0.173) |
| | scGPT | -0.266 (-0.278, -0.253) | -0.291 (-0.304, -0.279) | -0.282 (-0.292, -0.272) | -0.208 (-0.219, -0.198) | -0.225 (-0.234, -0.217) |
| | UCE-4L | -0.109 (-0.118, -0.099) | -0.111 (-0.124, -0.100) | -0.096 (-0.104, -0.088) | +0.025 (+0.013, +0.036) | +0.008 (-0.002, +0.018) |
| | UCE-33L | -0.089 (-0.100, -0.079) | -0.073 (-0.082, -0.063) | -0.065 (-0.074, -0.057) | +0.071 (+0.061, +0.082) | +0.053 (+0.044, +0.061) |

For comparison, E1 against the published arm under kNN k=15: standardized +0.141 / +0.155 (lung UCE-4L / UCE-33L),
+0.046 / +0.056 (skin), +0.206 / +0.253 (blood); conventional +0.081 / +0.095, +0.003 / +0.016, +0.074 / +0.118.

The new arm minus the published arm under the same readout: logistic regression +0.008 (-0.005, +0.022) lung,
+0.005 (-0.009, +0.018) skin, +0.145 (+0.135, +0.156) blood; MLP seed 0 +0.009 (-0.004, +0.023),
-0.022 (-0.036, -0.010), +0.115 (+0.105, +0.126); kNN standardized +0.108, +0.076, +0.182; kNN conventional
+0.034, +0.014, +0.066 (all six kNN intervals exclude zero).

Sensitivity variants of the kNN (k = 5, 50; class-balanced vote; `readout_contrasts_long.tsv`): in lung both UCE
models are above the new arm in every variant except k = 50 with the plain vote on standardized PCs (not
distinguishable). In skin no UCE model is above the new arm on standardized inputs (below or not
distinguishable), and on conventional inputs UCE-33L is not distinguishable in five of six variants and above in
one (k = 50, class-balanced), UCE-4L not distinguishable in four, below in one (k = 5, plain vote) and above in
one (k = 50, class-balanced). In blood the result depends on the vote: with the plain vote UCE-33L is above the
new arm in all six input x k combinations and UCE-4L in four of six; with the class-balanced vote UCE-4L is not
distinguishable (standardized) or below (conventional) and UCE-33L is above only on standardized inputs with
k = 5 or 15. Geneformer and scGPT are below the new arm in every cohort and every kNN variant.

## Does each E1 conclusion hold against this arm?

1. **"With more training data scGPT and UCE move towards (or below) expression; no trend goes towards an
   encoder."** Holds, and more strongly. All 18 scGPT/UCE trends are again "toward expression" (E1: 18 of 18),
   with larger changes in every cohort (blood -0.089 to -0.129 instead of -0.026 to -0.058). Geneformer: no
   detectable change in lung (both axes) and on the skin donor axis, "toward expression" on the skin cells axis
   (as in E1) and on both blood axes (E1: no detectable change). 21 of 24 trends toward expression, 3 no
   detectable change, 0 toward an encoder. The closed-set endpoint gives the same 24 classes.
2. **"UCE's margin over expression is largest at small training size and shrinks with more data."** Holds as a
   direction; where the margin is positive changes. Lung: both UCE models above the new arm at 1/8 and 1/4 of the
   donors and at 125 and 250 cells, not distinguishable from 1/2 of the donors / 500 cells on (E1: above up to
   1/2 of the donors and 500 cells). Skin: above only at 125 cells per donor (as in E1); below or not
   distinguishable on the whole donor axis. Blood: above only at the single smallest size (1/8 of the donors:
   +0.010 and +0.039; 125 cells: UCE-33L +0.024, UCE-4L not distinguishable).
3. **"In blood both UCE models are above expression at every size" (E1 stability statement).** Does not hold.
   Against the new arm both are below from 1/4 of the donors and from 250 cells per donor on (-0.03 to -0.11),
   and the sign of the difference reverses along both axes for UCE-33L and along the donor axis for UCE-4L
   (on the cells axis UCE-4L starts at -0.002). At full size: blood below (E1: above), lung not
   distinguishable (as E1), skin below (as E1). The status is the same at every size for 12 of 24 combinations
   (E1: 17).
4. **"Geneformer and scGPT are below expression at every size in all three cohorts."** Holds with one exception
   (scGPT, lung, 1/8 of the donors: -0.005, interval includes zero). In blood the deficits are much larger
   (-0.12 to -0.27).
5. **"The full-size result is not a small-sample result that turns in favour of the encoders with more data."**
   Holds: against this arm every encoder-versus-expression difference is lower at full size than at the smallest
   size, significantly so in 21 of 24.
6. **"Logistic regression and MLP give the same status."** Holds: 12 of 12 encoder x cohort pairs have the same
   status against the new arm under both with MLP seed 0 (E1: 11 of 12); with the three-seed mean UCE-4L in lung
   is below the new arm (-0.021) instead of not distinguishable. The MLP does not improve the new arm in skin and
   blood (+0.001, +0.001) and adds 0.014 in lung.
7. **"Under kNN both UCE models are above expression in all three cohorts."** Does not hold in this generality.
   Primary kNN (k = 15, plain vote): lung — holds for both pairings, with margins of +0.03 to +0.06 instead of
   +0.08 to +0.16; blood — holds on standardized inputs for both UCE models (+0.025, +0.071 instead of +0.206,
   +0.253) and on conventional inputs for UCE-33L only (+0.053; UCE-4L +0.008, interval includes zero), and it
   does not survive the class-balanced vote; skin — does not hold: both UCE models are below the new arm on
   standardized inputs (-0.030, -0.020) and not distinguishable on conventional inputs.
   E1's side observations that scGPT (lung) and Geneformer (blood) are above expression under kNN on standardized
   features do not hold either: both are below the new arm in every kNN variant.
8. **"Relative to expression, the encoders do better under a neighbour vote than under a trained readout."**
   Holds for UCE in every cohort (difference between the kNN contrast and the logistic-regression contrast:
   +0.03 to +0.07 lung, +0.01 to +0.06 skin, +0.12 to +0.16 blood; intervals exclude zero except UCE-4L in skin
   on standardized inputs), not for Geneformer in lung and skin (more negative under kNN).

Secondary endpoint, accuracy (in the tables): against the new arm both UCE models are below at every size in
blood and skin; in lung they are above at 1/8 of the donors and not above at full size. The accuracy trend classes are mixed, as in E1
(blood: all eight toward expression; skin: seven of eight toward the encoder, all differences negative
throughout). In accuracy the new arm is below the published arm at every size in skin (-0.02 to -0.05), above
it in blood (+0.010 to +0.017) and not distinguishable in lung: the 50-PC arm gains macro recall but not accuracy.

## Weak points

1. Post hoc, and the arm was selected on its full-size result in E2 (best of 32 cells for blood macro recall).
   Its full-size advantage carries that selection; the reduced-size behaviour and the kNN/MLP readouts were not
   known when it was chosen, but they are not independent of the full-size result.
2. Only the expression side is changed. The encoders get no corresponding treatment (no PCA of the embeddings,
   no tuning), so the comparison says how far a better expression pipeline moves the baseline, not what the
   encoders could reach.
3. One PCA setting (50 components of 5,000 standardized genes); the macro-recall gain in blood comes with no
   gain in accuracy, and in skin with a loss — the arm trades common for rare labels (E2 section 4).
4. kNN pairing is a choice (standardized against standardized, unrescaled against unscaled embedding); the blood
   kNN result depends on the vote, and the skin kNN differences are small relative to their intervals.
5. As in E1: training size only reduced within three cohorts; intervals resample test donors only and are
   conditional on fits and subsets (between-order SD of a difference up to 0.014; the full-size point is a single
   fit); smallest donor subsets are 2 to 6 donors; solver-level noise of a few thousandths is not in any interval;
   many intervals without multiplicity adjustment; fine labels only.
6. At the smallest sizes the PCA is fitted on 1,594 to 6,000 cells with 5,000 genes; the arm's own behaviour
   there (slightly behind the published arm in lung and skin) is part of the result, not a defect, but it means
   "UCE above expression at the smallest size" partly reflects how this arm degrades with little data.

## Verification

- Gate against E2 (above): identical predictions and feature hashes at full size in all 12 folds.
- Scoring code pointed at the published arm reproduces E1's stored contrast and trend tables for all three
  cohorts (2,208 values, maximum difference 1e-16; classes and status strings identical) —
  `results/tables/COMPLETE.json`.
- Six reduced-size units refitted by independent code (subset rebuilt from the E1 protocol text; E2's
  `run_unit.py` followed literally, features of all cells then row selection): identical predictions and
  iteration counts in all six (`results/verify/REPLAY_CHECK_*.json`).
- Every unit's training-cell digest equals the stored E1 digest (asserted before each fit; recorded in each
  marker). Receipt hashes re-checked after the final receipt.
- Not verified: no independent re-implementation of the kNN vote or the MLP on study data (same code as E1,
  checked on synthetic data there); the stored encoder embeddings and E1 units are taken as they are; no second
  reader has reviewed the scoring code.

## Files

| Path | Content |
|---|---|
| `PROTOCOL.md`, `PROTOCOL.sha256.json`, `AMENDMENTS.md` | protocol (post hoc), hash and time, additions |
| `STATUS.json`, `RECEIPT.json`, `RECEIPT_<utc>.json` | driver state (`COMPLETE`); file hashes, gate records, unit digests |
| `results/E2_REFERENCE.json` | hashes of the 12 E2 prediction files reproduced by the gate |
| `results/gate/<cohort>/` | gate records |
| `results/tables/size_curves_long.tsv` | six representations x size x endpoint x scope |
| `results/tables/size_contrasts_long.tsv` | encoder minus new arm, and new arm minus published arm, at every size |
| `results/tables/size_trend_summary.tsv` | smallest versus full, change, slope, last step, status by size |
| `results/tables/size_rank_order.tsv` | order of the six representations at every size |
| `results/tables/size_meta_new_arm.tsv` | training donors and cells, convergence, iterations, PCA variance, support |
| `results/tables/readout_long.tsv`, `readout_contrasts_long.tsv`, `readout_rank_order.tsv` | readouts, all variants |
| `results/tables/per_donor_scores_long.tsv`, `fit_inventory.tsv`, `MAIN_NUMBERS.tsv` | per donor; one row per unit; one row per contrast |
| `results/SUMMARY_TABLES.md` | formatted view of all tables, with the E1 values alongside |
| `results/verify/` | independent replay of six reduced-size units |
| `results/fits/<cohort>/expression_r5000ps/fold<k>/` | unit arrays and markers (server only) |
| `results/synthetic/` | plumbing test on random numbers (not a result) |
| `scripts/` | `e1b_common.py`, `e1b_task.py`, `e1b_gate.py`, `e1b_score.py`, `e1b_driver.py`, `e1b_replay_check.py`, `e1b_finalize.py`, `e1b_readme_tables.py`, `02_synthetic_test.py`, `launch.sh`, `sync_local.sh` |

To resume after an interruption: `bash scripts/launch.sh` (finished units are skipped; nothing is overwritten).
