# C2 — perturbation-effect prediction as a second evaluation-sensitivity task (ADVS-26-20257, R2.2)

Everything here was produced under `PROTOCOL.md` (v1.0 frozen 2026-11-25T22:44:45Z, sha256 in `PROTOCOL.sha256`, before any model fit;
amendments, if any, are appended to `PROTOCOL.md` below the frozen text). No foundation model was fine-tuned or run on cells; the
comparison is between frozen, context-free gene representations inside one linear model (Ahlmann-Eltze, Huber & Anders, Nat Methods 2025,
doi:10.1038/s41592-025-02772-6).

## Layout
| path | content |
|---|---|
| `PROTOCOL.md`, `PROTOCOL_v1.0_frozen.md`, `PROTOCOL.sha256` | pre-specified design, frozen copy, hash + timestamp |
| `scripts/00_download_gears*.sh` | data download (Harvard Dataverse, GEARS-processed objects) |
| `scripts/01_extract_embeddings.py` | frozen gene representations from the manuscript checkpoints (+ `data/embeddings/EMBEDDING_RECEIPT.json`) |
| `scripts/02_prepare_pseudobulk.py` | per-condition mean of log-normalised expression (reference preprocessing) |
| `scripts/03_design_diagnostics.py` | identifier-only coverage / CORUM-group diagnostics used to write the protocol (`results/DESIGN_DIAGNOSTICS.json`) |
| `scripts/c2lib.py`, `scripts/test_c2lib.py` | model, folds, metrics; synthetic-data unit tests (`logs/04_unit_tests_synthetic.log`) |
| `scripts/05_run.py` | all fits (tasks `replogle_k562_essential`, `replogle_rpe1_essential`, `xline`, `norman`) |
| `scripts/06_summarize.py` | bootstrap summaries and ordering/label-change tables |
| `scripts/07_receipt.py` | `data/SOURCES.json`, `RECEIPT.json` |
| `env/` | `pip_freeze.txt`, `conda_explicit.txt`, `environment.yml` of `R/revision/envs/C2` |
| `results/per_perturbation/*.tsv.gz` | one row per test perturbation × repeat × arm × read-out (server only) |
| `results/lambda_inner_cv/*.tsv.gz` | inner-CV error curve and selected λ for every fit (server only) |

## Result tables (plot-ready, long format)
- `results/summary_long.tsv` — dataset × split × coverage × readout × arm × metric × score_type
  (`raw`, `delta_vs_mean`, `winrate_vs_mean`, `ratio_vs_mean` [L2 only], `delta_vs_expr`): `n_test_perturbations`, estimate, 95% bootstrap
  interval (2,000 resamples; `ci_unit` = `cluster_group` for the CORUM-group splits, otherwise `perturbation`; the perturbation-level
  interval is always given as well), SD over repeats and folds, label vs reference.
- `results/paired_differences.tsv` — the `delta_vs_mean` and `delta_vs_expr` rows of the above.
- `results/pairwise_arm_differences.tsv` — every pair of ranked arms, goodness difference (sign-adjusted so positive = `arm_a` better) with interval.
- `results/rank_change_summary.tsv` (+ `rank_change_counts.tsv`) — ordering changes between metrics, raw vs relative summaries, and splits.
- `results/label_vs_mean_by_metric.tsv`, `results/label_vs_mean_by_split.tsv`, `results/label_change_summary.tsv` — better / not distinguishable / worse than the mean baseline.
- `results/lambda_selected.tsv` — selected ridge strength per arm (fraction of fits at the grid maximum = "collapsed to the mean baseline").
- `results/coverage.tsv`, `results/coverage_test_sets.tsv` — perturbed-gene coverage per embedding and test-set sizes.
- `results/headline_primary.tsv` — wide view of the primary configuration (read-out = pca10; intersection coverage).

Conventions: `l2_top1000` lower is better; `pearson_top1000` / `pearson_all` are Pearson correlations of predicted vs observed change
(Pearson-delta) and are undefined (NA) for `no_change`. `delta_vs_mean` = arm − `mean_baseline` on identical test perturbations and folds.
`random_d*_avg` = average of per-perturbation scores over the three random-embedding seeds.
- `scripts/08_print_headline.py` prints compact views of `summary_long.tsv`; `scripts/09_independent_check.py` re-computes one stored fold
  with scikit-learn (max abs difference 3e-7; `logs/09_independent_check.json`).

## What ran
| task | jobs (failed) | wall time | workers |
|---|---|---|---|
| `norman` | 750 (0) | 32 s | 16 × 1 thread |
| `replogle_k562_essential` | 1,125 (0) | 491 s | 16 × 1 thread |
| `replogle_rpe1_essential` | 1,125 (0) | 871 s | 16 × 1 thread |
| `xline` | 572 (0) | 248 s | 16 × 1 thread |

K562 and RPE1 overlapped (32 cores) until the coordinator asked for ≤ 16 cores / one job at a time; everything after that complied
(see `PROTOCOL.md` amendment A1 and `RECEIPT.json`). Nothing was dropped; no arm failed.

## Denominators
Perturbed genes covered — K562: scGPT 1,073 / Geneformer 1,080 / UCE 1,071 / expression arms 412 of 1,092; RPE1: 1,519 / 1,529 / 1,516 / 651
of 1,543. Primary test sets (`intersection_all`): K562 399, RPE1 632, cross-line 204 shared genes (2,832 shared read-out genes),
Norman 100 singles / 123 doubles. Secondary (`intersection_fm`): K562 1,067, RPE1 1,510, cross-line 826. See `results/coverage.tsv`.

## Main results (primary configuration: `intersection_all`, read-out = pca10; Δ = arm − mean baseline, 95% bootstrap interval)
`l2_top1000` (lower = better):

| evaluation | n | mean baseline | no change | best embedding arm (Δ) | FM arms better / n.d. / worse than mean (of 5) | expression PCA10 vs mean | random embeddings |
|---|---|---|---|---|---|---|---|
| K562, random perturbations | 399 | 4.264 | 4.647 | UCE ESM2 input 4.004 (−0.260 [−0.326, −0.199]) | 5 / 0 / 0 | −0.169 [−0.230, −0.116] better | = mean (|Δ| ≤ 0.001) |
| K562, held-out CORUM components (`group_strict`) | 399 | 4.280 | 4.647 | UCE ESM2 input 4.194 (−0.085 [−0.168, −0.042]) | 1 / 4 / 0 | +0.080 [−0.007, +0.122] n.d. | = mean |
| K562, held-out primary complexes (`group_primary`) | 399 | 4.293 | 4.647 | UCE ESM2 input 4.098 (−0.195 [−0.342, −0.067]) | 5 / 0 / 0 | −0.083 [−0.149, −0.022] better | = mean |
| RPE1, random | 632 | 5.598 | 7.538 | UCE ESM2 input 5.308 (−0.290 [−0.363, −0.220]) | 5 / 0 / 0 | −0.142 [−0.193, −0.091] better | = mean |
| RPE1, `group_strict` | 632 | 5.617 | 7.538 | scGPT CP 5.474 (−0.143 [−0.215, −0.116]) | 5 / 0 / 0 | −0.014 [−0.041, +0.001] n.d. | = mean |
| RPE1, `group_primary` | 632 | 5.604 | 7.538 | UCE ESM2 input 5.372 (−0.231 [−0.320, −0.139]) | 5 / 0 / 0 | −0.072 [−0.099, −0.042] better | = mean |
| train RPE1 → test K562, unseen genes | 204 | 5.318 | **4.051** | none (best: Geneformer 5.398, +0.080 [+0.023, +0.136]) | 0 / 0 / 5 | +0.113 [+0.033, +0.201] worse | = mean |
| train K562 → test RPE1, unseen genes | 204 | 7.232 | 7.989 | none (best: Geneformer 7.227, −0.005 [−0.017, +0.006]) | 0 / 2 / 3 | +0.003 [−0.018, +0.023] n.d. | = mean |

Reading:
1. **Within a cell line, random hold-out:** all five frozen FM gene representations and the expression-derived embedding beat the mean
   baseline, but by only 2.5–6% of the baseline L2 (K562 −0.125 to −0.260 on 4.264; RPE1 −0.140 to −0.290 on 5.598). Random embeddings of any
   dimension collapse onto the mean baseline (λ selected at the grid maximum in 42–52% of fits). The UCE arm that does best is its
   ESM2 protein-embedding *input* (identical for the 4- and 33-layer checkpoints); the two checkpoint-specific token-encoder projections
   are not better than that input in the random split. scGPT CP and UCE-4L are not distinguishable from the expression PCA10 embedding on K562
   (scGPT −0.009 [−0.044, +0.026]); Geneformer V1-10M is worse than it (+0.044 [+0.018, +0.073]); UCE ESM2 input is better (−0.091 [−0.140, −0.041]).
2. **Held-out functional groups:** on K562 the advantage shrinks to about one third and only 1 of 5 FM arms stays distinguishable from the
   mean on L2 (cluster-bootstrap interval); the expression-derived embedding loses its advantage in both lines (it is selected at
   λ = grid maximum, i.e. "predict the mean", in 36% / 56% of K562 / RPE1 fits). On RPE1 all 5 FM arms stay better on L2 (−0.116 to −0.143).
3. **Other cell line:** no embedding beats the mean of the training line on L2 in either direction, and for K562 as the target the
   "no change" predictor (4.05) beats both the RPE1 mean (5.32) and every embedding — the trivial comparator that is hardest to beat
   changes with the split.
4. **Metric dependence:** in RPE1→K562 all 5 FM arms are *worse* than the mean baseline by L2 and *better* by Pearson-delta
   (Δ +0.004 to +0.009; 43 of 78 arm pairs are ordered oppositely by the two metrics with both intervals excluding 0).
   `copy_same_gene` (seen variant) is the extreme case: Pearson-delta 0.400 vs 0.294 for the mean, L2 6.93 vs 5.42.
   In K562→RPE1 the sign is reversed (FM arms worse on Pearson-delta). On RPE1 within-line the L2 gains come with Pearson-delta
   gains ≤ 0.005.
5. **Norman (secondary):** unseen single CRISPRa perturbations (n = 100): 1 of 5 FM arms (UCE 4-layer token encoder, −0.048 [−0.089, −0.008])
   and neither expression arm beats the mean (3.170). Doubles, random hold-out (n = 123): every embedding beats the mean (4.756) by
   ≈ −1.9, but so do random 256–5,120-dimensional embeddings (−1.908) and the additive baseline is best (2.722, −2.034 [−2.317, −1.752]);
   the embedding content is irrelevant there because the sum-of-gene-vectors encoding lets the linear model learn per-gene effects.
   Doubles with a held-out gene (n = 123): scGPT −0.867, UCE ESM2 −0.854, Geneformer −0.546 vs random-5120 −0.729; scGPT beats
   random-5120 on L2 (+0.138 [+0.047, +0.231] goodness) but not on Pearson-delta (+0.002 [−0.010, +0.014]).

## Ordering changes (primary configuration, Replogle + cross-line unseen; 13 ranked arms = 78 pairs per comparison)
- Between metrics (24 comparisons = 8 evaluations × 3 metric pairs): top-ranked arm differs in 6; 298 of 1,872 arm pairs discordant, 86 of
  them "supported" (opposite sign with both intervals excluding 0) — all 86 in RPE1→K562 (43 for each of the two L2-vs-Pearson
  comparisons); within a cell line no metric reversal is supported.
- Between splits (36 comparisons): top-ranked arm differs in 17, top FM arm in 15; 926 of 2,808 pairs discordant, 262 supported — almost all
  supported reversals involve the cross-line split (within-line random vs CORUM splits: 0–2 supported reversals each).
- Label vs mean baseline (7 embedding arms × 3 metrics × 2 evaluation lines = 42 cells, across random / group_strict / group_primary /
  cross-line unseen): the label changes in 32 cells (L2: 14 of 14; each Pearson metric: 9 of 14).
- Raw vs baseline-relative: identical by construction for mean differences on a shared test set. With win rate or the L2 ratio the top arm
  changes in 15 of 32 comparisons. With native coverage (each embedding on its own genes) the top arm by raw score vs by Δ-vs-own-baseline
  differs in 9 of 9 RPE1 comparisons (raw: the expression arm, evaluated on its easier 651-gene subset, looks best; relative: an FM arm)
  and 0 of 9 K562 comparisons.
- Read-out sensitivity (identity instead of pca10): 364 of 423 labels unchanged; no "better" ↔ "worse" flips except 4 cells.

## Limits (read before using the numbers)
- The FM arms are **frozen, context-free gene/token embeddings** read from the checkpoints, used as the perturbation embedding of a linear
  model. This is not in-silico perturbation with the models and not fine-tuning (no GPU); it says nothing about fine-tuned scGPT/Geneformer/UCE.
  For UCE the best arm is ESM2 (a protein language model input), not something UCE learned.
- `intersection_all` is small (399 / 632 of 1,092 / 1,543) because the reference's expression-derived embedding needs the perturbed gene
  among the 5,000 read-out genes; `intersection_fm` (1,067 / 1,510) gives the same qualitative picture without the expression arms.
- `group_strict` has one giant CORUM component (≈ 45–49% of perturbed genes); its cluster-bootstrap intervals rest on few large groups.
- Effects are small relative to the baseline, intervals are descriptive (no multiplicity control), "better" labels with |Δ| < 0.001 occur
  for random arms and are not meaningful. One GEARS-processed object per cell line, pseudobulk level, 5,000 HVG read-outs.
- Deviations from the reference paper are listed in `PROTOCOL.md` §11; `ref_lpm_fixed` is the literal reference estimator for orientation.
