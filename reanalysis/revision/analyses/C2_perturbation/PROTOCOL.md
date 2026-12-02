# Workstream C2 — perturbation-effect prediction as a second evaluation-sensitivity task

Protocol version 1.0 (frozen before any model is fitted on any perturbation data).
Manuscript: ADVS-26-20257 (CellCleanroom), reviewer comment R2.2.
Server directory: `R/claude_v1/C2_perturbation/` (R = `/mnt/me4_das/hchi/codex_projects/cellcleanroom_repair_20260928/work/as_revision_20261102`).

## 0. Status at freeze
Done before freezing, none of which fits a model or looks at prediction performance:
download + checksum of data, extraction of frozen embedding matrices, pseudobulking, and gene-set/coverage/group-structure
diagnostics (`results/DESIGN_DIAGNOSTICS.json`; uses gene identifiers, vocabularies and the CORUM table only).
Not done: any regression fit, any metric, any inspection of perturbation responses.
Any change after the freeze goes into a dated "Amendments" section appended to this file (the frozen text above it is not edited);
no amendment may be motivated by test performance of a method.

## 1. Question
Does the conclusion "which gene representation predicts unseen perturbation effects best" depend on
(i) the split definition (random perturbations vs held-out functional groups vs another cell line),
(ii) the trivial comparator (mean of training perturbation effects; "no change"), and
(iii) the metric (L2 vs Pearson-delta; top-expressed vs all read-out genes; raw vs baseline-relative)?
This is the perturbation analogue of the manuscript's annotation analyses (held-out unit, majority-label prior, accuracy vs macro recall).
No foundation model is fine-tuned or run on cells (server has no GPU); only frozen, context-free gene representations are compared
inside one fixed linear model. A null/negative result (no representation beats the mean baseline) is a valid outcome and will be reported as such.

## 2. Reference framework
Ahlmann-Eltze C, Huber W, Anders S. *Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear
baselines.* Nat Methods 22(8), 1657–1661 (2025), doi:10.1038/s41592-025-02772-6, PMID 40759747. Code: https://github.com/const-ae/linear_perturbation_prediction-Paper,
commit `bfa6eeea2bd145a1af2ec0127a2e808cc38456a9` (cloned to `data/ref_code/`, read only, not executed).
Taken from it: data objects (GEARS-processed `perturb_processed.h5ad`), pseudobulk = per-condition mean of the log-normalised `X`,
control baseline = mean of `X` over `ctrl` cells, change = pseudobulk − baseline (`benchmark/src/run_linear_pretrained_model.R`);
model Y ≈ G W Pᵀ + b with G = top-10 PCA gene scores of the training pseudobulks and ridge 0.1; the "training_data" perturbation
embedding = the row of that PCA belonging to the perturbed gene; the mean-of-training prediction (`run_mean_prediction.R`);
metrics on the 1,000 genes with the highest control expression: L2 = sqrt(Σ(pred−obs)²) and Pearson-delta = cor(pred−ctrl, obs−ctrl)
(`notebooks/single_perturbation_analysis.Rmd`).

## 3. Data (public; server only)
GEARS-processed objects from Harvard Dataverse (the same objects the reference paper loads through GEARS `PertData`):

| dataset | Dataverse file id | zip md5 (Dataverse = local) | perturbations (non-ctrl) | read-out genes |
|---|---|---|---|---|
| Replogle 2022 K562 essential CRISPRi (`replogle_k562_essential`) — primary | 7458695 (doi:10.7910/DVN/BD93JY) | 84eed779531de88f83d3eb16a773a261 | 1,092 single | 5,000 |
| Replogle 2022 RPE1 essential CRISPRi (`replogle_rpe1_essential`) — primary | 7458694 (doi:10.7910/DVN/BD93JY) | 169370a8da6093470f122172ab30f7c5 | 1,543 single | 5,000 |
| Norman 2019 K562 CRISPRa (`norman`) — secondary | 6154020 (GEARS default URL) | cdc41d6050e619c37fd9dd44d440e2b4 | 105 single + 131 double | 5,045 |

sha256 of zips, h5ad files and derived pseudobulk matrices are in `data/SOURCES.json`. Condition names are normalised by sorting
constituents and dropping the `ctrl` token. Functional groups: CORUM human complexes, current release served by
`https://mips.helmholtz-muenchen.de/fastapi-corum/public/file/download_current_file?file_id=human&file_format=txt`
(Last-Modified 2026-04-14, 5,628 complexes, sha256 5e40556e…0282).

## 4. Representations of the perturbed gene (P) — all frozen
| arm | source | dim | key |
|---|---|---|---|
| `scgpt_cp` | scGPT CP `best_model.pt`: `encoder.embedding.weight` followed by `encoder.enc_norm` LayerNorm (= `model.encoder(gene_ids)`, as in the reference's `extract_gene_embedding_scgpt.py`) | 512 | gene symbol (`vocab.json`) |
| `geneformer_v1_10m` | Geneformer V1-10M `model.safetensors`: `bert.embeddings.word_embeddings.weight` | 256 | Ensembl ID (`token_dictionary_gc30M.pkl`); perturbed symbol → Ensembl via the dataset's own `var` index if the symbol is a read-out gene, otherwise via `gene_name_id_dict_gc30M.pkl` |
| `uce_esm2_input` | UCE ESM2 protein embedding per human gene symbol as shipped with uce-model (identical for the 4- and 33-layer checkpoints; verified equal to the human block of `all_tokens.torch`) — this is the primary UCE arm | 5120 | gene symbol |
| `uce4l_token_encoder`, `uce33l_token_encoder` | model-specific but context-free: the checkpoint's token encoder `LayerNorm(GELU(Linear(L2-normalised ESM2)))` (`TransformerModel.encoder` in uce/model.py), i.e. the vector that enters the transformer for that gene; reported as a described variant | 1280 | gene symbol |
| `expr_trainPCA10` | expression-derived, exactly the reference's "training_data" perturbation embedding: row of the perturbed gene in the top-10 PCA gene scores of the training pseudobulks (training perturbations + ctrl; recomputed in every outer and inner training set). Defined only when the perturbed gene is itself a read-out gene. **Designated expression comparator.** | 10 | read-out symbol |
| `expr_trainPCA50` | same with 50 components (sensitivity: the 10-dim choice should not handicap the expression arm) | 50 | read-out symbol |
| `random_d{10,256,512,1280,5120}_s{1,2,3}` | i.i.d. N(0,1) vector per gene, fixed per (dim, seed) with `numpy.random.default_rng(7000000 + 10·dim + seed)` over the sorted union of all perturbed genes of the three datasets (same vector for a gene in every dataset); dims match the arms above | — | all genes |
| `mean_baseline` | no embedding: mean of the training perturbations' changes (analogue of the majority-label prior) | — | all |
| `no_change` | no embedding: predicted change = 0 (predict control). Pearson-delta is undefined (constant prediction) and reported as NA | — | all |
| `ref_lpm_fixed` | literal re-implementation of the reference `lpm_selftrained` (G = P = training PCA10, ridge 0.1 on both sides, no standardisation, ctrl included as a zero-embedding training column) — an anchor for comparability with the publication, not tuned | 10 | read-out symbol |
| `additive` (Norman doubles only) | sum of the two single-perturbation changes observed in training | — | both singles in training |

Symbols are matched exactly as shipped (no alias rescue). A double perturbation is embedded as the sum of its two gene vectors.
Checkpoint sha256 are recorded in `data/embeddings/EMBEDDING_RECEIPT.json` and compared with
`R/provenance_validation_v2/CHECKPOINT_BINDINGS.json` (Geneformer V1-10M, UCE 33-layer), `R/controlled_encoders_v2/inputs_01/ASSET_AUDIT.json`
(scGPT CP, UCE 4-layer, token files) and the official UCE Figshare v5 md5 list.

## 5. Model (identical for every embedding arm)
For a training set of n conditions with change matrix Y (n × genes) and perturbation embedding P (n × d):
1. Standardise P with training statistics only: subtract the training mean vector; divide by one scalar so that the mean squared row norm is 1.
2. b = mean of the training changes (per gene); Yc = Y − b.
3. Ridge regression of Yc on P in dual form: Ŷc(test) = P_test Pᵀ (P Pᵀ + λ I)⁻¹ Yc.
4. Read-out projection as in the reference: Ŷc ← Ŷc · G (GᵀG + 0.1 I)⁻¹ Gᵀ, G = top-10 PCA gene scores of the training pseudobulk
   expression (training perturbations + ctrl, columns centred) — "readout = pca10" (**primary**). Sensitivity: "readout = identity" (step 4 skipped).
5. Predicted change = b + Ŷc. With λ → ∞ every arm converges to `mean_baseline`.
Steps 1–3 followed by 4 are the reference estimator W = (GᵀG+λI)⁻¹Gᵀ Yc P (PᵀP+λI)⁻¹ written in dual form, with two documented
differences: P is centred/scaled (so one λ grid is meaningful for 10- to 5,120-dimensional embeddings) and ctrl is not used as a
zero-embedding training column. `ref_lpm_fixed` keeps the reference's exact form.

**λ:** grid {1e-4, 1e-3, …, 1e4} (9 values), same for all arms. Chosen per arm, per outer training set and per read-out mode by inner
5-fold cross-validation inside the training set only (inner folds follow the same rule as the outer split: random for random, grouped
for grouped; inner fold seed = 1000 + 10·repeat + outer fold), minimising the mean squared error of the predicted change over all read-out genes; ties → larger λ.
Embeddings that depend on training data (`expr_trainPCA*`) and G are recomputed inside each inner training set.
K = 10 and the G-side ridge 0.1 are fixed from the reference, not tuned.

## 6. Coverage sets ("shared support")
Known at freeze (identifiers only): perturbed genes covered — K562: scGPT 1,073 / Geneformer 1,080 / UCE 1,071 / expression (gene is a
read-out gene) 412 of 1,092; RPE1: 1,519 / 1,529 / 1,516 / 651 of 1,543; Norman genes: 100 / 105 / 100 / 105 of 105.
- `intersection_all` (**primary**): perturbations covered by scGPT ∩ Geneformer ∩ UCE ∩ expression — K562 399, RPE1 632, Norman 100 singles + 123 doubles. All arms.
- `intersection_fm` (secondary): covered by the three foundation-model vocabularies — K562 1,067, RPE1 1,510. All arms except the expression arms.
- `native` (secondary): each embedding on everything it covers (scGPT / Geneformer / UCE / expression sets above), with `mean_baseline` and `no_change` recomputed on exactly the same train/test perturbations.
Fold assignments are drawn once on the full perturbation list of a dataset and then restricted to a coverage set, so the same
perturbation is always in the same fold.

## 7. Splits
**a. `random`** — 5-fold over perturbations, 5 repeats (seeds 1–5).
**b. `group_strict`** (primary grouped split) — two perturbed genes are linked when they co-occur in ≥ 1 CORUM complex; groups = connected
components among the dataset's perturbed genes (genes in no complex are singletons). Whole groups are held out; 5 folds, 5 repeats;
groups are shuffled per seed, sorted by size and assigned greedily to the currently smallest fold. Known at freeze: one giant component
(K562 531/1,092; RPE1 693/1,543 genes), so one fold per repeat is much larger — accepted, no parameter is introduced to break it up.
**b2. `group_primary`** (secondary) — partition by "primary complex" = the CORUM complex containing the gene that has the most perturbed-gene
members in that dataset (ties → lowest complex id; ≥ 2 perturbed members required; otherwise singleton); same fold construction.
Less strict (genes sharing a smaller complex can be separated), more balanced.
**c. `xline_unseen`** (primary cross-line) — train on cell line A, test on line B (both directions). Read-out genes = the 2,832 genes
shared by both objects; test genes = perturbed in both lines and covered (826 for `intersection_fm`; 204 for `intersection_all`, which
additionally requires the gene to be a shared read-out gene). 5 folds × 5 repeats over the test genes: the model is fitted on all
covered line-A perturbations except the fold's genes and evaluated on line B's observed change for the fold's genes (neither the gene
nor the cell line seen). `mean_baseline` = mean of the line-A training changes. Inner CV for λ: random 5-fold within line A.
**c2. `xline_seen`** (secondary) — same but line A's perturbation of the same gene stays in training; extra comparator
`copy_same_gene` = line A's observed change for that gene.
**Norman (secondary):** `single_random` (5-fold × 5 repeats over single perturbations, training on singles only);
`double_random` (5-fold × 5 repeats over doubles; all singles and the other doubles in training; `additive` comparator applies);
`double_gene_holdout` (5-fold × 5 repeats over genes; all conditions containing a held-out gene are removed from training; test = doubles
with ≥ 1 held-out gene; `additive` not computable → NA). No CORUM split for Norman (105 CRISPRa targets, mostly transcription factors).

## 8. Metrics (per held-out perturbation, on changes relative to that dataset's control)
`l2_top1000` (lower is better), `pearson_top1000`, `pearson_all` (all read-out genes; higher is better); "top1000" = 1,000 read-out genes
with the highest control expression in the evaluated cell line (for cross-line: among the shared genes, by the test line's control).
Each is reported raw and baseline-relative (`delta_vs_mean` = arm − `mean_baseline` on the identical test perturbations and folds);
additionally the reference's ratio `l2_top1000 / l2_top1000(mean)` and the win rate (fraction of perturbations on which the arm beats the mean baseline).

## 9. Statistics
- Per-perturbation score = average over the 5 repeats (each perturbation is tested once per repeat). Point estimate = mean over perturbations.
- 95% percentile intervals from 2,000 bootstrap resamples (seed 20261125) of held-out perturbations; for grouped splits the primary
  interval resamples whole groups (cluster bootstrap) and the perturbation-level interval is given alongside. Spread over repeats
  (SD of repeat-level means) and over folds (SD of fold-level means) is reported.
- Paired differences (same perturbations, same folds): every arm vs `mean_baseline` (all coverage sets) and vs `expr_trainPCA10`
  (`intersection_all` only), with the same bootstrap. Labels: "better"/"worse" when the 95% interval of the paired difference excludes 0, else "not distinguishable".
- Random embeddings: each seed is reported, plus the across-seed average of per-perturbation scores per dimension (`random_d*_avg`).
- No hypothesis-test p-values and no multiplicity correction are claimed; intervals are descriptive.

## 10. Ordering-change summary
Ranked set = the five foundation-model arms, `expr_trainPCA10`, `expr_trainPCA50`, `random_d*_avg` (5) and `mean_baseline`
(`no_change` is listed separately because Pearson-delta is undefined for it). For every dataset × split × coverage × read-out:
(i) between metrics (3 metric pairs), (ii) between raw and baseline-relative summaries, (iii) between splits (random vs group_strict vs
group_primary vs xline) — report whether the top-ranked arm is the same, Kendall τ, the number of discordant arm pairs, and the number of
"supported" discordant pairs (pairs whose paired-difference 95% intervals exclude 0 with opposite sign in the two conditions).
Note fixed in advance: on identical test perturbations, ranking by mean raw score and by mean `delta_vs_mean` is identical by construction;
raw-vs-relative re-ordering can therefore only arise (a) across `native` coverage sets, where each arm has its own test set and its own
baseline, and (b) for the ratio and win-rate summaries. Both are counted and this restriction is stated in the result tables.
(iv) For each arm: whether its label vs the mean baseline (better / not distinguishable / worse) changes between metrics and between splits.

## 11. Deviations from the reference paper (decided before any fit)
FM embeddings are used as the perturbation embedding P (the reference used scGPT/scFoundation embeddings as G); λ is tuned by nested CV
on a common grid instead of fixed 0.1; P is standardised; own 5-fold splits instead of the GEARS "simulation" split; exact
eigendecomposition instead of irlba; GEARS `norman` object (5,045 genes) instead of the scFoundation 19,264-gene Norman object; 5-fold CV
over doubles instead of the reference's half/quarter/quarter split; `mean_baseline` excludes the ctrl column from the mean.

## 12. Stopping rules / honesty
If a dataset, checkpoint or resource cannot be obtained or verified, that arm is stopped and reported, not substituted.
No arm is re-tuned, re-scaled or re-defined after test results are seen. Failures and dropped analyses are listed in `RECEIPT.json`.
Compute: ≤ 16 threads per job, ≤ 2 jobs at once.

## 13. Deliverables
`PROTOCOL.md` + `PROTOCOL.sha256`, `scripts/`, `envs/C2` export, `data/SOURCES.json`, per-perturbation scores (server only, gz TSV),
`results/summary_long.tsv` (per dataset/split/coverage/readout/arm/metric with n and intervals), `results/paired_differences.tsv`,
`results/coverage.tsv`, `results/rank_change_summary.tsv`, `results/label_change_summary.tsv`, `results/lambda_selected.tsv`,
`RECEIPT.json`, `README.md`. No figures.

---
## Amendments and clarifications (appended after the freeze; the text above is unchanged — sha256 in `PROTOCOL.sha256`)

### A1 — 2026-11-25 (written after all runs finished). None of these changed a fit, a metric, a split, a grid or an arm, and none was motivated by a method's test performance.
1. **Concurrency only.** K562 and RPE1 were first run concurrently (2 × 16 single-threaded workers). On the coordinator's request (shared-server load) every later run used ≤ 16 single-threaded workers, one job at a time. An automatically queued cross-line job was killed seconds after it started and rerun alone; no partial output was used.
2. **Run order.** Norman (secondary) was run first as the pipeline shakedown; no code change followed, so that output is final.
3. **Implementation details the frozen text left open** (all fixed in `scripts/05_run.py` / `06_summarize.py` before the Replogle and cross-line outputs were looked at, except 3e which is a reading aid):
   a. Cross-line: embedding lookups use the training line's table. Three (gene, arm) pairs — NARS, QARS, ZNRD1 for Geneformer — are covered in only one of the two objects because the Ensembl-ID route (§4) needs the symbol to be a read-out gene there; test-set sizes are unaffected (826 / 204 in both directions).
   b. `xline_seen` is one deterministic fit per direction (no repeats); λ by random inner 5-fold with seed 1000.
   c. Norman inner CV mirrors the outer rule: `double_random` — inner folds over the training doubles, singles always in inner training; `double_gene_holdout` — inner folds over training genes. A double whose two genes fall in different outer folds is tested twice per repeat (1 unseen gene each time); its score is the average over all its test instances (`extra` column gives `n_unseen`).
   d. Ordering analysis: Kendall τ-a; win rate of `mean_baseline` against itself is set to 0.5 so that it can be ranked; cross-line rankings are compared with the *evaluation* line's within-line `random` and `group_strict` rankings (different perturbation sets — stated in the table); pairwise arm-vs-arm intervals use the same bootstrap as §9 (cluster bootstrap for grouped splits).
   e. Native coverage: the three UCE arms share one coverage set (`native:uce`), the two expression arms and `ref_lpm_fixed` share `native:expr`. SD over repeats/folds is not computed for the seed-averaged `random_d*_avg` rows (it is given for every individual seed).
4. **Not done:** verification of the unpacked human ESM2 file against the member inside `protein_embeddings.tar.gz` was skipped (the file was instead verified to be value-identical to the human block of `all_tokens.torch`, whose md5 matches Figshare v5). The Enrichr CORUM library downloaded as a fallback was not used.
