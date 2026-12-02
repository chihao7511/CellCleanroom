# B2 — Transfer from several lung-parenchyma training references to one fixed query study (R2.7)

Status at freeze: no classifier has been fitted on study data and no prediction or accuracy exists. What has been done before this file was hashed: (1) count evidence (integer / non-negative / finite tests, per-gene detection, raw vs soupX layer for Meyer_2021); (2) panel selection from obs metadata; (3) extraction of the selected raw counts; (4) a code self-test on synthetic Poisson counts and a scorer self-test on seeded random label draws. The design below was fixed by the coordinator from the metadata screen (Workstream B); panel parameters follow from the stated rules and metadata only. Later changes are allowed only as dated amendments appended to `AMENDMENTS.md`.

## 1. Data

- Object: HLCA full, CELLxGENE dataset `9f222629-9e39-47d0-b83f-e08d610c7479`, version `5f863718-02a6-46cb-83e7-52be988b915b`, sha256 `ab7348fb57e9cf15077c60d9a62b990b92edf9a7028fead2675b3bb21c864308`; counts from `raw/X`; obs from the screen's parquet copy.
- Eligible cell (identical to screen population B): `development_stage` adult with recorded age, `disease == normal`, `suspension_type == cell`, 10x 3′ or 5′ assay, `tissue == lung parenchyma` or `tissue == lung` with no region recorded (airway / nose regions and BALF / brush / scraping excluded).
- Labels: `ann_level_3` as stored. Core studies carry the manual consensus label. Meyer_2021 and Schiller_2021 carry the kNN-transferred label kept by the atlas when its uncertainty is below 0.2; their `Unknown` cells are outside every label set. These two references are flagged `transferred` in every table.
- Label sets: **L8** (primary) = AT2, Dendritic cells, EC venous, Fibroblasts, Macrophages, Monocytes, Secretory, T cell lineage. **L11** (secondary) = L8 + EC capillary, Mast cells, Multiciliated lineage. Cells with any other label are outside the scored and the training population for that label set.
- Query: Banovich_Kropski_2020, every eligible cell in the label set. L8: 89,004 cells, 37 donors (73.05 % of its 121,847 eligible cells). L11: 104,473 cells, 37 donors (85.74 %).
- References. Primary collection R-mixed-5: Misharin_Budinger_2018, Lafyatis_Rojas_2019, Teichmann_Meyer_2019 (manual), Meyer_2021, Schiller_2021 (transferred). Sensitivity (a) manual-3: the first three. Sensitivity (b) manual-5: the first three + Krasnow_2020 and Meyer_2019 (three donors each; sub-threshold; flagged small). Seven reference classifiers per condition; sensitivity collections reuse the same fitted classifiers and are reported separately.

## 2. Count evidence and the rule for dropping a study

A study is dropped if its `raw/X` values for eligible cells are not all finite, non-negative and integer-valued, or if the file shows that `raw/X` holds corrected rather than per-cell raw counts. Normalized values are never substituted.

Result (`results/COUNT_EVIDENCE.json`, all eligible cells, 383,690): all eight studies pass — 0 non-finite, 0 negative, 0 non-integer stored values, smallest stored value 1, 59–67 % of stored values equal 1, no zero-total cell. No study is dropped.

Meyer_2021 needs a note. The HLCA paper states that ambient RNA removal had been run on this dataset before mapping. In the file the corrected matrix is stored separately in `layers/soupX` for exactly the Meyer_2021 cells (non-integer in 98 % of its stored values), while `raw/X` is integer-valued and different from it, so `raw/X` is not the corrected matrix. For four donors (A26, A32, A43, A47) the soupX total per cell is 0.97–0.99 of the raw total, as expected for ambient removal of that same matrix. For three 5′ donors the soupX total exceeds the raw total (median ratio A40 1.03, A44 1.01, A37 2.29), so there the two matrices do not derive from one another; why is not recoverable from the file (`results/COUNT_EVIDENCE_Meyer_2021_raw_vs_soupX_by_donor.tsv`). Meyer_2021 is retained on `raw/X` and this is carried as a limitation.

## 3. Gene axis (adaptation of the blood rule)

The blood analysis intersected the Ensembl IDs of three separate objects. Here all studies sit in one merged object whose var axis (55,329 IDs) is a union padded with zeros, so the literal rule would keep genes a study never quantified. The rule used instead: Ensembl gene IDs (`ENSG…`, `feature_biotype == gene`, unique) with a non-zero raw count in at least one eligible cell of **each** of the eight studies; sorted IDs. Result: 15,777 genes (`results/shared_features.tsv.gz`). Query expression enters only through this presence test, never through ranking.

## 4. Reference panels (metadata only; `scripts/02_select_panels.py`)

Recipe followed: `reference_extension_v1/DESIGN_RULES.json`, `reference_design.py`, `prepare_panels.py`, and the Methods section "Transfer from two training references to a fixed query atlas" in `unified_revision_stage12_v1/attempt03/working.docx`.

- Hash: `SHA256(salt + ":" + value)` in hex, ascending, ties by value. Donor salt `b2-lung-reference-donor-v1-42:<study>` on the complete `donor_id` string. Cell salt `b2-lung-reference-cell-v1-42:<study>:<label set>` on the obs name.
- Donors (chosen on L8-eligible cells, reused for L11): six per primary reference. A study with exactly six eligible donors uses all six. A study with more than six takes the first six by hash among donors with at least 300 L8-eligible cells. The two 3-donor studies use all three.
- Budget. Rule: the largest per-donor budget, rounded down to a multiple of 100, at which every primary reference keeps six donors. The sixth-largest donor counts are 4,814, 593, 266, 3,646 and 2,716, giving 200, which is below 300. As instructed for that case, panels therefore use a **common total of 1,800 cells per reference** (nominal 300 per donor × 6) with donor-balanced sampling: cells are assigned one at a time to the selected donors in hash order, skipping a donor once its eligible cells are exhausted. Consequence: every donor contributes 300 cells except in Teichmann_Meyer_2019 under L8, where donor 284C has 266 and the other five contribute 306–307. The 3-donor studies contribute 600 per donor (same total of 1,800).
- NATIVE: within each donor the first cells in hash order, up to the donor's quota; the label mix is whatever results.
- LABEL-MATCHED: same donors, same total, identical label totals for all seven references. Target proportions = componentwise minimum, over the **five primary references**, of the mean within-donor label proportions among the selected donors' eligible cells, normalized; totals by largest remainder (ties in label-name order). The target is defined from the primary collection only and then applied unchanged to the two small studies, so that one classifier per reference serves every collection.
  - L8 targets: AT2 294, Dendritic cells 50, EC venous 37, Fibroblasts 25, Macrophages 1,148, Monocytes 183, Secretory 34, T cell lineage 29.
  - L11 targets: AT2 276, Dendritic cells 51, EC capillary 11, EC venous 37, Fibroblasts 24, Macrophages 1,090, Mast cells 6, Monocytes 183, Multiciliated lineage 63, Secretory 30, T cell lineage 29.
  - Quotas per donor and label: the blood integer transport (donor totals fixed at the native quotas, label totals fixed at the target, capacities = available cells, hashed cost), cells taken in hash order within donor and label.
  - **Deviation from the blood rule.** The blood rule declares an infeasible transport NOT_ESTIMABLE. Here it is infeasible for Teichmann_Meyer_2019 (L8 and L11) and Meyer_2021 (L8), which would remove a primary reference from every matched comparison. Decided before any fit, from metadata only: for those panels the donor totals are relaxed by the smallest possible amount (stage 1 minimizes the total absolute deviation of donor totals; stage 2 minimizes the same hashed cost), label totals stay exact. Deviations: Teichmann_Meyer_2019 202 cells (L8; donor totals 183–408) and 204 cells (L11; 198–402); Meyer_2021 16 cells (L8; 292–308). Where the exact transport is feasible the relaxed program returns the identical panel (checked). Every matched panel carries `strict_blood_transport_feasible`, and every collection summary is also given for the strictly feasible references only, so the blood rule's reading is available without new fits. The first, strict-only selection is preserved in `results/attempt1_strict_transport_only/`; its 25 manifests are byte-identical to the corresponding final ones.
- A label absent from a panel would make that panel NOT_ESTIMABLE with no redraw. All 28 panels contain all labels. Smallest label counts: native L11 Misharin_Budinger_2018 has 1 Mast cell, 6 EC capillary and 6 T cells; matched L11 has 6 Mast cells and 11 EC capillary in every reference. These follow from the rules and are not adjusted.
- Frozen selection: `results/panels/PANELS.json` and the manifests it hashes; `results/donor_selection.tsv`, `results/donor_quotas.tsv`, `results/population_ledger.tsv`.

## 5. Classifier (unchanged from `reference_extension_v1/run_transfer.py`)

Raw counts on the shared axis; per cell scale to 10,000 over that axis and apply log1p (float64). For each reference panel separately: the 2,000 genes with highest population variance in that panel (ties by gene ID); centered, unscaled randomized PCA, 50 components, `random_state=42`; unweighted `LogisticRegression(C=1, solver="lbfgs", max_iter=2000)`. Query cells are projected with the reference's genes, centering and loadings; nothing is refitted and no query label is used. A convergence warning is an error: that fit is recorded as failed and is not rescued. scikit-learn 1.6.1, NumPy 2.2.6, SciPy 1.15.3; at most 8 threads; one fit at a time. Fits: 2 label sets × 2 compositions × 7 references = 28.

## 6. Outcomes

On the identical query cells of a label set, for every fitted classifier: donor-equal accuracy (mean over the 37 query donors of within-donor accuracy; primary), pooled accuracy, macro precision, macro recall, macro F1 over the frozen labels, per-label recall / precision / F1 / support, confusion counts, and the training-majority baseline.

Intervals: 10,000 resamples of the 37 query donors with replacement (`numpy.random.default_rng(2707)`, one draw matrix per label set shared by all statistics), predictions fixed, pointwise percentile limits with linear interpolation. In a draw, donor-equal accuracy is the mean of the drawn donors' accuracies and macro recall is recomputed from the drawn donors' pooled per-label counts.

- Every pair of references, per label set and composition: difference in donor-equal accuracy and in macro recall with interval. Also the change of each pair difference from native to matched composition, with interval.
- Per collection, label set and composition: spread (maximum minus minimum across references) of donor-equal accuracy and of macro recall, with interval. The spread of noisy estimates is biased upward; it is reported as a description.
- Per collection and label set: number of reference pairs whose order differs between native and matched composition, and between donor-equal accuracy and macro recall; each count also restricted to pairs whose two intervals both exclude zero.
- Primary collection: mean of the two transferred-label references minus mean of the three manual-label references, with interval. Two against three references; descriptive.
- Matched-composition summaries are given for all references and for the strictly feasible subset.
- No hypothesis test, no multiplicity adjustment, no significance claim.

## 7. Secondary: transfer matrix

Each NATIVE classifier also predicts the NATIVE panels of the other six references (same label set). Reported as training study × target study tables of donor-equal accuracy, pooled accuracy and macro recall (over labels present in the target). These rotating targets are small (1,800 cells; 6 or 3 donors; some labels with a handful of cells) and get no intervals.

## 8. Chemistry

Chemistry is confounded with study and is not corrected. Query: 5′ (34 donors v1, 3 donors v2). References: Misharin_Budinger_2018, Teichmann_Meyer_2019, Krasnow_2020, Meyer_2019 3′ v2; Lafyatis_Rojas_2019 3′ v2 (4 donors) and v1 (2 donors); Schiller_2021 3′ v3; Meyer_2021 mixed. In Meyer_2021 chemistry is fixed within donor (A26, A32 3′ v2; A37, A40, A43, A47 5′ v1 among the six selected), so chemistry-specific Meyer_2021 classifiers would be 2-donor and 4-donor panels and are **not fitted**. Pre-stated descriptive split without any refit: when Meyer_2021's native panel is a target in the transfer matrix, results are also given by the assay of the target cells; the assay composition of every panel is tabulated; query-donor accuracies are listed with the donor's assay.

## 9. Interpretation limits carried into every output

- All labels come from one harmonized HLCA annotation. Differences in label definition between references are largely removed by design; what remains is donor, protocol and composition.
- The query study was part of the embedding on which that annotation was built, and the transferred labels of Meyer_2021 and Schiller_2021 were predicted from the core, which contains the query.
- Intervals are conditional on the fitted predictions, the selected reference donors and cells; they contain no refitting or reference-donor selection uncertainty.
- Panels are small (1,800 cells, six donors; three donors for the two flagged studies), and several labels have few training cells.
- The HLCA is in the UCE and scCello training lists. That is irrelevant here: only expression classifiers are used.
- Meyer_2021 raw counts: see section 2.

## 10. Execution

Server only, directory `claude_v1/B2_lung_reference_transfer/`; source H5AD and screen outputs read-only. Order: `01_count_evidence.py`, `01b_meyer2021_raw_vs_soupx.py`, `02_select_panels.py`, `03_build_inputs.py`, self-tests, **freeze (`07_freeze.py`: sha256 of this file, UTC time, hashes of scripts, panels, inputs)**, `04_run_transfer.py run`, `05_score.py`, `06_independent_replay.py` (separate process, no shared code, recomputes metrics, contrasts and intervals from the gzip predictions). The runner refuses to start if this file or a frozen script has changed. Failed attempts are kept. No figures.
