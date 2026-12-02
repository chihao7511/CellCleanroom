"""Writes tables_v1/BUILD_NOTES.md from the build logs (sheet list, sources, check report) and fixed explanatory text.
Result numbers quoted in the notes are read from the built TSVs and logs."""
import json

import pandas as pd

from common import L, LOGS, OUT

TS = OUT / "tsv"


def sheet_table(tags):
    lines = ["| Table / sheet | Title | Rows | Script | Source files |", "|---|---|---:|---|---|"]
    for t in tags:
        for r in json.loads((LOGS / f"{t}.json").read_text()):
            ph = " (post hoc)" if r.get("post_hoc") else ""
            lines.append(f"| {r['sheet']} | {r['title'].split('. ', 1)[-1] if r['title'].startswith('Table') else r['title']}{ph} | {r['rows']} | `{r['script']}` | "
                         + "; ".join(r["sources"]).replace("|", "/") + " |")
    return "\n".join(lines)


def main():
    inv = pd.read_csv(LOGS / "investigation_6k_majority_baseline.tsv", sep="\t")
    gi = inv[(inv.task == "plasma_b_gi_secondary_control") & (inv.method == "counts")].iloc[0]
    single = sorted(inv[inv.same_single_majority_label].task.unique())
    r28 = pd.read_csv(LOGS / "reversals_28_vs_23.tsv", sep="\t")
    r11 = pd.read_csv(LOGS / "reversals_11_donor_weighted.tsv", sep="\t")
    rc = pd.read_csv(LOGS / "reversals_counts_by_threshold.tsv", sep="\t")
    s2c = pd.read_csv(TS / "S2c.tsv", sep="\t")
    fine = s2c[s2c["Label level"] == "fine"]
    dmr = fine.groupby("Cohort")["Macro recall, donor holdout minus random split [percentage points]"].agg(["min", "max"])
    dac = fine.groupby("Cohort")["Accuracy, donor holdout minus random split [percentage points]"].agg(["min", "max"])
    s3f = pd.read_csv(TS / "S3f.tsv", sep="\t")
    q = s3f[(s3f["Label level"] == "fine") & (s3f["Configurations compared"] == "32 factorial configurations") & (s3f.Cohort == "Lung")].set_index(["Endpoint", "Encoder"])
    s4b = pd.read_csv(TS / "S4b.tsv", sep="\t")
    e4 = s4b[(s4b["Scoring scope"] == "all query cells") & s4b["Representation"].isin(["Geneformer", "scGPT", "UCE 4-layer", "UCE 33-layer"])]
    te = e4[e4["Trend class"] == "toward encoder"].groupby(["Minus", "Endpoint"]).size()
    tn = lambda m, e: int(te.get((m, e), 0))
    chk = (LOGS / "CHECK_REPORT.txt").read_text().strip().splitlines()
    sup = {t: [r["sheet"] for r in json.loads((LOGS / f"{t}.json").read_text())] for t in ("S1", "S2", "S3", "S4", "S5", "S6")}
    n_sup = sum(len(v) for v in sup.values())
    rng = ", ".join(f"{v[0]}–{v[-1]}" for v in sup.values())
    e3c = pd.read_csv(L / "E3_input_truncation/results/tables/contrasts_long.tsv", sep="\t")
    thr_pp = f"{100 * e3c[e3c.family == "thread_noise_unmasked"].estimate.abs().max():.2f}"
    cc = json.loads((LOGS / "source_data.json").read_text())
    x = pd.read_csv(LOGS / "S2_cross_checks.tsv", sep="\t")
    thr = rc.iloc[:, 0].tolist()
    rev_first = r28[r28["First submission: sign reversed"] == "yes"]
    rev_now = r28[r28["Revision: sign reversed"] == "yes"]
    removed = r28[r28["Retained in the revision"] != "yes"]
    same = set(zip(rev_first.Task, rev_first.Method)) == set(zip(rev_now.Task, rev_now.Method))
    cF, cFa = "Fold level: accuracy, random minus group [percentage points]", "Fold level: baseline-adjusted difference [percentage points]"
    cD, cDa = "Donors weighted equally: random minus group [percentage points]", "Donors weighted equally: baseline-adjusted difference [percentage points]"
    cK, cS = "Opposite signs kept with donors weighted equally", "Both intervals exclude 0, on opposite sides"
    rev_lines = "\n".join(f"| {r['Task']} | {r['Method']} | {r[cF]:+.2f} | {r[cFa]:+.4f} | {r[cD]:+.2f} | {r[cDa]:+.2f} | {r[cK]} | {r[cS]} |" for _, r in r11.iterrows())

    txt = f"""# BUILD_NOTES — manuscript tables (tables_v1)

Built 2026-11-29 from existing result files; updated 2026-11-30 (Table 1 role column stated once per group, Table 2 remarks shortened, input truncation
added to S3 as S3h–S3i, lung references embedded with the four encoders added to S6 as S6j–S6l; `Source_Data.xlsx` rebuilt from the final figure source data with the current panel letters).
No analysis was rerun and no existing file was changed; everything written is inside
`revision_local/tables_v1/`. Every number in every table is read from a result file by a script in `tables_v1/scripts/`
(dataset names, column names, notes and other text are written in the scripts). Rebuild: `bash tables_v1/scripts/build_all.sh`.

Scope (set by the author on 2026-11-29): the supplementary tables are the numerical record of the analyses shown in the figures, six tables S1–S6.
Sheets that had been drafted for other stored results (results by disease status, accuracies of the seven original tasks and their common subset,
the earlier shared-gene and Tabula Sapiens three-factor experiments, the gut-screen summary, a reconciliation of the sign reversals) were removed
again and are not in the workbook; see section 9.

## 1. Files

| File | Content |
|---|---|
| `Table1.md`, `Table1.tsv` | Main Table 1: data used in the study |
| `Table2.md`, `Table2.tsv` | Main Table 2: training-record status of every dataset (replaces Figure 2G) |
| `Table3.md`, `Table3.tsv` | Main Table 3: the held-out group in the seven original tasks (the "Table 2" of the first plan) |
| `Supplementary_Tables_S1-S6.xlsx` | Contents sheet + {n_sup} table sheets ({rng}) |
| `Source_Data.xlsx` | Contents sheet + {len(cc)} panel sheets (Fig2A … Fig8H, FigS1A–C) |
| `tsv/<sheet>.tsv`, `tsv/SourceData_<sheet>.tsv` | every sheet as TSV, with the values of the workbook |
| `inputs_from_server/skin34k_01_summary.json` | stored summary of the skin cohort, copied unchanged from the analysis server (section 6.1) |
| `build_logs/` | sheet lists with sources (`S1.json` …), `S2_cross_checks.tsv`, the reversal investigation (`investigation_6k_majority_baseline.tsv`, `reversals_*.tsv`), `CHECK_REPORT.txt` |
| `scripts/` | `common.py` (paths, names, writers), `status_table.py`, `build_main_tables.py`, `build_S1.py` … `build_S6.py`, `build_supplementary.py`, `build_source_data.py`, `investigate_reversals.py`, `check_outputs.py`, `write_build_notes.py`, `build_all.sh` |

The training-record status became main Table 2 (it replaces Figure 2G), so the held-out-group table of the plan is Table 3.

## 2. Main tables: script and sources

{sheet_table(["main_tables"])}

## 3. Supplementary tables: script and sources of every sheet

Paths are relative to `revision_local/`; `../` is the revision folder `as_revision_20261102/`.

{sheet_table(["S1", "S2", "S3", "S4", "S5", "S6"])}

What each table holds beyond the first plan, within the same analyses: S1a gives one interval type (Wilson, as drawn in Figure 2B); S1c is the status table with the cell
counts behind the shares; S1d gives the design counts (listed, later, undetermined studies), the calls among the undetermined studies as one row per inventory, and the Geneformer
citation accounting; S2c puts the stored random-split results next to donor holdout; S3a–S3f and S4a–S4d carry accuracy next to macro recall (encoder-versus-configuration counts
in S3f, trend classes in S4b); S5c has every split, both datasets, three metrics, and the test perturbations per split next to the dataset totals; S6e–S6g hold all seven
fitted lung references with the five primary ones flagged; S6i also gives the spread without the reference with sparse labels, as stored in the same result files.

Added 2026-11-30, both analyses shown in the figures: **input truncation** (Figure 6B; post hoc), S3h = every arm (encoder, unmasked and masked expression baseline, published
and 5,000-gene configuration, both library-size variants, every cohort, label level and endpoint, with intervals) and the paired differences masked minus unmasked,
encoder minus unmasked and encoder minus masked; S3i = genes and share of counts reaching each encoder's input (source `E3_input_truncation/results/tables/`).
**Lung references embedded with the four encoders** (not post hoc: the protocol was fixed before any fit and does not call the analysis post hoc),
S6j = accuracy and macro recall of six representations x five references x two compositions, S6k = encoder minus each expression baseline (primary contrasts),
S6l = direction changes between the ten pairs of references (source `G1_reference_encoders/results/tables/`). The query of S6j–S6l is the 27-donor, 19,757-cell
matched lung cohort, not the 37-donor query of S6e–S6i; this is stated in the sheet titles. All of S6 uses the atlas study names
(Misharin_Budinger_2018 etc.), as do Tables 1–2. In Table 1 the lung matched cohort adds "also the query of the encoder reference experiment (Tables S6j–S6l)" to the shared role.

## 4. Source data

`scripts/build_source_data.py` writes one sheet per file in `figures_v1/final/source_data/` ({len(cc)} files; sheet `Fig<panel>`), values as stored (not rounded).
Text cells with internal codes (model, task, method, split, configuration and classifier codes) are replaced by neutral names; the two columns that point to result
files (`per_cell_file`, `interval_source`) are left as they are. The Contents sheet lists, for every panel, what it shows, every column with its meaning, whether it
contains post hoc content, and the source file. Panel descriptions follow `figures_v1/final/caption_notes/Figure<N>.md` and the docstrings of `figures_v1/scripts/fig<N>_final.py`.
Every column of every file has a written description (`C` for columns with one meaning, `CP` for meanings that depend on the panel); the build stops if a file has no
panel description or a column has none, and sheets of panels that no longer exist are not written (their TSVs are removed). Post hoc content is flagged for
{", ".join(r["sheet"] for r in cc if r["post_hoc"])}. Panel 8E (lung references embedded with the encoders) is not flagged; its query is the matched lung cohort
(27 donors, 19,757 cells), not the 37-donor query of 8C, 8D and 8F–8H, which its title and the Contents notes state.

## 5. Carried over without a located result file

- **Wording of the grouping variable** in Table 3 ("Anatomical tissue", "Gastrointestinal site", …): descriptive text carried over from the earlier Table 3;
  the group names themselves are in `fig38_retained_v1/source_data/3b_i_recorded_occupancy.csv`. Carried over, source file not located.
- **Year of publication** (Table 1): not in any result file. Parsed by the script from the manuscript reference list (`manuscript_v2/sections/08_references.md`);
  for the lung atlas studies from the Crossref table made for Figure 2G (`issued` date of the journal article). Schiller_2021 has no source article assigned and therefore no year.
  Meyer_2021 is given as 2022 (journal article issued 2022-12-21; preprint 2021-11-27; print 2023).
- **Names of the five lineages** in Table S6d are the Cell Ontology names of the CL identifiers in the result file, written in the script.
- **Dataset names, source names, role column** of Tables 1–3 are text written in the scripts. Table 1 states each role once per run of identical roles
  (Markdown: one bold heading row per part of the study, carrying the role when the whole part shares it; TSV: the part column stays filled, the role is
  left blank after its first row; a row whose role adds to the shared one shows only the addition, beginning "Also"). Table 2 gives short remarks (at most 14 words, counts carried over from the full remark); Table S1c keeps the full remarks.
- **Descriptions of the masks** in S3h–S3i are text written in the scripts.
- Donors and cells of the AIDA and OneK1K panels in the three-reference blood experiment are not in a result file that was found; Table 1 gives the panels of the two-reference experiment.

## 6. Investigations

### 6.1 Random-split results of the three matched cohorts (Table S2c)

All three exist as stored results of the same fits as donor holdout; nothing was recomputed.

| Cohort | File | What it holds |
|---|---|---|
| Blood | `../hiha_common_readback_v1/external_annotation_v2/common_primary/verified_endpoints_and_contrasts.csv` (local copy of the server file; same SHA-256 as recorded in `E1_scale_readout/results/INPUTS.json`) | both splits, expression and four encoders, three label levels, both scopes, intervals for macro recall and accuracy, paired difference donor minus random |
| Skin | server: `skin_annotation_production_v2/runs/skin34k_01/sessions/6ed92433bd964091ac34e1330514e693/summary/summary.json`, copied unchanged to `tables_v1/inputs_from_server/skin34k_01_summary.json` (SHA-256 `cba1d4aa…`, equal to the hash in `E1_scale_readout/results/INPUTS.json`); there was no local copy | both splits, two label levels, intervals for macro recall only |
| Lung | `D_lung_encoders/results/tables/annotation_results_long.tsv` | both splits, two label levels, intervals for macro recall only |

Fine labels, donor holdout minus random split: macro recall {dmr.loc['Blood', 'min']:+.2f} to {dmr.loc['Blood', 'max']:+.2f} points in blood, {dmr.loc['Skin', 'min']:+.2f} to {dmr.loc['Skin', 'max']:+.2f} in skin,
{dmr.loc['Lung', 'min']:+.2f} to {dmr.loc['Lung', 'max']:+.2f} in lung; accuracy {dac.loc['Blood', 'min']:+.2f} to {dac.loc['Blood', 'max']:+.2f}, {dac.loc['Skin', 'min']:+.2f} to {dac.loc['Skin', 'max']:+.2f} and
{dac.loc['Lung', 'min']:+.2f} to {dac.loc['Lung', 'max']:+.2f}. The 5,000-gene baseline was never fitted under the random split.

### 6.2 Why the two gastrointestinal-reference rows of `6k.csv` are identical before and after the subtraction

It is a property of the estimand, not an omitted subtraction and not a coding error.

- Chain of files: `fig456_retained_v1/prepare.py` takes the donor-weighted columns of `6k.csv` from `skin_exclusion_v1/attempt01/donor_intervals_rows.csv`,
  which `skin_exclusion_v1/analysis.py` copies from `initial_analysis_v1a/donor_balanced_conditional_bootstrap.csv`, written by
  `run_initial_reanalysis_v1a_frozen.py` (function `donor_values`).
- That function works per cell: for every cell scored under both the random split and group holdout it computes
  `raw = correct(random) − correct(group)` and `adjusted = raw − [baseline_correct(random) − baseline_correct(group)]`, averages cells within donor and donors with
  equal weight. The subtraction is applied, cell by cell.
- In the gastrointestinal reference the majority-class baseline predicts one and the same label ("IgA plasma cell") in every fold of both splits (checked in the stored
  predictions `analysis_inputs_v1a/runs/plasma_b_gi_secondary_control__*/predictions.csv.gz`). The baseline therefore scores a cell identically under both splits, the bracket is
  zero for each of the {int(gi.paired_cells):,} paired cells ({int(gi.paired_cells_with_nonzero_baseline_difference)} cells with a non-zero baseline difference), and adjusted equals raw
  for every donor (visible row by row in `initial_analysis_v1a/paired_donor_effects.csv`).
- The fold-level adjustment of {gi.prior_gap_fold:.2f} points in the same task (`6b.csv`) has another origin: fold means are averaged with equal weight, and the
  {int(gi.group_folds)} retained group folds are very unequal ({gi.group_fold_cells} scored cells; baseline accuracy {gi.group_fold_prior} percent). Their unweighted mean is
  {gi.prior_group_fold_mean:.2f} percent against {gi.prior_random_fold_mean:.2f} percent under the random split; pooled over cells the baseline accuracy of the group folds is
  {gi.prior_group_pooled_cells:.2f} percent, the same as under the random split. The fold-level reversal in this task thus reflects fold weighting and the composition of the held-out
  groups, and an analysis that holds the cells fixed cannot show it.
- Consequence for "5 of 11 keep opposite signs": the two gastrointestinal rows cannot keep opposite signs under cell pairing by construction. The same would hold for any task whose
  majority label is the same in every fold (also the {" and ".join({"myeloid": "myeloid", "tabula_sapiens_endothelium_warning": "Tabula Sapiens endothelium"}[t] for t in single if t != "plasma_b_gi_secondary_control")} tasks; none of their comparisons is among the 11 reversals).
  The Methods should say that the donor-weighted analysis is cell-paired and what that implies for these two rows.
- Evidence for all 23 comparisons: `build_logs/investigation_6k_majority_baseline.tsv` (`scripts/investigate_reversals.py`; it also reproduces the fold-level values of `6b.csv`
  from the predictions).

### 6.3 Which comparisons reversed sign, and whether they are the same as in the first submission

The 28-row table of the first submission was found: `../analysis_inputs_v1a/effects_all.csv` (the frozen reanalysis script asserts 28 rows and 11 reversals on it).
Compared with the 23 retained comparisons (`fig456_retained_v1/source_data/6b.csv`): the {len(removed)} removed comparisons are the five methods on the withdrawn skin epithelial reference;
{int((removed['First submission: sign reversed'] == 'yes').sum())} of them had reversed; the values of the 23 retained comparisons are identical in both files; the {len(rev_now)} reversals of the revision
are {'the same' if same else 'NOT the same'} {len(rev_first)} comparisons as in the first submission. Counts by size threshold ({thr} points) are {rc.iloc[:, 3].tolist()} of 23 now and {rc.iloc[:, 1].tolist()} of 28 then.
Full comparison: `build_logs/reversals_28_vs_23.tsv`.

The 11 reversals (fold level as in Figure 3D; donors weighted equally as in Figure 3F; `build_logs/reversals_11_donor_weighted.tsv`):

| Task | Method | Random minus group, fold level [points] | Baseline-adjusted, fold level [points] | Random minus group, donors equal [points] | Baseline-adjusted, donors equal [points] | Opposite signs kept | Both intervals exclude 0 |
|---|---|---:|---:|---:|---:|---|---|
{rev_lines}

By-product, not in any table: applying the size threshold to the fold-level values and then asking for opposite signs with donors weighted equally gives
{rc.iloc[:, 5].tolist()} reversals at {thr} points, of which {rc.iloc[:, 6].tolist()} have both intervals excluding 0; applying the threshold to the donor-weighted values gives
{rc.iloc[:, 7].tolist()} and {rc.iloc[:, 8].tolist()} (`build_logs/reversals_counts_by_threshold.tsv`). The two readings differ, so the text has to say which one it uses.

## 7. Inconsistencies found

Between result files: none in the numbers. `build_logs/S2_cross_checks.tsv` compares {len(x)} quantities held by two or three result files (E1/E1b, E2, the stored cohort summaries):
largest difference of a point estimate {x.max_abs_difference_estimate.max():.1e}, of an interval bound {x.max_abs_difference_interval.max():.1e}. Also asserted in the scripts: E1b repeats the E1 units exactly;
`paired_effects.csv` equals the per-run blood summaries; `original_points.csv` equals them too; the Wilson function reproduces the stored Wilson bounds; the fold-level reversal values are
reproduced from the stored predictions.

Between result files and the overview (`RESULTS_REVIEW_BY_COMMENT_CN.md`), the design file, the figure-derived tables or the task description:

1. Interval of 73.1%: the overview quotes the bootstrap interval (64.8–81.5), Figure 2B draws the Wilson interval (64.1–80.6). Table S1 uses Wilson throughout.
2. "Geneformer 108/108": the inventory has 112 citations, 111 articles, 108 resolved; the 3 unresolved are excluded (Table S1d).
3. Pooled share of cells in the corpus: the overview gives 91.8% (UCE) and 70.2% (scCello), the README of the cell-level coverage analysis gives 92.1% and 70.5% in its dataset table.
   Both are right for their denominators (datasets that join to the release versus all listed identifiers); the text should name one.
4. `figures_v1/derived/fig2G_status_matrix_final.tsv` (Figure 2G): the cell share mixes three definitions (all rows of the study including copies for Tabula Sapiens and the immune atlas,
   eligible cells for the lung study, dataset share for OneK1K) and shows AIDA v2 as "not listed, 0%". `A_provenance_validation/results/cohort_status.tsv` has AIDA v2 as undetermined with
   an earlier listed object, and `F_cell_level_coverage/results/cohort_coverage.tsv` has that object at 100% (UCE) and 80.6% (scCello) of its primary rows. Table 2 and Table S1c use one
   definition and the corrected row. The gastrointestinal atlas is "not listed" in that file although its study is listed through one object in both result files (section 8).
5. Meyer_2021 is a "later study" (negative) for Geneformer in the validation, although its preprint (2021-11-27) precedes the cutoff (2021-12-31); it was not called, so no count of calls
   changes; the denominator would be 118 instead of 119.
6. "Geneformer and scGPT are below every expression configuration": on macro recall they are never higher but not always lower (lung: interval includes 0 for
   {int(q.loc[('Macro recall', 'Geneformer'), 'Configurations with interval including 0 [n]'])} and {int(q.loc[('Macro recall', 'scGPT'), 'Configurations with interval including 0 [n]'])} of 32).
   On accuracy lung Geneformer is higher than {int(q.loc[('Accuracy', 'Geneformer'), 'Configurations with encoder higher [n]'])} and lung scGPT than {int(q.loc[('Accuracy', 'scGPT'), 'Configurations with encoder higher [n]'])} of the 32 (Table S3f).
7. "No trend moves toward the encoder": true for macro recall ({tn('Expression, published baseline', 'Macro recall')} and {tn('Expression, 5,000 genes, 50 PCs', 'Macro recall')} of 24); on accuracy
   {tn('Expression, published baseline', 'Accuracy')} of 24 trends move toward the encoder against the published baseline and {tn('Expression, 5,000 genes, 50 PCs', 'Accuracy')} of 24 against the 5,000-gene baseline (Table S4b).
8. Perturbation: the overview speaks of 1,092 and 1,543 perturbations; the primary results use 399, 632 and 204 test perturbations (Table S5c gives both numbers in every row).
9. The design file lists Figure 7 with panels A–G; the final figure and its source data have A–E (within cell line 7D, across cell lines 7E).
10. The task description says "32 configurations plus the unscaled-PC arm": that arm has 16 configurations (48 in all); they are flagged in S3a and S3e.
11. The task description says "lung five references": seven were fitted (five primary, two small three-donor references); all seven are in S6e–S6g, flagged.
12. `E1b_expression_r5000ps/results/tables/size_meta_new_arm.tsv` keys the full size as axis `full`; the other size tables list `full` under both axes (no numerical consequence).
13. Caption note of Figure 8F said the larger panels hold "up to 2,000 cells per label"; the result files (`A1c_capped_2000_per_donor`) and Table S6i have at most
    2,000 cells per donor. Corrected in the caption note on 2026-11-30; the source data say per donor.
14. Input truncation (S3h): every expression fit uses one numerical thread; the published baseline of Table S2 was fitted with the thread count of the production runs. The two
    differ by at most {thr_pp} percentage points, so encoder minus unmasked published baseline in S3h can differ from S2b by that much (stated in the notes of S3h). The 5,000-gene
    baseline is the same fit in both tables.

## 8. Definitions that needed a decision (please confirm)

- **Primary-cell share (Table 2, S1c)**: cells of the study in the corpus / rows flagged primary in the Census release of 2023-07-25. Datasets deposited after that release read
  "not in the snapshot" (not 0, not "not quantifiable"). Studies inside the lung atlas object have bounds only (Teichmann_Meyer_2019: 0–100; Schiller_2021: 71.8–100 for UCE, 0–100 for scCello);
  studies with no primary rows read "no primary cells in the snapshot". Geneformer: "not quantifiable" for every dataset (stated in the note, no column).
- **AIDA**: status "earlier version of the same data listed"; the share is that of the earlier object.
- **Gastrointestinal atlas**: written as "listed" for UCE and scCello, with the remark that the study is listed through one object and the object used by the original task was not identified
  (the validation calls it undetermined; the coverage analysis treats the study as listed and gives its share). If "not listed, public before the inventory" is wanted, it is one branch in `scripts/status_table.py`.
- **Geneformer status of the lung reference studies**: as in `manuscript_v2/OPEN_QUESTIONS.md` (taken from `figures_v1/derived/fig2G_status_matrix_final.tsv`); the study-to-article mapping was checked on 2026-11-30 against Supplementary Table 1 of the HLCA publication (Sikkema et al., Nat Med 2023): all five assignments confirmed; Schiller_2021 is unpublished there.
- **Accuracy** in S2: donors weighted equally. At the coarse level of skin and lung the stored summaries give pooled accuracy; it is used only where every donor contributes the same number of
  scored cells, where the two coincide.
- **Which file is used in S2** when several hold a quantity: the one that has an interval, then E1/E1b before E2 before the stored summaries (all agree).
- **S1d, calls among undetermined studies**: the condition "publication record, inventory as published, identifiers hidden", all undetermined studies with a publication record; the Wilson interval of this
  share is computed by the build script (the result file has none).
- **S5c** shows the primary read-out (10 PCs) for the perturbations covered by every embedding and by the three model vocabularies. The identity read-out, each embedding's own coverage and the
  win rate were also run and are in `C2_perturbation/results/summary_long.tsv` only (17,455 rows); say if they should be added.
- **Post hoc flags**: the 5,000-gene, 50-PC baseline (S2a, S2b, S4a–S4d, note of S3a), the embedding-PC control (S3g), the input truncation (S3h, S3i; its protocol says
  post hoc), the lung redraws and larger panels (S6h, S6i). The encoder reference experiment (S6j–S6l) is not flagged.
- **Input truncation, not in the sheets**: the arm refitted with the thread count of the production runs (only used to check reproduction), the derived columns
  "change of contrast" and "fraction of the deficit removed" (the first equals unmasked minus masked baseline), per-donor scores. One recorded protocol deviation
  (`E3_input_truncation/AMENDMENTS.md`, deviation 1: the check that each mask reproduces the stored input share was evaluated a second time with a correctly
  rounding number parser; all nine masks pass) is not mentioned in the sheets.
- **Encoder reference experiment, not in the sheets**: the secondary arm with query counts from the full atlas object, the consistency arm with the earlier
  reference-experiment recipe, pooled accuracy, per-label recall, rank orders and spreads (all in `G1_reference_encoders/results/tables/`).

## 9. Not built, or removed

Removed after the author's scope decision (the results exist; no sheet): results by disease status of the skin test donors; accuracy by task, method and split of the seven original
tasks and the common subset of two tasks (their values are the source data of Figure 3); the earlier shared-gene experiment on the original tasks; the Tabula Sapiens three-factor
preprocessing experiment; a summary of the gut-atlas screen; a reconciliation and joint count of the sign reversals (reported in section 6.3 instead); separate sheets for score separation
(AUC), for later studies by closeness to a listed study, for counts of trend classes and for perturbation denominators.

Limits inside the built sheets:
- S2a/S2b: the 5,000-gene baseline exists below the fine level for all query cells only; the stored skin and lung summaries have no accuracy intervals for encoders at the coarse level (empty cells).
- S2c: accuracy differences have intervals for blood only; only the published baseline and the encoders were fitted under the random split.
- S1: bootstrap intervals are not shown (one interval type); they remain in `A_provenance_validation/results/metrics_primary.tsv`.
- Table 1 has no row for the two small lung references or for the withdrawn skin epithelial reference.

## 10. Check results (`scripts/check_outputs.py`; full list in `build_logs/CHECK_REPORT.txt`)

{chk[-1]}. Every sheet of both workbooks loads; title row, blank row, bold header row with units, frozen header, Notes block and source line are present; no empty column; no duplicated row; no internal code in any header, text cell or note;
every TSV has the shape of its sheet. Values checked:

""" + "\n".join("- " + l[6:] for l in chk if l.startswith("PASS") and "rows x" not in l and "same shape" not in l) + "\n"
    (OUT / "BUILD_NOTES.md").write_text(txt)
    print("BUILD_NOTES.md written,", len(txt.splitlines()), "lines")


if __name__ == "__main__":
    main()
