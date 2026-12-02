"""Investigation for BUILD_NOTES.md (no table sheet is built from this script).

1. Why the two gastrointestinal-reference rows of fig456_retained_v1/source_data/6k.csv have identical donor-weighted values
   before and after subtracting the majority-class baseline (function investigate; reads the stored predictions).
2. Which comparisons reversed sign in the first submission (28 comparisons) and in the 23 retained, and counts by size threshold.
Outputs go to build_logs/: investigation_6k_majority_baseline.tsv, reversals_28_vs_23.tsv, reversals_11_donor_weighted.tsv,
reversals_counts_by_threshold.tsv."""
import numpy as np
import pandas as pd

from common import L0, LOGS, Sheet, order_by, rel

SCRIPT = "scripts/investigate_reversals.py"
E28 = L0 / "analysis_inputs_v1a/effects_all.csv"
G28 = L0 / "initial_analysis_v1a/reversal_magnitude_grid.csv"
F6B = L0 / "fig456_retained_v1/source_data/6b.csv"
F6J = L0 / "fig456_retained_v1/source_data/6j.csv"
F6K = L0 / "fig456_retained_v1/source_data/6k.csv"
RUNS = L0 / "analysis_inputs_v1a/runs"
TASK = {"b_cell": "B cell", "myeloid": "Myeloid", "t_innate": "T and innate lymphoid cell", "gse84133_pancreas_donor_buffer": "Pancreas",
        "plasma_b_gi_secondary_control": "Plasma and B cell (gastrointestinal reference)", "tabula_sapiens_skin": "Skin (Tabula Sapiens)",
        "tabula_sapiens_endothelium_warning": "Endothelium (Tabula Sapiens)", "skin_epithelial_control": "Skin epithelial reference (withdrawn)"}
METHOD = {"counts": "Expression", "geneformer_counts": "Geneformer", "scgpt_cp_counts": "scGPT", "uce_4l_counts": "UCE 4-layer",
          "uce_33l_counts": "UCE 33-layer"}
YN = {True: "yes", False: "no"}
DEF = ("Random minus group: accuracy under the random split minus accuracy under group holdout, fold means. Baseline-adjusted: the same difference "
       "minus the random-minus-group difference of the majority-class baseline on the same test cells. A sign reversal is a comparison whose two "
       "values have opposite signs.")


def investigate() -> pd.DataFrame:
    """Majority-class baseline in the stored predictions of every retained comparison (group holdout versus random split)."""
    b = pd.read_csv(F6B)
    rows = []
    for r in b.itertuples():
        p = pd.read_csv(RUNS / f"{r.task}__{r.method}" / "predictions.csv.gz", dtype=str)
        p = p[(p.eligible_closed_set == "1") & p.split.isin(["random_cell", "tissue_heldout"])].copy()
        p["ok"] = (p.prediction == p.true_label).astype(float)
        p["mok"] = (p.majority_prediction == p.true_label).astype(float)
        fold = p.groupby(["split", "group"]).agg(n=("ok", "size"), acc=("ok", "mean"), prior=("mok", "mean"), maj=("majority_prediction", "nunique"))
        assert (fold.maj == 1).all()                      # one majority label per fold
        fm = fold.groupby("split")[["acc", "prior"]].mean()
        pooled = p.groupby("split").mok.mean()
        cell = p.groupby(["cell_id", "split"])[["ok", "mok"]].mean().unstack("split").dropna()
        dprior = cell[("mok", "random_cell")] - cell[("mok", "tissue_heldout")]
        rows.append(dict(
            task=r.task, method=r.method,
            majority_labels_random=p[p.split == "random_cell"].majority_prediction.nunique(),
            majority_labels_group=p[p.split == "tissue_heldout"].majority_prediction.nunique(),
            same_single_majority_label=bool(p.majority_prediction.nunique() == 1),
            paired_cells=len(cell), paired_cells_with_nonzero_baseline_difference=int((dprior.abs() > 1e-12).sum()),
            prior_random_fold_mean=100 * fm.loc["random_cell", "prior"], prior_group_fold_mean=100 * fm.loc["tissue_heldout", "prior"],
            prior_group_pooled_cells=100 * pooled["tissue_heldout"], prior_random_pooled_cells=100 * pooled["random_cell"],
            prior_gap_fold=100 * (fm.loc["random_cell", "prior"] - fm.loc["tissue_heldout", "prior"]),
            prior_gap_cell_paired=100 * dprior.mean(),
            raw_gap_fold=100 * (fm.loc["random_cell", "acc"] - fm.loc["tissue_heldout", "acc"]),
            group_folds=int(fold.loc["tissue_heldout"].shape[0]), group_fold_cells="; ".join(str(int(v)) for v in fold.loc["tissue_heldout"].n),
            group_fold_prior="; ".join(f"{100 * v:.2f}" for v in fold.loc["tissue_heldout"].prior)))
    d = pd.DataFrame(rows)
    chk = d.merge(b, on=["task", "method"])
    assert (chk.prior_gap_fold - chk.prior_gap_pp).abs().max() < 1e-9 and (chk.raw_gap_fold - chk.raw_gap_pp).abs().max() < 1e-9   # reproduces 6b
    d.to_csv(LOGS / "investigation_6k_majority_baseline.tsv", sep="\t", index=False)
    return d


def s7a():
    a = pd.read_csv(E28)
    b = pd.read_csv(F6B)
    assert len(a) == 28 and len(b) == 23
    m = a.merge(b, on=["task", "method"], how="left", suffixes=("_first", "_now"), indicator=True)
    kept = m._merge == "both"
    same = (m.raw_gap_pp_first - m.raw_gap_pp_now).abs().lt(1e-9) & (m.adjusted_gap_pp_first - m.adjusted_gap_pp_now).abs().lt(1e-9)
    assert same[kept].all() and (m.loc[~kept, "task"] == "skin_epithelial_control").all()
    rev_first = m.raw_gap_pp_first * m.adjusted_gap_pp_first < 0
    assert (rev_first == m.prior_adjustment_reverses_direction_first).all()
    out = pd.DataFrame({
        "Task": m.task.map(TASK), "Method": m.method.map(METHOD), "In the first submission": "yes",
        "Retained in the revision": np.where(kept, "yes", "no, task withdrawn"),
        "First submission: accuracy, random minus group [percentage points]": m.raw_gap_pp_first,
        "First submission: majority-class baseline, random minus group [percentage points]": m.prior_gap_pp_first,
        "First submission: baseline-adjusted difference [percentage points]": m.adjusted_gap_pp_first,
        "First submission: sign reversed": rev_first.map(YN),
        "Revision: accuracy, random minus group [percentage points]": m.raw_gap_pp_now,
        "Revision: baseline-adjusted difference [percentage points]": m.adjusted_gap_pp_now,
        "Revision: sign reversed": m.prior_adjustment_reverses_direction_now.map(YN).fillna("not applicable"),
        "Values identical in both versions": np.where(kept, same.map(YN), "not applicable"),
    })
    out = order_by(out, **{"Task": list(TASK.values()), "Method": list(METHOD.values())})
    fmt = {c: "num4" for c in out.columns if "baseline-adjusted" in c}
    n_first, n_now = int(rev_first.sum()), int(b.prior_adjustment_reverses_direction.sum())
    n_removed = int((~kept).sum())
    n_removed_rev = int(rev_first[~kept].sum())
    notes = [
        DEF,
        f"The first submission had {len(a)} task-by-method comparisons, of which {n_first} reversed. The revision retains {len(b)}: the "
        f"{n_removed} comparisons of the skin epithelial reference were removed because its count matrix could not be assigned reliably to its annotated "
        f"cells. {n_removed_rev} of the {n_removed} removed comparisons had reversed, so the {n_now} reversals of the revision are the same "
        f"{n_first} comparisons as in the first submission, with identical values.",
        "Baseline-adjusted differences are given to four decimals because two of them are smaller than 0.005 points.",
    ]
    return Sheet("S7a", "Table S7a. Sign reversals: the 28 comparisons of the first submission and the 23 retained in the revision.", out, fmt=fmt,
                 notes=notes, sources=[rel(E28) + " (28 comparisons of the first submission)", rel(F6B) + " (23 retained comparisons)"], script=SCRIPT).finalize()


THR = [0.0, 0.5, 1.0, 2.0, 5.0]


def s7b(inv):
    k = pd.read_csv(F6K)
    assert len(k) == 11
    k = k.merge(inv[["task", "method", "same_single_majority_label", "paired_cells_with_nonzero_baseline_difference", "prior_gap_cell_paired"]],
                on=["task", "method"], validate="1:1")
    mn_fold = np.minimum(k.raw_gap_pp_fold.abs(), k.adjusted_gap_pp_fold.abs())
    opp = k.raw_gap_pp_donor * k.adjusted_gap_pp_donor < 0
    assert (opp == k.same_orientation).all()   # donor-weighted values of opposite sign always have the orientation of the fold-level values
    ci_opp = ((k.raw_ci_low > 0) & (k.adjusted_ci_high < 0)) | ((k.raw_ci_high < 0) & (k.adjusted_ci_low > 0))
    assert (ci_opp == k.opposite_nonzero_conditional_intervals).all()
    mn_donor = np.where(opp, np.minimum(k.raw_gap_pp_donor.abs(), k.adjusted_gap_pp_donor.abs()), np.nan)
    out = pd.DataFrame({
        "Task": k.task.map(TASK), "Method": k.method.map(METHOD),
        "Fold level: accuracy, random minus group [percentage points]": k.raw_gap_pp_fold,
        "Fold level: baseline-adjusted difference [percentage points]": k.adjusted_gap_pp_fold,
        "Fold level: smaller absolute value of the two [percentage points]": mn_fold,
        "Donors [n]": k.donors, "Cells scored under both splits [n]": k.paired_cells,
        "Donors weighted equally: random minus group [percentage points]": k.raw_gap_pp_donor,
        "Random minus group, 95% interval lower [percentage points]": k.raw_ci_low, "Random minus group, 95% interval upper [percentage points]": k.raw_ci_high,
        "Donors weighted equally: baseline-adjusted difference [percentage points]": k.adjusted_gap_pp_donor,
        "Baseline-adjusted, 95% interval lower [percentage points]": k.adjusted_ci_low,
        "Baseline-adjusted, 95% interval upper [percentage points]": k.adjusted_ci_high,
        "Opposite signs kept with donors weighted equally": opp.map(YN),
        "Both intervals exclude 0, on opposite sides": k.same_orientation_opposite_intervals.map(YN),
        "Donors weighted equally: smaller absolute value of the two [percentage points]": mn_donor,
        "Fewer than 10 donors": k.few_donors_caution.map(YN),
        "Majority-class baseline predicts one and the same label in every fold of both splits": k.same_single_majority_label.map(YN),
        "Cells whose baseline prediction is scored differently under the two splits [n]": k.paired_cells_with_nonzero_baseline_difference,
    })
    out = order_by(out, **{"Task": list(TASK.values()), "Method": list(METHOD.values())})
    fmt = {c: "num4" for c in out.columns if "baseline-adjusted difference" in c}
    gi = k[k.same_single_majority_label]
    gi_inv = inv[(inv.task == "plasma_b_gi_secondary_control") & (inv.method == "counts")].iloc[0]
    notes = [
        DEF,
        "Fold level: differences of fold means, as in Figure 3D. Donors weighted equally: for every cell scored under both splits the "
        "difference in correctness between the random split and group holdout is computed, cells are averaged within donor and donors are averaged "
        "with equal weight; the baseline-adjusted value subtracts the same cell-paired difference of the majority-class baseline. Intervals: 2.5th to "
        "97.5th percentile of 5,000 resamples of donors (raw and adjusted values resampled jointly), conditional on the fitted classifiers.",
        "The two analyses estimate different quantities and their values differ for the same comparison: the fold-level adjustment includes the change "
        "in the composition of the test cells between the splits and the equal weighting of folds; the cell-paired analysis holds the cells fixed.",
        f"In the {len(gi)} rows of the gastrointestinal reference the donor-weighted values before and after the subtraction are identical. This is a "
        "property of the cell-paired estimand, not an omitted subtraction: the majority-class baseline predicts the same label in every fold of both "
        "splits, so each cell is scored identically by the baseline under both splits and its paired difference is zero (last two columns). The "
        f"fold-level adjustment of {gi_inv.prior_gap_fold:.2f} points in that task arises because its {int(gi_inv.group_folds)} retained group folds, which "
        f"differ in size ({gi_inv.group_fold_cells} scored cells) and in the share of the majority label ({gi_inv.group_fold_prior} percent), are weighted "
        f"equally: pooled over cells the baseline accuracy of the group folds is {gi_inv.prior_group_pooled_cells:.2f} percent against "
        f"{gi_inv.prior_random_fold_mean:.2f} percent under the random split. These rows therefore cannot keep opposite signs under cell pairing by construction.",
        "Rule for the counts by threshold: a reversal counts as kept when the donor-weighted values have opposite signs, and as supported when "
        "in addition both intervals exclude 0.",
    ]
    return Sheet("S7b", "Table S7b. The 11 sign reversals: fold-level values, donor-weighted values with intervals, and the majority-class baseline.",
                 out, fmt=fmt, notes=notes, sources=[rel(F6K), rel(RUNS) + "/<task>__<method>/predictions.csv.gz (majority-class baseline per cell; "
                                                     "summary in build_logs/investigation_6k_majority_baseline.tsv)"], script=SCRIPT).finalize()


def s7c():
    k = pd.read_csv(F6K)
    j = pd.read_csv(F6J).set_index("threshold_pp")
    g = pd.read_csv(G28).set_index("threshold_pp")
    b = pd.read_csv(F6B)
    mn_fold = np.minimum(k.raw_gap_pp_fold.abs(), k.adjusted_gap_pp_fold.abs())
    opp = k.raw_gap_pp_donor * k.adjusted_gap_pp_donor < 0
    mn_donor = np.minimum(k.raw_gap_pp_donor.abs(), k.adjusted_gap_pp_donor.abs())
    sup = k.same_orientation_opposite_intervals
    rows = []
    for t in THR:
        f = mn_fold > t
        n_fold = int(((b.raw_gap_pp * b.adjusted_gap_pp < 0) & (np.minimum(b.raw_gap_pp.abs(), b.adjusted_gap_pp.abs()) > t)).sum())
        assert n_fold == int(j.loc[t, "events"]) == int(f.sum())
        rows.append({"Both values exceed [percentage points]": t,
                     "First submission: reversals at fold level [n]": int(g.loc[t, "both_sides_exceed_threshold"]),
                     "First submission: comparisons [n]": int(g.loc[t, "total"]),
                     "Revision: reversals at fold level [n]": n_fold, "Revision: comparisons [n]": int(j.loc[t, "eligible_run_keys"]),
                     "Of these, opposite signs kept with donors weighted equally [n]": int((f & opp).sum()),
                     "Of these, both donor-weighted intervals exclude 0 [n]": int((f & sup).sum()),
                     "Threshold applied to the donor-weighted values: opposite signs kept [n]": int((opp & (mn_donor > t)).sum()),
                     "Threshold applied to the donor-weighted values: both intervals exclude 0 [n]": int((sup & (mn_donor > t)).sum())})
    out = pd.DataFrame(rows)
    fmt = {"Both values exceed [percentage points]": "pp"}
    notes = [
        DEF + " Threshold: both values of a reversal exceed the stated size in absolute value.",
        "Columns 4 to 7 apply the size threshold to the fold-level values and then ask whether the reversal is kept with donors weighted equally "
        "(joint criterion). The last two columns apply the size threshold to the donor-weighted values themselves.",
        "The counts of the first submission and of the revision agree at every threshold because the removed comparisons contained no reversal (reversals_28_vs_23.tsv).",
        f"The {int(sup.sum())} reversals whose intervals lie on opposite sides of 0 come from {k[sup].task.nunique()} tasks of one atlas with the same "
        f"{'/'.join(str(int(v)) for v in sorted(k[sup].donors.unique()))} donors and are not independent evidence.",
    ]
    return Sheet("S7c", "Table S7c. Sign reversals by size threshold, with the joint count of reversals kept when donors are weighted equally.", out, fmt=fmt,
                 notes=notes, sources=[rel(F6B), rel(F6J), rel(F6K), rel(G28) + " (first submission)"], script=SCRIPT).finalize()


def build():
    inv = investigate()
    return [s7a(), s7b(inv), s7c()]


if __name__ == "__main__":
    a, b, c = build()
    for sheet, name in ((a, "reversals_28_vs_23"), (b, "reversals_11_donor_weighted"), (c, "reversals_counts_by_threshold")):
        sheet.df.to_csv(LOGS / f"{name}.tsv", sep="\t", index=False)
        (LOGS / f"{name}.notes.txt").write_text("\n".join(sheet.notes + ["Source files: " + "; ".join(sheet.sources)]) + "\n")
    print("reversal investigation written to build_logs/")
