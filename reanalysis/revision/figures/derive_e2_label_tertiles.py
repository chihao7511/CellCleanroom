"""Derive, from the stored E2 predictions (no fitting), the pooled recall of fine labels grouped by label frequency.

For each cohort: fine labels are ranked by their total number of cells in the cohort (all four test folds together =
every cell once) and cut into three equal-count groups (rare / middle / common; ties broken by label name).
For each of the 48 stored configurations (4 normalizations x 4 gene selections x G / Ps / Pu):
  per-label pooled recall = share of all cells of that true label that were predicted correctly (all query cells;
  a cell whose label was absent from its training fold counts as wrong, as in the primary endpoint);
  tertile recall = unweighted mean of the per-label recalls in the tertile.
As a reading check the per-donor macro recall and the accuracy are recomputed from the same predictions and compared
with E2 results/tables/cells_long.tsv.

Outputs (figures_v1/derived/):
  e2_label_recall_by_label.tsv      one row per cohort x configuration x fine label
  e2_label_tertiles.tsv             one row per cohort x configuration x tertile
  e2_label_tertiles_check.tsv       recomputed endpoints against cells_long.tsv
"""
import os
import sys
import numpy as np
import pandas as pd

R = "/path/to/cellcleanroom_work/work/as_revision_20261102"
E2 = R + "/revision/E2_expression_factorial/results"
OUT = R + "/revision/figures_v1/derived"
os.makedirs(OUT, exist_ok=True)

FINE = {"blood": "AIFI_L3", "skin": "Cell_type_granular_v2", "lung": "fine_label"}
ASSIGN = {
    "blood": (R + "/external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz", "AIFI_L3"),
    "skin": (R + "/skin_encoder_bridge_v1/attempt01/master_assignments.csv", "Cell_type_granular_v2"),
    "lung": (R + "/revision/D_lung_encoders/data/lung/assignments.csv", "fine_label"),
}
NORMS = ["raw", "cp10k", "log1p_raw", "log1p_cp10k"]
SELS = ["R1000", "L1000", "R5000", "L5000"]
REPS = ["G", "Ps", "Pu"]
TERT = ["rare", "middle", "common"]

cells_long = pd.read_csv(E2 + "/tables/cells_long.tsv", sep="\t")
by_label, by_tert, check = [], [], []
for cohort in ["blood", "skin", "lung"]:
    path, col = ASSIGN[cohort]
    asg = pd.read_csv(path, usecols=["cell_id", "donor_id", col], dtype=str)
    freq = asg[col].value_counts().rename("n_cells").rename_axis("label").reset_index()
    freq = freq.sort_values(["n_cells", "label"], kind="mergesort").reset_index(drop=True)
    freq["rank_low_to_high"] = np.arange(1, len(freq) + 1)
    freq["tertile"] = pd.qcut(freq["rank_low_to_high"], 3, labels=TERT).astype(str)
    tert_of = freq.set_index("label")["tertile"]
    n_of = freq.set_index("label")["n_cells"]
    print(cohort, "cells", len(asg), "donors", asg.donor_id.nunique(), "labels", len(freq),
          {t: (int((freq.tertile == t).sum()), int(freq.loc[freq.tertile == t, "n_cells"].min()),
               int(freq.loc[freq.tertile == t, "n_cells"].max())) for t in TERT}, flush=True)
    truth = asg.set_index("cell_id")[col]
    for norm in NORMS:
        for sel in SELS:
            for rep in REPS:
                parts = []
                for k in range(4):
                    f = f"{E2}/fits/{cohort}/grid/{norm}-{sel}/fold{k}/{rep}/{FINE[cohort]}/predictions.csv.gz"
                    parts.append(pd.read_csv(f, dtype=str))
                p = pd.concat(parts, ignore_index=True)
                assert len(p) == len(asg) and p.cell_id.is_unique, (cohort, norm, sel, rep, len(p))
                assert (truth.reindex(p.cell_id).to_numpy() == p.true_label.to_numpy()).all(), "label mismatch"
                p["ok"] = (p.prediction == p.true_label).astype(float)
                lab = p.groupby("true_label").ok.agg(["mean", "size"])
                assert (lab["size"] == n_of.reindex(lab.index)).all()
                for label, row in lab.iterrows():
                    by_label.append(dict(cohort=cohort, normalization=norm, gene_selection=sel, representation=rep,
                                         in_primary_factorial=rep != "Pu", label=label, n_cells=int(row["size"]),
                                         tertile=tert_of[label], pooled_recall=row["mean"]))
                for t in TERT:
                    labs = tert_of.index[tert_of == t]
                    by_tert.append(dict(cohort=cohort, normalization=norm, gene_selection=sel, representation=rep,
                                        in_primary_factorial=rep != "Pu", tertile=t, n_labels=len(labs),
                                        n_cells=int(n_of[labs].sum()), min_cells_per_label=int(n_of[labs].min()),
                                        max_cells_per_label=int(n_of[labs].max()),
                                        mean_pooled_label_recall=lab.loc[labs, "mean"].mean()))
                macro = p.groupby(["donor_id", "true_label"]).ok.mean().groupby("donor_id").mean().mean()
                acc_donor = p.groupby("donor_id").ok.mean().mean()
                ref = cells_long[(cells_long.cohort == cohort) & (cells_long.label_level == FINE[cohort]) &
                                 (cells_long.normalization == norm) & (cells_long.gene_selection == sel) &
                                 (cells_long.representation == rep)].set_index("endpoint").estimate
                check.append(dict(cohort=cohort, normalization=norm, gene_selection=sel, representation=rep,
                                  macro_recall_recomputed=macro, macro_recall_cells_long=ref["macro_recall"],
                                  accuracy_pooled_recomputed=p.ok.mean(), accuracy_donor_mean_recomputed=acc_donor,
                                  accuracy_cells_long=ref["accuracy"],
                                  unsupported_query_cells=int((p.eligible == "0").sum())))
    print(cohort, "done", flush=True)

by_label = pd.DataFrame(by_label)
by_tert = pd.DataFrame(by_tert)
check = pd.DataFrame(check)
check["macro_abs_diff"] = (check.macro_recall_recomputed - check.macro_recall_cells_long).abs()
check["accuracy_abs_diff"] = np.minimum((check.accuracy_pooled_recomputed - check.accuracy_cells_long).abs(),
                                        (check.accuracy_donor_mean_recomputed - check.accuracy_cells_long).abs())
by_label.to_csv(OUT + "/e2_label_recall_by_label.tsv", sep="\t", index=False, float_format="%.6f")
by_tert.to_csv(OUT + "/e2_label_tertiles.tsv", sep="\t", index=False, float_format="%.6f")
check.to_csv(OUT + "/e2_label_tertiles_check.tsv", sep="\t", index=False, float_format="%.8f")
print("max |macro recall - cells_long|", check.macro_abs_diff.max(), "max |accuracy - cells_long|", check.accuracy_abs_diff.max())
print("unsupported query cells per cohort (max over configurations):",
      check.groupby("cohort").unsupported_query_cells.max().to_dict())
pub = by_tert[(by_tert.normalization == "log1p_cp10k") & (by_tert.gene_selection == "R1000") & by_tert.representation.isin(["G", "Ps"])]
print(pub.pivot_table(index=["cohort", "representation"], columns="tertile", values="mean_pooled_label_recall").mul(100).round(2).to_string())
m = by_tert[by_tert.in_primary_factorial].pivot_table(index=["cohort", "tertile"], columns="representation", values="mean_pooled_label_recall").mul(100).round(2)
print("mean over the 16 normalization x selection cells\n", m.to_string())
print("DONE")
