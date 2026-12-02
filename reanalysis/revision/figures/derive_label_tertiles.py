"""Derive label-frequency tertiles and per-label recall at full training size (Figure 4A, 4D).

No fitting. Reads the frozen cell assignments and the stored full-size donor-holdout predictions of six
representations in three cohorts, and writes small tables to figures_v1/derived/:
  label_counts.tsv            cells and donors per fine label, rank, tertile
  cohort_sizes.tsv            donors, cells, fine labels per cohort
  label_recall_fullsize.tsv   pooled recall per fine label and representation
  label_tertile_recall.tsv    mean of the per-label recalls within each tertile
  derive_label_tertiles_checks.tsv   reproduction checks against the stored result tables
Tertiles: fine labels sorted by total cell count in the cohort (ascending, ties by name) and cut by rank with
pandas.qcut into three groups of (nearly) equal numbers of labels: rare, middle, common. This is the same rule as
scripts/derive_e2_label_tertiles.py (Figure 5G), so the two figures use identical label groups.
"""
import os, sys
import numpy as np, pandas as pd

R0 = "/path/to/cellcleanroom_work/work/as_revision_20261102"
R = R0 + "/revision"
OUT = R + "/figures_v1/derived"
REPS = ["expression", "expression_r5000ps", "geneformer", "scgpt", "uce4", "uce33"]
COH = {
    "blood": dict(assign=R0 + "/external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz", label="AIFI_L3",
                  pred=R0 + "/external_annotation_v2/arms/{rep}/fits/AIFI_L3__donor{k}/predictions.csv.gz"),
    "skin": dict(assign=R0 + "/skin_encoder_bridge_v1/attempt01/master_assignments.csv", label="Cell_type_granular_v2",
                 pred=R0 + "/skin_annotation_production_v2/runs/skin34k_01/fits/{rep}/donor{k}/Cell_type_granular_v2/predictions.csv"),
    "lung": dict(assign=R + "/D_lung_encoders/data/lung/assignments.csv", label="fine_label",
                 pred=R + "/D_lung_encoders/results/probes/fits/{rep}/donor{k}/fine_label/predictions.csv"),
}
E2PRED = R + "/E2_expression_factorial/results/fits/{cohort}/grid/log1p_cp10k-R5000/fold{k}/Ps/{level}/predictions.csv.gz"
TERT = ["rare", "middle", "common"]


def load_pred(cohort, rep):
    cfg = COH[cohort]
    parts = []
    for k in range(4):
        p = (E2PRED.format(cohort=cohort, k=k, level=cfg["label"]) if rep == "expression_r5000ps"
             else cfg["pred"].format(rep=rep, k=k))
        d = pd.read_csv(p, usecols=["cell_id", "donor_id", "true_label", "prediction"], dtype=str, keep_default_na=False)
        d["fold"] = k
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    stored = pd.concat([
        pd.read_csv(R + "/E1b_expression_r5000ps/results/tables/readout_long.tsv", sep="\t"),
    ])
    stored = stored[(stored.variant == "lr__gate") & (stored.endpoint == "equal_donor_macro_recall") & (stored.scope == "all_query")]
    stored = stored.set_index(["cohort", "representation"]).estimate
    lung_lab = pd.read_csv(R + "/D_lung_encoders/results/tables/per_label_pooled_recall.tsv", sep="\t")
    lung_lab = lung_lab[(lung_lab.split == "donor") & (lung_lab.label_column == "fine_label")] if "label_column" in lung_lab else \
        lung_lab[(lung_lab.split == "donor") & (lung_lab.label_level.str.startswith("fine"))]
    counts_all, sizes, rec_all, tert_all, checks = [], [], [], [], []
    for cohort, cfg in COH.items():
        a = pd.read_csv(cfg["assign"], dtype=str, keep_default_na=False)
        lab = cfg["label"]
        g = a.groupby(lab).agg(cells=("cell_id", "size"), donors=("donor_id", "nunique")).reset_index().rename(columns={lab: "label"})
        g = g.sort_values(["cells", "label"], ascending=[True, True]).reset_index(drop=True)
        g["tertile"] = pd.qcut(np.arange(1, len(g) + 1), 3, labels=TERT).astype(str)
        g["rank_desc"] = g.cells.rank(method="first", ascending=False).astype(int)
        g.insert(0, "cohort", cohort)
        counts_all.append(g)
        sizes.append(dict(cohort=cohort, donors=a.donor_id.nunique(), cells=len(a), fine_labels=g.label.nunique(),
                          label_column=lab, assignments=cfg["assign"]))
        t_of = g.set_index("label").tertile
        truth = a.set_index("cell_id")[lab]
        for rep in REPS:
            p = load_pred(cohort, rep)
            assert len(p) == len(a) and p.cell_id.is_unique, (cohort, rep, len(p))
            assert (truth.reindex(p.cell_id).values == p.true_label.values).all(), (cohort, rep, "label mismatch")
            p["ok"] = (p.true_label == p.prediction).astype(float)
            # reproduction check: equal-donor macro recall, all query cells
            dl = p.groupby(["donor_id", "true_label"]).ok.mean().groupby("donor_id").mean()
            mine = dl.mean()
            checks.append(dict(cohort=cohort, representation=rep, check="equal_donor_macro_recall_vs_E1b_readout_long",
                               recomputed=mine, stored=stored[(cohort, rep)], abs_diff=abs(mine - stored[(cohort, rep)])))
            r = p.groupby("true_label").ok.agg(n_query="size", n_correct="sum").reset_index().rename(columns={"true_label": "label"})
            r["recall"] = r.n_correct / r.n_query
            r["tertile"] = r.label.map(t_of)
            r.insert(0, "representation", rep); r.insert(0, "cohort", cohort)
            assert len(r) == len(g) and (r.set_index("label").n_query.reindex(g.label).values == g.cells.values).all()
            rec_all.append(r)
            if cohort == "lung" and rep != "expression_r5000ps":
                ref = lung_lab[lung_lab.representation == rep].set_index("label").recall_all
                d = (r.set_index("label").recall - ref.reindex(r.label).values).abs().max()
                checks.append(dict(cohort=cohort, representation=rep, check="per_label_recall_vs_D_per_label_pooled_recall",
                                   recomputed=np.nan, stored=np.nan, abs_diff=d))
            t = r.groupby("tertile").agg(n_labels=("label", "size"), cells=("n_query", "sum"), min_label_cells=("n_query", "min"),
                                         max_label_cells=("n_query", "max"), mean_label_recall=("recall", "mean"),
                                         sd_label_recall=("recall", "std"), median_label_recall=("recall", "median"),
                                         correct=("n_correct", "sum")).reindex(TERT).reset_index()
            t["pooled_cell_recall"] = t.correct / t.cells
            t = t.drop(columns="correct")
            t.insert(0, "representation", rep); t.insert(0, "cohort", cohort)
            tert_all.append(t)
    pd.concat(counts_all).to_csv(OUT + "/label_counts.tsv", sep="\t", index=False)
    pd.DataFrame(sizes).to_csv(OUT + "/cohort_sizes.tsv", sep="\t", index=False)
    pd.concat(rec_all).to_csv(OUT + "/label_recall_fullsize.tsv", sep="\t", index=False)
    pd.concat(tert_all).to_csv(OUT + "/label_tertile_recall.tsv", sep="\t", index=False)
    ck = pd.DataFrame(checks); ck.to_csv(OUT + "/derive_label_tertiles_checks.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(pd.DataFrame(sizes).drop(columns="assignments").to_string())
    print(ck.to_string())
    print("max abs diff over checks:", ck.abs_diff.max())
    print(pd.concat(tert_all).to_string())


if __name__ == "__main__":
    main()
