"""Small derived tables for the final Figures 4 and 6 (no fitting; stored results only).

Writes to figures_v1/derived/:
  label_level_counts.tsv            number of distinct labels at every label level of the three cohorts (Figure 4H)
  layer_level_intervals.tsv         Geneformer final / penultimate layer: stored equal-donor macro recall with its
                                    stored 95% interval, three cohorts (Figure 6C mean markers)
  e2b_expression_pc_contrasts.tsv   expression arms, 50 PCs minus standardized genes (1,000 and 5,000 genes): paired
                                    donor difference with a percentile interval computed exactly as in
                                    E2b_embedding_pcs/scripts/e2b_run.py (5,000 donor resamples, seed 20261129, same
                                    index matrix). The stored encoder intervals of e2b_contrasts_<cohort>.tsv are
                                    reproduced first as a check of the procedure (Figure 6D annotations).
"""
import json, os
import numpy as np, pandas as pd

R0 = "/path/to/cellcleanroom_work/work/as_revision_20261102"
R = R0 + "/revision"
OUT = R + "/figures_v1/derived"
MR = "equal_donor_macro_recall"
ASSIGN = {"blood": (R0 + "/external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz", ["AIFI_L1", "AIFI_L2", "AIFI_L3"]),
          "skin": (R0 + "/skin_encoder_bridge_v1/attempt01/master_assignments.csv", ["Cell_type", "Cell_type_granular_v2"]),
          "lung": (R + "/D_lung_encoders/data/lung/assignments.csv", ["coarse_label", "fine_label"])}

# ---- 1. labels per level
rows = []
for c, (p, cols) in ASSIGN.items():
    a = pd.read_csv(p, dtype=str, keep_default_na=False, usecols=["cell_id", "donor_id"] + cols)
    for i, col in enumerate(cols):
        rows.append(dict(cohort=c, label_level=col, order_coarse_to_fine=i + 1, n_labels=a[col].nunique(), cells=len(a), donors=a.donor_id.nunique()))
lv = pd.DataFrame(rows); lv.to_csv(OUT + "/label_level_counts.tsv", sep="\t", index=False)
print(lv.to_string())

# ---- 2. layer levels with stored intervals
ro = pd.read_csv(R + "/E1b_expression_r5000ps/results/tables/readout_long.tsv", sep="\t")
ro = ro[(ro.variant == "lr__gate") & (ro.scope == "all_query") & (ro.endpoint == MR) & (ro.representation == "geneformer")].set_index("cohort")
rows = []
def add(c, layer, est, lo, hi, n, src):
    rows.append(dict(cohort=c, layer=layer, estimate=est, ci_low=lo, ci_high=hi, donors=n, source=src))
for c in ["blood", "skin", "lung"]:
    add(c, "final", ro.loc[c, "estimate"], ro.loc[c, "ci_low"], ro.loc[c, "ci_high"], int(ro.loc[c, "test_donors"]), "E1b readout_long.tsv (lr__gate, geneformer)")
p = R0 + "/external_annotation_v2/arms/geneformer_secondary/summary_v1/summary.csv"
s = pd.read_csv(p)
s = s[(s.kind == "endpoint") & (s.level == "AIFI_L3") & (s.left_split == "donor") & (s.left_prediction == "prediction") & (s.metric == "all_macro_recall")]
assert len(s) == 1
s = s.iloc[0]
add("blood", "penultimate", s.equal_donor_point, s.donor_low, s.donor_high, int(s.donor_informative_donors), "external_annotation_v2/arms/geneformer_secondary/summary_v1/summary.csv")
p = R0 + "/skin_annotation_production_v2/runs/skin34k_01/sessions/6ed92433bd964091ac34e1330514e693/summary/summary.json"
for v in json.load(open(p)):
    if v.get("kind") == "endpoint" and v.get("level") == "Cell_type_granular_v2" and v.get("split") == "donor" and v.get("stratum") == "all":
        a = v["values"]["all"]
        if v["method"] == "geneformer_secondary":
            add("skin", "penultimate", a["equal_donor_macro_recall"], a["low"], a["high"], a["informative_donors"], "skin_annotation_production_v2 run skin34k_01 summary.json")
        if v["method"] == "geneformer":
            skin_final = (a["equal_donor_macro_recall"], a["low"], a["high"])
d = pd.read_csv(R + "/D_lung_encoders/results/tables/annotation_results_long.tsv", sep="\t")
d = d[(d.split == "donor") & (d.label_column == "fine_label") & (d.kind == "endpoint") & (d.stratum == "all") & (d.scope == "all_query") & (d.endpoint == MR)].set_index("representation")
add("lung", "penultimate", d.loc["geneformer_secondary", "estimate"], d.loc["geneformer_secondary", "ci_low"], d.loc["geneformer_secondary", "ci_high"],
    int(d.loc["geneformer_secondary", "donors"]), "D_lung_encoders annotation_results_long.tsv (geneformer_secondary)")
ly = pd.DataFrame(rows).sort_values(["cohort", "layer"]); ly.to_csv(OUT + "/layer_level_intervals.tsv", sep="\t", index=False)
print(ly.drop(columns="source").to_string())
# checks against per-donor tables
b = pd.read_csv(R0 + "/hiha_layer_paired_contrast_v1/run01/DONOR_COMPONENTS.csv"); b = b[b.level == "AIFI_L3"]
sk = pd.read_csv(OUT + "/skin_layer_per_donor.tsv", sep="\t")
lp = pd.read_csv(R + "/D_lung_encoders/results/tables/per_donor_scores.tsv", sep="\t")
lp = lp[(lp.split == "donor") & lp.label_level.str.startswith("fine") & (lp.representation == "geneformer_secondary")]
g = ly.set_index(["cohort", "layer"]).estimate
print("penultimate level minus mean of per-donor values: blood %.2e skin %.2e lung %.2e" % (
    g[("blood", "penultimate")] - b.penultimate_recall.mean(), g[("skin", "penultimate")] - sk.penultimate_recall.mean(),
    g[("lung", "penultimate")] - lp.macro_recall_all_query.mean()))
print("final level minus mean of per-donor values: blood %.2e skin %.2e; skin summary.json final vs E1b %.2e (ci %.2e, %.2e)" % (
    g[("blood", "final")] - b.final_recall.mean(), g[("skin", "final")] - sk.final_recall.mean(), skin_final[0] - g[("skin", "final")],
    skin_final[1] - ro.loc["skin", "ci_low"], skin_final[2] - ro.loc["skin", "ci_high"]))

# ---- 3. expression arms: 50 PCs minus standardized genes, E2b procedure
rows, worst = [], 0.0
for c in ["blood", "skin", "lung"]:
    pdn = pd.read_csv(R + "/E2b_embedding_pcs/results/e2b_per_donor_%s.tsv" % c, sep="\t", index_col=0)
    assert list(pdn.index) == sorted(pdn.index)
    n = len(pdn)
    idx = np.random.default_rng(20261129).integers(0, n, size=(5000, n))
    def boot(x, r):
        dd = (x - r) * 100; bb = dd[idx].mean(1); lo, hi = np.percentile(bb, [2.5, 97.5])
        return dd.mean(), lo, hi
    st = pd.read_csv(R + "/E2b_embedding_pcs/results/e2b_contrasts_%s.tsv" % c, sep="\t")
    for e in ["geneformer", "scgpt", "uce4", "uce33"]:
        m, lo, hi = boot(pdn["pc:%s:macro_recall" % e].values, pdn["stored:%s:macro_recall" % e].values)
        r = st[(st.endpoint == "macro_recall") & (st.arm == e + "_Ps") & (st.reference == e + "_full")].iloc[0]
        worst = max(worst, abs(m - r.difference), abs(lo - r.ci_low), abs(hi - r.ci_high))
    for sel in ["R1000", "R5000"]:
        x, r = pdn["e2:log1p_cp10k-%s-Ps:macro_recall" % sel].values, pdn["e2:log1p_cp10k-%s-G:macro_recall" % sel].values
        m, lo, hi = boot(x, r)
        rows.append(dict(cohort=c, gene_selection=sel, arm="log1p_cp10k-%s-Ps" % sel, reference="log1p_cp10k-%s-G" % sel, arm_value=x.mean() * 100,
                         reference_value=r.mean() * 100, difference=m, ci_low=lo, ci_high=hi, donors=n,
                         interval="percentile 2.5-97.5 of 5,000 donor resamples, numpy default_rng(20261129), as in e2b_run.py"))
ex = pd.DataFrame(rows); ex.to_csv(OUT + "/e2b_expression_pc_contrasts.tsv", sep="\t", index=False)
print("reproduction of the 12 stored encoder intervals (PC minus full): max abs difference %.3e" % worst)
print(ex.drop(columns="interval").round(3).to_string())
