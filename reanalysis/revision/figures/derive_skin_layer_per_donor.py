"""Derive per-donor fine-label macro recall of the Geneformer final and penultimate layer in skin (Figure 6C).

No fitting. Reads stored donor-holdout predictions (skin_annotation_production_v2, arms `geneformer` = final layer,
`geneformer_secondary` = penultimate layer) and writes figures_v1/derived/skin_layer_per_donor.tsv.
Per donor: recall averaged over the true fine labels present in that donor, all query cells.
"""
import pandas as pd
R0 = "/path/to/cellcleanroom_work/work/as_revision_20261102"
R = R0 + "/revision"
PRED = R0 + "/skin_annotation_production_v2/runs/skin34k_01/fits/{rep}/donor{k}/Cell_type_granular_v2/predictions.csv"
out = {}
for rep in ["geneformer", "geneformer_secondary"]:
    p = pd.concat([pd.read_csv(PRED.format(rep=rep, k=k), dtype=str, keep_default_na=False) for k in range(4)])
    assert len(p) == 34000 and p.cell_id.is_unique
    p["ok"] = (p.true_label == p.prediction).astype(float)
    out[rep] = p.groupby(["donor_id", "true_label"]).ok.mean().groupby("donor_id").mean()
d = pd.DataFrame({"final_recall": out["geneformer"], "penultimate_recall": out["geneformer_secondary"]}).reset_index()
d["paired_difference"] = d.penultimate_recall - d.final_recall
d.insert(0, "cohort", "skin")
d.to_csv(R + "/figures_v1/derived/skin_layer_per_donor.tsv", sep="\t", index=False)
e1 = pd.read_csv(R + "/E1_scale_readout/results/tables/per_donor_scores_long.tsv", sep="\t")
e1 = e1[(e1.cohort == "skin") & (e1.representation == "geneformer") & (e1.variant == "lr__gate")].set_index("donor_id").macro_recall_all_query
print("donors", len(d), "final mean %.6f penultimate mean %.6f diff %.6f" % (d.final_recall.mean(), d.penultimate_recall.mean(), d.paired_difference.mean()))
print("max abs diff of final-layer per-donor values vs E1 per_donor_scores_long (lr__gate):", (d.set_index("donor_id").final_recall - e1).abs().max())
