"""C1 step 11: print compact human-readable summaries from results/tables (bookkeeping; used to write README/report)."""
import sys
import pandas as pd
from c1_common import RES, COHORTS, PREFIX

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
T = RES / "tables"
S = pd.read_csv(T / f"{PREFIX}_metrics_long.tsv", sep="\t")
P = pd.read_csv(T / f"{PREFIX}_paired_diff_vs_pca.tsv", sep="\t")
ORDER = ["expression_pca", "geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]
SHORT = {"silhouette_batch": "ASWb", "ilisi_knn": "iLISI", "kbet_per_label": "kBET", "graph_connectivity": "GC", "pcr_comparison": "PCRc",
         "bras": "BRAS", "pcr_batch_r2_raw": "PCR_R2", "isolated_labels": "Iso", "nmi_ari_cluster_labels_leiden_nmi": "NMI_L",
         "nmi_ari_cluster_labels_leiden_ari": "ARI_L", "nmi_ari_cluster_labels_kmeans_nmi": "NMI_K", "nmi_ari_cluster_labels_kmeans_ari": "ARI_K",
         "silhouette_label": "ASWl", "clisi_knn": "cLISI", "agg_batch_primary": "BATCH", "agg_bio_primary": "BIO", "agg_total_primary": "TOTAL",
         "agg_total_S1_bras": "T_S1", "agg_total_S2_kmeans": "T_S2", "agg_total_S3_no_pcr": "T_S3", "agg_total_S4_minmax": "T_S4"}


def key(rep_id):
    base = rep_id.split("__")[0]
    return (0 if "__" not in rep_id else (1 if "harmony" in rep_id else 2), ORDER.index(base) if base in ORDER else 9)


for cohort, cfg in COHORTS.items():
    for bk in cfg["batch_keys"]:
        for lk in cfg["label_keys"]:
            d = S[(S.cohort == cohort) & (S.batch_key == bk) & (S.label_key == lk)]
            if d.empty:
                continue
            w = d.pivot(index="rep_id", columns="metric", values="value_full_cells")
            w = w[[m for m in SHORT if m in w.columns]].rename(columns=SHORT)
            w = w.loc[sorted(w.index, key=key)]
            print(f"\n=== {cohort} | batch={bk} | label={lk} | FULL CELLS ===")
            print(w.round(3).to_string())
            if "resample_median" in d.columns and d.resample_median.notna().any():
                r = d[d.metric.isin(["agg_batch_primary", "agg_bio_primary", "agg_total_primary", "agg_total_S1_bras", "agg_total_S3_no_pcr", "agg_total_S4_minmax"])]
                r = r.assign(txt=r.apply(lambda x: f"{x.value_full_cells:.3f} [{x.resample_median:.3f}; {x['resample_p2.5']:.3f}-{x['resample_p97.5']:.3f}]", axis=1))
                rr = r.pivot(index="rep_id", columns="metric", values="txt").rename(columns=SHORT)
                print(f"--- full [resample median; 2.5-97.5 pct], n_resamples={int(d.resample_n.max())}")
                print(rr.loc[sorted(rr.index, key=key)].to_string())
                q = P[(P.cohort == cohort) & (P.batch_key == bk) & (P.label_key == lk) & P.metric.isin(["agg_batch_primary", "agg_bio_primary", "agg_total_primary"])]
                q = q.assign(txt=q.apply(lambda x: f"{x.diff_vs_pca_full_cells:+.3f} [{x.diff_resample_median:+.3f}; {x['diff_resample_p2.5']:+.3f} to {x['diff_resample_p97.5']:+.3f}] pos={int(x.resample_n_diff_positive)}/{int(x.resample_n)}", axis=1))
                qq = q.pivot(index="rep_id", columns="metric", values="txt").rename(columns=SHORT)
                print("--- paired difference vs uncorrected expression_pca: full [median; 2.5 to 97.5 pct] n positive")
                print(qq.loc[sorted(qq.index, key=key)].to_string())
RK = pd.read_csv(T / f"{PREFIX}_rank_vs_annotation.tsv", sep="\t")
if len(RK):
    for cohort, cfg in COHORTS.items():
        d = RK[(RK.cohort == cohort) & (RK.batch_key == cfg["batch_keys"][0]) & (RK.label_key == cfg["label_keys"][0])]
        if d.empty:
            continue
        print(f"\n=== {cohort}: ranks of the 5 uncorrected representations (primary keys) vs annotation rank ===")
        w = d.pivot(index="metric", columns="representation", values="rank_integration_metric")[ORDER]
        w["rho_vs_annot"] = d.drop_duplicates("metric").set_index("metric").spearman_rho_vs_annotation_n5
        ann = d.drop_duplicates("representation").set_index("representation").rank_annotation[ORDER]
        print("annotation rank:", ann.to_dict())
        print(w.rename(index=SHORT).round(2).to_string())
F = pd.read_csv(T / f"{PREFIX}_metric_failures.tsv", sep="\t")
print("\nmetric failures:", len(F)); print(F.head(40).to_string() if len(F) else "")
