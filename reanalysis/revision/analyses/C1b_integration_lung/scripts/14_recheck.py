"""C1b step 14 (new in C1b, added after the results existed; listed in AMENDMENTS.md): independent recheck of the assembled
numbers. (1) every primary aggregate rebuilt from the unit JSON files without the assembly code; (2) silhouette_label recomputed
with scikit-learn for two representations; (3) raw principal-component-regression R2 of donor recomputed with numpy for the
expression PCA; (4) unit inventory (cells, donors, neighbour self-inclusion). Writes results/validation/RECHECK_lung.json.
Changes no table."""
import json, time
import numpy as np, pandas as pd
from sklearn.metrics import silhouette_samples
from c1_common import RES, COHORTS, PREFIX, N_RESAMPLES, all_reps, load_obs, load_rep, resample_donors

cohort = "lung"; cfg = COHORTS[cohort]; reps = all_reps(cohort); out = dict(cohort=cohort, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
BATCH = ["silhouette_batch", "ilisi_knn", "kbet_per_label", "graph_connectivity", "pcr_comparison"]
BIO = ["isolated_labels", "nmi_ari_cluster_labels_leiden_nmi", "nmi_ari_cluster_labels_leiden_ari", "silhouette_label", "clisi_knn"]
units = {}
for p in sorted((RES / "units" / cohort).glob("*/*.json")):
    u = json.loads(p.read_text()); units[(u["mode"], u["rep_id"], u["label_key"])] = u


def agg(u, bk):
    v = {}
    for m in u["metrics"]:
        if m["batch_key"] in (None, bk):
            v[m["metric"]] = m["value"]
    b = float(np.mean([v[k] for k in BATCH])); bi = float(np.mean([v[k] for k in BIO]))
    return b, bi, 0.4 * b + 0.6 * bi


# (1) aggregates from unit files vs assembled tables
S = pd.read_csv(RES / "tables" / f"{PREFIX}_metrics_long.tsv", sep="\t"); X = pd.read_csv(RES / "tables" / f"{PREFIX}_resample_values_long.tsv", sep="\t")
P = pd.read_csv(RES / "tables" / f"{PREFIX}_paired_diff_vs_pca.tsv", sep="\t")
names = ["agg_batch_primary", "agg_bio_primary", "agg_total_primary"]; dmax = 0.0; n = 0
for bk in cfg["batch_keys"]:
    for lk in cfg["label_keys"]:
        for rep, info in reps.items():
            if info["fit_batch_key"] not in (None, bk):
                continue
            mine = agg(units[("full", rep, lk)], bk)
            for name, val in zip(names, mine):
                t = S[(S.batch_key == bk) & (S.label_key == lk) & (S.rep_id == rep) & (S.metric == name)].value_full_cells
                assert len(t) == 1; dmax = max(dmax, abs(float(t.iloc[0]) - val)); n += 1
out["aggregates_full_cells"] = dict(n_compared=n, max_abs_diff_vs_table=dmax)
pbk, plk = cfg["batch_keys"][0], cfg["label_keys"][0]; dmax = 0.0; n = 0; tot = {}
for r in range(1, N_RESAMPLES + 1):
    for rep, info in reps.items():
        if info["fit_batch_key"] not in (None, pbk):
            continue
        mine = agg(units[(f"rs{r:02d}", rep, plk)], pbk); tot[(r, rep)] = mine[2]
        for name, val in zip(names, mine):
            t = X[(X["resample"] == r) & (X.batch_key == pbk) & (X.label_key == plk) & (X.rep_id == rep) & (X.metric == name)].value
            assert len(t) == 1; dmax = max(dmax, abs(float(t.iloc[0]) - val)); n += 1
out["aggregates_resamples"] = dict(n_compared=n, max_abs_diff_vs_table=dmax)
chk = {}
for rep in ["geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l", f"expression_pca__harmony__{pbk}", f"expression_scvi__{pbk}"]:
    d = np.array([tot[(r, rep)] - tot[(r, "expression_pca")] for r in range(1, N_RESAMPLES + 1)])
    t = P[(P.batch_key == pbk) & (P.label_key == plk) & (P.rep_id == rep) & (P.metric == "agg_total_primary")].iloc[0]
    chk[rep] = dict(n_positive_recomputed=int((d > 0).sum()), n_positive_table=int(t.resample_n_diff_positive),
                    median_recomputed=float(np.median(d)), median_table=float(t.diff_resample_median),
                    p2_5_recomputed=float(np.quantile(d, 0.025)), p2_5_table=float(t["diff_resample_p2.5"]),
                    p97_5_recomputed=float(np.quantile(d, 0.975)), p97_5_table=float(t["diff_resample_p97.5"]))
out["paired_total_difference_vs_pca"] = chk

# (2) silhouette_label with scikit-learn (scib value = (mean silhouette + 1) / 2)
obs = load_obs(cohort); lab = obs[plk].to_numpy(); sil = {}
for rep in ["expression_pca", f"expression_scvi__{pbk}"]:
    x = load_rep(cohort, rep).astype(np.float64)
    s = float((silhouette_samples(x, lab, metric="euclidean").mean() + 1) / 2)
    u = [m["value"] for m in units[("full", rep, plk)]["metrics"] if m["metric"] == "silhouette_label"][0]
    sil[rep] = dict(sklearn=s, unit_value=u, abs_diff=abs(s - u))
out["silhouette_label_sklearn"] = sil

# (3) raw PCR R2 of donor for the expression PCA (variance-weighted between-donor share of each principal component)
x = load_rep(cohort, "expression_pca").astype(np.float64); x = x - x.mean(0)
uu, sv, vt = np.linalg.svd(x, full_matrices=False); pcs = uu * sv; var = sv ** 2
codes = pd.Categorical(obs[pbk]).codes; r2 = np.zeros(pcs.shape[1])
for j in range(pcs.shape[1]):
    g = pd.Series(pcs[:, j]).groupby(codes)
    r2[j] = float((g.size() * (g.mean() - pcs[:, j].mean()) ** 2).sum() / ((pcs[:, j] - pcs[:, j].mean()) ** 2).sum())
mine = float((var * r2).sum() / var.sum())
u = [m["value"] for m in units[("full", "expression_pca", plk)]["metrics"] if m["metric"] == "pcr_batch_r2_raw" and m["batch_key"] == pbk][0]
out["pcr_r2_donor_expression_pca"] = dict(numpy=mine, unit_value=u, abs_diff=abs(mine - u))

# (4) unit inventory
full = [u for (m, _, _), u in units.items() if m == "full"]; rs = [u for (m, _, _), u in units.items() if m != "full"]
ok_donors = all(set(u["donors_left_out"]) == set(resample_donors(cohort, u["resample"])[1]) for u in rs)
out["inventory"] = dict(full_units=len(full), resample_units=len(rs), full_n_cells=sorted({u["n_cells"] for u in full}),
                        resample_n_cells=sorted({u["n_cells"] for u in rs}), resample_n_donors=sorted({u["n_donors"] for u in rs}),
                        resample_left_out_donors_equal_seeded_draw=ok_donors,
                        min_fraction_self_in_neighbours=min(u["knn"]["fraction_self_in_neighbours"] for u in full + rs),
                        metrics_with_error=sum(1 for u in full + rs for m in u["metrics"] if m["error"]),
                        metrics_null=sum(1 for u in full + rs for m in u["metrics"] if m["value"] is None),
                        n_labels_present_full=sorted({(u["label_key"], u["n_labels_present"]) for u in full}),
                        n_labels_present_resamples_min_max=[min(u["n_labels_present"] for u in rs), max(u["n_labels_present"] for u in rs)],
                        silhouette_kernel=sorted({u["silhouette_kernel"] for u in full + rs}),
                        scib_metrics_version=sorted({u["versions"]["scib-metrics"] for u in full + rs}))
(RES / "validation" / "RECHECK_lung.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
