"""C1b step 08 (copy of C1 step 08; annotation numbers and table prefix adapted to lung): assemble unit JSONs into plot-ready long tables (no figures). Pure bookkeeping; no metric is recomputed."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from c1_common import C, R, RES, REPS, COHORTS, BASES, N_RESAMPLES, PREFIX, all_reps, sha

LABEL_ONLY = ["silhouette_label", "clisi_knn", "nmi_ari_cluster_labels_leiden_nmi", "nmi_ari_cluster_labels_leiden_ari",
              "nmi_ari_cluster_labels_kmeans_nmi", "nmi_ari_cluster_labels_kmeans_ari", "graph_connectivity"]
BATCH_ONLY = ["ilisi_knn", "pcr_comparison", "pcr_batch_r2_raw"]
BOTH = ["isolated_labels", "kbet_per_label", "silhouette_batch", "bras"]
CLASS = {"silhouette_batch": "batch_correction", "ilisi_knn": "batch_correction", "kbet_per_label": "batch_correction",
         "graph_connectivity": "batch_correction", "pcr_comparison": "batch_correction", "bras": "batch_correction_additional",
         "pcr_batch_r2_raw": "batch_raw_additional(lower=less batch variance)",
         "isolated_labels": "bio_conservation", "nmi_ari_cluster_labels_leiden_nmi": "bio_conservation",
         "nmi_ari_cluster_labels_leiden_ari": "bio_conservation", "silhouette_label": "bio_conservation", "clisi_knn": "bio_conservation",
         "nmi_ari_cluster_labels_kmeans_nmi": "bio_conservation_additional", "nmi_ari_cluster_labels_kmeans_ari": "bio_conservation_additional"}
BATCH_P = ["silhouette_batch", "ilisi_knn", "kbet_per_label", "graph_connectivity", "pcr_comparison"]
BIO_P = ["isolated_labels", "nmi_ari_cluster_labels_leiden_nmi", "nmi_ari_cluster_labels_leiden_ari", "silhouette_label", "clisi_knn"]
AGG = {
    "agg_batch_primary": BATCH_P, "agg_bio_primary": BIO_P,
    "agg_batch_S1_bras": ["bras", "ilisi_knn", "kbet_per_label", "graph_connectivity", "pcr_comparison"],
    "agg_bio_S2_kmeans": ["isolated_labels", "nmi_ari_cluster_labels_kmeans_nmi", "nmi_ari_cluster_labels_kmeans_ari", "silhouette_label", "clisi_knn"],
    "agg_batch_S3_no_pcr": ["silhouette_batch", "ilisi_knn", "kbet_per_label", "graph_connectivity"],
}
TOTALS = {"agg_total_primary": ("agg_batch_primary", "agg_bio_primary"), "agg_total_S1_bras": ("agg_batch_S1_bras", "agg_bio_primary"),
          "agg_total_S2_kmeans": ("agg_batch_primary", "agg_bio_S2_kmeans"), "agg_total_S3_no_pcr": ("agg_batch_S3_no_pcr", "agg_bio_primary"),
          "agg_total_S4_minmax": ("agg_batch_S4_minmax", "agg_bio_S4_minmax")}
# lung: fine-label donor-held-out equal-donor macro recall (all 27,000 queries), x100, as fixed in PROTOCOL.md section 7
ANNOT = {"lung": {"expression_pca": 76.69, "geneformer_v1": 68.79, "scgpt_cp": 71.10, "uce_4l": 77.91, "uce_33l": 77.02}}
ANNOT_SOURCE = R / "revision/D_lung_encoders/results/tables/MAIN_NUMBERS_donor_heldout_all_query.tsv"
ANNOT_SOURCE_SHA256 = "7ff9333182909c13bb19e4cd4bbaba9ca942d3370a59c466d9e5df2758e2b99b"
ANNOT_METHOD = {"expression_pca": "expression", "geneformer_v1": "geneformer", "scgpt_cp": "scgpt", "uce_4l": "uce4", "uce_33l": "uce33"}


def check_annot():
    """The hard-coded annotation numbers must equal the workstream-D table (read-only; nothing is recomputed)."""
    assert sha(ANNOT_SOURCE) == ANNOT_SOURCE_SHA256
    t = pd.read_csv(ANNOT_SOURCE, sep="\t")
    t = t[(t.kind == "endpoint") & (t.level == "fine_label") & (t.role == "primary")].set_index("method").equal_donor_macro_recall
    for rep, m in ANNOT_METHOD.items():
        assert abs(100 * float(t[m]) - ANNOT["lung"][rep]) < 0.005, (rep, t[m])


def read_units(cohort):
    rows, units, errors = [], [], []
    for p in sorted((RES / "units" / cohort).glob("*/*.json")):
        u = json.loads(p.read_text())
        units.append({k: u[k] for k in ["cohort", "rep_id", "mode", "label_key", "n_cells", "dims", "n_donors", "n_labels_present", "seconds_total", "finished_utc"]}
                     | {"knn_seconds": u["knn"]["seconds"], "knn_fraction_self_first": u["knn"]["fraction_self_first"],
                        "knn_fraction_self_in_neighbours": u["knn"]["fraction_self_in_neighbours"], "n_batches_present": json.dumps(u["n_batches_present"])})
        for m in u["metrics"]:
            rows.append(dict(cohort=cohort, rep_id=u["rep_id"], base=u["base"], correction=u["correction"], fit_batch_key=u["fit_batch_key"],
                             mode=u["mode"], resample=u["resample"], unit_label_key=u["label_key"], metric=m["metric"],
                             m_batch_key=m["batch_key"], m_label_key=m["label_key"], value=m["value"], seconds=m["seconds"], error=m["error"]))
            if m["error"]:
                errors.append(dict(cohort=cohort, rep_id=u["rep_id"], mode=u["mode"], label_key=u["label_key"], metric=m["metric"],
                                   batch_key=m["batch_key"], error=str(m["error"]).strip().splitlines()[-1][:300]))
    return pd.DataFrame(rows), pd.DataFrame(units), pd.DataFrame(errors)


def context_table(raw, cohort):
    """One row per (mode, batch_key, label_key, rep_id, metric): the evaluation context is made explicit."""
    cfg = COHORTS[cohort]; reps = all_reps(cohort); out = []
    for mode, d in raw.groupby("mode"):
        lks = cfg["label_keys"] if mode == "full" else [cfg["label_keys"][0]]
        bks = cfg["batch_keys"] if mode == "full" else [cfg["batch_keys"][0]]
        for bk in bks:
            for lk in lks:
                for rep_id, info in reps.items():
                    if info["fit_batch_key"] not in (None, bk):
                        continue
                    u = d[(d.rep_id == rep_id) & (d.unit_label_key == lk)]
                    if u.empty:
                        continue
                    for metric in LABEL_ONLY + BATCH_ONLY + BOTH:
                        s = u[u.metric == metric]
                        if metric not in LABEL_ONLY:
                            s = s[s.m_batch_key == bk]
                        if s.empty:
                            continue
                        assert len(s) == 1, (cohort, mode, bk, lk, rep_id, metric, len(s))
                        r = s.iloc[0]
                        out.append(dict(cohort=cohort, mode=mode, resample=int(r["resample"]), batch_key=bk, label_key=lk, rep_id=rep_id,
                                        representation=info["base"], correction=info["correction"], metric=metric,
                                        value=(np.nan if r["value"] is None else float(r["value"])), error=r["error"]))
    return pd.DataFrame(out)


def add_aggregates(ctx):
    keys = ["cohort", "mode", "resample", "batch_key", "label_key"]
    extra = []
    for k, g in ctx.groupby(keys):
        wide = g.pivot(index="rep_id", columns="metric", values="value")
        meta = g.drop_duplicates("rep_id").set_index("rep_id")[["representation", "correction"]]
        agg = pd.DataFrame(index=wide.index)
        for name, members in AGG.items():
            have = [m for m in members if m in wide.columns]
            if len(have) < len(members) and "kmeans" in name:
                continue  # KMeans is by protocol only available for full cells x primary label
            agg[name] = wide[have].mean(axis=1, skipna=True)
            agg[name + "__n_metrics_used"] = wide[have].notna().sum(axis=1)
        prim = [m for m in BATCH_P + BIO_P if m in wide.columns]
        rng = wide[prim].max() - wide[prim].min()
        scaled = (wide[prim] - wide[prim].min()) / rng.replace(0, np.nan)
        scaled = scaled.fillna(0.0).where(wide[prim].notna())  # constant metric -> 0 for all (sklearn MinMaxScaler behaviour)
        agg["agg_batch_S4_minmax"] = scaled[[m for m in BATCH_P if m in prim]].mean(axis=1, skipna=True)
        agg["agg_bio_S4_minmax"] = scaled[[m for m in BIO_P if m in prim]].mean(axis=1, skipna=True)
        for tot, (b, bi) in TOTALS.items():
            if b in agg and bi in agg:
                agg[tot] = 0.4 * agg[b] + 0.6 * agg[bi]
        for rep_id, row in agg.iterrows():
            for name, v in row.items():
                if name.endswith("__n_metrics_used"):
                    continue
                n_used = row.get(name + "__n_metrics_used", np.nan)
                flag = None
                if name in AGG and n_used < len(AGG[name]):
                    flag = f"only {int(n_used)} of {len(AGG[name])} member metrics available"
                extra.append(dict(zip(keys, k)) | dict(rep_id=rep_id, representation=meta.loc[rep_id, "representation"],
                                                         correction=meta.loc[rep_id, "correction"], metric=name, value=float(v), error=flag))
    return pd.concat([ctx, pd.DataFrame(extra)], ignore_index=True)


def summarise(ctx):
    idx = ["cohort", "batch_key", "label_key", "rep_id", "representation", "correction", "metric"]
    full = ctx[ctx["mode"] == "full"].set_index(idx)[["value", "error"]].rename(columns={"value": "value_full_cells", "error": "note_full"})
    rs = ctx[ctx["mode"] != "full"]
    if len(rs):
        g = rs.groupby(idx)["value"]
        s = pd.DataFrame({"resample_n": g.count(), "resample_median": g.median(), "resample_p2.5": g.quantile(0.025),
                          "resample_p97.5": g.quantile(0.975), "resample_min": g.min(), "resample_max": g.max(),
                          "resample_n_failed_or_nan": g.apply(lambda v: int(v.isna().sum()))})
        full = full.join(s, how="left")
    return full.reset_index()


def paired(ctx):
    idx = ["cohort", "mode", "resample", "batch_key", "label_key", "metric"]
    ref = ctx[ctx.rep_id == "expression_pca"].set_index(idx)["value"].rename("pca_value")
    d = ctx[ctx.rep_id != "expression_pca"].join(ref, on=idx)
    d["diff"] = d["value"] - d["pca_value"]
    key = ["cohort", "batch_key", "label_key", "rep_id", "representation", "correction", "metric"]
    full = d[d["mode"] == "full"].set_index(key)[["value", "pca_value", "diff"]].rename(
        columns={"value": "value_full_cells", "pca_value": "pca_value_full_cells", "diff": "diff_vs_pca_full_cells"})
    rs = d[d["mode"] != "full"]
    if len(rs):
        g = rs.groupby(key)["diff"]
        s = pd.DataFrame({"resample_n": g.count(), "diff_resample_median": g.median(), "diff_resample_p2.5": g.quantile(0.025),
                          "diff_resample_p97.5": g.quantile(0.975), "diff_resample_min": g.min(), "diff_resample_max": g.max(),
                          "resample_n_diff_positive": g.apply(lambda v: int((v > 0).sum())),
                          "resample_n_diff_negative": g.apply(lambda v: int((v < 0).sum()))})
        full = full.join(s, how="left")
    return full.reset_index()


def rank_table(summary, cohort):
    cfg = COHORTS[cohort]; rows = []
    ann = pd.Series(ANNOT[cohort])
    for bk in cfg["batch_keys"]:
        for lk in cfg["label_keys"]:
            s = summary[(summary.cohort == cohort) & (summary.batch_key == bk) & (summary.label_key == lk) & (summary.correction == "none")]
            for metric, g in s.groupby("metric"):
                v = g.set_index("rep_id")["value_full_cells"].reindex(BASES)
                if v.isna().any():
                    continue
                higher_better = metric != "pcr_batch_r2_raw"
                rk = v.rank(ascending=not higher_better, method="min")
                rho = spearmanr(v.values if higher_better else -v.values, ann.reindex(BASES).values).statistic
                for rep in BASES:
                    rows.append(dict(cohort=cohort, batch_key=bk, label_key=lk, metric=metric, representation=rep,
                                     value_full_cells=v[rep], rank_integration_metric=int(rk[rep]),
                                     annotation_fine_macro_recall=ann[rep], rank_annotation=int(ann.rank(ascending=False)[rep]),
                                     spearman_rho_vs_annotation_n5=rho))
    return pd.DataFrame(rows)


def main():
    out = RES / "tables"; out.mkdir(parents=True, exist_ok=True)
    check_annot()
    S, P, RK, U, E, CTX, FIT = [], [], [], [], [], [], []
    for cohort in COHORTS:
        raw, units, errors = read_units(cohort)
        if raw.empty:
            continue
        ctx = add_aggregates(context_table(raw, cohort))
        summ = summarise(ctx)
        S.append(summ); P.append(paired(ctx)); RK.append(rank_table(summ, cohort)); U.append(units); E.append(errors); CTX.append(ctx)
        for p in sorted((REPS / cohort).glob("*.json")):
            j = json.loads(p.read_text())
            FIT.append(dict(cohort=cohort, rep_id=j.get("rep_id", "expression_pca"), batch_key=j.get("batch_key"), seconds=j.get("seconds"),
                            harmony_iterations=j.get("iterations_completed"), harmony_converged=j.get("converged_by_package_criterion"),
                            harmony_correction_l2_mean=j.get("correction_l2_mean"), input_l2_mean=j.get("input_l2_mean"),
                            scvi_epochs=j.get("epochs_trained"), scvi_final_elbo_train=j.get("final_elbo_train"),
                            pca_explained_variance_ratio_sum=j.get("explained_variance_ratio_sum"),
                            sha256=j.get("sha256", j.get("expression_pca_sha256"))))
    S = pd.concat(S); S["metric_class"] = S.metric.map(CLASS).fillna("aggregate_convention")
    cols = ["cohort", "batch_key", "label_key", "representation", "correction", "rep_id", "metric", "metric_class", "value_full_cells"] + \
           [c for c in S.columns if c.startswith("resample_")] + ["note_full"]
    S[[c for c in cols if c in S.columns]].to_csv(out / f"{PREFIX}_metrics_long.tsv", sep="\t", index=False, float_format="%.6g")
    for cohort in S.cohort.unique():
        S[S.cohort == cohort][[c for c in cols if c in S.columns]].to_csv(out / f"{PREFIX}_metrics_long_{cohort}.tsv", sep="\t", index=False, float_format="%.6g")
    Pd = pd.concat(P); Pd["metric_class"] = Pd.metric.map(CLASS).fillna("aggregate_convention")
    Pd.to_csv(out / f"{PREFIX}_paired_diff_vs_pca.tsv", sep="\t", index=False, float_format="%.6g")
    pd.concat(RK).to_csv(out / f"{PREFIX}_rank_vs_annotation.tsv", sep="\t", index=False, float_format="%.6g")
    pd.concat(U).to_csv(out / f"{PREFIX}_unit_runtime.tsv", sep="\t", index=False)
    Ed = pd.concat(E) if any(len(e) for e in E) else pd.DataFrame(columns=["cohort", "rep_id", "mode", "label_key", "metric", "batch_key", "error"])
    Ed.to_csv(out / f"{PREFIX}_metric_failures.tsv", sep="\t", index=False)
    pd.DataFrame(FIT).to_csv(out / f"{PREFIX}_representation_fits.tsv", sep="\t", index=False, float_format="%.6g")
    X = pd.concat(CTX); X[X["mode"] != "full"].drop(columns=["error"]).to_csv(out / f"{PREFIX}_resample_values_long.tsv", sep="\t", index=False, float_format="%.6g")
    val = [json.loads(p.read_text()) for p in sorted((RES / "validation").glob("E2_*.json"))]
    if val:
        pd.DataFrame([r for v in val for r in v]).to_csv(out / f"{PREFIX}_E2_silhouette_kernel_validation.tsv", sep="\t", index=False, float_format="%.3g")
    print("ASSEMBLED", {c: int((S.cohort == c).sum()) for c in S.cohort.unique()}, "failures", len(Ed), "units", sum(len(u) for u in U))


if __name__ == "__main__":
    main()
