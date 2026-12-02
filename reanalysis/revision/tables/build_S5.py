"""Table S5 - batch integration (every metric and aggregate) and perturbation prediction (every arm, split, metric)."""
import re

import numpy as np
import pandas as pd

from common import COHORT, COHORT_ORDER, L, LEVEL_ORDER, LEVEL_ROLE, Sheet, n_labels, order_by, rel, tsv

SCRIPT = "scripts/build_S5.py"
C1 = L / "C1_integration/results/tables"
C1B = L / "C1b_integration_lung/results/tables"
C2 = L / "C2_perturbation/results"

BATCH = {"batch_id": "processing batch", "donor_id": "donor", "channel": "processing channel", "sample": "sample"}
BASE = {"expression_pca": "Expression PCs", "geneformer_v1": "Geneformer", "scgpt_cp": "scGPT", "uce_4l": "UCE 4-layer", "uce_33l": "UCE 33-layer",
        "expression_counts_hvg2000": "scVI on counts"}
REP_ORDER = ["Expression PCs", "Geneformer", "scGPT", "UCE 4-layer", "UCE 33-layer", "scVI on counts", "Expression PCs + Harmony",
             "Geneformer + Harmony", "scGPT + Harmony", "UCE 4-layer + Harmony", "UCE 33-layer + Harmony"]
METRIC = {  # result name -> (display name, group)
    "silhouette_label": ("Silhouette, labels", "conservation metric"), "clisi_knn": ("cLISI", "conservation metric"),
    "nmi_ari_cluster_labels_leiden_nmi": ("NMI, Leiden clusters", "conservation metric"),
    "nmi_ari_cluster_labels_leiden_ari": ("ARI, Leiden clusters", "conservation metric"),
    "isolated_labels": ("Isolated labels", "conservation metric"),
    "nmi_ari_cluster_labels_kmeans_nmi": ("NMI, k-means clusters", "conservation metric, alternative"),
    "nmi_ari_cluster_labels_kmeans_ari": ("ARI, k-means clusters", "conservation metric, alternative"),
    "silhouette_batch": ("Silhouette, batch", "batch metric"), "ilisi_knn": ("iLISI", "batch metric"), "kbet_per_label": ("kBET per label", "batch metric"),
    "graph_connectivity": ("Graph connectivity", "batch metric"), "pcr_comparison": ("PCR comparison", "batch metric"),
    "bras": ("BRAS", "batch metric, alternative"), "pcr_batch_r2_raw": ("Variance explained by batch in the PCs, raw R2 (lower = less)", "batch quantity, not in any aggregate"),
    "agg_batch_primary": ("Batch score, primary", "aggregate"), "agg_bio_primary": ("Conservation score, primary", "aggregate"),
    "agg_total_primary": ("Total, primary", "aggregate"),
    "agg_batch_S1_bras": ("Batch score, alternative 1 (BRAS)", "aggregate"), "agg_total_S1_bras": ("Total, alternative 1 (BRAS)", "aggregate"),
    "agg_bio_S2_kmeans": ("Conservation score, alternative 2 (k-means)", "aggregate"), "agg_total_S2_kmeans": ("Total, alternative 2 (k-means)", "aggregate"),
    "agg_batch_S3_no_pcr": ("Batch score, alternative 3 (no PCR comparison)", "aggregate"),
    "agg_total_S3_no_pcr": ("Total, alternative 3 (no PCR comparison)", "aggregate"),
    "agg_batch_S4_minmax": ("Batch score, alternative 4 (min-max scaled)", "aggregate"),
    "agg_bio_S4_minmax": ("Conservation score, alternative 4 (min-max scaled)", "aggregate"),
    "agg_total_S4_minmax": ("Total, alternative 4 (min-max scaled)", "aggregate"),
}
METRIC_ORDER = [v[0] for v in METRIC.values()]
AGG_NOTE = ("Aggregates (scib-metrics convention): batch score = mean of the five batch metrics (silhouette batch, iLISI, kBET per label, graph "
            "connectivity, PCR comparison); conservation score = mean of the five conservation metrics (silhouette labels, cLISI, NMI and ARI of "
            "Leiden clusters, isolated labels); total = 0.4 x batch + 0.6 x conservation. Alternatives: 1, BRAS in place of silhouette batch; "
            "2, k-means in place of Leiden clustering (primary label level only); 3, batch score without PCR comparison; 4, every metric min-max "
            "scaled across the 11 representations before averaging.")
REP_NOTE = ("Representations: 50 principal components of expression; the four frozen encoder embeddings; each of the five after Harmony; scVI "
            "trained on counts. Harmony and scVI use the batch variable of the row. Metrics from scib-metrics 0.5.8; all metrics are scaled so that "
            "higher is better, except the raw R2.")


def _load():
    m = pd.concat([tsv(C1 / "C1_metrics_long.tsv"), tsv(C1B / "C1b_metrics_long.tsv")], ignore_index=True)
    p = pd.concat([tsv(C1 / "C1_paired_diff_vs_pca.tsv"), tsv(C1B / "C1b_paired_diff_vs_pca.tsv")], ignore_index=True)
    for d in (m, p):
        d["Cohort"] = d.cohort.map(COHORT)
        d["Batch variable"] = d.batch_key.map(BATCH)
        d["Label level"] = d.label_key.map(LEVEL_ROLE)
        d["Labels [n]"] = [n_labels(c, l) for c, l in zip(d.cohort, d.label_key)]
        d["Representation"] = d.representation.map(BASE) + np.where(d.correction == "harmony", " + Harmony", "")
        assert d["Representation"].isin(REP_ORDER).all() and d.metric.isin(METRIC).all()
    return m, p


def s5a(m):
    key = ["cohort", "batch_key", "label_key", "Cohort", "Batch variable", "Label level", "Labels [n]", "Representation"]
    assert m[key + ["metric"]].duplicated().sum() == 0
    prim = m[m.resample_n.notna()][["cohort", "batch_key", "label_key"]].drop_duplicates().assign(primary="yes")
    w = m.pivot(index=key, columns="metric", values="value_full_cells").reset_index()
    w = w.merge(prim, on=["cohort", "batch_key", "label_key"], how="left")
    out = w[["Cohort", "Batch variable", "Label level", "Labels [n]"]].copy()
    out["Primary variables of the cohort"] = w.primary.fillna("no")
    out["Representation"] = w["Representation"]
    for k, (nm, grp) in METRIC.items():
        out[f"{nm} [score]"] = w[k]
    out["__l"] = out["Label level"].map(LEVEL_ORDER)
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Primary variables of the cohort": ["yes", "no"], "Batch variable": list(BATCH.values()), "__l": None,
                           "Representation": REP_ORDER}).drop(columns="__l")
    cs = tsv(L / "figures_v1/derived/cohort_sizes.tsv").set_index("cohort").cells
    notes = [f"All cells of each cohort (blood {int(cs['blood']):,}; skin {int(cs['skin']):,}; lung {int(cs['lung']):,}). One row per cohort, batch variable, label level and representation; "
             "one column per metric or aggregate.", REP_NOTE, AGG_NOTE,
             "Primary variables: blood, processing batch and the intermediate label level; skin and lung, donor and the fine label level. "
             "The other rows repeat the analysis with a second batch variable or another label level. The k-means columns exist for the "
             "primary label level only.",
             "Batch is nested in donor (blood) and donor is confounded with disease (skin) or with sex, smoking, age and assay chemistry (lung), "
             "so a higher batch score is not unconditionally better."]
    return Sheet("S5a", "Table S5a. Batch integration: every metric and aggregate for 11 representations, three cohorts, both batch variables and all label levels (all cells).",
                 out, notes=notes, sources=[rel(C1 / "C1_metrics_long.tsv"), rel(C1B / "C1b_metrics_long.tsv")], script=SCRIPT).finalize()


def s5b(m, p):
    k = ["cohort", "batch_key", "label_key", "Representation", "metric"]
    a = m[m.resample_n.notna()].copy()
    assert (a.resample_n == 20).all() and (a.resample_n_failed_or_nan == 0).all()
    b = p[p.resample_n.notna()][k + ["diff_vs_pca_full_cells", "diff_resample_min", "diff_resample_max", "diff_resample_median",
                                    "resample_n_diff_positive"]]
    d = a.merge(b, on=k, how="left", validate="1:1")
    assert d[d["Representation"] != "Expression PCs"].diff_vs_pca_full_cells.notna().all()
    out = pd.DataFrame({
        "Cohort": d["Cohort"], "Batch variable": d["Batch variable"], "Label level": d["Label level"], "Labels [n]": d["Labels [n]"],
        "Representation": d["Representation"], "Kind": d.metric.map(lambda x: METRIC[x][1]), "Metric or aggregate": d.metric.map(lambda x: METRIC[x][0]),
        "All cells [score]": d.value_full_cells,
        "Donor subsets [n]": d.resample_n, "Lowest donor subset [score]": d.resample_min, "Highest donor subset [score]": d.resample_max,
        "Median of donor subsets [score]": d.resample_median,
        "Minus expression PCs, all cells [score]": d.diff_vs_pca_full_cells,
        "Minus expression PCs, lowest donor subset [score]": d.diff_resample_min,
        "Minus expression PCs, highest donor subset [score]": d.diff_resample_max,
        "Donor subsets with a positive difference [n]": d.resample_n_diff_positive,
    })
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Metric or aggregate": METRIC_ORDER, "Representation": REP_ORDER})
    notes = ["Primary variables of each cohort (blood: processing batch, intermediate labels; skin and lung: donor, fine labels).",
             "Donor subsets: 20 subsets, each leaving out a random quarter of the donors; the representations are those fitted on all cells. The range "
             "(lowest to highest subset) is descriptive and is not a confidence interval.",
             "Minus expression PCs: difference from the uncorrected expression principal components, computed on all cells and within each subset; "
             "empty for the expression PCs themselves. The k-means alternative was computed on all cells only and is in Table S5a.",
             REP_NOTE, AGG_NOTE]
    return Sheet("S5b", "Table S5b. Batch integration, primary variables: values on all cells, range over 20 donor subsets, and differences from the expression principal components.",
                 out, notes=notes, sources=[rel(C1 / "C1_metrics_long.tsv"), rel(C1B / "C1b_metrics_long.tsv"), rel(C1 / "C1_paired_diff_vs_pca.tsv"),
                                            rel(C1B / "C1b_paired_diff_vs_pca.tsv")], script=SCRIPT).finalize()


# ----------------------------------------------------------------------------- perturbation prediction
DATASET = {"replogle_k562_essential": "K562, CRISPR interference screen of essential genes",
           "replogle_rpe1_essential": "RPE1, CRISPR interference screen of essential genes",
           "replogle_rpe1_essential->replogle_k562_essential": "Trained on RPE1, tested on K562",
           "replogle_k562_essential->replogle_rpe1_essential": "Trained on K562, tested on RPE1",
           "norman": "K562, CRISPR activation screen with double perturbations (secondary)"}
SPLIT = {"random": "random split of perturbations", "group_strict": "held-out groups of genes linked through protein complexes",
         "group_primary": "held-out primary protein complexes", "xline_unseen": "other cell line; test genes not perturbed in training",
         "xline_seen": "other cell line; same genes perturbed in training", "single_random": "single perturbations, random split",
         "double_random": "double perturbations, random split", "double_gene_holdout": "double perturbations with a held-out gene"}
COV = {"intersection_all": "perturbations covered by every embedding (primary)", "intersection_fm": "perturbations covered by the three model vocabularies"}
PMETRIC = {"l2_top1000": "L2 error, 1,000 most expressed genes (lower is better)", "pearson_top1000": "Pearson correlation of changes, 1,000 most expressed genes",
           "pearson_all": "Pearson correlation of changes, all read-out genes"}
ARM = {"mean_baseline": "Mean of the training perturbations (baseline)", "no_change": "No change", "scgpt_cp": "scGPT gene embedding",
       "geneformer_v1_10m": "Geneformer gene embedding", "uce4l_token_encoder": "UCE 4-layer gene embedding",
       "uce33l_token_encoder": "UCE 33-layer gene embedding", "uce_esm2_input": "ESM2 protein embedding (input of UCE)",
       "expr_trainPCA10": "Expression, 10 PCs of the training data", "expr_trainPCA50": "Expression, 50 PCs of the training data",
       "ref_lpm_fixed": "Reference linear model with its published settings", "copy_same_gene": "Change of the same gene copied from the training cell line",
       "additive": "Sum of the two single-perturbation changes"}
LABEL = {"better": "better", "worse": "worse", "not_distinguishable": "interval includes 0"}


def _arm(a):
    if a in ARM:
        return ARM[a]
    mm = re.fullmatch(r"random_d(\d+)_(s(\d)|avg)", a)
    assert mm, a
    return f"Random embedding, {int(mm.group(1)):,} dimensions, " + ("mean of three seeds" if mm.group(2) == "avg" else f"seed {mm.group(3)}")


ARM_ORDER = list(ARM.values())


def s5c():
    s = tsv(C2 / "summary_long.tsv")
    s = s[(s.readout == "pca10") & s.coverage.isin(COV)]
    key = ["dataset", "split", "coverage", "arm", "metric"]
    assert s[key + ["score_type"]].duplicated().sum() == 0
    w = s.pivot(index=key, columns="score_type", values=["estimate", "ci95_lo", "ci95_hi", "label_vs_reference"])
    w.columns = [f"{a}__{b}" for a, b in w.columns]
    w = w.reset_index().merge(s[s.score_type == "raw"][key + ["n_test_perturbations", "ci_unit"]], on=key, validate="1:1")
    base = s[(s.arm == "mean_baseline") & (s.score_type == "raw")][["dataset", "split", "coverage", "metric", "estimate"]].rename(columns={"estimate": "base"})
    w = w.merge(base, on=["dataset", "split", "coverage", "metric"], validate="m:1")
    isl2 = w.metric == "l2_top1000"
    num = lambda c: pd.to_numeric(w[c], errors="coerce")
    red = np.where(isl2, -100 * num("estimate__delta_vs_mean") / w.base, np.nan)
    red_lo = np.where(isl2, -100 * num("ci95_hi__delta_vs_mean") / w.base, np.nan)
    red_hi = np.where(isl2, -100 * num("ci95_lo__delta_vs_mean") / w.base, np.nan)
    out = pd.DataFrame({
        "Evaluation": w.dataset.map(DATASET), "Split": w.split.map(SPLIT), "Test perturbations": w.coverage.map(COV),
        "Test perturbations [n]": w.n_test_perturbations, "Gene embedding or comparator": w.arm.map(_arm), "Metric": w.metric.map(PMETRIC),
        "Value [score]": num("estimate__raw"), "Value, 95% interval lower [score]": num("ci95_lo__raw"), "Value, 95% interval upper [score]": num("ci95_hi__raw"),
        "Minus mean baseline [score]": num("estimate__delta_vs_mean"),
        "Minus mean baseline, 95% interval lower [score]": num("ci95_lo__delta_vs_mean"),
        "Minus mean baseline, 95% interval upper [score]": num("ci95_hi__delta_vs_mean"),
        "Relative to mean baseline": w["label_vs_reference__delta_vs_mean"].map(LABEL).fillna(""),
        "L2 error reduction relative to mean baseline [%]": red, "L2 error reduction, 95% interval lower [%]": red_lo,
        "L2 error reduction, 95% interval upper [%]": red_hi,
        "Minus expression 10-PC embedding [score]": num("estimate__delta_vs_expr"),
        "Minus expression 10-PC embedding, 95% interval lower [score]": num("ci95_lo__delta_vs_expr"),
        "Minus expression 10-PC embedding, 95% interval upper [score]": num("ci95_hi__delta_vs_expr"),
        "Relative to expression 10-PC embedding": w["label_vs_reference__delta_vs_expr"].map(LABEL).fillna(""),
        "Unit resampled for the intervals": w.ci_unit.map({"perturbation": "perturbation", "cluster_group": "held-out group"}),
    })
    fmt = {c: "num4" for c in out.columns if c.startswith("Minus ")}
    arms = ARM_ORDER + sorted(set(out["Gene embedding or comparator"]) - set(ARM_ORDER),
                              key=lambda x: (int(re.search(r"([\d,]+) dimensions", x).group(1).replace(",", "")), x))
    out = order_by(out, **{"Evaluation": list(DATASET.values()), "Split": list(SPLIT.values()), "Test perturbations": list(COV.values()),
                           "Metric": list(PMETRIC.values()), "Gene embedding or comparator": arms})
    notes = [
        "Task: predict the expression change of a held-out single-gene perturbation from an embedding of the perturbed gene, with one linear model "
        "for every embedding (ridge regression of the centred training changes on the standardized embedding; ridge strength chosen by inner "
        "cross-validation; prediction projected on the first 10 principal components of the training data). No model was fine-tuned.",
        "Gene embeddings are frozen, context-free gene or token embeddings read from the checkpoints. 'ESM2 protein embedding' is the input that UCE "
        "takes from a protein language model, not something UCE learned. Comparators: mean of the training perturbations (baseline), no change, "
        "expression principal components of the training data, random embeddings of five sizes (three seeds each and their mean), a reference "
        "linear model with its published settings, and, where defined, the copied change of the same gene or the sum of two single perturbations.",
        "Metrics per held-out perturbation on changes relative to control: L2 error over the 1,000 read-out genes with the highest control "
        "expression (lower is better); Pearson correlation of predicted and observed change over the same 1,000 genes and over all 5,000 read-out "
        "genes (higher is better; undefined for 'no change').",
        "Minus mean baseline: embedding minus baseline on identical test perturbations and folds; for L2 a negative value favours the embedding. "
        "L2 error reduction [%] = -100 x (L2 minus mean baseline) / L2 of the mean baseline. 'Relative to ...': better or worse when the 95% "
        "interval of the paired difference excludes 0.",
        "Intervals: 2,000 bootstrap resamples of test perturbations, or of whole held-out groups for the two protein-complex splits. "
        "Random split: 5 folds x 5 repeats.",
        "The comparison with the expression 10-PC embedding exists only for the perturbations covered by every embedding. Results with the "
        "identity read-out and with each embedding's own gene coverage are in the result file and are not repeated here.",
    ]
    return Sheet("S5c", "Table S5c. Perturbation prediction: every gene embedding and comparator, split and metric, with 95% intervals.", out, fmt=fmt,
                 notes=notes, sources=[rel(C2 / "summary_long.tsv")], script=SCRIPT).finalize()


def build():
    m, p = _load()
    return [s5a(m), s5b(m, p), s5c()]


if __name__ == "__main__":
    for s in build():
        print(s.name, s.df.shape, "dups", int(s.df.duplicated().sum()))
        print(s.df.head(2).T.to_string()[:2600])
        print({k: int(v) for k, v in s.df.isna().sum().items() if v > 0})


# ============================================================================= dataset totals next to the test perturbations
def _totals():
    """Perturbations in each dataset (K562, RPE1), genes perturbed in both lines, and conditions of the secondary dataset."""
    c = tsv(C2 / "coverage.tsv")
    tot = {}
    for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
        v = c[(c.dataset == ds)].n_total.dropna().unique()
        assert len(v) == 1
        tot[ds] = int(v[0])
    for ds in ("replogle_k562_essential->replogle_rpe1_essential", "replogle_rpe1_essential->replogle_k562_essential"):
        v = c[(c.dataset == ds) & c.unit.str.startswith("test genes")].n_total.unique()
        assert len(v) == 1
        tot[ds] = int(v[0])
    n = c[c.dataset == "norman"]
    tot["norman_single"] = int(n[n.unit == "single conditions"].n_total.iloc[0])
    tot["norman_double"] = int(n[n.unit == "double conditions"].n_total.iloc[0])
    return tot


def _add_totals(sheet):
    tot = _totals()
    inv_ds = {v: k for k, v in DATASET.items()}
    inv_sp = {v: k for k, v in SPLIT.items()}

    def f(ev, sp):
        ds = inv_ds[ev]
        if ds == "norman":
            return tot["norman_single"] if inv_sp[sp].startswith("single") else tot["norman_double"]
        return tot[ds]

    d = sheet.df
    col = "Perturbations in the dataset [n]"
    d.insert(4, col, [f(a, b) for a, b in zip(d["Evaluation"], d["Split"])])
    sheet.fmt[col] = "int"
    sheet.notes.insert(1, "Perturbations in the dataset: single-gene perturbations of the screen; for the cross-cell-line evaluations the genes perturbed in "
                          "both cell lines; for the activation screen its single or double perturbation conditions. Test perturbations are the subset "
                          "covered by the embeddings named in the column 'Test perturbations'; the primary analysis therefore uses a minority "
                          "of each screen.")
    sheet.sources.append(rel(C2 / "coverage.tsv"))
    return sheet


_build_core = build


def build():
    a, b, c = _build_core()
    return [a, b, _add_totals(c)]
