#!/usr/bin/env python
"""C2 step 06 - aggregate per-perturbation scores into the pre-specified tables (PROTOCOL.md v1.0, sections 8-10).

Outputs (results/): summary_long.tsv, paired_differences.tsv, pairwise_arm_differences.tsv, rank_change_summary.tsv,
label_change_summary.tsv, lambda_selected.tsv, coverage.tsv, headline_primary.tsv
"""
import os, sys, json, itertools, gzip
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "8")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2lib as L

RES_IN = f"{L.C}/results"
ALL_TASKS = ["replogle_k562_essential", "replogle_rpe1_essential", "xline", "norman"]
# usage: 06_summarize.py [out_dir] [task ...]   (defaults: results/, all four tasks; all four are required for the final tables)
RES = sys.argv[1] if len(sys.argv) > 1 else RES_IN
TASKS = sys.argv[2:] if len(sys.argv) > 2 else ALL_TASKS
os.makedirs(RES, exist_ok=True)
METRICS = ["l2_top1000", "pearson_top1000", "pearson_all"]
HIGHER_BETTER = {"l2_top1000": False, "pearson_top1000": True, "pearson_all": True}
NBOOT, BOOT_SEED = 2000, 20261125
RAND_AVG = [f"random_d{d}_avg" for d in L.RANDOM_DIMS]
RANKED = L.FM_ARMS + L.EXPR_ARMS + RAND_AVG + ["mean_baseline"]
GROUP_COL = {"group_strict": "group_strict", "group_primary": "group_primary"}


def label(lo, hi, higher_better):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "NA"
    if lo > 0:
        return "better" if higher_better else "worse"
    if hi < 0:
        return "worse" if higher_better else "better"
    return "not_distinguishable"


def boot_weights(n, groups=None):
    rng = np.random.default_rng(BOOT_SEED)
    Wp = rng.multinomial(n, np.full(n, 1.0 / n), size=NBOOT).astype(np.float64) / n
    Wc = None
    if groups is not None:
        codes, _ = pd.factorize(pd.Series(groups))
        g = codes.max() + 1
        rng = np.random.default_rng(BOOT_SEED + 1)
        cnt = rng.multinomial(g, np.full(g, 1.0 / g), size=NBOOT)[:, codes].astype(np.float64)
        Wc = cnt / cnt.sum(1, keepdims=True)
    return Wp, Wc


def ci(x, W):
    if W is None or not np.isfinite(x).all():
        return np.nan, np.nan
    b = W @ x
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def kendall_disc(a, b):
    """a, b: goodness vectors over the same arms. returns tau-a and number of discordant pairs."""
    n = len(a); conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            conc += s > 0; disc += s < 0
    tot = n * (n - 1) // 2
    return (conc - disc) / tot if tot else np.nan, int(disc), tot


summary, pairwise, lam_rows, rankvals, cov_rows = [], [], [], {}, []
labels_store = {}
for task in TASKS:
    d = pd.read_csv(f"{RES_IN}/per_perturbation/{task}.tsv.gz", sep="\t")
    folds = None
    if os.path.exists(f"{RES_IN}/per_perturbation/{task}.folds.tsv.gz"):
        folds = pd.read_csv(f"{RES_IN}/per_perturbation/{task}.folds.tsv.gz", sep="\t").set_index("condition")
    # lambda table
    lm = d[d.lam.notna() & (d.arm != "ref_lpm_fixed")].drop_duplicates(["dataset", "split", "coverage", "readout", "repeat", "fold", "arm"])
    for key, g in lm.groupby(["dataset", "split", "coverage", "readout", "arm"]):
        lam_rows.append(list(key) + [len(g), float(np.median(g.lam)), float(g.lam.min()), float(g.lam.max()),
                                     float((g.lam >= L.LAMBDAS.max()).mean()), float((g.lam <= L.LAMBDAS.min()).mean())])
    for (dataset, split, coverage, readout), blk in d.groupby(["dataset", "split", "coverage", "readout"], sort=False):
        conds = sorted(blk.condition.unique())
        cidx = {c: i for i, c in enumerate(conds)}
        n = len(conds)
        groups = None
        if split in GROUP_COL and folds is not None:
            groups = folds.loc[conds, GROUP_COL[split]].values
        Wp, Wc = boot_weights(n, groups)
        Wmain = Wc if Wc is not None else Wp
        # per-condition averages (over repeats / test instances), per-repeat and per-fold means
        per = blk.groupby(["arm", "condition"])[METRICS + ["mse_all"]].mean()
        rep_mean = blk.groupby(["arm", "repeat"])[METRICS].mean()
        fold_mean = blk.groupby(["arm", "repeat", "fold"])[METRICS].mean()
        n_inst = blk.groupby("arm").size()
        ntrain = blk.groupby("arm").n_train.median()
        arms = list(blk.arm.unique())
        M = {}
        for a in arms:
            x = per.loc[a].reindex(conds)
            M[a] = {m: x[m].values.astype(float) for m in METRICS}
            M[a]["_n"] = int(x[METRICS[0]].notna().sum()) if a != "no_change" else int(x["mse_all"].notna().sum())
        for dd in L.RANDOM_DIMS:
            mem = [f"random_d{dd}_s{s}" for s in L.RANDOM_SEEDS]
            if all(a in M for a in mem):
                M[f"random_d{dd}_avg"] = {m: np.mean([M[a][m] for a in mem], axis=0) for m in METRICS}
                M[f"random_d{dd}_avg"]["_n"] = M[mem[0]]["_n"]
        key = [dataset, split, coverage, readout]
        base = M.get("mean_baseline")
        for a, mm in M.items():
            for m in METRICS:
                x = mm[m]; hb = HIGHER_BETTER[m]
                valid = np.isfinite(x)
                def emit(score_type, vals, lab=None, ref_arm=""):
                    ok = np.isfinite(vals).all()
                    lo, hi = ci(vals, Wmain); lo_p, hi_p = ci(vals, Wp)
                    sd_rep = sd_fold = np.nan
                    if score_type == "raw" and a in rep_mean.index.get_level_values(0):
                        sd_rep = float(rep_mean.loc[a][m].std(ddof=1)) if len(rep_mean.loc[a]) > 1 else np.nan
                        sd_fold = float(fold_mean.loc[a][m].std(ddof=1)) if len(fold_mean.loc[a]) > 1 else np.nan
                    summary.append(key + [a, m, score_type, ref_arm, n, int(valid.sum()), float(np.mean(vals)) if ok else np.nan,
                                          lo, hi, "cluster_group" if Wc is not None else "perturbation", lo_p, hi_p, sd_rep, sd_fold,
                                          "higher" if hb else "lower", lab if lab is not None else "",
                                          float(ntrain.get(a, np.nan)), int(n_inst.get(a, 0))])
                    return lo, hi
                emit("raw", x)
                if base is not None and a not in ("mean_baseline",):
                    dv = x - base[m]
                    lo, hi = ci(dv, Wmain)
                    lab = label(lo, hi, hb)
                    emit("delta_vs_mean", dv, lab, "mean_baseline")
                    labels_store[(dataset, split, coverage, readout, a, m)] = lab
                    with np.errstate(invalid="ignore"):
                        win = ((dv > 0) if hb else (dv < 0)).astype(float) + 0.5 * (dv == 0)
                    win[~np.isfinite(dv)] = np.nan
                    emit("winrate_vs_mean", win, None, "mean_baseline")
                    if m == "l2_top1000":
                        emit("ratio_vs_mean", x / base[m], None, "mean_baseline")
                ref = M.get("expr_trainPCA10")
                if ref is not None and coverage == "intersection_all" and a != "expr_trainPCA10":
                    dv = x - ref[m]
                    lo, hi = ci(dv, Wmain)
                    emit("delta_vs_expr", dv, label(lo, hi, hb), "expr_trainPCA10")
        # pairwise differences among ranked arms + goodness vectors for rank analyses
        ranked = [a for a in RANKED if a in M]
        for m in METRICS:
            hb = HIGHER_BETTER[m]; sgn = 1.0 if hb else -1.0
            for sa, sb in itertools.combinations(ranked, 2):
                dv = sgn * (M[sa][m] - M[sb][m])            # goodness difference (positive = sa better)
                lo, hi = ci(dv, Wmain)
                pairwise.append(key + [m, sa, sb, float(np.mean(dv)), lo, hi])
            good = {a: sgn * float(np.mean(M[a][m])) for a in ranked}
            rankvals[(dataset, split, coverage, readout, m, "raw")] = good
            if base is not None:
                wr = {}
                for a in ranked:
                    dv = M[a][m] - base[m]
                    wr[a] = 0.5 if a == "mean_baseline" else float(np.mean(((dv > 0) if hb else (dv < 0)) + 0.5 * (dv == 0)))
                rankvals[(dataset, split, coverage, readout, m, "winrate_vs_mean")] = wr
                if m == "l2_top1000":
                    rankvals[(dataset, split, coverage, readout, m, "ratio_vs_mean")] = {a: -float(np.mean(M[a][m] / base[m])) for a in ranked}
        # native: raw and delta for the arm on its own set
        if coverage.startswith("native:") and base is not None:
            for a in M:
                if a in L.FM_ARMS + L.EXPR_ARMS:
                    for m in METRICS:
                        sgn = 1.0 if HIGHER_BETTER[m] else -1.0
                        rankvals.setdefault((dataset, split, "native", readout, m, "raw"), {})[a] = sgn * float(np.mean(M[a][m]))
                        rankvals.setdefault((dataset, split, "native", readout, m, "delta_vs_mean"), {})[a] = sgn * float(np.mean(M[a][m] - base[m]))
        cov_rows.append(key + [n, ",".join(sorted(a for a in M if a in L.FM_ARMS + L.EXPR_ARMS))])
    del d

cols = ["dataset", "split", "coverage", "readout", "arm", "metric", "score_type", "reference_arm", "n_test_perturbations", "n_finite",
        "estimate", "ci95_lo", "ci95_hi", "ci_unit", "ci95_lo_perturbation_boot", "ci95_hi_perturbation_boot", "sd_over_repeats",
        "sd_over_folds", "better_direction", "label_vs_reference", "median_n_train", "n_test_instances"]
S = pd.DataFrame(summary, columns=cols)
S.to_csv(f"{RES}/summary_long.tsv", sep="\t", index=False, float_format="%.6g", na_rep="NA")
S[S.score_type.isin(["delta_vs_mean", "delta_vs_expr"])].to_csv(f"{RES}/paired_differences.tsv", sep="\t", index=False, float_format="%.6g", na_rep="NA")
PW = pd.DataFrame(pairwise, columns=["dataset", "split", "coverage", "readout", "metric", "arm_a", "arm_b", "goodness_diff_a_minus_b", "ci95_lo", "ci95_hi"])
PW.to_csv(f"{RES}/pairwise_arm_differences.tsv", sep="\t", index=False, float_format="%.6g", na_rep="NA")
pd.DataFrame(lam_rows, columns=["dataset", "split", "coverage", "readout", "arm", "n_fits", "lambda_median", "lambda_min", "lambda_max",
                                "frac_at_grid_max", "frac_at_grid_min"]).to_csv(f"{RES}/lambda_selected.tsv", sep="\t", index=False, float_format="%.6g")
pd.DataFrame(cov_rows, columns=["dataset", "split", "coverage", "readout", "n_test_perturbations", "embedding_arms_present"]).query("readout=='pca10'") \
    .drop(columns="readout").to_csv(f"{RES}/coverage_test_sets.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ rank-change summary
pw_idx = {(r.dataset, r.split, r.coverage, r.readout, r.metric, r.arm_a, r.arm_b): (r.ci95_lo, r.ci95_hi) for r in PW.itertuples()}
def supported_sign(block, m, a, b):
    k = block + (m, a, b)
    if k in pw_idx:
        lo, hi = pw_idx[k]; s = 1
    else:
        k = block + (m, b, a)
        if k not in pw_idx:
            return 0
        lo, hi = pw_idx[k]; lo, hi, s = -hi, -lo, 1
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 0
    return 1 if lo > 0 else (-1 if hi < 0 else 0)

def compare(kind, desc, g1, g2, blk1=None, m1=None, blk2=None, m2=None):
    arms = [a for a in RANKED if a in g1 and a in g2]
    if len(arms) < 3:
        return None
    v1 = np.array([g1[a] for a in arms]); v2 = np.array([g2[a] for a in arms])
    tau, disc, tot = kendall_disc(v1, v2)
    top1, top2 = arms[int(np.argmax(v1))], arms[int(np.argmax(v2))]
    sup = np.nan
    if blk1 is not None:
        sup = 0
        for a, b in itertools.combinations(arms, 2):
            s1, s2 = supported_sign(blk1, m1, a, b), supported_sign(blk2, m2, a, b)
            sup += int(s1 * s2 < 0)
    fm = [a for a in arms if a in L.FM_ARMS]
    tf1 = max(fm, key=lambda a: g1[a]) if fm else ""; tf2 = max(fm, key=lambda a: g2[a]) if fm else ""
    return [kind] + desc + [len(arms), top1, top2, top1 == top2, tf1, tf2, tf1 == tf2, round(tau, 4), disc, tot, sup]

R = []
blocks = sorted({k[:4] for k in rankvals if k[2] in ("intersection_all", "intersection_fm")})
for (dataset, split, coverage, readout) in blocks:
    b = (dataset, split, coverage, readout)
    for m1, m2 in itertools.combinations(METRICS, 2):                        # (i) between metrics
        r = compare("between_metrics", [dataset, split, coverage, readout, f"{m1}|raw", f"{m2}|raw"],
                    rankvals[b + (m1, "raw")], rankvals[b + (m2, "raw")], b, m1, b, m2)
        if r: R.append(r)
    for m in METRICS:                                                        # (ii-b) raw vs ratio / win-rate
        for st in ("winrate_vs_mean", "ratio_vs_mean"):
            if b + (m, st) in rankvals:
                r = compare("raw_vs_relative", [dataset, split, coverage, readout, f"{m}|raw", f"{m}|{st}"], rankvals[b + (m, "raw")], rankvals[b + (m, st)])
                if r: R.append(r)
for k in sorted(k for k in rankvals if k[2] == "native" and k[5] == "raw"):  # (ii-a) native coverage raw vs delta
    dataset, split, _, readout, m, _ = k
    r = compare("raw_vs_relative_native", [dataset, split, "native", readout, f"{m}|raw", f"{m}|delta_vs_mean"], rankvals[k], rankvals[k[:5] + ("delta_vs_mean",)])
    if r: R.append(r)
def split_pairs(dataset):                                                    # (iii) between splits
    if dataset.startswith("replogle") and "->" not in dataset:
        return [((dataset, "random"), (dataset, s)) for s in ("group_strict", "group_primary")] + [((dataset, "group_strict"), (dataset, "group_primary"))]
    if "->" in dataset:
        ev = dataset.split("->")[1]
        return [((ev, "random"), (dataset, "xline_unseen")), ((ev, "group_strict"), (dataset, "xline_unseen")), ((dataset, "xline_seen"), (dataset, "xline_unseen"))]
    if dataset == "norman":
        return [((dataset, "double_random"), (dataset, "double_gene_holdout")), ((dataset, "single_random"), (dataset, "double_random"))]
    return []
for dataset in sorted({k[0] for k in rankvals}):
    for (d1, s1), (d2, s2) in split_pairs(dataset):
        for coverage in ("intersection_all", "intersection_fm"):
            for readout in L.READOUTS:
                for m in METRICS:
                    k1, k2 = (d1, s1, coverage, readout, m, "raw"), (d2, s2, coverage, readout, m, "raw")
                    if k1 in rankvals and k2 in rankvals:
                        r = compare("between_splits", [f"{d1}|{d2}" if d1 != d2 else d1, f"{s1}|{s2}", coverage, readout, f"{m}|raw", f"{m}|raw"],
                                    rankvals[k1], rankvals[k2], k1[:4], m, k2[:4], m)
                        if r: R.append(r)
RC = pd.DataFrame(R, columns=["comparison", "dataset", "split", "coverage", "readout", "condition_1", "condition_2", "n_arms_ranked", "top_arm_1", "top_arm_2",
                              "top_arm_same", "top_fm_arm_1", "top_fm_arm_2", "top_fm_arm_same", "kendall_tau", "n_discordant_pairs", "n_pairs",
                              "n_supported_discordant_pairs"])
RC.to_csv(f"{RES}/rank_change_summary.tsv", sep="\t", index=False, na_rep="NA")
agg = RC.groupby(["comparison", "coverage", "readout"]).agg(n_comparisons=("top_arm_same", "size"), n_top_arm_changed=("top_arm_same", lambda x: int((~x).sum())),
        n_top_fm_arm_changed=("top_fm_arm_same", lambda x: int((~x).sum())), median_kendall_tau=("kendall_tau", "median"),
        total_discordant_pairs=("n_discordant_pairs", "sum"), total_pairs=("n_pairs", "sum"),
        total_supported_discordant=("n_supported_discordant_pairs", lambda x: x.sum(min_count=1))).reset_index()
agg.to_csv(f"{RES}/rank_change_counts.tsv", sep="\t", index=False, na_rep="NA")

# ------------------------------------------------------------------ label-change summary (arm vs mean baseline)
LB = pd.DataFrame([list(k) + [v] for k, v in labels_store.items()], columns=["dataset", "split", "coverage", "readout", "arm", "metric", "label_vs_mean"])
LB = LB[LB.arm != "no_change"]
wide = LB.pivot_table(index=["dataset", "split", "coverage", "readout", "arm"], columns="metric", values="label_vs_mean", aggfunc="first").reset_index()
wide["n_distinct_labels_across_metrics"] = wide[METRICS].nunique(axis=1)
wide.to_csv(f"{RES}/label_vs_mean_by_metric.tsv", sep="\t", index=False, na_rep="NA")
# labels by split (one row per evaluation dataset x coverage x readout x arm x metric)
LB2 = LB.copy()
LB2["eval_dataset"] = LB2.dataset.str.split("->").str[-1]
LB2["split_col"] = np.where(LB2.dataset.str.contains("->"), LB2.split + "(train:" + LB2.dataset.str.split("->").str[0].str.replace("replogle_", "").str.replace("_essential", "") + ")", LB2.split)
bysplit = LB2.pivot_table(index=["eval_dataset", "coverage", "readout", "arm", "metric"], columns="split_col", values="label_vs_mean", aggfunc="first")
bysplit["n_distinct_labels_across_splits"] = bysplit.nunique(axis=1)
bysplit.reset_index().to_csv(f"{RES}/label_vs_mean_by_split.tsv", sep="\t", index=False, na_rep="NA")
lc = []
for (coverage, readout), g in wide[wide.coverage.isin(["intersection_all", "intersection_fm"])].groupby(["coverage", "readout"]):
    for (dataset, split), gg in g.groupby(["dataset", "split"]):
        sel = gg[gg.arm.isin(L.FM_ARMS + L.EXPR_ARMS + RAND_AVG + ["additive", "copy_same_gene", "ref_lpm_fixed"])]
        row = [dataset, split, coverage, readout, len(sel), int((sel.n_distinct_labels_across_metrics > 1).sum())]
        for m in METRICS:
            fm = gg[gg.arm.isin(L.FM_ARMS)][m]
            row += [int((fm == "better").sum()), int((fm == "worse").sum()), int((fm == "not_distinguishable").sum())]
            rd = gg[gg.arm.isin(RAND_AVG)][m]
            row += [int((rd == "better").sum())]
            ex = gg[gg.arm == "expr_trainPCA10"][m]
            row += [ex.iloc[0] if len(ex) else "NA"]
        lc.append(row)
lcc = ["dataset", "split", "coverage", "readout", "n_arms", "n_arms_label_differs_between_metrics"]
for m in METRICS:
    lcc += [f"{m}:n_FM_better_of5", f"{m}:n_FM_worse_of5", f"{m}:n_FM_not_dist_of5", f"{m}:n_random_dims_better_of5", f"{m}:expr_trainPCA10_label"]
pd.DataFrame(lc, columns=lcc).to_csv(f"{RES}/label_change_summary.tsv", sep="\t", index=False, na_rep="NA")

# ------------------------------------------------------------------ headline table (primary configuration)
H = S[(S.readout == "pca10") & (S.score_type.isin(["raw", "delta_vs_mean"])) & (S.arm.isin(RANKED + ["no_change", "additive", "copy_same_gene", "ref_lpm_fixed"]))]
H = H[H.coverage.isin(["intersection_all", "intersection_fm"])]
Hw = H.pivot_table(index=["dataset", "split", "coverage", "arm", "n_test_perturbations"], columns=["metric", "score_type"], values="estimate", aggfunc="first")
Hw.columns = [f"{a}|{b}" for a, b in Hw.columns]
Hw.reset_index().to_csv(f"{RES}/headline_primary.tsv", sep="\t", index=False, float_format="%.5g", na_rep="NA")
print("SUMMARY_DONE", TASKS, len(S), "summary rows")
