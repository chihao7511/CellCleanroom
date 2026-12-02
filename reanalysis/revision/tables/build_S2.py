"""Table S2 - matched cohorts: every label level, both endpoints, both scoring scopes, paired differences.

Values are collected from every result file that holds them; where two files hold the same quantity
the script checks that they agree and records the comparison in build_logs/S2_cross_checks.tsv.
"""
import json

import numpy as np
import pandas as pd

from common import (COHORT, COHORT_ORDER, DEF_ENDPOINT, DEF_EXPR_5K, DEF_EXPR_PUB, DEF_INTERVAL, DEF_SCOPE, DER, ENC, ENC_ORDER,
                    EXPR_5K, EXPR_PUB, L, L0, LEVEL_ORDER, LEVEL_ROLE, LOGS, OUT, REP, REP_ORDER, Sheet, n_labels, order_by, rel, tsv)

SCRIPT = "scripts/build_S2.py"
E1 = L / "E1_scale_readout/results/tables"
E1B = L / "E1b_expression_r5000ps/results/tables"
E2 = L / "E2_expression_factorial/results/tables"
D = L / "D_lung_encoders/results/tables"
BLOOD = L0 / "hiha_common_readback_v1/external_annotation_v2/common_primary/verified_endpoints_and_contrasts.csv"
SKIN = OUT / "inputs_from_server/skin34k_01_summary.json"
FINE = {"blood": "AIFI_L3", "skin": "Cell_type_granular_v2", "lung": "fine_label"}
SCOPE = {"all_query": "all query cells", "closed_set": "labels seen in training", "all": "all query cells", "closed": "labels seen in training"}
EP = {"equal_donor_macro_recall": "mr", "macro_recall": "mr", "accuracy": "acc", "pooled_accuracy": "acc"}
PRIO = {"E1b": 0, "E1": 0, "E2": 1, "stored": 2}
REPS = list(REP)


def _rows(rows, src, cohort, level, left, right, scope, ep, est, lo, hi):
    rows.append(dict(cohort=cohort, level=level, left=left, right=right, scope=scope, ep=ep, est=est, lo=lo, hi=hi, src=src))


def collect():
    lev, con = [], []
    # ---- E1b: fine level, six representations, both scopes; contrasts against the 5,000-gene baseline
    r = tsv(E1B / "readout_long.tsv")
    r = r[r.variant == "lr__gate"]
    for x in r.itertuples():
        _rows(lev, "E1b", x.cohort, FINE[x.cohort], x.representation, "", SCOPE[x.scope], EP[x.endpoint], x.estimate, x.ci_low, x.ci_high)
    c = tsv(E1B / "readout_contrasts_long.tsv")
    c = c[c.variant == "lr__gate"]
    for x in c.itertuples():
        _rows(con, "E1b", x.cohort, FINE[x.cohort], x.left, x.right, SCOPE[x.scope], EP[x.endpoint], x.estimate, x.ci_low, x.ci_high)
    # ---- E1: fine level, encoders minus published expression
    c = tsv(E1 / "readout_contrasts_long.tsv")
    c = c[c.variant == "lr__gate"]
    for x in c.itertuples():
        _rows(con, "E1", x.cohort, FINE[x.cohort], x.representation, "expression", SCOPE[x.scope], EP[x.endpoint], x.estimate, x.ci_low, x.ci_high)
    # ---- E2: all levels, all query cells
    cl = tsv(E2 / "cells_long.tsv")
    pub = cl[cl.is_published_cell]
    k5 = cl[(cl.normalization == "log1p_cp10k") & (cl.gene_selection == "R5000") & (cl.representation == "Ps")]
    for x in pub.itertuples():
        _rows(lev, "E2", x.cohort, x.label_level, "expression", "", "all query cells", EP[x.endpoint], x.estimate, x.ci_low, x.ci_high)
    for x in k5.itertuples():
        _rows(lev, "E2", x.cohort, x.label_level, "expression_r5000ps", "", "all query cells", EP[x.endpoint], x.estimate, x.ci_low, x.ci_high)
        _rows(con, "E2", x.cohort, x.label_level, "expression_r5000ps", "expression", "all query cells", EP[x.endpoint],
              x.difference_from_published, x.difference_ci_low, x.difference_ci_high)
    er = tsv(E2 / "encoder_reference.tsv")
    for x in er.itertuples():
        _rows(con, "E2", x.cohort, x.label_level, x.encoder, "expression", "all query cells", EP[x.endpoint], x.recomputed, x.recomputed_ci_low,
              x.recomputed_ci_high)
    ev = tsv(E2 / "encoder_vs_cells_long.tsv")
    ev = ev[(ev.normalization == "log1p_cp10k") & (ev.gene_selection == "R5000") & (ev.representation == "Ps")]
    for x in ev.itertuples():
        _rows(con, "E2", x.cohort, x.label_level, x.encoder, "expression_r5000ps", "all query cells", EP[x.endpoint],
              x.encoder_minus_expression_cell, x.ci_low, x.ci_high)
    # ---- stored summaries of the three cohorts (published expression and encoders, every level, both scopes)
    b = pd.read_csv(BLOOD)
    b = b[(b.left_split == "donor") & (b.left_prediction == "prediction")]
    for x in b[(b.kind == "endpoint") & (b.comparator == "model")].itertuples():
        sc, ep = x.metric.split("_", 1)
        _rows(lev, "stored", "blood", x.level, x.left_method, "", SCOPE[sc], EP[ep], x.equal_donor_point, x.donor_low, x.donor_high)
    for x in b[b.kind == "encoder_minus_expression"].itertuples():
        assert x.right_method == "expression" and x.right_split == "donor"
        sc, ep = x.metric.split("_", 1)
        _rows(con, "stored", "blood", x.level, x.left_method, "expression", SCOPE[sc], EP[ep], x.equal_donor_point, x.donor_low, x.donor_high)
    sk = json.load(open(SKIN))
    for x in sk:
        if x["split"] != "donor" or x["stratum"] != "all" or x["role"] != "primary":
            continue
        for sc, v in x["values"].items():
            assert v["interval_estimand"] == "equal_donor_macro_recall_only"
            pooled_is_donor_equal = sc == "all" or v["supported_cells"] == v["query_cells"]
            if x["kind"] == "endpoint":
                _rows(lev, "stored", "skin", x["level"], x["method"], "", SCOPE[sc], "mr", v["equal_donor_macro_recall"], v["low"], v["high"])
                if pooled_is_donor_equal:
                    _rows(lev, "stored", "skin", x["level"], x["method"], "", SCOPE[sc], "acc", v["pooled_accuracy"], np.nan, np.nan)
            elif x["kind"] == "method_minus_expression":
                _rows(con, "stored", "skin", x["level"], x["method"], "expression", SCOPE[sc], "mr", v["equal_donor_macro_recall"], v["low"], v["high"])
                if pooled_is_donor_equal:
                    _rows(con, "stored", "skin", x["level"], x["method"], "expression", SCOPE[sc], "acc", v["pooled_accuracy"], np.nan, np.nan)
    d = tsv(D / "annotation_results_long.tsv")
    d = d[(d.split == "donor") & (d.stratum == "all") & (d.role == "primary")]
    for x in d.itertuples():
        if x.endpoint == "pooled_accuracy" and not (x.scope == "all_query" or x.supported_cells == x.query_cells):
            continue   # pooled accuracy equals donor-equal accuracy only when every donor contributes the same number of scored cells
        tgt = lev if x.kind == "endpoint" else con if x.kind == "method_minus_expression" else None
        if tgt is None:
            continue
        _rows(tgt, "stored", "lung", x.label_column, x.representation, "" if x.kind == "endpoint" else "expression", SCOPE[x.scope], EP[x.endpoint],
              x.estimate, x.ci_low, x.ci_high)
    return pd.DataFrame(lev), pd.DataFrame(con)


def choose(df, tag):
    """One value per key: highest-priority source that has an interval; cross-check all sources."""
    key = ["cohort", "level", "left", "right", "scope", "ep"]
    df = df.copy()
    df["has_ci"] = df.lo.notna()
    df["prio"] = df.src.map(PRIO)
    chk = df.groupby(key).agg(n_sources=("src", "nunique"), sources=("src", lambda s: "; ".join(sorted(set(s)))),
                              est_min=("est", "min"), est_max=("est", "max"), lo_min=("lo", "min"), lo_max=("lo", "max"),
                              hi_min=("hi", "min"), hi_max=("hi", "max")).reset_index()
    chk["max_abs_difference_estimate"] = chk.est_max - chk.est_min
    chk["max_abs_difference_interval"] = np.fmax((chk.lo_max - chk.lo_min).fillna(0), (chk.hi_max - chk.hi_min).fillna(0))
    chk.insert(0, "table", tag)
    pick = df.sort_values(["has_ci", "prio"], ascending=[False, True], kind="stable").groupby(key, sort=False).head(1)
    return pick, chk


def _decor(d):
    d = d.copy()
    d["Cohort"] = d.cohort.map(COHORT)
    d["Label level"] = d.level.map(LEVEL_ROLE)
    d["Labels [n]"] = [n_labels(c, l) for c, l in zip(d.cohort, d.level)]
    return d


def wide(pick, extra_key):
    key = ["cohort", "level", "left", "right", "scope"]
    w = pick.pivot(index=key, columns="ep", values=["est", "lo", "hi", "src"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return _decor(w.reset_index())


def build():
    lev, con = collect()
    lev = lev[lev.left.isin(REPS)]
    con = con[con.left.isin(REPS)]
    plev, c1 = choose(lev, "levels")
    pcon, c2 = choose(con, "differences")
    chk = pd.concat([c1, c2])
    chk[chk.n_sources > 1].to_csv(LOGS / "S2_cross_checks.tsv", sep="\t", index=False)
    worst = chk[chk.n_sources > 1][["max_abs_difference_estimate", "max_abs_difference_interval"]].max()
    print("S2 cross-checks: keys with >1 source", int((chk.n_sources > 1).sum()), "max |diff| estimate", worst.iloc[0], "interval", worst.iloc[1])
    assert worst.iloc[0] < 1e-6, "two result files disagree on a point estimate"

    sizes = tsv(DER / "cohort_sizes.tsv").set_index("cohort")
    # ---------------- S2a levels
    w = wide(plev, None)
    w = w[w.est_mr.notna()]
    a = pd.DataFrame({
        "Cohort": w["Cohort"], "Test donors [n]": w.cohort.map(sizes.donors), "Query cells [n]": w.cohort.map(sizes.cells),
        "Label level": w["Label level"], "Labels [n]": w["Labels [n]"],
        "Representation": w.left.map(REP), "Scoring scope": w.scope,
        "Macro recall [%]": 100 * w.est_mr, "Macro recall, 95% interval lower [%]": 100 * w.lo_mr, "Macro recall, 95% interval upper [%]": 100 * w.hi_mr,
        "Accuracy [%]": 100 * w.est_acc, "Accuracy, 95% interval lower [%]": 100 * w.lo_acc, "Accuracy, 95% interval upper [%]": 100 * w.hi_acc,
    })
    a["__l"] = a["Label level"].map(LEVEL_ORDER)
    a = order_by(a, **{"Cohort": COHORT_ORDER, "__l": None, "Scoring scope": ["all query cells", "labels seen in training"],
                       "Representation": REP_ORDER}).drop(columns="__l")
    src_a = [rel(E1B / "readout_long.tsv") + " (fine level, logistic regression at full size)",
             rel(E2 / "cells_long.tsv") + " (5,000-gene baseline and accuracy intervals of the published baseline at the coarser levels)",
             rel(BLOOD) + " (blood, coarser levels)", rel(SKIN) + " (skin, coarse level; copied unchanged from the analysis server, "
             "skin_annotation_production_v2/runs/skin34k_01/sessions/6ed92433bd964091ac34e1330514e693/summary/summary.json)",
             rel(D / "annotation_results_long.tsv") + " (lung, coarse level)", rel(DER / "cohort_sizes.tsv"), rel(DER / "label_level_counts.tsv")]
    notes_a = [
        "Donor holdout: four folds of donors; every cell is scored once by a classifier trained on the other donors. Class-balanced logistic "
        "regression on each representation; identical cells, labels and folds for all representations of a cohort.",
        DEF_ENDPOINT, DEF_SCOPE, DEF_INTERVAL, DEF_EXPR_PUB,
        DEF_EXPR_5K + " This baseline was added after the factorial experiment had been seen (it is the best of the 32 configurations for "
        "blood fine-label macro recall); below the fine level it was scored for all query cells only.",
        "Empty interval cells: the stored summaries of the skin and lung cohorts give no interval for accuracy of the encoders at the coarse level.",
        "At the coarse level of skin and lung every query label occurred in training, so the two scopes coincide.",
    ]
    s2a = Sheet("S2a", "Table S2a. Matched cohorts under donor holdout: macro recall and accuracy of every representation, label level and scoring scope.",
                a, notes=notes_a, sources=src_a, script=SCRIPT).finalize()

    # ---------------- S2b differences
    w = wide(pcon, None)
    w = w[w.est_mr.notna()]

    def direction(lo, hi):
        return np.where(lo.isna(), "", np.where(lo > 0, "above", np.where(hi < 0, "below", "interval includes 0")))

    b = pd.DataFrame({
        "Cohort": w["Cohort"], "Label level": w["Label level"], "Labels [n]": w["Labels [n]"],
        "Representation": w.left.map(REP), "Minus": w.right.map(REP), "Scoring scope": w.scope,
        "Macro recall difference [percentage points]": 100 * w.est_mr,
        "Macro recall difference, 95% interval lower [percentage points]": 100 * w.lo_mr,
        "Macro recall difference, 95% interval upper [percentage points]": 100 * w.hi_mr,
        "Macro recall: representation relative to baseline": direction(w.lo_mr, w.hi_mr),
        "Accuracy difference [percentage points]": 100 * w.est_acc,
        "Accuracy difference, 95% interval lower [percentage points]": 100 * w.lo_acc,
        "Accuracy difference, 95% interval upper [percentage points]": 100 * w.hi_acc,
        "Accuracy: representation relative to baseline": direction(w.lo_acc, w.hi_acc),
    })
    b["__l"] = b["Label level"].map(LEVEL_ORDER)
    b = order_by(b, **{"Cohort": COHORT_ORDER, "__l": None, "Minus": [EXPR_PUB, EXPR_5K], "Scoring scope": ["all query cells", "labels seen in training"],
                       "Representation": REP_ORDER}).drop(columns="__l")
    src_b = [rel(E1 / "readout_contrasts_long.tsv") + " (fine level, minus the published baseline)",
             rel(E1B / "readout_contrasts_long.tsv") + " (fine level, minus the 5,000-gene baseline; 5,000-gene minus published baseline)",
             rel(E2 / "encoder_reference.tsv") + ", " + rel(E2 / "encoder_vs_cells_long.tsv") + ", " + rel(E2 / "cells_long.tsv") +
             " (coarser levels, all query cells)", rel(BLOOD) + ", " + rel(SKIN) + ", " + rel(D / "annotation_results_long.tsv") +
             " (coarser levels, labels seen in training)", rel(DER / "label_level_counts.tsv")]
    notes_b = [
        "Difference = representation minus the expression baseline named in the column 'Minus', paired by test donor (same cells, labels, folds "
        "and classifier). Positive values favour the representation.",
        DEF_ENDPOINT, DEF_SCOPE, DEF_INTERVAL,
        "Relative to baseline: 'above' or 'below' when the 95% interval excludes 0.",
        DEF_EXPR_PUB, DEF_EXPR_5K + " Comparisons with this baseline were added after the factorial experiment had been seen; below the fine "
        "level they exist for all query cells only.",
        "Empty interval cells: the stored summaries of skin and lung give no interval for accuracy differences in the scope 'labels seen in training' "
        "at the coarse level (where the two scopes coincide).",
    ]
    s2b = Sheet("S2b", "Table S2b. Matched cohorts: paired differences of each representation from the two expression baselines.", b,
                notes=notes_b, sources=src_b, script=SCRIPT).finalize()
    return [s2a, s2b]


if __name__ == "__main__":
    for s in build():
        print(s.name, s.df.shape)
        print(s.df.head(14).to_string())
        print(s.df.isna().sum()[lambda x: x > 0])


# ============================================================================= random split next to donor holdout
REP5 = ["expression", "geneformer", "scgpt", "uce4", "uce33"]


def s2c():
    """Random split versus donor holdout in the three matched cohorts (all query cells)."""
    rows = []

    def add(cohort, level, rep, what, ep, est, lo, hi):
        rows.append(dict(cohort=cohort, level=level, rep=rep, what=what, ep=ep, est=est, lo=lo, hi=hi))

    b = pd.read_csv(BLOOD)
    b = b[b.left_prediction == "prediction"]
    for x in b[(b.kind == "endpoint") & (b.comparator == "model") & b.metric.str.startswith("all_")].itertuples():
        add("blood", x.level, x.left_method, x.left_split, EP[x.metric.split("_", 1)[1]], x.equal_donor_point, x.donor_low, x.donor_high)
    for x in b[(b.kind == "donor_minus_random") & b.metric.str.startswith("all_")].itertuples():
        add("blood", x.level, x.left_method, "donor_minus_random", EP[x.metric.split("_", 1)[1]], x.equal_donor_point, x.donor_low, x.donor_high)
    for x in json.load(open(SKIN)):
        if x["stratum"] != "all" or x["role"] != "primary" or x["kind"] == "method_minus_expression":
            continue
        v = x["values"]["all"]
        what = x["split"] if x["kind"] == "endpoint" else "donor_minus_random"
        add("skin", x["level"], x["method"], what, "mr", v["equal_donor_macro_recall"], v["low"], v["high"])
        add("skin", x["level"], x["method"], what, "acc", v["pooled_accuracy"], np.nan, np.nan)
    d = tsv(D / "annotation_results_long.tsv")
    d = d[(d.stratum == "all") & (d.role == "primary") & (d.scope == "all_query") & (d.kind != "method_minus_expression")]
    for x in d.itertuples():
        add("lung", x.label_column, x.representation, x.split if x.kind == "endpoint" else "donor_minus_random", EP[x.endpoint], x.estimate, x.ci_low, x.ci_high)
    t = pd.DataFrame(rows)
    assert t[["cohort", "level", "rep", "what", "ep"]].duplicated().sum() == 0 and set(t.rep) == set(REP5)
    w = t.pivot(index=["cohort", "level", "rep"], columns=["what", "ep"], values=["est", "lo", "hi"])
    w.columns = [f"{a}_{b}_{c}" for a, b, c in w.columns]
    w = _decor(w.reset_index())
    # the difference stored in the files equals donor minus random of the two levels
    assert (w.est_donor_minus_random_mr - (w.est_donor_mr - w.est_random_mr)).abs().max() < 1e-9
    assert (w.est_donor_minus_random_acc - (w.est_donor_acc - w.est_random_acc)).abs().max() < 1e-9
    out = pd.DataFrame({
        "Cohort": w["Cohort"], "Label level": w["Label level"], "Labels [n]": w["Labels [n]"], "Representation": w.rep.map(REP),
        "Macro recall, random split [%]": 100 * w.est_random_mr, "Random split, 95% interval lower [%]": 100 * w.lo_random_mr,
        "Random split, 95% interval upper [%]": 100 * w.hi_random_mr,
        "Macro recall, donor holdout [%]": 100 * w.est_donor_mr, "Donor holdout, 95% interval lower [%]": 100 * w.lo_donor_mr,
        "Donor holdout, 95% interval upper [%]": 100 * w.hi_donor_mr,
        "Macro recall, donor holdout minus random split [percentage points]": 100 * w.est_donor_minus_random_mr,
        "Macro recall difference, 95% interval lower [percentage points]": 100 * w.lo_donor_minus_random_mr,
        "Macro recall difference, 95% interval upper [percentage points]": 100 * w.hi_donor_minus_random_mr,
        "Accuracy, random split [%]": 100 * w.est_random_acc, "Accuracy, donor holdout [%]": 100 * w.est_donor_acc,
        "Accuracy, donor holdout minus random split [percentage points]": 100 * w.est_donor_minus_random_acc,
        "Accuracy difference, 95% interval lower [percentage points]": 100 * w.lo_donor_minus_random_acc,
        "Accuracy difference, 95% interval upper [percentage points]": 100 * w.hi_donor_minus_random_acc,
    })
    out["__l"] = out["Label level"].map(LEVEL_ORDER)
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, "Representation": REP_ORDER}).drop(columns="__l")
    notes = [
        "Random split: cells are assigned to folds at random, so cells of every donor are in training. Donor holdout: all cells of a donor are held "
        "out together. Same cells, labels, classifier and number of folds; all query cells scored. These random-split fits were stored with the "
        "donor-holdout fits of each cohort and had not been shown in any figure.",
        "Difference = donor holdout minus random split, paired by donor. " + DEF_ENDPOINT, DEF_INTERVAL,
        "The stored summaries of skin and lung give intervals for macro recall only; the blood summary also gives them for accuracy.",
        "Only the published expression baseline and the four encoders were fitted under the random split.",
    ]
    src = [rel(BLOOD) + " (blood; both splits and the paired difference)",
           rel(SKIN) + " (skin; copied unchanged from the analysis server: skin_annotation_production_v2/runs/skin34k_01/sessions/"
           "6ed92433bd964091ac34e1330514e693/summary/summary.json)", rel(D / "annotation_results_long.tsv") + " (lung)"]
    return Sheet("S2c", "Table S2c. Matched cohorts: random split versus donor holdout for every representation and label level.", out, notes=notes,
                 sources=src, script=SCRIPT).finalize()


_build_core = build


def build():
    return _build_core() + [s2c()]


if __name__ == "__main__":
    for s in build()[2:]:
        print(s.name, s.df.shape, "dups", int(s.df.duplicated().sum()))
        print(s.df.head(6).T.to_string()[:2600])
        print({k: int(v) for k, v in s.df.isna().sum().items() if v > 0})
