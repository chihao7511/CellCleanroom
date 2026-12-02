"""Table S4 - training size and classifier: every size, every classifier setting, both expression baselines."""
import numpy as np
import pandas as pd

from common import (COHORT, COHORT_ORDER, DEF_ENDPOINT, DEF_EXPR_5K, DEF_EXPR_PUB, DEF_INTERVAL, DEF_SCOPE, ENC, ENC_ORDER, EXPR_5K, EXPR_PUB, L,
                    REP, REP_ORDER, STATUS, TREND, Sheet, order_by, rel, tsv)

SCRIPT = "scripts/build_S4.py"
E1 = L / "E1_scale_readout/results/tables"
E1B = L / "E1b_expression_r5000ps/results/tables"
EPN = {"equal_donor_macro_recall": "Macro recall", "accuracy": "Accuracy"}
SCOPE = {"all_query": "all query cells", "closed_set": "labels seen in training"}
AXIS = {"donors": "Number of training donors", "cells": "Cells per training donor"}
SIZE = {"1of8": "1/8 of the training donors", "1of4": "1/4 of the training donors", "1of2": "1/2 of the training donors",
        "3of4": "3/4 of the training donors", "125": "125 cells per donor", "250": "250 cells per donor", "500": "500 cells per donor",
        "1000": "1,000 cells per donor", "full": "all training donors and cells"}
SIZE_ORDER = list(SIZE.values())
POSTHOC_5K = ("The 5,000-gene, 50-PC baseline was added to this analysis after the results against the published baseline and the factorial "
              "experiment had been seen; it was chosen because it is the highest of the 32 expression configurations for blood fine-label macro recall.")
K = ["cohort", "axis", "size_label", "endpoint", "scope"]


def s4a():
    lv = tsv(E1B / "size_curves_long.tsv")                       # six representations
    lv1 = tsv(E1 / "size_curves_long.tsv")                       # five representations, with training sizes
    assert lv[K + ["representation"]].duplicated().sum() == 0 and len(lv) == 672
    m = lv.merge(lv1[K + ["representation", "estimate", "ci_low", "ci_high"]], on=K + ["representation"], how="left", suffixes=("", "_e1"))
    both = m.estimate_e1.notna()
    assert both.sum() == len(lv1)
    assert (m.loc[both, ["estimate", "ci_low", "ci_high"]].values - m.loc[both, ["estimate_e1", "ci_low_e1", "ci_high_e1"]].values).__abs__().max() < 1e-12
    meta = lv1[["cohort", "axis", "size_label", "mean_train_donors", "mean_train_cells", "test_donors"]].drop_duplicates()
    assert meta[["cohort", "axis", "size_label"]].duplicated().sum() == 0
    newmeta = tsv(E1B / "size_meta_new_arm.tsv")
    # same training sizes for the added baseline (its metadata file keys the full size as axis 'full')
    chk = newmeta[newmeta.axis != "full"].merge(meta, on=["cohort", "axis", "size_label"], suffixes=("_new", ""))
    assert len(chk) == (newmeta.axis != "full").sum() and (chk.mean_train_cells_new == chk.mean_train_cells).all()
    full = newmeta[newmeta.axis == "full"].merge(meta[(meta.size_label == "full") & (meta.axis == "donors")], on=["cohort", "size_label"], suffixes=("_new", ""))
    assert len(full) == 3 and (full.mean_train_cells_new == full.mean_train_cells).all()
    d = lv.merge(meta.drop(columns="test_donors"), on=["cohort", "axis", "size_label"], validate="m:1")
    # differences from the published baseline
    c1 = tsv(E1 / "size_contrasts_long.tsv")[K + ["representation", "estimate", "ci_low", "ci_high", "status"]]
    c1b = tsv(E1B / "size_contrasts_long.tsv")
    cp = c1b[c1b.right == "expression"].rename(columns={"left": "representation"})[K + ["representation", "estimate", "ci_low", "ci_high", "status"]]
    vs_pub = pd.concat([c1, cp], ignore_index=True)
    vs_5k = c1b[c1b.right == "expression_r5000ps"].rename(columns={"left": "representation"})[K + ["representation", "estimate", "ci_low", "ci_high", "status"]]
    d = d.merge(vs_pub.rename(columns=lambda c: c if c in K + ["representation"] else c + "_pub"), on=K + ["representation"], how="left", validate="1:1")
    d = d.merge(vs_5k.rename(columns=lambda c: c if c in K + ["representation"] else c + "_5k"), on=K + ["representation"], how="left", validate="1:1")
    assert d.estimate_pub.notna().sum() == len(vs_pub) and d.estimate_5k.notna().sum() == len(vs_5k)
    out = pd.DataFrame({
        "Cohort": d.cohort.map(COHORT), "Axis varied": d.axis.map(AXIS), "Training size": d.size_label.map(SIZE),
        "Training donors [n, mean over folds]": d.mean_train_donors, "Training cells [n, mean over folds]": d.mean_train_cells,
        "Endpoint": d.endpoint.map(EPN), "Scoring scope": d.scope.map(SCOPE), "Representation": d.representation.map(REP),
        "Value [%]": 100 * d.estimate, "95% interval lower [%]": 100 * d.ci_low, "95% interval upper [%]": 100 * d.ci_high,
        "Random subsets [n]": d.n_orders, "Lowest subset [%]": 100 * d.min_over_orders, "Highest subset [%]": 100 * d.max_over_orders,
        "Minus published baseline [percentage points]": 100 * d.estimate_pub,
        "Minus published baseline, 95% interval lower [percentage points]": 100 * d.ci_low_pub,
        "Minus published baseline, 95% interval upper [percentage points]": 100 * d.ci_high_pub,
        "Relative to published baseline": d.status_pub.map(STATUS).fillna(""),
        "Minus 5,000-gene baseline [percentage points]": 100 * d.estimate_5k,
        "Minus 5,000-gene baseline, 95% interval lower [percentage points]": 100 * d.ci_low_5k,
        "Minus 5,000-gene baseline, 95% interval upper [percentage points]": 100 * d.ci_high_5k,
        "Relative to 5,000-gene baseline": d.status_5k.map(STATUS).fillna(""),
    })
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Axis varied": list(AXIS.values()), "Training size": SIZE_ORDER,
                           "Endpoint": list(EPN.values()), "Scoring scope": list(SCOPE.values()), "Representation": REP_ORDER})
    fmt = {"Training donors [n, mean over folds]": "pp", "Training cells [n, mean over folds]": "pp"}
    notes = [
        "Fine labels, donor holdout with the four stored folds; the test folds are fixed and the logistic regression is refitted on nested random "
        "subsets of the training data: 1/8, 1/4, 1/2, 3/4 of the training donors, or 125, 250, 500 (skin also 1,000) cells per training donor; "
        "10 random nested orders per size. The full size is a single fit and appears under both axes.",
        "Value: mean over the 10 subsets. Lowest and highest subset give the range over the 10 orders. " + DEF_INTERVAL +
        " The interval is conditional on the drawn subsets.",
        "Differences are paired by test donor: representation minus the baseline at the same training size and subsets. 'Relative to baseline': "
        "above or below when the 95% interval excludes 0.",
        DEF_ENDPOINT, DEF_SCOPE, DEF_EXPR_PUB, DEF_EXPR_5K + " Gene selection, scaling and PCA were refitted on every training subset.", POSTHOC_5K,
    ]
    return Sheet("S4a", "Table S4a. Training size: value of every representation at every size on both axes, and differences from the two expression baselines.",
                 out, fmt=fmt, notes=notes, sources=[rel(E1B / "size_curves_long.tsv"), rel(E1 / "size_curves_long.tsv"), rel(E1 / "size_contrasts_long.tsv"),
                                                    rel(E1B / "size_contrasts_long.tsv"), rel(E1B / "size_meta_new_arm.tsv")], script=SCRIPT).finalize()


def _status_by_size(s):
    parts = []
    for p in s.split(" | "):
        k, v = p.split(":")
        parts.append(f"{SIZE[k].replace(' of the training donors', '').replace(' cells per donor', '').replace('all training donors and cells', 'all')}: {STATUS[v]}")
    return " | ".join(parts)


def s4b():
    t1 = tsv(E1 / "size_trend_summary.tsv").rename(columns={"representation": "left"})
    t1["right"] = "expression"
    t2 = tsv(E1B / "size_trend_summary.tsv")
    t = pd.concat([t1, t2], ignore_index=True)
    assert t[["cohort", "axis", "left", "right", "endpoint", "scope"]].duplicated().sum() == 0 and len(t) == 216
    out = pd.DataFrame({
        "Cohort": t.cohort.map(COHORT), "Axis varied": t.axis.map(AXIS), "Representation": t.left.map(REP), "Minus": t.right.map(REP),
        "Endpoint": t.endpoint.map(EPN), "Scoring scope": t.scope.map(SCOPE), "Smallest size": t.smallest_size.map(SIZE),
        "Difference at the smallest size [percentage points]": 100 * t.difference_smallest,
        "Smallest size, 95% interval lower [percentage points]": 100 * t.difference_smallest_low,
        "Smallest size, 95% interval upper [percentage points]": 100 * t.difference_smallest_high,
        "Smallest size: relative to baseline": t.status_smallest.map(STATUS),
        "Difference at full size [percentage points]": 100 * t.difference_full,
        "Full size, 95% interval lower [percentage points]": 100 * t.difference_full_low,
        "Full size, 95% interval upper [percentage points]": 100 * t.difference_full_high,
        "Full size: relative to baseline": t.status_full.map(STATUS),
        "Change, full minus smallest [percentage points]": 100 * t.change_full_minus_smallest,
        "Change, 95% interval lower [percentage points]": 100 * t.change_low, "Change, 95% interval upper [percentage points]": 100 * t.change_high,
        "Trend class": t.change_class.map(TREND),
        "Slope per doubling of training data [percentage points]": 100 * t.slope_per_doubling,
        "Slope, 95% interval lower [percentage points]": 100 * t.slope_low, "Slope, 95% interval upper [percentage points]": 100 * t.slope_high,
        "Trend class by slope": t.slope_class.map(TREND),
        "Last step: from": t.last_step_from.map(SIZE),
        "Last step to full size, change [percentage points]": 100 * t.last_step_change,
        "Last step, 95% interval lower [percentage points]": 100 * t.last_step_change_low,
        "Last step, 95% interval upper [percentage points]": 100 * t.last_step_change_high,
        "Relative to baseline at each size": t.status_by_size.map(_status_by_size),
        "Same relation at every size": t.same_status_at_every_size.map({True: "yes", False: "no"}),
        "Same sign at every size": t.sign_same_at_every_size.map({True: "yes", False: "no"}),
    })
    assert out.notna().all().all()
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Axis varied": list(AXIS.values()), "Minus": [EXPR_PUB, EXPR_5K], "Endpoint": list(EPN.values()),
                           "Scoring scope": list(SCOPE.values()), "Representation": REP_ORDER})
    notes = [
        "Difference = representation minus the baseline named in 'Minus' (paired by test donor). Change = difference at full size minus difference "
        "at the smallest size.",
        "Trend class (rule fixed before the fits): 'toward expression' when the 95% interval of the change lies below 0 (the difference moves in "
        "favour of the expression baseline as training data are added), 'toward encoder' when it lies above 0, otherwise 'no detectable change'. "
        "For the row comparing the two baselines the classes read 'toward the 5,000-gene baseline' or 'toward the published baseline'.",
        "Slope: least-squares slope of the difference on log2 of the training size across all sizes of the axis.",
        DEF_ENDPOINT, DEF_SCOPE, DEF_INTERVAL + " Conditional on the drawn subsets; the full-size value is a single fit.", POSTHOC_5K,
    ]
    return Sheet("S4b", "Table S4b. Training size: change of each difference from the smallest to the full training size, with trend class.", out,
                 notes=notes, sources=[rel(E1 / "size_trend_summary.tsv"), rel(E1B / "size_trend_summary.tsv")], script=SCRIPT).finalize()


def _variant(v):
    """classifier, setting, k, vote, input family"""
    fam, *rest = v.split("__")
    if fam == "lr":
        return ("Logistic regression", "as in Table S2" if rest[0] == "gate" else "one numerical thread (numerical check)", np.nan, "", "trained")
    if fam == "mlp":
        return ("Multilayer perceptron", "mean of the per-donor scores over seeds 0-2" if rest[0] == "mean" else f"seed {rest[0]}", np.nan, "", "trained")
    k, vote = int(rest[0]), {"uniform": "majority", "balanced": "class-balanced"}[rest[1]]
    return ("Nearest neighbours", f"k = {k}, {vote} vote", k, vote, fam)


def _input(rep, fam):
    enc = rep in ENC
    if fam == "trained":
        return "standardized embedding" if enc else "1,000 standardized genes" if rep == "expression" else "50 standardized PCs of 5,000 genes"
    if fam in ("knn-std", "knn-pcstd"):
        return "standardized embedding" if enc else "1,000 standardized genes" if rep == "expression" else "50 standardized PCs of 5,000 genes"
    if fam in ("knn-conv", "knn-pcraw"):
        return ("embedding as stored (not standardized)" if enc else "50 PCs of the 1,000 standardized genes (not rescaled)" if rep == "expression"
                else "50 PCs of 5,000 genes (not rescaled)")
    raise ValueError(fam)


ROLE = {"primary": "primary", "sensitivity": "sensitivity", "numerical_check": "numerical check"}
CLF_ORDER = ["Logistic regression", "Multilayer perceptron", "Nearest neighbours"]
INPUT_NOTE = ("Inputs. Trained classifiers (logistic regression, multilayer perceptron) receive standardized features. Nearest-neighbour vote, "
              "two input pairings: 'standardized' (1,000 standardized genes; 50 standardized PCs of 5,000 genes; standardized embedding) and "
              "'conventional' (50 PCs of the 1,000 standardized genes, not rescaled; 50 PCs of 5,000 genes, not rescaled; embedding as stored). "
              "The published expression baseline therefore enters the vote with two inputs and the 5,000-gene baseline with two, and the column "
              "'Input' names the one used in each row.")
CLF_NOTE = ("Logistic regression: class-balanced, L2 penalty, C = 1. Multilayer perceptron: one hidden layer of 512 units, class-weighted "
            "cross-entropy, 30 epochs, seeds 0-2. Nearest neighbours: exact Euclidean neighbours among the training cells, k = 5, 15 or 50, "
            "majority vote or a class-balanced vote in which each neighbour counts 1 / (training size of its class). No setting was tuned.")


def s4c():
    r1 = tsv(E1 / "readout_long.tsv")
    r2 = tsv(E1B / "readout_long.tsv")
    kk = ["cohort", "representation", "endpoint", "scope"]
    # the E1b table repeats the E1 units for the five earlier representations: check, then keep only the added baseline from it
    rep = r2[r2.representation != "expression_r5000ps"].merge(r1[kk + ["variant", "estimate", "ci_low", "ci_high"]].rename(columns={"variant": "unit_variant"}),
                                                              on=kk + ["unit_variant"], suffixes=("", "_e1"), validate="1:1")
    assert (rep[["estimate", "ci_low", "ci_high"]].values - rep[["estimate_e1", "ci_low_e1", "ci_high_e1"]].values).__abs__().max() < 1e-12
    new = r2[r2.representation == "expression_r5000ps"][kk + ["variant", "role", "estimate", "ci_low", "ci_high"]]
    d = pd.concat([r1[kk + ["variant", "role", "estimate", "ci_low", "ci_high"]], new], ignore_index=True)
    assert d[kk + ["variant"]].duplicated().sum() == 0 and len(d) == 1080 + 204
    v = d.variant.map(_variant)
    out = pd.DataFrame({
        "Cohort": d.cohort.map(COHORT), "Classifier": [x[0] for x in v], "Setting": [x[1] for x in v], "Neighbours k [n]": [x[2] for x in v],
        "Role of the setting": d.role.map(ROLE), "Representation": d.representation.map(REP),
        "Input": [_input(r, x[4]) for r, x in zip(d.representation, v)],
        "Endpoint": d.endpoint.map(EPN), "Scoring scope": d.scope.map(SCOPE),
        "Value [%]": 100 * d.estimate, "95% interval lower [%]": 100 * d.ci_low, "95% interval upper [%]": 100 * d.ci_high,
    })
    out["__k"] = out["Neighbours k [n]"].fillna(0)
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Classifier": CLF_ORDER, "__k": None, "Setting": None, "Input": None,
                           "Endpoint": list(EPN.values()), "Scoring scope": list(SCOPE.values()), "Representation": REP_ORDER}).drop(columns="__k")
    notes = ["Fine labels, donor holdout, full training size; identical cells and folds for every representation and classifier.", CLF_NOTE, INPUT_NOTE,
             DEF_ENDPOINT, DEF_SCOPE, DEF_INTERVAL, DEF_EXPR_PUB, DEF_EXPR_5K, POSTHOC_5K]
    return Sheet("S4c", "Table S4c. Classifier: value of every representation under every classifier setting.", out, notes=notes,
                 sources=[rel(E1 / "readout_long.tsv"), rel(E1B / "readout_long.tsv")], script=SCRIPT).finalize()


def s4d():
    c1 = tsv(E1 / "readout_contrasts_long.tsv").rename(columns={"representation": "left"})
    c1["right"] = "expression"
    c2 = tsv(E1B / "readout_contrasts_long.tsv")
    cols = ["cohort", "variant", "role", "left", "right", "endpoint", "scope", "estimate", "ci_low", "ci_high", "status"]
    d = pd.concat([c1[cols], c2[cols]], ignore_index=True)
    assert d[["cohort", "variant", "left", "right", "endpoint", "scope"]].duplicated().sum() == 0 and len(d) == 864 + 1020
    v = d.variant.map(_variant)
    # in the E1b table 'knn-pcstd' pairs the standardized inputs and 'knn-pcraw' the conventional inputs of both sides
    out = pd.DataFrame({
        "Cohort": d.cohort.map(COHORT), "Classifier": [x[0] for x in v], "Setting": [x[1] for x in v], "Neighbours k [n]": [x[2] for x in v],
        "Role of the setting": d.role.map(ROLE),
        "Representation": d.left.map(REP), "Input of the representation": [_input(r, x[4]) for r, x in zip(d.left, v)],
        "Minus": d.right.map(REP), "Input of the baseline": [_input(r, x[4]) for r, x in zip(d.right, v)],
        "Endpoint": d.endpoint.map(EPN), "Scoring scope": d.scope.map(SCOPE),
        "Difference [percentage points]": 100 * d.estimate, "95% interval lower [percentage points]": 100 * d.ci_low,
        "95% interval upper [percentage points]": 100 * d.ci_high, "Relative to baseline": d.status.map(STATUS),
    })
    assert out.drop(columns="Neighbours k [n]").notna().all().all()
    out["__k"] = out["Neighbours k [n]"].fillna(0)
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Minus": [EXPR_PUB, EXPR_5K], "Input of the baseline": None, "Classifier": CLF_ORDER, "__k": None,
                           "Setting": None, "Endpoint": list(EPN.values()), "Scoring scope": list(SCOPE.values()),
                           "Representation": REP_ORDER}).drop(columns="__k")
    notes = ["Difference = representation minus the expression baseline named in 'Minus', both read by the same classifier setting and paired by "
             "test donor. 'Relative to baseline': above or below when the 95% interval excludes 0.",
             "Fine labels, donor holdout, full training size.", CLF_NOTE, INPUT_NOTE, DEF_ENDPOINT, DEF_SCOPE, DEF_INTERVAL, DEF_EXPR_PUB, DEF_EXPR_5K,
             POSTHOC_5K]
    return Sheet("S4d", "Table S4d. Classifier: paired differences of each representation from the two expression baselines under every classifier setting.",
                 out, notes=notes, sources=[rel(E1 / "readout_contrasts_long.tsv"), rel(E1B / "readout_contrasts_long.tsv")], script=SCRIPT).finalize()


def build():
    return [s4a(), s4b(), s4c(), s4d()]


if __name__ == "__main__":
    for s in build():
        print(s.name, s.df.shape, "dups", int(s.df.duplicated().sum()))
        print(s.df.head(3).T.to_string()[:2600])
        print(s.df.isna().sum()[lambda x: x > 0].to_dict())
