"""Table S6 - reference experiments: blood (two and three references, Azimuth agreement) and lung (five references)."""
import json
import re

import numpy as np
import pandas as pd

from common import DEF_EXPR_5K, DEF_EXPR_PUB, ENC, ENC_ORDER, EXPR_5K, EXPR_PUB, L, L0, REP_ORDER, Sheet, order_by, rel, tsv

SCRIPT = "scripts/build_S6.py"
RX = L0 / "reference_extension_v1"
RC = L0 / "reference_composition_figure_v1"
IND = L0 / "indonesia_reference_transfer_adapter_v5/fit01/summary.json"
AZI = L0 / "indonesia_reference_mapping_map_actual_review_v3/SCORE_REPLAY.json"
B2 = L / "B2_lung_reference_transfer/results"
REF = {"aida_v2": "AIDA v2", "onek1k": "OneK1K", "Indonesia": "Indonesian blood collection"}
SCOPE = {"exact": "11 cell-type labels with identical ontology terms", "coarse": "6 broader lineages"}
COMP = {"native": "original", "matched": "matched", "matched_minus_native": "matched minus original", "native_vs_matched": "original versus matched"}
_q = json.load(open(RX / "results/exact_native_12000/summary.json"))
BLOOD_NOTE = ("Blood: one expression classifier (normalization, 2,000 variable genes, 50 principal components, logistic regression) is trained on "
              f"each reference and applied to the same query of {_q['query_pool']:,} Human Immune Health Atlas cells from {_q['arms']['aida_v2']['donors']} "
              "donors; only query cells whose label belongs to the shared label set are scored.")
ACC_NOTE = ("Accuracy: share of scored query cells predicted correctly, query donors weighted equally. Pooled accuracy: all scored cells weighted "
            "equally. Macro recall and macro F1: labels weighted equally, cells pooled over donors.")
_pl = tsv(B2 / "population_ledger.tsv").set_index("study")
_pcn = tsv(B2 / "robustness_A1/A1_panel_label_counts.tsv")
_pcn = _pcn[_pcn.analysis == "primary_replication"]
assert _pcn.cells.nunique() == 1 and _pcn.donors.nunique() == 1
_QD = int(_pl[_pl.role == "query"].eligible_donors.iloc[0])
_SMALL = sorted(set(_pl[_pl.role == "sensitivity_b_small_reference"].eligible_donors))
LUNG_NOTE = (f"Lung: query = study Banovich_Kropski_2020 of the Human Lung Cell Atlas ({_QD} donors); reference studies are other studies of the same "
             "atlas with the same harmonized labels; study names follow the atlas. Same classifier recipe as in blood. Each reference panel holds "
             f"{int(_pcn.cells.iloc[0]):,} cells from {int(_pcn.donors.iloc[0])} donors ({_SMALL[0]} donors for the two small references).")
LUNG_INT = f"Intervals: 2.5th to 97.5th percentile of 10,000 resamples of the {_QD} query donors with the fitted classifiers held fixed."
CL = {"CL:0000084": "T cell", "CL:0000236": "B cell", "CL:0000451": "dendritic cell", "CL:0000576": "monocyte", "CL:0000623": "natural killer cell"}


def s6a():
    rows, srcs = [], []
    for scope in ("exact", "coarse"):
        for size in (3000, 6000, 12000):
            for comp in ("native", "matched"):
                f = RX / "results" / f"{scope}_{comp}_{size}" / "summary.json"
                s = json.load(open(f))
                srcs.append(f)
                for ref, a in s["arms"].items():
                    panel = pd.read_csv(RX / "panels" / f"{scope}_{comp}_{ref}_{size}.csv.gz", usecols=["donor_id"])
                    assert len(panel) == size
                    rows.append(dict(scope=scope, size=size, comp=comp, ref=ref, labels=len(a["labels"]), ref_donors=panel.donor_id.nunique(),
                                     cells=a["cells"], donors=a["donors"], pool=s["query_pool"], acc=a["donor_equal_accuracy"],
                                     pooled=a["pooled_cell_accuracy"], mr=a["macro_recall"], f1=a["macro_f1"],
                                     maj=a["majority_baseline"]["donor_equal_accuracy"]))
    d = pd.DataFrame(rows)
    # cross-check against the table drawn in Figure 8A
    op = pd.read_csv(RC / "original_points.csv")
    chk = d.merge(op, left_on=["scope", "size", "comp", "ref"], right_on=["scope", "size", "composition", "reference"], validate="1:1")
    assert len(chk) == 24 and (chk.acc - chk.donor_equal_accuracy_fraction).abs().max() < 1e-12 and (chk.cells == chk.eligible_cells).all()
    out = pd.DataFrame({
        "Label set": d.scope.map(SCOPE), "Labels [n]": d["labels"], "Reference": d.ref.map(REF), "Reference cells [n]": d["size"],
        "Reference donors [n]": d.ref_donors, "Label composition of the reference": d.comp.map(COMP),
        "Query cells drawn [n]": d.pool, "Query cells scored [n]": d.cells, "Query donors [n]": d.donors,
        "Accuracy [%]": 100 * d.acc, "Pooled accuracy [%]": 100 * d.pooled, "Macro recall [%]": 100 * d.mr, "Macro F1 [%]": 100 * d.f1,
        "Accuracy of the majority-label baseline [%]": 100 * d.maj,
    })
    out = order_by(out, **{"Label set": list(SCOPE.values()), "Reference cells [n]": None,
                           "Label composition of the reference": ["original", "matched"], "Reference": list(REF.values())})
    notes = [BLOOD_NOTE, "Original composition: reference cells drawn as they occur. Matched composition: both references sampled to identical "
             "label counts. Three reference sizes.", ACC_NOTE,
             "Majority-label baseline: every query cell is assigned the most frequent label of the reference panel."]
    return Sheet("S6a", "Table S6a. Blood, two references: accuracy and macro recall for three reference sizes, original and matched label composition, and both label sets.",
                 out, notes=notes, sources=[rel(RX / "results") + "/<label set>_<composition>_<size>/summary.json (12 files)",
                                            rel(RX / "panels") + "/<label set>_<composition>_<reference>_<size>.csv.gz (reference donors)",
                                            rel(RC / "original_points.csv") + " (cross-check)"], script=SCRIPT).finalize()


def s6b():
    p = pd.read_csv(RC / "paired_effects.csv")
    # cross-check the original-composition and matched-composition differences against the per-run summaries
    for r in p.itertuples():
        for comp, col in (("native", "native"), ("matched", "matched")):
            s = json.load(open(RX / "results" / f"{r.scope}_{comp}_{r.size}" / "summary.json"))["contrast"]
            assert abs(100 * s["difference"] - getattr(r, f"{col}_pp")) < 1e-9
            assert abs(100 * s["ci95"][0] - getattr(r, f"{col}_low_pp")) < 1e-9 and abs(100 * s["ci95"][1] - getattr(r, f"{col}_high_pp")) < 1e-9
    out = pd.DataFrame({
        "Label set": p.scope.map(SCOPE), "Reference cells per reference [n]": p["size"], "Query cells scored [n]": p.cells,
        "Query donors [n]": p.donors, "Query processing batches [n]": p.batches,
        "AIDA v2 minus OneK1K, original composition [percentage points]": p.native_pp,
        "Original composition, 95% interval lower [percentage points]": p.native_low_pp,
        "Original composition, 95% interval upper [percentage points]": p.native_high_pp,
        "AIDA v2 minus OneK1K, matched composition [percentage points]": p.matched_pp,
        "Matched composition, 95% interval lower [percentage points]": p.matched_low_pp,
        "Matched composition, 95% interval upper [percentage points]": p.matched_high_pp,
        "Change, matched minus original [percentage points]": p.interaction_pp,
        "Change, 95% interval lower [percentage points]": p.interaction_low_pp,
        "Change, 95% interval upper [percentage points]": p.interaction_high_pp,
    })
    out = order_by(out, **{"Label set": list(SCOPE.values()), "Reference cells per reference [n]": None})
    notes = [BLOOD_NOTE, "Difference in accuracy (query donors weighted equally): classifier trained on AIDA v2 minus classifier trained on OneK1K, "
             "on identical query cells. Change = difference under matched composition minus difference under original composition.",
             f"Intervals: 2.5th to 97.5th percentile of bootstrap resamples of the {int(p.batches.iloc[0])} query processing batches with the fitted classifiers held fixed; "
             "the change uses the four classifiers jointly in each resample."]
    return Sheet("S6b", "Table S6b. Blood, two references: difference between the references under original and matched label composition.", out,
                 notes=notes, sources=[rel(RC / "paired_effects.csv") + " (identical to reference_composition_paired_v1/run01/summary.csv)",
                                       rel(RX / "results") + "/<label set>_<composition>_<size>/summary.json (cross-check)"], script=SCRIPT).finalize()


def s6c():
    s = json.load(open(IND))
    rows = []
    for ref, a in s["arms"].items():
        r = dict(ref=ref, labels=len(a["labels"]), cells=a["cells"], donors=a["donors"], pool=s["query_pool"], genes=s["shared_genes"],
                 acc=a["donor_equal_accuracy"], pooled=a["pooled_cell_accuracy"], mr=a["macro_recall"], f1=a["macro_f1"],
                 maj=a["majority_baseline"]["donor_equal_accuracy"], d=np.nan, lo=np.nan, hi=np.nan)
        c = s["contrasts"].get(f"Indonesia_minus_{ref}")
        if c:
            r.update(d=c["difference"], lo=c["ci95"][0], hi=c["ci95"][1])
        rows.append(r)
    d = pd.DataFrame(rows)
    out = pd.DataFrame({
        "Reference": d.ref.map(REF), "Lineages [n]": d["labels"], "Query cells drawn [n]": d.pool, "Query cells scored [n]": d.cells,
        "Query donors [n]": d.donors, "Genes shared by query and references [n]": d.genes,
        "Accuracy [%]": 100 * d.acc, "Pooled accuracy [%]": 100 * d.pooled, "Macro recall [%]": 100 * d.mr, "Macro F1 [%]": 100 * d.f1,
        "Accuracy of the majority-label baseline [%]": 100 * d.maj,
        "Indonesian reference minus this reference, accuracy [percentage points]": 100 * d.d,
        "Difference, 95% interval lower [percentage points]": 100 * d.lo, "Difference, 95% interval upper [percentage points]": 100 * d.hi,
    })
    out = order_by(out, **{"Reference": ["Indonesian blood collection", "AIDA v2", "OneK1K"]})
    notes = [BLOOD_NOTE + " Here the label set is five lineages (T cell, B cell, dendritic cell, monocyte, natural killer cell) and each reference "
             "is used in its original label composition.", ACC_NOTE,
             f"Difference intervals: bootstrap resamples of the {s['contrasts']['Indonesia_minus_aida_v2']['batch_clusters']} query processing batches "
             "with the fitted classifiers held fixed."]
    return Sheet("S6c", "Table S6c. Blood, three references on the shared five-lineage query.", out, notes=notes, sources=[rel(IND)],
                 script=SCRIPT).finalize()


def s6d():
    s = json.load(open(AZI))
    rows = []
    for nat, row in s["contingency"].items():
        tot = sum(row.values())
        agree = row.get(nat, 0)
        null = row.get("NULL", 0)
        rows.append(dict(label=f"{CL[nat]} ({nat})", cells=tot, agree=agree, disagree=tot - agree - null, null=null))
    d = pd.DataFrame(rows)
    o = s["overall"]
    assert d.cells.sum() == o["full_N"] == s["rows"] and d.agree.sum() == o["agree_N"] and d.disagree.sum() == o["disagree_N"] and d.null.sum() == o["null_N"]
    d = pd.concat([d, pd.DataFrame([dict(label="All five lineages", cells=o["full_N"], agree=o["agree_N"], disagree=o["disagree_N"], null=o["null_N"])])],
                  ignore_index=True)
    out = pd.DataFrame({
        "Original label of the reference cells": d.label, "Reference cells [n]": d.cells, "Transferred label agrees [n]": d.agree,
        "Transferred label disagrees [n]": d.disagree, "Transferred label outside the five lineages [n]": d.null,
        "Agreement, all cells [%]": 100 * d.agree / d.cells, "Agreement, cells with a lineage assignment [%]": 100 * d.agree / (d.cells - d.null),
    })
    assert abs(out.iloc[-1, 5] - 100 * o["full_denominator_agreement_fraction"]) < 1e-9 and abs(out.iloc[-1, 6] - 100 * o["mapped_agreement_fraction"]) < 1e-9
    notes = [f"Check of the labels of the Indonesian reference: its {s['rows']:,} reference cells ({s['donors']} donors) were annotated with the Azimuth blood reference "
             "and the transferred labels were mapped to the five lineages. Agreement between two annotations, not accuracy against a ground truth.",
             "Outside the five lineages: the transferred label has no counterpart among the five lineages."]
    return Sheet("S6d", "Table S6d. Agreement between the original labels of the Indonesian reference and labels transferred from the Azimuth blood reference.",
                 out, notes=notes, sources=[rel(AZI)], script=SCRIPT).finalize()


LSET = {"L8": 8, "L11": 11}
ORIGIN = {"manual": "curated", "transferred": "transferred from the atlas core"}
LREF = ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021", "Krasnow_2020", "Meyer_2019"]


def s6e():
    m = tsv(B2 / "scores/metrics_long.tsv")
    x = m[m.label.isna()]
    key = ["label_set", "composition", "reference", "label_origin", "small_3_donor", "cells", "donors"]
    w = x.pivot(index=key, columns="metric", values="value").reset_index()
    tr = m[m.metric == "training_cells_of_label"].groupby(["label_set", "composition", "reference"]).value.sum().rename("train").reset_index()
    feas = m[["label_set", "composition", "reference", "strict_blood_transport_feasible"]].drop_duplicates()
    # the majority-label baseline rows carry the majority label of the panel in the column 'label'
    mj = m[m.metric == "training_majority_baseline__donor_equal_accuracy"][["label_set", "composition", "reference", "label", "value"]].rename(
        columns={"label": "majority_label", "value": "training_majority_baseline__donor_equal_accuracy"})
    w = w.merge(tr, on=["label_set", "composition", "reference"], validate="1:1").merge(feas, on=["label_set", "composition", "reference"], validate="1:1")
    w = w.merge(mj, on=["label_set", "composition", "reference"], validate="1:1")
    assert len(w) == 28
    out = pd.DataFrame({
        "Labels [n]": w.label_set.map(LSET), "Reference study": w.reference, "Labels of the reference": w.label_origin.map(ORIGIN),
        "Reference set": np.where(w.small_3_donor, "additional small reference (three donors)", "one of the five references"),
        "Label composition of the reference": w.composition.map(COMP), "Reference cells [n]": w.train,
        "Per-donor totals of the original panel kept in the matched panel": w.strict_blood_transport_feasible.map({True: "yes", False: "no"}).fillna("not applicable"),
        "Query cells scored [n]": w.cells, "Query donors [n]": w.donors,
        "Accuracy [%]": 100 * w.donor_equal_accuracy, "Accuracy, 95% interval lower [%]": 100 * w.donor_equal_accuracy_ci95_low,
        "Accuracy, 95% interval upper [%]": 100 * w.donor_equal_accuracy_ci95_high,
        "Macro recall [%]": 100 * w.macro_recall, "Macro recall, 95% interval lower [%]": 100 * w.macro_recall_ci95_low,
        "Macro recall, 95% interval upper [%]": 100 * w.macro_recall_ci95_high,
        "Pooled accuracy [%]": 100 * w.pooled_accuracy, "Macro precision [%]": 100 * w.macro_precision, "Macro F1 [%]": 100 * w.macro_f1,
        "Accuracy of the majority-label baseline [%]": 100 * w.training_majority_baseline__donor_equal_accuracy,
    })
    out = order_by(out, **{"Labels [n]": None, "Label composition of the reference": ["original", "matched"], "Reference study": LREF})
    notes = [LUNG_NOTE, "Eight labels are shared by the query and all five references; the 11-label set adds three labels with weaker support. "
             "Original composition: reference cells as drawn. Matched composition: every reference sampled to identical label counts.",
             ACC_NOTE, LUNG_INT,
             "Labels of the reference: curated by the atlas, or transferred by the atlas from its curated core to the study."]
    return Sheet("S6e", "Table S6e. Lung: accuracy and macro recall of each reference study on the fixed query, with 8 and 11 labels, original and matched composition.",
                 out, notes=notes, sources=[rel(B2 / "scores/metrics_long.tsv")], script=SCRIPT).finalize()


COLL = {"primary_R-mixed-5": "five references", "sensitivity_a_manual-3": "three references with curated labels",
        "sensitivity_b_manual-5": "five references with curated labels (two of them small)"}


def _coll(s):
    if not isinstance(s, str):
        return "none (pair across collections)"
    return "; ".join(COLL[t] for t in s.split("; "))


def s6f():
    p = tsv(B2 / "scores/pairwise_contrasts.tsv")
    assert p[["label_set", "composition", "reference_A", "reference_B"]].duplicated().sum() == 0
    yn = {True: "yes", False: "no"}
    out = pd.DataFrame({
        "Labels [n]": p.label_set.map(LSET), "Label composition": p.composition.map(COMP), "First reference": p.reference_A, "Second reference": p.reference_B,
        "Pair belongs to": p.collections.map(_coll),
        "Accuracy, first minus second [percentage points]": 100 * p.diff_donor_equal_accuracy_A_minus_B,
        "Accuracy difference, 95% interval lower [percentage points]": 100 * p.diff_donor_equal_accuracy_ci95_low,
        "Accuracy difference, 95% interval upper [percentage points]": 100 * p.diff_donor_equal_accuracy_ci95_high,
        "Accuracy: interval excludes 0": p.diff_donor_equal_accuracy_ci_excludes_0.map(yn),
        "Macro recall, first minus second [percentage points]": 100 * p.diff_macro_recall_A_minus_B,
        "Macro recall difference, 95% interval lower [percentage points]": 100 * p.diff_macro_recall_ci95_low,
        "Macro recall difference, 95% interval upper [percentage points]": 100 * p.diff_macro_recall_ci95_high,
        "Macro recall: interval excludes 0": p.diff_macro_recall_ci_excludes_0.map(yn),
    })
    out["__i"] = np.arange(len(out))
    out = order_by(out, **{"Labels [n]": None, "Label composition": ["original", "matched", "matched minus original"], "__i": None}).drop(columns="__i")
    notes = [LUNG_NOTE, "Difference between two references on identical query cells. Rows 'matched minus original' give the change of that difference "
             "when both references are sampled to identical label counts.", ACC_NOTE, LUNG_INT,
             "The ten pairs among the five references are those marked 'five references' in the column 'Pair belongs to'."]
    return Sheet("S6f", "Table S6f. Lung: pairwise differences between reference studies with 95% intervals.", out, notes=notes,
                 sources=[rel(B2 / "scores/pairwise_contrasts.tsv")], script=SCRIPT).finalize()


SUMM = {"spread_max_minus_min": "spread, highest minus lowest reference", "pairs_changing_order": "pairs of references whose order changes with composition",
        "pairs_ordered_differently_by_accuracy_and_macro_recall": "pairs ordered differently by accuracy and by macro recall",
        "mean_transferred_minus_mean_manual": "mean of references with transferred labels minus mean of references with curated labels"}
STAT = {"donor_equal_accuracy": "accuracy", "macro_recall": "macro recall", "donor_equal_accuracy_vs_macro_recall": "accuracy versus macro recall"}


def s6g():
    c = tsv(B2 / "scores/collection_summaries.tsv")
    assert c[["label_set", "collection", "reference_subset", "composition", "summary", "statistic"]].duplicated().sum() == 0
    is_count = c.summary.str.startswith("pairs_")
    out = pd.DataFrame({
        "Labels [n]": c.label_set.map(LSET), "References compared": c.collection.map(COLL),
        "Restricted to references whose matched panel keeps the per-donor totals": c.reference_subset.map({"all_references": "no",
                                                                                                         "strict_blood_transport_feasible_only": "yes"}),
        "References [n]": c.n_references, "Label composition": c.composition.map(COMP), "Summary": c.summary.map(SUMM), "Score": c.statistic.map(STAT),
        "Value [percentage points]": np.where(is_count, np.nan, 100 * c.value),
        "95% interval lower [percentage points]": 100 * c.ci95_low, "95% interval upper [percentage points]": 100 * c.ci95_high,
        "Pairs [n]": np.where(is_count, c.value, np.nan),
        "Detail (scores as fractions)": c.detail.fillna("").str.replace(r"\bmanual:", "curated:", regex=True),
    })
    out["__i"] = np.arange(len(out))
    out = order_by(out, **{"Labels [n]": None, "References compared": list(COLL.values()),
                           "Restricted to references whose matched panel keeps the per-donor totals": ["no", "yes"], "__i": None}).drop(columns="__i")
    notes = [LUNG_NOTE, "Spread: highest minus lowest reference; its interval recomputes the spread in every resample of query donors. " + LUNG_INT,
             "Pairs changing order: number of reference pairs whose order under original composition differs from their order under matched composition "
             "(10 pairs among five references, 3 among three).",
             "Detail column: summary from the result file, with scores as fractions; 'curated' and 'transferred' name the label origin of the references."]
    return Sheet("S6g", "Table S6g. Lung: spread across references and changes of order, for each set of references, label set and composition.", out,
                 notes=notes, sources=[rel(B2 / "scores/collection_summaries.tsv")], script=SCRIPT).finalize()


POSTHOC = ("Post hoc: these redraws and refits were specified and run after the primary lung results had been seen; they do not replace any primary "
           f"value. Eight labels, the five references, the same {int(_pl[_pl.role == 'query'].cells_in_L8.iloc[0]):,} query cells.")
ANA = {"A1a_cell_redraw": "20 redraws of the 1,800 cells from the same six donors", "A1b_donor_redraw": "10 redraws of the six donors (with new cells)"}


def s6h():
    a = tsv(B2 / "robustness_A1/A1ab_summary_by_reference.tsv")
    out = pd.DataFrame({
        "Redraw": a.analysis.map(ANA), "Reference study": a.reference, "Labels of the reference": a.label_origin.map(ORIGIN),
        "Label composition": a.composition.map(COMP), "Score": a.statistic.map(STAT), "Redraws [n]": a.n_draws,
        "Mean over redraws [%]": 100 * a["mean"], "SD over redraws [percentage points]": 100 * a["sd"],
        "Lowest redraw [%]": 100 * a["min"], "Highest redraw [%]": 100 * a["max"], "Primary panel [%]": 100 * a.primary_draw,
        "Redraws below the primary panel [n]": a.draws_below_primary,
    })
    out = order_by(out, **{"Redraw": list(ANA.values()), "Label composition": ["original", "matched"], "Score": ["accuracy", "macro recall"],
                           "Reference study": LREF})
    notes = [POSTHOC, LUNG_NOTE, "Donor redraws exist only for the three references with more than six eligible donors; the other four references "
             "stay at their primary panels.", ACC_NOTE]
    return Sheet("S6h", "Table S6h. Lung (post hoc): each reference over repeated draws of its panel.", out, notes=notes,
                 sources=[rel(B2 / "robustness_A1/A1ab_summary_by_reference.tsv")], script=SCRIPT, posthoc=True).finalize()


def _sparse_text(pc):
    r = pc[(pc.analysis == "primary_replication") & (pc.composition == "native") & (pc.reference == "Misharin_Budinger_2018")].iloc[0]
    lab = {c[2:]: int(r[c]) for c in pc.columns if c.startswith("n_")}
    k = min(lab, key=lab.get)
    return f"{lab[k]} cells of the label '{k}' among its {int(r.cells):,} cells"


def s6i():
    s = tsv(B2 / "robustness_A1/A1ab_spread.tsv")
    su = s[s.varied.str.startswith("SUMMARY")].copy()
    assert len(su) == 16
    su["what"] = np.where(su.analysis == "A1a_cell_redraw", ANA["A1a_cell_redraw"] + ", all five references",
                          ANA["A1b_donor_redraw"] + " of " + su.varied.str.replace("SUMMARY ", "", regex=False) + ", other four at their primary panels")
    r1 = pd.DataFrame({
        "Panels": su.what, "Label composition": su.composition.map(COMP), "Score": su.statistic.map(STAT),
        "Redraws [n]": su.draw.str.extract(r"(\d+)")[0].astype(int), "Reference cells per panel": "1,800",
        "Spread [percentage points]": 100 * su.spread, "Spread, 95% interval lower [percentage points]": np.nan,
        "Spread, 95% interval upper [percentage points]": np.nan,
        "SD of the spread over redraws [percentage points]": 100 * su["sd"], "Lowest spread over redraws [percentage points]": 100 * su["min"],
        "Highest spread over redraws [percentage points]": 100 * su["max"],
        "Spread of the primary panels [percentage points]": 100 * su.primary_spread, "Redraws with a smaller spread than the primary panels [n]": su.draws_below_primary,
        "Lowest reference": su.min_reference.fillna("").str.replace("=", " in ", regex=False), "Highest reference": "",
        "Spread without Misharin_Budinger_2018 [percentage points]": 100 * su.spread_without_Misharin_Budinger,
        "Spread without Misharin_Budinger_2018, 95% interval lower [percentage points]": np.nan,
        "Spread without Misharin_Budinger_2018, 95% interval upper [percentage points]": np.nan,
        "Primary panels: spread without Misharin_Budinger_2018 [percentage points]": 100 * su.primary_spread_without_Misharin_Budinger,
    })
    c = tsv(B2 / "robustness_A1/A1c_capped_vs_primary.tsv")
    pc = tsv(B2 / "robustness_A1/A1_panel_label_counts.tsv")
    cap = pc[pc.analysis == "A1c_capped_2000_per_donor"].cells
    prim = pc[(pc.analysis == "primary_replication") & (pc.composition == "native")].cells
    assert len(cap) == 5 and prim.nunique() == 1
    a1a = su[(su.analysis == "A1a_cell_redraw") & (su.composition == "native")]
    assert (a1a.min_reference == "Misharin_Budinger_2018=20").all()      # lowest reference in all 20 redraws under original composition
    is_cap = c.panels.str.startswith("capped")
    r2 = pd.DataFrame({
        "Panels": np.where(is_cap, "larger panels: all cells of the same six donors, at most 2,000 per donor", "primary panels"),
        "Label composition": "original", "Score": c.statistic.map(STAT), "Redraws [n]": np.nan,
        "Reference cells per panel": np.where(is_cap, f"{cap.min():,} to {cap.max():,}", f"{int(prim.iloc[0]):,}"),
        "Spread [percentage points]": 100 * c.spread, "Spread, 95% interval lower [percentage points]": 100 * c.spread_ci95_low,
        "Spread, 95% interval upper [percentage points]": 100 * c.spread_ci95_high,
        "SD of the spread over redraws [percentage points]": np.nan, "Lowest spread over redraws [percentage points]": np.nan,
        "Highest spread over redraws [percentage points]": np.nan, "Spread of the primary panels [percentage points]": np.nan,
        "Redraws with a smaller spread than the primary panels [n]": np.nan,
        "Lowest reference": c.min_reference, "Highest reference": c.max_reference,
        "Spread without Misharin_Budinger_2018 [percentage points]": 100 * c.spread_without_Misharin_Budinger,
        "Spread without Misharin_Budinger_2018, 95% interval lower [percentage points]": 100 * c.spread_without_MB_ci95_low,
        "Spread without Misharin_Budinger_2018, 95% interval upper [percentage points]": 100 * c.spread_without_MB_ci95_high,
        "Primary panels: spread without Misharin_Budinger_2018 [percentage points]": np.nan,
    })
    for ref in LREF[:5]:
        r1[f"{ref} [%]"] = np.nan
        r2[f"{ref} [%]"] = 100 * c[ref]
    out = pd.concat([r2, r1], ignore_index=True)
    notes = [POSTHOC, "Spread: highest minus lowest of the five references. For the redraws the column 'Spread' is the mean spread over the redraws "
             "and the following columns give its SD and range; the lowest reference is given with the number of redraws in which it was lowest.",
             "Spread without Misharin_Budinger_2018: the spread among the other four references. The primary panel of that reference holds very few "
             "cells of several labels (for example " + _sparse_text(pc) + "), and it is the lowest reference in every redraw under original composition.",
             "Larger panels: one refit per reference on all eligible cells of its six primary donors, capped at 2,000 cells per donor (original "
             "composition); the per-reference columns give the score of each reference with the primary and with the larger panels.",
             ACC_NOTE, LUNG_INT]
    return Sheet("S6i", "Table S6i. Lung (post hoc): spread across the five references over redrawn panels and with larger panels.", out, notes=notes,
                 sources=[rel(B2 / "robustness_A1/A1ab_spread.tsv"), rel(B2 / "robustness_A1/A1c_capped_vs_primary.tsv"),
                          rel(B2 / "robustness_A1/A1_panel_label_counts.tsv")], script=SCRIPT, posthoc=True).finalize()


G1 = L / "G1_reference_encoders/results/tables"
RNAME = {r: r for r in LREF[:5]}   # atlas study names, as in Tables S6e-S6i and Tables 1-2
G1ARM = {"expr_P": EXPR_PUB, "expr_S": EXPR_5K, **ENC}
G1EP = {"donor_equal_accuracy": "Accuracy", "macro_recall": "Macro recall"}
G1VERD = {"above": "encoder higher", "below": "encoder lower", "includes_0": "interval includes 0"}
_g1q = tsv(G1 / "MAIN_NUMBERS.tsv")
_g1q = _g1q[_g1q.summary == "0_query"].iloc[0]
_G1C = int(_g1q.value)
_G1D = int(re.match(r"(\d+) donors", _g1q.detail).group(1))
_G1B = int(re.search(r"bootstrap draws (\d+)", _g1q.detail).group(1))
G1Q = f"query: lung cohort, {_G1D} donors, {_G1C:,} cells; not the {_QD}-donor query of S6e–S6i"
G1_NOTE = (f"Query: the {_G1D} donors of the matched lung cohort (study Banovich_Kropski_2020 of the Human Lung Cell Atlas), restricted to the "
           f"{_G1C:,} cells that carry one of the 8 labels; these cells are a subset of the {_QD}-donor query of Tables S6e–S6i. References: the five "
           "reference panels of Table S6e with 8 labels, original and matched composition.")
G1_REP = ("Representations: the four frozen encoders of the matched cohorts, applied to reference and query cells; and the two expression baselines of "
          "Table S2 on the genes present in every reference study. " + DEF_EXPR_PUB + " " + DEF_EXPR_5K + " Every classifier (standardized features, "
          "class-balanced logistic regression) is fitted on the reference panel only.")
G1_EP = ("Accuracy: share of query cells predicted correctly, query donors weighted equally. Macro recall: recall of each label with cells pooled over "
         "donors, averaged over the 8 labels with equal weight.")
G1_INT = (f"Intervals: 2.5th to 97.5th percentile of {_G1B:,} resamples of the {_G1D} query donors with the fitted classifiers held fixed; the same "
          "resamples for every quantity, so differences are paired.")


def s6j():
    s = tsv(G1 / "scores_long.tsv")
    s = s[(s.role == "primary") & s.endpoint.isin(G1EP) & s.label.isna()]
    assert set(s.arm) == set(G1ARM) and (s.cells == _G1C).all() and (s.donors == _G1D).all()
    w = s.pivot(index=["arm", "reference", "label_origin", "composition"], columns="endpoint", values=["value", "ci95_low", "ci95_high"])
    w.columns = [f"{a}__{b}" for a, b in w.columns]
    w = w.reset_index()
    assert len(w) == 60
    out = pd.DataFrame({
        "Representation": w.arm.map(G1ARM), "Reference study": w.reference.map(RNAME), "Labels of the reference": w.label_origin.map(ORIGIN),
        "Label composition of the reference": w.composition.map(COMP)})
    for ep, nm in G1EP.items():
        out[f"{nm} [%]"] = 100 * w[f"value__{ep}"]
        out[f"{nm}, 95% interval lower [%]"] = 100 * w[f"ci95_low__{ep}"]
        out[f"{nm}, 95% interval upper [%]"] = 100 * w[f"ci95_high__{ep}"]
    out = order_by(out, **{"Label composition of the reference": ["original", "matched"], "Reference study": list(RNAME.values()), "Representation": REP_ORDER})
    return Sheet("S6j", f"Table S6j. Lung, encoders and expression baselines trained on each of the five references ({G1Q}): accuracy and macro recall.",
                 out, notes=[G1_NOTE, G1_REP, G1_EP, G1_INT], sources=[rel(G1 / "scores_long.tsv"), rel(G1 / "MAIN_NUMBERS.tsv") + " (query cells, donors, resamples)"],
                 script=SCRIPT).finalize()


def s6k():
    c = tsv(G1 / "contrasts_long.tsv")
    c = c[(c.contrast == "encoder_minus_expression") & (c.role == "primary")]
    assert len(c) == 160 and set(c.status) <= set(G1VERD)
    w = c.pivot(index=["arm_a", "arm_b", "reference", "label_origin", "composition"], columns="endpoint", values=["difference", "ci95_low", "ci95_high", "status"])
    w.columns = [f"{a}__{b}" for a, b in w.columns]
    w = w.reset_index()
    out = pd.DataFrame({
        "Encoder": w.arm_a.map(ENC), "Minus": w.arm_b.map(G1ARM), "Reference study": w.reference.map(RNAME), "Labels of the reference": w.label_origin.map(ORIGIN),
        "Label composition of the reference": w.composition.map(COMP)})
    for ep, nm in G1EP.items():
        out[f"{nm}, encoder minus expression [percentage points]"] = 100 * w[f"difference__{ep}"].astype(float)
        out[f"{nm}: 95% interval lower [percentage points]"] = 100 * w[f"ci95_low__{ep}"].astype(float)
        out[f"{nm}: 95% interval upper [percentage points]"] = 100 * w[f"ci95_high__{ep}"].astype(float)
        out[f"{nm}: verdict"] = w[f"status__{ep}"].map(G1VERD)
    out = order_by(out, **{"Minus": [EXPR_PUB, EXPR_5K], "Label composition of the reference": ["original", "matched"], "Encoder": ENC_ORDER,
                           "Reference study": list(RNAME.values())})
    assert len(out) == 80
    notes = [G1_NOTE, "Difference = encoder minus the expression baseline named in 'Minus', both trained on the same reference panel and scored on the "
             "same query cells. Verdict: 'encoder higher' or 'encoder lower' when the 95% interval excludes 0.", G1_REP, G1_EP, G1_INT]
    return Sheet("S6k", f"Table S6k. Lung, each encoder minus each expression baseline for each of the five references ({G1Q}): paired differences "
                 "with 95% intervals.", out, notes=notes, sources=[rel(G1 / "contrasts_long.tsv") + " (encoder minus expression, primary)"],
                 script=SCRIPT).finalize()


def s6l():
    d = tsv(G1 / "direction_changes.tsv")
    assert len(d) == 320 and set(d.status_A) | set(d.status_B) <= set(G1VERD)
    yn = {True: "yes", False: "no"}
    out = pd.DataFrame({
        "Encoder": d.encoder.map(ENC), "Minus": d.expression_arm.map(G1ARM), "Label composition of the references": d.composition.map(COMP),
        "Endpoint": d.endpoint.map(G1EP), "First reference": d.reference_A.map(RNAME), "Second reference": d.reference_B.map(RNAME),
        "Encoder minus expression, first reference [percentage points]": 100 * d.difference_A,
        "First reference, 95% interval lower [percentage points]": 100 * d.ci95_low_A, "First reference, 95% interval upper [percentage points]": 100 * d.ci95_high_A,
        "First reference: verdict": d.status_A.map(G1VERD),
        "Encoder minus expression, second reference [percentage points]": 100 * d.difference_B,
        "Second reference, 95% interval lower [percentage points]": 100 * d.ci95_low_B, "Second reference, 95% interval upper [percentage points]": 100 * d.ci95_high_B,
        "Second reference: verdict": d.status_B.map(G1VERD),
        "Point estimates of opposite sign": d.opposite_sign_point_estimates.map(yn),
        "Direction change (opposite signs, both intervals exclude 0)": d.direction_change_both_intervals_exclude_0.map(yn),
        "First minus second reference [percentage points]": 100 * d.difference_A_minus_B,
        "First minus second, 95% interval lower [percentage points]": 100 * d.dod_ci95_low,
        "First minus second, 95% interval upper [percentage points]": 100 * d.dod_ci95_high,
    })
    assert out.isna().sum().sum() == 0
    out["__i"] = np.arange(len(out))
    out = order_by(out, **{"Minus": [EXPR_PUB, EXPR_5K], "Endpoint": list(G1EP.values()), "Label composition of the references": ["original", "matched"],
                           "Encoder": ENC_ORDER, "__i": None}).drop(columns="__i")
    notes = [G1_NOTE, "For each encoder, expression baseline, composition and endpoint, the ten pairs of references. Direction change: the "
             "encoder-minus-expression differences under the two references have opposite signs and both 95% intervals exclude 0. First minus second: "
             "difference under the first reference minus difference under the second, with its paired interval. Values under each reference as in Table S6k.",
             G1_EP, G1_INT]
    return Sheet("S6l", f"Table S6l. Lung, direction of encoder minus expression compared between pairs of references ({G1Q}).", out, notes=notes,
                 sources=[rel(G1 / "direction_changes.tsv")], script=SCRIPT).finalize()


def build():
    return [s6a(), s6b(), s6c(), s6d(), s6e(), s6f(), s6g(), s6h(), s6i(), s6j(), s6k(), s6l()]


if __name__ == "__main__":
    for s in build():
        print(s.name, s.df.shape, "dups", int(s.df.duplicated().sum()))
        print(s.df.head(4).T.to_string()[:1800])
        print({k: int(v) for k, v in s.df.isna().sum().items() if v > 0})
