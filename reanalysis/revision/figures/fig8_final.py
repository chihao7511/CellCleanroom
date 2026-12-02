#!/usr/bin/env python
"""Figure 8 (final art, figstyle3): effect of the choice of reference dataset (reviewer comment R2.7).

Blood band:  A accuracy of the two references by reference size, and their paired difference;
             B contribution of each query label to the change from original to matched composition.
Lung band:   C accuracy and macro recall of the five reference panels, original -> matched composition;
             D difference between the two references of each pair;
             E encoder minus expression (arm P, published baseline) by reference (workstream G1);
             F spread across references with redrawn and with larger panels;
             G recall per query label; H cells per label in the panels and in the query.

Drawn only from existing result tables; no model is fitted and no result file is changed. Every plotted number is read
from a file. The numbers under EXPECTED / EXPECTED_G1 are used only to compare the files with the manuscript text and
the G1 summary (logs/fig8_final_checks.txt); they are never plotted. Data loading and the checks of panels A-D and F-H
are those of the figstyle2 version (kept as scripts/fig8_final_fs2.py).

Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key block, no explanatory text and no n on the figure; strips carry only the
cohort or facet name. Panels A (two lines, inside the plot) and E carry a key for original vs matched composition, panel B one
key line beside its title (reference sizes); everything removed is in
final/caption_notes/Figure8.md.
Note: the query of panel E (G1: workstream-D lung cohort, 27 donors, 19,757 cells) is not the query of panels C, D, F-H
(B2: 37 donors, 89,004 cells).

Run on the server:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 <venv>/bin/python -B scripts/fig8_final.py > logs/fig8_final.log 2>&1
Writes final/Figure8.{pdf,png}, final/source_data/Figure8{A..H}.tsv, logs/fig8_final_checks.txt.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle3 as fs  # noqa: E402
fs.apply()
import fig46_helpers as U  # noqa: E402
from fig46_helpers import rd  # noqa: E402

FIG = U.FIG                                                   # .../revision/figures_v1
B2 = U.R + "/B2_lung_reference_transfer/results/"
G1 = U.R + "/G1_reference_encoders/results/tables/"
OLD = FIG + "/source_old/reference_composition_figure_v1/"
XWALK = FIG + "/source_old/reference_extension_v1/frozen/hiha_crosswalk.csv"
SRC = FIG + "/final/source_data/"
LOGS = FIG + "/logs/"
for d in (FIG + "/final", SRC, LOGS):
    os.makedirs(d, exist_ok=True)

INK, AXC, FAINT = fs.NEUTRAL["ink"], fs.NEUTRAL["axis"], fs.NEUTRAL["faint"]
MINUS, ENDASH = "−", "–"
BLOOD_NAME = {"aida_v2": "AIDA", "onek1k": "OneK1K"}          # file key -> key of fs.BLOOD_REF_COLOR
BLOOD_KEY = {"aida_v2": "ref_aida", "onek1k": "ref_onek1k"}    # file key -> fs.NAME key
REFS = ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021"]
REF_KEY = dict(zip(REFS, ["ref_misharin", "ref_lafyatis", "ref_teichmann", "ref_meyer", "ref_schiller"]))
COMPS = ("native", "matched")                                  # original composition first (the reference condition)
COMP_SHORT = {"native": fs.name("cond_original", True), "matched": fs.name("cond_matched", True)}
ENC = ["geneformer", "scgpt", "uce4", "uce33"]
SIZE_SHADE = [FAINT, fs.NEUTRAL["reference"], INK]             # three blood reference sizes, light to dark (neutral ink, evenly stepped)
MS = 3.2                                                       # one marker size for the estimates of this figure
MS_ALT = MS * fs.PAIR_SCALE                                    # matched composition (the alternative condition)


def rname(r, short=True):
    return fs.name(REF_KEY[r], short)


# ============================================================================= numbers quoted in the text (checks only)
EXPECTED = {
    "lung spread accuracy, original [points]": 6.91, "lung spread accuracy, matched [points]": 4.45,
    "lung spread macro recall, original [points]": 17.34, "lung spread macro recall, matched [points]": 12.19,
    "lung pairs changing order, accuracy [of 10]": 3, "lung pairs changing order, macro recall [of 10]": 6,
    "lung larger-panel spread, accuracy [points]": 4.11, "lung larger-panel spread, macro recall [points]": 6.94,
    "blood AIDA-OneK1K, original, 12,000 cells [points]": 7.89, "blood AIDA-OneK1K, matched, 12,000 cells [points]": -0.44,
    "blood AIDA-OneK1K, original, 3,000 cells [points]": 6.60, "blood AIDA-OneK1K, matched, 3,000 cells [points]": -4.82,
    "blood AIDA-OneK1K, original, 6,000 cells [points]": 8.60, "blood AIDA-OneK1K, matched, 6,000 cells [points]": -5.96,
    "blood change, 12,000 cells [points]": -8.33,
    "blood accuracy AIDA, original, 12,000 cells [%]": 85.08, "blood accuracy OneK1K, original, 12,000 cells [%]": 77.18,
    "lung redraw spread accuracy original, mean [points]": 7.79, "lung redraw spread accuracy original, min [points]": 1.63,
    "lung redraw spread accuracy original, max [points]": 17.58, "lung redraw spread accuracy matched, mean [points]": 2.94,
    "lung redraws below primary, accuracy matched [of 20]": 17,
    "lung larger panels, fewest training cells": 8441, "lung larger panels, most training cells": 12000,
    "lung query cells": 89004, "lung query donors": 37,
    "lung accuracy Misharin_Budinger_2018, original [%]": 86.56, "lung macro recall Misharin_Budinger_2018, original [%]": 74.59,
    "lung accuracy Lafyatis_Rojas_2019, matched [%]": 90.96, "lung macro recall Schiller_2021, matched [%]": 78.05,
    "lung training fibroblasts, Misharin_Budinger_2018 original panel [cells]": 8,
}
# G1 README / SUMMARY_TABLES.md: encoder minus Expression P, macro recall, native composition (fractions, 3 decimals)
EXPECTED_G1 = {
    "geneformer": [0.037, -0.036, -0.044, -0.004, -0.069], "scgpt": [0.025, -0.026, -0.041, -0.006, -0.030],
    "uce4": [0.075, 0.030, -0.005, 0.007, 0.003], "uce33": [0.080, 0.024, -0.035, 0.009, 0.006],
}
EXPECTED_DIRCHANGE = {("expr_P", "macro_recall"): 16, ("expr_P", "donor_equal_accuracy"): 7,
                      ("expr_S", "macro_recall"): 16, ("expr_S", "donor_equal_accuracy"): 8}
ck = U.Checks()


def check(item, value, source, recomputed=None):
    exp = EXPECTED.get(item)
    if exp is not None:
        ck.num(f"{item} [{source}] vs manuscript text (2 decimals)", round(float(value), 2), exp, 1e-9)
    if recomputed is not None:
        ck.num(f"{item} [{source}] vs recomputed", float(value), float(recomputed), 5e-5)
    if exp is None and recomputed is None:
        ck.info(f"{item} [{source}] = {float(value):.4f}")


def short_cl(name):
    s = name
    for a, b in [(" thymus-derived", ""), ("-positive, alpha-beta", "+"), ("-positive", "+"), ("-negative, ", MINUS + " "),
                 ("-low, ", "low "), ("-bright", "bright"), (", human", ""), ("natural killer", "NK")]:
        s = s.replace(a, b)
    return s[0].upper() + s[1:] if s[0].islower() else s


# ============================================================================= load: blood, two references
pe = pd.read_csv(OLD + "paired_effects.csv")
lc = pd.read_csv(OLD + "label_contributions.csv")
op = pd.read_csv(OLD + "original_points.csv")
xw = pd.read_csv(XWALK)
cl_name = xw.groupby("cell_type_ontology_term_id")["ontology_name"].agg(lambda s: s.unique().tolist())
assert all(len(v) == 1 for v in cl_name), "ontology term with more than one name"
cl_name = cl_name.str[0]
SIZES = sorted(pe["size"].unique())
pex = pe[pe.scope == "exact"].set_index("size").loc[SIZES]
lcx = lc[lc.scope == "exact"].copy()
opx = op[op.scope == "exact"].copy()
assert set(lcx.label) <= set(cl_name.index) and set(opx.reference) == set(BLOOD_NAME)
lcx["label_name"] = lcx.label.map(cl_name).map(short_cl)
assert pex.donors.nunique() == 1 and pex.cells.nunique() == 1
blood_n = {"donors": int(pex.donors.iloc[0]), "cells": int(pex.cells.iloc[0]), "labels": int(lcx.label.nunique())}

for s in SIZES:
    acc = opx[opx["size"] == s].set_index(["composition", "reference"]).accuracy_percent
    for comp, col in [("native", "native_pp"), ("matched", "matched_pp")]:
        check(f"blood AIDA-OneK1K, {COMP_SHORT[comp].lower()}, {s:,} cells [points]", pex.loc[s, col], "paired_effects.csv:" + col,
              recomputed=acc[(comp, "aida_v2")] - acc[(comp, "onek1k")])
    check(f"blood change, {s:,} cells [points]", pex.loc[s, "interaction_pp"], "paired_effects.csv:interaction_pp",
          recomputed=lcx[lcx["size"] == s].contribution_pp.sum())
    if s == max(SIZES):
        for ref in BLOOD_NAME:
            check(f"blood accuracy {BLOOD_NAME[ref]}, original, {s:,} cells [%]", acc[("native", ref)], "original_points.csv:accuracy_percent")

# ============================================================================= load: lung, five references (B2)
ml = rd(B2 + "scores/metrics_long.tsv")
ml = ml[(ml.label_set == "L8") & (~ml.small_3_donor.astype(bool)) & ml.target.str.startswith("query:")]
assert set(ml.reference) == set(REFS) and set(REFS) == set(fs.LUNG_REF_COLOR)
ORIGIN = ml.drop_duplicates("reference").set_index("reference").label_origin.to_dict()
assert ml.donors.nunique() == 1 and ml.cells.nunique() == 1
lung_n = {"donors": int(ml.donors.iloc[0]), "cells": int(ml.cells.iloc[0])}
check("lung query cells", lung_n["cells"], "metrics_long.tsv:cells")
check("lung query donors", lung_n["donors"], "metrics_long.tsv:donors")


def metric(name):
    d = ml[ml.metric == name]
    return d.pivot(index="reference", columns="composition", values="value").loc[REFS, list(COMPS)]


STAT = {"donor_equal_accuracy": "Accuracy", "macro_recall": "Macro recall"}
STAT_LOW = {"donor_equal_accuracy": "accuracy", "macro_recall": "macro recall"}
score = {k: metric(k) for k in STAT}
score_lo = {k: metric(k + "_ci95_low") for k in STAT}
score_hi = {k: metric(k + "_ci95_high") for k in STAT}
check("lung accuracy Misharin_Budinger_2018, original [%]", 100 * score["donor_equal_accuracy"].loc["Misharin_Budinger_2018", "native"], "metrics_long.tsv")
check("lung macro recall Misharin_Budinger_2018, original [%]", 100 * score["macro_recall"].loc["Misharin_Budinger_2018", "native"], "metrics_long.tsv")
check("lung accuracy Lafyatis_Rojas_2019, matched [%]", 100 * score["donor_equal_accuracy"].loc["Lafyatis_Rojas_2019", "matched"], "metrics_long.tsv")
check("lung macro recall Schiller_2021, matched [%]", 100 * score["macro_recall"].loc["Schiller_2021", "matched"], "metrics_long.tsv")

tm = rd(B2 + "scores/transfer_matrix_long.tsv")
tm = tm[(tm.label_set == "L8") & (tm.target_role == "fixed_query")].set_index("training_reference").loc[REFS]
for k in STAT:
    ck.num(f"C: transfer matrix equals metrics_long, {STAT_LOW[k]} (max abs)", float(np.abs(tm[k].values - score[k]["native"].values).max()), 0, 1e-9)

cs = rd(B2 + "scores/collection_summaries.tsv")
cs = cs[(cs.label_set == "L8") & (cs.collection == "primary_R-mixed-5") & (cs.reference_subset == "all_references")]
spread = cs[cs.summary == "spread_max_minus_min"].set_index(["statistic", "composition"])
flips = cs[cs.summary == "pairs_changing_order"].set_index("statistic")
for k in STAT:
    for comp in COMPS:
        check(f"lung spread {STAT_LOW[k]}, {COMP_SHORT[comp].lower()} [points]", 100 * spread.loc[(k, comp), "value"],
              "collection_summaries.tsv:spread_max_minus_min", recomputed=100 * (score[k][comp].max() - score[k][comp].min()))

pc = rd(B2 + "scores/pairwise_contrasts.tsv")
pc = pc[(pc.label_set == "L8") & pc.reference_A.isin(REFS) & pc.reference_B.isin(REFS)]
PAIRS = list(zip(pc[pc.composition == "native"].reference_A, pc[pc.composition == "native"].reference_B))
assert len(PAIRS) == 10
pcw = {comp: pc[pc.composition == comp].set_index(["reference_A", "reference_B"]).loc[PAIRS] for comp in COMPS}
FLIP = {}
for k in STAT:
    col = f"diff_{k}_A_minus_B"
    flip = np.sign(pcw["native"][col].values) != np.sign(pcw["matched"][col].values)
    FLIP[k] = flip
    listed = {tuple(p.split("|")) for p in flips.loc[k, "detail"].split("flipped: ")[1].split("; ")}
    ck.same(f"D: pairs whose order differs equal the list in collection_summaries ({STAT_LOW[k]})", listed == {p for p, f in zip(PAIRS, flip) if f}, True)
    check(f"lung pairs changing order, {STAT_LOW[k]} [of 10]", flips.loc[k, "value"], "collection_summaries.tsv:pairs_changing_order",
          recomputed=int(flip.sum()))

sp = rd(B2 + "robustness_A1/A1ab_spread.tsv")
redraw = sp[(sp.analysis == "A1a_cell_redraw") & sp.varied.str.startswith("all five")]
redraw_sum = sp[(sp.analysis == "A1a_cell_redraw") & (sp.varied == "SUMMARY")].set_index(["statistic", "composition"])
cap = rd(B2 + "robustness_A1/A1c_capped_vs_primary.tsv")
cap_primary = cap[cap.panels.str.startswith("primary")].set_index("statistic")
cap_capped = cap[cap.panels.str.startswith("capped")].set_index("statistic")
dm = rd(B2 + "robustness_A1/A1_draw_metrics.tsv")
dmc = dm[dm.analysis.str.startswith("A1c")].set_index("reference").loc[REFS]
pl = rd(B2 + "robustness_A1/A1_panel_label_counts.tsv")
plc = pl[pl.analysis.str.startswith("A1c")].set_index("reference").loc[REFS]
plp = pl[pl.analysis == "primary_replication"]
assert plp.cells.nunique() == 1 and plp.donors.nunique() == 1
panel_n = {"cells": int(plp.cells.iloc[0]), "donors": int(plp.donors.iloc[0])}
N_DRAW = int(redraw.draw.nunique())
for k in STAT:
    check(f"lung larger-panel spread, {STAT_LOW[k]} [points]", 100 * cap_capped.loc[k, "spread"], "A1c_capped_vs_primary.tsv:spread",
          recomputed=100 * (dmc[k].max() - dmc[k].min()))
    ck.num(f"F: primary spread in A1c equals collection_summaries ({STAT_LOW[k]})", float(cap_primary.loc[k, "spread"]), float(spread.loc[(k, "native"), "value"]), 1e-9)
r = redraw[(redraw.statistic == "donor_equal_accuracy") & (redraw.composition == "native")].spread
check("lung redraw spread accuracy original, mean [points]", 100 * r.mean(), "A1ab_spread.tsv:spread (20 draws)",
      recomputed=100 * redraw_sum.loc[("donor_equal_accuracy", "native"), "spread"])
check("lung redraw spread accuracy original, min [points]", 100 * r.min(), "A1ab_spread.tsv:spread (20 draws)")
check("lung redraw spread accuracy original, max [points]", 100 * r.max(), "A1ab_spread.tsv:spread (20 draws)")
r = redraw[(redraw.statistic == "donor_equal_accuracy") & (redraw.composition == "matched")].spread
check("lung redraw spread accuracy matched, mean [points]", 100 * r.mean(), "A1ab_spread.tsv:spread (20 draws)")
check("lung redraws below primary, accuracy matched [of 20]", (r < spread.loc[("donor_equal_accuracy", "matched"), "value"]).sum(),
      "A1ab_spread.tsv vs collection_summaries.tsv", recomputed=redraw_sum.loc[("donor_equal_accuracy", "matched"), "draws_below_primary"])
check("lung larger panels, fewest training cells", plc.cells.min(), "A1_panel_label_counts.tsv:cells (A1c)")
check("lung larger panels, most training cells", plc.cells.max(), "A1_panel_label_counts.tsv:cells (A1c)")

# per-label recall (panel G), checked against the confusion counts
rec = ml[ml.metric == "per_label_recall"]
support = ml[ml.metric == "per_label_support"].groupby("label").value.first().sort_values(ascending=False)
LABELS = list(support.index)
assert len(LABELS) == 8 and int(support.sum()) == lung_n["cells"]
recall = {comp: rec[rec.composition == comp].pivot(index="label", columns="reference", values="value").loc[LABELS, REFS] for comp in COMPS}
cf = rd(B2 + "scores/confusion_long.tsv")
cf = cf[(cf.label_set == "L8") & cf.reference.isin(REFS)]
worst = 0.0
for comp in COMPS:
    c = cf[cf.composition == comp]
    tot = c.groupby(["reference", "true_label"])["count"].sum()
    dia = c[c.true_label == c.predicted_label].groupby(["reference", "true_label"])["count"].sum().reindex(tot.index, fill_value=0)
    r2 = (dia / tot).unstack("reference").loc[LABELS, REFS]
    worst = max(worst, float(np.abs(r2.values - recall[comp].values).max()))
    ck.same(f"G: query support equals confusion row sums ({comp})", bool((tot.unstack("reference").loc[LABELS, REFS].values == support.loc[LABELS].values[:, None]).all()), True)
ck.num("G: largest |recall from confusion_long - per_label_recall in metrics_long|", worst, 0, 1e-9)

# training label counts (panel H), checked against metrics_long
counts = {}
for comp in COMPS:
    d = plp[plp.composition == comp].set_index("reference").loc[REFS]
    counts[comp] = d[["n_" + lab for lab in LABELS]].rename(columns=lambda c: c[2:]).T.astype(int)
    tr = ml[(ml.metric == "training_cells_of_label") & (ml.composition == comp)].pivot(index="label", columns="reference", values="value").loc[LABELS, REFS]
    ck.same(f"H: panel label counts equal metrics_long training_cells_of_label ({comp})", bool((tr.values == counts[comp].values).all()), True)
ck.same("H: matched panels have identical label counts", bool((counts["matched"].nunique(axis=1) == 1).all()), True)
ck.same("H: every panel has the primary panel size", bool((counts["native"].sum() == panel_n["cells"]).all() and (counts["matched"].sum() == panel_n["cells"]).all()), True)
check("lung training fibroblasts, Misharin_Budinger_2018 original panel [cells]", counts["native"].loc["Fibroblasts", "Misharin_Budinger_2018"],
      "A1_panel_label_counts.tsv:n_Fibroblasts")

# ============================================================================= load: G1, encoder minus expression by reference (panel E)
con = rd(G1 + "contrasts_long.tsv")
con = con[(con.contrast == "encoder_minus_expression") & (con.role == "primary") & con.arm_b.isin(["expr_P", "expr_S"])]
ck.same("E: contrasts_long rows (4 encoders x 2 arms x 5 references x 2 compositions x 2 endpoints)", len(con), 160)
ck.same("E: references of G1 are the five B2 references", set(con.reference) == set(REFS), True)
ck.same("E: encoders of G1", sorted(con.arm_a.unique()) == sorted(ENC), True)
CON = con.set_index(["arm_a", "arm_b", "reference", "composition", "endpoint"]).sort_index()
sco = rd(G1 + "scores_long.tsv")
sco = sco[(sco.role == "primary") & sco.label.isna()]
SCO = sco.set_index(["arm", "reference", "composition", "endpoint"]).sort_index()
ck.same("E: G1 query cells (scores_long)", int(sco.cells.unique()[0]) if sco.cells.nunique() == 1 else -1, 19757)
ck.same("E: G1 query donors (scores_long)", int(sco.donors.unique()[0]) if sco.donors.nunique() == 1 else -1, 27)
g1_n = {"cells": int(sco.cells.iloc[0]), "donors": int(sco.donors.iloc[0])}
ck.same("E: G1 reference origin agrees with B2 (manual = expert, transferred)",
        con.drop_duplicates("reference").set_index("reference").label_origin.to_dict() == ORIGIN, True)
# every row: difference = value_a - value_b; value_a, value_b = scores_long; status agrees with the interval
worst_ab = worst_sc = 0.0
bad_status = 0
for (a, b, ref, comp, ep), row in CON.iterrows():
    worst_ab = max(worst_ab, abs(row.value_a - row.value_b - row.difference))
    worst_sc = max(worst_sc, abs(row.value_a - SCO.loc[(a, ref, comp, ep), "value"]), abs(row.value_b - SCO.loc[(b, ref, comp, ep), "value"]))
    st = "above" if row.ci95_low > 0 else ("below" if row.ci95_high < 0 else "includes_0")
    bad_status += st != row.status
ck.num("E: max |value_a - value_b - difference| (160 contrasts)", worst_ab, 0, 1e-9)
ck.num("E: max |value_a or value_b - scores_long value| (160 contrasts)", worst_sc, 0, 1e-12)
ck.same("E: status column agrees with the 95% interval (rows disagreeing)", bad_status, 0)
for e, want in EXPECTED_G1.items():
    for ref, w in zip(REFS, want):
        ck.num(f"E: {e} minus P, macro recall, original, {rname(ref)} vs G1 README (3 decimals)",
               round(float(CON.loc[(e, "expr_P", ref, "native", "macro_recall"), "difference"]), 3), w, 1e-9)
# direction changes: opposite signs, both intervals excluding 0, per encoder x composition x reference pair (80 per endpoint)
dc = rd(G1 + "direction_changes.tsv")
DIRCH = {}
for (b, ep), want in EXPECTED_DIRCHANGE.items():
    n = 0
    for e in ENC:
        for comp in COMPS:
            for r1, r2 in itertools.combinations(REFS, 2):
                x1, x2 = CON.loc[(e, b, r1, comp, ep)], CON.loc[(e, b, r2, comp, ep)]
                n += (np.sign(x1.difference) != np.sign(x2.difference)) and x1.status != "includes_0" and x2.status != "includes_0"
    tab = int(dc[(dc.expression_arm == b) & (dc.endpoint == ep)].direction_change_both_intervals_exclude_0.astype(str).eq("True").sum())
    ck.same(f"E: direction changes against {b}, {ep}, recomputed from contrasts_long (of 80)", int(n), want)
    ck.same(f"E: direction changes against {b}, {ep}, direction_changes.tsv (of 80)", tab, want)
    ck.same(f"E: pairs listed in direction_changes.tsv against {b}, {ep}", int(((dc.expression_arm == b) & (dc.endpoint == ep)).sum()), 80)
    DIRCH[(b, ep)] = int(n)

# ============================================================================= page geometry [mm]
M, W = fs.MARGIN_MM, float(fs.WIDTH_MM)
RE = W - M                     # right edge of every row
HP, HS = 5.0, 8.2              # panel head top -> axes top (no strip / facet strip above the axes)
BAND = 3.4                     # cohort band strip
X2 = 100.5                     # left edge of the second panel slot in rows 1 and 2 (B, D)
H1, H2 = 27.0, 32.0
ROWE = 4.2                     # E: one reference row (two sub-rows)
CELL_H = 3.1                   # G, H: one label row
Y_BB = M
Y1 = Y_BB + BAND + 1.8
YA = Y1 + HP
Y_BL = YA + H1 + 8.6
Y2 = Y_BL + BAND + 1.8
YC = Y2 + HS
Y3 = YC + H2 + 8.6
YE1 = Y3 + HS
HE = 5 * ROWE
YE2 = YE1 + HE + 10.4           # E: room under the x label of the top row, so that it reads as that row's label
Y4 = YE2 + HE + 8.4
YG = Y4 + HS
H4 = 8 * CELL_H
Y_CB = YG + H4 + 10.6
HEIGHT = Y_CB + 1.3 + 3.2 + M
assert HEIGHT <= 225, HEIGHT
page = U.Page(HEIGHT)
fig = page.fig
src = {}


def band(y, cohort):
    ax = page.ax(M, y + BAND + 0.7, W - 2 * M, 0.01)
    ax.axis("off")
    fs.cohort_strip(ax, cohort, right="")


def facet(ax, text):
    fs.cohort_strip(ax, None, right="", text=text, color=AXC)


def x_label(x0, x1, y, text):
    page.text((x0 + x1) / 2, y, text, ha="center")


def ylim_from(lo, hi, pad):
    return lo - pad, hi + pad


# ---------------------------------------------------------------- band 1: blood, two references
band(Y_BB, "blood")
page.head("A", M, Y1, "Accuracy and difference by reference size")
A1X, A1W = M + 9.3, 34.0
A2X, A2W = A1X + A1W + 20.5, 27.0
axA1 = page.ax(A1X, YA, A1W, H1)
fs.light_grid(axA1, "y")
xs = np.arange(len(SIZES))
A_DODGE = {"aida_v2": -0.06, "onek1k": 0.06}
rowsA = []
ends = []
for ref in BLOOD_NAME:
    col = fs.BLOOD_REF_COLOR[BLOOD_NAME[ref]]
    xd = xs + A_DODGE[ref]
    for comp in COMPS:
        y = opx[(opx.reference == ref) & (opx.composition == comp)].set_index("size").loc[SIZES].accuracy_percent.values
        axA1.plot(xd, y, lw=fs.LW["data"], zorder=3 if comp == "native" else 2.5, **fs.pair_style(col, alternative=(comp == "matched"), size=MS))
        rowsA += [{"subpanel": "accuracy", "reference": fs.name(BLOOD_KEY[ref]), "composition": COMP_SHORT[comp].lower(), "reference_size_cells": s,
                   "value": v, "unit": "%"} for s, v in zip(SIZES, y)]
        if comp == "native":
            ends.append((y[-1], fs.name(BLOOD_KEY[ref], True), col))
axA1.set_xticks(xs, [fs.fmt_int(s) for s in SIZES])
axA1.set_xlim(-0.3, len(SIZES) - 1 + 0.25)
axA1.set_ylim(65.0, 87.5)                 # room under the data for the two-line key (lowest value 71.1%)
U.ticks(axA1, "y", 5)
axA1.set_ylabel(fs.LABEL["accuracy"])
U.end_labels(page, axA1, ends, sep_mm=2.6, lead_mm=1.2, size=fs.FS["tick"] + 0.5)
hA = fs.h_pair("cond_original", "cond_matched")          # "original composition" / "matched composition", as in the key of E
axA1.legend(handles=hA, loc="lower right", ncol=1, borderaxespad=0.25, borderpad=0.25, handlelength=2.2, handletextpad=0.4, labelspacing=0.3,
            fontsize=fs.FS["key"], frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)   # white box: no gridline through the text

axA2 = page.ax(A2X, YA, A2W, H1)
fs.light_grid(axA2, "y")
fs.zero_line(axA2, "h")
OFF = 0.17
for i, s in enumerate(SIZES):
    axA2.plot([i - OFF, i + OFF], [pex.loc[s, "native_pp"], pex.loc[s, "matched_pp"]], color=fs.NEUTRAL["connector"], lw=fs.LW["connector"], zorder=2)
    for comp, dx in (("native", -OFF), ("matched", OFF)):
        v, lo, hi = (pex.loc[s, f"{comp}{t}_pp"] for t in ("", "_low", "_high"))
        ex = U.excl0(lo, hi)
        fs.interval_marker(axA2, i + dx, v, lo, hi, INK, orient="v", excludes_zero=ex, size=MS if comp == "native" else MS_ALT, lw=0.8)
        rowsA.append({"subpanel": "difference AIDA - OneK1K", "reference": "AIDA - OneK1K", "composition": COMP_SHORT[comp].lower(),
                      "reference_size_cells": s, "value": v, "unit": "percentage points", "ci95_low": lo, "ci95_high": hi, "interval_excludes_0": ex})
axA2.set_xticks(xs, [fs.fmt_int(s) for s in SIZES])
axA2.set_xlim(-0.5, len(SIZES) - 0.5)
ymin = pex[["native_low_pp", "matched_low_pp"]].values.min()
ymax = pex[["native_high_pp", "matched_high_pp"]].values.max()
axA2.set_ylim(np.floor(ymin) - 0.8, np.ceil(ymax) + 0.8)
U.ticks(axA2, "y", 5)
axA2.set_ylabel(f"{BLOOD_NAME['aida_v2']} {MINUS} {BLOOD_NAME['onek1k']}\n[percentage points]", linespacing=1.1)
x_label(A1X, A2X + A2W, YA + H1 + 4.6, fs.LABEL["reference_size"])
src["A"] = pd.DataFrame(rowsA).assign(query_donors=blood_n["donors"], query_cells=blood_n["cells"])

# B: contribution of each query label to the change (matched minus original)
BW = 41.0
page.head("B", X2, Y1, "Label contributions to the change")
axB = page.ax(RE - BW, YA, BW, H1)
fs.light_grid(axB, "x")
order = lcx[lcx["size"] == max(SIZES)].sort_values("contribution_pp").label.tolist()
bstep, bh = 0.29, 0.23          # three bars per label, dodged with a visible gap
rowsB = []
for j, s in enumerate(SIZES):
    d = lcx[lcx["size"] == s].set_index("label").loc[order]
    axB.barh(np.arange(len(order)) + (j - 1) * bstep, d.contribution_pp, height=bh, color=SIZE_SHADE[j], lw=0, zorder=2)
    rowsB += [{"label": lab, "label_name": d.loc[lab, "label_name"], "reference_size_cells": s,
               "contribution_to_change_matched_minus_original_pp": d.loc[lab, "contribution_pp"], "query_cells_of_label": d.loc[lab, "cells"],
               "query_donors": d.loc[lab, "donors"]} for lab in order]
fs.zero_line(axB, "v")
axB.set_yticks(np.arange(len(order)), lcx.drop_duplicates("label").set_index("label").label_name.loc[order])
axB.set_ylim(len(order) - 0.5, -0.5)
axB.tick_params(axis="y", length=0)
axB.spines["left"].set_visible(False)
U.ticks(axB, "x", 5)
axB.set_xlabel(fs.LABEL["contribution"])
hB = [Patch(fc=SIZE_SHADE[j], ec="none", label=fs.fmt_int(s) + (" cells" if j == len(SIZES) - 1 else "")) for j, s in enumerate(SIZES)]
U.key_line(page, RE, Y1 + 1.7, hB, ha="right", handlelength=0.7, columnspacing=0.9)     # one line beside the title, as in Figure 6B/E/F
src["B"] = pd.DataFrame(rowsB)

# ---------------------------------------------------------------- band 2: lung, five references
band(Y_BL, "lung")

# C: original -> matched composition, accuracy and macro recall
page.head("C", M, Y2, "Accuracy and macro recall by composition")
CW = 25.0
CX = [M + 9.3, M + 9.3 + CW + 13.5 + 9.3]
C_XLIM = (-0.34, 1.34)
C_STEP = 0.75 / (CW / (C_XLIM[1] - C_XLIM[0]))            # 0.75 mm between neighbouring references
dodge = (np.arange(len(REFS)) - (len(REFS) - 1) / 2) * C_STEP
rowsC = []
for n, k in enumerate(STAT):
    ax = page.ax(CX[n], YC, CW, H2)
    facet(ax, STAT[k])
    fs.light_grid(ax, "y")
    ends = []
    for j, r in enumerate(REFS):
        col = fs.LUNG_REF_COLOR[r]
        v, lo, hi = (100 * t[k].loc[r].values for t in (score, score_lo, score_hi))
        x = np.array([0.0, 1.0]) + dodge[j]
        ax.plot(x, v, color=col, lw=fs.LW["data"], zorder=2.5)
        for q, comp in enumerate(COMPS):
            fs.level_marker(ax, x[q], v[q], col, lo=lo[q], hi=hi[q], orient="v", size=MS if comp == "native" else MS_ALT, lw=0.55, zorder=3)
            rowsC.append({"statistic": STAT_LOW[k], "reference": r, "label_origin": ORIGIN[r], "composition": COMP_SHORT[comp].lower(),
                          "value_percent": v[q], "ci95_low": lo[q], "ci95_high": hi[q], "query_donors": lung_n["donors"], "query_cells": lung_n["cells"]})
        ends.append((v[1], rname(r), col))
    lo_, hi_ = 100 * score_lo[k].values.min(), 100 * score_hi[k].values.max()
    ax.set_ylim(*ylim_from(lo_, hi_, 0.04 * (hi_ - lo_)))
    U.ticks(ax, "y", 5)
    ax.set_xticks([0, 1], [COMP_SHORT[c] for c in COMPS])
    ax.set_xlim(*C_XLIM)
    ax.set_ylabel(fs.LABEL["accuracy" if k == "donor_equal_accuracy" else "macro_recall"])
    U.end_labels(page, ax, ends, sep_mm=2.35, lead_mm=1.0)
src["C"] = pd.DataFrame(rowsC)

# D: difference between the two references of each pair (original upper sub-row, matched lower sub-row)
page.head("D", X2, Y2, "Difference between references of each pair")
DW, DGAP = 25.5, 2.5
DX = [RE - 2 * DW - DGAP, RE - DW]
yy = np.arange(len(PAIRS))
rowsD = []
for n, k in enumerate(STAT):
    ax = page.ax(DX[n], YC, DW, H2)
    facet(ax, STAT[k])
    for i in np.where(FLIP[k])[0]:
        fs.flag_rows(ax, i - 0.5, i + 0.5)
    fs.zero_line(ax, "v")
    fs.light_grid(ax, "x")
    lo_all, hi_all = [], []
    for comp, dy in (("native", -0.19), ("matched", 0.19)):
        d = pcw[comp]
        for i, (a, b) in enumerate(PAIRS):
            v, lo, hi = (100 * d[f"diff_{k}{t}"].values[i] for t in ("_A_minus_B", "_ci95_low", "_ci95_high"))
            ex = U.excl0(lo, hi)
            fs.interval_marker(ax, v, i + dy, lo, hi, INK, orient="h", excludes_zero=ex, size=MS - 0.3 if comp == "native" else (MS - 0.3) * fs.PAIR_SCALE, lw=0.7)
            lo_all.append(lo)
            hi_all.append(hi)
            rowsD.append({"statistic": STAT_LOW[k], "reference_first": a, "reference_second": b, "composition": COMP_SHORT[comp].lower(),
                          "difference_first_minus_second_pp": v, "ci95_low": lo, "ci95_high": hi, "interval_excludes_0": ex,
                          "order_differs_between_compositions": bool(FLIP[k][i])})
    ax.set_ylim(len(PAIRS) - 0.5, -0.5)
    ax.set_yticks(yy, [f"{rname(a)} {ENDASH} {rname(b)}" for a, b in PAIRS] if n == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(min(lo_all) - 1.0, max(hi_all) + 1.0)
    U.ticks(ax, "x", 5 if k == "donor_equal_accuracy" else 10)
x_label(DX[0], RE, YC + H2 + 4.6, fs.diff_label())
src["D"] = pd.DataFrame(rowsD)

# E: encoder minus expression (arm P), by reference; macro recall and accuracy; original and matched composition
page.head("E", M, Y3, "Encoder minus expression, by reference")
hE = fs.h_pair("cond_original", "cond_matched", line=False)
U.key_line(page, 66.0, Y3 + 1.75, hE)
EX0 = M + 17.5
EGAP = 3.0
EW = (RE - EX0 - 3 * EGAP) / 4
EPS = ["macro_recall", "donor_equal_accuracy"]
sel = CON.xs("expr_P", level="arm_b")
e_lo = 100 * sel.ci95_low.min()
e_hi = 100 * sel.ci95_high.max()
E_XLIM = (np.floor(e_lo) - 0.6, np.ceil(e_hi) + 1.0)          # one scale for both endpoints and all encoders
rowsE, drawnE = [], []
for ri, ep in enumerate(EPS):
    ytop = YE1 if ri == 0 else YE2
    for ci, e in enumerate(ENC):
        ax = page.ax(EX0 + ci * (EW + EGAP), ytop, EW, HE)
        if ri == 0:
            facet(ax, fs.name(e))
        fs.zero_line(ax, "v")
        fs.light_grid(ax, "x")
        for j, r in enumerate(REFS):
            col = fs.LUNG_REF_COLOR[r]
            for comp, dy in (("native", -0.2), ("matched", 0.2)):
                row = CON.loc[(e, "expr_P", r, comp, ep)]
                v, lo, hi = 100 * row.difference, 100 * row.ci95_low, 100 * row.ci95_high
                ex = row.status != "includes_0"
                fs.interval_marker(ax, v, j + dy, lo, hi, col, orient="h", excludes_zero=ex, size=MS + 0.2 if comp == "native" else (MS + 0.2) * fs.PAIR_SCALE, lw=0.9)
                drawnE.append((e, r, comp, ep, v, lo, hi, ex))
        ax.set_ylim(len(REFS) - 0.5, -0.5)
        ax.set_yticks(range(len(REFS)), [rname(r) for r in REFS] if ci == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(*E_XLIM)
        U.ticks(ax, "x", 5)
    x_label(EX0, RE, ytop + HE + 4.3, fs.diff_label(ep if ep == "macro_recall" else "accuracy"))
# number check: every drawn G1 value equals contrasts_long (x 100)
worst_drawn = 0.0
for e, r, comp, ep, v, lo, hi, ex in drawnE:
    row = CON.loc[(e, "expr_P", r, comp, ep)]
    worst_drawn = max(worst_drawn, abs(v - 100 * row.difference), abs(lo - 100 * row.ci95_low), abs(hi - 100 * row.ci95_high))
    assert ex == U.excl0(row.ci95_low, row.ci95_high)
ck.same("E: values drawn (4 encoders x 5 references x 2 compositions x 2 endpoints, arm P)", len(drawnE), 80)
ck.num("E: max |drawn value or interval end - contrasts_long x 100| [percentage points]", worst_drawn, 0, 1e-9)
ck.info("E: one x scale for both endpoints, %.1f to %.1f percentage points (all intervals of arm P inside: %.2f to %.2f)" % (E_XLIM + (e_lo, e_hi)))
for b in ("expr_P", "expr_S"):
    for ep in EPS:
        for comp in COMPS:
            for e in ENC:
                for r in REFS:
                    row = CON.loc[(e, b, r, comp, ep)]
                    rowsE.append({"arm_minus": "Expression P (published baseline, 1,000 genes)" if b == "expr_P" else "Expression S (5,000 genes + 50 PCs)",
                                  "drawn": b == "expr_P", "endpoint": "macro recall" if ep == "macro_recall" else "donor-equal accuracy",
                                  "composition": COMP_SHORT[comp].lower(), "encoder": fs.name(e), "reference": r, "label_origin": row.label_origin,
                                  "encoder_value_pct": 100 * row.value_a, "expression_value_pct": 100 * row.value_b,
                                  "difference_pp": 100 * row.difference, "ci95_low_pp": 100 * row.ci95_low, "ci95_high_pp": 100 * row.ci95_high,
                                  "status": row.status, "query_donors": g1_n["donors"], "query_cells": g1_n["cells"]})
src["E"] = pd.DataFrame(rowsE)

# F: spread across the five references, primary / redrawn / larger panels (original upper, matched lower sub-row)
page.head("F", M, Y4, "Spread with redrawn and larger panels")
FX0, FW, FGAP = M + 16.0, 17.6, 1.6
FROWS = ["Primary panels", "Redrawn panels", "Larger panels"]
ymaxF = 100 * max(redraw.spread.max(), cap.spread_ci95_high.max(), spread.ci95_high.max())
rowsF = []
for n, k in enumerate(STAT):
    ax = page.ax(FX0 + n * (FW + FGAP), YG, FW, H4)
    facet(ax, STAT[k])
    fs.light_grid(ax, "x")
    for comp, dy in (("native", -0.2), ("matched", 0.2)):
        size = MS if comp == "native" else MS_ALT
        pv, plo, phi = (100 * spread.loc[(k, comp), c] for c in ("value", "ci95_low", "ci95_high"))
        fs.level_marker(ax, pv, 0 + dy, INK, lo=plo, hi=phi, orient="h", size=size, lw=0.8)
        rowsF.append({"statistic": STAT_LOW[k], "composition": COMP_SHORT[comp].lower(), "series": "primary panels", "draw": "primary",
                      "spread_pp": pv, "ci95_low": plo, "ci95_high": phi})
        d = redraw[(redraw.statistic == k) & (redraw.composition == comp)].sort_values("draw")
        v = 100 * d.spread.values
        fs.units(ax, 1 + dy, v, AXC, orient="h", width=0.09, seed=8 + n + (2 if comp == "matched" else 0), size=1.5, alpha=0.4)
        fs.mean_marker(ax, v.mean(), 1 + dy, INK, orient="h", size=(MS + 0.6) * (1 if comp == "native" else fs.PAIR_SCALE), halo=0.5)
        rowsF += [{"statistic": STAT_LOW[k], "composition": COMP_SHORT[comp].lower(), "series": "redrawn panels", "draw": dr, "spread_pp": 100 * s_}
                  for dr, s_ in zip(d.draw, d.spread)]
        rowsF.append({"statistic": STAT_LOW[k], "composition": COMP_SHORT[comp].lower(), "series": "mean of redrawn panels", "draw": f"{len(d)} draws",
                      "spread_pp": v.mean()})
        if comp == "native":
            cv, clo, chi = (100 * cap_capped.loc[k, c] for c in ("spread", "spread_ci95_low", "spread_ci95_high"))
            fs.level_marker(ax, cv, 2 + dy, INK, lo=clo, hi=chi, orient="h", size=size, lw=0.8)
            rowsF.append({"statistic": STAT_LOW[k], "composition": "original", "series": "larger panels", "draw": "cap2000",
                          "spread_pp": cv, "ci95_low": clo, "ci95_high": chi})
    ax.set_ylim(2.5, -0.5)
    ax.set_yticks(range(3), FROWS if n == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, np.ceil(ymaxF / 5) * 5)
    U.ticks(ax, "x", 10)
x_label(FX0, FX0 + 2 * FW + FGAP, YG + H4 + 4.4, "Spread across references\n[percentage points]")
src["F"] = pd.DataFrame(rowsF)

# G: recall per query label (viridis, number in every cell); H: cells per label (count map)
GX_HEAD = 58.5
GCW, GGAP = 4.55, 1.6
GX0 = GX_HEAD + 15.8
page.head("G", GX_HEAD, Y4, "Recall per query label")
H_CWS, H_GAP = (5.5, 6.9, 8.9), 1.3
HX0 = RE - (5 * H_CWS[0] + H_CWS[1] + H_CWS[2] + 2 * H_GAP)
page.head("H", HX0 - 4.5, Y4, "Cells per label in panels and query")


def heat_frame(ax, ncol):
    ax.set_xlim(-0.5, ncol - 0.5)
    ax.set_ylim(len(LABELS) - 0.5, -0.5)
    ax.tick_params(length=0)
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


def ref_columns(ax):
    """reference colour under each column and the short reference name (slanted)"""
    for j, r in enumerate(REFS):
        ax.plot(j, len(LABELS) - 0.5 + 1.35 / CELL_H, marker="o", ms=MS, mfc=fs.LUNG_REF_COLOR[r], mec=fs.LUNG_REF_COLOR[r], clip_on=False, zorder=5, ls="none")
    ax.set_xticks(range(len(REFS)), [rname(r) for r in REFS], rotation=40, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=8.0)


norm_g = Normalize(0, 100)
rowsG = []
for n, comp in enumerate(COMPS):
    ax = page.ax(GX0 + n * (5 * GCW + GGAP), YG, 5 * GCW, H4)
    facet(ax, COMP_SHORT[comp])
    Mx = 100 * recall[comp].values
    for i in range(len(LABELS)):
        for j in range(len(REFS)):
            fs.level_cell(ax, j, i, Mx[i, j], norm_g, digits=0)
            rowsG.append({"composition": COMP_SHORT[comp].lower(), "reference": REFS[j], "label": LABELS[i], "recall_percent": Mx[i, j]})
    heat_frame(ax, len(REFS))
    ref_columns(ax)
    if n == 0:
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.tick_params(axis="y", pad=1.5)
src["G"] = pd.DataFrame(rowsG)

h_cols = [(f"{r} (original composition)", counts["native"][r].values) for r in REFS]
h_cols += [("matched composition (identical in all five references)", counts["matched"][REFS[0]].values), ("query", support.loc[LABELS].astype(int).values)]
g_all = np.concatenate([v for _, v in h_cols]).astype(float)
norm_h = fs.count_norm(g_all.min(), g_all.max())
blocks = [(5, H_CWS[0], counts["native"][REFS].values), (1, H_CWS[1], counts["matched"][[REFS[0]]].values), (1, H_CWS[2], support.loc[LABELS].values[:, None])]
x = HX0
for bi, (ncol, cw, Mx) in enumerate(blocks):
    ax = page.ax(x, YG, ncol * cw, H4)
    for i in range(len(LABELS)):
        for j in range(ncol):
            fs.level_cell(ax, j, i, float(Mx[i, j]), norm_h, cmap=fs.COUNT_CMAP, text=fs.fmt_int(Mx[i, j]))
    heat_frame(ax, ncol)
    if bi == 0:
        facet(ax, COMP_SHORT["native"])
        ref_columns(ax)
    else:
        ax.set_xticks([0], [COMP_SHORT["matched"] if bi == 1 else "Query"], rotation=40, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", pad=2.0)
    x += ncol * cw + H_GAP
src["H"] = pd.concat([pd.DataFrame({"column": nm, "label": LABELS, "cells": v}) for nm, v in h_cols], ignore_index=True)

# colour bars under the heat maps (range on the bar)
caxG = page.ax(GX0, Y_CB, 5 * GCW, 1.3)
cbG = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm_g, cmap=fs.SEQ_CMAP), cax=caxG, orientation="horizontal")
cbG.set_ticks([0, 50, 100])
caxG.text(1.04, 0.5, "Recall [%]", transform=caxG.transAxes, ha="left", va="center", fontsize=fs.FS["label"])
CBW_H = 25.0
caxH = page.ax(HX0, Y_CB, CBW_H, 1.3)
cbH = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm_h, cmap=fs.COUNT_CMAP), cax=caxH, orientation="horizontal")
gticks = [t for t in (10, 100, 1000, 10000) if g_all.min() <= t <= g_all.max()]
cbH.set_ticks(gticks)
cbH.set_ticklabels([fs.fmt_int(t) for t in gticks])
cbH.ax.xaxis.set_minor_locator(NullLocator())
caxH.text(1.04, 0.5, fs.LABEL["cells"], transform=caxH.transAxes, ha="left", va="center", fontsize=fs.FS["label"])
for cb in (cbG, cbH):
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(length=1.5, width=0.35, pad=1.2, labelsize=fs.FS["tick"])

# ============================================================================= numbers for the caption notes (printed, checked)
ck.info(f"A/B: blood query n = {blood_n['donors']} donors, {blood_n['cells']:,} cells in {blood_n['labels']} shared labels")
ck.info(f"C/D/F/G/H: lung query (B2) n = {lung_n['donors']} donors, {lung_n['cells']:,} cells, {len(LABELS)} labels; "
        f"each primary panel {panel_n['cells']:,} cells from {panel_n['donors']} donors")
ck.info(f"E: lung query (G1) n = {g1_n['donors']} donors, {g1_n['cells']:,} cells")
ck.info(f"F: {N_DRAW} redraws; larger panels {plc.cells.min():,}-{plc.cells.max():,} training cells")
ck.info(f"H: count range {int(g_all.min())}-{int(g_all.max()):,}")
for (b, ep), n in DIRCH.items():
    ck.info(f"E: direction changes against {b}, {ep}: {n} of 80")
NOTES = FIG + "/final/caption_notes/Figure8.md"
notes = open(NOTES).read() if os.path.exists(NOTES) else ""
if notes:
    for s in [fs.fmt_n(blood_n["donors"], "donors"), fs.fmt_n(lung_n["donors"], "donors"), fs.fmt_n(g1_n["donors"], "donors"),
              f"{lung_n['cells']:,} cells", f"{g1_n['cells']:,} cells", f"{blood_n['cells']:,} cells",
              f"{DIRCH[('expr_P', 'macro_recall')]} of 80", f"{DIRCH[('expr_P', 'donor_equal_accuracy')]} of 80",
              f"{DIRCH[('expr_S', 'donor_equal_accuracy')]} of 80", f"{plc.cells.min():,}", f"{N_DRAW} redraws"]:
        ck.same(f"caption notes state '{s}'", s in notes, True)
    for e, r, comp, ep, v, lo, hi, ex in drawnE:
        if comp == "native" and ep == "macro_recall":
            s_ = f"{fs.fmt_signed(v)} ({fs.fmt_signed(lo)} to {fs.fmt_signed(hi)})"
            ck.same(f"caption notes state E {e} {rname(r)} original macro recall '{s_}'", s_ in notes, True)
else:
    ck.info("caption notes not found; string checks skipped")

# ============================================================================= save
for letter, df in sorted(src.items()):
    df.to_csv(SRC + f"Figure8{letter}.tsv", sep="\t", index=False)
    print("source data", f"Figure8{letter}.tsv", len(df), "rows")
for f in sorted(os.listdir(SRC)):                         # remove source data of panel letters that are no longer drawn
    stem = f[:-4] if f.endswith(".tsv") else ""
    if stem.startswith("Figure8") and stem[len("Figure8"):] not in src:
        os.remove(SRC + f)
        print("removed stale source data", f)
rep = U.save(page, FIG + "/final/Figure8", ck)
bad = ck.finish(LOGS + "fig8_final_checks.txt")
print("saved final/Figure8.{pdf,png}; page %.1f x %.1f mm; check mismatches: %d; audit errors: %d; warnings: %d"
      % (page.W, page.H, bad, len(rep["errors"]), len(rep["warnings"])))
print("font:", matplotlib.font_manager.findfont("Liberation Sans"))
if rep["errors"]:
    raise SystemExit("audit errors: " + "; ".join(rep["errors"]))
