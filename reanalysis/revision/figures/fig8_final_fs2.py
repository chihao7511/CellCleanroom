#!/usr/bin/env python
"""Figure 8 (final art): effect of the choice of reference dataset (reviewer comment R2.7).

Drawn only from existing result tables; no model is fitted and no result file is changed.
Every plotted number is read from a file. The numbers under EXPECTED are used only to compare the files
with the manuscript text (logs/fig8_final_checks.tsv); they are never plotted.

Run on the server:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 <venv>/bin/python -B scripts/fig8_final.py
Writes final/Figure8.{pdf,png} and final/source_data/Figure8{A..G}.tsv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle2 as fs  # noqa: E402

fs.apply()

FIG = HERE.parent                                   # .../revision/figures_v1
B2 = FIG.parent / "B2_lung_reference_transfer" / "results"
OLD = FIG / "source_old" / "reference_composition_figure_v1"
XWALK = FIG / "source_old" / "reference_extension_v1" / "frozen" / "hiha_crosswalk.csv"
FINAL = FIG / "final"
SRC = FINAL / "source_data"
LOGS = FIG / "logs"
for d in (FINAL, SRC, LOGS):
    d.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- encodings (colours only from figstyle2)
INK, AXIS, FAINT, BAND, ZERO = (fs.NEUTRAL[k] for k in ("ink", "axis", "faint", "band", "zero"))
ORIGIN_MARKER = {"manual": "o", "transferred": "^"}          # expert-curated vs transferred by the atlas
BLOOD_NAME = {"aida_v2": "AIDA", "onek1k": "OneK1K"}         # file key -> key of fs.BLOOD_REF_COLOR
COMP_LABEL = {"native": "Original composition", "matched": "Matched composition"}
COMP_SHORT = {"native": "Original", "matched": "Matched"}
SIZE_SHADE = [FAINT, ZERO, INK]                              # three reference sizes, light to dark (neutral greys)
COUNT_CMAP = LinearSegmentedColormap.from_list("neutral_counts", ["#FFFFFF", FAINT, AXIS, INK])
KEY_BG = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)   # hides the grid behind a key; no visible box
D_BAND = fs.NEUTRAL["grid"]                                   # band behind pairs whose order differs (darker than "band", for print)
MS = 3.4                                                     # marker size of every estimate
MINUS, ENDASH = "−", "–"

# ----------------------------------------------------------------------------- numbers quoted in the text (checks only)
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
CHECKS = []


def check(item, value, source, recomputed=None):
    exp = EXPECTED.get(item)
    CHECKS.append({"item": item, "value_from_file": round(float(value), 4), "expected_from_text": exp,
                   "matches_text": "" if exp is None else bool(abs(round(float(value), 2) - exp) < 1e-9),
                   "recomputed": "" if recomputed is None else round(float(recomputed), 4),
                   "recomputed_agrees": "" if recomputed is None else bool(abs(float(recomputed) - float(value)) < 5e-5),
                   "source": source})


def short_ref(name):
    return name.split("_")[0]


def short_cl(name):
    s = name
    for a, b in [(" thymus-derived", ""), ("-positive, alpha-beta", "+"), ("-positive", "+"), ("-negative, ", MINUS + " "),
                 ("-low, ", "low "), ("-bright", "bright"), (", human", ""), ("natural killer", "NK")]:
        s = s.replace(a, b)
    return s[0].upper() + s[1:] if s[0].islower() else s


# ============================================================================= load: blood, two references
pe = pd.read_csv(OLD / "paired_effects.csv")
lc = pd.read_csv(OLD / "label_contributions.csv")
op = pd.read_csv(OLD / "original_points.csv")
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

# ============================================================================= load: lung, five references
ml = pd.read_csv(B2 / "scores" / "metrics_long.tsv", sep="\t")
ml = ml[(ml.label_set == "L8") & (~ml.small_3_donor.astype(bool)) & ml.target.str.startswith("query:")]
REFS = list(dict.fromkeys(ml.reference))
assert set(REFS) == set(fs.LUNG_REF_COLOR) and len(REFS) == 5, REFS
assert len({short_ref(r) for r in REFS}) == 5
ORIGIN = ml.drop_duplicates("reference").set_index("reference").label_origin.to_dict()
assert ml.donors.nunique() == 1 and ml.cells.nunique() == 1
lung_n = {"donors": int(ml.donors.iloc[0]), "cells": int(ml.cells.iloc[0])}
check("lung query cells", lung_n["cells"], "metrics_long.tsv:cells")
check("lung query donors", lung_n["donors"], "metrics_long.tsv:donors")


def metric(name):
    d = ml[ml.metric == name]
    return d.pivot(index="reference", columns="composition", values="value").loc[REFS, ["native", "matched"]]


STAT = {"donor_equal_accuracy": "Accuracy", "macro_recall": "Macro recall"}
STAT_LOW = {"donor_equal_accuracy": "accuracy", "macro_recall": "macro recall"}
score = {k: metric(k) for k in STAT}
score_lo = {k: metric(k + "_ci95_low") for k in STAT}
score_hi = {k: metric(k + "_ci95_high") for k in STAT}
check("lung accuracy Misharin_Budinger_2018, original [%]", 100 * score["donor_equal_accuracy"].loc["Misharin_Budinger_2018", "native"], "metrics_long.tsv")
check("lung macro recall Misharin_Budinger_2018, original [%]", 100 * score["macro_recall"].loc["Misharin_Budinger_2018", "native"], "metrics_long.tsv")
check("lung accuracy Lafyatis_Rojas_2019, matched [%]", 100 * score["donor_equal_accuracy"].loc["Lafyatis_Rojas_2019", "matched"], "metrics_long.tsv")
check("lung macro recall Schiller_2021, matched [%]", 100 * score["macro_recall"].loc["Schiller_2021", "matched"], "metrics_long.tsv")

tm = pd.read_csv(B2 / "scores" / "transfer_matrix_long.tsv", sep="\t")
tm = tm[(tm.label_set == "L8") & (tm.target_role == "fixed_query")].set_index("training_reference").loc[REFS]
for k in STAT:
    assert np.allclose(tm[k].values, score[k]["native"].values, atol=1e-9), "transfer matrix != metrics_long"

cs = pd.read_csv(B2 / "scores" / "collection_summaries.tsv", sep="\t")
cs = cs[(cs.label_set == "L8") & (cs.collection == "primary_R-mixed-5") & (cs.reference_subset == "all_references")]
spread = cs[cs.summary == "spread_max_minus_min"].set_index(["statistic", "composition"])
flips = cs[cs.summary == "pairs_changing_order"].set_index("statistic")
for k in STAT:
    for comp in ("native", "matched"):
        check(f"lung spread {STAT_LOW[k]}, {COMP_SHORT[comp].lower()} [points]", 100 * spread.loc[(k, comp), "value"],
              "collection_summaries.tsv:spread_max_minus_min", recomputed=100 * (score[k][comp].max() - score[k][comp].min()))

pc = pd.read_csv(B2 / "scores" / "pairwise_contrasts.tsv", sep="\t")
pc = pc[(pc.label_set == "L8") & pc.reference_A.isin(REFS) & pc.reference_B.isin(REFS)]
PAIRS = list(zip(pc[pc.composition == "native"].reference_A, pc[pc.composition == "native"].reference_B))
assert len(PAIRS) == 10
pcw = {comp: pc[pc.composition == comp].set_index(["reference_A", "reference_B"]).loc[PAIRS] for comp in ("native", "matched")}
FLIP = {}
for k in STAT:
    col = f"diff_{k}_A_minus_B"
    flip = np.sign(pcw["native"][col].values) != np.sign(pcw["matched"][col].values)
    FLIP[k] = flip
    listed = {tuple(p.split("|")) for p in flips.loc[k, "detail"].split("flipped: ")[1].split("; ")}
    assert listed == {p for p, f in zip(PAIRS, flip) if f}, "flipped pairs differ from collection_summaries"
    check(f"lung pairs changing order, {STAT_LOW[k]} [of 10]", flips.loc[k, "value"], "collection_summaries.tsv:pairs_changing_order",
          recomputed=int(flip.sum()))

sp = pd.read_csv(B2 / "robustness_A1" / "A1ab_spread.tsv", sep="\t")
redraw = sp[(sp.analysis == "A1a_cell_redraw") & sp.varied.str.startswith("all five")]
redraw_sum = sp[(sp.analysis == "A1a_cell_redraw") & (sp.varied == "SUMMARY")].set_index(["statistic", "composition"])
cap = pd.read_csv(B2 / "robustness_A1" / "A1c_capped_vs_primary.tsv", sep="\t")
cap_primary = cap[cap.panels.str.startswith("primary")].set_index("statistic")
cap_capped = cap[cap.panels.str.startswith("capped")].set_index("statistic")
dm = pd.read_csv(B2 / "robustness_A1" / "A1_draw_metrics.tsv", sep="\t")
dmc = dm[dm.analysis.str.startswith("A1c")].set_index("reference").loc[REFS]
pl = pd.read_csv(B2 / "robustness_A1" / "A1_panel_label_counts.tsv", sep="\t")
plc = pl[pl.analysis.str.startswith("A1c")].set_index("reference").loc[REFS]
plp = pl[pl.analysis == "primary_replication"]
assert plp.cells.nunique() == 1 and plp.donors.nunique() == 1
panel_n = {"cells": int(plp.cells.iloc[0]), "donors": int(plp.donors.iloc[0])}
N_DRAW = int(redraw.draw.nunique())
for k in STAT:
    check(f"lung larger-panel spread, {STAT_LOW[k]} [points]", 100 * cap_capped.loc[k, "spread"], "A1c_capped_vs_primary.tsv:spread",
          recomputed=100 * (dmc[k].max() - dmc[k].min()))
    assert np.isclose(cap_primary.loc[k, "spread"], spread.loc[(k, "native"), "value"], atol=1e-9)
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

# per-label recall (panel F), checked against the confusion counts
rec = ml[ml.metric == "per_label_recall"]
support = ml[ml.metric == "per_label_support"].groupby("label").value.first().sort_values(ascending=False)
LABELS = list(support.index)
assert len(LABELS) == 8 and int(support.sum()) == lung_n["cells"]
recall = {comp: rec[rec.composition == comp].pivot(index="label", columns="reference", values="value").loc[LABELS, REFS]
          for comp in ("native", "matched")}
cf = pd.read_csv(B2 / "scores" / "confusion_long.tsv", sep="\t")
cf = cf[(cf.label_set == "L8") & cf.reference.isin(REFS)]
worst = 0.0
for comp in ("native", "matched"):
    c = cf[cf.composition == comp]
    tot = c.groupby(["reference", "true_label"])["count"].sum()
    dia = c[c.true_label == c.predicted_label].groupby(["reference", "true_label"])["count"].sum().reindex(tot.index, fill_value=0)
    r2 = (dia / tot).unstack("reference").loc[LABELS, REFS]
    worst = max(worst, float(np.abs(r2.values - recall[comp].values).max()))
    assert (tot.unstack("reference").loc[LABELS, REFS].values == support.loc[LABELS].values[:, None]).all(), "query support != confusion row sums"
CHECKS.append({"item": "panel F: largest |recall from confusion_long - per_label_recall in metrics_long|", "value_from_file": worst,
               "expected_from_text": "", "matches_text": "", "recomputed": "", "recomputed_agrees": bool(worst < 1e-9),
               "source": "confusion_long.tsv vs metrics_long.tsv"})

# training label counts (panel G), checked against metrics_long
counts = {}
for comp in ("native", "matched"):
    d = plp[plp.composition == comp].set_index("reference").loc[REFS]
    counts[comp] = d[["n_" + lab for lab in LABELS]].rename(columns=lambda c: c[2:]).T.astype(int)
    tr = ml[(ml.metric == "training_cells_of_label") & (ml.composition == comp)].pivot(index="label", columns="reference", values="value").loc[LABELS, REFS]
    assert (tr.values == counts[comp].values).all(), "panel label counts != metrics_long training_cells_of_label"
assert (counts["matched"].nunique(axis=1) == 1).all(), "matched panels do not have identical label counts"
assert (counts["native"].sum() == panel_n["cells"]).all() and (counts["matched"].sum() == panel_n["cells"]).all()
check("lung training fibroblasts, Misharin_Budinger_2018 original panel [cells]", counts["native"].loc["Fibroblasts", "Misharin_Budinger_2018"],
      "A1_panel_label_counts.tsv:n_Fibroblasts", recomputed=None)

# ============================================================================= source data (exactly the values drawn)
a_left = opx[["size", "composition", "reference", "accuracy_percent"]].rename(columns={"size": "reference_size_cells", "accuracy_percent": "value"})
a_left["reference"] = a_left.reference.map(BLOOD_NAME)
a_left.insert(0, "subpanel", "left: accuracy [%]")
a_right = pd.concat([pd.DataFrame({"subpanel": "right: accuracy difference AIDA - OneK1K [percentage points]", "reference_size_cells": SIZES,
                                   "composition": comp, "reference": "AIDA - OneK1K", "value": pex[f"{comp}_pp"].values,
                                   "ci95_low": pex[f"{comp}_low_pp"].values, "ci95_high": pex[f"{comp}_high_pp"].values})
                     for comp in ("native", "matched")])
srcA = pd.concat([a_left, a_right], ignore_index=True)
srcA["composition"] = srcA.composition.map(COMP_SHORT).str.lower()
srcA["query_donors"] = blood_n["donors"]
srcB = lcx[["label", "label_name", "size", "contribution_pp", "cells", "donors"]].rename(
    columns={"size": "reference_size_cells", "contribution_pp": "contribution_to_change_matched_minus_original_pp", "cells": "query_cells",
             "donors": "query_donors"})
srcC = pd.concat([pd.DataFrame({"statistic": STAT_LOW[k], "reference": rname, "label_origin": ORIGIN[rname],
                                "composition": COMP_SHORT[comp].lower(), "value_percent": 100 * score[k].loc[rname, comp],
                                "ci95_low": 100 * score_lo[k].loc[rname, comp], "ci95_high": 100 * score_hi[k].loc[rname, comp],
                                "query_donors": lung_n["donors"]}, index=[0])
                  for k in STAT for rname in REFS for comp in ("native", "matched")], ignore_index=True)
srcD = pd.concat([pd.DataFrame({"statistic": STAT_LOW[k], "reference_first": [p[0] for p in PAIRS], "reference_second": [p[1] for p in PAIRS],
                                "composition": COMP_SHORT[comp].lower(),
                                "difference_first_minus_second_pp": 100 * pcw[comp][f"diff_{k}_A_minus_B"].values,
                                "ci95_low": 100 * pcw[comp][f"diff_{k}_ci95_low"].values,
                                "ci95_high": 100 * pcw[comp][f"diff_{k}_ci95_high"].values,
                                "order_differs_between_compositions": FLIP[k]})
                  for k in STAT for comp in ("native", "matched")], ignore_index=True)
e_rows = []
for k in STAT:
    for comp in ("native", "matched"):
        d = redraw[(redraw.statistic == k) & (redraw.composition == comp)].sort_values("draw")
        e_rows += [{"statistic": STAT_LOW[k], "composition": COMP_SHORT[comp].lower(), "series": "redrawn panels", "draw": dr,
                    "spread_pp": 100 * v} for dr, v in zip(d.draw, d.spread)]
        e_rows.append({"statistic": STAT_LOW[k], "composition": COMP_SHORT[comp].lower(), "series": "mean of redrawn panels",
                       "draw": f"{len(d)} draws", "spread_pp": 100 * d.spread.mean()})
        e_rows.append({"statistic": STAT_LOW[k], "composition": COMP_SHORT[comp].lower(), "series": "primary panels", "draw": "primary",
                       "spread_pp": 100 * spread.loc[(k, comp), "value"], "ci95_low": 100 * spread.loc[(k, comp), "ci95_low"],
                       "ci95_high": 100 * spread.loc[(k, comp), "ci95_high"]})
    e_rows.append({"statistic": STAT_LOW[k], "composition": "original", "series": "larger panels", "draw": "cap2000",
                   "spread_pp": 100 * cap_capped.loc[k, "spread"], "ci95_low": 100 * cap_capped.loc[k, "spread_ci95_low"],
                   "ci95_high": 100 * cap_capped.loc[k, "spread_ci95_high"]})
srcE = pd.DataFrame(e_rows)
srcF = pd.concat([(100 * recall[comp]).stack().rename("recall_percent").reset_index().assign(composition=COMP_SHORT[comp].lower())
                  for comp in ("native", "matched")], ignore_index=True)[["composition", "reference", "label", "recall_percent"]]
g_cols = [(f"{r} (original composition)", counts["native"][r]) for r in REFS]
g_cols += [("matched composition (identical in all five references)", counts["matched"][REFS[0]]), ("query", support.loc[LABELS].astype(int))]
srcG = pd.concat([pd.DataFrame({"column": nm, "label": LABELS, "cells": v.loc[LABELS].values}) for nm, v in g_cols], ignore_index=True)
for letter, df in zip("ABCDEFG", (srcA, srcB, srcC, srcD, srcE, srcF, srcG)):
    df.to_csv(SRC / f"Figure8{letter}.tsv", sep="\t", index=False)

# ============================================================================= figure: explicit grid in mm
W = float(fs.WIDTH_MM)
M = 3.5                                   # outer margin
R_EDGE = W - M                            # right edge shared by B, D and G
X_AX = 14.0                               # left edge shared by the first axes of A, C and E
STRIP_H = 4.6
HEAD = 6.6                                # panel letter/title line to top of the axes, the same in every row
Y_STRIP1 = M
Y_ROW1 = Y_STRIP1 + STRIP_H + 2.6         # top of the letter/title line of row 1
H1 = 33.0
Y_STRIP2 = Y_ROW1 + HEAD + H1 + 11.5
Y_LEG = Y_STRIP2 + STRIP_H + 3.0          # centre line of the lung reference legend
Y_ROW2 = Y_LEG + 3.6
H2 = 37.0
Y_ROW3 = Y_ROW2 + HEAD + H2 + 15.5
CELL_H = 4.0
H3 = CELL_H * 8
H_MM = Y_ROW3 + HEAD + H3 + 17.5 + M

fig = fs.figure(H_MM)


def axmm(x, y, w, h):
    """axes from its top-left corner, in mm from the top-left corner of the page"""
    return fig.add_axes([x / W, 1 - (y + h) / H_MM, w / W, h / H_MM])


def tmm(x, y, s, **kw):
    return fig.text(x / W, 1 - y / H_MM, s, **kw)


def panel_head(letter, x, y, title):
    """panel letter at the top-left corner of the panel slot and the neutral panel title on the same line"""
    fs.panel_label(fig, letter, x / W, 1 - y / H_MM)
    tmm(x + 4.8, y + 2.55, title, fontsize=fs.FS["title"], ha="left", va="baseline")


def band_strip(y, cohort, lead, desc):
    ax = axmm(M, y, W - 2 * M, STRIP_H)
    ax.axis("off")
    fs.cohort_strip(ax, cohort, text=lead, height=1.0, pad=-1.0)
    fig.canvas.draw()
    x1 = ax.transAxes.inverted().transform((ax.texts[-1].get_window_extent().x1, 0))[0]
    ax.text(x1 + 0.014, 0.5, desc, transform=ax.transAxes, va="center", ha="left", fontsize=fs.FS["strip"])


def sub_title(ax, text, loc="left"):
    ax.set_title(text, fontsize=fs.FS["label"], pad=2.5, loc=loc)


def text_width_mm(artists):
    fig.canvas.draw()
    return max(t.get_window_extent().width for t in artists) / fig.dpi * 25.4


def spread_out(values, gap):
    """push label positions apart to at least `gap`, keeping their order"""
    order = np.argsort(values)
    y = np.array(values, float)[order]
    for _ in range(200):
        moved = False
        for i in range(len(y) - 1):
            d = y[i + 1] - y[i]
            if d < gap - 1e-9:
                y[i] -= (gap - d) / 2
                y[i + 1] += (gap - d) / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(y)
    out[order] = y
    return out


def comp_handles():
    return [Line2D([], [], marker="o", ls="none", ms=MS, mfc=INK, mec=INK, mew=0.8, label=COMP_LABEL["native"]),
            Line2D([], [], marker="o", ls="none", ms=MS, mfc="white", mec=INK, mew=0.8, label=COMP_LABEL["matched"])]


# ---------------------------------------------------------------- band 1: blood, two references
band_strip(Y_STRIP1, "blood", "Blood, two references",
           f"one fixed query, n = {blood_n['donors']} donors, {blood_n['cells']:,} cells in {blood_n['labels']} shared labels; "
           f"references {BLOOD_NAME['aida_v2']} and {BLOOD_NAME['onek1k']}")
YA = Y_ROW1 + HEAD

# A, left: accuracy of each reference by reference size
panel_head("A", M, Y_ROW1, "Accuracy of each reference and their difference, by reference size")
A1W, A2X, A2W = 37.0, 65.0, 30.0
axA1 = axmm(X_AX, YA, A1W, H1)
fs.light_grid(axA1, "y")
xs = np.arange(len(SIZES))
A_DODGE = {"aida_v2": -0.07, "onek1k": 0.07}                # fixed horizontal offset of the two references at every size
for ref in BLOOD_NAME:
    col = fs.BLOOD_REF_COLOR[BLOOD_NAME[ref]]
    xd = xs + A_DODGE[ref]
    for comp in ("native", "matched"):
        y = opx[(opx.reference == ref) & (opx.composition == comp)].set_index("size").loc[SIZES].accuracy_percent.values
        axA1.plot(xd, y, color=col, ls="-" if comp == "native" else (0, (3, 2)), zorder=2)
        axA1.plot(xd, y, ls="none", marker="o", ms=MS, mfc=col if comp == "native" else "white", mec=col, mew=0.8, zorder=3)
        if comp == "native":
            axA1.text(xs[-1] + 0.21, y[-1], BLOOD_NAME[ref], color=col, fontsize=fs.FS["tick"] + 0.5, va="center", ha="left")
axA1.set_xticks(xs, [f"{s:,}" for s in SIZES])
axA1.set_xlim(-0.3, len(SIZES) - 1 + 0.78)
lo, hi = opx.accuracy_percent.min(), opx.accuracy_percent.max()
axA1.set_ylim(np.floor(lo / 5) * 5 - 1.5, hi + 2.0)
axA1.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
axA1.set_ylabel("Accuracy [%]")
axA1.legend(handles=comp_handles(), loc="lower right", borderaxespad=0.15, handletextpad=0.2, labelspacing=0.3, borderpad=0.15, **KEY_BG)

# A, right: paired difference with interval
axA2 = axmm(A2X, YA, A2W, H1)
fs.light_grid(axA2, "y")
fs.zero_line(axA2, "h")
OFF = 0.15
for i, s in enumerate(SIZES):
    axA2.plot([i - OFF, i + OFF], [pex.loc[s, "native_pp"], pex.loc[s, "matched_pp"]], color=FAINT, lw=0.6, zorder=2)
    for comp, dx in (("native", -OFF), ("matched", OFF)):
        fs.interval_marker(axA2, i + dx, pex.loc[s, f"{comp}_pp"], pex.loc[s, f"{comp}_low_pp"], pex.loc[s, f"{comp}_high_pp"], INK,
                           orient="v", excludes_zero=(comp == "native"), size=MS)
axA2.set_xticks(xs, [f"{s:,}" for s in SIZES])
axA2.set_xlim(-0.5, len(SIZES) - 0.5)
ymin = pex[["native_low_pp", "matched_low_pp"]].values.min()
ymax = pex[["native_high_pp", "matched_high_pp"]].values.max()
axA2.set_ylim(np.floor(ymin / 5) * 5 - 0.6, np.ceil(ymax / 5) * 5 + 0.6)
axA2.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
axA2.set_ylabel(f"Difference, {BLOOD_NAME['aida_v2']} {MINUS} {BLOOD_NAME['onek1k']}\n[percentage points]", linespacing=1.15)
tmm((X_AX + A2X + A2W) / 2, YA + H1 + 5.2, "Reference size [training cells]", fontsize=fs.FS["label"], ha="center", va="top")

# B: contribution of each query label
BX_SLOT = 103.0
BW = 39.0
axB = axmm(R_EDGE - BW, YA, BW, H1)
panel_head("B", BX_SLOT, Y_ROW1, "Contribution of each query label to the change")
fs.light_grid(axB, "x")
order = lcx[lcx["size"] == max(SIZES)].sort_values("contribution_pp").label.tolist()
bh = 0.26
for j, s in enumerate(SIZES):
    d = lcx[lcx["size"] == s].set_index("label").loc[order]
    axB.barh(np.arange(len(order)) + (j - 1) * bh, d.contribution_pp, height=bh, color=SIZE_SHADE[j], lw=0, zorder=2)
fs.zero_line(axB, "v")
axB.set_yticks(np.arange(len(order)), lcx.drop_duplicates("label").set_index("label").label_name.loc[order])
axB.set_ylim(len(order) - 0.5, -0.5)
axB.tick_params(axis="y", length=0)
axB.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
axB.set_xlabel(f"Contribution, matched {MINUS} original [percentage points]", loc="right")
hB = [Patch(fc=SIZE_SHADE[j], ec="none", label=f"{s:,}" + (" training cells" if j == 0 else "")) for j, s in enumerate(SIZES)]
axB.legend(handles=hB, loc="lower left", borderaxespad=0.3, handlelength=0.9, handleheight=0.6, labelspacing=0.25, handletextpad=0.4,
           borderpad=0.15, **KEY_BG)

# ---------------------------------------------------------------- band 2: lung, five references
band_strip(Y_STRIP2, "lung", "Lung, five references",
           f"one fixed query study, n = {lung_n['donors']} donors, {lung_n['cells']:,} cells in {len(LABELS)} shared labels; "
           f"each reference panel {panel_n['cells']:,} cells from {panel_n['donors']} donors")
# one legend row for the whole band: study (colour), origin of labels (shape), label composition (fill)
h_ref = [Line2D([], [], ls="none", marker=ORIGIN_MARKER[ORIGIN[r]], ms=MS + 0.4, mfc=fs.LUNG_REF_COLOR[r], mec=fs.LUNG_REF_COLOR[r],
                label=short_ref(r)) for r in REFS]
h_org = [Line2D([], [], ls="none", marker=ORIGIN_MARKER["manual"], ms=MS + 0.4, mfc=AXIS, mec=AXIS, label="Expert-curated labels"),
         Line2D([], [], ls="none", marker=ORIGIN_MARKER["transferred"], ms=MS + 0.4, mfc=AXIS, mec=AXIS, label="Atlas-transferred labels")]
LEG_KW = dict(handletextpad=0.15, columnspacing=1.1, borderaxespad=0, borderpad=0)
yl = 1 - Y_LEG / H_MM
leg1 = fig.legend(handles=h_ref, loc="center left", bbox_to_anchor=(M / W, yl), ncol=len(h_ref), **LEG_KW)
leg3 = fig.legend(handles=comp_handles(), loc="center right", bbox_to_anchor=(R_EDGE / W, yl), ncol=2, **LEG_KW)
fig.canvas.draw()
x_a = leg1.get_window_extent().x1 / fig.bbox.width
x_b = leg3.get_window_extent().x0 / fig.bbox.width
leg2 = fig.legend(handles=h_org, loc="center", bbox_to_anchor=((x_a + x_b) / 2, yl), ncol=2, **LEG_KW)
fig.canvas.draw()
LEG_GAPS = ((leg2.get_window_extent().x0 / fig.bbox.width - x_a) * W, (x_b - leg2.get_window_extent().x1 / fig.bbox.width) * W)

# C: slope chart, original -> matched
YC = Y_ROW2 + HEAD
panel_head("C", M, Y_ROW2, "Accuracy and macro recall, by label composition")
CW, CGAP = 27.0, 11.5
C_XLIM = (-0.38, 2.32)
C_STEP = 0.8 / (27.0 / (C_XLIM[1] - C_XLIM[0]))            # 0.8 mm between neighbouring references, in x units
dodge = (np.arange(len(REFS)) - (len(REFS) - 1) / 2) * C_STEP
axC = []
for n, k in enumerate(STAT):
    ax = axmm(X_AX + n * (CW + CGAP), YC, CW, H2)
    axC.append(ax)
    fs.light_grid(ax, "y")
    ends = []
    for j, rname in enumerate(REFS):
        col, mk = fs.LUNG_REF_COLOR[rname], ORIGIN_MARKER[ORIGIN[rname]]
        v, l, h = (100 * t[k].loc[rname].values for t in (score, score_lo, score_hi))
        x = np.array([0.0, 1.0]) + dodge[j]
        ax.plot(x, v, color=col, zorder=2.5)
        for q in (0, 1):
            fs.interval_marker(ax, x[q], v[q], l[q], h[q], col, orient="v", excludes_zero=(q == 0), marker=mk,
                               size=MS + (0.4 if mk == "^" else 0), lw=0.5, zorder=3)
        ends.append(v[1])
    lo_, hi_ = 100 * score_lo[k].values.min(), 100 * score_hi[k].values.max()
    pad_ = 0.04 * (hi_ - lo_)
    ax.set_ylim(lo_ - pad_, hi_ + pad_)
    gap = 2.15 / H2 * (hi_ - lo_ + 2 * pad_)                       # one text line in data units
    for rname, yv, yt in zip(REFS, ends, spread_out(ends, gap)):
        ax.text(1.36, yt, short_ref(rname), color=fs.LUNG_REF_COLOR[rname], fontsize=fs.FS["tick"], va="center", ha="left")
        if abs(yt - yv) > 0.25 * gap:
            ax.plot([1 + dodge[REFS.index(rname)] + 0.07, 1.34], [yv, yt], color=fs.LUNG_REF_COLOR[rname], lw=0.35, zorder=2)
    ax.set_xticks([0, 1], [COMP_SHORT["native"], COMP_SHORT["matched"]])
    ax.set_xlim(*C_XLIM)
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    ax.set_ylabel(f"{STAT[k]} [%]")
tmm(X_AX + (2 * CW + CGAP) / 2, YC + H2 + 5.2, "Label composition of the reference", fontsize=fs.FS["label"], ha="center", va="top")

# D: forest plot of the ten reference pairs
DW, DGAP = 33.0, 4.0
DX = [R_EDGE - 2 * DW - DGAP, R_EDGE - DW]
D_SLOT = 84.5
panel_head("D", D_SLOT, Y_ROW2, "Difference between the two references of each pair")
pair_lab = [f"{short_ref(a)} {ENDASH} {short_ref(b)}" for a, b in PAIRS]
yy = np.arange(len(PAIRS))
for n, k in enumerate(STAT):
    ax = axmm(DX[n], YC, DW, H2)
    for i in np.where(FLIP[k])[0]:
        ax.axhspan(i - 0.5, i + 0.5, color=D_BAND, lw=0, zorder=0)
    fs.zero_line(ax, "v")
    for comp, dy in (("native", -0.18), ("matched", 0.18)):
        d = pcw[comp]
        for i in yy:
            fs.interval_marker(ax, 100 * d[f"diff_{k}_A_minus_B"].values[i], i + dy, 100 * d[f"diff_{k}_ci95_low"].values[i],
                               100 * d[f"diff_{k}_ci95_high"].values[i], INK, orient="h", excludes_zero=(comp == "native"), size=MS - 0.4,
                               lw=0.7)
    ax.set_ylim(len(PAIRS) - 0.5, -0.5)
    ax.set_yticks(yy, pair_lab if n == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    sub_title(ax, STAT[k])
tmm((DX[0] + R_EDGE) / 2, YC + H2 + 5.2, f"Difference, first {MINUS} second reference [percentage points]", fontsize=fs.FS["label"],
    ha="center", va="top")
fig.legend(handles=[Patch(fc=D_BAND, ec="none", label="Order of the pair differs between compositions")], loc="center right",
           bbox_to_anchor=(R_EDGE / W, 1 - (YC + H2 + 10.6) / H_MM), handlelength=1.3, handleheight=0.7, borderaxespad=0, borderpad=0)

# E: spread across references under redraws and with larger panels
YE = Y_ROW3 + HEAD
panel_head("E", M, Y_ROW3, "Spread with redrawn and larger panels")
EW, EGAP = 20.0, 2.5
ymaxE = 100 * max(redraw.spread.max(), cap.spread_ci95_high.max(), spread.ci95_high.max())
for n, k in enumerate(STAT):
    ax = axmm(X_AX + n * (EW + EGAP), YE, EW, H3)
    fs.light_grid(ax, "y")
    for i, comp in enumerate(("native", "matched")):
        v = 100 * redraw[(redraw.statistic == k) & (redraw.composition == comp)].sort_values("draw").spread.values
        ax.plot(i + fs.jitter(len(v), width=0.11, seed=8 + n), v, ls="none", marker="o", ms=2.1, mfc=FAINT if comp == "native" else "white",
                mec=FAINT, mew=0.5, alpha=0.85, zorder=2)
        ax.plot([i - 0.2, i + 0.2], [v.mean(), v.mean()], color=INK, lw=1.2, solid_capstyle="butt", zorder=3)
        pv, plo, phi = (100 * spread.loc[(k, comp), c] for c in ("value", "ci95_low", "ci95_high"))
        fs.interval_marker(ax, i - 0.33, pv, plo, phi, INK, orient="v", excludes_zero=(comp == "native"), marker="D", size=MS - 0.3, lw=0.7, zorder=4)
        if comp == "native":
            cv, clo, chi = (100 * cap_capped.loc[k, c] for c in ("spread", "spread_ci95_low", "spread_ci95_high"))
            fs.interval_marker(ax, i + 0.33, cv, clo, chi, INK, orient="v", excludes_zero=True, marker="s", size=MS - 0.3, lw=0.7, zorder=4)
    ax.set_xticks([0, 1], [COMP_SHORT["native"], COMP_SHORT["matched"]])
    ax.set_xlim(-0.6, 1.5)
    ax.set_ylim(0, np.ceil(ymaxE / 5) * 5)
    ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
    sub_title(ax, STAT[k])
    if n == 0:
        ax.set_ylabel(f"Spread across references,\nhighest {MINUS} lowest [percentage points]", linespacing=1.15)
    else:
        ax.tick_params(axis="y", labelleft=False)
tmm(X_AX + (2 * EW + EGAP) / 2, YE + H3 + 5.2, "Label composition of the reference", fontsize=fs.FS["label"], ha="center", va="top")
hE = [Line2D([], [], ls="none", marker="D", ms=MS - 0.3, mfc=INK, mec=INK, label="Primary panels"),
      Line2D([], [], ls="none", marker="o", ms=2.1, mfc=FAINT, mec=FAINT, label=f"Redrawn panels, n = {N_DRAW} redraws; line, mean"),
      Line2D([], [], ls="none", marker="s", ms=MS - 0.3, mfc=INK, mec=INK, label=f"Larger panels, {plc.cells.min():,}{ENDASH}{plc.cells.max():,} cells")]
for line, hh in enumerate(([hE[0], hE[2]], [hE[1]])):                      # two-line key
    fig.legend(handles=hh, loc="center left", bbox_to_anchor=(M / W, 1 - (YE + H3 + 11.2 + 3.1 * line) / H_MM), ncol=2, handletextpad=0.2,
               columnspacing=1.0, borderaxespad=0, borderpad=0)

# F: recall per label and reference
F_CW = 4.6
F_BW = F_CW * len(REFS)
F_SLOT = 62.5
F_GAP = 1.5
G_CWS, G_GAP = (5.6, 6.6, 8.2), 2.0                      # cell width of the reference, matched and query columns
GX0 = R_EDGE - (5 * G_CWS[0] + G_CWS[1] + G_CWS[2] + 2 * G_GAP)
G_SLOT = GX0 - 2.5
FX0 = G_SLOT - 4.0 - 2 * F_BW - F_GAP
panel_head("F", F_SLOT, Y_ROW3, "Recall per query label")
panel_head("G", G_SLOT, Y_ROW3, "Cells per label in panels and query")


def heat(ax, Mx, cmap, norm, fmt, fontsize=fs.FS["annot"]):
    im = ax.imshow(Mx, cmap=cmap, norm=norm, aspect="auto")
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            r_, g_, b_, _ = im.cmap(im.norm(Mx[i, j]))
            dark = 0.299 * r_ + 0.587 * g_ + 0.114 * b_ < 0.55
            ax.text(j, i, fmt(Mx[i, j]), ha="center", va="center", fontsize=fontsize, color="white" if dark else INK)
    ax.set_xlim(-0.5, Mx.shape[1] - 0.5)
    ax.set_ylim(Mx.shape[0] - 0.5, -0.5)
    ax.tick_params(length=0)
    ax.set_yticks([])
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def ref_columns(ax):
    """coloured study markers and study names under the five reference columns"""
    for j, rname in enumerate(REFS):
        ax.plot(j, len(LABELS) - 0.5 + 1.6 / CELL_H, marker=ORIGIN_MARKER[ORIGIN[rname]], ms=MS + 0.4, mfc=fs.LUNG_REF_COLOR[rname],
                mec=fs.LUNG_REF_COLOR[rname], clip_on=False, zorder=5, ls="none")
    ax.set_xticks(range(len(REFS)), [short_ref(r) for r in REFS], rotation=38, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=8.5)


norm_f = Normalize(0, 100)
axF = []
for n, comp in enumerate(("native", "matched")):
    ax = axmm(FX0 + n * (F_BW + F_GAP), YE, F_BW, H3)
    axF.append(ax)
    imF = heat(ax, 100 * recall[comp].values, fs.SEQ_CMAP, norm_f, lambda v: f"{v:.0f}")
    ref_columns(ax)
    sub_title(ax, COMP_SHORT[comp])
    if n == 0:
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.tick_params(axis="y", pad=2.5)

# G: cells per label in each reference panel and in the query
g_blocks = [(COMP_SHORT["native"], counts["native"][REFS].values.astype(float)),
            (COMP_SHORT["matched"], counts["matched"][[REFS[0]]].values.astype(float)),
            ("Query", support.loc[LABELS].values.astype(float)[:, None])]
g_all = np.concatenate([b[1].ravel() for b in g_blocks])
norm_g = LogNorm(g_all.min(), g_all.max())
gx = GX0
for n, (name, Mx) in enumerate(g_blocks):
    w = G_CWS[n] * Mx.shape[1]
    ax = axmm(gx, YE, w, H3)
    imG = heat(ax, Mx, COUNT_CMAP, norm_g, lambda v: f"{v:,.0f}")
    if n == 0:
        ref_columns(ax)
    sub_title(ax, name, loc="left" if n == 0 else "center")
    gx += w + G_GAP

# colour bars under the heat maps, range printed on the bar
YCB = YE + H3 + 12.6
caxF = axmm(FX0, YCB, F_BW, 1.2)
cbF = fig.colorbar(imF, cax=caxF, orientation="horizontal")
cbF.set_ticks([0, 50, 100])
caxF.text(1.06, 0.5, "Recall [%]", transform=caxF.transAxes, ha="left", va="center", fontsize=fs.FS["label"])
caxG = axmm(R_EDGE - 26.0, YCB, 26.0, 1.2)
cbG = fig.colorbar(imG, cax=caxG, orientation="horizontal")
gticks = [t for t in (10, 100, 1000, 10000) if g_all.min() <= t <= g_all.max()]
cbG.set_ticks(gticks)
cbG.set_ticklabels([f"{t:,}" for t in gticks])
cbG.minorticks_off()
caxG.text(-0.06, 0.5, f"Cells [n], log scale, {int(g_all.min())}{ENDASH}{int(g_all.max()):,}", transform=caxG.transAxes, ha="right",
          va="center", fontsize=fs.FS["label"])
for cb in (cbF, cbG):
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(length=1.5, width=0.35, pad=1.5)

# ============================================================================= save and report
fig.canvas.draw()
rend = fig.canvas.get_renderer()
tb = fig.get_tightbbox(rend)                                   # inches
over = {"left_mm": -tb.x0 * 25.4, "bottom_mm": -tb.y0 * 25.4, "right_mm": (tb.x1 - W * fs.MM) * 25.4, "top_mm": (tb.y1 - H_MM * fs.MM) * 25.4}
fs.save(fig, str(FINAL / "Figure8"))
chk = pd.DataFrame(CHECKS)
chk.to_csv(LOGS / "fig8_final_checks.tsv", sep="\t", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 200)
print(chk.to_string(index=False))
bad = chk[(chk.matches_text == False) | (chk.recomputed_agrees == False)]  # noqa: E712
print(f"\npage: {W:.1f} x {H_MM:.1f} mm; ink beyond the page edge (positive = clipped) [mm]: " + ", ".join(f"{k} {v:+.2f}" for k, v in over.items()))
print(f"gaps between the three groups of the lung legend row [mm]: {LEG_GAPS[0]:.1f}, {LEG_GAPS[1]:.1f}")
print(f"written: {FINAL / 'Figure8'}.pdf / .png ; checks failing: {len(bad)} of {len(chk)}")
print("font:", matplotlib.font_manager.findfont("Liberation Sans"))
