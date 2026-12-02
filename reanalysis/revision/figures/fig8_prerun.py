#!/usr/bin/env python
"""Figure 8 pre-run: effect of the choice of reference dataset (reviewer comment R2.7).

Draft composite drawn only from existing result tables; no model is fitted and no result file is changed.
Every plotted number is read from a file. The numbers typed below under EXPECTED are used only to
compare the files against the manuscript text (logs/fig8_prerun_checks.tsv); they are never plotted.

Run on the server:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 <venv>/bin/python -B scripts/fig8_prerun.py [stacked|counts]
Argument: form of panel G. "stacked" (default, as designed) writes prerun/Figure8_prerun.{pdf,png};
"counts" writes the alternative prerun/Figure8_prerun_altG.{pdf,png}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle  # noqa: E402

figstyle.apply()

G_FORM = sys.argv[1] if len(sys.argv) > 1 else "stacked"
assert G_FORM in ("stacked", "counts")

FIG = HERE.parent                                   # .../revision/figures_v1
B2 = FIG.parent / "B2_lung_reference_transfer" / "results"
OLD = FIG / "source_old" / "reference_composition_figure_v1"
XWALK = FIG / "source_old" / "reference_extension_v1" / "frozen" / "hiha_crosswalk.csv"
DERIVED = FIG / "derived"
PRERUN = FIG / "prerun"
LOGS = FIG / "logs"
for d in (DERIVED, PRERUN, LOGS):
    d.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- fixed colours (figure 8)
# Lung reference studies: Tol "muted" (colour-blind safe); none repeats a model colour of figstyle.REP_COLOR.
LUNG_COLOR = {"Misharin_Budinger_2018": "#882255", "Lafyatis_Rojas_2019": "#117733",
              "Teichmann_Meyer_2019": "#999933", "Meyer_2021": "#CC6677", "Schiller_2021": "#44AA99"}
ORIGIN_MARKER = {"manual": "o", "transferred": "^"}          # expert-curated vs transferred by the atlas
ORIGIN_LABEL = {"manual": "Expert-curated labels", "transferred": "Labels transferred by the atlas"}
BLOOD_COLOR = {"aida_v2": "#D55E00", "onek1k": "#332288", "Indonesia": "#8C6D31"}   # third one reserved for Figure S6
BLOOD_LABEL = {"aida_v2": "AIDA", "onek1k": "OneK1K", "Indonesia": "Indonesian collection"}
COMP_LABEL = {"native": "Original composition", "matched": "Matched composition"}
COMP_SHORT = {"native": "Original", "matched": "Matched"}
INK = "#333333"
SIZE_COLOR = {3000: "#C6C6C6", 6000: "#858585", 12000: "#2B2B2B"}
# Cell-type labels in panel G (Okabe-Ito, grey instead of black)
LABEL_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#8C8C8C"]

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
    "lung redraw spread accuracy original, mean [points]": 7.79, "lung redraw spread accuracy original, min [points]": 1.63,
    "lung redraw spread accuracy original, max [points]": 17.58, "lung redraw spread accuracy matched, mean [points]": 2.94,
    "lung redraws below primary, accuracy matched [of 20]": 17,
    "lung larger panels, fewest training cells": 8441, "lung larger panels, most training cells": 12000,
    "lung query cells": 89004, "lung query donors": 37,
}
CHECKS = []


def check(item, value, source, recomputed=None):
    exp = EXPECTED.get(item)
    row = {"item": item, "value_from_file": round(float(value), 4), "expected_from_text": exp,
           "matches_text": "" if exp is None else bool(abs(round(float(value), 2) - exp) < 1e-9),
           "recomputed": "" if recomputed is None else round(float(recomputed), 4),
           "recomputed_agrees": "" if recomputed is None else bool(abs(float(recomputed) - float(value)) < 5e-7 * 100),
           "source": source}
    CHECKS.append(row)


def short_ref(name):
    parts = name.split("_")
    return f"{parts[0]} {parts[-1]}"


def short_cl(name):
    s = name
    for a, b in [(" thymus-derived", ""), ("-positive, alpha-beta", "+"), ("-positive", "+"), ("-negative, ", "− "),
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
assert set(lcx.label) <= set(cl_name.index)
lcx["label_name"] = lcx.label.map(cl_name).map(short_cl)
blood_n = {"donors": int(pex.donors.iloc[0]), "cells": int(pex.cells.iloc[0]), "batches": int(pex.batches.iloc[0]),
           "labels": int(lcx.label.nunique())}
assert pex.donors.nunique() == 1 and pex.cells.nunique() == 1

for s in SIZES:
    acc = opx[opx["size"] == s].set_index(["composition", "reference"]).accuracy_percent
    for comp, col in [("native", "native_pp"), ("matched", "matched_pp")]:
        nm = f"blood AIDA-OneK1K, {COMP_SHORT[comp].lower()}, {s:,} cells [points]"
        check(nm, pex.loc[s, col], "paired_effects.csv:" + col,
              recomputed=acc[(comp, "aida_v2")] - acc[(comp, "onek1k")])
    nm = f"blood change, {s:,} cells [points]"
    check(nm, pex.loc[s, "interaction_pp"], "paired_effects.csv:interaction_pp",
          recomputed=lcx[lcx["size"] == s].contribution_pp.sum())

# ============================================================================= load: lung, five references
ml = pd.read_csv(B2 / "scores" / "metrics_long.tsv", sep="\t")
ml = ml[(ml.label_set == "L8") & (~ml.small_3_donor.astype(bool)) & ml.target.str.startswith("query:")]
REFS = list(dict.fromkeys(ml.reference))
assert set(REFS) == set(LUNG_COLOR) and len(REFS) == 5, REFS
ORIGIN = ml.drop_duplicates("reference").set_index("reference").label_origin.to_dict()
lung_n = {"donors": int(ml.donors.iloc[0]), "cells": int(ml.cells.iloc[0])}
assert ml.donors.nunique() == 1 and ml.cells.nunique() == 1
check("lung query cells", lung_n["cells"], "metrics_long.tsv:cells")
check("lung query donors", lung_n["donors"], "metrics_long.tsv:donors")


def metric(name):
    d = ml[ml.metric == name]
    return d.pivot(index="reference", columns="composition", values="value").loc[REFS, ["native", "matched"]]


STAT = {"donor_equal_accuracy": "Accuracy", "macro_recall": "Macro recall"}
score = {k: metric(k) for k in STAT}
score_lo = {k: metric(k + "_ci95_low") for k in STAT}
score_hi = {k: metric(k + "_ci95_high") for k in STAT}

# native values must equal the transfer matrix named in the design for panel C
tm = pd.read_csv(B2 / "scores" / "transfer_matrix_long.tsv", sep="\t")
tm = tm[(tm.label_set == "L8") & (tm.target_role == "fixed_query")].set_index("training_reference").loc[REFS]
for k in STAT:
    assert np.allclose(tm[k].values, score[k]["native"].values, atol=1e-9), "transfer matrix != metrics_long"

cs = pd.read_csv(B2 / "scores" / "collection_summaries.tsv", sep="\t")
cs = cs[(cs.label_set == "L8") & (cs.collection == "primary_R-mixed-5") & (cs.reference_subset == "all_references")]
spread = cs[cs.summary == "spread_max_minus_min"].set_index(["statistic", "composition"])
flips = cs[cs.summary == "pairs_changing_order"].set_index("statistic")
for k, lab in [("donor_equal_accuracy", "accuracy"), ("macro_recall", "macro recall")]:
    for comp in ("native", "matched"):
        check(f"lung spread {lab}, {COMP_SHORT[comp].lower()} [points]", 100 * spread.loc[(k, comp), "value"],
              "collection_summaries.tsv:spread_max_minus_min",
              recomputed=100 * (score[k][comp].max() - score[k][comp].min()))

pc = pd.read_csv(B2 / "scores" / "pairwise_contrasts.tsv", sep="\t")
pc = pc[(pc.label_set == "L8") & pc.reference_A.isin(REFS) & pc.reference_B.isin(REFS)]
PAIRS = list(zip(pc[pc.composition == "native"].reference_A, pc[pc.composition == "native"].reference_B))
assert len(PAIRS) == 10
pcw = {comp: pc[pc.composition == comp].set_index(["reference_A", "reference_B"]).loc[PAIRS] for comp in ("native", "matched")}
FLIP = {}
for k, lab in [("donor_equal_accuracy", "accuracy"), ("macro_recall", "macro recall")]:
    col = f"diff_{k}_A_minus_B"
    flip = np.sign(pcw["native"][col].values) != np.sign(pcw["matched"][col].values)
    FLIP[k] = flip
    listed = {tuple(p.split("|")) for p in flips.loc[k, "detail"].split("flipped: ")[1].split("; ")}
    assert listed == {p for p, f in zip(PAIRS, flip) if f}, "flipped pairs differ from collection_summaries"
    check(f"lung pairs changing order, {lab} [of 10]", flips.loc[k, "value"],
          "collection_summaries.tsv:pairs_changing_order", recomputed=int(flip.sum()))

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
panel_n = {"cells": int(plp.cells.iloc[0]), "donors": int(plp.donors.iloc[0])}
assert plp.cells.nunique() == 1 and plp.donors.nunique() == 1
for k, lab in [("donor_equal_accuracy", "accuracy"), ("macro_recall", "macro recall")]:
    check(f"lung larger-panel spread, {lab} [points]", 100 * cap_capped.loc[k, "spread"],
          "A1c_capped_vs_primary.tsv:spread", recomputed=100 * (dmc[k].max() - dmc[k].min()))
    assert np.isclose(cap_primary.loc[k, "spread"], spread.loc[(k, "native"), "value"], atol=1e-9)
r = redraw[(redraw.statistic == "donor_equal_accuracy") & (redraw.composition == "native")].spread
check("lung redraw spread accuracy original, mean [points]", 100 * r.mean(), "A1ab_spread.tsv:spread (20 draws)",
      recomputed=100 * redraw_sum.loc[("donor_equal_accuracy", "native"), "spread"])
check("lung redraw spread accuracy original, min [points]", 100 * r.min(), "A1ab_spread.tsv:spread (20 draws)")
check("lung redraw spread accuracy original, max [points]", 100 * r.max(), "A1ab_spread.tsv:spread (20 draws)")
r = redraw[(redraw.statistic == "donor_equal_accuracy") & (redraw.composition == "matched")].spread
check("lung redraw spread accuracy matched, mean [points]", 100 * r.mean(), "A1ab_spread.tsv:spread (20 draws)")
check("lung redraws below primary, accuracy matched [of 20]",
      (r < spread.loc[("donor_equal_accuracy", "matched"), "value"]).sum(), "A1ab_spread.tsv vs collection_summaries.tsv",
      recomputed=redraw_sum.loc[("donor_equal_accuracy", "matched"), "draws_below_primary"])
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
CHECKS.append({"item": "panel F: largest |recall from confusion_long - per_label_recall in metrics_long|",
               "value_from_file": worst, "expected_from_text": "", "matches_text": "", "recomputed": "",
               "recomputed_agrees": bool(worst < 1e-9), "source": "confusion_long.tsv vs metrics_long.tsv"})

# training label counts (panel G), checked against metrics_long
counts = {}
for comp in ("native", "matched"):
    d = plp[plp.composition == comp].set_index("reference").loc[REFS]
    counts[comp] = d[["n_" + lab for lab in LABELS]].rename(columns=lambda c: c[2:]).T.astype(int)
    tr = ml[(ml.metric == "training_cells_of_label") & (ml.composition == comp)].pivot(index="label", columns="reference", values="value").loc[LABELS, REFS]
    assert (tr.values == counts[comp].values).all(), "panel label counts != metrics_long training_cells_of_label"
assert (counts["matched"].nunique(axis=1) == 1).all(), "matched panels do not have identical label counts"
assert (counts["native"].sum() == panel_n["cells"]).all()

# ============================================================================= derived source tables
a_src = opx[["size", "composition", "reference", "accuracy_percent", "eligible_cells", "donors", "batches"]]
a_src.to_csv(DERIVED / "fig8_panelA_accuracy_by_reference.tsv", sep="\t", index=False)
pex.reset_index().to_csv(DERIVED / "fig8_panelA_difference.tsv", sep="\t", index=False)
lcx.to_csv(DERIVED / "fig8_panelB_label_contributions.tsv", sep="\t", index=False)
c_src = pd.concat({k: pd.concat({"value": score[k], "ci95_low": score_lo[k], "ci95_high": score_hi[k]}, axis=1) for k in STAT},
                  names=["statistic"]).reset_index()
c_src.columns = ["_".join([x for x in col if x]) if isinstance(col, tuple) else col for col in c_src.columns]
c_src.insert(2, "label_origin", c_src.reference.map(ORIGIN))
c_src.to_csv(DERIVED / "fig8_panelC_scores.tsv", sep="\t", index=False)
d_src = pc[pc.composition.isin(["native", "matched"])].drop(columns=["label_set", "collections"]).copy()
for k in STAT:
    d_src[f"order_changes_{k}"] = [dict(zip(PAIRS, FLIP[k]))[(a, b)] for a, b in zip(d_src.reference_A, d_src.reference_B)]
d_src.to_csv(DERIVED / "fig8_panelD_pairwise.tsv", sep="\t", index=False)
redraw[["composition", "statistic", "draw", "spread", "min_reference", "max_reference"]].to_csv(
    DERIVED / "fig8_panelE_redraw_spread.tsv", sep="\t", index=False)
cap.to_csv(DERIVED / "fig8_panelE_primary_and_larger_panels.tsv", sep="\t", index=False)
pd.concat(recall, names=["composition"]).to_csv(DERIVED / "fig8_panelF_recall.tsv", sep="\t")
g_src = pd.concat(counts, names=["composition"])
g_src.to_csv(DERIVED / "fig8_panelG_training_label_counts.tsv", sep="\t")
support.rename("query_cells").to_csv(DERIVED / "fig8_panelG_query_label_counts.tsv", sep="\t")

# ============================================================================= figure
W_MM, H_MM = 180.0, 197.0
fig = plt.figure(figsize=(figstyle.FULL_WIDTH, H_MM * figstyle.MM))


def axmm(x, y, w, h):
    """axes from its top-left corner, in mm from the top-left corner of the page"""
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def textmm(x, y, s, **kw):
    return fig.text(x / W_MM, 1 - y / H_MM, s, **kw)


def plabel(ax, letter, left_mm, ax_w_mm, up=1.04):
    """panel letter left_mm to the left of the axes' left edge"""
    figstyle.panel_label(ax, letter, dx=-left_mm / ax_w_mm, dy=up)


def comp_handles(color=INK):
    return [Line2D([], [], marker="o", ls="", color=color, mfc=color, mec=color, ms=3.2, label=COMP_LABEL["native"]),
            Line2D([], [], marker="o", ls="", color=color, mfc="white", mec=color, ms=3.2, label=COMP_LABEL["matched"])]


# ---- row headers (study design in one line, numbers from the files)
Y1, H1 = 10.0, 35.0
textmm(2, 3.2, f"Blood: one fixed query ({blood_n['donors']} donors, {blood_n['cells']:,} cells with one of {blood_n['labels']} shared labels); "
       f"two references ({BLOOD_LABEL['aida_v2']}, {BLOOD_LABEL['onek1k']})", fontsize=7, va="center", ha="left", fontweight="bold")

# ---------------------------------------------------------------- A: blood, accuracy per reference and paired difference
axA1 = axmm(11, Y1, 33, H1)
xs = np.arange(len(SIZES))
for ref in ("aida_v2", "onek1k"):
    for comp in ("native", "matched"):
        d = opx[(opx.reference == ref) & (opx.composition == comp)].set_index("size").loc[SIZES]
        col = BLOOD_COLOR[ref]
        axA1.plot(xs, d.accuracy_percent, color=col, ls="-" if comp == "native" else (0, (3, 2)), marker="o", ms=3.4,
                  mfc=col if comp == "native" else "white", mec=col, mew=0.8, lw=0.9, zorder=3)
axA1.set_xticks(xs, [f"{s:,}" for s in SIZES])
axA1.set_xlim(-0.35, len(SIZES) - 0.65)
lo, hi = opx.accuracy_percent.min(), opx.accuracy_percent.max()
axA1.set_ylim(np.floor(lo / 5) * 5, np.ceil(hi / 5) * 5 + 4)
axA1.set_xlabel("Reference size [training cells]")
axA1.set_ylabel("Accuracy [%]")
axA1.set_title("Accuracy by reference")
hA = [Line2D([], [], color=BLOOD_COLOR[r], marker="o", ms=3.2, lw=0.9, label=BLOOD_LABEL[r]) for r in ("aida_v2", "onek1k")]
hA += [Line2D([], [], color=INK, marker="o", ms=3.2, lw=0.9, label="Original"),
       Line2D([], [], color=INK, marker="o", mfc="white", ms=3.2, lw=0.9, ls=(0, (3, 2)), label="Matched")]
axA1.legend(handles=hA, ncol=2, loc="upper center", columnspacing=1.0, handlelength=2.2, borderaxespad=0.1)
plabel(axA1, "A", 9, 33)

axA2 = axmm(57, Y1, 33, H1)
off = 0.13
axA2.axhline(0, color="#999999", lw=0.5, zorder=1)
for i, s in enumerate(SIZES):
    axA2.plot([i - off, i + off], [pex.loc[s, "native_pp"], pex.loc[s, "matched_pp"]], color="#BBBBBB", lw=0.7, zorder=2)
    for comp, dx in (("native", -off), ("matched", off)):
        v, l, h = (pex.loc[s, f"{comp}_pp"], pex.loc[s, f"{comp}_low_pp"], pex.loc[s, f"{comp}_high_pp"])
        axA2.errorbar(i + dx, v, yerr=[[v - l], [h - v]], fmt="o", color=INK, mfc=INK if comp == "native" else "white",
                      mec=INK, ms=3.4, mew=0.8, elinewidth=0.8, capsize=0, zorder=3)
axA2.set_xticks(xs, [f"{s:,}" for s in SIZES])
axA2.set_xlim(-0.5, len(SIZES) - 0.5)
ymax = pex[["native_high_pp", "matched_high_pp"]].values.max()
ymin = pex[["native_low_pp", "matched_low_pp"]].values.min()
axA2.set_ylim(np.floor(ymin / 5) * 5, np.ceil(ymax / 5) * 5 + 9)
axA2.set_xlabel("Reference size [training cells]")
axA2.set_ylabel(f"Accuracy difference,\n{BLOOD_LABEL['aida_v2']} − {BLOOD_LABEL['onek1k']} [percentage points]", linespacing=1.1)
axA2.set_title("Difference between references")
hd = comp_handles() + [Line2D([], [], color=INK, lw=0.8, label="95% bootstrap interval")]
axA2.legend(handles=hd, loc="upper center", ncol=1, borderaxespad=0.1, handlelength=1.4, labelspacing=0.25)

# ---------------------------------------------------------------- B: contribution of each query label
BW = 43.0
axB = axmm(180 - 2 - BW, Y1, BW, H1)
order = lcx[lcx["size"] == max(SIZES)].sort_values("contribution_pp").label.tolist()
bh = 0.26
for j, s in enumerate(SIZES):
    d = lcx[lcx["size"] == s].set_index("label").loc[order]
    axB.barh(np.arange(len(order)) + (j - 1) * bh, d.contribution_pp, height=bh, color=SIZE_COLOR[s], lw=0, label=f"{s:,}")
axB.axvline(0, color=INK, lw=0.5)
names = lcx.drop_duplicates("label").set_index("label").label_name.loc[order]
axB.set_yticks(np.arange(len(order)), names)
axB.set_ylim(len(order) - 0.5, -0.5)
axB.tick_params(axis="y", length=0)
axB.set_xlabel("Contribution to the change in difference,\nmatched − original [percentage points]", linespacing=1.1)
axB.set_title("Contribution of each query label")
axB.legend(title="Reference size [training cells]", loc="lower left", ncol=1, handlelength=1.0, handleheight=0.7,
           labelspacing=0.2, title_fontsize=6, borderaxespad=0.2)
axB.figure.canvas.draw()
lab_w_mm = max(t.get_window_extent().width for t in axB.get_yticklabels()) / fig.dpi * 25.4
plabel(axB, "B", lab_w_mm + 2.5, BW)

# ---------------------------------------------------------------- lung header and reference legend
YH = 61.5
textmm(2, YH, f"Lung: one fixed query study ({lung_n['donors']} donors, {lung_n['cells']:,} cells, {len(LABELS)} shared labels); "
       f"five reference studies, {panel_n['cells']:,} training cells from {panel_n['donors']} donors each",
       fontsize=7, va="center", ha="left", fontweight="bold")
hl = [Line2D([], [], ls="", marker=ORIGIN_MARKER[ORIGIN[r]], color=LUNG_COLOR[r], ms=4, label=short_ref(r)) for r in REFS]
hl += [Line2D([], [], ls="", marker=ORIGIN_MARKER[o], color="#777777", mfc="white", ms=4, label=ORIGIN_LABEL[o]) for o in ("manual", "transferred")]
fig.legend(handles=hl, loc="center left", bbox_to_anchor=(2 / W_MM, 1 - (YH + 4.6) / H_MM), ncol=7, columnspacing=1.2,
           handletextpad=0.2, borderaxespad=0)

# ---------------------------------------------------------------- C: slope chart, original -> matched
Y2, H2 = 75.0, 40.0
dodge = np.linspace(-0.09, 0.09, len(REFS))
for n, (k, lab) in enumerate(STAT.items()):
    ax = axmm(11 + n * 33, Y2, 21.5, H2)
    for j, rname in enumerate(REFS):
        col, mk = LUNG_COLOR[rname], ORIGIN_MARKER[ORIGIN[rname]]
        v = 100 * score[k].loc[rname].values
        l = 100 * score_lo[k].loc[rname].values
        h = 100 * score_hi[k].loc[rname].values
        x = np.array([0, 1]) + dodge[j]
        ax.errorbar(x, v, yerr=[v - l, h - v], fmt="none", ecolor=col, elinewidth=0.6, alpha=0.55, zorder=2)
        ax.plot(x, v, color=col, lw=0.9, zorder=3)
        ax.plot(x[0], v[0], marker=mk, color=col, mfc=col, mec=col, ms=3.6, mew=0.8, zorder=4)
        ax.plot(x[1], v[1], marker=mk, color=col, mfc="white", mec=col, ms=3.6, mew=0.8, zorder=4)
    ax.set_xticks([0, 1], [COMP_SHORT["native"], COMP_SHORT["matched"]])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(f"{lab} [%]")
    ax.set_xlabel("Label composition")
    ax.set_title(lab)
    if n == 0:
        plabel(ax, "C", 9, 21.5)
        axC1 = ax

# ---------------------------------------------------------------- D: forest plot of the ten reference pairs
DW = 33.5
DX = [180 - 2 - 2 * DW - 4, 180 - 2 - DW]
pair_lab = [f"{short_ref(a)} − {short_ref(b)}" for a, b in PAIRS]
yy = np.arange(len(PAIRS))
for n, (k, lab) in enumerate(STAT.items()):
    ax = axmm(DX[n], Y2, DW, H2)
    for i in np.where(FLIP[k])[0]:
        ax.axhspan(i - 0.5, i + 0.5, color="#E9E9E9", lw=0, zorder=0)
    ax.axvline(0, color="#999999", lw=0.5, zorder=1)
    for comp, dy in (("native", -0.17), ("matched", 0.17)):
        d = pcw[comp]
        v = 100 * d[f"diff_{k}_A_minus_B"].values
        l = 100 * d[f"diff_{k}_ci95_low"].values
        h = 100 * d[f"diff_{k}_ci95_high"].values
        ax.errorbar(v, yy + dy, xerr=[v - l, h - v], fmt="o", color=INK, mfc=INK if comp == "native" else "white", mec=INK,
                    ms=3.0, mew=0.7, elinewidth=0.7, capsize=0, zorder=3)
    ax.set_ylim(len(PAIRS) - 0.5, -0.5)
    ax.set_yticks(yy, pair_lab if n == 0 else [])
    ax.tick_params(axis="y", length=0)
    ax.set_title(lab)
    if n == 0:
        axD1 = ax
        fig.canvas.draw()
        lab_w_mm = max(t.get_window_extent().width for t in ax.get_yticklabels()) / fig.dpi * 25.4
        plabel(ax, "D", lab_w_mm + 2.5, DW)
hD = comp_handles() + [Line2D([], [], color=INK, lw=0.7, label="95% bootstrap interval"),
                       Patch(fc="#E9E9E9", ec="none", label="Order of the pair differs between compositions")]
textmm((DX[0] + DX[1] + DW) / 2, Y2 + H2 + 5.0, "Difference between the two references of a pair,\nfirst − second [percentage points]",
       fontsize=7, ha="center", va="top", linespacing=1.1)
# one legend for the composition and interval encoding used in panels C, D and E
fig.legend(handles=hD, loc="center right", bbox_to_anchor=(178 / W_MM, 1 - (Y2 + H2 + 15.5) / H_MM), ncol=4, columnspacing=1.2,
           handletextpad=0.4, borderaxespad=0, handlelength=1.2)

# ---------------------------------------------------------------- E: spread across references under redraws and larger panels
Y3, H3 = 144.0, 32.0
EW = 20.5
rng = np.random.default_rng(8)
ymaxE = 100 * max(redraw.spread.max(), cap[["spread_ci95_high"]].values.max())
axE = []
for n, (k, lab) in enumerate(STAT.items()):
    ax = axmm(13 + n * (EW + 2.5), Y3, EW, H3)
    axE.append(ax)
    for i, comp in enumerate(("native", "matched")):
        v = 100 * redraw[(redraw.statistic == k) & (redraw.composition == comp)].sort_values("draw").spread.values
        jit = rng.uniform(-0.11, 0.11, len(v))
        ax.plot(i + jit, v, ls="", marker="o", ms=2.4, mfc="#9A9A9A" if comp == "native" else "white", mec="#7A7A7A", mew=0.5,
                alpha=0.9, zorder=2)
        ax.plot([i - 0.17, i + 0.17], [v.mean(), v.mean()], color=INK, lw=1.0, zorder=3)
        pv, plo, phi = (100 * spread.loc[(k, comp), c] for c in ("value", "ci95_low", "ci95_high"))
        ax.errorbar(i - 0.31, pv, yerr=[[pv - plo], [phi - pv]], fmt="D", color=INK, mfc=INK if comp == "native" else "white", mec=INK,
                    ms=3.2, mew=0.7, elinewidth=0.7, capsize=0, zorder=4)
        if comp == "native":
            cv, clo, chi = (100 * cap_capped.loc[k, c] for c in ("spread", "spread_ci95_low", "spread_ci95_high"))
            ax.errorbar(i + 0.31, cv, yerr=[[cv - clo], [chi - cv]], fmt="s", color=INK, mfc=INK, mec=INK, ms=3.2, mew=0.7,
                        elinewidth=0.7, capsize=0, zorder=4)
    ax.set_xticks([0, 1], [COMP_SHORT["native"], COMP_SHORT["matched"]])
    ax.set_xlim(-0.55, 1.45)
    ax.set_ylim(0, np.ceil(ymaxE / 5) * 5)
    ax.set_title(lab)
    ax.set_xlabel("Label composition")
    if n == 0:
        ax.set_ylabel("Spread across references,\nhighest − lowest [percentage points]", linespacing=1.1)
        plabel(ax, "E", 11, EW, up=1.0 + 7.0 / H3)
    else:
        ax.set_yticklabels([])
n_draw = redraw.draw.nunique()
hE = [Line2D([], [], ls="", marker="D", color=INK, ms=3.2, label=f"Primary panels ({panel_n['cells']:,} cells)"),
      Line2D([], [], ls="", marker="o", mfc="#9A9A9A", mec="#7A7A7A", ms=2.6, label=f"Redrawn panels (n = {n_draw} redraws; line, mean)"),
      Line2D([], [], ls="", marker="s", color=INK, ms=3.2, label=f"Larger panels ({plc.cells.min():,}–{plc.cells.max():,} cells)")]
fig.legend(handles=hE, loc="upper left", bbox_to_anchor=(2 / W_MM, 1 - (Y3 + H3 + 9.5) / H_MM), ncol=1, borderaxespad=0,
           handletextpad=0.3, labelspacing=0.3)

# ---------------------------------------------------------------- F: recall per label and reference
CELL = 4.4
FX, FW = 76.0, CELL * len(REFS)
HF = CELL * len(LABELS)
vmin = np.floor(100 * min(recall["native"].values.min(), recall["matched"].values.min()) / 10) * 10
axF = []
for n, comp in enumerate(("native", "matched")):
    ax = axmm(FX + n * (FW + 2.0), Y3, FW, HF)
    axF.append(ax)
    M = 100 * recall[comp].values
    im = ax.imshow(M, cmap=figstyle.SEQ_CMAP, vmin=vmin, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if M[i, j] < vmin + 0.62 * (100 - vmin) else "black")
    for j, rname in enumerate(REFS):
        ax.plot(j, -0.95, marker=ORIGIN_MARKER[ORIGIN[rname]], color=LUNG_COLOR[rname], ms=4, clip_on=False, zorder=5)
    ax.set_xlim(-0.5, len(REFS) - 0.5)
    ax.set_ylim(len(LABELS) - 0.5, -0.5)
    ax.set_xticks(range(len(REFS)), [short_ref(r) for r in REFS], rotation=90)
    ax.set_yticks(range(len(LABELS)), LABELS if n == 0 else [])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(COMP_SHORT[comp], pad=11.5)
    if n == 0:
        fig.canvas.draw()
        lab_w_mm = max(t.get_window_extent().width for t in ax.get_yticklabels()) / fig.dpi * 25.4
        plabel(ax, "F", lab_w_mm + 2.5, FW, up=1.0 + 7.0 / HF)
textmm(FX + FW + 1.0, Y3 - 9.2, "Recall per query label, by label composition", fontsize=7, ha="center", va="bottom")
cax = axmm(FX + 2 * FW + 3.2, Y3 + 4, 1.5, HF - 8)
cb = fig.colorbar(im, cax=cax)
cb.set_label("Recall on the query [%]", labelpad=2)
cb.set_ticks(np.arange(vmin, 100.1, 20))
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(length=2, width=0.4)

# ---------------------------------------------------------------- G: label composition of the reference panels
if G_FORM == "stacked":
    GW = 24.0
    GX = 180 - 2 - GW
    rows = [(short_ref(r), counts["native"][r].values) for r in REFS]
    rows += [("Matched (all five)", counts["matched"][REFS[0]].values), ("Query", support.loc[LABELS].values)]
    ax = axmm(GX, Y3, GW, CELL * len(rows) * 0.92)
    for i, (nm, v) in enumerate(rows):
        share = 100 * np.asarray(v, float) / np.sum(v)
        left = 0.0
        for j, lab in enumerate(LABELS):
            ax.barh(i, share[j], left=left, height=0.74, color=LABEL_PALETTE[j], lw=0.3, ec="white")
            left += share[j]
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="y", length=0)
    ax.axhline(len(REFS) - 0.5, color="#999999", lw=0.4, ls=(0, (2, 2)))
    ax.set_xlabel("Share of cells [%]")
    ax.set_title("Label composition of panels", pad=3, loc="right")
    for i, rname in enumerate(REFS):
        ax.plot(-0.045, i, marker=ORIGIN_MARKER[ORIGIN[rname]], color=LUNG_COLOR[rname], ms=3.6, clip_on=False,
                transform=ax.get_yaxis_transform(), zorder=5)
    ax.tick_params(axis="y", pad=7)
    fig.canvas.draw()
    lab_w_mm = max(t.get_window_extent().width for t in ax.get_yticklabels()) / fig.dpi * 25.4
    plabel(ax, "G", lab_w_mm + 5.0, GW, up=1.0 + 7.0 / (CELL * len(rows) * 0.92))
    hG = [Patch(fc=LABEL_PALETTE[j], ec="none", label=lab) for j, lab in enumerate(LABELS)]
    fig.legend(handles=hG, loc="upper right", bbox_to_anchor=(178 / W_MM, 1 - (Y3 + CELL * len(rows) * 0.92 + 8.5) / H_MM), ncol=2,
               columnspacing=0.8, handlelength=0.9, handleheight=0.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0)
else:
    cols = [(short_ref(r), counts["native"][r].values) for r in REFS] + [("Matched (all five)", counts["matched"][REFS[0]].values)]
    GW = CELL * len(cols)
    GX = 180 - 2 - GW
    ax = axmm(GX, Y3, GW, HF)
    M = np.array([c[1] for c in cols], float).T
    norm = LogNorm(vmin=M.min(), vmax=M.max())
    im2 = ax.imshow(M, cmap="Greys", norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=5,
                    color="white" if norm(M[i, j]) > 0.5 else "black")
    for j, rname in enumerate(REFS):
        ax.plot(j, -0.95, marker=ORIGIN_MARKER[ORIGIN[rname]], color=LUNG_COLOR[rname], ms=4, clip_on=False, zorder=5)
    ax.axvline(len(REFS) - 0.5, color="white", lw=1.5)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(LABELS) - 0.5, -0.5)
    ax.set_xticks(range(len(cols)), [c[0] for c in cols], rotation=90)
    ax.set_yticks(range(len(LABELS)), [])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Training cells per label", pad=11.5)
    plabel(ax, "G", 2.0, GW, up=1.0 + 7.0 / HF)
    cax2 = axmm(GX + 1.5, Y3 + HF + 22.5, GW - 3, 1.4)
    cb2 = fig.colorbar(im2, cax=cax2, orientation="horizontal")
    cb2.set_label(f"Training cells [n], log scale\n(range {int(M.min())}\u2013{int(M.max()):,})", labelpad=1, linespacing=1.1)
    cb2.outline.set_linewidth(0.4)
    cb2.ax.tick_params(length=2, width=0.4, which="both")

# ============================================================================= save
stem = PRERUN / ("Figure8_prerun" if G_FORM == "stacked" else "Figure8_prerun_altG")
figstyle.save(fig, str(stem))
chk = pd.DataFrame(CHECKS)
chk.to_csv(LOGS / "fig8_prerun_checks.tsv", sep="\t", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 200)
print(chk.to_string(index=False))
bad = chk[(chk.matches_text == False) | (chk.recomputed_agrees == False)]  # noqa: E712
print(f"\nwritten: {stem}.pdf / .png ; checks failing: {len(bad)}")
print("fonts used:", matplotlib.font_manager.findfont("Liberation Sans"))
