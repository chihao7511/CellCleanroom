"""Figure 4 (pre-run draft): three matched cohorts and training size.

Every plotted number is read from a result table; nothing is typed in. Tables in fractions are converted to percent.
Run on the server:  python -B scripts/fig4_prerun.py   (after scripts/derive_label_tertiles.py)
Output: prerun/Figure4_prerun.{pdf,png}, logs/fig4_prerun_numbers.txt
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs

fs.apply()
FIG = os.path.dirname(HERE)                      # .../revision/figures_v1
R = os.path.dirname(FIG)                         # .../revision
E1 = R + "/E1_scale_readout/results/tables/"
E1B = R + "/E1b_expression_r5000ps/results/tables/"
DER = FIG + "/derived/"
ENC = ["geneformer", "scgpt", "uce4", "uce33"]
MR, ACC = "equal_donor_macro_recall", "accuracy"
TERT = ["rare", "middle", "common"]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.append(s)


def rd(p):
    return pd.read_csv(p, sep="\t")


# ---------------------------------------------------------------- data
sizes = rd(DER + "cohort_sizes.tsv").set_index("cohort")
lab_counts = rd(DER + "label_counts.tsv")
lab_rec = rd(DER + "label_recall_fullsize.tsv")
tert = rd(DER + "label_tertile_recall.tsv")

pd_e1 = rd(E1 + "per_donor_scores_long.tsv"); pd_e1b = rd(E1B + "per_donor_scores_long.tsv")
per_donor = pd.concat([pd_e1[pd_e1.variant == "lr__gate"], pd_e1b[pd_e1b.variant == "lr__gate"]], ignore_index=True)
ro = rd(E1B + "readout_long.tsv")
ro = ro[(ro.variant == "lr__gate") & (ro.scope == "all_query")]

sc1 = rd(E1 + "size_curves_long.tsv"); sc2 = rd(E1B + "size_curves_long.tsv")
curves = pd.concat([sc1[sc1.representation != "expression_r5000ps"],
                    sc2[sc2.representation == "expression_r5000ps"]], ignore_index=True)
curves = curves[(curves.scope == "all_query") & (curves.endpoint == MR)]
meta = sc1[["cohort", "axis", "size_label", "size_value", "mean_train_donors", "mean_train_cells"]].drop_duplicates()

ct1 = rd(E1 + "size_contrasts_long.tsv")
ct1 = ct1[ct1.scope == "all_query"].rename(columns={"representation": "left"}).assign(right="expression")
ct2 = rd(E1B + "size_contrasts_long.tsv")
ct2 = ct2[(ct2.scope == "all_query") & (ct2.right == "expression_r5000ps") & ct2.left.isin(ENC)]
keep = ["cohort", "axis", "size_label", "size_value", "left", "right", "endpoint", "estimate", "ci_low", "ci_high", "status", "test_donors"]
contr = pd.concat([ct1[keep], ct2[keep]], ignore_index=True)

# ---------------------------------------------------------------- consistency checks (logged)
for c in fs.COHORTS:
    want = fs.COHORT_N[c]
    got = "%d donors, %s cells, %d labels" % (sizes.loc[c, "donors"], format(int(sizes.loc[c, "cells"]), ","), sizes.loc[c, "fine_labels"])
    say("cohort size", c, "| assignments:", got, "| figstyle:", want, "| match:", got == want)
chk = per_donor.groupby(["cohort", "representation"]).macro_recall_all_query.mean()
st = ro[ro.endpoint == MR].set_index(["cohort", "representation"]).estimate
say("max |mean of per-donor macro recall - readout_long estimate| =", float((chk - st).abs().max()))
say("\nFull-size encoder minus baseline, percentage points (estimate [ci_low, ci_high] status):")
full = contr[(contr.size_label == "full") & (contr.axis == "donors")]
for (b, ep), g in full.groupby(["right", "endpoint"], sort=False):
    for c in fs.COHORTS:
        row = g[g.cohort == c].set_index("left").reindex(ENC)
        say("  vs %-18s %-24s %-5s " % (b, ep, c) + "  ".join(
            "%s %+.2f [%+.2f, %+.2f] %s" % (e, 100 * r.estimate, 100 * r.ci_low, 100 * r.ci_high, r.status) for e, r in row.iterrows()))
u = contr[(contr.cohort == "blood") & (contr.left == "uce33") & (contr.right == "expression_r5000ps") & (contr.endpoint == MR)]
say("\nBlood UCE 33-layer minus 5,000-gene PC baseline by size:")
for _, r in u.iterrows():
    say("  %-6s %-5s %+.2f [%+.2f, %+.2f]" % (r.axis, r.size_label, 100 * r.estimate, 100 * r.ci_low, 100 * r.ci_high))
t1 = rd(E1 + "size_trend_summary.tsv"); t1 = t1[(t1.scope == "all_query") & (t1.endpoint == MR)]
t2 = rd(E1B + "size_trend_summary.tsv"); t2 = t2[(t2.scope == "all_query") & (t2.endpoint == MR) & (t2.right == "expression_r5000ps") & t2.left.isin(ENC)]
say("\nTrend classes vs published expression:", t1.groupby(["representation", "change_class"]).size().to_dict())
say("Trend classes vs 5,000-gene PC baseline:", t2.groupby(["left", "change_class"]).size().to_dict())
say("\nLabel tertile recall (mean of per-label pooled recall, %):")
say((tert.assign(mean_label_recall=100 * tert.mean_label_recall)
     .pivot_table(index=["cohort", "tertile", "n_labels"], columns="representation", values="mean_label_recall").round(1)).to_string())

# ---------------------------------------------------------------- figure
rng = np.random.default_rng(20261129)
H = 215 * fs.MM
fig = plt.figure(figsize=(fs.FULL_WIDTH, H), layout="constrained")
fig.get_layout_engine().set(rect=(0, 0, 0.972, 1), w_pad=1.2 / 72, h_pad=2.5 / 72, wspace=0.015, hspace=0.035)
gs = fig.add_gridspec(3, 1, height_ratios=[35, 48, 96])
letters = {}

# ---- A: rank-frequency of fine labels
gsAB = gs[0].subgridspec(1, 4, width_ratios=[1.3, 1, 1, 1])
axA = fig.add_subplot(gsAB[0])
LS = {"blood": "-", "skin": "--", "lung": ":"}
for c in fs.COHORTS:
    d = lab_counts[lab_counts.cohort == c].sort_values("rank_desc")
    axA.plot(d.rank_desc, d.cells, ls=LS[c], color="#222222", lw=1.0,
             label="%s: %d / %s / %d" % (fs.COHORT_LABEL[c], sizes.loc[c, "donors"], format(int(sizes.loc[c, "cells"]), ","),
                                         sizes.loc[c, "fine_labels"]))
axA.set_yscale("log")
axA.set_xlabel("Fine label rank [by cell count]"); axA.set_ylabel("Cells per fine label [n]")
axA.set_title("Label frequency")
axA.set_ylim(0.7, 6e4)
axA.legend(loc="upper right", fontsize=5.5, handlelength=1.8, borderaxespad=0.0, labelspacing=0.3, handletextpad=0.5,
           title="donors / cells / fine labels", title_fontsize=5.5, alignment="right")
letters["A"] = axA

# ---- B: per-donor macro recall, six representations
axB = []
for i, c in enumerate(fs.COHORTS):
    ax = fig.add_subplot(gsAB[i + 1], sharey=axB[0] if axB else None); axB.append(ax)
    n = None
    for j, rep in enumerate(fs.REPS):
        v = 100 * per_donor[(per_donor.cohort == c) & (per_donor.representation == rep)].macro_recall_all_query.values
        n = len(v)
        ax.scatter(j + rng.uniform(-0.24, 0.24, len(v)), v, s=3.2, color=fs.REP_COLOR[rep], alpha=0.45, linewidths=0, zorder=2)
        r = ro[(ro.cohort == c) & (ro.representation == rep) & (ro.endpoint == MR)].iloc[0]
        ax.errorbar(j, 100 * r.estimate, yerr=[[100 * (r.estimate - r.ci_low)], [100 * (r.ci_high - r.estimate)]], fmt="o", ms=3.4,
                    mfc="white", mec="black", mew=0.7, ecolor="black", elinewidth=0.9, zorder=4)
    ax.set_xticks(range(len(fs.REPS))); ax.set_xticklabels([])
    ax.set_xlim(-0.6, len(fs.REPS) - 0.4)
    ax.set_title("%s (n = %d test donors)" % (fs.COHORT_LABEL[c], n))
    if i == 1:
        ax.set_xlabel("Representation")
    if i:
        ax.tick_params(labelleft=False)
axB[0].set_ylabel("Macro recall per donor [%]")
letters["B"] = axB[0]

# ---- C: forest, encoder minus each expression baseline, macro recall and accuracy
gsCD = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.42])
gsC = gsCD[0].subgridspec(2, 2, height_ratios=[1, 0.13], wspace=0.05, hspace=0.0)
gsD = gsCD[1].subgridspec(1, 3)
axC = []
BASE = [("expression", "o", True, -0.17), ("expression_r5000ps", "s", False, 0.17)]
for k, (ep, ttl) in enumerate([(MR, "Macro recall"), (ACC, "Accuracy")]):
    ax = fig.add_subplot(gsC[0, k], sharey=axC[0] if axC else None); axC.append(ax)
    yt, yl, hdr = [], [], []
    for ci, c in enumerate(fs.COHORTS):
        hdr.append(len(yt)); yt.append(ci * 5 - 1); yl.append("%s (n = %d donors)" % (fs.COHORT_LABEL[c], sizes.loc[c, "donors"]))
        for ei, e in enumerate(ENC):
            y = ci * 5 + ei
            yt.append(y); yl.append(fs.REP_LABEL[e])
            for b, mk, filled, off in BASE:
                r = full[(full.cohort == c) & (full.left == e) & (full.right == b) & (full.endpoint == ep)].iloc[0]
                ax.errorbar(100 * r.estimate, y + off, xerr=[[100 * (r.estimate - r.ci_low)], [100 * (r.ci_high - r.estimate)]], fmt=mk, ms=3.0,
                            mfc=fs.REP_COLOR[e] if filled else "white", mec=fs.REP_COLOR[e], mew=0.7, ecolor=fs.REP_COLOR[e], elinewidth=0.8)
    ax.axvline(0, color="#888888", lw=0.5, zorder=0)
    ax.set_yticks(yt); ax.set_yticklabels(yl)
    for h in hdr:
        ax.get_yticklabels()[h].set_fontweight("bold"); ax.yaxis.get_major_ticks()[h].tick1line.set_visible(False)
    ax.set_ylim(13.7, -1.6)
    ax.set_title(ttl)
    ax.set_xlabel("Difference\n[percentage points]")
    if k:
        ax.tick_params(labelleft=False)
hC = [Line2D([], [], marker="o", ls="", ms=3.2, mfc="#444444", mec="#444444", label="Encoder minus " + fs.REP_LABEL["expression"]),
      Line2D([], [], marker="s", ls="", ms=3.2, mfc="white", mec="#444444", label="Encoder minus " + fs.REP_LABEL["expression_r5000ps"])]
axCl = fig.add_subplot(gsC[1, :]); axCl.axis("off")
axCl.legend(handles=hC, loc="center", fontsize=5.5, handletextpad=0.2, borderaxespad=0, labelspacing=0.25)
letters["C"] = axC[0]

# ---- D: recall by label-frequency tertile
axD = []
for i, c in enumerate(fs.COHORTS):
    ax = fig.add_subplot(gsD[i], sharey=axD[0] if axD else None); axD.append(ax)
    tl = []
    for ti, t in enumerate(TERT):
        for j, rep in enumerate(fs.REPS):
            x0 = ti + (j - 2.5) * 0.135
            v = 100 * lab_rec[(lab_rec.cohort == c) & (lab_rec.representation == rep) & (lab_rec.tertile == t)].recall.values
            ax.scatter(x0 + rng.uniform(-0.045, 0.045, len(v)), v, s=2.2, color=fs.REP_COLOR[rep], alpha=0.3, linewidths=0, zorder=2)
            m = tert[(tert.cohort == c) & (tert.representation == rep) & (tert.tertile == t)].iloc[0]
            ax.plot([x0], [100 * m.mean_label_recall], marker="D", ms=3.3, mfc=fs.REP_COLOR[rep], mec="white" if rep == "expression_r5000ps" else "black",
                    mew=0.5, zorder=4)
        tl.append("%s\n(n = %d)" % (t.capitalize(), m.n_labels))
    ax.set_xticks(range(3)); ax.set_xticklabels(tl)
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(-4, 104)
    ax.set_title(fs.COHORT_LABEL[c])
    if i:
        ax.tick_params(labelleft=False)
axD[0].set_ylabel("Recall per fine label [%]")
axD[1].set_xlabel("Label-frequency tertile [n = fine labels]")
letters["D"] = axD[0]


# ---- E, F: size curves
def size_x(c, axis, lab):
    m = meta[(meta.cohort == c) & (meta.axis == axis) & (meta.size_label == lab)].iloc[0]
    return m.size_value


XT = {"donors": ([0.125, 0.25, 0.5, 0.75, 1.0], ["1/8", "1/4", "1/2", "", "1"]),
      "cells": ([125, 250, 500, 1000, 2000], ["125", "250", "500", "1,000", "2,000"])}


def style_x(ax, axis, c, labels=True):
    ax.set_xscale("log", base=2)
    xs = sorted(meta[(meta.cohort == c) & (meta.axis == axis)].size_value.unique())
    ticks, labs = XT[axis]
    use = [(t, l) for t, l in zip(ticks, labs) if any(abs(t - x) < 1e-9 for x in xs)]
    ax.set_xticks([t for t, _ in use]); ax.set_xticklabels([l for _, l in use] if labels else [])
    ax.minorticks_off()
    ax.set_xlim(xs[0] / 1.25, xs[-1] * 1.25)
    if labels and axis == "cells":
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")


def cohort_title(c, axis):
    m = meta[(meta.cohort == c) & (meta.axis == "donors")]
    if axis == "donors":
        return "%s (%.0f–%.0f donors)" % (fs.COHORT_LABEL[c], m.mean_train_donors.min(), m.mean_train_donors.max())
    return fs.COHORT_LABEL[c]


gsS = gs[2].subgridspec(3, 7, width_ratios=[1, 1, 1, 0.16, 1, 1, 1], height_ratios=[33, 30, 33])
COL = {("donors", i): i for i in range(3)}; COL.update({("cells", i): 4 + i for i in range(3)})
XLAB = {"donors": "Share of training donors [fraction]", "cells": "Cells per training donor [n]"}
axEF = []
for axis in ["donors", "cells"]:
    for i, c in enumerate(fs.COHORTS):
        ax = fig.add_subplot(gsS[0, COL[(axis, i)]], sharey=axEF[0] if axEF else None); axEF.append(ax)
        for rep in fs.REPS:
            d = curves[(curves.cohort == c) & (curves.axis == axis) & (curves.representation == rep)].sort_values("size_value")
            ax.fill_between(d.size_value, 100 * d.min_over_orders, 100 * d.max_over_orders, color=fs.REP_COLOR[rep], alpha=0.22, lw=0)
            ax.plot(d.size_value, 100 * d.estimate, "-o", color=fs.REP_COLOR[rep], ms=1.8, lw=0.9)
        style_x(ax, axis, c)
        ax.set_title(cohort_title(c, axis))
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Macro recall [%]")
        if i == 1:
            ax.set_xlabel(XLAB[axis])
letters["E"], letters["F"] = axEF[0], axEF[3]

# ---- G: encoder minus baseline along both size axes, both baselines
ROWS = [("expression", "minus published\nexpression"), ("expression_r5000ps", "minus 5,000-gene\n50-PC expression")]
axG = {}
for ri, (b, rlab) in enumerate(ROWS):
    first = None
    for axis in ["donors", "cells"]:
        for i, c in enumerate(fs.COHORTS):
            ax = fig.add_subplot(gsS[1 + ri, COL[(axis, i)]], sharey=first); first = first or ax
            axG[(ri, axis, i)] = ax
            for e in ENC:
                d = contr[(contr.cohort == c) & (contr.axis == axis) & (contr.left == e) & (contr.right == b) & (contr.endpoint == MR)].sort_values("size_value")
                ax.fill_between(d.size_value, 100 * d.ci_low, 100 * d.ci_high, color=fs.REP_COLOR[e], alpha=0.22, lw=0)
                ax.plot(d.size_value, 100 * d.estimate, "-o", color=fs.REP_COLOR[e], ms=1.8, lw=0.9)
            ax.axhline(0, color="#888888", lw=0.5, zorder=0)
            style_x(ax, axis, c, labels=(ri == 1))
            if ri == 0:
                ax.set_title(fs.COHORT_LABEL[c])
            if i:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("Difference\n[percentage points]", fontsize=6.5)
            if ri == 1 and i == 1:
                ax.set_xlabel(XLAB[axis])
    axG[(ri, "cells", 2)].text(1.06, 0.5, rlab, transform=axG[(ri, "cells", 2)].transAxes, rotation=270, va="center", ha="left", fontsize=6, linespacing=1.0)
letters["G"] = axG[(0, "donors", 0)]

# ---- shared colour legend
hl = [Line2D([], [], marker="o", ls="-", lw=0.9, ms=3, color=fs.REP_COLOR[r], label=fs.REP_LABEL[r]) for r in fs.REPS]
fig.legend(handles=hl, loc="outside upper center", ncol=6, columnspacing=1.2, handlelength=1.4, handletextpad=0.4, fontsize=6.5)

# ---- panel letters at the left edge of each panel's tick labels
fig.draw_without_rendering()
rdr = fig.canvas.get_renderer()
for L, ax in letters.items():
    bb, ab = ax.get_tightbbox(rdr), ax.get_window_extent(rdr)
    lw_px = 9 * 0.72 * fig.dpi / 72
    fs.panel_label(ax, L, dx=(bb.x0 - ab.x0 + lw_px) / ab.width, dy=1.03)

os.makedirs(FIG + "/prerun", exist_ok=True); os.makedirs(FIG + "/logs", exist_ok=True)
fs.save(fig, FIG + "/prerun/Figure4_prerun")
open(FIG + "/logs/fig4_prerun_numbers.txt", "w").write("\n".join(LOG) + "\n")
print("saved", FIG + "/prerun/Figure4_prerun.{pdf,png}")
