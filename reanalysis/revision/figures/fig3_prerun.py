#!/usr/bin/env python
"""Figure 3 pre-run: meaning of the held-out unit, majority-class baseline and sign reversals (R1.4, R2.5).

Feasibility draft. Every plotted number is read from an existing result table (old analyses, seven retained tasks).
Inputs: figures_v1/source_old/{fig38_retained_v1,fig456_retained_v1}/source_data, source_old/group_overlap_v1/run01
Outputs: prerun/Figure3_prerun.{pdf,png}; derived/fig3*.tsv; logs/fig3_prerun_checks.tsv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle  # noqa: E402

figstyle.apply()
MM = figstyle.MM
BASE = HERE.parent
S38 = BASE / "source_old" / "fig38_retained_v1" / "source_data"
S456 = BASE / "source_old" / "fig456_retained_v1" / "source_data"
SOV = BASE / "source_old" / "group_overlap_v1" / "run01"
DER = BASE / "derived"; DER.mkdir(exist_ok=True)
LOG = BASE / "logs"; LOG.mkdir(exist_ok=True)
OUT = BASE / "prerun"; OUT.mkdir(exist_ok=True)

TASKS = [("b_cell", "B cell"), ("myeloid", "Myeloid"), ("t_innate", "T/innate"), ("gse84133_pancreas_donor_buffer", "Pancreas"),
         ("plasma_b_gi_secondary_control", "GI plasma/B"), ("tabula_sapiens_skin", "TS skin"),
         ("tabula_sapiens_endothelium_warning", "TS endothelium")]
TLAB = dict(TASKS); TORDER = [t for t, _ in TASKS]
METHODS = [("counts", "expression", "Expression"), ("geneformer_counts", "geneformer", "Geneformer"), ("scgpt_cp_counts", "scgpt", "scGPT"),
           ("uce_4l_counts", "uce4", "UCE 4-layer"), ("uce_33l_counts", "uce33", "UCE 33-layer")]
MCOL = {m: figstyle.REP_COLOR[k] for m, k, _ in METHODS}; MLAB = {m: l for m, _, l in METHODS}; MORDER = [m for m, _, _ in METHODS]
SPLITS = [("random_cell", "random split", "#A8A8A8"), ("donor_heldout", "donor holdout", "#1B7F79"), ("tissue_heldout", "group holdout", "#8C510A")]
checks = []


def check(name, value, expected, tol=5e-4):
    checks.append(dict(figure="3", item=name, value_from_file=value, overview_value=expected, agree=abs(float(value) - float(expected)) <= tol))


occ = pd.read_csv(S38 / "3b_i_recorded_occupancy.csv")
ovl = pd.read_csv(SOV / "per_task.csv")
folds = pd.read_csv(S38 / "underlying_retained_folds.csv")
m8 = pd.read_csv(S38 / "8a_retained_metric_contrast.csv")
g6b = pd.read_csv(S456 / "6b.csv")
g6i = pd.read_csv(S456 / "6i.csv")
g6j = pd.read_csv(S456 / "6j.csv")
g6k = pd.read_csv(S456 / "6k.csv")

fig = plt.figure(figsize=(figstyle.FULL_WIDTH, 216 * MM))
outer = fig.add_gridspec(5, 1, height_ratios=[30, 15, 40, 17, 96], hspace=0.0, left=0.06, right=0.985, top=0.957, bottom=0.085)

# ------------------------------------------------------------------ A: donor x group occupancy, seven retained tasks
gsA = outer[0].subgridspec(1, 9, width_ratios=[3.2, 3.1, 3.2, 1.7, 2.4, 1.7, 7.0, 0.05, 0.22], wspace=0.40)
vmax = occ[occ.task.isin(TORDER)].n.max()
norm = LogNorm(vmin=1, vmax=vmax); cmap = plt.get_cmap(figstyle.SEQ_CMAP).copy(); cmap.set_bad("#EFEFEF")
arows = []
for i, (t, lab) in enumerate(TASKS):
    ax = fig.add_subplot(gsA[i])
    o = occ[occ.task == t]
    M = o.pivot(index="source_id_index", columns="group_index", values="n").sort_index().sort_index(axis=1).values.astype(float)
    nd, ng = M.shape; nocc = int((M > 0).sum())
    im = ax.imshow(np.ma.masked_where(M <= 0, M), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
                   extent=(0.5, ng + 0.5, nd + 0.5, 0.5))
    ax.set_title(f"{lab}\n{nd} × {ng}; {nocc} filled", fontsize=6.5)
    ax.set_xticks([1, ng]); ax.set_yticks([1, nd]); ax.tick_params(length=1.5)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)
    if i == 0:
        ax.set_ylabel("Donor [index]"); figstyle.panel_label(ax, "A", dx=-0.38, dy=1.22)
    arows.append(dict(task=t, donors=nd, groups=ng, filled_pairs=nocc, cells=int(M.sum())))
pd.DataFrame(arows).to_csv(DER / "fig3A_occupancy_summary.tsv", sep="\t", index=False)
cax = fig.add_subplot(gsA[8]); cb = fig.colorbar(im, cax=cax); cb.set_label("Cells [count]", fontsize=6.5)
cb.outline.set_linewidth(0.4); cb.ax.tick_params(length=2, labelsize=6)
fig.text(0.50, outer[0].get_position(fig).y0 - 0.020,
         "Recorded group [index]; titles give donors × groups and the number of donor–group pairs with cells (grey, no cells)",
         ha="center", va="top", fontsize=7)
ar = pd.DataFrame(arows).set_index("task")
check("B cell: donors", ar.loc["b_cell", "donors"], 12); check("B cell: groups", ar.loc["b_cell", "groups"], 17)
check("myeloid: groups", ar.loc["myeloid", "groups"], 16); check("GI: groups", ar.loc["plasma_b_gi_secondary_control", "groups"], 8)
check("TS endothelium: groups", ar.loc["tabula_sapiens_endothelium_warning", "groups"], 69)
check("pancreas: donors = groups = filled pairs (4)", ar.loc["gse84133_pancreas_donor_buffer", "filled_pairs"], 4)

# ------------------------------------------------------------------ B: scored cells whose donor is also in training (group holdout)
gs2 = outer[2].subgridspec(1, 4, width_ratios=[26, 27, 31, 96], wspace=0.0)
axB = fig.add_subplot(gs2[1])
ov = ovl.set_index("task").loc[TORDER]
ypos = np.arange(len(TORDER))[::-1]
axB.barh(ypos, ov.pct_scored_with_training_donor_id, height=0.62, color="#6E6E6E", lw=0)
for y, (t, r) in zip(ypos, ov.iterrows()):
    axB.text(102, y, f"{int(r.scored_with_training_donor_id):,}/{int(r.scored_cells):,}", va="center", ha="left", fontsize=6, clip_on=False)
axB.set_yticks(ypos); axB.set_yticklabels([f"{TLAB[t]} ({int(ov.loc[t, 'retained_group_folds'])})" for t in TORDER])
axB.set_xlim(0, 100); axB.set_xticks([0, 50, 100]); axB.set_ylim(-0.6, len(TORDER) - 0.4)
axB.set_xlabel("Scored cells from donors that are\nalso in the training fold [%]")
axB.text(102, len(TORDER) - 0.35, "cells", fontsize=6, va="bottom", ha="left")
axB.set_title("Group holdout", fontsize=7)
figstyle.panel_label(axB, "B", dx=-0.98, dy=1.05)
gi = ov.loc["plasma_b_gi_secondary_control"]
check("GI: scored cells with training donor", gi.scored_with_training_donor_id, 1711); check("GI: scored cells", gi.scored_cells, 6377)
check("GI: % with training donor", round(gi.pct_scored_with_training_donor_id, 1), 26.8, 0.051)
check("pancreas: % with training donor", ov.loc["gse84133_pancreas_donor_buffer", "pct_scored_with_training_donor_id"], 0.0)
check("group folds over the seven tasks", int(ov.retained_group_folds.sum()), 40)

# ------------------------------------------------------------------ C: expression baseline accuracy by split, one point per fold
axC = fig.add_subplot(gs2[3])
rng = np.random.default_rng(20261129)
fe = folds[folds.method == "counts"]
crow = []
for i, t in enumerate(TORDER):
    ns = []
    for k, (sp, slab, col) in enumerate(SPLITS):
        v = 100 * fe[(fe.task == t) & (fe.split == sp)].accuracy.values
        x0 = i + (k - 1) * 0.27
        axC.scatter(x0 + rng.uniform(-0.085, 0.085, len(v)), v, s=6, color=col, alpha=0.75, lw=0, zorder=3)
        axC.plot([x0 - 0.11, x0 + 0.11], [v.mean()] * 2, color="k", lw=1.0, zorder=4)
        ns.append(len(v)); crow.append(dict(task=t, split=sp, n_folds=len(v), mean_accuracy_pct=v.mean()))
    axC.text(i, -0.20, " · ".join(str(n) for n in ns), transform=axC.get_xaxis_transform(), ha="center", va="top", fontsize=6)
C = pd.DataFrame(crow); C.to_csv(DER / "fig3C_expression_split_means.tsv", sep="\t", index=False)
axC.set_xticks(range(len(TORDER))); axC.set_xticklabels([TLAB[t] for t in TORDER])
axC.set_xlim(-0.55, len(TORDER) - 0.45); axC.set_ylabel("Accuracy, expression\nbaseline [%]")
axC.set_ylim(top=101)
axC.legend(handles=[Line2D([], [], lw=0, marker="o", ms=3, color=c, label=l) for _, l, c in SPLITS] +
           [Line2D([], [], color="k", lw=1.0, label="mean"), Line2D([], [], lw=0, label="below each task: n of repeats, donor folds, group folds")],
           loc="lower left", ncol=2, columnspacing=1.0, handletextpad=0.3)
figstyle.panel_label(axC, "C", dx=-0.10, dy=1.05)
cm = C.set_index(["task", "split"]).mean_accuracy_pct
check("B cell expression accuracy, random %", round(cm[("b_cell", "random_cell")], 2), 89.88, 0.0051)
check("B cell expression accuracy, group holdout %", round(cm[("b_cell", "tissue_heldout")], 2), 83.92, 0.0051)
check("GI random minus group [pp]", round(cm[("plasma_b_gi_secondary_control", "random_cell")] - cm[("plasma_b_gi_secondary_control", "tissue_heldout")], 2), 0.53, 0.0051)
check("TS endothelium random minus group [pp]", round(cm[("tabula_sapiens_endothelium_warning", "random_cell")] - cm[("tabula_sapiens_endothelium_warning", "tissue_heldout")], 2), 17.20, 0.0051)

# ------------------------------------------------------------------ D: 23 comparisons before and after subtracting the majority-class baseline
bot = outer[4].subgridspec(1, 5, width_ratios=[61, 6, 61, 17, 32], wspace=0.0)
gsD = bot[0].subgridspec(1, 2, width_ratios=[19, 47], wspace=0.0)
axD = fig.add_subplot(gsD[1])
d = g6b.copy()
d["t"] = d.task.map(TORDER.index); d["m"] = d.method.map(MORDER.index)
d = d.sort_values(["t", "m"]).reset_index(drop=True)
assert len(d) == 23
yy, ylab, ycol, headers = [], [], [], []
y = 0
for t in TORDER:
    headers.append((y, TLAB[t])); y -= 1
    for _, r in d[d.task == t].iterrows():
        yy.append(y); ylab.append(MLAB[r.method]); ycol.append(MCOL[r.method]); y -= 1
    y -= 0.35
d["y"] = yy
for _, r in d.iterrows():
    if r.prior_adjustment_reverses_direction:
        axD.axhspan(r.y - 0.5, r.y + 0.5, color="#F3E3B3", lw=0, zorder=0)
    axD.plot([r.raw_gap_pp, r.adjusted_gap_pp], [r.y, r.y], color=MCOL[r.method], lw=0.8, zorder=2)
    axD.plot(r.raw_gap_pp, r.y, "o", ms=3.4, mfc="white", mec=MCOL[r.method], mew=0.8, zorder=3)
    axD.plot(r.adjusted_gap_pp, r.y, "o", ms=3.4, mfc=MCOL[r.method], mec=MCOL[r.method], mew=0.8, zorder=4)
xl = (-13.5, 19)
for yh, lab in headers:
    axD.text(-0.035, yh, lab, transform=axD.get_yaxis_transform(), fontsize=6.5, fontweight="bold", va="center", ha="right")
axD.axvline(0, color="k", lw=0.5)
axD.set_yticks(d.y); axD.set_yticklabels(ylab)
for tl, c in zip(axD.get_yticklabels(), ycol):
    tl.set_color(c)
axD.set_ylim(y + 0.6, 0.7); axD.set_xlim(*xl)
axD.set_xlabel("Random-split minus group-holdout\naccuracy [percentage points]")
nrev = int(d.prior_adjustment_reverses_direction.sum())
axD.legend(handles=[Line2D([], [], lw=0, marker="o", ms=3.4, mfc="white", mec="k", mew=0.8, label="unadjusted"),
                    Line2D([], [], lw=0, marker="o", ms=3.4, mfc="k", mec="k", label="majority-class baseline subtracted"),
                    Patch(fc="#F3E3B3", ec="none", label=f"sign reversed, n = {nrev} of {len(d)}")],
           loc="upper left", bbox_to_anchor=(-0.44, -0.095), ncol=1, handletextpad=0.4, labelspacing=0.3)
figstyle.panel_label(axD, "D", dx=-0.44, dy=1.01)
d.drop(columns=["t", "m"]).to_csv(DER / "fig3D_dumbbell.tsv", sep="\t", index=False)
check("comparisons", len(d), 23); check("sign reversals", nrev, 11)

# ------------------------------------------------------------------ F: the 11 reversals with donors weighted equally
mid = bot[2].subgridspec(3, 1, height_ratios=[48, 28, 20], hspace=0.0)
gsF = mid[0].subgridspec(1, 2, width_ratios=[31, 33], wspace=0.0)
axF = fig.add_subplot(gsF[1])
f = g6k.copy(); f["t"] = f.task.map(TORDER.index); f["m"] = f.method.map(MORDER.index)
f = f.sort_values(["t", "m"]).reset_index(drop=True)
assert len(f) == nrev
n_keep = int(f.same_orientation.sum()); n_opp = int(f.same_orientation_opposite_intervals.sum())
flab = []
for i, r in f.iterrows():
    yv = len(f) - 1 - i; c = MCOL[r.method]
    axF.plot([r.raw_ci_low, r.raw_ci_high], [yv + 0.17] * 2, color=c, lw=0.8)
    axF.plot(r.raw_gap_pp_donor, yv + 0.17, "o", ms=3.2, mfc="white", mec=c, mew=0.8)
    axF.plot([r.adjusted_ci_low, r.adjusted_ci_high], [yv - 0.17] * 2, color=c, lw=0.8)
    axF.plot(r.adjusted_gap_pp_donor, yv - 0.17, "o", ms=3.2, mfc=c, mec=c, mew=0.8)
    mark = "‡" if r.same_orientation_opposite_intervals else ("†" if r.same_orientation else "")
    if mark:
        axF.text(1.02, yv, mark, transform=axF.get_yaxis_transform(), va="center", ha="left", fontsize=7)
    flab.append(f"{TLAB[r.task]}, {MLAB[r.method]} ({int(r.donors)})")
axF.axvline(0, color="k", lw=0.5)
axF.set_yticks(range(len(f))); axF.set_yticklabels(flab[::-1])
for tl, mth in zip(axF.get_yticklabels(), f.method.values[::-1]):
    tl.set_color(MCOL[mth])
axF.set_ylim(-0.6, len(f) - 0.4)
axF.set_xlabel("Random-split minus group-holdout accuracy,\ndonors weighted equally [percentage points]")
axF.set_title(f"Sign reversals, n = {len(f)}", fontsize=7)
axF.text(-1.0, -0.245, "open, unadjusted; filled, baseline subtracted;\nbars, 95% bootstrap interval; (n), donors\n"
         f"† opposite signs kept, n = {n_keep}\n‡ of these, both intervals exclude zero, n = {n_opp}",
         transform=axF.transAxes, fontsize=6, va="top", ha="left", linespacing=1.15)
figstyle.panel_label(axF, "F", dx=-0.98, dy=1.03)
f.drop(columns=["t", "m"]).to_csv(DER / "fig3F_forest.tsv", sep="\t", index=False)
check("reversals that keep opposite signs with donors weighted equally", n_keep, 5)
check("of these, both 95% intervals on opposite sides of zero", n_opp, 3)

# ------------------------------------------------------------------ E: reversals by minimum effect size on both sides
gsE = mid[2].subgridspec(1, 2, width_ratios=[31, 33], wspace=0.0)
axE = fig.add_subplot(gsE[1])
e = g6j[g6j.threshold_pp <= 2].sort_values("threshold_pp")
recount = [int((d.prior_adjustment_reverses_direction & (d.raw_gap_pp.abs() > th) & (d.adjusted_gap_pp.abs() > th)).sum()) for th in e.threshold_pp]
assert recount == e.events.tolist(), (recount, e.events.tolist())      # 6j.csv agrees with a recount from 6b.csv
axE.bar(range(len(e)), e.events, width=0.7, color="#6E6E6E", lw=0)
for x, v in enumerate(e.events):
    axE.text(x, v + 0.5, str(int(v)), ha="center", va="bottom", fontsize=6)
axE.set_xticks(range(len(e))); axE.set_xticklabels([f"> {th:g}" for th in e.threshold_pp])
axE.set_ylim(0, 14); axE.set_yticks([0, 5, 10])
axE.set_ylabel(f"Sign reversals\n[count of {int(e.eligible_run_keys.iloc[0])}]")
axE.set_xlabel("Absolute difference before and after\nadjustment [percentage points]")
figstyle.panel_label(axE, "E", dx=-0.98, dy=1.03)
for th, v, exp in zip(e.threshold_pp, e.events, [11, 9, 6, 0]):
    check(f"sign reversals with both sides > {th:g} pp", int(v), exp)

# ------------------------------------------------------------------ G: accuracy versus macro recall, same test cells
w = m8.pivot(index=["task", "method"], columns="split", values=["accuracy", "macro_recall"])
pw = g6i.pivot(index="task", columns="split", values=["prior_accuracy", "prior_macro_recall"])
g = pd.DataFrame({"acc_raw": 100 * (w[("accuracy", "random_cell")] - w[("accuracy", "tissue_heldout")]),
                  "mr_raw": 100 * (w[("macro_recall", "random_cell")] - w[("macro_recall", "tissue_heldout")])}).reset_index()
g["acc_prior"] = g.task.map(100 * (pw[("prior_accuracy", "random_cell")] - pw[("prior_accuracy", "tissue_heldout")]))
g["mr_prior"] = g.task.map(100 * (pw[("prior_macro_recall", "random_cell")] - pw[("prior_macro_recall", "tissue_heldout")]))
g["acc_adj"] = g.acc_raw - g.acc_prior; g["mr_adj"] = g.mr_raw - g.mr_prior
g["opposite_raw"] = np.sign(g.acc_raw) != np.sign(g.mr_raw); g["opposite_adj"] = np.sign(g.acc_adj) != np.sign(g.mr_adj)
chk = g.merge(g6b, on=["task", "method"])
assert len(chk) == 23 and np.allclose(chk.acc_raw, chk.raw_gap_pp) and np.allclose(chk.acc_adj, chk.adjusted_gap_pp)   # 8a + 6i reproduce 6b
g.to_csv(DER / "fig3G_metric_direction.tsv", sep="\t", index=False)
gsG = bot[4].subgridspec(3, 1, height_ratios=[36, 12, 36], hspace=0.0)
TMARK = dict(zip(TORDER, ["o", "s", "^", "D", "v", "P", "X"]))
for k, (xa, ya, oc, ttl) in enumerate([("acc_raw", "mr_raw", "opposite_raw", "Unadjusted"), ("acc_adj", "mr_adj", "opposite_adj", "Baseline subtracted")]):
    ax = fig.add_subplot(gsG[0 if k == 0 else 2])
    sx = g[xa].max() - min(g[xa].min(), 0); sy = g[ya].max() - min(g[ya].min(), 0)
    x0, x1 = min(g[xa].min() - 0.08 * sx, -0.22 * sx), max(g[xa].max() + 0.08 * sx, 0.22 * sx)
    y0, y1 = min(g[ya].min() - 0.08 * sy, -0.22 * sy), max(g[ya].max() + 0.08 * sy, 0.22 * sy)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.fill_between([x0, 0], 0, y1, color="#EDEDED", lw=0, zorder=0); ax.fill_between([0, x1], y0, 0, color="#EDEDED", lw=0, zorder=0)
    ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
    for _, r in g.iterrows():
        ax.plot(r[xa], r[ya], TMARK[r.task], ms=3.4, mfc=MCOL[r.method], mec="k" if r[oc] else MCOL[r.method], mew=0.5, alpha=0.9)
    ax.set_title(f"{ttl}: {int(g[oc].sum())} of {len(g)} opposite", fontsize=6.5)
    ax.set_ylabel("Macro recall [points]")
    if k == 1:
        ax.set_xlabel("Accuracy [percentage points]")
    else:
        figstyle.panel_label(ax, "G", dx=-0.34, dy=1.05)
ax.legend(handles=[Line2D([], [], lw=0, marker=TMARK[t], ms=3.2, mfc="#888888", mec="#888888", label=TLAB[t]) for t in TORDER] +
          [Patch(fc="#EDEDED", ec="none", label="opposite direction")],
          loc="upper left", bbox_to_anchor=(-0.45, -0.34), ncol=2, columnspacing=0.6, handletextpad=0.2, labelspacing=0.25)
check("accuracy and macro recall in opposite directions, unadjusted", int(g.opposite_raw.sum()), 4)
check("accuracy and macro recall in opposite directions, adjusted", int(g.opposite_adj.sum()), 13)

# shared method legend (bottom right)
fig.legend(handles=[Line2D([], [], lw=0, marker="o", ms=3.4, color=MCOL[m], label=MLAB[m]) for m in MORDER],
           loc="lower center", bbox_to_anchor=(0.515, 0.0), ncol=5, columnspacing=1.0, handletextpad=0.2, title=None)

figstyle.save(fig, str(OUT / "Figure3_prerun"))
ck = pd.DataFrame(checks); ck.to_csv(LOG / "fig3_prerun_checks.tsv", sep="\t", index=False)
print(ck.to_string())
print("disagreements:", int((ck.agree == False).sum()))  # noqa: E712
