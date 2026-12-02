#!/usr/bin/env python
"""Figure 3 (final art, style v3): meaning of the held-out unit, majority-class baseline and sign reversals (R1.4, R2.5).

Every plotted value is read from an existing result table (old analyses, seven retained tasks). Style and encodings: figstyle3
(ART_DIRECTION_v2.md).
Inputs : figures_v1/source_old/{fig38_retained_v1,fig456_retained_v1}/source_data, source_old/group_overlap_v1/run01
Outputs: final/Figure3.{pdf,png}; final/source_data/Figure3[A-E].tsv; logs/fig3_final_checks.tsv
Panels : A donor x group count maps (headings carry the share of scored cells from training donors, formerly panel B);
         B expression accuracy under the three splits; C the 23 comparisons, unadjusted -> baseline subtracted (reversal
         counts by minimum size in the key line, formerly panel E); D the 11 reversals with donors weighted equally;
         E accuracy against macro-recall difference.
Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key block at the top and no explanatory text in the art. Representations are
named by the row labels of C and D; the three splits are labelled once under the first task of B; headings of A keep task and
donors x groups only. Everything removed is written to final/caption_notes/Figure3.md.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle3 as fs  # noqa: E402

fs.apply()
BASE = HERE.parent
S38 = BASE / "source_old" / "fig38_retained_v1" / "source_data"
S456 = BASE / "source_old" / "fig456_retained_v1" / "source_data"
SOV = BASE / "source_old" / "group_overlap_v1" / "run01"
LOG = BASE / "logs"; OUT = BASE / "final"; SD = OUT / "source_data"
for d in (LOG, OUT, SD):
    d.mkdir(exist_ok=True)

# Display names that figstyle3 does not hold yet (Figure 3 only; to be moved into fs.NAME / fs.LABEL).
TASKS = [("b_cell", "B cell"), ("myeloid", "Myeloid"), ("t_innate", "T/innate"), ("gse84133_pancreas_donor_buffer", "Pancreas"),
         ("plasma_b_gi_secondary_control", "GI plasma/B"), ("tabula_sapiens_skin", "TS skin"), ("tabula_sapiens_endothelium_warning", "TS endothelium")]
fs.LABEL.update({
    "donor_index": "Donor [index]", "group_index": "Recorded group [index]",
    "folds_n": "Folds or\nrepeats [n]",
    "acc_diff_2l": "Accuracy difference\n[percentage points]",
    "acc_diff_donor_2l": "Accuracy difference, cell-paired,\ndonors weighted equally [percentage points]",
    "mr_diff_2l": "Macro recall difference\n[percentage points]",
})
INK, AXC, MUTED = (fs.NEUTRAL[k] for k in ("ink", "axis", "muted_text"))
TLAB = dict(TASKS); TORDER = [t for t, _ in TASKS]
METHODS = [("counts", "expression"), ("geneformer_counts", "geneformer"), ("scgpt_cp_counts", "scgpt"), ("uce_4l_counts", "uce4"), ("uce_33l_counts", "uce33")]
MREP = dict(METHODS); MORDER = [m for m, _ in METHODS]
MCOL = {m: fs.REP_COLOR[r] for m, r in METHODS}
MLAB = {m: fs.name(r) for m, r in METHODS}
SPLITS = [("random_cell", "split_random", fs.SPLIT_COLOR["random"]), ("donor_heldout", "split_donor", fs.SPLIT_COLOR["donor"]),
          ("tissue_heldout", "split_group", fs.SPLIT_COLOR["group"])]
FT, FL, FK, FA = fs.FS["tick"], fs.FS["label"], fs.FS["key"], fs.FS["annot"]
FROW = FT + 0.5                                       # row labels of the forests
LM = fs.MARGIN_MM
RM = fs.WIDTH_MM - fs.MARGIN_MM
checks, fitlog = [], []


def check(name, value, expected, tol=5e-4):
    checks.append(dict(figure="3", item=name, value_from_file=value, overview_value=expected, agree=abs(float(value) - float(expected)) <= tol))


H = 209.2; W = float(fs.WIDTH_MM)
fig = fs.figure(H)
TITLE_MAX = 45                                      # amendment 2026-11-30: one short neutral title per panel
NOTES = OUT / "caption_notes"; NOTES.mkdir(exist_ok=True)


def head(left, top, letter, title):
    assert len(title) <= TITLE_MAX, (title, len(title))
    fs.panel_head(fig, left, top, letter, title)


def axmm(left, top, width, height, **kw):
    return fs.axes_mm(fig, left, top, width, height, **kw)


def txt(x, y, s, **kw):
    kw.setdefault("fontsize", FK); kw.setdefault("va", "top"); kw.setdefault("ha", "left")
    return fig.text(x / W, 1 - y / H, s, **kw)


def tw(s, size, weight="normal"):
    t = fig.text(0, 0, s, fontsize=size, fontweight=weight)
    wpx = t.get_window_extent(fig.canvas.get_renderer()).width
    t.remove()
    return wpx / fig.dpi / fs.MM


def fits(s, size, room, what, weight="normal"):
    w_ = tw(s, size, weight)
    fitlog.append(f"{what}: {w_:.1f} mm needed, {room:.1f} mm available{'' if w_ <= room else '  <-- DOES NOT FIT'}")
    return w_ <= room


def swatch(x, y, color):
    """Small colour circle (about 1.5 mm) centred at page (x + 0.85, y) mm, before a row label. A circle, not a square: squares mean
    the 5,000-gene baseline elsewhere."""
    fig.add_artist(Line2D([(x + 0.85) / W], [1 - y / H], marker="o", ms=4.2, mfc=color, mec=color, mew=0, ls="none", transform=fig.transFigure))


def inline_key(handles, right_mm, y_mm, after_mm, what, colsp=1.3):
    """One-line panel key on the baseline of a panel title, right-aligned at right_mm; asserts that it clears the title (ends at after_mm)."""
    leg = Legend(fig, handles, [h_.get_label() for h_ in handles], loc="center right", bbox_to_anchor=(right_mm / W, 1 - y_mm / H),
                 bbox_transform=fig.transFigure, ncol=len(handles), fontsize=FK, handlelength=0.9, handletextpad=0.35, columnspacing=colsp,
                 borderpad=0, borderaxespad=0, frameon=False)
    fig.add_artist(leg)
    fig.canvas.draw()
    x0 = leg.get_window_extent(fig.canvas.get_renderer()).x0 / fig.dpi / fs.MM
    fitlog.append(f"{what}: starts at {x0:.1f} mm, title ends at {after_mm:.1f} mm")
    assert x0 >= after_mm + 2.0, fitlog[-1]
    return leg


occ = pd.read_csv(S38 / "3b_i_recorded_occupancy.csv")
ovl = pd.read_csv(SOV / "per_task.csv")
folds = pd.read_csv(S38 / "underlying_retained_folds.csv")
m8 = pd.read_csv(S38 / "8a_retained_metric_contrast.csv")
g6b = pd.read_csv(S456 / "6b.csv"); g6i = pd.read_csv(S456 / "6i.csv"); g6j = pd.read_csv(S456 / "6j.csv"); g6k = pd.read_csv(S456 / "6k.csv")

# ------------------------------------------------------------------ no figure key (amendment 2026-11-30): the page starts with panel A
y0 = LM

# ------------------------------------------------------------------ A: donor x group count maps
YA = y0
head(LM, YA, "A", "Cells per donor and recorded group")
ov = ovl.set_index("task").loc[TORDER]
dims = {}
for t in TORDER:
    o = occ[occ.task == t]
    dims[t] = (o.source_id_index.nunique(), o.group_index.nunique())
A_L, A_T, A_H = 12.0, YA + 9.2, 22.0               # one heading line per map (task, donors x groups)
SLOT_MIN, MAP_UNIT, MAP_MIN, MAP_MAX = 17.6, 1.05, 9.0, 30.0
mapw = {t: float(np.clip(dims[t][1] * MAP_UNIT, MAP_MIN, MAP_MAX)) for t in TORDER}
headw = {t: tw(TLAB[t], fs.FS["strip"], "bold") + 1.4 + tw(f"{dims[t][0]} × {dims[t][1]}", FK) for t in TORDER}   # one-line heading
# equal gutters between the seven maps: a map is widened only where its one-line heading would otherwise run into the next map
A_SPAN = RM - 1.6 - A_L                                          # the last tick label sits centred on the right edge
A_G, A_HCLR = 6.0, 3.0                                           # A_HCLR: clear space after a heading [mm]
for _ in range(50):
    slotw = {t: max(mapw[t], headw[t] + A_HCLR - A_G) for t in TORDER[:-1]}
    slotw[TORDER[-1]] = max(mapw[TORDER[-1]], headw[TORDER[-1]] - 1.6)
    A_G = (A_SPAN - sum(slotw.values())) / (len(TORDER) - 1)
mapw = slotw                                                     # map width = slot width, so every gutter is A_G
assert A_G >= 3.5, A_G
vmax = int(occ[occ.task.isin(TORDER)].n.max())
norm = fs.count_norm(1, vmax)
cmap = fs.COUNT_CMAP.copy(); cmap.set_bad("white")                               # white cells: no cells for that donor and group
x0 = A_L; arow = []
for i, t in enumerate(TORDER):
    o = occ[occ.task == t]
    M = o.pivot(index="source_id_index", columns="group_index", values="n").sort_index().sort_index(axis=1).values.astype(float)
    nd, ng = M.shape
    assert (nd, ng) == dims[t]
    ax = axmm(x0, A_T, mapw[t], A_H)
    im = ax.imshow(np.ma.masked_where(~(M > 0), M), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", extent=(0.5, ng + 0.5, nd + 0.5, 0.5))
    ax.set_xticks([1, ng]); ax.set_yticks([1, nd]); ax.tick_params(length=1.5)
    for sp in ax.spines.values():                                # thin frame, so that white (empty) cells read as part of the map
        sp.set_visible(True); sp.set_linewidth(fs.LW["hair"]); sp.set_color(fs.NEUTRAL["faint"])
    share = float(ov.loc[t, "pct_scored_with_training_donor_id"])
    head2 = f"{nd} × {ng}"                                       # the share of scored cells from training donors: caption note A
    nw = tw(TLAB[t], fs.FS["strip"], "bold")
    txt(x0, A_T - 4.0, TLAB[t], fontsize=fs.FS["strip"], fontweight="bold")
    txt(x0 + nw + 1.4, A_T - 3.85, head2, fontsize=FK)
    need_ = nw + 1.4 + tw(head2, FK); room_ = slotw[t] + (A_G - A_HCLR if i < len(TORDER) - 1 else 1.6)
    fitlog.append(f"heading A {TLAB[t]} (one line): {need_:.1f} mm needed, {room_:.1f} mm available")
    assert need_ <= room_, fitlog[-1]
    if i == 0:
        ax.set_ylabel(fs.LABEL["donor_index"])
    arow.append(o.assign(task_label=TLAB[t], donors=nd, groups=ng, filled_pairs=int((M > 0).sum()), scored_cells=int(ov.loc[t, "scored_cells"]),
                         scored_cells_from_training_donors=int(ov.loc[t, "scored_with_training_donor_id"]), percent_scored_from_training_donors=share)
                [["task", "task_label", "source_id_index", "group_index", "n", "donors", "groups", "filled_pairs", "scored_cells",
                  "scored_cells_from_training_donors", "percent_scored_from_training_donors"]])
    x0 += slotw[t] + A_G
Atab = pd.concat(arow).rename(columns={"source_id_index": "donor_index", "n": "cells"}); Atab.to_csv(SD / "Figure3A.tsv", sep="\t", index=False)
A_BOT = A_T + A_H
txt(A_L, A_BOT + 3.4, fs.LABEL["group_index"], fontsize=FL)
akey = "Headings: donors × groups · scored cells from training donors"      # former key line: caption note A
# one shared colour bar, horizontal, right-aligned with the last map, its label to the left
CB_W = 26.0
cax = axmm(RM - CB_W, A_BOT + 4.2, CB_W, 1.6)
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([1, 10, 100, 1000]); cb.set_ticklabels(["1", "10", "100", "1,000"])
cb.outline.set_linewidth(0.3); cb.ax.tick_params(length=1.5, width=0.3, labelsize=FT, pad=1.2); cb.ax.minorticks_off()
cbl = f"Cells [n], 1–{fs.fmt_int(vmax)}"
txt(RM - CB_W - 1.6, A_BOT + 5.0, cbl, fontsize=FK, ha="right", va="center_baseline")
nx = RM - CB_W - 1.6 - tw(cbl, FK) - 3.5 - tw("no cells", FK)
fig.add_artist(Rectangle(((nx - 3.0) / W, 1 - (A_BOT + 5.0 + 0.8) / H), 2.4 / W, 1.6 / H, fc="white", ec=fs.NEUTRAL["faint"], lw=fs.LW["hair"],
                         transform=fig.transFigure))
txt(nx, A_BOT + 5.0, "no cells", fontsize=FK, va="center_baseline")
ar = Atab.drop_duplicates("task").set_index("task")
check("B cell: donors", ar.loc["b_cell", "donors"], 12); check("B cell: groups", ar.loc["b_cell", "groups"], 17)
check("myeloid: groups", ar.loc["myeloid", "groups"], 16); check("GI: groups", ar.loc["plasma_b_gi_secondary_control", "groups"], 8)
check("TS endothelium: groups", ar.loc["tabula_sapiens_endothelium_warning", "groups"], 69)
check("pancreas: donors = groups = filled pairs (4)", ar.loc["gse84133_pancreas_donor_buffer", "filled_pairs"], 4)
check("colour-bar maximum (cells)", vmax, 3605)
gi = ov.loc["plasma_b_gi_secondary_control"]
check("GI: scored cells with training donor", gi.scored_with_training_donor_id, 1711); check("GI: scored cells", gi.scored_cells, 6377)
check("heading A, GI: % with training donor", round(gi.pct_scored_with_training_donor_id, 1), 26.8, 0.051)
check("heading A, pancreas: % with training donor", ov.loc["gse84133_pancreas_donor_buffer", "pct_scored_with_training_donor_id"], 0.0)
check("heading A: tasks at 100% (B cell, myeloid, T/innate, TS skin, TS endothelium)", int((ov.pct_scored_with_training_donor_id == 100).sum()), 5)
check("group folds over the seven tasks", int(ov.retained_group_folds.sum()), 40)

# ------------------------------------------------------------------ B: expression accuracy by split
YB = A_BOT + 10.0
B_TITLE = "Expression accuracy by split"
head(LM, YB, "B", B_TITLE)
ROW2_T = YB + 6.0
B_L, B_W = 14.0, 80.0
# row geometry of C (23 rows in 7 task groups) fixes the height of row 2
d = g6b.copy(); d["t"] = d.task.map(TORDER.index); d["m"] = d.method.map(MORDER.index)
d = d.sort_values(["t", "m"]).reset_index(drop=True)
assert len(d) == 23
C_PITCH, C_GGAP = 2.5, 0.9                            # less cramped rows (space freed by the key and the notes)
yy, y = [], 0.0
for i, r in d.iterrows():
    if i and r.task != d.task.iloc[i - 1]:
        y += C_GGAP
    yy.append(y + C_PITCH / 2); y += C_PITCH
d["ymm"] = yy
ROW2_H = y
axB = axmm(B_L, ROW2_T, B_W, ROW2_H)
fe = folds[folds.method == "counts"]; crow = []; cfold = []
SPLIT_EDGE = fs.NEUTRAL["reference"]
OFF = 0.27
for i, t in enumerate(TORDER):
    for k, (sp, nm, col) in enumerate(SPLITS):
        sub = fe[(fe.task == t) & (fe.split == sp)]
        v = 100 * sub.accuracy.values; xc = i + (k - 1) * OFF
        fs.units(axB, xc, v, col, width=0.075, seed=10 * i + k, alpha=0.9 if sp == "random_cell" else 0.55, size=fs.MS["unit"] + 0.2)
        mk = fs.mean_marker(axB, xc, v.mean(), col, size=fs.MS["mean"] - 0.6)
        if sp == "random_cell":                                        # the pale random-split mean gets a thin grey edge (fill unchanged)
            mk.set_markeredgecolor(SPLIT_EDGE); mk.set_markeredgewidth(0.4)
        crow.append(dict(task=t, split=sp, n=len(v), mean_accuracy_pct=v.mean()))
        cfold.append(sub.assign(task_label=TLAB[t], split_label=fs.name(nm), accuracy_pct=v, mean_accuracy_pct=v.mean(), n=len(v))[
            ["task", "task_label", "split", "split_label", "group", "accuracy_pct", "mean_accuracy_pct", "n"]])
# one-line key of the three splits on the title baseline, right-aligned with the axes (markers as drawn: mean marker size and edge)
b_key = [Line2D([], [], marker="o", ls="none", ms=fs.MS["mean"] - 0.6, mfc=col, mec=SPLIT_EDGE if sp == "random_cell" else col,
                mew=0.4 if sp == "random_cell" else 0.0, label=fs.key_label(nm)) for sp, nm, col in SPLITS]
inline_key(b_key, B_L + B_W + 1.0, YB + 1.6, LM + 5.0 + tw(B_TITLE, fs.FS["title"]), "key B (title line)", colsp=1.0)
Cm = pd.DataFrame(crow); pd.concat(cfold).rename(columns={"group": "repeat_or_fold"}).to_csv(SD / "Figure3B.tsv", sep="\t", index=False)
axB.set_xticks(range(len(TORDER))); axB.set_xticklabels([TLAB[t].replace("TS endothelium", "TS\nendothelium").replace("GI plasma/B", "GI\nplasma/B") for t in TORDER], fontsize=FT + 0.5, linespacing=1.1, va="top"); axB.tick_params(axis="x", length=0, pad=2.5)
axB.set_xlim(-0.55, len(TORDER) - 0.45); axB.set_ylim(15, 102); axB.set_yticks([20, 40, 60, 80, 100]); fs.light_grid(axB, "y")
axB.set_ylabel(fs.LABEL["accuracy"])
for t in TORDER:
    shown = TLAB[t].replace("TS endothelium", "TS\nendothelium").replace("GI plasma/B", "GI\nplasma/B")
    fits(max(shown.split("\n"), key=lambda s_: tw(s_, FT + 0.5)), FT + 0.5, B_W / len(TORDER) - 0.6, f"tick B {TLAB[t]} (slot, longest line)")
cm = Cm.set_index(["task", "split"]).mean_accuracy_pct
check("B cell expression accuracy, random %", round(cm[("b_cell", "random_cell")], 2), 89.88, 0.0051)
check("B cell expression accuracy, group holdout %", round(cm[("b_cell", "tissue_heldout")], 2), 83.92, 0.0051)
check("GI random minus group [pp]", round(cm[("plasma_b_gi_secondary_control", "random_cell")] - cm[("plasma_b_gi_secondary_control", "tissue_heldout")], 2), 0.53, 0.0051)
check("TS endothelium random minus group [pp]", round(cm[("tabula_sapiens_endothelium_warning", "random_cell")] - cm[("tabula_sapiens_endothelium_warning", "tissue_heldout")], 2), 17.20, 0.0051)
check("B: folds or repeats, B cell (random, donor, group) = 10, 11, 4 -> 10114",
      int("".join(str(int(Cm[(Cm.task == "b_cell") & (Cm.split == s_)].n.iloc[0])) for s_, _, _ in SPLITS)), 10114)

# ------------------------------------------------------------------ C: 23 comparisons, unadjusted -> majority-class baseline subtracted
C_X = B_L + B_W + 4.5
nrev = int(d.prior_adjustment_reverses_direction.sum())
head(C_X, YB, "C", "Random-split minus group-holdout accuracy")
task_w = max(tw(TLAB[t], FROW, "bold") for t in TORDER)
meth_w = max(tw(MLAB[m], FROW) for m in MORDER)
C_SW = C_X + task_w + 1.5                                     # colour square
C_AX = C_SW + 2.4 + meth_w + 1.8
C_AW = RM - C_AX
axC = axmm(C_AX, ROW2_T, C_AW, ROW2_H)
axC.set_ylim(ROW2_H, 0); axC.set_xlim(-14, 19.5); axC.set_yticks([]); axC.spines["left"].set_visible(False)
axC.set_xticks([-10, 0, 10]); fs.zero_line(axC); fs.light_grid(axC, "x")
for i, r in d.iterrows():
    c = MCOL[r.method]; yv = r.ymm
    if r.prior_adjustment_reverses_direction:
        fs.flag_rows(axC, yv - C_PITCH / 2, yv + C_PITCH / 2)
    long_enough = abs(r.adjusted_gap_pp - r.raw_gap_pp) * C_AW / 33.5 > 1.6          # arrow only where it has room (mm)
    fs.paired(axC, r.raw_gap_pp, yv, r.adjusted_gap_pp, yv, c, arrow=long_enough)
    if i == 0 or r.task != d.task.iloc[i - 1]:
        txt(C_X, ROW2_T + yv, TLAB[r.task], fontsize=FROW, fontweight="bold", va="center_baseline")
    swatch(C_SW, ROW2_T + yv, c)
    txt(C_SW + 2.4, ROW2_T + yv, MLAB[r.method], fontsize=FROW, va="center_baseline")
axC.set_xlabel(fs.LABEL["acc_diff_2l"], linespacing=fs.LINESPACING)
fits("Accuracy difference", FL, C_AW, "x label C (axis length)")
e = g6j[g6j.threshold_pp <= 2].sort_values("threshold_pp")
recount = [int((d.prior_adjustment_reverses_direction & (d.raw_gap_pp.abs() > th) & (d.adjusted_gap_pp.abs() > th)).sum()) for th in e.threshold_pp]
assert recount == e.events.tolist()
ev = dict(zip(e.threshold_pp, e.events))
CKEYS = [f"shaded, sign reversed: {nrev} of {len(d)}; {ev[0.5]}, {ev[1.0]} and {ev[2.0]} with both above 0.5, 1 and 2 points",
         f"shaded, sign reversed: {nrev} of {len(d)} ({ev[0.5]}, {ev[1.0]}, {ev[2.0]} with both above 0.5, 1, 2 points)"]
ckey = CKEYS[0]                                               # former key line under C: caption note C
YKEY2 = ROW2_T + ROW2_H + 6.2                                 # bottom of row 2 (two-line x label of C)
crows = d.assign(task_label=d.task.map(TLAB), method_label=d.method.map(MLAB)).rename(columns={
    "raw_gap_pp": "unadjusted_pp", "prior_gap_pp": "majority_class_baseline_pp", "adjusted_gap_pp": "baseline_subtracted_pp",
    "prior_adjustment_reverses_direction": "sign_reversed_flagged"})[["task", "task_label", "method", "method_label", "unadjusted_pp", "majority_class_baseline_pp",
                                                                      "baseline_subtracted_pp", "sign_reversed_flagged"]]
crows = pd.concat([crows.assign(part="comparison (drawn)"),
                   e.rename(columns={"threshold_pp": "minimum_absolute_difference_pp", "events": "sign_reversals", "eligible_run_keys": "comparisons"})[
                       ["minimum_absolute_difference_pp", "sign_reversals", "comparisons", "affected_tasks"]].assign(part="reversals by minimum size (key line)")])
crows.to_csv(SD / "Figure3C.tsv", sep="\t", index=False)
check("comparisons", len(d), 23); check("sign reversals (flagged rows)", nrev, 11)
for th, exp in zip(e.threshold_pp, [11, 9, 6, 0]):
    check(f"caption note C (formerly key line C): sign reversals with both sides > {th:g} pp", int(ev[th]), exp)

# ------------------------------------------------------------------ D: the 11 reversals with donors weighted equally
YD = YKEY2 + 4.3
f = g6k.copy(); f["t"] = f.task.map(TORDER.index); f["m"] = f.method.map(MORDER.index)
f = f.sort_values(["t", "m"]).reset_index(drop=True)
assert len(f) == nrev
n_keep = int(f.same_orientation.sum()); n_opp = int(f.same_orientation_opposite_intervals.sum())
D_TITLE = f"The {len(f)} reversals, donors weighted equally"
head(LM, YD, "D", D_TITLE)
ROW3_T = YD + 7.0
D_SUB, D_CGAP, D_TGAP = 2.6, 0.7, 1.0
yy, y = [], 0.0
for i, r in f.iterrows():
    if i:
        y += D_CGAP + (D_TGAP if r.task != f.task.iloc[i - 1] else 0)
    yy.append(y); y += 2 * D_SUB
f["ytop"] = yy
ROW3_H = y
D_SW = LM + task_w + 1.5
D_AX = D_SW + 2.4 + meth_w + 1.8
D_DON = C_X - 4.5                                               # right edge of D: panel E starts at the x of panel C (letters aligned)
D_AW = D_DON + 0.5 - D_AX
axD = axmm(D_AX, ROW3_T, D_AW, ROW3_H)
axD.set_ylim(ROW3_H, 0); axD.set_yticks([]); axD.spines["left"].set_visible(False)
axD.set_xlim(-27, 11.5); axD.set_xticks([-20, -10, 0, 10]); fs.zero_line(axD); fs.light_grid(axD, "x")
frow = []
for i, r in f.iterrows():
    c = MCOL[r.method]; yu = r.ytop + D_SUB / 2; ya = r.ytop + 1.5 * D_SUB; ym = yu      # labels and donors on the reference (upper) sub-row
    ex_raw = not (r.raw_ci_low <= 0 <= r.raw_ci_high); ex_adj = not (r.adjusted_ci_low <= 0 <= r.adjusted_ci_high)
    opp = ex_raw and ex_adj and (np.sign(r.raw_gap_pp_donor) != np.sign(r.adjusted_gap_pp_donor))
    assert bool(opp) == bool(r.same_orientation_opposite_intervals)
    if opp:
        fs.flag_rows(axD, r.ytop - 0.25, r.ytop + 2 * D_SUB + 0.25)
    fs.interval_marker(axD, r.raw_gap_pp_donor, yu, r.raw_ci_low, r.raw_ci_high, c, excludes_zero=ex_raw)
    fs.interval_marker(axD, r.adjusted_gap_pp_donor, ya, r.adjusted_ci_low, r.adjusted_ci_high, c, excludes_zero=ex_adj, size=fs.MS["point"] * fs.PAIR_SCALE)
    if i == 0 or r.task != f.task.iloc[i - 1]:
        txt(LM, ROW3_T + ym, TLAB[r.task], fontsize=FROW, fontweight="bold", va="center_baseline")
    swatch(D_SW, ROW3_T + ym, c)
    txt(D_SW + 2.4, ROW3_T + ym, MLAB[r.method], fontsize=FROW, va="center_baseline")   # donors and the sub-row meaning: caption note D
    frow.append(dict(task=r.task, task_label=TLAB[r.task], method=r.method, method_label=MLAB[r.method], donors=int(r.donors),
                     unadjusted_pp=r.raw_gap_pp_donor, unadjusted_lo=r.raw_ci_low, unadjusted_hi=r.raw_ci_high, unadjusted_interval_excludes_zero=ex_raw,
                     baseline_subtracted_pp=r.adjusted_gap_pp_donor, baseline_subtracted_lo=r.adjusted_ci_low, baseline_subtracted_hi=r.adjusted_ci_high,
                     baseline_subtracted_interval_excludes_zero=ex_adj, opposite_signs_kept=bool(r.same_orientation), intervals_on_opposite_sides_of_zero_flagged=bool(opp),
                     identical_before_and_after=bool(np.isclose(r.raw_gap_pp_donor, r.adjusted_gap_pp_donor))))
pd.DataFrame(frow).to_csv(SD / "Figure3D.tsv", sep="\t", index=False)
axD.set_xlabel(fs.LABEL["accuracy_difference"])                # "cell-paired, donors weighted equally": caption note D
fits(fs.LABEL["accuracy_difference"], FL, D_AW, "x label D (axis length)")
# one-line key of the two sub-rows by marker size (sizes as drawn), on the title baseline, right-aligned with the axes
d_key = [Line2D([], [], marker="o", ls="none", ms=fs.MS["point"], mfc=AXC, mec=AXC, mew=0.8, label=fs.key_label("cond_unadjusted")),
         Line2D([], [], marker="o", ls="none", ms=fs.MS["point"] * fs.PAIR_SCALE, mfc=AXC, mec=AXC, mew=0.8, label="baseline subtracted")]
inline_key(d_key, D_DON + 1.5, YD + 1.6, LM + 5.0 + tw(D_TITLE, fs.FS["title"]), "key D (title line)", colsp=1.0)
dkey = f"shaded, intervals on opposite sides of 0: {n_opp} of {len(f)}"     # former key line under D: caption note D
YKEY3 = ROW3_T + ROW3_H + 6.2
check("reversals that keep opposite signs with donors weighted equally", n_keep, 5)
check("of these, both 95% intervals on opposite sides of zero (flagged rows)", n_opp, 3)
check("D: comparisons identical before and after subtraction (GI rows)", int(pd.DataFrame(frow).identical_before_and_after.sum()), 2)

# ------------------------------------------------------------------ E: accuracy against macro recall, unadjusted and baseline subtracted
E_X = D_DON + 4.5
head(E_X, YD, "E", "Accuracy against macro-recall difference")
w = m8.pivot(index=["task", "method"], columns="split", values=["accuracy", "macro_recall"])
pw = g6i.pivot(index="task", columns="split", values=["prior_accuracy", "prior_macro_recall"])
g = pd.DataFrame({"acc_raw": 100 * (w[("accuracy", "random_cell")] - w[("accuracy", "tissue_heldout")]),
                  "mr_raw": 100 * (w[("macro_recall", "random_cell")] - w[("macro_recall", "tissue_heldout")])}).reset_index()
g["acc_prior"] = g.task.map(100 * (pw[("prior_accuracy", "random_cell")] - pw[("prior_accuracy", "tissue_heldout")]))
g["mr_prior"] = g.task.map(100 * (pw[("prior_macro_recall", "random_cell")] - pw[("prior_macro_recall", "tissue_heldout")]))
g["acc_adj"] = g.acc_raw - g.acc_prior; g["mr_adj"] = g.mr_raw - g.mr_prior
g["opposite_raw"] = np.sign(g.acc_raw) != np.sign(g.mr_raw); g["opposite_adj"] = np.sign(g.acc_adj) != np.sign(g.mr_adj)
chk = g.merge(g6b, on=["task", "method"])
assert len(chk) == 23 and np.allclose(chk.acc_raw, chk.raw_gap_pp) and np.allclose(chk.acc_adj, chk.adjusted_gap_pp)
E_L = E_X + 11.0
E_W = RM - E_L
E_HEAD, E_GAP = 4.1, 3.2                                         # E_HEAD = strip height + gap of fs.cohort_strip
E_H = (ROW3_H - 2 * E_HEAD - E_GAP) / 2
XL = (min(g.acc_raw.min(), g.acc_adj.min()) - 2.0, max(g.acc_raw.max(), g.acc_adj.max()) + 2.0)      # identical x limits
axs, erow, e_heads = [], [], []
for k, (xa, ya, oc, nm) in enumerate([("acc_raw", "mr_raw", "opposite_raw", "cond_unadjusted"), ("acc_adj", "mr_adj", "opposite_adj", "cond_baseline_subtracted")]):
    top = ROW3_T + E_HEAD + k * (E_H + E_GAP + E_HEAD)
    ax = axmm(E_L, top, E_W, E_H); axs.append(ax)
    sy = g[ya].max() - min(g[ya].min(), 0)
    yl = (min(g[ya].min() - 0.12 * sy, -0.16 * sy), g[ya].max() + 0.12 * sy)
    ax.set_xlim(*XL); ax.set_ylim(*yl)
    fs.region(ax, XL[0], 0, 0, yl[1]); fs.region(ax, 0, XL[1], yl[0], 0)          # quadrants where the two differences have opposite signs
    fs.zero_line(ax, "v"); fs.zero_line(ax, "h")
    for _, r in g.iterrows():
        ax.plot([r[xa]], [r[ya]], "o", ms=fs.MS["point"] * 1.05, mfc=MCOL[r.method], mec="white", mew=0.6, ls="none", zorder=3)
    # label only the outlying points: the two farthest from the median point (scaled by the axis ranges), once per task
    zx = (g[xa] - g[xa].median()) / (XL[1] - XL[0]); zy = (g[ya] - g[ya].median()) / (yl[1] - yl[0])
    far = g.assign(dist=np.hypot(zx, zy)).nlargest(2, "dist")
    far = far[far.dist > 0.45]
    lead = dict(arrowstyle="-", lw=0.4, color=AXC, shrinkA=0.5, shrinkB=1.6)
    for tk, grp in far.groupby("task", sort=False):
        if len(grp) == 1:                                               # one point: label to its left on the same height
            lab_xy = (grp[xa].iloc[0] - 0.06 * (XL[1] - XL[0]), grp[ya].iloc[0])
        else:                                                           # several points of one task: label below-left, a leader to each
            lab_xy = (grp[xa].min() - 0.02 * (XL[1] - XL[0]), grp[ya].min() - 0.10 * (yl[1] - yl[0]))
        for _, p_ in grp.iterrows():
            ax.annotate("", xy=(p_[xa], p_[ya]), xytext=lab_xy, arrowprops=lead)
        ax.text(lab_xy[0] - 0.006 * (XL[1] - XL[0]), lab_xy[1], TLAB[tk], fontsize=FA, ha="right", va="center")
    e_heads.append(f"{fs.name(nm, short=True)} · {int(g[oc].sum())} of {len(g)} with opposite signs")   # former heading: caption note E
    fs.cohort_strip(ax, None, right="", text=fs.name(nm, short=True), color=AXC)        # facet strip, as in Figure 8
    ax.set_xticks([-10, 0, 10])
    ystep = next(s_ for s_ in (5, 10, 20, 25, 50) if yl[1] / s_ <= 4)
    ax.set_yticks(np.arange(0, yl[1], ystep))
    fs.light_grid(ax, "y")
    if k == 0:
        plt.setp(ax.get_xticklabels(), visible=False)
    for _, r in g.iterrows():
        erow.append(dict(panel=fs.name(nm), task=r.task, task_label=TLAB[r.task], method=r.method, method_label=MLAB[r.method],
                         accuracy_difference_pp=r[xa], macro_recall_difference_pp=r[ya], opposite_signs_shaded_quadrant=bool(r[oc]),
                         labelled=r.task in set(far.task) and (r.method in set(far[far.task == r.task].method))))
axs[1].set_xlabel(fs.LABEL["accuracy_difference"])
fits(fs.LABEL["accuracy_difference"], FL, E_W, "x label E (axis length)")
txt(E_L - 8.4, ROW3_T + ROW3_H / 2, fs.LABEL["mr_diff_2l"], fontsize=FL, rotation=90, va="center", ha="center", linespacing=fs.LINESPACING)
pd.DataFrame(erow).to_csv(SD / "Figure3E.tsv", sep="\t", index=False)
check("accuracy and macro recall in opposite directions, unadjusted", int(g.opposite_raw.sum()), 4)
check("accuracy and macro recall in opposite directions, adjusted", int(g.opposite_adj.sum()), 13)

for p_ in ("Figure3F.tsv", "Figure3G.tsv"):                      # panels that no longer exist
    if (SD / p_).exists():
        (SD / p_).unlink()
# ------------------------------------------------------------------ caption notes: everything removed from the art (amendment 2026-11-30)
REP_HEX = {fs.name(r): fs.REP_COLOR[r] for _, r in METHODS}
SPLIT_HEX = {fs.key_label(nm): c for _, nm, c in SPLITS}
a_note = "; ".join(f"{TLAB[t]}: {dims[t][0]} donors × {dims[t][1]} groups, {int(ov.loc[t, 'scored_with_training_donor_id']):,} of "
                   f"{int(ov.loc[t, 'scored_cells']):,} scored cells from training donors ({float(ov.loc[t, 'pct_scored_with_training_donor_id']):.1f}%; "
                   f"printed as \"{dims[t][0]} × {dims[t][1]} · {float(ov.loc[t, 'pct_scored_with_training_donor_id']):.1f}%\"), "
                   f"{int(ov.loc[t, 'retained_group_folds'])} retained group folds" for t in TORDER)
b_note = "; ".join(f"{TLAB[t]}: " + ", ".join(f"{fs.key_label(nm)} {int(Cm[(Cm.task == t) & (Cm.split == sp)].n.iloc[0])} "
                                               f"(mean {Cm[(Cm.task == t) & (Cm.split == sp)].mean_accuracy_pct.iloc[0]:.1f}%)" for sp, nm, _ in SPLITS)
                   for t in TORDER)
b_folds = "; ".join(f"{TLAB[t]} " + ", ".join(str(int(Cm[(Cm.task == t) & (Cm.split == sp)].n.iloc[0])) for sp, _, _ in SPLITS) for t in TORDER)
c_rows = "; ".join(f"{TLAB[t]}: " + ", ".join(MLAB[m_] + (" (reversed)" if rv else "") for m_, rv in zip(gg.method, gg.prior_adjustment_reverses_direction))
                   for t, gg in d.groupby("task", sort=False))
FR = pd.DataFrame(frow)
d_rows = "; ".join(f"{r_.task_label}, {r_.method_label}: {r_.donors} donors, unadjusted {fs.fmt_signed(r_.unadjusted_pp)} "
                   f"({fs.fmt_signed(r_.unadjusted_lo)} to {fs.fmt_signed(r_.unadjusted_hi)}), baseline subtracted {fs.fmt_signed(r_.baseline_subtracted_pp)} "
                   f"({fs.fmt_signed(r_.baseline_subtracted_lo)} to {fs.fmt_signed(r_.baseline_subtracted_hi)})"
                   + (", shaded" if r_.intervals_on_opposite_sides_of_zero_flagged else "") for r_ in FR.itertuples())
nboot = sorted(set(int(x_) for x_ in f.bootstrap_replicates))
E_LAB = pd.DataFrame(erow)
e_lab = "; ".join(f"{p_}: " + ", ".join(f"{r_.task_label} {r_.method_label}" for r_ in gg[gg.labelled].itertuples()) for p_, gg in E_LAB.groupby("panel", sort=False))
NOTE3 = f"""# Figure 3 — caption notes (information removed from the art, amendment 2026-11-30)

Written by `scripts/fig3_final.py` from the same result tables as the figure. Every number below was printed on the figure before the
amendment or is needed to read a panel; the caption should carry it.

**Whole figure.** Representation colours (formerly the key at the top; the same in every figure): {", ".join(f"{k_} {v_}" for k_, v_ in REP_HEX.items())}
(Expression, published = grey; Geneformer = orange; scGPT = purple; UCE 4-layer = light blue; UCE 33-layer = dark blue). Split colours in B:
{", ".join(f"{k_} {v_}" for k_, v_ in SPLIT_HEX.items())} (light, mid and dark green). Fill rule (C has no intervals; D): a filled marker
means that the 95% interval of the difference excludes 0, an open (white-filled) marker that it includes 0. Paired conditions (C, D): the
larger marker is the unadjusted difference, the smaller marker the difference after subtracting the majority-class baseline. Accuracy
differences are random split minus group holdout, in percentage points.

**A. Cells per donor and recorded group.** One map per task: rows = donors (index), columns = recorded groups (index); cell shade = cells
of that donor and group on a logarithmic scale from 1 to {fs.fmt_int(vmax)} cells (colour bar); white cells = no cells (each map has a
thin grey frame so that empty cells read as part of it). The heading of each map gives the task and the map dimensions, donors × groups. Removed from the headings: the share of scored cells that come from donors also present in
training (formerly the line "{akey}"). Per task: {a_note}. Five tasks have 100.0% of scored cells from training donors (B cell, Myeloid,
T/innate, TS skin, TS endothelium), pancreas 0.0% and GI plasma/B 26.8%; {int(ov.retained_group_folds.sum())} retained group folds over
the seven tasks.

**B. {B_TITLE}.** Accuracy of the published expression baseline per task under a random split, a donor holdout and a group holdout
(left to right within each task; the three splits are named in the one-line key on the title line, in light, mid and dark green). Marker
with white halo = mean over folds or repeats (the pale random-split mean has a thin grey edge instead of the halo so that it stays visible
on white); small faint points = individual folds or repeats (jittered). Folds or repeats per task (random, donor, group; formerly the row
"Folds or repeats [n]" under the axis): {b_folds}. With means: {b_note}.

**C. Random-split minus group-holdout accuracy.** The {len(d)} comparisons (task × representation; the small circle before each row label
gives the representation colour): {c_rows}. Large marker = unadjusted
difference; arrow to the small marker = difference after subtracting the majority-class baseline difference (the arrow is omitted where it
would be shorter than 1.6 mm). Shaded rows = the sign of the difference reverses after subtraction: {nrev} of {len(d)}; with both the
unadjusted and the subtracted difference larger than 0.5, 1 and 2 percentage points in absolute value:
{ev[0.5]}, {ev[1.0]} and {ev[2.0]} (formerly the line "{ckey}").

**D. {D_TITLE}.** The {len(f)} sign reversals of C re-estimated cell-paired with donors weighted equally: x axis = accuracy difference,
cell-paired, donors weighted equally, random split minus group holdout [percentage points] (the x label formerly read "Accuracy difference,
cell-paired, donors weighted equally [percentage points]"). For each comparison the upper, larger marker is the unadjusted difference and the
lower, smaller marker the baseline-subtracted difference (formerly the sub-row tags "unadjusted" / "baseline subtracted"; now a one-line key
on the title line distinguishes the two by marker size); bars = 95% donor-bootstrap intervals ({", ".join(f"{x_:,}" for x_ in nboot)}
replicates; donors resampled jointly for the unadjusted and the baseline-subtracted difference; conditional on the saved predictions).
Filled marker = interval excludes 0, open marker = interval includes 0. Shaded rows = both intervals exclude 0 and lie on opposite sides
of 0: {n_opp} of {len(f)} (formerly the line "{dkey}"). {n_keep} of {len(f)} reversals keep opposite signs with donors weighted equally; for
{int(FR.identical_before_and_after.sum())} comparisons (GI plasma/B) the two estimates are identical. Donors per reversal (formerly the
column "Donors [n]") and estimates [percentage points, 95% interval]: {d_rows}.

**E. Accuracy against macro-recall difference.** One point per comparison (n = {len(g)}), coloured by representation: x = accuracy
difference, y = macro-recall difference (random split minus group holdout, percentage points); top facet (strip "Unadjusted"), unadjusted;
bottom facet (strip "Baseline subtracted"), majority-class baseline subtracted; both share the x limits. Markers have white edges so that
overlapping points stay separate. Shaded quadrants = the two differences have opposite signs (formerly the line "shaded,
quadrants of opposite sign"): {int(g.opposite_raw.sum())} of {len(g)} unadjusted and {int(g.opposite_adj.sum())} of {len(g)} baseline
subtracted (formerly in the headings "{e_heads[0]}" and "{e_heads[1]}"). Labelled points are the outlying ones ({e_lab}).
"""
(NOTES / "Figure3.md").write_text(NOTE3)
for s_ in [f"{nrev} of {len(d)}", f"{ev[0.5]}, {ev[1.0]} and {ev[2.0]}", f"{n_opp} of {len(f)}", f"{int(g.opposite_raw.sum())} of {len(g)} unadjusted",
           f"{int(g.opposite_adj.sum())} of {len(g)} baseline", "B cell 10, 11, 4", "(26.8%", "1,711 of 6,377", "Folds or repeats [n]", "Donors [n]",
           "unadjusted\" / \"baseline subtracted", "quadrants of opposite sign", akey, ckey, dkey] + e_heads + \
          [f"{r_.task_label}, {r_.method_label}: {r_.donors} donors" for r_ in FR.itertuples()]:
    check(f"caption note 3 contains: {s_}", int(s_ in NOTE3), 1)
check("caption note 3: reversal counts 11 / 9, 6 and 0", int(f"{nrev} of {len(d)}; with both" in NOTE3 and "9, 6 and 0" in NOTE3), 1)

for s_ in fitlog:
    print("  fit", s_)
print("bottom of row 3 incl. x label [mm]:", round(YKEY3, 1), "| set:", H)
fig.canvas.draw()
for t_ in fig.findobj(matplotlib.text.Text):
    if t_.get_visible() and t_.get_text().strip():
        e_ = t_.get_window_extent(fig.canvas.get_renderer())
        if e_.x1 > (W - LM) * fs.MM * fig.dpi + 0.5 or e_.x0 < LM * fs.MM * fig.dpi - 0.5 or e_.y0 < LM * fs.MM * fig.dpi - 0.5:
            print(f"  in margin: {t_.get_text()[:30]!r} x0 {e_.x0 / fig.dpi / fs.MM:.1f} x1 {e_.x1 / fig.dpi / fs.MM:.1f} mm")
fs.save(fig, str(OUT / "Figure3"))
ck = pd.DataFrame(checks); ck.to_csv(LOG / "fig3_final_checks.tsv", sep="\t", index=False)
print(ck[ck.agree == False].to_string())  # noqa: E712
print("checks:", len(ck), "disagreements:", int((ck.agree == False).sum()))  # noqa: E712
