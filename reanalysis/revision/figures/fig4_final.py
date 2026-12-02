"""Figure 4 (final, figstyle3): three matched cohorts, label structure and training size.

Panels: A cohort size and label frequency; B macro recall per test donor; C encoder minus expression at full size
(macro recall and accuracy, both baselines); D recall by label-frequency tertile; E encoder minus published
expression by label granularity; F macro recall by share of training donors with the differences beneath;
G the same by cells per training donor.

Every plotted number is read from a result table (fractions are converted to percent); nothing is typed in.
Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key block at the top and no explanatory text on the figure. Representations
are named in the caption and labelled directly (B: tick labels under the blood facet; C: row labels; F, G: labels beside
the lines of the lung facet of F); C carries a one-line key for circle / square, and F/G one more such line under their
level row (the difference rows share one y label). Everything removed is in final/caption_notes/Figure4.md.
Needs: scripts/derive_label_tertiles.py and scripts/derive_fig46_final_inputs.py (tables in derived/).
Run on the server:  python -B scripts/fig4_final.py
Output: final/Figure4.{pdf,png}, final/source_data/Figure4<A-G>.tsv, logs/fig4_final_checks.txt
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import transforms as mtransforms
from matplotlib.ticker import FuncFormatter, FixedLocator, MultipleLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle3 as fs
fs.apply()
import fig46_helpers as U
from fig46_helpers import rd, E1, E1B, E2, DER, ENC, MR, ACC, ML, X_LEFT, X_RIGHT, HALF_W, HEAD, HEAD_PLAIN

COH, REPS = fs.COHORTS, fs.REPS
BASES = ["expression", "expression_r5000ps"]
TERT = ["rare", "middle", "common"]
MS_DIFF = 3.0                       # one size for every interval marker of this figure
ck = U.Checks()
src = U.Source("Figure4")

# ================================================================ data
sizes = rd(DER + "cohort_sizes.tsv").set_index("cohort")
lab_counts = rd(DER + "label_counts.tsv")
lab_rec = rd(DER + "label_recall_fullsize.tsv")
tert = rd(DER + "label_tertile_recall.tsv")
levels = rd(DER + "label_level_counts.tsv")

pd1, pd2 = rd(E1 + "per_donor_scores_long.tsv"), rd(E1B + "per_donor_scores_long.tsv")
per_donor = pd.concat([pd1[pd1.variant == "lr__gate"], pd2[pd2.variant == "lr__gate"]], ignore_index=True)
ro = rd(E1B + "readout_long.tsv")
ro = ro[(ro.variant == "lr__gate") & (ro.scope == "all_query") & (ro.endpoint == MR)]

sc1, sc2 = rd(E1 + "size_curves_long.tsv"), rd(E1B + "size_curves_long.tsv")
curves = pd.concat([sc1, sc2[sc2.representation == "expression_r5000ps"]], ignore_index=True)
curves = curves[(curves.scope == "all_query") & (curves.endpoint == MR)]

ct1 = rd(E1 + "size_contrasts_long.tsv")
ct1 = ct1[ct1.scope == "all_query"].rename(columns={"representation": "left"}).assign(right="expression")
ct2 = rd(E1B + "size_contrasts_long.tsv")
ct2 = ct2[(ct2.scope == "all_query") & (ct2.right == "expression_r5000ps") & ct2.left.isin(ENC)]
keep = ["cohort", "axis", "size_label", "size_value", "left", "right", "endpoint", "estimate", "ci_low", "ci_high", "status", "test_donors"]
contr = pd.concat([ct1[keep], ct2[keep]], ignore_index=True)
full = contr[(contr.size_label == "full") & (contr.axis == "donors")]
dsz = contr[contr.endpoint == MR]

er = rd(E2 + "tables/encoder_reference.tsv")
er = er[er.endpoint == "macro_recall"].merge(levels[["cohort", "label_level", "order_coarse_to_fine", "n_labels"]], on=["cohort", "label_level"])

# ================================================================ number checks
for c, want in {"blood": (64, 64000, 71), "skin": (17, 34000, 86), "lung": (27, 27000, 57)}.items():
    ck.same("cohort size %s (donors, cells, fine labels) from assignments" % c, (int(sizes.loc[c, "donors"]), int(sizes.loc[c, "cells"]), int(sizes.loc[c, "fine_labels"])), want)
    ck.same("figstyle3 donor count %s" % c, fs.COHORT_DONORS[c], int(sizes.loc[c, "donors"]))
m = per_donor.groupby(["cohort", "representation"]).macro_recall_all_query.mean()
ck.num("B: max |mean of per-donor values - readout_long estimate|", float((m - ro.set_index(["cohort", "representation"]).estimate).abs().max()), 0, 1e-12)
WANT = {"blood": (-5.80, -12.04, 3.67, 5.59), "skin": (-11.49, -11.06, -3.84, -5.63), "lung": (-7.90, -5.59, 1.22, 0.33)}
for c in COH:
    g = full[(full.cohort == c) & (full.right == "expression") & (full.endpoint == MR)].set_index("left").estimate
    for e, w in zip(ENC, WANT[c]):
        ck.num("C: %s %s minus published expression, full size" % (c, e), 100 * g[e], w, 0.005)
u = dsz[(dsz.cohort == "blood") & (dsz.left == "uce33") & (dsz.right == "expression_r5000ps")].set_index(["axis", "size_label"]).estimate
ck.num("F: blood UCE 33-layer minus 5,000-gene PC baseline at 1/8 donors", 100 * u[("donors", "1of8")], 3.9, 0.05)
ck.num("F: blood UCE 33-layer minus 5,000-gene PC baseline at full size", 100 * u[("donors", "full")], -8.9, 0.05)
ck.num("G: full-size difference identical on the donor and the cell axis (max abs, all contrasts)", float(
    (dsz[(dsz.axis == "donors") & (dsz.size_label == "full")].set_index(["cohort", "left", "right"]).estimate
     - dsz[(dsz.axis == "cells") & (dsz.size_label == "full")].set_index(["cohort", "left", "right"]).estimate).abs().max()), 0, 1e-12)
ck.same("G: cell-axis contrasts present (cohort x encoder x baseline x size)", int(len(dsz[dsz.axis == "cells"])), 4 * 2 * (4 + 5 + 4))
t1 = rd(E1 + "size_trend_summary.tsv"); t1 = t1[(t1.scope == "all_query") & (t1.endpoint == MR)]
t2 = rd(E1B + "size_trend_summary.tsv"); t2 = t2[(t2.scope == "all_query") & (t2.endpoint == MR) & (t2.right == "expression_r5000ps") & t2.left.isin(ENC)]
ck.same("trends vs published: scGPT and both UCE toward expression", int((t1[t1.representation != "geneformer"].change_class == "toward_expression").sum()), 18)
ck.same("trends vs published: Geneformer without detectable change", int((t1[t1.representation == "geneformer"].change_class == "no_detectable_change").sum()), 5)
ck.same("trends vs 5,000-gene PC baseline (toward expression, no change, toward encoder)",
        tuple(int((t2.change_class == k).sum()) for k in ["toward_expression", "no_detectable_change", "toward_encoder"]), (21, 3, 0))
ck.same("E: label counts coarse to fine, blood", tuple(levels[levels.cohort == "blood"].sort_values("order_coarse_to_fine").n_labels), (9, 29, 71))
ck.same("E: label counts coarse to fine, skin", tuple(levels[levels.cohort == "skin"].sort_values("order_coarse_to_fine").n_labels), (16, 86))
ck.same("E: label counts coarse to fine, lung", tuple(levels[levels.cohort == "lung"].sort_values("order_coarse_to_fine").n_labels), (27, 57))
fine = er[er.level_role == "fine (primary)"].set_index(["cohort", "encoder"])
cfine = full[(full.right == "expression") & (full.endpoint == MR)].set_index(["cohort", "left"])
ck.num("E: fine-level rows of encoder_reference equal panel C (estimate)", float((fine.stored_encoder_minus_expression - cfine.estimate.reindex(fine.index)).abs().max()), 0, 1e-12)
ck.num("E: fine-level rows of encoder_reference equal panel C (interval)", float(max((fine.stored_ci_low - cfine.ci_low.reindex(fine.index)).abs().max(),
                                                                                    (fine.stored_ci_high - cfine.ci_high.reindex(fine.index)).abs().max())), 0, 1e-12)
ck.same("status column agrees with interval excluding 0 (all contrasts used)", bool(((contr.status != "not_distinguishable") == ((contr.ci_low > 0) | (contr.ci_high < 0))).all()), True)

# ================================================================ page geometry [mm]
HB = 21.0                                  # B axes
C_ROW, C_STRIP, C_GAP = 3.6, 4.1, 1.3      # C: per encoder two sub-rows 1.6 mm apart
C_KEY = 3.4                                # C: one-line key (circle / square) between the title and the first strip
HD = 21.0                                  # D axes
HL, GL, SC = 30.0, 2.6, 0.6                # F, G: level axes, gap between rows, mm per percentage point
GL_KEY = 5.0                               # F, G: gap under the level row that holds the one-line circle / square key
ML_FG = 9.5                                # F, G: room left of the first facet for tick labels and a one-line y label
rng_d = {b: (5 * np.floor((100 * dsz[dsz.right == b].ci_low.min() - 1) / 5), 5 * np.ceil((100 * dsz[dsz.right == b].ci_high.max() + 1) / 5)) for b in BASES}
h_d = {b: SC * (rng_d[b][1] - rng_d[b][0]) for b in BASES}
gh = 4 * C_ROW
c_span = 2 * (gh + C_STRIP + C_GAP) + gh
Y1 = fs.MARGIN_MM                          # no figure key (amendment 2026-11-30)
B_TICKS = 10.5                             # room under B for the slanted representation names of the blood facet
Y2 = Y1 + HEAD + HB + B_TICKS + 2.6
c_top = Y2 + HEAD + C_KEY
c_bottom = c_top + c_span
Y3 = c_bottom + 8.5 + 2.8
f_top = Y3 + HEAD
HEIGHT = f_top + HL + GL_KEY + h_d[BASES[0]] + GL + h_d[BASES[1]] + 6.6 + fs.MARGIN_MM
page = U.Page(HEIGHT)

# ---------------------------------------------------------------- A  cohort size and label frequency
page.head("A", X_LEFT, Y1, "Cohort size and frequency of fine labels")
MLA = 10.8                                    # five-digit tick labels
axA = page.ax(X_LEFT + MLA, Y1 + HEAD_PLAIN, HALF_W - MLA, Y2 - 9.0 - (Y1 + HEAD_PLAIN))
curveA = {}
for c in COH:
    d = lab_counts[lab_counts.cohort == c].sort_values("rank_desc")
    curveA[c] = d
    axA.step(d.rank_desc, d.cells, where="mid", color=fs.COHORT_COLOR[c], lw=1.1)
    for _, r in d.iterrows():
        src.add("A", cohort=c, label_rank=int(r.rank_desc), cells=int(r.cells), donors_in_cohort=int(sizes.loc[c, "donors"]),
                cells_in_cohort=int(sizes.loc[c, "cells"]), fine_labels_in_cohort=int(sizes.loc[c, "fine_labels"]))
axA.set_yscale("log"); axA.set_ylim(0.7, 4e4); axA.set_xlim(0, 90)
axA.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000])); axA.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fs.fmt_int(v)))
axA.yaxis.set_minor_locator(NullLocator()); U.ticks(axA, "x", 20)
fs.light_grid(axA, "y")
axA.set_xlabel(fs.LABEL["label_rank"]); axA.set_ylabel(fs.LABEL["cells_per_label"])


def cells_at(c, rank):
    d = curveA[c]
    return float(d.cells.values[int(np.clip(round(rank), 1, len(d))) - 1])


nb, ns, nl = (len(curveA[c]) for c in COH)
# lung: the gridline at 10 cells runs through the gap between the bold name and the two lines of counts (no text on a gridline)
CNT_OFF = {"blood": -8.4, "skin": -8.4, "lung": -9.6}                 # counts below the name [pt]
PT_PER_DEC = page.ax_mm(axA)[1] * U.PT / np.log10(axA.get_ylim()[1] / axA.get_ylim()[0])
y_lung = 10 * 10 ** ((7.26 - CNT_OFF["lung"]) / 2 / PT_PER_DEC)      # name 6.5 pt bold ~ 7.3 pt deep; gridline mid-gap
POS = {"blood": (0.33 * nb, 2.6e4), "skin": (0.66 * ns, 30 * cells_at("skin", 0.66 * ns)), "lung": (3.0, y_lung)}
for c in COH:        # direct labels: a swatch of the line, the cohort name in ink, the three counts
    x, y = POS[c]
    tr = page.fig.dpi_scale_trans + mtransforms.ScaledTranslation(x, y, axA.transData)
    axA.plot([0, 3.2 * fs.MM], [-1.15 * fs.MM, -1.15 * fs.MM], transform=tr, color=fs.COHORT_COLOR[c], lw=1.6, solid_capstyle="butt", clip_on=False)
    axA.annotate(fs.COHORT_LABEL[c], xy=(x, y), xytext=(4.0 * U.PT, 0), textcoords="offset points", fontsize=fs.FS["label"], fontweight="bold", va="top", ha="left")
    axA.annotate("%s, %s cells\n%s fine labels" % (fs.fmt_n(sizes.loc[c, "donors"], "donors")[4:], fs.fmt_int(sizes.loc[c, "cells"]), fs.fmt_int(sizes.loc[c, "fine_labels"])),
                 xy=(x, y), xytext=(0, CNT_OFF[c]), textcoords="offset points", fontsize=fs.FS["annot"], va="top", ha="left", linespacing=1.15)

# ---------------------------------------------------------------- B  macro recall per test donor
page.head("B", X_RIGHT, Y1, "Macro recall per test donor")
axB = U.triple(page, X_RIGHT, Y1 + HEAD, HB)
U.strips(axB)
for ax, c in zip(axB, COH):
    for j, rep in enumerate(REPS):
        d = per_donor[(per_donor.cohort == c) & (per_donor.representation == rep)].sort_values("donor_id")
        v = 100 * d.macro_recall_all_query.values
        fs.units(ax, j, v, fs.REP_COLOR[rep], width=0.27, seed=40 + j, size=1.4, alpha=0.3)
        r = ro[(ro.cohort == c) & (ro.representation == rep)].iloc[0]
        fs.mean_marker(ax, j, 100 * r.estimate, fs.REP_COLOR[rep], lo=100 * r.ci_low, hi=100 * r.ci_high, size=3.9)
        for did, val in zip(d.donor_id, v):
            src.add("B", cohort=c, representation=rep, kind="test donor", donor_id=did, macro_recall_pct=val, ci_low_pct=np.nan, ci_high_pct=np.nan)
        src.add("B", cohort=c, representation=rep, kind="mean over donors", donor_id="", macro_recall_pct=100 * r.estimate, ci_low_pct=100 * r.ci_low, ci_high_pct=100 * r.ci_high)
    ax.set_xlim(-0.65, 5.65); fs.light_grid(ax, "y")
    # representations: short names in their colour under the blood facet only (first occurrence on the page)
    ax.set_xticks(range(len(REPS))); ax.tick_params(axis="x", length=1.5, labelbottom=(c == "blood"))
    if c == "blood":
        ax.set_xticklabels([fs.REP_SHORT[r] for r in REPS], rotation=40, ha="right", rotation_mode="anchor")
        for tl, r in zip(ax.get_xticklabels(), REPS):
            tl.set_color(fs.REP_COLOR[r])
lo, hi = 100 * per_donor.macro_recall_all_query.min(), 100 * per_donor.macro_recall_all_query.max()
axB[0].set_ylim(5 * np.floor((lo - 1) / 5), 5 * np.ceil((hi + 1) / 5)); U.ticks(axB[0], "y", 20)
axB[0].set_ylabel(fs.LABEL["macro_recall"])

# ---------------------------------------------------------------- C  forest at full size, one x scale for both endpoints
LC_KEY = 1.0
page.head("C", X_LEFT, Y2, "Encoder minus expression, full training size")
U.key_line(page, X_LEFT + LC_KEY, Y2 + 5.6, [fs.h_marker(fs.NEUTRAL["axis"], "minus " + fs.name(b), fs.BASELINE_MARKER[b], size=3.4) for b in BASES])
LC, CGAP = 13.5, 3.0
xl = {}
for ep in (MR, ACC):
    d = full[full.endpoint == ep]
    xl[ep] = (5 * np.floor((100 * d.ci_low.min() - 1) / 5), 5 * np.ceil((100 * d.ci_high.max() + 1) / 5))
mm_pp = (HALF_W - LC - CGAP) / sum(v[1] - v[0] for v in xl.values())          # the same millimetres per point in both columns
wC = {ep: mm_pp * (xl[ep][1] - xl[ep][0]) for ep in xl}
xC = {MR: X_LEFT + LC, ACC: X_LEFT + LC + wC[MR] + CGAP}
OFF = {"expression": -0.8 / C_ROW, "expression_r5000ps": 0.8 / C_ROW}
for gi, c in enumerate(COH):
    top = c_top + gi * (gh + C_STRIP + C_GAP)
    frame = page.ax(X_LEFT, top, HALF_W, gh); frame.axis("off"); frame.set_zorder(-5)
    fs.cohort_strip(frame, c, right="")
    for k, ep in enumerate((MR, ACC)):
        ax = page.ax(xC[ep], top, wC[ep], gh)
        for ei, e in enumerate(ENC):
            for b in BASES:
                r = full[(full.cohort == c) & (full.left == e) & (full.right == b) & (full.endpoint == ep)].iloc[0]
                ex = U.excl0(r.ci_low, r.ci_high)
                fs.interval_marker(ax, 100 * r.estimate, ei + OFF[b], 100 * r.ci_low, 100 * r.ci_high, fs.REP_COLOR[e], excludes_zero=ex, orient="h",
                                   size=MS_DIFF, marker=fs.BASELINE_MARKER[b])
                src.add("C", cohort=c, encoder=e, minus=b, endpoint="macro recall" if ep == MR else "accuracy", difference_pp=100 * r.estimate,
                        ci_low_pp=100 * r.ci_low, ci_high_pp=100 * r.ci_high, interval_excludes_0=ex)
        fs.zero_line(ax, "v"); fs.light_grid(ax, "x")
        ax.set_ylim(3.5, -0.5); ax.set_xlim(*xl[ep]); U.ticks(ax, "x", 10)
        ax.set_yticks(range(4)); ax.set_yticklabels([fs.REP_LABEL[e] for e in ENC] if k == 0 else [])
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        if gi < 2:
            ax.tick_params(axis="x", length=0, labelbottom=False); ax.spines["bottom"].set_visible(False)
        else:
            ax.set_xlabel(fs.diff_label("macro_recall" if ep == MR else "accuracy").replace(" [", "\n["), linespacing=1.1)
ck.info("C: one scale, %.3f mm per percentage point; macro recall axis %s (%.1f mm), accuracy axis %s (%.1f mm)" % (mm_pp, xl[MR], wC[MR], xl[ACC], wC[ACC]))

# ---------------------------------------------------------------- D  recall by label-frequency tertile (means only)
page.head("D", X_RIGHT, Y2, "Recall of fine labels by label frequency")
d_top = Y2 + HEAD
axD = U.triple(page, X_RIGHT, d_top, HD, sharex=False)
U.strips(axD)
for ax, c in zip(axD, COH):
    tl = []
    for j, rep in enumerate(REPS):
        dx = (j - 2.5) * 0.085
        means = []
        for ti, t in enumerate(TERT):
            v = 100 * lab_rec[(lab_rec.cohort == c) & (lab_rec.representation == rep) & (lab_rec.tertile == t)].recall.values
            mrow = tert[(tert.cohort == c) & (tert.representation == rep) & (tert.tertile == t)].iloc[0]
            means.append(100 * mrow.mean_label_recall)
            src.add("D", cohort=c, representation=rep, tertile=t, labels_in_tertile=int(mrow.n_labels), cells_in_tertile=int(mrow.cells),
                    mean_label_recall_pct=100 * mrow.mean_label_recall, min_label_recall_pct=v.min(), max_label_recall_pct=v.max())
            if j == 0:
                tl.append(fs.name("tertile_" + t))
                ck.info("D: %s %s tertile: %d labels, %s cells" % (c, t, int(mrow.n_labels), fs.fmt_int(mrow.cells)))
        ax.plot(np.arange(3) + dx, means, "-", color=fs.REP_COLOR[rep], lw=fs.LW["data"], zorder=3 + 0.1 * j)
        for xx, yy in zip(np.arange(3) + dx, means):
            fs.mean_marker(ax, xx, yy, fs.REP_COLOR[rep], size=3.3, halo=0.45, zorder=4 + 0.1 * j)
    ax.set_xticks(range(3)); ax.set_xticklabels(tl)
    ax.set_xlim(-0.56, 2.56); fs.light_grid(ax, "y")
for _, r in lab_rec.iterrows():        # the per-label values behind the means (not drawn)
    src.add("D_labels", cohort=r.cohort, representation=r.representation, tertile=r.tertile, fine_label=r.label, cells=int(r.n_query), recall_pct=100 * r.recall)
axD[0].set_ylim(0, 100); U.ticks(axD[0], "y", 25)
axD[0].set_ylabel(fs.LABEL["label_recall"].replace(" [", "\n["), linespacing=1.1)
axD[1].set_xlabel(fs.LABEL["tertile"])
d_end = d_top + HD + 6.4

# ---------------------------------------------------------------- E  difference by label granularity
YE = d_end + 2.4
page.head("E", X_RIGHT, YE, "Encoder minus expression by label granularity")
hE = c_bottom + 8.5 - 6.4 - (YE + HEAD)
axE = U.triple(page, X_RIGHT, YE + HEAD, hE, sharex=False)
U.strips(axE)
for ax, c in zip(axE, COH):
    lv = levels[levels.cohort == c].sort_values("order_coarse_to_fine")
    for j, e in enumerate(ENC):
        d = er[(er.cohort == c) & (er.encoder == e)].sort_values("order_coarse_to_fine")
        xs = d.n_labels.values * 1.12 ** (j - 1.5)          # dodge: four encoders share each x (e.g. Skin 16, Lung 27)
        ax.plot(xs, 100 * d.stored_encoder_minus_expression, "-", color=fs.REP_COLOR[e], lw=fs.LW["data"], zorder=2)
        for x, (_, r) in zip(xs, d.iterrows()):
            ex = U.excl0(r.stored_ci_low, r.stored_ci_high)
            fs.interval_marker(ax, x, 100 * r.stored_encoder_minus_expression, 100 * r.stored_ci_low, 100 * r.stored_ci_high, fs.REP_COLOR[e], excludes_zero=ex,
                               orient="v", size=MS_DIFF, marker=fs.BASELINE_MARKER["expression"], lw=0.8)
            src.add("E", cohort=c, encoder=e, minus="expression", label_level=r.label_level, labels_at_level=int(r.n_labels), difference_pp=100 * r.stored_encoder_minus_expression,
                    ci_low_pp=100 * r.stored_ci_low, ci_high_pp=100 * r.stored_ci_high, interval_excludes_0=ex)
    ax.set_xscale("log"); ax.set_xlim(5.5, 125)
    ax.xaxis.set_major_locator(FixedLocator(list(lv.n_labels))); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([fs.fmt_int(n) for n in lv.n_labels])
    fs.zero_line(ax, "h"); fs.light_grid(ax, "y")
    ck.info("E: %s label levels coarse to fine: %s" % (c, ", ".join("%s = %d labels" % (a, n) for a, n in zip(lv.label_level, lv.n_labels))))
hl, hh = 100 * er.stored_ci_low.min(), 100 * er.stored_ci_high.max()
axE[0].set_ylim(hl - 1.2, hh + 1.2); U.ticks(axE[0], "y", 5)
axE[0].set_ylabel(fs.diff_label().replace(" [", "\n["), linespacing=1.1)
axE[1].set_xlabel(fs.LABEL["labels"] + ", log scale")

# ---------------------------------------------------------------- F, G  levels above, differences beneath, shared x
# "3/4" sits 2.7 mm from "1": the tick stays, its label is left out (named in the caption notes)
DONOR_TICKS = ([0.125, 0.25, 0.5, 0.75, 1.0], ["1/8", "1/4", "1/2", "", "1"])


def size_axis(ax, axis, c, labels):
    ax.set_xscale("log", base=2)
    if axis == "donors":
        ticks, labs = DONOR_TICKS
    else:
        ticks = sorted(curves[(curves.cohort == c) & (curves.axis == "cells")].size_value.unique())
        labs = [fs.fmt_int(t) for t in ticks]
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(labs if labels else [])
    if not labels:
        ax.tick_params(axis="x", labelbottom=False)
    ax.set_xlim(ticks[0] / PAD, ticks[-1] * PAD)


ylo, yhi = 100 * curves.min_over_orders.min(), 100 * curves.max_over_orders.max()
YLIM_L = (5 * np.floor((ylo - 1) / 5), 5 * np.ceil((yhi + 1) / 5))
# F and G share every y axis (same limits row by row), so G carries no y tick labels and the room between the two blocks
# holds the direct labels at the line ends of F (lung facet); G uses the same colours.
GAP_FG = 1.4                                                               # gutter between the F facets [mm]
GAP_G = 2.6                                                                # gutter between the G facets: "1,000" and the next "125" stay apart
W_F = 23.0                                                                 # facet width of F [mm]
G_END = fs.WIDTH_MM - fs.MARGIN_MM - 0.7                                   # the last tick label of G ("1,000") stays inside the margin
W_FBLK = ML_FG + 3 * W_F + 2 * GAP_FG
LAB_ROOM = 17.7                                                            # F lung facet edge -> first G facet: line-end labels + 1.7 mm clear of the G ticks
XG = X_LEFT + W_FBLK + LAB_ROOM                                            # left edge of the first G facet [mm]
PAD = 1.22                                                                 # x axis of F, G: half a tick step beyond the ends, x/ PAD .. x * PAD


def log_span(axis, c):
    t = DONOR_TICKS[0] if axis == "donors" else sorted(curves[(curves.cohort == c) & (curves.axis == "cells")].size_value.unique())
    return np.log2(t[-1] / t[0]) + 2 * np.log2(PAD)


SPEC = [("F", "donors", X_LEFT, W_FBLK, ML_FG, X_LEFT, GAP_FG, "Recall and differences by training donors", fs.LABEL["train_share"]),
        ("G", "cells", XG, G_END - XG, 0.0, X_RIGHT, GAP_G, "Recall and differences by cells per donor", fs.LABEL["cells_per_donor"])]
YLAB_X = 6.3                    # the y labels of F (level row, difference rows) share one x position [mm left of the axes]
for letter, axis, x0, wblk, mlb, xhead, gap, ttl, xlab in SPEC:
    page.head(letter, xhead, Y3, ttl)
    WT = [log_span(axis, c) for c in COH]          # facet widths proportional to the axis span: one mm per doubling in all facets
    ck.info("%s: facet widths proportional to the log2 span of the size axis %s; %.2f mm per doubling; gutter %.1f mm" % (
        letter, ", ".join("%.2f" % v for v in WT), (wblk - mlb - 2 * gap) / sum(WT), gap))
    axL = U.triple(page, x0, f_top, HL, width=wblk, gap=gap, sharex=False, ml=mlb, weights=WT)
    U.strips(axL)
    for ax, c in zip(axL, COH):
        for rep in REPS:
            d = curves[(curves.cohort == c) & (curves.axis == axis) & (curves.representation == rep)].sort_values("size_value")
            col = fs.REP_COLOR[rep]
            ax.plot(d.size_value, 100 * d.estimate, "-", color=col, lw=fs.LW["data"], zorder=2)
            for _, r in d.iterrows():        # range over the ten random orders as a bar; the marker is always solid
                ax.plot([r.size_value] * 2, [100 * r.min_over_orders, 100 * r.max_over_orders], color=col, lw=fs.LW["interval"], solid_capstyle="butt", zorder=2.1)
                src.add(letter, cohort=c, row="macro recall", representation=rep, minus="", size=r.size_label, size_value=r.size_value, value=100 * r.estimate,
                        low=100 * r.min_over_orders, high=100 * r.max_over_orders, low_high_meaning="range over %d random orders" % r.n_orders, interval_excludes_0="")
            ax.plot(d.size_value, 100 * d.estimate, ls="none", marker="o", ms=1.9, mfc=col, mec=col, zorder=2.2)
        size_axis(ax, axis, c, labels=False); fs.light_grid(ax, "y")
    axL[0].set_ylim(*YLIM_L); U.ticks(axL[0], "y", 20)
    if letter == "F":
        axL[0].set_ylabel(fs.LABEL["macro_recall"])
        axL[0].yaxis.set_label_coords(-YLAB_X / page.ax_mm(axL[0])[0], 0.5)
        # direct labels at the line ends of the lung facet, in the room between F and G
        a2 = axL[2]
        ends = []
        for rep in REPS:
            d = curves[(curves.cohort == "lung") & (curves.axis == axis) & (curves.representation == rep)].sort_values("size_value")
            ends.append((100 * d.estimate.values[-1], fs.REP_SHORT[rep], fs.REP_COLOR[rep]))
        ylab = U.end_labels(page, a2, ends, sep_mm=2.25, lead_mm=2.4, elbow_mm=0.8, above_mm=2.0)
        ck.info("F/G: room between the blocks for the line-end labels %.1f mm (F facets %.2f mm)" % (XG - (X_LEFT + W_FBLK), W_F))
        ck.same("F: direct labels at the six line ends (lung facet)", len(ylab), len(REPS))
        ck.info("F: line ends of the lung facet at full size: " + ", ".join("%s %.1f" % (t, y_) for y_, t, _ in ends))
    else:
        axL[0].tick_params(labelleft=False)
    y = f_top + HL + GL_KEY
    if letter == "F":               # one key line for the difference rows of F and G (as in C): circle / square = which baseline
        U.key_line(page, X_LEFT + ML_FG, f_top + HL + 2.5,
                   [fs.h_marker(fs.NEUTRAL["axis"], "minus " + fs.name(b), fs.BASELINE_MARKER[b], size=3.4) for b in BASES])
    rows = []
    for b in BASES:
        axs = U.triple(page, x0, y, h_d[b], width=wblk, gap=gap, sharex=False, ml=mlb, weights=WT)
        for ax, c in zip(axs, COH):
            for j, e in enumerate(ENC):
                d = dsz[(dsz.cohort == c) & (dsz.axis == axis) & (dsz.left == e) & (dsz.right == b)].sort_values("size_value")
                xs = d.size_value.values * 2 ** ((j - 1.5) * 0.12)          # dodge so that no marker hides another
                ax.plot(xs, 100 * d.estimate, "-", color=fs.REP_COLOR[e], lw=fs.LW["data"], zorder=2)
                for x, (_, r) in zip(xs, d.iterrows()):
                    ex = U.excl0(r.ci_low, r.ci_high)
                    fs.interval_marker(ax, x, 100 * r.estimate, 100 * r.ci_low, 100 * r.ci_high, fs.REP_COLOR[e], excludes_zero=ex, orient="v",
                                       size=MS_DIFF - 0.4, marker=fs.BASELINE_MARKER[b], lw=0.8, zorder=3 + 0.2 * j)
                    src.add(letter, cohort=c, row="encoder minus expression", representation=e, minus=b, size=r.size_label, size_value=r.size_value, value=100 * r.estimate,
                            low=100 * r.ci_low, high=100 * r.ci_high, low_high_meaning="95% interval", interval_excludes_0=ex)
            fs.zero_line(ax, "h"); fs.light_grid(ax, "y"); size_axis(ax, axis, c, labels=(b == BASES[-1]))
        axs[0].set_ylim(*rng_d[b]); U.ticks(axs[0], "y", 10)
        if letter != "F":
            axs[0].tick_params(labelleft=False)
        rows.append((axs, y, h_d[b]))
        y += h_d[b] + GL
    if letter == "F":               # one y label spanning both difference rows
        a0, ytop0, h0 = rows[0][0][0], rows[0][1], rows[0][2]
        ymid = (ytop0 + rows[-1][1] + rows[-1][2]) / 2
        a0.set_ylabel(fs.diff_label())
        a0.yaxis.set_label_coords(-YLAB_X / page.ax_mm(a0)[0], 1 - (ymid - ytop0) / h0)
    rows[-1][0][1].set_xlabel(xlab)

# ================================================================ save
for c in COH:
    g = er[er.cohort == c].sort_values(["order_coarse_to_fine", "encoder"])
    ck.info("E: %s " % c + "; ".join("%s(%d) " % (lvl, n) + " ".join("%s %s" % (e, fs.fmt_signed(100 * v, 2)) for e, v in zip(gg.encoder, gg.stored_encoder_minus_expression))
                                     for (lvl, n), gg in g.groupby(["label_level", "n_labels"], sort=False)))
ck.info("F/G: level axes share the range %s; difference rows %s at %.2f mm per percentage point (%.1f and %.1f mm high)" % (YLIM_L, rng_d, SC, h_d[BASES[0]], h_d[BASES[1]]))
os.makedirs(U.FIG + "/final", exist_ok=True)
rep = U.save(page, U.FIG + "/final/Figure4", ck)
for p, n in src.write(remove=("H",)):
    print("source data", os.path.basename(p), n, "rows")
bad = ck.finish(U.FIG + "/logs/fig4_final_checks.txt")
print("saved final/Figure4.{pdf,png}; page %.1f x %.1f mm; check mismatches: %d; audit errors: %d" % (page.W, page.H, bad, len(rep["errors"])))
if rep["errors"]:
    raise SystemExit("audit errors: " + "; ".join(rep["errors"]))
