"""Figure 5 (final art, figstyle3): full factorial of the expression baseline in the three matched cohorts.
Panels: A heat maps of the 32 configurations; B main effects of the five two-level factors; C shares of variance;
D configurations against the four encoders with the counts higher / interval includes 0 / lower; E recall per fine label
by label-frequency tertile for the two input families (drawn as Figure 4D).
Every plotted number is read from the E2 / E1 / E1b result tables or from derived/e2_label_tertiles.tsv.
Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key block at the top and no explanatory text on the figure. Panel A and
panel D each carry one key line beside their title (A: outline of the two named baselines; D: colours of the count
bars); the n of the strips, the ranges, the "95% interval" gutter caption, the interaction key of C and the label and cell
counts of the tertiles moved to final/caption_notes/Figure5.md. fig57_helpers.py is imported unchanged.
Polish 2026-11-30 (second pass): D group labels on one line, long-form direct labels of the two named baselines in Blood
(label_named: exhaustive placement clear of markers, lines and intervals), D 2.5 mm taller; C bars sized to the space left by
header-width number columns, headers bottom-aligned on one baseline; B facets 18 mm wide. E unchanged (shared 0-100 scale).
Run on the server:  python -B scripts/fig5_final.py
Outputs: final/Figure5.{pdf,png}, final/source_data/Figure5<panel>.tsv, logs/fig5_final_checks.txt
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, Circle
from matplotlib import transforms as mtransforms
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle3 as fs
import fig57_helpers as hp

fs.apply()
T = hp.R + "/revision/E2_expression_factorial/results/tables/"
E1T = hp.R + "/revision/E1_scale_readout/results/tables/"
E1BT = hp.R + "/revision/E1b_expression_r5000ps/results/tables/"
INK, AXC, MUTED = fs.NEUTRAL["ink"], fs.NEUTRAL["axis"], fs.NEUTRAL["muted_text"]
M = fs.MARGIN_MM

FINE = {"blood": "AIFI_L3", "skin": "Cell_type_granular_v2", "lung": "fine_label"}
NORMS = ["raw", "cp10k", "log1p_raw", "log1p_cp10k"]          # rows of A: log transform (outer) x library-size scaling (inner)
SELS = ["R1000", "L1000", "R5000", "L5000"]
REPS2 = ["G", "Ps"]
FAMILY = {"G": "standardized_genes", "Ps": "pcs_50"}
FAMILY_NAME = {"G": "cfg_std", "Ps": "cfg_pcs"}
ENC = ["geneformer", "scgpt", "uce4", "uce33"]
PUB = ("log1p_cp10k", "R1000", "G")
SECOND = ("log1p_cp10k", "R5000", "Ps")                       # E1b arm expression_r5000ps
NAMED = {PUB: "expression", SECOND: "expression_r5000ps"}
TERT = ["rare", "middle", "common"]

# ---------------------------------------------------------------- data
cells = pd.read_csv(T + "cells_long.tsv", sep="\t")
effects = pd.read_csv(T + "effects_long.tsv", sep="\t")
vshare = pd.read_csv(T + "variance_shares.tsv", sep="\t")
rng = pd.read_csv(T + "range.tsv", sep="\t")
encsum = pd.read_csv(T + "encoder_vs_cells_summary.tsv", sep="\t")
encref = pd.read_csv(T + "encoder_reference.tsv", sep="\t")
readout = pd.read_csv(E1T + "readout_long.tsv", sep="\t")
e1b = pd.read_csv(E1BT + "readout_long.tsv", sep="\t")
tert = pd.read_csv(hp.FIG + "/derived/e2_label_tertiles.tsv", sep="\t")


def fine(df, cohort, endpoint=None):
    d = df[(df.cohort == cohort) & (df.label_level == FINE[cohort])]
    return d if endpoint is None else d[d.endpoint == endpoint]


def grid32(cohort, endpoint="macro_recall"):
    d = fine(cells, cohort, endpoint)
    d = d[d.in_primary_factorial]
    assert len(d) == 32
    return d


def rng32(cohort):
    r = fine(rng, cohort, "macro_recall")
    return r[r.cell_set == "32 primary cells"].iloc[0]


enc_level = {c: readout[(readout.cohort == c) & (readout.variant == "lr__gate") & (readout.scope == "all_query") &
                        (readout.endpoint == "equal_donor_macro_recall")].set_index("representation") for c in fs.COHORTS}
EFFECTS5 = ["library_size_scaling(CP10K vs none)", "log1p(yes vs no)", "selection_criterion(log-normalised vs raw-count variance)",
            "panel_size(5000 vs 1000)", "representation(50 PCs of standardized genes vs standardized genes)"]
EFF_LABEL = ["Library-size scaling\nCP10K − none", "Log transform\nlog1p − none", "Variance criterion\nlog-normalized − raw",
             "Number of genes\n5,000 − 1,000", "Input representation\n50 PCs − standardized genes"]
TERM_FILE = {"N": "normalization", "S": "gene_selection", "I": "representation", "NxS": "normalization x gene_selection",
             "NxI": "normalization x representation", "SxI": "gene_selection x representation",
             "NxSxI": "normalization x gene_selection x representation"}
STAT = [("cells_encoder_higher", "higher", "status_higher"), ("cells_interval_includes_0", "tie", "status_tie"),
        ("cells_encoder_lower", "lower", "status_lower")]

# ---------------------------------------------------------------- checks (expected values from RESULTS_REVIEW_BY_COMMENT_CN.md)
ck = hp.Checks()
OV_RANGE = {"blood": 17.88, "skin": 10.17, "lung": 8.08}
OV_RANK = {"blood": 20, "skin": 4, "lung": 9}
OV_EFF = [(0.29, 0.53, 1.10), (1.52, 4.02, 1.35), (-2.40, -2.62, -2.68), (3.97, 1.41, 1.79), (9.30, 0.88, 0.46)]
OV_SHARE = {"blood": ("I", 72.5), "skin": ("N", 57.5), "lung": ("S", 56.6)}
OV_COUNT = {("blood", "geneformer"): (0, 0, 32), ("blood", "scgpt"): (0, 0, 32), ("blood", "uce4"): (16, 5, 11),
            ("blood", "uce33"): (19, 5, 8), ("skin", "geneformer"): (0, 0, 32), ("skin", "scgpt"): (0, 2, 30),
            ("skin", "uce4"): (8, 13, 11), ("skin", "uce33"): (4, 5, 23), ("lung", "geneformer"): (0, 2, 30),
            ("lung", "scgpt"): (0, 9, 23), ("lung", "uce4"): (20, 12, 0), ("lung", "uce33"): (15, 17, 0)}
OV_ENC = {"blood": (-5.80, -12.04, 3.67, 5.59), "skin": (-11.49, -11.06, -3.84, -5.63), "lung": (-7.90, -5.59, 1.22, 0.33)}
TERT_MEAN16 = {("blood", "rare"): (37.40, 61.74), ("blood", "common"): (73.58, 69.94), ("skin", "rare"): (36.04, 45.98),
               ("skin", "common"): (74.43, 69.54), ("lung", "rare"): (15.99, 25.71), ("lung", "common"): (87.41, 84.78)}
for i, c in enumerate(fs.COHORTS):
    r = rng32(c)
    g = grid32(c)
    gi = g.set_index(["normalization", "gene_selection", "representation"])
    pub = g[g.is_published_cell].iloc[0]
    ck.same(f"{c} donors in cells_long vs figstyle3", int(pub.donors), fs.COHORT_DONORS[c])
    ck.num(f"{c} range over 32 (range.tsv)", r["range"] * 100, OV_RANGE[c], 0.006)
    ck.num(f"{c} range recomputed from cells_long", (g.estimate.max() - g.estimate.min()) * 100, OV_RANGE[c], 0.006)
    ck.num(f"{c} published rank (range.tsv)", r.published_rank_among_primary, OV_RANK[c], 0)
    ck.num(f"{c} published rank (cells_long)", pub.rank_among_32_primary_cells, OV_RANK[c], 0)
    ck.same(f"{c} published cell is {PUB}", (pub.normalization, pub.gene_selection, pub.representation), PUB)
    b = e1b[(e1b.cohort == c) & (e1b.variant == "lr__gate") & (e1b.scope == "all_query") & (e1b.endpoint == "equal_donor_macro_recall") &
            (e1b.representation == "expression_r5000ps")]
    ck.num(f"{c} second baseline: E2 cell {SECOND} vs E1b expression_r5000ps", gi.loc[SECOND, "estimate"] * 100, round(float(b.estimate.iloc[0]) * 100, 6), 1e-5)
    e = fine(effects, c, "macro_recall")
    e = e[e.family == "binary_factorial_effect"].set_index("contrast")
    for k, nm in enumerate(EFFECTS5):
        ck.num(f"{c} main effect {nm}", e.loc[nm, "estimate"] * 100, OV_EFF[k][i], 0.006)
        ck.same(f"{c} {nm}: interval_excludes_0 agrees with the interval", bool(e.loc[nm, "interval_excludes_0"]),
                bool(e.loc[nm, "ci_low"] > 0 or e.loc[nm, "ci_high"] < 0))
    v = fine(vshare, c, "macro_recall").set_index("term").share_of_between_cell_variance * 100
    ck.num(f"{c} variance share {OV_SHARE[c][0]}", v[TERM_FILE[OV_SHARE[c][0]]], OV_SHARE[c][1], 0.06)
    ck.same(f"{c} largest variance term", v[[TERM_FILE[t] for t in fs.VARSHARE_ORDER]].idxmax(), TERM_FILE[OV_SHARE[c][0]])
    ck.num(f"{c} seven variance shares sum to 100", v[[TERM_FILE[t] for t in fs.VARSHARE_ORDER]].sum(), 100, 0.01)
    s = fine(encsum, c, "macro_recall")
    s = s[s.cell_set == "32 primary cells"].set_index("encoder")
    er = fine(encref, c, "macro_recall").set_index("encoder")
    for j, m in enumerate(ENC):
        got = (int(s.loc[m, "cells_encoder_higher"]), int(s.loc[m, "cells_interval_includes_0"]), int(s.loc[m, "cells_encoder_lower"]))
        ck.same(f"{c} {m} higher/includes 0/lower", got, OV_COUNT[(c, m)])
        ck.num(f"{c} {m} minus published", er.loc[m, "stored_encoder_minus_expression"] * 100, OV_ENC[c][j], 0.006)
        ck.num(f"{c} {m} level: E1 readout_long vs published + E2 contrast", enc_level[c].loc[m, "estimate"] * 100,
               round((pub.estimate + er.loc[m, "stored_encoder_minus_expression"]) * 100, 6), 1e-5)
    ck.num(f"{c} expression level: E1 readout_long vs E2 published cell", enc_level[c].loc["expression", "estimate"] * 100, round(pub.estimate * 100, 6), 1e-5)
    d = tert[(tert.cohort == c) & tert.in_primary_factorial]
    for t in ("rare", "common"):
        for k, rep in enumerate(REPS2):
            mval = d[(d.tertile == t) & (d.representation == rep)].mean_pooled_label_recall.mean() * 100
            ck.num(f"{c} {t} labels, {rep}: mean of the 16 configurations (stored predictions)", mval, TERT_MEAN16[(c, t)][k], 0.006)
tb = tert[(tert.cohort == "blood") & (tert.normalization == PUB[0]) & (tert.gene_selection == PUB[1])].set_index(["representation", "tertile"]).mean_pooled_label_recall * 100
for (rep, t), want in {("G", "rare"): 41.39, ("Ps", "rare"): 60.59, ("G", "common"): 73.55, ("Ps", "common"): 68.59}.items():
    ck.num(f"blood published normalization and selection, {rep}, {t} labels (stored E2 predictions)", tb[(rep, t)], want, 0.006)

# ---------------------------------------------------------------- page (no figure key: amendment 2026-11-30)
HEAD = 8.6          # panel letter line to the top of axes that carry cohort strips
cw, ch = 5.0, 4.4                       # A: heat-map cell [mm]
hB = 25.5
hD, hE = 54.5, 27.0                    # D gets the 2.5 mm freed by its one-line group labels (E keeps the shared 0-100 scale)
yA = M
yA_ax = yA + HEAD + 1.0
yA_end = yA_ax + 4 * ch + 8.6
yB = yA_end + 3.0
yB_ax = yB + HEAD
yD = yB_ax + hB + 10.5
yD_ax = yD + HEAD
yE = yD_ax + hD + 11.0
yE_ax = yE + HEAD
PAGE_H = round(yE_ax + hE + 9.6, 1)
P = hp.Page(PAGE_H)
fig = P.fig
src = hp.Source("Figure5")
MSP = fs.MS["point"] * 0.92          # one configuration


def ring(ax, x, y, r_mm, dashed=False):
    """Outline around a named configuration (solid: published, dashed: second baseline), in page millimetres so that
    it is a circle whatever the aspect of the axes; drawn as a patch, not as a hollow marker."""
    tr = fig.dpi_scale_trans + mtransforms.ScaledTranslation(x, y, ax.transData)
    ax.add_patch(Circle((0, 0), r_mm * fs.MM, transform=tr, fill=False, edgecolor=INK, linewidth=0.7 if dashed else 0.8,
                        linestyle=(0, (1.8, 1.0)) if dashed else "-", clip_on=False, zorder=7))


def cfg_point(ax, x, y, sel, rep, key=None, size=MSP, alpha=1.0, zorder=5):
    """One configuration: colour = input family (or the named baseline), shape = number of genes."""
    marker = fs.GENES_MARKER[int(sel[1:])]
    col = fs.REP_COLOR[NAMED[key]] if key in NAMED else fs.CONFIG_COLOR[FAMILY[rep]]
    s = (size * 1.3 if key in NAMED else size) * fs.MARKER_SCALE[marker]
    ax.plot([x], [y], ls="none", marker=marker, ms=s, mfc=col, mec="white", mew=0.35, alpha=alpha, zorder=zorder + (1 if key in NAMED else 0))


def key_line(x, y, handles, ha="right"):
    """One-line key of a single panel, beside its title; (x, y) = page mm of the right (or left) end and the centre line."""
    from matplotlib.legend import Legend
    leg = Legend(fig, handles, [h.get_label() for h in handles], loc="center right" if ha == "right" else "center left",
                 bbox_to_anchor=(P.fx(x), P.fy(y)), bbox_transform=fig.transFigure, ncol=len(handles), frameon=False,
                 fontsize=fs.FS["key"], handlelength=1.4, handleheight=0.8, handletextpad=0.45, columnspacing=1.4, borderpad=0, borderaxespad=0)
    fig.add_artist(leg)
    return leg


LAB_ROOM = 1.15 + 1.0 + 2.4 + 0.5       # [mm] above the centre of the second baseline in D (Blood): ring, leader, text, margin
RING_MM = 1.15


def label_named(ax, pts, lv, ymin, ymax):
    """Long-form direct labels of the two named configurations in panel D (Blood facet). Every position of the text box in
    the axes is tried; a box must stay clear of every marker, ring, encoder line, gridline, interval and the range bracket;
    the leader (a straight hairline from the ring) must stay clear of every marker and interval. Among the clear positions
    the shortest leader wins; a leader that crosses an encoder line costs 8 mm extra. Returns the collisions left (none)
    and the page-mm bottom of the highest label (the gutter separator stops below it)."""
    w_mm, h_mm = P.ax_mm(ax)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    kx, ky = w_mm / (x1 - x0), h_mm / (y1 - y0)
    X, Y = (lambda x: (x - x0) * kx), (lambda y: (y - y0) * ky)
    circles = [(X(x), Y(y), RING_MM + 0.2 if k in NAMED else 0.75, k) for x, y, k in pts]
    enc_y = [Y(lv.loc[m, "estimate"] * 100) for m in ENC]
    grid_y = [Y(t) for t in ax.get_yticks() if y0 < t < y1]
    vsegs = [(X(xg), Y(lv.loc[m, "ci_low"] * 100) - 0.3, Y(lv.loc[m, "ci_high"] * 100) + 0.3) for m, xg in zip(ENC, GUT)]
    vsegs += [(X(-0.62), Y(ymin) - 0.3, Y(ymax) + 0.3), (X(GUT0), 0.0, h_mm)]
    boxes, hits_left, out_bottom = [], [], None

    def box_hits(b, own):
        bx0, by0, bx1, by1 = b
        n = 0
        for cx, cy, rr, k in circles:
            dx, dy = max(bx0 - cx, 0, cx - bx1), max(by0 - cy, 0, cy - by1)
            n += dx * dx + dy * dy < rr * rr
        n += sum(by0 < hy < by1 for hy in enc_y + grid_y)
        n += sum(bx0 - 0.5 < vx < bx1 + 0.5 and not (vb < by0 or va_ > by1) for vx, va_, vb in vsegs if not (own == "sec" and vx == X(GUT0)))
        n += sum(not (bx1 < o[0] or bx0 > o[2] or by1 < o[1] or by0 > o[3]) for o in boxes)
        return n

    def lead_hits(p, q, own_key):
        n, cross = 0, 0
        for s in np.linspace(0, 1, 40):
            x, y = p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])
            n += sum((x - cx) ** 2 + (y - cy) ** 2 < (rr + 0.2) ** 2 for cx, cy, rr, k in circles if k != own_key)
        lo_, hi_ = sorted([p[1], q[1]])
        n += sum(min(p[0], q[0]) - 0.2 < vx < max(p[0], q[0]) + 0.2 and not (vb < lo_ or va_ > hi_) for vx, va_, vb in vsegs[:-1])
        cross = sum(lo_ < hy < hi_ for hy in enc_y)
        return n, cross

    for key, side in [(SECOND, "sec"), (PUB, "pub")]:
        s = fs.name(NAMED[key])
        t = ax.text(0, 0, s, fontsize=fs.FS["annot"])
        e = t.get_window_extent(_r)
        t.remove()
        tw, th = e.width / fig.dpi / fs.MM, e.height / fig.dpi / fs.MM
        px, py = next((X(x), Y(y)) for x, y, k in pts if k == key)
        best = None
        for bx in np.arange(0.5, w_mm - tw - 0.5, 0.25):
            for by in np.arange(0.5, h_mm - th - 0.5, 0.25):
                b = (bx - 0.25, by - 0.2, bx + tw + 0.25, by + th + 0.2)
                if box_hits(b, side):
                    continue
                qx, qy = min(max(px, b[0]), b[2]), min(max(py, b[1]), b[3])
                d = float(np.hypot(qx - px, qy - py))
                if d < RING_MM + 0.6:
                    continue
                pa = (px + (qx - px) * RING_MM / d, py + (qy - py) * RING_MM / d)
                n, cross = lead_hits(pa, (qx, qy), key)
                if n:
                    continue
                cost = d + 8.0 * cross
                if best is None or cost < best[0]:
                    best = (cost, bx, by, pa, (qx, qy), b, cross)
        if best is None:
            hits_left.append(f"no clear position for {s}")
            continue
        _, bx, by, pa, q, b, cross = best
        boxes.append(b)
        col = fs.REP_COLOR[NAMED[key]]
        ax.text(x0 + bx / kx, y0 + by / ky, s, ha="left", va="bottom", fontsize=fs.FS["annot"], color=col, zorder=7)
        ax.plot([x0 + pa[0] / kx, x0 + q[0] / kx], [y0 + pa[1] / ky, y0 + q[1] / ky], color=col, lw=fs.LW["hair"] + 0.1, zorder=6.5,
                solid_capstyle="round", clip_on=False)
        ck.info(f"D blood: label '{s}' at {bx:.1f}, {by:.1f} mm in the axes; leader {np.hypot(q[0] - pa[0], q[1] - pa[1]):.1f} mm, "
                f"crosses {cross} encoder line(s)")
        if bx < X(GUT0) < bx + tw:
            out_bottom = b[1] if out_bottom is None else min(out_bottom, b[1])
    return hits_left, out_bottom



# ================================================================ A  heat maps of the 32 configurations
P.panel("A", M, yA, "Macro recall of 32 expression configurations")
key_line(P.W - M, yA + 1.7, [Patch(facecolor="none", edgecolor=INK, linewidth=1.0, label=fs.name("expression")),
                             Patch(facecolor="none", edgecolor=INK, linewidth=0.8, linestyle=(0, (2.2, 1.3)), label=fs.name("expression_r5000ps"))])
xA0 = 28.0
pitchA = 8 * cw + 9.3
SCALING = {"raw": "none", "cp10k": "CP10K", "log1p_raw": "none", "log1p_cp10k": "CP10K"}
axA = []
for i, c in enumerate(fs.COHORTS):
    ax = P.ax(xA0 + i * pitchA, yA_ax, 8 * cw, 4 * ch)
    axA.append(ax)
    g = grid32(c)
    Mx = np.full((4, 8), np.nan)
    for _, r in g.iterrows():
        a, b = NORMS.index(r.normalization), REPS2.index(r.representation) * 4 + SELS.index(r.gene_selection)
        Mx[a, b] = r.estimate * 100
        key = (r.normalization, r.gene_selection, r.representation)
        src.add("A", cohort=c, log_transform="log1p" if r.normalization.startswith("log1p") else "none", library_size_scaling=SCALING[r.normalization],
                variance_criterion="raw" if r.gene_selection.startswith("R") else "log-normalized", number_of_genes=int(r.gene_selection[1:]),
                input_representation=fs.name(FAMILY_NAME[r.representation]), macro_recall_percent=r.estimate * 100,
                named_baseline=fs.name(NAMED[key]) if key in NAMED else "")
    assert not np.isnan(Mx).any()
    norm = plt.Normalize(Mx.min(), Mx.max())
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(3.5, -0.5)
    for a in range(4):
        for b in range(8):
            fs.level_cell(ax, b, a, Mx[a, b], norm)
    for key, ls, lw in [(PUB, "-", 1.0), (SECOND, (0, (2.2, 1.3)), 0.8)]:
        a, b = NORMS.index(key[0]), REPS2.index(key[2]) * 4 + SELS.index(key[1])
        ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=2.0, clip_on=False, zorder=5))
        ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=lw, linestyle=ls, clip_on=False, zorder=6))
    ax.axvline(3.5, color="white", linewidth=1.8)
    ax.axhline(1.5, color="white", linewidth=1.2)
    # columns: variance criterion < number of genes < input representation
    for b in range(8):
        ax.text(b, 3.5 + 0.10, "raw" if SELS[b % 4].startswith("R") else "log", ha="center", va="top", fontsize=fs.FS["tick"], color=AXC)
    for b0, k in [(0.5, "genes_1000"), (2.5, "genes_5000"), (4.5, "genes_1000"), (6.5, "genes_5000")]:
        ax.plot([b0 - 0.88, b0 + 0.88], [4.20, 4.20], color=AXC, lw=fs.LW["axis"], clip_on=False)
        ax.text(b0, 4.27, fs.name(k, short=True), ha="center", va="top", fontsize=fs.FS["tick"], color=AXC)
    for b0, rep in [(1.5, "G"), (5.5, "Ps")]:
        ax.plot([b0 - 1.88, b0 + 1.88], [4.88, 4.88], color=AXC, lw=fs.LW["axis"], clip_on=False)
        ax.text(b0, 4.95, fs.name(FAMILY_NAME[rep]), ha="center", va="top", fontsize=fs.FS["tick"], color=INK)
    if i == 0:
        for yy, txt in [(3.60, "Variance criterion"), (4.27, "Number of genes"), (4.95, "Input representation")]:
            ax.text(-0.60, yy, txt, ha="right", va="top", fontsize=fs.FS["tick"], color=AXC)
        # rows: log transform (outer bracket) x library-size scaling (row label), the two factors pooled as normalization in C
        for a, n in enumerate(NORMS):
            ax.text(-0.60, a, SCALING[n], ha="right", va="center", fontsize=fs.FS["tick"], color=AXC)
        for a0, txt in [(0.5, "none"), (2.5, "log1p")]:
            ax.plot([-1.98, -1.98], [a0 - 0.86, a0 + 0.86], color=AXC, lw=fs.LW["axis"], clip_on=False)
            ax.text(-2.14, a0, txt, ha="right", va="center", fontsize=fs.FS["tick"], color=AXC)
        # the two row factors as stacked headers, each right-aligned on its own column
        ax.text(-0.60, -0.56, "Library-size scaling", ha="right", va="bottom", fontsize=fs.FS["tick"], color=AXC)
        ax.text(-2.14, -1.16, "Log transform", ha="right", va="bottom", fontsize=fs.FS["tick"], color=AXC)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    hp.strip(P, ax, c)
    cax = P.ax(xA0 + i * pitchA + 8 * cw + 1.0, yA_ax, 1.2, 4 * ch)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=fs.SEQ_CMAP), cax=cax)
    cb.set_ticks([Mx.min(), Mx.max()])
    cb.set_ticklabels([f"{Mx.min():.1f}", f"{Mx.max():.1f}"])
    cb.ax.tick_params(labelsize=fs.FS["tick"], length=1.5, pad=1)
    cb.outline.set_linewidth(0.3)
axA[0].text(-4.30, 1.5, fs.name("var_n"), rotation=90, ha="center", va="center", fontsize=fs.FS["label"])

# ================================================================ B  main effects of the five two-level factors
P.panel("B", M, yB, "Main effects of the five two-level factors")
xB0, wB, gB = 29.5, 18.0, 2.4
eff = {c: fine(effects, c, "macro_recall").query("family == 'binary_factorial_effect'").set_index("contrast").loc[EFFECTS5] for c in fs.COHORTS}
lo_all = min(e.ci_low.min() for e in eff.values()) * 100
hi_all = max(e.ci_high.max() for e in eff.values()) * 100
axB = []
for i, c in enumerate(fs.COHORTS):
    ax = P.ax(xB0 + i * (wB + gB), yB_ax, wB, hB)
    axB.append(ax)
    fs.light_grid(ax, "x")
    fs.zero_line(ax, "v")
    for k, (nm, r) in enumerate(eff[c].iterrows()):
        fs.interval_marker(ax, r.estimate * 100, 4 - k, r.ci_low * 100, r.ci_high * 100, INK, excludes_zero=bool(r.interval_excludes_0))
        src.add("B", cohort=c, factor=EFF_LABEL[k].split("\n")[0], contrast=EFF_LABEL[k].split("\n")[1], main_effect_points=r.estimate * 100,
                ci_low=r.ci_low * 100, ci_high=r.ci_high * 100, interval_excludes_0=bool(r.interval_excludes_0))
    ax.set_ylim(-0.6, 4.6)
    ax.set_xlim(lo_all - 1.0, hi_all + 1.0)
    ax.set_xticks([-4, 0, 4, 8])
    ax.set_xticklabels(["−4", "0", "4", "8"])
    ax.set_yticks(range(5))
    ax.set_yticklabels(EFF_LABEL[::-1] if i == 0 else [], linespacing=1.12)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    hp.strip(P, ax, c)
axB[1].set_xlabel(fs.LABEL["main_effect"])

# ================================================================ C  shares of the variance between the 32 configuration means
xC = 93.5
P.panel("C", xC, yB, "Share of variance between configurations")
HEADC = [[fs.name("var_n")], ["Gene", "selection"], ["Input", "representation"], ["Interactions"]]   # lines of each column header
_r = fig.canvas.get_renderer()


def text_w_mm(s, size):
    t = fig.text(0, 0, s, fontsize=size)
    w = t.get_window_extent(_r).width / fig.dpi / fs.MM
    t.remove()
    return w


HW = [max(text_w_mm(s, fs.FS["tick"]) for s in h) for h in HEADC]
COLW = [w + 2.4 for w in HW]                            # number columns [mm] sized to their headers; numbers and headers right-aligned on the edge
x_bar = xC + 8.5
w_bar = P.W - M - x_bar - 1.0 - sum(COLW)               # the bars take the rest of the row
ck.info(f"C: stacked bars {w_bar:.1f} mm wide; number columns {', '.join('%.1f' % w for w in COLW)} mm")
axC = P.ax(x_bar, yB_ax, w_bar, hB)
x_num0 = x_bar + w_bar + 1.0
tabC = P.ax(x_num0, yB_ax, sum(COLW), hB, sharey=axC)
tabC.axis("off")
tabC.set_xlim(0, sum(COLW))
EDGE = np.cumsum(COLW) - 0.4
ROWY = {"blood": 3.6, "skin": 2.0, "lung": 0.4}
MAIN = ["N", "S", "I"]
for c in fs.COHORTS:
    v = fine(vshare, c, "macro_recall").set_index("term")
    sh = {t: v.loc[TERM_FILE[t], "share_of_between_cell_variance"] * 100 for t in fs.VARSHARE_ORDER}
    left = 0.0
    for t in fs.VARSHARE_ORDER:
        axC.barh(ROWY[c], sh[t], left=left, color=fs.VARSHARE_COLOR[t], edgecolor="white", linewidth=0.4, height=1.0)
        src.add("C", cohort=c, term=fs.name(fs.VARSHARE_NAME[t]), share_percent=sh[t], share_ci_low=v.loc[TERM_FILE[t], "share_ci_low"] * 100,
                share_ci_high=v.loc[TERM_FILE[t], "share_ci_high"] * 100)
        left += sh[t]
    inter = sum(sh[t] for t in fs.VARSHARE_ORDER if t not in MAIN)
    for j, val in enumerate([sh[t] for t in MAIN] + [inter]):
        tabC.text(EDGE[j], ROWY[c], f"{val:.1f}", ha="right", va="center", fontsize=fs.FS["annot"], color=INK if val == max(sh.values()) else AXC)
    src.add("C", cohort=c, term="Interactions (sum of four)", share_percent=inter, share_ci_low=np.nan, share_ci_high=np.nan)
perC = 6.5 / hB                                          # axC y units per mm (ylim -0.6 to 5.9)
step = 1.2 * fs.LINESPACING * fs.FS["tick"] / hp.PT * perC  # one header line
for j, (t, lines) in enumerate(zip(MAIN + [None], HEADC)):     # bottom-aligned: the last lines of all headers share one baseline
    for k, s in enumerate(reversed(lines)):
        tabC.text(EDGE[j], 4.62 + 0.45 * perC + k * step, s, ha="right", va="baseline", fontsize=fs.FS["tick"], color=AXC)
    if t:
        tabC.plot([EDGE[j] - min(8.0, HW[j]), EDGE[j]], [4.42, 4.42], color=fs.VARSHARE_COLOR[t], lw=1.6, solid_capstyle="butt", clip_on=False)
axC.set_yticks([ROWY[c] for c in fs.COHORTS])
axC.set_yticklabels([fs.name(c) for c in fs.COHORTS])
axC.set_ylim(-0.6, 5.9)
axC.set_xlim(0, 100)
axC.set_xticks([0, 50, 100])
axC.set_xlabel(fs.LABEL["share_of_variance"])
axC.tick_params(axis="y", length=0)
axC.spines["left"].set_visible(False)
for c in fs.COHORTS:             # the four interaction segments are named in the caption notes (no key under the panel)
    v = fine(vshare, c, "macro_recall").set_index("term")
    ck.info("C: %s shares [%%]: " % c + ", ".join("%s %.1f" % (fs.name(fs.VARSHARE_NAME[t], short=True), v.loc[TERM_FILE[t], "share_of_between_cell_variance"] * 100)
                                                for t in fs.VARSHARE_ORDER))

# ================================================================ D  the 32 configurations against the four encoders
P.panel("D", M, yD, "Expression configurations and encoders")
key_line(P.W - M, yD + 1.7, fs.h_palette(fs.STATUS_COLOR, {"higher": "status_higher", "tie": "status_tie", "lower": "status_lower"}))
xD0, wD, pitchD = 12.0, 34.0, 57.3
wR = 14.2                                              # column right of the plot: direct label above the count bar
GX = {("G", "1000"): 0.0, ("G", "5000"): 1.2, ("Ps", "1000"): 2.65, ("Ps", "5000"): 3.85}
GUT0, GUT = 4.45, [4.68, 4.90, 5.12, 5.34]            # gutter: one dodged position per encoder for its 95% interval
axD = []
for i, c in enumerate(fs.COHORTS):
    ax = P.ax(xD0 + i * pitchD, yD_ax, wD, hD)
    axD.append(ax)
    g = grid32(c).copy()
    lv = enc_level[c]
    lo = min(g.estimate.min(), lv.loc[ENC, "ci_low"].min()) * 100
    hi = max(g.estimate.max(), lv.loc[ENC, "ci_high"].max()) * 100
    ax.set_xlim(-0.95, 5.55)
    bot, top = lo - 0.04 * (hi - lo), hi + 0.07 * (hi - lo)
    if i == 0:                   # headroom for the one-line direct label of the second baseline above its ring
        ysec = float(g[(g.normalization == SECOND[0]) & (g.gene_selection == SECOND[1]) & (g.representation == SECOND[2])].estimate.iloc[0]) * 100
        top = max(top, (ysec - LAB_ROOM * bot / hD) / (1 - LAB_ROOM / hD))
    ax.set_ylim(bot, top)
    ax.set_yticks(np.arange(5 * np.ceil(bot / 5), top + 1e-9, 5))   # multiples of 5 inside the limits only (no tick text outside the axes)
    fs.light_grid(ax, "y")
    w_mm, h_mm = P.ax_mm(ax)
    per_mm = np.diff(ax.get_ylim())[0] / h_mm
    s = fine(encsum, c, "macro_recall")
    s = s[s.cell_set == "32 primary cells"].set_index("encoder")
    for m, xg in zip(ENC, GUT):
        col = fs.REP_COLOR[m]
        ax.axhline(lv.loc[m, "estimate"] * 100, color=col, lw=0.7, zorder=2)
        fs.level_marker(ax, xg, lv.loc[m, "estimate"] * 100, col, lv.loc[m, "ci_low"] * 100, lv.loc[m, "ci_high"] * 100, orient="v", size=2.6, lw=1.1, zorder=4)
    # right column: direct label above a three-part count bar, moved apart where two encoder lines are close
    y_lab = hp.spread([lv.loc[m, "estimate"] * 100 for m in ENC], 5.3 * per_mm, lo=ax.get_ylim()[0] + 2.4 * per_mm, hi=ax.get_ylim()[1] - 2.6 * per_mm)
    rx = P.ax(xD0 + i * pitchD + wD + 1.6, yD_ax, wR, hD, sharey=ax)
    rx.axis("off")
    rx.set_xlim(0, 32)
    for m, yl in zip(ENC, y_lab):
        col = fs.REP_COLOR[m]
        y0 = lv.loc[m, "estimate"] * 100
        ax.plot([1.0, 1.0 + 1.4 / w_mm], [y0, yl], transform=ax.get_yaxis_transform(), color=col, lw=fs.LW["connector"], clip_on=False, solid_capstyle="round")
        rx.text(0, yl + 0.35 * per_mm, fs.name(m), color=col, fontsize=fs.FS["tick"] + 0.5, ha="left", va="bottom")
        left = 0
        row = dict(cohort=c, kind="encoder", name=fs.name(m), macro_recall_percent=y0, ci_low=lv.loc[m, "ci_low"] * 100, ci_high=lv.loc[m, "ci_high"] * 100)
        for colname, key, nm in STAT:
            v = int(s.loc[m, colname])
            rx.add_patch(Rectangle((left, yl - 2.35 * per_mm), v, 2.3 * per_mm, facecolor=fs.STATUS_COLOR[key], edgecolor="white", linewidth=0.4, zorder=3))
            if v * wR / 32 >= (2.7 if v >= 10 else 1.6):
                rx.text(left + v / 2, yl - 1.25 * per_mm, str(v), ha="center", va="center", fontsize=fs.FS["annot"], color=fs.ink_on(fs.STATUS_COLOR[key]), zorder=4)
            row["configurations_" + fs.name(nm, short=True).lower().replace(" ", "_")] = v
            left += v
        assert left == 32
        src.add("D", **row)
    pts = []
    for (rep, size), x0 in GX.items():
        d = g[(g.representation == rep) & g.gene_selection.str.endswith(size)]
        assert len(d) == 8
        yv = d.estimate.to_numpy() * 100
        xv = hp.beeswarm(P, ax, x0, yv, MSP + 0.6)
        for x, y, (_, r) in zip(xv, yv, d.iterrows()):
            key = (r.normalization, r.gene_selection, rep)
            cfg_point(ax, x, y, r.gene_selection, rep, key=key)
            pts.append((x, y, key))
            src.add("D", cohort=c, kind="expression configuration", name=f"{r.normalization}|{r.gene_selection}|{rep}" + (f" ({fs.name(NAMED[key])})" if key in NAMED else ""),
                    macro_recall_percent=y, ci_low=r.ci_low * 100, ci_high=r.ci_high * 100)
    for x, y, k in pts:
        if k in NAMED:
            ring(ax, x, y, 1.15, dashed=(k == SECOND))
    r = rng32(c)
    ymin, ymax = g.estimate.min() * 100, g.estimate.max() * 100
    if i == 0:                   # long-form direct labels of the two named configurations, first facet only (rings and key elsewhere)
        hits, sep_top = label_named(ax, pts, lv, ymin, ymax)
        ck.same(f"{c} D: direct labels and leaders of the named configurations clear of markers, lines and intervals", hits, [])
    else:
        sep_top = None
    # gutter separator; in Blood it stops 0.5 mm below the label of the second baseline that runs across it
    ax.axvline(GUT0, color=fs.NEUTRAL["grid"], lw=0.5, zorder=1, ymax=1.0 if sep_top is None else (sep_top - 0.5) / h_mm)
    ax.plot([-0.62, -0.62], [ymin, ymax], color=AXC, lw=fs.LW["connector"], zorder=3)
    for yy in (ymin, ymax):
        ax.plot([-0.72, -0.52], [yy, yy], color=AXC, lw=fs.LW["connector"], zorder=3)
    src.add("D", cohort=c, kind="range of the 32 configurations [percentage points]", name="range", macro_recall_percent=r["range"] * 100, ci_low=np.nan, ci_high=np.nan)
    ax.set_xticks([GX[k] for k in GX])
    ax.set_xticklabels([fs.name("genes_1000", short=True), fs.name("genes_5000", short=True)] * 2)
    ax.tick_params(axis="x", length=0, pad=2)
    grp = []
    for x0, rep in [(0.6, "G"), (3.25, "Ps")]:  # one line each: "Standardized genes", "50 PCs"
        ax.plot([x0 - 1.05, x0 + 1.05], [-3.7 / h_mm, -3.7 / h_mm], transform=ax.get_xaxis_transform(), color=AXC, lw=fs.LW["axis"], clip_on=False)
        grp.append(ax.text(x0, -4.2 / h_mm, fs.name(FAMILY_NAME[rep]), transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=fs.FS["tick"],
                           color=INK))
    e0, e1 = (t.get_window_extent(_r) for t in grp)
    ck.same(f"{c} D: the two one-line group labels are at least 1 mm apart", (e1.x0 - e0.x1) / fig.dpi / fs.MM >= 1.0, True)
    hp.strip(P, ax, c)
    ck.info(f"D: {c} range of the 32 configurations {r['range'] * 100:.2f} points (bracket at the left; number in the caption notes)")
axD[0].set_ylabel(fs.LABEL["macro_recall"])

# ================================================================ E  recall per fine label by label-frequency tertile (as Figure 4D)
P.panel("E", M, yE, "Recall of fine labels by frequency and input")
ML, gE = 10.5, 2.6
wE = (P.W - 2 * M - ML - 2 * gE) / 3
axE = []
for i, c in enumerate(fs.COHORTS):
    ax = P.ax(M + ML + i * (wE + gE), yE_ax, wE, hE)
    axE.append(ax)
    fs.light_grid(ax, "y")
    d = tert[(tert.cohort == c) & tert.in_primary_factorial]
    info = d.drop_duplicates("tertile").set_index("tertile")
    for j, rep in enumerate(REPS2):
        col = fs.CONFIG_COLOR[FAMILY[rep]]
        dx = (j - 0.5) * 0.20
        means = []
        for ti, t in enumerate(TERT):
            v = d[(d.tertile == t) & (d.representation == rep)].mean_pooled_label_recall.to_numpy() * 100
            assert len(v) == 16
            fs.units(ax, ti + dx, v, col, width=0.055, seed=10 * i + ti, alpha=0.45)
            means.append(v.mean())
            src.add("E", cohort=c, tertile=t, labels_in_tertile=int(info.loc[t, "n_labels"]), cells_in_tertile=int(info.loc[t, "n_cells"]),
                    input_representation=fs.name(FAMILY_NAME[rep]), mean_of_16_configurations_percent=v.mean(), min_percent=v.min(), max_percent=v.max(),
                    n_configurations=16)
        ax.plot(np.arange(3) + dx, means, "-", color=col, lw=fs.LW["data"], zorder=4)
        for ti, mval in enumerate(means):
            fs.mean_marker(ax, ti + dx, mval, col, size=3.8, zorder=5 + j)
    ax.set_xticks(range(3))
    ax.set_xticklabels([fs.name("tertile_" + t) for t in TERT])
    ck.info("E: %s tertiles (labels, cells): " % c + "; ".join("%s %d, %s" % (t, int(info.loc[t, "n_labels"]), fs.fmt_int(info.loc[t, "n_cells"])) for t in TERT)
            + "; %d fine labels" % int(info.n_labels.sum()))
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, 2.45)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    if i:
        ax.tick_params(labelleft=False)
    hp.strip(P, ax, c)
    if i == 0:                   # direct labels of the two input families beside their Rare means (first facet only)
        for j, rep in enumerate(REPS2):
            v = d[(d.tertile == "rare") & (d.representation == rep)].mean_pooled_label_recall.to_numpy() * 100
            above = v.mean() > d[(d.tertile == "rare") & (d.representation != rep)].mean_pooled_label_recall.mean() * 100
            yl = (v.max() + 4.0) if above else (v.min() - 4.0)
            ax.text((j - 0.5) * 0.20 - 0.08, yl, fs.name(FAMILY_NAME[rep]), color=fs.CONFIG_COLOR[FAMILY[rep]] if rep == "Ps" else AXC,
                    fontsize=fs.FS["tick"] + 0.5, ha="left", va="bottom" if above else "top")
axE[0].set_ylabel(fs.LABEL["label_recall"])
axE[1].set_xlabel(fs.LABEL["tertile"])
for _, r in tert[tert.in_primary_factorial].iterrows():        # the 16 values per family behind each mean (drawn as units)
    src.add("E_units", cohort=r.cohort, tertile=r.tertile, normalization=r.normalization, gene_selection=r.gene_selection,
            input_representation=fs.name(FAMILY_NAME[r.representation]), mean_label_recall_percent=r.mean_pooled_label_recall * 100)

# ---------------------------------------------------------------- save
os.makedirs(hp.FIG + "/final", exist_ok=True)
for path, n in src.write(remove_stale=True):
    print("source data", os.path.relpath(path, hp.FIG), n, "rows")
ck.finish(hp.FIG + "/logs/fig5_final_checks.txt")
hp.report_page(fig, hp.FIG + "/final/Figure5")
