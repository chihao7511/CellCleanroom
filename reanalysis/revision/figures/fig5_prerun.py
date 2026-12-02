"""Figure 5 (pre-run): full factorial of the expression baseline in the three matched cohorts.
Every plotted number is read from E2 / E1 result tables or from derived/e2_label_tertiles.tsv; nothing is typed in.
Run on the server:  python -B scripts/fig5_prerun.py   (cwd = figures_v1)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs

fs.apply()
R = "/path/to/cellcleanroom_work/work/as_revision_20261102"
FIG = os.path.dirname(HERE)
T = R + "/revision/E2_expression_factorial/results/tables/"
E1T = R + "/revision/E1_scale_readout/results/tables/"

FINE = {"blood": "AIFI_L3", "skin": "Cell_type_granular_v2", "lung": "fine_label"}
NORMS = ["raw", "cp10k", "log1p_raw", "log1p_cp10k"]
NORM_LABEL = {"raw": "Raw counts", "cp10k": "CP10K", "log1p_raw": "log1p(raw)", "log1p_cp10k": "log1p(CP10K)"}
SELS = ["R1000", "L1000", "R5000", "L5000"]
SEL_LABEL = {"R1000": "Raw", "L1000": "Log", "R5000": "Raw", "L5000": "Log"}
REPS2 = ["G", "Ps"]
REP2_LABEL = {"G": "Standardized genes", "Ps": "50 PCs"}
ENC = ["geneformer", "scgpt", "uce4", "uce33"]
PUB = ("log1p_cp10k", "R1000", "G")

# ---------------------------------------------------------------- data
cells = pd.read_csv(T + "cells_long.tsv", sep="\t")
effects = pd.read_csv(T + "effects_long.tsv", sep="\t")
vshare = pd.read_csv(T + "variance_shares.tsv", sep="\t")
rng = pd.read_csv(T + "range.tsv", sep="\t")
encsum = pd.read_csv(T + "encoder_vs_cells_summary.tsv", sep="\t")
encref = pd.read_csv(T + "encoder_reference.tsv", sep="\t")
readout = pd.read_csv(E1T + "readout_long.tsv", sep="\t")
tert = pd.read_csv(FIG + "/derived/e2_label_tertiles.tsv", sep="\t")


def fine(df, cohort, endpoint=None):
    d = df[(df.cohort == cohort) & (df.label_level == FINE[cohort])]
    return d if endpoint is None else d[d.endpoint == endpoint]


def grid32(cohort, endpoint):
    d = fine(cells, cohort, endpoint)
    d = d[d.in_primary_factorial]
    assert len(d) == 32
    return d


N_DONORS = {c: int(fine(cells, c).donors.iloc[0]) for c in fs.COHORTS}

# encoder level and interval at full size (stored logistic-regression fits), E1 readout_long
enc_level = {}
for c in fs.COHORTS:
    r = readout[(readout.cohort == c) & (readout.variant == "lr__gate") & (readout.scope == "all_query") &
                (readout.endpoint == "equal_donor_macro_recall")].set_index("representation")
    enc_level[c] = r

# ---------------------------------------------------------------- checks against the overview (printed, not plotted)
log = []


def chk(name, got, want, tol):
    ok = abs(got - want) <= tol
    log.append(f"{'OK      ' if ok else 'MISMATCH'} {name}: file {got:.4f} overview {want}")


OV_RANGE = {"blood": 17.88, "skin": 10.17, "lung": 8.08}
OV_RANK = {"blood": 20, "skin": 4, "lung": 9}
OV_EFF = {"library_size_scaling(CP10K vs none)": (0.29, 0.53, 1.10), "log1p(yes vs no)": (1.52, 4.02, 1.35),
          "selection_criterion(log-normalised vs raw-count variance)": (-2.40, -2.62, -2.68),
          "panel_size(5000 vs 1000)": (3.97, 1.41, 1.79),
          "representation(50 PCs of standardized genes vs standardized genes)": (9.30, 0.88, 0.46)}
OV_SHARE = {"blood": ("representation", 72.5), "skin": ("normalization", 57.5), "lung": ("gene_selection", 56.6)}
OV_COUNT = {("blood", "geneformer"): (0, 0, 32), ("blood", "scgpt"): (0, 0, 32), ("blood", "uce4"): (16, 5, 11),
            ("blood", "uce33"): (19, 5, 8), ("skin", "geneformer"): (0, 0, 32), ("skin", "scgpt"): (0, 2, 30),
            ("skin", "uce4"): (8, 13, 11), ("skin", "uce33"): (4, 5, 23), ("lung", "geneformer"): (0, 2, 30),
            ("lung", "scgpt"): (0, 9, 23), ("lung", "uce4"): (20, 12, 0), ("lung", "uce33"): (15, 17, 0)}
OV_ENC = {"blood": (-5.80, -12.04, 3.67, 5.59), "skin": (-11.49, -11.06, -3.84, -5.63), "lung": (-7.90, -5.59, 1.22, 0.33)}
EFFECTS5 = list(OV_EFF)
for i, c in enumerate(fs.COHORTS):
    r = fine(rng, c, "macro_recall")
    r = r[r.cell_set == "32 primary cells"].iloc[0]
    chk(f"{c} range over 32", r["range"] * 100, OV_RANGE[c], 0.006)
    chk(f"{c} published rank (range.tsv)", r.published_rank_among_primary, OV_RANK[c], 0)
    g = grid32(c, "macro_recall")
    pub = g[g.is_published_cell].iloc[0]
    chk(f"{c} published rank (cells_long)", pub.rank_among_32_primary_cells, OV_RANK[c], 0)
    chk(f"{c} range recomputed from cells_long", (g.estimate.max() - g.estimate.min()) * 100, OV_RANGE[c], 0.006)
    e = fine(effects, c, "macro_recall")
    e = e[e.family == "binary_factorial_effect"].set_index("contrast")
    for k in EFFECTS5:
        chk(f"{c} main effect {k}", e.loc[k, "estimate"] * 100, OV_EFF[k][i], 0.006)
    v = fine(vshare, c, "macro_recall").set_index("term")
    chk(f"{c} variance share {OV_SHARE[c][0]}", v.loc[OV_SHARE[c][0], "share_of_between_cell_variance"] * 100, OV_SHARE[c][1], 0.06)
    top = v.drop(index="all terms (SD of the 32 cell means)").share_of_between_cell_variance.idxmax()
    log.append(f"{'OK      ' if top == OV_SHARE[c][0] else 'MISMATCH'} {c} largest variance term: file {top}")
    s = fine(encsum, c, "macro_recall")
    s = s[s.cell_set == "32 primary cells"].set_index("encoder")
    er = fine(encref, c, "macro_recall").set_index("encoder")
    for j, m in enumerate(ENC):
        got = (int(s.loc[m, "cells_encoder_higher"]), int(s.loc[m, "cells_interval_includes_0"]), int(s.loc[m, "cells_encoder_lower"]))
        log.append(f"{'OK      ' if got == OV_COUNT[(c, m)] else 'MISMATCH'} {c} {m} higher/tie/lower: file {got} overview {OV_COUNT[(c, m)]}")
        chk(f"{c} {m} minus published", er.loc[m, "stored_encoder_minus_expression"] * 100, OV_ENC[c][j], 0.006)
        lvl = enc_level[c].loc[m, "estimate"]
        chk(f"{c} {m} level: E1 readout_long vs published + E2 contrast",
            lvl * 100, (pub.estimate + er.loc[m, "stored_encoder_minus_expression"]) * 100, 1e-6)
    chk(f"{c} expression level: E1 readout_long vs E2 published cell", enc_level[c].loc["expression", "estimate"] * 100, pub.estimate * 100, 1e-6)
tb = tert[(tert.cohort == "blood") & (tert.normalization == "log1p_cp10k") & (tert.gene_selection == "R1000")].set_index(["representation", "tertile"]).mean_pooled_label_recall * 100
for (rep, t), want in {("G", "rare"): 41.4, ("Ps", "rare"): 60.5, ("G", "common"): 73.7, ("Ps", "common"): 68.6}.items():
    chk(f"blood published selection, {rep}, {t} labels (stored E2 predictions vs independent refit in overview)", tb[(rep, t)], want, 0.06)

# ---------------------------------------------------------------- layout helpers (mm from the top-left corner)
W, H = 180.0, 209.0
KX = 0.968  # horizontal scale so that the saved file (tight crop + 0.1 in padding in figstyle.save) is 180 mm wide
fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))


def ax_mm(x, y, w, h, **kw):
    return fig.add_axes([x * KX / W, 1 - (y + h) / H, w * KX / W, h / H], **kw)


def plabel(ax, letter, left_mm, up_mm=3.0):
    bb = ax.get_position()
    fs.panel_label(ax, letter, dx=-left_mm * KX / (bb.width * W), dy=1 + up_mm / (bb.height * H))


def cohort_title(ax, c, extra=""):
    ax.set_title(f"{fs.COHORT_LABEL[c]}{extra}")


G_EDGE = fs.REP_COLOR["expression"]
PS_COL = fs.REP_COLOR["expression_r5000ps"]


def cfg_style(sel, rep):
    marker = "o" if sel.endswith("1000") else "s"
    if rep == "G":
        return dict(marker=marker, facecolor="white", edgecolor=G_EDGE)
    return dict(marker=marker, facecolor=PS_COL, edgecolor=PS_COL)


def beeswarm(ax, x0, y, size_pt):
    """x offsets (data units) so that markers of diameter size_pt do not overlap; ax limits must be set."""
    bb = ax.get_window_extent()
    xr = np.diff(ax.get_xlim())[0] / (bb.width * 72 / fig.dpi)
    yr = np.diff(ax.get_ylim())[0] / (bb.height * 72 / fig.dpi)
    dx, dy = size_pt * xr, size_pt * yr
    placed, out = [], np.zeros(len(y))
    for i in np.argsort(y):
        for k in range(0, 60):
            cand = [0.0] if k == 0 else [k * dx * 0.5, -k * dx * 0.5]
            hit = None
            for cnd in cand:
                if all(((cnd - px) / dx) ** 2 + ((y[i] - py) / dy) ** 2 >= 1.0 for px, py in placed):
                    hit = cnd
                    break
            if hit is not None:
                break
        placed.append((hit, y[i]))
        out[i] = hit
    return x0 + out


# ================================================================ A  heat maps
yA = 9.5
cw, ch = 5.5, 4.4
xA0 = 22.0
blockA = 8 * cw + 9.0
axA = []
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(xA0 + i * (blockA + 1.5), yA, 8 * cw, 4 * ch)
    axA.append(ax)
    g = grid32(c, "macro_recall")
    M = np.full((4, 8), np.nan)
    for _, r in g.iterrows():
        M[NORMS.index(r.normalization), REPS2.index(r.representation) * 4 + SELS.index(r.gene_selection)] = r.estimate * 100
    assert not np.isnan(M).any()
    im = ax.imshow(M, cmap=fs.SEQ_CMAP, aspect="auto", vmin=M.min(), vmax=M.max())
    mid = (M.min() + M.max()) / 2
    for a in range(4):
        for b in range(8):
            ax.text(b, a, f"{M[a, b]:.1f}", ha="center", va="center", fontsize=6, color="white" if M[a, b] < mid else "black")
    a, b = NORMS.index(PUB[0]), REPS2.index(PUB[2]) * 4 + SELS.index(PUB[1])
    ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, edgecolor="#D62728", linewidth=1.4, clip_on=False, zorder=5))
    ax.axvline(3.5, color="white", linewidth=1.5)
    ax.set_xticks(range(8))
    ax.set_xticklabels([SEL_LABEL[s] for s in SELS] * 2, fontsize=6)
    ax.set_yticks(range(4))
    ax.set_yticklabels([NORM_LABEL[n] for n in NORMS] if i == 0 else [])
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(1.5, -0.62, REP2_LABEL["G"], ha="center", va="bottom", fontsize=6)
    ax.text(5.5, -0.62, REP2_LABEL["Ps"], ha="center", va="bottom", fontsize=6)
    ax.text(3.5, -1.35, f"{fs.COHORT_LABEL[c]} (n = {N_DONORS[c]} test donors)", ha="center", va="bottom", fontsize=7)
    for b0, txt in [(0.5, "1,000"), (2.5, "5,000"), (4.5, "1,000"), (6.5, "5,000")]:
        ax.text(b0, 4.33, txt, ha="center", va="top", fontsize=6)
        ax.plot([b0 - 0.85, b0 + 0.85], [4.27, 4.27], color="black", linewidth=0.4, clip_on=False)
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(3.5, -0.5)
    cax = ax_mm(xA0 + i * (blockA + 1.5) + 8 * cw + 1.0, yA, 1.4, 4 * ch)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([np.ceil(M.min()), np.floor(M.max())])
    cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
axA[0].set_ylabel("Normalization")
axA[1].set_xlabel("Gene selection: variance criterion (Raw = raw counts, Log = log-normalized values) and number of genes", labelpad=14)
fig.text(177.0 * KX / W, 1 - (yA - 8.6) / H, "Colour: fine-label macro recall [%], scaled within cohort (dark = low, yellow = high)",
         ha="right", va="bottom", fontsize=6)
fig.legend(handles=[Line2D([], [], linestyle="none", marker="s", markersize=5, markerfacecolor="none", markeredgecolor="#D62728", markeredgewidth=1.2, label="Published configuration")],
           loc="lower left", bbox_to_anchor=(xA0 * KX / W, 1 - (yA - 8.2) / H), borderaxespad=0, handletextpad=0.3)
plabel(axA[0], "A", 19.0, 6.5)

# ================================================================ B  main effects
yB = 44.0
hB = 26.0
EFF_LABEL = {EFFECTS5[0]: "Library-size scaling\n(CP10K − none)", EFFECTS5[1]: "Log transform\n(log1p − none)",
             EFFECTS5[2]: "Selection criterion\n(log-normalized − raw variance)", EFFECTS5[3]: "Number of genes\n(5,000 − 1,000)",
             EFFECTS5[4]: "Input representation\n(50 PCs − standardized genes)"}
xB0, wB = 41.0, 23.5
lo_all, hi_all = 0, 0
axB = []
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(xB0 + i * (wB + 3.0), yB, wB, hB)
    axB.append(ax)
    e = fine(effects, c, "macro_recall")
    e = e[e.family == "binary_factorial_effect"].set_index("contrast").loc[EFFECTS5]
    ys = np.arange(5)[::-1]
    ax.axvline(0, color="#888888", linewidth=0.5, zorder=0)
    for y, (_, r) in zip(ys, e.iterrows()):
        ex = bool(r.interval_excludes_0)
        ax.plot([r.ci_low * 100, r.ci_high * 100], [y, y], color="black", linewidth=0.9)
        ax.plot(r.estimate * 100, y, "o", markersize=3.6, markerfacecolor="black" if ex else "white", markeredgecolor="black", markeredgewidth=0.7)
    lo_all, hi_all = min(lo_all, e.ci_low.min() * 100), max(hi_all, e.ci_high.max() * 100)
    ax.set_yticks(ys)
    ax.set_yticklabels([EFF_LABEL[k] for k in EFFECTS5] if i == 0 else [], fontsize=6)
    ax.set_ylim(-0.6, 4.6)
    cohort_title(ax, c, f" (n = {N_DONORS[c]})")
for ax in axB:
    ax.set_xlim(lo_all - 0.8, hi_all + 0.8)
    ax.set_xticks([-4, 0, 4, 8])
axB[1].set_xlabel("Main effect on macro recall [percentage points], 95% interval")
plabel(axB[0], "B", 38.0, 2.5)

# ================================================================ C  variance shares
TERMS = ["normalization", "gene_selection", "representation", "normalization x gene_selection",
         "normalization x representation", "gene_selection x representation", "normalization x gene_selection x representation"]
TERM_LABEL = {TERMS[0]: "Normalization (N)", TERMS[1]: "Gene selection (S)", TERMS[2]: "Input representation (I)",
              TERMS[3]: "N × S", TERMS[4]: "N × I", TERMS[5]: "S × I", TERMS[6]: "N × S × I"}
TERM_COLOR = {TERMS[0]: "#3A9D6E", TERMS[1]: "#8C564B", TERMS[2]: "#D1495B", TERMS[3]: "#A9D6BF", TERMS[4]: "#F0B9C0",
              TERMS[5]: "#C9ADA5", TERMS[6]: "#E3E3E3"}
axC = ax_mm(134.0, yB, 44.0, 13.5)
for k, c in enumerate(fs.COHORTS):
    v = fine(vshare, c, "macro_recall").set_index("term").loc[TERMS].share_of_between_cell_variance * 100
    left = 0.0
    for t in TERMS:
        axC.barh(2 - k, v[t], left=left, color=TERM_COLOR[t], edgecolor="white", linewidth=0.4, height=0.72)
        if v[t] >= 12:
            axC.text(left + v[t] / 2, 2 - k, f"{v[t]:.0f}", ha="center", va="center", fontsize=6,
                     color="white" if t in TERMS[:3] else "black")
        left += v[t]
axC.set_yticks([2, 1, 0])
axC.set_yticklabels([fs.COHORT_LABEL[c] for c in fs.COHORTS])
axC.set_xlim(0, 100)
axC.set_xlabel("Share of variance between the\n32 configuration means [%]")
axC.tick_params(axis="y", length=0)
axC.legend(handles=[Patch(facecolor=TERM_COLOR[t], label=TERM_LABEL[t]) for t in TERMS], loc="upper left",
           bbox_to_anchor=(-0.22, -0.95), ncol=2, handlelength=1.0, handleheight=0.8, columnspacing=1.0, labelspacing=0.25, borderaxespad=0)
plabel(axC, "C", 9.0, 2.5)

# ================================================================ D  32 configurations and the four encoders
yD = 85.5
hD = 27.5
xD0, wD = 12.0, 48.0
axD = []
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(xD0 + i * (wD + 9.0), yD, wD, hD)
    axD.append(ax)
    g = grid32(c, "macro_recall").copy()
    lv = enc_level[c]
    lo = min(g.estimate.min(), lv.loc[ENC, "ci_low"].min()) * 100
    hi = max(g.estimate.max(), lv.loc[ENC, "ci_high"].max()) * 100
    ax.set_xlim(-0.75, 2.75)
    ax.set_ylim(lo - 0.07 * (hi - lo), hi + 0.20 * (hi - lo))
    fig.canvas.draw()
    for j, m in enumerate(ENC):
        col = fs.REP_COLOR[m]
        ax.axhline(lv.loc[m, "estimate"] * 100, color=col, linewidth=0.9, zorder=1)
        xs = 1.72 + j * 0.27
        ax.plot([xs, xs], [lv.loc[m, "ci_low"] * 100, lv.loc[m, "ci_high"] * 100], color=col, linewidth=1.6, zorder=3, solid_capstyle="butt")
        ax.plot(xs, lv.loc[m, "estimate"] * 100, "D", markersize=3.2, color=col, markeredgecolor="white", markeredgewidth=0.4, zorder=4)
    for k, rep in enumerate(REPS2):
        d = g[g.representation == rep]
        yv = d.estimate.to_numpy() * 100
        xv = beeswarm(ax, k, yv, 4.4)
        for x, y, (_, r) in zip(xv, yv, d.iterrows()):
            st = cfg_style(r.gene_selection, rep)
            ax.scatter(x, y, s=13, marker=st["marker"], facecolor=st["facecolor"], edgecolor=st["edgecolor"], linewidth=0.7, zorder=5)
            if r.is_published_cell:
                ax.scatter(x, y, s=58, marker="o", facecolor="none", edgecolor="#D62728", linewidth=1.0, zorder=6)
    ax.set_xticks([0, 1, 2.125])
    ax.set_xticklabels(["Standardized\ngenes (n = 16)", "50 PCs\n(n = 16)", "Encoders\n(95% interval)"], fontsize=6)
    r = fine(rng, c, "macro_recall")
    r = r[r.cell_set == "32 primary cells"].iloc[0]
    cohort_title(ax, c, f" (n = {N_DONORS[c]} test donors)")
    ax.text(0.02, 0.975, f"Range of the 32 configurations: {r['range'] * 100:.2f} points", transform=ax.transAxes, fontsize=6, ha="left", va="top")
axD[0].set_ylabel("Fine-label macro recall [%]")
hD_leg = [Line2D([], [], color=fs.REP_COLOR[m], linewidth=1.0, marker="D", markersize=3, markeredgecolor="white", markeredgewidth=0.4, label=fs.REP_LABEL[m]) for m in ENC]
hD_leg += [Line2D([], [], linestyle="none", marker="o", markersize=3.8, markerfacecolor="white", markeredgecolor=G_EDGE, label="Standardized genes, 1,000"),
           Line2D([], [], linestyle="none", marker="s", markersize=3.8, markerfacecolor="white", markeredgecolor=G_EDGE, label="Standardized genes, 5,000"),
           Line2D([], [], linestyle="none", marker="o", markersize=3.8, markerfacecolor=PS_COL, markeredgecolor=PS_COL, label="50 PCs, 1,000 genes"),
           Line2D([], [], linestyle="none", marker="s", markersize=3.8, markerfacecolor=PS_COL, markeredgecolor=PS_COL, label="50 PCs, 5,000 genes"),
           Line2D([], [], linestyle="none", marker="o", markersize=6.5, markerfacecolor="none", markeredgecolor="#D62728", label="Published configuration")]
fig.legend(handles=hD_leg, loc="upper center", bbox_to_anchor=(0.5 * KX, 1 - (yD + hD + 8.0) / H), ncol=5, columnspacing=1.4, handletextpad=0.5, labelspacing=0.3)
plabel(axD[0], "D", 9.5, 2.5)

# ================================================================ E  counts higher / tie / lower
yE = 134.0
hE = 18.5
xE0, wE = 23.0, 13.0
axE = []
STAT = [("cells_encoder_higher", "above", "Encoder higher"), ("cells_interval_includes_0", "not_distinguishable", "Interval includes 0"),
        ("cells_encoder_lower", "below", "Encoder lower")]
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(xE0 + i * (wE + 2.2), yE, wE, hE)
    axE.append(ax)
    s = fine(encsum, c, "macro_recall")
    s = s[s.cell_set == "32 primary cells"].set_index("encoder")
    for j, m in enumerate(ENC):
        left = 0
        for col, key, _ in STAT:
            v = int(s.loc[m, col])
            ax.barh(3 - j, v, left=left, color=fs.STATUS_COLOR[key], edgecolor="white", linewidth=0.4, height=0.74)
            if v >= 4:
                ax.text(left + v / 2, 3 - j, str(v), ha="center", va="center", fontsize=6, color="black" if key == "not_distinguishable" else "white")
            left += v
        assert left == 32
    ax.set_xlim(0, 32)
    ax.set_xticks([0, 16, 32])
    ax.set_yticks([3, 2, 1, 0])
    ax.set_yticklabels([fs.REP_LABEL[m] for m in ENC] if i == 0 else [])
    ax.tick_params(axis="y", length=0)
    cohort_title(ax, c)
for ax in axE:
    tl = ax.get_xticklabels()
    tl[0].set_ha("left")
    tl[-1].set_ha("right")
axE[1].set_xlabel("Expression configurations [count of 32]")
axE[0].legend(handles=[Patch(facecolor=fs.STATUS_COLOR[k], label=l) for _, k, l in STAT], loc="upper left",
              bbox_to_anchor=(-1.6, -0.47), ncol=3, handlelength=1.0, handleheight=0.8, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
plabel(axE[0], "E", 20.0, 2.5)

# ================================================================ F  accuracy against macro recall
xF0, wF, hF = 86.0, 26.0, 23.5
axF = []
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(xF0 + i * (wF + 7.0), yE, wF, hF)
    axF.append(ax)
    m = grid32(c, "macro_recall").set_index(["normalization", "gene_selection", "representation"])
    a = grid32(c, "accuracy").set_index(["normalization", "gene_selection", "representation"])
    for key, r in m.iterrows():
        st = cfg_style(key[1], key[2])
        ax.scatter(a.loc[key, "estimate"] * 100, r.estimate * 100, s=11, marker=st["marker"], facecolor=st["facecolor"],
                   edgecolor=st["edgecolor"], linewidth=0.6, zorder=3 if key[2] == "G" else 2)
    ax.scatter(a.loc[PUB, "estimate"] * 100, m.loc[PUB, "estimate"] * 100, s=52, marker="o", facecolor="none", edgecolor="#D62728", linewidth=1.0, zorder=6)
    ax.margins(0.09)
    ax.locator_params(nbins=4)
    cohort_title(ax, c, " (n = 32)")
axF[0].set_ylabel("Fine-label macro recall [%]")
axF[1].set_xlabel("Fine-label accuracy [%]")
plabel(axF[0], "F", 9.0, 2.5)

# ================================================================ G  rare, middle and common labels under G and Ps
yG = 172.0
hG = 17.5
xG0, wG = 13.0, 48.5
TERT = ["rare", "middle", "common"]
axG = []
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(xG0 + i * (wG + 8.0), yG, wG, hG)
    axG.append(ax)
    d = tert[(tert.cohort == c) & tert.in_primary_factorial]
    ticks, labs = [], []
    for k, t in enumerate(TERT):
        p = d[d.tertile == t].pivot_table(index=["normalization", "gene_selection"], columns="representation", values="mean_pooled_label_recall") * 100
        assert len(p) == 16
        x0, x1 = k * 3.0, k * 3.0 + 1.0
        for (norm, sel), r in p.iterrows():
            is_pub = (norm, sel) == PUB[:2]
            ax.plot([x0, x1], [r.G, r.Ps], color="#D62728" if is_pub else "#9A9A9A", linewidth=0.9 if is_pub else 0.45, zorder=4 if is_pub else 1)
            sg, sp = cfg_style(sel, "G"), cfg_style(sel, "Ps")
            ax.scatter(x0, r.G, s=9, marker=sg["marker"], facecolor=sg["facecolor"], edgecolor=sg["edgecolor"], linewidth=0.6, zorder=3)
            ax.scatter(x1, r.Ps, s=9, marker=sp["marker"], facecolor=sp["facecolor"], edgecolor=sp["edgecolor"], linewidth=0.6, zorder=3)
        ax.plot([x0 - 0.42, x0 - 0.18], [p.G.mean()] * 2, color="black", linewidth=1.2)
        ax.plot([x1 + 0.18, x1 + 0.42], [p.Ps.mean()] * 2, color="black", linewidth=1.2)
        info = d[d.tertile == t].iloc[0]
        ticks.append(k * 3.0 + 0.5)
        labs.append(f"{t.capitalize()}\nn = {int(info.n_labels)}\n{int(info.min_cells_per_label):,}–{int(info.max_cells_per_label):,}")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, fontsize=6)
    ax.set_xlim(-0.9, 7.9)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    cohort_title(ax, c, " (n = 16 paired configurations)")
axG[0].set_ylabel("Mean label recall [%]")
axG[1].set_xlabel("Label frequency tertile (n = number of fine labels; range = cells per label in the cohort)")
fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", markersize=3.6, markerfacecolor="white", markeredgecolor=G_EDGE, label="Standardized genes (left in each pair)"),
                    Line2D([], [], linestyle="none", marker="o", markersize=3.6, markerfacecolor=PS_COL, markeredgecolor=PS_COL, label="50 PCs (right); squares = 5,000 genes"),
                    Line2D([], [], color="#9A9A9A", linewidth=0.6, label="Same normalization and gene selection"),
                    Line2D([], [], color="#D62728", linewidth=0.9, label="Published normalization and gene selection"),
                    Line2D([], [], color="black", linewidth=1.2, label="Mean of the 16")],
           loc="upper center", bbox_to_anchor=(0.5 * KX, 1 - (yG + hG + 14.0) / H), ncol=3, columnspacing=1.6, handletextpad=0.4, handlelength=1.4, labelspacing=0.3)
plabel(axG[0], "G", 9.5, 2.5)

os.makedirs(FIG + "/prerun", exist_ok=True)
tb = fig.get_tightbbox(fig.canvas.get_renderer())
print("content extent [mm]: x %.1f to %.1f, y %.1f to %.1f (canvas %g x %g)" % (tb.x0 * 25.4, tb.x1 * 25.4, tb.y0 * 25.4, tb.y1 * 25.4, W, H))
fs.save(fig, FIG + "/prerun/Figure5_prerun")
with open(FIG + "/logs/fig5_prerun_checks.txt", "w") as fh:
    fh.write("\n".join(log) + "\n")
print("\n".join(log))
print("n MISMATCH:", sum(l.startswith("MISMATCH") for l in log))
from PIL import Image
im = Image.open(FIG + "/prerun/Figure5_prerun.png")
print("PNG pixels", im.size, "-> mm at 200 dpi", round(im.size[0] / 200 * 25.4, 1), round(im.size[1] / 200 * 25.4, 1))
