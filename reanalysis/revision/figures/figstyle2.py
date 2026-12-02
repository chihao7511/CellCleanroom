"""Shared style, version 2 (final-art pass). Import in every final figure script:
    import figstyle2 as fs; fs.apply()
Do not redefine colours, fonts or sizes in figure scripts. Figures are exactly 180 mm wide: create them with
fs.figure(height_mm) and save with fs.save(fig, stem) (no tight bounding box, so the page size is exact)."""
import matplotlib as mpl, matplotlib.pyplot as plt
import numpy as np
MM = 1 / 25.4
WIDTH_MM = 180
COHORTS = ["blood", "skin", "lung"]
COHORT_LABEL = {"blood": "Blood", "skin": "Skin", "lung": "Lung"}
COHORT_DONORS = {"blood": 64, "skin": 17, "lung": 27}
COHORT_COLOR = {"blood": "#B5544B", "skin": "#C9A227", "lung": "#4F7CAC"}   # header strips only
REPS = ["expression", "expression_r5000ps", "geneformer", "scgpt", "uce4", "uce33"]
REP_LABEL = {"expression": "Expression, published", "expression_r5000ps": "Expression, 5,000 genes + 50 PCs",
             "geneformer": "Geneformer", "scgpt": "scGPT", "uce4": "UCE 4-layer", "uce33": "UCE 33-layer"}
REP_SHORT = {"expression": "Expr.", "expression_r5000ps": "Expr. 5k PCs", "geneformer": "Geneformer", "scgpt": "scGPT",
             "uce4": "UCE-4", "uce33": "UCE-33"}
REP_COLOR = {"expression": "#8A8A8A", "expression_r5000ps": "#1A1A1A", "geneformer": "#E08A00", "scgpt": "#8E5BB5",
             "uce4": "#6FB1E0", "uce33": "#0B5FA5"}
MODEL_COLOR = {"UCE": "#0B5FA5", "scCello": "#2A9D8F", "Geneformer": "#E08A00"}       # training inventories (Figure 2)
OTHER_COLOR = {"scvi": "#2E8B57", "esm2": "#5B6B7A", "random": "#BDBDBD", "mean": "#4D4D4D"}
LUNG_REF_COLOR = {"Misharin_Budinger_2018": "#882255", "Lafyatis_Rojas_2019": "#117733", "Teichmann_Meyer_2019": "#999933",
                  "Meyer_2021": "#CC6677", "Schiller_2021": "#44AA99"}
BLOOD_REF_COLOR = {"AIDA": "#D55E00", "OneK1K": "#332288", "Indonesia": "#8C6D31"}
STATUS_COLOR = {"above": "#0B5FA5", "tie": "#C9C9C9", "below": "#C0392B"}           # encoder higher / interval includes 0 / lower
NEUTRAL = {"ink": "#1A1A1A", "axis": "#4D4D4D", "grid": "#E6E6E6", "zero": "#9A9A9A", "band": "#F3F3F3", "faint": "#BDBDBD"}
SEQ_CMAP = "viridis"      # levels (higher = brighter); always state range and direction
DIV_CMAP = "RdBu_r"       # signed differences, always centred at 0 (red = encoder higher, blue = lower)
FS = {"tick": 5.5, "label": 6.5, "title": 7, "strip": 7, "letter": 9, "annot": 5.5}

def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": FS["label"], "axes.titlesize": FS["title"], "axes.labelsize": FS["label"],
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "legend.fontsize": FS["tick"] + 0.5,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.5, "legend.columnspacing": 1.2,
        "axes.linewidth": 0.45, "axes.edgecolor": NEUTRAL["axis"], "axes.labelcolor": NEUTRAL["ink"],
        "xtick.color": NEUTRAL["axis"], "ytick.color": NEUTRAL["axis"], "text.color": NEUTRAL["ink"],
        "xtick.major.width": 0.45, "ytick.major.width": 0.45, "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5, "axes.titlepad": 3,
        "lines.linewidth": 0.9, "lines.markersize": 3, "patch.linewidth": 0.4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.dpi": 150,
        "figure.facecolor": "white", "axes.facecolor": "white", "hatch.linewidth": 0.4,
    })

def figure(height_mm, **kw):
    """Exactly 180 mm wide. Lay panels out with fig.add_gridspec / subfigures; keep 3-4 mm outer margins."""
    return plt.figure(figsize=(WIDTH_MM * MM, height_mm * MM), **kw)

def panel_label(fig_or_ax, letter, x=None, y=None):
    """Bold panel letter. Pass an Axes to anchor at its top-left corner (outside), or a Figure with x, y in figure fraction."""
    if hasattr(fig_or_ax, "transAxes"):
        ax = fig_or_ax
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-18 if x is None else x, 6 if y is None else y),
                    textcoords="offset points", fontsize=FS["letter"], fontweight="bold", va="bottom", ha="left", annotation_clip=False)
    else:
        fig_or_ax.text(x, y, letter, fontsize=FS["letter"], fontweight="bold", va="top", ha="left")

def cohort_strip(ax, cohort, text=None, height=0.085, pad=0.02):
    """Coloured header strip above an Axes naming the cohort (use instead of repeating 'Blood/Skin/Lung' as plain titles).
    Columns must always be in the order blood, skin, lung."""
    from matplotlib.patches import Rectangle
    t = text if text is not None else f"{COHORT_LABEL[cohort]}  (n = {COHORT_DONORS[cohort]} donors)"
    ax.add_patch(Rectangle((0, 1 + pad), 1, height, transform=ax.transAxes, clip_on=False, facecolor=COHORT_COLOR[cohort],
                           edgecolor="none", alpha=0.18, zorder=0))
    ax.add_patch(Rectangle((0, 1 + pad), 0.012, height, transform=ax.transAxes, clip_on=False, facecolor=COHORT_COLOR[cohort],
                           edgecolor="none", zorder=1))
    ax.text(0.03, 1 + pad + height / 2, t, transform=ax.transAxes, va="center", ha="left", fontsize=FS["strip"], fontweight="bold")

def zero_line(ax, orient="v"):
    (ax.axvline if orient == "v" else ax.axhline)(0, color=NEUTRAL["zero"], lw=0.6, zorder=0.5)

def light_grid(ax, axis="y"):
    ax.grid(axis=axis, color=NEUTRAL["grid"], lw=0.4, zorder=0); ax.set_axisbelow(True)

def interval_marker(ax, x, y, lo, hi, color, orient="h", excludes_zero=True, size=3.4, marker="o", lw=0.9, zorder=3):
    """Point estimate with 95% interval. Filled marker = interval excludes 0, white-filled = interval includes 0 (same rule in every figure)."""
    if orient == "h":
        ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
        ax.plot([x], [y], marker=marker, ms=size, mfc=color if excludes_zero else "white", mec=color, mew=0.8, zorder=zorder + 0.1, ls="none")
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
        ax.plot([x], [y], marker=marker, ms=size, mfc=color if excludes_zero else "white", mec=color, mew=0.8, zorder=zorder + 0.1, ls="none")

def jitter(n, width=0.16, seed=0):
    return np.random.default_rng(seed).uniform(-width, width, n)

def rep_legend(fig, reps=None, loc="upper center", y=0.995, ncol=6, marker="o", **kw):
    """One representation legend per figure, at the top."""
    from matplotlib.lines import Line2D
    reps = reps or REPS
    h = [Line2D([], [], marker=marker, ls="none", ms=4, mfc=REP_COLOR[r], mec=REP_COLOR[r], label=REP_LABEL[r]) for r in reps]
    return fig.legend(handles=h, loc=loc, bbox_to_anchor=(0.5, y), ncol=ncol, handletextpad=0.3, columnspacing=1.4, **kw)

def save(fig, stem):
    """stem without extension, e.g. final/Figure4. Exact page size (no tight bbox): check nothing is clipped."""
    fig.savefig(stem + ".pdf"); fig.savefig(stem + ".png", dpi=300)
