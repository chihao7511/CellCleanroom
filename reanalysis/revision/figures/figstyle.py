"""Shared style for all CellCleanroom revision figures. Import this in every figure script; do not redefine colours or fonts elsewhere."""
import matplotlib as mpl
MM = 1 / 25.4
FULL_WIDTH = 180 * MM          # inches; every main figure is 180 mm wide
COHORTS = ["blood", "skin", "lung"]
COHORT_LABEL = {"blood": "Blood", "skin": "Skin", "lung": "Lung"}
COHORT_N = {"blood": "64 donors, 64,000 cells, 71 labels", "skin": "17 donors, 34,000 cells, 86 labels", "lung": "27 donors, 27,000 cells, 57 labels"}
REPS = ["expression", "expression_r5000ps", "geneformer", "scgpt", "uce4", "uce33"]
REP_LABEL = {"expression": "Expression (published)", "expression_r5000ps": "Expression (5,000 genes, 50 PCs)",
             "geneformer": "Geneformer", "scgpt": "scGPT", "uce4": "UCE 4-layer", "uce33": "UCE 33-layer"}
REP_COLOR = {"expression": "#6E6E6E", "expression_r5000ps": "#000000", "geneformer": "#E69F00", "scgpt": "#9467BD",
             "uce4": "#7FB8E6", "uce33": "#0B5FA5"}
REP_ALIASES = {"geneformer_v1": "geneformer", "scgpt_cp": "scgpt", "uce_4l": "uce4", "uce_33l": "uce33",
               "expr": "expression", "pca": "expression"}
STATUS_COLOR = {"above": "#0B5FA5", "not_distinguishable": "#BDBDBD", "below": "#C0392B"}
SEQ_CMAP = "viridis"; DIV_CMAP = "RdBu_r"
def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "legend.frameon": False, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
        "lines.markersize": 3, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.dpi": 150, "axes.titlepad": 3,
    })
def panel_label(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
def save(fig, stem):
    """stem without extension, e.g. prerun/Figure4_prerun"""
    fig.savefig(stem + ".pdf", bbox_inches="tight"); fig.savefig(stem + ".png", dpi=200, bbox_inches="tight")
