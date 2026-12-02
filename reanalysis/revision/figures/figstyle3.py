"""Shared style, version 3. Supersedes figstyle2 (binding rules: ART_DIRECTION_v2.md).

    import figstyle3 as fs; fs.apply()
    fig = fs.figure(height_mm)            # exactly 180 mm wide
    ...
    fs.save(fig, "final/Figure4")         # audits margins, font sizes, titles and the fill rule, then writes PDF + PNG

Figure scripts define no colour, font size, marker meaning or display name of their own. Everything that carries
meaning is in this file and has one meaning:

  fill        interval_marker(): filled = 95% interval excludes 0, white-filled = includes 0. Only for signed
              differences that have an interval. Every other marker in every figure is solid.
  halo        mean_marker(): solid marker with a white halo = mean/median of the units drawn behind it.
  pairing     paired(), pair_style(): the same object under an alternative treatment (after Harmony, matched
              composition, baseline-subtracted) keeps its colour; the alternative is the arrow tip / the smaller marker /
              the dashed line. No tint on representation colours (a tinted UCE 33-layer reads as UCE 4-layer, a tinted
              black as Expression grey: see the self-test); tint() is for neutral ink only.
  shape       circle = Expression, published (or a difference against it); square = Expression, 5,000 genes + 50 PCs
              (or a difference against it); diamond = external comparator (scVI, ESM2); triangles = off-scale pointers.
  colour      REP_COLOR for the six representations and nothing else. Every other categorical variable has its own
              named palette below. Signed differences: DIV_CMAP / STATUS_COLOR, red = higher, petrol blue = lower.
  shading     SHADE[...] : one grey per meaning.
  names       NAME[...] (long, short) and LABEL[...] (axis strings); American spelling.
"""
import math
import warnings
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import transforms as mtransforms
from matplotlib.colors import LinearSegmentedColormap, Normalize, LogNorm, to_rgb, to_hex
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch, Polygon
from matplotlib.text import Text

MM = 1 / 25.4
WIDTH_MM = 180
MARGIN_MM = 3.5            # outer margin used by key() and panel_head(); audit() requires >= 3.0 mm of clear page
TITLE_MAX_CHARS = 60
FS = {"tick": 5.5, "label": 6.5, "title": 7, "strip": 7, "letter": 9, "annot": 5.5, "key": 6}
LINESPACING = 1.05         # never set a smaller value on a two-line label

# ----------------------------------------------------------------------------------------------------------------
# 1. Names: one table. NAME[key] = (long form, short form). Long form in keys, row labels and strips; short form only
#    for direct labels and tick labels; never both forms of one item in one figure where the long form fits.
# ----------------------------------------------------------------------------------------------------------------
REPS = ["expression", "expression_r5000ps", "geneformer", "scgpt", "uce4", "uce33"]
COHORTS = ["blood", "skin", "lung"]
COHORT_DONORS = {"blood": 64, "skin": 17, "lung": 27}
NAME = {
    # representations (fixed order: REPS)
    "expression": ("Expression, published", "Expr. published"),
    "expression_r5000ps": ("Expression, 5,000 genes + 50 PCs", "Expr. 5k + PCs"),
    "geneformer": ("Geneformer", "Geneformer"),
    "scgpt": ("scGPT", "scGPT"),
    "uce4": ("UCE 4-layer", "UCE-4"),
    "uce33": ("UCE 33-layer", "UCE-33"),
    # external comparators and controls (never drawn in a representation colour)
    "scvi": ("scVI on counts", "scVI"),
    "esm2": ("ESM2 embedding (UCE input)", "ESM2"),
    "random": ("Random embeddings", "Random"),
    "mean": ("Mean baseline", "Mean"),
    "no_change": ("No change", "No change"),
    # Decision pending (REVIEW_VISUAL.md, a2): if the grey item of Figures 7/S1 is the published expression baseline,
    # use the key "expression"; if it is a different representation, use this key and CONTROL_COLOR, never REP grey.
    "expression_pca": ("Expression PCA", "Expr. PCA"),
    "expression_10pcs": ("Expression, 10 PCs", "Expr. 10 PCs"),
    # training inventories (Figure 2)
    "inv_uce": ("UCE inventory", "UCE"),
    "inv_sccello": ("scCello inventory", "scCello"),
    "inv_geneformer": ("Geneformer inventory", "Geneformer"),
    "inv_later": ("Studies released after the inventory", "Released later"),
    # cohorts
    "blood": ("Blood", "Blood"), "skin": ("Skin", "Skin"), "lung": ("Lung", "Lung"),
    # split types (Figure 3)
    "split_random": ("Random split", "Random"),
    "split_donor": ("Donor holdout", "Donor"),
    "split_group": ("Group holdout", "Group"),
    # paired conditions
    "cond_raw": ("Uncorrected", "Raw"), "cond_harmony": ("After Harmony", "Harmony"),
    "cond_original": ("Original composition", "Original"), "cond_matched": ("Matched composition", "Matched"),
    "cond_unadjusted": ("Unadjusted", "Unadjusted"),
    "cond_baseline_subtracted": ("Majority-class baseline subtracted", "Baseline subtracted"),
    "cond_all_features": ("All features", "All"), "cond_pcs": ("First 50 PCs", "50 PCs"),
    # record-matching calls and loss causes (Figure 2)
    "call_exact": ("Exact", "Exact"), "call_likely": ("Likely", "Likely"),
    "call_possible": ("Possible", "Possible"), "call_unresolved": ("Unresolved", "Unresolved"),
    "loss_in_corpus": ("In corpus", "In corpus"),
    "loss_non_primary": ("Non-primary rows", "Non-primary"),
    "loss_other_assay": ("Other assays", "Other assays"),
    "loss_unexplained": ("Remainder after documented filters", "Remainder"),
    # factorial terms (Figure 5)
    "var_n": ("Normalization", "N"), "var_s": ("Gene selection", "S"), "var_i": ("Input representation", "I"),
    "var_ns": ("Normalization × gene selection", "N × S"), "var_ni": ("Normalization × input", "N × I"),
    "var_si": ("Gene selection × input", "S × I"), "var_nsi": ("Three-way interaction", "N × S × I"),
    "cfg_std": ("Standardized genes", "Std. genes"), "cfg_pcs": ("50 PCs", "50 PCs"),
    "genes_1000": ("1,000 genes", "1,000"), "genes_5000": ("5,000 genes", "5,000"),
    "norm_raw": ("Raw counts", "Raw"), "norm_cp10k": ("CP10K", "CP10K"),
    "norm_log1p_raw": ("log1p(raw)", "log1p(raw)"), "norm_log1p_cp10k": ("log1p(CP10K)", "log1p(CP10K)"),
    "status_higher": ("Encoder higher", "Higher"), "status_lower": ("Encoder lower", "Lower"),
    "status_tie": ("Interval includes 0", "Includes 0"),
    # classifiers (Figure 6)
    "clf_logistic": ("Logistic regression", "Logistic"), "clf_mlp": ("MLP", "MLP"),
    "clf_knn": ("Nearest-neighbor voting", "kNN"),
    "vote_majority": ("Majority vote", "Majority"), "vote_balanced": ("Class-balanced vote", "Class-balanced"),
    "layer_final": ("Final layer", "Final"), "layer_penultimate": ("Penultimate layer", "Penultimate"),
    "tertile_rare": ("Rare", "Rare"), "tertile_middle": ("Middle", "Middle"), "tertile_common": ("Common", "Common"),
    # references (Figure 8)
    "ref_aida": ("AIDA", "AIDA"), "ref_onek1k": ("OneK1K", "OneK1K"), "ref_indonesia": ("Indonesian collection", "Indonesia"),
    "ref_misharin": ("Misharin 2018", "Misharin"), "ref_lafyatis": ("Lafyatis 2019", "Lafyatis"),
    "ref_teichmann": ("Teichmann 2019", "Teichmann"), "ref_meyer": ("Meyer 2021", "Meyer"),
    "ref_schiller": ("Schiller 2021", "Schiller"),
    "labels_expert": ("Expert-curated labels", "Expert-curated"),
    "labels_transferred": ("Atlas-transferred labels", "Atlas-transferred"),
}
REP_LABEL = {r: NAME[r][0] for r in REPS}
REP_SHORT = {r: NAME[r][1] for r in REPS}
COHORT_LABEL = {c: NAME[c][0] for c in COHORTS}

# Axis strings. "Quantity [unit]"; counts are "[n]"; differences are in percentage points.
LABEL = {
    "macro_recall": "Macro recall [%]",
    "accuracy": "Accuracy [%]",
    "label_recall": "Recall per fine label [%]",
    "difference": "Difference [percentage points]",
    "macro_recall_difference": "Macro recall difference [percentage points]",   # only where two endpoints share a panel
    "accuracy_difference": "Accuracy difference [percentage points]",
    "main_effect": "Main effect [percentage points]",
    "share_of_variance": "Share of variance [%]",
    "share_called": "Listed studies called [%]",
    "share_rows": "Deposited rows [%]",
    "share_counts": "Counts retained [%]",
    "cells": "Cells [n]", "donors": "Donors [n]", "labels": "Labels [n]", "studies": "Studies [n]",
    "configurations": "Configurations [n]", "comparisons": "Comparisons [n]",
    "cells_per_label": "Cells per fine label [n]", "cells_per_donor": "Cells per training donor [n]",
    "reference_size": "Reference size [cells]",
    "train_share": "Share of training donors",
    "tertile": "Label-frequency tertile",
    "label_rank": "Fine label [rank by cell count]",
    "match_score": "Best match score [0–1]", "cutoff": "Cutoff for a possible call [score]",
    "batch_score": "Batch-correction score [0–1]", "bio_score": "Bio-conservation score [0–1]",
    "total_score": "Total score [0–1]", "rank": "Rank [1 = highest]",
    "l2_reduction": "Reduction of L2 error [%]",
    "spread": "Spread across references [percentage points]",
    "contribution": "Contribution [percentage points]",
}
KEY_TEXT = {"fill_out": "95% interval excludes 0", "fill_in": "interval includes 0",
            "mean": "mean and 95% interval", "median": "median and quartiles", "unit": "one unit",
            "off_scale": "value beyond the axis"}


def name(key, short=False):
    """Display name from the single table. KeyError on an unknown key is intended: add it to NAME, do not type it in a script."""
    return NAME[key][1 if short else 0]


_LOWER_PREFIX = {"split", "cond", "call", "loss", "status", "cfg", "vote", "layer", "tertile", "labels", "var", "genes", "inv"}


def key_label(key):
    """Text of a key entry: the long name, with a lower-case initial for ordinary words (key entries are lower case;
    proper names, acronyms and row labels keep their capitals). A string that is not a NAME key is returned as is."""
    if key not in NAME:
        return key
    s = NAME[key][0]
    first = s.split()[0]
    plain = first[:1].isupper() and first[1:].islower() and first.isalpha() and first not in ("Harmony",)
    return s[0].lower() + s[1:] if (key.split("_")[0] in _LOWER_PREFIX and plain) else s


def diff_label(endpoint=None):
    """'Difference [percentage points]'; pass 'macro_recall' or 'accuracy' only where both endpoints share a panel."""
    return LABEL["difference"] if endpoint is None else LABEL[endpoint + "_difference"]


def fmt_int(n):
    return f"{int(round(n)):,}"


def fmt_signed(x, digits=1):
    """Signed number with a true minus; zero is printed without sign."""
    r = round(float(x), digits)
    if r == 0:
        return f"{0:.{digits}f}"
    return ("+" if r > 0 else "−") + f"{abs(r):.{digits}f}"


def fmt_range(lo, hi, digits=0):
    f = (lambda v: fmt_int(v)) if digits == 0 else (lambda v: f"{v:,.{digits}f}")
    return f"{f(lo)}–{f(hi)}"


def fmt_n(n, unit):
    """'n = 64 donors' (n counts independent units and always names them)."""
    return f"n = {fmt_int(n)} {unit}"


# ----------------------------------------------------------------------------------------------------------------
# 2. Colour. Hexes were chosen with scripts/figstyle3_selftest.py (CIEDE2000 under simulated protanopia and
#    deuteranopia). Do not edit a value without re-running the self-test.
# ----------------------------------------------------------------------------------------------------------------
NEUTRAL = {"ink": "#1A1A1A", "axis": "#4D4D4D", "grid": "#E6E6E6", "zero": "#9A9A9A", "faint": "#BDBDBD",
           "muted_text": "#6B6B6B", "connector": "#A8A8A8", "reference": "#7A7A7A"}

# Representations, and only representations. UCE 33-layer is darker than in figstyle2 (#0B5FA5): the old blue and the
# scGPT purple were indistinguishable under protanopia (CIEDE2000 4.3).
REP_COLOR = {"expression": "#8A8A8A", "expression_r5000ps": "#1A1A1A", "geneformer": "#E08A00", "scgpt": "#8E5BB5",
             "uce4": "#6FB1E0", "uce33": "#073B6E"}
# Training inventories (Figure 2) borrow the model hue; scCello has its own.
MODEL_COLOR = {"UCE": REP_COLOR["uce33"], "scCello": "#2A9D8F", "Geneformer": REP_COLOR["geneformer"]}
LATER_COLOR = "#CFCFCF"                                   # studies released after the inventory
# External comparators (always the diamond) and controls.
EXTERNAL_COLOR = {"scvi": "#1F7A46", "esm2": "#5B6B7A"}
CONTROL_COLOR = {"random": "#B5B5B5", "mean": "#4D4D4D", "no_change": "#4D4D4D", "expression_pca": "#7A7265",
                 "expression_10pcs": "#7A7265"}
COHORT_COLOR = {"blood": "#B5544B", "skin": "#C9A227", "lung": "#4F7CAC"}     # header strips and Figure 4A lines only

# Signed differences. Red = higher than the expression comparator, petrol blue = lower, light grey = interval includes 0.
# The cold end is a petrol blue (hue about 220 degrees) so that it is neither UCE blue nor scGPT purple.
STATUS_COLOR = {"higher": "#B2182B", "lower": "#136F82", "tie": "#D9D9D9"}
DIV_CMAP = LinearSegmentedColormap.from_list(
    "fs3_div", ["#0A3F4C", "#136F82", "#5FA3B3", "#B4D5DC", "#F7F7F7", "#F3C3B4", "#DE7C68", "#B2182B", "#6E0D1C"])
SEQ_CMAP = "viridis"       # levels (higher = brighter); always print the range
# Counts: ink proportional to the count; a cell without data stays white.
COUNT_CMAP = LinearSegmentedColormap.from_list("fs3_count", ["#DCDCDC", "#9A9A9A", "#4D4D4D", "#1A1A1A"])
COUNT_CMAP.set_bad("white")

# Split types (Figure 3): one ordinal green ramp, weakest to strictest separation.
SPLIT_COLOR = {"random": "#B7DFA8", "donor": "#2F7D3B", "group": "#0F3D1E"}
# Record-matching calls (Figure 2): one slate ramp, strongest to weakest evidence.
CALL_COLOR = {"exact": "#1F2933", "likely": "#566A7E", "possible": "#9FAEBE", "unresolved": "#ECECEC"}
# Loss causes (Figure 2): sand ramp; the kept share is drawn in the inventory colour.
LOSS_COLOR = {"non_primary": "#EADFCB", "other_assay": "#C2A679", "unexplained": "#86633A"}
# References (Figure 8). Blood: brown and dark teal, so that neither reads as Geneformer orange or scGPT purple.
BLOOD_REF_COLOR = {"AIDA": "#8C510A", "OneK1K": "#01665E", "Indonesia": "#C9B26A"}
# Re-stepped 2026-11-30 with the dataviz palette validator (all pairs): the former Schiller teal (#4A8173) and Lafyatis green
# differed by only 9.7 (OKLab x100) under normal vision. Now: CVD worst 11.8 (deutan), normal-vision worst 19.7.
LUNG_REF_COLOR = {"Misharin_Budinger_2018": "#7A1F4E", "Lafyatis_Rojas_2019": "#1B7837", "Teichmann_Meyer_2019": "#A39B2C",
                  "Meyer_2021": "#E07BB0", "Schiller_2021": "#3A62A8"}
LUNG_REF_ORIGIN = {"Misharin_Budinger_2018": "expert", "Lafyatis_Rojas_2019": "expert", "Teichmann_Meyer_2019": "expert",
                   "Meyer_2021": "transferred", "Schiller_2021": "transferred"}     # shown by a bracket, not by shape
# Configuration families (Figure 5): warm stone tones; the two named baselines keep their REP colour.
CONFIG_COLOR = {"standardized_genes": "#B9B2A7", "pcs_50": "#4A4640"}


def tint(color, strength=0.45):
    """Mix a colour with white; strength = share of the colour that is kept. For neutral ink and for fills only:
    never use a tint of a representation colour to stand for a condition (see pairing)."""
    c = np.array(to_rgb(color))
    return to_hex(1 - strength * (1 - c))


# Variance-share terms (Figure 5C): three main effects (dark green, light ochre, plum: separable by lightness and by the
# blue-yellow axis) and four interactions that alternate cool and warm neutrals. Interactions are small: label them
# directly.
VARSHARE_COLOR = {"N": "#3F6B2A", "S": "#DCC65E", "I": "#7A1F52",
                  "NxS": "#6F819B", "NxI": "#BBA98A", "SxI": "#BFCCDD", "NxSxI": "#F0EADC"}
VARSHARE_ORDER = ["N", "S", "I", "NxS", "NxI", "SxI", "NxSxI"]
VARSHARE_NAME = {"N": "var_n", "S": "var_s", "I": "var_i", "NxS": "var_ns", "NxI": "var_ni", "SxI": "var_si", "NxSxI": "var_nsi"}

# Shading: one grey per meaning.
SHADE = {
    "flag_row": "#EFEFEF",     # the row is the flagged case named in the key line of the panel (one condition per panel)
    "region": "#F4EFE4",       # a region of a coordinate plane (for example the two quadrants of opposite sign)
    "zebra": "#F7F7F7",        # alternate rows of a table-figure; carries no meaning
    "no_data": "#E4E4E4",      # heat-map cell that cannot be quantified
    "includes_zero": "#FFFFFF",  # heat-map cell of a signed difference whose interval includes 0 (number in muted_text)
}

# ----------------------------------------------------------------------------------------------------------------
# 3. Shape, fill, pairing
# ----------------------------------------------------------------------------------------------------------------
BASELINE_MARKER = {"expression": "o", "expression_r5000ps": "s"}     # the comparator of a difference, or the baseline itself
GENES_MARKER = {1000: "o", 5000: "s"}                                 # same meaning seen from the gene panel
EXTERNAL_MARKER = "D"                                                 # scVI, ESM2: methods outside the six representations
OFFSCALE_MARKER = {"left": "<", "right": ">", "up": "^", "down": "v"}   # the only use of triangles
MARKER_SCALE = {"o": 1.0, "s": 0.88, "D": 0.85, "<": 1.0, ">": 1.0, "^": 1.0, "v": 1.0}   # equal visual weight
MS = {"point": 3.4, "mean": 4.6, "unit": 1.6, "line": 2.6}
LW = {"axis": 0.45, "data": 0.9, "interval": 0.9, "connector": 0.6, "hair": 0.35}
PAIR_SCALE = 0.7                 # marker of the alternative condition relative to the reference marker
PAIR_LS = (0, (3.2, 1.8))        # line of the alternative condition
PAIR_TINT = 0.45                 # tint of neutral ink only (e.g. the alternative estimate in a forest drawn in ink)
_GID_DIFF = "fs3:difference"     # set by interval_marker(); audit() rejects any other white-filled marker
_GID_TITLE = "fs3:title"
_FILLED_MARKERS = {"o", "s", "D", "d", "^", "v", "<", ">", "p", "h", "H", "8", "*", "P", "X"}


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS["label"], "axes.titlesize": FS["title"], "axes.labelsize": FS["label"],
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "legend.fontsize": FS["key"],
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.45, "legend.columnspacing": 1.3,
        "legend.borderpad": 0.0, "legend.borderaxespad": 0.0, "legend.labelspacing": 0.35,
        "axes.linewidth": LW["axis"], "axes.edgecolor": NEUTRAL["axis"], "axes.labelcolor": NEUTRAL["ink"],
        "xtick.color": NEUTRAL["axis"], "ytick.color": NEUTRAL["axis"], "text.color": NEUTRAL["ink"],
        "xtick.major.width": LW["axis"], "ytick.major.width": LW["axis"], "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5, "axes.titlepad": 3,
        "lines.linewidth": LW["data"], "lines.markersize": 3, "patch.linewidth": 0.4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.dpi": 150,
        "figure.facecolor": "white", "axes.facecolor": "white", "hatch.linewidth": 0.4, "axes.unicode_minus": True,
    })


# ----------------------------------------------------------------------------------------------------------------
# 4. Page, grid, panel heads
# ----------------------------------------------------------------------------------------------------------------
def figure(height_mm, **kw):
    """Exactly 180 mm wide. Lay panels out with axes_mm() or fig.add_gridspec; keep MARGIN_MM clear on all sides."""
    return plt.figure(figsize=(WIDTH_MM * MM, height_mm * MM), **kw)


def _page_mm(fig):
    w, h = fig.get_size_inches()
    return w / MM, h / MM


def axes_mm(fig, left, top, width, height, **kw):
    """Axes at an exact position in page millimetres measured from the top-left corner of the page."""
    W, H = _page_mm(fig)
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H], **kw)


def _check_title(text):
    if len(text) > TITLE_MAX_CHARS:
        raise ValueError(f"panel title has {len(text)} characters (limit {TITLE_MAX_CHARS}): {text!r}")
    if ";" in text or "(left)" in text or "(right)" in text:
        raise ValueError(f"panel title explains the drawing; move the explanation to the key or the legend: {text!r}")


def panel_head(fig, left_mm, top_mm, letter, title=None):
    """Bold panel letter at (left_mm, top_mm) and the title 5 mm to its right on the same baseline (page millimetres from
    the top-left). A title names what is plotted in at most 60 characters and contains no key."""
    W, H = _page_mm(fig)
    y = 1 - (top_mm + 2.5) / H
    fig.text(left_mm / W, y, letter, fontsize=FS["letter"], fontweight="bold", va="baseline", ha="left")
    if title:
        _check_title(title)
        fig.text((left_mm + 5.0) / W, y, title, fontsize=FS["title"], va="baseline", ha="left", gid=_GID_TITLE)


def panel_label(fig_or_ax, letter, x=None, y=None):
    """figstyle2-compatible letter. Prefer panel_head(), which fixes letter and title to the page grid."""
    if hasattr(fig_or_ax, "transAxes"):
        ax = fig_or_ax
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-18 if x is None else x, 6 if y is None else y),
                    textcoords="offset points", fontsize=FS["letter"], fontweight="bold", va="bottom", ha="left",
                    annotation_clip=False)
    else:
        fig_or_ax.text(x, y, letter, fontsize=FS["letter"], fontweight="bold", va="top", ha="left")


def panel_title(ax, text):
    """Left-aligned axes title, at most 60 characters, no key."""
    _check_title(text)
    ax.set_title(text, loc="left", fontsize=FS["title"])


def cohort_strip(ax, cohort, right=None, text=None, height_mm=3.4, pad_mm=0.7, accent_pt=1.6, color=None):
    """Header strip above an Axes. Height, gap and accent bar are physical sizes, so every strip on every page is the
    same whatever the size of the Axes. Left: cohort name, bold. Right: 'n = 64 donors' by default; pass right='' to
    leave it empty or another string in the same slot (regular weight). Cohort order is always blood, skin, lung."""
    fig = ax.figure
    col = color or COHORT_COLOR[cohort]
    h, pad, acc = height_mm * MM, pad_mm * MM, accent_pt / 72
    origin = mtransforms.ScaledTranslation(0, 1, ax.transAxes)                     # display position of the top-left corner
    inches = fig.dpi_scale_trans + origin                                           # inches from that corner
    band_y = mtransforms.Affine2D().scale(1, h).translate(0, pad) + inches          # unit height -> strip height
    band = mtransforms.blended_transform_factory(ax.transAxes, band_y)
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=band, clip_on=False, facecolor=col, edgecolor="none", alpha=0.18, zorder=0))
    accent = mtransforms.Affine2D().scale(acc, h).translate(0, pad) + inches
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=accent, clip_on=False, facecolor=col, edgecolor="none", zorder=1))
    t = text if text is not None else COHORT_LABEL[cohort]
    ax.text(acc + 1.0 * MM, pad + h / 2, t, transform=inches, va="center_baseline", ha="left", fontsize=FS["strip"],
            fontweight="bold", clip_on=False)
    r = fmt_n(COHORT_DONORS[cohort], "donors") if right is None else right
    if r:
        right_tr = mtransforms.blended_transform_factory(
            mtransforms.offset_copy(ax.transAxes, fig=fig, x=-1.0 * MM, y=0, units="inches"), inches)
        ax.text(1, pad + h / 2, r, transform=right_tr, va="center_baseline", ha="right", fontsize=FS["tick"] + 0.5, clip_on=False)


def zero_line(ax, orient="v"):
    (ax.axvline if orient == "v" else ax.axhline)(0, color=NEUTRAL["zero"], lw=0.6, zorder=0.5)


def light_grid(ax, axis="y"):
    ax.grid(axis=axis, color=NEUTRAL["grid"], lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def jitter(n, width=0.16, seed=0):
    return np.random.default_rng(seed).uniform(-width, width, n)


# ----------------------------------------------------------------------------------------------------------------
# 5. Markers
# ----------------------------------------------------------------------------------------------------------------
def _bar(ax, x, y, lo, hi, color, orient, lw, zorder):
    if lo is None or hi is None:
        return
    if orient == "h":
        ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=lw, solid_capstyle="butt", zorder=zorder)


def interval_marker(ax, x, y, lo, hi, color, *, excludes_zero, orient="h", size=None, marker="o", lw=None, zorder=3):
    """Signed difference with its 95% interval. Filled = interval excludes 0, white-filled = includes 0.
    `excludes_zero` is required and must come from the result file. Do not use for levels, proportions, means or
    paired conditions (level_marker, mean_marker, paired)."""
    size = (MS["point"] if size is None else size) * MARKER_SCALE.get(marker, 1.0)
    _bar(ax, x, y, lo, hi, color, orient, LW["interval"] if lw is None else lw, zorder)
    ln, = ax.plot([x], [y], marker=marker, ms=size, mfc=color if excludes_zero else "white", mec=color, mew=0.8,
                  zorder=zorder + 0.1, ls="none")
    ln.set_gid(_GID_DIFF)
    return ln


def level_marker(ax, x, y, color, lo=None, hi=None, orient="h", size=None, marker="o", lw=None, zorder=3):
    """Estimate of a level (accuracy, proportion, score), optionally with an interval. Always solid."""
    size = (MS["point"] if size is None else size) * MARKER_SCALE.get(marker, 1.0)
    _bar(ax, x, y, lo, hi, color, orient, LW["interval"] if lw is None else lw, zorder)
    ln, = ax.plot([x], [y], marker=marker, ms=size, mfc=color, mec=color, mew=0.8, zorder=zorder + 0.1, ls="none")
    return ln


def mean_marker(ax, x, y, color, lo=None, hi=None, orient="v", size=None, marker="o", halo=0.7, lw=1.1, zorder=5):
    """Mean or median of the units drawn behind it: solid marker with a white halo (never a ring), interval as a bar."""
    size = (MS["mean"] if size is None else size) * MARKER_SCALE.get(marker, 1.0)
    if lo is not None and hi is not None:
        if orient == "h":
            ax.plot([lo, hi], [y, y], color="white", lw=lw + 1.2, solid_capstyle="butt", zorder=zorder - 0.2)
        else:
            ax.plot([x, x], [lo, hi], color="white", lw=lw + 1.2, solid_capstyle="butt", zorder=zorder - 0.2)
    _bar(ax, x, y, lo, hi, color, orient, lw, zorder - 0.1)
    ln, = ax.plot([x], [y], marker=marker, ms=size, mfc=color, mec="white", mew=halo, zorder=zorder, ls="none")
    return ln


def units(ax, x, values, color, orient="v", width=0.16, seed=0, size=None, alpha=0.35, zorder=2):
    """Individual units as small semi-transparent points, jittered across the category axis (fixed seed)."""
    v = np.asarray(values, float)
    j = x + jitter(len(v), width, seed)
    xs, ys = (j, v) if orient == "v" else (v, j)
    return ax.plot(xs, ys, ls="none", marker="o", ms=MS["unit"] if size is None else size, mfc=color, mec="none",
                   alpha=alpha, zorder=zorder)[0]


def pair_style(color, alternative=False, size=None):
    """Line and marker style for a paired condition in a line chart. Reference: solid line. Alternative: the same
    colour, dashed line, smaller marker. Use as ax.plot(x, y, **fs.pair_style(c, alternative=True))."""
    s = (MS["line"] if size is None else size) * (PAIR_SCALE if alternative else 1.0)
    return {"color": color, "ls": PAIR_LS if alternative else "-", "marker": "o", "ms": s, "mfc": color, "mec": color}


def paired(ax, x0, y0, x1, y1, color, marker="o", size=None, arrow=True, end_marker=True, zorder=3):
    """One object under the reference treatment (x0, y0) and the alternative treatment (x1, y1): marker at the
    reference, thin grey arrow to the alternative, smaller marker of the same colour at the alternative
    (end_marker=False: the arrow tip alone marks it). Both markers are solid: pairing never uses fill or tint."""
    size = (MS["point"] if size is None else size) * MARKER_SCALE.get(marker, 1.0)
    small = size * PAIR_SCALE
    if arrow:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=zorder - 0.5,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=NEUTRAL["connector"],
                                    lw=LW["connector"], shrinkA=size / 2, shrinkB=(small / 2 + 0.6) if end_marker else 0))
    else:
        ax.plot([x0, x1], [y0, y1], color=NEUTRAL["connector"], lw=LW["connector"], zorder=zorder - 0.5, solid_capstyle="butt")
    a, = ax.plot([x0], [y0], marker=marker, ms=size, mfc=color, mec=color, mew=0.8, ls="none", zorder=zorder + 0.1)
    b = None
    if end_marker:
        b, = ax.plot([x1], [y1], marker=marker, ms=small, mfc=color, mec=color, mew=0.6, ls="none", zorder=zorder)
    return a, b


def off_scale(ax, pos, side, value_text, color=None, orient="h", inset=0.035):
    """Pointer for a value beyond the axis: a triangle at the axis edge with the value printed next to it.
    orient='h': pos is the y data coordinate, side is 'left' or 'right'. orient='v': pos is x, side 'up' or 'down'."""
    color = color or NEUTRAL["ink"]
    if orient == "h":
        tr = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        xa = inset if side == "left" else 1 - inset
        ax.plot([xa], [pos], marker=OFFSCALE_MARKER[side], ms=3.6, mfc=color, mec=color, ls="none", transform=tr, clip_on=False, zorder=4)
        ax.text(xa + (0.045 if side == "left" else -0.045), pos, value_text, transform=tr, fontsize=FS["annot"], color=color,
                va="center", ha="left" if side == "left" else "right")
    else:
        tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        ya = inset if side == "down" else 1 - inset
        ax.plot([pos], [ya], marker=OFFSCALE_MARKER[side], ms=3.6, mfc=color, mec=color, ls="none", transform=tr, clip_on=False, zorder=4)
        ax.text(pos, ya + (0.06 if side == "down" else -0.06), value_text, transform=tr, fontsize=FS["annot"], color=color,
                ha="center", va="bottom" if side == "down" else "top")


def reference_interval(ax, lo, hi, centre=None, orient="h"):
    """Interval of a reference estimate drawn as two hairlines (and the estimate as a line). Not a band: bands are
    reserved for SHADE['flag_row'] and SHADE['region']."""
    f = ax.axhline if orient == "h" else ax.axvline
    for v in (lo, hi):
        f(v, color=NEUTRAL["reference"], lw=LW["hair"], ls=(0, (1, 1.5)), zorder=0.6)
    if centre is not None:
        f(centre, color=NEUTRAL["reference"], lw=0.8, zorder=0.7)


def flag_rows(ax, lo, hi, orient="h"):
    """Light band over flagged rows (orient='h': lo, hi are y data coordinates). One flag condition per panel."""
    (ax.axhspan if orient == "h" else ax.axvspan)(lo, hi, facecolor=SHADE["flag_row"], edgecolor="none", zorder=0)


def region(ax, x0, x1, y0, y1):
    """Shaded region of a coordinate plane, in data coordinates."""
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=SHADE["region"], edgecolor="none", zorder=0))


def direct_label(ax, x, y, text, color, dx_pt=3, dy_pt=0, ha="left", va="center", size=None):
    """Label a line or marker in its own colour, offset in points; use instead of a legend wherever there is room."""
    return ax.annotate(text, xy=(x, y), xytext=(dx_pt, dy_pt), textcoords="offset points", color=color, ha=ha, va=va,
                       fontsize=FS["tick"] + 0.5 if size is None else size, annotation_clip=False)


# ----------------------------------------------------------------------------------------------------------------
# 6. Heat maps
# ----------------------------------------------------------------------------------------------------------------
def ink_on(rgba):
    """White or ink, whichever has the higher contrast on the given fill."""
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(rgba)]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.05) else NEUTRAL["ink"]


def diverging_norm(limit):
    """(norm, cmap) for signed differences: symmetric about 0, clipped at +-limit. Use with diverging_colorbar(), which
    labels the ends '<= -limit' and '>= +limit' and draws pointed ends, and with heat_cell(), which marks every cell
    beyond the limit with a corner tick. Choose the limit so that few cells are clipped; state it in the legend."""
    return Normalize(-abs(limit), abs(limit), clip=True), DIV_CMAP


def diverging_colorbar(fig, cax, limit, label=None, orientation="horizontal", clipped=True):
    limit = abs(limit)
    sm = mpl.cm.ScalarMappable(norm=Normalize(-limit, limit), cmap=DIV_CMAP)
    cb = fig.colorbar(sm, cax=cax, orientation=orientation, extend="both" if clipped else "neither", extendfrac=0.07)
    cb.set_ticks([-limit, 0, limit])
    lab = [f"≤ −{limit:g}", "0", f"≥ +{limit:g}"] if clipped else [f"−{limit:g}", "0", f"+{limit:g}"]
    cb.set_ticklabels(lab)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(length=1.5, width=0.3, labelsize=FS["tick"], pad=1.5)
    if label is not None:
        cb.set_label(label, fontsize=FS["label"], labelpad=2)
    return cb


def heat_cell(ax, x, y, value, limit, includes_zero=False, digits=1, signed=True, text=None):
    """One cell of a signed-difference heat map centred at (x, y) with unit size. Interval includes 0: white cell with a
    muted number. |value| > limit: saturated colour plus a corner tick, so that clipped cells can be told apart."""
    norm, cmap = diverging_norm(limit)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=SHADE["no_data"], edgecolor="white", lw=0.5))
        return
    fc = SHADE["includes_zero"] if includes_zero else cmap(norm(value))
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=fc, edgecolor=NEUTRAL["grid"] if includes_zero else "white", lw=0.5))
    tc = NEUTRAL["muted_text"] if includes_zero else ink_on(fc)
    s = text if text is not None else (fmt_signed(value, digits) if signed else f"{value:.{digits}f}")
    ax.text(x, y, s, ha="center", va="center", fontsize=FS["annot"], color=tc)
    if abs(value) > abs(limit) and not includes_zero:
        top = y - 0.5 if ax.yaxis_inverted() else y + 0.5
        d = 0.24 if ax.yaxis_inverted() else -0.24
        ax.add_patch(Polygon([(x + 0.5, top), (x + 0.5 - 0.2, top), (x + 0.5, top + d)], closed=True, facecolor=tc, edgecolor="none"))


def level_cell(ax, x, y, value, norm, cmap=None, digits=1, text=None):
    """One cell of a level heat map (SEQ_CMAP unless a count map is passed), number printed in the contrasting ink."""
    cmap = mpl.colormaps[SEQ_CMAP] if cmap is None else cmap
    if value is None or (isinstance(value, float) and math.isnan(value)):
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=SHADE["no_data"], edgecolor="white", lw=0.5))
        return
    fc = cmap(norm(value))
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=fc, edgecolor="white", lw=0.5))
    ax.text(x, y, text if text is not None else f"{value:.{digits}f}", ha="center", va="center", fontsize=FS["annot"], color=ink_on(fc))


def count_norm(vmin, vmax):
    return LogNorm(max(vmin, 1), vmax)


# ----------------------------------------------------------------------------------------------------------------
# 7. The key: one row (or two) at the top of every figure, fixed order of groups
#    representations -> shapes -> fill rule -> paired conditions -> anything else
# ----------------------------------------------------------------------------------------------------------------
def h_marker(color, label, marker="o", size=None):
    s = (4.0 if size is None else size) * MARKER_SCALE.get(marker, 1.0)
    return Line2D([], [], marker=marker, ls="none", ms=s, mfc=color, mec=color, label=label)


def h_line(color, label, ls="-", lw=None, marker=None):
    return Line2D([], [], color=color, ls=ls, lw=LW["data"] if lw is None else lw, marker=marker, ms=3.2, mfc=color, mec=color, label=label)


def h_patch(color, label, edge="none"):
    return Patch(facecolor=color, edgecolor=edge, linewidth=0.3, label=label)


def h_reps(reps=None, short=False, marker="o"):
    return [h_marker(REP_COLOR[r], name(r, short), marker) for r in (reps or REPS)]


def h_shapes(prefix="minus "):
    """Circle / square = which expression baseline. prefix='minus ' for differences, '' when the baselines are drawn."""
    return [h_marker(NEUTRAL["axis"], prefix + name("expression"), "o"), h_marker(NEUTRAL["axis"], prefix + name("expression_r5000ps"), "s")]


def h_external(keys=("scvi",)):
    return [h_marker(EXTERNAL_COLOR[k], name(k), EXTERNAL_MARKER) for k in keys]


def h_fill():
    c = NEUTRAL["axis"]
    return [Line2D([], [], marker="o", ls="none", ms=4.0, mfc=c, mec=c, mew=0.8, label=KEY_TEXT["fill_out"]),
            Line2D([], [], marker="o", ls="none", ms=4.0, mfc="white", mec=c, mew=0.8, label=KEY_TEXT["fill_in"])]


def h_pair(reference, alternative, line=True):
    """Two entries for a paired condition, e.g. h_pair('cond_raw', 'cond_harmony'): reference = marker and solid line,
    alternative = smaller marker and dashed line, both in neutral ink."""
    c = NEUTRAL["axis"]
    return [Line2D([], [], color=c, ls="-" if line else "none", lw=LW["data"], marker="o", ms=4.0, mfc=c, mec=c, label=key_label(reference)),
            Line2D([], [], color=c, ls=PAIR_LS if line else "none", lw=LW["data"], marker="o", ms=4.0 * PAIR_SCALE, mfc=c, mec=c,
                   label=key_label(alternative))]


def h_mean(label=None, unit_label=None):
    c = NEUTRAL["axis"]
    out = [Line2D([], [], color=c, ls="-", lw=1.1, marker="o", ms=MS["mean"], mfc=c, mec="white", mew=0.7, label=label or KEY_TEXT["mean"])]
    if unit_label:
        out.append(Line2D([], [], ls="none", marker="o", ms=MS["unit"] + 0.6, mfc=c, mec="none", alpha=0.45, label=unit_label))
    return out


def h_palette(colors, names, kind="patch"):
    """Entries for a named palette: colors = dict, names = dict key -> NAME key (or a literal string)."""
    f = h_patch if kind == "patch" else (h_line if kind == "line" else h_marker)
    return [f(colors[k], key_label(v)) for k, v in names.items()]


def _renderer(fig):
    c = fig.canvas
    return c.get_renderer() if hasattr(c, "get_renderer") else fig._get_renderer()


def key(fig, groups, top_mm=None, left_mm=None, right_mm=None, row_mm=3.3, max_rows=3):
    """The single key of a figure. `groups` is a list of lists of handles (h_reps(), h_shapes(), h_fill(), h_pair(),
    h_mean(), h_palette() ...), given in the fixed order representations -> shapes -> fill rule -> paired conditions ->
    other. Entries are set left to right from the left margin, groups separated by a wider gap, wrapped to the page
    width. Returns the page y (mm from the top) below the key, where the first panel head may start."""
    W, H = _page_mm(fig)
    top = MARGIN_MM if top_mm is None else top_mm
    left = MARGIN_MM if left_mm is None else left_mm
    avail = W - left - (MARGIN_MM if right_mm is None else right_mm)
    r = _renderer(fig)
    fp = mpl.font_manager.FontProperties(size=FS["key"])
    em = FS["key"] / 72 / MM                                   # one em in mm
    hl, pad, gap, group_gap = 1.6 * em, 0.45 * em, 1.3 * em, 2.6 * em

    def width(h):
        w, _, _ = r.get_text_width_height_descent(h.get_label(), fp, ismath=False)
        return hl + pad + w / fig.dpi / MM

    rows, cur, x = [], [], 0.0
    for g in groups:
        g = list(g)
        gw = sum(width(h) for h in g) + gap * (len(g) - 1)
        lead = group_gap if cur else 0.0
        if cur and x + lead + gw > avail:                       # the whole group moves to the next row
            rows.append(cur)
            cur, x, lead = [], 0.0, 0.0
        for i, h in enumerate(g):
            w = width(h)
            off = (lead if i == 0 else gap)
            if cur and x + off + w > avail:                     # a group longer than the page wraps inside
                rows.append(cur)
                cur, x, off = [], 0.0, 0.0
            cur.append((x + off, h))
            x += off + w
    if cur:
        rows.append(cur)
    if len(rows) > max_rows:
        raise ValueError(f"key needs {len(rows)} rows (limit {max_rows}); shorten it or label directly")
    for i, row in enumerate(rows):
        y = 1 - (top + i * row_mm) / H
        for x0, h in row:
            leg = Legend(fig, [h], [h.get_label()], loc="upper left", bbox_to_anchor=((left + x0) / W, y), bbox_transform=fig.transFigure,
                         ncol=1, frameon=False, fontsize=FS["key"], handlelength=1.6, handletextpad=0.45, borderpad=0, borderaxespad=0)
            fig.add_artist(leg)
    return top + len(rows) * row_mm + 1.2


# ----------------------------------------------------------------------------------------------------------------
# 8. Audit and save
# ----------------------------------------------------------------------------------------------------------------
def _is_white(c):
    try:
        if isinstance(c, str) and c.lower() == "none":
            return True
        return all(v > 0.985 for v in to_rgb(c))
    except Exception:
        return False


def audit(fig, margin_mm=3.0, min_font=None, overlap_px=1.0):
    """Check a finished page against the rules that drifted before. Returns {'errors': [...], 'warnings': [...],
    'margins_mm': {...}}. Errors: content closer than margin_mm to the page edge or outside the page; visible text
    under 5.5 pt; a panel title over 60 characters; a white-filled marker that was not drawn by interval_marker().
    Warnings: pairs of text boxes that overlap (rotated labels can give false positives)."""
    fig.canvas.draw()
    r = _renderer(fig)
    errors, warns = [], []
    W, H = fig.get_size_inches()
    bb = fig.get_tightbbox(r)
    margins = {"left": bb.x0 / MM, "right": (W - bb.x1) / MM, "bottom": bb.y0 / MM, "top": (H - bb.y1) / MM}
    for side, v in margins.items():
        if v < margin_mm - 0.05:
            errors.append(f"margin {side}: {v:.1f} mm of clear page (minimum {margin_mm:.1f} mm)" + (" - content is clipped" if v < 0 else ""))
    min_font = FS["tick"] if min_font is None else min_font
    legends = fig.findobj(Legend)
    in_legend = {id(a) for leg in legends for a in leg.findobj(Line2D)}
    texts = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if not t.get_visible() or not s.strip():
            continue
        try:
            e = t.get_window_extent(r)
        except Exception:
            continue
        if e.width <= 0 or e.height <= 0 or e.x1 < 0 or e.y1 < 0 or e.x0 > fig.bbox.width or e.y0 > fig.bbox.height:
            continue
        if t.get_fontsize() < min_font - 0.01:
            errors.append(f"text under {min_font} pt ({t.get_fontsize():.1f} pt): {s[:40]!r}")
        if t.get_gid() == _GID_TITLE and len(s) > TITLE_MAX_CHARS:
            errors.append(f"title over {TITLE_MAX_CHARS} characters: {s!r}")
        texts.append((e, s, t.get_rotation()))
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            s = ax.get_title(loc)
            if len(s) > TITLE_MAX_CHARS:
                errors.append(f"title over {TITLE_MAX_CHARS} characters: {s!r}")
    for ln in fig.findobj(Line2D):
        m = ln.get_marker()
        if not ln.get_visible() or m not in _FILLED_MARKERS or id(ln) in in_legend or len(ln.get_xdata()) == 0:
            continue
        if _is_white(ln.get_markerfacecolor()) and not _is_white(ln.get_markeredgecolor()) and ln.get_gid() != _GID_DIFF:
            errors.append(f"white-filled marker outside interval_marker() (marker {m!r}, edge {to_hex(ln.get_markeredgecolor())}): "
                          "fill is reserved for 'interval includes 0'")
    for pc in fig.findobj(mpl.collections.PathCollection):
        fc = pc.get_facecolors()
        if pc.get_visible() and len(pc.get_offsets()) and (len(fc) == 0 or all(_is_white(c[:3]) for c in fc)) and len(pc.get_edgecolors()):
            errors.append("scatter with empty or white faces: fill is reserved for 'interval includes 0' (use interval_marker)")
    if len(texts) > 1:
        x0 = np.array([e.x0 for e, _, _ in texts]) + overlap_px
        x1 = np.array([e.x1 for e, _, _ in texts]) - overlap_px
        y0 = np.array([e.y0 for e, _, _ in texts]) + overlap_px
        y1 = np.array([e.y1 for e, _, _ in texts]) - overlap_px
        hit = (x0[:, None] < x1[None, :]) & (x0[None, :] < x1[:, None]) & (y0[:, None] < y1[None, :]) & (y0[None, :] < y1[:, None])
        ii, jj = np.where(np.triu(hit, 1))
        for i, j in zip(ii, jj):
            rot = " (rotated text: check by eye)" if (texts[i][2] % 180 or texts[j][2] % 180) else ""
            warns.append(f"text overlap: {texts[i][1][:28]!r} and {texts[j][1][:28]!r}{rot}")
    return {"errors": errors, "warnings": warns, "margins_mm": {k: round(float(v), 2) for k, v in margins.items()}}


# ----------------------------------------------------------------------------- legible text in series colours
# A series colour that is fine for a mark (light blue UCE 4-layer, orange Geneformer, grey published baseline, pink Meyer, ...)
# can be too light for text: below 3:1 against white. Text drawn in a series colour (direct labels, coloured tick labels) is
# therefore darkened in OKLab lightness, hue and chroma kept, until it reaches 4.5:1 against white. Marks are not touched; text
# in any other colour (ink, white numbers in heat-map cells) is not touched.
def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c):
    c = min(max(c, 0.0), 1.0)
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _rel_lum(rgb):
    r, g, b = (_lin(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_on_white(color):
    return 1.05 / (_rel_lum(mpl.colors.to_rgb(color)) + 0.05)


def _to_oklab(rgb):
    r, g, b = (_lin(v) for v in rgb)
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _from_oklab(L, a, b):
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (_gam(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s), _gam(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
            _gam(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s))


def text_color(color, target=4.5):
    """The colour itself if it reaches `target` contrast on white; otherwise the same hue made darker until it does."""
    rgb = mpl.colors.to_rgb(color)
    if contrast_on_white(rgb) >= target:
        return mpl.colors.to_hex(rgb)
    L, a, b = _to_oklab(rgb)
    while L > 0.05:
        L -= 0.005
        out = _from_oklab(L, a, b)
        if contrast_on_white(out) >= target:
            return mpl.colors.to_hex(out)
    return NEUTRAL["ink"]


def _series_hexes():
    out = set()
    for pal in (REP_COLOR, MODEL_COLOR, EXTERNAL_COLOR, CONTROL_COLOR, COHORT_COLOR, STATUS_COLOR, SPLIT_COLOR, CALL_COLOR,
                LOSS_COLOR, BLOOD_REF_COLOR, LUNG_REF_COLOR, CONFIG_COLOR, VARSHARE_COLOR):
        out |= {mpl.colors.to_hex(c).lower() for c in pal.values()}
    out.add(mpl.colors.to_hex(LATER_COLOR).lower())
    return out


def legible_series_text(fig, target=4.5):
    """Darken every text artist whose colour is a series colour with less than `target` contrast on white. Returns the count."""
    series, n = _series_hexes(), 0
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        h = mpl.colors.to_hex(t.get_color()).lower()
        if h in series and contrast_on_white(h) < target:
            t.set_color(text_color(h, target))
            n += 1
    return n


def save(fig, stem, strict=True, margin_mm=3.0, quiet=False):
    """Write stem.pdf and stem.png (300 dpi) at the exact page size (no tight bounding box) after audit(). With
    strict=True (default) the files are written and then any audit error raises, so that a page that breaks a rule
    cannot pass unnoticed. Returns the audit report."""
    n_dark = legible_series_text(fig)
    rep = audit(fig, margin_mm=margin_mm)
    rep["series_text_darkened"] = n_dark
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=300)
    if not quiet:
        m = rep["margins_mm"]
        print(f"[figstyle3] {stem}: margins mm L {m['left']} R {m['right']} T {m['top']} B {m['bottom']}; "
              f"{len(rep['errors'])} error(s), {len(rep['warnings'])} warning(s); series-colour text darkened: {n_dark}")
        for e in rep["errors"]:
            print("  ERROR  ", e)
        for w in rep["warnings"][:40]:
            print("  warning", w)
        if len(rep["warnings"]) > 40:
            print(f"  ... {len(rep['warnings']) - 40} more warnings")
    if strict and rep["errors"]:
        raise RuntimeError(f"{stem}: {len(rep['errors'])} style error(s); first: {rep['errors'][0]}")
    return rep


# Palettes by name, for the self-test and for scripts that iterate over them.
PALETTES = {
    "REP_COLOR": REP_COLOR, "MODEL_COLOR": {**MODEL_COLOR, "later": LATER_COLOR}, "EXTERNAL_COLOR": EXTERNAL_COLOR,
    "STATUS_COLOR": STATUS_COLOR, "SPLIT_COLOR": SPLIT_COLOR, "VARSHARE_COLOR": VARSHARE_COLOR, "CALL_COLOR": CALL_COLOR,
    "LOSS_COLOR": LOSS_COLOR, "BLOOD_REF_COLOR": BLOOD_REF_COLOR, "LUNG_REF_COLOR": LUNG_REF_COLOR,
    "CONFIG_COLOR": CONFIG_COLOR, "COHORT_COLOR": COHORT_COLOR,
}
# Palettes that are colour-coded on the same page. Two palettes never colour-code the same panel; where both appear
# on a page the second one is also labelled directly or carried by position.
CO_OCCUR = {
    "Figure 2": ["MODEL_COLOR", "CALL_COLOR", "LOSS_COLOR"],
    "Figure 3": ["REP_COLOR", "SPLIT_COLOR"],
    "Figure 4": ["REP_COLOR"],            # cohort colours only tint a named strip or a directly labelled line (4A)
    "Figure 5": ["REP_COLOR", "CONFIG_COLOR", "VARSHARE_COLOR", "STATUS_COLOR"],
    "Figure 6": ["REP_COLOR", "STATUS_COLOR"],
    "Figure 7": ["REP_COLOR", "EXTERNAL_COLOR"],
    "Figure 8": ["REP_COLOR", "BLOOD_REF_COLOR", "LUNG_REF_COLOR"],
}
