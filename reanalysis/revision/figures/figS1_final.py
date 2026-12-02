"""Supplementary Figure S1 (final art, figstyle3): every individual integration metric for the 11 representations in the three
cohorts, as a table-figure in the manner of the scIB summary table. Primary batch and label keys, all cells.
Circle: colour = metric value (viridis, 0-1); area = position of the value between the column minimum and maximum within the
cohort (columns spanning less than 0.05 are drawn at the smallest size, so that near-constant metrics such as cLISI do not
dominate). Bars: the three aggregates, with the number right-aligned in its own column.
Rows: the five uncorrected representations and scVI, then the five after Harmony (text suffix, smaller marker), each group
ordered by Total. Expression PCA is a PCA of 2,000 HVGs (C1 PROTOCOL), not the published expression baseline: it is named
fs.name("expression_pca") and drawn in fs.CONTROL_COLOR.
Every plotted number is read from C1 / C1b metrics_long.tsv.
Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key rows and no explanatory text on the figure. Strips carry only the cohort name;
the n of donors, the batch and label variables, the circle and bar encodings, the row order and the representation colours are in
final/caption_notes/FigureS1.md, and the checks below verify that the numbers and variables printed there match this script.
Run on the server:  python -B scripts/figS1_final.py
Outputs: final/FigureS1.{pdf,png}, final/source_data/FigureS1<panel>.tsv, logs/figS1_final_checks.txt
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle3 as fs
import fig57_helpers as hp

fs.apply()
C1 = hp.R + "/revision/C1_integration/results/tables/C1_"
C1B = hp.R + "/revision/C1b_integration_lung/results/tables/C1b_"
INK, AXC, FAINT = fs.NEUTRAL["ink"], fs.NEUTRAL["axis"], fs.NEUTRAL["faint"]
M = fs.MARGIN_MM

COH = {"blood": "hiha", "skin": "skin", "lung": "lung"}
PRIMARY = {"blood": ("batch_id", "AIFI_L2"), "skin": ("donor_id", "Cell_type_granular_v2"), "lung": ("donor_id", "fine_label")}
KEY_TEXT = {"batch_id": "processing batch", "donor_id": "donor", "AIFI_L2": "intermediate", "Cell_type_granular_v2": "fine", "fine_label": "fine"}
BASE = ["expression_pca", "geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]
BASE_KEY = {"expression_pca": "expression_pca", "geneformer_v1": "geneformer", "scgpt_cp": "scgpt", "uce_4l": "uce4", "uce_33l": "uce33"}
# (metric, header line 1, header line 2); a pair under a spanner has an empty line 1
GROUPS = [("Batch correction", [("silhouette_batch", "ASW", "batch"), ("ilisi_knn", "", "iLISI"), ("kbet_per_label", "", "kBET"),
                                ("graph_connectivity", "Graph", "conn."), ("pcr_comparison", "PCR", "comp.")]),
          ("Bio-conservation", [("isolated_labels", "Isolated", "labels"), ("nmi_ari_cluster_labels_leiden_nmi", "", "NMI"),
                                ("nmi_ari_cluster_labels_leiden_ari", "", "ARI"), ("silhouette_label", "ASW", "label"), ("clisi_knn", "", "cLISI")]),
          ("Additional", [("bras", "", "BRAS"), ("nmi_ari_cluster_labels_kmeans_nmi", "", "NMI"), ("nmi_ari_cluster_labels_kmeans_ari", "", "ARI")])]
SPAN = [("nmi_ari_cluster_labels_leiden_nmi", "nmi_ari_cluster_labels_leiden_ari", "Leiden"),
        ("nmi_ari_cluster_labels_kmeans_nmi", "nmi_ari_cluster_labels_kmeans_ari", "k-means")]
AGGS = [("agg_batch_primary", "Batch"), ("agg_bio_primary", "Bio"), ("agg_total_primary", "Total")]
FLAT = 0.05                     # columns spanning less than this are drawn at the smallest circle size
FLAT_NAME = {"silhouette_label": "ASW label", "clisi_knn": "cLISI"}   # names of near-constant columns as written in the caption notes

met = pd.concat([pd.read_csv(C1 + "metrics_long.tsv", sep="\t"), pd.read_csv(C1B + "metrics_long.tsv", sep="\t")], ignore_index=True)
keep = np.zeros(len(met), bool)
for c, (bk, lk) in PRIMARY.items():
    keep |= ((met.cohort == COH[c]) & (met.batch_key == bk) & (met.label_key == lk)).to_numpy()
met = met[keep].copy()
met["cohort"] = met.cohort.map({v: k for k, v in COH.items()})


def rep_ids(c):
    bk = PRIMARY[c][0]
    return BASE + [f"expression_scvi__{bk}"] + [f"{b}__harmony__{bk}" for b in BASE]


def style(rep_id):
    """(row label, colour, marker, after Harmony)"""
    if rep_id.startswith("expression_scvi"):
        return fs.name("scvi"), fs.EXTERNAL_COLOR["scvi"], fs.EXTERNAL_MARKER, False
    base = rep_id.split("__")[0]
    k = BASE_KEY[base]
    col = fs.CONTROL_COLOR[k] if k == "expression_pca" else fs.REP_COLOR[k]
    if "__harmony__" in rep_id:
        return fs.name(k) + " + Harmony", col, "o", True
    return fs.name(k), col, "o", False


def val(c, rep_id, metric):
    d = met[(met.cohort == c) & (met.rep_id == rep_id) & (met.metric == metric)]
    assert len(d) == 1, (c, rep_id, metric, len(d))
    return float(d.value_full_cells.iloc[0])


METRICS = [m for _, cols in GROUPS for m, _, _ in cols]

# ---------------------------------------------------------------- checks
ck = hp.Checks()
OV_TOTAL = {"expression_pca": (0.657, 0.549, 0.605), "geneformer_v1": (0.582, 0.484, 0.544), "scgpt_cp": (0.567, 0.515, 0.602),
            "uce_4l": (0.671, 0.548, 0.630), "uce_33l": (0.661, 0.542, 0.621), "scvi": (0.666, 0.586, 0.664), "pca_harmony": (0.701, 0.641, 0.629)}
vmin, vmax = np.inf, -np.inf
for i, c in enumerate(fs.COHORTS):
    bk = PRIMARY[c][0]
    for k, want in OV_TOTAL.items():
        rid = {"scvi": f"expression_scvi__{bk}", "pca_harmony": f"expression_pca__harmony__{bk}"}.get(k, k)
        ck.num(f"{c} Total {rid}", val(c, rid, "agg_total_primary"), want[i], 0.00051)
    for rid in rep_ids(c):
        b = np.mean([val(c, rid, m) for m, _, _ in GROUPS[0][1]])
        o = np.mean([val(c, rid, m) for m, _, _ in GROUPS[1][1]])
        ck.num(f"{c} {rid} Batch = mean of the five displayed batch metrics", b, round(val(c, rid, "agg_batch_primary"), 6), 2e-6)
        ck.num(f"{c} {rid} Bio = mean of the five displayed bio metrics", o, round(val(c, rid, "agg_bio_primary"), 6), 2e-6)
        ck.num(f"{c} {rid} Total = 0.4 Batch + 0.6 Bio", 0.4 * b + 0.6 * o, round(val(c, rid, "agg_total_primary"), 6), 2e-6)
        for m in METRICS:
            vmin, vmax = min(vmin, val(c, rid, m)), max(vmax, val(c, rid, m))
    flat = [m for m in METRICS if np.ptp([val(c, r, m) for r in rep_ids(c)]) < FLAT]
    ck.info(f"{c}: columns spanning less than {FLAT} (smallest circle): {', '.join(flat) if flat else 'none'}")
ck.same("all displayed metric values lie in [0, 1]", bool(vmin >= 0 and vmax <= 1), True)
ck.info(f"range of the displayed individual metrics: {vmin:.4f} to {vmax:.4f}")

# ---------------------------------------------------------------- geometry [mm inside a block]
ROW, GROUP_GAP = 3.6, 1.4
R_MIN, R_MAX = 0.45, 1.5
X_MARK, X_LABEL = 1.7, 3.6
PITCH, GGAP = 7.55, 2.6
x = 33.0
COLX, GSPAN = {}, []
for gname, cols in GROUPS:
    x_start = x
    for m, _, _ in cols:
        COLX[m] = x + 1.6                                   # circle centre; the number starts at +1.85
        x += PITCH
    GSPAN.append((gname, x_start, x - 0.9))
    x += GGAP
BAR_W, BAR_PITCH, NUM_RIGHT = 5.6, 11.5, 9.8               # bar length for 1.0; numbers right-aligned at COLX + NUM_RIGHT
x_bar0 = x
for a, _ in AGGS:
    COLX[a] = x
    x += BAR_PITCH
GSPAN.append(("Aggregate", x_bar0, x - 1.1))
BLOCK_W = fs.WIDTH_MM - 2 * M
assert COLX["agg_total_primary"] + NUM_RIGHT <= BLOCK_W - 0.5
HEAD = 9.4                                                  # header height inside the block, below the strip
BLOCK_H = HEAD + 11 * ROW + GROUP_GAP
cmap = mpl.colormaps[fs.SEQ_CMAP]
LINE = fs.FS["tick"] * 1.12 / hp.PT                         # header line pitch [mm]

P = hp.Page(188.3)
fig = P.fig
src = hp.Source("FigureS1")
# no key rows (amendment 2026-11-30): colours, circle colour and area, bars and the row order are defined in the caption

y0 = M
for letter, c in zip("ABC", fs.COHORTS):
    fs.panel_head(fig, M, y0, letter)
    top = y0 + 4.2 + 4.1
    ax = P.ax(M, top, BLOCK_W, BLOCK_H)
    ax.set_xlim(0, BLOCK_W)
    ax.set_ylim(BLOCK_H, 0)
    ax.axis("off")
    fs.cohort_strip(ax, c, right="")                     # cohort name only; n, batch and label variables in the caption
    # headers: group spanners with a rule, then column headers bottom-aligned on one baseline
    y_base = HEAD - 0.8
    for gname, xa, xb in GSPAN:
        ax.text((xa + xb) / 2, 0.3, gname, ha="center", va="top", fontsize=fs.FS["label"], color=INK)
        ax.plot([xa, xb], [3.0, 3.0], color=AXC, lw=fs.LW["axis"])
    for _, cols in GROUPS:
        for m, l1, l2 in cols:
            ax.text(COLX[m] + 1.0, y_base, l2, ha="center", va="bottom", fontsize=fs.FS["tick"], color=AXC)
            if l1:
                ax.text(COLX[m] + 1.0, y_base - LINE, l1, ha="center", va="bottom", fontsize=fs.FS["tick"], color=AXC)
    for m1, m2, word in SPAN:
        xa, xb = COLX[m1] - 1.4, COLX[m2] + 3.4
        ax.text((xa + xb) / 2, y_base - LINE, word, ha="center", va="bottom", fontsize=fs.FS["tick"], color=AXC)
        ax.plot([xa, xb], [y_base - LINE + 0.15, y_base - LINE + 0.15], color=FAINT, lw=fs.LW["hair"])
    for a, lab in AGGS:
        ax.text(COLX[a] + NUM_RIGHT, y_base, lab, ha="right", va="bottom", fontsize=fs.FS["tick"], color=INK if a == "agg_total_primary" else AXC)
    ax.text(X_LABEL, y_base, "Representation", ha="left", va="bottom", fontsize=fs.FS["tick"], color=AXC)   # rows by Total: caption
    ids = rep_ids(c)
    lo = {m: min(val(c, r, m) for r in ids) for m in METRICS}
    hi = {m: max(val(c, r, m) for r in ids) for m in METRICS}
    groups = [sorted([r for r in ids if not style(r)[3]], key=lambda r: -val(c, r, "agg_total_primary")),
              sorted([r for r in ids if style(r)[3]], key=lambda r: -val(c, r, "agg_total_primary"))]
    k = 0
    for gi, grp in enumerate(groups):
        for rid in grp:
            yc = HEAD + (k + 0.5) * ROW + gi * GROUP_GAP
            if k % 2 == 0:
                ax.add_patch(Rectangle((0, yc - ROW / 2), BLOCK_W, ROW, facecolor=fs.SHADE["zebra"], edgecolor="none", zorder=0))
            lab, col, marker, harm = style(rid)
            ax.plot([X_MARK], [yc], ls="none", marker=marker, ms=3.2 * fs.MARKER_SCALE[marker] * (fs.PAIR_SCALE if harm else 1.0),
                    mfc=col, mec=col, zorder=3)
            ax.text(X_LABEL, yc, lab, ha="left", va="center", fontsize=fs.FS["tick"], color=INK)
            row = dict(cohort=c, batch_key=PRIMARY[c][0], label_key=PRIMARY[c][1], group="after Harmony" if harm else "uncorrected",
                       order_within_group=grp.index(rid) + 1, representation=lab)
            for m in METRICS:
                v = val(c, rid, m)
                span = hi[m] - lo[m]
                pos = (v - lo[m]) / span if span >= FLAT else 0.0
                r = np.sqrt(R_MIN ** 2 + pos * (R_MAX ** 2 - R_MIN ** 2))
                ax.add_patch(Circle((COLX[m], yc), r, facecolor=cmap(v), edgecolor="none", zorder=3))
                ax.text(COLX[m] + 1.85, yc, f"{v:.2f}", ha="left", va="center", fontsize=fs.FS["annot"], color=AXC)
                row[m] = v
                row[m + "__area_position"] = pos
            for a, alab in AGGS:
                v = val(c, rid, a)
                total = a == "agg_total_primary"
                ax.add_patch(Rectangle((COLX[a], yc - 0.85), BAR_W * v, 1.7, facecolor=AXC if total else FAINT, edgecolor="none", zorder=3))
                ax.text(COLX[a] + NUM_RIGHT, yc, f"{v:.2f}", ha="right", va="center", fontsize=fs.FS["annot"], color=INK)
                row[alab] = v
            src.add(letter, **row)
            k += 1
    ax.plot([0, BLOCK_W], [HEAD + len(groups[0]) * ROW + GROUP_GAP / 2] * 2, color=fs.NEUTRAL["grid"], lw=0.5, zorder=1)
    y0 = top + BLOCK_H + 2.6

# ---------------------------------------------------------------- the caption notes carry what was removed from the art
NOTES = hp.FIG + "/final/caption_notes/FigureS1.md"
notes = open(NOTES).read() if os.path.exists(NOTES) else ""
ck.same("caption notes exist", bool(notes), True)
for c in fs.COHORTS:
    s_ = f"{fs.name(c)}: {hp.donors(c)}; batch variable: {KEY_TEXT[PRIMARY[c][0]]}; label variable: {KEY_TEXT[PRIMARY[c][1]]}"
    ck.same(f"caption notes state '{s_}'", s_ in notes, True)
    flat = [m for m in METRICS if np.ptp([val(c, r, m) for r in rep_ids(c)]) < FLAT]
    s_ = f"{fs.name(c)}: " + ", ".join(FLAT_NAME[m] for m in flat)
    ck.same(f"caption notes list the near-constant columns '{s_}'", s_ in notes, True)
s_ = f"less than {FLAT:g}"
ck.same(f"caption notes state the size threshold '{s_}'", s_ in notes, True)

os.makedirs(hp.FIG + "/final", exist_ok=True)
for path, n in src.write(remove_stale=True):
    print("source data", os.path.relpath(path, hp.FIG), n, "rows")
ck.finish(hp.FIG + "/logs/figS1_final_checks.txt")
hp.report_page(fig, hp.FIG + "/final/FigureS1")
