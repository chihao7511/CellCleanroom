"""Figure 7 (final art, figstyle3): batch integration (scIB metrics, three cohorts) and perturbation prediction (two cell lines).
Batch integration: A batch-correction against bio-conservation score with Harmony as an arrow; B Total score per
representation (all cells and 20 donor subsets) with the count of subsets above expression PCA; C Total under five
aggregation rules. Perturbation prediction: D within a cell line; E across cell lines.

Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key block, no section banners and no explanatory text on the figure. Strips carry
only the cohort or facet name; the Spearman rho of B, the n per strip and per perturbation facet, the marker and arrow meanings and
the aggregation rules are in final/caption_notes/Figure7.md, and the checks below verify that the numbers printed there match the
result files.
Polish 2026-11-30 (second pass): A iso-Total lines labelled along the line in Skin only ("Total 0.65", "0.70"), white marker
edges and a minimal dodge (DODGE_MM, logged and stated in the caption notes), white boxes behind the direct labels; B title in
sentence case; D and E each with their own x label.

Expression PCA (C1 PROTOCOL section 2: log1p CP10K, 2,000 Seurat HVGs on all cells, 50 unscaled PCs) is not the published
expression baseline of the annotation benchmark (logistic regression on 1,000 standardized genes). It is therefore named
fs.name("expression_pca"), drawn in fs.CONTROL_COLOR, and left out of the rank comparison (rho over the four encoders, n = 4).
Every plotted number is read from the C1 / C1b / C2 result tables.
Run on the server:  python -B scripts/fig7_final.py
Outputs: final/Figure7.{pdf,png}, final/source_data/Figure7<panel>.tsv, logs/fig7_final_checks.txt
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle3 as fs
import fig57_helpers as hp

fs.apply()
C1 = hp.R + "/revision/C1_integration/results/tables/C1_"
C1B = hp.R + "/revision/C1b_integration_lung/results/tables/C1b_"
C2 = hp.R + "/revision/C2_perturbation/results/"
INK, AXC, FAINT, MUTED = fs.NEUTRAL["ink"], fs.NEUTRAL["axis"], fs.NEUTRAL["faint"], fs.NEUTRAL["muted_text"]
M = fs.MARGIN_MM

# ---------------------------------------------------------------- integration data
COH = {"blood": "hiha", "skin": "skin", "lung": "lung"}
PRIMARY = {"blood": ("batch_id", "AIFI_L2"), "skin": ("donor_id", "Cell_type_granular_v2"), "lung": ("donor_id", "fine_label")}
BASE = ["expression_pca", "geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]
ENC_IDS = BASE[1:]
BASE_KEY = {"expression_pca": "expression_pca", "geneformer_v1": "geneformer", "scgpt_cp": "scgpt", "uce_4l": "uce4", "uce_33l": "uce33"}


def load(name):
    d = pd.concat([pd.read_csv(C1 + name, sep="\t"), pd.read_csv(C1B + name, sep="\t")], ignore_index=True)
    keep = np.zeros(len(d), bool)
    for c, (bk, lk) in PRIMARY.items():
        keep |= ((d.cohort == COH[c]) & (d.batch_key == bk) & (d.label_key == lk)).to_numpy()
    d = d[keep].copy()
    d["cohort"] = d.cohort.map({v: k for k, v in COH.items()})
    return d


met = load("metrics_long.tsv")
res = load("resample_values_long.tsv")
dif = load("paired_diff_vs_pca.tsv")
rnk = load("rank_vs_annotation.tsv")


def rep_ids(c):
    """Fixed row order: five uncorrected representations, scVI, then the five after Harmony."""
    bk = PRIMARY[c][0]
    return BASE + [f"expression_scvi__{bk}"] + [f"{b}__harmony__{bk}" for b in BASE]


def style(rep_id):
    """(long name, short name, colour, marker, after Harmony)"""
    if rep_id.startswith("expression_scvi"):
        return fs.name("scvi"), fs.name("scvi", True), fs.EXTERNAL_COLOR["scvi"], fs.EXTERNAL_MARKER, False
    base = rep_id.split("__")[0]
    k = BASE_KEY[base]
    col = fs.CONTROL_COLOR[k] if k == "expression_pca" else fs.REP_COLOR[k]
    if "__harmony__" in rep_id:
        return fs.name(k) + " + Harmony", fs.name(k, True) + " + H.", col, "o", True
    return fs.name(k), fs.name(k, True), col, "o", False


def val(c, rep_id, metric, col="value_full_cells"):
    d = met[(met.cohort == c) & (met.rep_id == rep_id) & (met.metric == metric)]
    assert len(d) == 1, (c, rep_id, metric, len(d))
    return float(d[col].iloc[0])


# ---------------------------------------------------------------- perturbation data
summ = pd.read_csv(C2 + "summary_long.tsv", sep="\t")
pdif = pd.read_csv(C2 + "paired_differences.tsv", sep="\t")
cov = pd.read_csv(C2 + "coverage.tsv", sep="\t")
PRIM = dict(coverage="intersection_all", readout="pca10", metric="l2_top1000")
EVALS = [("D", "replogle_k562_essential", "random", "K562"), ("D", "replogle_rpe1_essential", "random", "RPE1"),
         ("E", "replogle_rpe1_essential->replogle_k562_essential", "xline_unseen", "RPE1 → K562"),
         ("E", "replogle_k562_essential->replogle_rpe1_essential", "xline_unseen", "K562 → RPE1")]
ARMS = [("geneformer_v1_10m", fs.name("geneformer"), fs.REP_COLOR["geneformer"], "o"),
        ("scgpt_cp", fs.name("scgpt"), fs.REP_COLOR["scgpt"], "o"),
        ("uce4l_token_encoder", fs.name("uce4"), fs.REP_COLOR["uce4"], "o"),
        ("uce33l_token_encoder", fs.name("uce33"), fs.REP_COLOR["uce33"], "o"),
        ("uce_esm2_input", fs.name("esm2"), fs.EXTERNAL_COLOR["esm2"], fs.EXTERNAL_MARKER),
        ("expr_trainPCA10", fs.name("expression_10pcs"), fs.CONTROL_COLOR["expression_10pcs"], "o")]
RANDOM_ARMS = ["random_d10_avg", "random_d256_avg", "random_d512_avg", "random_d1280_avg", "random_d5120_avg"]
FM_ARMS = [a[0] for a in ARMS[:5]]
XLIM = {"K562": (-2.6, 8.4), "RPE1": (-2.6, 8.4), "RPE1 → K562": (-10.4, 3.8), "K562 → RPE1": (-1.95, 0.65)}   # room for the off-scale pointers
XTICKS = {"K562": [0, 2, 4, 6, 8], "RPE1": [0, 2, 4, 6, 8], "RPE1 → K562": [-8, -4, 0], "K562 → RPE1": [-1, -0.5, 0, 0.5]}


def pert(dataset, split, arm):
    """reduction of L2 error relative to the mean baseline [%] (positive = lower error), 95% interval, n, label, baseline L2"""
    q = (summ.dataset == dataset) & (summ.split == split)
    for k, v in PRIM.items():
        q &= summ[k] == v
    base = summ[q & (summ.arm == "mean_baseline") & (summ.score_type == "raw")]
    d = summ[q & (summ.arm == arm) & (summ.score_type == "delta_vs_mean")]
    assert len(base) == 1 and len(d) == 1, (dataset, split, arm, len(base), len(d))
    b = float(base.estimate.iloc[0])
    r = d.iloc[0]
    p = pdif[(pdif.dataset == dataset) & (pdif.split == split) & (pdif.arm == arm) & (pdif.score_type == "delta_vs_mean") &
             (pdif.coverage == PRIM["coverage"]) & (pdif.readout == PRIM["readout"]) & (pdif.metric == PRIM["metric"])]
    assert len(p) == 1 and abs(float(p.estimate.iloc[0]) - float(r.estimate)) < 1e-9
    return (-100 * float(r.estimate) / b, -100 * float(r.ci95_hi) / b, -100 * float(r.ci95_lo) / b, int(r.n_test_perturbations), r.label_vs_reference, b)


def rho4(c):
    """Spearman rho between the annotation rank and the integration (Total) rank of the four encoders (n = 4)."""
    r = rnk[(rnk.cohort == c) & (rnk.metric == "agg_total_primary")].set_index("representation").loc[ENC_IDS]
    a = r.annotation_fine_macro_recall.rank(ascending=False)
    t = r.value_full_cells.rank(ascending=False)
    return float(np.corrcoef(a, t)[0, 1]), a.astype(int), t.astype(int), r


# ---------------------------------------------------------------- checks (expected values from RESULTS_REVIEW_BY_COMMENT_CN.md)
ck = hp.Checks()
OV_TOTAL = {"expression_pca": (0.657, 0.549, 0.605), "geneformer_v1": (0.582, 0.484, 0.544), "scgpt_cp": (0.567, 0.515, 0.602),
            "uce_4l": (0.671, 0.548, 0.630), "uce_33l": (0.661, 0.542, 0.621), "scvi": (0.666, 0.586, 0.664), "pca_harmony": (0.701, 0.641, 0.629)}
ANNOT_EXPR = {"blood": 60.61, "skin": 62.05, "lung": 76.69}           # published expression baseline (Figure 4B), stored in the rank table
RHO4 = {"blood": 0.8, "skin": 1.0, "lung": 1.0}
for i, c in enumerate(fs.COHORTS):
    bk = PRIMARY[c][0]
    for k, want in OV_TOTAL.items():
        rid = {"scvi": f"expression_scvi__{bk}", "pca_harmony": f"expression_pca__harmony__{bk}"}.get(k, k)
        ck.num(f"{c} Total {rid}", val(c, rid, "agg_total_primary"), want[i], 0.00051)
    for rid in rep_ids(c):
        ck.num(f"{c} 0.4 Batch + 0.6 Bio vs stored Total {rid}", 0.4 * val(c, rid, "agg_batch_primary") + 0.6 * val(c, rid, "agg_bio_primary"),
               round(val(c, rid, "agg_total_primary"), 6), 2e-6)
    rr = rnk[(rnk.cohort == c) & (rnk.metric == "agg_total_primary")].set_index("representation")
    ck.num(f"{c} rank table: annotation score paired with expression_pca is the published expression baseline (logistic regression, "
           f"1,000 standardized genes), not a PCA representation", float(rr.loc["expression_pca", "annotation_fine_macro_recall"]), ANNOT_EXPR[c], 0.005)
    rho, a, t, _ = rho4(c)
    ck.num(f"{c} Spearman rho, four encoders (annotation rank vs Total rank)", rho, RHO4[c], 1e-9)
    ck.info(f"{c} stored rho over five items incl. expression_pca (not drawn): {float(rr.spearman_rho_vs_annotation_n5.iloc[0])}; "
            f"encoder ranks annotation {dict(a)} integration {dict(t)}")
fm = []
for _, ds, sp, nm in EVALS:
    for a in [x[0] for x in ARMS] + RANDOM_ARMS + ["no_change"]:
        e, lo, hi, n, lab, b = pert(ds, sp, a)
        ck.same(f"{nm} {a}: label_vs_reference agrees with the interval", lab != "not_distinguishable", bool(lo > 0 or hi < 0))
        if a in FM_ARMS:
            fm.append((sp, e, lab))
            ck.info(f"{nm} (n = {n}) {a}: reduction {e:+.2f}% [{lo:+.2f}, {hi:+.2f}] {lab}; mean-baseline L2 {b:.3f}")
ck.num("within cell line, smallest reduction among the five model-derived embeddings [%]", min(x[1] for x in fm if x[0] == "random"), 2.5, 0.051)
ck.num("within cell line, largest reduction among the five model-derived embeddings [%]", max(x[1] for x in fm if x[0] == "random"), 6.1, 0.051)
ck.same("cross cell line: model-derived embeddings labelled better than the mean baseline", sum(x[2] == "better" for x in fm if x[0] == "xline_unseen"), 0)
for ds, want in [("replogle_k562_essential", 1092), ("replogle_rpe1_essential", 1543)]:
    ck.num(f"{ds} perturbations in the data set", float(cov[cov.dataset == ds].n_total.iloc[0]), want, 0)

# ---------------------------------------------------------------- page (no key block: colours and encodings are defined in the caption)
TITLE_MAX = 45                    # amendment 2026-11-30: one short neutral title per panel
TITLES = {"A": "Batch correction and bio-conservation", "B": "Integration total score per representation",
          "C": "Total score under five aggregation rules", "D": "Perturbation prediction within a cell line",
          "E": "Perturbation prediction across cell lines"}
for k, t in TITLES.items():
    ck.same(f"title {k} at most {TITLE_MAX} characters ({len(t)})", len(t) <= TITLE_MAX, True)
P = hp.Page(218.8)
fig = P.fig
src = hp.Source("Figure7")
HEAD = 8.6
MS_PT = 3.0                       # one representation in A (B uses MS_PT_B)
MS_PT_B = 3.4

# ---------------------------------------------------------------- A  batch correction against bio-conservation
yA = M
P.panel("A", M, yA, TITLES["A"])
yA_ax, hA = yA + HEAD, 53.0
xA0, gA = M + 11.0, 3.0
wA = (P.W - M - xA0 - 2 * gA) / 3
xs_all = [val(c, r, "agg_batch_primary") for c in fs.COHORTS for r in rep_ids(c)]
ys_all = [val(c, r, "agg_bio_primary") for c in fs.COHORTS for r in rep_ids(c)]
xl = (min(xs_all) - 0.035, max(xs_all) + 0.03)
yl = (min(ys_all) - 0.032, max(ys_all) + 0.035)
# Hand-placed direct labels where three or four markers lie within 2 mm (blood, skin): offset [mm], alignment. Others are placed automatically.
MANUAL = {"blood": {"uce_4l": (-0.6, 2.4, "right", "bottom"), "scvi": (0.8, -3.0, "left", "top"), "uce_33l": (-1.4, -1.7, "right", "top"),
                    "expression_pca": (-1.7, 0.4, "right", "center"), "geneformer_v1": (0.0, 1.7, "center", "bottom"), "scgpt_cp": (-1.7, 0.0, "right", "center")},
          "lung": {"uce_33l": (-1.7, 0.9, "right", "center"), "uce_4l": (0.3, 1.8, "center", "bottom")},
          "skin": {"uce_4l": (-3.0, 3.0, "right", "bottom"), "uce_33l": (-3.0, -1.6, "right", "top"), "expression_pca": (2.0, -3.4, "left", "top"),
                   "geneformer_v1": (-1.6, -1.7, "left", "top"), "scgpt_cp": (-1.7, 0.0, "right", "center"), "scvi": (0.0, 1.8, "center", "bottom")}}
ISO = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
ISO_LABELLED = {0.65: "Total 0.65", 0.70: "0.70"}    # two line labels, in the Skin facet (its top half is empty); all lines in the caption
ISO_FACET = "skin"
DODGE_MM = 1.5                                       # minimum centre distance of two uncorrected markers / scVI [mm]
DODGED = []
axA = []
for i, c in enumerate(fs.COHORTS):
    ax = P.ax(xA0 + i * (wA + gA), yA_ax, wA, hA)
    axA.append(ax)
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    w_mm, h_mm = P.ax_mm(ax)
    per_x, per_y = (xl[1] - xl[0]) / w_mm, (yl[1] - yl[0]) / h_mm
    iso_boxes = []                                   # positions of the iso-line labels (kept clear of the direct labels)
    ang = np.degrees(np.arctan2(-0.4 / 0.6 / per_y, 1 / per_x))   # direction of an iso-Total line on the page
    for t in ISO:                                    # equal Total = 0.4 batch + 0.6 bio
        ax.plot(np.array(xl), (t - 0.4 * np.array(xl)) / 0.6, color=FAINT, lw=0.45, ls=(0, (3, 2)), zorder=0)
        if c == ISO_FACET and t in ISO_LABELLED:     # on the line, inside the plot, away from both axes
            yy = yl[1] - 5.5 * per_y
            xx = (t - 0.6 * yy) / 0.4
            assert xl[0] + 8 * per_x < xx < xl[1] - 6 * per_x, (t, xx)
            ax.text(xx, yy, ISO_LABELLED[t], fontsize=fs.FS["annot"], color=MUTED, style="italic", ha="center", va="center",
                    rotation=ang, rotation_mode="anchor", zorder=1, bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
            half = 0.5 * 0.55 * fs.FS["annot"] * len(ISO_LABELLED[t]) / hp.PT
            u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            iso_boxes += [(xx + d * u[0] * per_x, yy + d * u[1] * per_y, 1.2) for d in np.linspace(-half, half, 7)]
    bk = PRIMARY[c][0]
    sv = f"expression_scvi__{bk}"
    # uncorrected markers and scVI: true positions, then a minimal dodge (page mm) where two centres are closer than DODGE_MM
    true = {b: (val(c, b, "agg_batch_primary"), val(c, b, "agg_bio_primary")) for b in BASE + [sv]}
    mm = {b: np.array([x / per_x, y / per_y]) for b, (x, y) in true.items()}
    for _ in range(50):
        moved = False
        for a_ in mm:
            for b_ in mm:
                if a_ < b_:
                    d = mm[b_] - mm[a_]
                    dist = float(np.hypot(*d))
                    if dist < DODGE_MM - 1e-6:
                        u = d / dist
                        mm[a_] -= u * (DODGE_MM - dist) / 2
                        mm[b_] += u * (DODGE_MM - dist) / 2
                        moved = True
        if not moved:
            break
    drawn = {b: (mm[b][0] * per_x, mm[b][1] * per_y) for b in mm}
    for b in mm:
        off = float(np.hypot((drawn[b][0] - true[b][0]) / per_x, (drawn[b][1] - true[b][1]) / per_y))
        if off > 0.005:
            DODGED.append((c, style(b)[0], off))
            ck.info(f"A {c}: {style(b)[0]} marker drawn {off:.2f} mm from its value (dodge; minimum centre distance {DODGE_MM} mm)")
    pts, segs = [], []
    for b in BASE:
        h = f"{b}__harmony__{bk}"
        p0 = drawn[b]
        p1 = (val(c, h, "agg_batch_primary"), val(c, h, "agg_bio_primary"))
        m0, m1 = fs.paired(ax, *p0, *p1, style(b)[2], size=MS_PT + 0.3, zorder=4)
        for m_ in (m0, m1):                          # thin white edge: touching markers stay distinguishable
            m_.set_markeredgecolor("white")
            m_.set_markeredgewidth(0.45)
        pts.append((b, *p0))
        segs.append((p0, p1))
        for rid, (x, yv) in [(b, true[b]), (h, p1)]:
            src.add("A", cohort=c, batch_key=bk, label_key=PRIMARY[c][1], representation=style(rid)[0], after_harmony=style(rid)[4],
                    batch_correction_score=x, bio_conservation_score=yv, total_score=val(c, rid, "agg_total_primary"))
    p = drawn[sv]
    ln = fs.level_marker(ax, *p, fs.EXTERNAL_COLOR["scvi"], size=MS_PT + 0.3, marker=fs.EXTERNAL_MARKER, zorder=5)
    ln.set_markeredgecolor("white")
    ln.set_markeredgewidth(0.45)
    pts.append((sv, *p))
    src.add("A", cohort=c, batch_key=bk, label_key=PRIMARY[c][1], representation=style(sv)[0], after_harmony=False,
            batch_correction_score=true[sv][0], bio_conservation_score=true[sv][1], total_score=val(c, sv, "agg_total_primary"))
    obstacles = [(x1, y1, 1.0) for _, (x1, y1) in segs] + iso_boxes
    for (x0, y0), (x1, y1) in segs:
        obstacles += [(x0 + s * (x1 - x0), y0 + s * (y1 - y0), 0.45) for s in np.linspace(0.08, 0.92, 14)]
    man = MANUAL.get(c, {})
    auto = []
    for r, x, yv in pts:
        k = "scvi" if r.startswith("expression_scvi") else r
        if k in man:
            dx, dy, ha, va = man[k]
            far = (dx * dx + dy * dy) ** 0.5 > 2.4
            ax.annotate(style(r)[1], (x, yv), xytext=(dx * hp.PT, dy * hp.PT), textcoords="offset points", ha=ha, va=va, fontsize=fs.FS["annot"],
                        color=style(r)[2], zorder=7,
                        arrowprops=dict(arrowstyle="-", color=style(r)[2], lw=fs.LW["hair"] + 0.1, shrinkA=0.5, shrinkB=1.6) if far else None)
        else:
            auto.append((x, yv, style(r)[1], style(r)[2]))
    failed = hp.place_labels(P, ax, auto, obstacles=obstacles, size=fs.FS["annot"], force=True)
    ck.same(f"{c} A: every uncorrected representation and scVI labelled", failed, [])
    for t_ in ax.texts:                              # direct labels interrupt the dashed iso-Total lines instead of sitting on them
        if t_.get_zorder() == 7:
            t_.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.2))
    ax.set_xticks([0.4, 0.5, 0.6, 0.7])
    ax.set_xticklabels(["0.40", "0.50", "0.60", "0.70"])
    ax.set_yticks([0.55, 0.65, 0.75])
    ax.set_yticklabels(["0.55", "0.65", "0.75"] if i == 0 else [])
    hp.strip(P, ax, c)                               # cohort name only (n of donors in the caption)
axA[0].set_ylabel(fs.LABEL["bio_score"])
axA[1].set_xlabel(fs.LABEL["batch_score"])
yA_end = yA_ax + hA + 8.0

# ---------------------------------------------------------------- B  Total per representation, all cells and 20 donor subsets
yB = yA_end + 2.4
P.panel("B", M, yB, TITLES["B"])
ROW = 2.9
YTOP_B = 11.75                                       # one header line ("> PCA") above the eleven rows
yB_ax, hB = yB + HEAD, (YTOP_B + 0.6) * ROW
xB0, gB = M + 24.6, 2.6
wB = (P.W - M - xB0 - 2 * gB) / 3
FRAC = 0.79                                          # share of the axes width used for the score; the rest holds the count column
tmin = min(val(c, r, "agg_total_primary", "resample_min") for c in fs.COHORTS for r in rep_ids(c))
tmax = max(val(c, r, "agg_total_primary", "resample_max") for c in fs.COHORTS for r in rep_ids(c))
x_lo, x_hi = tmin - 0.012, tmax + 0.012
x_end = x_lo + (x_hi - x_lo) / FRAC
x_cnt = x_hi + (x_end - x_hi) * 0.62
axB = []
RHO_DRAWN = {}
for i, c in enumerate(fs.COHORTS):
    ids = rep_ids(c)
    ax = P.ax(xB0 + i * (wB + gB), yB_ax, wB, hB)
    axB.append(ax)
    pca_full = val(c, "expression_pca", "agg_total_primary")
    ax.plot([pca_full, pca_full], [-0.6, 10.6], color=fs.NEUTRAL["reference"], lw=0.7, zorder=0.6)
    pca_res = res[(res.cohort == c) & (res.rep_id == "expression_pca") & (res.metric == "agg_total_primary")].set_index("resample").value.sort_index()
    for k, r in enumerate(ids):
        yk = 10 - k
        v = res[(res.cohort == c) & (res.rep_id == r) & (res.metric == "agg_total_primary")].set_index("resample").value.sort_index()
        assert len(v) == 20
        lab, _, col, marker, harm = style(r)
        fs.units(ax, yk, v.to_numpy(), col, orient="h", width=0.22, seed=k, size=1.4, alpha=0.4)
        fs.level_marker(ax, val(c, r, "agg_total_primary"), yk, col, marker=marker, size=MS_PT_B * (fs.PAIR_SCALE if harm else 1.0), zorder=6)
        if r == "expression_pca":
            npos = np.nan
        else:
            row = dif[(dif.cohort == c) & (dif.rep_id == r) & (dif.metric == "agg_total_primary")].iloc[0]
            npos = int(row.resample_n_diff_positive)
            assert npos == int(((v - pca_res) > 0).sum())
            ax.text(x_cnt, yk, f"{npos}/20", ha="right", va="center", fontsize=fs.FS["annot"], color=INK)
        src.add("B", cohort=c, representation=lab, after_harmony=harm, total_all_cells=val(c, r, "agg_total_primary"), subset_min=v.min(),
                subset_max=v.max(), subset_median=v.median(), subsets_above_expression_pca=npos, n_subsets=20,
                **{f"subset_{j:02d}": v.loc[j] for j in v.index})
    ax.text(x_cnt, 10.75, "> PCA", ha="right", va="bottom", fontsize=fs.FS["tick"], color=AXC)   # header of the count column
    ax.axhline(4.5, color=fs.NEUTRAL["grid"], lw=0.5, zorder=0)
    fs.light_grid(ax, "x")
    ax.set_ylim(-0.6, YTOP_B)
    ax.set_xlim(x_lo, x_end)
    ax.set_xticks([0.5, 0.6, 0.7])
    ax.set_xticklabels(["0.50", "0.60", "0.70"])
    ax.spines["bottom"].set_bounds(x_lo, x_hi)
    ax.set_yticks([10 - k for k in range(11)])
    ax.set_yticklabels([style(r)[0] for r in ids] if i == 0 else [])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    rho, a, t, rr = rho4(c)
    hp.strip(P, ax, c)                               # rho (n = 4 encoders) moved to the caption notes; checked below
    RHO_DRAWN[c] = rho
    for e in ENC_IDS:
        src.add("B_rank", cohort=c, encoder=style(e)[0], annotation_fine_macro_recall_percent=float(rr.loc[e, "annotation_fine_macro_recall"]),
                rank_annotation_among_4=int(a[e]), integration_total=float(rr.loc[e, "value_full_cells"]), rank_integration_among_4=int(t[e]),
                spearman_rho_n4=rho)
axB[1].set_xlabel(fs.LABEL["total_score"])
axB[1].xaxis.set_label_coords(FRAC / 2, -0.12)
yB_end = yB_ax + hB + 7.6

# ---------------------------------------------------------------- C  Total under five aggregation rules
yC = yB_end + 2.4
P.panel("C", M, yC, TITLES["C"])
AGG = [("agg_total_primary", "primary"), ("agg_total_S1_bras", "BRAS"), ("agg_total_S2_kmeans", "k-means"), ("agg_total_S3_no_pcr", "no PCR"),
       ("agg_total_S4_minmax", "min–max")]
XCOL = [0, 1, 2, 3, 4.22]                            # the min-max column is set apart (different scale)
cw, ROWC = 8.0, 2.8
yC_ax, hC = yC + HEAD, 11 * ROWC
xC0, gC = M + 24.6, 2.6
wC = cw * (XCOL[-1] + 1)
cmapC = mpl.colormaps[fs.SEQ_CMAP + "_r"]           # rank 1 (highest Total in the column) = brightest
normC = Normalize(1, 11)
axC = []
for i, c in enumerate(fs.COHORTS):
    ids = rep_ids(c)
    ax = P.ax(xC0 + i * (wC + gC), yC_ax, wC, hC)
    axC.append(ax)
    Mx = np.array([[val(c, r, m) for m, _ in AGG] for r in ids])
    RK = (-Mx).argsort(axis=0).argsort(axis=0) + 1
    for a in range(11):
        for b in range(5):
            fs.level_cell(ax, XCOL[b], a, RK[a, b], normC, cmap=cmapC, text=f"{Mx[a, b]:.2f}")
            src.add("C", cohort=c, representation=style(ids[a])[0], aggregation_rule=AGG[b][0], column_label=AGG[b][1], total_score=Mx[a, b],
                    rank_within_column=int(RK[a, b]))
    ax.set_xlim(-0.5, XCOL[-1] + 0.5)
    ax.set_ylim(10.5, -0.5)
    ax.axhline(5.5, color="white", lw=1.4, zorder=3)
    ax.set_xticks(XCOL)
    ax.set_xticklabels([l for _, l in AGG])
    ax.set_yticks(range(11))
    ax.set_yticklabels([style(r)[0] for r in ids] if i == 0 else [])
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    hp.strip(P, ax, c)
cax = P.ax(xC0 + 3 * wC + 2 * gC + 2.2, yC_ax + 1.0, 1.3, hC - 2.0)
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=normC, cmap=cmapC), cax=cax)
cb.set_ticks([1, 6, 11])
cb.ax.invert_yaxis()
cb.ax.tick_params(labelsize=fs.FS["tick"], length=1.5, pad=1)
cb.outline.set_linewidth(0.3)
cb.set_label(fs.LABEL["rank"], fontsize=fs.FS["label"], labelpad=2)
yC_end = yC_ax + hC + 4.2

# ---------------------------------------------------------------- D, E  perturbation prediction
yD = yC_end + 2.4
rows = [a[0] for a in ARMS] + ["random", "no_change"]
row_label = [a[1] for a in ARMS] + [fs.name("random") + ", 5 sizes", fs.name("no_change")]
ROWP = 3.0
yD_ax, hD = yD + HEAD, len(rows) * ROWP
xD0, wD = M + 26.0, 33.6
XF = [xD0, xD0 + wD + 2.4, xD0 + 2 * wD + 2.4 + 6.4, xD0 + 3 * wD + 2 * 2.4 + 6.4]
P.panel("D", M, yD, TITLES["D"])
P.panel("E", XF[2] - 5.0, yD, TITLES["E"])
N_DRAWN, OFF_DRAWN = {}, {}
axP = []
for i, (panel, ds, sp, nm) in enumerate(EVALS):
    ax = P.ax(XF[i], yD_ax, wD, hD)
    axP.append(ax)
    x0, x1 = XLIM[nm]
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    for k in range(len(rows)):                       # zebra rows carry the rows across the four facets (no meaning)
        if k % 2 == 0:
            ax.axhspan(len(rows) - 1 - k - 0.5, len(rows) - 1 - k + 0.5, facecolor=fs.SHADE["zebra"], edgecolor="none", zorder=0)
    fs.light_grid(ax, "x")
    fs.zero_line(ax, "v")
    n = None
    for k, (arm, lab, col, marker) in enumerate(ARMS):
        yk = len(rows) - 1 - k
        e, lo, hi, n, label, _ = pert(ds, sp, arm)
        assert x0 < e < x1
        fs.interval_marker(ax, e, yk, max(lo, x0), min(hi, x1), col, orient="h", excludes_zero=label != "not_distinguishable", marker=marker)
        src.add(panel, evaluation=nm, split=sp, n_test_perturbations=n, arm=lab, l2_reduction_percent=e, ci_low=lo, ci_high=hi, label_vs_mean_baseline=label,
                drawn_as="interval marker")
    yk = len(rows) - 1 - len(ARMS)
    for j, arm in enumerate(RANDOM_ARMS):
        e, lo, hi, _, label, _ = pert(ds, sp, arm)
        fs.interval_marker(ax, e, yk + (j - 2) * 0.19, lo, hi, fs.CONTROL_COLOR["random"], orient="h", excludes_zero=label != "not_distinguishable",
                           size=2.0, lw=0.6)
        src.add(panel, evaluation=nm, split=sp, n_test_perturbations=n, arm=f"{fs.name('random')} ({arm})", l2_reduction_percent=e, ci_low=lo, ci_high=hi,
                label_vs_mean_baseline=label, drawn_as="interval marker (one of five sub-rows)")
    e, lo, hi, _, label, _ = pert(ds, sp, "no_change")
    if x0 < e < x1:
        fs.interval_marker(ax, e, 0, lo, hi, fs.CONTROL_COLOR["no_change"], orient="h", excludes_zero=label != "not_distinguishable")
        how = "interval marker"
    else:
        fs.off_scale(ax, 0, "left" if e < x0 else "right", fs.fmt_signed(e), color=fs.CONTROL_COLOR["no_change"])
        how = "off-scale pointer"
    ck.info(f"{nm}: no change {e:+.2f}% drawn as {how} (axis {x0} to {x1})")
    src.add(panel, evaluation=nm, split=sp, n_test_perturbations=n, arm=fs.name("no_change"), l2_reduction_percent=e, ci_low=lo, ci_high=hi,
            label_vs_mean_baseline=label, drawn_as=how)
    ax.set_xticks(XTICKS[nm])
    ax.set_xticklabels([("−" if t < 0 else "") + f"{abs(t):g}" for t in XTICKS[nm]])
    ax.set_yticks(range(len(rows) - 1, -1, -1))
    ax.set_yticklabels(row_label if i == 0 else [])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    fs.cohort_strip(ax, None, right="", text=nm, color=fs.NEUTRAL["axis"])   # facet name only (n in the caption)
    N_DRAWN[nm] = n
    OFF_DRAWN[nm] = e if how == "off-scale pointer" else None
for xa, xb in [(XF[0], XF[1] + wD), (XF[2], XF[3] + wD)]:      # one x label per lettered panel (D, E)
    P.text((xa + xb) / 2, yD_ax + hD + 4.6, fs.LABEL["l2_reduction"], ha="center")

# ---------------------------------------------------------------- the caption notes carry the numbers removed from the art
NOTES = hp.FIG + "/final/caption_notes/Figure7.md"
notes = open(NOTES).read() if os.path.exists(NOTES) else ""
ck.same("caption notes exist", bool(notes), True)
for c in fs.COHORTS:
    s = f"{fs.name(c)}: ρ = {RHO_DRAWN[c]:.2f}"
    ck.same(f"caption notes state '{s}' (n = 4 encoders)", s in notes, True)
    s = fs.fmt_n(fs.COHORT_DONORS[c], "donors")
    ck.same(f"caption notes state '{s}'", s in notes, True)
for nm, n in N_DRAWN.items():
    s = f"{nm}: " + fs.fmt_n(n, "test perturbations")
    ck.same(f"caption notes state '{s}'", s in notes, True)
for c, nm_, off in DODGED:
    s = f"{fs.name(c)}, {nm_}: {off:.1f} mm"
    ck.same(f"caption notes state the dodge '{s}'", s in notes, True)
ck.same("caption notes name the labelled iso-Total lines", all(s in notes for s in ISO_LABELLED.values()), True)
for nm, e in OFF_DRAWN.items():
    if e is not None:
        s = f"{nm}: {fs.fmt_signed(e)}%"
        ck.same(f"caption notes state the off-scale value '{s}'", s in notes, True)

# ---------------------------------------------------------------- save
os.makedirs(hp.FIG + "/final", exist_ok=True)
for path, n in src.write(remove_stale=True):
    print("source data", os.path.relpath(path, hp.FIG), n, "rows")
ck.finish(hp.FIG + "/logs/fig7_final_checks.txt")
hp.report_page(fig, hp.FIG + "/final/Figure7")
