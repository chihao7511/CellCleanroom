"""Figure 7 (pre-run): batch integration (scIB metrics, three cohorts) and perturbation prediction (two cell lines).
Every plotted number is read from the C1 / C1b / C2 result tables; nothing is typed in.
Run on the server:  python -B scripts/fig7_prerun.py   (cwd = figures_v1)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs

fs.apply()
R = "/path/to/cellcleanroom_work/work/as_revision_20261102"
FIG = os.path.dirname(HERE)
C1 = R + "/revision/C1_integration/results/tables/C1_"
C1B = R + "/revision/C1b_integration_lung/results/tables/C1b_"
C2 = R + "/revision/C2_perturbation/results/"

# ---------------------------------------------------------------- integration data
COH = {"blood": "hiha", "skin": "skin", "lung": "lung"}
PRIMARY = {"blood": ("batch_id", "AIFI_L2"), "skin": ("donor_id", "Cell_type_granular_v2"), "lung": ("donor_id", "fine_label")}
KEY_TEXT = {"batch_id": "processing batch", "donor_id": "donor", "AIFI_L2": "intermediate (AIFI_L2)",
            "Cell_type_granular_v2": "fine", "fine_label": "fine"}
BASE = ["expression_pca", "geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]
BASE_KEY = {"expression_pca": "expression", "geneformer_v1": "geneformer", "scgpt_cp": "scgpt", "uce_4l": "uce4", "uce_33l": "uce33"}
BASE_LABEL = {"expression_pca": "Expression PCA", "geneformer_v1": "Geneformer", "scgpt_cp": "scGPT", "uce_4l": "UCE 4-layer", "uce_33l": "UCE 33-layer"}
SCVI_COLOR = "#2E8B57"


def load(name):
    a = pd.read_csv(C1 + name, sep="\t")
    b = pd.read_csv(C1B + name, sep="\t")
    d = pd.concat([a, b], ignore_index=True)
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
    bk = PRIMARY[c][0]
    return BASE + [f"expression_scvi__{bk}"] + [f"{b}__harmony__{bk}" for b in BASE]


def style(rep_id):
    """label, colour, marker, filled"""
    if rep_id.startswith("expression_scvi"):
        return "scVI", SCVI_COLOR, "D", True
    base = rep_id.split("__")[0]
    col = fs.REP_COLOR[BASE_KEY[base]]
    if "__harmony__" in rep_id:
        return BASE_LABEL[base] + " + Harmony", col, "o", False
    return BASE_LABEL[base], col, "o", True


def mk(ax, x, y, rep_id, size=4.0, zorder=5, **kw):
    _, col, marker, filled = style(rep_id)
    ax.plot(x, y, linestyle="none", marker=marker, markersize=size * (0.9 if marker == "D" else 1.0), markerfacecolor=col if filled else "white",
            markeredgecolor=col, markeredgewidth=0.9, zorder=zorder, **kw)


def val(c, rep_id, metric, col="value_full_cells"):
    d = met[(met.cohort == c) & (met.rep_id == rep_id) & (met.metric == metric)]
    assert len(d) == 1, (c, rep_id, metric, len(d))
    return float(d[col].iloc[0])


# ---------------------------------------------------------------- perturbation data
summ = pd.read_csv(C2 + "summary_long.tsv", sep="\t")
pd_tab = pd.read_csv(C2 + "paired_differences.tsv", sep="\t")
PRIM = dict(coverage="intersection_all", readout="pca10", metric="l2_top1000")
EVALS = [("F", "replogle_k562_essential", "random", "K562"),
         ("F", "replogle_rpe1_essential", "random", "RPE1"),
         ("G", "replogle_rpe1_essential->replogle_k562_essential", "xline_unseen", "RPE1 → K562"),
         ("G", "replogle_k562_essential->replogle_rpe1_essential", "xline_unseen", "K562 → RPE1")]
ARMS = [("geneformer_v1_10m", fs.REP_LABEL["geneformer"], fs.REP_COLOR["geneformer"], "o"),
        ("scgpt_cp", fs.REP_LABEL["scgpt"], fs.REP_COLOR["scgpt"], "o"),
        ("uce4l_token_encoder", fs.REP_LABEL["uce4"] + " (token encoder)", fs.REP_COLOR["uce4"], "o"),
        ("uce33l_token_encoder", fs.REP_LABEL["uce33"] + " (token encoder)", fs.REP_COLOR["uce33"], "o"),
        ("uce_esm2_input", "UCE input (ESM2 protein embedding)", "#56708C", "^"),
        ("expr_trainPCA10", "Expression (10 PCs of training data)", fs.REP_COLOR["expression"], "o")]
RANDOM_ARMS = ["random_d10_avg", "random_d256_avg", "random_d512_avg", "random_d1280_avg", "random_d5120_avg"]
FM_ARMS = [a[0] for a in ARMS[:5]]


def pert(dataset, split, arm):
    """reduction of L2 error relative to the mean baseline [%] (positive = lower error than the mean baseline), 95% interval, n"""
    q = (summ.dataset == dataset) & (summ.split == split)
    for k, v in PRIM.items():
        q &= summ[k] == v
    base = summ[q & (summ.arm == "mean_baseline") & (summ.score_type == "raw")]
    d = summ[q & (summ.arm == arm) & (summ.score_type == "delta_vs_mean")]
    assert len(base) == 1 and len(d) == 1, (dataset, split, arm, len(base), len(d))
    b = float(base.estimate.iloc[0])
    r = d.iloc[0]
    p = pd_tab[(pd_tab.dataset == dataset) & (pd_tab.split == split) & (pd_tab.arm == arm) & (pd_tab.score_type == "delta_vs_mean") &
               (pd_tab.coverage == PRIM["coverage"]) & (pd_tab.readout == PRIM["readout"]) & (pd_tab.metric == PRIM["metric"])]
    assert len(p) == 1 and abs(float(p.estimate.iloc[0]) - float(r.estimate)) < 1e-9
    return (-100 * float(r.estimate) / b, -100 * float(r.ci95_hi) / b, -100 * float(r.ci95_lo) / b, int(r.n_test_perturbations), r.label_vs_reference, b)


# ---------------------------------------------------------------- checks against the overview (printed, not plotted)
log = []


def chk(name, got, want, tol):
    log.append(f"{'OK      ' if abs(got - want) <= tol else 'MISMATCH'} {name}: file {got:.4f} overview {want}")


OV_TOTAL = {"expression_pca": (0.657, 0.549, 0.605), "geneformer_v1": (0.582, 0.484, 0.544), "scgpt_cp": (0.567, 0.515, 0.602),
            "uce_4l": (0.671, 0.548, 0.630), "uce_33l": (0.661, 0.542, 0.621), "scvi": (0.666, 0.586, 0.664), "pca_harmony": (0.701, 0.641, 0.629)}
for i, c in enumerate(fs.COHORTS):
    bk = PRIMARY[c][0]
    for k, want in OV_TOTAL.items():
        rid = {"scvi": f"expression_scvi__{bk}", "pca_harmony": f"expression_pca__harmony__{bk}"}.get(k, k)
        chk(f"{c} Total {rid}", val(c, rid, "agg_total_primary"), want[i], 0.00051)
        t = 0.4 * val(c, rid, "agg_batch_primary") + 0.6 * val(c, rid, "agg_bio_primary")
        chk(f"{c} 0.4 Batch + 0.6 Bio vs stored Total {rid}", t, round(val(c, rid, "agg_total_primary"), 6), 2e-6)
    r = rnk[(rnk.cohort == c) & (rnk.metric == "agg_total_primary")]
    same = bool((r.rank_integration_metric == r.rank_annotation).all())
    log.append(f"INFO     {c} integration rank equals annotation rank for all five: {same}; Spearman rho {r.spearman_rho_vs_annotation_n5.iloc[0]}")
    for b in ["geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]:
        d = dif[(dif.cohort == c) & (dif.rep_id == b) & (dif.metric == "agg_total_primary")].iloc[0]
        log.append(f"INFO     {c} {b} minus PCA: {d.diff_vs_pca_full_cells:+.3f}, positive in {int(d.resample_n_diff_positive)}/20, negative in {int(d.resample_n_diff_negative)}/20")
fm = []
for _, ds, sp, name in EVALS:
    for a in FM_ARMS:
        e, lo, hi, n, lab, b = pert(ds, sp, a)
        fm.append((name, sp, a, e, lab))
        log.append(f"INFO     {name} (n = {n}) {a}: reduction {e:+.2f}% [{lo:+.2f}, {hi:+.2f}] label {lab}; mean baseline L2 {b:.3f}")
within = [x[3] for x in fm if x[1] == "random"]
chk("within cell line, smallest improvement of the five model embeddings [%]", min(within), 2.5, 0.051)
chk("within cell line, largest improvement of the five model embeddings [%]", max(within), 6.1, 0.051)
nbetter = sum(x[4] == "better" for x in fm if x[1] == "xline_unseen")
log.append(f"{'OK      ' if nbetter == 0 else 'MISMATCH'} cross cell line: model embeddings labelled better than the mean baseline: file {nbetter} overview 0")
cov = pd.read_csv(C2 + "coverage.tsv", sep="\t")
for ds, want in [("replogle_k562_essential", 1092), ("replogle_rpe1_essential", 1543)]:
    chk(f"{ds} perturbations in the data set", float(cov[(cov.dataset == ds)].n_total.iloc[0]), want, 0)

# ---------------------------------------------------------------- layout helpers (mm from the top-left corner)
W, H = 180.0, 205.0
KX = 0.948  # horizontal scale so that the saved file (tight crop + 0.1 in padding in figstyle.save) is 180 mm wide
fig = plt.figure(figsize=(W * fs.MM, H * fs.MM))


def ax_mm(x, y, w, h, **kw):
    return fig.add_axes([x * KX / W, 1 - (y + h) / H, w * KX / W, h / H], **kw)


def plabel(ax, letter, left_mm, up_mm=3.0):
    bb = ax.get_position()
    fs.panel_label(ax, letter, dx=-left_mm * KX / (bb.width * W), dy=1 + up_mm / (bb.height * H))


# ================================================================ A  batch score against bio-conservation score
yA, sA = 6.0, 37.0
xs_all = [val(c, r, "agg_batch_primary") for c in fs.COHORTS for r in rep_ids(c)]
ys_all = [val(c, r, "agg_bio_primary") for c in fs.COHORTS for r in rep_ids(c)]
xl = (np.floor(min(xs_all) * 20) / 20 - 0.01, np.ceil(max(xs_all) * 20) / 20 + 0.07)
yl = (np.floor(min(ys_all) * 20) / 20 - 0.01, np.ceil(max(ys_all) * 20) / 20 + 0.045)
axA = []
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(13.0 + i * (sA + 11.5), yA, sA, sA)
    axA.append(ax)
    for t in np.arange(0.40, 0.86, 0.05):
        xx = np.array(xl)
        ax.plot(xx, (t - 0.4 * xx) / 0.6, color="#C8C8C8", linewidth=0.5, linestyle=(0, (3, 2)), zorder=0)
        yr = (t - 0.4 * xl[1]) / 0.6
        if yl[0] + 0.012 < yr < yl[1] - 0.05:
            ax.text(xl[1] - 0.004, yr + 0.004, f"{t:.2f}", fontsize=6, color="#8A8A8A", ha="right", va="bottom")
    bk = PRIMARY[c][0]
    for b in BASE:
        h = f"{b}__harmony__{bk}"
        ax.plot([val(c, b, "agg_batch_primary"), val(c, h, "agg_batch_primary")], [val(c, b, "agg_bio_primary"), val(c, h, "agg_bio_primary")],
                color=style(b)[1], linewidth=0.6, alpha=0.7, zorder=2)
    for r in rep_ids(c):
        mk(ax, val(c, r, "agg_batch_primary"), val(c, r, "agg_bio_primary"), r, size=4.4)
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.set_title(fs.COHORT_LABEL[c])
    ax.text(0.03, 0.975, f"Batch: {KEY_TEXT[PRIMARY[c][0]]}\nLabels: {KEY_TEXT[PRIMARY[c][1]]}", transform=ax.transAxes, fontsize=6, ha="left", va="top", linespacing=1.2)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7])
    ax.set_xlabel("Batch-correction score [0–1]")
axA[0].set_ylabel("Bio-conservation score [0–1]")
leg = [Line2D([], [], linestyle="none", marker="o", markersize=4.2, markerfacecolor=style(b)[1], markeredgecolor=style(b)[1], label=BASE_LABEL[b]) for b in BASE]
leg += [Line2D([], [], linestyle="none", marker="D", markersize=3.8, markerfacecolor=SCVI_COLOR, markeredgecolor=SCVI_COLOR, label="scVI on counts"),
        Line2D([], [], linestyle="none", marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor="#444444", markeredgewidth=0.9,
               label="+ Harmony (hollow,\nsame colour)"),
        Line2D([], [], color="#444444", linewidth=0.6, label="same input, before\nand after Harmony"),
        Line2D([], [], color="#B0B0B0", linewidth=0.6, linestyle=(0, (3, 2)), label="equal Total\n(0.4 × batch + 0.6 × bio)")]
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=((13.0 + 3 * sA + 2 * 11.5 + 3.0) * KX / W, 1 - (yA - 1.0) / H), ncol=1,
           labelspacing=0.55, handletextpad=0.5, borderaxespad=0, title="Representation (A–E)", title_fontsize=7, alignment="left")
plabel(axA[0], "A", 10.5, 2.5)

# ================================================================ B  Total with the 20 donor subsets;  C  difference from expression PCA
yB, rowh = 62.0, 3.1
hB = 11 * rowh
xB0, wB, xC0, wC, gap = 33.0, 19.0, 103.0, 22.5, 2.5
axB, axC = [], []
for i, c in enumerate(fs.COHORTS):
    ids = rep_ids(c)
    ypos = {r: 10 - k for k, r in enumerate(ids)}
    # ---- B
    ax = ax_mm(xB0 + i * (wB + gap), yB, wB, hB)
    axB.append(ax)
    for r in ids:
        v = res[(res.cohort == c) & (res.rep_id == r) & (res.metric == "agg_total_primary")].sort_values("resample")
        assert len(v) == 20
        _, col, _, _ = style(r)
        jit = (np.arange(20) / 19 - 0.5) * 0.56
        ax.plot(v.value, ypos[r] + jit, linestyle="none", marker="o", markersize=1.5, markerfacecolor=col, markeredgecolor="none", alpha=0.55, zorder=2)
        lo, hi = val(c, r, "agg_total_primary", "resample_min"), val(c, r, "agg_total_primary", "resample_max")
        assert abs(lo - v.value.min()) < 2e-6 and abs(hi - v.value.max()) < 2e-6
        ax.plot([lo, hi], [ypos[r] - 0.38] * 2, color=col, linewidth=1.0, zorder=3, solid_capstyle="butt")
        mk(ax, val(c, r, "agg_total_primary"), ypos[r], r, size=3.6, zorder=6)
    ax.axhline(4.5, color="#BBBBBB", linewidth=0.4)
    ax.set_ylim(-0.7, 10.7)
    ax.set_yticks([ypos[r] for r in ids])
    ax.set_yticklabels([style(r)[0] for r in ids] if i == 0 else [], fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{fs.COHORT_LABEL[c]} (n = 20)")
    ax.locator_params(axis="x", nbins=3)
    # ---- C
    ax = ax_mm(xC0 + i * (wC + gap), yB, wC, hB)
    axC.append(ax)
    ax.axvline(0, color="#888888", linewidth=0.5, zorder=0)
    pca = res[(res.cohort == c) & (res.rep_id == "expression_pca") & (res.metric == "agg_total_primary")].set_index("resample").value
    for r in ids[1:]:
        v = res[(res.cohort == c) & (res.rep_id == r) & (res.metric == "agg_total_primary")].set_index("resample").value
        dd = (v - pca).sort_index()
        row = dif[(dif.cohort == c) & (dif.rep_id == r) & (dif.metric == "agg_total_primary")]
        assert len(row) == 1
        row = row.iloc[0]
        assert abs(dd.median() - row.diff_resample_median) < 2e-6 and int((dd > 0).sum()) == int(row.resample_n_diff_positive)
        _, col, _, _ = style(r)
        jit = (np.arange(20) / 19 - 0.5) * 0.56
        ax.plot(dd.to_numpy(), ypos[r] + jit, linestyle="none", marker="o", markersize=1.5, markerfacecolor=col, markeredgecolor="none", alpha=0.55, zorder=2)
        ax.plot([row.diff_resample_min, row.diff_resample_max], [ypos[r] - 0.38] * 2, color=col, linewidth=1.0, zorder=3, solid_capstyle="butt")
        mk(ax, row.diff_vs_pca_full_cells, ypos[r], r, size=3.6, zorder=6)
        ax.text(1.0, ypos[r], f"{int(row.resample_n_diff_positive)}/20", transform=ax.get_yaxis_transform(), fontsize=6, ha="right", va="center")
    ax.text(0.006, 10, "reference", fontsize=6, ha="left", va="center", color="#666666", style="italic")
    ax.axhline(4.5, color="#BBBBBB", linewidth=0.4)
    ax.set_ylim(-0.7, 10.7)
    ax.set_yticks([])
    ax.set_title(f"{fs.COHORT_LABEL[c]} (n = 20)")
dmin = dif[dif.metric == "agg_total_primary"].diff_resample_min.min()
dmax = dif[dif.metric == "agg_total_primary"].diff_resample_max.max()
for ax in axC:
    ax.set_xlim(dmin - 0.012, dmax + 0.095)
    ax.set_xticks([-0.1, 0, 0.1])
    ax.set_xticklabels(["−0.1", "0", "0.1"])
tmin = min(val(c, r, "agg_total_primary", "resample_min") for c in fs.COHORTS for r in rep_ids(c))
tmax = max(val(c, r, "agg_total_primary", "resample_max") for c in fs.COHORTS for r in rep_ids(c))
for ax in axB:
    ax.set_xlim(tmin - 0.015, tmax + 0.015)
    ax.set_xticks([0.5, 0.6, 0.7])
axB[1].set_xlabel("Total score [0–1]; large marker: all cells;\nsmall points and bar: 20 donor subsets and their range")
axC[1].set_xlabel("Total minus Total of expression PCA [score units];\nright: donor subsets with a positive difference")
plabel(axB[0], "B", 30.5, 2.5)
plabel(axC[0], "C", 3.0, 2.5)

# ================================================================ D  rank by integration Total against rank by annotation
yD = 114.5
hD = 11 * rowh
axD = []
for i, c in enumerate(fs.COHORTS):
    ax = ax_mm(10.0 + i * 17.5, yD, 13.5, hD)
    axD.append(ax)
    r = rnk[(rnk.cohort == c) & (rnk.metric == "agg_total_primary")].set_index("representation")
    assert len(r) == 5
    for b in BASE:
        col = style(b)[1]
        ax.plot([0, 1], [r.loc[b, "rank_annotation"], r.loc[b, "rank_integration_metric"]], color=col, linewidth=1.1, zorder=2)
        mk(ax, 0, r.loc[b, "rank_annotation"], b, size=4.0)
        mk(ax, 1, r.loc[b, "rank_integration_metric"], b, size=4.0)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(6.3, 0.4)
    ax.set_yticks([1, 2, 3, 4, 5])
    if i:
        ax.set_yticklabels([])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Annot.", "Integr."], fontsize=6)
    ax.set_title(f"{fs.COHORT_LABEL[c]} (n = 5)")
    ax.text(0.5, 0.02, f"ρ = {float(r.spearman_rho_vs_annotation_n5.iloc[0]):.2f}", transform=ax.transAxes, fontsize=6, ha="center", va="bottom")
axD[0].set_ylabel("Rank among the five uncorrected\nrepresentations (1 = highest)")
axD[1].set_xlabel("Annot.: fine-label macro recall (annotation);\nIntegr.: Total score; ρ: Spearman correlation", fontsize=6)
plabel(axD[0], "D", 7.0, 2.5)

# ================================================================ E  Total under the alternative aggregates
AGG = [("agg_total_primary", "Pri."), ("agg_total_S1_bras", "S1"), ("agg_total_S2_kmeans", "S2"), ("agg_total_S3_no_pcr", "S3"), ("agg_total_S4_minmax", "S4")]
cwE = 5.35
xE0 = 92.0
cmapE = plt.get_cmap(fs.SEQ_CMAP + "_r")
axE = []
for i, c in enumerate(fs.COHORTS):
    ids = rep_ids(c)
    ax = ax_mm(xE0 + i * (5 * cwE + 1.5), yD, 5 * cwE, hD)
    axE.append(ax)
    M = np.array([[val(c, r, m) for m, _ in AGG] for r in ids])
    RK = (-M).argsort(axis=0).argsort(axis=0) + 1
    im = ax.imshow(RK, cmap=cmapE, vmin=1, vmax=11, aspect="auto")
    for a in range(11):
        for b in range(5):
            ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=6, color="black" if RK[a, b] <= 6 else "white")
    ax.axhline(4.5, color="white", linewidth=1.2)
    ax.set_xticks(range(5))
    ax.set_xticklabels([l for _, l in AGG], fontsize=6)
    ax.set_yticks(range(11))
    ax.set_yticklabels([style(r)[0] for r in ids] if i == 0 else [], fontsize=6)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(fs.COHORT_LABEL[c])
cax = ax_mm(xE0 + 3 * (5 * cwE + 1.5), yD, 1.4, hD)
cb = fig.colorbar(im, cax=cax)
cb.set_ticks([1, 6, 11])
cb.ax.invert_yaxis()
cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
cb.outline.set_linewidth(0.4)
cb.set_label("Rank within column (1 = highest Total)", fontsize=6, labelpad=2)
axE[0].text(-5.3, 11.6, "Cell text: Total score [0–1]. Pri.: primary aggregate (scib-metrics default). S1: BRAS replaces batch ASW.\n"
            "S2: k-means replaces Leiden clustering. S3: without PCR comparison. S4: metrics min–max scaled across\n"
            "the 11 representations before averaging.",
            fontsize=6, ha="left", va="top", linespacing=1.2)
plabel(axE[0], "E", 27.0, 2.5)

# ================================================================ F, G  perturbation prediction
yF = 171.0
rows = [a[0] for a in ARMS] + ["random", "no_change"]
row_label = [a[1] for a in ARMS] + ["Random embeddings (5 sizes)", "No change"]
hF = len(rows) * rowh
XL = {"F": (-1.6, 7.6), "G": (-9.6, 1.6)}
xF = [41.0, 74.5, 111.0, 144.5]
axF = []
for i, (panel, ds, sp, name) in enumerate(EVALS):
    ax = ax_mm(xF[i], yF, 30.0, hF)
    axF.append(ax)
    ax.axvline(0, color="#888888", linewidth=0.5, zorder=0)
    n = None
    for k, (arm, lab, col, marker) in enumerate(ARMS):
        y = len(rows) - 1 - k
        e, lo, hi, n, label, _ = pert(ds, sp, arm)
        ax.plot([lo, hi], [y, y], color=col, linewidth=1.1, zorder=2, solid_capstyle="butt")
        ax.plot(e, y, linestyle="none", marker=marker, markersize=4.0, markerfacecolor=col, markeredgecolor=col, zorder=3)
    y = len(rows) - 1 - len(ARMS)
    for j, arm in enumerate(RANDOM_ARMS):
        e, lo, hi, _, _, _ = pert(ds, sp, arm)
        yy = y + (j - 2) * 0.13
        ax.plot([lo, hi], [yy, yy], color="#9A9A9A", linewidth=0.6, zorder=2)
        ax.plot(e, yy, linestyle="none", marker="o", markersize=2.2, markerfacecolor="white", markeredgecolor="#7A7A7A", markeredgewidth=0.6, zorder=3)
    e, lo, hi, _, _, _ = pert(ds, sp, "no_change")
    x0, x1 = XL[panel]
    if e < x0:
        ax.plot(x0 + 0.03 * (x1 - x0), 0, linestyle="none", marker="<", markersize=4, color="black")
        ax.text(x0 + 0.08 * (x1 - x0), 0, f"{e:+.1f}% (off scale)".replace("-", "−"), fontsize=6, ha="left", va="center")
    elif e > x1:
        ax.plot(x1 - 0.03 * (x1 - x0), 0, linestyle="none", marker=">", markersize=4, color="black")
        ax.text(x1 - 0.08 * (x1 - x0), 0, f"{e:+.1f}% (off scale)".replace("-", "−"), fontsize=6, ha="right", va="center")
    else:
        ax.plot([lo, hi], [0, 0], color="black", linewidth=1.1)
        ax.plot(e, 0, linestyle="none", marker="x", markersize=4, color="black")
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks(range(len(rows) - 1, -1, -1))
    ax.set_yticklabels(row_label if i == 0 else [], fontsize=6)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"{name} (n = {n})")
    ax.set_xticks([0, 2, 4, 6] if panel == "F" else [-8, -4, 0])
    ax.set_xticklabels([str(t).replace("-", "−") for t in ax.get_xticks()])
axF[1].set_xlabel("Reduction of L2 error relative to the mean baseline [%], 95% interval\n(positive = lower error than the mean baseline; n = test perturbations)")
axF[1].xaxis.set_label_coords(1.17, -0.2)
axF[0].text(-0.02, 1.26, "Random split within a cell line", transform=axF[0].transAxes, fontsize=7, ha="left", va="bottom")
axF[2].text(0.08, 1.26, "Train in one cell line, test in the other (train → test)", transform=axF[2].transAxes, fontsize=7, ha="left", va="bottom")
plabel(axF[0], "F", 2.0, 5.6)
plabel(axF[2], "G", -1.0, 5.6)

tb = fig.get_tightbbox(fig.canvas.get_renderer())
print("content extent [mm]: x %.1f to %.1f, y %.1f to %.1f (canvas %g x %g)" % (tb.x0 * 25.4, tb.x1 * 25.4, tb.y0 * 25.4, tb.y1 * 25.4, W, H))
os.makedirs(FIG + "/prerun", exist_ok=True)
fs.save(fig, FIG + "/prerun/Figure7_prerun")
with open(FIG + "/logs/fig7_prerun_checks.txt", "w") as fh:
    fh.write("\n".join(log) + "\n")
print("\n".join(log))
print("n MISMATCH:", sum(l.startswith("MISMATCH") for l in log))
from PIL import Image
im = Image.open(FIG + "/prerun/Figure7_prerun.png")
print("PNG pixels", im.size, "-> mm at 200 dpi", round(im.size[0] / 200 * 25.4, 1), round(im.size[1] / 200 * 25.4, 1))
