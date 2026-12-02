"""Figure 6 (final, figstyle3): gene coverage, input truncation, representation and classifier.

Panels
  A  share of each cell's counts in the model vocabulary and in the model input (half violins, median and quartiles)
  B  encoder minus the 5,000-gene expression baseline, unmasked and masked cell by cell to the genes that reached the
     model's input (E3, post hoc; configuration S drawn; configuration P written to the source data only)
  C  published expression baseline restricted to model vocabularies: difference from the baseline on all genes
  D  Geneformer final and penultimate layer, per donor
  E  all features and their first 50 principal components, per donor (encoders and the two expression baselines)
  F  encoder minus expression by classifier (logistic regression, MLP) against both baselines
  G  nearest-neighbor voting: encoder minus expression by input of the expression baseline, k and vote

Every plotted number is read from a result table (fractions are converted to percent); nothing is typed in except the
expected values of the number checks. The figstyle2 version of this script is kept as fig6_final_fs2.py.
Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key block at the top and no explanatory text on the figure. B, E and F
carry one key line beside their title (B: unmasked / masked baseline; E: all features / first 50 PCs; F: circle / square);
F is drawn as a forest with the encoders as row labels; the n of the strips, the differences printed above the pairs of E,
the encoder-input notes of the G rows and the white-cell key of G moved to final/caption_notes/Figure6.md.
Needs: scripts/derive_skin_layer_per_donor.py and scripts/derive_fig46_final_inputs.py (tables in derived/).
Run on the server:  python -B scripts/fig6_final.py
Output: final/Figure6.{pdf,png}, final/source_data/Figure6<A-G>*.tsv, logs/fig6_final_checks.txt
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.mlab import GaussianKDE
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle3 as fs
fs.apply()
import fig46_helpers as U
from fig46_helpers import rd, R, R0, E1, E1B, E2, E2B, DL, DER, ENC, MR, ML, X_LEFT, X_RIGHT, HALF_W, FULL_W, HEAD

E3 = R + "/E3_input_truncation/results/tables/"
COH = fs.COHORTS
INK, AXIS = fs.NEUTRAL["ink"], fs.NEUTRAL["axis"]
BASES = ["expression", "expression_r5000ps"]
ck = U.Checks()
src = U.Source("Figure6")
LC = 13.5          # row-label column of the forests A, B, C (and the same left room in D, so that B and D align) [mm]
GAP = 3.0          # gutter between cohort facets of a half-page block: room for the end tick labels of both neighbours [mm]
W_RIGHT = HALF_W - 1.5   # right-hand blocks end 1.5 mm inside the margin, so that their last tick label stays clear of the page edge
LC_FULL = 10.8     # left room of the full-width blocks E and F (two-line y label) [mm]
NO_N = {c: "" for c in fs.COHORTS}   # facets narrower than the strip text: n is given in the strips of E, F and G
MS_DIFF = 3.0      # interval markers
SMALL = MS_DIFF * fs.PAIR_SCALE


def facets(page, x0, y, h, width=HALF_W, lc=ML, gap=GAP, sharex=True, sharey=True):
    """Three cohort facets (blood, skin, lung) after a left column of `lc` mm."""
    w = (width - lc - 2 * gap) / 3
    axs = []
    for i in range(3):
        kw = {}
        if axs and sharex:
            kw["sharex"] = axs[0]
        if axs and sharey:
            kw["sharey"] = axs[0]
        ax = page.ax(x0 + lc + i * (w + gap), y, w, h, **kw)
        if i and sharey:
            ax.tick_params(labelleft=False)
        axs.append(ax)
    return axs


def arrow(ax, x0, y0, x1, y1, s0, s1):
    """Thin grey arrow from the reference estimate to the alternative (the connector of fs.paired)."""
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2.4,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=fs.NEUTRAL["connector"],
                                lw=fs.LW["connector"], shrinkA=s0 / 2 + 0.4, shrinkB=s1 / 2 + 0.7))


def lower_first(key):
    t = fs.name(key)
    return t[0].lower() + t[1:]


def forest_rows(ax, labels):
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)


# ================================================================ page geometry [mm] (no figure key: amendment 2026-11-30)
H1, H2, H3 = 20.0, 17.0, 22.0
F_ROW, F_HEAD_ROW = 3.7, 1.0                   # F: one encoder (two sub-rows) per F_ROW; a header row (classifier names) of 1.0 row
H4 = (4 + F_HEAD_ROW) * F_ROW
CELL_H, MAP_ROWS, ROW_GAP = 2.85, 5.25, 2.2     # G: one row for the expression baseline alone, a quarter-row gap, four encoders
G_HEAD = HEAD + 1.6
Y1 = fs.MARGIN_MM
Y2 = Y1 + HEAD + H1 + 9.2
Y3 = Y2 + HEAD + H2 + 9.2
Y4 = Y3 + HEAD + H3 + 10.4
Y5 = Y4 + HEAD + H4 + 10.8
HEIGHT = Y5 + G_HEAD + 3 * MAP_ROWS * CELL_H + 2 * ROW_GAP + 9.6
page = U.Page(HEIGHT)
KEY_Y = 1.7                                     # key lines beside a title: centre 1.7 mm below the panel-head line

# rows shared by A and C: the three model families (UCE: one vocabulary and one input mask for both depths)
FAMILY = [("geneformer_v1", ["geneformer"]), ("scgpt_cp", ["scgpt"]), ("uce", ["uce4", "uce33"])]
FAM_LABEL = {"geneformer_v1": fs.name("geneformer"), "scgpt_cp": fs.name("scgpt"), "uce": "UCE 4- and 33-layer"}   # long names as in B, F, G
FAM_ROW = {**FAM_LABEL, "uce": "UCE 4- and\n33-layer"}       # row label of A: two lines (left column 13.5 mm)
FAM_COLOR = {m: fs.REP_COLOR[r[-1]] for m, r in FAMILY}

# ================================================================ A  share of counts in vocabulary and input
cov = rd(E2 + "tables/coverage_long.tsv")
cov = cov[cov.stratum == "all cells"]
page.head("A", X_LEFT, Y1, "Counts in the model vocabulary and input")
axA = facets(page, X_LEFT, Y1 + HEAD, H1, lc=LC)
U.strips(axA, right=NO_N)
QUANT = [(-1, "vocab_count_share", "vocabulary"), (1, "input_count_share", "input")]     # -1: upper half of the row
WANT_IN = {"geneformer_v1": (92, 97), "scgpt_cp": (33.5, 41), "uce": (66, 70)}
med_input = {}
lab_x = None
for ax, c in zip(axA, COH):
    for j, (mod, reps) in enumerate(FAMILY):
        d = rd(E2 + "coverage/retention_%s_%s.tsv.gz" % (mod, c), usecols=["vocab_count_share", "input_count_share"])
        col = FAM_COLOR[mod]
        for side, q, qlab in QUANT:
            v = 100 * d[q].values
            lo_c, hi_c = float(np.percentile(v, 0.5)), float(v.max())
            grid = np.linspace(lo_c, hi_c, 240)
            dens = GaussianKDE(v).evaluate(grid)
            dens = 0.42 * dens / dens.max()
            ax.fill_between(grid, j, j + side * dens, facecolor=col, edgecolor=col, lw=0.4, alpha=0.8, zorder=2)
            s = cov[(cov.cohort == c) & (cov.model == mod) & (cov.metric == q)].iloc[0]
            ck.num("A: %s %s %s median equals median of per-cell file" % (c, mod, q), abs(100 * s["median"] - np.median(v)), 0, 1e-6)
            ck.same("A: %s %s cells in coverage_long and per-cell file" % (c, mod), int(s.cells), len(d))
            fs.mean_marker(ax, 100 * s["median"], j + side * 0.17, AXIS, lo=100 * s.q25, hi=100 * s.q75, orient="h", size=3.2, halo=0.55, lw=0.9)
            src.add("A", cohort=c, model=FAM_LABEL[mod], quantity="share of counts in the model " + qlab, cells=len(d), median_pct=100 * s["median"],
                    q25_pct=100 * s.q25, q75_pct=100 * s.q75, density_drawn_from_pct=lo_c, density_drawn_to_pct=hi_c, p2_5_pct=100 * s.p2_5,
                    p97_5_pct=100 * s.p97_5, min_pct=100 * s.minimum, max_pct=100 * s.maximum,
                    per_cell_file="E2_expression_factorial/results/coverage/retention_%s_%s.tsv.gz" % (mod, c))
            if q == "input_count_share":
                med_input[(c, mod)] = 100 * s["median"]
                ck.same("A: %s %s median input share within the range of the overview %s" % (c, mod, WANT_IN[mod]),
                        bool(WANT_IN[mod][0] <= 100 * s["median"] <= WANT_IN[mod][1]), True)
            if c == "blood" and j == 0:
                lab_x = lo_c if lab_x is None else min(lab_x, lo_c)
    ax.set_xlim(-1.5, 103); U.ticks(ax, "x", 25); fs.light_grid(ax, "x")
    forest_rows(ax, [FAM_ROW[m] for m, _ in FAMILY])
    ax.tick_params(axis="y", labelsize=fs.FS["tick"])
    for t in ax.get_yticklabels():
        t.set_linespacing(1.1)
for side, _, qlab in QUANT:       # direct labels of the two halves, once, left of the Geneformer row in blood
    axA[0].annotate(qlab, xy=(lab_x, 0 + side * 0.2), xytext=(-3, 0), textcoords="offset points", ha="right", va="center", fontsize=fs.FS["annot"], color=AXIS)
axA[1].set_xlabel(fs.LABEL["share_counts"])

# ================================================================ B  encoder minus expression masked to the model input (E3)
c3 = rd(E3 + "contrasts_long.tsv")
c3 = c3[(c3.level_role == "fine (primary)") & (c3.endpoint == "macro_recall")]
mn = rd(E3 + "MAIN_NUMBERS.tsv")
mn = mn[(mn.level_role == "fine (primary)") & (mn.endpoint == "macro_recall")].set_index(["cohort", "encoder", "configuration"])
msum = rd(E3 + "mask_summary.tsv").set_index(["cohort", "model"])
MASK_OF = {"geneformer": "geneformer_v1", "scgpt": "scgpt_cp", "uce4": "uce", "uce33": "uce"}
ck.same("B: status column agrees with interval excluding 0 (E3 contrasts drawn)", bool((
    (c3[c3.family.isin(["encoder_minus_unmasked", "encoder_minus_masked_to_own_input"])].status != "not_distinguishable")
    == ((c3[c3.family.isin(["encoder_minus_unmasked", "encoder_minus_masked_to_own_input"])].ci_low > 0)
        | (c3[c3.family.isin(["encoder_minus_unmasked", "encoder_minus_masked_to_own_input"])].ci_high < 0))).all()), True)
WANT_B = {("blood", "geneformer"): (-20.3, -18.2), ("blood", "scgpt"): (-26.6, -2.2), ("blood", "uce4"): (-10.9, 0.5), ("blood", "uce33"): (-8.9, 2.4),
          ("skin", "geneformer"): (-12.0, -11.6), ("skin", "scgpt"): (-11.6, -1.6), ("skin", "uce4"): (-4.3, -1.4), ("skin", "uce33"): (-6.1, -3.2),
          ("lung", "geneformer"): (-8.7, -8.2), ("lung", "scgpt"): (-6.4, 3.5), ("lung", "uce4"): (0.4, 2.2), ("lung", "uce33"): (-0.5, 1.3)}
B = []
for c in COH:
    for e in ENC:
        for cfg in ("S", "P"):
            sel = (c3.cohort == c) & (c3.encoder == e) & (c3.configuration == cfg)
            ru = c3[sel & (c3.family == "encoder_minus_unmasked")]
            rm = c3[sel & (c3.family == "encoder_minus_masked_to_own_input") & (c3.library_size == "masked_totals")]
            assert len(ru) == 1 and len(rm) == 1, (c, e, cfg, len(ru), len(rm))
            ru, rm = ru.iloc[0], rm.iloc[0]
            m = mn.loc[(c, e, cfg)]
            ck.num("B: %s %s (%s) contrasts_long equals MAIN_NUMBERS, minus unmasked and minus masked (max abs)" % (c, e, cfg), max(
                abs(ru.estimate - m.encoder_minus_unmasked), abs(ru.ci_low - m.encoder_minus_unmasked_low), abs(ru.ci_high - m.encoder_minus_unmasked_high),
                abs(rm.estimate - m.encoder_minus_masked), abs(rm.ci_low - m.encoder_minus_masked_low), abs(rm.ci_high - m.encoder_minus_masked_high)), 0, 1e-9)
            if cfg == "S":
                ck.num("B: %s %s minus unmasked baseline (S) [pp]" % (c, e), 100 * ru.estimate, WANT_B[(c, e)][0], 0.051)
                ck.num("B: %s %s minus baseline masked to its input (S) [pp]" % (c, e), 100 * rm.estimate, WANT_B[(c, e)][1], 0.051)
            B.append(dict(cohort=c, encoder=e, configuration=cfg, drawn=(cfg == "S"), mask=MASK_OF[e], test_donors=int(ru.test_donors),
                          minus_unmasked_pp=100 * ru.estimate, minus_unmasked_ci_low_pp=100 * ru.ci_low, minus_unmasked_ci_high_pp=100 * ru.ci_high,
                          minus_unmasked_interval_excludes_0=U.excl0(ru.ci_low, ru.ci_high),
                          minus_masked_pp=100 * rm.estimate, minus_masked_ci_low_pp=100 * rm.ci_low, minus_masked_ci_high_pp=100 * rm.ci_high,
                          minus_masked_interval_excludes_0=U.excl0(rm.ci_low, rm.ci_high),
                          unmasked_baseline_pct=100 * m.unmasked, masked_baseline_pct=100 * m.masked, encoder_pct=100 * m.encoder_estimate,
                          library_size="masked counts", reading=m.reading))
B = pd.DataFrame(B)
for c in COH:
    for mod in ("geneformer_v1", "scgpt_cp", "uce"):
        ck.num("B: %s %s median count share of the E3 mask equals the input median of panel A [pp]" % (c, mod), 100 * msum.loc[(c, mod), "median_count_share"], med_input[(c, mod)], 0.1)
page.head("B", X_RIGHT, Y1, "Baseline masked to the model input")
U.key_line(page, X_RIGHT + W_RIGHT, Y1 + KEY_Y, [fs.h_marker(AXIS, "unmasked", "s", size=MS_DIFF + 0.4), fs.h_marker(AXIS, "masked", "s", size=(MS_DIFF + 0.4) * fs.PAIR_SCALE)],
           ha="right")
axB = facets(page, X_RIGHT, Y1 + HEAD, H1, width=W_RIGHT, lc=LC)
U.strips(axB, right=NO_N)
BS = B[B.drawn]
xlB = (10 * np.floor((BS[["minus_unmasked_ci_low_pp", "minus_masked_ci_low_pp"]].values.min() - 1) / 10),
       float(BS[["minus_unmasked_ci_high_pp", "minus_masked_ci_high_pp"]].values.max()) + 1.5)   # no tick at the right end: the next facet starts with one
for ax, c in zip(axB, COH):
    for j, e in enumerate(ENC):
        r = BS[(BS.cohort == c) & (BS.encoder == e)].iloc[0]
        col = fs.REP_COLOR[e]
        yu, ym = j - 0.21, j + 0.21
        arrow(ax, r.minus_unmasked_pp, yu, r.minus_masked_pp, ym, MS_DIFF, SMALL)
        fs.interval_marker(ax, r.minus_unmasked_pp, yu, r.minus_unmasked_ci_low_pp, r.minus_unmasked_ci_high_pp, col, orient="h", size=MS_DIFF,
                           marker=fs.BASELINE_MARKER["expression_r5000ps"], excludes_zero=bool(r.minus_unmasked_interval_excludes_0))
        fs.interval_marker(ax, r.minus_masked_pp, ym, r.minus_masked_ci_low_pp, r.minus_masked_ci_high_pp, col, orient="h", size=SMALL,
                           marker=fs.BASELINE_MARKER["expression_r5000ps"], excludes_zero=bool(r.minus_masked_interval_excludes_0))
    fs.zero_line(ax, "v"); fs.light_grid(ax, "x")
    ax.set_xlim(*xlB); U.ticks(ax, "x", 10)
    forest_rows(ax, [fs.REP_LABEL[e] for e in ENC])
axB[1].set_xlabel(fs.diff_label())
for _, r in B.iterrows():
    src.add("B", **r.to_dict())
for c in COH:
    g = BS[BS.cohort == c].set_index("encoder")
    ck.info("B: %s (S) minus unmasked -> minus masked: " % c + "; ".join("%s %s -> %s" % (e, fs.fmt_signed(g.loc[e, "minus_unmasked_pp"]), fs.fmt_signed(g.loc[e, "minus_masked_pp"])) for e in ENC))
ck.info("B: x range %s; configuration P is in the source data only (drawn = False)" % (xlB,))

# ================================================================ C  published baseline restricted to model vocabularies
rs = rd(E2 + "tables/restriction_long.tsv")
rs = rs[(rs.level_role == "fine (primary)") & (rs.endpoint == "macro_recall") & (rs.denominators == "restricted")]
ro = rd(E1B + "readout_long.tsv")
ro = ro[(ro.variant == "lr__gate") & (ro.scope == "all_query") & (ro.endpoint == MR)]
rox = ro[ro.representation == "expression"].set_index("cohort")
# every row is the published expression baseline (restricted to a vocabulary), so every row is drawn in its grey;
# the row label names the gene set, not an encoder result
VOC_ROW = {"geneformer_v1": "Geneformer\ngenes", "scgpt_cp": "scGPT genes", "uce": "UCE genes", "all_four": "Shared by\nall four"}
VOC = [(m, VOC_ROW[m], fs.REP_COLOR["expression"]) for m, _ in FAMILY] + [("all_four", VOC_ROW["all_four"], fs.REP_COLOR["expression"])]
page.head("C", X_LEFT, Y2, "Expression restricted to model vocabularies")
axC = facets(page, X_LEFT, Y2 + HEAD, H2, lc=LC)
U.strips(axC, right=NO_N)
limC = np.ceil(100 * max(rs.change_ci_high.max(), -rs.change_ci_low.min()))
for ax, c in zip(axC, COH):
    u = rox.loc[c]
    ck.num("C: %s unrestricted value in restriction_long equals readout_long" % c, abs(u.estimate - rs[rs.cohort == c].unrestricted_published.iloc[0]), 0, 1e-12)
    for vi, (voc, vlab, col) in enumerate(VOC):
        r = rs[(rs.cohort == c) & (rs.vocabulary == voc)].iloc[0]
        ex = U.excl0(r.change_ci_low, r.change_ci_high)
        ck.same("C: %s %s interval_excludes_0 column agrees with interval" % (c, voc), bool(r.interval_excludes_0), ex)
        ck.num("C: %s %s change equals restricted minus unrestricted" % (c, voc), abs(r.change_from_unrestricted - (r.estimate - u.estimate)), 0, 1e-9)
        fs.interval_marker(ax, 100 * r.change_from_unrestricted, vi, 100 * r.change_ci_low, 100 * r.change_ci_high, col, orient="h", size=MS_DIFF,
                           marker=fs.BASELINE_MARKER["expression"], excludes_zero=ex)
        src.add("C", cohort=c, vocabulary=vlab.replace("\n", " "), genes=int(r.genes_in_universe), genes_all=int(r.source_genes), change_pp=100 * r.change_from_unrestricted,
                change_ci_low_pp=100 * r.change_ci_low, change_ci_high_pp=100 * r.change_ci_high, interval_excludes_0=ex,
                restricted_macro_recall_pct=100 * r.estimate, all_genes_macro_recall_pct=100 * u.estimate)
    fs.zero_line(ax, "v"); fs.light_grid(ax, "x")
    ax.set_xlim(-limC - 0.25, limC + 0.25); U.ticks(ax, "x", 1)
    forest_rows(ax, [v[1] for v in VOC])
    for t in ax.get_yticklabels():
        t.set_linespacing(1.05)
axC[1].set_xlabel(fs.diff_label())
ck.num("C: largest absolute change, primary variant [percentage points]", float((100 * rs.change_from_unrestricted).abs().max()), 1.09, 0.005)

# ================================================================ D  Geneformer final vs penultimate layer
b = pd.read_csv(R0 + "/hiha_layer_paired_contrast_v1/run01/DONOR_COMPONENTS.csv")
b = b[b.level == "AIFI_L3"][["donor_id", "final_recall", "penultimate_recall"]]
s_ = rd(DER + "skin_layer_per_donor.tsv")[["donor_id", "final_recall", "penultimate_recall"]]
l_ = rd(DL + "per_donor_scores.tsv")
l_ = l_[(l_.split == "donor") & l_.label_level.str.startswith("fine")]
l_ = l_.pivot(index="donor_id", columns="representation", values="macro_recall_all_query").reset_index().rename(
    columns={"geneformer": "final_recall", "geneformer_secondary": "penultimate_recall"})[["donor_id", "final_recall", "penultimate_recall"]]
LAY = {"blood": b, "skin": s_, "lung": l_}
lay_ci = rd(DER + "layer_level_intervals.tsv").set_index(["cohort", "layer"])
hiha = pd.read_json(R0 + "/hiha_layer_paired_contrast_v1/run01/RESULTS.json").set_index("level")
ck.num("D: blood penultimate minus final from per-donor file equals RESULTS.json [pp]", 100 * (b.penultimate_recall - b.final_recall).mean(), float(hiha.loc["AIFI_L3", "difference_pp"]), 1e-9)
page.head("D", X_RIGHT, Y2, "Geneformer final and penultimate layer")
axD = facets(page, X_RIGHT, Y2 + HEAD, H2, width=W_RIGHT, lc=LC)
U.strips(axD, right=NO_N)
colG = fs.REP_COLOR["geneformer"]
for ax, c in zip(axD, COH):
    d = LAY[c].sort_values("donor_id")
    f, p = 100 * d.final_recall.values, 100 * d.penultimate_recall.values
    ck.same("D: %s donors" % c, len(d), fs.COHORT_DONORS[c])
    jit = fs.jitter(len(d), 0.07, seed=7)
    for a_, b_, j_ in zip(f, p, jit):
        ax.plot([j_, 1 + j_], [a_, b_], color=colG, lw=0.3, alpha=0.2, zorder=1)
    ax.plot(np.r_[jit, 1 + jit], np.r_[f, p], ls="none", marker="o", ms=fs.MS["unit"], mfc=colG, mec="none", alpha=0.35, zorder=2)
    mF, mP = lay_ci.loc[(c, "final")], lay_ci.loc[(c, "penultimate")]
    ck.num("D: %s stored levels equal means of per-donor values" % c, max(abs(100 * mF.estimate - f.mean()), abs(100 * mP.estimate - p.mean())), 0, 1e-9)
    ax.plot([0, 1], [100 * mF.estimate, 100 * mP.estimate], "-", color=colG, lw=1.1, zorder=4)
    for x, m in ((0, mF), (1, mP)):
        fs.mean_marker(ax, x, 100 * m.estimate, colG, lo=100 * m.ci_low, hi=100 * m.ci_high, size=3.9)
    for did, a_, b_ in zip(d.donor_id, f, p):
        src.add("D", cohort=c, kind="test donor", donor_id=did, final_layer_pct=a_, penultimate_layer_pct=b_, final_ci_low_pct=np.nan, final_ci_high_pct=np.nan,
                penultimate_ci_low_pct=np.nan, penultimate_ci_high_pct=np.nan)
    src.add("D", cohort=c, kind="mean over donors", donor_id="", final_layer_pct=100 * mF.estimate, penultimate_layer_pct=100 * mP.estimate, final_ci_low_pct=100 * mF.ci_low,
            final_ci_high_pct=100 * mF.ci_high, penultimate_ci_low_pct=100 * mP.ci_low, penultimate_ci_high_pct=100 * mP.ci_high)
    ck.info("D: %s final %.2f, penultimate %.2f, penultimate minus final %s; donors with penultimate higher %d of %d" % (
        c, f.mean(), p.mean(), fs.fmt_signed(p.mean() - f.mean(), 2), int((p > f).sum()), len(d)))
    ax.set_xticks([0, 1]); ax.set_xticklabels([fs.name("layer_final", short=True), fs.name("layer_penultimate", short=True)])
    ax.tick_params(axis="x", length=0); ax.set_xlim(-0.45, 1.45); fs.light_grid(ax, "y")
allv = np.concatenate([100 * LAY[c][["final_recall", "penultimate_recall"]].values.ravel() for c in COH])
axD[0].set_ylim(10 * np.floor((allv.min() - 1) / 10), 10 * np.ceil((allv.max() + 1) / 10)); U.ticks(axD[0], "y", 20)
axD[0].set_ylabel(fs.LABEL["macro_recall"])
axD[1].set_xlabel("Geneformer output layer")

# ================================================================ E  all features vs their first 50 PCs
PAIRS = [("e2:log1p_cp10k-R1000-G", "e2:log1p_cp10k-R1000-Ps", "expression", fs.name("genes_1000").replace(" ", "\n"), "Expression, " + fs.name("genes_1000")),
         ("e2:log1p_cp10k-R5000-G", "e2:log1p_cp10k-R5000-Ps", "expression_r5000ps", fs.name("genes_5000").replace(" ", "\n"), "Expression, " + fs.name("genes_5000"))] + \
        [("stored:%s" % e, "pc:%s" % e, e, fs.REP_SHORT[e], fs.REP_LABEL[e]) for e in ENC]
exd = rd(DER + "e2b_expression_pc_contrasts.tsv").set_index(["cohort", "gene_selection"])
page.head("E", X_LEFT, Y3, "All features and their first 50 PCs")
U.key_line(page, X_LEFT + FULL_W - 1.0, Y3 + KEY_Y, fs.h_pair("cond_all_features", "cond_pcs", line=False), ha="right")
axE = facets(page, X_LEFT, Y3 + HEAD, H3, width=FULL_W - 1.0, lc=LC_FULL, gap=3.0)
XE = [0, 1, 2.12, 3.2, 4.12, 5.04]     # slots: wider around the long tick label "Geneformer"
U.strips(axE)                    # cohort name only
WANT_E = {("blood", "uce4"): 3.8, ("blood", "uce33"): 5.3}
Edat = {}
for ax, c in zip(axE, COH):
    d = rd(E2B + "e2b_per_donor_%s.tsv" % c, index_col=0)
    ctr = rd(E2B + "e2b_contrasts_%s.tsv" % c)
    ck.same("E: %s donors" % c, len(d), fs.COHORT_DONORS[c])
    for j, (cf, cp, rep, tick, lab) in enumerate(PAIRS):
        f, p = 100 * d[cf + ":macro_recall"].values, 100 * d[cp + ":macro_recall"].values
        if rep in ENC:
            r = ctr[(ctr.endpoint == "macro_recall") & (ctr.arm == rep + "_Ps") & (ctr.reference == rep + "_full")].iloc[0]
            ck.num("E: %s %s means of per-donor values equal e2b_contrasts" % (c, rep), max(abs(r.arm_value - p.mean()), abs(r.reference_value - f.mean())), 0, 1e-6)
            isrc = "e2b_contrasts_%s.tsv" % c
            if (c, rep) in WANT_E:
                ck.num("E: %s %s 50 PCs minus all features" % (c, rep), r.difference, WANT_E[(c, rep)], 0.05)
        else:
            r = exd.loc[(c, "R1000" if rep == "expression" else "R5000")]
            ck.num("E: %s %s means of per-donor values equal derived table" % (c, lab), max(abs(r.arm_value - p.mean()), abs(r.reference_value - f.mean())), 0, 1e-6)
            isrc = "derived/e2b_expression_pc_contrasts.tsv"
        Edat[(c, j)] = (f, p, r.difference, r.ci_low, r.ci_high)
        ex = U.excl0(r.ci_low, r.ci_high)
        src.add("E", cohort=c, representation=lab, donors=len(d), mean_all_features_pct=f.mean(), mean_50_pcs_pct=p.mean(), difference_pp=r.difference,
                ci_low_pp=r.ci_low, ci_high_pp=r.ci_high, interval_excludes_0=ex, donors_higher_with_50_pcs=int((p > f).sum()), interval_source=isrc)
        for did, a_, b_ in zip(d.index, f, p):
            src.add("E_donors", cohort=c, representation=lab, donor_id=did, all_features_pct=a_, first_50_pcs_pct=b_)
dmin = min(min(v[0].min(), v[1].min()) for v in Edat.values())
dmax = max(max(v[0].max(), v[1].max()) for v in Edat.values())
ylo_e, yhi_e = 10 * np.floor((dmin - 1) / 10), 10 * np.ceil((dmax + 1) / 10)
for ax, c in zip(axE, COH):
    for j, (cf, cp, rep, tick, lab) in enumerate(PAIRS):
        f, p, diff, lo, hi = Edat[(c, j)]
        col = fs.REP_COLOR[rep]
        xa, xb = XE[j] - 0.19, XE[j] + 0.19
        for a_, b_ in zip(f, p):
            ax.plot([xa, xb], [a_, b_], color=col, lw=0.3, alpha=0.18, zorder=1)
        ax.plot(np.r_[np.full(len(f), xa), np.full(len(p), xb)], np.r_[f, p], ls="none", marker="o", ms=fs.MS["unit"] - 0.2, mfc=col, mec="none", alpha=0.3, zorder=2)
        ax.plot([xa, xb], [f.mean(), p.mean()], "-", color=col, lw=1.0, zorder=4)
        fs.mean_marker(ax, xa, f.mean(), col, size=3.9)
        fs.mean_marker(ax, xb, p.mean(), col, size=3.9 * fs.PAIR_SCALE, halo=0.55)
        # the difference 50 PCs minus all features and its interval are in the caption notes (no number on the figure)
        ck.info("E: %s %s: 50 PCs minus all features %s [%s, %s], interval %s 0" % (c, PAIRS[j][4], fs.fmt_signed(diff, 2), fs.fmt_signed(lo, 2), fs.fmt_signed(hi, 2),
                                                                                    "excludes" if U.excl0(lo, hi) else "includes"))
    ax.set_xticks(XE); ax.set_xticklabels([x[3] for x in PAIRS], linespacing=1.1); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, XE[-1] + 0.5); fs.light_grid(ax, "y")
axE[0].set_ylim(ylo_e, yhi_e); U.ticks(axE[0], "y", 20)
axE[0].set_ylabel(fs.LABEL["macro_recall"])

# ================================================================ F  classifiers against both baselines
rc1 = rd(E1 + "readout_contrasts_long.tsv")
rc1 = rc1[(rc1.scope == "all_query") & (rc1.endpoint == MR)].rename(columns={"representation": "left"}).assign(right="expression")
rc2 = rd(E1B + "readout_contrasts_long.tsv")
rc2 = rc2[(rc2.scope == "all_query") & (rc2.endpoint == MR) & (rc2.right == "expression_r5000ps") & rc2.left.isin(ENC)]
keep = ["cohort", "variant", "left", "right", "estimate", "ci_low", "ci_high", "status", "test_donors"]
rc = pd.concat([rc1[keep], rc2[keep]], ignore_index=True)
ck.same("status column agrees with interval excluding 0 (all readout contrasts)", bool(((rc.status != "not_distinguishable") == ((rc.ci_low > 0) | (rc.ci_high < 0))).all()), True)
CLF = [("lr__gate", "clf_logistic"), ("mlp__0", "clf_mlp")]
page.head("F", X_LEFT, Y4, "Encoder minus expression by classifier")
U.key_line(page, X_LEFT + FULL_W - 1.0, Y4 + KEY_Y, [fs.h_marker(AXIS, "minus " + fs.name(b_), fs.BASELINE_MARKER[b_], size=3.4) for b_ in BASES], ha="right")
# forest: cohorts across, each split into one column per classifier with the same x scale; encoders as row labels, two
# sub-rows per encoder (circle: minus the published baseline, square: minus the 5,000-gene PC baseline)
subF = rc[rc.variant.isin([v for v, _ in CLF])]
YL_F = (5 * np.floor((100 * subF.ci_low.min() - 1) / 5), 5 * np.ceil((100 * subF.ci_high.max() + 1) / 5))
LC_F, CGAP_F, FGAP = 15.0, 2.2, 3.0
W_FAC_F = (FULL_W - 1.0 - LC_F - 2 * FGAP) / 3
W_COL_F = (W_FAC_F - CGAP_F) / 2
OFF_F = {"expression": -0.21, "expression_r5000ps": 0.21}
Y_HDR = -0.5 - F_HEAD_ROW / 2
WANT_F = {("blood", "lr__gate", "expression"): (-5.80, -12.04, 3.67, 5.59)}
axF = []
for ci, c in enumerate(COH):
    xf = X_LEFT + LC_F + ci * (W_FAC_F + FGAP)
    frame = page.ax(xf, Y4 + HEAD, W_FAC_F, H4); frame.axis("off"); frame.set_zorder(-5)
    fs.cohort_strip(frame, c, right="")
    for k, (var, nm) in enumerate(CLF):
        ax = page.ax(xf + k * (W_COL_F + CGAP_F), Y4 + HEAD, W_COL_F, H4)
        axF.append(ax)
        for j, e in enumerate(ENC):
            for b_ in BASES:
                r = subF[(subF.cohort == c) & (subF.variant == var) & (subF.left == e) & (subF.right == b_)]
                assert len(r) == 1, (c, var, e, b_, len(r))
                r = r.iloc[0]
                ex = U.excl0(r.ci_low, r.ci_high)
                fs.interval_marker(ax, 100 * r.estimate, j + OFF_F[b_], 100 * r.ci_low, 100 * r.ci_high, fs.REP_COLOR[e], orient="h", excludes_zero=ex,
                                   size=MS_DIFF, marker=fs.BASELINE_MARKER[b_])
                src.add("F", cohort=c, classifier=fs.name(nm), variant=var, encoder=e, minus=b_, difference_pp=100 * r.estimate, ci_low_pp=100 * r.ci_low,
                        ci_high_pp=100 * r.ci_high, interval_excludes_0=ex)
        if (c, var, "expression") in WANT_F:
            g = subF[(subF.cohort == c) & (subF.variant == var) & (subF.right == "expression")].set_index("left").estimate
            for e, w in zip(ENC, WANT_F[(c, var, "expression")]):
                ck.num("F: %s %s minus published expression, logistic regression (as Figure 4C)" % (c, e), 100 * g[e], w, 0.005)
        ax.set_xlim(*YL_F); ax.set_ylim(3.5, Y_HDR - F_HEAD_ROW / 2)
        tk = U.ticks(ax, "x", 10)
        for t in tk:                       # gridlines and the zero line over the encoder rows only, not through the header
            ax.plot([t, t], [-0.5, 3.5], color=fs.NEUTRAL["zero"] if t == 0 else fs.NEUTRAL["grid"], lw=0.6 if t == 0 else 0.4, zorder=0.5 if t == 0 else 0)
        ax.text(np.mean(YL_F), Y_HDR, fs.name(nm), ha="center", va="center", fontsize=fs.FS["tick"], color=AXIS)
        ax.set_yticks(range(4)); ax.set_yticklabels([fs.REP_LABEL[e] for e in ENC] if (ci == 0 and k == 0) else [])
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(*YL_F)
axF[2].set_xlabel(fs.diff_label())
axF[2].xaxis.set_label_coords(1.0 + CGAP_F / 2 / W_COL_F, -3.9 / H4)       # centred on the skin facet, below the tick labels
lr5 = rc[(rc.right == "expression_r5000ps") & (rc.variant == "lr__gate")].set_index(["cohort", "left"]).status
ml5 = rc[(rc.right == "expression_r5000ps") & (rc.variant == "mlp__0")].set_index(["cohort", "left"]).status
ck.info("F: x range %s, tick step 10; columns %.1f mm wide, %.3f mm per percentage point" % (YL_F, W_COL_F, W_COL_F / (YL_F[1] - YL_F[0])))
ck.same("F: MLP and logistic regression give the same status against the 5,000-gene PC baseline (of 12)", int((lr5 == ml5.reindex(lr5.index)).sum()), 12)
lr1 = rc[(rc.right == "expression") & (rc.variant == "lr__gate")].set_index(["cohort", "left"]).status
ml1 = rc[(rc.right == "expression") & (rc.variant == "mlp__0")].set_index(["cohort", "left"]).status
ck.info("F: MLP and logistic regression give the same status against the published baseline in %d of 12" % int((lr1 == ml1.reindex(lr1.index)).sum()))

# ================================================================ G  nearest-neighbor voting
ro1 = rd(E1 + "readout_long.tsv"); ro1 = ro1[(ro1.scope == "all_query") & (ro1.endpoint == MR)]
ro2 = rd(E1B + "readout_long.tsv"); ro2 = ro2[(ro2.scope == "all_query") & (ro2.endpoint == MR)]
GROWS = [dict(key="1,000 standardized genes", lines=("1,000 genes,", "standardized"), enc="encoders: standardized", base="expression", pat="knn-std__%d__%s",
              level=ro1[ro1.representation == "expression"]),
         dict(key="50 PCs of 1,000 genes", lines=("1,000 genes,", "50 PCs"), enc="encoders: unscaled", base="expression", pat="knn-conv__%d__%s",
              level=ro1[ro1.representation == "expression"]),
         dict(key="50 standardized PCs of 5,000 genes", lines=("5,000 genes,", "50 standardized PCs"), enc="encoders: standardized", base="expression_r5000ps",
              pat="knn-pcstd__%d__%s", level=ro2[ro2.representation == "expression_r5000ps"])]
SETT = [(5, "uniform"), (15, "uniform"), (50, "uniform"), (5, "balanced"), (15, "balanced"), (50, "balanced")]
XPOS = [0, 1, 2, 3.25, 4.25, 5.25]
Y_ALONE = -1.25
cells, alone = [], []
for ri, fr in enumerate(GROWS):
    for c in COH:
        for k, (kk, vote) in enumerate(SETT):
            vname = lower_first("vote_majority" if vote == "uniform" else "vote_balanced")
            lv = fr["level"][(fr["level"].cohort == c) & (fr["level"].variant == fr["pat"] % (kk, vote))]
            assert len(lv) == 1, (fr["key"], c, kk, vote, len(lv))
            lv = lv.iloc[0]
            alone.append(dict(row=ri, expression_input=fr["key"], cohort=c, k=kk, vote=vname, variant=lv.variant, expression_alone_macro_recall_pct=100 * lv.estimate,
                              ci_low_pct=100 * lv.ci_low, ci_high_pct=100 * lv.ci_high, kx=k))
            for j, e in enumerate(ENC):
                r = rc[(rc.cohort == c) & (rc.variant == fr["pat"] % (kk, vote)) & (rc.left == e) & (rc.right == fr["base"])]
                assert len(r) == 1, (fr["key"], c, e, kk, vote, len(r))
                r = r.iloc[0]
                cells.append(dict(row=ri, expression_input=fr["key"], cohort=c, encoder=e, k=kk, vote=vname, difference_pp=100 * r.estimate, ci_low_pp=100 * r.ci_low,
                                  ci_high_pp=100 * r.ci_high, interval_excludes_0=U.excl0(r.ci_low, r.ci_high), j=j, kx=k))
cells, alone = pd.DataFrame(cells), pd.DataFrame(alone)
LIM = 30
cells["beyond_color_limit"] = cells.difference_pp.abs() > LIM
ck.info("G: one colour scale for all nine maps, limits %s to %s percentage points; largest |difference| %.1f; %d of %d cells beyond the limits "
        "(%d of them with an interval excluding 0, marked by a corner tick)" % (fs.fmt_signed(-LIM, 0), fs.fmt_signed(LIM, 0), cells.difference_pp.abs().max(),
                                                                               int(cells.beyond_color_limit.sum()), len(cells),
                                                                               int((cells.beyond_color_limit & cells.interval_excludes_0).sum())))
page.head("G", X_LEFT, Y5, "Nearest-neighbor voting by expression input")
X_MAP = X_LEFT + 27.0 + 19.0
GGAP = 3.0
W_MAP = (fs.WIDTH_MM - fs.MARGIN_MM - X_MAP - 2 * GGAP) / 3
g_top = Y5 + G_HEAD
page.text(X_LEFT, g_top - 3.2, "Expression input", fontsize=fs.FS["label"])
for ri, fr in enumerate(GROWS):
    top = g_top + ri * (MAP_ROWS * CELL_H + ROW_GAP)
    page.text(X_LEFT, top + 0.3, "\n".join(fr["lines"]), fontsize=fs.FS["label"], linespacing=1.15)
    ck.info("G row %d: expression input %s; %s (encoder input; in the caption notes)" % (ri + 1, fr["key"], fr["enc"]))
    for ci, c in enumerate(COH):
        ax = page.ax(X_MAP + ci * (W_MAP + GGAP), top, W_MAP, MAP_ROWS * CELL_H)
        ax.set_xlim(-0.5, 5.75); ax.set_ylim(3.5, Y_ALONE - 0.5)
        if ri == 0:
            fs.cohort_strip(ax, c, right="")
        for x0, x1 in ((-0.5, 2.5), (2.75, 5.75)):
            ax.add_patch(Rectangle((x0, Y_ALONE - 0.5), x1 - x0, 1, facecolor=fs.SHADE["zebra"], edgecolor="none", zorder=0))
        for _, r in alone[(alone.row == ri) & (alone.cohort == c)].iterrows():
            ax.text(XPOS[r.kx], Y_ALONE, "%.1f" % r.expression_alone_macro_recall_pct, ha="center", va="center", fontsize=fs.FS["annot"], color=INK)
        for _, r in cells[(cells.row == ri) & (cells.cohort == c)].iterrows():
            fs.heat_cell(ax, XPOS[r.kx], r.j, r.difference_pp, LIM, includes_zero=not r.interval_excludes_0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_yticks([Y_ALONE, 0, 1, 2, 3]); ax.set_yticklabels((["Expression alone [%]"] + [fs.REP_LABEL[e] for e in ENC]) if ci == 0 else [])
        ax.set_xticks(XPOS); ax.set_xticklabels(["k = 5", "15", "50", "k = 5", "15", "50"] if ri == 2 else [])
        if ri == 2:
            for xc, txt in ((1.0, fs.name("vote_majority")), (4.25, fs.name("vote_balanced"))):
                ax.annotate(txt, xy=(xc, 3.5), xytext=(0, -9.2), textcoords="offset points", ha="center", va="top", fontsize=fs.FS["tick"], color=AXIS)
src.rows["G"] = cells.drop(columns=["row", "j", "kx"]).to_dict("records")
src.rows["G_expression_alone"] = alone.drop(columns=["row", "kx"]).to_dict("records")
# colour bar on the title line (the white cell = interval includes 0 is explained in the caption notes)
W_CB = 22.0
X_CB = fs.WIDTH_MM - fs.MARGIN_MM - W_CB - 3.0
cax = page.ax(X_CB, Y5 + 0.75, W_CB, 1.6)
fs.diverging_colorbar(page.fig, cax, LIM, label=None)
page.text(X_CB - 3.2, Y5 + 2.5, fs.diff_label(), fontsize=fs.FS["label"], ha="right", va="baseline")

# ---- G checks and readable summary
for ri, fr in enumerate(GROWS):
    sub = cells[cells.row == ri]
    st = np.where(~sub.interval_excludes_0, "includes 0", np.where(sub.difference_pp > 0, "encoder higher", "encoder lower"))
    ck.info("G row %d (%s): %s; range %s to %s" % (ri + 1, fr["key"], pd.Series(st).value_counts().to_dict(), fs.fmt_signed(sub.difference_pp.min()), fs.fmt_signed(sub.difference_pp.max())))
    lv = alone[(alone.row == ri) & (alone.k == 15) & (alone.vote == lower_first("vote_majority"))].set_index("cohort").expression_alone_macro_recall_pct
    ck.info("G row %d expression alone, kNN k = 15 majority vote: " % (ri + 1) + ", ".join("%s %.1f" % (c, lv[c]) for c in COH))
    la = alone[alone.row == ri]
    ck.info("G row %d expression alone over the six settings: " % (ri + 1) + ", ".join("%s %.1f to %.1f" % (c, la[la.cohort == c].expression_alone_macro_recall_pct.min(),
                                                                                                       la[la.cohort == c].expression_alone_macro_recall_pct.max()) for c in COH))
    for e in ("geneformer", "scgpt"):
        s2 = sub[sub.encoder == e]
        ck.info("G row %d %s: higher with interval excluding 0 in %d of %d cells (%s)" % (ri + 1, e, int(((s2.difference_pp > 0) & s2.interval_excludes_0).sum()), len(s2),
                ", ".join("%s %d" % (c, int(((s2.cohort == c) & (s2.difference_pp > 0) & s2.interval_excludes_0).sum())) for c in COH)))
r3 = cells[(cells.row == 2) & cells.encoder.isin(["geneformer", "scgpt"])]
ck.same("G row 3: Geneformer and scGPT lower than the 5,000-gene PC baseline with interval excluding 0 (of 36 cells)", int(((r3.difference_pp < 0) & r3.interval_excludes_0).sum()), 36)
e15 = rc[(rc.right == "expression") & (rc.variant == "knn-std__15__uniform")].set_index(["cohort", "left"]).estimate
f15 = cells[(cells.row == 0) & (cells.k == 15) & (cells.vote == lower_first("vote_majority"))].set_index(["cohort", "encoder"]).difference_pp
ck.num("kNN group dropped from F equals G row 1, k = 15, majority vote", float((100 * e15 - f15.reindex(e15.index)).abs().max()), 0, 1e-9)

# ================================================================ save
os.makedirs(U.FIG + "/final", exist_ok=True)
rep = U.save(page, U.FIG + "/final/Figure6", ck)
for p, n in src.write(remove=("A_sampled_cells", "D_donors", "F_expression_alone")):
    print("source data", os.path.basename(p), n, "rows")
bad = ck.finish(U.FIG + "/logs/fig6_final_checks.txt")
print("saved final/Figure6.{pdf,png}; page %.1f x %.1f mm; check mismatches: %d; audit errors: %d" % (page.W, page.H, bad, len(rep["errors"])))
if rep["errors"]:
    raise SystemExit("audit errors: " + "; ".join(rep["errors"]))
