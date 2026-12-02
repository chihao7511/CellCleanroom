"""Figure 6 (final): gene coverage, representation and classifier.

Every plotted number is read from a result table (fractions are converted to percent); nothing is typed in.
Needs: scripts/derive_skin_layer_per_donor.py and scripts/derive_fig46_final_inputs.py (tables in derived/).
Run on the server:  python -B scripts/fig6_final.py
Output: final/Figure6.{pdf,png}, final/source_data/Figure6<A-F>.tsv, logs/fig6_final_checks.txt
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator, FixedLocator
from matplotlib.transforms import ScaledTranslation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle2 as fs
fs.apply()
import fig57_helpers_fs2 as H     # figstyle2-era page helpers (see that file)
import fig46_helpers_fs2 as U          # figstyle2 helpers; Figure 6 is redrawn on figstyle3 later
from fig46_helpers_fs2 import R, R0, E1, E1B, E2, E2B, DL, DER, ENC, MR, ML, X_LEFT, X_RIGHT, HALF_W, FULL_W, HEAD

COH = fs.COHORTS
INK, GREY = fs.NEUTRAL["ink"], fs.NEUTRAL["zero"]
ck = H.Checks()
src = H.Source("Figure6")
minus_fmt = FuncFormatter(lambda v, _: ("%d" % v).replace("-", U.MINUS))


def rd(p, **k):
    return pd.read_csv(p, sep="\t", **k)


Y_A, H_A = 11.5, 19.5
Y_BC, H_BC = 45.5, 20.0
Y_D, H_D = 83.5, 20.5
Y_E, H_E = 121.0, 19.6
Y_F, CELL_H, ROW_GAP = 155.6, 2.9, 2.4
F_HEAD = HEAD + 1.6   # room for the one-line key under the colour bar
MAP_ROWS = 5.25      # one row for the expression baseline alone, a quarter-row gap, four encoder rows
HEIGHT = Y_F + F_HEAD + 3 * MAP_ROWS * CELL_H + 2 * ROW_GAP + 8.8
GAP_HALF = 5.0
page = H.Page(HEIGHT)
U.legends(page, shapes=True)

# ================================================================ A  count shares per cell
MODELS = [("geneformer_v1", "Geneformer", "geneformer"), ("scgpt_cp", "scGPT", "scgpt"), ("uce", "UCE", "uce33")]
QUANT = [(-1, "vocab_count_share", "in the model vocabulary"), (1, "input_count_share", "in the model input")]
cov = rd(E2 + "tables/coverage_long.tsv")
cov = cov[cov.stratum == "all cells"]
page.panel("A", X_LEFT, Y_A, "Share of each cell's counts in the model vocabulary and in the model input")
axA = U.triple(page, X_LEFT, Y_A + HEAD, H_A, width=FULL_W, gap=3.0)
ncell = {}
rngA = np.random.default_rng(20261129)
WANT_IN = {"geneformer_v1": (92, 97), "scgpt_cp": (33.5, 41), "uce": (66, 70)}
for ax, c in zip(axA, COH):
    for j, (mod, mlab, rep) in enumerate(MODELS):
        d = rd(E2 + "coverage/retention_%s_%s.tsv.gz" % (mod, c), usecols=["vocab_count_share", "input_count_share"])
        ncell[c] = len(d)
        col = fs.REP_COLOR[rep]
        for side, q, qlab in QUANT:
            v = 100 * d[q].values
            body = ax.violinplot([v], positions=[j], widths=0.84, showextrema=False, points=200)["bodies"][0]
            verts = body.get_paths()[0].vertices
            verts[:, 0] = np.clip(verts[:, 0], j if side > 0 else -np.inf, j if side < 0 else np.inf)
            body.set_facecolor("white" if side < 0 else to_rgba(col, 0.85)); body.set_edgecolor(col); body.set_linewidth(0.6); body.set_alpha(None); body.set_zorder(2)
            sub = rngA.choice(v, size=120, replace=False)
            ax.scatter(j + side * rngA.uniform(0.03, 0.17, len(sub)), sub, s=0.7, color=INK, alpha=0.2, linewidths=0, zorder=3)
            s = cov[(cov.cohort == c) & (cov.model == mod) & (cov.metric == q)].iloc[0]
            ck.num("A: %s %s %s median equals median of per-cell file" % (c, mod, q), abs(100 * s["median"] - np.median(v)), 0, 1e-6)
            ck.same("A: %s %s cells in coverage_long and per-cell file" % (c, mod), int(s.cells), len(d))
            ax.plot([j + side * 0.26] * 2, [100 * s.q25, 100 * s.q75], color=INK, lw=0.8, solid_capstyle="butt", zorder=4)
            ax.plot([j + side * 0.26], [100 * s["median"]], marker="o", ms=2.9, mfc="white", mec=INK, mew=0.8, ls="none", zorder=5)
            src.add("A", cohort=c, model=mlab, quantity="share of counts " + qlab, cells=len(d), median_pct=100 * s["median"], q25_pct=100 * s.q25,
                    q75_pct=100 * s.q75, p2_5_pct=100 * s.p2_5, p97_5_pct=100 * s.p97_5, min_pct=100 * s.minimum, max_pct=100 * s.maximum,
                    per_cell_file="E2_expression_factorial/results/coverage/retention_%s_%s.tsv.gz" % (mod, c))
            for val in sub:
                src.add("A_sampled_cells", cohort=c, model=mlab, quantity="share of counts " + qlab, share_pct=val)
            if q == "input_count_share":
                ck.same("A: %s %s median input share within the range of the overview %s" % (c, mod, WANT_IN[mod]),
                        bool(WANT_IN[mod][0] <= 100 * s["median"] <= WANT_IN[mod][1]), True)
    ax.set_xticks(range(3)); ax.set_xticklabels([m[1] for m in MODELS]); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.7, 2.7); fs.light_grid(ax, "y")
U.strips(page, axA, unit={c: "n = %s cells" % format(ncell[c], ",") for c in COH})
axA[0].set_ylim(0, 103); axA[0].yaxis.set_major_locator(MultipleLocator(25))
axA[0].set_ylabel("Share of a cell's counts [%]")
g0 = cov[(cov.cohort == "blood") & (cov.model == "geneformer_v1")].set_index("metric")
ylab = 100 * min(g0.loc["vocab_count_share", "p2_5"], g0.loc["input_count_share", "p2_5"]) - 14
axA[0].annotate("vocabulary", xy=(0, ylab), xytext=(-2.5, 0), textcoords="offset points", ha="right", va="top", fontsize=fs.FS["annot"])
axA[0].annotate("model input", xy=(0, ylab), xytext=(2.5, 0), textcoords="offset points", ha="left", va="top", fontsize=fs.FS["annot"])

# ================================================================ B  restricted gene sets
rs = rd(E2 + "tables/restriction_long.tsv")
rs = rs[(rs.level_role == "fine (primary)") & (rs.endpoint == "macro_recall") & (rs.denominators == "restricted")]
ro = rd(E1B + "readout_long.tsv")
ro = ro[(ro.variant == "lr__gate") & (ro.scope == "all_query") & (ro.endpoint == MR)]
rox = ro[ro.representation == "expression"].set_index("cohort")
VOC = [("geneformer_v1", "geneformer", "s", "Geneformer vocabulary"), ("scgpt_cp", "scgpt", "s", "scGPT vocabulary"),
       ("uce", "uce33", "s", "UCE vocabulary"), ("all_four", "expression", "D", "genes in all four vocabularies")]
page.panel("B", X_LEFT, Y_BC, "Published expression baseline restricted to model vocabularies")
axB = U.triple(page, X_LEFT, Y_BC + HEAD, H_BC, gap=GAP_HALF, sharey=False)
U.strips(page, axB)
dev = max(float((100 * (rs.ci_high - rs.unrestricted_published)).max()), float((100 * (rs.unrestricted_published - rs.ci_low)).max()),
          float((100 * (rox.ci_high - rox.estimate)).max()), float((100 * (rox.estimate - rox.ci_low)).max()))
half = np.ceil(dev) + 1.5
for ax, c in zip(axB, COH):
    u = rox.loc[c]
    ck.num("B: %s unrestricted value in restriction_long equals readout_long" % c, abs(u.estimate - rs[rs.cohort == c].unrestricted_published.iloc[0]), 0, 1e-12)
    ax.axhspan(100 * u.ci_low, 100 * u.ci_high, color=fs.NEUTRAL["band"], lw=0, zorder=0.6)
    ax.axhline(100 * u.estimate, color=fs.REP_COLOR["expression"], lw=0.9, zorder=1)
    src.add("B", cohort=c, gene_set="all genes (published baseline)", genes=int(rs[rs.cohort == c].source_genes.iloc[0]), macro_recall_pct=100 * u.estimate, ci_low_pct=100 * u.ci_low,
            ci_high_pct=100 * u.ci_high, change_pp=np.nan, change_ci_low_pp=np.nan, change_ci_high_pp=np.nan, change_interval_excludes_0="")
    for vi, (voc, rep, mk, vlab) in enumerate(VOC):
        r = rs[(rs.cohort == c) & (rs.vocabulary == voc)].iloc[0]
        ex = U.excl0(r.change_ci_low, r.change_ci_high)
        ck.same("B: %s %s interval_excludes_0 column agrees with interval" % (c, voc), bool(r.interval_excludes_0), ex)
        fs.interval_marker(ax, vi, 100 * r.estimate, 100 * r.ci_low, 100 * r.ci_high, fs.REP_COLOR[rep], orient="v", excludes_zero=ex, size=3.0, marker=mk)
        ax.annotate(U.signed(100 * r.change_from_unrestricted), xy=(vi, 1), xycoords=("data", "axes fraction"), xytext=(0, -1.5), textcoords="offset points",
                    ha="center", va="top", fontsize=fs.FS["annot"], color=INK if ex else GREY)
        src.add("B", cohort=c, gene_set=vlab, genes=int(r.genes_in_universe), macro_recall_pct=100 * r.estimate, ci_low_pct=100 * r.ci_low, ci_high_pct=100 * r.ci_high,
                change_pp=100 * r.change_from_unrestricted, change_ci_low_pp=100 * r.change_ci_low, change_ci_high_pp=100 * r.change_ci_high, change_interval_excludes_0=ex)
    ax.set_ylim(100 * u.estimate - half, 100 * u.estimate + half); ax.yaxis.set_major_locator(MultipleLocator(3))
    ax.set_xlim(-0.6, 3.6); U.clean_x(ax); fs.light_grid(ax, "y")
ck.num("B: largest absolute change, primary variant [percentage points]", float((100 * rs.change_from_unrestricted).abs().max()), 1.09, 0.005)
axB[0].set_ylabel("Macro recall [%]")
g = fs.NEUTRAL["axis"]
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
hb = [(Patch(fc=fs.NEUTRAL["band"], ec="none"), Line2D([], [], color=fs.REP_COLOR["expression"], lw=0.9)),
      Line2D([], [], marker="s", ls="none", ms=3.0, mfc=g, mec=g),
      Line2D([], [], marker="D", ls="none", ms=2.8, mfc=fs.REP_COLOR["expression"], mec=fs.REP_COLOR["expression"])]
page.fig.legend(hb, ["all genes, 95% interval", "one model's vocabulary", "all four vocabularies"], handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, loc="upper center", bbox_to_anchor=(page.fx(X_LEFT + ML + (HALF_W - ML) / 2), page.fy(Y_BC + HEAD + H_BC + 1.6)), ncol=3,
                handletextpad=0.2, columnspacing=1.2, borderaxespad=0, borderpad=0)

# ================================================================ C  final vs penultimate layer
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
ck.num("C: blood penultimate minus final from per-donor file equals RESULTS.json [pp]", 100 * (b.penultimate_recall - b.final_recall).mean(), float(hiha.loc["AIFI_L3", "difference_pp"]), 1e-9)
page.panel("C", X_RIGHT, Y_BC, "Geneformer final and penultimate layer, per donor")
axC = U.triple(page, X_RIGHT, Y_BC + HEAD, H_BC, gap=GAP_HALF)
U.strips(page, axC)
colG = fs.REP_COLOR["geneformer"]
for ax, c in zip(axC, COH):
    d = LAY[c].sort_values("donor_id")
    f, p = 100 * d.final_recall.values, 100 * d.penultimate_recall.values
    ck.same("C: %s donors" % c, len(d), fs.COHORT_DONORS[c])
    jit = fs.jitter(len(d), 0.06, seed=7)
    for a_, b_, j_ in zip(f, p, jit):
        ax.plot([j_, 1 + j_], [a_, b_], color=colG, lw=0.35, alpha=0.22, zorder=1)
    ax.scatter(np.r_[jit, 1 + jit], np.r_[f, p], s=1.3, color=colG, alpha=0.35, linewidths=0, zorder=2)
    mF, mP = lay_ci.loc[(c, "final")], lay_ci.loc[(c, "penultimate")]
    ck.num("C: %s stored levels equal means of per-donor values" % c, max(abs(100 * mF.estimate - f.mean()), abs(100 * mP.estimate - p.mean())), 0, 1e-9)
    ax.plot([0, 1], [100 * mF.estimate, 100 * mP.estimate], "-", color=colG, lw=1.5, zorder=3)
    for x, m in ((0, mF), (1, mP)):
        ax.plot([x, x], [100 * m.ci_low, 100 * m.ci_high], color=INK, lw=0.9, solid_capstyle="butt", zorder=4)
        ax.plot([x], [100 * m.estimate], marker="o", ms=3.4, mfc="white", mec=INK, mew=0.9, ls="none", zorder=5)
    for did, a_, b_ in zip(d.donor_id, f, p):
        src.add("C", cohort=c, kind="test donor", donor_id=did, final_layer_pct=a_, penultimate_layer_pct=b_, final_ci_low_pct=np.nan, final_ci_high_pct=np.nan,
                penultimate_ci_low_pct=np.nan, penultimate_ci_high_pct=np.nan)
    src.add("C", cohort=c, kind="mean over donors", donor_id="", final_layer_pct=100 * mF.estimate, penultimate_layer_pct=100 * mP.estimate, final_ci_low_pct=100 * mF.ci_low,
            final_ci_high_pct=100 * mF.ci_high, penultimate_ci_low_pct=100 * mP.ci_low, penultimate_ci_high_pct=100 * mP.ci_high)
    ck.info("C: %s final %.2f, penultimate %.2f, penultimate minus final %s; donors with penultimate higher %d of %d" % (
        c, f.mean(), p.mean(), U.signed(p.mean() - f.mean(), 2), int((p > f).sum()), len(d)))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Final", "Penultimate"]); ax.set_xlim(-0.5, 1.5); fs.light_grid(ax, "y")
allv = np.concatenate([100 * LAY[c][["final_recall", "penultimate_recall"]].values.ravel() for c in COH])
axC[0].set_ylim(5 * np.floor((allv.min() - 1) / 5), 5 * np.ceil((allv.max() + 1) / 5)); axC[0].yaxis.set_major_locator(MultipleLocator(20))
axC[0].set_ylabel("Macro recall [%]")
axC[1].set_xlabel("Geneformer output layer")

# ================================================================ D  all features vs 50 PCs
PAIRS = [("e2:log1p_cp10k-R1000-G", "e2:log1p_cp10k-R1000-Ps", "expression", "Expr.", "Expression, 1,000 genes"),
         ("e2:log1p_cp10k-R5000-G", "e2:log1p_cp10k-R5000-Ps", "expression_r5000ps", "Expr.", "Expression, 5,000 genes")] + \
        [("stored:%s" % e, "pc:%s" % e, e, fs.REP_SHORT[e], fs.REP_LABEL[e]) for e in ENC]
exd = rd(DER + "e2b_expression_pc_contrasts.tsv").set_index(["cohort", "gene_selection"])
page.panel("D", X_LEFT, Y_D, "All features and their first 50 principal components, per donor")
axD = U.triple(page, X_LEFT, Y_D + HEAD, H_D, width=FULL_W, gap=3.0)
U.strips(page, axD)
dmin, dmax = 1e9, -1e9
WANT_D = {("blood", "uce4"): 3.8, ("blood", "uce33"): 5.3}
for ax, c in zip(axD, COH):
    d = rd(E2B + "e2b_per_donor_%s.tsv" % c, index_col=0)
    ctr = rd(E2B + "e2b_contrasts_%s.tsv" % c)
    ck.same("D: %s donors" % c, len(d), fs.COHORT_DONORS[c])
    for j, (cf, cp, rep, tick, lab) in enumerate(PAIRS):
        f, p = 100 * d[cf + ":macro_recall"].values, 100 * d[cp + ":macro_recall"].values
        dmin, dmax = min(dmin, f.min(), p.min()), max(dmax, f.max(), p.max())
        col = fs.REP_COLOR[rep]
        xa, xb = j - 0.2, j + 0.2
        for a_, b_ in zip(f, p):
            ax.plot([xa, xb], [a_, b_], color=col, lw=0.3, alpha=0.16, zorder=1)
        ax.scatter(np.r_[np.full(len(f), xa), np.full(len(p), xb)], np.r_[f, p], s=1.0, color=col, alpha=0.3, linewidths=0, zorder=2)
        ax.plot([xa, xb], [f.mean(), p.mean()], "-", color=col, lw=1.5, zorder=3)
        ax.plot([xa, xb], [f.mean(), p.mean()], marker="o", ms=3.2, mfc="white", mec=col, mew=0.9, ls="none", zorder=4)
        if rep in ENC:
            r = ctr[(ctr.endpoint == "macro_recall") & (ctr.arm == rep + "_Ps") & (ctr.reference == rep + "_full")].iloc[0]
            ck.num("D: %s %s means of per-donor values equal e2b_contrasts" % (c, rep), max(abs(r.arm_value - p.mean()), abs(r.reference_value - f.mean())), 0, 1e-6)
            diff, lo, hi, isrc = r.difference, r.ci_low, r.ci_high, "e2b_contrasts_%s.tsv" % c
            if (c, rep) in WANT_D:
                ck.num("D: %s %s 50 PCs minus all features" % (c, rep), diff, WANT_D[(c, rep)], 0.05)
        else:
            r = exd.loc[(c, "R1000" if rep == "expression" else "R5000")]
            ck.num("D: %s %s means of per-donor values equal derived table" % (c, lab), max(abs(r.arm_value - p.mean()), abs(r.reference_value - f.mean())), 0, 1e-6)
            diff, lo, hi, isrc = r.difference, r.ci_low, r.ci_high, "derived/e2b_expression_pc_contrasts.tsv"
        ex = U.excl0(lo, hi)
        ax.annotate(U.signed(diff), xy=(j, 1), xycoords=("data", "axes fraction"), xytext=(0, -1.5), textcoords="offset points", ha="center", va="top",
                    fontsize=fs.FS["annot"], color=INK if ex else GREY)
        src.add("D", cohort=c, representation=lab, donors=len(d), mean_all_features_pct=f.mean(), mean_50_pcs_pct=p.mean(), difference_pp=diff, ci_low_pp=lo, ci_high_pp=hi,
                interval_excludes_0=ex, donors_higher_with_50_pcs=int((p > f).sum()), interval_source=isrc)
        for did, a_, b_ in zip(d.index, f, p):
            src.add("D_donors", cohort=c, representation=lab, donor_id=did, all_features_pct=a_, first_50_pcs_pct=b_)
    ax.set_xticks(range(len(PAIRS))); ax.set_xticklabels([x[3] for x in PAIRS]); ax.tick_params(axis="x", length=0)
    for j, sub2 in ((0, "1k genes"), (1, "5k genes")):      # second line of the two expression labels
        ax.annotate(sub2, xy=(j, 0), xycoords=("data", "axes fraction"), xytext=(0, -(2 + fs.FS["tick"] * 1.2 + 0.6)), textcoords="offset points", ha="center", va="top",
                    fontsize=fs.FS["tick"], color=fs.NEUTRAL["axis"])
    for lab, dx in zip(ax.get_xticklabels()[2:4], (-0.6, 2.0)):   # more air between the two widest neighbours
        lab.set_transform(lab.get_transform() + ScaledTranslation(dx / 72, 0, page.fig.dpi_scale_trans))
    ax.set_xlim(-0.55, len(PAIRS) - 0.45); fs.light_grid(ax, "y")
ylo_d, yhi_d = 5 * np.floor((dmin - 1) / 5), 5 * np.ceil((dmax + 1) / 5)
axD[0].set_ylim(ylo_d, yhi_d + 0.13 * (yhi_d - ylo_d)); axD[0].yaxis.set_major_locator(MultipleLocator(20))
axD[0].set_ylabel("Macro recall [%]")
d0 = rd(E2B + "e2b_per_donor_blood.tsv", index_col=0)
y0 = 100 * min(d0["e2:log1p_cp10k-R1000-G:macro_recall"].min(), d0["e2:log1p_cp10k-R1000-Ps:macro_recall"].min())
axD[0].annotate("all → 50 PCs", xy=(-0.5, y0), xytext=(0, -2.5), textcoords="offset points", ha="left", va="top", fontsize=fs.FS["annot"])

# ================================================================ E  classifiers
rc1 = rd(E1 + "readout_contrasts_long.tsv")
rc1 = rc1[(rc1.scope == "all_query") & (rc1.endpoint == MR)].rename(columns={"representation": "left"}).assign(right="expression")
rc2 = rd(E1B + "readout_contrasts_long.tsv")
rc2 = rc2[(rc2.scope == "all_query") & (rc2.endpoint == MR) & (rc2.right == "expression_r5000ps") & rc2.left.isin(ENC)]
keep = ["cohort", "variant", "left", "right", "estimate", "ci_low", "ci_high", "status", "test_donors"]
rc = pd.concat([rc1[keep], rc2[keep]], ignore_index=True)
ck.same("status column agrees with interval excluding 0 (all readout contrasts)", bool(((rc.status != "not_distinguishable") == ((rc.ci_low > 0) | (rc.ci_high < 0))).all()), True)
READ = {"expression": [("lr__gate", "Logistic"), ("mlp__0", "MLP"), ("knn-std__15__uniform", "kNN")],
        "expression_r5000ps": [("lr__gate", "Logistic"), ("mlp__0", "MLP"), ("knn-pcstd__15__uniform", "kNN")]}
EBLK = [("expression", "o", X_LEFT, "Encoder minus %s, by classifier" % fs.REP_LABEL["expression"]),
        ("expression_r5000ps", "s", X_RIGHT, "Encoder minus %s, by classifier" % fs.REP_LABEL["expression_r5000ps"])]
for bi, (base, mk, x0, ttl) in enumerate(EBLK):
    if bi == 0:
        page.panel("E", x0, Y_E, ttl)
    else:
        page.text(x0 + 4.6, Y_E + 0.75, ttl, fontsize=fs.FS["title"])
    axs = U.triple(page, x0, Y_E + HEAD, H_E, gap=GAP_HALF)
    U.strips(page, axs)
    sub = rc[(rc.right == base) & rc.variant.isin([v for v, _ in READ[base]])]
    both = pd.concat([rc[(rc.right == b_) & rc.variant.isin([v for v, _ in READ[b_]])] for b_ in READ])   # one y range for the two halves
    for ax, c in zip(axs, COH):
        for k, (var, vlab) in enumerate(READ[base]):
            for j, e in enumerate(ENC):
                r = sub[(sub.cohort == c) & (sub.variant == var) & (sub.left == e)].iloc[0]
                ex = U.excl0(r.ci_low, r.ci_high)
                fs.interval_marker(ax, k + (j - 1.5) * 0.19, 100 * r.estimate, 100 * r.ci_low, 100 * r.ci_high, fs.REP_COLOR[e], orient="v", excludes_zero=ex, size=3.0, marker=mk)
                src.add("E", cohort=c, minus=base, classifier=vlab, variant=var, encoder=e, difference_pp=100 * r.estimate, ci_low_pp=100 * r.ci_low, ci_high_pp=100 * r.ci_high,
                        interval_excludes_0=ex)
        fs.zero_line(ax, "h"); fs.light_grid(ax, "y")
        ax.set_xticks(range(3)); ax.set_xticklabels([v[1] for v in READ[base]]); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.55, 2.55)
    YL_E = (5 * np.floor((100 * both.ci_low.min() - 1) / 5), 5 * np.ceil((100 * both.ci_high.max() + 1) / 5))
    axs[0].set_ylim(*YL_E); axs[0].yaxis.set_major_locator(MultipleLocator(20)); axs[0].yaxis.set_major_formatter(minus_fmt)
    if bi == 0:
        axs[0].set_ylabel("Macro recall difference\n[percentage points]")
lr5 = rc[(rc.right == "expression_r5000ps") & (rc.variant == "lr__gate")].set_index(["cohort", "left"]).status
ml5 = rc[(rc.right == "expression_r5000ps") & (rc.variant == "mlp__0")].set_index(["cohort", "left"]).status
ck.info("E: common y range of the two halves %s, tick step 20" % (YL_E,))
ck.same("E: MLP and logistic regression give the same status against the 5,000-gene PC baseline (of 12)", int((lr5 == ml5.reindex(lr5.index)).sum()), 12)

# ================================================================ F  nearest-neighbour detail
ro1 = rd(E1 + "readout_long.tsv"); ro1 = ro1[(ro1.scope == "all_query") & (ro1.endpoint == MR)]
ro2 = rd(E1B + "readout_long.tsv"); ro2 = ro2[(ro2.scope == "all_query") & (ro2.endpoint == MR)]
FROWS = [dict(key="1,000 standardized genes", lines=("1,000 genes,", "standardized"), enc="encoders: standardized", base="expression", pat="knn-std__%d__%s",
              level=ro1[ro1.representation == "expression"]),
         dict(key="50 PCs of 1,000 genes", lines=("1,000 genes,", "50 PCs"), enc="encoders: unscaled", base="expression", pat="knn-conv__%d__%s",
              level=ro1[ro1.representation == "expression"]),
         dict(key="50 standardized PCs of 5,000 genes", lines=("5,000 genes,", "50 standardized PCs"), enc="encoders: standardized", base="expression_r5000ps", pat="knn-pcstd__%d__%s",
              level=ro2[ro2.representation == "expression_r5000ps"])]
SETT = [(5, "uniform"), (15, "uniform"), (50, "uniform"), (5, "balanced"), (15, "balanced"), (50, "balanced")]
XPOS = [0, 1, 2, 3.25, 4.25, 5.25]
Y_ALONE = -1.25
cells, alone = [], []
for ri, fr in enumerate(FROWS):
    for c in COH:
        for k, (kk, vote) in enumerate(SETT):
            vname = "majority" if vote == "uniform" else "class-balanced"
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
p90 = float(np.quantile(cells.difference_pp.abs(), 0.9))
LIM = 5 * np.ceil(p90 / 5)
norm = Normalize(-LIM, LIM, clip=True)
cmap = plt.get_cmap(fs.DIV_CMAP)
ck.info("F: one colour scale for all nine maps, limits %s%d to +%d percentage points (rule: 90th percentile of |difference| = %.1f, rounded up to 5); "
        "largest |difference| %.1f; %d of %d cells beyond the limits keep the end colour" % (U.MINUS, LIM, LIM, p90, cells.difference_pp.abs().max(),
                                                                                             int((cells.difference_pp.abs() > LIM).sum()), len(cells)))
page.panel("F", X_LEFT, Y_F, "Nearest-neighbour voting, by input of the expression baseline")
X_MAP = X_LEFT + 27.0 + 20.0
W_MAP = (fs.WIDTH_MM - U.MARG - X_MAP - 2 * 3.0) / 3
f_top = Y_F + F_HEAD
page.text(X_LEFT, Y_F + 6.2, "Expression input", fontsize=fs.FS["label"])
for ri, fr in enumerate(FROWS):
    top = f_top + ri * (MAP_ROWS * CELL_H + ROW_GAP)
    page.text(X_LEFT, top + 0.5, "\n".join(fr["lines"]), fontsize=fs.FS["label"], linespacing=1.15)
    page.text(X_LEFT, top + 0.5 + 2 * 2.75 + 0.5, fr["enc"], fontsize=fs.FS["annot"], color=fs.NEUTRAL["axis"])
    for ci, c in enumerate(COH):
        ax = page.ax(X_MAP + ci * (W_MAP + 3.0), top, W_MAP, MAP_ROWS * CELL_H)
        if ri == 0:
            H.strip(page, ax, c, right=H.donors(c))
        for _, r in alone[(alone.row == ri) & (alone.cohort == c)].iterrows():
            ax.add_patch(Rectangle((XPOS[r.kx] - 0.5, Y_ALONE - 0.5), 1, 1, facecolor=fs.NEUTRAL["band"], edgecolor=fs.NEUTRAL["grid"], lw=0.4))
            ax.text(XPOS[r.kx], Y_ALONE, "%.1f" % r.expression_alone_macro_recall_pct, ha="center", va="center_baseline", fontsize=fs.FS["annot"], color=INK)
        for _, r in cells[(cells.row == ri) & (cells.cohort == c)].iterrows():
            rgba = cmap(norm(r.difference_pp))
            ax.add_patch(Rectangle((XPOS[r.kx] - 0.5, r.j - 0.5), 1, 1, facecolor=rgba if r.interval_excludes_0 else "white", edgecolor=fs.NEUTRAL["grid"], lw=0.4))
            ax.text(XPOS[r.kx], r.j, U.signed(r.difference_pp), ha="center", va="center_baseline", fontsize=fs.FS["annot"],
                    color=H.text_color_on(rgba) if r.interval_excludes_0 else GREY)
        ax.set_xlim(-0.5, 5.75); ax.set_ylim(3.5, Y_ALONE - 0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_yticks([Y_ALONE, 0, 1, 2, 3]); ax.set_yticklabels((["Expression alone [%]"] + [fs.REP_SHORT[e] for e in ENC]) if ci == 0 else [])
        ax.set_xticks(XPOS); ax.set_xticklabels(["k = 5", "15", "50", "k = 5", "15", "50"] if ri == 2 else [])
        if ri == 2:
            for xc, txt in ((1.0, "majority vote"), (4.25, "class-balanced vote")):
                ax.annotate(txt, xy=(xc, 3.5), xytext=(0, -9.5), textcoords="offset points", ha="center", va="top", fontsize=fs.FS["tick"], color=fs.NEUTRAL["axis"])
src.rows["F"] = cells.drop(columns=["row", "j", "kx"]).to_dict("records")
src.rows["F_expression_alone"] = alone.drop(columns=["row", "kx"]).to_dict("records")
# colour bar in the title line
X_CB, W_CB = 143.0, 22.0
cb = page.ax(X_CB, Y_F + 0.7, W_CB, 1.6)
cb.imshow(np.linspace(-LIM, LIM, 256)[None, :], cmap=cmap, norm=norm, aspect="auto", extent=(-LIM, LIM, 0, 1))
cb.set_yticks([]); cb.set_xticks([]); [sp.set_linewidth(0.3) for sp in cb.spines.values()]
for sp in ("top", "right"):
    cb.spines[sp].set_visible(True)
page.text(X_CB - 1.0, Y_F + 0.45, "≤ " + U.signed(-LIM, 0), fontsize=fs.FS["tick"], ha="right")
page.text(X_CB + W_CB + 1.0, Y_F + 0.45, "≥ " + U.signed(LIM, 0), fontsize=fs.FS["tick"], ha="left")
page.text(X_CB - 9.5, Y_F + 0.45, "Difference [percentage points]", fontsize=fs.FS["label"], ha="right")
page.text(X_CB + W_CB + 7.3, Y_F + 2.95, "white cell: 95% interval includes 0", fontsize=fs.FS["tick"], ha="right", color=fs.NEUTRAL["axis"])

# ---- F checks and readable summary
for ri, fr in enumerate(FROWS):
    sub = cells[cells.row == ri]
    st = np.where(~sub.interval_excludes_0, "includes 0", np.where(sub.difference_pp > 0, "encoder higher", "encoder lower"))
    ck.info("F row %d (%s): %s; range %s to %s" % (ri + 1, fr["key"], pd.Series(st).value_counts().to_dict(), U.signed(sub.difference_pp.min()), U.signed(sub.difference_pp.max())))
    lv = alone[(alone.row == ri) & (alone.k == 15) & (alone.vote == "majority")].set_index("cohort").expression_alone_macro_recall_pct
    ck.info("F row %d expression alone, kNN k = 15 majority vote: " % (ri + 1) + ", ".join("%s %.1f" % (c, lv[c]) for c in COH))
    la = alone[alone.row == ri]
    ck.info("F row %d expression alone over the six settings: " % (ri + 1) + ", ".join("%s %.1f to %.1f" % (c, la[la.cohort == c].expression_alone_macro_recall_pct.min(),
                                                                                                       la[la.cohort == c].expression_alone_macro_recall_pct.max()) for c in COH))
    for e in ("geneformer", "scgpt"):
        s2 = sub[sub.encoder == e]
        ck.info("F row %d %s: higher with interval excluding 0 in %d of %d cells (%s)" % (ri + 1, e, int(((s2.difference_pp > 0) & s2.interval_excludes_0).sum()), len(s2),
                ", ".join("%s %d" % (c, int(((s2.cohort == c) & (s2.difference_pp > 0) & s2.interval_excludes_0).sum())) for c in COH)))
r3 = cells[(cells.row == 2) & cells.encoder.isin(["geneformer", "scgpt"])]
ck.same("F row 3: Geneformer and scGPT lower than the 5,000-gene PC baseline with interval excluding 0 (of 36 cells)", int(((r3.difference_pp < 0) & r3.interval_excludes_0).sum()), 36)
e15 = rc[(rc.right == "expression") & (rc.variant == "knn-std__15__uniform")].set_index(["cohort", "left"]).estimate
f15 = cells[(cells.row == 0) & (cells.k == 15) & (cells.vote == "majority")].set_index(["cohort", "encoder"]).difference_pp
ck.num("E kNN column equals F row 1, k = 15, majority vote", float((100 * e15 - f15.reindex(e15.index)).abs().max()), 0, 1e-9)

# ================================================================ save
U.qa(page, ck)
os.makedirs(H.FIG + "/final", exist_ok=True)
H.report_page(page.fig, H.FIG + "/final/Figure6", strict=False)   # figstyle2 page: the figstyle3 audit is reported, not enforced
for p, n in src.write():
    print("source data", os.path.basename(p), n, "rows")
bad = ck.finish(H.FIG + "/logs/fig6_final_checks.txt")
print("saved final/Figure6.{pdf,png}; mismatches:", bad)
