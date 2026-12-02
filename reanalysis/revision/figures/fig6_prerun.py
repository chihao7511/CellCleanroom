"""Figure 6 (pre-run draft): gene coverage, representation and classifier readout.

Every plotted number is read from a result table; nothing is typed in. Tables in fractions are converted to percent.
Run on the server:  python -B scripts/fig6_prerun.py   (after scripts/derive_skin_layer_per_donor.py)
Output: prerun/Figure6_prerun.{pdf,png}, logs/fig6_prerun_numbers.txt
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs

fs.apply()
FIG = os.path.dirname(HERE)
R = os.path.dirname(FIG)                         # .../revision
R0 = os.path.dirname(R)                          # .../as_revision_20261102
E1 = R + "/E1_scale_readout/results/tables/"
E1B = R + "/E1b_expression_r5000ps/results/tables/"
E2 = R + "/E2_expression_factorial/results/"
E2B = R + "/E2b_embedding_pcs/results/"
DL = R + "/D_lung_encoders/results/tables/"
DER = FIG + "/derived/"
ENC = ["geneformer", "scgpt", "uce4", "uce33"]
MR = "equal_donor_macro_recall"
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.append(s)


def rd(p, **k):
    return pd.read_csv(p, sep="\t", **k)


rng = np.random.default_rng(20261129)
H = 215 * fs.MM
fig = plt.figure(figsize=(fs.FULL_WIDTH, H), layout="constrained")
fig.get_layout_engine().set(rect=(0, 0, 0.972, 1), w_pad=1.2 / 72, h_pad=2.5 / 72, wspace=0.015, hspace=0.035)
gs = fig.add_gridspec(4, 1, height_ratios=[45, 47, 54, 52])
letters = {}

# ================================================================ A: count shares per cell
MODELS = [("geneformer_v1", "Geneformer", "geneformer"), ("scgpt_cp", "scGPT", "scgpt"), ("uce", "UCE\n(both depths)", "uce33")]
cov = rd(E2 + "tables/coverage_long.tsv")
cov = cov[cov.stratum == "all cells"]
gsAB = gs[0].subgridspec(1, 2, width_ratios=[3, 1.3])
gsA = gsAB[0].subgridspec(2, 3, height_ratios=[1, 0.07], hspace=0.0)
axA = []
say("A: median share of counts per cell, % (coverage_long.tsv; per-cell files retention_*.tsv.gz)")
for i, c in enumerate(fs.COHORTS):
    ax = fig.add_subplot(gsA[0, i], sharey=axA[0] if axA else None); axA.append(ax)
    ncell = None
    for j, (mod, mlab, rep) in enumerate(MODELS):
        d = rd(E2 + "coverage/retention_%s_%s.tsv.gz" % (mod, c), usecols=["vocab_count_share", "input_count_share"])
        ncell = len(d)
        col = fs.REP_COLOR[rep]
        for side, q, alpha in [(-1, "vocab_count_share", 0.0), (1, "input_count_share", 0.85)]:
            v = 100 * d[q].values
            parts = ax.violinplot([v], positions=[j], widths=0.86, showextrema=False, points=200)
            b = parts["bodies"][0]
            verts = b.get_paths()[0].vertices
            verts[:, 0] = np.clip(verts[:, 0], j if side > 0 else -np.inf, j if side < 0 else np.inf)
            b.set_facecolor(to_rgba(col, alpha)); b.set_edgecolor(col); b.set_linewidth(0.6); b.set_alpha(None)
            sub = rng.choice(v, size=150, replace=False)
            ax.scatter(j + side * rng.uniform(0.03, 0.2, len(sub)), sub, s=0.8, color="black", alpha=0.25, linewidths=0, zorder=3, rasterized=True)
            med = cov[(cov.cohort == c) & (cov.model == mod) & (cov.metric == q)].iloc[0]
            assert int(med.cells) == ncell and abs(med["median"] * 100 - np.median(v)) < 1e-6
            ax.plot([j + side * 0.02, j + side * 0.3], [100 * med["median"]] * 2, color="black", lw=1.0, zorder=4)
            say("  %-5s %-13s %-18s median %.1f (2.5-97.5 pct %.1f-%.1f), n = %d cells" % (c, mod, q, 100 * med["median"], 100 * med.p2_5, 100 * med.p97_5, ncell))
    ax.set_xticks(range(3)); ax.set_xticklabels([m[1] for m in MODELS])
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 102)
    ax.set_title("%s (n = %s cells)" % (fs.COHORT_LABEL[c], format(ncell, ",")))
    if i:
        ax.tick_params(labelleft=False)
axA[0].set_ylabel("Share of a cell's counts [%]")
hA = [Patch(fc="white", ec="#555555", lw=0.6, label="left half, open: counts in the model vocabulary"),
      Patch(fc=to_rgba("#555555", 0.85), ec="#555555", lw=0.6, label="right half, filled: counts in the model input"),
      Line2D([], [], color="black", lw=1.0, label="median"),
      Line2D([], [], marker="o", ls="", ms=1.5, color="black", alpha=0.4, label="150 random cells")]
axAl = fig.add_subplot(gsA[1, :]); axAl.axis("off")
axAl.legend(handles=hA, loc="center", fontsize=5.5, ncol=4, handlelength=1.2, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
letters["A"] = axA[0]

# ================================================================ B: expression baseline restricted to each vocabulary
rs = rd(E2 + "tables/restriction_long.tsv")
rs = rs[(rs.level_role == "fine (primary)") & (rs.endpoint == "macro_recall") & (rs.denominators == "restricted")]
ro = rd(E1B + "readout_long.tsv")
ro = ro[(ro.variant == "lr__gate") & (ro.scope == "all_query") & (ro.endpoint == MR) & (ro.representation == "expression")].set_index("cohort")
VOC = [("geneformer_v1", "geneformer", "Geneformer vocabulary"), ("scgpt_cp", "scgpt", "scGPT vocabulary"),
       ("uce", "uce33", "UCE vocabulary"), ("all_four", None, "genes accepted by all")]
axBp = fig.add_subplot(gsAB[1])
say("\nB: published expression baseline restricted to each vocabulary (restriction_long.tsv, fine, macro recall, primary variant)")
xt = []
for ci, c in enumerate(fs.COHORTS):
    x0 = ci * 6
    u = ro.loc[c]
    assert abs(u.estimate - rs[rs.cohort == c].unrestricted_published.iloc[0]) < 1e-12
    axBp.plot([x0 - 0.4, x0 + 4.4], [100 * u.estimate] * 2, color=fs.REP_COLOR["expression"], lw=0.5, ls="--", zorder=1)
    axBp.errorbar(x0, 100 * u.estimate, yerr=[[100 * (u.estimate - u.ci_low)], [100 * (u.ci_high - u.estimate)]], fmt="o", ms=3.2,
                  color=fs.REP_COLOR["expression"], elinewidth=0.8)
    for vi, (voc, rep, vlab) in enumerate(VOC):
        r = rs[(rs.cohort == c) & (rs.vocabulary == voc)].iloc[0]
        col = fs.REP_COLOR[rep] if rep else fs.REP_COLOR["expression"]
        axBp.errorbar(x0 + 1 + vi, 100 * r.estimate, yerr=[[100 * (r.estimate - r.ci_low)], [100 * (r.ci_high - r.estimate)]], fmt="s", ms=3.0,
                      mfc=col if rep else "white", mec=col, mew=0.7, ecolor=col, elinewidth=0.8)
        axBp.text(x0 + 1 + vi, 100 * r.ci_high + 0.5, "%+.1f" % (100 * r.change_from_unrestricted), rotation=90, ha="center", va="bottom", fontsize=5.5)
        say("  %-5s %-13s genes kept %d: %.2f, change %+.2f [%+.2f, %+.2f]" % (c, voc, r.genes_in_universe, 100 * r.estimate, 100 * r.change_from_unrestricted,
                                                                             100 * r.change_ci_low, 100 * r.change_ci_high))
    xt.append(x0 + 2)
axBp.set_xticks(xt); axBp.set_xticklabels(["%s\n(n = %d)" % (fs.COHORT_LABEL[c], ro.loc[c].test_donors) for c in fs.COHORTS])
axBp.set_xlabel("Cohort [n = test donors]")
axBp.tick_params(axis="x", length=0)
axBp.set_ylabel("Macro recall [%]")
axBp.set_title("Expression, restricted genes")
yl = axBp.get_ylim(); axBp.set_ylim(yl[0] - 1.5, yl[1] + 5.5)
hB = [Line2D([], [], marker="o", ls="--", lw=0.5, ms=3.2, color=fs.REP_COLOR["expression"], label="all genes (published)")] + \
     [Line2D([], [], marker="s", ls="", ms=3.0, mfc=(fs.REP_COLOR[rep] if rep else "white"), mec=(fs.REP_COLOR[rep] if rep else fs.REP_COLOR["expression"]),
             label=vlab) for _, rep, vlab in VOC]
axBp.legend(handles=hB, loc="upper left", fontsize=5.5, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)
letters["B"] = axBp

# ================================================================ C: Geneformer final vs penultimate layer
gsCD = gs[1].subgridspec(1, 2, width_ratios=[1.0, 2.25])
gsC = gsCD[0].subgridspec(1, 3)
b = pd.read_csv(R0 + "/hiha_layer_paired_contrast_v1/run01/DONOR_COMPONENTS.csv")
b = b[b.level == "AIFI_L3"][["donor_id", "final_recall", "penultimate_recall"]]
s = rd(DER + "skin_layer_per_donor.tsv")[["donor_id", "final_recall", "penultimate_recall"]]
l = rd(DL + "per_donor_scores.tsv")
l = l[(l.split == "donor") & (l.label_column == "fine_label") if "label_column" in l else (l.split == "donor") & l.label_level.str.startswith("fine")]
l = l.pivot(index="donor_id", columns="representation", values="macro_recall_all_query").reset_index().rename(
    columns={"geneformer": "final_recall", "geneformer_secondary": "penultimate_recall"})[["donor_id", "final_recall", "penultimate_recall"]]
LAY = {"blood": b, "skin": s, "lung": l}
axC = []
say("\nC: Geneformer final vs penultimate layer, per-donor macro recall, %")
colG = fs.REP_COLOR["geneformer"]
for i, c in enumerate(fs.COHORTS):
    ax = fig.add_subplot(gsC[i], sharey=axC[0] if axC else None); axC.append(ax)
    d = LAY[c]
    f, p = 100 * d.final_recall.values, 100 * d.penultimate_recall.values
    jit = rng.uniform(-0.07, 0.07, len(d))
    for a_, b_, j_ in zip(f, p, jit):
        ax.plot([0 + j_, 1 + j_], [a_, b_], color=colG, lw=0.35, alpha=0.35, zorder=1)
    ax.scatter(0 + jit, f, s=3.5, color=colG, linewidths=0, alpha=0.8, zorder=2)
    ax.scatter(1 + jit, p, s=3.5, facecolors="white", edgecolors=colG, linewidths=0.5, zorder=2)
    ax.plot([0, 1], [f.mean(), p.mean()], "-o", color="black", ms=3.2, lw=1.1, mfc="white", mew=0.8, zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Final", "Penult."])
    ax.set_xlim(-0.45, 1.45)
    ax.set_title("%s\n(n = %d)" % (fs.COHORT_LABEL[c], len(d)))
    if i:
        ax.tick_params(labelleft=False)
    say("  %-5s n = %d donors: final %.2f, penultimate %.2f, mean paired difference %+.2f; donors with penultimate higher %d"
        % (c, len(d), f.mean(), p.mean(), (p - f).mean(), int((p > f).sum())))
axC[0].set_ylabel("Macro recall per donor [%]")
axC[1].set_xlabel("Geneformer layer [n = donors]")
letters["C"] = axC[0]

# ================================================================ D: full features vs 50 PCs
gsD = gsCD[1].subgridspec(1, 3)
PAIRS = [("e2:log1p_cp10k-R1000-G", "e2:log1p_cp10k-R1000-Ps", "expression", "Expr. 1,000 genes"),
         ("e2:log1p_cp10k-R5000-G", "e2:log1p_cp10k-R5000-Ps", "expression_r5000ps", "Expr. 5,000 genes")] + \
        [("stored:%s" % e, "pc:%s" % e, e, fs.REP_LABEL[e]) for e in ENC]
axD = []
say("\nD: all features vs 50 PCs, equal-donor macro recall, % (e2b_per_donor_<cohort>.tsv; intervals in e2b_contrasts_<cohort>.tsv)")
for i, c in enumerate(fs.COHORTS):
    ax = fig.add_subplot(gsD[i], sharey=axD[0] if axD else None); axD.append(ax)
    d = rd(E2B + "e2b_per_donor_%s.tsv" % c, index_col=0)
    ctr = rd(E2B + "e2b_contrasts_%s.tsv" % c)
    for j, (cf, cp, rep, lab) in enumerate(PAIRS):
        f, p = 100 * d[cf + ":macro_recall"].values, 100 * d[cp + ":macro_recall"].values
        col = fs.REP_COLOR[rep]
        xa, xb = j - 0.22, j + 0.22
        for a_, b_ in zip(f, p):
            ax.plot([xa, xb], [a_, b_], color=col, lw=0.3, alpha=0.22, zorder=1)
        ax.scatter(np.full(len(f), xa), f, s=2.0, color=col, linewidths=0, alpha=0.45, zorder=2)
        ax.scatter(np.full(len(p), xb), p, s=2.0, color=col, linewidths=0, alpha=0.45, zorder=2)
        ax.plot([xa, xb], [f.mean(), p.mean()], "-", color="black", lw=1.0, zorder=4)
        ax.plot([xa], [f.mean()], "o", ms=3.2, mfc=col, mec="black", mew=0.6, zorder=5)
        ax.plot([xb], [p.mean()], "o", ms=3.2, mfc="white", mec="black", mew=0.8, zorder=5)
        if rep in ENC:
            r = ctr[(ctr.endpoint == "macro_recall") & (ctr.arm == rep + "_Ps") & (ctr.reference == rep + "_full")].iloc[0]
            assert abs(r.arm_value - p.mean()) < 1e-6 and abs(r.reference_value - f.mean()) < 1e-6
            say("  %-5s %-10s all %.2f -> 50 PCs %.2f, difference %+.2f [%+.2f, %+.2f]" % (c, rep, f.mean(), p.mean(), r.difference, r.ci_low, r.ci_high))
        else:
            say("  %-5s %-18s all %.2f -> 50 PCs %.2f, difference %+.2f (no stored interval in E2b tables)" % (c, lab.replace("\n", " "), f.mean(), p.mean(), p.mean() - f.mean()))
    ax.set_xticks(range(len(PAIRS))); ax.set_xticklabels([x[3] for x in PAIRS], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(PAIRS) - 0.4)
    ax.set_title("%s (n = %d donors)" % (fs.COHORT_LABEL[c], len(d)))
    if i:
        ax.tick_params(labelleft=False)
axD[0].set_ylabel("Macro recall per donor [%]")
hD = [Line2D([], [], marker="o", ls="", ms=3.2, mfc="#777777", mec="black", mew=0.6, label="all features"),
      Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec="black", mew=0.8, label="50 PCs")]
axD[2].legend(handles=hD, loc="lower left", fontsize=5.5, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25, ncol=2, columnspacing=0.8)
letters["D"] = axD[0]

# ================================================================ E: readouts
rc1 = rd(E1 + "readout_contrasts_long.tsv")
rc1 = rc1[(rc1.scope == "all_query") & (rc1.endpoint == MR)].rename(columns={"representation": "left"}).assign(right="expression")
rc2 = rd(E1B + "readout_contrasts_long.tsv")
rc2 = rc2[(rc2.scope == "all_query") & (rc2.endpoint == MR) & (rc2.right == "expression_r5000ps") & rc2.left.isin(ENC)]
keep = ["cohort", "variant", "left", "right", "estimate", "ci_low", "ci_high", "status", "test_donors"]
rc = pd.concat([rc1[keep], rc2[keep]], ignore_index=True)
READ = {"expression": [("lr__gate", "Logistic\nregression"), ("mlp__0", "MLP"), ("knn-std__15__uniform", "kNN\n(k = 15)")],
        "expression_r5000ps": [("lr__gate", "Logistic\nregression"), ("mlp__0", "MLP"), ("knn-pcstd__15__uniform", "kNN\n(k = 15)")]}
ROWS = [("expression", "minus published\nexpression"), ("expression_r5000ps", "minus 5,000-gene\n50-PC expression")]
gsE = gs[2].subgridspec(2, 3)
axE = {}
say("\nE: encoder minus expression under the same readout, percentage points")
for ri, (base, rlab) in enumerate(ROWS):
    first = None
    for i, c in enumerate(fs.COHORTS):
        ax = fig.add_subplot(gsE[ri, i], sharey=first); first = first or ax; axE[(ri, i)] = ax
        for k, (var, vlab) in enumerate(READ[base]):
            for j, e in enumerate(ENC):
                r = rc[(rc.cohort == c) & (rc.variant == var) & (rc.left == e) & (rc.right == base)].iloc[0]
                ax.errorbar(k + (j - 1.5) * 0.17, 100 * r.estimate, yerr=[[100 * (r.estimate - r.ci_low)], [100 * (r.ci_high - r.estimate)]], fmt="o", ms=3.0,
                            color=fs.REP_COLOR[e], elinewidth=0.8)
            g = rc[(rc.cohort == c) & (rc.variant == var) & (rc.right == base)].set_index("left").reindex(ENC)
            say("  vs %-18s %-5s %-22s " % (base, c, var) + "  ".join("%s %+.1f [%+.1f, %+.1f]" % (e, 100 * x.estimate, 100 * x.ci_low, 100 * x.ci_high) for e, x in g.iterrows()))
        ax.axhline(0, color="#888888", lw=0.5, zorder=0)
        ax.set_xticks(range(3)); ax.set_xticklabels([v[1] for v in READ[base]] if ri == 1 else [])
        ax.set_xlim(-0.55, 2.55)
        if ri == 0:
            ax.set_title("%s (n = %d donors)" % (fs.COHORT_LABEL[c], r.test_donors))
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Difference\n[percentage points]")
    axE[(ri, 2)].text(1.04, 0.5, rlab, transform=axE[(ri, 2)].transAxes, rotation=270, va="center", ha="left", fontsize=6, linespacing=1.0)
axE[(1, 1)].set_xlabel("Classifier on the frozen representation")
letters["E"] = axE[(0, 0)]

# ================================================================ F: kNN settings
KN = {"expression": "knn-std__%d__%s", "expression_r5000ps": "knn-pcstd__%d__%s"}
SETT = [(5, "uniform"), (15, "uniform"), (50, "uniform"), (5, "balanced"), (15, "balanced"), (50, "balanced")]
gsF = gs[3].subgridspec(2, 3)
mats = {}
for base, _ in ROWS:
    for c in fs.COHORTS:
        M = np.zeros((4, 6)); S = np.empty((4, 6), dtype=object)
        for j, e in enumerate(ENC):
            for k, (kk, vote) in enumerate(SETT):
                r = rc[(rc.cohort == c) & (rc.variant == KN[base] % (kk, vote)) & (rc.left == e) & (rc.right == base)].iloc[0]
                M[j, k] = 100 * r.estimate; S[j, k] = r.status
        mats[(base, c)] = (M, S)
vmax = float(np.ceil(max(np.abs(m).max() for m, _ in mats.values())))
axF = {}
say("\nF: kNN on standardized inputs, encoder minus expression, percentage points (* = interval excludes 0); colour range +/-%.0f" % vmax)
for ri, (base, rlab) in enumerate(ROWS):
    for i, c in enumerate(fs.COHORTS):
        ax = fig.add_subplot(gsF[ri, i]); axF[(ri, i)] = ax
        M, S = mats[(base, c)]
        im = ax.imshow(M, cmap=fs.DIV_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
        for j in range(4):
            for k in range(6):
                ns = S[j, k] == "not_distinguishable"
                ax.text(k, j, ("(%+.1f)" if ns else "%+.1f") % M[j, k], ha="center", va="center", fontsize=6,
                        color="white" if abs(M[j, k]) > 0.6 * vmax else "black", fontstyle="italic" if ns else "normal")
            say("  vs %-18s %-5s %-10s " % (base, c, ENC[j]) + "  ".join("k%d-%s %+.1f%s" % (kk, vote[:3], M[j, k], "" if S[j, k] == "not_distinguishable" else "*")
                                                                     for k, (kk, vote) in enumerate(SETT)))
        ax.axvline(2.5, color="white", lw=2)
        ax.set_xticks(range(6)); ax.set_xticklabels([str(kk) for kk, _ in SETT] if ri == 1 else [])
        ax.set_yticks(range(4)); ax.set_yticklabels([fs.REP_LABEL[e] for e in ENC] if i == 0 else [])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("%s, %s" % (fs.COHORT_LABEL[c], rlab.replace("\n", " ")), fontsize=6.5)
        if ri == 1:
            ax.set_xlabel("Neighbours k [n]", labelpad=9.5)
            for xf, txt in [(0.25, "majority vote"), (0.75, "class-balanced vote")]:
                ax.annotate(txt, xy=(xf, 0), xycoords="axes fraction", xytext=(0, -10.5), textcoords="offset points", ha="center", va="top", fontsize=6)
cb = fig.colorbar(im, ax=[axF[k] for k in axF], shrink=0.85, aspect=22, pad=0.012)
cb.set_label("Encoder minus expression,\nmacro recall [percentage points]", fontsize=6.5)
cb.outline.set_linewidth(0.4)
letters["F"] = axF[(0, 0)]

# ---- shared colour legend
hl = [Line2D([], [], marker="o", ls="", ms=3.5, color=fs.REP_COLOR[r], label=fs.REP_LABEL[r]) for r in fs.REPS]
fig.legend(handles=hl, loc="outside upper center", ncol=6, columnspacing=1.2, handletextpad=0.2, fontsize=6.5)

fig.draw_without_rendering()
rdr = fig.canvas.get_renderer()
for L, ax in letters.items():
    bb, ab = ax.get_tightbbox(rdr), ax.get_window_extent(rdr)
    lw_px = 9 * 0.72 * fig.dpi / 72
    fs.panel_label(ax, L, dx=(bb.x0 - ab.x0 + lw_px) / ab.width, dy=1.03)

os.makedirs(FIG + "/prerun", exist_ok=True); os.makedirs(FIG + "/logs", exist_ok=True)
fs.save(fig, FIG + "/prerun/Figure6_prerun")
open(FIG + "/logs/fig6_prerun_numbers.txt", "w").write("\n".join(LOG) + "\n")
print("saved", FIG + "/prerun/Figure6_prerun.{pdf,png}")
