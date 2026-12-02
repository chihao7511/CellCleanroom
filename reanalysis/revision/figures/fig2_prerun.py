#!/usr/bin/env python
"""Figure 2 pre-run: validation of public-record matching and thresholds (R1.3, R2.1).

Feasibility draft. Every plotted number is read from a result table; nothing is typed in.
Inputs (server): revision/A_provenance_validation/results, F_cell_level_coverage/results,
D_lung_encoders/results/provenance, figures_v1/source_old/provenance_work (old 324-pair grid).
Outputs: prerun/Figure2_prerun.{pdf,png}; derived/fig2*.tsv; logs/fig2_prerun_checks.tsv
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle  # noqa: E402

figstyle.apply()
MM = figstyle.MM
BASE = HERE.parent                      # figures_v1
CL = BASE.parent                        # revision
A = CL / "A_provenance_validation" / "results"
F = CL / "F_cell_level_coverage" / "results"
DPROV = CL / "D_lung_encoders" / "results" / "provenance" / "provenance_status.tsv"
OLD = BASE / "source_old" / "provenance_work" / "runs" / "threshold-v1-20261102T233138Z" / "outputs"
DER = BASE / "derived"; DER.mkdir(exist_ok=True)
LOG = BASE / "logs"; LOG.mkdir(exist_ok=True)
OUT = BASE / "prerun"; OUT.mkdir(exist_ok=True)

# colours: model colours from figstyle; scCello is not in the shared palette (local colour, flagged in the report)
C_UCE = figstyle.REP_COLOR["uce33"]
C_GF = figstyle.REP_COLOR["geneformer"]
C_SCC = "#2A9D8F"
MODEL_COLOR = {"UCE33L": C_UCE, "scCello": C_SCC, "GeneformerV1": C_GF}
MODEL_LABEL = {"UCE33L": "UCE", "scCello": "scCello", "GeneformerV1": "Geneformer"}
C_NEG = "#8C8C8C"
checks = []


def check(name, value, expected, tol=5e-4):
    ok = abs(float(value) - float(expected)) <= tol
    checks.append(dict(figure="2", item=name, value_from_file=value, overview_value=expected, agree=ok))
    return ok


# ------------------------------------------------------------------ load
dist = pd.read_csv(A / "score_distribution_plot_data.tsv", sep="\t")
met = pd.read_csv(A / "metrics_primary.tsv", sep="\t")
sweep = pd.read_csv(A / "threshold_sweep.tsv", sep="\t")
aucd = pd.read_csv(A / "auc_and_score_distributions.tsv", sep="\t")
cstat = pd.read_csv(A / "cohort_status.tsv", sep="\t")
ccov = pd.read_csv(F / "cohort_coverage.tsv", sep="\t")
dsU = pd.read_csv(F / "dataset_coverage_UCE.tsv", sep="\t")
dsS = pd.read_csv(F / "dataset_coverage_scCello.tsv", sep="\t")
study = pd.read_csv(F / "study_coverage.tsv", sep="\t")
wf = pd.read_csv(F / "waterfall_causes.tsv", sep="\t")
gapagg = pd.read_csv(F / "posthoc_study_largest_gap_component.tsv", sep="\t")
hlca = pd.read_csv(F / "hlca_study_breakdown.tsv", sep="\t")
dprov = pd.read_csv(DPROV, sep="\t")
pc = pd.read_csv(OLD / "pair_calls.csv")

# the plotted per-study score is the highest pair similarity among pairs that meet the matcher's specific-evidence requirement, else 0
_k = ["model", "condition", "view", "query_unit"]
_ps = pd.read_csv(A / "pair_scores.tsv.gz", sep="\t", usecols=_k + ["fuzzy_score_unrounded", "specific_evidence"])
_ms = _ps[_ps.specific_evidence == 1].groupby(_k).fuzzy_score_unrounded.max().rename("ms").reset_index()
_m = dist.merge(_ms, left_on=["model", "condition", "view", "unit_id"], right_on=_k, how="left")
check("panel A: max |plotted score - best pair score with specific evidence (pair_scores.tsv.gz)|",
      round(float((_m.ms.fillna(0) - _m.score_ids_masked).abs().max()), 6), 0.0)
del _ps
orig = sweep[sweep.is_original_setting == 1][["possible_threshold", "likely_threshold"]].drop_duplicates()
assert len(orig) == 1
T_POS, T_LIK = float(orig.possible_threshold.iloc[0]), float(orig.likely_threshold.iloc[0])
masked = aucd[aucd.identifier_setting == "ids_masked"]
NEG_MAX = float(aucd.neg_score_max.max())
TITLE_ONLY = float(masked[(masked.model == "UCE33L") & (masked["view"] == "PUB") &
                          (masked.disclosure_condition == "AS_PUBLISHED")].pos_score_max.iloc[0])
NOID_MAX = float(masked.pos_score_max.max())
check("highest score of any later (negative) study", round(NEG_MAX, 3), 0.503)
check("title-only score (UCE, publication, as published: max positive)", round(TITLE_ONLY, 3), 0.565)
check("highest score without shared identifier (ids masked)", round(NOID_MAX, 3), 0.714)
check("possible threshold", T_POS, 0.52); check("likely threshold", T_LIK, 0.78)

fig = plt.figure(figsize=(figstyle.FULL_WIDTH, 221 * MM))
_outer = fig.add_gridspec(7, 1, height_ratios=[26, 14, 44, 17, 42, 29, 45], hspace=0.0,
                          left=0.065, right=0.985, top=0.957, bottom=0.012)
outer = [_outer[0], _outer[2], _outer[4], _outer[6]]      # rows 1, 3, 5 are spacers for labels and legends

# ------------------------------------------------------------------ A: score distributions
FACETS = [("UCE33L", "PUB", "AS_PUBLISHED", "UCE\npublication record,\ninventory as published"),
          ("UCE33L", "PUB", "REGISTRY_RESOLVED", "UCE\npublication record,\ninventory after lookup"),
          ("UCE33L", "GEO", "REGISTRY_RESOLVED", "UCE\nGEO record,\ninventory after lookup"),
          ("scCello", "PUB", "REGISTRY_RESOLVED", "scCello\npublication record,\ninventory after lookup"),
          ("scCello", "GEO", "REGISTRY_RESOLVED", "scCello\nGEO record,\ninventory after lookup"),
          ("GeneformerV1", "PUB", "AS_PUBLISHED", "Geneformer\npublication record,\ninventory as published")]
gsA = outer[0].subgridspec(1, 6, wspace=0.42)
bins = np.arange(0, 1.0001, 0.025)
for i, (m, v, c, ttl) in enumerate(FACETS):
    ax = fig.add_subplot(gsA[i])
    d = dist[(dist.model == m) & (dist["view"] == v) & (dist.condition == c)]
    pos = d[d.label == "POSITIVE"].score_ids_masked.values
    neg = d[d.label == "STRICT_NEGATIVE"].score_ids_masked.values
    hp, _ = np.histogram(pos, bins); hn, _ = np.histogram(neg, bins)
    ax.bar(bins[:-1], hp, width=0.025, align="edge", color=MODEL_COLOR[m], lw=0)
    ax.bar(bins[:-1], -hn, width=0.025, align="edge", color=C_NEG, lw=0)
    ymax = max(hp.max(), hn.max()) * 1.25
    ax.set_ylim(-ymax, ymax)
    tr = ax.get_xaxis_transform()
    ax.vlines(pos, 0.94, 1.0, transform=tr, color=MODEL_COLOR[m], lw=0.4, alpha=0.5, clip_on=False)   # rug: listed
    ax.vlines(neg, 0.0, 0.06, transform=tr, color=C_NEG, lw=0.4, alpha=0.5, clip_on=False)            # rug: later
    for t in (T_POS, T_LIK):
        ax.axvline(t, color="k", lw=0.5, ls=(0, (3, 2)))
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlim(-0.02, 1.0); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{abs(int(y))}"))
    ax.set_title(ttl, fontsize=6, linespacing=1.05)
    ax.text(0.27, 0.86, f"listed\nn = {len(pos)}", transform=ax.transAxes, ha="center", va="top", fontsize=6, color=MODEL_COLOR[m])
    ax.text(0.27, 0.14, f"later\nn = {len(neg)}", transform=ax.transAxes, ha="center", va="bottom", fontsize=6, color="#444444")
    if i == 0:
        ax.set_ylabel("Studies [count]")
        figstyle.panel_label(ax, "A", dx=-0.42, dy=1.22)
fig.text(0.525, outer[0].get_position(fig).y0 - 0.019,
         f"Best match score per study, identifiers hidden [0–1; 0 if no pair has specific evidence]; dashed lines, cutoffs {T_POS:g} and {T_LIK:g}",
         ha="center", va="top", fontsize=7)

# ------------------------------------------------------------------ B: sensitivity with intervals
gs2 = outer[1].subgridspec(1, 4, width_ratios=[97, 11, 44, 30], wspace=0.0)
gsB = gs2[0].subgridspec(1, 3, width_ratios=[43, 30, 24], wspace=0.0)
axB = fig.add_subplot(gsB[1])
ROWS = [("UCE33L", "PUB", "AS_PUBLISHED", "ids_masked", "publication, as published"),
        ("UCE33L", "PUB", "REGISTRY_RESOLVED", "ids_masked", "publication, after lookup, IDs hidden"),
        ("UCE33L", "PUB", "REGISTRY_RESOLVED", "ids_available", "publication, after lookup, IDs shown"),
        ("UCE33L", "GEO", "AS_PUBLISHED", "ids_masked", "GEO, as published"),
        ("UCE33L", "GEO", "REGISTRY_RESOLVED", "ids_masked", "GEO, after lookup"),
        ("scCello", "PUB", "AS_PUBLISHED", "ids_masked", "publication, as released (IDs only)"),
        ("scCello", "PUB", "REGISTRY_RESOLVED", "ids_masked", "publication, after lookup, IDs hidden"),
        ("scCello", "PUB", "REGISTRY_RESOLVED", "ids_available", "publication, after lookup, IDs shown"),
        ("scCello", "GEO", "REGISTRY_RESOLVED", "ids_masked", "GEO, after lookup"),
        ("GeneformerV1", "PUB", "AS_PUBLISHED", "ids_masked", "publication, as published")]
mp = met[(met.operating_point == "possible_or_better") & (met.integrative_rule == "primary")]
brows = []
for k, (m, v, c, ids, lab) in enumerate(ROWS):
    r = mp[(mp.model == m) & (mp["view"] == v) & (mp.disclosure_condition == c) & (mp.identifier_setting == ids)]
    assert len(r) == 1
    r = r.iloc[0]; y = len(ROWS) - 1 - k
    s = 100 * r.sensitivity
    degenerate = r.sens_boot_lo == r.sens_boot_hi
    if degenerate:   # bootstrap interval collapses at 0 or 100%: Wilson interval, drawn dashed
        axB.plot([100 * r.sens_wilson_lo, 100 * r.sens_wilson_hi], [y, y], color=MODEL_COLOR[m], lw=0.8, ls=(0, (2, 1.5)))
    else:
        axB.plot([100 * r.sens_boot_lo, 100 * r.sens_boot_hi], [y, y], color=MODEL_COLOR[m], lw=1.2)
    axB.plot(s, y, "o" if v == "PUB" else "s", ms=3.6, mfc=MODEL_COLOR[m] if v == "PUB" else "white", mec=MODEL_COLOR[m], mew=0.8)
    axB.text(1.06, y, f"{int(r.TP)}/{int(r.n_positive_with_view)}", transform=axB.get_yaxis_transform(), va="center", ha="left", fontsize=6)
    axB.text(1.50, y, f"{int(r.FP)}/{int(r.n_negative_with_view)}", transform=axB.get_yaxis_transform(), va="center", ha="left", fontsize=6)
    brows.append(dict(model=m, view=v, condition=c, ids=ids, TP=int(r.TP), n_pos=int(r.n_positive_with_view), sens=r.sensitivity,
                      boot_lo=r.sens_boot_lo, boot_hi=r.sens_boot_hi, wilson_lo=r.sens_wilson_lo, wilson_hi=r.sens_wilson_hi,
                      FP=int(r.FP), n_neg=int(r.n_negative_with_view), interval_drawn="wilson" if degenerate else "bootstrap"))
pd.DataFrame(brows).to_csv(DER / "fig2B_rows.tsv", sep="\t", index=False)
axB.set_yticks(range(len(ROWS)))
axB.set_yticklabels([f"{MODEL_LABEL[m]}: {lab}" for (m, v, c, ids, lab) in ROWS][::-1])
for tl, (m, *_r) in zip(axB.get_yticklabels(), ROWS[::-1]):
    tl.set_color(MODEL_COLOR[m])
axB.set_ylim(-0.6, len(ROWS) - 0.4); axB.set_xlim(-3, 103); axB.set_xticks([0, 25, 50, 75, 100])
axB.set_xlabel("Listed studies called [%]")
axB.grid(axis="x", lw=0.3, color="#DDDDDD"); axB.set_axisbelow(True)
ytop = len(ROWS) - 0.35
axB.text(1.06, ytop, "Listed\ncalled", transform=axB.get_yaxis_transform(), va="bottom", ha="left", fontsize=6)
axB.text(1.50, ytop, "Later\ncalled", transform=axB.get_yaxis_transform(), va="bottom", ha="left", fontsize=6)
axB.legend(handles=[Line2D([], [], color="k", lw=1.2, label="bootstrap 95% interval"),
                    Line2D([], [], color="k", lw=0.8, ls=(0, (2, 1.5)), label="Wilson 95% interval (0% or 100%)")],
           loc="upper left", bbox_to_anchor=(-1.47, -0.07), ncol=1, handlelength=1.8, labelspacing=0.3)
figstyle.panel_label(axB, "B", dx=-1.50, dy=1.05)
b = pd.DataFrame(brows)
r0 = b.iloc[0]
check("UCE as published: listed called", r0.TP, 79); check("UCE as published: listed total", r0.n_pos, 108)
check("UCE as published: sensitivity % (TP/n)", round(100 * r0.TP / r0.n_pos, 1), 73.1, 0.051)
check("UCE as published: bootstrap lo %", round(100 * r0.boot_lo, 1), 64.8, 0.051)
check("UCE as published: bootstrap hi %", round(100 * r0.boot_hi, 1), 81.5, 0.051)
check("UCE after lookup, IDs hidden: sensitivity %", round(100 * b.iloc[1].sens, 1), 81.5, 0.051)
check("scCello after lookup, IDs hidden: sensitivity %", round(100 * b.iloc[6].sens, 1), 80.8, 0.051)
check("Geneformer: listed called", b.iloc[9].TP, 108); check("Geneformer: listed total", b.iloc[9].n_pos, 108)
check("negatives UCE", r0.n_neg, 64); check("negatives scCello", b.iloc[6].n_neg, 78); check("negatives Geneformer", b.iloc[9].n_neg, 119)
check("false positives over all primary rows (possible or better)", int(mp.FP.sum()), 0)

# ------------------------------------------------------------------ C: threshold dependence
gsC = gs2[2].subgridspec(2, 1, height_ratios=[3.0, 1.15], hspace=0.14)
axC1 = fig.add_subplot(gsC[0]); axC2 = fig.add_subplot(gsC[1], sharex=axC1)
CURVES = [("UCE33L", "PUB", "AS_PUBLISHED", ":"), ("UCE33L", "PUB", "REGISTRY_RESOLVED", "-"), ("UCE33L", "GEO", "REGISTRY_RESOLVED", "--"),
          ("scCello", "PUB", "REGISTRY_RESOLVED", "-"), ("scCello", "GEO", "REGISTRY_RESOLVED", "--"), ("GeneformerV1", "PUB", "AS_PUBLISHED", ":")]
tgrid = np.round(np.arange(0.34, 0.8601, 0.001), 3)
maxdev = 0.0
for (m, v, c, ls) in CURVES:
    d = dist[(dist.model == m) & (dist["view"] == v) & (dist.condition == c)]
    pos = d[d.label == "POSITIVE"].score_ids_masked.values; neg = d[d.label == "STRICT_NEGATIVE"].score_ids_masked.values
    sens = np.array([(pos >= t).mean() for t in tgrid]) * 100; fpr = np.array([(neg >= t).mean() for t in tgrid]) * 100
    axC1.plot(tgrid, sens, color=MODEL_COLOR[m], ls=ls, lw=1.0)
    axC2.plot(tgrid, fpr, color=MODEL_COLOR[m], ls=ls, lw=1.0)
    sw = sweep[(sweep.model == m) & (sweep["view"] == v) & (sweep.disclosure_condition == c) & (sweep.identifier_setting == "ids_masked")]
    g = sw.groupby("possible_threshold")[["sens_possible_or_better", "fpr_possible_or_better"]].agg(["min", "max"])
    assert (g[("sens_possible_or_better", "min")] == g[("sens_possible_or_better", "max")]).all()
    gx = g.index.values
    axC1.plot(gx, 100 * g[("sens_possible_or_better", "min")].values, "o", ms=2.6, mfc="white", mec=MODEL_COLOR[m], mew=0.7)
    axC2.plot(gx, 100 * g[("fpr_possible_or_better", "min")].values, "o", ms=2.6, mfc="white", mec=MODEL_COLOR[m], mew=0.7)
    for t0, s0, f0 in zip(gx, g[("sens_possible_or_better", "min")].values, g[("fpr_possible_or_better", "min")].values):
        maxdev = max(maxdev, abs((pos >= t0).mean() - s0), abs((neg >= t0).mean() - f0))
check("panel C: max |curve from raw scores - threshold_sweep.tsv| at the 8 grid cutoffs", round(maxdev, 4), 0.0, 6e-4)
MARKS = [(NEG_MAX, f"highest score of a\nlater study ({NEG_MAX:.3f})"), (T_POS, f"cutoff for possible ({T_POS:g})"),
         (TITLE_ONLY, f"title-only match ({TITLE_ONLY:.3f})"),
         (NOID_MAX, f"highest score without\nshared identifier ({NOID_MAX:.3f})"), (T_LIK, f"cutoff for likely ({T_LIK:g})")]
for k, (x, lab) in enumerate(MARKS, start=1):
    iscut = "cutoff" in lab
    for ax in (axC1, axC2):
        ax.axvline(x, color="k" if iscut else "#777777", lw=0.5, ls=(0, (3, 2)) if iscut else "-", zorder=0)
    axC1.text(x + (-0.004 if k == 1 else 0.004 if k == 2 else 0), 1.015, str(k), transform=axC1.get_xaxis_transform(),
              ha="right" if k == 1 else "left" if k == 2 else "center", va="bottom", fontsize=6)
axC1.set_ylim(-3, 104); axC1.set_ylabel("Listed studies called [%]"); plt.setp(axC1.get_xticklabels(), visible=False)
axC2.set_ylabel("Later studies\ncalled [%]"); axC2.set_xlabel("Cutoff for a possible call [score, 0–1]")
axC2.set_ylim(-0.4, 5.2); axC2.set_yticks([0, 2, 4]); axC1.set_xlim(0.34, 0.86)
hC = [Line2D([], [], color=C_UCE, lw=1.2, label="UCE"), Line2D([], [], color=C_SCC, lw=1.2, label="scCello"),
      Line2D([], [], color=C_GF, lw=1.2, label="Geneformer"),
      Line2D([], [], color="k", lw=1, ls=":", label="publication, as published"),
      Line2D([], [], color="k", lw=1, ls="-", label="publication, after lookup"),
      Line2D([], [], color="k", lw=1, ls="--", label="GEO, after lookup"),
      Line2D([], [], color="k", lw=0, marker="o", ms=2.6, mfc="white", mew=0.7, label="tested cutoff")]
axK = fig.add_subplot(gs2[3]); axK.axis("off")
axK.legend(handles=hC, loc="upper left", bbox_to_anchor=(0.0, 1.06), handlelength=1.6, handletextpad=0.5, labelspacing=0.3, borderaxespad=0)
ykey = 0.44
for k, (x, lab) in enumerate(MARKS, start=1):
    axK.text(0.04, ykey, str(k), transform=axK.transAxes, fontsize=6, va="top", ha="left")
    axK.text(0.13, ykey, lab, transform=axK.transAxes, fontsize=6, va="top", ha="left", linespacing=1.0)
    ykey -= 0.063 * (lab.count("\n") + 1) + 0.012
figstyle.panel_label(axC1, "C", dx=-0.20, dy=1.05)

# ------------------------------------------------------------------ D: old 324-pair grid under 62 settings
gs3 = outer[2].subgridspec(1, 7, width_ratios=[57, 16, 23, 15, 44, 21, 21], wspace=0.0)
assert pc.setting.nunique() == 62 and (pc.groupby("setting").size() == 324).all()
u = pc.groupby(["original_call", "possible", "likely"]).call.agg(["nunique", "first", "size"]).reset_index()
assert (u["nunique"] == 1).all()                       # every pair of a class gets the same call at a given setting
u["n_pairs"] = u["size"]; u.drop(columns=["nunique", "size"]).rename(columns={"first": "call"}).to_csv(DER / "fig2D_grid.tsv", sep="\t", index=False)
CALL_COLOR = {"exact": "#2B2B2B", "likely": "#C8553D", "possible": "#F2B134", "unknown": "#E3E3E3"}
CALL_LABEL = {"exact": "exact (shared identifier)", "likely": "likely", "possible": "possible", "unknown": "unresolved"}
CLASSES = [("exact", "Identifier shared"), ("possible", "Metadata only"), ("unknown", "Other pairs")]
pv = sorted(pc.possible.unique()); lv = sorted(pc.likely.unique())
gsD = gs3[0].subgridspec(1, 3, wspace=0.10)
for j, (cl, ttl) in enumerate(CLASSES):
    ax = fig.add_subplot(gsD[j])
    sub = u[u.original_call == cl]
    for _, r in sub.iterrows():
        ax.add_patch(Rectangle((pv.index(r.possible) - 0.5, lv.index(r.likely) - 0.5), 1, 1, fc=CALL_COLOR[r["first"]], ec="white", lw=0.4))
    ax.add_patch(Rectangle((pv.index(T_POS) - 0.5, lv.index(T_LIK) - 0.5), 1, 1, fc="none", ec="k", lw=0.9))
    ax.set_xlim(-0.5, len(pv) - 0.5); ax.set_ylim(-0.5, len(lv) - 0.5); ax.set_aspect("auto")
    ax.set_xticks(range(len(pv))); ax.set_xticklabels([f"{x:g}" for x in pv], rotation=90)
    ax.set_yticks(range(len(lv))); ax.set_yticklabels([f"{x:g}" for x in lv] if j == 0 else [])
    ax.tick_params(length=1.5); [s.set_visible(False) for s in ax.spines.values()]
    n = int(sub["n_pairs"].iloc[0])
    ax.set_title(f"{ttl}\nn = {n} pairs", fontsize=6)
    if j == 0:
        ax.set_ylabel("Cutoff for a likely call [score]"); figstyle.panel_label(ax, "D", dx=-0.50, dy=1.10)
    if j == 1:
        ax.set_xlabel("Cutoff for a possible call [score]")
        ax.legend(handles=[Patch(fc=CALL_COLOR[k], ec="none", label=CALL_LABEL[k]) for k in ["exact", "likely", "possible", "unknown"]] +
                  [Patch(fc="none", ec="k", lw=0.9, label="original setting")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, columnspacing=0.8, handlelength=1.0, handletextpad=0.4)
nset = u[u.original_call == "possible"].groupby("first").size()
check("324-pair grid: exact pairs", int(u[u.original_call == "exact"].n_pairs.iloc[0]), 39)
check("324-pair grid: metadata-only pairs", int(u[u.original_call == "possible"].n_pairs.iloc[0]), 12)
check("324-pair grid: settings", pc.setting.nunique(), 62)
check("metadata-only pairs: settings unresolved", int(nset.get("unknown", 0)), 18)
check("metadata-only pairs: settings possible", int(nset.get("possible", 0)), 40)
check("metadata-only pairs: settings likely", int(nset.get("likely", 0)), 4)
check("exact pairs: settings with call exact", int((u[u.original_call == "exact"]["first"] == "exact").sum()), 62)
check("metadata-only pair score", round(float(pc[pc.original_call == "possible"].fuzzy_score_unrounded.max()), 3), 0.565)

# ------------------------------------------------------------------ E: dataset-level coverage
axE = fig.add_subplot(gs3[2])
rng = np.random.default_rng(20261129)
CAP = 104.0
for k, (lab, d, col) in enumerate([("UCE", dsU, C_UCE), ("scCello", dsS, C_SCC)]):
    v = 100 * d.f_release.dropna().values
    inr = v[v <= 100.0000001]; over = v[v > 100.0000001]
    vp = axE.violinplot([np.clip(v, 0, 100)], positions=[k], widths=0.82, showextrema=False, bw_method=0.15)
    for body in vp["bodies"]:
        body.set_facecolor(col); body.set_alpha(0.22); body.set_edgecolor(col); body.set_linewidth(0.5)
    axE.scatter(k + rng.uniform(-0.27, 0.27, len(inr)), inr, s=2.2, color=col, alpha=0.55, lw=0, zorder=3)
    axE.scatter(k + rng.uniform(-0.2, 0.2, len(over)), np.full(len(over), CAP), s=9, marker="^", fc="white", ec=col, lw=0.6, zorder=4, clip_on=False)
    axE.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color="k", lw=1.0, zorder=5)
    check(f"dataset coverage median % ({lab})", round(float(np.median(v)), 1), 100.0 if lab == "UCE" else 82.8, 0.051)
    checks.append(dict(figure="2", item=f"panel E n datasets / n above 100% ({lab})", value_from_file=f"{len(v)} / {len(over)}", overview_value="", agree=""))
axE.set_xticks([0, 1]); axE.set_xticklabels([f"UCE\nn = {dsU.f_release.notna().sum()}", f"scCello\nn = {dsS.f_release.notna().sum()}"])
axE.set_ylim(-2, 106); axE.set_xlim(-0.6, 1.6); axE.set_yticks([0, 25, 50, 75, 100])
axE.set_ylabel("Deposited rows of the dataset\nin the corpus [%]")
axE.legend(handles=[Line2D([], [], color="k", lw=1.0, label="median"),
                    Line2D([], [], color="k", lw=0, marker="^", ms=3.5, mfc="white", mew=0.6, label="above 100%")],
           loc="upper center", bbox_to_anchor=(0.40, -0.22), ncol=1, handlelength=1.2, labelspacing=0.3)
axE.set_title("Listed datasets", fontsize=7)
figstyle.panel_label(axE, "E", dx=-0.50, dy=1.10)

# ------------------------------------------------------------------ F: study-level coverage, sorted, coloured by largest gap
def gap_component(r):
    num, Da, Dp = int(r.numerator_cells), int(r.D_all), int(r.D_prim)
    comp = {"non_primary_rows": Da - Dp}
    if r.model == "scCello":
        De = int(r.D_E2); comp["non_10x_primary_rows"] = Dp - De; comp["residual_after_released_code_filter"] = De - num
    else:
        comp["residual_after_primary_filter"] = Dp - num
    return "none" if Da == num else max(comp, key=lambda x: comp[x])     # same rule as F/scripts/06_posthoc.py


study["largest_gap_component"] = study.apply(gap_component, axis=1)
study[["model", "family_id", "F_all", "class_F_all", "numerator_cells", "D_all", "D_prim", "D_E2", "largest_gap_component"]].to_csv(
    DER / "fig2F_study_gap_component.tsv", sep="\t", index=False)
mine = study.groupby(["model", "class_F_all", "largest_gap_component"]).size()
ref = gapagg.assign(k=gapagg.largest_gap_component.str.replace(r" \[.*\]$", "", regex=True).str.replace(r"^none.*", "none", regex=True)
                    ).groupby(["model", "class_F_all", "k"]).n_studies.sum()
check("panel F: per-study gap component reproduces posthoc_study_largest_gap_component.tsv (1 = identical)",
      int(mine.sort_index().to_dict() == ref.sort_index().to_dict()), 1)
GAP_COLOR = {"none": "#3A3A3A", "non_primary_rows": "#6BAED6", "non_10x_primary_rows": "#B07AA1",
             "residual_after_released_code_filter": "#E07B39", "residual_after_primary_filter": "#E07B39"}
GAP_LABEL = [("none", "none (corpus equals deposited rows)"), ("non_primary_rows", "non-primary (duplicate) rows"),
             ("non_10x_primary_rows", "primary rows from other assays"),
             ("residual_after_released_code_filter", "remainder after documented filters")]
gsF = gs3[4].subgridspec(2, 1, hspace=0.55)
for k, (m, lab) in enumerate([("UCE33L", "UCE"), ("scCello", "scCello")]):
    ax = fig.add_subplot(gsF[k])
    s = study[study.model == m].sort_values("F_all", ascending=False).reset_index(drop=True)
    ax.bar(np.arange(len(s)), 100 * s.F_all, width=1.0, color=[GAP_COLOR[c] for c in s.largest_gap_component], lw=0)
    ax.axhline(50, color="k", lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(-1, len(s)); ax.set_ylim(0, 102); ax.set_yticks([0, 50, 100])
    nlow = int((s.F_all < 0.5).sum())
    ax.set_title(f"{lab}, n = {len(s)} studies ({nlow} below 50%)", fontsize=6.5, loc="left")
    ax.set_xticks([0, len(s) - 1]); ax.set_xticklabels(["1", str(len(s))])
    if k == 1:
        ax.set_xlabel("Study [rank by coverage]")
        ax.legend(handles=[Patch(fc=GAP_COLOR[a], ec="none", label=b) for a, b in GAP_LABEL], title="Largest loss of rows", title_fontsize=6,
                  loc="upper left", bbox_to_anchor=(-0.30, -0.58), ncol=2, columnspacing=0.8, handlelength=1.0, handletextpad=0.4)
    else:
        figstyle.panel_label(ax, "F", dx=-0.22, dy=1.22)
    if m == "scCello":
        check("scCello study coverage: median F_all %", round(100 * s.F_all.median(), 1), 62.8, 0.051)
        checks.append(dict(figure="2", item="scCello study coverage: MEAN F_all % (overview calls 62.8 the mean)", value_from_file=round(100 * s.F_all.mean(), 1),
                           overview_value=62.8, agree=abs(100 * s.F_all.mean() - 62.8) < 0.051))
        check("scCello studies below 50%", nlow, 45); check("scCello studies", len(s), 105)
    else:
        check("UCE study coverage: median F_all %", round(100 * s.F_all.median(), 1), 99.9, 0.051)
fig.text(gs3[4].get_position(fig).x0 - 0.047, gs3[4].get_position(fig).y0 + gs3[4].get_position(fig).height / 2,
         "Deposited rows of the study\nin the corpus [%]", rotation=90, ha="center", va="center", fontsize=7)
# pooled rows remaining after each documented step (waterfall_causes.tsv)
axW = fig.add_subplot(gs3[6])
STEP_KEY = [("deposited rows", "deposited"), ("after removing non-primary", "primary rows"), ("after keeping the seven 10x", "10x assays"),
            ("rows in the public corpus|cells listed in Supplementary", "in corpus")]
wrows = []
for m, col in [("UCE33L", C_UCE), ("scCello", C_SCC)]:
    w = wf[(wf.model == m) & wf.scope.str.contains("joined to the release")]
    xs, ys = [], []
    for xi, (key, lab) in enumerate(STEP_KEY):
        hit = w[w.step.str.contains(key, regex=True)]
        if len(hit) == 1:
            xs.append(xi); ys.append(100 * float(hit.share_of_deposited.iloc[0]))
            wrows.append(dict(model=m, step=lab.replace("\n", " "), share_pct=ys[-1], cells=int(hit.cells.iloc[0])))
    axW.plot(xs, ys, "-o", color=col, ms=3.2, lw=1.0, label=f"{MODEL_LABEL[m]}, n = {w.scope.iloc[0].split('(n=')[1].rstrip(')')}")
    axW.text(xs[-1] + 0.2, ys[-1], f"{ys[-1]:.1f}", color=col, fontsize=6, va="center", ha="left", clip_on=False)
pd.DataFrame(wrows).to_csv(DER / "fig2F_waterfall.tsv", sep="\t", index=False)
axW.set_xticks(range(len(STEP_KEY))); axW.set_xticklabels([b for _, b in STEP_KEY], rotation=40, ha="right", rotation_mode="anchor")
axW.set_xlim(-0.3, 3.3); axW.set_ylim(48, 102); axW.set_yticks([50, 60, 70, 80, 90, 100]); axW.set_ylabel("Rows remaining, pooled\n[% of deposited]")
axW.legend(loc="lower left", bbox_to_anchor=(-0.04, -0.02), handlelength=1.3, title="Listed datasets", title_fontsize=6)
axW.set_title("Documented filters", fontsize=7)

# ------------------------------------------------------------------ G: status matrix
COH = [("HIHA (Human Immune Health Atlas)", None, "Human Immune Health Atlas (blood cohort)"),
       ("Atopic Dermatitis Atlas", None, "Atopic dermatitis atlas (skin cohort)"),
       ("HLCA", "Banovich_Kropski_2020", "Lung atlas: Banovich_Kropski_2020 (lung cohort; query)"),
       ("OneK1K", None, "OneK1K (blood reference)"),
       ("AIDA v2 (Asian Immune Diversity Atlas, data freeze v2)", None, "AIDA v2 (blood reference)"),
       ("Indonesia PBMC", None, "Indonesian blood collection (blood reference)"),
       ("HLCA", "Misharin_Budinger_2018", "Lung atlas: Misharin_Budinger_2018 (lung reference)"),
       ("HLCA", "Lafyatis_Rojas_2019", "Lung atlas: Lafyatis_Rojas_2019 (lung reference)"),
       ("HLCA", "Teichmann_Meyer_2019", "Lung atlas: Teichmann_Meyer_2019 (lung reference)"),
       ("HLCA", "Meyer_2021", "Lung atlas: Meyer_2021 (lung reference)"),
       ("HLCA", "Schiller_2021", "Lung atlas: Schiller_2021 (lung reference)"),
       ("Cross-tissue immune atlas (Dominguez Conde 2022)", None, "Cross-tissue immune atlas (original tasks)"),
       ("Tabula Sapiens", None, "Tabula Sapiens (original tasks)"),
       ("GI (Nowicki-Osuch 2023)", None, "Gastrointestinal atlas (original task)"),
       ("Pancreas GSE84133 (Baron 2016)", None, "Pancreas GSE84133 (original task)")]
MODELS = ["UCE33L", "scCello", "GeneformerV1"]
hl = ccov[ccov.cohort.str.startswith("HLCA")]
grow = []
for coh, sub, lab in COH:
    for m in MODELS:
        rec = dict(row=lab, model=m, status="", note="", lo=np.nan, hi=np.nan, cell_state="")
        if coh != "HLCA":
            s = cstat[(cstat.cohort == coh) & (cstat.model == m)].iloc[0]
            rec["status"] = s.status
            if pd.notna(s.n_used_objects_listed) and s.n_used_objects > 0:
                rec["note"] = f"{int(s.n_used_objects_listed)}/{int(s.n_used_objects)}"
            c = ccov[(ccov.cohort == coh) & (ccov.model == m)]
            fam = c[c.level == "study_family"]
            if len(fam) == 1:
                fam = fam.iloc[0]
                v = 0.0 if str(fam.n_corpus) in ("0", "0.0") else 100 * float(fam.f_release)
                rec.update(lo=v, hi=v, cell_state="value")
            else:
                assert (c.level == "not quantifiable").all(); rec["cell_state"] = "not_quantifiable"
        else:
            if m in ("UCE33L", "scCello"):
                fam = hl[(hl.model == m) & (hl.level == "study_family")].iloc[0]
                rec["status"] = "LISTED" if str(fam.status_workstream_A).startswith("LISTED") else str(fam.status_workstream_A)
                ob = hl[(hl.model == m) & (hl.level == "object") & (hl.listed.astype(str) == "True")]
                rec["note"] = "full object" if (ob.role == "HLCA full object").any() else ""
                h = hlca[hlca.study == sub].iloc[0]
                pre = "UCE" if m == "UCE33L" else "scCello"
                rec.update(lo=100 * h[f"{pre}_lower_bound_cells"] / h.rows_release, hi=100 * h[f"{pre}_upper_bound_cells"] / h.rows_release, cell_state="value")
            else:
                rec["cell_state"] = "not_quantifiable"
                g = dprov[dprov.inventory.str.contains("Geneformer")]
                if sub == "Banovich_Kropski_2020" and len(g) == 1 and str(g.listed.iloc[0]) == "True":
                    rec["status"] = "LISTED"; rec["note"] = "cited"
                else:
                    rec["status"] = "NOT_ASSESSED"
        grow.append(rec)
G = pd.DataFrame(grow); G.to_csv(DER / "fig2G_status_matrix.tsv", sep="\t", index=False)
bk = G[G.row.str.contains("Banovich") & G.model.isin(["UCE33L", "scCello"])]
check("lung cohort study: upper bound of rows in UCE / scCello corpus [%]", float(bk.hi.max()), 0.0)

gsG = outer[3].subgridspec(1, 3, width_ratios=[64, 80, 36], wspace=0.0)
axG = fig.add_subplot(gsG[1])
ST_COLOR = {"LISTED": "#3A3A3A", "UNLISTED-AMBIGUOUS": "#B5B5B5", "POST-CUTOFF": "#FFFFFF", "NOT_ASSESSED": "#FFFFFF"}
ST_TEXT = {"LISTED": "white", "UNLISTED-AMBIGUOUS": "black", "POST-CUTOFF": "black", "NOT_ASSESSED": "black"}
cmap = plt.get_cmap(figstyle.SEQ_CMAP); norm = Normalize(0, 100)
XPOS = {("UCE33L", "s"): 0, ("UCE33L", "c"): 1, ("scCello", "s"): 2.25, ("scCello", "c"): 3.25, ("GeneformerV1", "s"): 4.5, ("GeneformerV1", "c"): 5.5}
nrow = len(COH)


def lum(rgba):
    return 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]


for i, (coh, sub, lab) in enumerate(COH):
    y = nrow - 1 - i
    for m in MODELS:
        r = G[(G.row == lab) & (G.model == m)].iloc[0]
        x = XPOS[(m, "s")]
        axG.add_patch(Rectangle((x, y), 1, 1, fc=ST_COLOR[r.status], ec="#666666", lw=0.4,
                                hatch="xxxx" if r.status == "NOT_ASSESSED" else None))
        if r.note:
            axG.text(x + 0.5, y + 0.5, r.note, ha="center", va="center", fontsize=6, color=ST_TEXT[r.status])
        x = XPOS[(m, "c")]
        if r.cell_state == "not_quantifiable":
            axG.add_patch(Rectangle((x, y), 1, 1, fc="white", ec="#666666", lw=0.4, hatch="////"))
        else:
            axG.add_patch(Rectangle((x, y), 0.5, 1, fc=cmap(norm(r.lo)), ec="none"))
            axG.add_patch(Rectangle((x + 0.5, y), 0.5, 1, fc=cmap(norm(r.hi)), ec="none"))
            axG.add_patch(Rectangle((x, y), 1, 1, fc="none", ec="#666666", lw=0.4))
            if abs(r.hi - r.lo) < 1e-9:
                axG.text(x + 0.5, y + 0.5, f"{r.lo:.0f}", ha="center", va="center", fontsize=6, color="white" if lum(cmap(norm(r.lo))) < 0.55 else "black")
            else:
                axG.text(x + 0.25, y + 0.5, f"{r.lo:.0f}", ha="center", va="center", fontsize=6, color="white" if lum(cmap(norm(r.lo))) < 0.55 else "black")
                axG.text(x + 0.75, y + 0.5, f"{r.hi:.0f}", ha="center", va="center", fontsize=6, color="white" if lum(cmap(norm(r.hi))) < 0.55 else "black")
axG.set_xlim(-0.05, 6.55); axG.set_ylim(-0.05, nrow + 0.05)
axG.set_yticks(np.arange(nrow) + 0.5); axG.set_yticklabels([c[2] for c in COH][::-1])
axG.set_xticks([XPOS[k] + 0.5 for k in XPOS]); axG.set_xticklabels(["study", "rows"] * 3)
axG.xaxis.tick_top(); axG.tick_params(length=0, pad=1.5)
[s.set_visible(False) for s in axG.spines.values()]
for m in MODELS:
    axG.text(XPOS[(m, "s")] + 1.0, nrow + 1.25, MODEL_LABEL[m] if m != "UCE33L" else "UCE 33-layer", ha="center", va="bottom", fontsize=7, color=MODEL_COLOR[m], fontweight="bold")
for ysep in (nrow - 3, nrow - 6, nrow - 11):
    axG.axhline(ysep, color="k", lw=0.6, xmin=0, xmax=1, clip_on=False)
figstyle.panel_label(axG, "G", dx=-0.80, dy=1.09)
axL = fig.add_subplot(gsG[2]); axL.axis("off")
axL.legend(handles=[Patch(fc=ST_COLOR["LISTED"], ec="#666666", lw=0.4, label="listed"),
                    Patch(fc=ST_COLOR["UNLISTED-AMBIGUOUS"], ec="#666666", lw=0.4, label="not listed, public\nbefore the cutoff"),
                    Patch(fc="white", ec="#666666", lw=0.4, label="released after\nthe cutoff"),
                    Patch(fc="white", ec="#666666", lw=0.4, hatch="xxxx", label="not assessed"),
                    Patch(fc="white", ec="#666666", lw=0.4, hatch="////", label="no deposit-side count")],
           title="Study in the inventory", title_fontsize=6.5, loc="upper left", bbox_to_anchor=(0.10, 1.04), handlelength=1.4, labelspacing=0.5)
cax = axL.inset_axes([0.14, 0.17, 0.70, 0.045])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_ticks([0, 50, 100]); cb.outline.set_linewidth(0.4); cb.ax.tick_params(length=2)
cb.set_label("Deposited rows of the study\nin the corpus [%]", fontsize=6.5)
axL.text(0.12, 0.27, "x/y, objects used here with a\nlisted identifier; split tile,\nlower and upper bound", transform=axL.transAxes, fontsize=6, va="bottom", ha="left")

figstyle.save(fig, str(OUT / "Figure2_prerun"))
ck = pd.DataFrame(checks); ck.to_csv(LOG / "fig2_prerun_checks.tsv", sep="\t", index=False)
print(ck.to_string())
print("disagreements:", int((ck.agree == False).sum()))  # noqa: E712
