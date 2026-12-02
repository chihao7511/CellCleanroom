#!/usr/bin/env python
"""Figure 2 (final art, style v3): validation of public-record matching and thresholds (R1.3, R2.1). Panels A-F.

Every plotted value is read from a result table. Style and encodings: figstyle3 (ART_DIRECTION_v2.md).
Inputs : revision/A_provenance_validation/results, F_cell_level_coverage/results,
         figures_v1/source_old/provenance_work (old 324-pair grid)
Outputs: final/Figure2.{pdf,png}; final/source_data/Figure2[A-F].tsv; final/caption_notes/Figure2.md; logs/fig2_final_checks.tsv
(The former panel G is now a main table; its values stay in derived/fig2G_status_matrix_final.tsv.)
Amendment 2026-11-30 (ART_DIRECTION_v2.md): no key block at the top and no explanatory text in the art. Inventories are named
by the strips (A, F), the row-group labels (B) and the tick labels (E); C keeps a one-line key for solid vs dashed; reference
lines carry their values; loss causes in F are labelled in the bars. Everything removed is written to caption_notes/Figure2.md.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle3 as fs  # noqa: E402

fs.apply()
BASE = HERE.parent; CL = BASE.parent
A = CL / "A_provenance_validation" / "results"
F = CL / "F_cell_level_coverage" / "results"
OLD = BASE / "source_old" / "provenance_work" / "runs" / "threshold-v1-20261102T233138Z" / "outputs"
LOG = BASE / "logs"; OUT = BASE / "final"; SD = OUT / "source_data"
for d in (LOG, OUT, SD):
    d.mkdir(exist_ok=True)

# Display names and axis strings that figstyle3 does not hold yet (Figure 2 only; to be moved into fs.NAME / fs.LABEL).
fs.NAME.update({
    "cond_as_published": ("Inventory as published", "As published"),
    "cond_after_lookup": ("Inventory after lookup", "After lookup"),
    "col_pub_aspub": ("Publication record, inventory as published", "Publication, as published"),
    "col_pub_lookup": ("Publication record, inventory after lookup", "Publication, after lookup"),
    "col_geo_lookup": ("GEO record, inventory after lookup", "GEO, after lookup"),
    "rec_pub": ("Publication record", "Publication"), "rec_geo": ("GEO record", "GEO"),
    "row_pub_aspub": ("Publication, as published", "Publication, as published"),
    "row_pub_lookup_hidden": ("Publication, after lookup, IDs hidden", "Publication, after lookup, IDs hidden"),
    "row_pub_lookup_shown": ("Publication, after lookup, IDs shown", "Publication, after lookup, IDs shown"),
    "row_geo_aspub": ("GEO, as published", "GEO, as published"),
    "row_geo_lookup": ("GEO, after lookup", "GEO, after lookup"),
    "pairs_identifier": ("Identifier shared", "Identifier shared"),
    "pairs_metadata": ("Metadata only", "Metadata only"),
    "pairs_other": ("Other pairs", "Other pairs"),
    "pairs_metadata_only": ("Metadata-only pairs", "Metadata-only pairs"),
})
fs.LABEL.update({
    "listed_share": "Listed studies [%]",
    "listed_called_short": "Listed [%]", "later_called_short": "Later [%]",
    "cutoff_possible": "Possible-call cutoff [score]",
    "cutoff_likely": "Likely-call cutoff [score]",
    "rows_in_corpus": "Deposited rows in corpus [%]",
    "study_rank": "Study [rank by share in corpus]",
})
INK, AXC, GRID, MUTED = (fs.NEUTRAL[k] for k in ("ink", "axis", "grid", "muted_text"))
MKEY = {"UCE33L": "UCE", "scCello": "scCello", "GeneformerV1": "Geneformer"}
INV = {"UCE33L": "inv_uce", "scCello": "inv_sccello", "GeneformerV1": "inv_geneformer"}
MCOL = {k: fs.MODEL_COLOR[v] for k, v in MKEY.items()}
FT, FL, FK, FA, FTI = fs.FS["tick"], fs.FS["label"], fs.FS["key"], fs.FS["annot"], fs.FS["title"]
LM = fs.MARGIN_MM
RM = fs.WIDTH_MM - fs.MARGIN_MM                     # right edge of the content [mm]
checks = []
fitlog = []


def check(name, value, expected, tol=5e-4):
    checks.append(dict(figure="2", item=name, value_from_file=value, overview_value=expected,
                       agree=abs(float(value) - float(expected)) <= tol))


H = 168.4; W = float(fs.WIDTH_MM)
TITLE_MAX = 45                                      # amendment 2026-11-30: one short neutral title per panel
NOTES = Path(OUT / "caption_notes"); NOTES.mkdir(exist_ok=True)


def head(left, top, letter, title):
    assert len(title) <= TITLE_MAX, (title, len(title))
    fs.panel_head(fig, left, top, letter, title)
fig = fs.figure(H)


def axmm(left, top, width, height, **kw):
    return fs.axes_mm(fig, left, top, width, height, **kw)


def txt(x, y, s, **kw):
    kw.setdefault("fontsize", FK); kw.setdefault("va", "top"); kw.setdefault("ha", "left")
    return fig.text(x / W, 1 - y / H, s, **kw)


def tw(s, size, weight="normal"):
    """Width of a text in page millimetres."""
    t = fig.text(0, 0, s, fontsize=size, fontweight=weight)
    wpx = t.get_window_extent(fig.canvas.get_renderer()).width
    t.remove()
    return wpx / fig.dpi / fs.MM


def hline(x0, x1, y, **kw):
    kw.setdefault("color", fs.NEUTRAL["faint"]); kw.setdefault("lw", fs.LW["axis"])
    fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y / H, 1 - y / H], **kw))


def fits(s, size, room, what, weight="normal"):
    w_ = tw(s, size, weight)
    fitlog.append(f"{what}: {w_:.1f} mm needed, {room:.1f} mm available{'' if w_ <= room else '  <-- DOES NOT FIT'}")
    return w_ <= room


def swatch(x, y, color):
    """Small colour circle (about 1.6 mm) centred at page (x + 0.85, y) mm, used before row labels. A circle, not a square: squares mean
    the 5,000-gene baseline elsewhere."""
    fig.add_artist(Line2D([(x + 0.85) / W], [1 - y / H], marker="o", ms=4.4, mfc=color, mec=color, mew=0, ls="none", transform=fig.transFigure))


# ------------------------------------------------------------------ load
dist = pd.read_csv(A / "score_distribution_plot_data.tsv", sep="\t")
met = pd.read_csv(A / "metrics_primary.tsv", sep="\t")
sweep = pd.read_csv(A / "threshold_sweep.tsv", sep="\t")
aucd = pd.read_csv(A / "auc_and_score_distributions.tsv", sep="\t")
dsum = pd.read_csv(F / "distribution_summary.tsv", sep="\t")
dsU = pd.read_csv(F / "dataset_coverage_UCE.tsv", sep="\t")
dsS = pd.read_csv(F / "dataset_coverage_scCello.tsv", sep="\t")
study = pd.read_csv(F / "study_coverage.tsv", sep="\t")
wf = pd.read_csv(F / "waterfall_causes.tsv", sep="\t")
gapagg = pd.read_csv(F / "posthoc_study_largest_gap_component.tsv", sep="\t")
pc = pd.read_csv(OLD / "pair_calls.csv")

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
TITLE_ONLY = float(masked[(masked.model == "UCE33L") & (masked["view"] == "PUB") & (masked.disclosure_condition == "AS_PUBLISHED")].pos_score_max.iloc[0])
NOID_MAX = float(masked.pos_score_max.max())
check("highest score of any later (negative) study", round(NEG_MAX, 3), 0.503)
check("title-only score (UCE, publication, as published: max positive)", round(TITLE_ONLY, 3), 0.565)
check("highest score without shared identifier (ids masked)", round(NOID_MAX, 3), 0.714)
check("possible threshold", T_POS, 0.52); check("likely threshold", T_LIK, 0.78)

# ------------------------------------------------------------------ no figure key (amendment 2026-11-30): the page starts with panel A
y0 = LM

# ------------------------------------------------------------------ A: best match score of listed studies, 2 x 3 small multiples
YA = y0
head(LM, YA, "A", "Best match score of listed studies")
GRIDA = [[("UCE33L", "PUB", "AS_PUBLISHED"), ("UCE33L", "PUB", "REGISTRY_RESOLVED"), ("UCE33L", "GEO", "REGISTRY_RESOLVED")],
         [("GeneformerV1", "PUB", "AS_PUBLISHED"), ("scCello", "PUB", "REGISTRY_RESOLVED"), ("scCello", "GEO", "REGISTRY_RESOLVED")]]
COLHEAD = ["col_pub_aspub", "col_pub_lookup", "col_geo_lookup"]
A_L, A_G, A_H = 12.0, 3.5, 13.5
A_W = (RM - 1.8 - A_L - 2 * A_G) / 3            # the last tick label "1.00" is centred on the right edge
A_TOPS = [YA + 12.8, YA + 12.8 + A_H + 5.3]
bw = 0.025; bins = np.arange(0, 1.0001, bw)
arow, laterrow = [], []
later_txt, listed_n = {}, {}
for ri, rowf in enumerate(GRIDA):
    for ci, (m, v, c) in enumerate(rowf):
        d = dist[(dist.model == m) & (dist["view"] == v) & (dist.condition == c)]
        neg = d[d.label == "STRICT_NEGATIVE"].score_ids_masked.values
        k = int((neg > 0).sum())
        later_txt[(ri, ci)] = f"later: {k} of {len(neg)} above 0" + (f", max {neg.max():.3f}" if k else "")
        a_ = masked[(masked.model == m) & (masked["view"] == v) & (masked.disclosure_condition == c)].iloc[0]
        check(f"panel A: later studies above 0 ({MKEY[m]}, {v}, {c}) equals n_neg - neg_n_zero", k, int(a_.n_neg - a_.neg_n_zero))
        laterrow.append(dict(model=MKEY[m], record=v, inventory=c, later_studies=len(neg), later_above_0=k, highest_later_score=float(neg.max())))
for ci, key_ in enumerate(COLHEAD):
    txt(A_L + ci * (A_W + A_G), YA + 5.3, fs.name(key_), fontsize=FK)
for ri, rowf in enumerate(GRIDA):
    for ci, (m, v, c) in enumerate(rowf):
        x0 = A_L + ci * (A_W + A_G)
        ax = axmm(x0, A_TOPS[ri], A_W, A_H)
        d = dist[(dist.model == m) & (dist["view"] == v) & (dist.condition == c)]
        pos = d[d.label == "POSITIVE"].score_ids_masked.values
        hp = 100 * np.histogram(pos, bins)[0] / len(pos)
        ax.bar(bins[:-1], hp, width=bw, align="edge", color=MCOL[m], lw=0)
        ax.vlines(pos, -10.5, -3.0, color=MCOL[m], lw=fs.LW["hair"], alpha=0.7)                 # rug: one tick per listed study
        for t in (T_POS, T_LIK):
            ax.axvline(t, color=fs.NEUTRAL["reference"], lw=fs.LW["hair"], zorder=0.6)
        if ri == 0 and ci == 0:                                                                  # the two lines carry their values, once
            ax.text(T_POS - 0.014, 76, f"{round(T_POS, 3):g}", fontsize=FA, ha="right", va="center")
            ax.text(T_LIK + 0.014, 76, f"{round(T_LIK, 3):g}", fontsize=FA, ha="left", va="center")
        ax.axhline(0, color=AXC, lw=fs.LW["axis"])
        ax.set_xlim(-0.03, 1.0); ax.set_ylim(-12, 100)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"] if ri == 1 else [])   # short end labels, so that "1" and the next "0" stay apart
        ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0", "50", "100"] if ci == 0 else [])
        ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=1.5 if ri == 1 else 0)
        fs.light_grid(ax, "y")
        fs.cohort_strip(ax, None, right="", text=fs.name(INV[m], short=True), color=MCOL[m])        # strip: facet name only
        listed_n[(ri, ci)] = len(pos)                                                            # n of the facet: caption note
        for b0, h in zip(bins[:-1], hp):
            arow.append(dict(model=MKEY[m], record=v, inventory=c, listed_studies=len(pos), score_bin_left=round(b0, 3), score_bin_right=round(b0 + bw, 3),
                             percent_of_listed_studies=h, strip_text=later_txt[(ri, ci)]))
pd.DataFrame(arow).merge(pd.DataFrame(laterrow), on=["model", "record", "inventory"]).to_csv(SD / "Figure2A.tsv", sep="\t", index=False)
YA_END = A_TOPS[1] + A_H
txt((A_L + RM - 1.8) / 2, YA_END + 3.4, fs.LABEL["match_score"], fontsize=FL, ha="center")
txt(A_L - 7.3, (A_TOPS[0] + YA_END) / 2, fs.LABEL["listed_share"], fontsize=FL, rotation=90, va="center", ha="center")
lr = pd.DataFrame(laterrow)
check("panel A: UCE publication view, later studies above 0", int(lr[(lr.model == "UCE") & (lr.record == "PUB")].later_above_0.max()), 0)
check("panel A: highest later score over the six facets", round(float(lr.highest_later_score.max()), 3), 0.503)
check("panel A: Geneformer later studies above 0", int(lr[lr.model == "Geneformer"].later_above_0.iloc[0]), 4)

# ------------------------------------------------------------------ B: listed studies called, Wilson intervals, count columns
YB = YA_END + 7.0
head(LM, YB, "B", "Listed studies called at default cutoffs")
ROWS = [("UCE33L", "PUB", "AS_PUBLISHED", "ids_masked", "row_pub_aspub"),
        ("UCE33L", "PUB", "REGISTRY_RESOLVED", "ids_masked", "row_pub_lookup_hidden"),
        ("UCE33L", "PUB", "REGISTRY_RESOLVED", "ids_available", "row_pub_lookup_shown"),
        ("UCE33L", "GEO", "AS_PUBLISHED", "ids_masked", "row_geo_aspub"),
        ("UCE33L", "GEO", "REGISTRY_RESOLVED", "ids_masked", "row_geo_lookup"),
        ("scCello", "PUB", "AS_PUBLISHED", "ids_masked", "row_pub_aspub"),
        ("scCello", "PUB", "REGISTRY_RESOLVED", "ids_masked", "row_pub_lookup_hidden"),
        ("scCello", "PUB", "REGISTRY_RESOLVED", "ids_available", "row_pub_lookup_shown"),
        ("scCello", "GEO", "REGISTRY_RESOLVED", "ids_masked", "row_geo_lookup"),
        ("GeneformerV1", "PUB", "AS_PUBLISHED", "ids_masked", "row_pub_aspub")]
PITCH = 2.85
LAB_X = LM + 2.8
lab_w = max(tw(fs.name(r_[4]), FK) for r_ in ROWS)
B_AX = LAB_X + lab_w + 2.2                 # axis starts clear of the longest row label (REVIEW 2B, P1)
B_AW = 24.0                                # x label needs 25.7 mm of B_AW + 2 mm
C1 = B_AX + B_AW + 1.5 + 7.0               # right edges of the two count columns [mm]
C2 = C1 + 8.5
COL2 = C2 + 3.5                            # left edge of panel C
B_T = YB + 10.0
lines = []                                 # (kind, payload) from top to bottom: group header, then its rows
prev = None
for r_ in ROWS:
    if r_[0] != prev:
        lines.append(("head", r_[0])); prev = r_[0]
    lines.append(("row", r_))
B_H = PITCH * len(lines)
axB = axmm(B_AX, B_T, B_AW, B_H)
axB.set_ylim(len(lines) - 0.5, -0.5); axB.set_xlim(-5, 105); axB.set_xticks([0, 50, 100]); axB.set_yticks([])
axB.spines["left"].set_visible(False); fs.light_grid(axB, "x")
fits(fs.LABEL["share_called"], FL, B_AW + 2.0, "x label B (axis length)")
mp = met[(met.operating_point == "possible_or_better") & (met.integrative_rule == "primary")]
brows = []
for i, (kind, pay) in enumerate(lines):
    ym = B_T + PITCH * (i + 0.5)
    if kind == "head":
        swatch(LM, ym, MCOL[pay])
        txt(LAB_X, ym, fs.name(INV[pay]), fontweight="bold", va="center_baseline")
        if i:
            hline(LM, C2, ym - PITCH / 2)
        continue
    m, v, c, ids, lab = pay
    r = mp[(mp.model == m) & (mp["view"] == v) & (mp.disclosure_condition == c) & (mp.identifier_setting == ids)]
    assert len(r) == 1
    r = r.iloc[0]
    lo, hi, s = 100 * r.sens_wilson_lo, 100 * r.sens_wilson_hi, 100 * r.TP / r.n_positive_with_view
    fs.level_marker(axB, s, i, MCOL[m], lo=lo, hi=hi)          # a proportion: always solid, also at 0 of 104
    txt(LAB_X, ym, fs.name(lab), va="center_baseline")
    txt(C1, ym, f"{int(r.TP)}/{int(r.n_positive_with_view)}", va="center_baseline", ha="right")
    txt(C2, ym, f"{int(r.FP)}/{int(r.n_negative_with_view)}", va="center_baseline", ha="right")
    brows.append(dict(model=MKEY[m], record=v, inventory=c, identifiers=ids, row_label=fs.name(lab), listed_called=int(r.TP), listed_total=int(r.n_positive_with_view),
                      percent_called=s, wilson_lo_pct=lo, wilson_hi_pct=hi, bootstrap_lo_pct=100 * r.sens_boot_lo, bootstrap_hi_pct=100 * r.sens_boot_hi,
                      later_called=int(r.FP), later_total=int(r.n_negative_with_view)))
b = pd.DataFrame(brows); b.to_csv(SD / "Figure2B.tsv", sep="\t", index=False)
txt(C1, B_T - 0.9, "Listed\ncalled", ha="right", va="bottom", linespacing=1.1)
txt(C2, B_T - 0.9, "Later\ncalled", ha="right", va="bottom", linespacing=1.1)
hline(LM, C2, B_T - 0.4)
r0 = b.iloc[0]
check("UCE as published: listed called", r0.listed_called, 79); check("UCE as published: listed total", r0.listed_total, 108)
check("UCE as published: sensitivity % (TP/n)", round(r0.percent_called, 1), 73.1, 0.051)
check("UCE as published: bootstrap lo % (overview interval; panel draws Wilson)", round(r0.bootstrap_lo_pct, 1), 64.8, 0.051)
check("UCE as published: bootstrap hi % (overview interval; panel draws Wilson)", round(r0.bootstrap_hi_pct, 1), 81.5, 0.051)
check("UCE after lookup, IDs hidden: sensitivity %", round(b.iloc[1].percent_called, 1), 81.5, 0.051)
check("scCello after lookup, IDs hidden: sensitivity %", round(b.iloc[6].percent_called, 1), 80.8, 0.051)
check("scCello as published: listed called (drawn solid at 0)", b.iloc[5].listed_called, 0); check("scCello as published: listed total", b.iloc[5].listed_total, 104)
check("Geneformer: listed called", b.iloc[9].listed_called, 108); check("Geneformer: listed total", b.iloc[9].listed_total, 108)
check("negatives UCE", r0.later_total, 64); check("negatives scCello", b.iloc[6].later_total, 78); check("negatives Geneformer", b.iloc[9].later_total, 119)
check("false positives over all primary rows (possible or better)", int(mp.FP.sum()), 0)

# ------------------------------------------------------------------ C: calls as the possible cutoff moves (publication | GEO)
head(COL2, YB, "C", "Studies called across possible-call cutoffs")
C_L, C_G = COL2 + 9.0, 3.5
C_W = (RM - 1.4 - C_L - C_G) / 2                 # the last tick label "0.8" is centred on the right edge
C_T1, C_GAP, C_H2 = B_T + 3.6, 2.2, 11.0          # two tiers of reference-line values above the upper axes
C_H1 = B_T + B_H - C_T1 - C_GAP - C_H2
XLO, XHI = 0.35, 0.80
tgrid = np.round(np.arange(XLO, XHI + 1e-9, 0.001), 3)
PANELS = [("rec_pub", [("UCE33L", "PUB", "AS_PUBLISHED", False, 0.0), ("UCE33L", "PUB", "REGISTRY_RESOLVED", True, 0.0),
                       ("scCello", "PUB", "REGISTRY_RESOLVED", True, 2.5), ("GeneformerV1", "PUB", "AS_PUBLISHED", False, 0.0)]),
          ("rec_geo", [("UCE33L", "GEO", "AS_PUBLISHED", False, 0.0), ("UCE33L", "GEO", "REGISTRY_RESOLVED", True, 0.0),
                       ("scCello", "GEO", "REGISTRY_RESOLVED", True, 2.5)])]
MARKS = [("a", NEG_MAX, "highest later study"), ("b", T_POS, "possible cutoff"), ("c", TITLE_ONLY, "title only"),
         ("d", NOID_MAX, "highest without identifier"), ("e", T_LIK, "likely cutoff")]
tested = sorted(sweep.possible_threshold.unique())
maxdev, crow, axC = 0.0, [], []
for pi, (pname, curves) in enumerate(PANELS):
    x0 = C_L + pi * (C_W + C_G)
    a1 = axmm(x0, C_T1, C_W, C_H1); a2 = axmm(x0, C_T1 + C_H1 + C_GAP, C_W, C_H2, sharex=a1); axC.append((a1, a2))
    txt(x0, YB + 5.3, fs.name(pname))
    for (m, v, c, alt, phase) in curves:
        d = dist[(dist.model == m) & (dist["view"] == v) & (dist.condition == c)]
        pos = d[d.label == "POSITIVE"].score_ids_masked.values; neg = d[d.label == "STRICT_NEGATIVE"].score_ids_masked.values
        sens = np.array([(pos >= t).mean() for t in tgrid]) * 100; fpr = np.array([(neg >= t).mean() for t in tgrid]) * 100
        st_ = fs.pair_style(MCOL[m], alternative=alt)
        ls = (phase, st_["ls"][1]) if alt else st_["ls"]             # coincident dashed curves get a dash offset, so both colours show
        a1.plot(tgrid, sens, color=st_["color"], ls=ls, lw=fs.LW["data"]); a2.plot(tgrid, fpr, color=st_["color"], ls=ls, lw=fs.LW["data"])
        sw = sweep[(sweep.model == m) & (sweep["view"] == v) & (sweep.disclosure_condition == c) & (sweep.identifier_setting == "ids_masked")]
        g = sw.groupby("possible_threshold")[["sens_possible_or_better", "fpr_possible_or_better"]].agg(["min", "max"])
        assert (g[("sens_possible_or_better", "min")] == g[("sens_possible_or_better", "max")]).all()
        for t0, s0, f0 in zip(g.index.values, g[("sens_possible_or_better", "min")].values, g[("fpr_possible_or_better", "min")].values):
            maxdev = max(maxdev, abs((pos >= t0).mean() - s0), abs((neg >= t0).mean() - f0))
            crow.append(dict(model=MKEY[m], record=v, inventory=c, kind="tested cutoff (threshold grid)", cutoff=t0, listed_called_pct=100 * s0, later_called_pct=100 * f0))
        chg = np.r_[True, (np.diff(sens) != 0) | (np.diff(fpr) != 0)]
        for t0, s0, f0 in zip(tgrid[chg], sens[chg], fpr[chg]):
            crow.append(dict(model=MKEY[m], record=v, inventory=c, kind="step curve from per-study scores (value holds until the next row)", cutoff=t0,
                             listed_called_pct=s0, later_called_pct=f0))
    trC = a1.get_xaxis_transform()
    for letter, xv, _lab in MARKS:
        for ax in (a1, a2):
            ax.axvline(xv, color=fs.NEUTRAL["reference"], lw=fs.LW["hair"], zorder=0.6)
        # each line is labelled by its value above the axes; 0.52 sits on a second tier, clear of 0.503 and 0.565
        tier = 2 if letter == "b" else 1
        a1.text(xv + (-0.002 if letter == "a" else 0), 1 + (0.6 if tier == 1 else 2.75) / C_H1, f"{round(xv, 3):g}", transform=trC, fontsize=FA,
                va="bottom", ha="right" if letter == "a" else "center")
    a1.set_xlim(XLO, XHI); a1.set_ylim(-4, 104); a1.set_yticks([0, 50, 100]); a2.set_ylim(-0.6, 5); a2.set_yticks([0, 4])
    plt.setp(a1.get_xticklabels(), visible=False); a1.tick_params(axis="x", which="both", length=0)
    a2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8]); a2.set_xticks(tested, minor=True)
    a2.tick_params(axis="x", which="minor", direction="in", length=1.6, width=fs.LW["axis"], color=INK)
    fs.light_grid(a1, "y"); fs.light_grid(a2, "y")
    if pi:
        plt.setp(a1.get_yticklabels(), visible=False); plt.setp(a2.get_yticklabels(), visible=False)
    else:
        a1.set_ylabel(fs.LABEL["listed_called_short"]); a2.set_ylabel(fs.LABEL["later_called_short"])
        fits(fs.LABEL["later_called_short"], FL, C_H2 + 0.6, "y label C, later (axis length)")
fig.align_ylabels([axC[0][0], axC[0][1]])
XLAB_ROW2 = B_T + B_H + 3.9                 # x labels of B and C share a baseline
txt(B_AX + B_AW / 2, XLAB_ROW2, fs.LABEL["share_called"], fontsize=FL, ha="center")
txt((C_L + RM - 1.4) / 2, XLAB_ROW2, fs.LABEL["cutoff_possible"], fontsize=FL, ha="center")
ckey = "  ".join(f"{l_} {t_}" for l_, _x, t_ in MARKS)          # former letter key: now caption note C
YKEY2 = XLAB_ROW2 + 3.4
# the one encoding of C that cannot be labelled directly: solid = inventory as published, dashed = inventory after lookup
c_key = [fs.h_line(AXC, fs.key_label("cond_as_published")), fs.h_line(AXC, fs.key_label("cond_after_lookup"), ls=fs.PAIR_LS)]
fig.add_artist(Legend(fig, c_key, [h_.get_label() for h_ in c_key], loc="upper center", bbox_to_anchor=(((C_L + RM - 1.4) / 2) / W, 1 - (YKEY2 - 0.2) / H),
                      bbox_transform=fig.transFigure, ncol=2, fontsize=FK, handlelength=2.2, handletextpad=0.5, columnspacing=1.6,
                      borderpad=0, borderaxespad=0, frameon=False))
for letter, xv, lab in MARKS:
    crow.append(dict(model="", record="", inventory="", kind=f"reference line {letter}: {lab}", cutoff=xv, listed_called_pct=np.nan, later_called_pct=np.nan))
pd.DataFrame(crow).to_csv(SD / "Figure2C.tsv", sep="\t", index=False)
check("panel C: max |curve from raw scores - threshold_sweep.tsv| at the 8 grid cutoffs", round(maxdev, 4), 0.0, 6e-4)
check("panel C: later studies called at any tested cutoff >= 0.52 (max over all conditions) [%]",
      100 * float(sweep[sweep.possible_threshold >= T_POS].fpr_possible_or_better.max()), 0.0)

# ------------------------------------------------------------------ D: calls for the metadata-only pairs under 62 cutoff settings
YD = YKEY2 + 4.6
head(LM, YD, "D", "Calls under 62 cutoff settings")
assert pc.setting.nunique() == 62 and (pc.groupby("setting").size() == 324).all()
u = pc.groupby(["original_call", "possible", "likely"]).call.agg(["nunique", "first", "size"]).reset_index()
assert (u["nunique"] == 1).all()
u = u.rename(columns={"first": "call", "size": "n_pairs"}).drop(columns="nunique")
u["call"] = u.call.replace({"unknown": "unresolved"}); u["original_call"] = u.original_call.replace({"unknown": "unresolved"})
n_exact, n_meta, n_other = (int(u[u.original_call == k_].n_pairs.iloc[0]) for k_ in ("exact", "possible", "unresolved"))
const_exact = int((u[u.original_call == "exact"].call == "exact").sum()); const_other = int((u[u.original_call == "unresolved"].call == "unresolved").sum())
assert const_exact == 62 and const_other == 62
pv = sorted(pc.possible.unique()); lv = sorted(pc.likely.unique())
ROW3_TOP = YD + 5.0                         # top of the first strip / axes in row 3
STRIP, SGAP = 3.4, 0.5
D_T = ROW3_TOP + STRIP + 0.7                # one strip above the tile map (the two constant classes are in the caption)
ROW3_BOT = ROW3_TOP + 39.0
D_L, D_W = 15.0, 41.0
axD = axmm(D_L, D_T, D_W, ROW3_BOT - D_T)
sub = u[u.original_call == "possible"]
for _, r in sub.iterrows():
    axD.add_patch(Rectangle((pv.index(r.possible) - 0.5, lv.index(r.likely) - 0.5), 1, 1, fc=fs.CALL_COLOR[r.call], ec="white", lw=0.5))
ip, il = pv.index(T_POS), lv.index(T_LIK)
axD.add_patch(Rectangle((ip - 0.5, il - 0.5), 1, 1, fc="none", ec=INK, lw=0.9, zorder=3))
axD.set_xlim(-0.5, len(pv) - 0.5); axD.set_ylim(-0.5, len(lv) - 0.5)
axD.set_xticks(range(len(pv))); axD.set_xticklabels([f"{x:.2f}" for x in pv]); axD.set_yticks(range(len(lv))); axD.set_yticklabels([f"{x:.2f}" for x in lv])
axD.tick_params(length=1.5)
for sp in axD.spines.values():
    sp.set_visible(False)
axD.set_xlabel(fs.LABEL["cutoff_possible"]); axD.set_ylabel(fs.LABEL["cutoff_likely"])
fits(fs.LABEL["cutoff_possible"], FL, D_W, "x label D (axis length)")
fits(fs.LABEL["cutoff_likely"], FL, ROW3_BOT - D_T, "y label D, one line (axis length)")
# one strip names the drawn class; the two classes whose call never changes (formerly two strips) are in caption note D
STRIPS_D = [("pairs_identifier", f"{n_exact} pairs, all exact"), ("pairs_other", f"{n_other} pairs, all unresolved"),
            ("pairs_metadata", fs.fmt_n(n_meta, "pairs"))]
fs.cohort_strip(axD, None, right="", text=fs.name("pairs_metadata_only"), color=fs.NEUTRAL["faint"])
# direct labels of the three calls, placed at the centre of the widest row of each region
for call in ("possible", "unresolved", "likely"):
    reg = sub[sub.call == call]
    lik = lv[-1] if call != "likely" else reg.likely.min()
    xs = sorted(pv.index(p_) for p_ in reg[reg.likely == lik].possible)
    axD.text((xs[0] + xs[-1]) / 2, lv.index(lik), fs.key_label("call_" + call), fontsize=FA, ha="center", va="center", color=fs.ink_on(fs.CALL_COLOR[call]))
axD.text(ip - 0.62, il, "default", fontsize=FA, ha="right", va="center", color=fs.ink_on(fs.CALL_COLOR["possible"]))
u.assign(pair_class=u.original_call.map({"exact": "identifier shared (strip text, not drawn)", "possible": "metadata only (tile map)",
                                         "unresolved": "other pairs (strip text, not drawn)"})).rename(columns={"original_call": "default_call"}).to_csv(
    SD / "Figure2D.tsv", sep="\t", index=False)          # call at the default cutoffs (0.52, 0.78)
nset = sub.groupby("call").size()
check("324-pair grid: exact pairs", n_exact, 39); check("324-pair grid: metadata-only pairs", n_meta, 12); check("324-pair grid: other pairs", n_other, 273)
check("324-pair grid: settings", pc.setting.nunique(), 62)
check("metadata-only pairs: settings unresolved", int(nset.get("unresolved", 0)), 18)
check("metadata-only pairs: settings possible", int(nset.get("possible", 0)), 40)
check("metadata-only pairs: settings likely", int(nset.get("likely", 0)), 4)
check("exact pairs: settings with call exact", const_exact, 62); check("other pairs: settings with call unresolved", const_other, 62)
check("metadata-only pair score", round(float(pc[pc.original_call == "possible"].fuzzy_score_unrounded.max()), 3), 0.565)

# ------------------------------------------------------------------ E: dataset-level share of deposited rows in the corpus
E_X = D_L + D_W + 4.0
E_TITLE = "Rows in corpus per listed dataset"
fits(E_TITLE, FTI, (E_L_ := E_X + 9.0 + 33.0 + 4.0) - E_X - 5.0 - 1.5, "title E")
head(E_X, YD, "E", E_TITLE)
E_L, E_W = E_X + 9.0, 33.0
axE = axmm(E_L, ROW3_TOP + 0.5, E_W, ROW3_BOT - ROW3_TOP - 0.5)
erow, labs, e_over, e_stat = [], [], {}, {}
for k, (key, d) in enumerate([("UCE33L", dsU), ("scCello", dsS)]):
    col = MCOL[key]
    ok = d.f_release.notna().values
    v = 100 * d.f_release.values[ok]; ids = d.dataset_id.values[ok]
    inr = v[v <= 100.0000001]; over = v[v > 100.0000001]
    fs.units(axE, k, inr, col, width=0.30, seed=k, alpha=0.4)
    if len(over):                                                   # pointer only; the count above 100 is in caption note E
        fs.off_scale(axE, k, "up", "", color=col, orient="v")
    e_over[MKEY[key]] = len(over)
    ds_ = dsum[(dsum.model == key) & (dsum.level == "dataset") & dsum.metric.str.startswith("f_release") & (dsum.subset == "all")]
    assert len(ds_) == 1
    q1, med, q3 = (100 * float(ds_[c_].iloc[0]) for c_ in ("q1", "median", "q3"))
    assert abs(med - np.median(v)) < 1e-6
    fs.mean_marker(axE, k, med, col, lo=q1, hi=q3)
    labs.append(fs.name(INV[key], short=True))                      # n of datasets: caption note E
    e_stat[MKEY[key]] = dict(n=len(v), median=med, q1=q1, q3=q3)
    check(f"dataset coverage median % ({MKEY[key]})", round(med, 1), 100.0 if key == "UCE33L" else 82.8, 0.051)
    check(f"dataset coverage: datasets drawn ({MKEY[key]})", len(v), 285 if key == "UCE33L" else 267)
    check(f"dataset coverage: datasets above 100% ({MKEY[key]})", len(over), 4 if key == "UCE33L" else 1)
    for id_, val in zip(ids, v):
        erow.append(dict(model=MKEY[key], dataset_id=id_, percent_of_deposited_rows_in_corpus=val, beyond_axis=val > 100.0000001, median=med, q1=q1, q3=q3))
pd.DataFrame(erow).to_csv(SD / "Figure2E.tsv", sep="\t", index=False)
axE.set_xticks([0, 1]); axE.set_xticklabels(labs, fontsize=FT + 0.5); axE.tick_params(axis="x", length=0)
axE.set_ylim(-3, 112); axE.set_xlim(-0.5, 1.5); axE.set_yticks([0, 25, 50, 75, 100]); fs.light_grid(axE, "y")
axE.set_ylabel(fs.LABEL["rows_in_corpus"])

# ------------------------------------------------------------------ F: rows kept or lost per study, and the pooled share
F_X = E_L + E_W + 4.0
head(F_X, YD, "F", "Deposited rows kept or lost per study")


def decompose(r):
    """Shares of the study's deposited rows. Loss components follow F/scripts/06_posthoc.py; when the corpus holds more rows than
    pass the documented filters (negative remainder), the excess is taken off the non-primary share so that the parts sum to 1."""
    num, Da, Dp = int(r.numerator_cells), int(r.D_all), int(r.D_prim)
    nonprim = Da - Dp
    if r.model == "scCello":
        De = int(r.D_E2); other = Dp - De; rem = De - num
    else:
        other = 0; rem = Dp - num
    comp = {"non_primary_rows": nonprim, "non_10x_primary_rows": other, "residual": rem} if r.model == "scCello" else {"non_primary_rows": nonprim, "residual": rem}
    largest = "none" if Da == num else max(comp, key=lambda x: comp[x])
    if rem < 0:
        nonprim += rem; rem = 0
    if nonprim < 0:
        other += nonprim; nonprim = 0
    return pd.Series(dict(in_corpus=num / Da, unexplained=rem / Da, other_assay=other / Da, non_primary=nonprim / Da, largest_loss=largest))


PARTS = ["unexplained", "other_assay", "non_primary"]
st = pd.concat([study, study.apply(decompose, axis=1)], axis=1)
assert np.allclose(st[["in_corpus"] + PARTS].sum(axis=1), 1.0) and np.allclose(st.in_corpus, st.F_all) and (st[["in_corpus"] + PARTS] >= -1e-12).all().all()
mine = st.assign(k=st.largest_loss.replace({"residual": "residual_after_filter"})).groupby(["model", "class_F_all", "k"]).size()
ref = gapagg.assign(k=gapagg.largest_gap_component.str.replace(r" \[.*\]$", "", regex=True).str.replace(r"^none.*", "none", regex=True)
                    .str.replace(r"^residual_after.*", "residual_after_filter", regex=True)).groupby(["model", "class_F_all", "k"]).n_studies.sum()
check("panel F: per-study largest loss reproduces posthoc_study_largest_gap_component.tsv (1 = identical)",
      int(mine.sort_index().to_dict() == ref.sort_index().to_dict()), 1)
F_L = F_X + 7.5
PART_LAB = {"unexplained": "remainder", "other_assay": "other assays", "non_primary": "non-primary"}   # direct labels (short forms)
P_LAB_W = max(tw("pooled", FT), tw(PART_LAB["other_assay"], FA)) + 2.4    # column right of each facet: "pooled" and leader labels
F_W = RM - F_L - P_LAB_W - 1.2
F_SG = 4.1 + 4.6                                        # strip plus a gap that keeps the end tick label "109" clear of the scCello strip
F_BH = (ROW3_BOT - ROW3_TOP - 4.1 - F_SG) / 2
F_TOPS = [ROW3_TOP + 4.1, ROW3_TOP + 4.1 + F_BH + F_SG]
frow = []
f_pool, f_n, f_stack = {}, {}, {}
for k, (m, top) in enumerate(zip(("UCE33L", "scCello"), F_TOPS)):
    ax = axmm(F_L, top, F_W, F_BH)
    s = st[st.model == m].sort_values("F_all", ascending=False).reset_index(drop=True)
    x = np.arange(1, len(s) + 1); bottom = np.zeros(len(s)); lows = {}
    for part in ["in_corpus"] + PARTS:
        lows[part] = bottom.copy()
        ax.bar(x, 100 * s[part], bottom=bottom, width=1.0, color=MCOL[m] if part == "in_corpus" else fs.LOSS_COLOR[part], lw=0)
        bottom += 100 * s[part].values
    f_stack[m] = (ax, s, lows); f_n[MKEY[m]] = len(s)
    ax.set_xlim(0.5, len(s) + 0.5); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100]); ax.set_xticks([1, len(s)])   # own end tick: 109 / 105
    ax.tick_params(axis="x", length=1.5)
    fs.cohort_strip(ax, None, right="", text=fs.name(INV[m], short=True), color=MCOL[m])           # strip: facet name only
    ax.text(0.03 * len(s) + 0.5, 42, fs.key_label("loss_in_corpus"), fontsize=FA, color=fs.ink_on(MCOL[m]), ha="left", va="center")
    # pooled share of deposited rows in the corpus over the listed datasets joined to the release
    w = wf[(wf.model == m) & wf.scope.str.contains("joined to the release")]
    nds = int(w.scope.iloc[0].split("(n=")[1].rstrip(")"))
    hit = w[w.step.str.contains("rows in the public corpus|cells listed in Supplementary", regex=True)]
    assert len(hit) == 1
    pooled = 100 * float(hit.share_of_deposited.iloc[0])
    ax.axhline(pooled, color="white", lw=1.4, zorder=3)
    ax.axhline(pooled, color=INK, lw=fs.LW["connector"], zorder=3.1)
    trP = ax.get_yaxis_transform()
    ax.plot([1.0, 1.0 + 1.0 / F_W], [pooled, pooled], transform=trP, color=INK, lw=fs.LW["connector"], clip_on=False)   # the line runs out to its label
    ax.annotate("pooled", xy=(1.0 + 1.0 / F_W, pooled), xycoords=trP, xytext=(1.5, 0),
                textcoords="offset points", fontsize=FT, color=INK, ha="left", va="center", annotation_clip=False)   # value and n: caption note F
    f_pool[MKEY[m]] = (pooled, nds)
    nlow = int((s.F_all < 0.5).sum())
    for i_, r in s.iterrows():
        frow.append(dict(part="per study", model=MKEY[m], rank=i_ + 1, family_id=r.family_id, in_corpus_pct=100 * r.in_corpus, remainder_after_documented_filters_pct=100 * r.unexplained,
                         other_assays_pct=100 * r.other_assay, non_primary_rows_pct=100 * r.non_primary, largest_loss=r.largest_loss, pooled_in_corpus_pct=np.nan, pooled_datasets=np.nan))
    frow.append(dict(part="pooled over listed datasets joined to the release (line)", model=MKEY[m], pooled_in_corpus_pct=pooled, pooled_datasets=nds))
    check(f"pooled share of deposited rows in corpus, {MKEY[m]} [%]", round(pooled, 1), 91.8 if m == "UCE33L" else 70.2, 0.051)
    check(f"pooled share: listed datasets joined to the release, {MKEY[m]}", nds, 281 if m == "UCE33L" else 238)
    if m == "scCello":
        ax.set_xlabel(fs.LABEL["study_rank"])
        check("scCello study coverage: median F_all %", round(100 * s.F_all.median(), 1), 62.8, 0.051)
        checks.append(dict(figure="2", item="scCello study coverage: MEAN F_all % (overview calls 62.8 the mean)", value_from_file=round(100 * s.F_all.mean(), 1),
                           overview_value=62.8, agree=abs(100 * s.F_all.mean() - 62.8) < 0.051))
        check("scCello studies below 50%", nlow, 45); check("scCello studies (end tick)", len(s), 105)
    else:
        plt.setp(ax.get_xticklabels(), visible=True)
        check("UCE study coverage: median F_all %", round(100 * s.F_all.median(), 1), 99.9, 0.051); check("UCE studies (end tick)", len(s), 109)
txt(F_L - 6.6, (F_TOPS[0] + ROW3_BOT) / 2, fs.LABEL["share_rows"], fontsize=FL, rotation=90, va="center", ha="center")
# loss causes labelled in the bars (the former key under F): each part once, in the widest region where it fills a box of the label's
# size, clear of the pooled line; a part that fills no such box anywhere gets a label in the right column with a leader to its largest
# segment near the right end of the ranking.
TXT_H = 2.4                                                     # label height incl. clearance [mm]
f_lab, leader_y = {}, []
for part in PARTS:
    lab = PART_LAB[part]; best = None
    for m, (ax, s, lows) in f_stack.items():
        n_ = len(s); lo_ = lows[part]; hi_ = lo_ + 100 * s[part].values
        wb = int(np.ceil(tw(lab, FA) / (F_W / n_))) + 2
        need = TXT_H / F_BH * 100
        pool = f_pool[MKEY[m]][0]
        for i0 in range(0, n_ - wb + 1):
            b_, t_ = lo_[i0:i0 + wb].max(), hi_[i0:i0 + wb].min()
            for b2, t2 in ((b_, min(t_, pool - 2.0)), (max(b_, pool + 2.0), t_)):
                if t2 - b2 >= need and (best is None or t2 - b2 > best[0]):
                    best = (t2 - b2, m, i0 + wb / 2 + 0.5, (b2 + t2) / 2)
    if best is not None:
        _, m, xl, yl_ = best
        f_stack[m][0].text(xl, yl_, lab, fontsize=FA, ha="center", va="center", color=fs.ink_on(fs.LOSS_COLOR[part]))
        f_lab[part] = f"in the bars of the {MKEY[m]} facet"
    else:
        f_lab[part] = None
# parts that fill no box: label in the right column, horizontal leader into a large segment near the right end of the ranking. Parts with
# the fewest candidate segments go first; the label height is chosen inside the segment, clear of "pooled" and of the other labels.
LAB_CLEAR = 2.3 / F_BH * 100                                    # vertical clearance between labels of the right column [% of the axis]
fall = []
for part in [p_ for p_ in PARTS if f_lab[p_] is None]:
    cand = [(m, i_) for m, (ax, s, lows) in f_stack.items() for i_ in range(int(0.75 * len(s)), len(s)) if 100 * s[part].iloc[i_] >= 5.0]
    fall.append((len(cand), part, cand))
for _n, part, cand in sorted(fall):
    lab = PART_LAB[part]; best = None
    for m, i_ in cand:
        ax, s, lows = f_stack[m]
        b_, t_ = lows[part][i_], lows[part][i_] + 100 * s[part].iloc[i_]
        taken = [f_pool[MKEY[m]][0]] + [y_ for m2_, y_ in leader_y if m2_ == m]
        for yc in np.linspace(b_ + min(2.0, (t_ - b_) / 2), t_ - min(2.0, (t_ - b_) / 2), 25):
            dmin = min(abs(yc - y_) for y_ in taken)
            sc = (dmin >= LAB_CLEAR, 100 * s[part].iloc[i_], -abs(yc - (b_ + t_) / 2))   # clear first, then the larger segment, then centred
            if best is None or sc > best[0]:
                best = (sc, m, i_, yc)
    assert best is not None and best[0][0], part
    _, m, i_, ym_ = best; ax = f_stack[m][0]
    leader_y.append((m, ym_))
    ax.annotate(lab, xy=(i_ + 1, ym_), xycoords="data", xytext=(1.0 + 1.0 / F_W, ym_), textcoords=ax.get_yaxis_transform(),
                fontsize=FA, ha="left", va="center", color=INK, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", lw=fs.LW["connector"], color=INK, shrinkA=1.5, shrinkB=0))
    f_lab[part] = f"right of the {MKEY[m]} facet, leader to study rank {i_ + 1}"
for part in PARTS:
    fitlog.append(f"direct label F {PART_LAB[part]}: {f_lab[part]}")
pd.DataFrame(frow).to_csv(SD / "Figure2F.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ caption notes: everything removed from the art (amendment 2026-11-30)
MODEL_LONG = {"UCE": "UCE", "scCello": "scCello", "Geneformer": "Geneformer"}
REC_LONG = {"PUB": "publication record", "GEO": "GEO record"}
INV_LONG = {"AS_PUBLISHED": "inventory as published", "REGISTRY_RESOLVED": "inventory after lookup"}
COL_HEX = {MKEY[k]: v for k, v in MCOL.items()}
facets_A = []
for ri, rowf in enumerate(GRIDA):
    for ci, (m, v, c) in enumerate(rowf):
        r_ = lr[(lr.model == MKEY[m]) & (lr.record == v) & (lr.inventory == c)].iloc[0]
        mx = f", highest later score {r_.highest_later_score:.3f}" if r_.later_above_0 else ""
        facets_A.append(f"{MKEY[m]} inventory, {REC_LONG[v]}, {INV_LONG[c]} (row {ri + 1}, column {ci + 1}): n = {listed_n[(ri, ci)]} listed studies; "
                        f"later studies: {r_.later_above_0} of {r_.later_studies} scored above 0{mx} (printed in the strip as \"{later_txt[(ri, ci)]}\").")
bnote = "; ".join(f"{r_.model} inventory, {r_.row_label}: {r_.listed_called}/{r_.listed_total} listed studies called ({r_.percent_called:.1f}%, "
                  f"Wilson 95% interval {r_.wilson_lo_pct:.1f}–{r_.wilson_hi_pct:.1f}%), later studies called {r_.later_called}/{r_.later_total}"
                  for r_ in b.itertuples())
ref_note = "; ".join(f"{round(xv, 3):g}, {lab} (formerly letter {l_})" for l_, xv, lab in MARKS)
e_note = "; ".join(f"{k_}: n = {v_['n']} listed datasets, median {v_['median']:.1f}% (quartiles {v_['q1']:.1f}–{v_['q3']:.1f}%), "
                   f"{e_over[k_]} dataset{'s' if e_over[k_] != 1 else ''} above 100% drawn as the triangle at the top (printed as \"{e_over[k_]} above 100\")"
                   for k_, v_ in e_stat.items())
f_note = "; ".join(f"{k_}: n = {f_n[k_]} studies; pooled share {f_pool[k_][0]:.1f}% of deposited rows in the corpus, n = {f_pool[k_][1]} listed datasets "
                   f"joined to the release (printed as \"pooled {f_pool[k_][0]:.1f}%, n = {f_pool[k_][1]} datasets\")" for k_ in f_n)
NOTE2 = f"""# Figure 2 — caption notes (information removed from the art, amendment 2026-11-30)

Written by `scripts/fig2_final.py` from the same result tables as the figure. Every number below was printed on the figure before the
amendment or is needed to read a panel; the caption should carry it.

**Whole figure.** Colours name the training inventory and are the same in every panel: UCE inventory, dark blue ({COL_HEX['UCE']});
scCello inventory, teal ({COL_HEX['scCello']}); Geneformer inventory, orange ({COL_HEX['Geneformer']}). (Formerly the key at the top.)
"Listed studies" are the studies named in a model's training inventory; "later studies" are studies released after the inventory, which
the model cannot have seen and which serve as negatives. Scores are best match scores between a study and the public record (0–1).

**A. Best match score of listed studies.** Scores are computed with identifiers hidden (formerly in the title: "identifiers hidden").
Histograms of the best match score of each listed study, bin width {bw}, as a percentage of the listed studies of the facet; the ticks
under each axis are one per listed study (rug). Columns: publication record with the inventory as published; publication record with
the inventory after lookup; GEO record with the inventory after lookup. Rows: UCE (top); Geneformer and scCello (bottom). The two
vertical lines are the possible-call cutoff ({round(T_POS, 3):g}) and the likely-call cutoff ({round(T_LIK, 3):g}); their values are printed once,
in the first facet. Facets and their counts (the n and the later-study counts were printed in the facets):
""" + "\n".join(f"- {s_}" for s_ in facets_A) + f"""

**B. Listed studies called at default cutoffs.** Point = share of listed studies called "possible" or better at the default cutoffs
(possible {round(T_POS, 3):g}, likely {round(T_LIK, 3):g}) under the primary integrative rule; bar = Wilson 95% interval. Markers are solid
because a proportion is a level, not a signed difference (also at 0 of 104). Column "Listed called" = listed studies called / listed
studies with that record; column "Later called" = later studies called / later studies with that record (the columns remain on the
figure). Rows are grouped by training inventory; the small circle before each group heading gives the inventory colour. Row labels:
Publication or GEO record; inventory as published or after lookup; identifiers hidden (IDs hidden) or shown. Values:
{bnote}.

**C. Studies called across possible-call cutoffs.** Lines = share of listed studies (upper axes, "Listed [%]") and of later studies
(lower axes, "Later [%]") called "possible" or better as the possible-call cutoff moves from {XLO} to {XHI}, identifiers hidden; left,
publication record (UCE as published and after lookup, scCello after lookup, Geneformer as published); right, GEO record (UCE as
published and after lookup, scCello after lookup). Solid line = inventory as published, dashed line = inventory after lookup (the one-line
key under the panel keeps this); where the dashed UCE and scCello curves coincide, the scCello dashes are offset so that both colours show.
Minor ticks on the x axis mark the {len(tested)} cutoffs of the tested grid (Table S1b); the curves are step functions computed from
the per-study scores and agree with the tested grid at those cutoffs. Vertical reference lines, labelled by their values at the top of the
upper axes: {ref_note}. "Title only" is the highest listed-study score for UCE, publication record, inventory as published; "highest
without identifier" is the highest listed-study score over all conditions with identifiers hidden; "highest later study" is the highest
score of any later study. No later study is called at any tested cutoff of {round(T_POS, 3):g} or above. (The letter key "{ckey}" under
the panel is replaced by the values.)

**D. Calls under 62 cutoff settings.** Tile map for the {n_meta} metadata-only pairs (strip "Metadata-only pairs"; formerly "n = {n_meta}
pairs"): the call the pairs receive at each of the 62 combinations of possible-call cutoff (x) and likely-call cutoff (y) in the old
324-pair grid; all {n_meta} pairs receive the same call at every setting. Tile colour = call (possible, likely, unresolved; labelled in the
map); white = combination not in the grid; the outlined tile = the default setting ({round(T_POS, 3):g}, {round(T_LIK, 3):g}). Of the 62
settings, {int(nset.get('possible', 0))} give "possible", {int(nset.get('unresolved', 0))} "unresolved" and {int(nset.get('likely', 0))}
"likely"; the metadata-only pairs score {float(pc[pc.original_call == 'possible'].fuzzy_score_unrounded.max()):.3f}. The two other pair
classes are not drawn because their call never changes (formerly two strips): identifier shared, {n_exact} pairs, exact at all 62
settings ("{n_exact} pairs, all exact"); other pairs, {n_other} pairs, unresolved at all 62 settings ("{n_other} pairs, all unresolved").
In total {n_exact + n_meta + n_other} pairs.

**E. Rows in corpus per listed dataset.** Points = listed datasets, share of the dataset's deposited rows that are in the public corpus
(%), jittered horizontally; marker with white halo = median, bar = quartiles (formerly the key entry "median and quartiles"). Triangles at
the top = datasets above 100% (more rows in the corpus than deposited), beyond the axis. {e_note}. (The n was printed in the tick labels.)

**F. Deposited rows kept or lost per study.** One stacked bar per study, ranked by the share of its deposited rows in the corpus (x axis,
1 to n). Parts, bottom to top: in corpus (inventory colour); remainder after documented filters (dark brown, labelled "remainder");
other assays, i.e. primary rows from non-10x assays, scCello only (tan, labelled "other assays"); non-primary rows (light sand, labelled
"non-primary"). Label positions: {"; ".join(f'"{PART_LAB[p_]}" {f_lab[p_]}' for p_ in PARTS)} (a part too thin for its label inside
the bars is labelled beside the facet with a leader to one of its larger segments). (Formerly the key under the panel: "remainder after
documented filters", "other assays", "non-primary rows".) Where the
corpus holds more rows than pass the documented filters, the excess is taken off the non-primary share so that the parts sum to 100%.
Horizontal line = pooled share of deposited rows in the corpus over the listed datasets joined to the release (labelled "pooled"). {f_note}.
Median per-study share in the corpus: UCE {100 * st[st.model == 'UCE33L'].F_all.median():.1f}%, scCello {100 * st[st.model == 'scCello'].F_all.median():.1f}%;
{int((st[st.model == 'scCello'].F_all < 0.5).sum())} scCello studies are below 50%. (The n was printed in the strips.)
"""
(NOTES / "Figure2.md").write_text(NOTE2)
# checks that every number removed from the art is in the caption note
for s_ in [later_txt[k_] for k_ in later_txt] + [f"n = {v_} listed studies" for v_ in listed_n.values()] + \
          [f"{round(xv, 3):g}, {lab}" for _l, xv, lab in MARKS] + [f"\"{e_over[k_]} above 100\"" for k_ in e_over] + \
          [f"n = {v_['n']} listed datasets" for v_ in e_stat.values()] + \
          [f"pooled {f_pool[k_][0]:.1f}%, n = {f_pool[k_][1]} datasets" for k_ in f_pool] + [f"n = {f_n[k_]} studies" for k_ in f_n] + \
          [f"{n_exact} pairs, all exact", f"{n_other} pairs, all unresolved", f"n = {n_meta}", "remainder after documented filters", "other assays",
           "non-primary rows", "median and quartiles", "identifiers hidden"]:
    check(f"caption note 2 contains: {s_}", int(s_ in NOTE2), 1)
check("caption note 2: later studies above 0, Geneformer (4 of 119, max 0.398)", int("4 of 119 scored above 0, highest later score 0.398" in NOTE2), 1)
check("caption note 2: highest later score 0.503 (scCello, GEO)", int("1 of 28 scored above 0, highest later score 0.503" in NOTE2), 1)

for s_ in fitlog:
    print("  fit", s_)
print("content bottom [mm]: x labels of row 3 end near", round(ROW3_BOT + 6.3, 1), "| page height set:", H)
fig.canvas.draw()
for t_ in fig.findobj(matplotlib.text.Text):                 # report anything that reaches into the 3.5 mm margin
    if t_.get_visible() and t_.get_text().strip():
        e_ = t_.get_window_extent(fig.canvas.get_renderer())
        if e_.x1 > (W - LM) * fs.MM * fig.dpi + 0.5 or e_.x0 < LM * fs.MM * fig.dpi - 0.5 or e_.y0 < LM * fs.MM * fig.dpi - 0.5:
            print(f"  in margin: {t_.get_text()[:30]!r} x0 {e_.x0 / fig.dpi / fs.MM:.1f} x1 {e_.x1 / fig.dpi / fs.MM:.1f} mm")
rep = fs.save(fig, str(OUT / "Figure2"))
ck = pd.DataFrame(checks); ck.to_csv(LOG / "fig2_final_checks.tsv", sep="\t", index=False)
print(ck[ck.agree == False].to_string())  # noqa: E712
print("checks:", len(ck), "disagreements:", int((ck.agree == False).sum()))  # noqa: E712
