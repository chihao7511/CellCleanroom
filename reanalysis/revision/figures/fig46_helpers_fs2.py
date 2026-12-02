"""Helpers shared by fig4_final.py and fig6_final.py. Geometry, keys and checks only; every colour, font size and
marker rule comes from figstyle2. Page/strip/Source/Checks are taken from fig57_helpers so that panel letters, titles
and strips sit at the same offsets as in the other final figures."""
import os
import numpy as np
import matplotlib
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
import figstyle2 as fs
import fig57_helpers_fs2 as H     # figstyle2-era page helpers (see that file)

R0 = H.R
R = R0 + "/revision"
FIG = H.FIG
E1 = R + "/E1_scale_readout/results/tables/"
E1B = R + "/E1b_expression_r5000ps/results/tables/"
E2 = R + "/E2_expression_factorial/results/"
E2B = R + "/E2b_embedding_pcs/results/"
DL = R + "/D_lung_encoders/results/tables/"
DER = FIG + "/derived/"
ENC = ["geneformer", "scgpt", "uce4", "uce33"]
MR, ACC = "equal_donor_macro_recall", "accuracy"
MARG = 3.5            # outer margin [mm]
ML = 10.5             # room for y tick labels and y label, left of the first axes of a block [mm]
HALF_W = 84.5         # width of a half-page block [mm]
X_LEFT, X_RIGHT = MARG, MARG + HALF_W + 4.0
FULL_W = fs.WIDTH_MM - 2 * MARG
HEAD = 8.2            # panel letter line to top of axes when the axes carry cohort strips [mm]
HEAD_PLAIN = 4.9      # the same without strips [mm]
MINUS = "−"


def signed(v, nd=1):
    """Signed number with a true minus sign; a value that rounds to zero is written without a sign."""
    if round(float(v), nd) == 0:
        return ("%." + str(nd) + "f") % 0
    return (("%+." + str(nd) + "f") % v).replace("-", MINUS)


def excl0(lo, hi):
    return bool(lo > 0 or hi < 0)


def triple(page, x0, y, h, width=HALF_W, gap=2.6, sharey=True, sharex=True):
    """Three cohort facets in a block that starts at x0 [mm]; returns the axes in the order blood, skin, lung."""
    w = (width - ML - 2 * gap) / 3
    axs = []
    for i in range(3):
        kw = {}
        if axs and sharey:
            kw["sharey"] = axs[0]
        if axs and sharex:
            kw["sharex"] = axs[0]
        ax = page.ax(x0 + ML + i * (w + gap), y, w, h, **kw)
        if i and sharey:
            ax.tick_params(labelleft=False)
        axs.append(ax)
    return axs


def strips(page, axs, n=True, unit=None):
    for ax, c in zip(axs, fs.COHORTS):
        H.strip(page, ax, c, right=(unit[c] if unit else H.donors(c)) if n else None)


def key_entries(shapes=True, mean=False):
    """Handles and labels of the marker key: interval rule, baseline shape and (optionally) the white mean marker."""
    g = fs.NEUTRAL["axis"]
    def mk(m, filled):
        return Line2D([], [], marker=m, ls="none", ms=3.4, mfc=g if filled else "white", mec=g, mew=0.8)
    hs = [(mk("o", True), mk("s", True)), (mk("o", False), mk("s", False))]
    ls = ["95% interval excludes 0", "interval includes 0"]
    if shapes:
        hs += [(mk("o", True), mk("o", False)), (mk("s", True), mk("s", False))]
        ls += ["encoder minus " + fs.REP_LABEL["expression"], "encoder minus " + fs.REP_LABEL["expression_r5000ps"]]
    if mean:
        hs += [Line2D([], [], marker="o", ls="-", lw=0.9, color=g, ms=3.3, mfc="white", mec=g, mew=0.9)]
        ls += ["white marker: mean with 95% interval"]
    return hs, ls


def legends(page, shapes=True, key_top=True, y_rep=3.3, y_key=6.9):
    """Representation legend at the top and, if key_top, one key line under it (interval rule; marker shape = baseline)."""
    fig = page.fig
    fs.rep_legend(fig, y=page.fy(y_rep), borderaxespad=0, borderpad=0)
    if key_top:
        hs, ls = key_entries(shapes)
        fig.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, page.fy(y_key)), ncol=len(hs), handletextpad=0.4, columnspacing=1.6,
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)}, handlelength=1.9, borderaxespad=0, borderpad=0)


def key_block(page, x, y, shapes=True, mean=True):
    """The same key as a compact block (one entry per line) with its top-left corner at x, y [mm]."""
    hs, ls = key_entries(shapes, mean)
    page.fig.legend(hs, ls, loc="upper left", bbox_to_anchor=(page.fx(x), page.fy(y)), ncol=1, handletextpad=0.5, labelspacing=0.32,
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)}, handlelength=1.9, borderaxespad=0, borderpad=0)


def clean_x(ax):
    ax.tick_params(axis="x", length=0, labelbottom=False)


def qa(page, log, min_margin=2.0):
    """Report text outside the page or closer than min_margin mm to its edge, text under 5.5 pt, rotated text other than
    y labels / 30-40 degree tick labels, and overlapping pairs of text boxes."""
    fig = page.fig
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 25.4
    W, Hh = page.W * px, page.H * px
    items = []
    def take(t, kind):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            return
        bb = t.get_window_extent(r)
        if bb.width <= 0 or bb.height <= 0:
            return
        items.append((t, bb, s.replace("\n", " / "), kind))
    for t in fig.texts:
        take(t, "fig")
    for lg in fig.legends:
        for t in lg.get_texts():
            take(t, "legend")
    for ax in fig.axes:
        for t in ax.texts:
            take(t, "text")
        if ax.get_legend():
            for t in ax.get_legend().get_texts():
                take(t, "legend")
        if not ax.axison:
            continue
        take(ax.xaxis.label, "xlabel"); take(ax.yaxis.label, "ylabel")
        for axis, kind in ((ax.xaxis, "xtick"), (ax.yaxis, "ytick")):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks():
                if lo - 1e-9 <= tk.get_loc() <= hi + 1e-9 and tk.label1.get_visible():
                    take(tk.label1, kind)
    out = []
    for t, bb, s, kind in items:
        if bb.x0 < min_margin * px or bb.y0 < min_margin * px or bb.x1 > W - min_margin * px or bb.y1 > Hh - min_margin * px:
            out.append("EDGE     '%s' (%s) reaches %.1f/%.1f/%.1f/%.1f mm from left/right/top/bottom edge" % (
                s[:40], kind, bb.x0 / px, (W - bb.x1) / px, (Hh - bb.y1) / px, bb.y0 / px))
        if t.get_fontsize() < 5.49:
            out.append("SMALL    '%s' (%s) %.1f pt" % (s[:40], kind, t.get_fontsize()))
        rot = t.get_rotation() % 360
        if rot not in (0.0,) and not (kind == "ylabel" and rot == 90) and not (kind == "xtick" and 30 <= rot <= 40):
            out.append("ROTATED  '%s' (%s) %.0f deg" % (s[:40], kind, rot))
    n = len(items)
    for i in range(n):
        a = items[i][1]
        for j in range(i + 1, n):
            b = items[j][1]
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 0.6 and min(a.y1, b.y1) - max(a.y0, b.y0) > 0.6:
                out.append("OVERLAP  '%s' (%s) x '%s' (%s) near x %.0f mm, y %.0f mm from top" % (
                    items[i][2][:30], items[i][3], items[j][2][:30], items[j][3], a.x0 / px, (Hh - a.y1) / px))
    axo = []
    for ax in fig.axes:
        p = ax.get_position()
        if p.x0 * page.W < MARG - 0.05 or p.x1 * page.W > page.W - MARG + 0.05:
            axo.append("AXES     axes at x %.1f-%.1f mm leaves the %.1f mm margin" % (p.x0 * page.W, p.x1 * page.W, MARG))
    out += axo
    log.info("layout QA: %d text items checked, %d findings" % (n, len(out)))
    for o in out:
        log.info(o)
    return out
