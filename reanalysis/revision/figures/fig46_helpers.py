"""Helpers shared by fig4_final.py and fig6_final.py, on top of figstyle3 only (no other helper module).
Geometry, file handling and number checks live here; every colour, font size, marker rule and display name comes
from figstyle3. (The figstyle2 version used by the earlier Figure 6 script is kept as fig46_helpers_fs2.py.)"""
import os
import numpy as np
import pandas as pd
import figstyle3 as fs

FIG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../revision/figures_v1
R = os.path.dirname(FIG)                                             # .../revision
R0 = os.path.dirname(R)                                              # .../as_revision_20261102
E1 = R + "/E1_scale_readout/results/tables/"
E1B = R + "/E1b_expression_r5000ps/results/tables/"
E2 = R + "/E2_expression_factorial/results/"
E2B = R + "/E2b_embedding_pcs/results/"
DL = R + "/D_lung_encoders/results/tables/"
DER = FIG + "/derived/"
ENC = ["geneformer", "scgpt", "uce4", "uce33"]
MR, ACC = "equal_donor_macro_recall", "accuracy"
MARG = fs.MARGIN_MM   # outer margin [mm]
ML = 9.3              # room for y tick labels and the y label, left of the first axes of a block [mm]
HALF_W = 85.0         # width of a half-page block [mm]
X_LEFT, X_RIGHT = MARG, MARG + HALF_W + 3.0
FULL_W = fs.WIDTH_MM - 2 * MARG
HEAD = 8.2            # top of a panel head to the top of its axes when the axes carry cohort strips [mm]
HEAD_PLAIN = 5.0      # the same without strips [mm]
PT = 72 / 25.4


def rd(p, **k):
    return pd.read_csv(p, sep="\t", **k)


def excl0(lo, hi):
    return bool(lo > 0 or hi < 0)


class Page:
    """A 180 mm wide figure addressed in millimetres from its top-left corner."""

    def __init__(self, height_mm):
        self.W, self.H = float(fs.WIDTH_MM), float(height_mm)
        self.fig = fs.figure(height_mm)

    def ax(self, x, y, w, h, **kw):
        return fs.axes_mm(self.fig, x, y, w, h, **kw)

    def head(self, letter, x, y, title=None):
        fs.panel_head(self.fig, x, y, letter, title)

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", fs.FS["label"]); kw.setdefault("ha", "left"); kw.setdefault("va", "top")
        return self.fig.text(x / self.W, 1 - y / self.H, s, **kw)

    def ax_mm(self, ax):
        bb = ax.get_position()
        return bb.width * self.W, bb.height * self.H


def triple(page, x0, y, h, width=HALF_W, gap=1.4, sharey=True, sharex=True, ml=ML, weights=None):
    """Three cohort facets in a block that starts at x0 [mm] (`ml` mm of it left of the first axes for tick labels and the
    y label); `weights` makes the facet widths proportional (e.g. to the span of a log axis, so that every facet has the
    same millimetres per doubling). Returns the axes in the order blood, skin, lung."""
    wt = np.ones(3) if weights is None else np.asarray(weights, float)
    ws = (width - ml - 2 * gap) * wt / wt.sum()
    xs = x0 + ml + np.r_[0, np.cumsum(ws[:-1] + gap)]
    axs = []
    for i in range(3):
        kw = {}
        if axs and sharey:
            kw["sharey"] = axs[0]
        if axs and sharex:
            kw["sharex"] = axs[0]
        ax = page.ax(xs[i], y, ws[i], h, **kw)
        if i and sharey:
            ax.tick_params(labelleft=False)
        axs.append(ax)
    return axs


def strips(axs, right=None):
    """Cohort strips on three facets. Amendment 2026-11-30: a strip carries only the cohort name (n goes to the caption);
    `right` (dict cohort -> text) is kept for compatibility and is empty by default."""
    for ax, c in zip(axs, fs.COHORTS):
        fs.cohort_strip(ax, c, right="" if right is None else right[c])


def ticks(ax, axis, step):
    """Major ticks at the multiples of `step` inside the current limits, and nowhere else (no hidden labels)."""
    lo, hi = sorted(ax.get_ylim() if axis == "y" else ax.get_xlim())
    t = [v for v in np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-9, step)]
    from matplotlib.ticker import FixedLocator
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_locator(FixedLocator(t))
    return t


def no_x(ax):
    ax.tick_params(axis="x", length=0, labelbottom=False)


def key_line(page, x, y, handles, ha="left", ncol=None, handlelength=1.0, columnspacing=1.2):
    """One-line key of a single panel (amendment 2026-11-30: no figure key at the top; a panel whose encoding cannot be
    labelled directly gets at most one line, inside or directly beside it). (x, y) = page mm of the left (or right, with
    ha='right') end and the vertical centre of the line. ncol=1 stacks the entries (a key inside a narrow plot)."""
    from matplotlib.legend import Legend
    leg = Legend(page.fig, handles, [h.get_label() for h in handles], loc="center left" if ha == "left" else "center right",
                 bbox_to_anchor=(x / page.W, 1 - y / page.H), bbox_transform=page.fig.transFigure,
                 ncol=len(handles) if ncol is None else ncol, frameon=False,
                 fontsize=fs.FS["key"], handlelength=handlelength, handletextpad=0.4, columnspacing=columnspacing, borderpad=0, borderaxespad=0,
                 labelspacing=0.3)
    page.fig.add_artist(leg)
    return leg


def spread(values, min_sep, lo=None, hi=None):
    """Label positions moved apart to at least min_sep, order preserved, optionally kept within [lo, hi]."""
    v = np.asarray(values, float)
    order = np.argsort(v, kind="stable")
    pos = v[order].copy()
    for _ in range(500):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < min_sep - 1e-9:
                pos[i - 1] -= (min_sep - d) / 2
                pos[i] += (min_sep - d) / 2
                moved = True
        if lo is not None and pos[0] < lo:
            pos += lo - pos[0]; moved = True
        if hi is not None and pos[-1] > hi:
            pos -= pos[-1] - hi; moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


def end_labels(page, ax, ends, size=None, sep_mm=2.5, lead_mm=1.6, elbow_mm=None, above_mm=-1.2):
    """Direct labels at the line ends, right of the axes: ends = list of (y_end, text, colour) in data units of `ax`.
    Labels are moved apart to sep_mm (order of the line ends kept) and joined to their line end at the axes edge by a short
    connector in the line colour. elbow_mm: the connector first runs horizontally at the height of the line end for this many
    mm, then slopes to the label (leaders of close line ends do not bundle). above_mm: how far the top label may sit above
    the top of the axes (negative = below). Returns the label positions (data units)."""
    size = fs.FS["tick"] if size is None else size
    w_mm, h_mm = page.ax_mm(ax)
    y0, y1 = ax.get_ylim()
    per_mm = (y1 - y0) / h_mm
    ys = spread([e[0] for e in ends], sep_mm * per_mm, lo=y0 + 1.2 * per_mm, hi=y1 + above_mm * per_mm)
    tr = ax.get_yaxis_transform()
    for (ye, txt, col), yl in zip(ends, ys):
        if elbow_mm is None:
            px, py = [1.0 + 0.25 / w_mm, 1.0 + lead_mm / w_mm], [ye, yl]
        else:
            px, py = [1.0 + 0.25 / w_mm, 1.0 + elbow_mm / w_mm, 1.0 + lead_mm / w_mm], [ye, ye, yl]
        ax.plot(px, py, transform=tr, color=col, lw=fs.LW["connector"], clip_on=False,
                solid_capstyle="round", solid_joinstyle="round")
        ax.text(1.0 + (lead_mm + 0.5) / w_mm, yl, txt, transform=tr, color=col, fontsize=size, ha="left", va="center", clip_on=False)
    return ys


class Source:
    """Collects the values drawn in each panel and writes final/source_data/<figure><panel>.tsv."""

    def __init__(self, figure_name):
        self.name = figure_name
        self.dir = os.path.join(FIG, "final", "source_data")
        os.makedirs(self.dir, exist_ok=True)
        self.rows = {}

    def add(self, panel, **row):
        self.rows.setdefault(panel, []).append(row)

    def write(self, remove=()):
        out = []
        for panel, rows in sorted(self.rows.items()):
            path = os.path.join(self.dir, f"{self.name}{panel}.tsv")
            pd.DataFrame(rows).to_csv(path, sep="\t", index=False, float_format="%.6g")
            out.append((path, len(rows)))
        for panel in remove:                       # files of panels that no longer exist
            path = os.path.join(self.dir, f"{self.name}{panel}.tsv")
            if os.path.exists(path) and panel not in self.rows:
                os.remove(path)
                out.append((path + " (removed)", 0))
        return out


class Checks:
    def __init__(self):
        self.lines = []

    def num(self, name, got, want, tol):
        self.lines.append(f"{'OK      ' if abs(got - want) <= tol else 'MISMATCH'} {name}: file {got:.4f} expected {want}")

    def same(self, name, got, want):
        self.lines.append(f"{'OK      ' if got == want else 'MISMATCH'} {name}: file {got} expected {want}")

    def info(self, s):
        self.lines.append("INFO     " + s)

    def finish(self, path):
        with open(path, "w") as fh:
            fh.write("\n".join(self.lines) + "\n")
        n = sum(l.startswith("MISMATCH") for l in self.lines)
        print("\n".join(l for l in self.lines if not l.startswith("OK")))
        print(f"checks: {sum(l.startswith('OK') for l in self.lines)} OK, {n} MISMATCH")
        return n


def save(page, stem, checks):
    """fs.save (audit, then PDF and PNG); the audit report is copied into the check log. Errors still raise."""
    try:
        rep = fs.save(page.fig, stem, strict=False)
    except Exception as e:                      # pragma: no cover
        checks.info("audit could not run: %r" % (e,)); raise
    m = rep["margins_mm"]
    checks.info("audit: page %.1f x %.1f mm; clear page L %.1f R %.1f T %.1f B %.1f mm; %d error(s), %d warning(s)" % (
        page.W, page.H, m["left"], m["right"], m["top"], m["bottom"], len(rep["errors"]), len(rep["warnings"])))
    for e in rep["errors"]:
        checks.info("audit ERROR: " + e)
    for w in rep["warnings"]:
        checks.info("audit warning: " + w)
    return rep
