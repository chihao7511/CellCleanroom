"""Layout and bookkeeping helpers shared by the final figure scripts (Figures 4-7 and S1 import this module).
Only geometry and file handling live here; colours, fonts, sizes, marker rules and names come from figstyle3.
Public names are kept stable across style versions: R, FIG, PT, CONFIG_COLOR, Page, strip, donors, beeswarm, spread,
blend, text_color_on, Source, Checks, report_page (plus banner, place_labels, group_rows added for figstyle3)."""
import os
import numpy as np
import pandas as pd
import figstyle3 as fs

R = "/path/to/cellcleanroom_work/work/as_revision_20261102"
FIG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PT = 72 / 25.4  # points per mm
# The two families of expression configurations in Figure 5 (values live in figstyle3.CONFIG_COLOR)
CONFIG_COLOR = {"genes": fs.CONFIG_COLOR["standardized_genes"], "pcs": fs.CONFIG_COLOR["pcs_50"]}


class Page:
    """A 180 mm wide figure addressed in millimetres from the top-left corner."""

    def __init__(self, height_mm):
        self.W, self.H = float(fs.WIDTH_MM), float(height_mm)
        self.fig = fs.figure(height_mm)

    def ax(self, x, y, w, h, **kw):
        return fs.axes_mm(self.fig, x, y, w, h, **kw)

    def fx(self, x):
        return x / self.W

    def fy(self, y):
        return 1 - y / self.H

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", fs.FS["label"])
        kw.setdefault("ha", "left")
        kw.setdefault("va", "top")
        return self.fig.text(x / self.W, 1 - y / self.H, s, **kw)

    def panel(self, letter, x, y, title=None):
        """Panel letter at (x, y) and the title on the same baseline (fs.panel_head: at most 60 characters, no key)."""
        fs.panel_head(self.fig, x, y, letter, title)

    def ax_mm(self, ax):
        bb = ax.get_position()
        return bb.width * self.W, bb.height * self.H


def strip(page, ax, cohort, right=None, text=None, h=3.4, pad=0.7):
    """Cohort strip (fs.cohort_strip). right=None leaves the right slot empty; pass donors(cohort) or one other short item."""
    fs.cohort_strip(ax, cohort, right="" if right is None else right, text=text, height_mm=h, pad_mm=pad)


def banner(page, y, text, right="", x=None, w=None):
    """Section banner across the page: the strip geometry in neutral ink (same height, gap and accent as a cohort strip)."""
    x = fs.MARGIN_MM if x is None else x
    w = page.W - 2 * fs.MARGIN_MM if w is None else w
    ax = page.ax(x, y + 4.1, w, 0.01)
    ax.axis("off")
    fs.cohort_strip(ax, None, right=right, text=text, color=fs.NEUTRAL["axis"])
    return y + 4.1


def donors(cohort):
    return fs.fmt_n(fs.COHORT_DONORS[cohort], "donors")


def beeswarm(page, ax, x0, y, size_pt, step=0.5):
    """x positions (data units) so that markers of diameter size_pt do not overlap; axis limits must be final."""
    w_mm, h_mm = page.ax_mm(ax)
    xr = abs(np.diff(ax.get_xlim())[0]) / (w_mm * PT)
    yr = abs(np.diff(ax.get_ylim())[0]) / (h_mm * PT)
    dx, dy = size_pt * xr, size_pt * yr
    y = np.asarray(y, float)
    placed, out = [], np.zeros(len(y))
    for i in np.argsort(y, kind="stable"):
        hit = None
        for k in range(0, 80):
            for cnd in ([0.0] if k == 0 else [k * dx * step, -k * dx * step]):
                if all(((cnd - px) / dx) ** 2 + ((y[i] - py) / dy) ** 2 >= 1.0 for px, py in placed):
                    hit = cnd
                    break
            if hit is not None:
                break
        placed.append((hit, y[i]))
        out[i] = hit
    return x0 + out


def spread(values, min_sep, lo=None, hi=None):
    """Move label positions apart so that neighbours are at least min_sep apart; order is preserved. Optional bounds."""
    v = np.asarray(values, float)
    order = np.argsort(v, kind="stable")
    pos = v[order].copy()
    for _ in range(400):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < min_sep - 1e-9:
                s = (min_sep - d) / 2
                pos[i - 1] -= s
                pos[i] += s
                moved = True
        if lo is not None and pos[0] < lo:
            pos += lo - pos[0]
            moved = True
        if hi is not None and pos[-1] > hi:
            pos -= pos[-1] - hi
            moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


def blend(c1, c2=None, white=0.0):
    """Mix two colours (equal parts) and lighten towards white by the given fraction."""
    import matplotlib.colors as mc
    a = np.array(mc.to_rgb(c1))
    if c2 is not None:
        a = (a + np.array(mc.to_rgb(c2))) / 2
    return mc.to_hex(a + (1 - a) * white)


def text_color_on(rgba):
    """White or ink, whichever contrasts more with the fill (fs.ink_on)."""
    return fs.ink_on(rgba)


def place_labels(page, ax, items, obstacles=(), size=None, leader_from=2.4, force=False):
    """Direct labels with automatic placement. items: list of (x, y, text, colour) in data coordinates; obstacles: further
    (x, y, radius_mm) points to keep clear. Candidates are tried near the marker first, then further out with a thin
    leader line. Returns the indices that could not be placed (force=True places them at the least crowded candidate)."""
    size = fs.FS["tick"] + 0.5 if size is None else size
    w_mm, h_mm = page.ax_mm(ax)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    kx, ky = w_mm / (x1 - x0), h_mm / (y1 - y0)
    mm = lambda x, y: ((x - x0) * kx, (y - y0) * ky)
    obs = [(*mm(x, y), 1.0) for x, y, _, _ in items] + [(*mm(x, y), r) for x, y, r in obstacles]
    cands = []
    for rad in (1.6, 3.2, 5.0, 7.0, 9.0, 11.0):
        d = rad * 0.72
        cands += [(rad, 0, "left", "center"), (-rad, 0, "right", "center"), (0, rad, "center", "bottom"), (0, -rad, "center", "top"),
                  (d, d, "left", "bottom"), (-d, d, "right", "bottom"), (d, -d, "left", "top"), (-d, -d, "right", "top")]
    boxes, failed = [], []
    for i, (x, y, txt, col) in enumerate(items):
        px, py = mm(x, y)
        tw, th = 0.55 * size * len(txt) / PT, 1.15 * size / PT          # generous text box (ascenders and descenders)
        best = None
        for dx, dy, ha, va in cands:
            bx = px + dx - (tw if ha == "right" else tw / 2 if ha == "center" else 0)
            by = py + dy - (th if va == "top" else th / 2 if va == "center" else 0)
            box = (bx, by, bx + tw, by + th)
            if box[0] < 0.6 or box[2] > w_mm - 0.6 or box[1] < 0.6 or box[3] > h_mm - 0.6:
                continue
            hits = sum(box[0] - r < ox < box[2] + r and box[1] - r < oy < box[3] + r for ox, oy, r in obs
                       if not (abs(ox - px) < 1e-6 and abs(oy - py) < 1e-6))
            hits += sum(not (box[2] < b[0] - 0.4 or box[0] > b[2] + 0.4 or box[3] < b[1] - 0.4 or box[1] > b[3] + 0.4) for b in boxes)
            if best is None or hits < best[0]:
                best = (hits, dx, dy, ha, va, box)
            if hits == 0:
                break
        if best is None or (best[0] > 0 and not force):
            failed.append(i)
            continue
        _, dx, dy, ha, va, box = best
        boxes.append(box)
        far = (dx * dx + dy * dy) ** 0.5 > leader_from
        ax.annotate(txt, (x, y), xytext=(dx * PT, dy * PT), textcoords="offset points", ha=ha, va=va, fontsize=size, color=col, zorder=7,
                    arrowprops=dict(arrowstyle="-", color=col, lw=fs.LW["hair"] + 0.1, shrinkA=0.5, shrinkB=1.6) if far else None)
    return failed


class Source:
    """Collects the values drawn in each panel and writes final/source_data/<figure><panel>.tsv."""

    def __init__(self, figure_name):
        self.name = figure_name
        self.dir = os.path.join(FIG, "final", "source_data")
        os.makedirs(self.dir, exist_ok=True)
        self.rows = {}

    def add(self, panel, **row):
        self.rows.setdefault(panel, []).append(row)

    def write(self, remove_stale=False):
        """remove_stale=True deletes <figure><letter>.tsv files of panels that are no longer written."""
        out, kept = [], set()
        for panel, rows in sorted(self.rows.items()):
            path = os.path.join(self.dir, f"{self.name}{panel}.tsv")
            pd.DataFrame(rows).to_csv(path, sep="\t", index=False, float_format="%.6g")
            kept.add(os.path.basename(path))
            out.append((path, len(rows)))
        if remove_stale:
            for f in sorted(os.listdir(self.dir)):
                stem = f[:-4] if f.endswith(".tsv") else ""
                if stem.startswith(self.name) and len(stem) == len(self.name) + 1 and stem[-1].isalpha() and f not in kept:
                    os.remove(os.path.join(self.dir, f))
                    print("removed stale source data", f)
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


def report_page(fig, stem, strict=True):
    """Save through fs.save (audit of margins, font sizes, titles and the fill rule; raises on an error) and print the page size."""
    w, h = fig.get_size_inches()
    print("page %.1f x %.1f mm" % (w * 25.4, h * 25.4))
    return fs.save(fig, stem, strict=strict)
