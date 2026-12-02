#!/usr/bin/env python
"""Table of Contents graphic (Advanced Science): 55 mm wide x 50 mm high, PDF + 600 dpi PNG.

A reduced Figure 5D for the blood cohort (fine labels): the 32 expression configurations of the factorial experiment as
grey points (one column, packed side by side where values are close), the four encoders as coloured horizontal lines
labelled directly, and a bracket over the range of the configurations. Every value is read from
final/source_data/Figure5D.tsv; style from figstyle3 (colours REP_COLOR, Liberation Sans, all text >= 6 pt).
Output: final/TOC_graphic.{pdf,png}; log: logs/toc_graphic.log (stdout).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle3 as fs  # noqa: E402

fs.apply()
BASE = HERE.parent
OUT = BASE / "final"
W_MM, H_MM = 55.0, 50.0
F_TICK, F_LAB = 6.0, 6.5                                   # final size = print size; nothing under 6 pt

# ------------------------------------------------------------------ values
d = pd.read_csv(OUT / "source_data" / "Figure5D.tsv", sep="\t")
d = d[d.cohort == "blood"]
cfg = d[d.kind == "expression configuration"].macro_recall_percent.to_numpy(float)
enc = d[d.kind == "encoder"].set_index("name").macro_recall_percent
rng = float(d[d.name == "range"].macro_recall_percent.iloc[0])
assert len(cfg) == 32 and len(enc) == 4
assert abs((cfg.max() - cfg.min()) - rng) < 1e-3, (cfg.max() - cfg.min(), rng)
assert round(rng, 1) == 17.9
ENC = [("Geneformer", "geneformer"), ("scGPT", "scgpt"), ("UCE 4-layer", "uce4"), ("UCE 33-layer", "uce33")]
print("blood, fine labels, macro recall [%]: configurations", round(cfg.min(), 2), "to", round(cfg.max(), 2), "| range", round(rng, 2))
for nm, _ in ENC:
    print(f"  {nm}: {enc[nm]:.2f}; configurations below it: {(cfg < enc[nm]).sum()} of 32")

# ------------------------------------------------------------------ page and axes (x in page millimetres inside the axes)
fig = plt.figure(figsize=(W_MM * fs.MM, H_MM * fs.MM))
AX_L, AX_B, AX_T, AX_R = 9.6, 2.0, 2.0, 1.5               # mm
ax = fig.add_axes([AX_L / W_MM, AX_B / H_MM, (W_MM - AX_L - AX_R) / W_MM, (H_MM - AX_B - AX_T) / H_MM])
XW = W_MM - AX_L - AX_R
YLO, YHI = 46.0, 80.0
ax.set_xlim(0, XW); ax.set_ylim(YLO, YHI)
ax.spines["bottom"].set_visible(False); ax.set_xticks([])
ax.set_yticks([50, 60, 70, 80]); ax.tick_params(axis="y", labelsize=F_TICK, length=2)
ax.set_ylabel("Macro recall [%]", fontsize=F_LAB, labelpad=2)
for y in (50, 60, 70, 80):
    ax.axhline(y, color=fs.NEUTRAL["grid"], lw=fs.LW["hair"], zorder=0)

# grey points: one column; points closer than one marker diameter are set side by side (deterministic packing)
X0, DOT_MM = 15.0, 1.35                                    # column centre [mm], marker diameter [mm]
mm_per_pt = (H_MM - AX_B - AX_T) / (YHI - YLO)
xs, placed = np.zeros(len(cfg)), []
for i in np.argsort(cfg):
    for k in (0, 1, -1, 2, -2, 3, -3):
        x = X0 + k * DOT_MM * 0.95
        if all((x - px) ** 2 + ((cfg[i] - py) * mm_per_pt) ** 2 >= (DOT_MM * 0.95) ** 2 for px, py in placed):
            break
    xs[i] = x; placed.append((x, cfg[i]))
ax.scatter(xs, cfg, s=(DOT_MM * 72 / 25.4) ** 2, c=fs.REP_COLOR["expression"],
           edgecolors="white", linewidths=0.25, zorder=3)
ax.text(X0, cfg.max() + 1.6, "32 expression\nconfigurations", ha="center", va="bottom", fontsize=F_TICK, color=fs.NEUTRAL["muted_text"],
        linespacing=1.0)

# bracket over the range of the configurations, left of the column
BX = X0 - 4.6
ax.plot([BX + 0.9, BX, BX, BX + 0.9], [cfg.max(), cfg.max(), cfg.min(), cfg.min()], color=fs.NEUTRAL["ink"], lw=fs.LW["connector"],
        solid_capstyle="butt", zorder=2)
ax.text(BX - 0.7, (cfg.max() + cfg.min()) / 2, f"{rng:.1f}-point range", rotation=90, ha="right", va="center", fontsize=F_TICK)

# encoders: a coloured line across the column, labelled at its right end
L0, L1, LX = X0 - 3.4, X0 + 6.2, X0 + 8.6
lab_y = {nm: enc[nm] for nm, _ in ENC}
MIN_SEP = 2.75 / mm_per_pt                                 # label pitch [points of recall] for 6.5 pt text
order = sorted(lab_y, key=lab_y.get)
for a_, b_ in zip(order, order[1:]):                       # spread labels that would touch, symmetric about their pair mean
    if lab_y[b_] - lab_y[a_] < MIN_SEP:
        m_ = (lab_y[a_] + lab_y[b_]) / 2
        lab_y[a_], lab_y[b_] = m_ - MIN_SEP / 2, m_ + MIN_SEP / 2
for nm, key in ENC:
    col = fs.REP_COLOR[key]
    ax.plot([L0, L1], [enc[nm]] * 2, color=col, lw=1.6, solid_capstyle="butt", zorder=4)
    ax.plot([L1, LX - 0.5], [enc[nm], lab_y[nm]], color=col, lw=fs.LW["hair"], zorder=4)
    ax.text(LX, lab_y[nm], nm, ha="left", va="center_baseline", fontsize=F_LAB, color=col, fontweight="bold")

rep = fs.save(fig, str(OUT / "TOC_graphic"), margin_mm=1.0)
fig.savefig(str(OUT / "TOC_graphic.png"), dpi=600)         # replaces the 300 dpi PNG written by fs.save
from PIL import Image  # noqa: E402
im = Image.open(OUT / "TOC_graphic.png")
print("PNG", im.size, "px at 600 dpi =", round(im.size[0] / 600 * 25.4, 2), "x", round(im.size[1] / 600 * 25.4, 2), "mm; errors", len(rep["errors"]),
      "warnings", len(rep["warnings"]))
