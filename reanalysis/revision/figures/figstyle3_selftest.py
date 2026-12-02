"""Self-test of figstyle3: renders one page that exercises every helper and palette, audits it, checks that the audit
catches the four rule violations it is meant to catch, and tests every palette for separability under simulated
protanopia and deuteranopia (tritanopia is reported for information).

    python -B scripts/figstyle3_selftest.py

Writes selftest/figstyle3_selftest.png, .pdf and logs/figstyle3_selftest.txt next to the scripts folder.
Colour-vision simulation: Machado, Oliveira & Fernandes (2009), severity 1.0, applied in linear RGB; colour difference:
CIEDE2000. Thresholds: < 10 collapse, 10-15 weak, >= 15 separable.
"""
import itertools
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle3 as fs  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "selftest")
LOG = os.path.join(ROOT, "logs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(LOG, exist_ok=True)
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


# ------------------------------------------------------------------ colour science
CVD = {"normal": np.eye(3),
       "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
       "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
       "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])}
XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])


def to_lin(c):
    c = np.array(to_rgb(c))
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def simulate(c, vision):
    return to_hex(to_srgb(CVD[vision] @ to_lin(c)))


def lab(c, vision="normal"):
    x = (XYZ @ np.clip(CVD[vision] @ to_lin(c), 0, 1)) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(x > 216 / 24389, np.cbrt(x), (24389 / 27 * x + 16) / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def de00(l1, l2):
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1 = np.degrees(np.arctan2(b1, a1p)) % 360
    h2 = np.degrees(np.arctan2(b2, a2p)) % 360
    dh = h2 - h1
    if C1p * C2p == 0:
        dh = 0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hm = h1 + h2
    elif abs(h1 - h2) <= 180:
        hm = (h1 + h2) / 2
    elif h1 + h2 < 360:
        hm = (h1 + h2 + 360) / 2
    else:
        hm = (h1 + h2 - 360) / 2
    T = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6))
         - 0.20 * np.cos(np.radians(4 * hm - 63)))
    dth = 30 * np.exp(-((hm - 275) / 25) ** 2)
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return float(np.sqrt(((L2 - L1) / Sl) ** 2 + ((C2p - C1p) / Sc) ** 2 + (dH / Sh) ** 2 + Rt * ((C2p - C1p) / Sc) * (dH / Sh)))


def pair_delta(a, b):
    return {v: de00(lab(a, v), lab(b, v)) for v in CVD}


def grade(d):
    m = min(d["normal"], d["protan"], d["deutan"])
    return ("COLLAPSE" if m < 10 else "weak" if m < 15 else "ok"), m


def check_palette(title, pal, show=3):
    rows = []
    for a, b in itertools.combinations(pal, 2):
        d = pair_delta(pal[a], pal[b])
        g, m = grade(d)
        rows.append((m, g, a, b, d))
    rows.sort(key=lambda r: r[0])
    worst = rows[0]
    say(f"{title}: {len(pal)} colours, minimum CIEDE2000 over normal/protan/deutan = {worst[0]:.1f} -> {worst[1]}")
    for m, g, a, b, d in rows[:show]:
        say(f"    {a} vs {b}: normal {d['normal']:.1f}, protan {d['protan']:.1f}, deutan {d['deutan']:.1f}, tritan {d['tritan']:.1f}  [{g}]")
    return rows


def check_cross(title, pa, pb, na, nb):
    rows = []
    for a in pa:
        for b in pb:
            if to_hex(pa[a]) == to_hex(pb[b]):
                continue
            d = pair_delta(pa[a], pb[b])
            g, m = grade(d)
            if m < 15:
                rows.append((m, g, f"{na}.{a}", f"{nb}.{b}", d))
    rows.sort(key=lambda r: r[0])
    if not rows:
        say(f"    {title}: {na} x {nb}: all pairs >= 15")
    for m, g, a, b, d in rows:
        say(f"    {title}: {a} vs {b}: normal {d['normal']:.1f}, protan {d['protan']:.1f}, deutan {d['deutan']:.1f}  [{g}]")
    return rows


# ------------------------------------------------------------------ the page
fs.apply()
rng = np.random.default_rng(1)
PAGE_H = 225
fig = fs.figure(PAGE_H)
L0 = fs.MARGIN_MM
RIGHT = fs.WIDTH_MM - fs.MARGIN_MM - 1.0
y = fs.key(fig, [fs.h_reps(), fs.h_shapes(), fs.h_fill(), fs.h_pair("cond_raw", "cond_harmony"),
                 fs.h_mean(unit_label="one donor"), fs.h_external(("scvi", "esm2"))])
enc = fs.REPS[2:]

# A. distribution rule + strips on axes of three widths (accent bar, strip height and gap must be identical)
fs.panel_head(fig, L0, y, "A", "Units, means and cohort strips on three axes widths")
top = y + 10.5
widths = {"blood": 52, "skin": 30, "lung": 16}
x = L0 + 9
for c in fs.COHORTS:
    ax = fs.axes_mm(fig, x, top, widths[c], 26)
    fs.cohort_strip(ax, c, right=None if c != "lung" else "")
    reps = fs.REPS if c == "blood" else fs.REPS[:4] if c == "skin" else fs.REPS[:2]
    for i, r in enumerate(reps):
        v = rng.normal(55 + 4 * i, 5, 40 if c == "blood" else 17)
        fs.units(ax, i, v, fs.REP_COLOR[r], seed=i)
        m, sd = v.mean(), 1.96 * v.std() / np.sqrt(len(v))
        fs.mean_marker(ax, i, m, fs.REP_COLOR[r], m - sd, m + sd)
    ax.set_xlim(-0.6, len(reps) - 0.4)
    ax.set_ylim(35, 90)
    ax.set_yticks([40, 60, 80])
    ax.set_xticks([])
    fs.light_grid(ax)
    if c == "blood":
        ax.set_ylabel(fs.LABEL["macro_recall"])
    else:
        ax.tick_params(labelleft=False)
    x += widths[c] + 5

# B. signed differences: fill rule, baseline shapes, flagged rows
bh = x + 2
fs.panel_head(fig, bh, y, "B", "Encoder minus expression baseline")
axB = fs.axes_mm(fig, bh + 21, top - 3.5, RIGHT - 6 - (bh + 21), 29.5)
est = {"geneformer": (-5.8, -20.3), "scgpt": (-12.0, -26.6), "uce4": (1.2, -0.4), "uce33": (0.3, 5.6)}
for i, r in enumerate(enc):
    for k, (b_, off) in enumerate((("expression", -0.17), ("expression_r5000ps", 0.17))):
        d = est[r][k]
        hw = 1.6 if abs(d) > 2 else 1.9
        fs.interval_marker(axB, d, i + off, d - hw, d + hw, fs.REP_COLOR[r], excludes_zero=abs(d) > hw, marker=fs.BASELINE_MARKER[b_])
fs.flag_rows(axB, 1.5, 2.5)
fs.zero_line(axB)
axB.set_ylim(3.6, -0.6)
axB.set_yticks(range(4))
axB.set_yticklabels([fs.name(r) for r in enc])
axB.tick_params(axis="y", length=0)
axB.set_xlim(-31, 10)
axB.set_xticks([-20, 0])
fs.light_grid(axB, "x")
axB.spines["left"].set_visible(False)
axB.set_xlabel(fs.diff_label())

# C. paired conditions: marker -> arrow -> smaller marker of the same colour; external comparator as a diamond
row2 = top + 26 + 13
fs.panel_head(fig, L0, row2, "C", "Raw and Harmony-corrected embeddings")
axC = fs.axes_mm(fig, L0 + 9, row2 + 7, 46, 30)
pts = {"expression": (0.50, 0.76, 0.66, 0.73), "geneformer": (0.49, 0.64, 0.70, 0.63), "scgpt": (0.47, 0.60, 0.68, 0.585),
       "uce4": (0.56, 0.705, 0.68, 0.70), "uce33": (0.52, 0.68, 0.64, 0.665)}
for r, (x0, y0, x1, y1) in pts.items():
    fs.paired(axC, x0, y0, x1, y1, fs.REP_COLOR[r])
    fs.direct_label(axC, x0, y0, fs.name(r, short=True), fs.REP_COLOR[r], dx_pt=-4, ha="right")
fs.level_marker(axC, 0.60, 0.78, fs.EXTERNAL_COLOR["scvi"], marker=fs.EXTERNAL_MARKER)
fs.direct_label(axC, 0.60, 0.78, fs.name("scvi", short=True), fs.EXTERNAL_COLOR["scvi"])
axC.set_xlim(0.33, 0.74)
axC.set_ylim(0.55, 0.81)
axC.set_xticks([0.4, 0.5, 0.6, 0.7])
axC.set_yticks([0.6, 0.7, 0.8])
axC.set_xlabel(fs.LABEL["batch_score"])
axC.set_ylabel(fs.LABEL["bio_score"])
fs.light_grid(axC, "both")

# D. paired lines (reference solid, alternative dashed with smaller markers, same colour), direct labels
dh = L0 + 9 + 46 + 7
fs.panel_head(fig, dh, row2, "D", "Original and matched composition")
axD = fs.axes_mm(fig, dh + 9, row2 + 7, 40, 30)
sizes = [0, 1, 2]
series = {"AIDA": ([82.1, 84.0, 85.1], [71.1, 73.3, 80.5]), "OneK1K": ([75.5, 75.4, 77.2], [75.9, 79.2, 81.0])}
for ref, (orig, mat) in series.items():
    c = fs.BLOOD_REF_COLOR[ref]
    axD.plot(sizes, orig, **fs.pair_style(c))
    axD.plot(sizes, mat, **fs.pair_style(c, alternative=True))
    fs.direct_label(axD, 2, orig[-1], fs.name("ref_" + ref.lower()), c, dx_pt=4)
axD.set_xlim(-0.25, 3.2)
axD.set_ylim(68, 88)
axD.set_xticks(sizes)
axD.set_xticklabels(["3,000", "6,000", "12,000"])
axD.set_yticks([70, 75, 80, 85])
fs.light_grid(axD)
axD.set_xlabel(fs.LABEL["reference_size"])
axD.set_ylabel(fs.LABEL["accuracy"])
axD.legend(handles=fs.h_pair("cond_original", "cond_matched"), loc="upper left", bbox_to_anchor=(-0.2, -0.36), ncol=2,
           columnspacing=1.2, handlelength=2.8)

# E. diverging heat map with clipped cells and 'includes 0' cells
eh = dh + 9 + 40 + 6
fs.panel_head(fig, eh, row2, "E", "Signed differences, limit 20")
axE = fs.axes_mm(fig, eh + 15, row2 + 7, RIGHT - (eh + 15), 20)
vals = np.array([[2.2, 1.2, 0.9, 5.8, 8.3, 12.2], [-1.9, -2.6, -2.8, -0.3, 1.1, 4.3],
                 [21.5, 20.6, 18.7, 28.2, 31.2, 35.7], [-17.8, -16.9, -14.4, -22.4, -23.2, -24.3]])
zero = np.zeros_like(vals, bool)
zero[1, 3] = zero[1, 4] = True
for i in range(vals.shape[0]):
    for j in range(vals.shape[1]):
        fs.heat_cell(axE, j, i, float(vals[i, j]), 20, includes_zero=bool(zero[i, j]))
axE.set_xlim(-0.5, 5.5)
axE.set_ylim(3.5, -0.5)
axE.set_yticks(range(4))
axE.set_yticklabels([fs.name(r, short=True) for r in enc])
axE.set_xticks(range(6))
axE.set_xticklabels(["k = 5", "15", "50", "k = 5", "15", "50"])
axE.tick_params(length=0)
for sp in axE.spines.values():
    sp.set_visible(False)
cax = fs.axes_mm(fig, eh + 15 + 8, row2 + 7 + 20 + 7.5, 26, 1.8)
fs.diverging_colorbar(fig, cax, 20, label=fs.diff_label())

# F. status counts (red = higher, petrol = lower, grey = includes 0)
row3 = row2 + 7 + 30 + 17
fs.panel_head(fig, L0, row3, "F", "Configurations by sign of the difference")
axF = fs.axes_mm(fig, L0 + 22, row3 + 7, 34, 18)
counts = {"geneformer": (0, 0, 32), "scgpt": (0, 2, 30), "uce4": (16, 5, 11), "uce33": (19, 5, 8)}
for i, r in enumerate(enc):
    left = 0
    for kk, n in zip(("higher", "tie", "lower"), counts[r]):
        if n:
            axF.barh(i, n, left=left, height=0.72, color=fs.STATUS_COLOR[kk], edgecolor="white", linewidth=0.5)
            if n >= 4:
                axF.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=fs.FS["annot"], color=fs.ink_on(fs.STATUS_COLOR[kk]))
        left += n
axF.set_ylim(3.6, -0.6)
axF.set_yticks(range(4))
axF.set_yticklabels([fs.name(r) for r in enc])
axF.tick_params(axis="y", length=0)
axF.set_xlim(0, 32)
axF.set_xticks([0, 16, 32])
axF.set_xlabel(fs.LABEL["configurations"])
axF.spines["left"].set_visible(False)
axF.legend(handles=fs.h_palette(fs.STATUS_COLOR, {"higher": "status_higher", "tie": "status_tie", "lower": "status_lower"}),
           loc="upper left", bbox_to_anchor=(-0.64, -0.5), ncol=3, columnspacing=1.0, handlelength=1.0)

# G. levels with interval, off-scale pointer, reference interval as hairlines
gh = L0 + 22 + 34 + 8
fs.panel_head(fig, gh, row3, "G", "Levels, off-scale values, reference interval")
axG = fs.axes_mm(fig, gh + 22, row3 + 7, 36, 18)
fs.reference_interval(axG, 59.6, 61.6, 60.6, orient="v")
for i, (r, v) in enumerate({"geneformer": 59.5, "scgpt": 60.8, "uce33": 60.5}.items()):
    fs.level_marker(axG, v, i, fs.REP_COLOR[r], v - 1.0, v + 1.0)
fs.level_marker(axG, 62.3, 3, fs.EXTERNAL_COLOR["esm2"], 61.2, 63.4, marker=fs.EXTERNAL_MARKER)
fs.off_scale(axG, 4, "left", fs.fmt_signed(-34.7), fs.CONTROL_COLOR["no_change"])
axG.set_ylim(4.6, -0.6)
axG.set_yticks(range(5))
axG.set_yticklabels([fs.name("geneformer"), fs.name("scgpt"), fs.name("uce33"), fs.name("esm2", short=True), fs.name("no_change")])
axG.tick_params(axis="y", length=0)
axG.set_xlim(57, 64)
axG.set_xticks([58, 60, 62, 64])
fs.light_grid(axG, "x")
axG.spines["left"].set_visible(False)
axG.set_xlabel(fs.LABEL["macro_recall"])

# H. count map (ink proportional to count, no data = white) and level map
hh = gh + 22 + 36 + 7
fs.panel_head(fig, hh, row3, "H", "Count and level maps")
axH = fs.axes_mm(fig, hh + 13, row3 + 7, RIGHT - (hh + 13), 18)
cnt = np.array([[706, 970, 14, 0, 24], [945, 116, 391, 75, 0], [8, 38, 95, 3605, 55]], float)
norm = fs.count_norm(1, 3605)
for i in range(3):
    for j in range(5):
        if cnt[i, j] > 0:
            fs.level_cell(axH, j, i, cnt[i, j], norm, cmap=fs.COUNT_CMAP, text=fs.fmt_int(cnt[i, j]))
        else:
            axH.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=fs.NEUTRAL["grid"], lw=0.5))
lv = [52.8, 57.7, 62.2, 70.0, 78.1]
nl = plt.Normalize(50, 80)
for j, v in enumerate(lv):
    fs.level_cell(axH, j, 3.4, v, nl)
axH.set_xlim(-0.5, 4.5)
axH.set_ylim(3.9, -0.5)
axH.set_xticks([])
axH.set_yticks([1, 3.4])
axH.set_yticklabels([fs.LABEL["cells"], "Level [%]"])
axH.tick_params(length=0)
for sp in axH.spines.values():
    sp.set_visible(False)

# I. every palette, as drawn and under simulated protanopia and deuteranopia
row4 = row3 + 7 + 18 + 17
fs.panel_head(fig, L0, row4, "I", "Palettes under normal vision, protanopia and deuteranopia")
pal_show = dict(fs.PALETTES)
pal_show["REP_COLOR tinted (not used)"] = {r: fs.tint(c, fs.PAIR_TINT) for r, c in fs.REP_COLOR.items()}
pal_show["SHADE"] = fs.SHADE
ph = 3.55
HI = ph * len(pal_show) + 4.5
axI = fs.axes_mm(fig, L0, row4 + 6.0, 180 - 2 * L0, HI)
axI.set_xlim(0, 173)
axI.set_ylim(HI, 0)
axI.axis("off")
blocks = [("normal", 42, "Normal vision"), ("protan", 88, "Protanopia, simulated"), ("deutan", 134, "Deuteranopia, simulated")]
for v, bx0, lab_ in blocks:
    axI.text(bx0, 1.8, lab_, fontsize=fs.FS["tick"] + 0.5, va="center", ha="left")
for k, (pname, pal) in enumerate(pal_show.items()):
    yy = 4.5 + k * ph
    axI.text(0, yy + ph / 2 - 0.25, pname, fontsize=fs.FS["tick"], va="center", ha="left")
    for v, bx0, _ in blocks:
        for i, (kk, c) in enumerate(pal.items()):
            axI.add_patch(Rectangle((bx0 + i * 5.4, yy + 0.3), 4.8, ph - 0.9, facecolor=simulate(c, v), edgecolor=fs.NEUTRAL["grid"], lw=0.3))

stem = os.path.join(OUT, "figstyle3_selftest")
rep = fs.save(fig, stem, strict=False)
say("== page audit ==")
say("margins [mm]:", rep["margins_mm"])
say("errors:", len(rep["errors"]))
for e in rep["errors"]:
    say("   ", e)
say("warnings:", len(rep["warnings"]))
for w in rep["warnings"]:
    say("   ", w)

# ------------------------------------------------------------------ the audit must catch what it is meant to catch
say("\n== negative test of audit() (each line must say caught) ==")
bad = fs.figure(40)
ab = bad.add_axes([0.0, 0.2, 0.5, 0.6])
ab.plot([0, 1], [0, 1], marker="o", mfc="white", mec=fs.REP_COLOR["uce33"], ls="none")          # ring outside interval_marker
ab.text(0.5, 0.5, "four-point text", fontsize=4)
ab.set_title("A title that explains the drawing at great length and is far beyond the limit of sixty characters", loc="left")
rb = fs.audit(bad)
tests = {"white-filled marker outside interval_marker": any("white-filled" in e for e in rb["errors"]),
         "text under 5.5 pt": any("text under" in e for e in rb["errors"]),
         "title over 60 characters": any("title over" in e for e in rb["errors"]),
         "content inside the outer margin": any(e.startswith("margin") for e in rb["errors"])}
for k, ok in tests.items():
    say(f"    {k}: {'caught' if ok else 'MISSED'}")
try:
    fs.panel_title(ab, "Listed (up) and later (down); dashed lines, cutoffs")
    say("    key inside a title via panel_title(): MISSED")
except ValueError:
    say("    key inside a title via panel_title(): caught")
ok_fig = fs.figure(30)
ao = fs.axes_mm(ok_fig, 20, 8, 60, 14)
fs.interval_marker(ao, 0.2, 0, -0.5, 0.9, fs.REP_COLOR["uce4"], excludes_zero=False)
fs.region(ao, -1, 0, -1, 1)
fs.zero_line(ao, "h")
fs.panel_title(ao, "A title that names what is plotted")
fs.panel_label(ao, "Z")
ro = fs.audit(ok_fig)
say(f"    open marker drawn by interval_marker() is accepted: {'yes' if not any('white-filled' in e for e in ro['errors']) else 'NO'}")
plt.close("all")

# ------------------------------------------------------------------ colour-vision check
say("\n== palettes: separability within each palette (normal, protanopia, deuteranopia; tritanopia for information) ==")
within = {}
for pname, pal in fs.PALETTES.items():
    within[pname] = check_palette(pname, pal)
say("")
tints = {r + " (tint)": fs.tint(c, fs.PAIR_TINT) for r, c in fs.REP_COLOR.items()}
say("why pairing does not tint representation colours: each representation against its own 45% tint")
for r, c in fs.REP_COLOR.items():
    d = pair_delta(c, tints[r + " (tint)"])
    say(f"    {r}: normal {d['normal']:.1f}, protan {d['protan']:.1f}, deutan {d['deutan']:.1f}  [{grade(d)[0]}]")
say("the 45% tints against the other representations (pairs under 15): these would be misread")
check_cross("tint", tints, fs.REP_COLOR, "TINT", "REP")
rt = check_palette("the 45% tints among themselves", tints)

say("\n== palettes that share a page (pairs under 15 only; two palettes never colour-code one panel) ==")
for figname, names in fs.CO_OCCUR.items():
    for a, b in itertools.combinations(names, 2):
        check_cross(figname, fs.PALETTES[a], fs.PALETTES[b], a, b)

say("\n== summary ==")
for pname, rows in within.items():
    say(f"    {pname:18s} min {rows[0][0]:5.1f}  {rows[0][1]}")
say("\n== hex table ==")
for pname, pal in list(fs.PALETTES.items()) + [("SHADE", fs.SHADE), ("NEUTRAL", fs.NEUTRAL), ("CONTROL_COLOR", fs.CONTROL_COLOR)]:
    say(f"    {pname}: " + ", ".join(f"{k} {to_hex(v).upper()}" for k, v in pal.items()))
say("    DIV_CMAP stops: " + ", ".join(to_hex(fs.DIV_CMAP(t)).upper() for t in np.linspace(0, 1, 9)))
with open(os.path.join(LOG, "figstyle3_selftest.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("written:", stem + ".png", stem + ".pdf", os.path.join(LOG, "figstyle3_selftest.txt"))
failed = bool(rep["errors"]) or not all(tests.values()) or any(rows[0][1] == "COLLAPSE" for rows in within.values())
sys.exit(1 if failed else 0)
