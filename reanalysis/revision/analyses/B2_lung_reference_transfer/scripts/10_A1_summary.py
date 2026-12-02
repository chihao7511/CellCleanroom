#!/usr/bin/env python
"""B2 amendment A1 — formats the A1 TSVs into results/robustness_A1/A1_SUMMARY.md (no computation on predictions).
Usage: python -I 10_A1_summary.py"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from b2_common import *
O = B2 / "results/robustness_A1"
S = pd.read_csv(O / "A1ab_summary_by_reference.tsv", sep="\t"); SP = pd.read_csv(O / "A1ab_spread.tsv", sep="\t"); PO = pd.read_csv(O / "A1ab_pair_order.tsv", sep="\t")
RE = pd.read_csv(O / "A1a_native_vs_matched_reordering.tsv", sep="\t"); C = pd.read_csv(O / "A1c_capped_vs_primary.tsv", sep="\t"); P = pd.read_csv(O / "A1_panel_label_counts.tsv", sep="\t"); M = pd.read_csv(O / "A1_draw_metrics.tsv", sep="\t")
L = ["# Amendment A1 — POST HOC robustness of the B2 primary analysis (percent / percentage points)\n",
     "Added after the primary results were seen; it does not change them. Five primary references, 8 labels, 89,004 query cells from 37 donors. `primary` = the single draw of the primary analysis.\n"]
short = lambda s: s.replace("donor_equal_accuracy", "accuracy").replace("macro_recall", "macro recall")
for an, title, n in (("A1a_cell_redraw", "A1a — 20 cell redraws, donors fixed", 20), ("A1b_donor_redraw", "A1b — 10 donor redraws (references with more than six donors only)", 10)):
    L.append("## %s: per reference\n" % title)
    L.append("| reference | labels | composition | statistic | mean | SD | min–max | primary | draws below primary | primary − mean (SD units) |"); L.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in S[S.analysis == an].iterrows():
        L.append("| %s | %s | %s | %s | %.2f | %.2f | %.2f–%.2f | %.2f | %d of %d | %+.1f |" % (r.reference, "T" if r.label_origin == "transferred" else "M", r.composition, short(r.statistic), 100 * r["mean"], 100 * r.sd, 100 * r["min"], 100 * r["max"], 100 * r.primary_draw, r.draws_below_primary, r.n_draws, r.primary_minus_mean_in_sd))
    L.append("")
L.append("## A1a: across-reference spread over the 20 draws (max − min of the five references, equal draw index)\n")
L.append("| composition | statistic | mean spread | SD | min–max | primary spread | draws below primary | spread of the 20-draw reference means | lowest reference (draws) | mean spread without Misharin_Budinger | primary without Misharin_Budinger |"); L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in SP[(SP.analysis == "A1a_cell_redraw") & (SP.varied == "SUMMARY")].iterrows():
    L.append("| %s | %s | %.2f | %.2f | %.2f–%.2f | %.2f | %d of 20 | %.2f | %s | %.2f | %.2f |" % (r.composition, short(r.statistic), 100 * r.spread, 100 * r.sd, 100 * r["min"], 100 * r["max"], 100 * r.primary_spread, r.draws_below_primary, 100 * r.spread_of_reference_means, r.min_reference, 100 * r.spread_without_Misharin_Budinger, 100 * r.primary_spread_without_Misharin_Budinger))
L.append("")
L.append("## A1b: across-reference spread with one reference's donors redrawn, the other four at their primary panels\n")
L.append("| redrawn reference | composition | statistic | mean spread | SD | min–max | primary spread | draws below primary |"); L.append("|---|---|---|---|---|---|---|---|")
for _, r in SP[(SP.analysis == "A1b_donor_redraw") & SP.varied.str.startswith("SUMMARY")].iterrows():
    L.append("| %s | %s | %s | %.2f | %.2f | %.2f–%.2f | %.2f | %d of 10 |" % (r.varied.replace("SUMMARY ", ""), r.composition, short(r.statistic), 100 * r.spread, 100 * r.sd, 100 * r["min"], 100 * r["max"], 100 * r.primary_spread, r.draws_below_primary))
L.append("")
L.append("## A1a: is the pairwise order of the primary draw reproduced?\n")
L.append("| A | B | composition | statistic | primary A − B | mean A − B over draws | same order, equal index | same order, all combinations |"); L.append("|---|---|---|---|---|---|---|---|")
for _, r in PO[PO.analysis == "A1a_cell_redraw"].iterrows():
    L.append("| %s | %s | %s | %s | %+.2f | %+.2f | %d of 20 | %d of 400 |" % (r.reference_A, r.reference_B, r.composition, short(r.statistic), 100 * r.primary_difference_A_minus_B, 100 * r.mean_difference_over_draws, r.same_order_same_index_of_20, r.same_order_all_combinations_of_400))
L.append("")
L.append("## A1b: order of the redrawn reference against each other reference at its primary panel\n")
L.append("| redrawn A | B (primary panel) | composition | statistic | primary A − B | mean A − B over donor draws | same order |"); L.append("|---|---|---|---|---|---|---|")
for _, r in PO[PO.analysis == "A1b_donor_redraw"].iterrows():
    L.append("| %s | %s | %s | %s | %+.2f | %+.2f | %d of %d |" % (r.reference_A.replace(" (redrawn donors)", ""), r.reference_B.replace(" (primary panel)", ""), r.composition, short(r.statistic), 100 * r.primary_difference_A_minus_B, 100 * r.mean_difference_over_draws, r.same_order_of_donor_draws, r.n_donor_draws))
L.append("")
L.append("## A1a: reference pairs (of 10) ordered differently under native and matched composition, per draw index\n")
L.append("| statistic | primary draw | mean over 20 draws | min–max | distribution (pairs: draws) |"); L.append("|---|---|---|---|---|")
for st, d in RE.groupby("statistic"):
    v = d.pairs_changing_order_native_vs_matched_of_10
    L.append("| %s | %d | %.1f | %d–%d | %s |" % (short(st), d.primary_draw_value.iloc[0], v.mean(), v.min(), v.max(), "; ".join("%d: %d" % kv for kv in v.value_counts().sort_index().items())))
L.append("")
L.append("## A1b: donor sets drawn\n")
L.append("| reference | distinct six-donor sets in 10 selections | selections equal to the primary set | matched panels needing relaxation | panels not estimable |"); L.append("|---|---|---|---|---|")
prim = json.load(open(B2 / "results/panels/PANELS.json"))["donors"]
for s in ["Misharin_Budinger_2018", "Meyer_2021", "Schiller_2021"]:
    d = P[(P.analysis == "A1b_donor_redraw") & (P.reference == s)]; n = d[d.composition == "native"]; pset = "; ".join(sorted(x.split("483747")[-1] for x in prim[s]))
    keyf = lambda x: "; ".join(sorted(x.split("; ")))
    mt = d[d.composition == "matched"]
    L.append("| %s | %d | %d | %d | %d |" % (s, n.donor_ids.map(keyf).nunique(), int((n.donor_ids.map(keyf) == pset).sum()), int((mt.strict_blood_transport_feasible.astype(str) == "False").sum()), int((d.cells == 0).sum())))
L.append("\nLafyatis_Rojas_2019 and Teichmann_Meyer_2019 have exactly six eligible donors; no donor-selection variability can be shown for them.\n")
L.append("## A1c: native composition, all eligible cells of the six primary donors capped at 2,000 per donor\n")
pc = P[P.analysis == "A1c_capped_2000_per_donor"]; pp = P[(P.analysis == "primary_replication") & (P.composition == "native")]
L.append("| reference | capped panel cells | cells per donor | " + " | ".join(L8) + " |"); L.append("|---|---|---|" + "---|" * len(L8))
for _, r in pc.iterrows(): L.append("| %s | %d | %s | " % (r.reference, r.cells, r.cells_per_donor) + " | ".join(str(int(r["n_" + l])) for l in L8) + " |")
for _, r in pp.iterrows(): L.append("| %s (primary 1,800) | %d | %s | " % (r.reference, r.cells, r.cells_per_donor) + " | ".join(str(int(r["n_" + l])) for l in L8) + " |")
L.append("")
L.append("| panels | statistic | " + " | ".join(PRIMARY) + " | spread (95% interval) | lowest | spread without Misharin_Budinger (95% interval) |"); L.append("|---|---|" + "---|" * len(PRIMARY) + "---|---|---|")
for _, r in C.iterrows():
    L.append("| %s | %s | " % (r.panels, short(r.statistic)) + " | ".join("%.2f" % (100 * r[s]) for s in PRIMARY) + " | %.2f (%.2f–%.2f) | %s | %.2f (%.2f–%.2f) |" % (100 * r.spread, 100 * r.spread_ci95_low, 100 * r.spread_ci95_high, r.min_reference, 100 * r.spread_without_Misharin_Budinger, 100 * r.spread_without_MB_ci95_low, 100 * r.spread_without_MB_ci95_high))
L.append("")
rc = [c for c in M.columns if c.startswith("recall_")]
L.append("Per-label recall, primary native panel → capped panel:\n"); L.append("| reference | " + " | ".join(c.replace("recall_", "") for c in rc) + " |"); L.append("|---|" + "---|" * len(rc))
for s in PRIMARY:
    a = M[(M.analysis == "primary_replication") & (M.reference == s) & (M.composition == "native")].iloc[0]; b = M[(M.analysis == "A1c_capped_2000_per_donor") & (M.reference == s)].iloc[0]
    L.append("| %s | " % s + " | ".join("%.1f → %.1f" % (100 * a[c], 100 * b[c]) for c in rc) + " |")
L.append("")
L.append("## Smallest training label per reference over the A1a native draws\n"); L.append("| reference | label | cells: min–max over 20 draws | primary |"); L.append("|---|---|---|---|")
for s in PRIMARY:
    d = P[(P.analysis == "A1a_cell_redraw") & (P.reference == s) & (P.composition == "native")]; cols = ["n_" + l for l in L8]; lab = d[cols].mean().idxmin()
    L.append("| %s | %s | %d–%d | %d |" % (s, lab[2:], d[lab].min(), d[lab].max(), int(pp[pp.reference == s][lab].iloc[0])))
open(O / "A1_SUMMARY.md", "w").write("\n".join(L) + "\n")
print("wrote A1_SUMMARY.md", len(L), "lines")
