#!/usr/bin/env python
"""B2 step 8 — RESULTS.md tables (formatting of the score TSVs only) and RECEIPT.json (hashes of every output).
Usage: python -I 08_results_and_receipt.py"""
import os, sys, json, glob, time, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy, sklearn
from b2_common import *
S = B2 / "results/scores"
m = pd.read_csv(S / "metrics_long.tsv", sep="\t"); c = pd.read_csv(S / "collection_summaries.tsv", sep="\t"); p = pd.read_csv(S / "pairwise_contrasts.tsv", sep="\t")
panels = json.load(open(B2 / "results/panels/PANELS.json")); pinfo = {(x["label_set"], x["composition"], x["reference"]): x for x in panels["panels"]}
L = ["# B2 results — lung multi-reference transfer (generated from results/scores; percentages)\n",
     "Query: Banovich_Kropski_2020, 37 donors. L8: 89,004 scored cells (73.05 % of 121,847 eligible). L11: 104,473 (85.74 %). Every reference panel: 1,800 cells; 6 donors, or 3 donors where flagged small.",
     "Intervals: 10,000 resamples of the 37 query donors, predictions fixed. `T` = transferred labels, `M` = manual consensus labels. `relaxed` = matched panel needed the minimal relaxation of donor totals.\n"]
def g(ls, comp, ref, metric): return float(m[(m.label_set == ls) & (m.composition == comp) & (m.reference == ref) & (m.metric == metric) & m.label.isna()].value.iloc[0])
for ls in LABELSETS:
    L.append("## %s — per reference\n" % ls)
    L.append("| reference | labels | flags | composition | donor-equal accuracy (95% interval) | pooled accuracy | macro recall (95% interval) | macro F1 | majority baseline (donor-equal) | smallest training label |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for comp in ("native", "matched"):
        for ref in REFERENCES:
            pi = pinfo[(ls, comp, ref)]; small = min(pi["label_counts"], key=pi["label_counts"].get)
            flags = ", ".join(([ "small 3-donor"] if ref in SMALL else []) + (["relaxed"] if comp == "matched" and not pi["strict_blood_transport_feasible"] else [])) or "–"
            mb = float(m[(m.label_set == ls) & (m.composition == comp) & (m.reference == ref) & (m.metric == "training_majority_baseline__donor_equal_accuracy")].value.iloc[0])
            L.append("| %s | %s | %s | %s | %.2f (%.2f–%.2f) | %.2f | %.2f (%.2f–%.2f) | %.2f | %.2f | %s (%d) |" % (ref, "T" if LABEL_ORIGIN[ref] == "transferred" else "M", flags, comp,
                100 * g(ls, comp, ref, "donor_equal_accuracy"), 100 * g(ls, comp, ref, "donor_equal_accuracy_ci95_low"), 100 * g(ls, comp, ref, "donor_equal_accuracy_ci95_high"), 100 * g(ls, comp, ref, "pooled_accuracy"),
                100 * g(ls, comp, ref, "macro_recall"), 100 * g(ls, comp, ref, "macro_recall_ci95_low"), 100 * g(ls, comp, ref, "macro_recall_ci95_high"), 100 * g(ls, comp, ref, "macro_f1"), 100 * mb, small, pi["label_counts"][small]))
    L.append("")
    L.append("## %s — collection summaries\n" % ls)
    L.append("| collection | references used | composition | summary | statistic | n refs | value | 95% interval | detail |"); L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in c[c.label_set == ls].iterrows():
        isn = r.summary.startswith("pairs")
        val = "%d" % r.value if isn else "%.2f pp" % (100 * r.value); ci = "" if isn or pd.isna(r.ci95_low) else "%.2f to %.2f" % (100 * r.ci95_low, 100 * r.ci95_high)
        L.append("| %s | %s | %s | %s | %s | %d | %s | %s | %s |" % (r.collection, "all" if r.reference_subset == "all_references" else "strict-feasible only", r.composition, r.summary, r.statistic, r.n_references, val, ci, r.detail))
    L.append("")
    L.append("## %s — pairwise contrasts, A minus B (percentage points)\n" % ls)
    L.append("| A | B | collections containing both | composition | Δ donor-equal accuracy (95% interval) | Δ macro recall (95% interval) |"); L.append("|---|---|---|---|---|---|")
    for _, r in p[p.label_set == ls].iterrows():
        L.append("| %s | %s | %s | %s | %.2f (%.2f to %.2f) | %.2f (%.2f to %.2f) |" % (r.reference_A, r.reference_B, r.collections if isinstance(r.collections, str) else "none (sensitivity-only pair)", r.composition,
            100 * r.diff_donor_equal_accuracy_A_minus_B, 100 * r.diff_donor_equal_accuracy_ci95_low, 100 * r.diff_donor_equal_accuracy_ci95_high, 100 * r.diff_macro_recall_A_minus_B, 100 * r.diff_macro_recall_ci95_low, 100 * r.diff_macro_recall_ci95_high))
    L.append("")
    for stat in ("donor_equal_accuracy", "macro_recall"):
        t = pd.read_csv(S / ("transfer_matrix_%s_%s.tsv" % (ls, stat)), sep="\t", index_col=0)
        L.append("## %s — transfer matrix, %s (rows = training reference, native panel; columns = target)\n" % (ls, stat))
        L.append("First column is the fixed query (37 donors). The other columns are rotating targets = the other references' native panels: 1,800 cells, 6 donors (3 for Krasnow_2020 and Meyer_2019), no intervals.\n")
        L.append("| training \\ target | " + " | ".join(t.columns) + " |"); L.append("|---|" + "---|" * len(t.columns))
        for i, row in t.iterrows(): L.append("| %s | " % i + " | ".join("–" if pd.isna(v) else "%.1f" % (100 * v) for v in row.values) + " |")
        L.append("")
T = pd.read_csv(S / "transfer_matrix_long.tsv", sep="\t"); x = T[(T.target == "Meyer_2021") & (T.target_subset != "all")]
L.append("## Meyer_2021 native panel as target, by assay of the target cells (descriptive; chemistry is fixed within donor)\n")
L.append("| label set | training reference | target assay | cells | donors | donor-equal accuracy | macro recall |"); L.append("|---|---|---|---|---|---|---|")
for _, r in x.iterrows(): L.append("| %s | %s | %s | %d | %d | %.1f | %.1f |" % (r.label_set, r.training_reference, r.target_subset, r.cells, r.donors, 100 * r.donor_equal_accuracy, 100 * r.macro_recall))
open(B2 / "results/RESULTS.md", "w").write("\n".join(L) + "\n")
files = {}
for pat in ("PROTOCOL.md", "FREEZE.json", "results/*.json", "results/*.tsv", "results/*.tsv.gz", "results/*.md", "results/panels/*", "results/scores/*", "results/fits/*", "results/predictions/*", "scripts/*", "logs/*"):
    for f in sorted(glob.glob(str(B2 / pat))):
        if os.path.isfile(f): files[os.path.relpath(f, B2)] = sha(f)
fr = json.load(open(B2 / "FREEZE.json")); rc = json.load(open(B2 / "results/RUN_COMPLETE.json")); rs = json.load(open(B2 / "results/RUN_STARTED.json")); rp = json.load(open(S / "INDEPENDENT_REPLAY.json"))
receipt = dict(workstream="B2_lung_reference_transfer", generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    protocol_sha256=fr["protocol_sha256"], protocol_frozen_utc=fr["utc"], run_started_utc=rs["utc"], run_complete_utc=rc["utc"], protocol_unchanged_since_freeze=sha(B2 / "PROTOCOL.md") == fr["protocol_sha256"],
    frozen_scripts_unchanged={k: sha(B2 / "scripts" / k) == v for k, v in fr["scripts"].items()}, amendments_after_freeze=os.path.exists(B2 / "AMENDMENTS.md"),
    fits=dict(planned=28, fitted=rc["n_fitted"], not_fitted=rc["n_not_fitted"], max_lbfgs_iterations=max(r["lbfgs_iterations"] for r in rc["records"] if r["status"] == "FITTED")),
    independent_replay=rp, source_h5ad=dict(path=str(H5AD), sha256_at_download=H5AD_SHA256, dataset_version_id="5f863718-02a6-46cb-83e7-52be988b915b"),
    software=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__, env=sys.prefix), threads_max=8,
    files=files)
if os.path.exists(B2 / "RECEIPT.json"): os.remove(B2 / "RECEIPT.json")
write_json(B2 / "RECEIPT.json", receipt)
print("RESULTS.md lines", len(L), "| files hashed", len(files), "| protocol unchanged", receipt["protocol_unchanged_since_freeze"], "| scripts unchanged", all(receipt["frozen_scripts_unchanged"].values()))
