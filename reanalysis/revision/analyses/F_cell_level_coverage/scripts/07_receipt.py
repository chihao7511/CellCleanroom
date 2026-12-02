"""F07 - RECEIPT.json: hashes of all deliverables and the key numbers."""
import os, sys, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
def hashes(sub, skip=()):
    out = {}
    for root, _, files in os.walk(F + "/" + sub):
        for fn in sorted(files):
            p = os.path.join(root, fn); rel = os.path.relpath(p, F)
            if any(s in rel for s in skip):
                continue
            out[rel] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    return dict(sorted(out.items()))
fz = json.load(open(F + "/PROTOCOL_FREEZE.json"))
assert sha256_file(F + "/PROTOCOL.md") == fz["sha256"]
dist = read_tsv(F + "/results/distribution_summary.tsv")
key = [{k: r[k] for k in ["model", "level", "metric", "subset", "n_units", "q1", "median", "q3", "pooled_ratio", "n_OVER_100", "n_FULL", "n_HIGH_PARTIAL", "n_PARTIAL_BELOW_50", "n_MINIMAL", "n_exact_1"]}
       for r in dist if "HEADLINE" in r["metric"] or "CO-PRIMARY" in r["metric"]]
rec = {"workstream": "F_cell_level_coverage", "created_utc": utcnow(), "host": os.uname().nodename,
       "protocol": {"sha256": fz["sha256"], "frozen_utc": fz["frozen_utc"], "unchanged_since_freeze": True},
       "amendments_sha256": sha256_file(F + "/AMENDMENTS.md"), "readme_sha256": sha256_file(F + "/README.md"),
       "input_manifest_sha256": sha256_file(F + "/data/INPUT_MANIFEST.json"),
       "input_manifest_sha256_at_freeze": fz["input_manifest_sha256"],
       "network": {"ledger_sha256": sha256_file(LEDGER), "requests": sum(1 for _ in open(LEDGER)) - 1,
                   "hosts": ["api.cellxgene.cziscience.com", "census.cellxgene.cziscience.com", "public Census S3 bucket (anonymous, metadata arrays only)", "pypi.org / files.pythonhosted.org (environment only)"],
                   "retrieved_utc_window": "2026-11-29T08:13Z - 08:36Z", "expression_matrices_read": False},
       "independent_recheck": open(F + "/results/INDEPENDENT_RECHECK.txt").read().strip().splitlines()[-1],
       "headline_distributions": key,
       "posthoc_summary": json.load(open(F + "/results/posthoc_SUMMARY.json")),
       "hlca": json.load(open(F + "/results/SUMMARY.json"))["hlca"],
       "files": {"top": {n: {"bytes": os.path.getsize(F + "/" + n), "sha256": sha256_file(F + "/" + n)} for n in ["PROTOCOL.md", "PROTOCOL_FREEZE.json", "AMENDMENTS.md", "README.md"]},
                 "scripts": hashes("scripts", skip=("__pycache__",)), "results": hashes("results"),
                 "results_run1_before_amendments": hashes("results_run1_before_amendments"),
                 "data_small": hashes("data", skip=("data/raw/discover/versions/",)), "logs": hashes("logs")},
       "limits": ["counts, not cell identities", "documented corpus membership, not checkpoint exposure", "no figures produced"]}
json.dump(rec, open(F + "/RECEIPT.json", "w"), indent=1)
print("RECEIPT written", len(rec["files"]["results"]), "result files")
