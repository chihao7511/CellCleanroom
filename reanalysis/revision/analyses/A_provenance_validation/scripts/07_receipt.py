"""Assemble RECEIPT.json: counts, hashes, versions, network sources/access dates, failures."""
import csv, json, platform, sys
from collections import Counter
from common import *

ledger = read_tsv(DATA / "NETWORK_LEDGER.tsv")
by = Counter((r["source"], r["status"]) for r in ledger)
fail = [r for r in ledger if r["status"] != "200"]
hosts = {"crossref": "api.crossref.org/works/{doi}", "crossref_search": "api.crossref.org/works?query.bibliographic=",
         "biorxiv": "api.biorxiv.org/{pubs,details}/{biorxiv,medrxiv}/{doi}", "pubmed_search": "eutils.ncbi.nlm.nih.gov esearch db=pubmed",
         "pubmed_summary": "eutils.ncbi.nlm.nih.gov esummary db=pubmed", "geo_soft": "www.ncbi.nlm.nih.gov/geo/query/acc.cgi (SOFT brief)",
         "gds_search": "eutils.ncbi.nlm.nih.gov esearch db=gds", "gds_summary": "eutils.ncbi.nlm.nih.gov esummary db=gds",
         "cellxgene": "api.cellxgene.cziscience.com/curation/v1/collections/{id} (cohort table only)"}
freeze = json.loads((ROOT / "PROTOCOL_FREEZE.json").read_text())
protocol_now = sha256_file(ROOT / "PROTOCOL.md")
amend = ROOT / "PROTOCOL_AMENDMENTS.md"
receipt = {
    "workstream": "A_provenance_validation", "manuscript": "ADVS-26-20257", "created_utc": utcnow(),
    "host": platform.node(), "python": sys.version, "platform": platform.platform(),
    "packages": "Python standard library only (difflib SequenceMatcher via the unchanged matcher); no third-party packages",
    "protocol": {"frozen_sha256": freeze["sha256"], "frozen_utc": freeze["frozen_utc"], "current_sha256": protocol_now,
                 "unchanged_since_freeze": protocol_now == freeze["sha256"],
                 "amendments_file": amend.name if amend.exists() else None,
                 "amendments_sha256": sha256_file(amend) if amend.exists() else None},
    "matcher_sha256": {n: sha256_file(ROOT / "scripts/matcher_frozen/cellcleanroom" / n) for n in MATCHER_SHA},
    "matcher_matches_submitted_code_hash": all(sha256_file(ROOT / "scripts/matcher_frozen/cellcleanroom" / n) == h for n, h in MATCHER_SHA.items()),
    "inputs": json.loads((DATA / "INPUT_MANIFEST.json").read_text())["inputs"],
    "label_counts": json.loads((RESULTS / "label_counts.json").read_text()),
    "scoring": json.loads((RESULTS / "SCORING_COMPLETE.json").read_text()),
    "metrics": json.loads((RESULTS / "METRICS_COMPLETE.json").read_text()),
    "network": {"sources": hosts, "user_agent": "metadata-research-client/1.0 (python-urllib); no personal identifiers",
                "requests_by_source_status": {f"{s}|{st}": n for (s, st), n in sorted(by.items())},
                "first_access_utc": min(r["accessed_utc"] for r in ledger), "last_access_utc": max(r["accessed_utc"] for r in ledger),
                "non_200": [{k: r[k] for k in ("accessed_utc", "source", "key", "status", "error")} for r in fail],
                "ledger": "data/NETWORK_LEDGER.tsv", "ledger_sha256": sha256_file(DATA / "NETWORK_LEDGER.tsv")},
    "scripts": {p.name: sha256_file(p) for p in sorted((ROOT / "scripts").glob("*.py"))},
    "built_records": {p.name: sha256_file(p) for p in sorted((DATA / "built").glob("*"))},
    "results": {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in sorted(RESULTS.glob("*")) if p.is_file()},
    "interpretation_limits": [
        "Validates study/dataset-level DOCUMENTED corpus membership, not per-cell exposure.",
        "Which rows a checkpoint actually sampled remains UNKNOWN.",
        "Strict negatives are time-based; undetected re-use of older cells is a residual risk; ambiguous families are not negatives.",
        "Thresholds 0.52/0.78 remain heuristics, now with empirical operating characteristics for the record types tested.",
    ],
}
(ROOT / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({k: receipt[k] for k in ("protocol", "matcher_matches_submitted_code_hash")}, indent=2))
print("non-200 requests:", len(fail))
