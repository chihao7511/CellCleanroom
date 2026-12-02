"""Score every query against every disclosure record with the UNCHANGED matcher (protocol A-v1, sections 1 and 6).
Tiers come from compare_records; unrounded scores from _fuzzy_metadata_score. 4 worker processes."""
import csv, dataclasses, gzip, json, os, sys, time
from multiprocessing import Pool
from common import *

for name, digest in MATCHER_SHA.items():
    if sha256_file(ROOT / "scripts/matcher_frozen/cellcleanroom" / name) != digest:
        sys.exit("MATCHER HASH MISMATCH " + name)
sys.path.insert(0, str(ROOT / "scripts/matcher_frozen"))
from cellcleanroom.io import load_records            # noqa: E402
from cellcleanroom import risk                       # noqa: E402

BUILT = DATA / "built"
SPECIFIC = {"title", "dataset_name", "authors", "n_cells"}
MASK = {k: "" for k in ACCESSION_FIELDS}
JOBS = [("UCE33L", "AS_PUBLISHED"), ("UCE33L", "REGISTRY_RESOLVED"), ("scCello", "AS_PUBLISHED"),
        ("scCello", "REGISTRY_RESOLVED"), ("GeneformerV1", "AS_PUBLISHED"), ("GeneformerV1", "CITATION_RESOLVED")]
_ctx = {}


def init(disclosures):
    _ctx["d"] = {key: [(d, dataclasses.replace(d, **MASK)) for d in recs] for key, recs in disclosures.items()}


def work(task):
    model, cond, view, q, unit = task
    qm = dataclasses.replace(q, **MASK)
    rows = []
    for n, (d, dm) in enumerate(_ctx["d"][(model, cond)]):
        masked = risk.compare_records(qm, dm)
        score, fields = risk._fuzzy_metadata_score(qm, dm)
        exact = risk._exact_accession_matches(q, d)
        if exact:
            avail = risk.compare_records(q, d)
            assert avail.risk == "exact" and avail.score == 1.0
            tier_av = "exact"
        else:
            tier_av = masked.risk
            if n % 37 == 0:   # literal audit of the shortcut: identical called tier when no identifier is shared
                lit = risk.compare_records(q, d).risk
                assert (lit in ("likely", "possible")) == (masked.risk in ("likely", "possible")) and lit != "exact"
                if lit in ("likely", "possible"):
                    assert lit == masked.risk
        assert masked.risk != "exact"
        assert round(score, 3) == masked.score and list(masked.matched_fields) == fields
        rows.append((model, cond, view, q.record_id, unit, d.record_id, tier_av, masked.risk, ";".join(exact),
                     repr(score), ";".join(fields), int(bool(SPECIFIC & set(fields)))))
    return rows


def main():
    t0 = time.time()
    truth = {r["family_id"]: r for r in read_tsv(RESULTS / "truth_table.tsv")}
    qmap = {r["record_id"]: r for r in read_tsv(BUILT / "query_map.tsv")}
    queries = {"PUB": load_records(BUILT / "queries_PUB.csv"), "GEO": load_records(BUILT / "queries_GEO.csv")}
    disclosures = {(m, c): load_records(BUILT / f"disclosure_{m}_{c}.csv") for m, c in JOBS}
    tasks = []
    for model, cond in JOBS:
        for view, recs in queries.items():
            for q in recs:
                m = qmap[q.record_id]
                if model == "GeneformerV1":
                    if view != "PUB":
                        continue
                    if m["unit_type"] == "cxg_family" and truth[m["unit_id"]]["GeneformerV1_label"] != "STRICT_NEGATIVE":
                        continue
                elif m["unit_type"] != "cxg_family":
                    continue
                tasks.append((model, cond, view, q, m["unit_id"]))
    print(f"{utcnow()} tasks (query x condition) {len(tasks)}; disclosure sizes "
          f"{ {'/'.join(k): len(v) for k, v in disclosures.items()} }", flush=True)
    out = RESULTS / "pair_scores.tsv.gz"
    n_pairs = 0
    with Pool(4, initializer=init, initargs=(disclosures,)) as pool, gzip.open(out, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["model", "condition", "view", "query_id", "query_unit", "disclosure_id", "tier_ids_available",
                    "tier_ids_masked", "exact_fields", "fuzzy_score_unrounded", "fuzzy_fields", "specific_evidence"])
        for i, rows in enumerate(pool.imap(work, tasks, chunksize=4), 1):
            w.writerows(rows); n_pairs += len(rows)
            if i % 200 == 0:
                print(f"{utcnow()} {i}/{len(tasks)} tasks, {n_pairs} pairs, {time.time() - t0:.0f}s", flush=True)
    done = {"completed_utc": utcnow(), "tasks": len(tasks), "pairs": n_pairs, "seconds": round(time.time() - t0, 1),
            "output": str(out), "output_sha256": sha256_file(out), "workers": 4,
            "matcher_sha256": MATCHER_SHA, "python": sys.version}
    (RESULTS / "SCORING_COMPLETE.json").write_text(json.dumps(done, indent=2) + "\n")
    print(json.dumps(done, indent=2), flush=True)


if __name__ == "__main__":
    main()
