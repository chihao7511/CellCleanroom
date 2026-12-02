"""Independent recheck (separate pandas implementation, run on the local Mac against the mirrored outputs and the
repository copy of the matcher). Same agent, different code path; not an independent human audit.
Usage: python3 -B 08_independent_recheck_local.py <repo_root> <A_dir>"""
import dataclasses, hashlib, json, sys
import pandas as pd

repo, A = sys.argv[1], sys.argv[2]
print("repository risk.py sha256:", hashlib.sha256(open(repo + "/cellcleanroom/risk.py", "rb").read()).hexdigest())
ps = pd.read_csv(A + "/results/pair_scores.tsv.gz", sep="\t", dtype=str, keep_default_na=False)
t = pd.read_csv(A + "/results/truth_table.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("family_id")
print("pairs:", len(ps))
CUT = {"UCE33L": ("2023-07-10", "2023-11-29"), "scCello": ("2023-07-25", "2023-07-25")}
for M, (creg, cart) in CUT.items():
    def lab(r):
        if int(r[M + "_n_listed_datasets"]) > 0:
            return "POSITIVE"
        g = json.loads(r["linked_gse_public_dates"]).values()
        ok = (r["cxg_published_at_min"] > creg and r["doi"] != "" and r["earliest_public_date"] != "" and r["earliest_public_date"] > cart
              and all(v not in ("", "FETCH_FAILED") and v > cart for v in g) and json.loads(r["integrative_primary_hits"]) == [])
        return "STRICT_NEGATIVE" if ok else "AMBIGUOUS"
    mine = t.apply(lab, axis=1)
    print(M, "labels re-derived from evidence columns agree:", bool((mine == t[M + "_label"]).all()), mine.value_counts().to_dict())
rank = {"exact": 3, "likely": 2, "possible": 1}
ps["rk_ms"] = ps.tier_ids_masked.map(rank).fillna(0); ps["rk_av"] = ps.tier_ids_available.map(rank).fillna(0)
best = ps.groupby(["model", "condition", "view", "query_unit"])[["rk_ms", "rk_av"]].max().reset_index()
cit = pd.read_csv(A + "/results/geneformer_citation_truth.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("citation_id")
best["label"] = best.apply(lambda r: cit.loc[r.query_unit, "label"] if r.query_unit.startswith("GC") else t.loc[r.query_unit, r.model + "_label"], axis=1)
m = pd.read_csv(A + "/results/metrics_primary.tsv", sep="\t", dtype=str, keep_default_na=False)
m = m[m.integrative_rule == "primary"].set_index(["model", "disclosure_condition", "view", "identifier_setting", "operating_point"])
ok_all = True
for (mo, c, v), g in best.groupby(["model", "condition", "view"]):
    P, N = g[g.label == "POSITIVE"], g[g.label == "STRICT_NEGATIVE"]
    for ids, col in (("ids_masked", "rk_ms"), ("ids_available", "rk_av")):
        for op, k in (("possible_or_better", 1), ("likely_or_better", 2)):
            mine = ((P[col] >= k).sum(), len(P), (N[col] >= k).sum(), len(N))
            row = m.loc[(mo, c, v, ids, op)]
            ref = (int(row.TP), int(row.n_positive_with_view), int(row.FP), int(row.n_negative_with_view))
            ok_all &= mine == ref
            if op == "possible_or_better":
                print(f"{mo:13s} {c:18s} {v} {ids:14s} TP {mine[0]}/{mine[1]} FP {mine[2]}/{mine[3]} matches metrics table: {mine == ref}")
print("ALL 40 primary-rule metric rows reproduced:", bool(ok_all))
sys.path.insert(0, repo)
from cellcleanroom.io import load_records          # noqa: E402
from cellcleanroom.risk import compare_records     # noqa: E402
for model, cond, view in (("UCE33L", "REGISTRY_RESOLVED", "GEO"), ("UCE33L", "AS_PUBLISHED", "GEO"), ("scCello", "REGISTRY_RESOLVED", "GEO")):
    Q = load_records(f"{A}/data/built/queries_{view}.csv"); D = load_records(f"{A}/data/built/disclosure_{model}_{cond}.csv")
    sub = ps[(ps.model == model) & (ps.condition == cond) & (ps.view == view)].set_index(["query_id", "disclosure_id"])
    mask = {k: "" for k in ("doi", "pmid", "geo_accession", "sra_accession", "ena_accession", "bioproject", "arrayexpress_accession", "cellxgene_dataset_id", "hca_project_id", "scp_study_id")}
    bad = n = 0
    for q in Q:
        for d in D:
            n += 1
            lit = compare_records(q, d).risk; lit = lit if lit in rank else "none"
            litm = compare_records(dataclasses.replace(q, **mask), dataclasses.replace(d, **mask)).risk; litm = litm if litm in rank else "none"
            row = sub.loc[(q.record_id, d.record_id)]
            a = row.tier_ids_available if row.tier_ids_available in rank else "none"
            b = row.tier_ids_masked if row.tier_ids_masked in rank else "none"
            bad += (lit != a) + (litm != b)
    print(f"literal rescoring with repository matcher, {model} {cond} {view}: pairs {n}, tier mismatches {bad}")
