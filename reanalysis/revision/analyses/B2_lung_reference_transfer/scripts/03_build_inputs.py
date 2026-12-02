#!/usr/bin/env python
"""B2 step 3 — shared gene axis and selected raw counts (no fits, no predictions).
Gene axis: Ensembl IDs (ENSG, feature_biotype gene, unique) of raw/var with a non-zero raw count in at least one eligible cell
of EVERY one of the eight studies (query + seven references); sorted IDs. Selected counts: union of all panel cells per
reference and all eligible query cells in the 11-label set, taken from the per-study cache written by step 1.
Usage: python -I 03_build_inputs.py"""
import os, sys, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import sparse
from b2_common import *

dest = B2 / "data/selected"; dest.mkdir(parents=True, exist_ok=False)
panels = json.load(open(B2 / "results/panels/PANELS.json"))
ev = json.load(open(B2 / "results/COUNT_EVIDENCE.json"))
assert all(ev["studies"][s]["passes_integer_nonnegative_finite"] for s in STUDIES)
g = pd.read_csv(B2 / "results/gene_detection_by_study.tsv.gz", sep="\t")
assert g.gene_id.is_unique
cols = ["nonzero_cells__" + s for s in STUDIES]
valid = g.gene_id.str.fullmatch(r"ENSG\d+") & (g.feature_biotype == "gene")
detected = (g[cols] > 0).all(axis=1)
g["included"] = valid & detected
g["reason"] = np.where(g.included, "", np.where(~valid, "NOT_ENSG_GENE", "ZERO_IN_AT_LEAST_ONE_STUDY"))
g["n_studies_detected"] = (g[cols] > 0).sum(axis=1)
g.to_csv(B2 / "results/shared_features.tsv.gz", sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
genes = sorted(g.gene_id[g.included])
pos = pd.Series(np.arange(len(g)), index=g.gene_id).loc[genes].to_numpy()
assert len(genes) >= 2000
ids = {s: set() for s in STUDIES}
for p in panels["panels"]:
    assert sha(B2 / "results/panels" / p["manifest"]) == p["sha256"]
    ids[p["reference"]].update(pd.read_csv(B2 / "results/panels" / p["manifest"], usecols=["cell_id"], dtype=str).cell_id)
for ls in LABELSETS:
    q = panels["composition"][ls]["query"]; assert sha(B2 / "results/panels" / q["manifest"]) == q["sha256"]
    ids[QUERY].update(pd.read_csv(B2 / "results/panels" / q["manifest"], usecols=["cell_id"], dtype=str).cell_id)
e = eligible_obs()
receipt = {"gene_axis": dict(rule="ENSG + biotype gene + non-zero raw count in >=1 eligible cell of each of the 8 studies; sorted IDs", n_var=len(g), n_shared=len(genes),
                             n_excluded_zero_in_a_study=int((valid & ~detected).sum()), gene_ids_sha256=rank("ordered-json-ids-v1", json.dumps(genes, separators=(",", ":"))),
                             shared_features_sha256=sha(B2 / "results/shared_features.tsv.gz")), "studies": {}}
with open(dest / "genes.txt", "x") as f:
    f.write("\n".join(genes) + "\n")
for s in STUDIES:
    cell_ids = sorted(ids[s])
    rows = np.load(B2 / "data/counts_cache" / (s + ".rows.npy"))
    x = sparse.load_npz(B2 / "data/counts_cache" / (s + ".counts.npz")).tocsr()
    where = pd.Series(np.arange(len(rows)), index=rows)
    r = e.loc[cell_ids, "row"].to_numpy()
    sub = x[where.loc[r].to_numpy()][:, pos].tocsr()
    sub.sum_duplicates(); sub.sort_indices()
    tot = np.asarray(sub.sum(1)).ravel()
    if (not np.isfinite(sub.data).all() or (sub.data < 0).any() or not np.issubdtype(sub.dtype, np.integer) or (tot <= 0).any()):
        raise ValueError("Count-value gate failed: " + s)
    sparse.save_npz(dest / (s + ".counts.npz"), sub, compressed=True)
    pd.DataFrame({"cell_id": cell_ids, "row": r}).to_csv(dest / (s + ".cells.tsv.gz"), sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    receipt["studies"][s] = dict(cells=len(cell_ids), genes=len(genes), stored_values=int(sub.nnz), dtype=str(sub.dtype), zero_total_rows_on_shared_axis=int((tot <= 0).sum()),
        min_total_on_shared_axis=int(tot.min()), median_total_on_shared_axis=float(np.median(tot)), counts_sha256=sha(dest / (s + ".counts.npz")), cells_sha256=sha(dest / (s + ".cells.tsv.gz")),
        cell_ids_sha256=rank("ordered-json-ids-v1", json.dumps(cell_ids, separators=(",", ":"))))
    print("READY", s, len(cell_ids), flush=True)
receipt["panels_sha256"] = sha(B2 / "results/panels/PANELS.json"); receipt["count_evidence_sha256"] = sha(B2 / "results/COUNT_EVIDENCE.json")
receipt["script_sha256"] = sha(os.path.abspath(__file__)); receipt["fits"] = 0; receipt["predictions"] = 0
write_json(B2 / "results/INPUTS.json", receipt)
print(json.dumps(receipt["gene_axis"], indent=1))
