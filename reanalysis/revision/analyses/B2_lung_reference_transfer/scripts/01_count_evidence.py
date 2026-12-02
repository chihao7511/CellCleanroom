#!/usr/bin/env python
"""B2 step 1 — count evidence (no labels, no fits). One sequential pass over raw/X of the HLCA full object.
For every eligible cell (population B) of the 8 studies: tests finite / non-negative / integer-valued, row totals,
per-gene detection per study; caches the raw rows per study. For Meyer_2021 also reads layers/soupX for the same cells
and compares it with raw/X. Usage: python -I 01_count_evidence.py   (run from scripts/ with b2_common.py beside it)"""
import os, sys, json, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, h5py
from scipy import sparse
from b2_common import *

t0 = time.time()
out = B2 / "data/counts_cache"; out.mkdir(parents=True, exist_ok=False)
e = eligible_obs()
G = None
rows_by_study = {s: e.row[e.study == s].to_numpy() for s in STUDIES}
study_of_row = pd.Series(e.study.to_numpy(), index=e.row.to_numpy())
need = np.zeros(0)
acc = {s: dict(n_cells=0, nnz=0, n_nonfinite=0, n_negative=0, n_noninteger=0, vmin=np.inf, vmax=-np.inf, n_ones=0, zero_rows=0, pieces=[], rowids=[], totals=[]) for s in STUDIES}
soup = dict(n_cells=0, raw_sum=0.0, soup_sum=0.0, soup_nnz=0, raw_nnz=0, both_nnz=0, soup_gt_raw=0, soup_lt_raw=0, soup_eq_raw=0, soup_noninteger=0, soup_negative=0,
            by_dataset={})
with h5py.File(H5AD, "r") as f:
    g = f["raw/X"]; G = int(g.attrs["shape"][1]); N = int(g.attrs["shape"][0])
    assert N == len(pd.read_parquet(OBS, columns=["study"]))
    indptr = g["indptr"][:]
    sp = f["layers/soupX"]; sindptr = sp["indptr"][:]
    var = f["raw/var"]; gene_ids = np.array([x.decode() for x in var[var.attrs["_index"]][:]])
    biotype = var["feature_biotype"]; bt = np.array([x.decode() for x in biotype["categories"][:]])[biotype["codes"][:]]
    fname = var["feature_name"]
    fn = (np.array([x.decode() for x in fname["categories"][:]])[fname["codes"][:]] if isinstance(fname, h5py.Group) else np.array([x.decode() for x in fname[:]]))
    gene_nz = {s: np.zeros(G, dtype=np.int64) for s in STUDIES}
    soup_gene_nz = np.zeros(G, dtype=np.int64)
    mask_all = np.zeros(N, dtype=bool); mask_all[e.row.to_numpy()] = True
    ds_of_row = pd.Series(e.dataset.astype(str).to_numpy(), index=e.row.to_numpy())
    BLOCK = 100000
    for a in range(0, N, BLOCK):
        b = min(N, a + BLOCK)
        sel = np.flatnonzero(mask_all[a:b])
        if not len(sel): continue
        lo, hi = int(indptr[a]), int(indptr[b])
        m = sparse.csr_matrix((g["data"][lo:hi], g["indices"][lo:hi].astype(np.int32), (indptr[a:b + 1] - lo)), shape=(b - a, G))[sel]
        st = study_of_row.loc[a + sel].to_numpy()
        for s in STUDIES:
            k = np.flatnonzero(st == s)
            if not len(k): continue
            x = m[k]; d = x.data; A = acc[s]
            A["n_cells"] += x.shape[0]; A["nnz"] += int(x.nnz)
            A["n_nonfinite"] += int((~np.isfinite(d)).sum()); A["n_negative"] += int((d < 0).sum()); A["n_noninteger"] += int((d != np.floor(d)).sum())
            A["n_ones"] += int((d == 1).sum())
            if len(d): A["vmin"] = float(min(A["vmin"], d.min())); A["vmax"] = float(max(A["vmax"], d.max()))
            tot = np.asarray(x.sum(1)).ravel(); A["zero_rows"] += int((tot <= 0).sum()); A["totals"].append(tot)
            gene_nz[s] += np.bincount(x.indices[x.data != 0], minlength=G)
            A["pieces"].append(x); A["rowids"].append(a + sel[k])
            if s == "Meyer_2021":
                slo, shi = int(sindptr[a]), int(sindptr[b])
                sm = sparse.csr_matrix((sp["data"][slo:shi], sp["indices"][slo:shi].astype(np.int32), (sindptr[a:b + 1] - slo)), shape=(b - a, G))[sel][k]
                sd = sm.data
                soup["n_cells"] += sm.shape[0]; soup["raw_sum"] += float(x.sum()); soup["soup_sum"] += float(sm.sum())
                soup["soup_nnz"] += int(sm.nnz); soup["raw_nnz"] += int(x.nnz)
                soup["soup_noninteger"] += int((sd != np.floor(sd)).sum()); soup["soup_negative"] += int((sd < 0).sum())
                Ab, Bb = (x != 0).astype(np.int8), (sm != 0).astype(np.int8)
                soup["both_nnz"] += int(Ab.multiply(Bb).nnz)
                diff = (sm.astype(np.float64) - x.astype(np.float64)).tocsr(); diff.eliminate_zeros()
                soup["soup_gt_raw"] += int((diff.data > 0).sum()); soup["soup_lt_raw"] += int((diff.data < 0).sum())
                soup_gene_nz += np.bincount(sm.indices[sm.data != 0], minlength=G)
                dsn = ds_of_row.loc[a + sel[k]].to_numpy()
                for dn in np.unique(dsn):
                    kk = np.flatnonzero(dsn == dn); r = soup["by_dataset"].setdefault(dn, dict(cells=0, raw_sum=0.0, soup_sum=0.0, raw_nnz=0, soup_nnz=0))
                    r["cells"] += len(kk); r["raw_sum"] += float(x[kk].sum()); r["soup_sum"] += float(sm[kk].sum()); r["raw_nnz"] += int(x[kk].nnz); r["soup_nnz"] += int(sm[kk].nnz)
        print("block", a, b, "eligible", len(sel), "elapsed %.0fs" % (time.time() - t0), flush=True)
evidence = {"h5ad": str(H5AD), "h5ad_sha256_recorded_at_download": H5AD_SHA256, "count_slot": "raw/X", "n_genes_axis": G, "studies": {}}
gz = pd.DataFrame({"gene_id": gene_ids, "feature_name": fn, "feature_biotype": bt})
for s in STUDIES:
    A = acc[s]; x = sparse.vstack(A["pieces"], format="csr"); rowids = np.concatenate(A["rowids"]); tot = np.concatenate(A["totals"])
    assert x.shape[0] == len(rows_by_study[s]) == A["n_cells"] and set(rowids) == set(rows_by_study[s])
    integer_ok = A["n_noninteger"] == 0 and A["n_negative"] == 0 and A["n_nonfinite"] == 0
    if integer_ok:
        x = sparse.csr_matrix((x.data.astype(np.int32), x.indices, x.indptr), shape=x.shape)
    sparse.save_npz(out / (s + ".counts.npz"), x, compressed=False)
    np.save(out / (s + ".rows.npy"), rowids)
    gz["nonzero_cells__" + s] = gene_nz[s]
    evidence["studies"][s] = dict(eligible_cells=A["n_cells"], stored_values=A["nnz"], non_finite=A["n_nonfinite"], negative=A["n_negative"], non_integer=A["n_noninteger"],
        min_stored_value=A["vmin"], max_stored_value=A["vmax"], fraction_of_stored_values_equal_1=A["n_ones"] / max(1, A["nnz"]), zero_total_rows=A["zero_rows"],
        total_counts_per_cell=dict(min=float(tot.min()), median=float(np.median(tot)), max=float(tot.max())),
        genes_with_nonzero_count=int((gene_nz[s] > 0).sum()), passes_integer_nonnegative_finite=bool(integer_ok),
        cache=str(out / (s + ".counts.npz")), cache_dtype=str(x.dtype))
gz["soupX_nonzero_cells__Meyer_2021"] = soup_gene_nz
gz.to_csv(B2 / "results/gene_detection_by_study.tsv.gz", sep="\t", index=False)
soup["eq_on_union_support"] = None
soup["genes_nonzero_raw"] = int((gene_nz["Meyer_2021"] > 0).sum()); soup["genes_nonzero_soupX"] = int((soup_gene_nz > 0).sum())
soup["genes_nonzero_soupX_only"] = int(((soup_gene_nz > 0) & (gene_nz["Meyer_2021"] == 0)).sum()); soup["genes_nonzero_raw_only"] = int(((soup_gene_nz == 0) & (gene_nz["Meyer_2021"] > 0)).sum())
evidence["Meyer_2021_raw_vs_soupX_layer"] = soup
evidence["elapsed_seconds"] = time.time() - t0
write_json(B2 / "results/COUNT_EVIDENCE.json", evidence)
print(json.dumps({s: {k: v for k, v in d.items() if k not in ("cache",)} for s, d in evidence["studies"].items()}, indent=1))
print(json.dumps(soup, indent=1))
