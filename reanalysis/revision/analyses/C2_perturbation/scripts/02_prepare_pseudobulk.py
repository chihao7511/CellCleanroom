#!/usr/bin/env python
"""C2 step 02 - pseudobulk the GEARS-processed Perturb-seq objects exactly as Ahlmann-Eltze et al. 2025
(run_linear_pretrained_model.R): per-condition mean of the log-normalised `X` matrix (glmGamPoi::pseudobulk default
for a non-count assay), control baseline = mean of X over `ctrl` cells. No model fitting.

usage: 02_prepare_pseudobulk.py <dataset_name>
"""
import sys, os, json, hashlib, time
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

C = "/path/to/cellcleanroom_work/work/revision/C2_perturbation"
name = sys.argv[1]
h5 = f"{C}/data/gears_dataverse/{name}/{name}/perturb_processed.h5ad"
out = f"{C}/data/pseudobulk"; os.makedirs(out, exist_ok=True)

def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b: break
            h.update(b)
    return h.hexdigest()

t0 = time.time()
a = ad.read_h5ad(h5)
print(a, flush=True)
X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
X = X.astype(np.float64)
cond_raw = a.obs["condition"].astype(str).values
# normalise condition names: sort constituents (as normalize_condition_names in the reference), drop 'ctrl' token
def clean(c):
    parts = sorted(p for p in c.split("+") if p != "ctrl")
    return "+".join(parts) if parts else "ctrl"
cond = np.array([clean(c) for c in cond_raw])
conds = sorted(set(cond.tolist()) - {"ctrl"})
conds = ["ctrl"] + conds
idx = pd.Categorical(cond, categories=conds).codes
n = np.bincount(idx, minlength=len(conds))
M = sp.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(len(conds), X.shape[0]))
pb = np.asarray((M @ X).todense()) / n[:, None]
gene_symbol = a.var["gene_name"].astype(str).values if "gene_name" in a.var else a.var_names.astype(str).values
gene_id = a.var_names.astype(str).values
info = {
    "dataset": name, "h5ad": h5, "h5ad_bytes": os.path.getsize(h5), "h5ad_sha256": sha256(h5),
    "n_cells": int(a.n_obs), "n_genes": int(a.n_vars), "n_conditions_incl_ctrl": len(conds),
    "n_ctrl_cells": int(n[0]), "cells_per_condition_min_median_max": [int(n[1:].min()), float(np.median(n[1:])), int(n[1:].max())],
    "X_max": float(X.max()), "X_min_nonzero": float(X.data.min()) if X.nnz else None,
    "X_frac_integer_valued_nonzero": float(np.mean(np.isclose(X.data[:200000], np.round(X.data[:200000])))),
    "obs_columns": list(map(str, a.obs.columns)), "var_columns": list(map(str, a.var.columns)),
    "uns_keys": list(map(str, a.uns.keys())),
    "n_single_conditions": int(sum("+" not in c for c in conds[1:])), "n_double_conditions": int(sum("+" in c for c in conds[1:])),
    "gene_symbol_unique": bool(len(set(gene_symbol.tolist())) == len(gene_symbol)),
    "example_raw_conditions": sorted(set(cond_raw.tolist()))[:6],
    "seconds": None,
}
np.savez_compressed(f"{out}/{name}.npz", conditions=np.array(conds, dtype=str), n_cells=n, pseudobulk=pb,
                    gene_symbol=np.array(gene_symbol.tolist(), dtype=str), gene_id=np.array(gene_id.tolist(), dtype=str))
info["npz_sha256"] = sha256(f"{out}/{name}.npz")
info["seconds"] = round(time.time() - t0, 1)
json.dump(info, open(f"{out}/{name}.info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
