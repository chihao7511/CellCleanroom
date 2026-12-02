#!/usr/bin/env python
"""B2 step 1b — addendum to the count evidence for Meyer_2021 (no labels, no fits): per-cell totals of raw/X versus the
separate layers/soupX matrix, by chemistry dataset and donor. Purpose: document that raw/X is not the ambient-corrected
matrix. Usage: python -I 01b_meyer2021_raw_vs_soupx.py"""
import os, sys, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, h5py
from scipy import sparse
from b2_common import *
e = eligible_obs(); m = e[e.study == "Meyer_2021"]
rows = np.load(B2 / "data/counts_cache/Meyer_2021.rows.npy")
raw = sparse.load_npz(B2 / "data/counts_cache/Meyer_2021.counts.npz")
raw_tot = pd.Series(np.asarray(raw.sum(1)).ravel(), index=rows)
with h5py.File(H5AD, "r") as f:
    sp = f["layers/soupX"]; ip = sp["indptr"][:]; data = sp["data"][:]
cs = np.r_[0.0, np.cumsum(data, dtype=np.float64)]
soup_tot = pd.Series(cs[ip[rows + 1]] - cs[ip[rows]], index=rows)
nonint_per_cell = pd.Series(np.add.reduceat(np.r_[(data != np.floor(data)).astype(np.int64), 0], ip[:-1])[rows] * (ip[rows + 1] > ip[rows]), index=rows)
d = pd.DataFrame({"row": m.row.to_numpy(), "dataset": m.dataset.astype(str).to_numpy(), "donor": m.donor.str.split("483747").str[-1].to_numpy()})
d["raw_total"] = raw_tot.loc[d.row].to_numpy(); d["soupX_total"] = soup_tot.loc[d.row].to_numpy(); d["ratio"] = d.soupX_total / d.raw_total
d["soupX_noninteger_values"] = nonint_per_cell.loc[d.row].to_numpy()
t = d.groupby(["dataset", "donor"]).agg(cells=("row", "size"), raw_total_median=("raw_total", "median"), soupX_total_median=("soupX_total", "median"), ratio_q05=("ratio", lambda v: v.quantile(.05)),
        ratio_median=("ratio", "median"), ratio_q95=("ratio", lambda v: v.quantile(.95)), frac_cells_soupX_total_gt_raw_total=("ratio", lambda v: (v > 1).mean()),
        frac_cells_with_noninteger_soupX=("soupX_noninteger_values", lambda v: (v > 0).mean())).round(4)
t.to_csv(B2 / "results/COUNT_EVIDENCE_Meyer_2021_raw_vs_soupX_by_donor.tsv", sep="\t")
print(t.to_string())
