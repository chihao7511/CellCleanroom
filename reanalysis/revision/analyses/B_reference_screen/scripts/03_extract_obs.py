#!/usr/bin/env python
"""Extract ONLY the obs table of an H5AD to parquet (no expression is read).
Usage: python -I 03_extract_obs.py <file.h5ad> <out.parquet>"""
import sys, h5py, anndata, pandas as pd
from anndata.experimental import read_elem
fn, out = sys.argv[1], sys.argv[2]
with h5py.File(fn, "r") as f:
    obs = read_elem(f["obs"])
for c in obs.columns:
    if obs[c].dtype == object:
        obs[c] = obs[c].astype(str)
obs.index = obs.index.astype(str)
obs.to_parquet(out)
print(fn, obs.shape, "->", out, "anndata", anndata.__version__, "pandas", pd.__version__)
