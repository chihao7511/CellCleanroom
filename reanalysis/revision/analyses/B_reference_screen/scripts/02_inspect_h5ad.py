#!/usr/bin/env python
"""Inspect H5AD structure from file metadata only (no expression values are read).
Usage: python -I 02_inspect_h5ad.py <file.h5ad> <out.json>
Reports: obs columns (dtype, n categories, first categories), var columns, uns keys (+ small scalar values),
layout of X / raw/X / layers (encoding, shape, dtype, nnz from dataset shape only)."""
import sys, json, h5py, numpy as np
fn, out = sys.argv[1], sys.argv[2]
def dec(v):
    if isinstance(v, bytes): return v.decode()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, np.ndarray): return [dec(x) for x in v.tolist()]
    return v
def matinfo(g):
    a = {k: dec(v) for k, v in g.attrs.items()}
    if isinstance(g, h5py.Group):
        d = g["data"]
        return {"encoding": a.get("encoding-type"), "shape": a.get("shape"), "data_dtype": str(d.dtype), "nnz_stored": int(d.shape[0]), "compression": d.compression}
    return {"encoding": a.get("encoding-type", "dense"), "shape": list(g.shape), "data_dtype": str(g.dtype)}
def dfinfo(g, maxcat=60):
    cols = {}
    order = [dec(x) for x in g.attrs.get("column-order", [])]
    for c in order:
        x = g[c]
        if isinstance(x, h5py.Group) and "categories" in x:
            cats = x["categories"]
            n = cats.shape[0]
            vals = [dec(v) for v in cats[: maxcat]] if n else []
            cols[c] = {"kind": "categorical", "n_categories": int(n), "categories_head": vals}
        elif isinstance(x, h5py.Group):
            cols[c] = {"kind": dec(x.attrs.get("encoding-type", "group")), "keys": list(x.keys())}
        else:
            cols[c] = {"kind": str(x.dtype), "shape": list(x.shape)}
    return {"index": dec(g.attrs.get("_index")), "n_rows": int(g[dec(g.attrs.get("_index"))].shape[0]), "columns": cols}
res = {"file": fn}
with h5py.File(fn, "r") as f:
    res["top_keys"] = list(f.keys())
    res["X"] = matinfo(f["X"])
    res["raw_present"] = "raw" in f
    if "raw" in f:
        res["raw_X"] = matinfo(f["raw/X"])
        res["raw_var"] = dfinfo(f["raw/var"], 3)
    res["layers"] = {k: matinfo(f["layers"][k]) for k in f["layers"].keys()} if "layers" in f else {}
    res["obs"] = dfinfo(f["obs"])
    res["var"] = dfinfo(f["var"], 5)
    res["obsm"] = list(f["obsm"].keys()) if "obsm" in f else []
    uns = {}
    def walk(g, p, depth=0):
        for k in g.keys():
            x = g[k]
            if isinstance(x, h5py.Group):
                if depth < 1 and not ("categories" in x): walk(x, p + k + "/", depth + 1)
                else: uns[p + k] = "<group:%s>" % ",".join(list(x.keys())[:8])
            else:
                if x.shape == () or (x.size <= 40 and x.dtype.kind in "OSU"):
                    uns[p + k] = dec(x[()])
                else:
                    uns[p + k] = "<array %s %s>" % (x.shape, x.dtype)
    if "uns" in f: walk(f["uns"], "")
    res["uns"] = uns
json.dump(res, open(out, "w"), indent=1, default=str)
print("wrote", out)
