#!/usr/bin/env python
"""Independent spot check of three table cells, reading obs codes directly with h5py (no pandas pipeline, no parquet).
Run from the B_reference_screen directory."""
import glob, re, h5py, numpy as np
def col(g, name):
    x = g[name]
    if isinstance(x, h5py.Group):
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in x["categories"][:]], dtype=object)
        codes = x["codes"][:]
        out = np.empty(len(codes), dtype=object); m = codes >= 0; out[m] = cats[codes[m]]; out[~m] = None
        return out
    return x[:]
def adult(s):
    m = re.match(r"(\d+)-year-old", str(s))
    return int(m.group(1)) >= 18 if m else ("decade" in str(s) and "first decade" not in str(s) and "second decade" not in str(s))
with h5py.File(glob.glob("data/h5ad/lung_hlca_core__*/*.h5ad")[0], "r") as f:
    o = f["obs"]; st, ti, dv, d, l3 = (col(o, c) for c in ["study", "tissue", "development_stage", "donor_id", "ann_level_3"])
    m = (st == "Lafyatis_Rojas_2019") & (ti == "lung parenchyma") & np.array([adult(x) for x in dv]) & (l3 == "AT2")
    print("HLCA core | Lafyatis_Rojas_2019, adult parenchyma, AT2: cells=%d donors=%d (table: 1141 cells, 6 donors)" % (m.sum(), len(set(d[m]))))
with h5py.File(glob.glob("data/h5ad/lung_hlca_full__*/*.h5ad")[0], "r") as f:
    o = f["obs"]; st, ti, dv, d, l3, ds, su, asy = (col(o, c) for c in ["study", "tissue", "development_stage", "donor_id", "ann_level_3", "disease", "suspension_type", "assay"])
    m = (st == "Schiller_2021") & (ti == "lung") & np.array([adult(x) for x in dv]) & (ds == "normal") & (su == "cell") & np.array([str(a).startswith("10x") for a in asy])
    print("HLCA full | Schiller_2021, adult normal 10x cells, tissue=lung: cells=%d donors=%d (table: 35984 cells, 7 donors); AT2 cells=%d (table: 4433)" % (m.sum(), len(set(d[m])), (m & (l3 == "AT2")).sum()))
with h5py.File(glob.glob("data/h5ad/gut_healthy_reference__*/*.h5ad")[0], "r") as f:
    o = f["obs"]; st, og, ag, d, sc, dd, dc = (col(o, c) for c in ["study", "organ_groups", "age_unified", "donorID_unified", "sample_category", "donor_disease", "donor_category"])
    m = (st == "Elmentaite2021") & (og == "Large_intestine") & np.isin(ag, ["18-34", "35-54", "47-80", "55-74", "75+"]) & (sc == "Non_pathological") & np.isin(dd, ["control", "organ_donor"]) & (dc == "control")
    print("Gut healthy ref | Elmentaite2021, adult strict large intestine: cells=%d donors=%d (table: 71449 cells, 7 donors)" % (m.sum(), len(set(d[m]))))
