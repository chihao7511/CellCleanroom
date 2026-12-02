#!/usr/bin/env python
"""Add pre-stated eligibility flags to the HLCA FULL obs table (core + extension; metadata only).
Label provenance: core cells carry the manual consensus labels; for extension cells ann_level_k in this object equals the
scArches-kNN transferred label when transf_ann_level_k_uncert < 0.2 and 'Unknown' otherwise (verified on obs in logs).
Usage: python -I 03b_prepare_lung_hlca_full.py <obs.parquet> <out.parquet>"""
import sys, re, pandas as pd
o = pd.read_parquet(sys.argv[1])
def adult(stage):
    s = str(stage); m = re.match(r"(\d+)-year-old", s)
    if m: return int(m.group(1)) >= 18
    if "decade" in s: return not any(k in s for k in ("first decade", "second decade"))
    return s in ("adult stage", "young adult stage", "middle aged stage", "late adult stage", "prime adult stage")
st = o["development_stage"].astype(str)
o["elig_adult"] = st.map(adult).astype(bool)
o["elig_adult_or_age_unknown"] = o["elig_adult"] | (st == "unknown")
o["elig_normal"] = o["disease"].astype(str) == "normal"
o["elig_not_tumor_adjacent"] = o["lung_condition"].astype(str) == "Healthy"
o["elig_cell_10x"] = (o["suspension_type"].astype(str) == "cell") & o["assay"].astype(str).str.startswith("10x")
tis = o["tissue"].astype(str); reg = o["tissue_coarse_unharmonized"].astype(str); smp = o["tissue_sampling_method"].astype(str)
o["region_parenchyma_stated"] = (tis == "lung parenchyma") | ((tis == "lung") & (reg == "parenchyma"))
o["region_lung_tissue_parenchyma_or_unspecified"] = o["region_parenchyma_stated"] | ((tis == "lung") & ~reg.isin(["airway", "nose", "segmental_bronchi", "Distal Bronchi", "Inferior turbinate", "Intermediate Bronchi", "Trachea"]) & ~smp.isin(["balf", "brush", "scraping"]))
o["label_provenance"] = o["core_or_extension"].astype(str).map({"core": "manual_consensus(core)", "extension": "kNN_transferred(extension)"})
o["development_stage_known"] = (st != "unknown").map({True: "age_known", False: "age_unknown"})
o.to_parquet(sys.argv[2])
print(o[[c for c in o.columns if c.startswith(("elig_", "region_"))]].mean().round(4).to_dict(), o.shape)
print("development_stage values NOT counted adult:", st[~o["elig_adult"]].value_counts().head(40).to_dict())
