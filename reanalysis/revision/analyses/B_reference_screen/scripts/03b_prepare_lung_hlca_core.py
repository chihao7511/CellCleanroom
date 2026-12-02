#!/usr/bin/env python
"""Add pre-stated eligibility flags to the HLCA core obs table (metadata only).
Usage: python -I 03b_prepare_lung_hlca_core.py <obs.parquet> <out.parquet>"""
import sys, re, pandas as pd
o = pd.read_parquet(sys.argv[1])
def adult(stage):
    s = str(stage)
    m = re.match(r"(\d+)-year-old", s)
    if m: return int(m.group(1)) >= 18
    # decade stages present in this object: fourth..seventh decade (all adult); 'unknown' -> not eligible under the strict rule
    return "decade" in s and not any(k in s for k in ("first decade", "second decade"))
o["elig_adult"] = o["development_stage"].map(adult).astype(bool)
o["elig_age_known_or_adult"] = o["elig_adult"] | (o["development_stage"].astype(str) == "unknown")
o["elig_normal"] = o["disease"].astype(str) == "normal"
o["elig_not_tumor_adjacent"] = o["lung_condition"].astype(str) == "Healthy"
o["elig_cell_10x"] = (o["suspension_type"].astype(str) == "cell") & o["assay"].astype(str).str.startswith("10x")
o.to_parquet(sys.argv[2])
print(o[["elig_adult", "elig_normal", "elig_not_tumor_adjacent", "elig_cell_10x"]].mean().to_dict(), o.shape)
print(pd.crosstab(o["development_stage"].astype(str), o["elig_adult"]).query("`False` > 0"))
