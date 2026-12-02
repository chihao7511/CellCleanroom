#!/usr/bin/env python
"""Add pre-stated eligibility flags to the pan-GI atlas 'Healthy reference' obs table (metadata only).
Usage: python -I 03b_prepare_gut_healthy_reference.py <obs.parquet> <out.parquet>"""
import sys, pandas as pd
o = pd.read_parquet(sys.argv[1])
ADULT = {"18-34", "35-54", "47-80", "55-74", "75+"}
o["elig_adult"] = o["age_unified"].astype(str).isin(ADULT)
o["elig_control_category"] = o["donor_category"].astype(str) == "control"
o["elig_normal"] = o["disease"].astype(str) == "normal"
o["elig_sample_nonpathological"] = o["sample_category"].astype(str) == "Non_pathological"
o["elig_donor_no_disease"] = o["donor_disease"].astype(str).isin(["control", "organ_donor"])
o["elig_cell_10x"] = (o["suspension_type"].astype(str) == "cell") & o["assay"].astype(str).str.startswith("10x")
o["elig_unsorted_total"] = o["cell_fraction_unified"].astype(str) == "Total"
o.to_parquet(sys.argv[2])
flags = [c for c in o.columns if c.startswith("elig_")]
print(o[flags].mean().round(4).to_dict(), o.shape)
print(pd.crosstab(o["study"], o["cell_fraction_unified"]).to_string())
