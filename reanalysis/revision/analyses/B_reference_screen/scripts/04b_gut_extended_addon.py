#!/usr/bin/env python
"""Gut atlas add-on checks (obs only): what the 'Extended - All genes' and 'Extended+ - 18485 genes' objects add to the
'Healthy reference' in terms of normal/control cells and source studies. Run from the B_reference_screen directory."""
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 120)
hr = pd.read_parquet("data/obs/gut_healthy_reference.obs.parquet", columns=["study", "donorID_unified", "donor_id", "level_1_annot", "level_2_annot", "level_3_annot", "cell_type", "is_primary_data"])
print("[healthy reference] is_primary_data:", hr.is_primary_data.value_counts().to_dict())
print("[healthy reference] nesting: level_3 in >1 level_2:", int((hr.groupby("level_3_annot", observed=True).level_2_annot.nunique() > 1).sum()),
      "| level_2 in >1 level_1:", int((hr.groupby("level_2_annot", observed=True).level_1_annot.nunique() > 1).sum()),
      "| level_3 in >1 cell_type:", int((hr.groupby("level_3_annot", observed=True).cell_type.nunique() > 1).sum()))
du = hr.groupby("donorID_unified", observed=True).study.agg(lambda v: sorted(set(v.astype(str))))
print("[healthy reference] unified donors present in >1 study:", {k: v for k, v in du.items() if len(v) > 1})
x = hr.groupby("donorID_unified", observed=True).donor_id.agg(lambda v: sorted(set(v.astype(str))))
print("[healthy reference] unified donor -> several CELLxGENE donor_id:", {k: v for k, v in x.items() if len(v) > 1})
y = hr.groupby("donor_id", observed=True).donorID_unified.agg(lambda v: sorted(set(v.astype(str))))
print("[healthy reference] CELLxGENE donor_id -> several unified donors:", {k: v for k, v in y.items() if len(v) > 1})
for tag in ["gut_extended_allgenes", "gut_extended_plus_18485genes"]:
    o = pd.read_parquet("data/obs/%s.obs.parquet" % tag)
    inref = o.index.isin(hr.index)
    print("\n[%s] n=%d; healthy-reference barcodes contained: %.4f; is_primary_data: %s" % (tag, len(o), hr.index.isin(o.index).mean(), o.is_primary_data.value_counts().to_dict()))
    print(pd.crosstab(o.control_vs_disease, pd.Series(inref, index=o.index, name="in_healthy_reference")).to_string())
    x = o[~inref & (o.disease.astype(str) == "normal")]
    print("[%s] cells NOT in healthy reference with disease==normal: %d" % (tag, len(x)))
    if len(x):
        t = x.groupby(["study", "organ_groups", "donor_disease", "sample_category"], observed=True).agg(cells=("donor_id", "size"), donors=("donorID_unified", "nunique"),
              level_1=("level_1_annot", lambda v: dict(v.astype(str).value_counts()[lambda q: q > 0])), n_level_2=("level_2_annot", "nunique"), n_level_3=("level_3_annot", "nunique"),
              age=("age_unified", lambda v: dict(v.astype(str).value_counts()[lambda q: q > 0])), assay=("assay", lambda v: dict(v.astype(str).value_counts()[lambda q: q > 0])))
        print(t.to_string()); t.to_csv("results/%s_additional_normal_cells_by_study.tsv" % tag, sep="\t")
    y = o[~inref].groupby("study", observed=True).agg(cells=("donor_id", "size"), donors=("donorID_unified", "nunique"), disease=("disease", lambda v: dict(v.astype(str).value_counts()[lambda q: q > 0])))
    print("[%s] all cells not in healthy reference, by study:" % tag); print(y.to_string())
