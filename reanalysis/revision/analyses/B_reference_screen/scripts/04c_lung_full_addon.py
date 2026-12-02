#!/usr/bin/env python
"""HLCA full add-on checks (obs only): label provenance of extension cells, core containment, primary-data flags,
donor-ID overlap between studies, and covariates of the candidate design. Run from the B_reference_screen directory."""
import pandas as pd
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 200)
o = pd.read_parquet("data/obs/lung_hlca_full.obs.prepared.parquet")
c = pd.read_parquet("data/obs/lung_hlca_core.obs.parquet", columns=["study", "ann_level_3"])
print("core barcodes contained in full index: %.4f ; full cells flagged core: %d ; core object cells: %d" % (c.index.isin(o.index).mean(), (o.core_or_extension == "core").sum(), len(c)))
j = o.loc[c.index, "ann_level_3"].astype(str)
print("ann_level_3 identical for core cells in core vs full object: %.6f" % (j.values == c.ann_level_3.astype(str).values).mean())
print("is_primary_data by core/extension:\n", pd.crosstab(o.core_or_extension, o.is_primary_data).to_string())
print("studies with non-primary cells:\n", pd.crosstab(o.study, o.is_primary_data).loc[lambda t: t[False] > 0].to_string())
e = o[o.core_or_extension == "extension"]
a = e.ann_level_3.astype(str); t = e.transf_ann_level_3_label.astype(str); u = e.transf_ann_level_3_uncert
print("\n[extension label provenance] n=%d; ann_level_3 == transf_ann_level_3_label: %.4f ; ann_level_3 == 'Unknown': %.4f ; other: %.4f" % (len(e), (a == t).mean(), (a == "Unknown").mean(), ((a != t) & (a != "Unknown")).mean()))
print("  max uncertainty where label kept: %.6f ; min uncertainty where 'Unknown': %.6f" % (u[a == t].max(), u[a == "Unknown"].min()))
print("  'other' cases (ann_level_3 value -> count):", a[(a != t) & (a != "Unknown")].value_counts().head(6).to_dict(), "| their transferred labels:", t[(a != t) & (a != "Unknown")].value_counts().head(6).to_dict())
print("  core cells: transf_ann_level_3_label values:", o[o.core_or_extension == "core"].transf_ann_level_3_label.astype(str).value_counts().head(3).to_dict())
print("  original author labels present (original_ann_nonharmonized not null) by core/extension:", o.groupby("core_or_extension", observed=True).original_ann_nonharmonized.agg(lambda v: (~v.astype(str).isin(["None", "nan", "Unknown", ""])).mean()).round(4).to_dict())
d = o.groupby("donor_id", observed=True).study.agg(lambda v: sorted(set(v.astype(str))))
print("\ndonor_id strings occurring in >1 study:", {k.split("483747")[-1]: v for k, v in d.items() if len(v) > 1})
el = o[o.elig_adult & o.elig_normal & o.elig_cell_10x & o.region_lung_tissue_parenchyma_or_unspecified]
S = ["Banovich_Kropski_2020", "Misharin_Budinger_2018", "Schiller_2021", "Meyer_2021", "Teichmann_Meyer_2019", "Lafyatis_Rojas_2019", "Krasnow_2020", "Meyer_2019", "Tata_unpubl", "Misharin_2021"]
x = el[el.study.isin(S)]
tab = x.groupby("study", observed=True).agg(cells=("donor_id", "size"), donors=("donor_id", "nunique"), label_provenance=("label_provenance", "first"),
        frac_label_unknown_or_none=("ann_level_3", lambda v: round(v.astype(str).isin(["Unknown", "None"]).mean(), 4)), frac_primary=("is_primary_data", "mean"),
        assay=("assay", lambda v: dict(v.astype(str).value_counts()[lambda q: q > 0])), lung_condition=("lung_condition", lambda v: sorted(set(v.astype(str)))),
        dissociation=("tissue_dissociation_protocol", lambda v: sorted(set(v.astype(str)))), fresh_or_frozen=("fresh_or_frozen", lambda v: sorted(set(v.astype(str)))),
        subject_type=("subject_type", lambda v: sorted(set(v.astype(str)))), sampling=("tissue_sampling_method", lambda v: sorted(set(v.astype(str)))),
        age_range=("age_or_mean_of_age_range", lambda v: "%.0f-%.0f" % (v.min(), v.max())), sex=("sex", lambda v: dict(v.astype(str).value_counts()[lambda q: q > 0])),
        donor_ids=("donor_id", lambda v: sorted(set(i.split("483747")[-1] for i in v.astype(str)))[:8]))
print("\ncovariates of candidate lung-parenchyma studies (population B of lung_hlca_full):\n", tab.to_string())
tab.to_csv("results/lung_candidate_design_study_covariates.tsv", sep="\t")
