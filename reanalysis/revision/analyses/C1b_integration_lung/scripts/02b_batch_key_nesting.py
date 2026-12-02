"""Workstream C1b - step 02b (new in C1b): nesting of the candidate batch keys and their confounding with donor covariates.
Metadata only (the frozen obs table written by step 02). No expression value, embedding or metric is read or computed."""
import json, re, time
import pandas as pd
from c1_common import RES, COHORTS, N_RESAMPLES, load_obs, resample_donors, sha

cohort = "lung"; cfg = COHORTS[cohort]
obs = load_obs(cohort)
cov = ["assay", "sex", "development_stage", "smoking_status", "tissue", "disease"]
g = obs.groupby("donor_id")
const = {k: bool((g[k].nunique() == 1).all()) for k in cov}
don = pd.DataFrame({"n_cells": g.size(), "n_samples": g["sample"].nunique(),
                    "samples": g["sample"].agg(lambda s: ";".join(f"{k}:{v}" for k, v in s.value_counts().sort_index().items()))})
for k in cov:
    don[k] = g[k].agg(lambda s: "|".join(sorted(s.unique())))
don["age_years"] = don["development_stage"].map(lambda s: int(re.match(r"^(\d+)-year-old stage$", s).group(1)))
don.to_csv(RES / "alignment" / "donor_table_lung.tsv", sep="\t", index_label="donor_id")
smp = obs.groupby("sample").agg(n_cells=("cell_id", "size"), n_donors=("donor_id", "nunique"))
fine = obs["fine_label"].value_counts(); coarse = obs["coarse_label"].value_counts()
fine_donors = obs.groupby("fine_label")["donor_id"].nunique(); coarse_donors = obs.groupby("coarse_label")["donor_id"].nunique()
kept, out = resample_donors(cohort, 1)
rec = dict(
    cohort=cohort, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), source="frozen obs table (metadata only)",
    n_cells=int(len(obs)), n_donors=int(obs.donor_id.nunique()), n_samples=int(obs["sample"].nunique()),
    cells_per_donor=sorted(set(map(int, don.n_cells))),
    sample_nested_in_donor=bool((smp.n_donors == 1).all()),
    donors_with_exactly_one_sample=int((don.n_samples == 1).sum()),
    donors_with_more_than_one_sample={d[-12:]: s for d, s in don.loc[don.n_samples > 1, "samples"].items()},
    cells_per_sample=dict(min=int(smp.n_cells.min()), median=float(smp.n_cells.median()), max=int(smp.n_cells.max())),
    cells_whose_sample_level_equals_a_whole_donor=int(obs.donor_id.isin(don.index[don.n_samples == 1]).sum()),
    donor_covariates_constant_within_donor=const,
    donors_by_sex=don.sex.value_counts().to_dict(), donors_by_smoking_status=don.smoking_status.value_counts().to_dict(),
    donors_by_assay=don.assay.value_counts().to_dict(), donors_by_tissue=don.tissue.value_counts().to_dict(),
    donors_by_disease=don.disease.value_counts().to_dict(),
    age_years=dict(min=int(don.age_years.min()), median=float(don.age_years.median()), max=int(don.age_years.max()),
                   n_distinct=int(don.age_years.nunique())),
    donors_sex_by_smoking={f"{a}|{b}": int(v) for (a, b), v in don.groupby(["sex", "smoking_status"]).size().items()},
    donors_assay_by_smoking={f"{a}|{b}": int(v) for (a, b), v in don.groupby(["assay", "smoking_status"]).size().items()},
    donors_assay_by_sex={f"{a}|{b}": int(v) for (a, b), v in don.groupby(["assay", "sex"]).size().items()},
    labels=dict(
        fine_label=dict(n_levels=int(len(fine)), min_cells=int(fine.min()), n_levels_with_1_cell=int((fine == 1).sum()),
                        n_levels_below_10_cells=int((fine < 10).sum()), n_levels_below_50_cells=int((fine < 50).sum()),
                        n_levels_in_1_donor_only=int((fine_donors == 1).sum()), min_donors_per_level=int(fine_donors.min()),
                        n_levels_in_all_donors=int((fine_donors == obs.donor_id.nunique()).sum())),
        coarse_label=dict(n_levels=int(len(coarse)), min_cells=int(coarse.min()), n_levels_with_1_cell=int((coarse == 1).sum()),
                          n_levels_below_10_cells=int((coarse < 10).sum()), n_levels_below_50_cells=int((coarse < 50).sum()),
                          n_levels_in_1_donor_only=int((coarse_donors == 1).sum()), min_donors_per_level=int(coarse_donors.min()),
                          n_levels_in_all_donors=int((coarse_donors == obs.donor_id.nunique()).sum()))),
    resampling=dict(n_resamples=N_RESAMPLES, donors_left_out_per_resample=len(out), donors_kept_per_resample=len(kept),
                    cells_per_resample=int(obs.donor_id.isin(kept).sum())),
    donor_table=str(RES / "alignment" / "donor_table_lung.tsv"), donor_table_sha256=sha(RES / "alignment" / "donor_table_lung.tsv"))
(RES / "alignment" / "BATCH_KEY_NESTING_lung.json").write_text(json.dumps(rec, indent=2) + "\n")
print(json.dumps(rec, indent=1))
