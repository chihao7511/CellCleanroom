#!/usr/bin/env python
"""Emit markdown table fragments for SCREEN_REPORT.md from the result TSVs / API JSON (no new computation on cells).
Usage: python -I 07_report_tables.py <B_reference_screen dir> <out.md>"""
import sys, os, json, glob, pandas as pd
B, out = sys.argv[1], sys.argv[2]
L = []
def md(df, index=False):
    df = df.reset_index() if index else df
    L.append("| " + " | ".join(map(str, df.columns)) + " |"); L.append("|" + "---|" * len(df.columns))
    for _, r in df.iterrows(): L.append("| " + " | ".join("" if (isinstance(v, float) and pd.isna(v)) else (str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v)) for v in r.values) + " |")
    L.append("")
L.append("## T1. Collection inventory (Discover API, fetched %s)\n" % open(os.path.join(B, "data/api/fetch_time_utc.txt")).read().strip())
for f in sorted(glob.glob(os.path.join(B, "data/api/collection_*.json"))):
    c = json.load(open(f))
    L.append("**%s** — collection `%s`, version `%s`, published %s, revised %s, DOI %s\n" % (c["name"], c["collection_id"], c["collection_version_id"], c["published_at"][:10], (c.get("revised_at") or "")[:10], c.get("doi")))
    rows = [dict(title=d["title"], dataset_id=d["dataset_id"], dataset_version_id=d["dataset_version_id"], cells=d["cell_count"], primary_cells=d["primary_cell_count"], donor_ids=len(d["donor_id"]),
                 genes=d["feature_count"], h5ad_GB=round([a["filesize"] for a in d["assets"] if a["filetype"] == "H5AD"][0] / 1e9, 2)) for d in c["datasets"]]
    md(pd.DataFrame(rows).sort_values("cells", ascending=False))
def study_tab(atlas, pop, extra):
    x = pd.read_csv(os.path.join(B, "results", atlas, pop, "study_summary.tsv"), sep="\t")
    x = x[x.eligible_cells > 0]
    cols = ["study", "cells_all", "donors_all", "eligible_cells", "eligible_donors", "eligible_donors_ge200cells", "eligible_samples"] + extra
    L.append("**%s / %s** (studies with >=1 eligible cell)\n" % (atlas, pop)); md(x[cols].sort_values("eligible_donors", ascending=False))
L.append("## T2. Per-study eligible donors and cells\n")
for pop in ["A_adult_normal_parenchyma", "C_adult_normal_airway", "D_adult_normal_nose"]:
    study_tab("lung_hlca_core", pop, ["assay", "lung_condition", "tissue_sampling_method"])
for pop in ["A_adult_normal_parenchymaStated", "B_adult_normal_lungTissueParenchymaOrUnspecified", "C_adultOrAgeUnknown_normal_lungTissueParenchymaOrUnspecified"]:
    study_tab("lung_hlca_full", pop, ["label_provenance", "assay", "lung_condition", "tissue_coarse_unharmonized", "development_stage_known"])
for pop in ["A_adult_strict_largeIntestine", "B_adult_strict_smallIntestine", "C_adult_strict_stomach", "D_adult_strict_oesophagus", "E_adult_strict_oralMucosa", "F_adult_relaxed_largeIntestine", "G_adult_relaxed_smallIntestine", "H_adult_relaxed_stomach", "K_adult_relaxed_allOrgansPooled"]:
    study_tab("gut_healthy_reference", pop, ["assay", "sample_category", "cell_fraction_unified"])
L.append("## T3. Gates side by side (support variant S1: label needs >=50 cells from >=3 donors; S2: the 3 donors must each have >=10 cells)\n")
L.append("Cells: `qualifying studies / shared labels` ; `F` marks >=5 references AND >=8 shared labels; `[best6=k]` = largest shared-label count over any 6-study subset.\n")
for atlas, levels in (("lung_hlca_core", ["ann_level_3", "ann_level_2", "ann_finest_level"]), ("lung_hlca_full", ["ann_level_3", "ann_level_2", "ann_finest_level"]), ("gut_healthy_reference", ["level_2_annot", "level_3_annot", "level_1_annot"])):
    g = pd.read_csv(os.path.join(B, "results", atlas, "GATES.tsv"), sep="\t")
    g = g[g.label_level.isin(levels)]
    def cell(r):
        s = "%d / %d" % (r.n_qualifying, r.n_shared_labels)
        if r.n_qualifying > 6 and str(r.best_6subset_n_shared) not in ("", "nan"): s += " [best6=%d]" % int(float(r.best_6subset_n_shared))
        return s + (" **F**" if r.feasible_ge5refs_ge8labels else "")
    g["cell"] = g.apply(cell, axis=1)
    for sv in ["S1_donors_ge1cell", "S2_donors_ge10cells"]:
        t = g[g.support_variant == sv].pivot_table(index=["population", "label_level"], columns="min_donors", values="cell", aggfunc="first")
        t.columns = [">=%d donors%s" % (c, "" if c in (4, 6, 10) else " (sub-threshold)") for c in t.columns]
        L.append("**%s — %s**\n" % (atlas, sv)); md(t, index=True)
L.append("## T4. Label x study matrices for the lung-parenchyma candidate design (HLCA core, population A, ann_level_3)\n")
d = os.path.join(B, "results/lung_hlca_core/A_adult_normal_parenchyma")
c = pd.read_csv(os.path.join(d, "label_x_study_cells__ann_level_3.tsv"), sep="\t", index_col=0)
n = pd.read_csv(os.path.join(d, "label_x_study_donors_ge1cell__ann_level_3.tsv"), sep="\t", index_col=0)
t = c.astype(str) + " (" + n.astype(str) + ")"; t.index.name = "ann_level_3: cells (donors)"
md(t, index=True)
L.append("## T4b. Label x study matrix for the lung design with extension studies (HLCA full, population B, ann_level_3; extension labels are kNN-transferred, 'Unknown' excluded)\n")
d = os.path.join(B, "results/lung_hlca_full/B_adult_normal_lungTissueParenchymaOrUnspecified")
c = pd.read_csv(os.path.join(d, "label_x_study_cells__ann_level_3.tsv"), sep="\t", index_col=0)
n = pd.read_csv(os.path.join(d, "label_x_study_donors_ge1cell__ann_level_3.tsv"), sep="\t", index_col=0)
t = c.astype(str) + " (" + n.astype(str) + ")"; t.index.name = "ann_level_3: cells (donors)"
md(t, index=True)
L.append("## T5. Label x study matrix for the gut organ-pooled alternative (healthy reference, population K, level_2_annot; only the 10 studies qualifying at >=4 donors)\n")
d = os.path.join(B, "results/gut_healthy_reference/K_adult_relaxed_allOrgansPooled")
c = pd.read_csv(os.path.join(d, "label_x_study_cells__level_2_annot.tsv"), sep="\t", index_col=0)
n = pd.read_csv(os.path.join(d, "label_x_study_donors_ge1cell__level_2_annot.tsv"), sep="\t", index_col=0)
keep = ["Kim2022", "Williams2021", "Lee2020", "Elmentaite2021", "Madissoon2019", "Parikh2019", "Uzzan2022", "Dominguez2022", "James2020", "CostaDaSilva2022"]
t = c[keep].astype(str) + " (" + n[keep].astype(str) + ")"; t.index.name = "level_2_annot: cells (donors)"
md(t, index=True)
open(out, "w").write("\n".join(L) + "\n")
print("wrote", out, len(L), "lines")
