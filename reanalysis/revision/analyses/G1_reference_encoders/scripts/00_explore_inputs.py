"""G1 step 0 - pre-protocol exploration. Metadata, identifiers, gene axes and count VALUES only.
No classifier fit, no encoder forward pass, no prediction, no score. Read-only on B2 / D / B.
Writes results/explore/EXPLORE.json. Usage: <venv-geneformer python> -B scripts/00_explore_inputs.py"""
import json
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
G1 = HERE.parent
R = G1.parent
B2 = R / "B2_lung_reference_transfer"
D = R / "D_lung_encoders"
SCREEN = R / "B_reference_screen"
PRIMARY = ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021"]
L8 = sorted(["AT2", "Dendritic cells", "EC venous", "Fibroblasts", "Macrophages", "Monocytes", "Secretory", "T cell lineage"])
out = {}

# ---- panels ---------------------------------------------------------------------------------------------------
man = {}
for comp in ("native", "matched"):
    for s in PRIMARY:
        man[(comp, s)] = pd.read_csv(B2 / "results/panels" / f"L8_{comp}_{s}.csv.gz", dtype=str)
union = pd.concat(man.values()).drop_duplicates("cell_id")
out["panels"] = dict(
    cells_per_panel={f"{c}|{s}": len(m) for (c, s), m in man.items()},
    distinct_cells_union=int(len(union)),
    distinct_cells_per_study=union.study.value_counts().to_dict(),
    native_matched_overlap={s: int(len(set(man[("native", s)].cell_id) & set(man[("matched", s)].cell_id))) for s in PRIMARY},
    duplicate_ids_within_any_panel=int(sum(m.cell_id.duplicated().sum() for m in man.values())),
    label_conflicts_between_native_and_matched=int(pd.concat(man.values()).groupby("cell_id").label.nunique().gt(1).sum()),
    assay_by_study={s: union[union.study == s].assay.value_counts().to_dict() for s in PRIMARY})

# ---- query mapping ----------------------------------------------------------------------------------------------
a = pd.read_csv(D / "data/lung/assignments.csv", keep_default_na=False, dtype=str)
q = pd.read_csv(B2 / "results/panels/L8_query_Banovich_Kropski_2020.csv.gz", dtype=str)
assert a.cell_id.is_unique and q.cell_id.is_unique
m = a.merge(q[["cell_id", "donor", "label", "row"]], on="cell_id", how="left", indicator=True)
inq = m[m._merge == "both"]
d_l8 = a[a.ann_level_3.isin(L8)]
out["query"] = dict(
    d_cells=len(a), d_donors=int(a.donor_id.nunique()), b2_query_cells=len(q), b2_query_donors=int(q.donor.nunique()),
    d_cells_in_b2_query=int(len(inq)), donors_remaining=int(inq.donor_id.nunique()),
    d_cells_with_L8_ann_level_3=int(len(d_l8)), d_L8_cells_not_in_b2_query=int((~d_l8.cell_id.isin(q.cell_id)).sum()),
    b2_label_equals_d_ann_level_3=bool((inq.label == inq.ann_level_3).all()),
    b2_label_equals_d_coarse_label=bool((inq.label == inq.coarse_label).all()),
    label_counts=inq.label.value_counts().reindex(L8).to_dict(),
    cells_per_donor=dict(min=int(inq.groupby("donor_id").size().min()), median=float(inq.groupby("donor_id").size().median()),
                         max=int(inq.groupby("donor_id").size().max())),
    donors_with_all_8_labels=int((inq.groupby("donor_id").label.nunique() == 8).sum()),
    labels_per_donor=inq.groupby("donor_id").label.nunique().value_counts().sort_index().to_dict(),
    donors_supporting_each_label=inq.groupby("label").donor_id.nunique().reindex(L8).to_dict(),
    donor_id_map_one_to_one=bool(inq.groupby("donor_id").donor.nunique().eq(1).all() and inq.groupby("donor").donor_id.nunique().eq(1).all()),
    assay_by_donor=inq.groupby("assay").donor_id.nunique().to_dict())

# ---- gene axes ------------------------------------------------------------------------------------------------
core_var = pd.read_csv(D / "data/source_cache/raw_var.csv", keep_default_na=False, dtype=str)
g = pd.read_csv(B2 / "results/gene_detection_by_study.tsv.gz", sep="\t")
shared = pd.read_csv(B2 / "results/shared_features.tsv.gz", sep="\t")
shared_genes = open(B2 / "data/selected/genes.txt").read().split()
assert sorted(shared.gene_id[shared.included]) == shared_genes
core_set, full_set = set(core_var.feature_id), set(g.gene_id)
full_pos = pd.Series(np.arange(len(g)), index=g.gene_id)
out["genes"] = dict(core_axis=len(core_var), full_axis=len(g), core_in_full=len(core_set & full_set), core_not_in_full=len(core_set - full_set),
    shared_b2=len(shared_genes), shared_in_core=len(set(shared_genes) & core_set),
    full_genes_detected_per_study={c.replace("nonzero_cells__", ""): int((g[c] > 0).sum()) for c in g.columns if c.startswith("nonzero_cells__")},
    full_genes_detected_per_study_inside_core_axis={c.replace("nonzero_cells__", ""): int(((g[c] > 0) & g.gene_id.isin(core_set)).sum())
                                                    for c in g.columns if c.startswith("nonzero_cells__")},
    core_symbol_equals_full_symbol=float((core_var.set_index("feature_id").feature_name.reindex(g.gene_id[g.gene_id.isin(core_set)]).to_numpy()
                                          == g.feature_name[g.gene_id.isin(core_set)].to_numpy()).mean()))

# ---- same cells, two objects: D query counts (core raw/X) versus B2 cache (full raw/X) ---------------------------
dq = ad.read_h5ad(D / "data/lung/lung_counts.h5ad")
assert dq.obs_names.tolist() == a.cell_id.tolist()
rows = np.load(B2 / "data/counts_cache/Banovich_Kropski_2020.rows.npy")
xb = sparse.load_npz(B2 / "data/counts_cache/Banovich_Kropski_2020.counts.npz").tocsr()
obs_full = pd.read_parquet(SCREEN / "data/obs/lung_hlca_full.obs.prepared.parquet", columns=["study"])
full_ids = obs_full.index.astype(str)
where = pd.Series(np.arange(len(rows)), index=full_ids[rows])
have = a.cell_id.isin(where.index).to_numpy()
sub_full = xb[where.loc[a.cell_id[have]].to_numpy()]
core_genes = dq.var_names.to_numpy()
in_full = np.isin(core_genes, g.gene_id)
cols = full_pos.loc[core_genes[in_full]].to_numpy()
f_on_core = sub_full[:, cols].astype(np.float64).tocsr()
c_on_common = dq.X[have][:, np.flatnonzero(in_full)].astype(np.float64).tocsr()
diff = (f_on_core - c_on_common).tocsr(); diff.eliminate_zeros()
tot_core = np.asarray(dq.X[have].astype(np.float64).sum(1)).ravel()
tot_full = np.asarray(sub_full.astype(np.float64).sum(1)).ravel()
tot_full_on_core = np.asarray(f_on_core.sum(1)).ravel()
tot_core_common = np.asarray(c_on_common.sum(1)).ravel()
out["query_core_vs_full"] = dict(d_cells_found_in_b2_cache=int(have.sum()), core_genes_present_in_full_axis=int(in_full.sum()),
    entries_differing_on_common_genes=int(diff.nnz), cells_with_any_difference=int((np.diff(diff.indptr) > 0).sum()),
    max_abs_difference=float(np.abs(diff.data).max()) if diff.nnz else 0.0,
    total_core_all_27402=dict(median=float(np.median(tot_core)), min=float(tot_core.min())),
    total_full_all_55329=dict(median=float(np.median(tot_full)), min=float(tot_full.min())),
    full_count_mass_outside_core_axis=float(1 - tot_full_on_core.sum() / tot_full.sum()),
    core_count_mass_on_genes_absent_from_full_axis=float(1 - tot_core_common.sum() / tot_core.sum()),
    core_mass_missing_in_full_per_cell=dict(median=float(np.median(1 - tot_full_on_core / tot_core)), p99=float(np.quantile(1 - tot_full_on_core / tot_core, 0.99)),
                                            max=float((1 - tot_full_on_core / tot_core).max())))

# ---- reference cells in the full object: mass inside / outside the core axis; presence in the core object ------
core_obs = pd.read_parquet(SCREEN / "data/obs/lung_hlca_core.obs.parquet", columns=["study"])
core_ids = set(core_obs.index.astype(str))
ref = {}
for s in PRIMARY:
    r = np.load(B2 / "data/counts_cache" / (s + ".rows.npy"))
    x = sparse.load_npz(B2 / "data/counts_cache" / (s + ".counts.npz")).tocsr()
    w = pd.Series(np.arange(len(r)), index=full_ids[r])
    ids = union.cell_id[union.study == s]
    assert ids.isin(w.index).all()
    sub = x[w.loc[ids].to_numpy()]
    assert (full_ids[union.row[union.study == s].astype(int).to_numpy()] == ids.to_numpy()).all()
    tot = np.asarray(sub.astype(np.float64).sum(1)).ravel()
    on = np.asarray(sub[:, cols].astype(np.float64).sum(1)).ravel()
    ref[s] = dict(panel_cells=int(len(ids)), in_core_object=int(ids.isin(core_ids).sum()), dtype=str(sub.dtype),
        total=dict(min=float(tot.min()), median=float(np.median(tot)), max=float(tot.max())),
        total_on_core_axis=dict(min=float(on.min()), median=float(np.median(on))),
        count_mass_outside_core_axis=float(1 - on.sum() / tot.sum()),
        per_cell_mass_outside=dict(median=float(np.median(1 - on / tot)), p99=float(np.quantile(1 - on / tot, 0.99)), max=float((1 - on / tot).max())),
        genes_detected_panel_cells=int((np.bincount(sub.indices, minlength=sub.shape[1]) > 0).sum()),
        genes_detected_panel_cells_on_core_axis=int((np.bincount(sub[:, cols].tocsr().indices, minlength=len(cols)) > 0).sum()))
out["reference_cells_full_object"] = ref
(G1 / "results/explore").mkdir(parents=True, exist_ok=True)
with open(G1 / "results/explore/EXPLORE.json", "x") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
