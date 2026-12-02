"""C1 step 03: expression PCA baseline (manuscript recipe of integration_analysis_v1) + HVG count matrix for scVI.
Threads are set by the caller. No labels used."""
import json, sys, time
import numpy as np, anndata as ad, scanpy as sc, scipy.sparse as sp
from sklearn.decomposition import PCA
from c1_common import C, REPS, SEED, COHORTS, proof, load_obs, sha

P = dict(normalize_total=10000, transform="log1p", hvg_flavor="seurat", hvg_count=2000, n_bins=20, components=50,
         gene_scaling="none", center=True, svd_solver="randomized", iterated_power=7, whiten=False)


def main(cohort):
    t0 = time.time(); out = REPS / cohort; out.mkdir(parents=True, exist_ok=True)
    pr = proof(cohort); obs = load_obs(cohort)
    assert sha(pr["counts"]["path"]) == pr["counts"]["sha256"]
    data = ad.read_h5ad(pr["counts"]["path"])
    assert data.obs_names.astype(str).tolist() == obs.cell_id.tolist()
    v = data.X.data
    if not np.isfinite(v).all() or (v < 0).any() or (v != np.floor(v)).any():
        raise ValueError("Input is not finite nonnegative integer counts")
    if (np.asarray(data.X.sum(axis=1)).ravel() <= 0).any():
        raise ValueError("Zero-count row")
    counts = data.X.copy()
    sc.pp.normalize_total(data, target_sum=P["normalize_total"])
    sc.pp.log1p(data)
    sc.pp.highly_variable_genes(data, flavor=P["hvg_flavor"], n_top_genes=P["hvg_count"], n_bins=P["n_bins"], subset=False)
    hvg = data.var.highly_variable.to_numpy()
    if int(hvg.sum()) != P["hvg_count"]:
        raise ValueError("HVG count differs from frozen 2000; no silent change")
    fields = [k for k in ["highly_variable", "means", "dispersions", "dispersions_norm"] if k in data.var]
    data.var[fields].to_csv(out / "hvg.csv", index_label="feature_id")
    dense = data.X[:, hvg].toarray().astype(np.float32)
    model = PCA(n_components=P["components"], svd_solver=P["svd_solver"], random_state=SEED,
                iterated_power=P["iterated_power"], whiten=P["whiten"])
    z = model.fit_transform(dense).astype(np.float32)
    assert z.shape == (COHORTS[cohort]["n"], 50) and np.isfinite(z).all()
    np.save(out / "expression_pca.npy", z)
    np.savez_compressed(out / "pca_model.npz", components=model.components_, mean=model.mean_,
                        explained_variance=model.explained_variance_, explained_variance_ratio=model.explained_variance_ratio_,
                        singular_values=model.singular_values_, feature_ids=data.var_names[hvg].to_numpy(dtype=str))
    # raw counts of the same HVGs for scVI (same cell order; batch keys attached; labels deliberately NOT attached)
    keys = COHORTS[cohort]["batch_keys"]
    hv = ad.AnnData(X=sp.csr_matrix(counts[:, hvg]).astype(np.float32),
                    obs=obs.set_index("cell_id")[keys].copy(), var=data.var.loc[hvg, []].copy())
    hv_sum = np.asarray(hv.X.sum(axis=1)).ravel()
    hv.write_h5ad(out / "counts_hvg2000.h5ad")
    rec = dict(**P, seed=SEED, cohort=cohort, selected_features=int(hvg.sum()),
               explained_variance_ratio_sum=float(model.explained_variance_ratio_.sum()), labels_used=False,
               transductive_preprocessing=True, input_sha256=pr["counts"]["sha256"],
               expression_pca_sha256=sha(out / "expression_pca.npy"), hvg_csv_sha256=sha(out / "hvg.csv"),
               counts_hvg2000_sha256=sha(out / "counts_hvg2000.h5ad"),
               hvg_counts_per_cell_min=float(hv_sum.min()), hvg_zero_count_cells=int((hv_sum <= 0).sum()),
               seconds=round(time.time() - t0, 1))
    (out / "expression_pca.json").write_text(json.dumps(rec, indent=2) + "\n")
    print("PCA_DONE", cohort, json.dumps(rec))


if __name__ == "__main__":
    main(sys.argv[1])
