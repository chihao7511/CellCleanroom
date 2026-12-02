"""Workstream C1b - step 02 (C1 step 02 adapted to the lung cohort of workstream D): prove row alignment between every frozen embedding and the obs table used.
Read-only on all pre-existing files. Writes results/alignment/*.json and results/frozen_obs_{cohort}.tsv.
No metric of any kind is computed here."""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, h5py

R = Path("/path/to/cellcleanroom_work/work/as_revision_20261102")
OUT = R / "revision/C1b_integration_lung/results"
D = R / "revision/D_lung_encoders"
(OUT / "alignment").mkdir(parents=True, exist_ok=True)
MODELS = ["geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]
DIMS = {"geneformer_v1": 256, "scgpt_cp": 512, "uce_4l": 1280, "uce_33l": 1280}
COHORTS = {
    "lung": dict(counts=D / "data/lung/lung_counts.h5ad",
                 receipt=D / "data/lung/lung_receipt.json",
                 verified=D / "data/lung/MATERIALIZED.json",
                 manifest=D / "data/lung/assignments.csv",
                 cell_ids_txt=D / "data/lung/cell_ids.txt",
                 jobs=D / "runs", prefix="lung_", n=27000,
                 keep=["donor_id", "sample", "assay", "sex", "development_stage", "smoking_status", "tissue", "disease",
                       "coarse_label", "fine_label"]),
}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def ordered_digest(values):  # identical to cellcleanroom.repair_contract_v1.ordered_digest / integration_analysis_v1
    h = hashlib.sha256()
    for v in values:
        e = str(v).encode("utf-8"); h.update(len(e).to_bytes(8, "big")); h.update(e)
    return h.hexdigest()

def csr_parts(path):
    with h5py.File(path, "r") as f:
        g = f["X"]
        return g["data"][:], g["indices"][:], g["indptr"][:], tuple(g.attrs["shape"])

def main(cohort):
    c = COHORTS[cohort]; proof = dict(cohort=cohort, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), checks={})
    counts_sha = sha(c["counts"]); receipt = json.loads(c["receipt"].read_text())
    a = ad.read_h5ad(c["counts"], backed="r")
    obs_ids = a.obs_names.astype(str).tolist(); var_ids = a.var_names.astype(str).tolist()
    obs = a.obs.copy(); a.file.close()
    assert len(obs_ids) == c["n"] == len(set(obs_ids))
    od = ordered_digest(obs_ids)
    proof["counts"] = dict(path=str(c["counts"]), sha256=counts_sha, receipt=str(c["receipt"]), receipt_sha256=sha(c["receipt"]),
                           receipt_input_sha256=receipt["input_sha256"], n_obs=len(obs_ids), n_vars=len(var_ids),
                           ordered_cell_ids_sha256_recomputed=od, ordered_cell_ids_sha256_receipt=receipt["ordered_cell_ids_sha256"],
                           upstream_verification_status=json.loads(c["verified"].read_text())["status"])
    assert counts_sha == receipt["input_sha256"], "counts file hash differs from its receipt"
    assert od == receipt["ordered_cell_ids_sha256"], "obs order differs from receipt"
    man = pd.read_csv(c["manifest"], dtype=str, keep_default_na=False)
    assert man["cell_id"].tolist() == obs_ids, "manifest order differs from h5ad obs order"
    if cohort == "lung":  # lung-specific: the workstream-D materialisation record binds counts, manifest and the cell-ID file
        mat = json.loads(c["verified"].read_text()); man_sha = sha(c["manifest"]); ids_file_sha = sha(c["cell_ids_txt"])
        assert mat["files"]["lung_counts.h5ad"] == counts_sha and mat["files"]["assignments.csv"] == man_sha == receipt["selection_manifest_sha256"]
        assert mat["files"]["cell_ids.txt"] == ids_file_sha and c["cell_ids_txt"].read_text().splitlines() == obs_ids
        assert mat["files"]["lung_receipt.json"] == sha(c["receipt"]) and mat["cells"] == c["n"]
        assert man["master_row"].astype(int).tolist() == list(range(c["n"]))
        proof["lung_materialisation"] = dict(record=str(c["verified"]), record_sha256=sha(c["verified"]), status=mat["status"],
                                             manifest=str(c["manifest"]), manifest_sha256=man_sha, cell_ids_txt=str(c["cell_ids_txt"]),
                                             cell_ids_txt_sha256=ids_file_sha, cell_ids_txt_equals_obs_names=True,
                                             manifest_master_row_is_0_to_n_minus_1=True)
        proof["checks"]["assignments_rows_equal_counts_rows_by_explicit_cell_ids"] = True
    for k in c["keep"]:
        assert man[k].tolist() == obs[k].astype(str).tolist(), f"manifest/h5ad obs disagree for {k}"
    proof["checks"]["manifest_rows_and_metadata_equal_h5ad_obs"] = True
    if cohort == "skin":
        pv = json.loads(c["parent_verified"].read_text()); psha = sha(c["parent"])
        assert psha == pv["master_sha256"] == receipt["parent_input_sha256"]
        p = ad.read_h5ad(c["parent"], backed="r")
        assert p.obs_names.astype(str).tolist() == obs_ids and p.var_names.astype(str).tolist() == var_ids
        for k in c["keep"]:
            assert p.obs[k].astype(str).tolist() == obs[k].astype(str).tolist()
        p.file.close()
        d1, i1, p1, s1 = csr_parts(c["counts"]); d2, i2, p2, s2 = csr_parts(c["parent"])
        assert s1 == s2 and np.array_equal(p1, p2) and np.array_equal(i1, i2) and np.array_equal(d1, d2)
        proof["skin_master_choice"] = dict(
            used=str(c["counts"]), used_sha256=counts_sha, parent=str(c["parent"]), parent_sha256=psha,
            parent_status=pv["status"], bridge_status=json.loads(c["verified"].read_text())["status"],
            x_obs_names_var_names_and_label_columns_identical_to_parent=True, nnz=int(len(d1)),
            reason=("public_alternatives_v1/skin34k_input_02/master_counts.h5ad is the independently count-replayed raw master "
                    "(PASS_INDEPENDENT_RAW_ONLY_INPUT_AND_PREFIX). skin_encoder_bridge_v1/attempt01/master_counts.h5ad is a metadata-only copy "
                    "(adds obs.n_counts and var.gene_symbols) whose sha256 is the input_sha256 bound in all four encoder VERIFIED.json files. "
                    "The bridge copy is used so that counts, obs and embeddings share one hash chain; its X/obs_names/var_names/labels were "
                    "re-verified here to be identical to the verified parent."))
    proof["embeddings"] = {}
    for m in MODELS:
        job = c["jobs"] / (c["prefix"] + m); inv = sorted((job / "invocations").iterdir())
        assert len(inv) == 1, "expected exactly one invocation"
        inv = inv[0]; ver = json.loads((job / "VERIFIED.json").read_text()); comp = json.loads((inv / "COMPLETE.json").read_text())
        assert ver["status"] == "PASS_INDEPENDENT_OUTPUT_AND_BATCH_INTEGRITY" and ver["cells"] == c["n"]
        assert ver["input_sha256"] == counts_sha, "encoder input hash is not the counts file used here"
        e_sha = sha(inv / "embedding.npy"); ids_sha = sha(inv / "embedding_cell_ids.txt")
        assert e_sha == ver["embedding_sha256"] == comp["output_sha256"]["embedding.npy"]
        assert ids_sha == ver["cell_ids_file_sha256"] == comp["output_sha256"]["embedding_cell_ids.txt"]
        ids_txt = (inv / "embedding_cell_ids.txt").read_text().splitlines(); ids_json = json.loads((inv / "embedding_cell_ids.json").read_text())
        assert ids_txt == ids_json == obs_ids, "explicit ordered ID arrays differ"
        x = np.load(inv / "embedding.npy", allow_pickle=False, mmap_mode="r")
        assert x.shape == (c["n"], DIMS[m]) and np.isfinite(x).all()
        norms = np.linalg.norm(np.asarray(x, dtype=np.float64), axis=1)
        rec = dict(job=str(job), invocation=inv.name, embedding=str(inv / "embedding.npy"), embedding_sha256=e_sha, shape=list(x.shape), dtype=str(x.dtype),
                   cell_ids_txt_sha256=ids_sha, ordered_cell_ids_sha256=ordered_digest(ids_txt), ids_txt_equal_ids_json_equal_obs_names=True,
                   encoder_input_sha256=ver["input_sha256"], verified_status=ver["status"], all_finite=True,
                   row_l2_norm_min=float(norms.min()), row_l2_norm_max=float(norms.max()),
                   n_exact_duplicate_rows=int(c["n"] - len(np.unique(np.asarray(x), axis=0))))
        if m == "geneformer_v1":
            sec = json.loads((inv / "SECONDARY_LAYER_MINUS2.json").read_text())
            assert ver["binding"]["geneformer_primary_layer"] == -1 and sec["layer"] == -2
            assert e_sha not in (sec["raw_sha256"], sec["l2_sha256"]), "primary file equals a secondary-layer file"
            assert sha(inv / "secondary_layer_minus2_l2.npy") == sec["l2_sha256"]
            rec.update(geneformer_primary_layer=-1, primary_is_not_secondary_layer_file=True, secondary_l2_sha256=sec["l2_sha256"])
        proof["embeddings"][m] = rec
    keep = obs[c["keep"]].astype(str).copy(); keep.insert(0, "cell_id", obs_ids)
    tsv = OUT / f"frozen_obs_{cohort}.tsv"; keep.to_csv(tsv, sep="\t", index=False)
    proof["frozen_obs"] = dict(path=str(tsv), sha256=sha(tsv), columns=list(keep.columns),
                               n_unique={k: int(keep[k].nunique()) for k in c["keep"]})
    proof["status"] = "PASS_ROW_ALIGNMENT_ALL_FOUR_ENCODERS"
    (OUT / "alignment" / f"ALIGNMENT_PROOF_{cohort}.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(cohort, proof["status"], json.dumps(proof["frozen_obs"]["n_unique"]))

if __name__ == "__main__":
    for co in sys.argv[1:]:
        main(co)
