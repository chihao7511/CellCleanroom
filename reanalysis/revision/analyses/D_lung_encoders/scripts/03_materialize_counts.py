"""Materialise the frozen selection as a raw-count H5AD plus receipt, then verify it by an
independent direct read of the selected rows from the source file. No model, no fit."""
import json
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata._io.specs import read_elem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = c.owned(c.D / "data/lung")
CACHE = c.D / "data/source_cache"


def main():
    selection = c.read(OUT / "SELECTION.json")
    for name, digest in selection["files"].items():
        assert c.sha(c.D / name) == digest, "Selection file changed: " + name
    evidence = c.read(c.D / "results/count_evidence/COUNT_EVIDENCE.json")
    assert evidence["gate"]["status"] == "PASS_RAW_INTEGER_COUNTS"
    for name, digest in evidence["cache"]["files"].items():
        assert c.sha(CACHE / name) == digest, "Source cache changed: " + name
    table = pd.read_csv(OUT / "assignments.csv", keep_default_na=False, dtype=str).set_index("cell_id")
    for col in ("master_row", "source_row", "coarse_native_level3", "donor_fold", "random_fold"):
        table[col] = table[col].astype(np.int64)
    ids = table.index.tolist()
    assert c.ordered_digest(ids) == selection["ordered_cell_ids_sha256"]
    study_rows = np.load(CACHE / "study_source_rows.npy")
    study_ids = json.loads((CACHE / "study_cell_ids.json").read_text())
    position = pd.Series(np.arange(len(study_ids)), index=study_ids)
    local = position.loc[ids].to_numpy()
    assert np.array_equal(study_rows[local], table.source_row.to_numpy())
    x = sp.load_npz(CACHE / "study_raw_csr.npz").tocsr()[local].tocsr()
    x.sort_indices()
    x.indices = x.indices.astype(np.int32)
    x.indptr = x.indptr.astype(np.int32)
    assert x.dtype == np.float32 and x.shape == (len(ids), 27402)
    assert np.isfinite(x.data).all() and (x.data >= 0).all() and (x.data == np.floor(x.data)).all()
    totals = np.asarray(x.astype(np.float64).sum(axis=1)).ravel()
    assert (totals > 0).all() and np.array_equal(np.asarray(x.sum(axis=1)).ravel().astype(np.float64), totals)
    var = pd.read_csv(CACHE / "raw_var.csv", keep_default_na=False, dtype=str).set_index("feature_id")
    var.index.name = None
    assert var.index.is_unique and var.index.str.fullmatch(r"ENSG\d+").all()
    assert not var.feature_name.str.strip().str.lower().isin({"", "nan", "none", "<na>"}).any()
    var["gene_symbols"] = var.feature_name.copy()
    obs = table.copy()
    obs.index.name = None
    obs["n_counts"] = totals
    master = ad.AnnData(X=x, obs=obs, var=var)
    master.uns["lineage"] = dict(source_sha256=c.SOURCE_SHA256, count_slot="raw/X", study=c.STUDY,
                                 protocol_sha256=selection["protocol_sha256"])
    path = OUT / "lung_counts.h5ad"
    assert not path.exists()
    master.write_h5ad(path, compression="gzip")
    manifest = OUT / "assignments.csv"
    receipt = dict(schema="cellcleanroom.external_counts.v1", status="FROZEN", input_h5ad=str(path), input_sha256=c.sha(path),
        count_slot="X", n_cells=len(ids), n_genes=int(x.shape[1]), cell_ids_json=str(OUT / "cell_ids.json"),
        cell_ids_sha256=c.sha(OUT / "cell_ids.json"), ordered_cell_ids_sha256=c.ordered_digest(ids),
        ordered_gene_ids_sha256=c.ordered_digest(var.index), gene_symbol_column="gene_symbols",
        selection_manifest_path=str(manifest), selection_manifest_sha256=c.sha(manifest),
        selection_protocol_sha256=selection["protocol_sha256"],
        source_provenance=dict(source_sha256=c.SOURCE_SHA256, source_count_slot="raw/X",
            evidence="HLCA core raw/X, every stored value of the study checked integer/non-negative/finite; "
                     + str(c.D / "results/count_evidence/COUNT_EVIDENCE.json")),
        scope="Workstream D lung cohort; raw counts in source dtype; no cell/gene/count/label/fold altered after selection")
    c.write_new(OUT / "lung_receipt.json", receipt)
    # Independent replay: read the selected rows straight from the source with anndata's backed reader.
    del master, x
    source = ad.read_h5ad(c.SOURCE_H5AD, backed="r")
    assert source.obs_names[table.source_row.to_numpy()].astype(str).tolist() == ids
    src = table.source_row.to_numpy()
    order = np.argsort(src)
    direct = source.raw.X[src[order], :][np.argsort(order), :].tocsr()
    source.file.close()
    written = ad.read_h5ad(path)
    assert written.obs_names.tolist() == ids and written.var_names.tolist() == var.index.tolist()
    assert written.X.dtype == np.float32 and (written.X != direct).nnz == 0 and written.X.nnz == direct.nnz
    assert np.array_equal(written.obs.n_counts.to_numpy(), np.asarray(direct.astype(np.float64).sum(axis=1)).ravel())
    for col in table.columns:
        assert written.obs[col].astype(str).tolist() == table[col].astype(str).tolist(), col
    # Existing receipt validator of the frozen kernels (imports no encoder).
    sys.path.insert(0, str(c.REV / "external_inference_v1"))
    from run_inference import validate_input
    for model in c.MODELS:
        validated, _, _ = validate_input(path, OUT / "lung_receipt.json", c.sha(OUT / "lung_receipt.json"), model)
        del validated
    duplicated = var.gene_symbols[var.gene_symbols.duplicated(keep=False)]
    c.write_new(OUT / "MATERIALIZED.json", dict(utc=c.now(), status="PASS_MATERIALIZED_AND_INDEPENDENT_SOURCE_REPLAY",
        cells=len(ids), genes=int(direct.shape[1]), nnz=int(direct.nnz), x_dtype="float32",
        direct_source_replay_exact=True, receipt_validator_passed_for=list(c.MODELS),
        total_counts=dict(min=float(totals.min()), median=float(np.median(totals)), max=float(totals.max())),
        duplicated_gene_symbols=sorted(set(duplicated)),
        files={p.name: c.sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},
        code_sha256=c.sha(__file__), model_forwards=0, fits=0))
    print((OUT / "MATERIALIZED.json").read_text())


if __name__ == "__main__":
    main()
