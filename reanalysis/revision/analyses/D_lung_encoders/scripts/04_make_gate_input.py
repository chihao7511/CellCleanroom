"""Equivalence-gate input: the first 64 cells of the verified skin master counts, same order.
Read-only on the skin files; writes only under data/gate. No model, no fit."""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

N = 64
BRIDGE = c.REV / "skin_encoder_bridge_v1/attempt01"
OUT = c.owned(c.D / "data/gate")


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    master_receipt = c.read(BRIDGE / "master_receipt.json")
    assert c.sha(BRIDGE / "master_receipt.json") == "ae6e4e9fa6f382e745ab4e04e3e50422647bc7ded944583f3b29dad1c2bd0068"
    assert c.sha(BRIDGE / "master_counts.h5ad") == master_receipt["input_sha256"] == "6b9d439bbb42effe2f66c1a6eef7a7d493589802834e2c6bf14166da390d746d"
    master = ad.read_h5ad(BRIDGE / "master_counts.h5ad")
    master_ids = c.read(BRIDGE / "master_cell_ids.json")
    assert master.obs_names.tolist() == master_ids
    g = master[:N].copy()
    ids = g.obs_names.tolist()
    assert ids == master_ids[:N] and g.X.dtype == master.X.dtype
    assert (g.X != master.X[:N]).nnz == 0
    path = OUT / "skin64_counts.h5ad"
    g.write_h5ad(path, compression="gzip")
    (OUT / "skin64_cell_ids.json").write_text(json.dumps(ids, indent=0) + "\n")
    back = ad.read_h5ad(path)
    assert back.obs_names.tolist() == ids and back.var_names.tolist() == master.var_names.tolist()
    assert back.X.dtype == master.X.dtype and (back.X != master.X[:N]).nnz == 0
    assert np.array_equal(back.obs.n_counts.to_numpy(), master.obs.n_counts.to_numpy()[:N])
    receipt = dict(schema="cellcleanroom.external_counts.v1", status="FROZEN", input_h5ad=str(path), input_sha256=c.sha(path),
        count_slot="X", n_cells=N, n_genes=int(g.n_vars), cell_ids_json=str(OUT / "skin64_cell_ids.json"),
        cell_ids_sha256=c.sha(OUT / "skin64_cell_ids.json"), ordered_cell_ids_sha256=c.ordered_digest(ids),
        ordered_gene_ids_sha256=c.ordered_digest(g.var_names), gene_symbol_column=master_receipt["gene_symbol_column"],
        source_provenance=master_receipt["source_provenance"],
        parent_input_sha256=master_receipt["input_sha256"], parent_input_path=master_receipt["input_h5ad"],
        scope="Exact first 64 rows of the verified skin master counts; technical equivalence gate for the workstream-D wrapper only")
    assert receipt["ordered_gene_ids_sha256"] == master_receipt["ordered_gene_ids_sha256"]
    c.write_new(OUT / "skin64_receipt.json", receipt)
    c.write_new(OUT / "MATERIALIZED.json", dict(utc=c.now(), status="PASS_EXACT_PREFIX_OF_SKIN_MASTER", cells=N,
        files={p.name: c.sha(p) for p in sorted(OUT.iterdir())}, code_sha256=c.sha(__file__), model_forwards=0, fits=0))
    print((OUT / "MATERIALIZED.json").read_text())


if __name__ == "__main__":
    main()
