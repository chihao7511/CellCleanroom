"""Shared end of the three mask builders: sparse boolean mask (cells x source genes), checks, share gate, receipt."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c


def finish(cohort, model, a, x, kept_columns, replay, code_file):
    """kept_columns: per cell, the source-gene columns that were present in the model input of that cell.

    Gate (protocol section 3): the count share of the mask, recomputed from the cohort counts, must equal the per-cell
    `input_count_share` stored by E2 for every cell exactly, the replay must have been exact for every cell, and the
    mask must be a subset of the cell's non-zero counts.
    """
    c.MASKS.mkdir(parents=True, exist_ok=True)
    n, g = x.shape
    c.need(len(kept_columns) == n, "One gene set per cell required")
    sizes = np.array([len(k) for k in kept_columns], dtype=np.int64)
    indptr = np.concatenate([[0], np.cumsum(sizes)])
    indices = np.concatenate(kept_columns).astype(np.int32)
    mask = sp.csr_matrix((np.ones(len(indices), dtype=np.bool_), indices, indptr), shape=(n, g))
    mask.sort_indices()
    c.need(mask.has_canonical_format and mask.nnz == len(indices), "Duplicate gene in a cell's set")
    x64 = x.astype(np.float64)
    xm = x64.multiply(mask).tocsr()
    xm.eliminate_zeros()
    subset = bool(xm.nnz == mask.nnz)
    total = np.asarray(x64.sum(axis=1)).ravel()
    share = np.asarray(xm.sum(axis=1)).ravel() / total
    stored_path = c.E2 / "results/coverage" / f"retention_{model}_{cohort}.tsv.gz"
    stored = pd.read_csv(stored_path, sep="\t")
    c.need(stored.cell_id.astype(str).tolist() == a.cell_id.astype(str).tolist(), "Stored share table order differs")
    reference = stored.input_count_share.to_numpy(dtype=np.float64)
    equal = share == reference
    exact_cells = int(replay.pop("cells_exact"))
    genes_equal = None
    if model != "geneformer_v1":                      # E2 stored the number of genes in the input for scGPT and UCE
        genes_equal = int((sizes == stored.input_genes.to_numpy()).sum())
    ok = bool(equal.all() and subset and exact_cells == n and (genes_equal is None or genes_equal == n))
    out = c.mask_path(cohort, model)
    c.need(not out.exists(), "Mask already written; never overwritten")
    sp.save_npz(out, mask, compressed=True)
    c.write_new(c.mask_receipt(cohort, model), dict(utc=c.now(), cohort=cohort, model=model, status="PASS" if ok else "FAIL",
        cells=int(n), source_genes=int(g), mask_entries=int(mask.nnz), genes_per_cell_median=float(np.median(sizes)),
        genes_per_cell_min=int(sizes.min()), genes_per_cell_max=int(sizes.max()),
        mask_is_subset_of_nonzero_counts=subset, replay_exact_cells=exact_cells,
        share_gate=dict(stored_table=str(stored_path), stored_table_sha256=c.sha(stored_path), cells_share_identical=int(equal.sum()),
                        max_abs_share_difference=float(np.abs(share - reference).max()),
                        cells_gene_number_identical=genes_equal, median_share=float(np.median(share))),
        replay=replay, model_forwards=0, fits=0, mask_sha256=c.sha(out),
        code_sha256={Path(code_file).name: c.sha(code_file), "e3_masklib.py": c.sha(__file__), "e3common.py": c.sha(c.HERE / "e3common.py")}))
    print(cohort, model, "mask", "PASS" if ok else "FAIL", "identical shares", int(equal.sum()), "of", n)
