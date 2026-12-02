"""Second evaluation of the mask share gate after a defect was found in the first one (AMENDMENTS.md, deviation 1).

The first evaluation (e3_masklib.finish) read E2's stored per-cell shares with pandas' default fast float parser,
which is not guaranteed to return the nearest double of the stored decimal text (errors of one unit in the last
place). This script changes nothing about a mask: it requires the mask file to have the SHA-256 written in its
first receipt, recomputes the per-cell count share with the same expression as the first evaluation, and compares
it for exact floating-point equality with the stored shares parsed (a) by the correctly rounding parser
(float_precision="round_trip") and, to document the cause, (b) by the default parser. Criterion unchanged:
exact equality for every cell, replay exact for every cell, mask a subset of the non-zero counts, and for scGPT and
UCE the stored number of genes for every cell. Usage: e3_mask_recheck.py <cohort>. Writes
results/masks/mask_<model>_<cohort>.RECHECK.json once per mask; the first receipts are kept unchanged.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c


def main(cohort):
    a, x, _ = c.load_inputs(cohort)
    x64 = x.astype(np.float64)
    total = np.asarray(x64.sum(axis=1)).ravel()
    for model in c.MODELS:
        out = c.MASKS / f"mask_{model}_{cohort}.RECHECK.json"
        first = c.read(c.mask_receipt(cohort, model))
        if out.exists():
            continue
        path = c.mask_path(cohort, model)
        c.need(c.sha(path) == first["mask_sha256"], "Mask file differs from its first receipt")
        mask = sp.load_npz(path).tocsr()
        xm = x64.multiply(mask).tocsr()
        xm.eliminate_zeros()
        subset = bool(xm.nnz == mask.nnz)
        share = np.asarray(xm.sum(axis=1)).ravel() / total
        stored_path = c.E2 / "results/coverage" / f"retention_{model}_{cohort}.tsv.gz"
        c.need(c.sha(stored_path) == first["share_gate"]["stored_table_sha256"], "Stored share table changed")
        exact = pd.read_csv(stored_path, sep="\t", float_precision="round_trip")
        fast = pd.read_csv(stored_path, sep="\t")
        c.need(exact.cell_id.astype(str).tolist() == a.cell_id.astype(str).tolist(), "Stored share table order differs")
        ref, ref_fast = exact.input_count_share.to_numpy(np.float64), fast.input_count_share.to_numpy(np.float64)
        sizes = np.diff(mask.indptr)
        genes_equal = None if model == "geneformer_v1" else int((sizes == exact.input_genes.to_numpy()).sum())
        n = x.shape[0]
        ok = bool((share == ref).all() and subset and first["replay_exact_cells"] == n and (genes_equal is None or genes_equal == n))
        c.write_new(out, dict(utc=c.now(), cohort=cohort, model=model, status="PASS" if ok else "FAIL", mask_sha256=first["mask_sha256"],
            first_receipt_status=first["status"], first_receipt_sha256=c.sha(c.mask_receipt(cohort, model)), cells=int(n),
            cells_share_identical_round_trip_parser=int((share == ref).sum()),
            max_abs_share_difference_round_trip_parser=float(np.abs(share - ref).max()),
            cells_share_identical_default_parser=int((share == ref_fast).sum()),
            cells_where_the_two_parsers_differ=int((ref != ref_fast).sum()),
            max_abs_difference_between_parsers=float(np.abs(ref - ref_fast).max()),
            mask_is_subset_of_nonzero_counts=subset, replay_exact_cells=first["replay_exact_cells"], cells_gene_number_identical=genes_equal,
            stored_table_sha256=c.sha(stored_path), pandas=pd.__version__, code_sha256=c.sha(__file__)))
        print(cohort, model, "recheck", "PASS" if ok else "FAIL", int((share == ref).sum()), "of", n, "| default parser:", int((share == ref_fast).sum()))


if __name__ == "__main__":
    main(sys.argv[1])
