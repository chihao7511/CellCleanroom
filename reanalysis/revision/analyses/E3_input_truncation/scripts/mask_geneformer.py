"""Per-cell Geneformer V1 input gene sets from the STORED production token datasets (no tokenizer run, no model).

Usage: mask_geneformer.py <cohort>. Same reading as E2's cov_geneformer.py (sha256 2407b0c9...13d2): a source gene is
in the cell's set when its token is in the cell's stored token list (at most 2,048 rank-ordered tokens).
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c
import e3_masklib as lib

LIMIT = 2048


def main(cohort):
    from datasets import load_from_disk
    a, x, _ = c.load_inputs(cohort)
    masks = np.load(c.E2 / "results/coverage" / f"masks_{cohort}.npz")
    token = masks["geneformer_token"]
    inv = c.invocation(cohort, "geneformer_v1")
    receipt = c.read(inv / "work/tokenization_receipt.json")
    for rel, digest in receipt["token_files_sha256"].items():
        c.need(c.sha(inv / "work" / rel) == digest, "Stored token file changed: " + rel)
    ds = load_from_disk(str(inv / "work/tokens/counts.dataset"))
    c.need(list(ds["cellcleanroom_cell_id"]) == a.cell_id.tolist(), "Token dataset order differs from the cohort")
    kept, exact, i = [], 0, 0
    for batch in ds.iter(batch_size=2000):
        for ids in batch["input_ids"]:
            ids = np.asarray(ids, dtype=np.int64)
            lo, hi = x.indptr[i], x.indptr[i + 1]
            cols = x.indices[lo:hi]
            tk = token[cols]
            ok = tk >= 0
            keep = ok & np.isin(tk, ids)
            kept.append(np.sort(cols[keep]))
            expected = min(LIMIT, len(np.unique(tk[ok])))
            exact += int(len(ids) == expected and np.isin(ids, tk[ok]).all())
            i += 1
    c.need(i == x.shape[0], "Token dataset length differs")
    lib.finish(cohort, "geneformer_v1", a, x, kept,
               dict(cells_exact=exact, method="stored production token dataset", invocation=str(inv)), __file__)


if __name__ == "__main__":
    main(sys.argv[1])
