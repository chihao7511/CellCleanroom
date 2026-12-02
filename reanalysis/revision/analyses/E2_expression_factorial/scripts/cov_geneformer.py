"""Geneformer V1 input retention per cell from the STORED production token datasets (no tokenizer run, no model).

Usage: cov_geneformer.py <cohort>. The stored `counts.dataset` of the verified production invocation is the exact
rank-value encoding that the model received (at most 2,048 tokens). A source gene counts as retained when its
token is in the cell's token list. Check: token count == min(2048, number of accepted genes with a non-zero count).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c
from cov_masks import invocation

LIMIT = 2048


def main(cohort):
    from datasets import load_from_disk
    out = c.RESULTS / "coverage"
    a, x, _ = c.load_inputs(cohort)
    x = x.astype(np.float64)
    masks = np.load(out / f"masks_{cohort}.npz")
    token = masks["geneformer_token"]
    inv = invocation(cohort, "geneformer_v1")
    receipt = c.read(inv / "work/tokenization_receipt.json")
    for rel, digest in receipt["token_files_sha256"].items():
        c.need(c.sha(inv / "work" / rel) == digest, "Stored token file changed: " + rel)
    ds = load_from_disk(str(inv / "work/tokens/counts.dataset"))
    c.need(list(ds["cellcleanroom_cell_id"]) == a.cell_id.tolist(), "Token dataset order differs from the cohort")
    n = x.shape[0]
    total = np.asarray(x.sum(axis=1)).ravel()
    detected = np.diff(x.indptr)
    vocab_mass, input_mass, n_tokens, n_accepted, unknown = np.zeros(n), np.zeros(n), np.zeros(n, int), np.zeros(n, int), 0
    i = 0
    for batch in ds.iter(batch_size=2000):
        for ids in batch["input_ids"]:
            ids = np.asarray(ids, dtype=np.int64)
            lo, hi = x.indptr[i], x.indptr[i + 1]
            tk, dat = token[x.indices[lo:hi]], x.data[lo:hi]
            ok = tk >= 0
            kept = ok & np.isin(tk, ids)
            vocab_mass[i], input_mass[i] = dat[ok].sum(), dat[kept].sum()
            n_tokens[i], n_accepted[i] = len(ids), len(np.unique(tk[ok]))
            unknown += int((~np.isin(ids, tk[ok])).sum())
            i += 1
    c.need(i == n, "Token dataset length differs")
    expected = np.minimum(LIMIT, n_accepted)
    table = pd.DataFrame(dict(cell_id=a.cell_id, total_counts=total, detected_genes=detected,
        vocab_count_share=vocab_mass / total, input_count_share=input_mass / total,
        accepted_detected_genes=n_accepted, input_genes=n_tokens, limited=(n_accepted > LIMIT).astype(int)))
    table.to_csv(out / f"retention_geneformer_v1_{cohort}.tsv.gz", sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    c.write_new(out / f"retention_geneformer_v1_{cohort}.COMPLETE.json", dict(utc=c.now(), cohort=cohort, model="geneformer_v1",
        method="stored production token dataset; exact", cells=int(n), invocation=str(inv),
        token_length_equals_expected_cells=int((n_tokens == expected).sum()), tokens_not_explained_by_accepted_nonzero_genes=unknown,
        exact=bool((n_tokens == expected).all() and unknown == 0), cells_over_length_limit=int((n_accepted > LIMIT).sum()),
        stored_receipt=dict(min_tokens=receipt["min_tokens"], max_tokens=receipt["max_tokens"], median_tokens=receipt["median_tokens"]),
        observed=dict(min_tokens=int(n_tokens.min()), max_tokens=int(n_tokens.max()), median_tokens=float(np.median(n_tokens))),
        model_forwards=0, fits=0, code_sha256=c.sha(__file__),
        output_sha256=c.sha(out / f"retention_geneformer_v1_{cohort}.tsv.gz")))
    print(cohort, "geneformer exact:", bool((n_tokens == expected).all() and unknown == 0))


if __name__ == "__main__":
    main(sys.argv[1])
