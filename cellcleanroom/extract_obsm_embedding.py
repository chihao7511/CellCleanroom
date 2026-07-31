"""Extract an AnnData obsm matrix to a NumPy embedding file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def validate_cell_order(observed: list[str], expected: list[str]) -> None:
    if len(observed) != len(expected):
        raise ValueError(
            f"Cell count mismatch: observed {len(observed)}, expected {len(expected)}"
        )
    for index, (observed_id, expected_id) in enumerate(zip(observed, expected)):
        if observed_id != expected_id:
            raise ValueError(
                f"Cell order mismatch at position {index}: "
                f"observed {observed_id!r}, expected {expected_id!r}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--obsm-key", default="X_uce")
    parser.add_argument("--output-npy", required=True)
    parser.add_argument("--output-meta", required=True)
    parser.add_argument("--expected-h5ad")
    args = parser.parse_args(argv)

    import scanpy as sc

    h5ad = Path(args.h5ad)
    adata = sc.read_h5ad(h5ad)
    if args.obsm_key not in adata.obsm:
        available = sorted(str(key) for key in adata.obsm.keys())
        raise KeyError(f"Missing obsm key {args.obsm_key!r}; available keys: {available}")

    cell_order_match = None
    if args.expected_h5ad:
        expected = sc.read_h5ad(args.expected_h5ad, backed="r")
        try:
            validate_cell_order(
                [str(value) for value in adata.obs_names],
                [str(value) for value in expected.obs_names],
            )
        finally:
            expected.file.close()
        cell_order_match = True

    embeddings = np.asarray(adata.obsm[args.obsm_key], dtype=np.float32)
    output_npy = Path(args.output_npy)
    output_meta = Path(args.output_meta)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    output_meta.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy, embeddings)
    summary = {
        "source_h5ad": str(h5ad),
        "obsm_key": args.obsm_key,
        "output_npy": str(output_npy),
        "shape": [int(value) for value in embeddings.shape],
        "dtype": str(embeddings.dtype),
        "expected_h5ad": args.expected_h5ad,
        "cell_order_match": cell_order_match,
    }
    output_meta.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {args.obsm_key} embeddings {embeddings.shape} to {output_npy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
