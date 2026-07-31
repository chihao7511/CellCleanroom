"""Prepare an H5AD file for Geneformer tokenization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _as_ensembl(values) -> list[str]:
    return [str(value).split(".", 1)[0].upper() for value in values]


def _sum_counts(x) -> np.ndarray:
    sums = x.sum(axis=1)
    if hasattr(sums, "A1"):
        return sums.A1
    return np.asarray(sums).reshape(-1)


def _sanitize_counts(values) -> np.ndarray:
    counts = np.array(values, dtype=float, copy=True)
    counts[~np.isfinite(counts)] = 0
    counts[counts <= 0] = 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument(
        "--ensembl-source",
        default="auto",
        choices=["auto", "index", "ensembl_id", "feature_id"],
    )
    parser.add_argument("--cell-id-field", default="cellcleanroom_cell_id")
    args = parser.parse_args(argv)

    import scanpy as sc

    adata = sc.read_h5ad(args.h5ad)

    if args.ensembl_source == "index":
        ensembl = _as_ensembl(adata.var_names)
        source = "index"
    elif args.ensembl_source in adata.var.columns:
        ensembl = _as_ensembl(adata.var[args.ensembl_source])
        source = args.ensembl_source
    elif "ensembl_id" in adata.var.columns:
        ensembl = _as_ensembl(adata.var["ensembl_id"])
        source = "ensembl_id"
    elif "feature_id" in adata.var.columns:
        ensembl = _as_ensembl(adata.var["feature_id"])
        source = "feature_id"
    else:
        ensembl = _as_ensembl(adata.var_names)
        source = "index"

    adata.var["ensembl_id"] = ensembl
    adata.obs[args.cell_id_field] = [str(x) for x in adata.obs_names]
    adata.obs["filter_pass"] = 1

    if "n_counts" not in adata.obs.columns:
        if "total_counts" in adata.obs.columns:
            adata.obs["n_counts"] = np.asarray(adata.obs["total_counts"], dtype=float)
            n_counts_source = "obs.total_counts"
        else:
            adata.obs["n_counts"] = _sum_counts(adata.X).astype(float)
            n_counts_source = "X.sum(axis=1)"
    else:
        n_counts_source = "obs.n_counts"

    adata.obs["n_counts"] = _sanitize_counts(adata.obs["n_counts"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)

    summary = {
        "input_h5ad": args.h5ad,
        "output_h5ad": args.out,
        "shape": [int(adata.n_obs), int(adata.n_vars)],
        "ensembl_source": source,
        "n_counts_source": n_counts_source,
        "cell_id_field": args.cell_id_field,
        "unique_ensembl_ids": int(len(set(ensembl))),
        "n_version_stripped_ids": int(sum("." in str(x) for x in adata.var["ensembl_id"])),
    }
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote Geneformer-ready H5AD {adata.shape} to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
