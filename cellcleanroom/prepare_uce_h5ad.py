"""Prepare an H5AD file for UCE embedding by using gene symbols as var names."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gene-col", default="feature_name")
    parser.add_argument("--summary", default=None)
    args = parser.parse_args(argv)

    import scanpy as sc

    adata = sc.read_h5ad(args.h5ad)
    original_shape = [int(adata.n_obs), int(adata.n_vars)]
    original_var_names = adata.var_names.astype(str).tolist()
    if args.gene_col in adata.var:
        gene_names = adata.var[args.gene_col].astype(str)
        valid = gene_names.notna() & (gene_names != "") & (gene_names != "nan")
        adata = adata[:, valid.to_numpy()].copy()
        adata.var_names = gene_names[valid].to_numpy()
        adata.var_names_make_unique()
    else:
        adata.var_names_make_unique()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out, compression="gzip")
    summary = {
        "source_h5ad": args.h5ad,
        "output_h5ad": str(out),
        "gene_col": args.gene_col,
        "original_shape": original_shape,
        "output_shape": [int(adata.n_obs), int(adata.n_vars)],
        "original_var_name_examples": original_var_names[:5],
        "output_var_name_examples": adata.var_names.astype(str).tolist()[:5],
    }
    summary_path = Path(args.summary) if args.summary else out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote UCE-ready H5AD {adata.shape} to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
