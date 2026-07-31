"""Create reproducible stratified H5AD subsets for model pilots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stratify", nargs="+", default=["donor_id", "cell_type"])
    parser.add_argument("--exclude-label-field", default="cell_type")
    parser.add_argument("--exclude-labels", nargs="*", default=["", "unknown", "nan"])
    parser.add_argument("--per-stratum", type=int, default=80)
    parser.add_argument("--max-cells", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary", default=None)
    args = parser.parse_args(argv)

    import numpy as np
    import scanpy as sc

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(args.h5ad)
    obs = adata.obs.reset_index(drop=False)

    if args.exclude_label_field in obs:
        obs = obs[~obs[args.exclude_label_field].astype(str).isin(set(args.exclude_labels))]

    keep = []
    for _, sub in obs.groupby(args.stratify, observed=True):
        n = min(args.per_stratum, len(sub))
        keep.extend(sub.sample(n=n, random_state=args.seed).index.tolist())

    rng = np.random.default_rng(args.seed)
    keep = np.array(keep, dtype=int)
    rng.shuffle(keep)
    keep = keep[: args.max_cells]
    subset = adata[keep].copy()
    subset.write_h5ad(out, compression="gzip")

    summary = {
        "source_h5ad": args.h5ad,
        "output_h5ad": str(out),
        "stratify": args.stratify,
        "exclude_label_field": args.exclude_label_field,
        "exclude_labels": args.exclude_labels,
        "per_stratum": args.per_stratum,
        "max_cells": args.max_cells,
        "seed": args.seed,
        "shape": [int(subset.n_obs), int(subset.n_vars)],
        "obs_nunique": {
            field: int(subset.obs[field].nunique())
            for field in args.stratify + [args.exclude_label_field]
            if field in subset.obs
        },
        "label_counts": subset.obs[args.exclude_label_field].astype(str).value_counts().to_dict()
        if args.exclude_label_field in subset.obs
        else {},
    }
    summary_path = Path(args.summary) if args.summary else out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {subset.shape} to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
