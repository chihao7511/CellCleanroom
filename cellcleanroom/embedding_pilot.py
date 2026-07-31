"""Evaluate precomputed cell embeddings with CellCleanroom splits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .h5ad_sparse_pilot import (
    evaluate_group_heldout,
    evaluate_random_splits,
    interpret_result,
    mean_metrics,
    read_obs_field,
    summarize_split_results,
    write_group_label_counts,
    write_performance,
    write_repeated_performance,
)


def run_embedding_pilot(
    embeddings_path: str | Path,
    metadata_h5ad: str | Path,
    out_dir: str | Path,
    label_field: str,
    random_repeats: int = 10,
    min_test: int = 250,
    normalize: bool = False,
) -> dict[str, Any]:
    """Run random/donor/tissue split evaluation on precomputed embeddings."""

    embeddings_path = Path(embeddings_path)
    metadata_h5ad = Path(metadata_h5ad)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    features = np.load(embeddings_path).astype(np.float32)
    if normalize:
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-8)
    with h5py.File(metadata_h5ad, "r") as handle:
        labels = np.array(read_obs_field(handle, label_field), dtype=object)
        donors = np.array(read_obs_field(handle, "donor_id"), dtype=object)
        tissues = np.array(read_obs_field(handle, "tissue"), dtype=object)

    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Embedding rows ({features.shape[0]}) do not match metadata cells ({labels.shape[0]})."
        )

    valid = np.array([label not in {"", "unknown", "nan"} for label in labels], dtype=bool)
    features = features[valid]
    labels = labels[valid]
    donors = donors[valid]
    tissues = tissues[valid]

    random_results = evaluate_random_splits(features, labels, repeats=random_repeats)
    random_result = summarize_split_results(random_results, split_name="random_cell")
    donor_results = evaluate_group_heldout(features, labels, donors, "donor_heldout", min_test=min_test)
    tissue_results = evaluate_group_heldout(features, labels, tissues, "tissue_heldout", min_test=min_test)

    result = {
        "embeddings_path": str(embeddings_path),
        "metadata_h5ad": str(metadata_h5ad),
        "label_field": label_field,
        "random_repeats": random_repeats,
        "min_test": min_test,
        "n_cells_used": int(features.shape[0]),
        "embedding_dim": int(features.shape[1]),
        "normalize": normalize,
        "label_counts": dict(Counter(labels).most_common()),
        "donor_counts": dict(Counter(donors).most_common()),
        "tissue_counts": dict(Counter(tissues).most_common()),
        "random_split": random_result,
        "random_splits": random_results,
        "donor_heldout_mean": mean_metrics(donor_results),
        "tissue_heldout_mean": mean_metrics(tissue_results),
        "donor_heldout": donor_results,
        "tissue_heldout": tissue_results,
    }
    result["interpretation"] = interpret_result(result)

    (out_dir / "embedding_pilot_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_performance(out_dir / "split_performance.csv", random_result, donor_results, tissue_results)
    write_repeated_performance(out_dir / "random_split_repeats.csv", random_results)
    write_group_label_counts(out_dir / "group_label_counts.csv", labels, donors, tissues)
    print(f"Wrote embedding pilot outputs to {out_dir}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--metadata-h5ad", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label-field", default="cell_type")
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--min-test", type=int, default=250)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args(argv)

    run_embedding_pilot(
        args.embeddings,
        args.metadata_h5ad,
        args.out_dir,
        args.label_field,
        random_repeats=args.random_repeats,
        min_test=args.min_test,
        normalize=args.normalize,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
