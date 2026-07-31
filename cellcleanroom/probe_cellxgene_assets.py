"""Probe CELLxGENE Discover dataset assets for target benchmark records."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

from .io import load_records


COLLECTION_DETAIL = "https://api.cellxgene.cziscience.com/curation/v1/collections/{collection_id}"


def probe_assets(target_records_csv: str | Path) -> list[dict[str, object]]:
    records = load_records(target_records_csv)
    collection_ids = sorted({record.extra.get("collection_id", "") for record in records if record.extra.get("collection_id")})
    target_ids = {record.cellxgene_dataset_id for record in records if record.cellxgene_dataset_id}
    target_by_id = {record.cellxgene_dataset_id: record for record in records if record.cellxgene_dataset_id}
    target_by_title = {
        _norm_title(record.title or record.dataset_name): record
        for record in records
        if record.title or record.dataset_name
    }

    rows = []
    for collection_id in collection_ids:
        payload = _fetch_collection(collection_id)
        for dataset in payload.get("datasets", []):
            dataset_id = dataset.get("dataset_id", "")
            record = target_by_id.get(dataset_id)
            if record is None:
                record = target_by_title.get(_norm_title(dataset.get("title", "")))
            if record is None:
                continue
            h5ad_assets = [asset for asset in dataset.get("assets", []) if asset.get("filetype") == "H5AD"]
            if not h5ad_assets:
                rows.append(_asset_row(collection_id, record, dataset, {}))
                continue
            for asset in h5ad_assets:
                rows.append(_asset_row(collection_id, record, dataset, asset))
    return sorted(rows, key=lambda row: (str(row["study_title"]), int(row["asset_filesize"] or 0)))


def _norm_title(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-records", default="outputs/final_lightweight_run/target_benchmarks.csv")
    parser.add_argument("--out-dir", default="outputs/cellxgene_asset_probe")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = probe_assets(args.target_records)
    csv_path = out_dir / "cellxgene_assets.csv"
    _write_rows(rows, csv_path)
    summary = _summarize(rows)
    (out_dir / "cellxgene_asset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} CELLxGENE asset rows to {csv_path}")
    return 0


def _fetch_collection(collection_id: str) -> dict[str, Any]:
    response = requests.get(COLLECTION_DETAIL.format(collection_id=collection_id), timeout=60)
    response.raise_for_status()
    return response.json()


def _asset_row(collection_id: str, record, dataset: dict[str, Any], asset: dict[str, Any]) -> dict[str, object]:
    donors = dataset.get("donor_id") or []
    cell_types = dataset.get("cell_type") or []
    tissues = dataset.get("tissue") or []
    assays = dataset.get("assay") or []
    return {
        "study_title": record.title,
        "doi": record.doi,
        "collection_id": collection_id,
        "dataset_id": dataset.get("dataset_id", record.cellxgene_dataset_id),
        "dataset_version_id": dataset.get("dataset_version_id", ""),
        "dataset_title": dataset.get("title", record.dataset_name),
        "asset_filetype": asset.get("filetype", ""),
        "asset_filesize": asset.get("filesize", ""),
        "asset_filesize_mb": round(int(asset.get("filesize", 0) or 0) / 1_000_000, 2),
        "asset_url": asset.get("url", ""),
        "cell_count": dataset.get("cell_count", ""),
        "primary_cell_count": dataset.get("primary_cell_count", ""),
        "feature_count": dataset.get("feature_count", ""),
        "mean_genes_per_cell": round(float(dataset.get("mean_genes_per_cell", 0.0) or 0.0), 2),
        "n_donors": len(donors),
        "donors": "; ".join(str(item) for item in donors[:20]),
        "n_cell_types": len(cell_types),
        "cell_types": "; ".join(_labels(cell_types[:25])),
        "n_tissues": len(tissues),
        "tissues": "; ".join(_labels(tissues[:25])),
        "assays": "; ".join(_labels(assays)),
        "is_primary_data": "; ".join(str(item) for item in dataset.get("is_primary_data", [])),
        "raw_data_location": dataset.get("raw_data_location", ""),
        "schema_version": dataset.get("schema_version", ""),
        "explorer_url": dataset.get("explorer_url", ""),
    }


def _labels(items: list[Any]) -> list[str]:
    labels = []
    for item in items:
        if isinstance(item, dict):
            labels.append(str(item.get("label", "")))
        elif item:
            labels.append(str(item))
    return [label for label in labels if label]


def _write_rows(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "study_title",
        "doi",
        "collection_id",
        "dataset_id",
        "dataset_version_id",
        "dataset_title",
        "asset_filetype",
        "asset_filesize",
        "asset_filesize_mb",
        "asset_url",
        "cell_count",
        "primary_cell_count",
        "feature_count",
        "mean_genes_per_cell",
        "n_donors",
        "donors",
        "n_cell_types",
        "cell_types",
        "n_tissues",
        "tissues",
        "assays",
        "is_primary_data",
        "raw_data_location",
        "schema_version",
        "explorer_url",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    by_study: dict[str, dict[str, object]] = defaultdict(lambda: {
        "datasets": 0,
        "total_cells": 0,
        "total_asset_mb": 0.0,
        "min_asset_mb": None,
        "max_asset_mb": 0.0,
    })
    candidates = []
    for row in rows:
        study = str(row["study_title"])
        asset_mb = float(row.get("asset_filesize_mb") or 0.0)
        cell_count = int(row.get("cell_count") or 0)
        item = by_study[study]
        item["datasets"] = int(item["datasets"]) + 1
        item["total_cells"] = int(item["total_cells"]) + cell_count
        item["total_asset_mb"] = round(float(item["total_asset_mb"]) + asset_mb, 2)
        if item["min_asset_mb"] is None or asset_mb < float(item["min_asset_mb"]):
            item["min_asset_mb"] = asset_mb
        item["max_asset_mb"] = max(float(item["max_asset_mb"]), asset_mb)
        if 10_000 <= cell_count <= 150_000 and asset_mb <= 1_500 and int(row.get("n_donors") or 0) >= 4:
            candidates.append(row)
    return {
        "records": len(rows),
        "by_study": dict(sorted(by_study.items())),
        "recommended_medium_candidates": sorted(
            candidates,
            key=lambda row: (-int(row.get("n_donors") or 0), float(row.get("asset_filesize_mb") or 0.0)),
        )[:20],
    }


if __name__ == "__main__":
    raise SystemExit(main())
