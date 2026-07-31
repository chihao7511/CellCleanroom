"""Export per-cell split manifests for CellCleanroom benchmark tasks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import h5py

from .h5ad_sparse_pilot import read_obs_field


DEFAULT_SPLIT_FIELDS = [
    "cell_id",
    "label",
    "donor_id",
    "tissue",
    "donor_heldout_group",
    "tissue_heldout_group",
]


def random_assignment(index: int, repeat: int) -> str:
    digest = sha256(f"random-{repeat}:{index}".encode()).hexdigest()
    return "test" if int(digest[:8], 16) / 0xFFFFFFFF < 0.2 else "train"


def read_obs_index(handle: h5py.File, n_cells: int) -> list[str]:
    obs = handle["obs"]
    if "_index" in obs:
        return read_obs_field(handle, "_index")
    return [f"cell_{index}" for index in range(n_cells)]


def valid_label(label: str) -> bool:
    return label not in {"", "unknown", "nan"}


def export_task_manifest(task: dict[str, Any], out_dir: Path, random_repeats: int) -> dict[str, Any]:
    task_id = task["task_id"]
    label_field = task["label_field"]
    h5ad_path = Path(task["h5ad"])
    task_dir = out_dir / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = task_dir / "cell_split_manifest.csv"
    summary_path = task_dir / "split_manifest_summary.json"

    with h5py.File(h5ad_path, "r") as handle:
        labels = read_obs_field(handle, label_field)
        donors = read_obs_field(handle, "donor_id")
        tissues = read_obs_field(handle, "tissue")
        cell_ids = read_obs_index(handle, len(labels))

    random_fields = [f"random_{repeat}" for repeat in range(random_repeats)]
    included = 0
    label_counts: Counter[str] = Counter()
    donor_counts: Counter[str] = Counter()
    tissue_counts: Counter[str] = Counter()
    random_test_counts: Counter[str] = Counter()

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DEFAULT_SPLIT_FIELDS + random_fields)
        writer.writeheader()
        for index, (cell_id, label, donor, tissue) in enumerate(zip(cell_ids, labels, donors, tissues)):
            if not valid_label(label):
                continue
            row = {
                "cell_id": cell_id,
                "label": label,
                "donor_id": donor,
                "tissue": tissue,
                "donor_heldout_group": donor,
                "tissue_heldout_group": tissue,
            }
            for repeat in range(random_repeats):
                assignment = random_assignment(index, repeat)
                key = f"random_{repeat}"
                row[key] = assignment
                if assignment == "test":
                    random_test_counts[key] += 1
            writer.writerow(row)
            included += 1
            label_counts[label] += 1
            donor_counts[donor] += 1
            tissue_counts[tissue] += 1

    summary = {
        "task_id": task_id,
        "h5ad": str(h5ad_path),
        "label_field": label_field,
        "n_cells_in_manifest": included,
        "random_repeats": random_repeats,
        "manifest_csv": str(manifest_path),
        "label_counts": dict(label_counts.most_common()),
        "donor_counts": dict(donor_counts.most_common()),
        "tissue_counts": dict(tissue_counts.most_common()),
        "random_test_counts": dict(random_test_counts),
        "split_design": {
            "random_cell": "deterministic 80/20 cell-level splits by row index and repeat seed",
            "donor_heldout": "each donor_id value defines one heldout test group",
            "tissue_heldout": "each tissue value defines one heldout test group",
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def write_index(summaries: list[dict[str, Any]], output_json: Path, output_csv: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rows = [
        {
            "task_id": summary["task_id"],
            "h5ad": summary["h5ad"],
            "label_field": summary["label_field"],
            "n_cells_in_manifest": summary["n_cells_in_manifest"],
            "random_repeats": summary["random_repeats"],
            "manifest_csv": summary["manifest_csv"],
        }
        for summary in summaries
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-json", default="outputs/cellcleanroom_benchmark_tasks.json")
    parser.add_argument("--out-dir", default="outputs/cellcleanroom_task_splits")
    parser.add_argument("--output-json", default="outputs/cellcleanroom_task_split_manifest_index.json")
    parser.add_argument("--output-csv", default="outputs/cellcleanroom_task_split_manifest_index.csv")
    parser.add_argument("--random-repeats", type=int, default=10)
    args = parser.parse_args(argv)

    tasks = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    summaries = [export_task_manifest(task, out_dir, args.random_repeats) for task in tasks]
    write_index(summaries, Path(args.output_json), Path(args.output_csv))
    print(f"Wrote split manifests for {len(summaries)} tasks to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
