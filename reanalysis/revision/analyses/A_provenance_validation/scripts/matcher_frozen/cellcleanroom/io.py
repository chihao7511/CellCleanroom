"""CSV loading helpers for CellCleanroom."""

from __future__ import annotations

import csv
from pathlib import Path

from .records import DatasetRecord


def load_records(path: str | Path) -> list[DatasetRecord]:
    """Load dataset records from a CSV file."""

    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        records = []
        field_names = set(DatasetRecord.__dataclass_fields__)
        for index, row in enumerate(reader, start=1):
            known = {key: value for key, value in row.items() if key in field_names}
            extra = {key: value for key, value in row.items() if key not in field_names}
            if not known.get("record_id"):
                known["record_id"] = f"{Path(path).stem}:{index}"
            if not known.get("source"):
                known["source"] = Path(path).stem
            if not known.get("dataset_name"):
                known["dataset_name"] = known["record_id"]
            known["extra"] = extra
            records.append(DatasetRecord(**known))
    return records

