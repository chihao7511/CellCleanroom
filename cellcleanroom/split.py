"""Clean split generation utilities."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256

from .records import DatasetRecord


ISOLATION_FIELDS = {
    "cell": "record_id",
    "donor": "n_donors",
    "sample": "n_samples",
    "dataset": "record_id",
    "study": "doi",
    "publication": "doi",
    "bioproject": "bioproject",
    "corpus": "corpus_name",
}


def assign_clean_split(
    records: list[DatasetRecord],
    isolation_level: str = "study",
    test_fraction: float = 0.2,
    seed: str = "cellcleanroom",
    balanced: bool = True,
) -> dict[str, str]:
    """Assign records to train/test while isolating a selected metadata level."""

    if isolation_level not in ISOLATION_FIELDS:
        valid = ", ".join(sorted(ISOLATION_FIELDS))
        raise ValueError(f"Unknown isolation level {isolation_level!r}; valid: {valid}")

    field_name = ISOLATION_FIELDS[isolation_level]
    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        group = getattr(record, field_name, "") or record.record_id
        groups[str(group)].append(record.record_id)

    assignments = {}
    if balanced:
        group_names = sorted(groups)
        ranked = sorted(
            group_names,
            key=lambda group: sha256(f"{seed}:{isolation_level}:{group}".encode()).hexdigest(),
        )
        target_test = round(len(ranked) * test_fraction)
        if test_fraction > 0 and len(ranked) > 1:
            target_test = max(1, target_test)
        if test_fraction < 1 and len(ranked) > 1:
            target_test = min(target_test, len(ranked) - 1)
        test_groups = set(ranked[:target_test])
        for group, record_ids in groups.items():
            split = "test" if group in test_groups else "train"
            for record_id in record_ids:
                assignments[record_id] = split
        return assignments

    for group, record_ids in groups.items():
        digest = sha256(f"{seed}:{isolation_level}:{group}".encode()).hexdigest()
        value = int(digest[:8], 16) / 0xFFFFFFFF
        split = "test" if value < test_fraction else "train"
        for record_id in record_ids:
            assignments[record_id] = split
    return assignments


def split_summary(records: list[DatasetRecord], assignments: dict[str, str], isolation_level: str) -> dict[str, object]:
    field_name = ISOLATION_FIELDS[isolation_level]
    split_counts: dict[str, int] = defaultdict(int)
    group_by_split: dict[str, set[str]] = defaultdict(set)
    for record in records:
        split = assignments[record.record_id]
        group = getattr(record, field_name, "") or record.record_id
        split_counts[split] += 1
        group_by_split[split].add(str(group))
    return {
        "isolation_level": isolation_level,
        "record_counts": dict(split_counts),
        "group_counts": {split: len(groups) for split, groups in group_by_split.items()},
    }
