"""Text-level checks for a rendered biomedical manuscript PDF."""

from __future__ import annotations

import re
from typing import Any


def citation_wrap_fragments(page_texts: list[str]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    incomplete_end = re.compile(r"\[[0-9,\s]*(?:-|,)\s*$")
    orphan_start = re.compile(r"^(?:-|,)?\s*\d+(?:\s*[-,]\s*\d+)*\]\.?\s")
    for page_number, text in enumerate(page_texts, start=1):
        lines = [line.strip() for line in text.splitlines()]
        for line_number, line in enumerate(lines, start=1):
            if incomplete_end.search(line) or orphan_start.search(line):
                findings.append(
                    {
                        "page": page_number,
                        "line": line_number,
                        "text": line,
                    }
                )
    return findings


def audit_page_texts(page_texts: list[str]) -> dict[str, Any]:
    joined = "\n".join(page_texts)
    figure_labels = sorted(
        {int(value) for value in re.findall(r"(?m)^Figure\s+(\d+)\s*$", joined)}
    )
    required = [
        "Structured Abstract",
        "Background",
        "Methods",
        "Results",
        "Discussion",
        "Conclusions",
        "Data and Code Availability",
        "References",
        "Tables",
        "Figure Legends",
        "Figures",
    ]
    empty_or_near_empty_pages = []
    for index, text in enumerate(page_texts):
        is_numbered_figure_page = bool(
            re.search(r"(?m)^Figure\s+\d+\s*$", text)
        )
        if len(text.strip()) < 50 and not is_numbered_figure_page:
            empty_or_near_empty_pages.append(index + 1)

    return {
        "page_count": len(page_texts),
        "empty_or_near_empty_pages": empty_or_near_empty_pages,
        "citation_wrap_fragments": citation_wrap_fragments(page_texts),
        "missing_headings": [heading for heading in required if heading not in joined],
        "figure_labels": figure_labels,
        "figure_sequence_ok": figure_labels == list(range(1, 14)),
        "placeholder_hits": sorted(
            set(re.findall(r"\b(?:TBD|TODO|PLACEHOLDER|FINAL_[A-Z_]+)\b", joined, re.I))
        ),
    }
