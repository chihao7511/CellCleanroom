"""Render a simple SVG bar chart from pilot summary CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def render_svg(input_csv: str | Path, output_svg: str | Path) -> None:
    rows = list(csv.DictReader(Path(input_csv).open(encoding="utf-8")))
    width = 1100
    height = 520
    margin_left = 230
    margin_top = 50
    chart_width = 800
    bar_height = 26
    row_gap = 24
    max_value = 0.22
    colors = {
        "random_minus_donor_accuracy": "#2f6f6d",
        "random_minus_tissue_accuracy": "#b75d46",
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="40" y="30" font-family="Arial, sans-serif" font-size="20" font-weight="700">Random-cell optimism across exact-overlap cross-tissue immune pilots</text>',
        '<text x="40" y="54" font-family="Arial, sans-serif" font-size="13" fill="#555">Nearest-centroid baseline; bars show random split accuracy minus clean split accuracy</text>',
    ]

    for tick in [0.0, 0.05, 0.10, 0.15, 0.20]:
        x = margin_left + tick / max_value * chart_width
        lines.append(f'<line x1="{x:.1f}" y1="{margin_top + 10}" x2="{x:.1f}" y2="{height - 70}" stroke="#e5e5e5" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{height - 45}" font-family="Arial, sans-serif" font-size="12" fill="#555" text-anchor="middle">{tick:.2f}</text>')

    for idx, row in enumerate(rows):
        y = margin_top + 35 + idx * (bar_height * 2 + row_gap)
        label = _label(row["pilot"], row["label_field"])
        lines.append(f'<text x="{margin_left - 12}" y="{y + 18}" font-family="Arial, sans-serif" font-size="12" fill="#333" text-anchor="end">{_escape(label)}</text>')
        donor_value = float(row["random_minus_donor_accuracy"])
        tissue_value = float(row["random_minus_tissue_accuracy"])
        for offset, metric, value in [
            (0, "random_minus_donor_accuracy", donor_value),
            (bar_height + 4, "random_minus_tissue_accuracy", tissue_value),
        ]:
            bar_width = max(1.0, value / max_value * chart_width)
            lines.append(
                f'<rect x="{margin_left}" y="{y + offset}" width="{bar_width:.1f}" height="{bar_height}" fill="{colors[metric]}" rx="2"/>'
            )
            lines.append(
                f'<text x="{margin_left + bar_width + 6:.1f}" y="{y + offset + 18}" font-family="Arial, sans-serif" font-size="12" fill="#333">{value:.3f}</text>'
            )

    legend_y = height - 22
    lines.extend([
        f'<rect x="{margin_left}" y="{legend_y - 12}" width="14" height="14" fill="{colors["random_minus_donor_accuracy"]}"/>',
        f'<text x="{margin_left + 20}" y="{legend_y}" font-family="Arial, sans-serif" font-size="12" fill="#333">Random minus donor-heldout</text>',
        f'<rect x="{margin_left + 230}" y="{legend_y - 12}" width="14" height="14" fill="{colors["random_minus_tissue_accuracy"]}"/>',
        f'<text x="{margin_left + 250}" y="{legend_y}" font-family="Arial, sans-serif" font-size="12" fill="#333">Random minus tissue-heldout</text>',
        '</svg>',
    ])
    Path(output_svg).parent.mkdir(parents=True, exist_ok=True)
    Path(output_svg).write_text("\n".join(lines), encoding="utf-8")


def _label(pilot: str, label_field: str) -> str:
    compartment = pilot.replace("_celltype_pilot", "").replace("_manual_subtype_pilot", "")
    label = "coarse" if label_field == "cell_type" else "manual"
    return f"{compartment.replace('_', ' ')} ({label})"


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default="outputs/cellxgene_medium_pilot/pilot_summary.csv")
    parser.add_argument("--output-svg", default="outputs/cellxgene_medium_pilot/pilot_split_gap.svg")
    args = parser.parse_args(argv)
    render_svg(args.input_csv, args.output_svg)
    print(f"Wrote {args.output_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
