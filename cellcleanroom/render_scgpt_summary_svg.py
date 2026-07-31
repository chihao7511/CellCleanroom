"""Render a compact SVG for scGPT 5k split deltas."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default="outputs/scgpt_embedding_pilot/scgpt_5000_summary.csv")
    parser.add_argument("--output-svg", default="outputs/scgpt_embedding_pilot/scgpt_5000_tissue_delta.svg")
    args = parser.parse_args(argv)

    rows = []
    with Path(args.input_csv).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["probe"] == "linear_probe":
                rows.append(row)
    rows.sort(key=lambda row: (row["compartment"], row["label_field"]))

    width = 920
    row_h = 44
    margin_l = 245
    margin_t = 55
    plot_w = 560
    height = margin_t + row_h * len(rows) + 70
    min_x, max_x = -0.02, 0.07

    def x(value: float) -> float:
        return margin_l + (value - min_x) / (max_x - min_x) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="Arial" font-size="20" font-weight="700" fill="#222">scGPT linear-probe split sensitivity on exact-overlap CELLxGENE subsets</text>',
        '<text x="24" y="50" font-family="Arial" font-size="12" fill="#555">Bars show random-cell accuracy minus tissue-heldout accuracy; positive values indicate optimistic random-cell evaluation.</text>',
    ]
    axis_y = margin_t + row_h * len(rows) + 18
    parts.append(f'<line x1="{x(0):.1f}" y1="{margin_t-12}" x2="{x(0):.1f}" y2="{axis_y}" stroke="#333" stroke-width="1"/>')
    for tick in [-0.02, 0, 0.02, 0.04, 0.06]:
        tx = x(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{axis_y}" x2="{tx:.1f}" y2="{axis_y+6}" stroke="#555"/>')
        parts.append(f'<text x="{tx:.1f}" y="{axis_y+22}" text-anchor="middle" font-family="Arial" font-size="11" fill="#555">{tick:+.2f}</text>')

    colors = {"b_cell": "#2f7f8f", "myeloid": "#b85c38", "t_innate": "#5d6fb3"}
    for i, row in enumerate(rows):
        y = margin_t + i * row_h
        label = f'{row["compartment"]} / {row["label_field"]}'
        delta = float(row["random_minus_tissue_accuracy"])
        rx0 = x(0)
        rx1 = x(delta)
        bar_x = min(rx0, rx1)
        bar_w = abs(rx1 - rx0)
        parts.append(f'<text x="24" y="{y+21}" font-family="Arial" font-size="13" fill="#222">{label}</text>')
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{y+6}" width="{bar_w:.1f}" height="20" rx="2" fill="{colors.get(row["compartment"], "#777")}"/>'
        )
        parts.append(f'<text x="{x(max_x)+14:.1f}" y="{y+21}" font-family="Arial" font-size="12" fill="#222">{delta:+.4f}</text>')

    parts.append("</svg>")
    output = Path(args.output_svg)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
