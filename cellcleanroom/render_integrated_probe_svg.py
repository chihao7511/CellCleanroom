"""Render integrated exact-overlap versus control probe deltas."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default="outputs/final_integrated_probe_summary.csv")
    parser.add_argument("--output-svg", default="outputs/final_integrated_probe_summary.svg")
    args = parser.parse_args(argv)

    rows = []
    with Path(args.input_csv).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    rows.sort(key=lambda row: (group_order(row["compartment"]), layer_order(row["feature_layer"])))

    width = 1060
    row_h = 34
    margin_l = 300
    margin_t = 68
    plot_w = 600
    min_x, max_x = -0.09, 0.09
    height = margin_t + row_h * len(rows) + 70

    def x(value: float) -> float:
        return margin_l + (value - min_x) / (max_x - min_x) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="Arial" font-size="20" font-weight="700" fill="#222">Clean-room split sensitivity across feature layers</text>',
        '<text x="24" y="50" font-family="Arial" font-size="12" fill="#555">Random-cell accuracy minus tissue-heldout accuracy. Positive values indicate optimistic random-cell evaluation.</text>',
    ]
    axis_y = margin_t + row_h * len(rows) + 18
    parts.append(f'<line x1="{x(0):.1f}" y1="{margin_t-16}" x2="{x(0):.1f}" y2="{axis_y}" stroke="#333" stroke-width="1"/>')
    for tick in [-0.08, -0.04, 0, 0.04, 0.08]:
        tx = x(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{axis_y}" x2="{tx:.1f}" y2="{axis_y+6}" stroke="#777"/>')
        parts.append(f'<text x="{tx:.1f}" y="{axis_y+22}" text-anchor="middle" font-family="Arial" font-size="11" fill="#555">{tick:+.2f}</text>')

    colors = {
        "label_prior": "#8f8f8f",
        "hvg1000_expression": "#2f7f8f",
        "scgpt_cp_embedding": "#b85c38",
        "geneformer_v1_embedding": "#18805f",
        "uce_4l_embedding": "#8a7ccf",
        "uce_33l_embedding": "#4d3d9b",
    }
    previous_group = None
    for i, row in enumerate(rows):
        y = margin_t + i * row_h
        if row["compartment"] != previous_group:
            parts.append(f'<text x="24" y="{y-6}" font-family="Arial" font-size="12" font-weight="700" fill="#222">{row["compartment"]}</text>')
            previous_group = row["compartment"]
        label = f'{row["feature_layer"]}'
        delta = float(row["random_minus_tissue_accuracy"])
        rx0 = x(0)
        rx1 = x(delta)
        bar_x = min(rx0, rx1)
        bar_w = max(abs(rx1 - rx0), 1.5)
        parts.append(f'<text x="46" y="{y+18}" font-family="Arial" font-size="12" fill="#222">{label}</text>')
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{y+5}" width="{bar_w:.1f}" height="18" rx="2" fill="{colors.get(row["feature_layer"], "#777")}"/>'
        )
        parts.append(f'<text x="{x(max_x)+14:.1f}" y="{y+18}" font-family="Arial" font-size="12" fill="#222">{delta:+.4f}</text>')

    parts.append("</svg>")
    out = Path(args.output_svg)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def group_order(group: str) -> int:
    order = {
        "b_cell": 0,
        "myeloid": 1,
        "t_innate": 2,
        "tabula_sapiens_skin": 3,
        "tabula_sapiens_endothelium_warning": 4,
        "gse84133_pancreas_donor_buffer": 5,
        "skin_epithelial_control": 6,
        "plasma_b_gi_secondary_control": 7,
    }
    return order.get(group, 99)


def layer_order(layer: str) -> int:
    order = {
        "label_prior": 0,
        "hvg1000_expression": 1,
        "scgpt_cp_embedding": 2,
        "geneformer_v1_embedding": 3,
        "uce_4l_embedding": 4,
        "uce_33l_embedding": 5,
    }
    return order.get(layer, 99)


if __name__ == "__main__":
    raise SystemExit(main())
