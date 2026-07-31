"""Render bootstrap confidence intervals for split-delta probe summaries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def group_order(group: str) -> int:
    order = {
        "b_cell": 0,
        "myeloid": 1,
        "t_innate": 2,
        "tabula_sapiens_skin": 3,
        "skin_epithelial_control": 4,
    }
    return order.get(group, 99)


def layer_order(layer: str) -> int:
    order = {
        "hvg1000_expression": 0,
        "scgpt_cp_embedding": 1,
        "geneformer_v1_embedding": 2,
        "uce_4l_embedding": 3,
        "uce_33l_embedding": 4,
    }
    return order.get(layer, 99)


def layer_label(layer: str) -> str:
    labels = {
        "hvg1000_expression": "HVG1000 expression",
        "scgpt_cp_embedding": "scGPT-CP embedding",
        "geneformer_v1_embedding": "Geneformer V1 embedding",
        "uce_4l_embedding": "UCE 4-layer embedding",
        "uce_33l_embedding": "UCE 33-layer embedding",
    }
    return labels.get(layer, layer)


def group_label(group: str) -> str:
    labels = {
        "b_cell": "Exact overlap: B cell",
        "myeloid": "Exact overlap: myeloid",
        "t_innate": "Exact overlap: T/innate",
        "tabula_sapiens_skin": "Exact overlap: Tabula Sapiens skin",
        "skin_epithelial_control": "Low-risk control: skin epithelial",
    }
    return labels.get(group, group)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default="outputs/final_integrated_probe_uncertainty.csv")
    parser.add_argument("--output-svg", default="outputs/final_integrated_probe_uncertainty_forest.svg")
    parser.add_argument("--metric", choices=["tissue", "donor"], default="tissue")
    args = parser.parse_args(argv)

    rows = []
    with Path(args.input_csv).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["feature_layer"] == "label_prior":
                continue
            rows.append(row)
    rows.sort(key=lambda row: (group_order(row["compartment"]), layer_order(row["feature_layer"])))

    metric = args.metric
    delta_key = f"{metric}_delta_accuracy"
    low_key = f"{metric}_delta_accuracy_ci_low"
    high_key = f"{metric}_delta_accuracy_ci_high"
    p_key = f"{metric}_delta_accuracy_p_gt_0"

    values = [float(row[low_key]) for row in rows] + [float(row[high_key]) for row in rows]
    min_x = min(-0.08, min(values) - 0.015)
    max_x = max(0.14, max(values) + 0.015)

    width = 1160
    row_h = 42
    margin_l = 360
    margin_t = 80
    plot_w = 620
    height = margin_t + row_h * len(rows) + 72

    def x(value: float) -> float:
        return margin_l + (value - min_x) / (max_x - min_x) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="Arial" font-size="20" font-weight="700" fill="#202124">Bootstrap uncertainty for clean-room split sensitivity</text>',
        '<text x="24" y="52" font-family="Arial" font-size="12" fill="#5f6368">Accuracy delta = random-cell split minus tissue-heldout split. Whiskers show 95% bootstrap intervals.</text>',
    ]
    axis_top = margin_t - 22
    axis_bottom = margin_t + row_h * len(rows) + 8
    parts.append(f'<line x1="{x(0):.1f}" y1="{axis_top}" x2="{x(0):.1f}" y2="{axis_bottom}" stroke="#202124" stroke-width="1"/>')
    tick = -0.08
    while tick <= max_x + 0.001:
        tx = x(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{axis_bottom}" x2="{tx:.1f}" y2="{axis_bottom+6}" stroke="#80868b"/>')
        parts.append(f'<text x="{tx:.1f}" y="{axis_bottom+23}" text-anchor="middle" font-family="Arial" font-size="11" fill="#5f6368">{tick:+.2f}</text>')
        tick = round(tick + 0.04, 4)

    colors = {
        "hvg1000_expression": "#2f7f8f",
        "scgpt_cp_embedding": "#b85c38",
        "geneformer_v1_embedding": "#18805f",
        "uce_4l_embedding": "#8a7ccf",
        "uce_33l_embedding": "#4d3d9b",
    }
    previous_group = None
    for index, row in enumerate(rows):
        y = margin_t + index * row_h
        group = row["compartment"]
        if group != previous_group:
            parts.append(f'<text x="24" y="{y-8}" font-family="Arial" font-size="12" font-weight="700" fill="#202124">{group_label(group)}</text>')
            previous_group = group

        layer = row["feature_layer"]
        delta = float(row[delta_key])
        low = float(row[low_key])
        high = float(row[high_key])
        p_gt_0 = float(row[p_key])
        color = colors.get(layer, "#777777")
        cy = y + 17
        parts.append(f'<text x="48" y="{cy+4}" font-family="Arial" font-size="12" fill="#202124">{layer_label(layer)}</text>')
        parts.append(f'<line x1="{x(low):.1f}" y1="{cy}" x2="{x(high):.1f}" y2="{cy}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>')
        parts.append(f'<line x1="{x(low):.1f}" y1="{cy-6}" x2="{x(low):.1f}" y2="{cy+6}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<line x1="{x(high):.1f}" y1="{cy-6}" x2="{x(high):.1f}" y2="{cy+6}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x(delta):.1f}" cy="{cy}" r="5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'<text x="{x(max_x)+18:.1f}" y="{cy+4}" font-family="Arial" font-size="12" fill="#202124">{delta:+.4f} [{low:+.4f}, {high:+.4f}]</text>')
        parts.append(f'<text x="{width-82}" y="{cy+4}" font-family="Arial" font-size="11" fill="#5f6368">p&gt;0 {p_gt_0:.4f}</text>')

    parts.append("</svg>")
    out = Path(args.output_svg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
