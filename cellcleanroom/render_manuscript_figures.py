"""Render manuscript-oriented SVG figure drafts for CellCleanroom."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any


GROUP_LABELS = {
    "b_cell": "B cell",
    "myeloid": "Myeloid",
    "t_innate": "T / innate",
    "tabula_sapiens_skin": "Tabula skin",
    "tabula_sapiens_endothelium_warning": "Tabula endothelium",
    "gse84133_pancreas_donor_buffer": "GSE84133 pancreas",
    "skin_epithelial_control": "Low-risk skin",
    "plasma_b_gi_secondary_control": "Plasma/B GI",
}

LAYER_LABELS = {
    "label_prior": "Label prior",
    "hvg1000_expression": "HVG1000",
    "scgpt_cp_embedding": "scGPT",
    "geneformer_v1_embedding": "Geneformer",
    "uce_4l_embedding": "UCE 4L",
    "uce_33l_embedding": "UCE 33L",
}

LAYER_COLORS = {
    "label_prior": "#6f7378",
    "hvg1000_expression": "#2b7f8f",
    "scgpt_cp_embedding": "#b75c38",
    "geneformer_v1_embedding": "#18805f",
    "uce_4l_embedding": "#8a7ccf",
    "uce_33l_embedding": "#4d3d9b",
}

RISK_COLORS = {
    "exact_overlap": "#b75c38",
    "screened_low_risk": "#18805f",
    "warning": "#8a7ccf",
}

INK = "#1f2328"
MUTED = "#5f6770"
SUBTLE = "#7a838c"
GRID = "#e7eaee"
LINE = "#cfd6dd"
CANVAS = "#fbfcfd"
PANEL = "#ffffff"
PANEL_SOFT = "#f5f8fa"
BLUE = "#1f4e79"
TEAL = "#0b6b63"
RUST = "#b75c38"
GREEN = "#18805f"
VIOLET = "#4d3d9b"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/manuscript_figures")
    parser.add_argument("--summary-csv", default="outputs/final_integrated_probe_summary.csv")
    parser.add_argument("--uncertainty-csv", default="outputs/final_integrated_probe_uncertainty.csv")
    parser.add_argument("--adjusted-csv", default="outputs/final_integrated_probe_adjusted_deltas.csv")
    parser.add_argument("--tasks-json", default="outputs/cellcleanroom_benchmark_tasks.json")
    parser.add_argument("--calls-csv", default="outputs/final_lightweight_run/target_vs_corpus_calls.csv")
    parser.add_argument("--phase2-csv", default="outputs/phase2_expansion/phase2_candidate_gate_summary.csv")
    parser.add_argument("--release-manifest", default="outputs/cellcleanroom_release_manifest.json")
    parser.add_argument("--dashboard", default="outputs/submission_readiness_dashboard.json")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = read_csv(args.summary_csv)
    uncertainty = read_csv(args.uncertainty_csv)
    adjusted = read_csv(args.adjusted_csv)
    tasks = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
    calls = read_csv(args.calls_csv)
    phase2 = read_csv(args.phase2_csv)
    manifest = json.loads(Path(args.release_manifest).read_text(encoding="utf-8"))
    dashboard = json.loads(Path(args.dashboard).read_text(encoding="utf-8"))

    write_svg(out_dir / "figure1_framework.svg", figure1_framework(calls, tasks))
    write_svg(out_dir / "figure2_overlap_and_splits.svg", figure2_overlap_and_splits(calls, tasks))
    write_svg(out_dir / "figure3_expression_and_priors.svg", figure3_expression(summary, uncertainty))
    write_svg(out_dir / "figure4_model_family_matrix.svg", figure4_models(summary, uncertainty))
    write_svg(out_dir / "figure5_release_and_controls.svg", figure5_release(tasks, adjusted, manifest, dashboard))
    write_svg(out_dir / "figure6_phase2_candidate_gate.svg", figure6_phase2_gate(phase2))
    print(f"Wrote manuscript figures to {out_dir}")
    return 0


def figure1_framework(calls: list[dict[str, str]], tasks: list[dict[str, Any]]) -> str:
    risk_counts = count_values(calls, "risk")
    exact = risk_counts.get("exact", 0)
    possible = risk_counts.get("possible", 0)
    unknown = risk_counts.get("unknown", 0)
    feature_rows = sum(len(task.get("metrics", {})) for task in tasks)
    exact_families = sorted(
        {task.get("dataset_family", "") for task in tasks if task.get("risk_group") == "exact_overlap"}
    )
    family_label = {
        "cross_tissue_immune": "cross-tissue immune",
        "tabula_sapiens": "Tabula Sapiens",
        "gse84133_pancreas": "GSE84133 pancreas",
    }
    width, height = 1320, 820
    parts = svg_start(width, height, "Figure 1. CellCleanroom clean-room benchmark framework")
    parts.extend(panel_header(
        48,
        64,
        "A",
        "From public-atlas genealogy to executable clean-room audit",
        "Overlap is a benchmark-risk label; split sensitivity is measured by downstream stress tests.",
    ))

    y = 130
    lanes = [
        ("1. Public evidence", "CELLxGENE, HCA,\nGEO/SRA, PubMed,\nmodel-corpus disclosures", "#edf5f7"),
        ("2. Normalize records", "dataset IDs, DOI,\naccessions, donor and\ntissue metadata", "#f3f6fb"),
        ("3. Call risk", "exact, possible,\nunknown benchmark-\ncorpus relationships", "#fff3eb"),
        ("4. Build splits", "random-cell,\ndonor-heldout,\ntissue-heldout manifests", "#eef7f1"),
        ("5. Stress test", "label prior, HVG,\nscGPT, Geneformer,\nUCE embeddings", "#f4f1fb"),
    ]
    x = 58
    for i, (title, body, fill) in enumerate(lanes):
        parts.extend(box(x, y, 214, 148, title, body, fill))
        if i < len(lanes) - 1:
            parts.append(arrow(x + 222, y + 75, x + 266, y + 75))
        x += 254

    parts.extend(panel_header(48, 348, "B", "Current public-data audit scale"))
    stats = [
        ("324", "target-vs-corpus calls", BLUE),
        (str(exact), "exact overlap calls", RUST),
        (str(possible), "possible calls", "#c77045"),
        (str(unknown), "unknown calls", SUBTLE),
        (str(len(tasks)), "benchmark tasks", TEAL),
        (str(feature_rows), "task-feature rows", VIOLET),
    ]
    sx, sy = 84, 388
    for i, (value, label, color) in enumerate(stats):
        px = sx + i * 198
        parts.extend(stat_card(px, sy, value, label, color))

    parts.append(rect(84, 505, 1134, 96, PANEL_SOFT, LINE, 1, 6))
    parts.append(text(108, 536, "Exact-overlap atlas families", 14, weight=700, fill=BLUE))
    parts.append(text(108, 566, "; ".join(family_label.get(family, family) for family in exact_families), 14, fill=INK))
    parts.append(text(108, 590, "The third family is retained as a reviewer buffer, not as the flagship positive result.", 12, fill=MUTED))

    parts.extend(panel_header(48, 668, "C", "Claim boundary and resource scope"))
    boundary = [
        ("Risk, not accusation", "Exact overlap triggers clean-room evaluation; it does not prove memorization."),
        ("Three exact families", "cross-tissue immune; Tabula Sapiens; GSE84133 pancreas"),
        ("Reusable outputs", "task cards, split manifests, risk calls, uncertainty, release validation, adapter"),
    ]
    for i, (title, body) in enumerate(boundary):
        px = 86 + i * 392
        parts.extend(callout_card(px, 704, 340, title, body, BLUE if i != 0 else RUST))
    return svg_end(parts)


def figure2_overlap_and_splits(calls: list[dict[str, str]], tasks: list[dict[str, Any]]) -> str:
    width, height = 1320, 800
    parts = svg_start(width, height, "Figure 2. Exact-overlap families and clean split construction")
    parts.extend(panel_header(48, 72, "A", "Exact-overlap atlas families"))

    family_counts: dict[str, int] = {
        "Cross-tissue immune": 0,
        "Tabula Sapiens": 0,
        "GSE84133 pancreas": 0,
    }
    for task in tasks:
        if task.get("risk_group") != "exact_overlap":
            continue
        family = task.get("dataset_family", "")
        if family == "cross_tissue_immune":
            family_counts["Cross-tissue immune"] += 1
        elif family == "tabula_sapiens":
            family_counts["Tabula Sapiens"] += 1
        elif family == "gse84133_pancreas":
            family_counts["GSE84133 pancreas"] += 1
    x0, y0 = 92, 132
    max_count = max(family_counts.values()) or 1
    for i, (family, count) in enumerate(family_counts.items()):
        y = y0 + i * 58
        parts.append(text(x0, y + 16, family, 14, fill="#202124"))
        parts.append(rect(x0 + 190, y - 2, 380 * count / max_count, 22, RUST, "none", 0, 3))
        parts.append(text(x0 + 592, y + 16, str(count), 14, weight=700))

    parts.extend(panel_header(730, 72, "B", "Benchmark task cards"))
    tx, ty = 724, 120
    for i, task in enumerate(tasks):
        y = ty + i * 66
        fill = "#fff5ee" if task["risk_group"] == "exact_overlap" else "#eef7f1"
        parts.append(rect(tx, y, 500, 60, fill, LINE, 1, 6))
        parts.append(text(tx + 18, y + 26, task["task_id"], 14, weight=700))
        detail = f"{task['dataset_family']} | {task['compartment']} | {task['label_field']}"
        parts.append(text(tx + 18, y + 50, detail, 12, fill="#5f6368"))
        badge = "exact overlap" if task["risk_group"] == "exact_overlap" else "screened low risk"
        parts.append(pill(tx + 358, y + 16, badge, RUST if task["risk_group"] == "exact_overlap" else GREEN))

    parts.extend(panel_header(48, 410, "C", "Same cells, stricter split semantics"))
    split_boxes = [
        ("Random-cell", "cell-level 80/20 splits\ncan mix donors and tissues", "#f5f7fa"),
        ("Donor-heldout", "each donor becomes\na heldout test group", "#eef4ea"),
        ("Tissue-heldout", "each tissue becomes\na heldout test group", "#f6efe6"),
    ]
    x = 86
    for i, (title, body, fill) in enumerate(split_boxes):
        parts.extend(box(x, 492, 170, 104, title, body, fill))
        if i < 2:
            parts.append(arrow(x + 178, 544, x + 202, 544))
        x += 205
    parts.append(text(86, 655, "Positive delta = random-cell accuracy minus heldout accuracy.", 15, weight=700, fill=INK))
    parts.append(text(86, 684, "Most tasks use tissue-heldout; GSE84133 is retained as a donor/sample-heldout buffer.", 13, fill=MUTED))
    return svg_end(parts)


def figure3_expression(summary: list[dict[str, str]], uncertainty: list[dict[str, str]]) -> str:
    rows = [r for r in summary if r["feature_layer"] in {"label_prior", "hvg1000_expression"}]
    rows.sort(key=lambda r: (group_order(r["compartment"]), layer_order(r["feature_layer"])))
    ci = {(r["compartment"], r["feature_layer"]): r for r in uncertainty}
    width, height = 1320, 980
    parts = svg_start(width, height, "Figure 3. Expression and label-prior split sensitivity")
    parts.extend(panel_header(
        48,
        68,
        "A",
        "Baseline gates before model interpretation",
        "Label-prior and HVG-expression split effects are measured before any model-layer claim.",
    ))
    axis_x, axis_y, axis_w = 360, 118, 650
    min_delta, max_delta = -0.10, 0.34
    parts.extend(delta_axis(axis_x, axis_y, axis_w, min_delta, max_delta, height=610))
    y = 126
    previous = None
    for row in rows:
        comp = row["compartment"]
        if comp != previous:
            parts.append(text(56, y + 13, GROUP_LABELS.get(comp, comp), 13, weight=700))
            previous = comp
        layer = row["feature_layer"]
        delta = fnum(row["random_minus_tissue_accuracy"])
        parts.append(text(190, y + 13, LAYER_LABELS[layer], 13))
        draw_bar(parts, axis_x, y, axis_w, min_delta, max_delta, delta, LAYER_COLORS[layer])
        if layer != "label_prior" and (comp, layer) in ci:
            draw_ci(parts, axis_x, y + 9, axis_w, min_delta, max_delta, fnum(ci[(comp, layer)]["tissue_delta_accuracy_ci_low"]), fnum(ci[(comp, layer)]["tissue_delta_accuracy_ci_high"]), LAYER_COLORS[layer])
        parts.append(text(1080, y + 13, f"{delta:+.4f}", 13))
        y += 38

    note_y = max(790, y + 32)
    parts.extend(panel_header(48, note_y, "B", "Interpretation boundary"))
    notes = [
        "B-cell expression is robustly split-sensitive.",
        "Myeloid label prior moves opposite to the scGPT model-layer signal.",
        "The screened low-risk skin control has expression shift, so controls require design diagnostics.",
        "GSE84133 pancreas adds a third exact family but remains a donor/sample-heldout buffer, not a flagship positive result.",
    ]
    for i, note in enumerate(notes):
        parts.append(bullet(92, note_y + 38 + i * 30, note))
    return svg_end(parts)


def figure4_models(summary: list[dict[str, str]], uncertainty: list[dict[str, str]]) -> str:
    model_layers = {"scgpt_cp_embedding", "geneformer_v1_embedding", "uce_4l_embedding", "uce_33l_embedding"}
    rows = [r for r in summary if r["feature_layer"] in model_layers]
    rows.sort(key=lambda r: (group_order(r["compartment"]), layer_order(r["feature_layer"])))
    ci = {(r["compartment"], r["feature_layer"]): r for r in uncertainty}
    width, height = 1320, 900
    parts = svg_start(width, height, "Figure 4. Model-family clean-room matrix")
    parts.extend(panel_header(
        48,
        64,
        "A",
        "Model-family clean-room sensitivity matrix",
        "Random-cell accuracy minus tissue-heldout accuracy; error bars show bootstrap 95% intervals.",
    ))
    axis_x, axis_y, axis_w = 390, 142, 600
    parts.extend(delta_axis(axis_x, axis_y, axis_w, -0.04, 0.14, height=470))
    parts.append(text(axis_x + axis_w / 2, 112, "larger value means stronger split sensitivity", 12, fill=MUTED, anchor="middle"))
    y = 152
    previous = None
    for row in rows:
        comp = row["compartment"]
        if comp != previous:
            if previous is not None:
                parts.append(f'<line x1="58" y1="{y-10:.1f}" x2="1000" y2="{y-10:.1f}" stroke="{GRID}" stroke-width="1"/>')
            band_fill = "#fff7f2" if comp in {"b_cell", "myeloid", "t_innate", "tabula_sapiens_skin", "tabula_sapiens_endothelium_warning"} else "#eef7f1"
            parts.append(rect(52, y - 5, 155, 28, band_fill, "none", 0, 4))
            parts.append(text(64, y + 14, GROUP_LABELS.get(comp, comp), 12, weight=700, fill=INK))
            previous = comp
        layer = row["feature_layer"]
        delta = fnum(row["random_minus_tissue_accuracy"])
        parts.append(text(210, y + 13, LAYER_LABELS[layer], 13))
        draw_bar(parts, axis_x, y, axis_w, -0.04, 0.14, delta, LAYER_COLORS[layer])
        ci_row = ci.get((comp, layer))
        if ci_row:
            draw_ci(parts, axis_x, y + 9, axis_w, -0.04, 0.14, fnum(ci_row["tissue_delta_accuracy_ci_low"]), fnum(ci_row["tissue_delta_accuracy_ci_high"]), LAYER_COLORS[layer])
        sig = ci_row and fnum(ci_row["tissue_delta_accuracy_ci_low"]) > 0
        tag = "robust" if sig else "uncertain"
        tag_color = GREEN if sig else SUBTLE
        parts.append(text(1018, y + 13, f"{delta:+.4f}", 13, weight=700 if sig else None))
        parts.append(pill_small(1084, y - 1, tag, tag_color))
        y += 38

    legend_y = 640
    legend = [
        ("scGPT", LAYER_COLORS["scgpt_cp_embedding"]),
        ("Geneformer", LAYER_COLORS["geneformer_v1_embedding"]),
        ("UCE 4L", LAYER_COLORS["uce_4l_embedding"]),
        ("UCE 33L", LAYER_COLORS["uce_33l_embedding"]),
    ]
    for i, (label, color) in enumerate(legend):
        lx = 390 + i * 150
        parts.append(rect(lx, legend_y - 13, 22, 10, color, "none", 0, 2))
        parts.append(text(lx + 30, legend_y - 4, label, 11, fill=MUTED))

    parts.extend(panel_header(48, 690, "B", "Four conclusions the figure is allowed to claim"))
    readouts = [
        ("B-cell heterogeneity", "scGPT and Geneformer are positive; UCE 33L is neutral on the same exact-overlap task."),
        ("Myeloid specificity", "The strongest scGPT-specific signal appears where label-prior movement goes the other direction."),
        ("Second exact atlas", "Tabula skin reproduces robust scGPT and UCE split sensitivity."),
        ("Cautionary negatives", "T/innate and endothelium prevent a universal-inflation claim."),
    ]
    for i, (title, body) in enumerate(readouts):
        px = 86 + (i % 2) * 585
        py = 724 + (i // 2) * 86
        parts.extend(callout_card(px, py, 520, title, body, BLUE))
    return svg_end(parts)


def figure5_release(
    tasks: list[dict[str, Any]],
    adjusted: list[dict[str, str]],
    manifest: dict[str, Any],
    dashboard: dict[str, Any],
) -> str:
    width, height = 1320, 840
    parts = svg_start(width, height, "Figure 5. Benchmark release and control diagnostics")
    parts.extend(panel_header(48, 68, "A", "Validated release converts the audit into a reusable benchmark"))
    release_items = [
        ("Task registry", "8 tasks, 29 feature-layer rows"),
        ("Split manifests", "per-cell random, donor, tissue assignments"),
        ("Risk evidence", "exact / possible / unknown calls"),
        ("Model outputs", "scGPT, Geneformer, UCE probe summaries"),
        ("Figures and docs", "manuscript panels and interpretation reports"),
    ]
    x, y = 82, 122
    for i, (title, body) in enumerate(release_items):
        px = x + (i % 2) * 420
        py = y + (i // 2) * 92
        parts.extend(box(px, py, 350, 70, title, body, "#f7f9fb"))

    parts.extend(panel_header(902, 68, "B", "Submission-readiness dashboard"))
    score = float(dashboard.get("score", 0))
    verdict = dashboard.get("verdict", "")
    parts.append(rect(940, 124, 270, 108, "#eef5f7", "#cfd6dd", 1, 6))
    parts.append(text(964, 162, f"{score:.3f}", 34, weight=700, fill="#1f4b5b"))
    parts.append(text(964, 194, "dashboard score", 13, fill=MUTED))
    parts.append(text(964, 216, verdict, 11, fill=MUTED))
    summary = dashboard.get("summary", {})
    dash_stats = [
        ("Main tasks", summary.get("main_tasks", len(tasks))),
        ("Exact tasks", summary.get("exact_tasks", "")),
        ("Atlas families", len(summary.get("exact_dataset_families", []))),
        ("Model layers", len(summary.get("embedding_layers", []))),
        ("Phase2 gates", summary.get("phase2_candidates", "")),
        ("Adapters", summary.get("external_adapter_benchmarks", "")),
    ]
    for i, (label, value) in enumerate(dash_stats):
        px = 940 + (i % 2) * 150
        py = 256 + (i // 2) * 56
        parts.append(text(px, py, str(value), 22, weight=700, fill=BLUE))
        parts.append(text(px, py + 22, label, 11, fill=MUTED))

    parts.extend(panel_header(48, 500, "C", "Controls are evaluated, not assumed clean"))
    cards = [
        ("Accepted", "Skin epithelial", "screened low-risk; scGPT CI crosses zero", "#eef7f1"),
        ("Rejected", "Neural", "single-donor / label-prior confounding", "#fff5ee"),
        ("Rejected", "Salivary gland", "small and single-donor dominated group", "#fff5ee"),
    ]
    for i, (status, title, body, fill) in enumerate(cards):
        parts.append(rect(90 + i * 382, 558, 330, 116, fill, "#d7dce1", 1, 6))
        parts.append(text(112 + i * 382, 590, status, 13, weight=700, fill="#18805f" if status == "Accepted" else "#b75c38"))
        parts.append(text(112 + i * 382, 622, title, 18, weight=700))
        parts.append(text(112 + i * 382, 650, body, 12, fill="#5f6368"))

    gaps = dashboard.get("remaining_gaps", [])
    parts.append(rect(90, 724, 1090, 64, PANEL, LINE, 1, 6))
    parts.append(text(114, 750, "Validated bundle", 14, weight=700, fill=BLUE))
    parts.append(text(250, 750, "registry schemas, release files, model outputs, supplementary tables, and adapter demo pass validation", 13, fill=MUTED))
    parts.append(text(114, 774, "Remaining buffer", 14, weight=700, fill="#b75c38" if gaps else "#18805f"))
    parts.append(text(250, 774, ", ".join(gaps) if gaps else "none", 13, fill=MUTED))

    model_names = ", ".join(m["name"] for m in manifest.get("models", []))
    parts.append(text(90, 816, f"Release manifest models: {model_names}", 13, fill="#47515b"))
    return svg_end(parts)


def figure6_phase2_gate(phase2: list[dict[str, str]]) -> str:
    width, height = 1480, 930
    parts = svg_start(width, height, "Figure 6. Phase 2 candidate gate")
    parts.extend(panel_header(48, 68, "A", "Phase 2 gate: retain, buffer, or reject candidate datasets"))

    gate_counts = count_values(phase2, "gate")
    gate_order = [
        "retain_main_control",
        "backup_control_expression_stable",
        "retain_exact_overlap_label_prior_warning",
        "retain_exact_overlap_expression_warning",
        "retain_exact_overlap_prior_and_expression_warning",
        "retain_exact_overlap_stress_test",
        "reject_metadata_design",
        "reject_design_confounding",
        "reject_label_prior_shift",
        "reject_expression_shift",
        "reject_donor_tissue_confounding",
    ]
    colors = {
        "retain_main_control": "#18805f",
        "backup_control_expression_stable": "#2b7f8f",
        "retain_exact_overlap_label_prior_warning": "#8a7ccf",
        "retain_exact_overlap_expression_warning": "#8a7ccf",
        "retain_exact_overlap_prior_and_expression_warning": "#8a7ccf",
        "retain_exact_overlap_stress_test": "#8a7ccf",
        "reject_metadata_design": "#9a5c42",
        "reject_design_confounding": "#b75c38",
        "reject_label_prior_shift": "#c77045",
        "reject_expression_shift": "#9a5c42",
        "reject_donor_tissue_confounding": "#7a4c3f",
    }
    labels = {
        "retain_main_control": "Main control",
        "backup_control_expression_stable": "Backup control",
        "retain_exact_overlap_label_prior_warning": "Warning task",
        "retain_exact_overlap_expression_warning": "Warning task",
        "retain_exact_overlap_prior_and_expression_warning": "Warning task",
        "retain_exact_overlap_stress_test": "Stress-test task",
        "reject_metadata_design": "Reject: metadata",
        "reject_design_confounding": "Reject: design",
        "reject_label_prior_shift": "Reject: label prior",
        "reject_expression_shift": "Reject: expression",
        "reject_donor_tissue_confounding": "Reject: donor/tissue",
    }
    x0, y0 = 94, 128
    max_count = max(gate_counts.values()) if gate_counts else 1
    for i, gate in enumerate([g for g in gate_order if gate_counts.get(g, 0)]):
        y = y0 + i * 52
        count = gate_counts[gate]
        parts.append(text(x0, y + 16, labels[gate], 14, weight=700 if gate.startswith("retain") else None))
        parts.append(rect(x0 + 218, y - 2, 330 * count / max_count, 22, colors[gate], "none", 0, 3))
        parts.append(text(x0 + 576, y + 16, str(count), 14, weight=700))

    parts.extend(panel_header(780, 68, "B", "Candidate-level decisions"))
    start_y = 118
    for i, row in enumerate(phase2):
        col = i // 6
        row_i = i % 6
        x = 800 + col * 320
        y = start_y + row_i * 72
        gate = row.get("gate", "")
        fill = "#eef7f1" if gate == "retain_main_control" else "#eef5f7" if gate.startswith("backup") else "#f3edf8" if "warning" in gate else "#fff5ee"
        stroke = "#cfd6dd"
        parts.append(rect(x, y, 300, 54, fill, stroke, 1, 6))
        candidate = short_candidate(row.get("candidate_id", ""))
        parts.append(text(x + 16, y + 22, candidate, 12, weight=700))
        parts.append(text(x + 16, y + 42, labels.get(gate, gate), 11, fill=colors.get(gate, "#5f6368")))
        parts.append(text(x + 190, y + 22, row.get("risk_group", ""), 10, fill="#5f6368"))
        delta = row.get("scgpt_tissue_delta") or row.get("hvg1000_tissue_delta") or row.get("label_prior_tissue_delta")
        parts.append(text(x + 190, y + 42, f"delta {delta}" if delta else "metadata only", 10, fill="#5f6368"))

    parts.extend(panel_header(48, 734, "C", "Endothelium warning task"))
    parts.append(text(84, 760, "Exact overlap is not automatically model-positive.", 13, fill=MUTED))
    endo = next((row for row in phase2 if row.get("candidate_id") == "exact_tabula_endothelium_stratified_6000"), {})
    mini = [
        ("Label prior", endo.get("label_prior_tissue_delta", ""), "#6f7378"),
        ("HVG1000", endo.get("hvg1000_tissue_delta", ""), "#2b7f8f"),
        ("scGPT", endo.get("scgpt_tissue_delta", ""), "#b75c38"),
    ]
    bx = 96
    for title, value, color in mini:
        parts.append(rect(bx, 784, 270, 76, "#ffffff", "#d7dce1", 1, 6))
        parts.append(text(bx + 18, 814, title, 14, weight=700, fill=color))
        parts.append(text(bx + 18, 844, f"random - tissue: {value}", 14, fill="#202124"))
        bx += 306
    parts.append(text(1068, 802, "Interpretation", 15, weight=700))
    parts.append(text(1068, 830, "Retain as warning task, not as memorization evidence.", 13, fill="#47515b"))
    parts.append(text(1068, 856, "The gate protects the main benchmark from overclaiming.", 13, fill="#47515b"))
    return svg_end(parts)


def short_candidate(candidate_id: str) -> str:
    mapping = {
        "lowrisk_skin_epithelial_full": "Low-risk skin epithelial",
        "lowrisk_plasma_b_gi": "Plasma/B GI backup",
        "lowrisk_meninx_epithelial": "Meninx epithelial",
        "lowrisk_uterus_endothelial": "Uterus endothelial",
        "exact_tabula_neural": "Tabula neural",
        "exact_tabula_heart": "Tabula heart",
        "exact_tabula_small_intestine": "Tabula small intestine",
        "exact_tabula_endothelium_stratified_6000": "Tabula endothelium",
        "metadata_all_fbl_brain": "Brain FBL metadata",
        "metadata_class_erythrocyte_brain": "Brain erythrocyte",
        "metadata_liver_endothelial": "Liver endothelial",
        "metadata_supercluster_vascular_brain": "Brain vascular",
    }
    return mapping.get(candidate_id, candidate_id)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_svg(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def svg_start(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="{CANVAS}"/>',
        f'<title>{esc(title)}</title>',
    ]


def svg_end(parts: list[str]) -> str:
    parts.append("</svg>")
    return "\n".join(parts)


def panel_header(x: float, y: float, letter: str, title: str, subtitle: str | None = None) -> list[str]:
    parts = [
        text(x, y, letter, 22, weight=700, fill=INK),
        text(x + 36, y, title, 22, weight=700, fill=INK),
    ]
    if subtitle:
        parts.append(text(x + 36, y + 28, subtitle, 13, fill=MUTED))
    return parts


def box(x: float, y: float, w: float, h: float, title: str, body: str, fill: str = PANEL) -> list[str]:
    parts = [rect(x, y, w, h, fill, LINE, 1.1, 6), text(x + 18, y + 30, title, 15, weight=700, fill=INK)]
    for i, line in enumerate(body.split("\n")):
        parts.append(text(x + 18, y + 58 + i * 19, line, 12, fill=MUTED))
    return parts


def stat_card(x: float, y: float, value: str, label: str, color: str = BLUE) -> list[str]:
    return [
        rect(x, y, 180, 86, PANEL, LINE, 1, 6),
        text(x + 18, y + 38, value, 27, weight=700, fill=color),
        text(x + 18, y + 64, label, 11, fill=MUTED),
    ]


def callout_card(x: float, y: float, w: float, title: str, body: str, color: str = BLUE) -> list[str]:
    parts = [rect(x, y, w, 78, PANEL_SOFT, LINE, 1, 6), text(x + 16, y + 25, title, 13, weight=700, fill=color)]
    for i, line in enumerate(wrap_text(body, max(28, int(w / 8.5)))[:2]):
        parts.append(text(x + 16, y + 47 + i * 16, line, 11, fill=MUTED))
    return parts


def pill(x: float, y: float, label: str, fill: str) -> str:
    width = max(104, len(label) * 7 + 24)
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="24" rx="12" fill="{fill}"/>'
        + text(x + width / 2, y + 16.5, label, 11, fill="#ffffff", anchor="middle")
    )


def pill_small(x: float, y: float, label: str, fill: str) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="70" height="22" rx="11" fill="{fill}"/>'
        + text(x + 35, y + 15, label, 10, fill="#ffffff", anchor="middle")
    )


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str, sw: float, rx: float) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def text(x: float, y: float, value: str, size: int, weight: int | None = None, fill: str = "#202124", anchor: str = "start") -> str:
    weight_attr = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="Arial, Helvetica, sans-serif" font-size="{size}"{weight_attr} fill="{fill}">{esc(value)}</text>'


def bullet(x: float, y: float, value: str) -> str:
    return f'<circle cx="{x:.1f}" cy="{y-5:.1f}" r="3.6" fill="{TEAL}"/>' + text(x + 16, y, value, 13, fill="#47515b")


def arrow(x1: float, y1: float, x2: float, y2: float) -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{SUBTLE}" stroke-width="2"/>'
        f'<path d="M {x2:.1f} {y2:.1f} l -9 -5 v 10 z" fill="{SUBTLE}"/>'
    )


def delta_axis(x0: float, y0: float, w: float, min_x: float, max_x: float, height: float = 430) -> list[str]:
    parts = [f'<line x1="{scale(0, x0, w, min_x, max_x):.1f}" y1="{y0-24:.1f}" x2="{scale(0, x0, w, min_x, max_x):.1f}" y2="{y0+height:.1f}" stroke="#202124" stroke-width="1"/>']
    tick = min_x
    while tick <= max_x + 0.0001:
        tx = scale(tick, x0, w, min_x, max_x)
        parts.append(f'<line x1="{tx:.1f}" y1="{y0-8:.1f}" x2="{tx:.1f}" y2="{y0+height:.1f}" stroke="#eef0f2" stroke-width="1"/>')
        parts.append(text(tx, y0 - 14, f"{tick:+.2f}", 11, fill="#5f6368", anchor="middle"))
        tick = round(tick + 0.04, 4)
    return parts


def draw_bar(parts: list[str], x0: float, y: float, w: float, min_x: float, max_x: float, value: float, color: str) -> None:
    zero = scale(0, x0, w, min_x, max_x)
    end = scale(value, x0, w, min_x, max_x)
    parts.append(rect(min(zero, end), y + 2, max(abs(end - zero), 1.5), 18, color, "none", 0, 3))


def draw_ci(parts: list[str], x0: float, y: float, w: float, min_x: float, max_x: float, low: float, high: float, color: str) -> None:
    lx = scale(low, x0, w, min_x, max_x)
    hx = scale(high, x0, w, min_x, max_x)
    parts.append(f'<line x1="{lx:.1f}" y1="{y:.1f}" x2="{hx:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
    parts.append(f'<line x1="{lx:.1f}" y1="{y-5:.1f}" x2="{lx:.1f}" y2="{y+5:.1f}" stroke="{color}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{hx:.1f}" y1="{y-5:.1f}" x2="{hx:.1f}" y2="{y+5:.1f}" stroke="{color}" stroke-width="1.5"/>')


def scale(value: float, x0: float, w: float, min_x: float, max_x: float) -> float:
    return x0 + (value - min_x) / (max_x - min_x) * w


def count_values(rows: list[dict[str, str]], column: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = row.get(column, "unknown") or "unknown"
        counts[value] = counts.get(value, 0) + 1
    return counts


def group_order(group: str) -> int:
    return {
        "b_cell": 0,
        "myeloid": 1,
        "t_innate": 2,
        "tabula_sapiens_skin": 3,
        "tabula_sapiens_endothelium_warning": 4,
        "gse84133_pancreas_donor_buffer": 5,
        "skin_epithelial_control": 6,
        "plasma_b_gi_secondary_control": 7,
    }.get(group, 99)


def layer_order(layer: str) -> int:
    return {
        "label_prior": 0,
        "hvg1000_expression": 1,
        "scgpt_cp_embedding": 2,
        "geneformer_v1_embedding": 3,
        "uce_4l_embedding": 4,
        "uce_33l_embedding": 5,
    }.get(layer, 99)


def fnum(value: str) -> float:
    return float(value)


def esc(value: str) -> str:
    return html.escape(str(value), quote=False)


def wrap_text(value: str, width: int) -> list[str]:
    words = value.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


if __name__ == "__main__":
    raise SystemExit(main())
