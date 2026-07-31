"""Rebuild final CellCleanroom pilot tables, figures, and manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import adjust_probe_deltas
from . import build_benchmark_release
from . import build_submission_readiness
from . import build_supplementary_tables
from . import bootstrap_probe_uncertainty
from . import create_benchmark_tasks
from . import create_release_manifest
from . import export_task_split_manifests
from . import external_adapter
from . import render_integrated_probe_svg
from . import render_manuscript_figures
from . import render_uncertainty_forest_svg
from . import registry
from . import summarize_phase2_expansion
from . import summarize_probe_results


SUMMARY_INPUTS = [
    "outputs/scgpt_embedding_pilot/b_cell_stratified_5000_hvg1000_linear_probe_manual/h5ad_linear_probe_summary.json",
    "outputs/scgpt_embedding_pilot/b_cell_stratified_5000_label_prior_manual/label_prior_baseline_summary.json",
    "outputs/scgpt_embedding_pilot/b_cell_stratified_5000_scgpt_cp_m512_linear_probe_manual_min250/embedding_linear_probe_summary.json",
    "outputs/geneformer_third_model/b_cell_stratified_4552_geneformer_v1_linear_probe_manual/embedding_linear_probe_summary.json",
    "outputs/uce_second_model/b_cell_stratified_4552_uce_33l_linear_probe_manual/embedding_linear_probe_summary.json",
    "outputs/scgpt_embedding_pilot/myeloid_stratified_5000_hvg1000_linear_probe_manual/h5ad_linear_probe_summary.json",
    "outputs/scgpt_embedding_pilot/myeloid_stratified_5000_label_prior_manual/label_prior_baseline_summary.json",
    "outputs/scgpt_embedding_pilot/myeloid_stratified_5000_scgpt_cp_m512_linear_probe_manual_min250/embedding_linear_probe_summary.json",
    "outputs/geneformer_third_model/myeloid_stratified_5000_geneformer_v1_linear_probe_manual/embedding_linear_probe_summary.json",
    "outputs/uce_second_model/myeloid_stratified_5000_uce_33l_linear_probe_manual/embedding_linear_probe_summary.json",
    "outputs/scgpt_embedding_pilot/t_innate_stratified_5000_hvg1000_linear_probe_manual/h5ad_linear_probe_summary.json",
    "outputs/scgpt_embedding_pilot/t_innate_stratified_5000_label_prior_manual/label_prior_baseline_summary.json",
    "outputs/scgpt_embedding_pilot/t_innate_stratified_5000_scgpt_cp_m512_linear_probe_manual_min250/embedding_linear_probe_summary.json",
    "outputs/tabula_sapiens_extension/skin_matched_3153_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
    "outputs/tabula_sapiens_extension/skin_matched_3153_label_prior_celltype/label_prior_baseline_summary.json",
    "outputs/tabula_sapiens_extension/tabula_skin_stratified_3153_scgpt_cp_m512_linear_probe_celltype/embedding_linear_probe_summary.json",
    "outputs/geneformer_third_model/tabula_skin_stratified_3153_geneformer_v1_linear_probe_celltype/embedding_linear_probe_summary.json",
    "outputs/uce_second_model/tabula_skin_stratified_3153_uce_linear_probe_celltype/embedding_linear_probe_summary.json",
    "outputs/uce_second_model/tabula_skin_stratified_3153_uce_33l_linear_probe_celltype/embedding_linear_probe_summary.json",
    "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
    "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_label_prior_celltype/label_prior_baseline_summary.json",
    "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_scgpt_cp_m512_linear_probe/embedding_linear_probe_summary.json",
    "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_label_prior_celltype/label_prior_baseline_summary.json",
    "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
    "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_scgpt_cp_m512_linear_probe_celltype/embedding_linear_probe_summary.json",
    "outputs/phase2_expansion/controls/plasma_b_lowrisk/label_prior_celltype/label_prior_baseline_summary.json",
    "outputs/phase2_expansion/controls/plasma_b_lowrisk/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
    "outputs/gse84133_pilot/label_prior_celltype/label_prior_baseline_summary.json",
    "outputs/gse84133_pilot/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
]

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    args = parser.parse_args(argv)
    summary_inputs = [path for path in SUMMARY_INPUTS if Path(path).exists()]
    uncertainty_inputs = [
        path for path in summary_inputs if "label_prior" not in path
    ]

    summarize_probe_results.main(
        [
            "--output-csv",
            "outputs/final_integrated_probe_summary.csv",
            "--output-json",
            "outputs/final_integrated_probe_summary.json",
            *summary_inputs,
        ]
    )
    render_integrated_probe_svg.main(
        [
            "--input-csv",
            "outputs/final_integrated_probe_summary.csv",
            "--output-svg",
            "outputs/final_integrated_probe_summary.svg",
        ]
    )
    bootstrap_probe_uncertainty.main(
        [
            "--output-csv",
            "outputs/final_integrated_probe_uncertainty.csv",
            "--output-json",
            "outputs/final_integrated_probe_uncertainty.json",
            "--iterations",
            str(args.bootstrap_iterations),
            *uncertainty_inputs,
        ]
    )
    render_uncertainty_forest_svg.main(
        [
            "--input-csv",
            "outputs/final_integrated_probe_uncertainty.csv",
            "--output-svg",
            "outputs/final_integrated_probe_uncertainty_forest.svg",
        ]
    )
    adjust_probe_deltas.main(
        [
            "--input-csv",
            "outputs/final_integrated_probe_summary.csv",
            "--output-csv",
            "outputs/final_integrated_probe_adjusted_deltas.csv",
            "--output-json",
            "outputs/final_integrated_probe_adjusted_deltas.json",
            "--contrast-csv",
            "outputs/final_integrated_probe_adjusted_contrasts.csv",
            "--contrast-json",
            "outputs/final_integrated_probe_adjusted_contrasts.json",
        ]
    )
    summarize_phase2_expansion.main([])
    external_adapter.main(
        [
            "--benchmark-csv",
            "examples/external_benchmark_tasks_demo.csv",
            "--corpus-csv",
            "data/model_corpora/curated_preanalysis_corpora.csv",
            "--out-dir",
            "outputs/external_benchmark_adapter/demo",
            "--benchmark-source",
            "ExternalRegistryDemo",
        ]
    )
    create_benchmark_tasks.main([])
    export_task_split_manifests.main([])
    create_release_manifest.main(["--output", "outputs/cellcleanroom_release_manifest.json"])
    build_supplementary_tables.main([])
    render_manuscript_figures.main([])
    build_benchmark_release.main([])
    Path("outputs/cellcleanroom_registry_snapshot.json").write_text(
        json.dumps(registry.registry_snapshot(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    build_submission_readiness.main([])
    render_manuscript_figures.main([])
    create_release_manifest.main(["--output", "outputs/cellcleanroom_release_manifest.json"])
    build_benchmark_release.main([])
    Path("outputs/cellcleanroom_registry_snapshot.json").write_text(
        json.dumps(registry.registry_snapshot(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
