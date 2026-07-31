"""Create a compact release manifest for CellCleanroom pilot artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/cellcleanroom_release_manifest.json")
    args = parser.parse_args(argv)

    manifest = {
        "project": "CellCleanroom",
        "date": "2026-05-08",
        "purpose": (
            "Clean-room auditing and split-sensitive evaluation for public "
            "single-cell foundation-model benchmarks."
        ),
        "core_outputs": {
            "integrated_probe_summary": "outputs/final_integrated_probe_summary.csv",
            "integrated_probe_figure": "outputs/final_integrated_probe_summary.svg",
            "bootstrap_uncertainty": "outputs/final_integrated_probe_uncertainty.csv",
            "bootstrap_uncertainty_forest": "outputs/final_integrated_probe_uncertainty_forest.svg",
            "label_prior_adjusted_deltas": "outputs/final_integrated_probe_adjusted_deltas.csv",
            "label_prior_adjusted_contrasts": "outputs/final_integrated_probe_adjusted_contrasts.csv",
            "phase2_candidate_gate_summary": "outputs/phase2_expansion/phase2_candidate_gate_summary.csv",
            "external_adapter_demo_summary": "outputs/external_benchmark_adapter/demo/external_benchmark_adapter_summary.json",
            "external_adapter_demo_candidates": "outputs/external_benchmark_adapter/demo/external_benchmark_candidate_summary.csv",
            "external_adapter_demo_risk_calls": "outputs/external_benchmark_adapter/demo/external_benchmark_risk_calls.csv",
            "supplementary_table_index": "outputs/supplementary_tables/supplementary_table_index.csv",
            "submission_readiness_dashboard": "outputs/submission_readiness_dashboard.json",
            "registry_snapshot": "outputs/cellcleanroom_registry_snapshot.json",
            "benchmark_tasks": "outputs/cellcleanroom_benchmark_tasks.csv",
            "task_split_manifest_index": "outputs/cellcleanroom_task_split_manifest_index.csv",
            "benchmark_release_bundle": "release/cellcleanroom_benchmark_v0_1",
            "manuscript_figure_1": "outputs/manuscript_figures/figure1_framework.svg",
            "manuscript_figure_2": "outputs/manuscript_figures/figure2_overlap_and_splits.svg",
            "manuscript_figure_3": "outputs/manuscript_figures/figure3_expression_and_priors.svg",
            "manuscript_figure_4": "outputs/manuscript_figures/figure4_model_family_matrix.svg",
            "manuscript_figure_5": "outputs/manuscript_figures/figure5_release_and_controls.svg",
            "manuscript_figure_6": "outputs/manuscript_figures/figure6_phase2_candidate_gate.svg",
            "metadata_audit_report": "docs/final_lightweight_result_report_2026_05_07.md",
            "model_vs_expression_report": "docs/model_vs_expression_probe_report_2026_05_07.md",
            "bootstrap_report": "docs/bootstrap_uncertainty_report_2026_05_07.md",
            "integrated_status_report": "docs/integrated_top_tier_status_2026_05_07.md",
            "current_top_tier_readiness": "docs/current_top_tier_readiness_2026_05_08.md",
            "morning_landing_report": "docs/morning_landing_report_2026_05_08.md",
            "overnight_autonomous_report": "docs/overnight_autonomous_report_2026_05_08.md",
            "literature_positioning": "docs/literature_positioning_2026_05_07.md",
            "submission_gap_report": "docs/submission_gap_and_next_experiments_2026_05_07.md",
            "tabula_sapiens_extension_report": "docs/tabula_sapiens_extension_report_2026_05_07.md",
            "uce_second_model_report": "docs/uce_second_model_report_2026_05_07.md",
            "geneformer_third_model_report": "docs/geneformer_third_model_report_2026_05_08.md",
            "benchmark_release_and_figures_report": "docs/benchmark_release_and_figures_2026_05_08.md",
            "nature_methods_manuscript_draft": "docs/nature_methods_manuscript_draft_2026_05_08.md",
            "phase2_expansion_gate_report": "docs/phase2_expansion_gate_report_2026_05_08.md",
            "api_schema_specification": "docs/api_schema_specification_2026_05_08.md",
            "methods_and_availability": "docs/methods_and_availability_2026_05_08.md",
            "reviewer_positioning_table": "docs/reviewer_positioning_table_2026_05_08.md",
            "results_narrative_draft": "docs/results_narrative_draft_2026_05_08.md",
            "data_sufficiency_and_expansion_plan": "docs/data_sufficiency_and_expansion_plan_2026_05_08.md",
            "external_adapter_report": "docs/external_benchmark_adapter_report_2026_05_08.md",
            "submission_readiness_dashboard_report": "docs/submission_readiness_dashboard_2026_05_08.md",
            "gse84133_pancreas_buffer_report": "docs/gse84133_pancreas_buffer_report_2026_05_08.md",
            "manuscript_main_text_draft": "docs/manuscript_main_text_draft_2026_05_08.md",
            "figure_legends": "docs/figure_legends_2026_05_08.md",
            "abstract_and_title_options": "docs/abstract_and_title_options_2026_05_08.md",
            "cover_letter_draft": "docs/cover_letter_draft_2026_05_08.md",
            "editorial_submission_package": "docs/editorial_submission_package_2026_05_08.md",
            "figure_logic_storyboard": "docs/figure_logic_storyboard_2026_05_08.md",
            "top_tier_figure_logic_lock": "docs/top_tier_figure_logic_lock_2026_05_08.md",
            "top_tier_manuscript_blueprint": "docs/top_tier_manuscript_blueprint_2026_05_08.md",
            "submission_manuscript_v1": "docs/submission_manuscript_v1_2026_05_08.md",
            "submission_manuscript_v2": "docs/submission_manuscript_v2_2026_05_11.md",
            "cover_letter_v2": "docs/cover_letter_v2_2026_06_09.md",
            "editor_facing_novelty_memo": "docs/editor_facing_novelty_memo_2026_06_09.md",
            "reviewer_response_playbook": "docs/reviewer_response_playbook_2026_06_09.md",
            "figure_polish_note": "docs/figure_polish_note_2026_06_09.md",
            "figures_only_pdf": "reports/cellcleanroom_figures_only_2026_05_08.pdf",
            "chinese_project_report_pdf": "reports/cellcleanroom_chinese_report_2026_05_08.pdf",
        },
        "exact_overlap_tasks": [
            {
                "name": "B-cell manually curated subtype",
                "risk_context": "exact overlap with scGPT cross-tissue immune corpus component",
                "h5ad": "outputs/scgpt_embedding_pilot/b_cell_stratified_donor_label_5000.h5ad",
                "scgpt_embeddings": "outputs/scgpt_embedding_pilot/b_cell_stratified_5000_scgpt_cp_m512.npy",
                "scgpt_probe": "outputs/scgpt_embedding_pilot/b_cell_stratified_5000_scgpt_cp_m512_linear_probe_manual_min250/embedding_linear_probe_summary.json",
                "geneformer_v1_input": "outputs/geneformer_third_model/b_cell_stratified_4552_geneformer_input.h5ad",
                "geneformer_v1_tokenized": "outputs/geneformer_third_model/b_cell_tokenized/b_cell_geneformer_v1.dataset",
                "geneformer_v1_embeddings": "outputs/geneformer_third_model/b_cell_stratified_4552_geneformer_v1.npy",
                "geneformer_v1_probe": "outputs/geneformer_third_model/b_cell_stratified_4552_geneformer_v1_linear_probe_manual/embedding_linear_probe_summary.json",
                "uce_33l_input": "outputs/uce_second_model/b_cell_stratified_5000_uce_input.h5ad",
                "uce_33l_embeddings": "outputs/uce_second_model/b_cell_stratified_4552_uce_33l.npy",
                "uce_33l_probe": "outputs/uce_second_model/b_cell_stratified_4552_uce_33l_linear_probe_manual/embedding_linear_probe_summary.json",
                "expression_probe": "outputs/scgpt_embedding_pilot/b_cell_stratified_5000_hvg1000_linear_probe_manual/h5ad_linear_probe_summary.json",
                "label_prior": "outputs/scgpt_embedding_pilot/b_cell_stratified_5000_label_prior_manual/label_prior_baseline_summary.json",
            },
            {
                "name": "Myeloid manually curated subtype",
                "risk_context": "exact overlap with scGPT cross-tissue immune corpus component",
                "h5ad": "outputs/scgpt_embedding_pilot/myeloid_stratified_donor_label_5000.h5ad",
                "scgpt_embeddings": "outputs/scgpt_embedding_pilot/myeloid_stratified_5000_scgpt_cp_m512.npy",
                "scgpt_probe": "outputs/scgpt_embedding_pilot/myeloid_stratified_5000_scgpt_cp_m512_linear_probe_manual_min250/embedding_linear_probe_summary.json",
                "geneformer_v1_input": "outputs/geneformer_third_model/myeloid_stratified_5000_geneformer_input.h5ad",
                "geneformer_v1_tokenized": "outputs/geneformer_third_model/myeloid_tokenized/myeloid_geneformer_v1.dataset",
                "geneformer_v1_embeddings": "outputs/geneformer_third_model/myeloid_stratified_5000_geneformer_v1.npy",
                "geneformer_v1_probe": "outputs/geneformer_third_model/myeloid_stratified_5000_geneformer_v1_linear_probe_manual/embedding_linear_probe_summary.json",
                "uce_33l_input": "outputs/uce_second_model/myeloid_stratified_5000_uce_input.h5ad",
                "uce_33l_embeddings": "outputs/uce_second_model/myeloid_stratified_5000_uce_33l.npy",
                "uce_33l_probe": "outputs/uce_second_model/myeloid_stratified_5000_uce_33l_linear_probe_manual/embedding_linear_probe_summary.json",
                "expression_probe": "outputs/scgpt_embedding_pilot/myeloid_stratified_5000_hvg1000_linear_probe_manual/h5ad_linear_probe_summary.json",
                "label_prior": "outputs/scgpt_embedding_pilot/myeloid_stratified_5000_label_prior_manual/label_prior_baseline_summary.json",
            },
            {
                "name": "T/innate manually curated subtype",
                "risk_context": "exact overlap with scGPT cross-tissue immune corpus component",
                "h5ad": "outputs/scgpt_embedding_pilot/t_innate_stratified_donor_label_5000.h5ad",
                "scgpt_embeddings": "outputs/scgpt_embedding_pilot/t_innate_stratified_5000_scgpt_cp_m512.npy",
                "scgpt_probe": "outputs/scgpt_embedding_pilot/t_innate_stratified_5000_scgpt_cp_m512_linear_probe_manual_min250/embedding_linear_probe_summary.json",
                "expression_probe": "outputs/scgpt_embedding_pilot/t_innate_stratified_5000_hvg1000_linear_probe_manual/h5ad_linear_probe_summary.json",
                "label_prior": "outputs/scgpt_embedding_pilot/t_innate_stratified_5000_label_prior_manual/label_prior_baseline_summary.json",
            },
            {
                "name": "Tabula Sapiens skin cell type",
                "risk_context": "exact overlap with scGPT Tabula Sapiens corpus component",
                "h5ad": "outputs/tabula_sapiens_extension/tabula_skin_stratified_tissue_label_5000.h5ad",
                "full_h5ad": "outputs/tabula_sapiens_extension/tabula_sapiens_skin.h5ad",
                "design_screen": "outputs/tabula_sapiens_extension/skin_design_screen/control_design_summary.json",
                "scgpt_embeddings": "outputs/tabula_sapiens_extension/tabula_skin_stratified_3153_scgpt_cp_m512.npy",
                "scgpt_probe": "outputs/tabula_sapiens_extension/tabula_skin_stratified_3153_scgpt_cp_m512_linear_probe_celltype/embedding_linear_probe_summary.json",
                "geneformer_v1_input": "outputs/geneformer_third_model/tabula_skin_stratified_3153_geneformer_input.h5ad",
                "geneformer_v1_tokenized": "outputs/geneformer_third_model/tabula_skin_tokenized/tabula_skin_geneformer_v1.dataset",
                "geneformer_v1_embeddings": "outputs/geneformer_third_model/tabula_skin_stratified_3153_geneformer_v1.npy",
                "geneformer_v1_probe": "outputs/geneformer_third_model/tabula_skin_stratified_3153_geneformer_v1_linear_probe_celltype/embedding_linear_probe_summary.json",
                "uce_4l_embeddings": "outputs/uce_second_model/tabula_skin_stratified_3153_uce.npy",
                "uce_4l_probe": "outputs/uce_second_model/tabula_skin_stratified_3153_uce_linear_probe_celltype/embedding_linear_probe_summary.json",
                "uce_33l_embeddings": "outputs/uce_second_model/tabula_skin_stratified_3153_uce_33l.npy",
                "uce_33l_probe": "outputs/uce_second_model/tabula_skin_stratified_3153_uce_33l_linear_probe_celltype/embedding_linear_probe_summary.json",
                "expression_probe": "outputs/tabula_sapiens_extension/skin_matched_3153_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
                "label_prior": "outputs/tabula_sapiens_extension/skin_matched_3153_label_prior_celltype/label_prior_baseline_summary.json",
            },
            {
                "name": "Tabula Sapiens endothelium warning task",
                "risk_context": "exact overlap with scGPT Tabula Sapiens corpus component; retained as label-prior warning, not model-positive evidence",
                "h5ad": "outputs/phase2_expansion/exact_tabula_endothelium/tabula_endothelium_stratified_tissue_label_6000.h5ad",
                "scgpt_probe": "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_scgpt_cp_m512_linear_probe_celltype/embedding_linear_probe_summary.json",
                "expression_probe": "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
                "label_prior": "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_label_prior_celltype/label_prior_baseline_summary.json",
            },
            {
                "name": "GSE84133 pancreas donor/sample-heldout buffer",
                "risk_context": "exact GEO overlap with curated Geneformer pancreas-overlap corpus note; retained as third-atlas buffer, not a flagship positive result",
                "h5ad": "outputs/gse84133_pilot/gse84133_human_pancreas.h5ad",
                "h5ad_summary": "outputs/gse84133_pilot/gse84133_human_pancreas_h5ad_summary.json",
                "expression_probe": "outputs/gse84133_pilot/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
                "label_prior": "outputs/gse84133_pilot/label_prior_celltype/label_prior_baseline_summary.json",
            },
        ],
        "low_risk_control": {
            "name": "Skin epithelial control",
            "risk_context": "screened low-risk CELLxGENE dataset without current possible/exact overlap call",
            "h5ad": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_tissue_label_5000.h5ad",
            "design_screen": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_design_screen/control_design_summary.json",
            "scgpt_embeddings": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_scgpt_cp_m512.npy",
            "scgpt_probe": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_scgpt_cp_m512_linear_probe/embedding_linear_probe_summary.json",
            "expression_probe": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
            "label_prior": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_5000_label_prior_celltype/label_prior_baseline_summary.json",
        },
        "secondary_low_risk_control": {
            "name": "Plasma/B-cell gastrointestinal secondary control",
            "risk_context": "screened low-risk control retained as expression-stable secondary task with disease-mix and label-prior caveats",
            "h5ad": "outputs/phase2_expansion/controls/plasma_b_lowrisk/plasma_b_lowrisk.h5ad",
            "expression_probe": "outputs/phase2_expansion/controls/plasma_b_lowrisk/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
            "label_prior": "outputs/phase2_expansion/controls/plasma_b_lowrisk/label_prior_celltype/label_prior_baseline_summary.json",
        },
        "rejected_controls": [
            {
                "name": "Neural",
                "reason": "major tissue groups include single-donor groups; label-prior tissue delta is large",
                "design_screen": "outputs/nonoverlap_control_candidates/neural_design_screen/control_design_summary.json",
            },
            {
                "name": "Healthy salivary gland",
                "reason": "minor tissue group is small and single-donor dominated",
                "design_screen": "outputs/nonoverlap_control_candidates/salivary_design_screen/control_design_summary.json",
            },
        ],
        "models": [
            {
                "name": "scGPT",
                "checkpoint": "outputs/scgpt_checkpoints/scGPT_CP",
                "checkpoint_source": "official scGPT continual-pretrained Google Drive folder",
                "embedding_wrapper": "cellcleanroom/scgpt_embed.py",
            },
            {
                "name": "UCE 4-layer",
                "checkpoint": "model_files/4layer_model.torch",
                "checkpoint_source": "UCE package default 4-layer model files",
                "embedding_wrapper": "uce-eval-single-anndata plus cellcleanroom/extract_obsm_embedding.py",
            },
            {
                "name": "UCE 33-layer",
                "checkpoint": "outputs/uce_second_model/33l_8ep_1024t_1280.torch",
                "checkpoint_source": "official UCE Figshare file 33l_8ep_1024t_1280.torch",
                "checkpoint_md5": "eed62d4fe51873c87bcf9660faa07707",
                "embedding_wrapper": "uce-eval-single-anndata plus cellcleanroom/extract_obsm_embedding.py",
            },
            {
                "name": "Geneformer V1 10M",
                "checkpoint": "external/Geneformer_V1_10M/Geneformer-V1-10M",
                "checkpoint_source": "official Geneformer Hugging Face model files",
                "embedding_wrapper": "official TranscriptomeTokenizer plus cellcleanroom/geneformer_cpu_embed.py",
            },
        ],
        "recommended_next_steps": [
            "Package the benchmark task registry and split manifests as a public resource.",
            "Optionally escalate Geneformer to V2 or larger checkpoints for reviewer-facing sensitivity analysis.",
            "Expand matched exact-overlap and screened low-risk controls.",
            "Treat Phase 2 endothelium as a label-prior warning task unless additional models show robust gain beyond simple baselines.",
            "Convert reports into a manuscript-style Results section.",
        ],
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote release manifest to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
