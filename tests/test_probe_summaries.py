import unittest

from cellcleanroom.adjust_probe_deltas import adjust_rows
from cellcleanroom.cli import main as cli_main
from cellcleanroom.create_benchmark_tasks import build_tasks
from cellcleanroom.external_adapter import adapt_external_benchmark
from cellcleanroom.export_task_split_manifests import random_assignment
from cellcleanroom.registry import summarize_external_adapter, summarize_phase2, summarize_tasks
from cellcleanroom.registry import validate_external_adapter_candidates, validate_release_bundle
from cellcleanroom.registry import validate_phase2_candidates, validate_tasks
from cellcleanroom.screen_control_design import score_asset
from cellcleanroom.summarize_phase2_expansion import decide_gate, existing_artifact_path


class ProbeSummaryTests(unittest.TestCase):
    def test_adjust_rows_subtracts_matching_prior(self):
        rows = [
            {
                "compartment": "myeloid",
                "label_field": "cell_type",
                "feature_layer": "label_prior",
                "probe": "majority_prior",
                "n_cells": "100",
                "random_minus_tissue_accuracy": "-0.02",
                "random_minus_donor_accuracy": "0.01",
                "random_accuracy": "0.2",
                "tissue_accuracy": "0.22",
                "path": "prior.json",
            },
            {
                "compartment": "myeloid",
                "label_field": "cell_type",
                "feature_layer": "scgpt_cp_embedding",
                "probe": "linear_probe",
                "n_cells": "100",
                "random_minus_tissue_accuracy": "0.05",
                "random_minus_donor_accuracy": "0.03",
                "random_accuracy": "0.5",
                "tissue_accuracy": "0.45",
                "path": "model.json",
            },
        ]

        adjusted = adjust_rows(rows)

        self.assertEqual(len(adjusted), 1)
        self.assertEqual(adjusted[0]["adjusted_random_minus_tissue_accuracy"], 0.07)
        self.assertEqual(adjusted[0]["adjusted_random_minus_donor_accuracy"], 0.02)

    def test_score_asset_rejects_single_tissue_controls(self):
        row = {
            "dataset_title": "Single tissue",
            "cell_count": "10000",
            "asset_filesize_mb": "50",
            "n_donors": "10",
            "n_tissues": "1",
            "n_cell_types": "8",
            "disease": "normal",
            "assays": "10x 3' v3",
        }

        scored = score_asset(row)

        self.assertEqual(scored["decision"], "reject_metadata_design")

    def test_build_tasks_includes_uce_layers_when_present(self):
        summary_csv = self.create_temp_csv(
            "compartment,feature_layer,random_accuracy,donor_accuracy,tissue_accuracy,"
            "random_minus_donor_accuracy,random_minus_tissue_accuracy,path\n"
            "tabula_sapiens_skin,uce_33l_embedding,0.81,0.74,0.76,0.07,0.05,uce.json\n"
        )
        adjusted_csv = self.create_temp_csv(
            "compartment,feature_layer,adjusted_random_minus_tissue_accuracy\n"
            "tabula_sapiens_skin,uce_33l_embedding,0.06\n"
        )

        tasks = build_tasks(summary_csv, adjusted_csv)
        tabula = next(task for task in tasks if task["compartment"] == "tabula_sapiens_skin")

        self.assertIn("uce_33l_embedding", tabula["metrics"])
        self.assertEqual(
            tabula["metrics"]["uce_33l_embedding"]["label_prior_adjusted_random_minus_tissue_accuracy"],
            0.06,
        )

    def create_temp_csv(self, text):
        import tempfile
        from pathlib import Path

        handle = tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", newline="")
        with handle:
            handle.write(text)
        return Path(handle.name)

    def test_random_assignment_is_deterministic(self):
        self.assertEqual(random_assignment(42, 3), random_assignment(42, 3))
        self.assertIn(random_assignment(42, 3), {"train", "test"})

    def test_hvg_selection_uses_training_cells_only(self):
        import numpy as np
        from scipy.sparse import csr_matrix

        from cellcleanroom import h5ad_sparse_linear_probe as probe

        matrix = csr_matrix(
            np.array(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [2.0, 0.0],
                    [0.0, 100.0],
                ]
            )
        )
        train_mask = np.array([True, True, True, False])

        selected = probe.select_top_variable_genes_from_training(matrix, train_mask, 1)

        self.assertEqual(selected.tolist(), [0])

    def test_label_prior_random_repeats_match_manifest_seed_semantics(self):
        import numpy as np

        from cellcleanroom import h5ad_label_prior_baseline as prior

        labels = np.array(["a", "a", "b", "b", "c"] * 30, dtype=object)
        results = prior.evaluate_random_repeats(labels, repeats=10)

        self.assertEqual(len(results), 10)
        self.assertEqual(results[0]["heldout_group"], "random-0")
        self.assertEqual(results[-1]["heldout_group"], "random-9")

    def test_cli_help_exits_cleanly(self):
        with self.assertRaises(SystemExit) as raised:
            cli_main(["--help"])

        self.assertEqual(raised.exception.code, 0)

    def test_registry_summarizes_tasks_and_phase2(self):
        tasks = [
            {
                "task_id": "exact_a",
                "risk_group": "exact_overlap",
                "dataset_family": "atlas",
                "compartment": "a",
                "label_field": "cell_type",
                "h5ad": "a.h5ad",
                "risk_evidence": "test",
                "metrics": {"scgpt_cp_embedding": {}, "hvg1000_expression": {}},
            },
            {
                "task_id": "control_b",
                "risk_group": "screened_low_risk",
                "dataset_family": "control",
                "compartment": "b",
                "label_field": "cell_type",
                "h5ad": "b.h5ad",
                "risk_evidence": "test",
                "metrics": {"hvg1000_expression": {}},
            },
        ]
        for task in tasks:
            for metric in task["metrics"].values():
                metric.update(
                    {
                        "random_accuracy": 0.8,
                        "donor_accuracy": 0.7,
                        "tissue_accuracy": 0.6,
                        "random_minus_tissue_accuracy": 0.2,
                        "source": "summary.json",
                    }
                )
        phase2 = [
            {
                "candidate_id": "a",
                "risk_group": "screened_low_risk",
                "family": "control",
                "gate": "retain_main_control",
                "design_decision": "usable_control_design",
                "design_path": "design.json",
                "label_prior_path": "prior.json",
                "hvg_path": "hvg.json",
            },
            {
                "candidate_id": "b",
                "risk_group": "exact_overlap",
                "family": "atlas",
                "gate": "reject_label_prior_shift",
                "design_decision": "usable_control_design",
                "design_path": "design.json",
                "label_prior_path": "prior.json",
                "hvg_path": "hvg.json",
            },
        ]

        task_summary = summarize_tasks(tasks)
        phase2_summary = summarize_phase2(phase2)

        self.assertEqual(task_summary["task_count"], 2)
        self.assertEqual(task_summary["feature_layer_counts"]["hvg1000_expression"], 2)
        self.assertEqual(phase2_summary["gate_counts"]["reject_label_prior_shift"], 1)
        self.assertIn("a", phase2_summary["retained_or_backup_candidates"])
        self.assertTrue(validate_tasks(tasks)["valid"])
        self.assertTrue(validate_phase2_candidates(phase2)["valid"])

    def test_registry_validation_flags_bad_task(self):
        result = validate_tasks(
            [
                {
                    "task_id": "bad",
                    "risk_group": "mystery",
                    "dataset_family": "atlas",
                    "metrics": {},
                }
            ]
        )

        self.assertFalse(result["valid"])
        self.assertGreaterEqual(result["error_count"], 1)

    def test_phase2_warning_label_is_derived_from_observed_signal(self):
        gate = decide_gate(
            "retain_warning",
            "usable_control_design",
            label_delta=0.01,
            hvg_delta=0.17,
            max_donor_fraction=0.3,
        )

        self.assertEqual(gate, "retain_exact_overlap_expression_warning")

    def test_phase2_prespecified_retain_does_not_override_design_failure(self):
        gate = decide_gate(
            "retain",
            "reject_or_manual_review",
            label_delta=0.01,
            hvg_delta=0.01,
            max_donor_fraction=0.3,
        )

        self.assertEqual(gate, "reject_design_confounding")

    def test_phase2_does_not_declare_a_missing_artifact_path(self):
        from pathlib import Path

        missing = Path("this/path/does/not/exist.json")

        self.assertEqual(existing_artifact_path(str(missing)), "")

    def test_supplementary_contract_uses_current_registry_and_bootstrap_terms(self):
        from cellcleanroom.build_supplementary_tables import TABLES

        tables = {item["table_id"]: item for item in TABLES}
        self.assertEqual(
            tables["Supplementary_Table_2"]["source"],
            "outputs/cross_portal_preanalysis_skip/study_clean_split.csv",
        )
        self.assertNotIn("clean calls", tables["Supplementary_Table_1"]["description"])
        self.assertNotIn("posterior", tables["Supplementary_Table_6"]["description"])

    def test_release_contract_uses_current_registry_sources(self):
        from cellcleanroom.build_benchmark_release import CORE_FILES, RISK_CALLS_SOURCE

        self.assertEqual(
            CORE_FILES["data/target_vs_corpus_calls.csv"],
            "outputs/cross_portal_preanalysis_skip/target_vs_corpus_calls.csv",
        )
        self.assertEqual(
            CORE_FILES["data/study_clean_split.csv"],
            "outputs/cross_portal_preanalysis_skip/study_clean_split.csv",
        )
        self.assertEqual(RISK_CALLS_SOURCE, CORE_FILES["data/target_vs_corpus_calls.csv"])

    def test_validate_release_bundle_detects_valid_bundle(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [
                "README.md",
                "TASK_CARDS.md",
                "data/cellcleanroom_benchmark_tasks.csv",
                "data/phase2_candidate_gate_summary.csv",
                "data/target_vs_corpus_calls.csv",
                "data/study_clean_split.csv",
                "supplementary_tables/supplementary_table_index.csv",
            ]
            for rel_path in files:
                path = root / rel_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("ok\n", encoding="utf-8")
            (root / "MANIFEST.json").write_text(
                json.dumps({"files": [{"path": rel_path} for rel_path in files]}),
                encoding="utf-8",
            )

            result = validate_release_bundle(root)

        self.assertTrue(result["valid"])

    def test_external_adapter_detects_exact_and_unknown(self):
        import tempfile
        from pathlib import Path

        benchmark_csv = self.create_temp_csv(
            "task_id,benchmark_name,doi,organism,tissue,label_field\n"
            "tabula_demo,Tabula Sapiens demo,10.1126/science.abl4896,Homo sapiens,skin,cell_type\n"
            "sparse_demo,Sparse demo,,Homo sapiens,brain,cell_type\n"
        )
        corpus_csv = self.create_temp_csv(
            "record_id,source,dataset_name,role,training_disclosure,doi,organism,tissue,title\n"
            "corpus_tabula,scGPT,Tabula Sapiens,corpus,partial,10.1126/science.abl4896,Homo sapiens,multiple,Tabula Sapiens\n"
            "corpus_summary,Model,Summary corpus,corpus,summary,,Homo sapiens,multiple,Large public corpus\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = adapt_external_benchmark(benchmark_csv, corpus_csv, Path(tmp))

        best = {row["record_id"]: row["best_risk"] for row in result["candidate_rows"]}
        self.assertEqual(best["tabula_demo"], "exact")
        self.assertEqual(best["sparse_demo"], "unknown")
        self.assertTrue(validate_external_adapter_candidates(result["candidate_rows"])["valid"])
        external_summary = summarize_external_adapter(result["candidate_rows"], result["summary"])
        self.assertEqual(external_summary["best_risk_counts"]["exact"], 1)


if __name__ == "__main__":
    unittest.main()
