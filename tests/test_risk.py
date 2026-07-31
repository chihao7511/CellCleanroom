import unittest

from cellcleanroom.records import DatasetRecord
from cellcleanroom.risk import compare_records
from cellcleanroom.graph import build_genealogy_graph
from cellcleanroom.split import assign_clean_split, split_summary


class RiskTest(unittest.TestCase):
    def test_exact_match_by_geo_accession(self):
        left = DatasetRecord(
            record_id="a",
            source="bench",
            dataset_name="A",
            geo_accession="GSE1",
        )
        right = DatasetRecord(
            record_id="b",
            source="corpus",
            dataset_name="B",
            geo_accession="GSE1",
        )

        call = compare_records(left, right)

        self.assertEqual(call.risk, "exact")
        self.assertEqual(call.score, 1.0)
        self.assertIn("geo_accession", call.matched_fields)

    def test_sparse_unknown_not_clean(self):
        left = DatasetRecord(record_id="a", source="bench", dataset_name="brain", tissue="brain")
        right = DatasetRecord(record_id="b", source="corpus", dataset_name="brain corpus")

        call = compare_records(left, right)

        self.assertIn(call.risk, {"unknown", "possible"})

    def test_limited_corpus_disclosure_is_unknown(self):
        left = DatasetRecord(
            record_id="a",
            source="bench",
            dataset_name="PBMC benchmark",
            tissue="blood",
            assay="10x",
            title="PBMC benchmark",
        )
        right = DatasetRecord(
            record_id="b",
            source="corpus",
            dataset_name="Large public corpus",
            role="corpus",
            training_disclosure="summary",
            tissue="multiple",
            assay="10x",
            title="Large public corpus",
        )

        call = compare_records(left, right)

        self.assertEqual(call.risk, "unknown")

    def test_generic_metadata_only_is_not_possible(self):
        left = DatasetRecord(
            record_id="a",
            source="bench",
            dataset_name="A",
            tissue="blood",
            disease="normal",
            assay="10x",
            organism="homo sapiens",
            year="2024",
            title="Unrelated blood benchmark",
        )
        right = DatasetRecord(
            record_id="b",
            source="corpus",
            dataset_name="B",
            role="corpus",
            training_disclosure="complete",
            tissue="blood",
            disease="normal",
            assay="10x",
            organism="homo sapiens",
            year="2024",
            title="Different public corpus",
        )

        call = compare_records(left, right)

        self.assertEqual(call.risk, "clean")


if __name__ == "__main__":
    unittest.main()


class GraphTest(unittest.TestCase):
    def test_graph_contains_identifier_nodes(self):
        record = DatasetRecord(
            record_id="a",
            source="bench",
            dataset_name="A",
            role="benchmark",
            geo_accession="GSE1",
        )

        nodes, edges = build_genealogy_graph([record])

        self.assertTrue(any(node.node_id == "geo_accession:gse1" for node in nodes))
        self.assertTrue(any(edge.edge_type == "has_identifier" for edge in edges))


class SplitTest(unittest.TestCase):
    def test_balanced_split_has_train_and_test_when_possible(self):
        records = [
            DatasetRecord(record_id=f"r{i}", source="x", dataset_name=f"r{i}", doi=f"10.fake/{i}")
            for i in range(5)
        ]

        assignments = assign_clean_split(records, isolation_level="study", test_fraction=0.2)
        summary = split_summary(records, assignments, "study")

        self.assertGreater(summary["record_counts"].get("train", 0), 0)
        self.assertGreater(summary["record_counts"].get("test", 0), 0)
