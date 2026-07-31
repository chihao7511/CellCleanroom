import unittest

from cellcleanroom.consequence_plan import build_consequence_candidates
from cellcleanroom.records import DatasetRecord


class ConsequencePlanTest(unittest.TestCase):
    def test_geo_exact_overlap_is_matrix_probe_ready(self):
        records = [
            DatasetRecord(
                record_id="ncbi_gds:1",
                source="NCBI GEO",
                dataset_name="Pancreas",
                title="Pancreas",
                geo_accession="GSE1",
            )
        ]
        calls = [
            {
                "benchmark": "ncbi_gds:1",
                "corpus": "corpus_geneformer",
                "risk": "exact",
                "score": "1.0",
                "matched_fields": "geo_accession",
                "notes": "",
            }
        ]

        candidates = build_consequence_candidates([], [], records, calls)

        self.assertEqual(candidates[0]["readiness"], "matrix_probe_ready")
        self.assertEqual(candidates[0]["exact_overlaps"], 1)


if __name__ == "__main__":
    unittest.main()
