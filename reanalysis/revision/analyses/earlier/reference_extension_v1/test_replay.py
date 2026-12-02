import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from run_transfer import metrics, paired_contrast, normalize
from independent_verify import evaluate, compare
import independent_verify
from inspect_sources import sha


class ReplayTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'cell_id': ['a', 'b', 'c', 'd'],
            'donor_id': ['1', '1', '1', '2'], 'batch_id': ['x', 'x', 'x', 'y'],
            'y_true': ['A', 'A', 'B', 'B'], 'y_pred': ['A', 'B', 'A', 'B']})

    def test_independent_metrics_and_estimands(self):
        f = self.frame()
        observed = evaluate(f, ['A', 'B'])
        compare(observed, metrics(f, ['A', 'B']))
        self.assertAlmostEqual(observed['donor_equal_accuracy'], 2 / 3)
        self.assertAlmostEqual(observed['pooled_cell_accuracy'], 1 / 2)
        self.assertAlmostEqual(observed['macro_f1'], 1 / 2)

    def test_duplicate_identity_rejected_even_with_same_label(self):
        frame = self.frame()
        frame.loc[1, 'cell_id'] = frame.loc[0, 'cell_id']
        with self.assertRaises(ValueError):
            evaluate(frame, ['A', 'B'])

    def test_missing_identity_rejected(self):
        frame = self.frame()
        frame.loc[0, 'donor_id'] = None
        with self.assertRaises(ValueError):
            evaluate(frame, ['A', 'B'])

    def test_unknown_predicted_label_rejected(self):
        frame = self.frame()
        frame.loc[0, 'y_pred'] = 'C'
        with self.assertRaises(ValueError):
            evaluate(frame, ['A', 'B'])

    def test_conflicting_query_masks_rejected(self):
        with self.assertRaises(ValueError):
            paired_contrast(self.frame(), self.frame().iloc[::-1])

    def test_conditional_interval_requires_six_batches(self):
        paired = paired_contrast(self.frame(), self.frame())
        self.assertEqual(paired['difference'], 0)
        self.assertIsNone(paired['ci95'])

    def test_batch_cluster_bootstrap_repeated_donors(self):
        frames = []
        for index in range(6):
            frame = self.frame()
            frame.cell_id += str(index)
            frame.donor_id += str(index)
            frame.batch_id = str(index)
            frames.append(frame)
        left = pd.concat(frames, ignore_index=True)
        right = left.copy()
        right.y_pred = right.y_true
        result = paired_contrast(left, right)
        self.assertAlmostEqual(result['difference'], -1 / 3)
        np.testing.assert_allclose(result['ci95'], [-1 / 3, -1 / 3], atol=1e-12)

    def test_normalization_requires_raw_counts(self):
        with self.assertRaises(ValueError):
            normalize(sparse.csr_matrix([[0, 0], [1, 2]]))
        with self.assertRaises(ValueError):
            normalize(sparse.csr_matrix([[1.1, 2]]))
        with self.assertRaises(ValueError):
            normalize(sparse.csr_matrix([[-1, 2]]))
        observed = normalize(sparse.csr_matrix([[1, 1]])).toarray()
        np.testing.assert_allclose(observed, [[np.log1p(5000), np.log1p(5000)]])

    def test_numerical_mismatch_fails(self):
        with self.assertRaises(ValueError):
            compare({'value': 0.2}, {'value': 0.21})

    def test_full_gzip_replay_synthetic_only(self):
        owner = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix='synthetic_replay_', dir=owner) as temporary:
            root = Path(temporary)
            (root / 'frozen').mkdir()
            (root / 'panels').mkdir()
            result = root / 'results/exact_native_3000'
            result.mkdir(parents=True)
            labels = ['A', 'B']
            config = root / 'frozen/FROZEN_PROTOCOL.json'
            query = self.frame()[['cell_id', 'donor_id', 'batch_id', 'y_true']].rename(columns={'y_true': 'evaluation_label'})
            query['eligible'] = True
            query.to_csv(root / 'frozen/exact_query_24000.csv.gz', index=False)
            config.write_text(json.dumps({'labels': {'exact': labels}, 'outputs': {
                'exact_query_24000.csv.gz': sha(root / 'frozen/exact_query_24000.csv.gz')}}))
            arms = {}
            for key in ['aida_v2', 'onek1k']:
                frame = self.frame()
                frame.to_csv(result / (key + '_predictions.csv.gz'), index=False)
                query.to_csv(root / 'panels' / f'exact_native_{key}_3000.csv.gz', index=False)
                arms[key] = metrics(frame, labels)
                arms[key]['training_majority_label'] = 'A'
                majority = frame.copy()
                majority.y_pred = 'A'
                arms[key]['majority_baseline'] = metrics(majority, labels)
            summary = {'query_pool': 24000, 'eligible_query_cells': 4, 'arms': arms,
                       'contrast': paired_contrast(self.frame(), self.frame())}
            (result / 'summary.json').write_text(json.dumps(summary))
            (root / 'panels/COMPLETE.json').write_text(json.dumps({'panels': [
                {'manifest': p.name, 'sha256': sha(p)} for p in (root / 'panels').glob('*.csv.gz')]}))
            (result / 'COMPLETE.json').write_text(json.dumps({'frozen_protocol_sha256': sha(config),
                'panels_complete_sha256': sha(root / 'panels/COMPLETE.json'),
                'outputs': {p.name: sha(p) for p in result.iterdir() if p.is_file()}}))
            with patch.object(independent_verify, 'ROOT', root):
                independent_verify.replay(result)
            receipt = json.loads((result / 'INDEPENDENT_REPLAY.json').read_text())
            self.assertEqual(receipt['status'], 'PASS_NUMERICAL_REPLAY_ONLY')


if __name__ == '__main__':
    unittest.main()
