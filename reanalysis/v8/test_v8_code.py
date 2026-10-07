"""Standard-library tests for the portable scoring boundary."""
import json
import tempfile
import unittest
from pathlib import Path

import v8_code_reproduce as score


class ScoreTests(unittest.TestCase):
    def records(self):
        return [dict(split='tissue_heldout', group='g', cell_id=str(i), true_label=y,
                     prediction=p, majority_prediction='A', eligible_closed_set=e)
                for i, (y, p, e) in enumerate([('A','A','1'), ('A','A','1'),
                                               ('B','A','1'), ('X','X','0')])]

    def test_eligible_macro_prior_and_all_test(self):
        r = score.score_fold(self.records())
        self.assertEqual(r, dict(n_test=4, n_evaluated=3, accuracy=2/3, macro_recall=0.5,
                                prior_accuracy=2/3, prior_macro_recall=0.5, all_test_accuracy=0.75))

    def test_duplicate_cells_fail(self):
        r = self.records()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            score.score_fold(r + r[:1])

    def test_empty_eligibility_fails_without_imputation(self):
        r = self.records()
        for row in r:
            row['eligible_closed_set'] = '0'
        with self.assertRaisesRegex(ValueError, 'NONESTIMABLE'):
            score.score_fold(r)

    def test_malformed_eligibility_fails(self):
        r = self.records()
        r[0]['eligible_closed_set'] = 'True'
        with self.assertRaises(ValueError):
            score.score_fold(r)

    def test_duplicate_table_and_json_keys_fail(self):
        with self.assertRaises(ValueError):
            score.keyed([{'a':'x'}, {'a':'x'}], ['a'])
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=score.unique_object)
        with self.assertRaises(ValueError):
            score.read_csv(b'a,a\nx,x\n')

    def test_nan_and_changed_direction_fail(self):
        for new, old in [(float('nan'), '0'), (1.0, 'nan'), (True, 'False')]:
            with self.assertRaises(ValueError):
                score.compare([{'id':'a','v':new}], [{'id':'a','v':old}], ['id'])

    def test_changed_missing_extra_inputs_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'data').mkdir()
            file = root/'data/a.csv'
            file.write_bytes(b'a\nx\n')
            contract = {'inputs': {'data/a.csv': score.sha(file.read_bytes())}}
            score.check_inputs(root, contract)
            file.write_bytes(b'a\ny\n')
            with self.assertRaisesRegex(ValueError, 'Changed'):
                score.check_inputs(root, contract)
            file.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing'):
                score.check_inputs(root, contract)
            file.write_bytes(b'a\nx\n')
            (root/'data/extra.csv').write_bytes(b'a\nx\n')
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                score.check_inputs(root, contract)

    def test_unsafe_paths_fail(self):
        for path in ('../a', '/a', 'data/../a', 'data\\a'):
            with self.assertRaises(ValueError):
                score.relative(Path('.'), path)

    def test_negative_and_near_zero_effects_preserved(self):
        values = [('random_cell', .5, .5000001), ('donor_heldout', .5, .4),
                  ('tissue_heldout', .4, .4)]
        summaries = [dict(task='t', method='counts', split=s, accuracy=a, prior_accuracy=p,
                          macro_recall=a, prior_macro_recall=p) for s,a,p in values]
        effects, matched = score.effects_from(summaries, [{'task':'t','method':'counts'}])
        self.assertLess(effects[0]['adjusted_gap_pp'], 0)
        self.assertTrue(effects[0]['prior_adjustment_reverses_direction'])
        self.assertEqual(matched, [])


if __name__ == '__main__':
    unittest.main()
