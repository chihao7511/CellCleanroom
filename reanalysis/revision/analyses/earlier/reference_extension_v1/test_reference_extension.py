import unittest

import numpy as np
import pandas as pd

from reference_design import donor_reason, label_reason, allocate, native_ids, coarse_label
from prepare_panels import bounded_transport as transport


class DesignTests(unittest.TestCase):
    def test_compound_ids_not_split_or_repaired(self):
        self.assertEqual(donor_reason('onek1k', '870_871'), 'AUTHOR_CONDITIONAL_ID_UNRESOLVED')
        self.assertEqual(donor_reason('onek1k', '966_967'), 'AUTHOR_EXCLUDED')
        self.assertEqual(donor_reason('onek1k', '88_88'), 'AUTHOR_EXCLUDED')
        self.assertEqual(donor_reason('onek1k', '691_692'), 'UNEQUAL_COMPOUND_UNRESOLVED')
        self.assertEqual(donor_reason('onek1k', '98_98'), '')
        self.assertEqual(donor_reason('onek1k', 'other'), 'UNRECOGNIZED_DONOR_FORMAT')

    def test_controls_and_missing_donors(self):
        self.assertEqual(donor_reason('aida_v2', 'LONZA3038016'), 'SHARED_CONTROL')
        self.assertEqual(donor_reason('aida_v2', 'SG_HEL_H141'), 'AUTHOR_MEDICATION_EXCLUSION')
        self.assertEqual(donor_reason('aida_v2', None), 'MISSING_DONOR')

    def test_uncertain_annotations_are_not_guessed(self):
        self.assertEqual(label_reason('aida_v2', {'Annotation_Level4': 'flagged_CD8_naive'}), 'FLAGGED_AUTHOR_LABEL')
        self.assertEqual(label_reason('onek1k', {'predicted.celltype.l2': 'Doublet'}), 'AUTHOR_DOUBLET')
        self.assertEqual(label_reason('hiha', {'AIFI_L3': 'GZMK+ memory CD4 Treg'}), 'NATIVE_ONTOLOGY_SUBTYPE_CONFLICT')

    def test_no_string_fallback_or_multiroot_guess(self):
        graph = {'a': {'root1', 'root2'}, 'b': {'root1'}}
        self.assertEqual(coarse_label('a', graph, ['root1', 'root2']), 'UNKNOWN')
        self.assertEqual(coarse_label('b', graph, ['root1', 'root2']), 'root1')
        self.assertEqual(coarse_label('unknown', graph, ['root1']), 'UNKNOWN')

    def test_fixed_size_and_nested_allocation(self):
        a = allocate(np.array([0.2, 0.3, 0.5]), 12)
        self.assertEqual(a.sum(), 12)
        np.testing.assert_array_equal(a, [2, 4, 6])
        self.assertTrue((a + allocate(np.array([0.2, 0.3, 0.5]), 12) >= a).all())

    def test_transport_matches_rows_columns_capacity(self):
        cap = np.array([[10, 3], [2, 10]])
        q = transport(cap, 5, np.array([5, 5]))
        np.testing.assert_array_equal(q.sum(axis=0), [5, 5])
        np.testing.assert_array_equal(q.sum(axis=1), [5, 5])
        self.assertTrue((q <= cap).all())

    def test_infeasible_transport_fails_not_downsizes(self):
        with self.assertRaises(ValueError):
            transport(np.array([[5, 0], [5, 0]]), 5, np.array([5, 5]))

    def test_native_selection_is_order_invariant_nested(self):
        f = pd.DataFrame({'donor_id': ['d'] * 8}, index=[str(i) for i in range(8)])
        a = native_ids(f, ['d'], 4, 'salt')
        self.assertEqual(a, native_ids(f.iloc[::-1], ['d'], 4, 'salt'))
        self.assertEqual(a[:2], native_ids(f, ['d'], 2, 'salt'))
        with self.assertRaises(ValueError):
            native_ids(pd.concat([f, f.iloc[:1]]), ['d'], 4, 'salt')

    def test_incremental_matching_is_nested(self):
        used = np.zeros((2, 2), dtype=int)
        capacity = np.array([[10, 10], [10, 10]])
        for target in [np.array([3, 3]), np.array([3, 3]), np.array([6, 6])]:
            previous = used.copy()
            used += transport(capacity - used, int(target.sum() // 2), target)
            self.assertTrue((used >= previous).all())
        np.testing.assert_array_equal(used.sum(0), [12, 12])
        np.testing.assert_array_equal(used.sum(1), [12, 12])


if __name__ == '__main__':
    unittest.main()
