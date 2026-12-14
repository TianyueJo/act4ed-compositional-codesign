"""Numerical regression checks against measured, frozen course-project evidence."""
from pathlib import Path
import unittest

from skill_codesign.cli import (
    check_sources, reproduce_e1, reproduce_close, reproduce_pooled,
    verify_confirmation, verify_prospective,
)

DATA = Path(__file__).resolve().parents[1] / 'data'


class RecordedResultTests(unittest.TestCase):
    def test_exported_evidence_integrity(self):
        self.assertGreater(check_sources(DATA), 100)

    def test_pair_held_out_predictions_match_frozen_arrays(self):
        rows = reproduce_e1(DATA)
        expected = {(7000, 'M0'): .1053,
                    (7000, 'K1'): .0436,
                    (7001, 'M0'): .0927,
                    (7001, 'K1'): .0416}
        # Exact arrays are checked inside the reproduction function; rounded
        # expectations here also guard against confusing grid and 9-query MAE.
        for row in rows:
            self.assertAlmostEqual(row['grid_mae'], expected[(row['seed'], row['model'])], places=4)
            self.assertEqual(row['grid_points'], 400)
            self.assertEqual(row['separate_queries'], 9)

    def test_close_frozen_selection_and_empirical_validation_ranking(self):
        rows = reproduce_close(DATA)
        self.assertEqual(sum(r['matches_validation_best'] for r in rows if r['model'] == 'nativeK1'), 3)
        self.assertEqual(sum(r['matches_validation_best'] for r in rows if r['model'] == 'chainK1'), 6)
        self.assertTrue(all(r['retrospective'] for r in rows))

    def test_pooled_predictions_and_missing_routes_are_preserved(self):
        result = reproduce_pooled(DATA)
        self.assertEqual(result['predicted_combinations'], 49)
        self.assertEqual(result['measured_TRAIN_combinations'], 31)
        self.assertTrue(result['refitted_same_empirical_TRAIN_pools'])
        self.assertEqual(result['status_counts'], dict(SCORED=21, ABSTAIN=29, UNSCORABLE=4))

    def test_all_frozen_prospective_labels_and_raw_counts(self):
        results = verify_prospective(DATA)
        self.assertEqual(results['7000']['subjects'], 12)
        self.assertEqual(results['7001']['subjects'], 11)

    def test_confirmation_keeps_negative_primary_decision(self):
        result = verify_confirmation(DATA)
        self.assertFalse(result['crossing_confirmed'])
        self.assertEqual([(r['preferred_count'], r['other_count']) for r in result['primary']], [(36, 28), (68, 59)])
        self.assertTrue(all(r['stored_Holm_p'] > .05 for r in result['primary']))


if __name__ == '__main__':
    unittest.main()
