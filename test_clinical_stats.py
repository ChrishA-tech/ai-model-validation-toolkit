import unittest

import numpy as np

from clinical_stats import SYNTHETIC_LABEL, generate_synthetic_trial, summarise_trial, validate_trial_frame


class ClinicalStatsTests(unittest.TestCase):
    def test_deterministic_synthetic_summary(self):
        summary = summarise_trial(generate_synthetic_trial(seed=7))
        self.assertEqual(summary.label, SYNTHETIC_LABEL)
        self.assertEqual(summary.randomised, 240)
        self.assertEqual(summary.completed + summary.missing_week12, 240)
        self.assertLess(summary.mean_change_difference, 0)
        self.assertLess(summary.ci_low, summary.mean_change_difference)
        self.assertGreater(summary.ci_high, summary.mean_change_difference)
        self.assertEqual(set(summary.baseline_by_arm), {"control", "treatment"})
        self.assertEqual(set(summary.adverse_events_by_arm), {"control", "treatment"})

    def test_duplicate_participant_rejected(self):
        frame = generate_synthetic_trial(n_per_arm=10)
        frame.loc[1, "participant_id"] = frame.loc[0, "participant_id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_trial_frame(frame)

    def test_incomplete_with_outcome_rejected(self):
        frame = generate_synthetic_trial(n_per_arm=10)
        frame.loc[0, "completed"] = False
        frame.loc[0, "week12_score"] = 42.0
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_trial_frame(frame)

    def test_missing_baseline_rejected(self):
        frame = generate_synthetic_trial(n_per_arm=10)
        frame.loc[0, "baseline_score"] = np.nan
        with self.assertRaisesRegex(ValueError, "baseline"):
            validate_trial_frame(frame)


if __name__ == "__main__":
    unittest.main()
