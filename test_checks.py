import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import checks
import risk
import sources


class Checks(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"a": [1.0, 2.0, 2.0], "b": [3.0, 4.0, 4.0]})

    def test_schema_ok(self):
        self.assertEqual(checks.schema(self.frame, ["a", "b"])["rows"], 3)

    def test_schema_renamed_column_fails(self):
        with self.assertRaises(ValueError):
            checks.schema(self.frame, ["a", "c"])

    def test_schema_reordered_columns_fail(self):
        with self.assertRaises(ValueError):
            checks.schema(self.frame, ["b", "a"])

    def test_schema_empty_fails(self):
        with self.assertRaises(ValueError):
            checks.schema(self.frame.iloc[0:0], ["a", "b"])

    def test_missing_cell_fails(self):
        bad = self.frame.copy()
        bad.loc[0, "a"] = np.nan
        with self.assertRaises(ValueError):
            checks.missing_corrupt(bad)

    def test_infinite_cell_fails(self):
        bad = self.frame.copy()
        bad.loc[0, "a"] = np.inf
        with self.assertRaises(ValueError):
            checks.missing_corrupt(bad)

    def test_clean_frame_passes(self):
        self.assertEqual(checks.missing_corrupt(self.frame)["missing"], 0)

    def test_duplicates_counted(self):
        self.assertEqual(checks.duplicates(self.frame)["repeated_rows"], 1)

    def test_imbalance_reported(self):
        result = checks.imbalance(np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(result["positive_rate"], 0.25)

    def test_imbalance_single_class_fails(self):
        with self.assertRaises(ValueError):
            checks.imbalance(np.zeros(10, dtype=int))

    def test_imbalance_extreme_fails(self):
        with self.assertRaises(ValueError):
            checks.imbalance(np.array([0] * 999 + [1]))

    def test_leakage_overlap_fails(self):
        with self.assertRaises(ValueError):
            checks.leakage([1, 2, 3], [3, 4])

    def test_leakage_clean_passes(self):
        self.assertEqual(checks.leakage([1, 2], [3, 4])["profile_overlap"], 0)

    def test_unseen_category_fails(self):
        train = pd.DataFrame({"code": ["A11", "A12"]})
        current = pd.DataFrame({"code": ["A11", "A99"]})
        with self.assertRaises(ValueError):
            checks.unseen_categories(train, current, ["code"])

    def test_seen_categories_pass(self):
        train = pd.DataFrame({"code": ["A11", "A12"]})
        current = pd.DataFrame({"code": ["A12"]})
        self.assertEqual(
            checks.unseen_categories(train, current, ["code"])["unseen_total"], 0
        )

    def test_degradation_floor_flag(self):
        flags = checks.degradation({"auc": 0.80}, {"auc": 0.65})
        self.assertTrue(any("floor" in f for f in flags))

    def test_degradation_drop_flag(self):
        flags = checks.degradation({"auc": 0.80}, {"auc": 0.75})
        self.assertTrue(any("drop" in f for f in flags))

    def test_degradation_clean(self):
        self.assertEqual(checks.degradation({"auc": 0.80}, {"auc": 0.79}), [])

    def test_calibration_ceiling_flag(self):
        base = {"ece": 0.01, "brier": 0.14}
        flags = checks.calibration_deterioration(base, {"ece": 0.09, "brier": 0.14})
        self.assertTrue(any("ceiling" in f for f in flags))

    def test_calibration_rise_flag(self):
        base = {"ece": 0.01, "brier": 0.14}
        flags = checks.calibration_deterioration(base, {"ece": 0.04, "brier": 0.14})
        self.assertTrue(any("rise" in f for f in flags))

    def test_calibration_brier_flag(self):
        base = {"ece": 0.01, "brier": 0.14}
        flags = checks.calibration_deterioration(base, {"ece": 0.01, "brier": 0.17})
        self.assertTrue(any("Brier" in f for f in flags))

    def test_calibration_clean(self):
        base = {"ece": 0.01, "brier": 0.14}
        self.assertEqual(checks.calibration_deterioration(base, dict(base)), [])

    def test_artefact_ok(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.bin"
            path.write_bytes(b"weights")
            digest = hashlib.sha256(b"weights").hexdigest()
            self.assertEqual(checks.artefact(path, digest)["bytes"], 7)

    def test_artefact_tampered_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.bin"
            path.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                checks.artefact(path, hashlib.sha256(b"weights").hexdigest())

    def test_serving_contract_ok(self):
        self.assertTrue(checks.serving_contract(["a", "b"], ["a", "b"])["contract_ok"])

    def test_serving_contract_order_fails(self):
        with self.assertRaises(ValueError):
            checks.serving_contract(["b", "a"], ["a", "b"])

    def test_fetch_timeout_retries_then_raises(self):
        with (
            patch("sources.urllib.request.urlopen", side_effect=TimeoutError("slow")),
            patch("sources.time.sleep"),
        ):
            with self.assertRaises(RuntimeError):
                sources.fetch("https://example.invalid/data.csv")

    def test_fetch_http_error_fails_fast(self):
        import urllib.error

        error = urllib.error.HTTPError("https://x", 404, "missing", None, None)
        with patch("sources.urllib.request.urlopen", side_effect=error):
            with self.assertRaises(RuntimeError):
                sources.fetch("https://example.invalid/data.csv")


class TemporalAndTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.sex = risk.load()
        cls.tr, cls.ca, cls.te = risk.split(cls.x, cls.y)

    def test_temporal_split_sizes(self):
        result = risk.temporal(self.x, self.y)
        self.assertEqual(result["train_n"] + result["test_n"], 30000)

    def test_temporal_scores_valid(self):
        result = risk.temporal(self.x, self.y)
        self.assertTrue(0.5 < result["xgboost"]["auc"] < 1)
        self.assertTrue(0.5 < result["logistic"]["auc"] < 1)

    def test_bootstrap_interval_ordered(self):
        rng = np.random.default_rng(1)
        y = (rng.random(500) < 0.3).astype(int)
        a = np.clip(y * 0.3 + rng.random(500) * 0.5, 0, 1)
        b = np.clip(y * 0.5 + rng.random(500) * 0.5, 0, 1)
        low, high = risk.bootstrap(y, a, b, replicates=100)
        self.assertLessEqual(low, high)

    def test_torch_scores_valid(self):
        scores = risk.torch_scores(self.x, self.y, self.tr[:4000], self.te[:500])
        self.assertEqual(len(scores), 500)
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())


if __name__ == "__main__":
    unittest.main()
