import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression

import sources as s
import validate as v


class Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = s.credit((s.DATA / "german.data").read_bytes())
        cls.train, cls.test = v.split(frame)
        cls.model = v.fit(cls.train, LogisticRegression(max_iter=2000))
        cls.y = cls.test.label.eq(2).astype(int).to_numpy()
        cls.p = v.predict(cls.model, cls.test)

    def test_holdout(self):
        self.assertFalse(set(self.train.index) & set(self.test.index))
        self.assertEqual((len(self.y), int(self.y.sum())), (300, 90))
        self.assertTrue(
            set(v.NUM + v.CAT).isdisjoint({"age", "label", "status", "foreign"})
        )

    def test_checksum(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            s.credit(b"html error page")

    def test_live_contract(self):
        self.assertGreater(len(s.macro((s.DATA / "fred.csv").read_bytes())), 100)

    def test_invalid_observations(self):
        for row in ["2020-04-01,102", "2020-01-01,2", "2020-07-01,2", "2020-04-01,"]:
            with self.assertRaises(ValueError):
                s.macro(("observation_date,DRCCLACBS\n2020-01-01,1\n" + row).encode())

    @patch("sources.time.sleep")
    @patch("sources.urllib.request.urlopen", side_effect=TimeoutError)
    def test_bounded_retries(self, request, sleep):
        with self.assertRaises(RuntimeError):
            s.fetch(s.FRED)
        self.assertEqual(request.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_fail_closed(self):
        for col, val in [("amount", -1), ("months", np.nan), ("purpose", "unknown")]:
            with self.assertRaises(ValueError):
                v.predict(self.model, self.test.assign(**{col: val}))

    def test_logistic_regression(self):
        m = v.metrics(self.y, self.p)
        self.assertAlmostEqual(m["AUC"], 0.784, places=3)
        self.assertEqual(m["cost"], 155)
        self.assertLess(m["Brier"], 0.21)
        self.assertLess(m["ECE"], 0.05)
        self.assertEqual(sum(x["n"] for x in m["bins"]), 300)

    def test_perfect_calibration(self):
        y = np.array([0, 1, 0, 1])
        self.assertEqual(v.metrics(y, y.astype(float))["ECE"], 0)

    def test_cost_boundary(self):
        m = v.errors(np.array([0, 1]), np.array([1 / 6, 0.0]))
        self.assertEqual(m["cost"], 6)
        self.assertIsNone(v.errors(np.zeros(2), np.zeros(2))["FNR"])

    def test_shap(self):
        base, phi = v.linear_shap(self.model, self.train, self.test)
        np.testing.assert_allclose(
            base + phi.sum(axis=1), np.log(self.p / (1 - self.p)), atol=1e-10
        )

    def test_drift(self):
        self.assertEqual(v.psi(self.p, self.p), 0)
        self.assertGreater(v.psi(self.p, np.ones_like(self.p)), 0.2)
        with self.assertRaises(ValueError):
            v.psi(self.p, np.array([np.nan]))

    def test_stress_regression(self):
        after = v.predict(
            self.model,
            self.test.assign(
                amount=self.test.amount * 1.5, months=self.test.months + 12
            ),
        )
        self.assertEqual(int(((after >= v.CUT) != (self.p >= v.CUT)).sum()), 35)
