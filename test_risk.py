import itertools
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import risk
from api import app, read

client = TestClient(app)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read()
        cls.x, cls.y, cls.sex = risk.load()

    def test_partition(self):
        a, b, c = risk.split(self.x, self.y)
        self.assertEqual([len(a), len(b), len(c)], self.r["sizes"])
        self.assertEqual(len(set(np.concatenate([a, b, c]))), 30000)
        hashes = pd.util.hash_pandas_object(self.x, index=False)
        for i, j in [(a, b), (a, c), (b, c)]:
            self.assertFalse(set(hashes.iloc[i]) & set(hashes.iloc[j]))

    def test_features(self):
        self.assertFalse(
            set(self.x)
            & {
                "ID",
                "SEX",
                "AGE",
                "MARRIAGE",
                "EDUCATION",
                "default payment next month",
            }
        )

    def test_bad_checksum(self):
        with (
            patch("api.Path.read_bytes", return_value=b"tampered"),
            self.assertLogs("api", "ERROR"),
        ):
            self.assertEqual(client.get("/api/review").status_code, 503)

    def test_invalid_archive(self):
        with (
            patch("risk.Path.read_bytes", return_value=b"bad"),
            self.assertRaises(ValueError),
        ):
            risk.archive(350)

    def test_fred(self):
        self.assertEqual(risk.monitor(False), self.r["fred"])

    def test_south(self):
        self.assertAlmostEqual(risk.south()["auc"], self.r["south"]["auc"], places=4)

    def test_shift(self):
        self.assertEqual(
            sum(risk.shift(self.x.LIMIT_BAL, self.x.LIMIT_BAL).values()), 0
        )

    def test_fairness(self):
        a, b = self.r["groups"].values()
        self.assertAlmostEqual(b["low"] / a["low"], self.r["ratio"])
        self.assertEqual(a["n"] + b["n"], self.r["sizes"][2])

    def test_threshold_monotonic(self):
        rows = list(self.r["thresholds"].values())
        for a, b in itertools.pairwise(rows):
            self.assertLessEqual(a["fn"], b["fn"])
            self.assertGreaterEqual(a["fp"], b["fp"])

    def test_delong_ties(self):
        y = np.array([1, 1, 0, 0])
        a = np.array([1, 1, 0, 1])
        self.assertEqual(risk.delong(y, a, a), [0, 0, 0, 1])
        self.assertEqual(risk.delong(y, a, 1 - a)[0], 0.5)

    def test_perfect(self):
        y = np.array([1, 1, 0, 0])
        m = risk.assess(y, y)
        self.assertEqual((m["auc"], m["ece"], m["ks"]), (1, 0, 1))

    def test_input_guards(self):
        for x, y in [
            (self.x.assign(label=self.y), self.y),
            (self.x.assign(LIMIT_BAL=-1), self.y),
            (self.x, np.zeros_like(self.y)),
            (self.x, self.y[:-1]),
        ]:
            with self.assertRaises(ValueError):
                risk.split(x, y)

    def test_evidence_regression(self):
        self.assertAlmostEqual(self.r["metrics"]["XGBoost"]["auc"], 0.7761, places=3)
        self.assertEqual(self.r["thresholds"]["30"]["fn"], 661)

    def test_tensorflow_checks(self):
        tf = self.r["tensorflow_checks"]
        self.assertAlmostEqual(
            tf["calibration"]["ece"], self.r["metrics"]["TensorFlow"]["ece"]
        )
        self.assertEqual(
            sum(n for _, _, n in tf["calibration"]["bins"]), self.r["sizes"][2]
        )
        self.assertGreaterEqual(tf["score_drift_train_to_test"]["psi"], 0)
        groups = tf["fairness"]["groups"]
        self.assertEqual(groups["Male"]["n"] + groups["Female"]["n"], self.r["sizes"][2])
        self.assertAlmostEqual(
            groups["Female"]["low"] / groups["Male"]["low"],
            tf["fairness"]["disparate_impact_ratio"],
        )

    def test_tensorflow_reproducible(self):
        tr, ca, te = risk.split(self.x, self.y)
        small_tr, small_te = tr[:2000], te[:500]
        first = risk.tensorflow_scores(self.x, self.y, small_tr, small_te, epochs=2)
        second = risk.tensorflow_scores(self.x, self.y, small_tr, small_te, epochs=2)
        self.assertTrue(np.allclose(first, second, atol=1e-6))
        self.assertTrue(np.isfinite(first).all())

    def test_tensorflow_invalid_input(self):
        tr, ca, te = risk.split(self.x, self.y)
        bad = self.x.copy()
        bad.iloc[tr[0], 0] = np.inf
        with self.assertRaises(ValueError):
            risk.tensorflow_scores(bad, self.y, tr[:100], te[:10], epochs=1)

    def test_tensorflow_missing(self):
        tr, ca, te = risk.split(self.x, self.y)
        with patch.object(
            risk, "_load_tensorflow", side_effect=RuntimeError("unavailable")
        ):
            with self.assertRaises(RuntimeError):
                risk.tensorflow_scores(self.x, self.y, tr[:100], te[:10], epochs=1)

    def test_tensorflow_invalid_weights(self):
        with self.assertRaises(ValueError):
            risk._validate_weights([np.array([np.nan])])
        with self.assertRaises(ValueError):
            risk._validate_weights([])

    def test_repeated_splits_evidence(self):
        rep = self.r["repeated_splits"]
        self.assertEqual(rep["repeats"], 10)
        self.assertEqual(rep["profile_overlap_max"], 0)
        self.assertEqual(rep["failures"], [])
        for name in ["Logistic", "XGBoost", "CatBoost", "LightGBM"]:
            auc = rep["models"][name]["auc"]
            self.assertEqual(auc["n"], 10)
            self.assertLessEqual(auc["ci95"][0], auc["mean"])
            self.assertLessEqual(auc["mean"], auc["ci95"][1])
        gain = rep["auc_gain_xgboost_minus_logistic"]
        self.assertGreater(gain["ci95"][0], 0)

    def test_repeated_split_failure_reported(self):
        class Broken:
            def fit(self, x, y):
                raise RuntimeError("boom")

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                return Broken()
            return risk.XGBClassifier(
                random_state=217, n_estimators=10, n_jobs=1, max_depth=4
            )

        factories = {
            "Logistic": lambda: risk.make_pipeline(
                risk.StandardScaler(), risk.LogisticRegression(max_iter=1000)
            ),
            "XGBoost": flaky,
        }
        rep = risk.repeated_splits(self.x, self.y, repeats=5, factories=factories)
        self.assertEqual(len(rep["failures"]), 1)
        self.assertEqual(rep["failures"][0]["model"], "XGBoost")
        self.assertEqual(rep["models"]["XGBoost"]["auc"]["n"], 4)
        self.assertEqual(rep["profile_overlap_max"], 0)


def attach(name, check):
    def test(self):
        check(self)

    setattr(Evidence, "test_" + name, test)


def case(self, i):
    row = self.r["cases"][i]
    logit = row["base"] + sum(row["values"].values())
    self.assertAlmostEqual(1 / (1 + np.exp(-logit)), row["score"], places=5)


def metric(self, k):
    m = self.r["metrics"][k]
    self.assertTrue(0.5 < m["auc"] < 1)
    self.assertAlmostEqual(m["gini"], 2 * m["auc"] - 1)
    self.assertEqual(sum(n for _, _, n in m["bins"]), self.r["sizes"][2])
    self.assertLess(m["brier"], self.r["observed"] * (1 - self.r["observed"]))


def invalid(self, p):
    with self.assertRaises(ValueError):
        risk.assess(np.array([0, 1]), np.array(p))


for i in range(20):
    attach(f"case_{i}", lambda self, i=i: case(self, i))
for k in ["XGBoost", "CatBoost", "LightGBM", "Forest", "Logistic", "Isotonic", "Platt", "PyTorch", "TensorFlow"]:
    attach(k, lambda self, k=k: metric(self, k))
for i, p in enumerate([[1], [0, -0.1], [0, 1.1], [0, np.nan], [np.inf, 0]]):
    attach(f"invalid_{i}", lambda self, p=p: invalid(self, p))
for i, url in enumerate(
    [
        "/",
        "/style.css",
        "/app.js",
        "/report.pdf",
        "/api/review",
        "/api/threshold?percent=5",
        "/api/threshold?percent=90",
        "/api/threshold?percent=91",
        "/api/threshold?percent=4",
        "/api/threshold?percent=abc",
        "/data/350.zip",
    ]
):
    expected = 200 if i < 7 else 422 if i < 10 else 404
    attach(
        f"endpoint_{i}",
        lambda self, url=url, expected=expected: self.assertEqual(
            client.get(url).status_code, expected
        ),
    )
