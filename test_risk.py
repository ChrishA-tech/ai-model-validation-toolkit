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
for k in ["XGBoost", "CatBoost", "LightGBM", "Forest", "Logistic", "Isotonic", "Platt", "PyTorch"]:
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
