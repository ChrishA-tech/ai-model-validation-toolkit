import unittest
from pathlib import Path

import monitor
import temporal


class ForwardChecks(unittest.TestCase):
    def setUp(self):
        self.raw = Path("data/DRCCLACBS.csv").read_bytes()
        self.rows = temporal.backtest(self.raw)

    def test_delayed_inputs(self):
        for row in self.rows:
            year, month, _ = map(int, row["target"].split("-"))
            y, m, _ = map(int, row["cutoff"].split("-"))
            self.assertEqual((year - y) * 12 + month - m, 6)

    def test_future_mutation(self):
        raw = self.raw.decode().splitlines()
        raw[-2] = raw[-2].split(",")[0] + ",50"
        changed = temporal.backtest("\n".join(raw).encode())
        for a, b in zip(self.rows, changed):
            self.assertEqual(a["linear"], b["linear"])
            self.assertEqual(a["persistence"], b["persistence"])

    def test_reference_period(self):
        period = [row for row in self.rows if row["target"] <= "2026-07-01"]
        self.assertEqual(len(period), 27)
        self.assertAlmostEqual(temporal.summary(period)["linear"], 0.177893, places=5)

    def test_probe_rejects_sign_in(self):
        for name in ["", "app.js", "risk.json", "validation.pdf"]:
            with self.assertRaises(ValueError):
                monitor.verify(name, b"<title>Sign in required</title>")
