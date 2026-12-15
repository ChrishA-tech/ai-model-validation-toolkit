"""Expanding-window backtest using revised FRED data and an explicit release lag."""

import csv
import json
from pathlib import Path

import numpy as np

from sources import macro


def backtest(raw):
    df = macro(raw)
    dates = df.observation_date.tolist()
    y = df.DRCCLACBS.to_numpy(float)
    start = dates.index("2020-01-01")
    if start < 30 or len(y) - start < 12:
        raise ValueError("Insufficient history")
    # At quarter t, assume t-2 is available. Earlier predictors use the same delay.
    x = np.column_stack(
        [np.ones(len(y) - 5), *[y[k : len(y) - 5 + k] for k in (3, 2, 1, 0)]]
    )
    rows = []
    for t in range(start, len(y)):
        last = t - 2
        coef = np.linalg.lstsq(x[: last - 4], y[5 : last + 1], rcond=None)[0]
        rows.append(
            {
                "target": dates[t],
                "cutoff": dates[last],
                "actual": y[t],
                "persistence": y[last],
                "linear": float(x[t - 5] @ coef),
            }
        )
    return rows


def summary(rows):
    return {
        key: float(np.mean([abs(r["actual"] - r[key]) for r in rows]))
        for key in ("persistence", "linear")
    }


if __name__ == "__main__":
    rows = backtest(Path("data/DRCCLACBS.csv").read_bytes())
    with open("reports/quarters.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary(rows)))
