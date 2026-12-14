"""Offline validation by default. No lending API or borrower decisions."""

import argparse
import hashlib
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import sources

NUM = ["months", "amount", "installment", "credits"]
CAT = ["checking", "history", "purpose", "savings", "employment", "plans"]
CUT = 1 / 6
SEED = 217


def split(frame):
    return train_test_split(
        frame, test_size=0.3, random_state=SEED, stratify=frame.label
    )


def fit(train, model):
    transform = ColumnTransformer(
        [
            ("continuous", StandardScaler(), NUM),
            ("codes", OneHotEncoder(handle_unknown="error", sparse_output=False), CAT),
        ],
        verbose_feature_names_out=False,
    )
    return make_pipeline(transform, model).fit(
        train[NUM + CAT], train.label.eq(2).astype(int)
    )


def predict(model, frame):
    if (
        frame.empty
        or frame[NUM + CAT].isna().any().any()
        or not (frame[NUM] > 0).all().all()
    ):
        raise ValueError("Missing, empty or nonpositive predictor")
    p = model.predict_proba(frame[NUM + CAT])[:, 1]
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid predictions")
    return p


def errors(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= CUT, labels=[0, 1]).ravel().tolist()
    return {
        "n": len(y),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost": 5 * fn + fp,
        "FNR": fn / (fn + tp) if fn + tp else None,
        "FPR": fp / (tn + fp) if tn + fp else None,
    }


def metrics(y, p):
    bins = np.minimum((p * 5).astype(int), 4)
    calibration = []
    for i in range(5):
        mask = bins == i
        if mask.any():
            calibration.append(
                {
                    "lower": i / 5,
                    "n": int(mask.sum()),
                    "mean": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                }
            )
    ece = sum(b["n"] * abs(b["mean"] - b["observed"]) for b in calibration) / len(y)
    return dict(
        AUC=roc_auc_score(y, p),
        AP=average_precision_score(y, p),
        Brier=brier_score_loss(y, p),
        logloss=log_loss(y, p),
        ECE=ece,
        bins=calibration,
        **errors(y, p),
    )


def interval(y, a, b):
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(1000):
        i = rng.integers(len(y), size=len(y))
        if np.unique(y[i]).size == 2:
            samples.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    if len(samples) < 950:
        raise ValueError("Insufficient valid bootstrap replicates")
    return np.quantile(samples, [0.025, 0.975]).tolist()


def psi(ref, current):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        raise ValueError("No usable reference bins")
    edges[0], edges[-1] = -np.inf, np.inf

    def freq(x):
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid PSI sample")
        counts = np.histogram(x, edges)[0] + 0.5
        return counts / counts.sum()

    a, b = freq(ref), freq(current)
    return float(((b - a) * np.log(b / a)).sum())


def linear_shap(model, train, test):
    # Exact interventional Shapley values for an additive linear logit.
    proc, clf = model.steps[0][1], model.steps[1][1]
    background = proc.transform(train).mean(axis=0)
    base = float(clf.intercept_[0] + background @ clf.coef_[0])
    values = (proc.transform(test) - background) * clf.coef_[0]
    np.testing.assert_allclose(
        base + values.sum(axis=1), model.decision_function(test), atol=1e-10
    )
    return base, pd.DataFrame(values, columns=proc.get_feature_names_out())


def run(out):
    raw = (sources.DATA / "german.data").read_bytes()
    rates = (sources.DATA / "fred.csv").read_bytes()
    frame, series = sources.credit(raw), sources.macro(rates)
    train, test = split(frame)
    y = test.label.eq(2).astype(int).to_numpy()
    primary = fit(train, LogisticRegression(max_iter=2000))
    challenger = fit(
        train,
        RandomForestClassifier(n_estimators=350, min_samples_leaf=8, random_state=SEED),
    )
    a, b = predict(primary, test), predict(challenger, test)
    m, c = metrics(y, a), metrics(y, b)
    low, high = interval(y, a, b)
    base, values = linear_shap(primary, train, test)
    values.insert(0, "source_line", test.index + 1)
    values.to_csv(out / "shap.csv", index=False)
    drivers = values.drop(columns="source_line").abs().mean().nlargest(6)
    stress = test.copy()
    stress["amount"] *= 1.5
    stress["months"] += 12
    stressed = predict(primary, stress)
    ref = predict(primary, train)
    drift = psi(ref, a)
    shock = psi(a, stressed)
    flips = int(((a >= CUT) != (stressed >= CUT)).sum())
    rows = pd.DataFrame(
        {
            "source_line": test.index + 1,
            "bad": y,
            "logistic": a,
            "forest": b,
            "stressed": stressed,
            "error": np.select(
                [(a >= CUT) & (y == 0), (a < CUT) & (y == 1)],
                ["FP", "FN"],
                default="correct",
            ),
        }
    )
    rows.to_csv(out / "predictions.csv", index=False)
    groups = {}
    for key, mask in {
        "age < 30": test.age < 30,
        "age >= 30": test.age >= 30,
        "term <= 24": test.months <= 24,
        "term > 24": test.months > 24,
    }.items():
        groups[key] = errors(y[mask], a[mask])
    latest = series.iloc[-1]
    change = latest.DRCCLACBS - series.DRCCLACBS.iloc[-2]
    flags = [
        name
        for name, flag in [
            ("weak discrimination", m["AUC"] < 0.7),
            ("calibration gap", m["ECE"] > 0.05),
            ("score shift", drift >= 0.2),
            ("stress sensitivity", flips / len(y) > 0.1),
            ("Brier no better than prevalence", m["Brier"] >= 0.21),
        ]
        if flag
    ]
    result = {
        "logistic": m,
        "forest": c,
        "forest_minus_logistic_auc_ci": [low, high],
        "shap_base": base,
        "score_psi": drift,
        "stress_psi": shock,
        "flips": flips,
        "groups": groups,
        "warnings": flags,
        "seed": SEED,
        "threshold": CUT,
        "fred_sha256": hashlib.sha256(rates).hexdigest(),
        "uci_sha256": sources.HASH,
        "fred_date": latest.observation_date,
        "fred_rate": latest.DRCCLACBS,
    }
    (out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    report = f"""# Credit model validation

**Research only · No approval for lending**
Review flags - {", ".join(flags) or "none under illustrative thresholds"}.

UCI Statlog German Credit · 700 development / 300 held out · seed {SEED} · {y.sum()} bad labels in test.
The target is the historical bad-credit class. No default horizon is available.

## Benchmark

| Model | ROC AUC | Average precision | Brier ↓ | Log loss ↓ | ECE ↓ | FP | FN | Cost ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for name, r in [("Logistic", m), ("Random forest", c)]:
        report += f"| {name} | {r['AUC']:.3f} | {r['AP']:.3f} | {r['Brier']:.3f} | {r['logloss']:.3f} | {r['ECE']:.3f} | {r['FP']} | {r['FN']} | {r['cost']} |\n"
    report += f"""
Forest minus logistic AUC = {c["AUC"] - m["AUC"]:+.3f}. Paired percentile 95% interval [{low:.3f}, {high:.3f}] from 1,000 test resamples, conditional on fitted models.
{"The interval includes zero. There is no clear winner by AUC." if low <= 0 <= high else "The interval excludes zero on this split. Replicate externally before selection."}

UCI assigns five cost units to a missed bad case and one to a false alarm.
The implied cutoff is 1/6 for calibrated probabilities. Flagging everyone costs 210 and flagging nobody costs 450.
A constant 30% risk score has Brier 0.210 and average precision 0.300.

## Logistic error analysis

False alarms contribute {m["FP"]} units and misses contribute {5 * m["FN"]} units.
Review the {"false alarms" if m["FP"] > 5 * m["FN"] else "misses"} first by total cost.
See [held-out scores](predictions.csv) for each error and its source line.

| Slice | n | False alarms | Misses | FPR | FNR |
|---|---:|---:|---:|---:|---:|
"""
    for key, g in groups.items():
        report += f"| {key} | {g['n']} | {g['FP']} | {g['FN']} | {g['FPR']:.1%} | {g['FNR']:.1%} |\n"
    report += """
Age is audit-only. Slices overlap across dimensions and small denominators make gaps uncertain. These checks cannot establish fairness.

## Reliability

| Bin lower bound | n | Predicted | Observed |
|---|---:|---:|---:|
"""
    for x in m["bins"]:
        report += (
            f"| {x['lower']:.0%} | {x['n']} | {x['mean']:.2%} | {x['observed']:.2%} |\n"
        )
    worst = max(m["bins"], key=lambda x: abs(x["mean"] - x["observed"]))
    report += f"""
Largest absolute bin gap = {abs(worst["mean"] - worst["observed"]):.1%} (n={worst["n"]}). ECE uses five equal-width bins. Fit any recalibration on separate development folds.

## Exact linear SHAP

Mean background log-odds {base:.3f}. Largest mean absolute contributions across held-out cases, in log-odds:

"""
    report += "".join(f"- {key} - {v:.3f}\n" for key, v in drivers.items())
    report += f"""
[Local explanations](shap.csv) reconstruct all 300 logits. Interventional SHAP ignores feature dependence and cannot imply causality.

## Stability and robustness

Train-to-test score PSI {drift:.3f}. This random split checks sampling stability only.
Increasing amounts by 50% and terms by 12 months changes mean score from {a.mean():.1%} to {stressed.mean():.1%}.
{flips}/300 classifications change. Baseline-to-stress score PSI {shock:.3f}.
The shock is synthetic and may create implausible loans. Outcomes under stress are unknown.

## External monitor

[Federal Reserve via FRED](https://fred.stlouisfed.org/series/DRCCLACBS) · US commercial bank credit card delinquency · quarter starting {latest.observation_date} · {latest.DRCCLACBS:.2f}% ({change:+.2f} percentage points quarter over quarter).
This lagged, revisable US series is context only. It never enters German model training or drift tests.

## Limits and next decision

The sample is small, historical and geographically narrow. Original UCI code meanings have known issues.
Excluded demographic fields can still have proxies. No temporal ordering, independent replication, realized losses or live borrower outcomes are available.
Require contemporary out-of-time validation, proxy and adverse-impact review, approved thresholds and independent governance before operational use.
"""
    (out / "REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    try:
        if args.refresh:
            sources.refresh()
        with tempfile.TemporaryDirectory(dir=".") as temp:
            run(Path(temp))
            Path("reports").mkdir(exist_ok=True)
            for file in Path(temp).iterdir():
                file.replace(Path("reports") / file.name)
    except Exception:
        logging.getLogger(__name__).exception(
            "Validation failed. Check input snapshots and logs before using reports."
        )
        raise SystemExit(1)
