"""Reproducible clinical-trial statistical programming demonstration.

All records generated here are synthetic demo data. This module does not use
real patient data, does not claim Stata, SAS or R production experience, and is
not a substitute for a validated statistical analysis plan or CDISC delivery.
It demonstrates the transferable programming controls behind trial tables:
schema validation, analysis populations, baseline summaries, adverse-event
summaries, missing-data reporting and a treatment-effect estimate with a
confidence interval.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

SYNTHETIC_LABEL = "SYNTHETIC DEMO DATA - not real patient data"
REQUIRED_COLUMNS = [
    "participant_id", "arm", "age", "sex", "baseline_score",
    "week12_score", "adverse_event", "completed",
]


@dataclass(frozen=True)
class TrialSummary:
    label: str
    randomised: int
    completed: int
    missing_week12: int
    baseline_by_arm: dict[str, dict[str, float]]
    adverse_events_by_arm: dict[str, dict[str, float]]
    mean_change_difference: float
    ci_low: float
    ci_high: float


def generate_synthetic_trial(seed: int = 7, n_per_arm: int = 120) -> pd.DataFrame:
    """Generate a deterministic two-arm synthetic trial dataset."""
    if n_per_arm < 10:
        raise ValueError("n_per_arm must be at least 10")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    pid = 1
    for arm, effect, ae_rate in (("control", -2.0, 0.12), ("treatment", -5.0, 0.16)):
        for _ in range(n_per_arm):
            baseline = float(np.clip(rng.normal(50, 10), 15, 85))
            completed = bool(rng.random() > 0.08)
            week12 = baseline + effect + float(rng.normal(0, 6)) if completed else np.nan
            rows.append({
                "participant_id": f"SYN-{pid:04d}",
                "arm": arm,
                "age": int(np.clip(rng.normal(58, 11), 18, 90)),
                "sex": str(rng.choice(["female", "male"])),
                "baseline_score": round(baseline, 2),
                "week12_score": round(float(week12), 2) if completed else np.nan,
                "adverse_event": bool(rng.random() < ae_rate),
                "completed": completed,
            })
            pid += 1
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def validate_trial_frame(frame: pd.DataFrame) -> None:
    """Fail closed on schema, duplicate, arm and range defects."""
    if list(frame.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"expected columns {REQUIRED_COLUMNS}, got {list(frame.columns)}")
    if frame["participant_id"].duplicated().any():
        raise ValueError("duplicate participant_id values")
    if set(frame["arm"].unique()) != {"control", "treatment"}:
        raise ValueError("arms must be exactly control and treatment")
    if not frame["age"].between(18, 110).all():
        raise ValueError("age outside 18 to 110")
    if frame["baseline_score"].isna().any():
        raise ValueError("baseline_score must not be missing")
    incomplete_with_outcome = (~frame["completed"]) & frame["week12_score"].notna()
    if incomplete_with_outcome.any():
        raise ValueError("incomplete participants must not have week12_score")


def summarise_trial(frame: pd.DataFrame) -> TrialSummary:
    """Build TLF-style summaries with explicit missing-data handling."""
    validate_trial_frame(frame)
    baseline: dict[str, dict[str, float]] = {}
    adverse: dict[str, dict[str, float]] = {}
    changes: dict[str, np.ndarray] = {}
    for arm, group in frame.groupby("arm"):
        baseline[str(arm)] = {
            "n": float(len(group)),
            "age_mean": float(group["age"].mean()),
            "age_sd": float(group["age"].std(ddof=1)),
            "baseline_mean": float(group["baseline_score"].mean()),
            "baseline_sd": float(group["baseline_score"].std(ddof=1)),
            "female_pct": float((group["sex"] == "female").mean() * 100),
        }
        adverse[str(arm)] = {
            "n": float(len(group)),
            "events": float(group["adverse_event"].sum()),
            "event_pct": float(group["adverse_event"].mean() * 100),
        }
        complete = group[group["completed"]]
        changes[str(arm)] = (complete["week12_score"] - complete["baseline_score"]).to_numpy(dtype=float)
    treatment, control = changes["treatment"], changes["control"]
    difference = float(treatment.mean() - control.mean())
    se = math.sqrt(treatment.var(ddof=1) / len(treatment) + control.var(ddof=1) / len(control))
    return TrialSummary(
        label=SYNTHETIC_LABEL,
        randomised=int(len(frame)),
        completed=int(frame["completed"].sum()),
        missing_week12=int(frame["week12_score"].isna().sum()),
        baseline_by_arm=baseline,
        adverse_events_by_arm=adverse,
        mean_change_difference=difference,
        ci_low=difference - 1.96 * se,
        ci_high=difference + 1.96 * se,
    )


if __name__ == "__main__":
    summary = summarise_trial(generate_synthetic_trial())
    print(summary.label)
    print(f"randomised={summary.randomised} completed={summary.completed} missing_week12={summary.missing_week12}")
    print(
        "mean change difference treatment-control="
        f"{summary.mean_change_difference:.2f} "
        f"(95% CI {summary.ci_low:.2f} to {summary.ci_high:.2f})"
    )
