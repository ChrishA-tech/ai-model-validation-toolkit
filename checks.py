"""Fail-closed data and monitoring checks for the validation pipeline.

Every check either returns measured facts or raises ValueError with a
plain reason. Nothing here silently repairs bad input.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def schema(frame, columns):
    """Exact column contract. Order matters for training and serving."""
    if list(frame.columns) != list(columns):
        raise ValueError(
            f"Schema change: expected {list(columns)}, got {list(frame.columns)}"
        )
    if frame.empty:
        raise ValueError("Empty frame")
    return {"columns": len(columns), "rows": len(frame)}


def missing_corrupt(frame):
    """Count missing and non-finite cells. Any positive count fails."""
    numeric = frame.select_dtypes(include=[np.number])
    missing = int(frame.isna().sum().sum())
    corrupt = int((~np.isfinite(numeric.to_numpy(dtype=float))).sum())
    if missing or corrupt:
        raise ValueError(f"Missing cells {missing}, non-finite cells {corrupt}")
    return {"missing": missing, "non_finite": corrupt}


def duplicates(frame):
    """Repeated predictor profiles. Reported, never dropped silently."""
    repeated = int(frame.duplicated().sum())
    return {"repeated_rows": repeated, "unique_rows": len(frame) - repeated}


def imbalance(y):
    """Minority share of the target. Extreme imbalance fails closed."""
    y = np.asarray(y)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Target must contain both classes 0 and 1")
    minority = float(min(y.mean(), 1 - y.mean()))
    if minority < 0.01:
        raise ValueError(f"Class imbalance too extreme: minority share {minority:.4f}")
    return {"positive_rate": float(y.mean()), "minority_share": minority}


def leakage(train_hashes, test_hashes):
    """Identical predictor profiles must not straddle a split."""
    overlap = len(set(train_hashes) & set(test_hashes))
    if overlap:
        raise ValueError(f"Leakage: {overlap} profiles appear in train and test")
    return {"profile_overlap": overlap}


def unseen_categories(train, current, columns):
    """Categories at scoring time that training never saw."""
    report = {}
    for col in columns:
        extra = sorted(set(current[col].unique()) - set(train[col].unique()))
        report[col] = [str(v) for v in extra]
    total = sum(len(v) for v in report.values())
    if total:
        raise ValueError(f"Unseen categories: {report}")
    return {"unseen_total": total, "by_column": report}


def degradation(baseline, current, auc_floor=0.70, auc_drop=0.03):
    """Performance degradation flags against a recorded baseline."""
    flags = []
    if current["auc"] < auc_floor:
        flags.append(f"AUC {current['auc']:.4f} below floor {auc_floor}")
    if baseline["auc"] - current["auc"] > auc_drop:
        flags.append(
            f"AUC drop {baseline['auc'] - current['auc']:.4f} exceeds {auc_drop}"
        )
    return flags


def calibration_deterioration(baseline, current, ece_ceiling=0.05, ece_rise=0.02):
    """Calibration deterioration flags against a recorded baseline."""
    flags = []
    if current["ece"] > ece_ceiling:
        flags.append(f"ECE {current['ece']:.4f} above ceiling {ece_ceiling}")
    if current["ece"] - baseline["ece"] > ece_rise:
        flags.append(
            f"ECE rise {current['ece'] - baseline['ece']:.4f} exceeds {ece_rise}"
        )
    if current["brier"] > baseline["brier"] + 0.01:
        flags.append(
            f"Brier rise {current['brier'] - baseline['brier']:.4f} exceeds 0.01"
        )
    return flags


def artefact(path, expected_sha256):
    """Invalid or replaced artefacts fail before anything reads them."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256.strip():
        raise ValueError(f"Artefact checksum mismatch for {path}")
    return {"path": str(path), "sha256": digest, "bytes": len(raw)}


def serving_contract(features, expected):
    """Training and serving must agree on feature names and order."""
    if list(features) != list(expected):
        raise ValueError(
            f"Training-serving mismatch: {list(features)} vs {list(expected)}"
        )
    return {"features": len(expected), "contract_ok": True}
