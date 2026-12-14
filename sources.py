"""Fetch bounded inputs. Never replace a validated file with an invalid response."""

import hashlib
import io
import os
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path("data")
UCI = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DRCCLACBS"
HASH = "b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871"
FIELDS = [
    "checking",
    "months",
    "history",
    "purpose",
    "amount",
    "savings",
    "employment",
    "installment",
    "status",
    "guarantor",
    "residence",
    "property",
    "age",
    "plans",
    "housing",
    "credits",
    "job",
    "dependents",
    "phone",
    "foreign",
    "label",
]


def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                raw = response.read(2000001)
            if not raw or len(raw) > 2000000:
                raise ValueError("Empty or oversized response")
            return raw
        except OSError as exc:
            if attempt == 2 or getattr(exc, "code", 500) in {400, 401, 403, 404}:
                raise RuntimeError(f"Cannot refresh {url}: {exc}") from exc
            time.sleep(2**attempt)


def credit(raw):
    if hashlib.sha256(raw).hexdigest() != HASH:
        raise ValueError("UCI checksum mismatch. Review source change before use.")
    frame = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None)
    if frame.shape != (1000, 21) or frame.isna().any().any():
        raise ValueError("Invalid credit schema")
    frame.columns = FIELDS
    if frame.label.value_counts().to_dict() != {1: 700, 2: 300}:
        raise ValueError("Unexpected credit labels")
    return frame


def macro(raw):
    frame = pd.read_csv(io.BytesIO(raw))
    if list(frame) != ["observation_date", "DRCCLACBS"] or len(frame) < 2:
        raise ValueError("Invalid FRED schema")
    dates = pd.to_datetime(frame.observation_date, errors="raise")
    if (
        dates.isna().any()
        or not dates.dt.is_quarter_start.all()
        or not dates.diff().iloc[1:].dt.days.between(89, 92).all()
    ):
        raise ValueError("Expected consecutive quarterly observations")
    if not frame.DRCCLACBS.between(0, 100).all():
        raise ValueError("Invalid delinquency rate")
    today = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if dates.iloc[-1] > today:
        raise ValueError("Future observation")
    return frame


def refresh():
    with zipfile.ZipFile(io.BytesIO(fetch(UCI))) as archive:
        if archive.getinfo("german.data").file_size > 200000:
            raise ValueError("Oversized UCI member")
        loans = archive.read("german.data")
    credit(loans)
    rates = fetch(FRED)
    macro(rates)
    DATA.mkdir(exist_ok=True)
    for name, raw in [("german.data", loans), ("fred.csv", rates)]:
        tmp = DATA / (name + ".part")
        tmp.write_bytes(raw)
        os.replace(tmp, DATA / name)
