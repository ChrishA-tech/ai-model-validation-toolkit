import hashlib
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Credit validation evidence", version="2.0.0")


def read():
    try:
        raw = Path("reports/risk.json").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != Path("reports/risk.sha256").read_text().strip()
        ):
            raise ValueError("Checksum mismatch")
        data = json.loads(raw)
        if sum(data["sizes"]) != 30000 or len(data["metrics"]) != 8:
            raise ValueError("Bad evidence")
        if not data["checks"]["serving_contract"]["contract_ok"]:
            raise ValueError("Training-serving contract failed")
        return data
    except (OSError, ValueError, TypeError, KeyError):
        logging.getLogger(__name__).exception("Evidence unavailable")
        raise HTTPException(
            503, "Validation evidence unavailable. Rebuild with risk.py."
        ) from None


@app.get("/api/health")
def health():
    read()
    return {"status": "ok", "version": "2.0.0", "evidence": "verified"}


@app.get("/api/review")
def review():
    return read()


@app.get("/api/threshold")
def threshold(percent: int = Query(30, ge=5, le=90)):
    return read()["thresholds"][str(percent)]


@app.get("/report.pdf")
def pdf():
    read()
    file = Path("reports/validation.pdf")
    if not file.is_file():
        raise HTTPException(503, "Rebuild report")
    return FileResponse(file, filename="validation.pdf")


app.mount("/", StaticFiles(directory="web/public", html=True))
