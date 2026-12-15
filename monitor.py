"""Anonymous external smoke probe. No authentication or applicant data."""

import datetime as dt
import json
import time
import urllib.request
from hashlib import sha256
from pathlib import Path

SITE = "https://credit-validation-desk-chrish.royalbuttercup16.chatgpt.site/"


def verify(name, body):
    if name.startswith("figures/"):
        if not body.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid figure")
        return
    if name == "risk.json":
        if sha256(body).hexdigest() != Path("reports/risk.sha256").read_text().strip():
            raise ValueError("Unexpected model snapshot")
    elif name in ("validation.pdf", "study.pdf") and not body.startswith(b"%PDF"):
        raise ValueError("Invalid PDF")
    elif name not in ("validation.pdf", "study.pdf"):
        marker = {
            "": "Validation desk",
            "app.js": "Model comparison",
            "study.html": "Ranking borrowers",
            "quarters.csv": "target,cutoff",
            "style.css": "font",
        }[name]
        if marker.encode() not in body:
            raise ValueError("Missing page marker")


def main():
    results = []
    for name in [
        "",
        "risk.json",
        "app.js",
        "study.html",
        "study.pdf",
        *["figures/" + p.name for p in sorted(Path("reports/figures").glob("*.png"))],
        "quarters.csv",
        "style.css",
        "validation.pdf",
    ]:
        start = time.monotonic()
        row = {"resource": name or "/", "utc": dt.datetime.now(dt.UTC).isoformat()}
        try:
            with urllib.request.urlopen(SITE + name, timeout=12) as response:
                if not response.url.startswith(SITE):
                    raise ValueError("Off-site redirect")
                row["status"] = response.status
                verify(name, response.read(1000000))
        except (ValueError, OSError) as exc:
            row["error"] = str(exc)
        row["ms"] = round((time.monotonic() - start) * 1000)
        results.append(row)
    text = json.dumps(results, indent=2)
    print(text)
    Path("probe.json").write_text(text)
    raise SystemExit(int(any("error" in item for item in results)))


if __name__ == "__main__":
    main()
