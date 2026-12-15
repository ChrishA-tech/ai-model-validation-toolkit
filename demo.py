"""Export only public, aggregate evidence and the existing research UI."""

import hashlib
import shutil
import sys
from pathlib import Path


def build(out):
    src = Path("web/public")
    payload = Path("reports/risk.json").read_bytes()
    if (
        hashlib.sha256(payload).hexdigest()
        != Path("reports/risk.sha256").read_text().strip()
    ):
        raise ValueError("Evidence hash mismatch")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("app.js", "style.css", "index.html"):
        text = (src / name).read_text()
        for before, after in [
            ("/api/review", "./risk.json"),
            ("/report.pdf", "./validation.pdf"),
            ("/app.js", "./app.js"),
            ("/style.css", "./style.css"),
        ]:
            text = text.replace('"' + before + '"', '"' + after + '"')
        if name == "index.html":
            text = text.replace(
                '<div id="root">',
                """<aside style="background:#10283b;padding:12px 6%;font:16px system-ui;color:white">Public research snapshot · <a style="background:none;color:white;padding:0;text-decoration:underline" href="./study.html">Read the study and explore quarterly forecasts →</a></aside><div id="root">""",
            )
        (out / name).write_text(text)
    (out / "risk.json").write_bytes(payload)
    shutil.copytree("reports/figures", out / "figures", dirs_exist_ok=True)
    for name in ["study.pdf", "validation.pdf", "quarters.csv", "study.html"]:
        shutil.copyfile("reports/" + name, out / name)
    assert 'fetch("./risk.json")' in (out / "app.js").read_text()


if __name__ == "__main__":
    build(Path(sys.argv[1]))
