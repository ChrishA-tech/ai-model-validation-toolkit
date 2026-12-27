# Public desk operations

The published dashboard is a static snapshot. FastAPI remains available locally. The [daily probe](../.github/workflows/monitor.yml) runs at 09:17 UTC on standard public runners. It checks the dashboard, paper, figures and supporting assets, timeouts, redirects, markers and the SHA-256 of the model evidence. GitHub retains JSON artefacts for 30 days. A failed check fails the workflow. The repository owner should enable Actions failure notifications. No uptime percentage is claimed.

## Move to GitHub Pages · 27 December 2026

The dashboard moved to https://chrisha-tech.github.io/credit-validation/. The files, evidence and SHA-256 digest are unchanged; only the address printed in the study differs. The incident below happened at the previous address.

## Access incident · 15 December 2026 UTC

The initial anonymous probe at 02:00 returned HTTP 401 and a sign-in page even after the access policy switched to public. The saved version was redeployed to the public audience. At 02:01 all seven resources passed anonymously. See [first successful probe](monitoring/2026-12-15T0201Z.json). Exact propagation delay and cause are unconfirmed. This occurred during launch. There is no evidence of customer impact.

## Response procedure

1. Inspect probe.json and repeat with python monitor.py. Check the root and a direct asset without session cookies. A successful owner login cannot validate public access.
2. For HTTP 401 check audience and current deployment. For 404 verify the exported paths. For a digest mismatch suspend promotion and compare the published model evidence with reports/risk.sha256.
3. Build from a trusted clean commit with python demo.py /tmp/desk. Copy only the exported directory to `credit-validation/` in the chrisha-tech.github.io repository and push it. Revert that commit if needed. GitHub release publishing does not update the page automatically.
4. Require a passing external workflow and an independent anonymous request before closing. Record UTC timestamps, affected resources, investigation, correction and remaining uncertainty.
