# Independent review request

**Status — open, no external sign-off.** Please reproduce the study from a clean checkout and report your commit, environment, affiliations, conflicts, commands and deviations in a public issue. Do not upload personal records.

1. Verify the input archive hashes and inspect profile overlap across grouped development, calibration and test splits.
2. Recompute the paired AUC difference and challenge the independence assumptions. Compare calibration across bins with uncertainty estimates.
3. Inspect the two-quarter observation lag in temporal.py. Alter a future rate and verify earlier forecasts do not change. Evaluate how revised vintages affect inference.
4. Review the error cost assumptions and proxy risks. Confirm that no claims of contemporary individual-level default validation follow from US aggregate results.

For each finding include severity, supporting evidence and a proposed correction. A maintainer response and an independent retest are required before marking an item resolved. An open request or automated CI pass is not an independent review.
