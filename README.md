# AI Model Validation Toolkit

**Does a more complex classifier improve credit risk decisions?** On this historical benchmark the forest misses three fewer bad cases but raises 31 additional false alarms. Under the dataset's 5:1 cost assumption, the logistic model saves 16 cost units. Neither model is approved for lending.

[Validation report](reports/REPORT.md) · [Machine-readable metrics](reports/metrics.json) · [Error ledger](reports/predictions.csv) · [SHAP values](reports/shap.csv) · [CI/CD](.github/workflows/validation.yml)

| Held-out result | Logistic regression | Random forest |
|---|---:|---:|
| ROC AUC | 0.784 | 0.781 |
| Average precision | 0.603 | 0.616 |
| Brier score | 0.167 | 0.169 |
| Expected calibration error | 0.037 | 0.047 |
| False alarms / misses | 105 / 10 | 136 / 7 |
| Weighted error cost | 155 | 171 |

**Review finding** · Among historically good cases, 71.8% of loans longer than 24 months were flagged versus 45.0% of shorter loans. Investigate calibration by term on fresh data before changing thresholds. The paired bootstrap interval for the AUC difference spans zero.

## Reproduce

Run from the repository root with Python 3.12. No credentials or paid services required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash release.sh
```

- `python validate.py` regenerates all reports using the committed snapshots.
- `python validate.py --refresh` downloads both sources and validates them before replacing snapshots. Review the reported quarter for freshness.
- `python -W error -m unittest -v` runs the offline test suite.
- `bash release.sh --refresh` tests the baseline, fetches fresh inputs and builds a checksummed archive under dist/.

## Data and method

Retrieved 14 December 2026. [Statlog German Credit Data](https://doi.org/10.24432/C5NC77), Hans Hofmann, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original german.data snapshot is unchanged. Class 2 becomes 1 for analysis. The original codes have documented issues, see [South German Credit](https://archive.ics.uci.edu/dataset/573/south+german+credit). Treat all interpretations as exploratory.

The [Board of Governors' DRCCLACBS series via FRED](https://fred.stlouisfed.org/series/DRCCLACBS) supplies an on-demand quarterly monitoring example. The included snapshot ends in Q3 2026. There is no streaming borrower feed or country-level join.

A stratified 70/30 split holds out 300 records. Both pipelines fit scaling and one-hot encoding only on development rows. Four numeric and six categorical inputs exclude age, personal status and foreign-worker codes. A 350-tree challenger uses a minimum leaf size of eight. Models use fixed settings. Probability calibration is measured on untouched labels.

For each encoded feature, exact interventional linear SHAP is its coefficient times the difference from its training mean. Summing contributions with the background logit reconstructs each logistic prediction. Join the two CSV files by one-based source_line. The forest is a benchmark only.

Score population stability index uses reference deciles with 0.5 count smoothing. Illustrative review triggers are AUC below 0.70, ECE above 0.05, Brier at least 0.21, PSI at least 0.20 or more than 10% of decisions changing under stress. The stress scenario crosses the last trigger. Model review flags remain visible even when software tests pass.

## Failure handling and delivery

Downloads have timeouts, bounded retries and size limits. A changed UCI hash requires review. Missing quarters, invalid rates, unknown categories and invalid probabilities stop execution. Failures emit a traceback and nonzero exit. Check source availability and schema before retrying. Prior outputs may remain on disk after a failure. Trust only successful builds and compare hashes in metrics.json.

Pull requests and main pushes test and package the offline analysis on standard GitHub-hosted Linux runners. Manual runs can refresh data. A version tag such as v1.0.0 triggers a separate job that verifies the archive checksum and publishes a GitHub Release. Only the release job has repository write permission. Delivery covers the validation evidence and reproducible code. No automated lending service is deployed.
