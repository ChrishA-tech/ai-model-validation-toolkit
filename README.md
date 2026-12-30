# AI Model Validation Toolkit - v2.1.0

[**Open interactive demo**](https://chrisha-tech.github.io/credit-validation/) · [Download the research PDF](reports/study.pdf) · [Technical working paper](https://chrisha-tech.github.io/credit-validation/study.html) · [Monitoring and incident log](docs/operations.md) · [Independent review request](docs/review.md)

**Forward test.** Across 27 US credit card delinquency quarters from 2020 Q1 through 2026 Q3, expanding-window regression reduced mean absolute error from 0.236 to 0.178 percentage points versus a two-quarter-lag persistence baseline. [Forecast ledger](reports/quarters.csv). Revised portfolio rates cannot establish contemporary borrower performance. Run `python temporal.py` to reproduce, then `python demo.py /tmp/desk` for the static export.

[![Validate and deliver](https://github.com/ChrishA-tech/ai-model-validation-toolkit/actions/workflows/validation.yml/badge.svg)](https://github.com/ChrishA-tech/ai-model-validation-toolkit/actions/workflows/validation.yml)

**Can boosted trees predict next-month credit card default more accurately than a logistic baseline?** On 6,093 held-out Taiwan accounts, XGBoost gained 0.0648 ROC AUC over logistic regression. The paired DeLong 95% interval was +0.0517 to +0.0778 and the paired bootstrap interval was +0.0506 to +0.0773. The strongest probability accuracy came from CatBoost. The small differences between tree models do not establish a winner.

[Review PDF](reports/validation.pdf) · [Decision and findings](reports/decision.md) · [Machine-readable evidence](reports/risk.json) · [German benchmark](reports/REPORT.md) · [Model card](docs/model-card.md) - [Risk register](docs/risk-register.md) - [Licence](LICENSE) - [Releases](https://github.com/ChrishA-tech/ai-model-validation-toolkit/releases)

| Taiwan test | ROC AUC ↑ | KS ↑ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|
| Logistic | .7113 | .3655 | .1511 | .0412 |
| Random forest | .7749 | .4194 | .1399 | .0099 |
| LightGBM | .7689 | .4044 | .1414 | .0175 |
| CatBoost | .7754 | .4275 | .1394 | .0148 |
| XGBoost | .7761 | .4161 | .1397 | .0137 |
| XGBoost + Platt | .7761 | .4161 | .1399 | .0167 |
| XGBoost + isotonic | 0.7750 | 0.4155 | 0.1398 | 0.0192 |
| PyTorch MLP | .7686 | .4009 | .1424 | .0322 |
| TensorFlow MLP | .7712 | .4033 | .1416 | .0236 |

## Run the validation desk

Python 3.12 on Linux x86-64 with libgomp1. Use a virtual environment. The checked-in React bundle works offline.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash release.sh
uvicorn api:app --host 127.0.0.1 --port 8000
~~~

Open http://127.0.0.1:8000 for the six dashboard views or /docs for FastAPI. The read-only API serves the validation evidence and a threshold lookup from 5% to 90%. It accepts no borrower applications. The UI and API use the same precomputed results. SHA-256 detects accidental JSON corruption. It cannot authenticate a malicious replacement of both files.

- Run `python risk.py --track` for local MLflow metrics and artefacts in mlruns. The lightweight file backend is deprecated upstream. Keep it local.
- Run `bash release.sh --refresh` to refresh public FRED data and the original UCI archive. Network errors stop the build. The two v2 archives stay pinned by SHA-256. Review changes before updating the pins.
- Rebuild React with `cd web && npm ci && npx --no-install esbuild app.jsx --bundle --minify --outfile=public/app.js`.
- Alternatively, serve the checked-in evidence with `docker build -t validation-desk . && docker run --rm -p 127.0.0.1:8000:8000 validation-desk`. The non-root runtime does not train models.
- CI runs the offline analysis and tests with a combined line coverage floor of 80%. Version tags deliver a checksummed release. Release assets contain the report, snapshots, UI and code.

## Model card and investigation

- **Data.** [Yeh, Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), UCI, CC BY 4.0. Original Taiwan archive, 30,000 accounts from 2005. Use 19 limit, repayment, bill and payment features. ID and demographics are excluded. PAY_0 is the most recent repayment status. BILL_AMT1 and PAY_AMT1 refer to the most recent statement and payment amounts.
- **Leakage.** Group identical predictor vectors (817 repeat rows) before partitioning 17,954 train, 5,953 calibration and 6,093 test records. The main split is random. A separate temporal proxy backtest trains on April to August 2005 features with a September delay label (PAY_0 of at least one month, 22.42% positive, 15,029 accounts) and tests on May to September features against October default (22.37% positive, 14,971 different accounts). XGBoost scored 0.7541 ROC AUC there against 0.7045 for logistic. The labels are related but not identical, so this is temporal stability evidence only. A true out-of-time claim still requires later cohorts. DeLong assumes independent test observations, so dependence within repeated profiles could narrow the interval.
- **Errors.** At an illustrative 30% cutoff XGBoost makes 592 false alarms and misses 661 defaults. Inspect the 10 most confident errors of each type with native exact TreeSHAP. The global plot averages absolute logit contributions over every test account. The ten equal-width reliability bins omit empty bins. The 30-40% bin averages 34.1% predicted versus 40.2% observed over 473 accounts. Neither calibration method is automatically promoted.
- **Sensitivity.** Scenario one cuts the latest payment by 30%. Scenario two adds one delay level to the nonnegative part of PAY_0. The combined scenario halves payment and adds two levels. Delays cap at eight. It changes 4,272 flags. This deliberately severe perturbation can create inconsistent histories and cannot forecast losses. CSI uses the same quantile PSI method for each feature. Ties collapse bins. Wasserstein is in feature units. Train/test drift measures sampling differences.
- **TensorFlow challenger.** A seeded Keras MLP with the same 19 to 32 to 16 shape, split and feature contract as the PyTorch challenger scored 0.7712 ROC AUC, KS 0.4033, Brier 0.1416 and ECE 0.0236. Train to test score PSI is 0.0022, KS 0.0131. At a 30% cutoff the female to male disparate impact ratio is 1.067 and the equal opportunity gap is +3.14 percentage points, both unadjusted. Reliability bins are in the evidence file and dashboard calibration view.
- **Repeated grouped splits.** Ten repeats with new grouped partitions, profile overlap 0 in every repeat, train part only. XGBoost AUC mean 0.7786, sd 0.0044, 95% interval 0.7759 to 0.7813. Logistic AUC mean 0.7215, sd 0.0107, interval 0.7148 to 0.7281. CatBoost mean 0.7768, LightGBM mean 0.7740. Paired XGBoost minus logistic gain mean +0.0572, sd 0.0101, interval +0.0509 to +0.0634. This measures split-choice uncertainty and complements the held-out, bootstrap and DeLong results.
- **Group checks.** The female/male disparate impact ratio (low-risk selection) is 1.054. The equal opportunity gap among observed non-defaults is +2.26 percentage points. These descriptive comparisons require proxy review, intersectional analysis and uncertainty assessment.
- **Separate checks.** [Groemping, South German Credit](https://archive.ics.uci.edu/dataset/522/south+german+credit), UCI, CC BY 4.0. A four-variable logistic sensitivity study uses term, transformed amount, instalment rate and credits. The 1,000 corrected records overlap the historical German sample. Never count them as independent replication.
- **Monitoring.** US [unemployment](https://fred.stlouisfed.org/series/UNRATE), [effective federal funds rate](https://fred.stlouisfed.org/series/FEDFUNDS) and [card delinquency](https://fred.stlouisfed.org/series/DRCCLACBS) are external context. FRED sources are BLS and Federal Reserve Board. October 2025 unemployment is missing in the downloaded series. Historical blanks are retained, the latest reading must be present. No streaming borrowers. FRED is live fetched at run time only with the refresh flag, with retrieval time recorded in the evidence provenance field. The Taiwan 2005 and South German credit datasets are historical research data, not real time.

## Error handling and error analysis

Fail-closed checks run inside the pipeline and are recorded in the evidence file. Each one has a unit test.

| Risk | Detection | Handling | Measured on this run |
|---|---|---|---|
| Data leakage | Identical profile hashes across splits | Raise before training | 0 overlap train/test and train/calibration |
| Missing or corrupted records | Missing and non-finite cell count | Raise, never impute silently | 0 missing, 0 non-finite |
| Schema change | Exact column names and order | Raise with expected and actual | 19 columns, 30,000 rows |
| Duplicates | Repeated predictor profiles | Grouped before splitting, reported | 817 repeated rows |
| Class imbalance | Minority share of target | Raise below 1% minority | 22.12% positive |
| Unseen categories | Scoring categories absent from training | Raise with the offending values | Checked on categorical inputs |
| API failure or timeout | Bounded retries with timeout and size cap | Raise after retries, keep prior snapshot | Covered by mocked timeout tests |
| Performance degradation | AUC floor and drop versus baseline | Flag in evidence and report | No flags on this run |
| Calibration deterioration | ECE ceiling, ECE rise, Brier rise | Flag in evidence and report | No flags on this run |
| Invalid artefact | SHA-256 checksum of evidence | API returns 503, nothing served | Verified on every request |
| Training-serving mismatch | Feature contract recorded in evidence | API refuses to serve on mismatch | 19 features, contract ok |
| TensorFlow artefact invalid or missing | Weight finiteness check before scoring, clear import error | Raise, no scores served | Weights valid, seeded rerun matches in tests |
| Repeated split failure | Per repeat failure record in evidence | Report failure, fail if a model succeeds under 80% of repeats | 0 failures in 10 repeats |

Error analysis at the illustrative 30% cutoff: 592 false alarms and 661 missed defaults on 6,093 held-out accounts. The 30-40% reliability bin averages 34.1% predicted against 40.2% observed over 473 accounts, so mid-range probabilities run low. The PyTorch challenger ranks well (0.7686 AUC) but calibrates worse than the trees (ECE 0.0322), and an earlier class-weighted variant reached 0.7743 AUC with ECE 0.1989, which is why class weighting was removed. The temporal proxy backtest drops XGBoost AUC from 0.7761 to 0.7541, consistent with drift between the September delay label and October default. TensorFlow ranks between PyTorch and the trees and calibrates better than PyTorch, but its 30-40% bin overpredicts at 35.5% against 28.7% observed over 268 accounts, and its top bin averages 94.3% predicted against 70.0% observed over only 20 accounts, so tail calibration is weak and noisy. Repeated grouped splits put the XGBoost gain at +0.0572 on average against +0.0648 on the main split, so part of the headline gain is split choice, while the interval stays clear of zero.

## Governance decision - HOLD

The model inventory, reproducible challenge, limitations and open actions illustrate model risk practices discussed in PRA SS1/23 and historical US SR 11-7 guidance. Check current supervisory requirements independently. This is a self-review with no regulatory attestation. No independent sign-off exists. Basel capital and IFRS 9 expected credit loss require additional evidence including horizon-specific PD, exposure, loss severity and scenario assumptions.

***

## Original German benchmark - v1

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

## Working paper reproduction

[Read the study online](https://chrisha-tech.github.io/credit-validation/study.html) · [Figures](reports/figures) · [Paper generator](paper.py)

Use the committed v2.1 model snapshot and quarterly CSV in a clean checkout. On Debian with Python 3.12 and fonts-liberation, install numpy, pandas and reportlab from the pinned versions in requirements.txt plus matplotlib==3.10.8. Run `python paper.py` before `python demo.py /tmp/desk`. The paper is a frozen research edition. Review the narrative and data hashes before regenerating it with changed evidence. The public availability monitor includes the article, full paper and seven PNG figures.

## Clinical statistical programming demonstration

`clinical_stats.py` is a reproducible statistical-programming demonstration using **synthetic demo data only - not real patient data**. It validates the analysis schema, rejects duplicate participants and inconsistent completion records, reports randomised, completed and missing week-12 counts, builds baseline and adverse-event summaries by arm, and estimates the treatment-minus-control mean change with a 95% confidence interval. The deterministic seed 7 run has 240 randomised synthetic participants, 222 completed, 18 missing week-12 outcomes, and a mean change difference of -3.80 (95% CI -5.24 to -2.35). Run `python clinical_stats.py` and `python -m unittest test_clinical_stats -v`. This demonstrates transferable Python statistical programming and validation controls; it is not CDISC delivery and does not claim Stata, SAS or R production experience.

