# Model card - Taiwan credit card default validation

## Identity

| Field | Detail |
|---|---|
| Version | v2.1.0 |
| Decision | HOLD - research only, no operational use |
| Reference model | XGBoost, fixed specification set before test evaluation |
| Challengers | Logistic regression, random forest, LightGBM, CatBoost, PyTorch MLP, TensorFlow MLP |
| Calibration variants | Platt scaling and isotonic regression on a separate calibration split |
| Owner | Chrish |
| Independent validator | None yet - open action |

## Intended use

Compare model classes on next-month credit card default prediction and
demonstrate a reproducible validation workflow: paired statistical
tests, calibration assessment, explainability, drift and stress
analysis, fairness checks and governance documentation.

Not intended for lending decisions, credit scoring of real applicants,
regulatory capital, or IFRS 9 provisioning. No horizon beyond one
month, no exposure at default and no loss given default are available.

## Data

| Dataset | Records | Role | Source and licence |
|---|---:|---|---|
| UCI Default of Credit Card Clients (Taiwan, 2005) | 30,000 | Main validation | UCI Machine Learning Repository, CC BY 4.0, retrieved 14 December 2026, archive pinned by SHA-256 |
| UCI South German Credit | 1,000 | Separate sensitivity study | UCI Machine Learning Repository, CC BY 4.0, archive pinned by SHA-256 |
| UCI Statlog German Credit | 1,000 | Original v1 benchmark | UCI Machine Learning Repository, CC BY 4.0 |
| FRED UNRATE, FEDFUNDS, DRCCLACBS | Monthly and quarterly series | External context only | Federal Reserve Bank of St. Louis FRED, public CSV, no key |

Each dataset is validated independently. Results are never pooled
across countries, and the two German datasets overlap historically so
neither replicates the other. FRED series never enter borrower models. FRED is live fetched at
run time only with the refresh flag and the retrieval time is
recorded in the evidence file. The credit datasets are historical
research data, not real time.

## Method

- 19 features: credit limit, six repayment status codes, six bill
  amounts, six payment amounts. ID and demographics excluded from
  training. Sex is used only for the group audit.
- Identical predictor profiles (817 repeated rows) are grouped before
  splitting into 17,954 train, 5,953 calibration and 6,093 test.
- Temporal proxy backtest: April to August features with a September
  delay label against May to September features with the October
  default label, on disjoint account halves. Related labels, not
  identical, so stability evidence only.
- Statistics: ROC AUC, Gini, KS, average precision, Brier score, ECE,
  paired DeLong test, paired bootstrap interval, TreeSHAP global and
  local explanations, PSI and CSI, Wasserstein distance.
- Stress scenarios: payment squeeze, arrears delay, combined shock.
  Synthetic perturbations with unknown outcomes.

## Results on held-out data

| Model | ROC AUC | KS | Brier | ECE |
|---|---:|---:|---:|---:|
| Logistic | 0.7113 | 0.3655 | 0.1511 | 0.0412 |
| Random forest | 0.7749 | 0.4194 | 0.1399 | 0.0099 |
| LightGBM | 0.7689 | 0.4044 | 0.1414 | 0.0175 |
| CatBoost | 0.7754 | 0.4275 | 0.1394 | 0.0148 |
| XGBoost | 0.7761 | 0.4161 | 0.1397 | 0.0137 |
| PyTorch MLP | 0.7686 | 0.4009 | 0.1424 | 0.0322 |
| TensorFlow MLP | 0.7712 | 0.4033 | 0.1416 | 0.0236 |
| XGBoost with Platt | 0.7761 | 0.4161 | 0.1399 | 0.0167 |
| XGBoost with isotonic | 0.7750 | 0.4155 | 0.1398 | 0.0192 |

XGBoost minus logistic AUC is +0.0648, DeLong 95% interval +0.0517 to
+0.0778, bootstrap 95% interval +0.0506 to +0.0773. Small differences
between tree models do not establish a winner. Temporal proxy AUC is
0.7541 for XGBoost and 0.7045 for logistic.

TensorFlow challenger checks: train to test score PSI 0.0022, KS
0.0131, disparate impact ratio 1.067, equal opportunity gap +3.14
percentage points at a 30% cutoff, unadjusted. Ten repeated grouped
splits give XGBoost AUC mean 0.7786 (sd 0.0044, interval 0.7759 to
0.7813), logistic mean 0.7215 (sd 0.0107), CatBoost mean 0.7768 and
LightGBM mean 0.7740. Paired gain mean is +0.0572, interval +0.0509
to +0.0634, with 0 profile overlap and 0 failed repeats.

At an illustrative 30% cutoff: 592 false alarms, 661 missed defaults.
Female to male disparate impact ratio 1.054, equal opportunity gap
+2.26 percentage points, both unadjusted.

## Regulatory alignment awareness

This project illustrates practices discussed in PRA SS1/23 model risk
management principles and historical US Federal Reserve SR 11-7
guidance. SR 11-7 applicability and current supervisory expectations
must be verified independently before any reliance. Basel credit risk
concepts and IFRS 9 expected credit loss methodology are referenced
for context only. Nothing here is a claim of regulatory compliance,
and there is no independent sign-off.

## Limitations

- 2005 Taiwan cohort. No contemporary or out-of-time labelled data.
- Repeated profiles may narrow the DeLong interval.
- Mid-range calibration runs low in the 30-40% bin.
- Group checks are unadjusted, single-attribute and without
  uncertainty intervals. Proxy and intersectional review still open.
- Stress scenarios are synthetic and can create inconsistent histories.
