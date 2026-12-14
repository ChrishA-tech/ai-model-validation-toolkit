# Credit model validation

**Research only · No approval for lending**
Review flags - stress sensitivity.

UCI Statlog German Credit · 700 development / 300 held out · seed 217 · 90 bad labels in test.
The target is the historical bad-credit class. No default horizon is available.

## Benchmark

| Model | ROC AUC | Average precision | Brier ↓ | Log loss ↓ | ECE ↓ | FP | FN | Cost ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic | 0.784 | 0.603 | 0.167 | 0.504 | 0.037 | 105 | 10 | 155 |
| Random forest | 0.781 | 0.616 | 0.169 | 0.510 | 0.047 | 136 | 7 | 171 |

Forest minus logistic AUC = -0.003. Paired percentile 95% interval [-0.031, 0.024] from 1,000 test resamples, conditional on fitted models.
The interval includes zero. There is no clear winner by AUC.

UCI assigns five cost units to a missed bad case and one to a false alarm.
The implied cutoff is 1/6 for calibrated probabilities. Flagging everyone costs 210 and flagging nobody costs 450.
A constant 30% risk score has Brier 0.210 and average precision 0.300.

## Logistic error analysis

False alarms contribute 105 units and misses contribute 50 units.
Review the false alarms first by total cost.
See [held-out scores](predictions.csv) for each error and its source line.

| Slice | n | False alarms | Misses | FPR | FNR |
|---|---:|---:|---:|---:|---:|
| age < 30 | 106 | 34 | 5 | 51.5% | 12.5% |
| age >= 30 | 194 | 71 | 5 | 49.3% | 10.0% |
| term <= 24 | 230 | 77 | 9 | 45.0% | 15.3% |
| term > 24 | 70 | 28 | 1 | 71.8% | 3.2% |

Age is audit-only. Slices overlap across dimensions and small denominators make gaps uncertain. These checks cannot establish fairness.

## Reliability

| Bin lower bound | n | Predicted | Observed |
|---|---:|---:|---:|
| 0% | 129 | 9.24% | 10.08% |
| 20% | 70 | 29.61% | 32.86% |
| 40% | 58 | 48.32% | 41.38% |
| 60% | 32 | 68.23% | 71.88% |
| 80% | 11 | 85.97% | 63.64% |

Largest absolute bin gap = 22.3% (n=11). ECE uses five equal-width bins. Fit any recalibration on separate development folds.

## Exact linear SHAP

Mean background log-odds -1.174. Largest mean absolute contributions across held-out cases, in log-odds:

- checking_A14 - 0.401
- history_A34 - 0.360
- checking_A11 - 0.325
- installment - 0.288
- amount - 0.282
- purpose_A40 - 0.260

[Local explanations](shap.csv) reconstruct all 300 logits. Interventional SHAP ignores feature dependence and cannot imply causality.

## Stability and robustness

Train-to-test score PSI 0.017. This random split checks sampling stability only.
Increasing amounts by 50% and terms by 12 months changes mean score from 30.7% to 39.5%.
35/300 classifications change. Baseline-to-stress score PSI 0.161.
The shock is synthetic and may create implausible loans. Outcomes under stress are unknown.

## External monitor

[Federal Reserve via FRED](https://fred.stlouisfed.org/series/DRCCLACBS) · US commercial bank credit card delinquency · quarter starting 2026-07-01 · 2.83% (-0.02 percentage points quarter over quarter).
This lagged, revisable US series is context only. It never enters German model training or drift tests.

## Limits and next decision

The sample is small, historical and geographically narrow. Original UCI code meanings have known issues.
Excluded demographic fields can still have proxies. No temporal ordering, independent replication, realized losses or live borrower outcomes are available.
Require contemporary out-of-time validation, proxy and adverse-impact review, approved thresholds and independent governance before operational use.
