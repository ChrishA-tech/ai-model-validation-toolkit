## Independent review required

- Scope   /   Taiwan, 2005   -   next-month default   -   30,000 accounts
- Development / calibration / test    17954 / 5953 / 6093
- Repeated feature profiles grouped before splitting   817 repeated rows
- Model                           AUC        KS         Gini       Brier      ECE
- XGBoost                      0.7761    0.4161    0.5522    0.1397    0.0137
- Logistic                     0.7113    0.3655    0.4227    0.1511    0.0412
- Forest                       0.7749    0.4194    0.5497    0.1399    0.0099
- LightGBM                     0.7689    0.4044    0.5379    0.1414    0.0175
- CatBoost                     0.7754    0.4275    0.5507    0.1394    0.0148
- PyTorch                      0.7686    0.4009    0.5372    0.1424    0.0322
- TensorFlow                   0.7712    0.4033    0.5423    0.1416    0.0236
- Platt                        0.7761    0.4161    0.5522    0.1399    0.0167
- Isotonic                     0.7750    0.4155    0.5499    0.1398    0.0192
- Paired DeLong vs logistic   +0.0648   95% CI [0.0517, 0.0778]   p=2.43e-22
- Raw XGBoost is the fixed reference. Platt and isotonic adjust its margins.
- DeLong assumes independent test rows. Repeated profiles may affect precision.
- South German sensitivity study   n=301   AUC=0.598
- The German studies overlap historically. Neither validates Taiwan transfer.
- Decision   /   HOLD   -   no operational use or automated decisions.

## Stress and model governance

- 30% threshold   false alarms 592   missed defaults 661
- Female / male low-risk rate ratio 1.054   opportunity gap +2.26%
- Opportunity is the low-risk rate among observed non-defaults.
- These unadjusted comparisons cannot establish fairness or discrimination.
- Train-to-test score PSI 0.0015   random split only
- Payment squeeze      mean 22.36%   flips 29   PSI 0.002
- Arrears              mean 27.49%   flips 477   PSI 0.279
- Combined             mean 55.31%   flips 4272   PSI 4.232
- Synthetic shocks have no observed outcomes. US macro rates are context only.
- UNRATE   2026-11-01   4.00%
- FEDFUNDS   2026-11-01   3.88%
- DRCCLACBS   2026-07-01   2.83%
- Open actions   /   proposed owners
- HIGH   Data owner   Obtain contemporary out-of-time loan performance.
- HIGH   Validator    Challenge calibration and scenario plausibility independently.
- HIGH   Compliance   Review proxy effects, subgroup errors and threshold costs.
- No horizon beyond one month, loss severity or exposure estimates available.
- This study cannot support IFRS 9 provisioning or regulatory capital.

## Error analysis and temporal check

- Bootstrap AUC gain vs logistic   95% CI [0.0506, 0.0773]
- Repeated grouped splits   10 repeats   overlap 0
- XGBoost AUC mean 0.7786   sd 0.0044
- AUC gain mean +0.0572   95% CI [+0.0509, +0.0634]
- TensorFlow AUC 0.7712   ECE 0.0236   Brier 0.1416
- TensorFlow score PSI train to test 0.0022
- TensorFlow disparate impact 1.067   opportunity gap +3.14%
- Temporal proxy backtest   train 15029   test 14971
- Temporal XGBoost AUC 0.7541   logistic AUC 0.7045
- Train label is September delay, test label is October default.
- Related labels, not identical. Stability evidence only.
- Schema rows 30000   columns 19
- Missing cells 0   non-finite 0
- Repeated profiles 817   split overlap 0
- Positive rate 22.12%   minority share 22.12%
- Degradation flags   none
- Calibration flags   none
- Disparate impact ratio 1.054
- Equal opportunity gap +2.26%
- Unadjusted group checks cannot establish fairness.
- Decision remains HOLD pending contemporary out-of-time data.
