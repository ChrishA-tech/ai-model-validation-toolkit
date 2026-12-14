# Risk register and validation findings

Decision: HOLD. No operational use until the high findings close with
independent evidence. Owners are proposed roles, not named people.

| ID | Finding | Severity | Evidence | Remediation | Proposed owner | Status |
|---|---|---|---|---|---|---|
| F1 | No contemporary out-of-time labelled data | High | Main split is random on a 2005 cohort. Temporal proxy backtest AUC 0.7541 uses a September delay train label, not the October default label | Obtain later cohort outcomes and rerun like-for-like out-of-time validation | Data owner | Open |
| F2 | No independent validation sign-off | High | Self-review only, no second-line challenge recorded | Independent validator to reproduce results and challenge assumptions | Independent validator | Open |
| F3 | Mid-range calibration runs low | Medium | 30-40% bin averages 34.1% predicted against 40.2% observed over 473 accounts. Platt and isotonic did not improve ECE on test | Recalibrate on fresh data, assess bin-level uncertainty | Model developer | Open |
| F4 | Fairness evidence is descriptive only | High | Disparate impact ratio 1.054 and equal opportunity gap +2.26 points are unadjusted, single-attribute, no intervals | Proxy review, intersectional analysis, uncertainty assessment, threshold cost review | Compliance | Open |
| F5 | Stress scenarios are synthetic | Medium | Combined shock flips 4,272 of 6,093 flags with unknown outcomes and possibly inconsistent histories | Ground scenarios in observed macro and portfolio behaviour | Independent validator | Open |
| F6 | PyTorch challenger calibration weaker than trees | Low | AUC 0.7686 but ECE 0.0322. Class-weighted variant reached ECE 0.1989 and was rejected | Keep unweighted, consider calibration split tuning if promoted | Model developer | Monitoring |
| F7 | German datasets overlap historically | Medium | South German Credit corrects records overlapping the Statlog sample. South German sensitivity AUC 0.5979 on 301 held out | Never present as independent replication, keep studies separate | Model developer | Accepted with labelling |
| F8 | Repeated profiles may narrow intervals | Medium | 817 repeated predictor rows grouped before splitting, dependence may remain | Cluster-robust interval estimation | Independent validator | Open |
| F9 | FRED context can be misread as a borrower signal | Low | US macro series are context only and excluded from models | Keep labelling in dashboard, report and model card | Model developer | Accepted with labelling |
| F10 | Evidence checksum cannot authenticate replacement | Medium | SHA-256 detects accidental corruption, not a malicious replacement of both files | Signed releases or external hash publication if trust requirements grow | Platform owner | Open |

## Validation decision record

| Item | Detail |
|---|---|
| Decision | HOLD |
| Basis | F1, F2 and F4 remain open |
| Permitted use | Research, portfolio demonstration, methods review |
| Prohibited use | Lending decisions, applicant scoring, capital or provisioning |
| Review trigger | New labelled cohort, independent sign-off, or fairness review completion |
