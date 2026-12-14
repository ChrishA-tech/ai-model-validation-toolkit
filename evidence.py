from pathlib import Path

from reportlab.pdfgen.canvas import Canvas


def export(r):
    pdf = Canvas("reports/validation.pdf", pagesize=(595, 842))
    pdf.setTitle("Credit validation | Taiwan")
    d, lo, hi, p = r["delong"]
    pages = [
        (
            "Independent review required",
            [
                "Scope   /   Taiwan, 2005   -   next-month default   -   30,000 accounts",
                "Development / calibration / test    "
                + " / ".join(map(str, r["sizes"])),
                f"Repeated feature profiles grouped before splitting   {r['duplicates']} repeated rows",
                "Model                           AUC        KS         Gini       Brier      ECE",
                *[
                    f"{name:26} {m['auc']:8.4f} {m['ks']:9.4f} {m['gini']:9.4f} {m['brier']:9.4f} {m['ece']:9.4f}"
                    for name, m in r["metrics"].items()
                ],
                f"Paired DeLong vs logistic   {d:+.4f}   95% CI [{lo:.4f}, {hi:.4f}]   p={p:.3g}",
                "Raw XGBoost is the fixed reference. Platt and isotonic adjust its margins.",
                "DeLong assumes independent test rows. Repeated profiles may affect precision.",
                f"South German sensitivity study   n={r['south']['n']}   AUC={r['south']['auc']:.3f}",
                "The German studies overlap historically. Neither validates Taiwan transfer.",
                "Decision   /   HOLD   -   no operational use or automated decisions.",
            ],
        ),
        (
            "Stress and model governance",
            [
                f"30% threshold   false alarms {r['thresholds']['30']['fp']}   missed defaults {r['thresholds']['30']['fn']}",
                f"Female / male low-risk rate ratio {r['ratio']:.3f}   opportunity gap {r['gap']:+.2%}",
                "Opportunity is the low-risk rate among observed non-defaults.",
                "These unadjusted comparisons cannot establish fairness or discrimination.",
                f"Train-to-test score PSI {r['score_shift']['psi']:.4f}   random split only",
                *[
                    f"{k:20} mean {v['mean']:.2%}   flips {v['flips']}   PSI {v['psi']:.3f}"
                    for k, v in r["scenarios"].items()
                ],
                "Synthetic shocks have no observed outcomes. US macro rates are context only.",
                *[f"{k}   {v[0]}   {v[1]:.2f}%" for k, v in r["fred"].items()],
                "Open actions   /   proposed owners",
                "HIGH   Data owner   Obtain contemporary out-of-time loan performance.",
                "HIGH   Validator    Challenge calibration and scenario plausibility independently.",
                "HIGH   Compliance   Review proxy effects, subgroup errors and threshold costs.",
                "No horizon beyond one month, loss severity or exposure estimates available.",
                "This study cannot support IFRS 9 provisioning or regulatory capital.",
            ],
        ),
        (
            "Error analysis and temporal check",
            [
                f"Bootstrap AUC gain vs logistic   95% CI [{r['bootstrap_auc_ci'][0]:.4f}, {r['bootstrap_auc_ci'][1]:.4f}]",
                f"Repeated grouped splits   {r['repeated_splits']['repeats']} repeats   overlap {r['repeated_splits']['profile_overlap_max']}",
                f"XGBoost AUC mean {r['repeated_splits']['models']['XGBoost']['auc']['mean']:.4f}   sd {r['repeated_splits']['models']['XGBoost']['auc']['sd']:.4f}",
                f"AUC gain mean {r['repeated_splits']['auc_gain_xgboost_minus_logistic']['mean']:+.4f}   95% CI [{r['repeated_splits']['auc_gain_xgboost_minus_logistic']['ci95'][0]:+.4f}, {r['repeated_splits']['auc_gain_xgboost_minus_logistic']['ci95'][1]:+.4f}]",
                f"TensorFlow AUC {r['metrics']['TensorFlow']['auc']:.4f}   ECE {r['tensorflow_checks']['calibration']['ece']:.4f}   Brier {r['tensorflow_checks']['calibration']['brier']:.4f}",
                f"TensorFlow score PSI train to test {r['tensorflow_checks']['score_drift_train_to_test']['psi']:.4f}",
                f"TensorFlow disparate impact {r['tensorflow_checks']['fairness']['disparate_impact_ratio']:.3f}   opportunity gap {r['tensorflow_checks']['fairness']['equal_opportunity_gap']:+.2%}",
                f"Temporal proxy backtest   train {r['temporal']['train_n']}   test {r['temporal']['test_n']}",
                f"Temporal XGBoost AUC {r['temporal']['xgboost']['auc']:.4f}   logistic AUC {r['temporal']['logistic']['auc']:.4f}",
                "Train label is September delay, test label is October default.",
                "Related labels, not identical. Stability evidence only.",
                f"Schema rows {r['checks']['schema']['rows']}   columns {r['checks']['schema']['columns']}",
                f"Missing cells {r['checks']['missing_corrupt']['missing']}   non-finite {r['checks']['missing_corrupt']['non_finite']}",
                f"Repeated profiles {r['checks']['duplicates']['repeated_rows']}   split overlap {r['checks']['leakage_train_test']['profile_overlap']}",
                f"Positive rate {r['checks']['imbalance']['positive_rate']:.2%}   minority share {r['checks']['imbalance']['minority_share']:.2%}",
                "Degradation flags   " + ("; ".join(r["checks"]["degradation_flags"]) or "none"),
                "Calibration flags   " + ("; ".join(r["checks"]["calibration_flags"]) or "none"),
                f"Disparate impact ratio {r['fairness']['disparate_impact_ratio']:.3f}",
                f"Equal opportunity gap {r['fairness']['equal_opportunity_gap']:+.2%}",
                "Unadjusted group checks cannot establish fairness.",
                "Decision remains HOLD pending contemporary out-of-time data.",
            ],
        ),
    ]
    for i, (heading, lines) in enumerate(pages, 1):
        pdf.setFillColorRGB(0.04, 0.15, 0.22)
        pdf.rect(0, 690, 595, 152, fill=1, stroke=0)
        pdf.setFillColorRGB(0.41, 0.93, 0.8)
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(
            36,
            793,
            "MODEL VALIDATION     /     02.00                                    RESEARCH ONLY",
        )
        pdf.setFillColorRGB(1, 1, 1)
        pdf.setFont("Helvetica-Bold", 24)
        pdf.drawString(36, 731, heading)
        pdf.setFillColorRGB(0.04, 0.15, 0.22)
        pdf.setFont("Courier", 10)
        for j, line in enumerate(lines):
            pdf.drawString(36, 649 - 29 * j, line)
        pdf.drawString(
            36, 28, f"UCI Credit Card Clients    /    Validation file    /    {i} of {len(pages)}"
        )
        pdf.showPage()
    pdf.save()
    # Replace the 4-byte binary marker with ASCII of the same length so the
    # report stays valid and text-safe for snapshot based publishing.
    report = Path("reports/validation.pdf")
    report.write_bytes(report.read_bytes().replace(b"%\x93\x8c\x8b\x9e", b"%....", 1))
    Path("reports/decision.md").write_text(
        "\n\n".join(
            "## " + title + "\n\n" + "\n".join("- " + line for line in lines)
            for title, lines in pages
        )
        + "\n"
    )
