"""Build the working paper from the frozen v2.1 evidence, without retraining."""

import hashlib
import json
import os
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

out = Path("reports")
figdir = out / "figures"
figdir.mkdir(exist_ok=True)
raw = (out / "risk.json").read_bytes()
if (
    hashlib.sha256(raw).hexdigest()
    != "bb55d422264a6887619d7a9fe7c7a9760336e79f7ab7445afebfd27d4f17ee53"
):
    raise ValueError(
        "Review the manuscript against new model results before regenerating."
    )
r = json.loads(raw)
assert (
    hashlib.sha256((out / "quarters.csv").read_bytes()).hexdigest()
    == "cada52b2903b460c6f611d9e7f19b660defbb7081d5d52a88be44989dae39512"
)
q = pd.read_csv(out / "quarters.csv")
if len(q) != 27 or q.target.iloc[-1] != "2026-07-01":
    raise ValueError("Review forecast period.")
m = r["metrics"]
e = q[["persistence", "linear"]].sub(q.actual, axis=0).abs()
gain = (e.persistence - e.linear).to_numpy()


def interval(b):
    starts = np.random.default_rng(217).integers(0, len(q), (10000, -(-len(q) // b), 1))
    ix = ((starts + np.arange(b)) % len(q)).reshape(10000, -1)[:, : len(q)]
    return np.quantile(gain[ix].mean(1), [0.025, 0.975])


assert round(100 * (1 - e.linear.mean() / e.persistence.mean()), 1) == 24.6
assert (gain > 0).sum() == 16 and gain[-8:].mean() < 0
navy, teal, orange, gray = "#102e43", "#00796d", "#b54922", "#486175"
plt.rcParams.update(
    {
        "font.size": 10.5,
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bccdd4",
        "xtick.color": gray,
        "ytick.color": navy,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
    }
)


def chart(h=3.15):
    _f, a = plt.subplots(figsize=(8, h), layout="constrained")
    a.grid(axis="y", color="#dfebed")
    return a


def save(name):
    plt.savefig(figdir / (name + ".png"), dpi=210, facecolor="white")
    plt.close()


a = chart(2.6)
for v, c, ls, label in [
    (q.actual, navy, "-", "Observed"),
    (q.linear, teal, "--", "Linear"),
    (q.persistence, orange, ":", "Persistence"),
]:
    a.plot(v, lw=2.5, color=c, linestyle=ls, label=label)
a.axvspan(18.5, 26, color=teal, alpha=0.08)
a.set(
    xticks=range(0, 27, 4),
    xticklabels=range(2020, 2027),
    ylabel="Delinquency rate (%)",
    xlim=(0, 26),
    ylim=(1.3, 3.8),
)
a.legend(ncol=3, loc="upper center")
save("forecast")
a = chart(3.35)
keys = sorted(
    [k for k in m if k not in ("Platt", "Isotonic")], key=lambda k: m[k]["auc"]
)
a.grid(False)
a.grid(axis="x", color="#dfebed")
for i, k in enumerate(keys):
    val = m[k]["auc"]
    a.plot([0.70, val], [i, i], lw=2, c="#c1d6db")
    a.scatter(val, i, s=75, color=teal if k == "XGBoost" else navy)
    a.text(val + 0.002, i, f"{val:.4f}", va="center")
a.set(
    yticks=range(7),
    yticklabels=keys,
    xlim=(0.7, 0.79),
    ylim=(-0.6, 6.6),
    xlabel="ROC AUC on the same 6,093 accounts",
)
save("ranking")
a = chart()
bins = np.array(m["XGBoost"]["bins"])
p, y, n = bins.T
den = 1 + 1.96**2 / n
center = (y + 1.96**2 / (2 * n)) / den
half = 1.96 * np.sqrt(y * (1 - y) / n + 1.96**2 / (4 * n * n)) / den
errors = (y - p) * 100
a.axhline(0, lw=1, c=navy)
a.errorbar(
    range(len(p)),
    errors,
    yerr=np.array([y - center + half, center + half - y]) * 100,
    fmt="o",
    capsize=4,
    color=teal,
    lw=1.8,
)
a.scatter(3, errors[3], color=orange, zorder=4, s=65)
a.set(
    xticks=range(9),
    xticklabels=[f"{10 * i}–{10 * i + 10}" for i in range(9)],
    xlabel="Predicted default risk (%)",
    ylabel="Observed − predicted (pp)",
)
save("calibration")
a = chart()
t = pd.DataFrame(r["thresholds"]).T
t.index = t.index.astype(int)
a.plot(t.index, t.fp, lw=2.5, color=orange, label="False alarms")
a.plot(t.index, t.fn, lw=2.5, color=teal, label="Missed defaults")
a.axvline(30, linestyle=":", color=gray)
a.set(xlabel="High-risk cutoff (%)", ylabel="Accounts", xlim=(5, 90))
a.legend()
save("cutoff")
a = chart(2.8)
pairs = sorted(r["shap"].items(), key=lambda x: x[1])[-6:]
a.grid(False)
bars = a.barh(
    [
        "Latest payment",
        "July status",
        "August status",
        "Latest bill",
        "Credit limit",
        "September status",
    ],
    [x[1] for x in pairs],
    color=[navy] * 5 + [teal],
    height=0.58,
)
a.bar_label(bars, fmt="%.3f", padding=5)
a.set(xlim=(0, 0.59), xlabel="Mean absolute contribution (log-odds)")
save("drivers")
a = chart()
a.bar(range(27), gain, color=[teal if g > 0 else orange for g in gain])
a.axhline(0, c=navy, lw=1)
a.axvspan(18.5, 26.5, color=teal, alpha=0.08)
a.set(
    xticks=range(0, 27, 4),
    xticklabels=range(2020, 2027),
    ylabel="Absolute error saved (pp)",
    xlim=(-0.6, 26.6),
)
save("advantage")
a = chart(2.7)
for i, (k, d) in enumerate(r["repeated_splits"]["models"].items()):
    vals = np.array(d["auc_values"])
    a.scatter(vals, i + np.linspace(-0.15, 0.15, 10), color=teal, s=28, alpha=0.75)
    a.scatter(vals.mean(), i, color=navy, s=65, marker="D")
a.set(
    yticks=range(4),
    yticklabels=r["repeated_splits"]["models"].keys(),
    ylim=(-0.5, 3.5),
    xlabel="ROC AUC across ten grouped splits",
)
save("splits")

pages = []


def page(k, title, lead):
    pages.append((k, title, lead, []))


def add(kind, *args):
    pages[-1][3].append((kind, args))


def para(t):
    add("p", t)


def sub(t):
    add("h", t)


def fig(name, cap):
    add("f", name, cap)


def table(cols, rows):
    add("t", cols, rows)


def note(t):
    add("n", t)


page(
    "Abstract",
    "Ranking borrowers and forecasting delinquency",
    "How model choice changes credit risk estimates across individual accounts and quarterly portfolios",
)
para(
    "Chrish A   ·   Working paper 01   ·   15 December 2026   ·   Independent review pending"
)
sub("Abstract")
para(
    "A lender can rank borrowers accurately and still misjudge the number likely to default. This study examines that distinction on 30,000 Taiwanese credit card accounts and asks a related question about forecasting US portfolio delinquency over time."
)
para(
    "On 6,093 held-out accounts, XGBoost improved ROC AUC by 0.0648 over logistic regression. CatBoost achieved the lowest Brier score. In a separate 27-quarter experiment, linear regression reduced mean absolute forecast error by 24.6% relative to a delayed baseline. The advantage reversed over the final eight quarters."
)
fig(
    "forecast",
    "Figure 1. US credit card delinquency, 2020 Q1 to 2026 Q3. The shaded period marks the last eight forecasts. Source [2].",
)
note(
    "The evidence supports further testing. Neither experiment establishes that a credit decision rule is safe to deploy."
)
page(
    "Design",
    "Two questions, two units of analysis",
    "The account study tests ranking and probability accuracy. The portfolio study tests forecasting under a fixed information delay.",
)
sub("01   /   Research questions")
para(
    "First, do nonlinear classifiers rank next-month defaults better than a logistic reference, and does recalibration improve their probability estimates? Second, does a lagged regression improve on carrying forward the last assumed available delinquency rate?"
)
table(
    ["Design choice", "Account study", "Portfolio study"],
    [
        ["Unit", "One credit card account", "One US calendar quarter"],
        ["Source", "UCI Taiwan, 2005 [1]", "Federal Reserve via FRED [2]"],
        ["Outcome", "Next-month default", "Delinquency rate (%)"],
        ["Validation", "Grouped holdout", "Expanding forecast window"],
        ["Reference", "Logistic regression", "Rate two quarters earlier"],
        ["Measures", "ROC AUC, Brier, ECE", "Mean absolute error"],
    ],
)
sub("02   /   Scope and prior work")
para(
    "Credit scoring research often compares classifiers on a common test sample [3]. Here, the comparison also examines local calibration, threshold errors and sensitivity to the partition. The second experiment changes both the population and the prediction target. Its purpose is to examine forecast evaluation when the order of observations matters."
)
para(
    "The US series describes aggregate balances at commercial banks. It cannot validate individual predictions in Taiwan. No macroeconomic observations enter the account models, and no borrower features enter the quarterly regression."
)
note(
    "Reading guide   •   Methods 3   /   Model comparison 4–5   /   Calibration and errors 6–7   /   Explanations 8   /   Forecasts 9–10   /   Conclusions 11   /   Sources 12"
)
page(
    "Methods",
    "A holdout protected from repeated profiles",
    "Identical predictor vectors stay in one partition. Calibration and final scoring use separate accounts.",
)
para(
    "The UCI archive contains 30,000 accounts and 6,636 defaults [1]. Nineteen predictors describe the credit limit, six monthly repayment status codes, six bill amounts and six payment amounts. Identifiers and demographic fields are excluded from fitting. Recorded sex is retained separately for the group audit."
)
table(
    ["Partition", "Accounts", "Use"],
    [
        [k, f"{v:,}", purpose]
        for k, v, purpose in zip(
            ["Development", "Calibration", "Test"],
            r["sizes"],
            [
                "Fit the candidate models",
                "Fit two probability transformations",
                "Measure performance once fitted",
            ],
        )
    ],
)
sub("Partitioning and fitting")
para(
    "Hashing the 19 predictors identified 817 repeated rows beyond the first occurrence of each profile. Two group-based splits with seed 217 reserve approximately 20% for testing, then 25% of the remaining profiles for calibration. Counts differ from exact proportions because group sizes vary."
)
para(
    "The reference pipeline standardises predictors before logistic regression. The focal XGBoost specification uses 100 trees, maximum depth four and learning rate 0.07. Other comparisons include a random forest, LightGBM, CatBoost and two multilayer perceptrons. PyTorch and TensorFlow identify implementations, not distinct statistical families."
)
sub("Evaluation protocol")
para(
    "ROC AUC estimates the probability that a randomly selected default receives a higher score than a non-default, with half credit for ties. The Brier score averages squared probability errors [4]. AUC assesses order. Brier penalises errors in the probabilities themselves."
)
note(
    "Brier = mean of (p − y)², where p is predicted default risk and y equals one for an observed default. Lower values are better."
)
page(
    "Results I",
    "The largest gain is over logistic regression",
    "Tree models differ little from each other on the fixed test partition.",
)
fig(
    "ranking",
    "Figure 2. Held-out discrimination. The horizontal axis starts at 0.70 to show small differences. Each point is one fitted model.",
)
table(
    ["Model", "AUC", "Avg. precision", "Brier", "ECE"],
    [
        [k, *[f"{m[k][v]:.4f}" for v in ["auc", "ap", "brier", "ece"]]]
        for k in reversed(keys)
    ],
)
para(
    "Of 6,093 test accounts, 1,402 defaulted (23.01%). Random ranking therefore has an average precision baseline near 0.23. Average precision summarises precision across recall levels. ECE is the count-weighted mean absolute gap between observed and predicted risk within ten equal-width bins."
)
note(
    "CatBoost’s Brier score was 0.0003 below XGBoost’s after rounding. The ranking of these two models depends on the evaluation criterion."
)
page(
    "Uncertainty",
    "How stable is the ranking gain?",
    "Paired inference and repeated partitions answer different questions.",
)
para(
    "The paired DeLong comparison uses both models’ scores on the same test rows [5]. XGBoost’s AUC exceeded logistic regression by 0.0648. The 95% interval was 0.0517 to 0.0778. A percentile bootstrap with 1,000 paired row resamples gave 0.0506 to 0.0773. Neither calculation refits the models."
)
fig(
    "splits",
    "Figure 3. Each green point represents a grouped partition. Navy diamonds mark means. Small vertical offsets separate points.",
)
table(
    ["Model", "Mean AUC", "Std. dev.", "Minimum", "Maximum"],
    [
        [k, *[f"{v['auc'][j]:.4f}" for j in ["mean", "sd", "min", "max"]]]
        for k, v in r["repeated_splits"]["models"].items()
    ],
)
para(
    "Seeds 217 through 226 change the grouped split. Reusing accounts across repeats makes the ten estimates dependent. Their spread describes sensitivity to partitioning. Within the fixed test set, repeated profiles could also narrow row-based intervals. A profile-level bootstrap would test that assumption."
)
page(
    "Calibration",
    "A small average gap hides a local miss",
    "The model understated risk by about six percentage points in the 30–40% band.",
)
fig(
    "calibration",
    "Figure 4. Positive values indicate underprediction. Bars show pointwise 95% Wilson intervals for each observed rate, shifted by its mean prediction [6]. The 90–100% bin is empty.",
)
para(
    "Among 473 accounts in the highlighted band, mean predicted risk was 34.13% and the observed rate was 40.17%. That difference corresponds to roughly 29 more defaults than the sum of predicted probabilities. The highest occupied band contains only 80 accounts, which makes its estimate much less precise."
)
sub("Calibration on reserved data")
table(
    ["XGBoost variant", "AUC", "Brier", "ECE"],
    [
        [k, *[f"{m[key][j]:.4f}" for j in ("auc", "brier", "ece")]]
        for k, key in [
            ("Raw", "XGBoost"),
            ("Platt scaling", "Platt"),
            ("Isotonic", "Isotonic"),
        ]
    ],
)
para(
    "A logistic transformation of the raw margins preserves ordering. Isotonic regression can introduce ties [7]. Neither improved the Brier score here. Pointwise intervals treat the fitted scores as fixed and do not adjust for inspecting several bands. Replicate the highlighted discrepancy on a fresh cohort before using it to change policy."
)
page(
    "Decision analysis",
    "What changes when the cutoff moves?",
    "Lowering the high-risk cutoff from 30% to 20% identifies 195 additional defaults and flags 616 additional non-defaults.",
)
fig(
    "cutoff",
    "Figure 5. Counts on the same 6,093 accounts. The vertical line marks the illustrative 30% cutoff. The crossing point has no special economic meaning.",
)
table(
    ["Cutoff", "False alarms", "Misses", "Share flagged"],
    [
        [
            f"{i}%",
            str(t.loc[i, "fp"].astype(int)),
            str(int(t.loc[i, "fn"])),
            f"{1 - t.loc[i, 'low']:.1%}",
        ]
        for i in [20, 30, 40, 50]
    ],
)
para(
    "At 30%, the model identifies 741 of 1,402 defaults and flags 592 of 4,691 non-defaults. Moving to 20% breaks even if each missed default costs about 3.16 times as much as a false alarm (616 divided by 195). This calculation assumes constant costs and ignores differences in exposure."
)
sub("Group audit")
para(
    "Among observed non-defaults, 88.25% of female-coded accounts and 85.98% of male-coded accounts fell below the 30% cutoff. The gap was 2.26 percentage points before rounding. The overall female-to-male low-risk rate ratio was 1.054. These unadjusted summaries cannot establish equitable treatment or identify discrimination."
)
page(
    "Interpretation",
    "Repayment status leads the model",
    "Mean absolute TreeSHAP contributions describe how the fitted model distributes its predictions across features [8].",
)
fig(
    "drivers",
    "Figure 6. The six largest contributions to the raw XGBoost margin. Status refers to repayment status in 2005. Absolute values discard direction.",
)
para(
    "September status contributes about 3.3 times as much on average as the credit limit. Correlated monthly features can share information. Changing a recorded status in isolation does not establish the causal effect of a payment intervention."
)
sub("Synthetic sensitivity analysis")
table(
    ["Scenario", "Mean risk", "Flags changed", "Score PSI"],
    [
        [k, f"{v['mean']:.2%}", f"{v['flips']:,}", f"{v['psi']:.3f}"]
        for k, v in r["scenarios"].items()
    ],
)
para(
    "Payment squeeze cuts the most recent payment by 30%. Arrears adds one level to the nonnegative part of September status. Combined halves the payment and adds two levels, capped at eight. Each scenario compares classifications against the unchanged 30% rule. PSI measures distributional movement across reference score bins."
)
note(
    "The combined shock changes 70.1% of classifications. The altered histories may be implausible, and their true outcomes are unknown. This is a sensitivity test, not a loss forecast."
)
page(
    "Results II",
    "Forecasting with a publication delay",
    "The second experiment uses 27 consecutive forecast origins and a single US portfolio series. It does not reuse Taiwan outcomes.",
)
sub("Information available at each origin")
para(
    "The Federal Reserve series DRCCLACBS reports the seasonally adjusted delinquency rate on credit card loans at all US commercial banks [2]. The snapshot begins in 1991 Q1. To forecast quarter t, the experiment assumes that only rates through t − 2 are available. This simple rule approximates reporting delay."
)
note(
    "Linear forecast   /   Rate(t) = intercept + b2 r(t−2) + b3 r(t−3) + b4 r(t−4) + b5 r(t−5)\nPersistence forecast   /   Rate(t) = r(t−2)"
)
para(
    "At each origin, ordinary least squares fits the intercept and four coefficients using all eligible past targets through the cutoff. Each training row uses the same delayed predictors. The window expands by one quarter after each forecast. The loss is absolute deviation in percentage points (pp)."
)
sub("Selected forecast records")


def quarter(s):
    return s[:4] + " Q" + str((int(s[5:7]) - 1) // 3 + 1)


table(
    ["Target", "Last input", "Actual (%)", "Linear (%)", "Carry (%)"],
    [
        [
            quarter(z.target),
            quarter(z.cutoff),
            f"{z.actual:.2f}",
            f"{z.linear:.3f}",
            f"{z.persistence:.2f}",
        ]
        for z in q.iloc[[0, 2, 12, 19, 26]].itertuples()
    ],
)
para(
    "The largest linear error occurred in 2020 Q3. A forecast of 2.845% exceeded the observed 1.99% by 0.855 pp. A declining rate made the delayed inputs stale. The sequence uses revised historical observations, so it cannot reconstruct the exact information available to forecasters at the time."
)
page(
    "Robustness",
    "The average advantage reverses late in the sample",
    "Regression was closer in 16 of 27 quarters. The relative performance depends on the period evaluated.",
)
fig(
    "advantage",
    "Figure 7. Persistence absolute error minus regression absolute error. Teal bars favour regression. Orange bars favour persistence. Shading marks the final eight quarters.",
)
table(
    ["Forecast window", "Linear MAE", "Persistence MAE", "Gain (pp)"],
    [
        [
            k,
            f"{x.linear.mean():.4f}",
            f"{x.persistence.mean():.4f}",
            f"{x.persistence.mean() - x.linear.mean():+.4f}",
        ]
        for k, x in [
            ("All 27 quarters", e),
            ("First 19", e.iloc[:-8]),
            ("Final 8", e.iloc[-8:]),
        ]
    ],
)
para(
    "The overall reduction was 24.6%. In the final eight quarters, persistence had the lower mean absolute error (MAE). This split is an exploratory sensitivity check chosen after examining results."
)
sub("How much confidence should the difference carry?")
para(
    "We resampled paired quarterly error differences in circular blocks of four quarters, drawing 10,000 series of length 27 with seed 217 [9]. The central 95% range for average gain was −0.024 to +0.161 pp. Blocks of two and six quarters also produced ranges spanning zero. The short series and the artificial join from 2026 back to 2020 limit this diagnostic."
)
page(
    "Discussion",
    "What the evidence supports",
    "The account comparison supports further evaluation of nonlinear ranking. The portfolio comparison argues for retaining a simple benchmark.",
)
sub("Model selection")
para(
    "The observed discrimination gain over logistic regression is substantial relative to the differences among boosted trees. A selection process should weigh calibration, operational cost, model complexity and the distribution of errors. The small Brier advantage of CatBoost alone does not settle the choice."
)
sub("Limits to inference")
para(
    "One historical portfolio cannot establish transfer across countries, lenders or credit cycles. The account study covers one default horizon, lacks realised loss severity and uses previously accepted customers. Performance for rejected applicants is unknown. Unmeasured proxies may persist even after excluding demographic features."
)
para(
    "The quarterly exercise uses a short test period, overlapping training windows and revised data. The block analysis does not reproduce real-time vintages. Neither the portfolio backtest nor the stress scenarios supply contemporary individual-level labels."
)
sub("Proposed replication")
para(
    "Freeze predictors, thresholds, cost assumptions and a primary metric before observing a newer borrower cohort. Reserve later origination months for testing, wait for the full outcome horizon and report losses by cohort. Refit within profile-level resamples to measure training uncertainty. For the US experiment, repeat with archived releases and compare against seasonal and trend baselines."
)
note(
    "Conclusion   /   Retain XGBoost as a research candidate and persistence as a forecast benchmark. Independent validation and contemporary outcomes are prerequisites for operational use."
)
page(
    "Appendix",
    "Replication and references",
    "The source archive, forecast ledger and machine-readable model outputs support independent checks.",
)
para(
    "Model evidence comes from toolkit v2.1.0. Use Python 3.12 on Linux with requirements.txt. Run bash release.sh for the model suite and python temporal.py for the quarterly ledger. Run python paper.py against the committed research snapshot to regenerate this edition. The manuscript checks its frozen evidence before rendering."
)
sub("Data and literature")
refs = [
    "Yeh, I.-C. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. CC BY 4.0. doi.org/10.24432/C55S3H.",
    "Board of Governors of the Federal Reserve System. Delinquency Rate on Credit Card Loans, All Commercial Banks. FRED, Federal Reserve Bank of St. Louis. fred.stlouisfed.org/series/DRCCLACBS.",
    "Lessmann, S., Baesens, B., Seow, H.-V. & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring. European Journal of Operational Research, 247, 124–136.",
    "Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78, 1–3.",
    "DeLong, E. R., DeLong, D. M. & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves. Biometrics, 44, 837–845.",
    "Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22, 209–212.",
    "Niculescu-Mizil, A. & Caruana, R. (2005). Predicting good probabilities with supervised learning. Proceedings of ICML, 625–632.",
    "Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, 56–67.",
    "Politis, D. N. & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. Exploring the Limits of Bootstrap, 263–270.",
]
for j, ref in enumerate(refs):
    add("ref", f"[{j + 1}]  {ref}")
repo = "https://github.com/ChrishA-tech/ai-model-validation-toolkit"
site = "https://credit-validation-desk-chrish.royalbuttercup16.chatgpt.site"


for b, expected in [(2, [-0.010, 0.135]), (4, [-0.024, 0.161]), (6, [-0.025, 0.170])]:
    np.testing.assert_allclose(interval(b), expected, atol=0.00051)


def render_pdf():
    root = Path("/usr/share/fonts/truetype/liberation")
    for name, f in [
        ("body", "Serif-Regular"),
        ("title", "Serif-Bold"),
        ("ui", "Sans-Regular"),
        ("bold", "Sans-Bold"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(root / ("Liberation" + f + ".ttf"))))
    os.environ["SOURCE_DATE_EPOCH"] = "1797292800"
    c = Canvas(str(out / "study.pdf"), pagesize=(595, 842), invariant=1)
    c.setTitle(pages[0][1])
    c.setAuthor("Chrish A")
    c.setSubject("Borrower calibration and quarterly US credit card delinquency")
    c.setCreator("Credit Validation Desk")
    c.setKeywords("credit risk, calibration, TreeSHAP, forecasting, default")

    def text(x, y, s, font="ui", size=9, color=gray):
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        c.drawString(x, y, s)

    for i, (k, h, l, parts) in enumerate(pages, 1):
        c.bookmarkPage(str(i))
        c.addOutlineEntry(h, str(i))
        c.setFillColor(HexColor(teal))
        c.rect(52, 787, 22, 5, fill=1, stroke=0)
        text(82, 786, "CREDIT RISK     /     WORKING PAPER 01", "bold", 9, navy)
        text(411, 786, f"{i:02}    /    {k.upper()}", "bold", 9, teal)
        y = 758

        def block(s, font="body", size=12.6, color=navy, gap=12, box=False):
            nonlocal y
            par = Paragraph(
                escape(s).replace("\n", "<br/>"),
                ParagraphStyle(
                    "base",
                    fontName=font,
                    fontSize=size,
                    leading=size * 1.34,
                    textColor=HexColor(color),
                ),
            )
            ht = par.wrap(463 if box else 491, 800)[1]
            if box:
                c.setFillColor(HexColor("#eaf5f3"))
                c.rect(52, y - ht - 22, 491, ht + 22, fill=1, stroke=0)
                y -= 11
            par.drawOn(c, 66 if box else 52, y - ht)
            y -= ht + gap + (11 if box else 0)

        block(
            h.replace(" and forecasting", "\nand forecasting") if i == 1 else h,
            "title",
            32 if i == 1 else 26,
            navy,
            8,
        )
        block(l, "ui", 12.2, teal, 20)
        for kind, args in parts:
            s = args[0]
            if kind == "p":
                block(s)
            if kind == "ref":
                block(s, "ui", 10.6, navy, 9)
            if kind == "h":
                block(s, "bold", 12, teal, 5)
            if kind == "n":
                block(s, "ui", 10.8, navy, 10, True)
            if kind == "f":
                from reportlab.lib.utils import ImageReader

                image = ImageReader(str(figdir / (s + ".png")))
                w, ht = image.getSize()
                height = 491 * ht / w
                c.drawImage(image, 52, y - height, 491, height)
                y -= height + 5
                block(args[1], "ui", 9.5, gray, 15)
            if kind == "t":
                rows = [s] + args[1]
                widths = [
                    max(pdfmetrics.stringWidth(str(cell), "bold", 9.6) for cell in col)
                    + 12
                    for col in zip(*rows)
                ]
                assert sum(widths) < 491
                for j, row in enumerate(rows):
                    c.setFillColor(
                        HexColor(
                            navy if j == 0 else ("#eef4f6" if j % 2 else "#fafbfb")
                        )
                    )
                    c.rect(52, y - 21, 491, 21, fill=1, stroke=0)
                    x = 58
                    for cell, width in zip(row, widths):
                        text(
                            x,
                            y - 14,
                            str(cell),
                            "bold" if j == 0 else "ui",
                            9.6,
                            "#ffffff" if not j else navy,
                        )
                        x += width + (491 - sum(widths)) / len(widths)
                    y -= 21
                y -= 14
        assert y > 60, f"Overflow on page {i}"
        c.setStrokeColor(HexColor("#cad8dc"))
        c.line(52, 54, 543, 54)
        text(52, 34, "CHRISH A     /     CREDIT VALIDATION", "bold", 8)
        text(306, 34, "Study online", "ui", 9, teal)
        c.linkURL(site + "/study.html", (304, 28, 372, 49))
        text(390, 34, "Source code", "ui", 9, teal)
        c.linkURL(repo, (388, 28, 455, 49))
        text(510, 34, f"{i:02} / 12", "bold", 9, navy)
        c.showPage()
    c.save()


render_pdf()


def render_web():
    html = [
        """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ranking borrowers and forecasting delinquency | Chrish A</title>
<meta name="description" content="A credit risk study of 30,000 accounts and 27 quarterly forecasts. Explore model comparisons, calibration, decision thresholds and time-dependent errors.">
<style>
*{box-sizing:border-box}html{scroll-padding-top:6rem}body{margin:0;background:#fafbf9;color:#102e43;font:1.18rem/1.65 Georgia,serif}
a{color:#00695e;text-underline-offset:.18em}nav,header,.lead,table,figcaption,aside,small,footer,.interactive,summary{font:1rem/1.5 system-ui,sans-serif}
nav{position:sticky;top:0;z-index:2;display:flex;justify-content:space-between;align-items:center;padding:.75rem 5vw;gap:.5rem;background:#102e43}nav a{color:white;font-weight:600;text-decoration:none}
nav a:last-child{background:#c0f3e6;color:#102e43;padding:.55rem .8rem;border-radius:4px}
main{max-width:1190px;margin:auto;display:grid;grid-template-columns:220px minmax(0,800px);gap:6vw;padding:0 4vw}
aside{position:sticky;top:7rem;align-self:start;max-height:77vh;overflow:auto;padding-bottom:20px}
aside a{display:block;text-decoration:none;border-top:1px solid #d1dfdf;padding:.48rem .2rem;color:#365363;font-size:.93rem}
aside a:hover,aside a.active{color:#00695e;background:#e5f2ef}article{min-width:0}
section{padding:3.3rem 0 2.4rem;border-bottom:1px solid #c4d2d5}header,aside b{letter-spacing:.13em;text-transform:uppercase;color:#00695e;font-size:.85rem;font-weight:bold}
h1,h2{font-weight:500;letter-spacing:-.04em;line-height:1.07;margin:1rem 0}h1{font-size:clamp(2.65rem,5.2vw,4.5rem)}h2{font-size:clamp(2rem,3.6vw,3rem)}h3{font:650 1.18rem system-ui;margin:2rem 0 .6rem}
.lead{font-size:1.22rem;color:#00695e;margin:1rem 0 1.8rem}
figure{background:white;border:1px solid #d9e3e7;margin:1.8rem 0;padding:1rem;border-radius:6px}
img{width:100%;height:auto}figcaption,small{color:#486175;font-size:.94rem}small{display:block;margin:1rem 0}
.box,.interactive{padding:1.25rem;background:#e4f2ef;border-left:4px solid #00796d;white-space:pre-line}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.96rem}th,td{padding:.72rem;text-align:right;white-space:nowrap;border-bottom:1px solid #d1dfdf}th{background:#102e43;color:white}th:first-child,td:first-child{text-align:left}tr:nth-child(even){background:#eef4f6}
select,input,button{accent-color:#00796d;font:inherit;padding:.4rem;max-width:100%}input{display:block;width:100%}output{display:block;margin-top:.6rem;font-weight:600}footer{padding:2rem 0 4rem}
@media(max-width:870px){main{display:block;padding:0 5%}aside{position:static;margin-top:1.5rem}aside a{display:inline-block;margin-right:.75rem}aside b{display:none}aside:not(:focus-within){overflow-x:auto;white-space:nowrap}nav{font-size:.9rem}figure{margin:1.2rem -.5rem;padding:.6rem}section{padding:2rem 0}}
@media print{nav,aside,.interactive{display:none}main{display:block}section{break-before:page}figure,table{break-inside:avoid}}
</style></head><body><nav><a href="./index.html">← Dashboard</a><a href="./study.pdf" download>Download paper ↓</a></nav><main><aside><b>Contents</b>"""
    ]
    for i, (k, *_) in enumerate(pages, 1):
        html.append(f'<a href="#s{i}">{i:02}　{escape(k)}</a>')
    html.append("</aside><article>")
    for i, (k, h, l, parts) in enumerate(pages, 1):
        tag = "h1" if i == 1 else "h2"
        html.append(
            f'<section id="s{i}"><header>{i:02}　/　{escape(k)}</header><{tag}>{escape(h)}</{tag}><p class="lead">{escape(l)}</p>'
        )
        for kind, args in parts:
            s = args[0]
            if kind in ("h", "p", "n", "ref"):
                tag = {"h": "h3", "p": "p", "n": "p", "ref": "small"}[kind]
                css = ' class="box"' if kind == "n" else ""
                html.append(f"<{tag}{css}>{escape(s)}</{tag}>")
            elif kind == "t":
                head = "".join("<th>" + escape(cell) + "</th>" for cell in s)
                rows = "".join(
                    "<tr>"
                    + "".join("<td>" + escape(cell) + "</td>" for cell in row)
                    + "</tr>"
                    for row in args[1]
                )
                html.append(
                    f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
                )
            elif kind == "f":
                src = f"./figures/{s}.png"
                html.append(
                    f'<figure><a href="{src}"><img src="{src}" alt="{escape(args[1])}"></a><figcaption>{escape(args[1])} <a href="{src}" download>Save figure</a></figcaption></figure>'
                )
                if s == "cutoff":
                    html.append(
                        '<div class="interactive"><label>Explore the high-risk cutoff <input id="cut" type="range" min="5" max="90" value="30"></label><output id="errors" for="cut"></output></div>'
                    )
        if i == 9:
            html.append(
                '<div class="interactive"><label>Forecast quarter　<select id="quarter"></select></label><output id="detail" for="quarter"></output><a href="./quarters.csv">Download forecast data</a></div>'
            )
        html.append("</section>")
    html.append(
        f'<footer><a href="{repo}">Code and data</a>　·　<a href="{repo}/issues/1">Review request</a>　·　<a href="#s1">Back to top ↑</a></footer></article></main>'
    )
    html.append(
        "<script>const rows="
        + q.to_json(orient="records")
        + ",counts="
        + json.dumps(r["thresholds"])
        + ";"
    )
    html.append("""
const byId=id=>document.getElementById(id),cut=byId('cut'),menu=byId('quarter');
cut.oninput=()=>{const v=counts[cut.value];byId('errors').textContent=cut.value+'% cutoff · '+v.fp+' false alarms · '+v.fn+' missed defaults'};
cut.oninput();
rows.forEach((v,i)=>menu.add(new Option(v.target.slice(0,4)+' Q'+Math.ceil(+v.target.slice(5,7)/3),i)));
menu.onchange=()=>{const v=rows[menu.value];byId('detail').textContent='Observed '+v.actual.toFixed(3)+'% · Linear '+v.linear.toFixed(3)+'% · Persistence '+v.persistence.toFixed(3)+'%'};
menu.value=rows.length-1;menu.onchange();
const links=[...document.querySelectorAll('aside a')];
function mark(){let n=0;links.forEach((a,i)=>{if(document.querySelector(a.hash).getBoundingClientRect().top<140)n=i});links.forEach((a,i)=>a.classList.toggle('active',i===n))}
window.addEventListener('scroll',mark,{passive:true});mark()
</script></body></html>""")
    (out / "study.html").write_text("\n".join(html))


render_web()
