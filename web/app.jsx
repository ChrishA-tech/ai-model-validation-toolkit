import React, { useState } from "react";
import { createRoot } from "react-dom/client";
const root = createRoot(document.querySelector("#root"));
const fmt = (n) => n.toFixed(3),
  pct = (n) => (100 * n).toFixed(1) + "%";
function Card({ title, children }) {
  return (
    <article>
      <h2>{title}</h2>
      {children}
    </article>
  );
}
function Stats({ items }) {
  return (
    <section className="stats">
      {Object.entries(items).map(([k, v]) => (
        <article key={k}>
          <small>{k}</small>
          <b>{v}</b>
        </article>
      ))}
    </section>
  );
}
function Table({ rows, cols }) {
  return (
    <table>
      <thead>
        <tr>
          {cols.map((c) => (
            <th key={c}>{c}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(([label, ...values]) => (
          <tr key={label}>
            <td>{label}</td>
            {values.map((v, i) => (
              <td key={i}>{v}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
function Bars({ items }) {
  let sorted = Object.entries(items).sort(
    (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
  );
  return sorted.slice(0, 10).map(([k, v]) => (
    <div key={k} className="bar">
      {k}
      <i
        style={{
          width: 100 * Math.abs(v / sorted[0][1]) + "%",
          background: v < 0 ? "#c46a39" : "",
        }}
      />
      {fmt(v)}
    </div>
  ));
}
function App({ d }) {
  const [tab, T] = useState(0),
    [model, M] = useState("XGBoost"),
    [c, C] = useState(0),
    [t, H] = useState(30),
    [s, S] = useState("Combined");
  const m = d.metrics[model],
    e = d.cases[c],
    q = d.scenarios[s],
    r = d.thresholds[t];
  return (
    <>
      <header>
        <b>◩ &nbsp; VALIDATION DESK</b>
        <a href="/report.pdf">↓ Report PDF</a>
      </header>
      <main>
        <strong>HOLD · RESEARCH ONLY</strong>
        <h1>Credit card default</h1>
        <small>
          Taiwan · 2005 cohort &nbsp; / &nbsp; 30,000 accounts &nbsp; / &nbsp;{" "}
          {d.sizes[2]} held out &nbsp; / &nbsp; XGBoost reference
        </small>
        <nav>
          {[
            "Overview",
            "Calibration",
            "Explainability",
            "Stress & drift",
            "Group review",
            "Governance",
          ].map((k, i) => (
            <button key={k} onClick={() => T(i)} aria-pressed={i === tab}>
              {k}
            </button>
          ))}
        </nav>
        {tab === 0 && (
          <>
            <Stats
              items={{
                "ROC AUC": fmt(d.metrics.XGBoost.auc),
                "Observed default": pct(d.observed),
                "Mean prediction": pct(d.mean),
                "Score PSI": fmt(d.score_shift.psi),
              }}
            />
            <section>
              <Card title="Model comparison">
                <Table
                  cols={["Model", "AUC", "Gini", "KS", "Brier"]}
                  rows={Object.entries(d.metrics).map(([k, v]) => [
                    k,
                    ...[v.auc, v.gini, v.ks, v.brier].map(fmt),
                  ])}
                />
                <p>
                  Platt and isotonic adjust XGBoost. Lower Brier indicates
                  better probability accuracy.
                </p>
              </Card>
              <Card title="Top risk drivers">
                <Bars items={d.shap} />
                <small>Mean absolute TreeSHAP · log-odds</small>
              </Card>
            </section>
            <Card title="Temporal proxy backtest">
              <p>
                Train on April to August features with a September delay
                label ({d.temporal.train_n} accounts), test on May to
                September features against October default (
                {d.temporal.test_n} different accounts). Related labels,
                not identical, so stability evidence only.
              </p>
              <Table
                cols={["Model", "Temporal AUC", "Brier"]}
                rows={[
                  ["XGBoost", fmt(d.temporal.xgboost.auc), fmt(d.temporal.xgboost.brier)],
                  ["Logistic", fmt(d.temporal.logistic.auc), fmt(d.temporal.logistic.brier)],
                ]}
              />
              <p>
                Bootstrap AUC gain interval {fmt(d.bootstrap_auc_ci[0])} to{" "}
                {fmt(d.bootstrap_auc_ci[1])}. Error checks:{" "}
                {d.checks.missing_corrupt.missing} missing cells,{" "}
                {d.checks.leakage_train_test.profile_overlap} split profile
                overlap, degradation flags{" "}
                {d.checks.degradation_flags.length}, calibration flags{" "}
                {d.checks.calibration_flags.length}.
              </p>
            </Card>
            <Card title="Repeated grouped splits">
              <p>
                {d.repeated_splits.repeats} grouped repeats, profile overlap{" "}
                {d.repeated_splits.profile_overlap_max}. Complements the
                held-out, bootstrap and DeLong results.
              </p>
              <Table
                cols={["Model", "AUC mean", "SD", "95% interval", "Brier mean"]}
                rows={Object.entries(d.repeated_splits.models).map(([k, v]) => [
                  k,
                  fmt(v.auc.mean),
                  fmt(v.auc.sd),
                  fmt(v.auc.ci95[0]) + " to " + fmt(v.auc.ci95[1]),
                  fmt(v.brier.mean),
                ])}
              />
              <p>
                XGBoost minus logistic AUC gain mean{" "}
                {fmt(d.repeated_splits.auc_gain_xgboost_minus_logistic.mean)},
                interval{" "}
                {fmt(d.repeated_splits.auc_gain_xgboost_minus_logistic.ci95[0])}{" "}
                to{" "}
                {fmt(d.repeated_splits.auc_gain_xgboost_minus_logistic.ci95[1])}.
              </p>
            </Card>
            <Card title="TensorFlow challenger checks">
              <Table
                cols={["Check", "Value"]}
                rows={[
                  ["AUC", fmt(d.metrics.TensorFlow.auc)],
                  ["ECE", fmt(d.tensorflow_checks.calibration.ece)],
                  ["Brier", fmt(d.tensorflow_checks.calibration.brier)],
                  [
                    "Score PSI train to test",
                    fmt(d.tensorflow_checks.score_drift_train_to_test.psi),
                  ],
                  [
                    "Disparate impact ratio",
                    fmt(d.tensorflow_checks.fairness.disparate_impact_ratio),
                  ],
                  [
                    "Equal opportunity gap",
                    pct(d.tensorflow_checks.fairness.equal_opportunity_gap),
                  ],
                ]}
              />
              <p>
                Same split and feature contract as the other models.
                Reliability bins are on the Calibration tab. Group checks are
                unadjusted.
              </p>
            </Card>
            <Card title="Threshold explorer">
              <label>
                High-risk cutoff {t}%{" "}
                <input
                  type="range"
                  min="5"
                  max="90"
                  value={t}
                  onChange={(a) => H(a.target.value)}
                />
              </label>
              <p>
                {r.fp} false alarms · {r.fn} missed defaults · {pct(r.low)}{" "}
                below cutoff
              </p>
            </Card>
          </>
        )}
        {tab === 1 && (
          <section>
            <Card title="Reliability curve">
              <select
                aria-label="Model"
                value={model}
                onChange={(a) => M(a.target.value)}
              >
                {Object.keys(d.metrics).map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
              <svg
                viewBox="-18 -8 240 235"
                aria-label="Observed versus predicted rates"
              >
                <path d="M0 0V200H200" fill="none" stroke="#899" />
                <path d="M0 200L200 0" stroke="#899" strokeDasharray="5 4" />
                <polyline
                  points={m.bins
                    .map(([x, y]) => [200 * x, 200 - 200 * y].join(","))
                    .join(" ")}
                  fill="none"
                  stroke="#008972"
                  strokeWidth="2"
                />
                {m.bins.map(([x, y, n]) => (
                  <circle
                    key={x}
                    cx={200 * x}
                    cy={200 - 200 * y}
                    r="3"
                    fill="#008972"
                  >
                    <title>{n} cases</title>
                  </circle>
                ))}
              </svg>
              Predicted (x) and observed (y), both 0-100%. Dashed line shows
              perfect calibration.
            </Card>
            <Card title={"ECE " + fmt(m.ece)}>
              <Table
                cols={["Predicted", "Observed", "Cases"]}
                rows={m.bins.map(([x, y, n]) => [pct(x), pct(y), n])}
              />
            </Card>
          </section>
        )}
        {tab === 2 && (
          <section>
            <Card title="Local TreeSHAP">
              <select
                aria-label="Error case"
                value={c}
                onChange={(a) => C(a.target.value)}
              >
                {d.cases.map((v, i) => (
                  <option key={i} value={i}>
                    {i + 1} · {v.kind} · {pct(v.score)}
                  </option>
                ))}
              </select>
              <p>
                Ten most confident errors of each type at 30%. Teal increases
                log-odds and orange reduces them. Top ten contributions shown.
              </p>
              <p>
                Base logit {fmt(e.base)} · predicted default {pct(e.score)}
              </p>
            </Card>
            <Card title="Signed contributions">
              <Bars items={e.values} />
            </Card>
          </section>
        )}
        {tab === 3 && (
          <section>
            <Card title="Synthetic scenario">
              <select
                aria-label="Shock"
                value={s}
                onChange={(a) => S(a.target.value)}
              >
                {Object.keys(d.scenarios).map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
              <Stats
                items={{
                  "Mean risk": pct(q.mean),
                  "Changed flags": q.flips,
                  "Score PSI": fmt(q.psi),
                }}
              />
              Payment squeeze cuts the latest payment 30%. Arrears adds one
              delay level from at least zero. Combined halves the payment and
              adds two levels. Outcomes are unknown.
            </Card>
            <Card title="Feature stability">
              <Table
                cols={["Feature", "CSI", "KS", "Wasserstein"]}
                rows={Object.entries(d.drift).map(([k, v]) => [
                  k,
                  fmt(v.psi),
                  fmt(v.ks),
                  fmt(v.wasserstein),
                ])}
              />
            </Card>
          </section>
        )}
        {tab === 4 && (
          <Card title="Outcome audit at 30%">
            <Table
              cols={[
                "Group",
                "Cases",
                "Below cutoff",
                "Opportunity",
                "FP",
                "FN",
              ]}
              rows={Object.entries(d.groups).map(([k, v]) => [
                k,
                v.n,
                pct(v.low),
                pct(v.opportunity),
                v.fp,
                v.fn,
              ])}
            />
            <p>
              Female-to-male disparate impact ratio {fmt(d.fairness.disparate_impact_ratio)}. Equal opportunity gap, the difference in
              low-risk classification among non-defaults{" "}
              {(100 * d.gap).toFixed(2)} percentage points. Unadjusted
              historical estimates cannot establish fairness.
            </p>
          </Card>
        )}
        {tab === 5 && (
          <section>
            <Card title="Findings and remediation tracker">
              <Table
                cols={["Finding", "Severity", "Owner", "Status"]}
                rows={[
                  ["No contemporary out-of-time labels", "High", "Data owner", "Open"],
                  ["No independent sign-off", "High", "Validator", "Open"],
                  ["Fairness evidence descriptive only", "High", "Compliance", "Open"],
                  ["Mid-range calibration runs low", "Medium", "Developer", "Open"],
                  ["Stress scenarios synthetic", "Medium", "Validator", "Open"],
                  ["PyTorch calibration weaker", "Low", "Developer", "Monitoring"],
                ]}
              />
              <p>
                Decision HOLD. Full register in docs/risk-register.md.
                Alignment awareness only for PRA SS1/23 and SR 11-7, no
                compliance claim.
              </p>
            </Card>
            <Card title="US context only">
              <Table
                cols={["FRED series", "Observation", "Rate"]}
                rows={Object.entries(d.fred).map(([k, [date, v]]) => [
                  k,
                  date,
                  v + "%",
                ])}
              />
              Excluded from all borrower models. {d.provenance.fred}. Taiwan
              and South German credit data are historical research datasets,
              not real time.
            </Card>
          </section>
        )}
        <footer>
          UCI · Default of Credit Card Clients &nbsp; / &nbsp; v2.1.0 ·
          Historical analysis only
        </footer>
      </main>
    </>
  );
}
fetch("/api/review")
  .then((res) => {
    if (!res.ok) throw Error();
    return res.json();
  })
  .then((d) => root.render(<App d={d} />))
  .catch(() =>
    root.render(
      <main>Evidence unavailable. Check the validation run and refresh.</main>,
    ),
  );
