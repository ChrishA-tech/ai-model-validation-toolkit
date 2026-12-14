"""Taiwan default research. The XGBoost specification is fixed before test evaluation."""

import argparse
import hashlib
import io
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp, norm, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import DMatrix, XGBClassifier

import checks
from sources import DATA, fetch, macro
from validate import psi

OUT = Path("reports")
FEATURES = [
    "LIMIT_BAL",
    "PAY_0",
    *[f"PAY_{i}" for i in range(2, 7)],
    *[f"BILL_AMT{i}" for i in range(1, 7)],
    *[f"PAY_AMT{i}" for i in range(1, 7)],
]
HASHES = {
    350: "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
    522: "0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551",
}


def archive(key):
    raw = (DATA / f"{key}.zip").read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[key]:
        raise ValueError("Untrusted dataset")
    return zipfile.ZipFile(io.BytesIO(raw))


def load():
    with archive(350) as z:
        df = pd.read_excel(io.BytesIO(z.read(z.namelist()[0])), header=1)
    if (
        df.shape != (30000, 25)
        or not df.ID.is_unique
        or df.isna().any().any()
        or df.columns[-1] != "default payment next month"
    ):
        raise ValueError("Taiwan contract failed")
    return df[FEATURES], df.iloc[:, -1].to_numpy(), df.SEX.to_numpy()


def split(x, y, seed=217):
    if (
        list(x) != FEATURES
        or not np.isfinite(x).all().all()
        or (x.LIMIT_BAL <= 0).any()
    ):
        raise ValueError("Invalid feature contract")
    if len(x) != len(y) or set(y) != {0, 1} or not 0.05 < y.mean() < 0.95:
        raise ValueError("Check target balance")
    groups = pd.util.hash_pandas_object(x, index=False)

    def partition(idx, fraction):
        a, b = next(
            GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(
                idx, groups=groups.iloc[idx]
            )
        )
        return idx[a], idx[b]

    dev, test = partition(np.arange(len(x)), 0.2)
    train, cal = partition(dev, 0.25)
    return train, cal, test


def delong(y, a, b):
    def influence(p):
        pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])

        def mid(ref, v):
            return (np.searchsorted(ref, v) + np.searchsorted(ref, v, side="right")) / (
                2 * len(ref)
            )

        return mid(neg, p[y == 1]), 1 - mid(pos, p[y == 0])

    diff = [x - z for x, z in zip(influence(a), influence(b))]
    delta = float(diff[0].mean())
    se = np.sqrt(sum(np.var(d, ddof=1) / len(d) for d in diff))
    return [
        delta,
        delta - 1.96 * se,
        delta + 1.96 * se,
        float(2 * norm.sf(abs(delta) / se)) if se else float(delta == 0),
    ]


def assess(y, p):
    if (
        len(y) != len(p)
        or set(y) != {0, 1}
        or not np.isfinite(p).all()
        or min(p) < 0
        or max(p) > 1
    ):
        raise ValueError("Invalid probability or class")
    auc = roc_auc_score(y, p)
    bins = []
    for i in range(10):
        mask = np.minimum((p * 10).astype(int), 9) == i
        if mask.any():
            bins.append([float(p[mask].mean()), float(y[mask].mean()), int(mask.sum())])
    return {
        "auc": auc,
        "gini": 2 * auc - 1,
        "ks": float(ks_2samp(p[y == 0], p[y == 1], method="asymp").statistic),
        "ap": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "ece": sum(abs(a - b) * n for a, b, n in bins) / len(y),
        "bins": bins,
    }


def rates(y, p, t=0.3):
    high = p >= t
    return {
        "n": len(y),
        "low": float((~high).mean()),
        "opportunity": float((~high[y == 0]).mean()),
        "fp": int(high[y == 0].sum()),
        "fn": int((~high[y == 1]).sum()),
    }


def monitor(refresh):
    result = {}
    for name in ["UNRATE", "FEDFUNDS", "DRCCLACBS"]:
        path = DATA / (name + ".csv")
        raw = (
            fetch("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + name)
            if refresh
            else path.read_bytes()
        )
        f = macro(raw) if name == "DRCCLACBS" else pd.read_csv(io.BytesIO(raw))
        dates = pd.to_datetime(f.observation_date)
        if (
            list(f) != ["observation_date", name]
            or len(f) < 2
            or pd.isna(f[name].iloc[-1])
            or not f[name].dropna().between(0, 100).all()
            or dates.max() > pd.Timestamp.today()
            or (
                name != "DRCCLACBS"
                and (
                    not dates.dt.is_month_start.all()
                    or not dates.diff().iloc[1:].dt.days.between(28, 31).all()
                )
            )
        ):
            raise ValueError(name)
        result[name] = [str(f.observation_date.iloc[-1]), float(f[name].iloc[-1])]
        if refresh:
            tmp = path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(path)
    return result


def south():
    with archive(522) as z:
        f = pd.read_csv(z.open("SouthGermanCredit.asc"), sep=r"\s+")
    x = f[["laufzeit", "hoehe", "rate", "bishkred"]]
    y = 1 - f.kredit.to_numpy()
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=217).split(
            x, groups=pd.util.hash_pandas_object(x, index=False)
        )
    )
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x.iloc[a], y[a])
    return dict(n=len(b), **assess(y[b], model.predict_proba(x.iloc[b])[:, 1]))


def torch_scores(x, y, tr, te):
    """Fixed small MLP challenger. CPU only, single thread, seeded."""
    import torch
    from torch import nn

    torch.manual_seed(217)
    torch.set_num_threads(1)
    scaler = StandardScaler().fit(x.iloc[tr])
    train = torch.tensor(scaler.transform(x.iloc[tr]), dtype=torch.float32)
    test = torch.tensor(scaler.transform(x.iloc[te]), dtype=torch.float32)
    labels = torch.tensor(y[tr], dtype=torch.float32)
    if not torch.isfinite(train).all() or not torch.isfinite(test).all():
        raise ValueError("Non-finite input to PyTorch challenger")
    net = nn.Sequential(
        nn.Linear(train.shape[1], 32),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
    # No class weighting: it inflates probabilities and breaks calibration.
    loss_fn = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
    generator = torch.Generator().manual_seed(217)
    net.train()
    for _ in range(30):
        order = torch.randperm(len(train), generator=generator)
        for start in range(0, len(train), 256):
            idx = order[start : start + 256]
            optimiser.zero_grad()
            loss = loss_fn(net(train[idx]).ravel(), labels[idx])
            if not torch.isfinite(loss):
                raise ValueError("PyTorch challenger loss diverged")
            loss.backward()
            optimiser.step()
    net.eval()
    with torch.no_grad():
        scores = torch.sigmoid(net(test).ravel()).numpy().astype(float)
    if not np.isfinite(scores).all():
        raise ValueError("PyTorch challenger produced invalid scores")
    return scores


def _load_tensorflow():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow challenger unavailable: install tensorflow-cpu "
            "from requirements.txt"
        ) from exc
    return tf


def _validate_weights(weights):
    if not weights or not all(np.isfinite(np.asarray(w)).all() for w in weights):
        raise ValueError("TensorFlow challenger artefact has invalid weights")
    return True


def tensorflow_predictor(x, y, tr, seed=217, epochs=30):
    """Fixed small Keras MLP challenger. CPU only, seeded.

    Mirrors the PyTorch challenger scale and training settings so the
    framework comparison is like for like. Returns a predict function
    that validates inputs, weights and outputs on every call.
    """
    scaler = StandardScaler().fit(x.iloc[tr])
    train = scaler.transform(x.iloc[tr]).astype(np.float32)
    if not np.isfinite(train).all():
        raise ValueError("Non-finite input to TensorFlow challenger")
    tf = _load_tensorflow()
    tf.keras.utils.set_random_seed(seed)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    keras = tf.keras
    net = keras.Sequential(
        [
            keras.Input(shape=(train.shape[1],)),
            keras.layers.Dense(
                32, activation="relu", kernel_regularizer=keras.regularizers.l2(0.0001)
            ),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(
                16, activation="relu", kernel_regularizer=keras.regularizers.l2(0.0001)
            ),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    # No class weighting: it inflates probabilities and breaks calibration.
    net.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
    )
    history = net.fit(
        train,
        y[tr].astype(np.float32),
        epochs=epochs,
        batch_size=256,
        shuffle=True,
        verbose=0,
    )
    losses = history.history.get("loss", [])
    if not losses or not np.isfinite(losses).all():
        raise ValueError("TensorFlow challenger loss diverged")
    _validate_weights(net.get_weights())

    def predict(frame):
        _validate_weights(net.get_weights())
        values = scaler.transform(frame).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite input to TensorFlow challenger")
        scores = net.predict(values, batch_size=1024, verbose=0).ravel().astype(float)
        if (
            len(scores) != len(frame)
            or not np.isfinite(scores).all()
            or scores.min() < 0
            or scores.max() > 1
        ):
            raise ValueError("TensorFlow challenger produced invalid scores")
        return scores

    return predict


def tensorflow_scores(x, y, tr, te, seed=217, epochs=30):
    return tensorflow_predictor(x, y, tr, seed=seed, epochs=epochs)(x.iloc[te])


def temporal(x, y):
    """Out-of-time proxy backtest on the monthly feature windows.

    Train snapshot uses April to August 2005 features and a September
    delay label (PAY_0 of at least one month). Test snapshot uses May
    to September features and the October default label. Accounts are
    split in half so no account appears on both sides. The two labels
    are related but not identical, so this is a temporal stability
    check, not a like-for-like out-of-time validation.
    """
    early = ["LIMIT_BAL", *[f"PAY_{i}" for i in range(2, 7)],
             *[f"BILL_AMT{i}" for i in range(2, 7)],
             *[f"PAY_AMT{i}" for i in range(2, 7)]]
    late = ["LIMIT_BAL", "PAY_0", *[f"PAY_{i}" for i in range(2, 6)],
            *[f"BILL_AMT{i}" for i in range(1, 6)],
            *[f"PAY_AMT{i}" for i in range(1, 6)]]
    delay = (x.PAY_0 >= 1).to_numpy().astype(int)
    hashes = pd.util.hash_pandas_object(x[late], index=False)
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=217).split(
            x, groups=hashes
        )
    )
    checks.leakage(hashes.iloc[a], hashes.iloc[b])
    model = XGBClassifier(
        random_state=217, n_estimators=100, n_jobs=1, max_depth=4,
        learning_rate=0.07,
    ).fit(x[early].iloc[a].to_numpy(), delay[a])
    scores = model.predict_proba(x[late].iloc[b].to_numpy())[:, 1]
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    baseline.fit(x[early].iloc[a].to_numpy(), delay[a])
    base_scores = baseline.predict_proba(x[late].iloc[b].to_numpy())[:, 1]
    return {
        "train_n": int(len(a)),
        "test_n": int(len(b)),
        "train_positive_rate": float(delay[a].mean()),
        "test_positive_rate": float(y[b].mean()),
        "xgboost": assess(y[b], scores),
        "logistic": assess(y[b], base_scores),
        "label_note": "September delay proxy train label, October default test label",
    }


def bootstrap(y, a, b, replicates=1000):
    """Paired percentile interval for the AUC difference b minus a."""
    rng = np.random.default_rng(217)
    samples = []
    for _ in range(replicates):
        idx = rng.integers(len(y), size=len(y))
        if np.unique(y[idx]).size == 2:
            samples.append(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
    if len(samples) < 0.95 * replicates:
        raise ValueError("Insufficient valid bootstrap replicates")
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def _summary(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = 1.96 * sd / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return {
        "mean": mean,
        "sd": sd,
        "ci95": [mean - half, mean + half],
        "min": float(values.min()),
        "max": float(values.max()),
        "n": int(len(values)),
    }


def repeated_splits(x, y, repeats=10, factories=None):
    """Repeated grouped splits for split-choice uncertainty.

    Each repeat re-partitions with a new seed using the same grouped
    train, calibration and test proportions as the main split, trains
    on the train part only and scores the test part. Identical
    profiles never straddle train and test. A failed repeat is
    recorded in failures, never silently dropped. This complements
    the held-out, bootstrap and DeLong results, it does not replace
    them.
    """
    if repeats < 2:
        raise ValueError("Repeated splits need at least 2 repeats")
    if factories is None:
        opts = {"random_state": 217, "n_estimators": 100, "n_jobs": 1}
        factories = {
            "Logistic": lambda: make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000)
            ),
            "XGBoost": lambda: XGBClassifier(
                **opts, max_depth=4, learning_rate=0.07
            ),
            "CatBoost": lambda: CatBoostClassifier(
                iterations=100,
                random_seed=217,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            ),
            "LightGBM": lambda: LGBMClassifier(**opts, verbosity=-1),
        }
    hashes = pd.util.hash_pandas_object(x, index=False)
    per_model = {name: {"auc": [], "brier": []} for name in factories}
    gains = []
    failures = []
    overlaps = []
    sizes = []
    for repeat in range(repeats):
        seed = 217 + repeat
        tr, ca, te = split(x, y, seed=seed)
        overlaps.append(
            checks.leakage(hashes.iloc[tr], hashes.iloc[te])["profile_overlap"]
        )
        sizes.append([len(tr), len(ca), len(te)])
        repeat_auc = {}
        for name, factory in factories.items():
            try:
                model = factory()
                model.fit(x.iloc[tr], y[tr])
                scores = model.predict_proba(x.iloc[te])[:, 1].astype(float)
                measured = assess(y[te], scores)
            except Exception as exc:
                failures.append(
                    {"repeat": repeat, "seed": seed, "model": name, "error": str(exc)}
                )
                continue
            per_model[name]["auc"].append(measured["auc"])
            per_model[name]["brier"].append(measured["brier"])
            repeat_auc[name] = measured["auc"]
        if "XGBoost" in repeat_auc and "Logistic" in repeat_auc:
            gains.append(repeat_auc["XGBoost"] - repeat_auc["Logistic"])
    for name, values in per_model.items():
        if len(values["auc"]) < max(2, int(0.8 * repeats)):
            raise ValueError(
                f"Repeated splits: {name} succeeded in only "
                f"{len(values['auc'])} of {repeats} repeats"
            )
    if len(gains) < 2:
        raise ValueError("Repeated splits: insufficient paired AUC gains")
    return {
        "repeats": repeats,
        "seeds": [217 + i for i in range(repeats)],
        "sizes_first_repeat": sizes[0],
        "profile_overlap_max": int(max(overlaps)),
        "models": {
            name: {
                "auc": _summary(values["auc"]),
                "brier": _summary(values["brier"]),
                "auc_values": [float(v) for v in values["auc"]],
            }
            for name, values in per_model.items()
        },
        "auc_gain_xgboost_minus_logistic": _summary(gains),
        "failures": failures,
        "note": (
            "Grouped splits, train part only, complements held-out, "
            "bootstrap and DeLong results"
        ),
    }


def shift(a, b):
    return {
        "ks": float(ks_2samp(a, b, method="asymp").statistic),
        "wasserstein": float(wasserstein_distance(a, b)),
        "psi": psi(a, b),
    }


def run(refresh=False):
    fred = monitor(refresh)
    x, y, sex = load()
    tr, ca, te = split(x, y)
    test = x.iloc[te]
    yt = y[te]
    opts = {"random_state": 217, "n_estimators": 100, "n_jobs": 1}
    tree = XGBClassifier(**opts, max_depth=4, learning_rate=0.07)
    models = {
        "XGBoost": tree,
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Forest": RandomForestClassifier(**opts, min_samples_leaf=15),
        "LightGBM": LGBMClassifier(**opts, verbosity=-1),
        "CatBoost": CatBoostClassifier(
            iterations=100,
            random_seed=217,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        ),
    }
    scores = {}
    for name, model in models.items():
        model.fit(x.iloc[tr], y[tr])
        scores[name] = model.predict_proba(test)[:, 1].astype(float)
    scores["PyTorch"] = torch_scores(x, y, tr, te)
    tf_predict = tensorflow_predictor(x, y, tr)
    scores["TensorFlow"] = tf_predict(test)
    tf_train_scores = tf_predict(x.iloc[tr])
    margin = lambda f: tree.predict(f, output_margin=True).reshape(-1, 1)
    mc, mt = margin(x.iloc[ca]), margin(test)
    scores["Platt"] = LogisticRegression().fit(mc, y[ca]).predict_proba(mt)[:, 1]
    scores["Isotonic"] = (
        IsotonicRegression(out_of_bounds="clip")
        .fit(mc.ravel(), y[ca])
        .predict(mt.ravel())
    )
    p = scores["XGBoost"]
    metrics = {k: assess(yt, v) for k, v in scores.items()}
    phi = tree.get_booster().predict(DMatrix(test), pred_contribs=True)
    np.testing.assert_allclose(phi.sum(axis=1), mt.ravel(), atol=1e-5)
    global_shap = dict(
        zip(FEATURES, abs(phi[:, :-1]).mean(axis=0).astype(float).tolist())
    )
    cases = []
    for label, idx in [
        ("False alarm", np.flatnonzero((yt == 0) & (p >= 0.3))),
        ("Miss", np.flatnonzero((yt == 1) & (p < 0.3))),
    ]:
        for i in idx[np.argsort(-abs(yt[idx] - p[idx]))[:10]]:
            cases.append(
                {
                    "kind": label,
                    "score": p[i],
                    "base": float(phi[i, -1]),
                    "values": dict(zip(FEATURES, phi[i, :-1].tolist())),
                }
            )
    groups = {
        name: rates(yt[sex[te] == code], p[sex[te] == code])
        for code, name in [(1, "Male"), (2, "Female")]
    }
    m, w = groups.values()
    tf_groups = {
        name: rates(yt[sex[te] == code], scores["TensorFlow"][sex[te] == code])
        for code, name in [(1, "Male"), (2, "Female")]
    }
    tm, tw = tf_groups.values()
    scenarios = {}
    for name, factor, delay in [
        ("Payment squeeze", 0.7, 0),
        ("Arrears", 1, 1),
        ("Combined", 0.5, 2),
    ]:
        shock = test.copy()
        shock["PAY_AMT1"] = (shock.PAY_AMT1 * factor).round().astype(int)
        if delay:
            shock["PAY_0"] = np.minimum(8, np.maximum(0, shock.PAY_0) + delay)
        q = tree.predict_proba(shock)[:, 1]
        scenarios[name] = dict(
            mean=float(q.mean()),
            flips=int(((q >= 0.3) != (p >= 0.3)).sum()),
            **shift(p, q),
        )
    drift = {k: shift(x.iloc[tr][k], test[k]) for k in FEATURES}
    hashes = pd.util.hash_pandas_object(x, index=False)
    audit = {
        "schema": checks.schema(x, FEATURES),
        "missing_corrupt": checks.missing_corrupt(x),
        "duplicates": checks.duplicates(x),
        "imbalance": checks.imbalance(y),
        "leakage_train_test": checks.leakage(hashes.iloc[tr], hashes.iloc[te]),
        "leakage_train_calibration": checks.leakage(hashes.iloc[tr], hashes.iloc[ca]),
        "serving_contract": checks.serving_contract(list(test.columns), FEATURES),
        "degradation_flags": checks.degradation(
            metrics["Logistic"], metrics["XGBoost"]
        ),
        "calibration_flags": checks.calibration_deterioration(
            metrics["Logistic"], metrics["XGBoost"]
        ),
    }
    result = {
        "sizes": list(map(len, [tr, ca, te])),
        "duplicates": int(x.duplicated().sum()),
        "mean": float(p.mean()),
        "observed": float(yt.mean()),
        "metrics": metrics,
        "delong": delong(yt, p, scores["Logistic"]),
        "bootstrap_auc_ci": bootstrap(yt, scores["Logistic"], p),
        "repeated_splits": repeated_splits(x, y, repeats=10),
        "tensorflow_checks": {
            "calibration": {
                "ece": metrics["TensorFlow"]["ece"],
                "brier": metrics["TensorFlow"]["brier"],
                "bins": metrics["TensorFlow"]["bins"],
                "worst_bin_gap": max(
                    abs(a - b) for a, b, n in metrics["TensorFlow"]["bins"]
                ),
            },
            "score_drift_train_to_test": shift(tf_train_scores, scores["TensorFlow"]),
            "fairness": {
                "groups": tf_groups,
                "disparate_impact_ratio": tw["low"] / tm["low"],
                "equal_opportunity_gap": tw["opportunity"] - tm["opportunity"],
                "note": "Female versus male at 30 percent cutoff, unadjusted",
            },
            "degradation_flags": checks.degradation(
                metrics["Logistic"], metrics["TensorFlow"]
            ),
            "calibration_flags": checks.calibration_deterioration(
                metrics["Logistic"], metrics["TensorFlow"]
            ),
        },
        "provenance": {
            "taiwan": "Historical research data, Taiwan 2005 cohort, UCI dataset 350, not real time",
            "south_german": "Historical research data, UCI dataset 522, not real time",
            "fred": (
                "Live fetched from FRED at run time, retrieved "
                + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                + ", latest observation dates in fred field, context only"
                if refresh
                else "Committed FRED snapshot, latest observation dates in fred field, context only"
            ),
        },
        "temporal": temporal(x, y),
        "checks": audit,
        "fairness": {
            "disparate_impact_ratio": w["low"] / m["low"],
            "equal_opportunity_gap": w["opportunity"] - m["opportunity"],
            "note": "Female versus male at 30 percent cutoff, unadjusted",
        },
        "groups": groups,
        "ratio": w["low"] / m["low"],
        "gap": w["opportunity"] - m["opportunity"],
        "shap": global_shap,
        "cases": cases,
        "scenarios": scenarios,
        "drift": drift,
        "score_shift": shift(tree.predict_proba(x.iloc[tr])[:, 1], p),
        "south": south(),
        "fred": fred,
        "thresholds": {str(i): rates(yt, p, i / 100) for i in range(5, 91)},
    }
    OUT.mkdir(exist_ok=True)
    payload = json.dumps(result, allow_nan=False, indent=2)
    from evidence import export

    export(result)
    path = OUT / "risk.json"
    path.write_text(payload)
    (OUT / "risk.sha256").write_text(hashlib.sha256(payload.encode()).hexdigest())
    print(result["sizes"], metrics["XGBoost"], result["delong"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    result = run(args.refresh)
    if args.track:
        import mlflow

        mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
        mlflow.set_experiment("Taiwan validation")
        with mlflow.start_run():
            mlflow.log_params({"seed": 217, "dataset": HASHES[350], "trees": 100})
            for name, metrics in result["metrics"].items():
                mlflow.log_metrics(
                    {name + "_" + k: v for k, v in metrics.items() if k != "bins"}
                )
            mlflow.log_artifact(str(OUT / "risk.json"))
