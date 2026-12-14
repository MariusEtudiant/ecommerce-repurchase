"""Trains and compares the models on a time split, then refits the chosen one and evaluates it once on the test cutoff."""
import hashlib
import json
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .data import CACHE, MODELS_DIR, ROOT, clean, load_raw
from .features import FEATURES, HORIZON_DAYS, build_many

REPORTS_DIR = ROOT / "reports"

TRAIN_CUTOFFS = pd.date_range("2010-04-01", "2010-12-01", freq="MS")
VALID_CUTOFF = pd.Timestamp("2011-03-01")
REFIT_CUTOFFS = pd.date_range("2010-04-01", "2011-06-01", freq="MS")
TEST_CUTOFF = pd.Timestamp("2011-09-01")
SKEWED = ["recency_days", "tenure_days", "n_orders", "n_orders_90d", "n_orders_365d", "revenue", "revenue_90d", "avg_basket", "n_products", "days_between_orders"]


class RecencyBaseline:
    """Rule a marketing team would use without a model: the more recent the last order, the likelier the next."""

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = 1 / (1 + X["recency_days"].to_numpy() / 30)
        return np.column_stack([1 - p, p])


def make_models() -> dict:
    log_scale = ColumnTransformer(
        [("log", make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p), StandardScaler()), SKEWED)],
        remainder="passthrough",
    )
    return {
        "recency_baseline": RecencyBaseline(),
        "logistic_regression": make_pipeline(log_scale, LogisticRegression(max_iter=1000)),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
            early_stopping=False, random_state=0,
        ),
    }


def metrics(y, p, top=0.2) -> dict:
    n_top = int(len(p) * top)
    top_idx = np.argsort(-p)[:n_top]
    precision_top = float(y[top_idx].mean())
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "precision_top20": precision_top,
        "lift_top20": precision_top / float(y.mean()),
        "base_rate": float(y.mean()),
        "n": int(len(y)),
    }


def reference_histogram(values: pd.Series) -> dict:
    values = values.dropna()
    edges = np.unique(values.quantile(np.linspace(0, 1, 11)))
    counts = np.histogram(values, bins=edges)[0]
    return {"edges": edges.tolist(), "share": (counts / counts.sum()).tolist()}


def main():
    tx = clean(load_raw())
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    train = build_many(tx, TRAIN_CUTOFFS)
    valid = build_many(tx, [VALID_CUTOFF])
    selection = {}
    for name, model in make_models().items():
        model.fit(train[FEATURES], train["label"])
        selection[name] = metrics(valid["label"].to_numpy(), model.predict_proba(valid[FEATURES])[:, 1])
        print(f"valid {name:<20} " + " ".join(f"{k}={v:.3f}" for k, v in selection[name].items() if k not in ("n",)))
    best = max(selection, key=lambda m: selection[m]["pr_auc"])

    refit = build_many(tx, REFIT_CUTOFFS)
    test = build_many(tx, [TEST_CUTOFF])
    y_test = test["label"].to_numpy()
    results = {}
    for name, model in make_models().items():
        model.fit(refit[FEATURES], refit["label"])
        p = model.predict_proba(test[FEATURES])[:, 1]
        results[name] = metrics(y_test, p)
        if name == best:
            final, p_best = model, p
        print(f"test  {name:<20} " + " ".join(f"{k}={v:.3f}" for k, v in results[name].items() if k not in ("n",)))

    frac_pos, mean_pred = calibration_curve(y_test, p_best, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.plot(mean_pred, frac_pos, marker="o")
    ax.set(xlabel="Probabilité prédite", ylabel="Taux de rachat observé", title=f"Calibration, test ({best})")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "calibration_test.png", dpi=120)

    joblib.dump(final, MODELS_DIR / "model.joblib")
    meta = {
        "model": best,
        "features": FEATURES,
        "horizon_days": HORIZON_DAYS,
        "train_cutoffs": [str(c.date()) for c in REFIT_CUTOFFS],
        "test_cutoff": str(TEST_CUTOFF.date()),
        "data_sha256": hashlib.sha256(CACHE.read_bytes()).hexdigest()[:16],
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_on_valid": selection,
        "test": results,
        "reference_features": {f: reference_histogram(refit[f]) for f in FEATURES},
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"chosen on valid PR AUC: {best}")


if __name__ == "__main__":
    main()
