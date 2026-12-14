"""Monthly check of the deployed model: feature drift (PSI against the training data) and performance once labels exist."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import MODELS_DIR, clean, load_raw
from .features import FEATURES, build
from .train import REPORTS_DIR

PSI_ALERT = 0.2


def psi(reference: dict, values: pd.Series) -> float:
    """Population stability index over the training deciles (bins merge where deciles tie)."""
    values = values.dropna()
    edges = np.array(reference["edges"])
    if len(edges) < 3 or values.empty:
        return 0.0
    expected = np.clip(np.array(reference["share"]), 1e-4, None)
    actual = np.histogram(values.clip(edges[0], edges[-1]), bins=edges)[0] / len(values)
    actual = np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def main():
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "model.joblib")
    tx = clean(load_raw())
    rows, drift_by_cutoff = [], {}
    for cutoff in pd.date_range("2011-07-01", "2011-09-01", freq="MS"):
        f = build(tx, cutoff)
        p = model.predict_proba(f[FEATURES])[:, 1]
        drift = {feat: psi(meta["reference_features"][feat], f[feat]) for feat in FEATURES}
        worst = max(drift, key=drift.get)
        drift_by_cutoff[str(cutoff.date())] = drift
        rows.append(
            {
                "cutoff": str(cutoff.date()),
                "roc_auc": roc_auc_score(f["label"], p),
                "pr_auc": average_precision_score(f["label"], p),
                "base_rate": f["label"].mean(),
                "max_psi": drift[worst],
                "max_psi_feature": worst,
                "alert": drift[worst] > PSI_ALERT,
            }
        )
    report = pd.DataFrame(rows)
    report.to_csv(REPORTS_DIR / "monitoring.csv", index=False)
    (REPORTS_DIR / "drift_psi.json").write_text(json.dumps(drift_by_cutoff, indent=2), encoding="utf-8")
    print(report.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
