import numpy as np
import pandas as pd

from repurchase.monitor import psi
from repurchase.train import RecencyBaseline, metrics, reference_histogram


def test_psi_is_zero_without_drift_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = reference_histogram(pd.Series(rng.normal(size=5000)))
    assert psi(ref, pd.Series(rng.normal(size=5000))) < 0.02
    assert psi(ref, pd.Series(rng.normal(1.0, size=5000))) > 0.2


def test_psi_handles_tied_deciles():
    ref = reference_histogram(pd.Series([0] * 800 + list(range(1, 201))))
    assert psi(ref, pd.Series([0] * 800 + list(range(1, 201)))) < 0.01


def test_metrics_on_a_perfect_ranking():
    y = np.array([0, 0, 0, 1, 1])
    m = metrics(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["precision_top20"] == 1.0 and m["lift_top20"] == 2.5


def test_recency_baseline_prefers_recent_customers():
    p = RecencyBaseline().predict_proba(pd.DataFrame({"recency_days": [5, 200]}))[:, 1]
    assert p[0] > p[1]
