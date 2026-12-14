from fastapi.testclient import TestClient

from repurchase.serve import app

CUSTOMER = {
    "recency_days": 12, "tenure_days": 400, "n_orders": 9, "n_orders_90d": 3, "n_orders_365d": 8,
    "revenue": 2400.0, "revenue_90d": 700.0, "avg_basket": 266.7, "n_products": 85,
    "return_rate": 0.02, "days_between_orders": 43.5, "is_uk": 1,
}


def test_predict_ranks_active_customer_above_lapsed_one():
    lapsed = {**CUSTOMER, "recency_days": 300, "n_orders_90d": 0, "n_orders_365d": 1, "revenue_90d": 0.0}
    r = TestClient(app).post("/predict", json=[CUSTOMER, lapsed])
    assert r.status_code == 200
    active, old = (x["repurchase_90d_proba"] for x in r.json())
    assert 0 <= old < active <= 1


def test_rejects_invalid_input():
    r = TestClient(app).post("/predict", json=[{**CUSTOMER, "return_rate": 3}])
    assert r.status_code == 422


def test_health_reports_model():
    assert "model" in TestClient(app).get("/health").json()
