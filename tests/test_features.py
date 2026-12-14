import pandas as pd
import pytest

from repurchase.features import FEATURES, build


def tx(rows):
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "customer_id", "date", "amount", "is_return", "Country"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture
def history():
    return tx(
        [
            ("1", "A", 1, "2011-01-10", 100.0, False, "United Kingdom"),
            ("2", "B", 1, "2011-03-01", 50.0, False, "United Kingdom"),
            ("C3", "B", 1, "2011-03-05", -25.0, True, "United Kingdom"),
            ("4", "A", 2, "2011-02-01", 80.0, False, "France"),
            ("5", "A", 1, "2011-04-15", 70.0, False, "United Kingdom"),  # after the cutoff, inside the horizon
            ("6", "C", 2, "2011-09-01", 10.0, False, "France"),  # after the horizon
        ]
    )


def test_features_ignore_transactions_after_cutoff(history):
    cutoff = pd.Timestamp("2011-04-01")
    with_future = build(history, cutoff).set_index("customer_id")
    without_future = build(history[history["date"] < cutoff], cutoff).set_index("customer_id")
    pd.testing.assert_frame_equal(with_future[FEATURES], without_future[FEATURES])


def test_values_and_labels(history):
    f = build(history, pd.Timestamp("2011-04-01")).set_index("customer_id")
    c1 = f.loc[1]
    assert c1["n_orders"] == 2 and c1["revenue"] == 150
    assert c1["recency_days"] == 31 and c1["tenure_days"] == 81
    assert c1["return_rate"] == pytest.approx(25 / 150)
    assert c1["days_between_orders"] == 50
    assert f.loc[1, "label"] == 1 and f.loc[2, "label"] == 0
    assert f.loc[1, "is_uk"] == 1 and f.loc[2, "is_uk"] == 0


def test_customers_without_past_orders_are_not_scored(history):
    f = build(history, pd.Timestamp("2011-01-15"))
    assert list(f["customer_id"]) == [1]
