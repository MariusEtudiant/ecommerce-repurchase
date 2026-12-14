import numpy as np
import pandas as pd

HORIZON_DAYS = 90
FEATURES = [
    "recency_days",
    "tenure_days",
    "n_orders",
    "n_orders_90d",
    "n_orders_365d",
    "revenue",
    "revenue_90d",
    "avg_basket",
    "n_products",
    "return_rate",
    "days_between_orders",
    "is_uk",
]


def build(tx: pd.DataFrame, cutoff: pd.Timestamp, with_label: bool = True) -> pd.DataFrame:
    """Features use only transactions strictly before `cutoff`; the label looks at the next 90 days."""
    past = tx[tx["date"] < cutoff]
    sales = past[~past["is_return"]]
    if sales.empty:
        return pd.DataFrame(columns=["customer_id", *FEATURES, "label"])

    orders = sales.groupby(["customer_id", "Invoice"]).agg(date=("date", "min"), amount=("amount", "sum")).reset_index()
    g = orders.groupby("customer_id")
    days_ago = (cutoff - orders["date"]).dt.days
    f = pd.DataFrame(
        {
            "recency_days": (cutoff - g["date"].max()).dt.days,
            "tenure_days": (cutoff - g["date"].min()).dt.days,
            "n_orders": g.size(),
            "n_orders_90d": orders[days_ago < 90].groupby("customer_id").size(),
            "n_orders_365d": orders[days_ago < 365].groupby("customer_id").size(),
            "revenue": g["amount"].sum(),
            "revenue_90d": orders[days_ago < 90].groupby("customer_id")["amount"].sum(),
            "n_products": sales.groupby("customer_id")["StockCode"].nunique(),
        }
    ).fillna({"n_orders_90d": 0, "n_orders_365d": 0, "revenue_90d": 0.0})
    f["avg_basket"] = f["revenue"] / f["n_orders"]
    # mean gap between first and last order; NaN for one-order customers, which the model handles
    f["days_between_orders"] = np.where(f["n_orders"] > 1, (f["tenure_days"] - f["recency_days"]) / (f["n_orders"] - 1), np.nan)

    returned = past[past["is_return"]].groupby("customer_id")["amount"].sum().abs()
    f["return_rate"] = (returned.reindex(f.index).fillna(0) / f["revenue"]).clip(0, 1)
    country = past.groupby("customer_id")["Country"].agg(lambda s: s.mode().iat[0])
    f["is_uk"] = (country.reindex(f.index) == "United Kingdom").astype(int)

    f = f.reset_index()[["customer_id", *FEATURES]]
    if with_label:
        end = cutoff + pd.Timedelta(days=HORIZON_DAYS)
        future = tx[(tx["date"] >= cutoff) & (tx["date"] < end) & ~tx["is_return"]]
        f["label"] = f["customer_id"].isin(future["customer_id"]).astype(int)
    return f


def build_many(tx: pd.DataFrame, cutoffs) -> pd.DataFrame:
    return pd.concat([build(tx, pd.Timestamp(c)).assign(cutoff=pd.Timestamp(c)) for c in cutoffs], ignore_index=True)
