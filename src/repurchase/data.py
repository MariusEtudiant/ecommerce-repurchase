import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_XLSX = ROOT / "data" / "raw" / "online_retail_II.xlsx"
CACHE = ROOT / "data" / "raw" / "transactions.parquet"
MODELS_DIR = Path(os.environ.get("REPURCHASE_MODELS_DIR", ROOT / "models"))

# Stock codes that are fees or adjustments, not products.
NON_PRODUCT_CODES = {"POST", "DOT", "M", "C2", "D", "BANK CHARGES", "AMAZONFEE", "CRUK", "PADS", "ADJUST", "ADJUST2", "TEST001", "TEST002", "S", "B", "m"}


def load_raw() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    sheets = pd.read_excel(RAW_XLSX, sheet_name=None)  # two sheets, 2009-2010 and 2010-2011
    df = pd.concat(sheets.values(), ignore_index=True)
    for col in ("Invoice", "StockCode", "Description", "Country"):
        df[col] = df[col].astype("string")
    df.to_parquet(CACHE)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """One row per invoice line of an identified customer. Cancellations are kept, flagged and negative."""
    df = df.rename(columns={"Customer ID": "customer_id", "InvoiceDate": "date", "Quantity": "quantity", "Price": "price"})
    df = df.dropna(subset=["customer_id"])
    df = df[~df["StockCode"].isin(NON_PRODUCT_CODES) & (df["price"] > 0)]
    df = df.drop_duplicates()
    df = df.assign(
        customer_id=df["customer_id"].astype(int),
        is_return=df["Invoice"].str.startswith("C"),
        amount=df["quantity"] * df["price"],
    )
    return df[["Invoice", "StockCode", "customer_id", "date", "quantity", "price", "amount", "is_return", "Country"]].reset_index(drop=True)
