
import pandas as pd
import numpy as np
from pathlib import Path

print("Loading complete session dataset...")

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_complete_sessions.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_session_level_v2.csv"
)

# 1. Load data
df = pd.read_csv(INPUT_FILE)

df["event_time"] = pd.to_datetime(
    df["event_time"],
    utc=True,
    errors="coerce"
)

df["price"] = pd.to_numeric(
    df["price"],
    errors="coerce"
)

print("Event records loaded:", len(df))
print("Unique sessions:", df["user_session"].nunique())

# 2. Sort chronologically
df = df.sort_values(
    ["user_id", "event_time"]
)

# 3. Identify session-level features
def get_mode(series):
    modes = series.dropna().mode()
    return modes.iloc[0] if not modes.empty else "Unknown"


def build_session(group):

    views = group[group["event_type"] == "view"]
    carts = group[group["event_type"] == "cart"]
    purchases = group[group["event_type"] == "purchase"]

    timestamps = group["event_time"].dropna()

    if len(timestamps) > 0:
        start_time = timestamps.min()
        end_time = timestamps.max()
        duration = (
            end_time - start_time
        ).total_seconds()
    else:
        start_time = pd.NaT
        duration = np.nan

    # Product category
    category = get_mode(
        group["category_code"]
    )

    # Average price of viewed products
    product_price = views["price"].mean()

    # Purchase indicator
    purchased = int(len(purchases) > 0)

    # Sum purchase event prices
    completed_order_value = (
        purchases["price"].sum()
        if purchased else 0
    )

    return pd.Series({
        "visitor_id": group["user_id"].iloc[0],
        "event_time": start_time,
        "product_category": category,
        "product_page_views": len(views),
        "session_duration": duration,
        "cart_additions": len(carts),
        "product_price": product_price,
        "purchased": purchased,
        "completed_order_value": completed_order_value
    })


print("\nBuilding session-level features...")

session_df = (
    df.groupby("user_session", sort=False)
    .apply(build_session)
    .reset_index()
)

session_df = session_df.rename(
    columns={"user_session": "session_id"}
)

# 4. Calculate observed prior purchase sessions
print("Calculating observed prior orders...")

session_df = session_df.sort_values(
    ["visitor_id", "event_time"]
)

session_df["prior_orders_observed"] = (
    session_df.groupby("visitor_id")["purchased"]
    .transform("cumsum")
    - session_df["purchased"]
)

# 5. Final column order
columns = [
    "session_id",
    "visitor_id",
    "event_time",
    "product_category",
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed",
    "purchased",
    "completed_order_value"
]

session_df = session_df[columns]

# 6. Save
session_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# 7. Report
print("\n========== NEW SESSION DATASET ==========")

print("Total sessions:", len(session_df))

print("\nPurchase distribution:")
print(session_df["purchased"].value_counts())

print("\nPurchase rate:")
print(
    round(session_df["purchased"].mean() * 100, 3),
    "%"
)

print("\nFeature averages by purchase outcome:")
print(
    session_df.groupby("purchased")[
        [
            "product_page_views",
            "session_duration",
            "cart_additions",
            "product_price",
            "prior_orders_observed"
        ]
    ].mean().round(3)
)

print("\nMissing values:")
print(session_df.isnull().sum())

print("\nSaved successfully:")
print(OUTPUT_FILE)
