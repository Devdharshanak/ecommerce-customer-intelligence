
import os
import pandas as pd
import numpy as np

DATA_PATH = "../dataset/processed/ecommerce_with_synthetic_features.csv"
OUTPUT_DIR = "../outputs/validation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n========== DATA QUALITY AUDIT ==========")

# 1. Purchase distribution
print("\n1. Purchase distribution")
print(df["purchased"].value_counts())
print("\nPurchase rate:")
print(round(df["purchased"].mean() * 100, 3), "%")

# 2. Feature statistics by purchase outcome
features = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed"
]

print("\n2. Feature averages by purchase outcome")
print(df.groupby("purchased")[features].mean().round(3))

# 3. Purchase rate by number of product views
print("\n3. Purchase rate by product page views")

views_analysis = (
    df.groupby("product_page_views")
    .agg(
        sessions=("purchased", "size"),
        purchases=("purchased", "sum"),
        purchase_rate=("purchased", "mean")
    )
)

views_analysis["purchase_rate"] *= 100

print(views_analysis.round(3))

views_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "purchase_rate_by_views.csv")
)

# 4. Purchase rate by product category
print("\n4. Purchase rate by product category")

category_analysis = (
    df.groupby("product_category")
    .agg(
        sessions=("purchased", "size"),
        purchases=("purchased", "sum"),
        purchase_rate=("purchased", "mean")
    )
    .sort_values("sessions", ascending=False)
)

category_analysis["purchase_rate"] *= 100

print(category_analysis.head(15).round(3))

category_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "purchase_rate_by_category.csv")
)

# 5. Check suspicious feature relationships
print("\n5. Feature correlations")

print(
    df[features + ["purchased"]]
    .corr(numeric_only=True)
    .round(3)
)

# 6. Missing values
print("\n6. Missing values")
print(df[features].isnull().sum())

# 7. Check zero session durations
print("\n7. Session duration checks")

print(
    "Zero-duration sessions:",
    (df["session_duration"] == 0).sum()
)

print(
    "Zero-duration percentage:",
    round((df["session_duration"] == 0).mean() * 100, 2),
    "%"
)

# 8. Check sessions without observed views
print("\n8. Sessions without observed views")

print(
    "Sessions with zero views:",
    (df["product_page_views"] == 0).sum()
)

print(
    df.groupby("purchased")["product_page_views"]
    .apply(lambda x: (x == 0).sum())
)

# 9. Check purchase value consistency
print("\n9. Purchase value checks")

print(
    "Non-purchase sessions with non-zero order value:",
    (
        (df["purchased"] == 0) &
        (df["completed_order_value"] != 0)
    ).sum()
)

print(
    "Purchase sessions with zero order value:",
    (
        (df["purchased"] == 1) &
        (df["completed_order_value"] == 0)
    ).sum()
)

# 10. Check repeated visitors
print("\n10. Visitor session counts")

sessions_per_visitor = df.groupby("visitor_id")["session_id"].nunique()

print(sessions_per_visitor.describe())

print(
    "Visitors with multiple sessions:",
    (sessions_per_visitor > 1).sum()
)

# 11. Save complete audit summary
summary = {
    "total_sessions": len(df),
    "purchase_sessions": int(df["purchased"].sum()),
    "purchase_rate_percent": round(df["purchased"].mean() * 100, 3),
    "zero_duration_sessions": int(
        (df["session_duration"] == 0).sum()
    ),
    "zero_view_sessions": int(
        (df["product_page_views"] == 0).sum()
    ),
    "missing_product_prices": int(
        df["product_price"].isnull().sum()
    ),
    "visitors_with_multiple_sessions": int(
        (sessions_per_visitor > 1).sum()
    )
}

pd.Series(summary).to_csv(
    os.path.join(OUTPUT_DIR, "sampling_bias_audit_summary.csv"),
    header=["value"]
)

print("\n========== AUDIT COMPLETE ==========")
print("Audit files saved in:", OUTPUT_DIR)
