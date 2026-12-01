
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

print("Starting corrected dataset analysis...")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_session_level_v2.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_with_synthetic_features_v2.csv"
)

EDA_DIR = BASE_DIR / "outputs" / "eda_corrected"
EDA_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD CORRECTED SESSION DATASET
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\nLoaded sessions:", len(df))

# --------------------------------------------------
# 3. GENERATE SYNTHETIC FEATURES
# --------------------------------------------------

print("\nGenerating synthetic features...")

rng = np.random.default_rng(42)

df["discount_percent"] = rng.choice(
    [0, 5, 10, 15, 20, 25, 30],
    size=len(df),
    p=[0.20, 0.15, 0.20, 0.15, 0.15, 0.10, 0.05]
)

df["device_type"] = rng.choice(
    ["Mobile", "Desktop", "Tablet"],
    size=len(df),
    p=[0.65, 0.30, 0.05]
)

df["traffic_source"] = rng.choice(
    [
        "Organic Search",
        "Paid Search",
        "Social Media",
        "Direct",
        "Referral"
    ],
    size=len(df),
    p=[0.30, 0.20, 0.20, 0.20, 0.10]
)

# Explicit synthetic-data indicators
df["discount_percent_is_synthetic"] = True
df["device_type_is_synthetic"] = True
df["traffic_source_is_synthetic"] = True

df.to_csv(OUTPUT_FILE, index=False)

print("Synthetic features generated.")
print("Saved:", OUTPUT_FILE)

# --------------------------------------------------
# 4. BASIC DATASET INFORMATION
# --------------------------------------------------

print("\n========== DATASET OVERVIEW ==========")

print("Total sessions:", len(df))
print("Total columns:", len(df.columns))

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

# --------------------------------------------------
# 5. PURCHASE DISTRIBUTION
# --------------------------------------------------

print("\n========== PURCHASE DISTRIBUTION ==========")

purchase_counts = df["purchased"].value_counts().sort_index()

print(purchase_counts)

purchase_rate = df["purchased"].mean() * 100

print(f"\nPurchase rate: {purchase_rate:.3f}%")

print("\nFeature averages by purchase outcome:")

print(
    df.groupby("purchased")[
        [
            "product_page_views",
            "session_duration",
            "cart_additions",
            "product_price",
            "prior_orders_observed"
        ]
    ].mean().round(3)
)

# --------------------------------------------------
# 6. NUMERICAL FEATURE SUMMARY
# --------------------------------------------------

numeric_columns = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed",
    "discount_percent",
    "completed_order_value"
]

print("\n========== NUMERICAL SUMMARY ==========")

print(df[numeric_columns].describe().round(3))

# --------------------------------------------------
# 7. PRODUCT CATEGORY ANALYSIS
# --------------------------------------------------

print("\n========== TOP PRODUCT CATEGORIES ==========")

category_analysis = (
    df.groupby("product_category")
    .agg(
        sessions=("session_id", "count"),
        purchases=("purchased", "sum")
    )
)

category_analysis["purchase_rate_percent"] = (
    category_analysis["purchases"]
    / category_analysis["sessions"] * 100
)

category_analysis = category_analysis.sort_values(
    "sessions",
    ascending=False
)

print(category_analysis.head(10).round(3))

# --------------------------------------------------
# 8. CORRELATION ANALYSIS
# --------------------------------------------------

correlation_columns = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed",
    "purchased"
]

correlation = df[correlation_columns].corr()

print("\n========== FEATURE CORRELATIONS ==========")
print(correlation.round(3))

# --------------------------------------------------
# 9. SYNTHETIC FEATURE DISTRIBUTIONS
# --------------------------------------------------

print("\n========== SYNTHETIC FEATURE DISTRIBUTIONS ==========")

for column in [
    "discount_percent",
    "device_type",
    "traffic_source"
]:
    print(f"\n{column}:")
    print(df[column].value_counts())

# --------------------------------------------------
# 10. CREATE EDA CHARTS
# --------------------------------------------------

# Chart 1: Purchase distribution
plt.figure(figsize=(7, 5))

purchase_counts.plot(
    kind="bar",
    xlabel="Purchased (0 = No, 1 = Yes)",
    ylabel="Number of sessions",
    title="Purchase Distribution"
)

plt.tight_layout()
plt.savefig(EDA_DIR / "purchase_distribution_v2.png")
plt.close()

# Chart 2: Numerical feature distributions
df[
    [
        "product_page_views",
        "session_duration",
        "cart_additions",
        "product_price"
    ]
].hist(figsize=(12, 8), bins=30)

plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()
plt.savefig(EDA_DIR / "numerical_distributions_v2.png")
plt.close()

# Chart 3: Purchase rate by cart additions
cart_analysis = (
    df.groupby("cart_additions")["purchased"].mean() * 100
)

plt.figure(figsize=(8, 5))

cart_analysis.plot(
    kind="bar",
    xlabel="Cart additions",
    ylabel="Purchase rate (%)",
    title="Purchase Rate by Cart Additions"
)

plt.tight_layout()
plt.savefig(EDA_DIR / "purchase_rate_by_cart_v2.png")
plt.close()

# Chart 4: Correlation heatmap
plt.figure(figsize=(9, 7))

plt.imshow(correlation, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(EDA_DIR / "correlation_heatmap_v2.png")
plt.close()

# Chart 5: Synthetic feature distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, column in zip(
    axes,
    ["discount_percent", "device_type", "traffic_source"]
):
    df[column].value_counts().plot(
        kind="bar",
        ax=ax,
        title=column.replace("_", " ").title()
    )
    ax.set_ylabel("Number of sessions")
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig(EDA_DIR / "synthetic_features_v2.png")
plt.close()

# --------------------------------------------------
# 11. FINAL REPORT
# --------------------------------------------------

print("\n========== FINAL REPORT ==========")

print("Sessions:", len(df))
print("Purchase sessions:", int(df["purchased"].sum()))
print(f"Purchase rate: {purchase_rate:.3f}%")

print("\nSynthetic flags:")
print(
    df[
        [
            "discount_percent_is_synthetic",
            "device_type_is_synthetic",
            "traffic_source_is_synthetic"
        ]
    ].all()
)

print("\nCharts saved in:", EDA_DIR)
print("Corrected dataset saved in:", OUTPUT_FILE)

print("\nSTEP 12 COMPLETED SUCCESSFULLY!")
