
import os
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(
    "../dataset/processed/ecommerce_with_synthetic_features.csv"
)

print("Dataset loaded successfully!")
print("Total sessions:", len(df))
print("Total columns:", len(df.columns))


# --------------------------------------------------
# 2. CREATE OUTPUT DIRECTORY
# --------------------------------------------------

os.makedirs("../outputs/eda", exist_ok=True)


# --------------------------------------------------
# 3. BASIC DATASET INFORMATION
# --------------------------------------------------

print("\n========== DATASET INFORMATION ==========")

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nDataset information:")
df.info()

print("\nFirst 5 rows:")
print(df.head())


# --------------------------------------------------
# 4. MISSING VALUE ANALYSIS
# --------------------------------------------------

print("\n========== MISSING VALUE ANALYSIS ==========")

missing_values = df.isnull().sum()

print(missing_values)

missing_values = missing_values[missing_values > 0]

if len(missing_values) > 0:
    missing_values.plot(kind="bar", figsize=(9, 5))
    plt.title("Missing Values by Column")
    plt.xlabel("Columns")
    plt.ylabel("Missing Values")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("../outputs/eda/missing_values.png")
    plt.show()
else:
    print("No missing values found.")


# --------------------------------------------------
# 5. PURCHASE DISTRIBUTION
# --------------------------------------------------

print("\n========== PURCHASE DISTRIBUTION ==========")

purchase_counts = df["purchased"].value_counts().sort_index()

print(purchase_counts)

purchase_percentages = (
    df["purchased"].value_counts(normalize=True).sort_index() * 100
)

print("\nPurchase percentages:")
print(purchase_percentages)

purchase_counts.plot(
    kind="bar",
    figsize=(7, 5),
    color=["steelblue", "orange"]
)

plt.title("Purchased vs Non-Purchased Sessions")
plt.xlabel("Purchased (0 = No, 1 = Yes)")
plt.ylabel("Number of Sessions")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("../outputs/eda/purchase_distribution.png")
plt.show()


# --------------------------------------------------
# 6. NUMERICAL FEATURE ANALYSIS
# --------------------------------------------------

print("\n========== NUMERICAL FEATURE ANALYSIS ==========")

numeric_columns = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed"
]

print(df[numeric_columns].describe())

df[numeric_columns].hist(
    figsize=(12, 8),
    bins=30
)

plt.suptitle("Distribution of Numerical Features")
plt.tight_layout()
plt.savefig("../outputs/eda/numerical_distributions.png")
plt.show()


# --------------------------------------------------
# 7. PRODUCT PRICE ANALYSIS
# --------------------------------------------------

print("\n========== PRODUCT PRICE ANALYSIS ==========")

print("Missing product_price values:", df["product_price"].isnull().sum())

print("\nProduct price statistics:")
print(df["product_price"].describe())

plt.figure(figsize=(8, 5))

plt.hist(
    df["product_price"].dropna(),
    bins=30,
    edgecolor="black"
)

plt.title("Product Price Distribution")
plt.xlabel("Average Viewed Product Price")
plt.ylabel("Number of Sessions")
plt.tight_layout()

plt.savefig("../outputs/eda/product_price_distribution.png")
plt.show()


# --------------------------------------------------
# 8. PRODUCT CATEGORY ANALYSIS
# --------------------------------------------------

print("\n========== PRODUCT CATEGORY ANALYSIS ==========")

print(df["product_category"].value_counts().head(10))

df["product_category"].value_counts().head(10).plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("Top 10 Product Categories")
plt.xlabel("Product Category")
plt.ylabel("Number of Sessions")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("../outputs/eda/top_product_categories.png")
plt.show()


# --------------------------------------------------
# 9. CORRELATION ANALYSIS
# --------------------------------------------------

print("\n========== CORRELATION ANALYSIS ==========")

correlation_columns = numeric_columns + [
    "purchased",
    "completed_order_value"
]

correlation = df[correlation_columns].corr()

print(correlation)

plt.figure(figsize=(10, 7))

plt.imshow(correlation, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)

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

plt.title("Correlation Between Numerical Features")

plt.tight_layout()
plt.savefig("../outputs/eda/correlation_matrix.png")
plt.show()


# --------------------------------------------------
# 10. COMPLETED ORDER VALUE ANALYSIS
# --------------------------------------------------

print("\n========== COMPLETED ORDER VALUE ANALYSIS ==========")

purchased_sessions = df[df["purchased"] == 1]

print("Completed orders:", len(purchased_sessions))

print("\nOrder value statistics:")
print(purchased_sessions["completed_order_value"].describe())

plt.figure(figsize=(8, 5))

plt.hist(
    purchased_sessions["completed_order_value"].dropna(),
    bins=30,
    edgecolor="black"
)

plt.title("Completed Order Value Distribution")
plt.xlabel("Completed Order Value")
plt.ylabel("Number of Purchased Sessions")
plt.tight_layout()

plt.savefig("../outputs/eda/order_value_distribution.png")
plt.show()


# --------------------------------------------------
# 11. SYNTHETIC FEATURE DISTRIBUTIONS
# --------------------------------------------------

print("\n========== SYNTHETIC FEATURE DISTRIBUTIONS ==========")

synthetic_columns = [
    "discount_percent",
    "device_type",
    "traffic_source"
]

for column in synthetic_columns:

    print(f"\n{column} distribution:")
    print(df[column].value_counts())

    df[column].value_counts().plot(
        kind="bar",
        figsize=(8, 5)
    )

    plt.title(f"{column} Distribution (Synthetic Data)")
    plt.xlabel(column)
    plt.ylabel("Number of Sessions")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(f"../outputs/eda/{column}_distribution.png")
    plt.show()


# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n========== EDA COMPLETED ==========")

print("Total sessions:", len(df))
print("Purchased sessions:", (df["purchased"] == 1).sum())
print("Non-purchased sessions:", (df["purchased"] == 0).sum())

print("\nCharts saved in:")
print("../outputs/eda/")

print("\nExploratory Data Analysis completed successfully!")
