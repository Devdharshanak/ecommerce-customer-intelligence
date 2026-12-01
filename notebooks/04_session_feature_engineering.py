
import pandas as pd
import os

# -----------------------------------------
# 1. File paths
# -----------------------------------------

input_path = "../dataset/processed/ecommerce_cleaned.csv"

output_path = (
    "../dataset/processed/ecommerce_session_level.csv"
)

print("Loading cleaned dataset...")

df = pd.read_csv(input_path)

# Convert event_time back to datetime
df["event_time"] = pd.to_datetime(
    df["event_time"],
    errors="coerce",
    utc=True
)

print("Event records loaded:", len(df))

# -----------------------------------------
# 2. Helper function: most common category
# -----------------------------------------

def get_most_common_category(series):

    values = series.dropna()

    if values.empty:
        return "Unknown"

    return values.mode().iloc[0]


# -----------------------------------------
# 3. Separate event types
# -----------------------------------------

views = df[df["event_type"] == "view"]

carts = df[df["event_type"] == "cart"]

purchases = df[df["event_type"] == "purchase"]

print("\nEvent records:")
print("Views:", len(views))
print("Carts:", len(carts))
print("Purchases:", len(purchases))


# -----------------------------------------
# 4. Aggregate events by session
# -----------------------------------------

print("\nCreating session-level features...")

session_features = df.groupby("user_session").agg(

    # Session and visitor information
    visitor_id=("user_id", "first"),

    # First event timestamp
    event_time=("event_time", "min"),

    # Session duration
    session_start=("event_time", "min"),
    session_end=("event_time", "max"),

    # Product category
    product_category=(
        "category_code",
        get_most_common_category
    ),

    # Total view events
    product_page_views=(
        "event_type",
        lambda x: (x == "view").sum()
    ),

    # Total cart events
    cart_additions=(
        "event_type",
        lambda x: (x == "cart").sum()
    ),

    # Purchase indicator
    purchased=(
        "event_type",
        lambda x: int((x == "purchase").any())
    )

).reset_index()

# Rename session identifier
session_features.rename(
    columns={"user_session": "session_id"},
    inplace=True
)


# -----------------------------------------
# 5. Calculate session duration
# -----------------------------------------

session_features["session_duration"] = (
    session_features["session_end"]
    - session_features["session_start"]
).dt.total_seconds()

# Remove temporary timestamp columns
session_features.drop(
    columns=["session_start", "session_end"],
    inplace=True
)


# -----------------------------------------
# 6. Calculate average viewed product price
# -----------------------------------------

view_prices = views.groupby("user_session")["price"].mean()

session_features["product_price"] = (
    session_features["session_id"]
    .map(view_prices)
)


# -----------------------------------------
# 7. Calculate completed order value
# -----------------------------------------

purchase_values = purchases.groupby(
    "user_session"
)["price"].sum()

session_features["completed_order_value"] = (
    session_features["session_id"]
    .map(purchase_values)
)

# A missing purchase value means no purchase
session_features["completed_order_value"] = (
    session_features["completed_order_value"]
    .fillna(0)
)


# -----------------------------------------
# 8. Estimate prior orders observed
# -----------------------------------------

print("\nCalculating observed prior orders...")

session_features = session_features.sort_values(
    ["visitor_id", "event_time"]
).reset_index(drop=True)

session_features["prior_orders_observed"] = (
    session_features.groupby("visitor_id")["purchased"]
    .transform(
        lambda x: x.cumsum().shift(1, fill_value=0)
    )
)


# -----------------------------------------
# 9. Final column arrangement
# -----------------------------------------

final_columns = [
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

session_features = session_features[final_columns]


# -----------------------------------------
# 10. Inspect session-level dataset
# -----------------------------------------

print("\n========== SESSION DATASET ==========")

print("Total sessions:", len(session_features))

print("\nDataset preview:")
print(session_features.head())

print("\nColumn names:")
print(session_features.columns.tolist())

print("\nMissing values:")
print(session_features.isnull().sum())

print("\nPurchase distribution:")
print(session_features["purchased"].value_counts())


# -----------------------------------------
# 11. Save session-level dataset
# -----------------------------------------

os.makedirs(
    os.path.dirname(output_path),
    exist_ok=True
)

session_features.to_csv(
    output_path,
    index=False
)

print("\n========== FEATURE ENGINEERING COMPLETED ==========")

print("Total sessions:", len(session_features))

print("Saved to:", output_path)
