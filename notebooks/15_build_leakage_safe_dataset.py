
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVENT_FILE = (
    BASE_DIR / "dataset" / "processed"
    / "ecommerce_complete_sessions.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "dataset" / "processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR / "ecommerce_leakage_safe_5min.csv"
)

CUTOFF_MINUTES = 5
CUTOFF_SECONDS = CUTOFF_MINUTES * 60

print("Loading complete event-level dataset...")

events = pd.read_csv(EVENT_FILE)

print("Total event records:", len(events))


# ============================================================
# 2. DATA CLEANING
# ============================================================

print("\n========== DATA PREPARATION ==========")

events["event_time"] = pd.to_datetime(
    events["event_time"],
    errors="coerce",
    utc=True
)

events["price"] = pd.to_numeric(
    events["price"],
    errors="coerce"
)

events = events.dropna(
    subset=["event_time", "user_session", "user_id"]
).copy()

events["event_type"] = (
    events["event_type"]
    .astype(str)
    .str.lower()
    .str.strip()
)

events["category_code"] = (
    events["category_code"]
    .fillna("Unknown")
    .astype(str)
)

events.loc[
    events["category_code"].str.strip() == "",
    "category_code"
] = "Unknown"

events.loc[
    events["price"] < 0,
    "price"
] = np.nan

print("Valid event records:", len(events))
print("Unique sessions:", events["user_session"].nunique())


# ============================================================
# 3. FIND SESSION START AND FIRST PURCHASE
# ============================================================

print("\n========== SESSION TIMING ==========")

session_start = (
    events.groupby("user_session")["event_time"]
    .min()
    .rename("session_start")
)

first_purchase = (
    events[
        events["event_type"] == "purchase"
    ]
    .groupby("user_session")["event_time"]
    .min()
    .rename("first_purchase_time")
)

session_timing = pd.concat(
    [session_start, first_purchase],
    axis=1
).reset_index()

session_timing["cutoff_time"] = (
    session_timing["session_start"]
    + pd.Timedelta(minutes=CUTOFF_MINUTES)
)

session_timing["purchased_before_cutoff"] = (
    session_timing["first_purchase_time"].notna()
    & (
        session_timing["first_purchase_time"]
        <= session_timing["cutoff_time"]
    )
)

print("Total sessions:", len(session_timing))

print(
    "Sessions purchased within first 5 minutes:",
    session_timing["purchased_before_cutoff"].sum()
)


# ============================================================
# 4. SELECT ELIGIBLE SESSIONS
# ============================================================

print("\n========== SELECTING ELIGIBLE SESSIONS ==========")

# Exclude sessions where purchase happened at or before cutoff.
eligible_sessions = session_timing[
    ~session_timing["purchased_before_cutoff"]
].copy()

print("Eligible sessions:", len(eligible_sessions))

# A session is positive only if a purchase occurs after cutoff.
eligible_sessions["purchased_after_cutoff"] = (
    eligible_sessions["first_purchase_time"].notna()
    & (
        eligible_sessions["first_purchase_time"]
        > eligible_sessions["cutoff_time"]
    )
).astype(int)

print("\nTarget distribution:")
print(
    eligible_sessions["purchased_after_cutoff"]
    .value_counts()
    .sort_index()
)

print(
    "\nPurchase rate after cutoff:",
    round(
        eligible_sessions["purchased_after_cutoff"].mean() * 100,
        2
    ),
    "%"
)


# ============================================================
# 5. SELECT EVENTS AVAILABLE WITHIN FIRST 5 MINUTES
# ============================================================

print("\n========== EXTRACTING PRE-CUTOFF EVENTS ==========")

# Attach cutoff to every event belonging to an eligible session.
eligible_events = events.merge(
    eligible_sessions[
        [
            "user_session",
            "session_start",
            "cutoff_time"
        ]
    ],
    on="user_session",
    how="inner"
)

# Only use events at or before the prediction cutoff.
pre_cutoff_events = eligible_events[
    eligible_events["event_time"]
    <= eligible_events["cutoff_time"]
].copy()

print("Eligible event records:", len(eligible_events))
print("Events available before cutoff:", len(pre_cutoff_events))


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

print("\n========== BUILDING EARLY SESSION FEATURES ==========")

# Views available during first five minutes.
views = (
    pre_cutoff_events[
        pre_cutoff_events["event_type"] == "view"
    ]
    .groupby("user_session")
    .size()
    .rename("product_page_views")
)

# Cart additions available during first five minutes.
carts = (
    pre_cutoff_events[
        pre_cutoff_events["event_type"] == "cart"
    ]
    .groupby("user_session")
    .size()
    .rename("cart_additions")
)

# Mean viewed product price during first five minutes.
view_prices = (
    pre_cutoff_events[
        pre_cutoff_events["event_type"] == "view"
    ]
    .groupby("user_session")["price"]
    .mean()
    .rename("product_price")
)

# Most frequently viewed category during first five minutes.
categories = (
    pre_cutoff_events[
        pre_cutoff_events["event_type"] == "view"
    ]
    .groupby("user_session")["category_code"]
    .agg(
        lambda values: (
            values.mode().iloc[0]
            if not values.mode().empty
            else "Unknown"
        )
    )
    .rename("product_category")
)

# Number of seconds between first event and last observed
# event within the first five minutes.
last_pre_cutoff_event = (
    pre_cutoff_events.groupby("user_session")["event_time"]
    .max()
    .rename("last_pre_cutoff_event")
)

feature_df = eligible_sessions[
    [
        "user_session",
        "session_start",
        "cutoff_time",
        "purchased_after_cutoff"
    ]
].copy()

feature_df = feature_df.merge(
    views,
    left_on="user_session",
    right_index=True,
    how="left"
)

feature_df = feature_df.merge(
    carts,
    left_on="user_session",
    right_index=True,
    how="left"
)

feature_df = feature_df.merge(
    view_prices,
    left_on="user_session",
    right_index=True,
    how="left"
)

feature_df = feature_df.merge(
    categories,
    left_on="user_session",
    right_index=True,
    how="left"
)

feature_df = feature_df.merge(
    last_pre_cutoff_event,
    left_on="user_session",
    right_index=True,
    how="left"
)

# Missing activity counts mean zero observed activity.
feature_df["product_page_views"] = (
    feature_df["product_page_views"].fillna(0).astype(int)
)

feature_df["cart_additions"] = (
    feature_df["cart_additions"].fillna(0).astype(int)
)

# Missing category means no observed product view.
feature_df["product_category"] = (
    feature_df["product_category"].fillna("Unknown")
)

# Calculate observed activity span.
feature_df["session_duration"] = (
    feature_df["last_pre_cutoff_event"]
    - feature_df["session_start"]
).dt.total_seconds()

feature_df["session_duration"] = (
    feature_df["session_duration"].fillna(0)
)

# Keep the session identifier and visitor identifier.
visitor_ids = (
    events.groupby("user_session")["user_id"]
    .first()
    .rename("visitor_id")
)

feature_df = feature_df.merge(
    visitor_ids,
    left_on="user_session",
    right_index=True,
    how="left"
)

# Rename identifier.
feature_df = feature_df.rename(
    columns={"user_session": "session_id"}
)

# Remove intermediate timestamp columns from model dataset.
feature_df = feature_df.drop(
    columns=[
        "last_pre_cutoff_event",
        "cutoff_time"
    ]
)

# Arrange final columns.
feature_columns = [
    "session_id",
    "visitor_id",
    "session_start",
    "product_category",
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "purchased_after_cutoff"
]

feature_df = feature_df[feature_columns]


# ============================================================
# 7. DATA QUALITY CHECKS
# ============================================================

print("\n========== DATA QUALITY CHECKS ==========")

print("Total records:", len(feature_df))

print("\nMissing values:")
print(feature_df.isnull().sum())

print("\nDuplicate sessions:", feature_df["session_id"].duplicated().sum())

print("\nTarget distribution:")
print(feature_df["purchased_after_cutoff"].value_counts())

print("\nTarget rate:")
print(
    feature_df["purchased_after_cutoff"]
    .value_counts(normalize=True)
    * 100
)

# Ensure no purchase events were included in feature calculations.
purchase_in_features = pre_cutoff_events[
    pre_cutoff_events["event_type"] == "purchase"
]

print(
    "\nPurchase events included in eligible feature window:",
    len(purchase_in_features)
)

# Confirm that all eligible positive sessions purchased after cutoff.
positive_sessions = eligible_sessions[
    eligible_sessions["purchased_after_cutoff"] == 1
]

invalid_positive = (
    positive_sessions["first_purchase_time"]
    <= positive_sessions["cutoff_time"]
).sum()

print("Invalid positive labels:", invalid_positive)

if invalid_positive > 0:
    raise ValueError("Target leakage detected in positive labels.")

if feature_df["session_id"].duplicated().any():
    raise ValueError("Duplicate session IDs detected.")

if len(feature_df) != len(eligible_sessions):
    raise ValueError("Some eligible sessions are missing from features.")


# ============================================================
# 8. SAVE LEAKAGE-SAFE DATASET
# ============================================================

print("\n========== SAVING DATASET ==========")

feature_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Dataset saved successfully:")
print(OUTPUT_FILE)

print("\nFinal dataset preview:")
print(feature_df.head())

print("\nFinal dataset information:")
print(feature_df.info())

print("\n========== STEP 15 COMPLETED ==========")
