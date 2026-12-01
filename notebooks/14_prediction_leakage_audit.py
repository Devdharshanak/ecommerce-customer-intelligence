
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVENT_FILE = (
    BASE_DIR / "dataset" / "processed"
    / "ecommerce_complete_sessions.csv"
)

SESSION_FILE = (
    BASE_DIR / "dataset" / "processed"
    / "ecommerce_session_level_v2.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "prediction_leakage_audit"
CHART_DIR = OUTPUT_DIR / "charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

print("Loading event-level dataset...")
events = pd.read_csv(EVENT_FILE)

print("Loading session-level dataset...")
sessions = pd.read_csv(SESSION_FILE)

events["event_time"] = pd.to_datetime(
    events["event_time"],
    errors="coerce",
    utc=True
)

sessions["event_time"] = pd.to_datetime(
    sessions["event_time"],
    errors="coerce",
    utc=True
)

events["price"] = pd.to_numeric(
    events["price"],
    errors="coerce"
)

sessions["completed_order_value"] = pd.to_numeric(
    sessions["completed_order_value"],
    errors="coerce"
)

print("\nEvent records:", len(events))
print("Session records:", len(sessions))


# ============================================================
# 2. PURCHASE EVENT TIMING AUDIT
# ============================================================

print("\n========== PURCHASE EVENT TIMING AUDIT ==========")

# Find first purchase timestamp in each session
purchase_events = events[
    events["event_type"] == "purchase"
].copy()

first_purchase = (
    purchase_events.groupby("user_session")["event_time"]
    .min()
    .rename("first_purchase_time")
)

# Find last event timestamp in each session
last_event = (
    events.groupby("user_session")["event_time"]
    .max()
    .rename("last_event_time")
)

# Find first event timestamp in each session
first_event = (
    events.groupby("user_session")["event_time"]
    .min()
    .rename("first_event_time")
)

timing = pd.concat(
    [first_event, first_purchase, last_event],
    axis=1
).reset_index()

timing["purchase_to_last_event_seconds"] = (
    timing["last_event_time"] - timing["first_purchase_time"]
).dt.total_seconds()

timing["session_duration_seconds"] = (
    timing["last_event_time"] - timing["first_event_time"]
).dt.total_seconds()

timing["events_after_first_purchase"] = (
    timing["last_event_time"] > timing["first_purchase_time"]
)

print("Sessions containing purchases:", len(first_purchase))

print(
    "Sessions with events after first purchase:",
    timing["events_after_first_purchase"].sum()
)

print("\nTime between first purchase and last event:")
print(
    timing["purchase_to_last_event_seconds"].describe()
)

timing.to_csv(
    OUTPUT_DIR / "purchase_event_timing.csv",
    index=False
)


# ============================================================
# 3. FEATURES AVAILABLE BEFORE PURCHASE
# ============================================================

print("\n========== PRE-PURCHASE FEATURE AUDIT ==========")

# Merge first purchase timestamp with event records
events_with_purchase = events.merge(
    first_purchase,
    left_on="user_session",
    right_index=True,
    how="left"
)

# Events before the first purchase
pre_purchase_events = events_with_purchase[
    events_with_purchase["first_purchase_time"].isna()
    | (
        events_with_purchase["event_time"]
        < events_with_purchase["first_purchase_time"]
    )
].copy()

# Only events that happened before the first purchase
# are used for this diagnostic.
pre_purchase_features = (
    pre_purchase_events.groupby("user_session")
    .agg(
        pre_purchase_views=(
            "event_type",
            lambda x: (x == "view").sum()
        ),
        pre_purchase_carts=(
            "event_type",
            lambda x: (x == "cart").sum()
        ),
        pre_purchase_event_count=(
            "event_type",
            "count"
        )
    )
    .reset_index()
)

# Compare with complete session features
feature_comparison = sessions.merge(
    pre_purchase_features,
    left_on="session_id",
    right_on="user_session",
    how="left"
)

feature_comparison[
    [
        "pre_purchase_views",
        "pre_purchase_carts",
        "pre_purchase_event_count"
    ]
] = feature_comparison[
    [
        "pre_purchase_views",
        "pre_purchase_carts",
        "pre_purchase_event_count"
    ]
].fillna(0)

feature_comparison["views_after_purchase_or_at_purchase"] = (
    feature_comparison["product_page_views"]
    - feature_comparison["pre_purchase_views"]
)

feature_comparison["carts_after_purchase_or_at_purchase"] = (
    feature_comparison["cart_additions"]
    - feature_comparison["pre_purchase_carts"]
)

print("\nComplete session vs pre-purchase features:")

print(
    feature_comparison[
        [
            "product_page_views",
            "pre_purchase_views",
            "cart_additions",
            "pre_purchase_carts"
        ]
    ].describe()
)

print(
    "\nSessions with views at or after first purchase:",
    (
        feature_comparison[
            "views_after_purchase_or_at_purchase"
        ] > 0
    ).sum()
)

print(
    "Sessions with cart events at or after first purchase:",
    (
        feature_comparison[
            "carts_after_purchase_or_at_purchase"
        ] > 0
    ).sum()
)

feature_comparison.to_csv(
    OUTPUT_DIR / "pre_purchase_feature_comparison.csv",
    index=False
)


# ============================================================
# 4. PURCHASE VALUE CONSISTENCY AUDIT
# ============================================================

print("\n========== PURCHASE VALUE CONSISTENCY AUDIT ==========")

# Calculate purchase event value for each session
purchase_value = (
    purchase_events.groupby("user_session")["price"]
    .sum(min_count=1)
    .rename("calculated_purchase_value")
)

purchase_count = (
    purchase_events.groupby("user_session")
    .size()
    .rename("purchase_event_count")
)

purchase_audit = sessions[
    [
        "session_id",
        "purchased",
        "completed_order_value"
    ]
].copy()

purchase_audit = purchase_audit.merge(
    purchase_value,
    left_on="session_id",
    right_index=True,
    how="left"
)

purchase_audit = purchase_audit.merge(
    purchase_count,
    left_on="session_id",
    right_index=True,
    how="left"
)

purchase_audit["purchase_event_count"] = (
    purchase_audit["purchase_event_count"].fillna(0)
)

purchase_audit["calculated_purchase_value"] = (
    purchase_audit["calculated_purchase_value"].fillna(0)
)

purchase_audit["value_difference"] = (
    purchase_audit["completed_order_value"]
    - purchase_audit["calculated_purchase_value"]
)

purchase_audit["value_matches"] = np.isclose(
    purchase_audit["completed_order_value"],
    purchase_audit["calculated_purchase_value"],
    atol=0.01,
    equal_nan=False
)

print(
    "Sessions with purchase events:",
    (purchase_audit["purchase_event_count"] > 0).sum()
)

print(
    "Sessions with more than one purchase event:",
    (purchase_audit["purchase_event_count"] > 1).sum()
)

print(
    "Sessions with matching calculated purchase values:",
    purchase_audit["value_matches"].sum()
)

print(
    "Sessions with mismatching purchase values:",
    (~purchase_audit["value_matches"]).sum()
)

print("\nPurchase event count distribution:")
print(
    purchase_audit["purchase_event_count"].value_counts()
    .sort_index()
    .head(20)
)

purchase_audit.to_csv(
    OUTPUT_DIR / "purchase_value_audit.csv",
    index=False
)


# ============================================================
# 5. SESSION DURATION AUDIT
# ============================================================

print("\n========== SESSION DURATION AUDIT ==========")

duration = pd.to_numeric(
    sessions["session_duration"],
    errors="coerce"
)

print("\nSession duration statistics:")
print(
    duration.describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
    )
)

percentile_99 = duration.quantile(0.99)
percentile_95 = duration.quantile(0.95)

long_sessions = sessions[
    duration > percentile_99
].copy()

print("\n99th percentile:", percentile_99)
print("95th percentile:", percentile_95)
print("Sessions above 99th percentile:", len(long_sessions))

long_sessions[
    [
        "session_id",
        "visitor_id",
        "session_duration",
        "product_page_views",
        "cart_additions",
        "purchased"
    ]
].to_csv(
    OUTPUT_DIR / "long_duration_sessions.csv",
    index=False
)

# Duration chart
plt.figure(figsize=(9, 5))

plt.hist(
    duration.dropna(),
    bins=50
)

plt.axvline(
    percentile_95,
    linestyle="--",
    label="95th percentile"
)

plt.axvline(
    percentile_99,
    linestyle="--",
    label="99th percentile"
)

plt.xlabel("Session Duration (seconds)")
plt.ylabel("Number of Sessions")
plt.title("Session Duration Outlier Audit")
plt.legend()

plt.tight_layout()

plt.savefig(
    CHART_DIR / "session_duration_audit.png",
    dpi=300
)

plt.close()


# ============================================================
# 6. PRIOR ORDER AUDIT
# ============================================================

print("\n========== PRIOR ORDER AUDIT ==========")

# Count observed purchase sessions per visitor
observed_orders = (
    sessions.groupby("visitor_id")["purchased"]
    .sum()
)

# Calculate expected cumulative prior orders
expected_prior_orders = []

for visitor_id, group in sessions.groupby("visitor_id"):
    group = group.sort_values("event_time")

    previous_orders = group["purchased"].shift(
        1,
        fill_value=0
    ).cumsum()

    expected_prior_orders.extend(
        zip(group.index, previous_orders)
    )

expected_prior_df = pd.DataFrame(
    expected_prior_orders,
    columns=["row_index", "expected_prior_orders"]
).set_index("row_index")

prior_audit = sessions[
    [
        "session_id",
        "visitor_id",
        "event_time",
        "purchased",
        "prior_orders_observed"
    ]
].copy()

prior_audit["expected_prior_orders"] = (
    expected_prior_df["expected_prior_orders"]
)

prior_audit["prior_order_matches"] = (
    prior_audit["prior_orders_observed"]
    == prior_audit["expected_prior_orders"]
)

print(
    "Prior order values matching recalculation:",
    prior_audit["prior_order_matches"].sum()
)

print(
    "Prior order values not matching:",
    (~prior_audit["prior_order_matches"]).sum()
)

print("\nPrior order statistics:")
print(
    prior_audit[
        ["prior_orders_observed", "expected_prior_orders"]
    ].describe()
)

print(
    "\nUnique visitors:",
    sessions["visitor_id"].nunique()
)

prior_audit.to_csv(
    OUTPUT_DIR / "prior_order_audit.csv",
    index=False
)


# ============================================================
# 7. FINAL AUDIT SUMMARY
# ============================================================

print("\n========== FINAL AUDIT SUMMARY ==========")

summary = {
    "Total event records": len(events),
    "Total sessions": len(sessions),
    "Sessions with purchases": len(first_purchase),
    "Sessions with events after first purchase": int(
        timing["events_after_first_purchase"].sum()
    ),
    "Sessions with views at or after purchase": int(
        (
            feature_comparison[
                "views_after_purchase_or_at_purchase"
            ] > 0
        ).sum()
    ),
    "Sessions with carts at or after purchase": int(
        (
            feature_comparison[
                "carts_after_purchase_or_at_purchase"
            ] > 0
        ).sum()
    ),
    "Sessions with multiple purchase events": int(
        (purchase_audit["purchase_event_count"] > 1).sum()
    ),
    "Purchase value mismatches": int(
        (~purchase_audit["value_matches"]).sum()
    ),
    "Sessions above 99th duration percentile": len(long_sessions),
    "Prior order mismatches": int(
        (~prior_audit["prior_order_matches"]).sum()
    )
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Audit", "Result"]
)

print(summary_df.to_string(index=False))

summary_df.to_csv(
    OUTPUT_DIR / "audit_summary.csv",
    index=False
)

print("\n========== AUDIT COMPLETED ==========")

print("Reports saved in:", OUTPUT_DIR)
print("Charts saved in:", CHART_DIR)

