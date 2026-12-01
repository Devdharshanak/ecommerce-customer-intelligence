
import pandas as pd
import numpy as np
import os

# -----------------------------------------
# 1. File paths
# -----------------------------------------

input_path = (
    "../dataset/processed/ecommerce_session_level.csv"
)

output_path = (
    "../dataset/processed/"
    "ecommerce_with_synthetic_features.csv"
)

rules_path = (
    "../dataset/synthetic_data/"
    "synthetic_feature_rules.md"
)

# -----------------------------------------
# 2. Load session-level dataset
# -----------------------------------------

print("Loading session-level dataset...")

df = pd.read_csv(input_path)

print("Total sessions:", len(df))

# -----------------------------------------
# 3. Set random seed
# -----------------------------------------

# Ensures the same synthetic values are generated
# whenever this script is run with the same input.

rng = np.random.default_rng(42)

# -----------------------------------------
# 4. Generate synthetic discount percentage
# -----------------------------------------

# These are assumed discount categories.
# They are NOT actual REES46 customer discounts.

discount_values = [
    0, 5, 10, 15, 20, 25, 30
]

discount_probabilities = [
    0.20, 0.15, 0.20, 0.15, 0.15, 0.10, 0.05
]

df["discount_percent"] = rng.choice(
    discount_values,
    size=len(df),
    p=discount_probabilities
)

# -----------------------------------------
# 5. Generate synthetic device type
# -----------------------------------------

device_values = [
    "Mobile",
    "Desktop",
    "Tablet"
]

device_probabilities = [
    0.65, 0.30, 0.05
]

df["device_type"] = rng.choice(
    device_values,
    size=len(df),
    p=device_probabilities
)

# -----------------------------------------
# 6. Generate synthetic traffic source
# -----------------------------------------

traffic_values = [
    "Organic Search",
    "Paid Search",
    "Social Media",
    "Direct",
    "Referral"
]

traffic_probabilities = [
    0.30, 0.20, 0.20, 0.20, 0.10
]

df["traffic_source"] = rng.choice(
    traffic_values,
    size=len(df),
    p=traffic_probabilities
)

# -----------------------------------------
# 7. Add synthetic data indicators
# -----------------------------------------

# These flags identify which columns are synthetic.
# They are documentation fields, not ML predictors.

df["discount_percent_is_synthetic"] = True
df["device_type_is_synthetic"] = True
df["traffic_source_is_synthetic"] = True

# -----------------------------------------
# 8. Inspect generated features
# -----------------------------------------

print("\n========== SYNTHETIC FEATURE SUMMARY ==========")

print("\nDiscount percentage distribution:")
print(df["discount_percent"].value_counts().sort_index())

print("\nDevice type distribution:")
print(df["device_type"].value_counts())

print("\nTraffic source distribution:")
print(df["traffic_source"].value_counts())

# -----------------------------------------
# 9. Verify dataset
# -----------------------------------------

synthetic_columns = [
    "discount_percent",
    "device_type",
    "traffic_source"
]

print("\nMissing synthetic values:")
print(df[synthetic_columns].isnull().sum())

print("\nSynthetic feature flags:")
print(
    df[
        [
            "discount_percent_is_synthetic",
            "device_type_is_synthetic",
            "traffic_source_is_synthetic"
        ]
    ].all()
)

# -----------------------------------------
# 10. Save final dataset
# -----------------------------------------

os.makedirs(
    os.path.dirname(output_path),
    exist_ok=True
)

df.to_csv(
    output_path,
    index=False
)

# -----------------------------------------
# 11. Save synthetic generation documentation
# -----------------------------------------

os.makedirs(
    os.path.dirname(rules_path),
    exist_ok=True
)

documentation = """
# Synthetic Feature Generation Documentation

Dataset: E-Commerce Customer Intelligence

Source dataset:
REES46 October 2019 e-commerce events.

The following three features are synthetic.
They were not present in the original dataset.

## 1. discount_percent

Possible values:
0, 5, 10, 15, 20, 25, 30

Generation method:
Random categorical sampling with assumed probabilities.

## 2. device_type

Possible values:
Mobile, Desktop, Tablet

Generation method:
Random categorical sampling with assumed probabilities.

## 3. traffic_source

Possible values:
Organic Search, Paid Search, Social Media,
Direct, Referral

Generation method:
Random categorical sampling with assumed probabilities.

## Important limitations

- These values are simulated, not real customer observations.
- The assumed distributions are illustrative, not measured
  from REES46.
- Synthetic values are generated independently of
  purchase outcomes, prices and other session features.
- They must not be interpreted as evidence of actual
  customer behaviour.
- Model evaluation should use real-derived features as
  the primary baseline. Synthetic features should not be
  used to claim improved predictive performance.
"""

with open(rules_path, "w", encoding="utf-8") as file:
    file.write(documentation)

# -----------------------------------------
# 12. Final confirmation
# -----------------------------------------

print("\n========== SYNTHETIC FEATURE GENERATION COMPLETED ==========")

print("Total sessions:", len(df))

print("Total columns:", len(df.columns))

print("\nNew synthetic columns:")
print(synthetic_columns)

print("\nDataset saved to:")
print(output_path)

print("\nDocumentation saved to:")
print(rules_path)
