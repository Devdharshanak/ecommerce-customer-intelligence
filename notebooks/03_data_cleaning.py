
import pandas as pd
import os

# -----------------------------------------
# 1. File paths
# -----------------------------------------

input_path = "../dataset/processed/ecommerce_50000_rows.csv"

output_path = "../dataset/processed/ecommerce_cleaned.csv"

# -----------------------------------------
# 2. Load sampled dataset
# -----------------------------------------

print("Loading sampled dataset...")

df = pd.read_csv(input_path)

print("\n========== ORIGINAL DATASET ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# Keep original row count for comparison
original_rows = len(df)

# -----------------------------------------
# 3. Inspect missing values
# -----------------------------------------

print("\n========== MISSING VALUES BEFORE CLEANING ==========")

print(df.isnull().sum())

# -----------------------------------------
# 4. Check duplicate records
# -----------------------------------------

print("\n========== DUPLICATE RECORDS ==========")

duplicate_count = df.duplicated().sum()

print("Duplicate rows:", duplicate_count)

# We report duplicates but do not automatically
# remove them because repeated events can be valid.
 
# -----------------------------------------
# 5. Convert event_time to datetime
# -----------------------------------------

print("\nConverting event_time...")

df["event_time"] = pd.to_datetime(
    df["event_time"],
    errors="coerce",
    utc=True
)

invalid_dates = df["event_time"].isnull().sum()

print("Invalid event timestamps:", invalid_dates)

# -----------------------------------------
# 6. Convert price to numeric
# -----------------------------------------

print("\nConverting price...")

df["price"] = pd.to_numeric(
    df["price"],
    errors="coerce"
)

# Negative prices are invalid.
negative_prices = (df["price"] < 0).sum()

print("Negative prices:", negative_prices)

df.loc[df["price"] < 0, "price"] = pd.NA

# -----------------------------------------
# 7. Standardize text columns
# -----------------------------------------

print("\nCleaning text columns...")

text_columns = [
    "event_type",
    "category_code",
    "brand",
    "user_session"
]

for column in text_columns:

    if column in df.columns:

        df[column] = df[column].astype("string").str.strip()

# -----------------------------------------
# 8. Check event types
# -----------------------------------------

print("\n========== EVENT TYPE VALIDATION ==========")

print(df["event_type"].value_counts(dropna=False))

# -----------------------------------------
# 9. Missing value handling
# -----------------------------------------

print("\n========== HANDLING MISSING VALUES ==========")

# Replace blank category and brand values with
# an explicit label rather than deleting records.

for column in ["category_code", "brand"]:

    if column in df.columns:

        df[column] = df[column].fillna("Unknown")

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# -----------------------------------------
# 10. Final dataset information
# -----------------------------------------

print("\n========== CLEANED DATASET INFO ==========")

print("Original rows:", original_rows)
print("Final rows:", len(df))

print("\nData types:")
print(df.dtypes)

print("\nDataset preview:")
print(df.head())

# -----------------------------------------
# 11. Save cleaned dataset
# -----------------------------------------

os.makedirs(
    os.path.dirname(output_path),
    exist_ok=True
)

df.to_csv(
    output_path,
    index=False
)

print("\n========== CLEANING COMPLETED ==========")

print("Cleaned dataset saved to:")
print(output_path)
