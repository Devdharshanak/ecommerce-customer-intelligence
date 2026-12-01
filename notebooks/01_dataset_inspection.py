
import pandas as pd
import os


file_path = "../dataset/raw/2019-Oct.csv"


if not os.path.exists(file_path):
    raise FileNotFoundError(
        "Dataset not found. Check the CSV file path."
    )

df = pd.read_csv(file_path, nrows=5)

print("\n========== FIRST 5 RECORDS ==========")
print(df)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())


print("\n========== DATA TYPES AND INFO ==========")
df.info()

print("\n========== MISSING VALUES (FIRST 5 ROWS) ==========")
print(df.isnull().sum())


print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())


print("\n========== CATEGORICAL SUMMARY ==========")
print(df.describe(include="object"))


print("\n========== FULL DATASET ANALYSIS ==========")

chunksize = 500000

total_records = 0
event_counts = {}

for chunk in pd.read_csv(file_path, chunksize=chunksize):

    total_records += len(chunk)

    counts = chunk["event_type"].value_counts()

    for event, count in counts.items():
        event_counts[event] = (
            event_counts.get(event, 0) + count
        )

print("Total records:", total_records)

print("\nEvent Distribution:")

for event, count in event_counts.items():
    print(f"{event}: {count:,}")


print("\n========== UNIQUE USERS AND SESSIONS ==========")

unique_users = set()
unique_sessions = set()

for chunk in pd.read_csv(
    file_path,
    chunksize=chunksize,
    usecols=["user_id", "user_session"]
):

    unique_users.update(
        chunk["user_id"].dropna().unique()
    )

    unique_sessions.update(
        chunk["user_session"].dropna().unique()
    )

print("Unique Users:", len(unique_users))
print("Unique Sessions:", len(unique_sessions))


print("\n========== FULL DATASET MISSING VALUES ==========")

missing_counts = {}

for chunk in pd.read_csv(file_path, chunksize=chunksize):

    counts = chunk.isnull().sum()

    for column, count in counts.items():
        missing_counts[column] = (
            missing_counts.get(column, 0) + count
        )

for column, count in missing_counts.items():

    percentage = (count / total_records) * 100

    print(
        f"{column}: {count:,} missing "
        f"({percentage:.2f}%)"
    )

print("\n========== INSPECTION COMPLETED ==========")
