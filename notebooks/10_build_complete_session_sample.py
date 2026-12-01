
import pandas as pd
from pathlib import Path

print("Loading sampled dataset...")

BASE_DIR = Path(__file__).resolve().parent.parent

sample_file = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_50000_rows.csv"
)

raw_file = (
    BASE_DIR / "dataset" / "raw" / "2019-Oct.csv"
)

output_file = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_complete_sessions.csv"
)

# 1. Identify sessions from our existing 50,000-row sample
sampled = pd.read_csv(
    sample_file,
    usecols=["user_session"]
)

selected_sessions = set(
    sampled["user_session"].dropna().unique()
)

print("Selected sessions:", len(selected_sessions))

# 2. Retrieve ALL events for those sessions
print("\nScanning original dataset...")

chunksize = 500_000
matched_chunks = []

for chunk_number, chunk in enumerate(
    pd.read_csv(raw_file, chunksize=chunksize),
    start=1
):
    matched = chunk[
        chunk["user_session"].isin(selected_sessions)
    ]

    if not matched.empty:
        matched_chunks.append(matched)

    print(
        f"Processed chunk {chunk_number} | "
        f"Matched events: "
        f"{sum(len(x) for x in matched_chunks):,}"
    )

# 3. Combine complete sessions
if not matched_chunks:
    raise ValueError("No matching sessions found.")

complete_data = pd.concat(
    matched_chunks,
    ignore_index=True
)

# 4. Save
complete_data.to_csv(output_file, index=False)

print("\n========== COMPLETE SESSION DATASET ==========")
print("Total event rows:", len(complete_data))
print("Unique sessions:", complete_data["user_session"].nunique())

print("\nEvent distribution:")
print(complete_data["event_type"].value_counts())

print("\nSaved to:", output_file)
