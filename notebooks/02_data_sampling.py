
import pandas as pd
import os

# -----------------------------------------
# 1. File paths
# -----------------------------------------

input_path = "../dataset/raw/2019-Oct.csv"

output_dir = "../dataset/processed"
output_path = os.path.join(
    output_dir,
    "ecommerce_50000_rows.csv"
)

os.makedirs(output_dir, exist_ok=True)

# -----------------------------------------
# 2. Sampling configuration
# -----------------------------------------

TARGET_ROWS = 50000
CHUNK_SIZE = 500000
RANDOM_STATE = 42

# First pass: count events
event_counts = {}

print("Counting event types...")

for chunk in pd.read_csv(
    input_path,
    chunksize=CHUNK_SIZE,
    usecols=["event_type"]
):

    counts = chunk["event_type"].value_counts()

    for event, count in counts.items():
        event_counts[event] = (
            event_counts.get(event, 0) + count
        )

print("\nOriginal event distribution:")
for event, count in event_counts.items():
    print(f"{event}: {count:,}")

# -----------------------------------------
# 3. Calculate proportional sample sizes
# -----------------------------------------

sample_sizes = {
    event: round(
        count / sum(event_counts.values()) * TARGET_ROWS
    )
    for event, count in event_counts.items()
}

# Adjust rounding so total is exactly 50,000
difference = TARGET_ROWS - sum(sample_sizes.values())

largest_event = max(
    sample_sizes,
    key=sample_sizes.get
)

sample_sizes[largest_event] += difference

print("\nRequired sample sizes:")
for event, count in sample_sizes.items():
    print(f"{event}: {count:,}")


# -----------------------------------------
# 4. Fast proportional sampling
# -----------------------------------------

import random

sampled_chunks = []

print("\nSampling records using Pandas...")

chunk_number = 0

for chunk in pd.read_csv(
    input_path,
    chunksize=CHUNK_SIZE
):

    for event, group in chunk.groupby("event_type"):

        required = sample_sizes[event]

        # Take a slightly larger sample as a safety buffer.
        fraction = min(
            1.0,
            (required * 1.10) / event_counts[event]
        )

        sampled_group = group.sample(
            frac=fraction,
            random_state=RANDOM_STATE + chunk_number
        )

        sampled_chunks.append(sampled_group)

    chunk_number += 1

    if chunk_number % 10 == 0:
        print(f"Processed {chunk_number} chunks...")

# -----------------------------------------
# 5. Combine samples and get exact counts
# -----------------------------------------

print("\nCombining sampled records...")

sampled_pool = pd.concat(
    sampled_chunks,
    ignore_index=True
)

final_samples = []

for event, required in sample_sizes.items():

    event_pool = sampled_pool[
        sampled_pool["event_type"] == event
    ]

    if len(event_pool) < required:
        raise ValueError(
            f"Not enough sampled {event} records. "
            "Increase the sampling buffer and run again."
        )

    event_sample = event_pool.sample(
        n=required,
        random_state=RANDOM_STATE
    )

    final_samples.append(event_sample)

df_sampled = pd.concat(
    final_samples,
    ignore_index=True
)

# Shuffle the final dataset
df_sampled = df_sampled.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# -----------------------------------------
# 6. Save dataset
# -----------------------------------------

df_sampled.to_csv(
    output_path,
    index=False
)

# -----------------------------------------
# 7. Verify result
# -----------------------------------------

print("\n========== SAMPLING COMPLETED ==========")

print("Final rows:", len(df_sampled))

print("\nSampled event distribution:")
print(df_sampled["event_type"].value_counts())

print("\nSaved to:", output_path)
