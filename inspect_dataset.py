
import pandas as pd

file_path = "dataset/2019-Oct.csv"

event_counts = {}
total_rows = 0

for chunk in pd.read_csv(file_path, chunksize=500000):

    total_rows += len(chunk)

    counts = chunk["event_type"].value_counts()

    for event, count in counts.items():
        event_counts[event] = (
            event_counts.get(event, 0) + count
        )

print("TOTAL RECORDS:", total_rows)

print("\nEVENT DISTRIBUTION:")

for event, count in event_counts.items():
    print(event, ":", count)
