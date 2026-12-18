
from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")

PREDICTION_HORIZON = 3.0
COLLISION_THRESHOLD = 1.0

all_datasets = []

print("Starting improved collision labeling...")

files = sorted(DATA_DIR.glob("trajectory_*.csv"))

for file in files:

    print(f"\nProcessing: {file.name}")

    df = pd.read_csv(file)

    required = ["elapsed_s", "distance", "scenario_id"]

    if not all(col in df.columns for col in required):
        print("Skipping: required columns are missing.")
        continue

    df = df.sort_values("elapsed_s").reset_index(drop=True)

    times = df["elapsed_s"].to_numpy(dtype=float)
    distances = df["distance"].to_numpy(dtype=float)

    labels = []
    valid_indices = []

    for i in range(len(df)):

        future_end = times[i] + PREDICTION_HORIZON

        # Exclude observations without a complete
        # future prediction window.
        if future_end > times[-1]:
            continue

        # Include observations from the current time
        # through the next three seconds.
        start_index = np.searchsorted(times, times[i], side="left")
        end_index = np.searchsorted(times, future_end, side="right")

        future_min_distance = np.min(
            distances[start_index:end_index]
        )

        collision = int(
            future_min_distance <= COLLISION_THRESHOLD
        )

        labels.append(collision)
        valid_indices.append(i)

    labeled = df.iloc[valid_indices].copy()

    labeled["collision"] = labels
    labeled["source_file"] = file.name

    print("Original observations:", len(df))
    print("Valid observations:", len(labeled))
    print("Collision labels:", labeled["collision"].value_counts().to_dict())

    all_datasets.append(labeled)


if not all_datasets:
    raise RuntimeError("No valid trajectory data found.")


dataset = pd.concat(all_datasets, ignore_index=True)

output_file = DATA_DIR / "dataset_labeled.csv"

dataset.to_csv(output_file, index=False)

print("\n" + "-" * 45)
print("IMPROVED DATASET CREATED")
print("-" * 45)

print("Output:", output_file)
print("Total observations:", len(dataset))

print("\nClass distribution:")
print(dataset["collision"].value_counts().sort_index())

print("\nClass percentages:")
print(
    dataset["collision"]
    .value_counts(normalize=True)
    .sort_index()
    .mul(100)
    .round(2)
)

print("\nDataset labeling completed.")
