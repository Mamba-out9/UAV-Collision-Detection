
import pandas as pd
from pathlib import Path

# Eight completed experiments
SCENARIOS = [
    "west",
    "north",
    "east",
    "south",
    "east_proximity",
    "north_proximity",
    "south_proximity",
    "west_proximity"
]

BASE_DIR = Path("data/experiments")
all_datasets = []

print("\n========== COMBINING UAV DATASETS ==========\n")

for scenario in SCENARIOS:

    file_path = (
        BASE_DIR / scenario / "uav_collision_dataset.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {file_path}"
        )

    df = pd.read_csv(file_path)

    # Verify scenario identity
    df["scenario"] = scenario

    print(f"{scenario}: {len(df)} samples")

    all_datasets.append(df)

# Combine all experiments
combined = pd.concat(
    all_datasets,
    ignore_index=True
)

# Sort chronologically
combined = combined.sort_values(
    "timestamp_unix"
).reset_index(drop=True)

# Save master dataset
output_path = Path(
    "data/combined_uav_collision_dataset.csv"
)

combined.to_csv(output_path, index=False)

# Display results
print("\n========== COMBINED DATASET RESULTS ==========")

print("Total samples:", len(combined))

print("\nScenario distribution:")
print(combined["scenario"].value_counts())

print("\nClass distribution:")
print(
    combined["collision_risk_label"]
    .value_counts()
    .sort_index()
)

print("\nClass percentages:")
print(
    combined["collision_risk_label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nMissing values:")
print(combined.isnull().sum())

print("\nMinimum obstacle distance:",
      round(combined["obstacle_distance"].min(), 3), "m")

print("\nMaximum obstacle distance:",
      round(combined["obstacle_distance"].max(), 3), "m")

print("\nDataset shape:", combined.shape)

print("\nSaved to:", output_path)

print("\n==============================================")
