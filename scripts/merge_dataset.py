
import os
import sys
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = os.path.expanduser("~/uav_collision_project")

VALID_SCENARIOS = ["west", "north", "east", "south", "east_proximity", "north_proximity", "south_proximity", "west_proximity"]

if len(sys.argv) < 2:
    raise ValueError(
        "Please specify a scenario: west, north, east, or south.\n"
        "Example: python scripts/merge_dataset.py south"
    )

SCENARIO = sys.argv[1].lower()

if SCENARIO not in VALID_SCENARIOS:
    raise ValueError(
        f"Unknown scenario: {SCENARIO}. "
        f"Choose from {VALID_SCENARIOS}"
    )

DATA_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "experiments",
    SCENARIO
)

GAZEBO_FILE = os.path.join(
    DATA_DIR,
    "gazebo_positions.csv"
)

MAVSDK_FILE = os.path.join(
    DATA_DIR,
    "mavsdk_positions.csv"
)

OUTPUT_FILE = os.path.join(
    DATA_DIR,
    "uav_collision_dataset.csv"
)

TIMESTAMP_TOLERANCE = 0.05
PROXIMITY_THRESHOLD = 1.5


# ============================================================
# LOAD FILES
# ============================================================

print("\n==========================================")
print("UAV COLLISION DATASET MERGER")
print("==========================================")
print("Scenario:", SCENARIO)
print("Data folder:", DATA_DIR)

if not os.path.exists(GAZEBO_FILE):
    raise FileNotFoundError(
        f"Gazebo file not found: {GAZEBO_FILE}"
    )

if not os.path.exists(MAVSDK_FILE):
    raise FileNotFoundError(
        f"MAVSDK file not found: {MAVSDK_FILE}"
    )

gazebo = pd.read_csv(GAZEBO_FILE)
mavsdk = pd.read_csv(MAVSDK_FILE)

print("\nGazebo rows:", len(gazebo))
print("MAVSDK rows:", len(mavsdk))

if gazebo.empty or mavsdk.empty:
    raise ValueError("One or both CSV files are empty.")


# ============================================================
# VALIDATE REQUIRED COLUMNS
# ============================================================

required_gazebo = [
    "timestamp_unix",
    "gazebo_x",
    "gazebo_y",
    "gazebo_z",
    "obstacle_x",
    "obstacle_y",
    "obstacle_z"
]

required_mavsdk = [
    "timestamp_unix",
    "north",
    "east",
    "down",
    "velocity_n",
    "velocity_e",
    "velocity_d",
    "movement_phase"
]

for column in required_gazebo:
    if column not in gazebo.columns:
        raise ValueError(
            f"Missing Gazebo column: {column}"
        )

for column in required_mavsdk:
    if column not in mavsdk.columns:
        raise ValueError(
            f"Missing MAVSDK column: {column}"
        )


# ============================================================
# CLEAN TIMESTAMPS
# ============================================================

gazebo["timestamp_unix"] = pd.to_numeric(
    gazebo["timestamp_unix"],
    errors="coerce"
)

mavsdk["timestamp_unix"] = pd.to_numeric(
    mavsdk["timestamp_unix"],
    errors="coerce"
)

gazebo = gazebo.dropna(
    subset=["timestamp_unix"]
).copy()

mavsdk = mavsdk.dropna(
    subset=["timestamp_unix"]
).copy()

gazebo = gazebo.drop_duplicates(
    subset=["timestamp_unix"]
)

mavsdk = mavsdk.drop_duplicates(
    subset=["timestamp_unix"]
)

print("\nTimestamp ranges:")

print(
    "Gazebo:",
    gazebo["timestamp_unix"].min(),
    "to",
    gazebo["timestamp_unix"].max()
)

print(
    "MAVSDK:",
    mavsdk["timestamp_unix"].min(),
    "to",
    mavsdk["timestamp_unix"].max()
)


# ============================================================
# CONVERT POSITION AND VELOCITY COLUMNS TO NUMERIC
# ============================================================

gazebo_numeric = [
    "gazebo_x",
    "gazebo_y",
    "gazebo_z",
    "obstacle_x",
    "obstacle_y",
    "obstacle_z"
]

mavsdk_numeric = [
    "north",
    "east",
    "down",
    "velocity_n",
    "velocity_e",
    "velocity_d"
]

for column in gazebo_numeric:
    gazebo[column] = pd.to_numeric(
        gazebo[column],
        errors="coerce"
    )

for column in mavsdk_numeric:
    mavsdk[column] = pd.to_numeric(
        mavsdk[column],
        errors="coerce"
    )

gazebo = gazebo.dropna(
    subset=gazebo_numeric
)

mavsdk = mavsdk.dropna(
    subset=mavsdk_numeric
)


# ============================================================
# SORT BEFORE MERGING
# ============================================================

gazebo = gazebo.sort_values(
    "timestamp_unix"
).reset_index(drop=True)

mavsdk = mavsdk.sort_values(
    "timestamp_unix"
).reset_index(drop=True)


# ============================================================
# MATCH MAVSDK AND GAZEBO MEASUREMENTS
# ============================================================

print("\nMatching timestamps...")

dataset = pd.merge_asof(
    mavsdk,
    gazebo,
    on="timestamp_unix",
    direction="nearest",
    tolerance=TIMESTAMP_TOLERANCE,
    suffixes=("_mavsdk", "_gazebo")
)

before_drop = len(dataset)

dataset = dataset.dropna(
    subset=[
        "gazebo_x",
        "gazebo_y",
        "gazebo_z",
        "obstacle_x",
        "obstacle_y",
        "obstacle_z"
    ]
).copy()

matched_count = len(dataset)
unmatched_count = before_drop - matched_count

print("Matched rows:", matched_count)
print("Unmatched MAVSDK rows:", unmatched_count)

if matched_count == 0:
    raise RuntimeError(
        "No timestamps matched. Check that both recorders "
        "recorded during the same flight and used the same "
        "system clock."
    )


# ============================================================
# CALCULATE RELATIVE OBSTACLE POSITION
# ============================================================

dataset["dx"] = (
    dataset["obstacle_x"] - dataset["gazebo_x"]
)

dataset["dy"] = (
    dataset["obstacle_y"] - dataset["gazebo_y"]
)

dataset["dz"] = (
    dataset["obstacle_z"] - dataset["gazebo_z"]
)


# Horizontal center-to-center distance
dataset["horizontal_distance"] = (
    dataset["dx"] ** 2 +
    dataset["dy"] ** 2
) ** 0.5


# Three-dimensional center-to-center distance
dataset["obstacle_distance"] = (
    dataset["dx"] ** 2 +
    dataset["dy"] ** 2 +
    dataset["dz"] ** 2
) ** 0.5


# ============================================================
# CREATE PROXIMITY-RISK LABEL
# ============================================================

dataset["collision_risk_label"] = (
    dataset["obstacle_distance"] <= PROXIMITY_THRESHOLD
).astype(int)

dataset["label_definition"] = (
    f"1 if center distance <= {PROXIMITY_THRESHOLD} m; "
    "otherwise 0"
)

dataset["scenario"] = SCENARIO


# ============================================================
# FIX TIMESTAMP COLUMN
# ============================================================

if "timestamp_mavsdk" in dataset.columns:
    dataset.rename(
        columns={"timestamp_mavsdk": "timestamp"},
        inplace=True
    )

if "timestamp_gazebo" in dataset.columns:
    dataset.drop(
        columns=["timestamp_gazebo"],
        inplace=True
    )


# ============================================================
# SELECT AND ORDER COLUMNS
# ============================================================

columns = [
    "timestamp_unix",
    "timestamp",
    "scenario",
    "north",
    "east",
    "down",
    "velocity_n",
    "velocity_e",
    "velocity_d",
    "gazebo_x",
    "gazebo_y",
    "gazebo_z",
    "obstacle_x",
    "obstacle_y",
    "obstacle_z",
    "dx",
    "dy",
    "dz",
    "horizontal_distance",
    "obstacle_distance",
    "movement_phase",
    "collision_risk_label",
    "label_definition"
]

# Keep only columns that actually exist.
columns = [
    column for column in columns
    if column in dataset.columns
]

dataset = dataset[columns]

dataset = dataset.sort_values(
    "timestamp_unix"
).reset_index(drop=True)


# ============================================================
# SAVE DATASET
# ============================================================

dataset.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n==========================================")
print("DATASET CREATED SUCCESSFULLY")
print("==========================================")

print("Scenario:", SCENARIO)
print("Output:", OUTPUT_FILE)
print("Total matched samples:", len(dataset))

print("\nMovement phase counts:")
print(
    dataset["movement_phase"].value_counts()
)

print("\nProximity-risk label counts:")
print(
    dataset["collision_risk_label"].value_counts()
)

print("\nObstacle distance statistics:")
print(
    dataset["obstacle_distance"].describe()
)

print("\nFirst five rows:")
print(
    dataset.head().to_string(index=False)
)

print("\nDataset saved successfully.")
